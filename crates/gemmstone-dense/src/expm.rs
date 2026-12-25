//! Padé scaling-and-squaring matrix exponential `exp(A)` over real and complex dense matrices
//! (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
//!
//! Implements Higham (2005/2009) / Al-Mohy–Higham (2010) diagonal Padé approximants
//! (`m ∈ {3, 5, 7, 9, 13}` in double precision, `m ∈ {3, 5, 7}` in single precision) with
//! Paterson–Stockmeyer polynomial evaluation, `GEMM`-accelerated matrix powers and squarings, and
//! [`LuWorkspace`] solves for `(V - U) R = V + U`.
#![forbid(unsafe_code)]

use crate::error::{ConjTrans, SolveError};
use crate::lu::{Lu, LuOptions, LuWorkspace};
use crate::mat::Mat;
use crate::rcond::matrix_norm_1;
use gemmstone_core::{
    Arithmetic, Elementary, ExecContext, Executor, Float, KernelReal, KernelScalar, MatrixView,
    MatrixViewMut, MemStack, Scratch, StackReq, Zero,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

// Higham (2005) / Al-Mohy–Higham (2010) 1-norm thresholds for double precision (`f64`).
const THETA_3_F64: f64 = 1.495_585_217_958_292e-2;
const THETA_5_F64: f64 = 2.539_398_330_063_23e-1;
const THETA_7_F64: f64 = 9.504_178_996_162_932e-1;
const THETA_9_F64: f64 = 2.097_847_961_257_068;
const THETA_13_F64: f64 = 5.371_920_351_148_152;

// Higham (2005) / Al-Mohy–Higham (2010) 1-norm thresholds for single precision (`f32`).
const THETA_3_F32: f64 = 4.258_730_016_922_831e-1;
const THETA_5_F32: f64 = 1.880_152_677_804_762;
const THETA_7_F32: f64 = 3.925_724_783_138_66;

// Exact integer Padé coefficients `b_k = (2m - k)! / (k! (m - k)!)` (Higham 2005 Eq. (2.4)).
const PADE_3: [f64; 4] = [120.0, 60.0, 12.0, 1.0];
const PADE_5: [f64; 6] = [30_240.0, 15_120.0, 3_360.0, 420.0, 30.0, 1.0];
const PADE_7: [f64; 8] = [
    17_297_280.0,
    8_648_640.0,
    1_995_840.0,
    277_200.0,
    25_200.0,
    1_512.0,
    56.0,
    1.0,
];
const PADE_9: [f64; 10] = [
    17_643_225_600.0,
    8_821_612_800.0,
    2_075_673_600.0,
    302_702_400.0,
    30_270_240.0,
    2_162_160.0,
    110_880.0,
    3_960.0,
    90.0,
    1.0,
];
const PADE_13: [f64; 14] = [
    64_764_752_532_480_000.0,
    32_382_376_266_240_000.0,
    7_771_770_303_897_600.0,
    1_187_353_796_428_800.0,
    129_060_195_264_000.0,
    10_559_470_521_600.0,
    670_442_572_800.0,
    33_522_128_640.0,
    1_323_241_920.0,
    40_840_800.0,
    960_960.0,
    16_380.0,
    182.0,
    1.0,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PadeDegree {
    Deg3,
    Deg5,
    Deg7,
    Deg9,
    Deg13,
}

/// Scratch memory required for [`expm_into`], [`ExpmWorkspace::compute_into`], and
/// [`ExpmWorkspace::compute`] on an `n × n` matrix.
pub fn expm_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= 1 {
        return StackReq::EMPTY;
    }

    gemm_scratch_req::<T>(n, n, n, exec)
        .or(Lu::<T>::factor_scratch_req(n, exec))
        .or(Lu::<T>::solve_scratch_req_for(n, n, exec))
}

/// Compute the matrix exponential `exp(mat)` of square matrix `mat` using Padé scaling and
/// squaring with internally managed scratch memory on [`Executor::Seq`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// scaling or squaring overflows ([`SolveError::OutOfRange`]), or the internal Padé linear solve
/// fails.
pub fn expm<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();
    let mut out = Mat::<T>::try_zeros(n, n)?;
    expm_into(
        mat,
        out.view_mut(),
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    Ok(out)
}

/// Compute the matrix exponential `exp(mat)` into caller-provided `out` (`n × n`) using an
/// explicit [`Executor`] and [`Scratch`].
///
/// For repeated calls without intermediate matrix buffer reallocations, reuse an
/// [`ExpmWorkspace`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
/// non-finite entries, `scratch` cannot satisfy [`expm_scratch_req`], allocation fails, execution
/// is cancelled, scaling or squaring overflows ([`SolveError::OutOfRange`]), or the internal Padé
/// linear solve fails.
pub fn expm_into<'s, T: KernelScalar>(
    mat: MatrixView<'_, T>,
    out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<(), SolveError> {
    let mut ws = ExpmWorkspace::<T>::new();
    ws.compute_into(mat, out, (exec, scratch.into()))
}

/// Reusable buffer storage for [`expm`] combining an internal [`LuWorkspace`] and dense matrix
/// power buffers for **zero-allocation** warm calls once capacities cover `n × n`.
pub struct ExpmWorkspace<T: KernelScalar> {
    lu: LuWorkspace<T>,
    b: Mat<T>,
    b2: Mat<T>,
    b4: Mat<T>,
    b6: Mat<T>,
    u: Mat<T>,
    v: Mat<T>,
    w: Mat<T>,
}

impl<T: KernelScalar> core::fmt::Debug for ExpmWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExpmWorkspace")
            .field("capacity", &self.b.capacity())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar> Default for ExpmWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> ExpmWorkspace<T> {
    /// Construct an empty workspace with **zero heap allocations**.
    #[inline]
    pub const fn new() -> Self {
        Self {
            lu: LuWorkspace::new(),
            b: Mat::empty(),
            b2: Mat::empty(),
            b4: Mat::empty(),
            b6: Mat::empty(),
            u: Mat::empty(),
            v: Mat::empty(),
            w: Mat::empty(),
        }
    }

    /// Scratch memory required for [`Self::compute_into`] and [`Self::compute`] on an `n × n`
    /// matrix.
    #[inline]
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        expm_scratch_req::<T>(n, exec)
    }

    /// Compute `exp(mat)` and return a newly allocated `n × n` matrix, reusing this workspace's
    /// internal [`LuWorkspace`] and matrix power buffers across calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, `ctx` has
    /// insufficient scratch or is cancelled, allocation fails, scaling or squaring overflows
    /// ([`SolveError::OutOfRange`]), or the internal Padé linear solve fails.
    pub fn compute<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<Mat<T>, SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        let stack = scratch.try_as_stack(expm_scratch_req::<T>(n, exec))?;
        let mut out = Mat::<T>::try_zeros(n, n)?;
        self.compute_into_stack(mat, out.view_mut(), exec, stack)?;

        Ok(out)
    }

    /// Compute `exp(mat)` into `out` (`n × n`) using `ctx`, reusing all internal matrix and LU
    /// buffers with **zero heap allocations** on warm calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
    /// non-finite entries, `ctx` has insufficient scratch or is cancelled, buffer reservation
    /// fails, scaling or squaring overflows ([`SolveError::OutOfRange`]), or the internal Padé
    /// linear solve fails.
    pub fn compute_into<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        out: MatrixViewMut<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<(), SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        if out.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: out.shape(),
            });
        }

        let stack = scratch.try_as_stack(expm_scratch_req::<T>(n, exec))?;
        self.compute_into_stack(mat, out, exec, stack)
    }

    fn compute_into_stack(
        &mut self,
        mat: MatrixView<'_, T>,
        mut out: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = mat.nrows();

        if n == 0 {
            return Ok(());
        }

        if n == 1 {
            out[(0, 0)] = scalar_exp(mat[(0, 0)])?;
            return Ok(());
        }

        crate::owned::check_finite(mat)?;
        let norm1 = matrix_norm_1(mat)?;

        if norm1 == T::Real::ZERO {
            for j in 0..n {
                for i in 0..n {
                    out[(i, j)] = if i == j { T::ONE } else { T::ZERO };
                }
            }
            return Ok(());
        }

        let (degree, s) = select_pade_degree_and_scaling::<T::Real>(norm1)?;
        let scale = pow2_neg::<T::Real>(s);

        // Scale `B = 2^{-s} A` and prepare reusable workspace matrices.
        self.b
            .try_resize_with(n, n, |i, j| mat[(i, j)].scale(scale))?;
        self.b2.try_resize_zeros(n, n)?;
        self.u.try_resize_zeros(n, n)?;
        self.v.try_resize_zeros(n, n)?;
        self.w.try_resize_zeros(n, n)?;

        // Compute `B2 = B^2`.
        exec.check_cancelled()?;
        gemm(
            self.b.view(),
            self.b.view(),
            self.b2.view_mut(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        // Evaluate odd (`U`) and even (`V`) Padé polynomials in `self.u` and `self.v`.
        self.eval_pade_uv(degree, n, exec, stack)?;

        // Form `W = V - U` (denominator) and `V = V + U` (RHS), backing up `V + U` in `self.b`
        // for the equilibrated LU fallback if un-equilibrated LU fails.
        for j in 0..n {
            for i in 0..n {
                let vij = self.v[(i, j)];
                let uij = self.u[(i, j)];
                let denom = vij - uij;
                let numer = vij + uij;

                if !denom.is_finite() || !numer.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                self.w[(i, j)] = denom;
                self.v[(i, j)] = numer;
                self.b[(i, j)] = numer;
            }
        }

        // Solve `(V - U) R = (V + U)` into `self.v`.
        exec.check_cancelled()?;
        let solve_res = {
            let lu_res = self.lu.factor_with(
                self.w.view(),
                LuOptions::default().equilibrate(false),
                (exec, &mut *stack),
            );

            match lu_res {
                Ok(lu) => {
                    lu.solve_in_place(self.v.view_mut(), ConjTrans::NoTrans, exec, &mut *stack)
                }
                Err(err) => Err(err),
            }
        };

        if let Err(err) = solve_res {
            match err {
                SolveError::Cancelled | SolveError::InsufficientScratch { .. } => {
                    return Err(err);
                }
                _ => {
                    exec.check_cancelled()?;
                    self.v.view_mut().copy_from(self.b.view())?;

                    let lu = self.lu.factor_with(
                        self.w.view(),
                        LuOptions::default().equilibrate(true),
                        (exec, &mut *stack),
                    )?;
                    lu.solve_in_place(self.v.view_mut(), ConjTrans::NoTrans, exec, &mut *stack)?;
                }
            }
        }

        let mut all_zero = check_finite_and_zero(self.v.view())?;
        let mut src_is_v = true;

        // Square `R` `s` times (`R <- R^2`), validating finiteness after each step.
        if !all_zero {
            for _ in 0..s {
                exec.check_cancelled()?;

                if src_is_v {
                    gemm(
                        self.v.view(),
                        self.v.view(),
                        self.u.view_mut(),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;
                    all_zero = check_finite_and_zero(self.u.view())?;
                } else {
                    gemm(
                        self.u.view(),
                        self.u.view(),
                        self.v.view_mut(),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;
                    all_zero = check_finite_and_zero(self.v.view())?;
                }

                src_is_v = !src_is_v;

                if all_zero {
                    break;
                }
            }
        }

        let final_view = if src_is_v {
            self.v.view()
        } else {
            self.u.view()
        };
        out.copy_from(final_view)?;

        Ok(())
    }

    fn eval_pade_uv(
        &mut self,
        degree: PadeDegree,
        n: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match degree {
            PadeDegree::Deg3 => {
                let c = PADE_3.map(T::Real::from_f64);

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.b2[(i, j)].scale(c[3]);
                        if i == j {
                            val += T::from_real(c[1]);
                        }
                        self.w[(i, j)] = val;
                    }
                }

                exec.check_cancelled()?;
                gemm(
                    self.b.view(),
                    self.w.view(),
                    self.u.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.b2[(i, j)].scale(c[2]);
                        if i == j {
                            val += T::from_real(c[0]);
                        }
                        self.v[(i, j)] = val;
                    }
                }
            }

            PadeDegree::Deg5 => {
                let c = PADE_5.map(T::Real::from_f64);
                self.b4.try_resize_zeros(n, n)?;

                exec.check_cancelled()?;
                gemm(
                    self.b2.view(),
                    self.b2.view(),
                    self.b4.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.b4[(i, j)].scale(c[5]) + self.b2[(i, j)].scale(c[3]);
                        if i == j {
                            val += T::from_real(c[1]);
                        }
                        self.w[(i, j)] = val;
                    }
                }

                exec.check_cancelled()?;
                gemm(
                    self.b.view(),
                    self.w.view(),
                    self.u.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.b4[(i, j)].scale(c[4]) + self.b2[(i, j)].scale(c[2]);
                        if i == j {
                            val += T::from_real(c[0]);
                        }
                        self.v[(i, j)] = val;
                    }
                }
            }

            PadeDegree::Deg7 => {
                let c = PADE_7.map(T::Real::from_f64);
                self.b4.try_resize_zeros(n, n)?;
                self.b6.try_resize_zeros(n, n)?;

                exec.check_cancelled()?;
                gemm(
                    self.b2.view(),
                    self.b2.view(),
                    self.b4.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                exec.check_cancelled()?;
                gemm(
                    self.b2.view(),
                    self.b4.view(),
                    self.b6.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.b6[(i, j)].scale(c[7])
                            + self.b4[(i, j)].scale(c[5])
                            + self.b2[(i, j)].scale(c[3]);
                        if i == j {
                            val += T::from_real(c[1]);
                        }
                        self.w[(i, j)] = val;
                    }
                }

                exec.check_cancelled()?;
                gemm(
                    self.b.view(),
                    self.w.view(),
                    self.u.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.b6[(i, j)].scale(c[6])
                            + self.b4[(i, j)].scale(c[4])
                            + self.b2[(i, j)].scale(c[2]);
                        if i == j {
                            val += T::from_real(c[0]);
                        }
                        self.v[(i, j)] = val;
                    }
                }
            }

            PadeDegree::Deg9 => {
                let c = PADE_9.map(T::Real::from_f64);
                self.b4.try_resize_zeros(n, n)?;
                self.b6.try_resize_zeros(n, n)?;

                exec.check_cancelled()?;
                gemm(
                    self.b2.view(),
                    self.b2.view(),
                    self.b4.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                exec.check_cancelled()?;
                gemm(
                    self.b2.view(),
                    self.b4.view(),
                    self.b6.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                // Store `B8 = B4^2` temporarily inside `self.v`.
                exec.check_cancelled()?;
                gemm(
                    self.b4.view(),
                    self.b4.view(),
                    self.v.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.v[(i, j)].scale(c[9])
                            + self.b6[(i, j)].scale(c[7])
                            + self.b4[(i, j)].scale(c[5])
                            + self.b2[(i, j)].scale(c[3]);
                        if i == j {
                            val += T::from_real(c[1]);
                        }
                        self.w[(i, j)] = val;
                    }
                }

                exec.check_cancelled()?;
                gemm(
                    self.b.view(),
                    self.w.view(),
                    self.u.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                // Overwrite `B8` in `self.v` elementwise with `V`.
                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.v[(i, j)].scale(c[8])
                            + self.b6[(i, j)].scale(c[6])
                            + self.b4[(i, j)].scale(c[4])
                            + self.b2[(i, j)].scale(c[2]);
                        if i == j {
                            val += T::from_real(c[0]);
                        }
                        self.v[(i, j)] = val;
                    }
                }
            }

            PadeDegree::Deg13 => {
                let c = PADE_13.map(T::Real::from_f64);
                self.b4.try_resize_zeros(n, n)?;
                self.b6.try_resize_zeros(n, n)?;

                exec.check_cancelled()?;
                gemm(
                    self.b2.view(),
                    self.b2.view(),
                    self.b4.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                exec.check_cancelled()?;
                gemm(
                    self.b2.view(),
                    self.b4.view(),
                    self.b6.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                // Paterson–Stockmeyer evaluation of `U`:
                // `U = B * (B6 * (b13*B6 + b11*B4 + b9*B2) + b7*B6 + b5*B4 + b3*B2 + b1*I)`.
                for j in 0..n {
                    for i in 0..n {
                        self.w[(i, j)] = self.b6[(i, j)].scale(c[13])
                            + self.b4[(i, j)].scale(c[11])
                            + self.b2[(i, j)].scale(c[9]);
                    }
                }

                exec.check_cancelled()?;
                gemm(
                    self.b6.view(),
                    self.w.view(),
                    self.v.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.v[(i, j)]
                            + self.b6[(i, j)].scale(c[7])
                            + self.b4[(i, j)].scale(c[5])
                            + self.b2[(i, j)].scale(c[3]);
                        if i == j {
                            val += T::from_real(c[1]);
                        }
                        self.v[(i, j)] = val;
                    }
                }

                exec.check_cancelled()?;
                gemm(
                    self.b.view(),
                    self.v.view(),
                    self.u.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                // Paterson–Stockmeyer evaluation of `V`:
                // `V = B6 * (b12*B6 + b10*B4 + b8*B2) + b6*B6 + b4*B4 + b2*B2 + b0*I`.
                for j in 0..n {
                    for i in 0..n {
                        self.w[(i, j)] = self.b6[(i, j)].scale(c[12])
                            + self.b4[(i, j)].scale(c[10])
                            + self.b2[(i, j)].scale(c[8]);
                    }
                }

                exec.check_cancelled()?;
                gemm(
                    self.b6.view(),
                    self.w.view(),
                    self.v.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                for j in 0..n {
                    for i in 0..n {
                        let mut val = self.v[(i, j)]
                            + self.b6[(i, j)].scale(c[6])
                            + self.b4[(i, j)].scale(c[4])
                            + self.b2[(i, j)].scale(c[2]);
                        if i == j {
                            val += T::from_real(c[0]);
                        }
                        self.v[(i, j)] = val;
                    }
                }
            }
        }

        Ok(())
    }
}

#[inline]
fn scalar_exp<T: KernelScalar>(val: T) -> Result<T, SolveError> {
    if !val.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if T::IS_REAL {
        let e = val.real().exp();
        if !e.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        return Ok(T::from_real(e));
    }

    let er = val.real().exp();
    if !er.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let (sin_im, cos_im) = val.imag().sin_cos();
    let re = er * cos_im;
    let im = er * sin_im;

    if !re.is_finite() || !im.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok(T::from_real_imag(re, im))
}

fn select_pade_degree_and_scaling<R: KernelReal>(
    norm1: R,
) -> Result<(PadeDegree, u32), SolveError> {
    let norm1_f64 = norm1.to_f64();

    if R::IS_F32 {
        if norm1_f64 <= THETA_3_F32 {
            Ok((PadeDegree::Deg3, 0))
        } else if norm1_f64 <= THETA_5_F32 {
            Ok((PadeDegree::Deg5, 0))
        } else if norm1_f64 <= THETA_7_F32 {
            Ok((PadeDegree::Deg7, 0))
        } else {
            let s = ceil_log2_ratio(norm1_f64, THETA_7_F32, 126)?;
            Ok((PadeDegree::Deg7, s))
        }
    } else if norm1_f64 <= THETA_3_F64 {
        Ok((PadeDegree::Deg3, 0))
    } else if norm1_f64 <= THETA_5_F64 {
        Ok((PadeDegree::Deg5, 0))
    } else if norm1_f64 <= THETA_7_F64 {
        Ok((PadeDegree::Deg7, 0))
    } else if norm1_f64 <= THETA_9_F64 {
        Ok((PadeDegree::Deg9, 0))
    } else if norm1_f64 <= THETA_13_F64 {
        Ok((PadeDegree::Deg13, 0))
    } else {
        let s = ceil_log2_ratio(norm1_f64, THETA_13_F64, 1022)?;
        Ok((PadeDegree::Deg13, s))
    }
}

fn ceil_log2_ratio(norm1_f64: f64, theta: f64, max_s: u32) -> Result<u32, SolveError> {
    let ratio = norm1_f64 / theta;
    if !ratio.is_finite() {
        return Err(SolveError::OutOfRange);
    }
    if ratio <= 1.0 {
        return Ok(0);
    }

    let s_f = ratio.log2().ceil();
    if !s_f.is_finite() || s_f > f64::from(max_s) {
        return Err(SolveError::OutOfRange);
    }

    Ok(if s_f <= 0.0 { 0 } else { s_f as u32 })
}

#[inline]
fn pow2_neg<R: KernelReal>(s: u32) -> R {
    debug_assert!(if R::IS_F32 { s <= 126 } else { s <= 1022 });
    let biased = u64::from(1023_u32 - s);
    R::from_f64(f64::from_bits(biased << 52))
}

fn check_finite_and_zero<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<bool, SolveError> {
    let mut all_zero = true;

    for &val in mat.iter() {
        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        if val != T::ZERO {
            all_zero = false;
        }
    }

    Ok(all_zero)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_core::{Complex, Magnitude, MemBuffer, SolveWorkspace};

    #[test]
    fn expm_empty_scalar_and_zero_matrices() {
        let empty = Mat::<f64>::zeros(0, 0);
        let res0 = expm(empty.view()).expect("empty expm");
        assert_eq!(res0.shape(), (0, 0));

        let s1 = Mat::from_rows([[2.5_f64]]);
        let e1 = expm(s1.view()).expect("1x1 real expm");
        assert!((e1[(0, 0)] - 2.5_f64.exp()).abs() < 1e-14);

        let c1 = Mat::from_rows([[Complex::new(0.5_f64, core::f64::consts::FRAC_PI_2)]]);
        let ec1 = expm(c1.view()).expect("1x1 complex expm");
        let want = Complex::new(0.0, 0.5_f64.exp());
        assert!((ec1[(0, 0)] - want).abs() < 1e-14);

        let z = Mat::<f64>::zeros(4, 4);
        let ez = expm(z.view()).expect("zero matrix expm");
        assert_eq!(ez, Mat::<f64>::identity(4));
    }

    #[test]
    fn expm_f64_covers_all_pade_degrees_and_squaring() {
        // Skew-symmetric rotation generator: `norm1 == |theta|`, exact `exp(A) = R(theta)`.
        for theta in [0.01_f64, 0.2, 0.8, 1.8, 4.0, 50.0] {
            let a = Mat::from_rows([[0.0_f64, -theta], [theta, 0.0]]);
            let e = expm(a.view()).expect("rotation expm");
            let (s, c) = theta.sin_cos();

            assert!(
                (e[(0, 0)] - c).abs() < 1e-12,
                "theta={theta}: e00={} vs {c}",
                e[(0, 0)]
            );
            assert!(
                (e[(0, 1)] + s).abs() < 1e-12,
                "theta={theta}: e01={} vs {}",
                e[(0, 1)],
                -s
            );
            assert!(
                (e[(1, 0)] - s).abs() < 1e-12,
                "theta={theta}: e10={} vs {s}",
                e[(1, 0)]
            );
            assert!(
                (e[(1, 1)] - c).abs() < 1e-12,
                "theta={theta}: e11={} vs {c}",
                e[(1, 1)]
            );
        }
    }

    #[test]
    fn expm_f32_and_complex_accuracy() {
        for theta in [0.3_f32, 1.5, 3.0, 20.0] {
            let a = Mat::from_rows([[0.0_f32, -theta], [theta, 0.0]]);
            let e = expm(a.view()).expect("f32 rotation expm");
            let (s, c) = theta.sin_cos();

            assert!((e[(0, 0)] - c).abs() < 2e-5);
            assert!((e[(0, 1)] + s).abs() < 2e-5);
            assert!((e[(1, 0)] - s).abs() < 2e-5);
            assert!((e[(1, 1)] - c).abs() < 2e-5);
        }

        // Upper-triangular Jordan block `[[a, b], [0, a]]` has exact exponential
        // `[[exp(a), b * exp(a)], [0, exp(a)]]`.
        let lam = Complex::new(0.7_f64, -1.2);
        let b = Complex::new(-0.4_f64, 0.9);
        let a_c = Mat::from_rows([[lam, b], [Complex::ZERO, lam]]);
        let e_c = expm(a_c.view()).expect("complex64 expm");
        let exp_lam = Complex::new(lam.re.exp() * lam.im.cos(), lam.re.exp() * lam.im.sin());

        assert!((e_c[(0, 0)] - exp_lam).abs() < 1e-13);
        assert!((e_c[(1, 1)] - exp_lam).abs() < 1e-13);
        assert!((e_c[(0, 1)] - b * exp_lam).abs() < 1e-13);
        assert!(e_c[(1, 0)].abs() < 1e-14);

        let a_c32 = Mat::from_rows([
            [Complex::new(0.0_f32, 1.0), Complex::new(0.5, 0.0)],
            [Complex::new(-0.5, 0.0), Complex::new(0.0, -1.0)],
        ]);
        let e_c32 = expm(a_c32.view()).expect("complex32 expm");
        // Skew-Hermitian generator -> unitary exponential (`E^H E == I`).
        for i in 0..2 {
            for j in 0..2 {
                let mut dot = Complex::<f32>::ZERO;
                for k in 0..2 {
                    dot += e_c32[(k, i)].conj() * e_c32[(k, j)];
                }
                let expected: Complex<f32> = if i == j { Complex::ONE } else { Complex::ZERO };
                assert!((dot - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn expm_nilpotent_and_workspace_reuse() {
        let j = Mat::from_rows([[0.0_f64, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
        let expected = Mat::from_rows([[1.0_f64, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]);

        let req = expm_scratch_req::<f64>(3, Executor::Seq);
        let mut ctx = SolveWorkspace::prepared(Executor::Seq, req).expect("prepared scratch");
        let mut ws = ExpmWorkspace::<f64>::new();
        let mut out = Mat::<f64>::zeros(3, 3);

        ws.compute_into(j.view(), out.view_mut(), &mut ctx)
            .expect("workspace compute_into");
        for r in 0..3 {
            for c in 0..3 {
                assert!((out[(r, c)] - expected[(r, c)]).abs() < 1e-14);
            }
        }

        // Warm call into the same workspace and fixed scratch with a larger-norm matrix.
        let a = Mat::from_rows([[-1.0_f64, 2.0, -0.5], [0.5, -2.0, 3.0], [-1.5, 0.25, -0.75]]);
        let neg_a = a.scale(-1.0);
        let ea = ws.compute(a.view(), &mut ctx).expect("workspace compute A");
        let ena = ws
            .compute(neg_a.view(), &mut ctx)
            .expect("workspace compute -A");

        // Verify `exp(A) * exp(-A) == I`.
        for r in 0..3 {
            for c in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += ea[(r, k)] * ena[(k, c)];
                }
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((sum - want).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn expm_overflow_underflow_and_validation_errors() {
        let rect = Mat::<f64>::zeros(2, 3);
        assert_eq!(expm(rect.view()).unwrap_err(), SolveError::NonSquare);

        let sq = Mat::<f64>::identity(2);
        let mut wrong_out = Mat::<f64>::zeros(3, 3);
        let mut buf = MemBuffer::new(expm_scratch_req::<f64>(2, Executor::Seq));
        assert!(matches!(
            expm_into(
                sq.view(),
                wrong_out.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf),
            ),
            Err(SolveError::DimensionMismatch { .. })
        ));

        let nan_mat = Mat::from_rows([[f64::NAN, 0.0], [0.0, 1.0]]);
        assert_eq!(expm(nan_mat.view()).unwrap_err(), SolveError::NonFinite);

        let huge_1x1 = Mat::from_rows([[1000.0_f64]]);
        assert_eq!(expm(huge_1x1.view()).unwrap_err(), SolveError::OutOfRange);

        let huge_2x2 = Mat::from_rows([[1000.0_f64, 0.0], [0.0, 1000.0]]);
        assert_eq!(expm(huge_2x2.view()).unwrap_err(), SolveError::OutOfRange);

        let decay_2x2 = Mat::from_rows([[-1000.0_f64, 0.0], [0.0, -1000.0]]);
        let decayed = expm(decay_2x2.view()).expect("underflow to zero is finite");
        assert_eq!(decayed, Mat::<f64>::zeros(2, 2));

        let mut ok_out = Mat::<f64>::zeros(2, 2);
        assert!(matches!(
            expm_into(
                sq.view(),
                ok_out.view_mut(),
                Executor::Seq,
                MemStack::new(&mut []),
            ),
            Err(SolveError::InsufficientScratch { .. })
        ));
    }
}
