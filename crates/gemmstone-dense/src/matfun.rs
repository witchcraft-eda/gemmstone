//! Matrix functions (`sqrtm`, `logm`, `signm`, `powm`, `powm_int`) over real and complex dense
//! matrices (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
//!
//! - [`sqrtm`] / [`SqrtmWorkspace`]: principal matrix square root via Higham's Schur–Björck–
//!   Hammarling algorithm over [`Schur`].
//! - [`logm`] / [`LogmWorkspace`]: principal matrix logarithm via Higham's Schur inverse
//!   scaling-and-squaring paired with `m`-point Gauss–Legendre `[m/m]` Padé partial fractions.
//! - [`signm`]: matrix sign function via determinantal-scaled Newton iteration with a final
//!   unscaled polish step.
//! - [`powm`] / [`powm_int`]: arbitrary real matrix powers (`exp(p * log(A))` with exact fast
//!   paths) and integer powers via binary exponentiation.
#![forbid(unsafe_code)]

use crate::equilibrate::checked_div_field;
use crate::error::SolveError;
use crate::expm::expm;
use crate::lu::{Lu, LuOptions, LuWorkspace};
use crate::mat::Mat;
use crate::spectral::schur::{Schur, SchurWorkspace};
use crate::spectral::sylvester::solve_small_complete_pivot;
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Elementary, ExecContext, Executor, Float, KernelReal, KernelScalar, Magnitude,
    MatrixView, MatrixViewMut, MemBuffer, MemStack, One, Scratch, StackReq, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req};

// Maximum number of Schur square roots in `logm` inverse scaling-and-squaring.
const LOGM_MAX_SQRT_STEPS: u32 = 64;

// Target 1-norm threshold `‖T_s - I‖_1 <= 0.15` for `m = 8` Gauss–Legendre `[8/8]` Padé.
const LOGM_THETA_GL8: f64 = 0.15;

// Maximum Newton iterations for `signm`.
const SIGNM_MAX_ITERS: usize = 100;

// Exact 8-point Gauss–Legendre quadrature nodes and weights mapped to `[0, 1]`
// (16th-order `[8/8]` diagonal Padé approximant of `ln(1 + x)`).
const GL8_NODES: [f64; 8] = [
    0.019_855_071_751_231_884,
    0.101_666_761_293_186_64,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_825,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_1,
];

const GL8_WEIGHTS: [f64; 8] = [
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_24,
    0.156_853_322_938_943_63,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_63,
    0.111_190_517_226_687_24,
    0.050_614_268_145_188_13,
];

// Exact 16-point Gauss–Legendre quadrature nodes and weights mapped to `[0, 1]`
// (32nd-order `[16/16]` fallback when `‖T_s - I‖_1 > 0.15` after `LOGM_MAX_SQRT_STEPS`).
const GL16_NODES: [f64; 16] = [
    0.005_299_532_504_175_033,
    0.027_712_488_463_383_71,
    0.067_184_398_806_084_12,
    0.122_297_795_822_498_49,
    0.191_061_877_798_678_11,
    0.270_991_611_171_386_3,
    0.359_198_224_610_370_54,
    0.452_493_745_081_181_3,
    0.547_506_254_918_818_8,
    0.640_801_775_389_629_5,
    0.729_008_388_828_613_7,
    0.808_938_122_201_321_9,
    0.877_702_204_177_501_6,
    0.932_815_601_193_915_8,
    0.972_287_511_536_616_3,
    0.994_700_467_495_825,
];

const GL16_WEIGHTS: [f64; 16] = [
    0.013_576_229_705_877_048,
    0.031_126_761_969_323_947,
    0.047_579_255_841_246_39,
    0.062_314_485_627_766_94,
    0.074_797_994_408_288_37,
    0.084_578_259_697_501_27,
    0.091_301_707_522_461_79,
    0.094_725_305_227_534_25,
    0.094_725_305_227_534_25,
    0.091_301_707_522_461_79,
    0.084_578_259_697_501_27,
    0.074_797_994_408_288_37,
    0.062_314_485_627_766_94,
    0.047_579_255_841_246_39,
    0.031_126_761_969_323_947,
    0.013_576_229_705_877_048,
];

// ============================================================================
// Matrix Square Root (`sqrtm`)
// ============================================================================

/// Scratch memory required for [`sqrtm_into`], [`SqrtmWorkspace::compute_into`], and
/// [`SqrtmWorkspace::compute`] on an `n × n` matrix.
pub fn sqrtm_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= 1 {
        return StackReq::EMPTY;
    }

    Schur::<T>::compute_scratch_req(n, exec).or(gemm_scratch_req::<T>(n, n, n, exec))
}

/// Compute the principal matrix square root `X` (`X² = mat`) of square matrix `mat` using Higham's
/// Schur–Björck–Hammarling algorithm with internally managed scratch memory on [`Executor::Seq`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// `T` is real and `mat` has a negative real eigenvalue ([`SolveError::OutOfRange`]), `mat` has a
/// singular non-diagonalizable zero-eigenvalue block (`Singular`), Schur iteration fails to
/// converge, or intermediate arithmetic overflows.
pub fn sqrtm<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();
    let mut out = Mat::<T>::try_zeros(n, n)?;
    sqrtm_into(
        mat,
        out.view_mut(),
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    Ok(out)
}

/// Compute the principal matrix square root `X` (`X² = mat`) into caller-provided `out` (`n × n`)
/// using an explicit [`Executor`] and [`Scratch`].
///
/// For repeated calls without intermediate matrix buffer reallocations, reuse a
/// [`SqrtmWorkspace`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
/// non-finite entries, `scratch` cannot satisfy [`sqrtm_scratch_req`], allocation fails, execution
/// is cancelled, `T` is real and `mat` has a negative real eigenvalue
/// ([`SolveError::OutOfRange`]), `mat` has a singular non-diagonalizable zero-eigenvalue block, or
/// Schur decomposition fails to converge.
pub fn sqrtm_into<'s, T: KernelScalar>(
    mat: MatrixView<'_, T>,
    out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<(), SolveError> {
    let mut ws = SqrtmWorkspace::<T>::new();
    ws.compute_into(mat, out, (exec, scratch.into()))
}

/// Reusable buffer storage for [`sqrtm`] combining a [`SchurWorkspace`] and dense Schur-space
/// buffers for **zero-allocation** warm calls once capacities cover `n × n`.
pub struct SqrtmWorkspace<T: KernelScalar> {
    schur: SchurWorkspace<T>,
    u: Mat<T>,
    tmp: Mat<T>,
    blocks: Vec<(usize, usize)>,
}

impl<T: KernelScalar> core::fmt::Debug for SqrtmWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SqrtmWorkspace")
            .field("capacity", &self.u.capacity())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar> Default for SqrtmWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SqrtmWorkspace<T> {
    /// Construct an empty workspace with **zero heap allocations**.
    #[inline]
    pub const fn new() -> Self {
        Self {
            schur: SchurWorkspace::new(),
            u: Mat::empty(),
            tmp: Mat::empty(),
            blocks: Vec::new(),
        }
    }

    /// Scratch memory required for [`Self::compute_into`] and [`Self::compute`] on an `n × n`
    /// matrix.
    #[inline]
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        sqrtm_scratch_req::<T>(n, exec)
    }

    /// Compute the principal matrix square root `sqrt(mat)` and return a newly allocated `n × n`
    /// matrix, reusing internal Schur and workspace buffers across calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, `ctx` has
    /// insufficient scratch or is cancelled, allocation fails, `T` is real and `mat` has a
    /// negative real eigenvalue ([`SolveError::OutOfRange`]), `mat` has a singular
    /// non-diagonalizable zero-eigenvalue block, or Schur iteration fails to converge.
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
        let stack = scratch.try_as_stack(sqrtm_scratch_req::<T>(n, exec))?;
        let mut out = Mat::<T>::try_zeros(n, n)?;
        self.compute_into_stack(mat, out.view_mut(), exec, stack)?;

        Ok(out)
    }

    /// Compute the principal matrix square root `sqrt(mat)` into `out` (`n × n`) using `ctx`,
    /// reusing all internal buffers with **zero heap allocations** on warm calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
    /// non-finite entries, `ctx` has insufficient scratch or is cancelled, buffer reservation
    /// fails, `T` is real and `mat` has a negative real eigenvalue ([`SolveError::OutOfRange`]),
    /// `mat` has a singular non-diagonalizable zero-eigenvalue block, or Schur iteration fails to
    /// converge.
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

        let stack = scratch.try_as_stack(sqrtm_scratch_req::<T>(n, exec))?;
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
            out[(0, 0)] = scalar_sqrt(mat[(0, 0)])?;
            return Ok(());
        }

        let schur = self.schur.compute(mat, (exec, &mut *stack))?;
        let q = schur.q();
        let t = schur.t();

        collect_schur_blocks(t, &mut self.blocks)?;
        self.u.try_resize_zeros(n, n)?;
        self.tmp.try_resize_zeros(n, n)?;

        sqrtm_schur_into(t, &self.blocks, &mut self.u, exec)?;

        // Reconstruct `X = Q * U * Qᴴ`.
        exec.check_cancelled()?;
        gemm(
            q,
            self.u.view(),
            self.tmp.view_mut(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        exec.check_cancelled()?;
        gemm_conj(
            self.tmp.view(),
            Conj::No,
            q.transpose(),
            Conj::Yes,
            out.reborrow(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        check_finite_result(out.as_view())?;

        Ok(())
    }
}

// ============================================================================
// Matrix Logarithm (`logm`)
// ============================================================================

/// Scratch memory required for [`logm_into`], [`LogmWorkspace::compute_into`], and
/// [`LogmWorkspace::compute`] on an `n × n` matrix.
pub fn logm_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= 1 {
        return StackReq::EMPTY;
    }

    Schur::<T>::compute_scratch_req(n, exec).or(gemm_scratch_req::<T>(n, n, n, exec))
}

/// Compute the principal matrix logarithm `X` (`exp(X) = mat`) of square matrix `mat` using
/// Higham's Schur-based inverse scaling-and-squaring with Gauss–Legendre `[m/m]` Padé partial
/// fractions on [`Executor::Seq`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// `T` is real and `mat` has an eigenvalue on `(-∞, 0]` ([`SolveError::OutOfRange`]), `T` is
/// complex and `mat` has a zero eigenvalue (`Singular`), Schur iteration fails to converge, or
/// intermediate arithmetic overflows.
pub fn logm<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();
    let mut out = Mat::<T>::try_zeros(n, n)?;
    logm_into(
        mat,
        out.view_mut(),
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    Ok(out)
}

/// Compute the principal matrix logarithm `X` (`exp(X) = mat`) into caller-provided `out`
/// (`n × n`) using an explicit [`Executor`] and [`Scratch`].
///
/// For repeated calls without intermediate matrix buffer reallocations, reuse a [`LogmWorkspace`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
/// non-finite entries, `scratch` cannot satisfy [`logm_scratch_req`], allocation fails, execution
/// is cancelled, `T` is real and `mat` has an eigenvalue on `(-∞, 0]`
/// ([`SolveError::OutOfRange`]), `T` is complex and `mat` has a zero eigenvalue (`Singular`), or
/// Schur iteration fails to converge.
pub fn logm_into<'s, T: KernelScalar>(
    mat: MatrixView<'_, T>,
    out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<(), SolveError> {
    let mut ws = LogmWorkspace::<T>::new();
    ws.compute_into(mat, out, (exec, scratch.into()))
}

/// Reusable buffer storage for [`logm`] combining a [`SchurWorkspace`] and Schur-space scaling
/// buffers for **zero-allocation** warm calls once capacities cover `n × n`.
pub struct LogmWorkspace<T: KernelScalar> {
    schur: SchurWorkspace<T>,
    t_cur: Mat<T>,
    t_next: Mat<T>,
    l: Mat<T>,
    tmp: Mat<T>,
    y_col: Vec<T>,
    blocks: Vec<(usize, usize)>,
}

impl<T: KernelScalar> core::fmt::Debug for LogmWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LogmWorkspace")
            .field("capacity", &self.l.capacity())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar> Default for LogmWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> LogmWorkspace<T> {
    /// Construct an empty workspace with **zero heap allocations**.
    #[inline]
    pub const fn new() -> Self {
        Self {
            schur: SchurWorkspace::new(),
            t_cur: Mat::empty(),
            t_next: Mat::empty(),
            l: Mat::empty(),
            tmp: Mat::empty(),
            y_col: Vec::new(),
            blocks: Vec::new(),
        }
    }

    /// Scratch memory required for [`Self::compute_into`] and [`Self::compute`] on an `n × n`
    /// matrix.
    #[inline]
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        logm_scratch_req::<T>(n, exec)
    }

    /// Compute the principal matrix logarithm `log(mat)` and return a newly allocated `n × n`
    /// matrix, reusing internal Schur and scaling buffers across calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, `ctx` has
    /// insufficient scratch or is cancelled, allocation fails, `T` is real and `mat` has an
    /// eigenvalue on `(-∞, 0]` ([`SolveError::OutOfRange`]), `T` is complex and `mat` has a zero
    /// eigenvalue (`Singular`), or Schur iteration fails to converge.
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
        let stack = scratch.try_as_stack(logm_scratch_req::<T>(n, exec))?;
        let mut out = Mat::<T>::try_zeros(n, n)?;
        self.compute_into_stack(mat, out.view_mut(), exec, stack)?;

        Ok(out)
    }

    /// Compute the principal matrix logarithm `log(mat)` into `out` (`n × n`) using `ctx`, reusing
    /// all internal buffers with **zero heap allocations** on warm calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
    /// non-finite entries, `ctx` has insufficient scratch or is cancelled, buffer reservation
    /// fails, `T` is real and `mat` has an eigenvalue on `(-∞, 0]` ([`SolveError::OutOfRange`]),
    /// `T` is complex and `mat` has a zero eigenvalue (`Singular`), or Schur iteration fails to
    /// converge.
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

        let stack = scratch.try_as_stack(logm_scratch_req::<T>(n, exec))?;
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
            out[(0, 0)] = scalar_ln(mat[(0, 0)])?;
            return Ok(());
        }

        let schur = self.schur.compute(mat, (exec, &mut *stack))?;
        let q = schur.q();
        let t_orig = schur.t();

        collect_schur_blocks(t_orig, &mut self.blocks)?;
        validate_logm_schur_blocks(t_orig, &self.blocks)?;

        self.t_cur.try_resize_and_copy_from(t_orig)?;
        self.t_next.try_resize_zeros(n, n)?;
        self.l.try_resize_zeros(n, n)?;
        self.tmp.try_resize_zeros(n, n)?;
        crate::owned::reserve(&mut self.y_col, n)?;
        self.y_col.clear();
        self.y_col.resize(n, T::ZERO);

        // Inverse scaling-and-squaring: repeatedly take Schur square roots until
        // `‖T_s - I‖_1 <= LOGM_THETA_GL8`.
        let mut s = 0u32;
        let mut diff_norm = norm_1_minus_identity(self.t_cur.view())?;

        while diff_norm.to_f64() > LOGM_THETA_GL8 && s < LOGM_MAX_SQRT_STEPS {
            exec.check_cancelled()?;
            sqrtm_schur_into(self.t_cur.view(), &self.blocks, &mut self.t_next, exec)?;
            core::mem::swap(&mut self.t_cur, &mut self.t_next);
            s += 1;
            diff_norm = norm_1_minus_identity(self.t_cur.view())?;
        }

        // Form `X = T_s - I` inside `self.t_cur`, replacing `1 × 1` and `2 × 2` diagonal blocks
        // with cancellation-free `exp_m1(2^{-s} log(T_0))` values when `s > 0`.
        for i in 0..n {
            self.t_cur[(i, i)] -= T::ONE;
        }
        if s > 0 {
            refine_logm_shifted_diag_blocks(t_orig, &self.blocks, s, &mut self.t_cur)?;
        }

        // Evaluate `r_m(X) = sum_{j=1}^m w_j (I + t_j X)^{-1} X` directly over the quasi-triangular
        // block structure into `self.l`.
        let (nodes, weights): (&[f64], &[f64]) = if diff_norm.to_f64() <= LOGM_THETA_GL8 {
            (&GL8_NODES, &GL8_WEIGHTS)
        } else {
            (&GL16_NODES, &GL16_WEIGHTS)
        };

        eval_gauss_legendre_log_pade(
            self.t_cur.view(),
            &self.blocks,
            nodes,
            weights,
            &mut self.y_col,
            &mut self.l,
            exec,
        )?;

        // Rescale `L <- 2^s * r_m(X)` on the upper block triangle.
        if s > 0 {
            let scale_up = pow2_pos::<T::Real>(s);
            for j in 0..n {
                for i in 0..n {
                    let v = self.l[(i, j)].scale(scale_up);
                    if !v.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    self.l[(i, j)] = v;
                }
            }
        }

        // Overwrite exact `1 × 1` and `2 × 2` diagonal blocks of `L` from original `T`.
        overwrite_logm_diag_blocks(t_orig, &self.blocks, &mut self.l)?;

        // Reconstruct `log(A) = Q * L * Qᴴ`.
        exec.check_cancelled()?;
        gemm(
            q,
            self.l.view(),
            self.tmp.view_mut(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        exec.check_cancelled()?;
        gemm_conj(
            self.tmp.view(),
            Conj::No,
            q.transpose(),
            Conj::Yes,
            out.reborrow(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        check_finite_result(out.as_view())?;

        Ok(())
    }
}

// ============================================================================
// Matrix Sign Function (`signm`)
// ============================================================================

/// Scratch memory required for [`signm_into`] on an `n × n` matrix.
pub fn signm_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= 1 {
        return StackReq::EMPTY;
    }

    Lu::<T>::factor_scratch_req(n, exec).or(Lu::<T>::solve_scratch_req_for(n, n, exec))
}

/// Compute the matrix sign function `S = sign(mat)` (`S² = I`, `mat * S = S * mat`) via
/// determinantal-scaled Newton iteration with internally managed scratch memory on
/// [`Executor::Seq`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// `mat` is singular or encounters a singular Newton iterate (`Singular`), iteration does not
/// converge (for example when eigenvalues lie on the imaginary axis,
/// [`SolveError::ConvergenceFailure`]), or intermediate arithmetic overflows
/// ([`SolveError::OutOfRange`]).
pub fn signm<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();
    let mut out = Mat::<T>::try_zeros(n, n)?;
    signm_into(
        mat,
        out.view_mut(),
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    Ok(out)
}

/// Compute the matrix sign function `S = sign(mat)` into caller-provided `out` (`n × n`) using an
/// explicit [`Executor`] and [`Scratch`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
/// non-finite entries, `scratch` cannot satisfy [`signm_scratch_req`], allocation fails, execution
/// is cancelled, `mat` or a Newton iterate is singular (`Singular`), iteration fails to converge
/// ([`SolveError::ConvergenceFailure`]), or intermediate arithmetic overflows
/// ([`SolveError::OutOfRange`]).
pub fn signm_into<'s, T: KernelScalar>(
    mat: MatrixView<'_, T>,
    mut out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<(), SolveError> {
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

    let mut scratch = scratch.into();
    let stack = scratch.try_as_stack(signm_scratch_req::<T>(n, exec))?;

    if n == 0 {
        return Ok(());
    }

    if n == 1 {
        let val = mat[(0, 0)];
        if !val.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let re = val.real();
        if re > T::Real::ZERO {
            out[(0, 0)] = T::ONE;
            return Ok(());
        }
        if re < T::Real::ZERO {
            out[(0, 0)] = -T::ONE;
            return Ok(());
        }
        if val == T::ZERO {
            return Err(SolveError::singular(0));
        }

        return Err(SolveError::ConvergenceFailure);
    }

    crate::owned::check_finite(mat)?;

    let mut x = Mat::<T>::try_from_view(mat)?;
    let mut x_inv = Mat::<T>::try_zeros(n, n)?;
    let mut lu_ws = LuWorkspace::<T>::new();

    let half = T::Real::from_f64(0.5);
    let disable_scale_tol = if T::Real::IS_F32 {
        5.0e-2_f64
    } else {
        1.0e-2_f64
    };
    let quad_tol = T::Real::EPSILON.sqrt().to_f64();
    let mut use_scaling = true;
    let mut converged = false;

    for _ in 0..SIGNM_MAX_ITERS {
        exec.check_cancelled()?;

        let lu = lu_ws.factor_with(
            x.view(),
            LuOptions::default().equilibrate(true),
            (exec, &mut *stack),
        )?;

        let gamma = if use_scaling {
            determinantal_scale(lu)?
        } else {
            T::Real::ONE
        };

        lu.inverse_into(x_inv.view_mut(), exec, &mut *stack)?;

        let inv_gamma = KernelScalar::div_fast(T::Real::ONE, gamma);
        let c_x = half * gamma;
        let c_inv = half * inv_gamma;

        if !c_x.is_finite() || !c_inv.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let mut diff_norm1 = T::Real::ZERO;
        let mut next_norm1 = T::Real::ZERO;

        for j in 0..n {
            let mut col_diff = T::Real::ZERO;
            let mut col_next = T::Real::ZERO;

            for i in 0..n {
                let old_v = x[(i, j)];
                let new_v = old_v.scale(c_x) + x_inv[(i, j)].scale(c_inv);

                if !new_v.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                x[(i, j)] = new_v;
                col_diff += (new_v - old_v).abs();
                col_next += new_v.abs();
            }

            if col_diff > diff_norm1 {
                diff_norm1 = col_diff;
            }
            if col_next > next_norm1 {
                next_norm1 = col_next;
            }
        }

        if next_norm1 == T::Real::ZERO || !diff_norm1.is_finite() || !next_norm1.is_finite() {
            return Err(SolveError::ConvergenceFailure);
        }

        let rel_diff = KernelScalar::div_fast(diff_norm1, next_norm1).to_f64();

        if rel_diff <= disable_scale_tol {
            use_scaling = false;
        }

        if rel_diff <= quad_tol && !use_scaling {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(SolveError::ConvergenceFailure);
    }

    // One final unscaled Newton polish step: `X <- 0.5 * (X + X^{-1})`.
    exec.check_cancelled()?;
    let lu = lu_ws.factor_with(
        x.view(),
        LuOptions::default().equilibrate(true),
        (exec, &mut *stack),
    )?;
    lu.inverse_into(x_inv.view_mut(), exec, &mut *stack)?;

    let mut polish_diff1 = T::Real::ZERO;
    let mut polish_norm1 = T::Real::ZERO;

    for j in 0..n {
        let mut col_diff = T::Real::ZERO;
        let mut col_norm = T::Real::ZERO;

        for i in 0..n {
            let old_v = x[(i, j)];
            let new_v = (old_v + x_inv[(i, j)]).scale(half);

            if !new_v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x[(i, j)] = new_v;
            col_diff += (new_v - old_v).abs();
            col_norm += new_v.abs();
        }

        if col_diff > polish_diff1 {
            polish_diff1 = col_diff;
        }
        if col_norm > polish_norm1 {
            polish_norm1 = col_norm;
        }
    }

    if polish_norm1 == T::Real::ZERO
        || !polish_diff1.is_finite()
        || !polish_norm1.is_finite()
        || KernelScalar::div_fast(polish_diff1, polish_norm1).to_f64() > 0.1
    {
        return Err(SolveError::ConvergenceFailure);
    }

    out.copy_from(x.view())?;

    Ok(())
}

// ============================================================================
// Matrix Powers (`powm_int` and `powm`)
// ============================================================================

/// Compute the integer matrix power `mat^exp` via binary exponentiation (using [`Lu::inverse`]
/// for negative exponents).
///
/// For `exp == 0`, returns the `n × n` identity matrix after validating that `mat` is square and
/// finite.
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// `exp < 0` and `mat` is singular (`Singular`), or intermediate products overflow
/// ([`SolveError::OutOfRange`]).
pub fn powm_int<T: KernelScalar>(mat: MatrixView<'_, T>, exp: i64) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    crate::owned::check_finite(mat)?;

    let n = mat.nrows();
    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    if exp == 0 {
        return Ok(Mat::try_identity(n)?);
    }

    if exp == 1 {
        return Ok(Mat::try_from_view(mat)?);
    }

    if exp == -1 {
        let lu = Lu::new(mat)?;
        return lu.inverse();
    }

    let mut base = if exp > 0 {
        Mat::try_from_view(mat)?
    } else {
        Lu::new(mat)?.inverse()?
    };

    let mut result = Mat::<T>::try_zeros(n, n)?;
    let mut tmp = Mat::<T>::try_zeros(n, n)?;
    let mut buf = MemBuffer::new(gemm_scratch_req::<T>(n, n, n, Executor::Seq));
    let stack = MemStack::new(&mut buf);

    let mut power = exp.unsigned_abs();
    let mut has_result = false;

    while power > 0 {
        if (power & 1) == 1 {
            if !has_result {
                result.view_mut().copy_from(base.view())?;
                has_result = true;
            } else {
                gemm(
                    result.view(),
                    base.view(),
                    tmp.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    Executor::Seq,
                    stack,
                )?;
                check_finite_result(tmp.view())?;
                core::mem::swap(&mut result, &mut tmp);
            }
        }

        power >>= 1;

        if power > 0 {
            gemm(
                base.view(),
                base.view(),
                tmp.view_mut(),
                Accum::Replace,
                T::ONE,
                Executor::Seq,
                stack,
            )?;
            check_finite_result(tmp.view())?;
            core::mem::swap(&mut base, &mut tmp);
        }
    }

    Ok(result)
}

/// Compute the principal real matrix power `mat^p` for an arbitrary finite real exponent `p`.
///
/// Uses direct fast paths for `p ∈ {0, 1, 2, 0.5, -0.5}` and small exact integer exponents via
/// [`powm_int`] and [`sqrtm`], and evaluates general real exponents via `expm(p * logm(mat))`.
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `mat` or `p` is non-finite, allocation fails,
/// the required [`powm_int`], [`sqrtm`], [`logm`], or [`expm`] evaluation fails (for example,
/// negative real eigenvalues on real non-integer powers or singular negative powers), or the
/// result overflows ([`SolveError::OutOfRange`]).
pub fn powm<T: KernelScalar>(mat: MatrixView<'_, T>, p: T::Real) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if !p.is_finite() {
        return Err(SolveError::NonFinite);
    }

    crate::owned::check_finite(mat)?;

    let n = mat.nrows();
    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    if p == T::Real::ZERO {
        return Ok(Mat::try_identity(n)?);
    }

    if p == T::Real::ONE {
        return Ok(Mat::try_from_view(mat)?);
    }

    let two = T::Real::from_f64(2.0);
    if p == two {
        return powm_int(mat, 2);
    }

    let half = T::Real::from_f64(0.5);
    if p == half {
        return sqrtm(mat);
    }

    if p == -half {
        let root = sqrtm(mat)?;
        return Lu::new(root.view())?.inverse();
    }

    // Exact small integer fast path (`|p| <= 2^20`, exact in both `f32` and `f64`).
    if p.fract() == T::Real::ZERO && p.abs().to_f64() <= 1_048_576.0 {
        return powm_int(mat, p.to_f64() as i64);
    }

    // General real power: `A^p = exp(p * log(A))`.
    let mut scaled_log = logm(mat)?;

    for j in 0..n {
        for i in 0..n {
            let v = scaled_log[(i, j)].scale(p);
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            scaled_log[(i, j)] = v;
        }
    }

    expm(scaled_log.view())
}

// ============================================================================
// Internal Schur & Scalar Helpers
// ============================================================================

fn collect_schur_blocks<T: KernelScalar>(
    t: MatrixView<'_, T>,
    blocks: &mut Vec<(usize, usize)>,
) -> Result<(), SolveError> {
    let n = t.nrows();
    crate::owned::reserve(blocks, n)?;
    blocks.clear();

    let mut i = 0usize;
    while i < n {
        if T::IS_REAL && i + 1 < n && t[(i + 1, i)] != T::ZERO {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }

    Ok(())
}

#[inline]
fn scalar_sqrt<T: KernelScalar>(val: T) -> Result<T, SolveError> {
    if !val.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if T::IS_REAL {
        let re = val.real();
        if re < T::Real::ZERO {
            return Err(SolveError::OutOfRange);
        }
        return Ok(T::from_real(re.sqrt()));
    }

    Ok(complex_principal_sqrt(val))
}

#[inline]
fn complex_principal_sqrt<T: KernelScalar>(z: T) -> T {
    let re = z.real();
    let im = z.imag();

    if re == T::Real::ZERO && im == T::Real::ZERO {
        return T::ZERO;
    }

    let r = re.hypot(im);
    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);

    if re >= T::Real::ZERO {
        let u = ((r + re) * half).sqrt();
        let v = if u == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im, two * u)
        };
        T::from_real_imag(u, v)
    } else {
        let v_mag = ((r - re) * half).sqrt();
        // On the negative real branch cut (`im == ±0.0`), choose `+i * sqrt(|re|)`.
        let v = if im < T::Real::ZERO { -v_mag } else { v_mag };
        let u = if v_mag == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), two * v_mag)
        };
        T::from_real_imag(u, v)
    }
}

#[inline]
fn scalar_ln<T: KernelScalar>(val: T) -> Result<T, SolveError> {
    if !val.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if T::IS_REAL {
        let re = val.real();
        if re <= T::Real::ZERO {
            return Err(SolveError::OutOfRange);
        }
        let res = re.ln();
        if !res.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        return Ok(T::from_real(res));
    }

    scalar_complex_ln(val, 0)
}

#[inline]
fn scalar_complex_ln<T: KernelScalar>(z: T, idx: usize) -> Result<T, SolveError> {
    let re = z.real();
    let im = z.imag();

    if re == T::Real::ZERO && im == T::Real::ZERO {
        return Err(SolveError::singular(idx));
    }

    let r = re.hypot(im);
    let ln_r = r.ln();
    // Principal branch `(-pi, pi]`: negative real axis (`im == ±0.0, re < 0`) maps to `+pi`.
    let theta = if im == T::Real::ZERO {
        if re < T::Real::ZERO {
            T::Real::PI
        } else {
            T::Real::ZERO
        }
    } else {
        im.atan2(re)
    };

    if !ln_r.is_finite() || !theta.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok(T::from_real_imag(ln_r, theta))
}

fn sqrtm_real_2x2_block<T: KernelScalar>(
    t: MatrixView<'_, T>,
    i: usize,
    u: &mut Mat<T>,
) -> Result<(), SolveError> {
    let a = t[(i, i)].real();
    let b = t[(i, i + 1)].real();
    let c = t[(i + 1, i)].real();
    let d = t[(i + 1, i + 1)].real();

    let theta = a.midpoint(d);
    let diff = a.midpoint(-d);
    let neg_disc = -(diff * diff + b * c);

    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);

    let alpha = if neg_disc > T::Real::ZERO {
        let mu = neg_disc.sqrt();
        let r = theta.hypot(mu);
        if theta >= T::Real::ZERO {
            ((r + theta) * half).sqrt()
        } else {
            let denom = two * ((r - theta) * half).sqrt();
            KernelScalar::div_fast(mu, denom)
        }
    } else if theta > T::Real::ZERO && diff == T::Real::ZERO {
        // Extreme underflow of `b * c` during repeated `logm` square roots.
        theta.sqrt()
    } else {
        return Err(SolveError::OutOfRange);
    };

    if alpha == T::Real::ZERO || !alpha.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let two_alpha = two * alpha;
    let diff_term = if diff == T::Real::ZERO {
        T::Real::ZERO
    } else {
        KernelScalar::div_fast(diff, two_alpha)
    };
    let u00 = alpha + diff_term;
    let u11 = alpha - diff_term;
    let u01 = KernelScalar::div_fast(b, two_alpha);
    let u10 = KernelScalar::div_fast(c, two_alpha);

    if !u00.is_finite() || !u11.is_finite() || !u01.is_finite() || !u10.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    u[(i, i)] = T::from_real(u00);
    u[(i, i + 1)] = T::from_real(u01);
    u[(i + 1, i)] = T::from_real(u10);
    u[(i + 1, i + 1)] = T::from_real(u11);

    Ok(())
}

/// Higham's Schur–Björck–Hammarling algorithm computing quasi-upper-triangular `U` (`U² = T`)
/// directly in Schur form.
fn sqrtm_schur_into<T: KernelScalar>(
    t: MatrixView<'_, T>,
    blocks: &[(usize, usize)],
    u: &mut Mat<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = t.nrows();

    for j in 0..n {
        for i in 0..n {
            u[(i, j)] = T::ZERO;
        }
    }

    let mut t_max = T::Real::ZERO;
    for j in 0..n {
        for i in 0..n {
            let v = t[(i, j)].abs();
            if v > t_max {
                t_max = v;
            }
        }
    }

    if t_max == T::Real::ZERO {
        return Ok(());
    }

    // 1. Diagonal blocks `U_ii = T_ii^{1/2}`.
    for &(i, sz) in blocks {
        if sz == 1 {
            u[(i, i)] = scalar_sqrt(t[(i, i)])?;
        } else {
            sqrtm_real_2x2_block(t, i, u)?;
        }
    }

    // 2. Strictly upper block-triangular recursion:
    //    `U_rr U_rs + U_rs U_ss = T_rs - sum_{k=ir+nr..is} U[ir.., k] U[k, is..]`.
    let zero_rhs_tol = T::Real::EPSILON * t_max;
    let p = blocks.len();

    for s in 1..p {
        exec.check_cancelled()?;
        let (is, ns) = blocks[s];

        for r in (0..s).rev() {
            let (ir, nr) = blocks[r];

            if nr == 1 && ns == 1 {
                let mut rhs = t[(ir, is)];
                for k in (ir + 1)..is {
                    rhs = Arithmetic::mul_add(-u[(ir, k)], u[(k, is)], rhs);
                }

                let denom = u[(ir, ir)] + u[(is, is)];
                if denom == T::ZERO {
                    if rhs.abs() <= zero_rhs_tol {
                        u[(ir, is)] = T::ZERO;
                    } else {
                        return Err(SolveError::singular(ir));
                    }
                } else {
                    u[(ir, is)] = checked_div_field(rhs, denom)?;
                }

                continue;
            }

            let d = nr * ns;
            let mut rhs = [T::ZERO; 4];

            for q_off in 0..ns {
                for p_off in 0..nr {
                    let mut val = t[(ir + p_off, is + q_off)];
                    for k in (ir + nr)..is {
                        val = Arithmetic::mul_add(-u[(ir + p_off, k)], u[(k, is + q_off)], val);
                    }
                    rhs[q_off * nr + p_off] = val;
                }
            }

            let mut sys = [[T::ZERO; 4]; 4];
            for q_off in 0..ns {
                for p_off in 0..nr {
                    let row_idx = q_off * nr + p_off;
                    for a in 0..nr {
                        sys[row_idx][q_off * nr + a] += u[(ir + p_off, ir + a)];
                    }
                    for b in 0..ns {
                        sys[row_idx][b * nr + p_off] += u[(is + b, is + q_off)];
                    }
                }
            }

            let sol = solve_small_complete_pivot(sys, rhs, d, T::Real::ZERO)?;
            for q_off in 0..ns {
                for p_off in 0..nr {
                    u[(ir + p_off, is + q_off)] = sol[q_off * nr + p_off];
                }
            }
        }
    }

    Ok(())
}

fn validate_logm_schur_blocks<T: KernelScalar>(
    t: MatrixView<'_, T>,
    blocks: &[(usize, usize)],
) -> Result<(), SolveError> {
    for &(i, sz) in blocks {
        if sz == 1 {
            if T::IS_REAL {
                if t[(i, i)].real() <= T::Real::ZERO {
                    return Err(SolveError::OutOfRange);
                }
            } else if t[(i, i)] == T::ZERO {
                return Err(SolveError::singular(i));
            }
        } else {
            let a = t[(i, i)].real();
            let b = t[(i, i + 1)].real();
            let c = t[(i + 1, i)].real();
            let d = t[(i + 1, i + 1)].real();
            let re = a.midpoint(d);
            let diff = a.midpoint(-d);
            let neg_disc = -(diff * diff + b * c);

            if neg_disc <= T::Real::ZERO {
                let root = (-neg_disc).sqrt();
                if re + root <= T::Real::ZERO || re - root <= T::Real::ZERO {
                    return Err(SolveError::OutOfRange);
                }
            } else {
                let mu = neg_disc.sqrt();
                let r = re.hypot(mu);
                if r == T::Real::ZERO || !r.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
            }
        }
    }

    Ok(())
}

fn norm_1_minus_identity<T: KernelScalar>(t: MatrixView<'_, T>) -> Result<T::Real, SolveError> {
    let n = t.nrows();
    let mut max_col = T::Real::ZERO;

    for j in 0..n {
        let mut sum = T::Real::ZERO;
        for i in 0..n {
            let entry = if i == j {
                t[(i, j)] - T::ONE
            } else {
                t[(i, j)]
            };
            let mag = entry.abs();
            if !mag.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            sum += mag;
        }
        if !sum.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        if sum > max_col {
            max_col = sum;
        }
    }

    Ok(max_col)
}

/// Replace `1 × 1` and `2 × 2` diagonal blocks of `X = T_s - I` with cancellation-free values
/// computed directly from `2^{-s} log(T_0)` via `exp_m1` and `sin`.
fn refine_logm_shifted_diag_blocks<T: KernelScalar>(
    t_orig: MatrixView<'_, T>,
    blocks: &[(usize, usize)],
    s: u32,
    x: &mut Mat<T>,
) -> Result<(), SolveError> {
    let scale_down = pow2_neg::<T::Real>(s);
    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);

    for &(i, sz) in blocks {
        if sz == 1 {
            if T::IS_REAL {
                let u = t_orig[(i, i)].real().ln() * scale_down;
                x[(i, i)] = T::from_real(u.exp_m1());
            } else {
                let ln_z = scalar_complex_ln(t_orig[(i, i)], i)?;
                let u = ln_z.real() * scale_down;
                let v = ln_z.imag() * scale_down;
                let eu = u.exp();
                let sin_half = (v * half).sin();
                let sin_v = v.sin();
                let re = u.exp_m1() - (two * eu) * (sin_half * sin_half);
                let im = eu * sin_v;
                x[(i, i)] = T::from_real_imag(re, im);
            }
        } else {
            let a = t_orig[(i, i)].real();
            let b = t_orig[(i, i + 1)].real();
            let c = t_orig[(i + 1, i)].real();
            let d = t_orig[(i + 1, i + 1)].real();
            let re0 = a.midpoint(d);
            let diff0 = a.midpoint(-d);
            let neg_disc = -(diff0 * diff0 + b * c);

            if neg_disc > T::Real::ZERO {
                let mu0 = neg_disc.sqrt();
                let r0 = re0.hypot(mu0);
                let theta0 = mu0.atan2(re0);
                let u = r0.ln() * scale_down;
                let v = theta0 * scale_down;
                let eu = u.exp();
                let sin_half = (v * half).sin();
                let sin_v = v.sin();
                let diag_x = u.exp_m1() - (two * eu) * (sin_half * sin_half);
                let off_factor = KernelScalar::div_fast(eu * sin_v, mu0);

                if diag_x.is_finite() && off_factor.is_finite() {
                    x[(i, i)] = T::from_real(diag_x + diff0 * off_factor);
                    x[(i + 1, i + 1)] = T::from_real(diag_x - diff0 * off_factor);
                    x[(i, i + 1)] = T::from_real(b * off_factor);
                    x[(i + 1, i)] = T::from_real(c * off_factor);
                }
            }
        }
    }

    Ok(())
}

/// Evaluate `L = sum_{j=0}^{m-1} w_j (I + t_j X)^{-1} X` directly over the quasi-upper-triangular
/// block structure of `X` using a single reusable length-`n` column buffer `y_col`.
fn eval_gauss_legendre_log_pade<T: KernelScalar>(
    x: MatrixView<'_, T>,
    blocks: &[(usize, usize)],
    nodes: &[f64],
    weights: &[f64],
    y_col: &mut [T],
    l: &mut Mat<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = x.nrows();

    for j in 0..n {
        for i in 0..n {
            l[(i, j)] = T::ZERO;
        }
    }

    for (&t_f64, &w_f64) in nodes.iter().zip(weights.iter()) {
        exec.check_cancelled()?;
        let tj = T::Real::from_f64(t_f64);
        let wj = T::Real::from_f64(w_f64);

        for (b_s, &(is, ns)) in blocks.iter().enumerate() {
            let col_end = is + ns;

            for c in is..col_end {
                for &(ir, nr) in blocks[..=b_s].iter().rev() {
                    if nr == 1 {
                        let mut sum = T::ZERO;
                        for (k, &yk) in y_col.iter().enumerate().take(col_end).skip(ir + 1) {
                            sum = Arithmetic::mul_add(x[(ir, k)], yk, sum);
                        }

                        let rhs = x[(ir, c)] - sum.scale(tj);
                        let diag = T::ONE + x[(ir, ir)].scale(tj);
                        y_col[ir] = checked_div_field(rhs, diag)?;
                    } else {
                        let mut sum0 = T::ZERO;
                        let mut sum1 = T::ZERO;
                        for (k, &yk) in y_col.iter().enumerate().take(col_end).skip(ir + 2) {
                            sum0 = Arithmetic::mul_add(x[(ir, k)], yk, sum0);
                            sum1 = Arithmetic::mul_add(x[(ir + 1, k)], yk, sum1);
                        }

                        let rhs = [x[(ir, c)] - sum0.scale(tj), x[(ir + 1, c)] - sum1.scale(tj)];
                        let sys = [
                            [T::ONE + x[(ir, ir)].scale(tj), x[(ir, ir + 1)].scale(tj)],
                            [
                                x[(ir + 1, ir)].scale(tj),
                                T::ONE + x[(ir + 1, ir + 1)].scale(tj),
                            ],
                        ];
                        let sol = solve_small_complete_pivot(sys, rhs, 2, T::Real::ZERO)?;
                        y_col[ir] = sol[0];
                        y_col[ir + 1] = sol[1];
                    }
                }

                for (r, &yr) in y_col.iter().enumerate().take(col_end) {
                    l[(r, c)] += yr.scale(wj);
                }
            }
        }
    }

    Ok(())
}

/// Overwrite exact `1 × 1` and real `2 × 2` diagonal blocks of `L` from original Schur matrix `T`.
fn overwrite_logm_diag_blocks<T: KernelScalar>(
    t_orig: MatrixView<'_, T>,
    blocks: &[(usize, usize)],
    l: &mut Mat<T>,
) -> Result<(), SolveError> {
    for &(i, sz) in blocks {
        if sz == 1 {
            l[(i, i)] = if T::IS_REAL {
                let val = t_orig[(i, i)].real().ln();
                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                T::from_real(val)
            } else {
                scalar_complex_ln(t_orig[(i, i)], i)?
            };
        } else {
            let a = t_orig[(i, i)].real();
            let b = t_orig[(i, i + 1)].real();
            let c = t_orig[(i + 1, i)].real();
            let d = t_orig[(i + 1, i + 1)].real();
            let re = a.midpoint(d);
            let diff = a.midpoint(-d);
            let neg_disc = -(diff * diff + b * c);

            if neg_disc <= T::Real::ZERO {
                return Err(SolveError::OutOfRange);
            }

            let mu = neg_disc.sqrt();
            let r = re.hypot(mu);
            let ln_r = r.ln();
            let theta = mu.atan2(re);
            let factor = KernelScalar::div_fast(theta, mu);

            let l00 = ln_r + diff * factor;
            let l11 = ln_r - diff * factor;
            let l01 = b * factor;
            let l10 = c * factor;

            if !l00.is_finite() || !l11.is_finite() || !l01.is_finite() || !l10.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            l[(i, i)] = T::from_real(l00);
            l[(i, i + 1)] = T::from_real(l01);
            l[(i + 1, i)] = T::from_real(l10);
            l[(i + 1, i + 1)] = T::from_real(l11);
        }
    }

    Ok(())
}

/// Overflow-safe determinantal scaling `γ = |det(X)|^{-1/n} = exp(-mean(ln|U_ii| + ln d_r + ln d_c))`
/// extracted from an [`Lu`] factorization.
fn determinantal_scale<T: KernelScalar>(lu: &Lu<T>) -> Result<T::Real, SolveError> {
    let n = lu.nrows();
    if n == 0 {
        return Ok(T::Real::ONE);
    }

    let factors = lu.factors();
    let eq = lu.equilibration();
    let mut sum_ln = 0.0_f64;

    for i in 0..n {
        let u_abs = factors[(i, i)].abs().to_f64();
        if u_abs == 0.0 || !u_abs.is_finite() {
            return Err(SolveError::singular(i));
        }

        sum_ln += <f64 as Elementary>::ln(u_abs);

        if let Some(scales) = eq {
            let dr = scales.row_scales[i].to_f64();
            let dc = scales.col_scales[i].to_f64();
            if dr > 0.0 && dr.is_finite() {
                sum_ln += <f64 as Elementary>::ln(dr);
            }
            if dc > 0.0 && dc.is_finite() {
                sum_ln += <f64 as Elementary>::ln(dc);
            }
        }
    }

    let mean_ln = sum_ln / (n as f64);
    let max_exp = if T::Real::IS_F32 { 60.0_f64 } else { 500.0_f64 };
    let clamped = (-mean_ln).clamp(-max_exp, max_exp);
    let gamma = T::Real::from_f64(<f64 as Elementary>::exp(clamped));

    if gamma > T::Real::ZERO && gamma.is_finite() {
        Ok(gamma)
    } else {
        Ok(T::Real::ONE)
    }
}

#[inline]
fn pow2_neg<R: KernelReal>(s: u32) -> R {
    debug_assert!(if R::IS_F32 { s <= 126 } else { s <= 1022 });
    let biased = u64::from(1023_u32 - s);
    R::from_f64(f64::from_bits(biased << 52))
}

#[inline]
fn pow2_pos<R: KernelReal>(s: u32) -> R {
    debug_assert!(if R::IS_F32 { s <= 127 } else { s <= 1023 });
    let biased = u64::from(1023_u32 + s);
    R::from_f64(f64::from_bits(biased << 52))
}

fn check_finite_result<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<(), SolveError> {
    for &val in mat.iter() {
        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expm::expm;
    use gemmstone_core::{Complex, NumericError, SolveWorkspace};

    fn mat_mul<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
        let (m, k) = a.shape();
        let (kb, n) = b.shape();
        assert_eq!(k, kb);

        Mat::from_fn(m, n, |r, c| {
            let mut sum = T::ZERO;
            for l in 0..k {
                sum = Arithmetic::mul_add(a[(r, l)], b[(l, c)], sum);
            }
            sum
        })
    }

    fn rel_err_fro<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> f64 {
        let diff = Mat::from_fn(a.nrows(), a.ncols(), |r, c| a[(r, c)] - b[(r, c)]);
        let denom = b.norm_frobenius().to_f64().max(1.0);
        diff.norm_frobenius().to_f64() / denom
    }

    #[test]
    fn sqrtm_spd_complex_eigs_non_normal_and_all_four_types() {
        // Real SPD.
        let spd = Mat::from_rows([[4.0_f64, 1.0, 0.5], [1.0, 5.0, 1.5], [0.5, 1.5, 6.0]]);

        let s_spd = sqrtm(spd.view()).expect("SPD sqrtm");
        let sq_spd = mat_mul(&s_spd, &s_spd);

        assert!(rel_err_fro(&sq_spd, &spd) < 1e-13);

        // Real matrix with complex-conjugate eigenvalues (2×2 Schur block).
        let rot_scale = Mat::from_rows([
            [1.0_f64, -3.0, 0.4, -0.2],
            [3.0, 1.0, -0.5, 0.7],
            [0.0, 0.0, -1.0, -4.0],
            [0.0, 0.0, 4.0, -1.0],
        ]);

        let s_rot = sqrtm(rot_scale.view()).expect("2x2 Schur block sqrtm");
        let sq_rot = mat_mul(&s_rot, &s_rot);

        assert!(rel_err_fro(&sq_rot, &rot_scale) < 1e-13);

        // Non-normal upper triangular matrix.
        let non_normal = Mat::from_rows([[4.0_f64, 5.0, -3.0], [0.0, 4.0, 6.0], [0.0, 0.0, 9.0]]);

        let s_nn = sqrtm(non_normal.view()).expect("non-normal sqrtm");
        let sq_nn = mat_mul(&s_nn, &s_nn);

        assert!(rel_err_fro(&sq_nn, &non_normal) < 1e-13);

        // f32 with 2×2 real Schur block.
        let a32 = Mat::from_rows([[0.5_f32, -2.0, 0.3], [2.0, 0.5, -0.4], [0.0, 0.0, 3.0]]);

        let s32 = sqrtm(a32.view()).expect("f32 sqrtm");
        let sq32 = mat_mul(&s32, &s32);

        assert!(rel_err_fro(&sq32, &a32) < 5e-6);

        // Complex<f64> including a negative real eigenvalue on the principal branch cut.
        let ac64 = Mat::from_rows([
            [Complex::new(-4.0_f64, 0.0), Complex::new(1.0, -2.0)],
            [Complex::new(0.0, 0.0), Complex::new(3.0, 4.0)],
        ]);

        let sc64 = sqrtm(ac64.view()).expect("Complex64 sqrtm");
        let sqc64 = mat_mul(&sc64, &sc64);

        assert!(rel_err_fro(&sqc64, &ac64) < 1e-13);
        assert!((sc64[(0, 0)] - Complex::new(0.0, 2.0)).abs() < 1e-13);

        // Complex<f32>.
        let ac32 = Mat::from_rows([
            [Complex::new(1.0_f32, 2.0), Complex::new(-0.5, 1.0)],
            [Complex::new(0.4, -0.3), Complex::new(-2.0, 1.5)],
        ]);

        let sc32 = sqrtm(ac32.view()).expect("Complex32 sqrtm");
        let sqc32 = mat_mul(&sc32, &sc32);

        assert!(rel_err_fro(&sqc32, &ac32) < 5e-6);
    }

    #[test]
    fn sqrtm_workspace_reuse_and_error_cases() {
        let req = sqrtm_scratch_req::<f64>(3, Executor::Seq);
        let mut ctx = SolveWorkspace::prepared(Executor::Seq, req).expect("prepared scratch");
        let mut ws = SqrtmWorkspace::<f64>::new();
        let mut out = Mat::<f64>::zeros(3, 3);

        let a1 = Mat::from_rows([[2.0_f64, -1.0, 0.5], [1.0, 2.0, -0.25], [0.0, 0.25, 3.0]]);
        let a2 = Mat::from_rows([[5.0_f64, 0.5, -1.0], [-0.5, 4.0, 0.75], [0.2, -0.3, 6.0]]);

        ws.compute_into(a1.view(), out.view_mut(), &mut ctx)
            .expect("first sqrtm");
        assert!(rel_err_fro(&mat_mul(&out, &out), &a1) < 1e-13);

        ws.compute_into(a2.view(), out.view_mut(), &mut ctx)
            .expect("warm sqrtm reuse");
        assert!(rel_err_fro(&mat_mul(&out, &out), &a2) < 1e-13);

        // Negative real eigenvalue must fail with OutOfRange on real T.
        let neg_real = Mat::from_rows([[-2.0_f64, 0.0], [0.0, 3.0]]);
        assert_eq!(sqrtm(neg_real.view()).unwrap_err(), SolveError::OutOfRange);

        // Non-diagonalizable zero Jordan block has no square root.
        let nilpotent = Mat::from_rows([[0.0_f64, 1.0], [0.0, 0.0]]);
        assert!(matches!(
            sqrtm(nilpotent.view()),
            Err(SolveError::Numeric(NumericError::Singular { .. }))
        ));

        // Diagonalizable zero matrix has square root zero.
        let zero = Mat::<f64>::zeros(3, 3);
        assert_eq!(sqrtm(zero.view()).expect("zero sqrtm"), zero);
    }

    #[test]
    fn logm_roundtrips_real_complex_non_normal_and_errors() {
        // Real matrix with complex-conjugate eigenvalues (`2×2` Schur blocks).
        let a_real = Mat::from_rows([
            [0.8_f64, -2.5, 0.6, -0.3],
            [2.5, 0.8, -0.4, 0.9],
            [0.1, -0.2, 1.5, 1.2],
            [0.0, 0.1, -0.8, 1.5],
        ]);

        let l_real = logm(a_real.view()).expect("real logm");
        let exp_l = expm(l_real.view()).expect("expm(logm(A))");

        assert!(rel_err_fro(&exp_l, &a_real) < 1e-12);

        // Non-normal / Jordan-block matrix (`A` with repeated eigenvalue 2.0 and superdiagonal 1s).
        let jordan = Mat::from_rows([
            [2.0_f64, 1.0, 0.25, 0.0],
            [0.0, 2.0, 1.0, 0.5],
            [0.0, 0.0, 2.0, 1.0],
            [0.0, 0.0, 0.0, 2.0],
        ]);

        let l_jordan = logm(jordan.view()).expect("Jordan logm");
        let exp_lj = expm(l_jordan.view()).expect("expm(logm(J))");

        assert!(rel_err_fro(&exp_lj, &jordan) < 1e-12);

        // `logm(expm(B)) ≈ B` when `|Im(λ(B))| < pi`.
        let b = Mat::from_rows([[0.3_f64, -1.2, 0.5], [1.2, 0.3, -0.7], [0.0, 0.2, -0.4]]);

        let eb = expm(b.view()).expect("expm(B)");
        let log_eb = logm(eb.view()).expect("logm(expm(B))");

        assert!(rel_err_fro(&log_eb, &b) < 1e-12);

        // f32 roundtrip.
        let a32 = Mat::from_rows([[1.2_f32, -1.8, 0.4], [1.8, 1.2, -0.5], [0.0, 0.0, 2.5]]);

        let l32 = logm(a32.view()).expect("f32 logm");
        let exp_l32 = expm(l32.view()).expect("f32 expm(logm)");

        assert!(rel_err_fro(&exp_l32, &a32) < 2e-5);

        // Complex<f64> including a negative real eigenvalue (principal branch `ln|λ| + iπ`).
        let ac64 = Mat::from_rows([
            [Complex::new(-3.0_f64, 0.0), Complex::new(0.5, -1.0)],
            [Complex::new(0.0, 0.0), Complex::new(1.5, -2.0)],
        ]);

        let lc64 = logm(ac64.view()).expect("Complex64 logm");
        let exp_lc64 = expm(lc64.view()).expect("Complex64 expm(logm)");

        assert!(rel_err_fro(&exp_lc64, &ac64) < 1e-12);
        let expected_branch = Complex::new(3.0_f64.ln(), core::f64::consts::PI);
        assert!((lc64[(0, 0)] - expected_branch).abs() < 1e-13);

        // Complex<f32> roundtrip.
        let bc32 = Mat::from_rows([
            [Complex::new(0.2_f32, 0.9), Complex::new(-0.4, 0.5)],
            [Complex::new(0.3, -0.2), Complex::new(-0.3, -0.8)],
        ]);

        let ebc32 = expm(bc32.view()).expect("Complex32 expm");
        let log_ebc32 = logm(ebc32.view()).expect("Complex32 logm(expm)");

        assert!(rel_err_fro(&log_ebc32, &bc32) < 2e-5);

        // Real negative / zero eigenvalues rejected with OutOfRange.
        let neg_real = Mat::from_rows([[-1.0_f64, 0.0], [0.0, 2.0]]);
        assert_eq!(logm(neg_real.view()).unwrap_err(), SolveError::OutOfRange);

        let zero_real = Mat::from_rows([[0.0_f64, 1.0], [0.0, 2.0]]);
        assert_eq!(logm(zero_real.view()).unwrap_err(), SolveError::OutOfRange);

        // Complex zero eigenvalue rejected with Singular.
        let zero_c64 = Mat::from_rows([
            [Complex::new(2.0_f64, 1.0), Complex::new(1.0, 0.0)],
            [Complex::ZERO, Complex::ZERO],
        ]);
        assert!(matches!(
            logm(zero_c64.view()),
            Err(SolveError::Numeric(NumericError::Singular { pivot: 1 }))
        ));
    }

    #[test]
    fn signm_indefinite_non_normal_and_imaginary_axis_errors() {
        // Real indefinite non-normal matrix with 2 RHP and 1 LHP eigenvalues (trace(S) == 1).
        let a = Mat::from_rows([[2.0_f64, 5.0, -3.0], [0.0, -4.0, 7.0], [0.0, 0.0, 3.0]]);

        let s = signm(a.view()).expect("real signm");
        let s2 = mat_mul(&s, &s);
        let a_s = mat_mul(&a, &s);
        let s_a = mat_mul(&s, &a);
        let trace = s[(0, 0)] + s[(1, 1)] + s[(2, 2)];

        assert!(rel_err_fro(&s2, &Mat::identity(3)) < 1e-13);
        assert!(rel_err_fro(&a_s, &s_a) < 1e-13);
        assert!((trace - 1.0).abs() < 1e-13);

        // Complex non-normal matrix with 1 RHP and 2 LHP eigenvalues (trace(S) == -1).
        let ac = Mat::from_rows([
            [
                Complex::new(1.5_f64, 2.0),
                Complex::new(-1.0, 3.0),
                Complex::new(0.5, -0.5),
            ],
            [
                Complex::ZERO,
                Complex::new(-2.0, -1.5),
                Complex::new(2.0, 1.0),
            ],
            [Complex::ZERO, Complex::ZERO, Complex::new(-0.5, 4.0)],
        ]);

        let sc = signm(ac.view()).expect("complex signm");
        let sc2 = mat_mul(&sc, &sc);
        let trace_c = sc[(0, 0)] + sc[(1, 1)] + sc[(2, 2)];

        assert!(rel_err_fro(&sc2, &Mat::identity(3)) < 1e-13);
        assert!((trace_c - Complex::new(-1.0, 0.0)).abs() < 1e-13);

        // Purely imaginary eigenvalues (`±i`) must fail with Singular or ConvergenceFailure.
        let imag_axis = Mat::from_rows([[0.0_f64, -1.0], [1.0, 0.0]]);
        let err = signm(imag_axis.view()).unwrap_err();
        assert!(matches!(
            err,
            SolveError::Numeric(NumericError::Singular { .. } | NumericError::ConvergenceFailure)
        ));

        // Purely imaginary eigenvalues that oscillate rather than immediately hitting zero.
        let imag_osc = Mat::from_rows([
            [Complex::new(1.0_f64, 0.0), Complex::ZERO, Complex::ZERO],
            [Complex::ZERO, Complex::new(0.0, 1.0), Complex::ZERO],
            [Complex::ZERO, Complex::ZERO, Complex::new(0.0, 3.0)],
        ]);
        let err2 = signm(imag_osc.view()).unwrap_err();
        assert!(matches!(
            err2,
            SolveError::Numeric(NumericError::Singular { .. } | NumericError::ConvergenceFailure)
        ));
    }

    #[test]
    fn powm_and_powm_int_identities() {
        let a = Mat::from_rows([[3.0_f64, -1.0, 0.4], [1.0, 3.0, -0.3], [0.0, 0.2, 4.0]]);

        let p0 = powm(a.view(), 0.0).expect("A^0");
        let p1 = powm(a.view(), 1.0).expect("A^1");
        let p2 = powm(a.view(), 2.0).expect("A^2");
        let pm1 = powm(a.view(), -1.0).expect("A^-1");
        let pm2 = powm(a.view(), -2.0).expect("A^-2");
        let p_half = powm(a.view(), 0.5).expect("A^0.5");
        let p_qtr = powm(a.view(), 0.25).expect("A^0.25");
        let p_15 = powm(a.view(), 1.5).expect("A^1.5");
        let pm_half = powm(a.view(), -0.5).expect("A^-0.5");
        let root = sqrtm(a.view()).expect("sqrtm(A)");

        assert_eq!(p0, Mat::identity(3));
        assert_eq!(p1, a);
        assert!(rel_err_fro(&p2, &mat_mul(&a, &a)) < 1e-13);
        assert!(rel_err_fro(&mat_mul(&a, &pm1), &Mat::identity(3)) < 1e-13);
        assert!(rel_err_fro(&mat_mul(&p2, &pm2), &Mat::identity(3)) < 1e-13);
        assert!(rel_err_fro(&p_half, &root) < 1e-14);
        assert!(rel_err_fro(&mat_mul(&p_qtr, &p_qtr), &p_half) < 1e-12);
        assert!(rel_err_fro(&p_15, &mat_mul(&a, &p_half)) < 1e-12);
        assert!(rel_err_fro(&mat_mul(&p_half, &pm_half), &Mat::identity(3)) < 1e-13);

        // `(A^p)^q ≈ A^(p*q)` for fractional exponents.
        let p_03 = powm(a.view(), 0.3).expect("A^0.3");
        let p_03_then_07 = powm(p_03.view(), 0.7).expect("(A^0.3)^0.7");
        let p_021 = powm(a.view(), 0.21).expect("A^0.21");

        assert!(rel_err_fro(&p_03_then_07, &p_021) < 1e-12);

        // Integer powers including negative powers on matrices with negative eigenvalues.
        let neg_eig = Mat::from_rows([[-2.0_f64, 1.0], [0.0, 3.0]]);
        let p3 = powm_int(neg_eig.view(), 3).expect("A^3");
        let pm3 = powm_int(neg_eig.view(), -3).expect("A^-3");

        assert!(rel_err_fro(&mat_mul(&p3, &pm3), &Mat::identity(2)) < 1e-13);
        assert!(rel_err_fro(&powm(neg_eig.view(), 3.0).expect("powm int fast path"), &p3) < 1e-14);
    }
}
