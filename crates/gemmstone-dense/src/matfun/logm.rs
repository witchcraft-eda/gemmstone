use super::sqrtm::sqrtm_schur_into;
use super::{check_finite_result, collect_schur_blocks};
use crate::equilibrate::checked_div_field;
use crate::error::SolveError;
use crate::mat::Mat;
use crate::spectral::schur::{Schur, SchurWorkspace};
use crate::spectral::sylvester::solve_small_complete_pivot;
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Elementary, ExecContext, Executor, Float, KernelReal, KernelScalar, MatrixView,
    MatrixViewMut, MemStack, Scratch, StackReq, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req};

// Maximum number of Schur square roots in `logm` inverse scaling-and-squaring.
const LOGM_MAX_SQRT_STEPS: u32 = 64;

// Target 1-norm threshold `‖T_s - I‖_1 <= 0.15` for `m = 8` Gauss–Legendre `[8/8]` Padé.
const LOGM_THETA_GL8: f64 = 0.15;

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
