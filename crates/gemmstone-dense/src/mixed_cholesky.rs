//! Diagonally-equilibrated mixed-precision Cholesky solver (`FP64`-outer / `FP32`・`FP16`・`BF16`-inner).
//!
//! Implements Higham–Pranesh (2021) Cholesky-GMRES-IR for real symmetric and complex Hermitian
//! positive definite (`SPD`/`HPD`) matrices (`f64` and `Complex<f64>`):
//! 1. Symmetric diagonal equilibration `H = D A D` in full `FP64` with `D_i = 1 / sqrt(Re(A_ii))`
//!    so `H` has unit diagonal (`1.0`) and `|H_ij| < 1.0`.
//! 2. Low-precision blocked Cholesky factorization (`Fp32`, `Fp16`, or `Bf16`):
//!    - For `Fp16`/`Bf16`, applies a small Higham–Pranesh diagonal shift `mu * I` (`mu = 2 * u_f`,
//!      retrying up to 3 doublings) whenever a panel pivot loses positivity, and offloads lower
//!      trailing Schur complement updates `A_22 -= L_21 L_21^H` onto
//!      [`gemmstone_kernels::gemm_lowprec_to_f32`] (live Apple Silicon SME2 `FMOPA`/`BFMOPA`).
//! 3. 3-precision Preconditioned Iterative Refinement + Right-Preconditioned Flexible GMRES
//!    (`GMRES-IR` via [`FlexibleArnoldiCycle`]) in `FP64` with compensated [`ProductAccumulator`]
//!    Hermitian componentwise backward error certified to `<= 64 * n * f64::EPSILON`, falling back
//!    transparently to full `FP64` [`Cholesky`] if required.
#![forbid(unsafe_code)]

use crate::cholesky::Cholesky;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::mat::Mat;
use crate::mixed_lu::{
    MixedFactorPrecision, MixedPrecisionScalar, accumulate_scaled_solution, add_scaled_row_product,
    decode_lowprec_f32, demote_scaled_lowprec, encode_f32_lowprec, lowprec_block_size,
    sub_scaled_row_product,
};
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::Arithmetic;
use gemmstone_core::scaled::{ProductAccumulator, Scaled, ScaledSum};
use gemmstone_core::{
    Elementary, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq,
    VectorView, VectorViewMut, Zero,
};
use gemmstone_kernels::{Accum, LowPrecFormat, gemm_lowprec_to_f32};
use gemmstone_krylov::cycle::FlexibleArnoldiCycle;

const CHOL_LOWPREC_TILE: usize = 128;
const FP16_CHOL_SCALE: f64 = 1024.0;
const DEFAULT_SCRATCH_FGMRES_STEPS: usize = 24;

/// Which numerical path completed a [`MixedCholesky`] solve.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedCholeskyMode {
    /// Diagonally-equilibrated `FP32` Cholesky + `FP64` iterative refinement converged.
    Fp32IterativeRefinement,
    /// Diagonally-equilibrated `FP32` Cholesky + `FP64` right-preconditioned `FGMRES` converged.
    Fp32FgmresIr,
    /// Diagonally-equilibrated `FP16` Cholesky + `FP64` iterative refinement converged.
    Fp16IterativeRefinement,
    /// Diagonally-equilibrated `FP16` Cholesky + `FP64` right-preconditioned `FGMRES` converged.
    Fp16FgmresIr,
    /// Diagonally-equilibrated `BF16` Cholesky + `FP64` iterative refinement converged.
    Bf16IterativeRefinement,
    /// Diagonally-equilibrated `BF16` Cholesky + `FP64` right-preconditioned `FGMRES` converged.
    Bf16FgmresIr,
    /// Matrix was small, lost positive definiteness beyond shift retries, or was ill-conditioned
    /// beyond the inner factor precision; solved directly in `FP64`.
    Fp64Direct,
}

impl MixedCholeskyMode {
    #[inline]
    const fn for_ir(precision: MixedFactorPrecision) -> Self {
        match precision {
            MixedFactorPrecision::Fp32 => Self::Fp32IterativeRefinement,
            MixedFactorPrecision::Fp16 => Self::Fp16IterativeRefinement,
            MixedFactorPrecision::Bf16 => Self::Bf16IterativeRefinement,
        }
    }

    #[inline]
    const fn for_fgmres(precision: MixedFactorPrecision) -> Self {
        match precision {
            MixedFactorPrecision::Fp32 => Self::Fp32FgmresIr,
            MixedFactorPrecision::Fp16 => Self::Fp16FgmresIr,
            MixedFactorPrecision::Bf16 => Self::Bf16FgmresIr,
        }
    }
}

/// Configuration for [`MixedCholesky::factor_with_options`] and
/// [`MixedCholesky::solve_equilibrated_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedCholeskyOptions {
    /// Inner Cholesky factorization precision (`Fp32`, `Fp16`, or `Bf16`).
    pub factor_precision: MixedFactorPrecision,
    /// Maximum classic `FP64` iterative refinement steps before escalating to `GMRES-IR`.
    pub max_ir_steps: usize,
    /// Maximum right-preconditioned `FGMRES` steps (`GMRES-IR`) before `FP64` fallback.
    pub max_fgmres_steps: usize,
    /// When `true`, bypass automatic minimum-dimension cutoffs and always attempt mixed precision.
    pub force_mixed: bool,
    /// Override the componentwise backward-error limit (default `64 * n * f64::EPSILON`).
    pub backward_tol: Option<f64>,
}

impl Default for MixedCholeskyOptions {
    fn default() -> Self {
        Self {
            factor_precision: MixedFactorPrecision::Fp32,
            max_ir_steps: 4,
            max_fgmres_steps: 16,
            force_mixed: false,
            backward_tol: None,
        }
    }
}

impl MixedCholeskyOptions {
    /// Select the inner Cholesky factorization precision (`Fp32`, `Fp16`, or `Bf16`).
    ///
    /// When selecting `Fp16` or `Bf16` while `max_fgmres_steps` is at the default (`16`), this
    /// raises `max_fgmres_steps` to `24` for Higham–Pranesh Cholesky-GMRES-IR convergence.
    #[inline]
    pub const fn factor_precision(mut self, precision: MixedFactorPrecision) -> Self {
        if !matches!(precision, MixedFactorPrecision::Fp32) && self.max_fgmres_steps == 16 {
            self.max_fgmres_steps = 24;
        }

        self.factor_precision = precision;
        self
    }

    /// Set the maximum number of classical iterative refinement steps.
    #[inline]
    pub const fn max_ir_steps(mut self, steps: usize) -> Self {
        self.max_ir_steps = steps;
        self
    }

    /// Set the maximum number of right-preconditioned FGMRES (`GMRES-IR`) steps.
    #[inline]
    pub const fn max_fgmres_steps(mut self, steps: usize) -> Self {
        self.max_fgmres_steps = steps;
        self
    }

    /// Force the mixed-precision path even below automatic dimension thresholds.
    #[inline]
    pub const fn force_mixed(mut self, force: bool) -> Self {
        self.force_mixed = force;
        self
    }

    /// Override the componentwise backward-error stopping tolerance.
    #[inline]
    pub const fn backward_tol(mut self, tol: f64) -> Self {
        self.backward_tol = Some(tol);
        self
    }

    fn validate_solve(&self, n: usize, rhs_len: usize, sol_len: usize) -> Result<f64, SolveError> {
        for len in [rhs_len, sol_len] {
            if len != n {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (len, 1),
                });
            }
        }

        if let Some(tol) = self.backward_tol
            && (!tol.is_finite() || tol < 0.0)
        {
            return Err(SolveError::InvalidOption {
                name: "backward_tol",
                requirement: "finite and nonnegative",
            });
        }

        Ok(self.backward_tol.unwrap_or(64.0 * n as f64 * f64::EPSILON))
    }
}

/// Diagnostic summary returned by [`MixedCholesky`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedCholeskyReport {
    /// Algorithm that returned the solution.
    pub mode: MixedCholeskyMode,
    /// Number of classical iterative refinement steps.
    pub ir_iterations: usize,
    /// Number of flexible GMRES steps.
    pub fgmres_iterations: usize,
    /// Diagonal shift `mu` added to the unit-diagonal equilibrated matrix during low-precision
    /// Cholesky (`0.0` if unshifted).
    pub diagonal_shift: f64,
    /// Componentwise backward error of the returned solution.
    pub backward_error: f64,
    /// `true` iff `backward_error <= target_tol`.
    pub converged: bool,
}

#[inline]
fn hermitian_entry<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    side: Side,
    i: usize,
    j: usize,
) -> T {
    match side {
        Side::Lower => {
            if i >= j {
                a[(i, j)]
            } else {
                a[(j, i)].conj()
            }
        }
        Side::Upper => {
            if i <= j {
                a[(i, j)]
            } else {
                a[(j, i)].conj()
            }
        }
    }
}

/// Compute componentwise backward error `max_i |(A x - b)_i| / (|A| |x| + |b|)_i` reading only
/// the `side` triangle of Hermitian matrix `original`.
fn hermitian_componentwise_backward_error<T: MixedPrecisionScalar>(
    original: MatrixView<'_, T>,
    side: Side,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
) -> Result<f64, SolveError> {
    let n = original.nrows();

    if original.ncols() != n {
        return Err(SolveError::NonSquare);
    }

    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }

    if sol.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (sol.len(), 1),
        });
    }

    for i in 0..n {
        if !rhs[i].is_finite() || !sol[i].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let mut worst = 0.0_f64;

    for i in 0..n {
        let mut res = ProductAccumulator::<T>::new();
        let mut mag = ScaledSum::<f64>::new();

        let bi = rhs[i];
        res.sub_term(bi);
        mag.add(Scaled::new(bi.abs()));

        for j in 0..n {
            let aij = hermitian_entry(original, side, i, j);

            if !aij.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let xj = sol[j];
            res.add_product(aij, xj);
            mag.add(Scaled::new(aij.abs()).product(Scaled::new(xj.abs())));
        }

        let r_abs = res.abs_total();
        let m_tot = mag.total();

        if !r_abs.is_finite() || !m_tot.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if r_abs.is_zero() {
            continue;
        }

        if m_tot.is_zero() {
            return Err(SolveError::Inaccurate);
        }

        let ratio = r_abs.ratio(m_tot);

        if !ratio.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if ratio > worst {
            worst = ratio;
        }
    }

    Ok(worst)
}

/// Symmetrically equilibrate `a` into lower-triangular `work64` (`H = D A D` with `H_ii = 1.0`),
/// storing `diag_scales[i] = sqrt(Re(A_ii))` (`D_i = 1 / diag_scales[i]`).
fn symmetric_equilibrate_lower<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    side: Side,
    diag_scales: &mut Vec<f64>,
    work64: &mut Mat<T>,
) -> Result<(), SolveError> {
    let (n, ncols) = a.shape();

    if n != ncols {
        return Err(SolveError::NonSquare);
    }

    crate::owned::reserve(diag_scales, n)?;
    diag_scales.clear();
    diag_scales.resize(n, 1.0);
    work64.try_resize_zeros(n, n)?;

    if n == 0 {
        return Ok(());
    }

    for i in 0..n {
        let d = a[(i, i)];

        if !d.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let re = d.real();

        if re <= 0.0 {
            return Err(SolveError::not_positive_definite(i));
        }

        let imag_tol = f64::EPSILON * re * (n.max(1).saturating_mul(16) as f64);

        if d.imag().abs() > imag_tol {
            return Err(SolveError::NotHermitian);
        }

        let root = Elementary::sqrt(re);

        if !root.is_finite() || root == 0.0 {
            return Err(SolveError::not_positive_definite(i));
        }

        diag_scales[i] = root;
    }

    for j in 0..n {
        let sj = diag_scales[j];
        work64[(j, j)] = T::from_real(1.0);

        for i in (j + 1)..n {
            let v = hermitian_entry(a, side, i, j);

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let si = diag_scales[i];
            let s1 = KernelScalar::div_fast(v, T::from_real(si));
            let scaled = KernelScalar::div_fast(s1, T::from_real(sj));

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            work64[(i, j)] = scaled;
        }
    }

    Ok(())
}

fn lowprec_chol_factor_scratch_req<T: MixedPrecisionScalar>(
    n: usize,
    exec: Executor<'_>,
) -> StackReq {
    let nb = lowprec_block_size(n);

    if n <= nb {
        return StackReq::EMPTY;
    }

    let rem = n - nb;
    let trsm_req = trsm_scratch_req::<T::Inner>(OpSide::Right, rem, nb, exec);
    let tile = rem.min(CHOL_LOWPREC_TILE);
    let panel_elems = rem.saturating_mul(nb);
    let tile_elems = tile.saturating_mul(tile);

    let gemm_req = if T::IS_REAL {
        StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
            .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
    } else {
        StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
            .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
            .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
            .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
    };

    trsm_req.or(gemm_req)
}

fn cholesky_unblocked_lower_fp32<S: KernelScalar<Real = f32>>(
    mut mat: MatrixViewMut<'_, S>,
) -> Result<(), SolveError> {
    let n = mat.nrows();

    for k in 0..n {
        let d = mat[(k, k)];

        if !d.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let re = d.real();

        if re <= 0.0_f32 {
            return Err(SolveError::not_positive_definite(k));
        }

        let lkk = Elementary::sqrt(re);

        if !lkk.is_finite() || lkk == 0.0_f32 {
            return Err(SolveError::not_positive_definite(k));
        }

        mat[(k, k)] = S::from_real(lkk);
        let lkk_s = S::from_real(lkk);

        for i in (k + 1)..n {
            let v = mat[(i, k)];

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let lik = KernelScalar::div_fast(v, lkk_s);

            if !lik.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            mat[(i, k)] = lik;
        }

        for i in (k + 1)..n {
            let neg_lik = -mat[(i, k)];

            for j in (k + 1)..=i {
                let ljk_conj = mat[(j, k)].conj();
                let updated = Arithmetic::mul_add(neg_lik, ljk_conj, mat[(i, j)]);

                if !updated.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                mat[(i, j)] = if i == j {
                    S::from_real(updated.real())
                } else {
                    updated
                };
            }
        }
    }

    Ok(())
}

/// Quantize `l21` (`rem × kb`) into `format` bits (writing quantized values back into `l21` for
/// factor consistency) and execute lower-triangular Hermitian rank-k update `a22 -= l21 * l21^H`
/// via [`gemm_lowprec_to_f32`] (live Apple Silicon SME2 `FMOPA`/`BFMOPA`), skipping strictly
/// upper-triangular tiles.
fn lowprec_chol_schur_update<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    mut l21: MatrixViewMut<'_, T::Inner>,
    mut a22: MatrixViewMut<'_, T::Inner>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (rem, kb) = l21.shape();
    let tile = rem.min(CHOL_LOWPREC_TILE);

    if T::IS_REAL {
        let (mut l_bits, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
        let (mut c_tile, _) = stack.make_aligned_with::<f32>(tile * tile, LANE_ALIGN, |_| 0.0);

        for i in 0..rem {
            for k in 0..kb {
                let bits = encode_f32_lowprec(l21[(i, k)].real(), format);
                let q = decode_lowprec_f32(bits, format);

                if !q.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                l_bits[i * kb + k] = bits;
                l21[(i, k)] = T::Inner::from_real(q);
            }
        }

        let l_view = MatrixView::from_row_major(&l_bits, rem, kb)?;

        for bi in (0..rem).step_by(tile) {
            let bm = tile.min(rem - bi);
            let l_left = l_view.slice(bi..bi + bm, 0..kb)?;

            for bj in (0..=bi).step_by(tile) {
                let bn = tile.min(rem - bj);
                let l_right_t = l_view.slice(bj..bj + bn, 0..kb)?.transpose();
                let c_view = MatrixViewMut::from_row_major(&mut c_tile[..bm * bn], bm, bn)?;

                gemm_lowprec_to_f32(
                    format,
                    l_left,
                    l_right_t,
                    c_view,
                    Accum::Replace,
                    -1.0_f32,
                    exec,
                )?;

                for i in 0..bm {
                    let row = bi + i;
                    let j_end = if bi == bj { i + 1 } else { bn };

                    for j in 0..j_end {
                        let col = bj + j;
                        let updated = a22[(row, col)] + T::Inner::from_real(c_tile[i * bn + j]);

                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        a22[(row, col)] = updated;
                    }
                }
            }
        }
    } else {
        let (mut l_re, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
        let (mut l_im, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
        let (mut c_re, stack) = stack.make_aligned_with::<f32>(tile * tile, LANE_ALIGN, |_| 0.0);
        let (mut c_im, _) = stack.make_aligned_with::<f32>(tile * tile, LANE_ALIGN, |_| 0.0);

        for i in 0..rem {
            for k in 0..kb {
                let v = l21[(i, k)];
                let rb = encode_f32_lowprec(v.real(), format);
                let ib = encode_f32_lowprec(v.imag(), format);
                let rq = decode_lowprec_f32(rb, format);
                let iq = decode_lowprec_f32(ib, format);

                if !rq.is_finite() || !iq.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                l_re[i * kb + k] = rb;
                l_im[i * kb + k] = ib;
                l21[(i, k)] = T::Inner::from_real_imag(rq, iq);
            }
        }

        let lr_view = MatrixView::from_row_major(&l_re, rem, kb)?;
        let li_view = MatrixView::from_row_major(&l_im, rem, kb)?;

        for bi in (0..rem).step_by(tile) {
            let bm = tile.min(rem - bi);
            let lr_left = lr_view.slice(bi..bi + bm, 0..kb)?;
            let li_left = li_view.slice(bi..bi + bm, 0..kb)?;

            for bj in (0..=bi).step_by(tile) {
                let bn = tile.min(rem - bj);
                let lr_rt = lr_view.slice(bj..bj + bn, 0..kb)?.transpose();
                let li_rt = li_view.slice(bj..bj + bn, 0..kb)?.transpose();

                // -(L * L^H):
                // re = -(L_re * L_re^T + L_im * L_im^T)
                let mut cr = MatrixViewMut::from_row_major(&mut c_re[..bm * bn], bm, bn)?;
                gemm_lowprec_to_f32(
                    format,
                    lr_left,
                    lr_rt,
                    cr.reborrow(),
                    Accum::Replace,
                    -1.0_f32,
                    exec,
                )?;
                gemm_lowprec_to_f32(format, li_left, li_rt, cr, Accum::Add, -1.0_f32, exec)?;

                // im = -(L_im * L_re^T - L_re * L_im^T) = -L_im * L_re^T + L_re * L_im^T
                let mut ci = MatrixViewMut::from_row_major(&mut c_im[..bm * bn], bm, bn)?;
                gemm_lowprec_to_f32(
                    format,
                    li_left,
                    lr_rt,
                    ci.reborrow(),
                    Accum::Replace,
                    -1.0_f32,
                    exec,
                )?;
                gemm_lowprec_to_f32(format, lr_left, li_rt, ci, Accum::Add, 1.0_f32, exec)?;

                for i in 0..bm {
                    let row = bi + i;
                    let j_end = if bi == bj { i + 1 } else { bn };

                    for j in 0..j_end {
                        let col = bj + j;
                        let delta = T::Inner::from_real_imag(c_re[i * bn + j], c_im[i * bn + j]);
                        let updated = a22[(row, col)] + delta;

                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        a22[(row, col)] = if row == col {
                            T::Inner::from_real(updated.real())
                        } else {
                            updated
                        };
                    }
                }
            }
        }
    }

    Ok(())
}

fn factor_lowprec_cholesky_blocked<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    mut mat: MatrixViewMut<'_, T::Inner>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = mat.nrows();

    if n == 0 {
        return Ok(());
    }

    let nb = lowprec_block_size(n);

    if n <= nb {
        return cholesky_unblocked_lower_fp32(mat);
    }

    for step in (0..n).step_by(nb) {
        exec.check_cancelled()?;
        let kb = nb.min(n - step);

        // 1. Diagonal block L_11
        {
            let diag = mat.slice_mut(step..step + kb, step..step + kb)?;
            cholesky_unblocked_lower_fp32(diag).map_err(|e| e.map_pivot(|i| step + i))?;
        }

        // 2. Panel TRSM L_21 * L_11^H = A_21 + trailing Schur update A_22 -= L_21 * L_21^H
        if step + kb < n {
            let (_, mut active) = mat.reborrow().split_at_rows(step)?;
            let (mut top_strip, mut bot_strip) = active.reborrow().split_at_rows(kb)?;
            let (_, mut top_cols) = top_strip.reborrow().split_at_columns(step)?;
            let (l11_mut, _) = top_cols.reborrow().split_at_columns(kb)?;
            let l11 = l11_mut.as_view();

            let (_, mut bot_cols) = bot_strip.reborrow().split_at_columns(step)?;
            let (mut l21, a22) = bot_cols.reborrow().split_at_columns(kb)?;

            trsm(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                l11,
                l21.reborrow(),
                exec,
                stack,
            )?;

            lowprec_chol_schur_update::<T>(format, l21, a22, exec, stack)?;
        }
    }

    Ok(())
}

/// Compute extended-precision symmetrically equilibrated residual `r_eq = D (b - A x)` in `FP64`
/// using [`ProductAccumulator`], reading only the `side` triangle of Hermitian `a`.
fn compute_hermitian_equilibrated_residual_fp64<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    side: Side,
    b: VectorView<'_, T>,
    x: &[T],
    diag_scales: &[f64],
    r_eq_out: &mut [T],
) -> Result<f64, SolveError> {
    let n = x.len();
    let mut max_eq = 0.0_f64;

    for (i, slot) in r_eq_out.iter_mut().enumerate().take(n) {
        let di = diag_scales[i];
        let mut acc = ProductAccumulator::<T>::new();

        if b[i] != T::ZERO {
            let b_di = KernelScalar::div_fast(b[i], T::from_real(di));

            if !b_di.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            acc.add_term(b_di);
        }

        for (j, &xj) in x.iter().enumerate().take(n) {
            sub_scaled_row_product(&mut acc, hermitian_entry(a, side, i, j), xj, di);
        }

        let val = acc.rounded();

        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let av = val.abs();

        if av > max_eq {
            max_eq = av;
        }

        *slot = val;
    }

    Ok(max_eq)
}

#[allow(clippy::too_many_arguments)]
fn apply_chol32_precond<T: MixedPrecisionScalar>(
    chol32: &Cholesky<T::Inner>,
    diag_scales: &[f64],
    factor_scale: f64,
    r_eq: &[T],
    z_out: &mut [T],
    work32: &mut [T::Inner],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let mut r_eq_scale = 0.0_f64;

    for &ri in r_eq {
        if !ri.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let a = ri.abs();

        if a > r_eq_scale {
            r_eq_scale = a;
        }
    }

    if !r_eq_scale.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    z_out.fill(T::ZERO);

    while r_eq_scale > 0.0 {
        let min = r_eq_scale * f64::from(f32::MIN_POSITIVE);
        let scale_t = T::from_real(r_eq_scale);
        let mut next_scale = 0.0_f64;

        for (slot, &ri) in work32.iter_mut().zip(r_eq) {
            let magnitude = ri.abs();
            *slot = if magnitude > r_eq_scale {
                T::Inner::ZERO
            } else if magnitude < min {
                next_scale = next_scale.max(magnitude);
                T::Inner::ZERO
            } else {
                KernelScalar::div_fast(ri, scale_t).demote()
            };
        }

        chol32.solve_vec_in_place(VectorViewMut::from_slice(work32), exec, &mut *stack)?;
        accumulate_scaled_solution(diag_scales, work32, r_eq_scale, factor_scale, z_out)?;
        r_eq_scale = next_scale;
    }

    Ok(())
}

/// Reusable diagonally-equilibrated low-precision (`FP32`, `FP16`, or `BF16`) Cholesky
/// factorization paired with `FP64` iterative refinement and Higham–Pranesh 3-precision
/// Cholesky-GMRES-IR.
///
/// Reuse storage through [`MixedCholeskyWorkspace`].
#[derive(Clone, Debug)]
pub struct MixedCholesky<T: MixedPrecisionScalar> {
    n: usize,
    side: Side,
    factor_precision: MixedFactorPrecision,
    factor_scale: f64,
    diagonal_shift: f64,
    diag_scales: Vec<f64>,
    chol32: Cholesky<T::Inner>,
    work64: Mat<T>,
    a32: Mat<T::Inner>,
}

impl<T: MixedPrecisionScalar> MixedCholesky<T> {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            n: 0,
            side: Side::Lower,
            factor_precision: MixedFactorPrecision::Fp32,
            factor_scale: 1.0,
            diagonal_shift: 0.0,
            diag_scales: Vec::new(),
            chol32: Cholesky::empty(),
            work64: Mat::empty(),
            a32: Mat::empty(),
        }
    }

    /// Scratch memory required for [`MixedCholesky::factor`] (default `FP32` precision).
    pub fn factor_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        Cholesky::<T::Inner>::factor_scratch_req(n, exec)
    }

    /// Scratch memory required for [`MixedCholesky::factor_with_options`] and
    /// [`MixedCholeskyWorkspace::factor_with_options`].
    pub fn factor_scratch_req_with_options(
        n: usize,
        options: MixedCholeskyOptions,
        exec: Executor<'_>,
    ) -> StackReq {
        match options.factor_precision {
            MixedFactorPrecision::Fp32 => Cholesky::<T::Inner>::factor_scratch_req(n, exec),
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => {
                lowprec_chol_factor_scratch_req::<T>(n, exec)
            }
        }
    }

    /// Scratch memory required for [`MixedCholesky::factor`], [`MixedCholesky::solve_with_original`],
    /// and [`MixedCholesky::solve_equilibrated`] (covering low-precision factorization scratch and
    /// up to `24` FGMRES steps with zero heap allocation).
    pub fn scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        let defaults = MixedCholeskyOptions::default();
        Self::scratch_req_with_options(
            n,
            MixedCholeskyOptions {
                max_fgmres_steps: defaults.max_fgmres_steps.max(DEFAULT_SCRATCH_FGMRES_STEPS),
                ..defaults
            },
            exec,
        )
        .or(lowprec_chol_factor_scratch_req::<T>(n, exec))
    }

    /// Size the shared workspace for factorization, refinement, and direct `FP64` fallback.
    pub fn scratch_req_with_options(
        n: usize,
        options: MixedCholeskyOptions,
        exec: Executor<'_>,
    ) -> StackReq {
        Self::factor_scratch_req_with_options(n, options, exec)
            .or(Self::solve_scratch_req(n, options, exec))
            .or(Self::fallback_req(n, exec))
    }

    fn fallback_req(n: usize, exec: Executor<'_>) -> StackReq {
        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        Cholesky::<T>::factor_scratch_req(n, exec).or(Cholesky::<T>::solve_scratch_req_for(
            n, 1, exec,
        )
        .and(v)
        .and(v))
    }

    /// Workspace for allocation-free [`Self::solve_with_original`].
    pub fn solve_scratch_req(
        n: usize,
        options: MixedCholeskyOptions,
        exec: Executor<'_>,
    ) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        let chol32_solve_req = Cholesky::<T::Inner>::solve_scratch_req_for(n, 1, exec);
        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let ir_req = v
            .and(v)
            .and(v)
            .and(v)
            .and(StackReq::new_aligned::<T::Inner>(n, LANE_ALIGN));
        let fgmres_req = FlexibleArnoldiCycle::<T>::scratch_req(n, options.max_fgmres_steps);

        ir_req.and(fgmres_req).and(chol32_solve_req)
    }

    /// One-shot mixed-precision Cholesky factorization using default (`FP32`) precision on
    /// [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, out of range, or allocation fails.
    pub fn new(a: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        Self::factor(
            a,
            side,
            Executor::Seq,
            &mut gemmstone_core::MemBuffer::new(StackReq::EMPTY),
        )
    }

    /// Diagonally equilibrate `a` in `FP64` and factor in `FP32`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, scratch is insufficient, allocation fails, or execution is cancelled.
    pub fn factor<'s>(
        a: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::factor_with_options(a, side, MixedCholeskyOptions::default(), exec, scratch)
    }

    /// Diagonally equilibrate `a` in `FP64` and factor in `options.factor_precision` (`Fp32`,
    /// `Fp16`, or `Bf16`), applying Higham–Pranesh positive diagonal shift retries for `Fp16`/`Bf16`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite (even after shift retries for `Fp16`/`Bf16`), scratch is insufficient,
    /// allocation fails, or execution is cancelled.
    pub fn factor_with_options<'s>(
        a: MatrixView<'_, T>,
        side: Side,
        options: MixedCholeskyOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req_with_options(
            a.nrows(),
            options,
            exec,
        ))?;
        let mut mixed = Self::empty();
        mixed.factor_into_with_options(a, side, options, exec, &mut *stack)?;

        Ok(mixed)
    }

    pub(crate) fn factor_into_with_options(
        &mut self,
        a: MatrixView<'_, T>,
        side: Side,
        options: MixedCholeskyOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = a.nrows();
        symmetric_equilibrate_lower(a, side, &mut self.diag_scales, &mut self.work64)?;

        if n == 0 {
            self.chol32.factor_custom_into(0, Side::Lower, |_| Ok(()))?;
            self.n = 0;
            self.side = side;
            self.factor_precision = options.factor_precision;
            self.factor_scale = 1.0;
            self.diagonal_shift = 0.0;

            return Ok(());
        }

        match options.factor_precision {
            MixedFactorPrecision::Fp32 => {
                self.a32.try_resize_zeros(n, n)?;

                for j in 0..n {
                    for i in j..n {
                        let dem = self.work64[(i, j)].demote();

                        if !dem.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        self.a32[(i, j)] = dem;
                    }
                }

                self.chol32.factor_into_with(
                    self.a32.view(),
                    Side::Lower,
                    crate::CholeskyOptions::default(),
                    exec,
                    stack,
                )?;

                self.n = n;
                self.side = side;
                self.factor_precision = MixedFactorPrecision::Fp32;
                self.factor_scale = 1.0;
                self.diagonal_shift = 0.0;

                Ok(())
            }
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => {
                let format = options
                    .factor_precision
                    .lowprec_format()
                    .expect("lowprec format");
                let u_f = options.factor_precision.unit_roundoff();
                let scale = match options.factor_precision {
                    MixedFactorPrecision::Fp16 => FP16_CHOL_SCALE,
                    MixedFactorPrecision::Bf16 => 1.0,
                    MixedFactorPrecision::Fp32 => unreachable!(),
                };

                // Higham–Pranesh (2021): try unshifted first, then mu = 2*u_f with up to 3 doublings.
                let shifts = [0.0, 2.0 * u_f, 4.0 * u_f, 8.0 * u_f, 16.0 * u_f];
                let mut last_err = SolveError::not_positive_definite(0);

                for &mu in &shifts {
                    let work64_view = self.work64.view();
                    let attempt = self
                        .chol32
                        .factor_custom_into(n, Side::Lower, |mut factors| {
                            for j in 0..n {
                                let diag_shifted = T::from_real(1.0 + mu);
                                factors[(j, j)] =
                                    demote_scaled_lowprec(diag_shifted, scale, format)?;

                                for i in (j + 1)..n {
                                    factors[(i, j)] =
                                        demote_scaled_lowprec(work64_view[(i, j)], scale, format)?;
                                }
                            }

                            factor_lowprec_cholesky_blocked::<T>(format, factors, exec, stack)
                        });

                    match attempt {
                        Ok(()) => {
                            self.n = n;
                            self.side = side;
                            self.factor_precision = options.factor_precision;
                            self.factor_scale = scale;
                            self.diagonal_shift = mu;

                            return Ok(());
                        }
                        Err(
                            e @ SolveError::Numeric(
                                gemmstone_core::NumericError::NotPositiveDefinite { .. },
                            ),
                        )
                        | Err(e @ SolveError::Numeric(gemmstone_core::NumericError::OutOfRange)) => {
                            last_err = e;
                        }
                        Err(e) => return Err(e),
                    }
                }

                Err(last_err)
            }
        }
    }

    /// Order of the factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Triangle of the original Hermitian matrix read during factorization and refinement.
    #[inline]
    pub fn side(&self) -> Side {
        self.side
    }

    /// Inner factorization precision used to construct this preconditioner.
    #[inline]
    pub fn factor_precision(&self) -> MixedFactorPrecision {
        self.factor_precision
    }

    /// Diagonal shift `mu` applied to the unit-diagonal equilibrated matrix (`0.0` if unshifted).
    #[inline]
    pub fn diagonal_shift(&self) -> f64 {
        self.diagonal_shift
    }

    /// Symmetric diagonal divisors `s_i = sqrt(Re(A_ii))` (`D_i = 1 / s_i`).
    #[inline]
    pub fn diag_scales(&self) -> &[f64] {
        &self.diag_scales
    }

    /// Solve `A * x = b` using this diagonally-equilibrated low-precision Cholesky factor paired
    /// with `FP64` iterative refinement and right-preconditioned `FGMRES` (`Cholesky-GMRES-IR`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `original`, `rhs`, or `sol` dimensions mismatch, `options` are
    /// invalid, inputs are non-finite, scratch is insufficient, execution is cancelled, or the
    /// final backward error fails to meet the target tolerance ([`SolveError::Inaccurate`]).
    pub fn solve_with_original<'s>(
        &self,
        original: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        options: MixedCholeskyOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedCholeskyReport, SolveError> {
        exec.check_cancelled()?;
        let n = self.n;

        if original.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: original.shape(),
            });
        }

        let target_tol = options.validate_solve(n, rhs.len(), sol.len())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(self.n, options, exec))?;

        if n == 0 {
            return Ok(MixedCholeskyReport {
                mode: MixedCholeskyMode::for_ir(self.factor_precision),
                ir_iterations: 0,
                fgmres_iterations: 0,
                diagonal_shift: self.diagonal_shift,
                backward_error: 0.0,
                converged: true,
            });
        }

        for i in 0..n {
            if !rhs[i].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let ir_stop_tol = target_tol.min(8.0 * f64::EPSILON);
        let ws_stack = stack;

        let (mut x, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut r_eq, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut delta, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work32, ws_stack) =
            ws_stack.make_aligned_with::<T::Inner>(n, LANE_ALIGN, |_| T::Inner::ZERO);

        for i in 0..n {
            let ri = if rhs[i] == T::ZERO {
                T::ZERO
            } else {
                KernelScalar::div_fast(rhs[i], T::from_real(self.diag_scales[i]))
            };

            if !ri.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            r_eq[i] = ri;
        }

        apply_chol32_precond(
            &self.chol32,
            &self.diag_scales,
            self.factor_scale,
            &r_eq,
            &mut x,
            &mut work32,
            exec,
            ws_stack,
        )?;
        let mut omega = hermitian_componentwise_backward_error(
            original,
            self.side,
            rhs,
            VectorView::from_slice(&x),
        )?;
        let mut ir_iters = 0usize;

        // Stage 1: Classic FP64 iterative refinement
        for step in 1..=options.max_ir_steps {
            exec.check_cancelled()?;

            if omega <= ir_stop_tol {
                break;
            }

            let prev_r_eq = compute_hermitian_equilibrated_residual_fp64(
                original,
                self.side,
                rhs,
                &x,
                &self.diag_scales,
                &mut r_eq,
            )?;
            apply_chol32_precond(
                &self.chol32,
                &self.diag_scales,
                self.factor_scale,
                &r_eq,
                &mut delta,
                &mut work32,
                exec,
                ws_stack,
            )?;

            for j in 0..n {
                cand[j] = x[j] + delta[j];
            }

            let cand_omega = hermitian_componentwise_backward_error(
                original,
                self.side,
                rhs,
                VectorView::from_slice(&cand),
            )?;

            if cand_omega < omega {
                let improved_ratio = cand_omega / omega.max(f64::MIN_POSITIVE);
                x.copy_from_slice(&cand);
                omega = cand_omega;
                ir_iters = step;

                if omega <= ir_stop_tol {
                    break;
                }

                if improved_ratio > 0.5 {
                    let next_r_eq = compute_hermitian_equilibrated_residual_fp64(
                        original,
                        self.side,
                        rhs,
                        &x,
                        &self.diag_scales,
                        &mut r_eq,
                    )?;

                    if !(next_r_eq.is_finite() && next_r_eq < 0.1 * prev_r_eq) {
                        break;
                    }
                }
            } else {
                break;
            }
        }

        if omega <= target_tol {
            for j in 0..n {
                sol[j] = x[j];
            }

            return Ok(MixedCholeskyReport {
                mode: MixedCholeskyMode::for_ir(self.factor_precision),
                ir_iterations: ir_iters,
                fgmres_iterations: 0,
                diagonal_shift: self.diagonal_shift,
                backward_error: omega,
                converged: true,
            });
        }

        // Stage 2: Higham–Pranesh 3-precision Cholesky-GMRES-IR
        let mut fgmres_iters = 0usize;

        if options.max_fgmres_steps > 0 {
            if !omega.is_finite() || omega > 1.0 {
                x.fill(T::ZERO);
                omega = hermitian_componentwise_backward_error(
                    original,
                    self.side,
                    rhs,
                    VectorView::from_slice(&x),
                )?;
            }

            while fgmres_iters < options.max_fgmres_steps && omega > target_tol {
                let remaining = options.max_fgmres_steps - fgmres_iters;
                let prev_omega = omega;
                compute_hermitian_equilibrated_residual_fp64(
                    original,
                    self.side,
                    rhs,
                    &x,
                    &self.diag_scales,
                    &mut r_eq,
                )?;

                let mut cycle_steps = 0usize;

                FlexibleArnoldiCycle::with(
                    n,
                    remaining,
                    &r_eq,
                    ws_stack,
                    |cycle_opt, sub_stack| -> Result<(), SolveError> {
                        let Some(cycle) = cycle_opt else {
                            return Ok(());
                        };
                        let beta = cycle.beta();

                        loop {
                            exec.check_cancelled()?;
                            let result = cycle.advance(|vj, zj, w| {
                                apply_chol32_precond(
                                    &self.chol32,
                                    &self.diag_scales,
                                    self.factor_scale,
                                    vj,
                                    zj,
                                    &mut work32,
                                    exec,
                                    sub_stack,
                                )?;

                                for (i, w_slot) in w.iter_mut().enumerate() {
                                    let di = self.diag_scales[i];
                                    let mut acc = ProductAccumulator::<T>::new();

                                    for (col, &z_col) in zj.iter().enumerate() {
                                        add_scaled_row_product(
                                            &mut acc,
                                            hermitian_entry(original, self.side, i, col),
                                            z_col,
                                            di,
                                        );
                                    }

                                    *w_slot = acc.rounded();
                                }

                                Ok(())
                            });

                            let step = match result {
                                Ok(Some(step)) => step,
                                Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
                                Ok(None) | Err(_) => break,
                            };

                            cycle_steps = cycle.steps_done();

                            if step.happy_breakdown {
                                break;
                            }

                            if step.est_residual <= target_tol * beta * 0.25
                                && cycle.write_candidate(&x, &mut cand).is_ok()
                                && let Ok(co) = hermitian_componentwise_backward_error(
                                    original,
                                    self.side,
                                    rhs,
                                    VectorView::from_slice(&cand),
                                )
                                && co <= target_tol
                            {
                                break;
                            }

                            if step.est_residual <= 1e-12 * beta {
                                break;
                            }
                        }

                        if cycle.steps_done() > 0
                            && cycle.write_candidate(&x, &mut cand).is_ok()
                            && let Ok(cand_omega) = hermitian_componentwise_backward_error(
                                original,
                                self.side,
                                rhs,
                                VectorView::from_slice(&cand),
                            )
                            && cand_omega < omega
                        {
                            x.copy_from_slice(&cand);
                            omega = cand_omega;
                        }

                        Ok(())
                    },
                )??;

                fgmres_iters += cycle_steps;

                if cycle_steps == 0 || omega <= target_tol || omega >= 0.5 * prev_omega {
                    break;
                }
            }
        }

        if !omega.is_finite() || omega > target_tol {
            return Err(SolveError::Inaccurate);
        }

        for j in 0..n {
            sol[j] = x[j];
        }

        Ok(MixedCholeskyReport {
            mode: if fgmres_iters > 0 {
                MixedCholeskyMode::for_fgmres(self.factor_precision)
            } else {
                MixedCholeskyMode::for_ir(self.factor_precision)
            },
            ir_iterations: ir_iters,
            fgmres_iterations: fgmres_iters,
            diagonal_shift: self.diagonal_shift,
            backward_error: omega,
            converged: omega <= target_tol,
        })
    }

    /// One-shot diagonally-equilibrated mixed-precision Cholesky solve with automatic `GMRES-IR`
    /// escalation and guaranteed `FP64` [`Cholesky`] fallback.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, `rhs` or `sol` length mismatches, scratch is insufficient, execution
    /// is cancelled, or the final backward error exceeds the target tolerance.
    pub fn solve_equilibrated<'s>(
        a: MatrixView<'_, T>,
        side: Side,
        rhs: VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedCholeskyReport, SolveError> {
        Self::solve_equilibrated_with_options(
            a,
            side,
            rhs,
            sol,
            MixedCholeskyOptions::default(),
            exec,
            scratch,
        )
    }

    /// Configurable one-shot diagonally-equilibrated mixed-precision Cholesky solve (`Fp32`,
    /// `Fp16`, or `Bf16`) with automatic `FP64` fallback.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, `rhs` or `sol` length mismatches, `options` are invalid, scratch is
    /// insufficient, execution is cancelled, or the final backward error exceeds the target
    /// tolerance ([`SolveError::Inaccurate`]).
    pub fn solve_equilibrated_with_options<'s>(
        a: MatrixView<'_, T>,
        side: Side,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        options: MixedCholeskyOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedCholeskyReport, SolveError> {
        exec.check_cancelled()?;
        let (n, ncols) = a.shape();

        if n != ncols {
            return Err(SolveError::NonSquare);
        }

        let target_tol = options.validate_solve(n, rhs.len(), sol.len())?;
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Self::scratch_req_with_options(a.nrows(), options, exec))?;

        if n == 0 {
            return Ok(MixedCholeskyReport {
                mode: MixedCholeskyMode::Fp64Direct,
                ir_iterations: 0,
                fgmres_iterations: 0,
                diagonal_shift: 0.0,
                backward_error: 0.0,
                converged: true,
            });
        }

        let try_mixed = options.force_mixed
            || options.factor_precision != MixedFactorPrecision::Fp32
            || n >= T::default_min_dim(exec);

        if try_mixed {
            let work_stack = &mut *stack;

            if let Ok(mixed) = Self::factor_with_options(a, side, options, exec, &mut *work_stack)
                && let Ok(report) = mixed.solve_with_original(
                    a,
                    rhs,
                    sol.reborrow(),
                    options,
                    exec,
                    &mut *work_stack,
                )
                && report.converged
            {
                return Ok(report);
            }
        }

        exec.check_cancelled()?;

        // Guaranteed full-FP64 Cholesky fallback + up to 3 steps of FP64 iterative refinement.
        let chol64 = Cholesky::<T>::factor(a, side, exec, &mut *stack)?;

        for i in 0..n {
            sol[i] = rhs[i];
        }

        chol64.solve_vec_in_place(sol.reborrow(), exec, &mut *stack)?;
        let mut omega = hermitian_componentwise_backward_error(a, side, rhs, sol.as_view())?;
        let mut ir_iters = 0usize;

        if omega > 4.0 * f64::EPSILON {
            let (mut res, ws) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut cand, ws) = ws.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            for step in 1..=3usize {
                exec.check_cancelled()?;

                for (i, slot) in res.iter_mut().enumerate().take(n) {
                    let mut acc = ProductAccumulator::<T>::new();
                    acc.add_term(rhs[i]);

                    for j in 0..n {
                        acc.sub_product(hermitian_entry(a, side, i, j), sol[j]);
                    }

                    let val = acc.rounded();

                    if !val.is_finite() {
                        break;
                    }

                    *slot = val;
                }

                if chol64
                    .solve_vec_in_place(VectorViewMut::from_slice(&mut res), exec, &mut *ws)
                    .is_err()
                {
                    break;
                }

                for i in 0..n {
                    cand[i] = sol[i] + res[i];
                }

                let Ok(cand_omega) = hermitian_componentwise_backward_error(
                    a,
                    side,
                    rhs,
                    VectorView::from_slice(&cand),
                ) else {
                    break;
                };

                if cand_omega < omega {
                    for i in 0..n {
                        sol[i] = cand[i];
                    }

                    let improved_fast = cand_omega <= 0.5 * omega;
                    omega = cand_omega;
                    ir_iters = step;

                    if omega <= 4.0 * f64::EPSILON || !improved_fast {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        if !omega.is_finite() || omega > target_tol {
            return Err(SolveError::Inaccurate);
        }

        Ok(MixedCholeskyReport {
            mode: MixedCholeskyMode::Fp64Direct,
            ir_iterations: ir_iters,
            fgmres_iterations: 0,
            diagonal_shift: 0.0,
            backward_error: omega,
            converged: omega <= target_tol,
        })
    }
}

/// Reusable factor storage for [`MixedCholesky`]. Only a successful update yields a factor.
pub struct MixedCholeskyWorkspace<T: MixedPrecisionScalar> {
    factor: MixedCholesky<T>,
    valid: bool,
}

/// A factor borrowed until the next mutable use of the workspace.
pub type MixedCholeskyRef<'a, T> = &'a MixedCholesky<T>;

impl<T: MixedPrecisionScalar> Default for MixedCholeskyWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: MixedPrecisionScalar> MixedCholeskyWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: MixedCholesky::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<MixedCholeskyRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and factor `a` using default (`FP32`) precision.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, scratch is insufficient, allocation fails, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        a: MatrixView<'_, T>,
        side: Side,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<MixedCholeskyRef<'_, T>, SolveError> {
        self.factor_with_options(a, side, MixedCholeskyOptions::default(), ctx)
    }

    /// Reuse storage and factor `a` under explicit [`MixedCholeskyOptions`] (`Fp32`, `Fp16`, or
    /// `Bf16`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite (even after shift retries for `Fp16`/`Bf16`), scratch is insufficient,
    /// allocation fails, or execution is cancelled.
    pub fn factor_with_options<'c>(
        &mut self,
        a: MatrixView<'_, T>,
        side: Side,
        options: MixedCholeskyOptions,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<MixedCholeskyRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let stack = scratch.try_as_stack(MixedCholesky::<T>::factor_scratch_req_with_options(
            a.nrows(),
            options,
            exec,
        ))?;
        self.valid = false;
        self.factor
            .factor_into_with_options(a, side, options, exec, &mut *stack)?;
        self.valid = true;

        Ok(&self.factor)
    }
}
