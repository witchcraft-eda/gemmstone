//! Ruiz-equilibrated mixed-precision dense LU solver (`FP64`-outer / `FP32`・`FP16`・`BF16`-inner).
//!
//! Solves `A * x = b` for `f64` and `Complex<f64>` using Carson–Higham 3-precision GMRES-IR:
//! 1. Multi-pass damped (`sqrt`) Ruiz row/column equilibration `A_hat = D_r^{-1} A D_c^{-1}` via
//!    [`Equilibration`] in full `FP64` so extreme dynamic range (`1e-12 .. 1e2`) maps safely into
//!    `[-1, 1]` without low-precision underflow.
//! 2. Optional global safe scaling `theta` (Higham–Pranesh–Zounon 2019) and blocked factorization
//!    in the configured [`MixedFactorPrecision`]:
//!    - [`MixedFactorPrecision::Fp32`]: full `SME2 f32` [`Lu`].
//!    - [`MixedFactorPrecision::Fp16`] / [`MixedFactorPrecision::Bf16`]: blocked LU with `FP32`
//!      pivoted panels and trailing Schur updates `A_22 -= L_21 U_12` offloaded to
//!      [`gemmstone_kernels::gemm_lowprec_to_f32`] (live Apple Silicon SME2 `FMOPA`/`BFMOPA`).
//! 3. `FP64` iterative refinement with compensated [`ProductAccumulator`] residuals, escalating
//!    automatically to `FP64` right-preconditioned Flexible GMRES (`GMRES-IR` via
//!    [`FlexibleArnoldiCycle`]), and falling back transparently to full `FP64` [`Lu`] if extreme
//!    conditioning prevents certifying `backward_error <= 64 * n * f64::EPSILON`.
use crate::equilibrate::{Equilibration, RUIZ_MAX_SWEEPS};
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use crate::refine::componentwise_backward_error;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::Arithmetic;
use gemmstone_core::scaled::ProductAccumulator;
use gemmstone_core::{
    Complex, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq,
    VectorView, VectorViewMut, Zero,
};
use gemmstone_kernels::{
    Accum, LowPrecFormat, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
    f64_to_bf16_bits, f64_to_f16_bits, gemm_lowprec_to_f32, gemv,
};
use gemmstone_krylov::cycle::FlexibleArnoldiCycle;

/// Tile edge for complex low-precision Schur complement buffers (`256` matches Apple Silicon SME2
/// `LOWPREC_NC = 256` strip width while keeping scratch bounded on very large matrices; real
/// matrices update `a22` directly at full matrix width with zero tile buffer).
const COMPLEX_LOWPREC_TILE: usize = 256;
const FP16_MAX: f64 = 65_504.0;
const FP16_SAFE_THETA_MAX: f64 = 0.1 * FP16_MAX;
const DEFAULT_SCRATCH_FGMRES_STEPS: usize = 24;
const GEMV_SCALE_MIN: f64 = 1.0e-60;
const GEMV_SCALE_MAX: f64 = 1.0e60;

/// Inner factorization precision for mixed-precision dense solvers ([`MixedLu`] and
/// [`crate::MixedCholesky`]).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MixedFactorPrecision {
    /// IEEE-754 single precision (`binary32`, unit roundoff `2^-24`).
    #[default]
    Fp32,
    /// IEEE-754 half precision (`binary16`, unit roundoff `2^-11`).
    Fp16,
    /// Brain floating-point (`bfloat16`, unit roundoff `2^-8`).
    Bf16,
}

impl MixedFactorPrecision {
    #[inline]
    pub(crate) const fn lowprec_format(self) -> Option<LowPrecFormat> {
        match self {
            Self::Fp32 => None,
            Self::Fp16 => Some(LowPrecFormat::Fp16),
            Self::Bf16 => Some(LowPrecFormat::Bf16),
        }
    }

    #[inline]
    pub(crate) const fn unit_roundoff(self) -> f64 {
        match self {
            Self::Fp32 => 5.960_464_477_539_063e-8, // 2^-24
            Self::Fp16 => 4.882_812_5e-4,           // 2^-11
            Self::Bf16 => 3.906_25e-3,              // 2^-8
        }
    }
}

/// Which numerical path completed a [`MixedLu`] solve.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedSolveMode {
    /// Equilibrated `FP32` factor + `FP64` iterative refinement reached full `FP64` accuracy.
    Fp32IterativeRefinement,
    /// Equilibrated `FP32` factor + `FP64` right-preconditioned `FGMRES` (`GMRES-IR`) converged.
    Fp32FgmresIr,
    /// Equilibrated `FP16` factor + `FP64` iterative refinement reached full `FP64` accuracy.
    Fp16IterativeRefinement,
    /// Equilibrated `FP16` factor + `FP64` right-preconditioned `FGMRES` (`GMRES-IR`) converged.
    Fp16FgmresIr,
    /// Equilibrated `BF16` factor + `FP64` iterative refinement reached full `FP64` accuracy.
    Bf16IterativeRefinement,
    /// Equilibrated `BF16` factor + `FP64` right-preconditioned `FGMRES` (`GMRES-IR`) converged.
    Bf16FgmresIr,
    /// Matrix was small (`< AccelPolicy` cutoff) or ill-conditioned beyond the factor precision;
    /// solved in `FP64`.
    Fp64Direct,
}

impl MixedSolveMode {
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

/// Configuration for [`MixedLu::factor_with_options`] and
/// [`MixedLu::solve_equilibrated_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedLuOptions {
    /// Precision used for the inner LU factorization (`Fp32` by default, or `Fp16`/`Bf16`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub factor_precision: MixedFactorPrecision,
    /// Maximum multi-pass Ruiz equilibration sweeps (typically `4–6`).
    pub ruiz_sweeps: usize,
    /// Maximum classic `FP64` iterative refinement steps before escalating to `GMRES-IR`.
    pub max_ir_steps: usize,
    /// Maximum right-preconditioned `FGMRES` steps (`GMRES-IR`) before `FP64` fallback.
    pub max_fgmres_steps: usize,
    /// When `true`, bypass `AccelPolicy` minimum-dimension cutoffs and always run the mixed path
    /// (useful for testing and benchmarking small matrices).
    pub force_mixed: bool,
    /// Override the componentwise backward-error limit (default `64 * n * f64::EPSILON`).
    /// Solves return [`SolveError::Inaccurate`] if they cannot meet it.
    pub backward_tol: Option<f64>,
}

impl Default for MixedLuOptions {
    fn default() -> Self {
        Self {
            factor_precision: MixedFactorPrecision::Fp32,
            ruiz_sweeps: 5,
            max_ir_steps: 4,
            max_fgmres_steps: 8,
            force_mixed: false,
            backward_tol: None,
        }
    }
}

impl MixedLuOptions {
    /// Select the inner factorization precision (`Fp32`, `Fp16`, or `Bf16`).
    ///
    /// When selecting `Fp16` or `Bf16` while `max_fgmres_steps` is at the `Fp32` default (`8`),
    /// this increases `max_fgmres_steps` to `24` so Carson–Higham 3-precision GMRES-IR has
    /// sufficient Krylov steps on moderately conditioned systems.
    #[inline]
    pub const fn factor_precision(mut self, precision: MixedFactorPrecision) -> Self {
        if !matches!(precision, MixedFactorPrecision::Fp32) && self.max_fgmres_steps == 8 {
            self.max_fgmres_steps = 24;
        }

        self.factor_precision = precision;
        self
    }

    /// Set the maximum number of Ruiz equilibration sweeps.
    #[inline]
    pub const fn ruiz_sweeps(mut self, sweeps: usize) -> Self {
        self.ruiz_sweeps = sweeps;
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

/// Diagnostic summary returned by [`MixedLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedSolveReport {
    /// Algorithm that returned the solution.
    pub mode: MixedSolveMode,
    /// Number of classical iterative refinement steps.
    pub ir_iterations: usize,
    /// Number of flexible GMRES steps.
    pub fgmres_iterations: usize,
    /// Componentwise backward error of the returned solution.
    pub backward_error: f64,
    /// `true` iff `backward_error <= target_tol`.
    pub converged: bool,
}

mod sealed {
    use super::*;

    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for gemmstone_core::Complex<f64> {}

    /// Internal low-precision Schur complement dispatch for `f32` (direct full-width `Accum::Add`
    /// onto `a22`) and `Complex<f32>` (256-wide SME2-aligned column-major tiles).
    pub trait LowPrecInner: KernelScalar<Real = f32> {
        fn lowprec_schur_scratch_req(rem: usize, nb: usize) -> StackReq;

        fn lowprec_schur_update(
            format: LowPrecFormat,
            l21: MatrixViewMut<'_, Self>,
            u12: MatrixViewMut<'_, Self>,
            a22: MatrixViewMut<'_, Self>,
            exec: Executor<'_>,
            stack: &mut MemStack,
        ) -> Result<(), SolveError>;
    }

    impl LowPrecInner for f32 {
        fn lowprec_schur_scratch_req(rem: usize, nb: usize) -> StackReq {
            let panel_elems = rem.saturating_mul(nb);

            StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
        }

        fn lowprec_schur_update(
            format: LowPrecFormat,
            mut l21: MatrixViewMut<'_, f32>,
            mut u12: MatrixViewMut<'_, f32>,
            mut a22: MatrixViewMut<'_, f32>,
            exec: Executor<'_>,
            stack: &mut MemStack,
        ) -> Result<(), SolveError> {
            let (rem, kb) = l21.shape();
            let (mut l_bits, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
            let (mut u_bits, _) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);

            for k in 0..kb {
                let col_off = k * rem;

                for i in 0..rem {
                    let bits = encode_f32_lowprec(l21[(i, k)], format);
                    let q = decode_lowprec_f32(bits, format);

                    if !q.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    l_bits[col_off + i] = bits;
                    l21[(i, k)] = q;
                }
            }

            for j in 0..rem {
                let col_off = j * kb;

                for k in 0..kb {
                    let bits = encode_f32_lowprec(u12[(k, j)], format);
                    let q = decode_lowprec_f32(bits, format);

                    if !q.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    u_bits[col_off + k] = bits;
                    u12[(k, j)] = q;
                }
            }

            let l_view = MatrixView::from_col_major(&l_bits, rem, kb)?;
            let u_view = MatrixView::from_col_major(&u_bits, kb, rem)?;

            // Full-width direct `Accum::Add` into trailing `a22` so Apple Silicon SME2
            // `FMOPA`/`BFMOPA` runs at full matrix width with zero temporary `c_tile` copy.
            gemm_lowprec_to_f32(
                format,
                l_view,
                u_view,
                a22.reborrow(),
                Accum::Add,
                -1.0_f32,
                exec,
            )?;

            for j in 0..rem {
                let col = a22.as_view().column(j)?;

                if let Some(slice) = col.as_slice() {
                    if slice.iter().any(|v| !v.is_finite()) {
                        return Err(SolveError::OutOfRange);
                    }
                } else {
                    for i in 0..rem {
                        if !col[i].is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                    }
                }
            }

            Ok(())
        }
    }

    impl LowPrecInner for Complex<f32> {
        fn lowprec_schur_scratch_req(rem: usize, nb: usize) -> StackReq {
            let panel_elems = rem.saturating_mul(nb);
            let tile = rem.min(COMPLEX_LOWPREC_TILE);
            let tile_elems = tile.saturating_mul(tile);

            StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
        }

        fn lowprec_schur_update(
            format: LowPrecFormat,
            mut l21: MatrixViewMut<'_, Complex<f32>>,
            mut u12: MatrixViewMut<'_, Complex<f32>>,
            mut a22: MatrixViewMut<'_, Complex<f32>>,
            exec: Executor<'_>,
            stack: &mut MemStack,
        ) -> Result<(), SolveError> {
            let (rem, kb) = l21.shape();
            let tile = rem.min(COMPLEX_LOWPREC_TILE);

            let (mut l_re, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
            let (mut l_im, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
            let (mut u_re, stack) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);
            let (mut u_im, stack) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);
            let (mut c_re, stack) =
                stack.make_aligned_with::<f32>(tile * tile, LANE_ALIGN, |_| 0.0);
            let (mut c_im, _) = stack.make_aligned_with::<f32>(tile * tile, LANE_ALIGN, |_| 0.0);

            for k in 0..kb {
                let col_off = k * rem;

                for i in 0..rem {
                    let v = l21[(i, k)];
                    let rb = encode_f32_lowprec(v.re, format);
                    let ib = encode_f32_lowprec(v.im, format);
                    let rq = decode_lowprec_f32(rb, format);
                    let iq = decode_lowprec_f32(ib, format);

                    if !rq.is_finite() || !iq.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    l_re[col_off + i] = rb;
                    l_im[col_off + i] = ib;
                    l21[(i, k)] = Complex::from_cartesian(rq, iq);
                }
            }

            for j in 0..rem {
                let col_off = j * kb;

                for k in 0..kb {
                    let v = u12[(k, j)];
                    let rb = encode_f32_lowprec(v.re, format);
                    let ib = encode_f32_lowprec(v.im, format);
                    let rq = decode_lowprec_f32(rb, format);
                    let iq = decode_lowprec_f32(ib, format);

                    if !rq.is_finite() || !iq.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    u_re[col_off + k] = rb;
                    u_im[col_off + k] = ib;
                    u12[(k, j)] = Complex::from_cartesian(rq, iq);
                }
            }

            let lr_view = MatrixView::from_col_major(&l_re, rem, kb)?;
            let li_view = MatrixView::from_col_major(&l_im, rem, kb)?;
            let ur_view = MatrixView::from_col_major(&u_re, kb, rem)?;
            let ui_view = MatrixView::from_col_major(&u_im, kb, rem)?;

            for bj in (0..rem).step_by(tile) {
                let bn = tile.min(rem - bj);
                let ur_sub = ur_view.slice(0..kb, bj..bj + bn)?;
                let ui_sub = ui_view.slice(0..kb, bj..bj + bn)?;

                for bi in (0..rem).step_by(tile) {
                    let bm = tile.min(rem - bi);
                    let lr_sub = lr_view.slice(bi..bi + bm, 0..kb)?;
                    let li_sub = li_view.slice(bi..bi + bm, 0..kb)?;

                    // C_re = -(L_re * U_re - L_im * U_im) in column-major layout for contiguous
                    // accumulation into column-major `a22`.
                    let mut cr = MatrixViewMut::from_col_major(&mut c_re[..bm * bn], bm, bn)?;
                    gemm_lowprec_to_f32(
                        format,
                        lr_sub,
                        ur_sub,
                        cr.reborrow(),
                        Accum::Replace,
                        -1.0_f32,
                        exec,
                    )?;
                    gemm_lowprec_to_f32(format, li_sub, ui_sub, cr, Accum::Add, 1.0_f32, exec)?;

                    // C_im = -(L_re * U_im + L_im * U_re)
                    let mut ci = MatrixViewMut::from_col_major(&mut c_im[..bm * bn], bm, bn)?;
                    gemm_lowprec_to_f32(
                        format,
                        lr_sub,
                        ui_sub,
                        ci.reborrow(),
                        Accum::Replace,
                        -1.0_f32,
                        exec,
                    )?;
                    gemm_lowprec_to_f32(format, li_sub, ur_sub, ci, Accum::Add, -1.0_f32, exec)?;

                    for j in 0..bn {
                        let col_off = j * bm;

                        for i in 0..bm {
                            let delta =
                                Complex::from_cartesian(c_re[col_off + i], c_im[col_off + i]);
                            let updated = a22[(bi + i, bj + j)] + delta;

                            if !updated.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }

                            a22[(bi + i, bj + j)] = updated;
                        }
                    }
                }
            }

            Ok(())
        }
    }
}

/// Sealed trait linking `FP64` outer scalars (`f64`, `Complex<f64>`) to their `FP32` inner types.
pub trait MixedPrecisionScalar: sealed::Sealed + KernelScalar<Real = f64> {
    /// Single-precision counterpart used for factorization.
    type Inner: KernelScalar<Real = f32> + sealed::LowPrecInner;

    /// Smallest matrix order for automatic mixed-precision dispatch.
    fn default_min_dim(exec: Executor<'_>) -> usize;
    /// Round each component to single precision.
    fn demote(self) -> Self::Inner;
    /// Widen each component to double precision.
    fn promote(v: Self::Inner) -> Self;
}

impl MixedPrecisionScalar for f64 {
    type Inner = f32;

    #[inline]
    fn default_min_dim(exec: Executor<'_>) -> usize {
        gemmstone_core::KernelThresholds::for_executor(exec).mixed_prec_real_min_dim
    }

    #[inline]
    fn demote(self) -> f32 {
        self as f32
    }

    #[inline]
    fn promote(v: f32) -> f64 {
        v as f64
    }
}

impl MixedPrecisionScalar for Complex<f64> {
    type Inner = Complex<f32>;

    #[inline]
    fn default_min_dim(exec: Executor<'_>) -> usize {
        gemmstone_core::KernelThresholds::for_executor(exec).mixed_prec_complex_min_dim
    }

    #[inline]
    fn demote(self) -> Complex<f32> {
        Complex::from_cartesian(self.re as f32, self.im as f32)
    }

    #[inline]
    fn promote(v: Complex<f32>) -> Complex<f64> {
        Complex::from_cartesian(v.re as f64, v.im as f64)
    }
}

#[inline]
pub(crate) const fn lowprec_block_size(n: usize) -> usize {
    if n >= 256 { 64 } else { 32 }
}

#[inline]
pub(crate) const fn encode_f32_lowprec(v: f32, format: LowPrecFormat) -> u16 {
    match format {
        LowPrecFormat::Fp16 => f32_to_f16_bits(v),
        LowPrecFormat::Bf16 => f32_to_bf16_bits(v),
    }
}

#[inline]
pub(crate) const fn decode_lowprec_f32(bits: u16, format: LowPrecFormat) -> f32 {
    match format {
        LowPrecFormat::Fp16 => f16_bits_to_f32(bits),
        LowPrecFormat::Bf16 => bf16_bits_to_f32(bits),
    }
}

#[inline]
pub(crate) const fn encode_f64_lowprec(v: f64, format: LowPrecFormat) -> u16 {
    match format {
        LowPrecFormat::Fp16 => f64_to_f16_bits(v),
        LowPrecFormat::Bf16 => f64_to_bf16_bits(v),
    }
}

#[inline]
pub(crate) fn demote_scaled_lowprec<T: MixedPrecisionScalar>(
    v: T,
    scale: f64,
    format: LowPrecFormat,
) -> Result<T::Inner, SolveError> {
    let re_bits = encode_f64_lowprec(v.real() * scale, format);
    let re_q = decode_lowprec_f32(re_bits, format);

    if !re_q.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    if T::IS_REAL {
        Ok(T::Inner::from_real(re_q))
    } else {
        let im_bits = encode_f64_lowprec(v.imag() * scale, format);
        let im_q = decode_lowprec_f32(im_bits, format);

        if !im_q.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        Ok(T::Inner::from_real_imag(re_q, im_q))
    }
}

pub(crate) fn lowprec_lu_factor_scratch_req<T: MixedPrecisionScalar>(
    n: usize,
    exec: Executor<'_>,
) -> StackReq {
    use sealed::LowPrecInner;

    let nb = lowprec_block_size(n);

    if n <= nb {
        return StackReq::EMPTY;
    }

    let rem = n - nb;
    let pivots_req = StackReq::new::<usize>(nb);
    let trsm_req = trsm_scratch_req::<T::Inner>(OpSide::Left, nb, rem, exec);
    let gemm_req = T::Inner::lowprec_schur_scratch_req(rem, nb);

    pivots_req.and(trsm_req.or(gemm_req))
}

/// Unblocked partial-pivoting LU panel factorization in `FP32` for `panel` (`m × kb`, `m >= kb`).
fn lowprec_lu_panel_fp32<S: KernelScalar<Real = f32>>(
    mut panel: MatrixViewMut<'_, S>,
    row_perm: &mut [usize],
    mut local_pivs: Option<&mut [usize]>,
) -> Result<(), SolveError> {
    let (m, kb) = panel.shape();

    for j in 0..kb {
        let mut piv_row = j;
        let mut piv_abs = 0.0_f32;

        for r in j..m {
            let v = panel[(r, j)];

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let a = v.abs();

            if a > piv_abs {
                piv_abs = a;
                piv_row = r;
            }
        }

        if piv_abs == 0.0_f32 {
            return Err(SolveError::singular(j));
        }

        if let Some(pivs) = local_pivs.as_deref_mut() {
            pivs[j] = piv_row;
        }

        if piv_row != j {
            row_perm.swap(j, piv_row);

            for c in 0..kb {
                let tmp = panel[(j, c)];
                panel[(j, c)] = panel[(piv_row, c)];
                panel[(piv_row, c)] = tmp;
            }
        }

        let diag = panel[(j, j)];

        for r in (j + 1)..m {
            let mult = KernelScalar::div_fast(panel[(r, j)], diag);

            if !mult.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            panel[(r, j)] = mult;
        }

        for c in (j + 1)..kb {
            let u_jc = panel[(j, c)];

            if u_jc == S::ZERO {
                continue;
            }

            for r in (j + 1)..m {
                let updated = Arithmetic::mul_add(-panel[(r, j)], u_jc, panel[(r, c)]);

                if !updated.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                panel[(r, c)] = updated;
            }
        }
    }

    Ok(())
}

/// Quantize `l21` (`rem × kb`) and `u12` (`kb × rem`) into `format` bits (writing quantized
/// values back into `l21`/`u12` for factor consistency) and execute `a22 -= l21 * u12` via
/// [`gemm_lowprec_to_f32`] (live Apple Silicon SME2 `FMOPA`/`BFMOPA`).
#[inline]
fn lowprec_lu_schur_update<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    l21: MatrixViewMut<'_, T::Inner>,
    u12: MatrixViewMut<'_, T::Inner>,
    a22: MatrixViewMut<'_, T::Inner>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    use sealed::LowPrecInner;

    T::Inner::lowprec_schur_update(format, l21, u12, a22, exec, stack)
}

/// Higham–Pranesh–Zounon (2019) blocked low-precision LU factorization using `FP32` panels and
/// `FP16`/`BF16` SME2-accelerated Schur complement updates.
pub(crate) fn factor_lowprec_lu_blocked<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    mut mat: MatrixViewMut<'_, T::Inner>,
    row_perm: &mut [usize],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = mat.nrows();

    if n == 0 {
        return Ok(());
    }

    let nb = lowprec_block_size(n);

    if n <= nb {
        return lowprec_lu_panel_fp32(mat, row_perm, None);
    }

    let (mut panel_pivs, stack) = stack.make_with::<usize>(nb, |_| 0);

    for step in (0..n).step_by(nb) {
        exec.check_cancelled()?;
        let kb = nb.min(n - step);

        // 1. Panel factorization A[step..n, step..step+kb] in FP32 with partial pivoting.
        {
            let panel = mat.slice_mut(step..n, step..step + kb)?;
            lowprec_lu_panel_fp32(panel, &mut row_perm[step..n], Some(&mut panel_pivs[..kb]))
                .map_err(|e| e.map_pivot(|j| step + j))?;
        }

        // 2. Apply panel row swaps to left columns `0..step` and trailing columns `step+kb..n`.
        for c in (0..step).chain((step + kb)..n) {
            for (j, &piv_rel) in panel_pivs[..kb].iter().enumerate() {
                if piv_rel != j {
                    let r1 = step + j;
                    let r2 = step + piv_rel;
                    let tmp = mat[(r1, c)];
                    mat[(r1, c)] = mat[(r2, c)];
                    mat[(r2, c)] = tmp;
                }
            }
        }

        // 3. Solve L_11 * U_12 = A_12 and update trailing Schur complement A_22 -= L_21 * U_12.
        if step + kb < n {
            let (_, mut active) = mat.reborrow().split_at_rows(step)?;
            let (mut top_strip, mut bot_strip) = active.reborrow().split_at_rows(kb)?;
            let (_, mut top_cols) = top_strip.reborrow().split_at_columns(step)?;
            let (l11_mut, mut u12) = top_cols.reborrow().split_at_columns(kb)?;
            let l11 = l11_mut.as_view();

            let (_, mut bot_cols) = bot_strip.reborrow().split_at_columns(step)?;
            let (l21, a22) = bot_cols.reborrow().split_at_columns(kb)?;

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                l11,
                u12.reborrow(),
                exec,
                stack,
            )?;

            lowprec_lu_schur_update::<T>(format, l21, u12, a22, exec, stack)?;
        }
    }

    Ok(())
}

/// Equilibrate `a` via shared damped `sqrt`-Ruiz [`Equilibration`] into `work64` and demote to `a32`.
fn equilibrate_and_demote_into<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    sweeps: usize,
    eq: &mut Equilibration<f64>,
    work64: &mut Mat<T>,
    a32: &mut Mat<T::Inner>,
    row_nz: &mut Vec<bool>,
    col_nz: &mut Vec<bool>,
) -> Result<bool, SolveError> {
    let (n, ncols) = a.shape();

    if n != ncols {
        return Err(SolveError::NonSquare);
    }

    if n == 0 {
        eq.row_scales.clear();
        eq.col_scales.clear();
        a32.try_resize_zeros(0, 0)?;
        return Ok(false);
    }

    work64.try_resize_and_copy_from(a)?;
    let max_sweeps = sweeps.min(RUIZ_MAX_SWEEPS);
    let mut had_underflow = eq.compute_and_apply_tracked_reuse(work64.view_mut(), max_sweeps)?;

    a32.try_resize_zeros(n, n)?;
    crate::owned::reserve(row_nz, n)?;
    crate::owned::reserve(col_nz, n)?;
    row_nz.clear();
    row_nz.resize(n, false);
    col_nz.clear();
    col_nz.resize(n, false);

    for i in 0..n {
        for j in 0..n {
            let orig = work64[(i, j)];
            let dem = orig.demote();

            if !dem.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if orig != T::ZERO && dem == T::Inner::ZERO {
                had_underflow = true;
            }

            if dem != T::Inner::ZERO {
                row_nz[i] = true;
                col_nz[j] = true;
            }

            a32[(i, j)] = dem;
        }
    }

    if had_underflow && (row_nz.iter().any(|&nz| !nz) || col_nz.iter().any(|&nz| !nz)) {
        return Err(SolveError::OutOfRange);
    }

    Ok(had_underflow)
}

/// Accumulate `- (a * x) / dr` into `acc` without intermediate overflow or underflow.
#[inline]
pub(crate) fn sub_scaled_row_product<T: MixedPrecisionScalar>(
    acc: &mut ProductAccumulator<T>,
    aij: T,
    xj: T,
    dr: f64,
) {
    if aij == T::ZERO || xj == T::ZERO {
        return;
    }

    let dr_t = T::from_real(dr);
    let a_dr = KernelScalar::div_fast(aij, dr_t);

    if a_dr.is_finite() && a_dr.abs() >= f64::MIN_POSITIVE {
        acc.sub_product(a_dr, xj);
        return;
    }

    let x_dr = KernelScalar::div_fast(xj, dr_t);

    if x_dr.is_finite() && x_dr.abs() >= f64::MIN_POSITIVE {
        acc.sub_product(aij, x_dr);
        return;
    }

    let s = T::from_real(gemmstone_core::Elementary::sqrt(dr));
    acc.sub_product(
        KernelScalar::div_fast(aij, s),
        KernelScalar::div_fast(xj, s),
    );
}

/// Accumulate `+ (a * x) / dr` into `acc` without intermediate overflow or underflow.
#[inline]
pub(crate) fn add_scaled_row_product<T: MixedPrecisionScalar>(
    acc: &mut ProductAccumulator<T>,
    aij: T,
    xj: T,
    dr: f64,
) {
    if aij == T::ZERO || xj == T::ZERO {
        return;
    }

    let dr_t = T::from_real(dr);
    let a_dr = KernelScalar::div_fast(aij, dr_t);

    if a_dr.is_finite() && a_dr.abs() >= f64::MIN_POSITIVE {
        acc.add_product(a_dr, xj);
        return;
    }

    let x_dr = KernelScalar::div_fast(xj, dr_t);

    if x_dr.is_finite() && x_dr.abs() >= f64::MIN_POSITIVE {
        acc.add_product(aij, x_dr);
        return;
    }

    let s = T::from_real(gemmstone_core::Elementary::sqrt(dr));
    acc.add_product(
        KernelScalar::div_fast(aij, s),
        KernelScalar::div_fast(xj, s),
    );
}

/// Return `true` when all equilibration row/column scales lie comfortably inside normal `FP64`
/// range so inner GMRES Arnoldi can execute BLAS-2 [`gemv`] directly without overflow/underflow.
#[inline]
pub(crate) fn equilibration_gemv_safe(eq: &Equilibration<f64>) -> bool {
    eq.row_scales
        .iter()
        .chain(&eq.col_scales)
        .all(|&s| (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&s))
}

/// Compute `w = D_r^{-1} * (original * zj)` inside inner GMRES Arnoldi in working `FP64`
/// precision using SIMD BLAS-2 [`gemv`] + `O(n)` row-scale division (Carson–Higham 2017/2018:
/// extra precision is only needed for the outer residual `r = b - A x`). Falls back seamlessly to
/// overflow/underflow-guarded [`add_scaled_row_product`] on extreme-exponent inputs.
pub(crate) fn apply_equilibrated_matvec<T: MixedPrecisionScalar>(
    original: MatrixView<'_, T>,
    eq: &Equilibration<f64>,
    gemv_scales_safe: bool,
    zj: &[T],
    w: &mut [T],
) -> Result<(), SolveError> {
    let mut zj_max = 0.0_f64;

    for &zv in zj {
        let a = zv.abs();

        if a > zj_max {
            zj_max = a;
        }
    }

    if zj_max == 0.0 {
        w.fill(T::ZERO);
        return Ok(());
    }

    if gemv_scales_safe && zj_max.is_finite() && (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&zj_max)
    {
        gemv(
            original,
            ConjTrans::NoTrans,
            VectorView::from_slice(zj),
            VectorViewMut::from_slice(w),
            Accum::Replace,
            T::ONE,
        )?;

        let mut all_finite = true;

        for (w_slot, &dr) in w.iter_mut().zip(&eq.row_scales) {
            let scaled = if dr == 1.0 {
                *w_slot
            } else {
                KernelScalar::div_fast(*w_slot, T::from_real(dr))
            };

            if !scaled.is_finite() {
                all_finite = false;
                break;
            }

            *w_slot = scaled;
        }

        if all_finite {
            return Ok(());
        }
    }

    for (i, w_slot) in w.iter_mut().enumerate() {
        let dr = eq.row_scales[i];
        let mut acc = ProductAccumulator::<T>::new();

        for (col, &z_col) in zj.iter().enumerate() {
            add_scaled_row_product(&mut acc, original[(i, col)], z_col, dr);
        }

        *w_slot = acc.rounded();
    }

    Ok(())
}

/// Compute extended-precision equilibrated residual `r_eq = D_r^{-1} (b - A * x)` in `FP64`
/// using [`ProductAccumulator`] directly in row-equilibrated space so tiny row scales never
/// underflow `A[i, j] * x[j]` before dividing by `D_r[i]`.
fn compute_equilibrated_residual_fp64_guarded<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    b: VectorView<'_, T>,
    x: &[T],
    eq: &Equilibration<f64>,
    r_eq_out: &mut [T],
) -> Result<f64, SolveError> {
    let n = x.len();
    let mut max_eq = 0.0_f64;

    for (i, slot) in r_eq_out.iter_mut().enumerate().take(n) {
        let dr = eq.row_scales[i];
        let mut acc = ProductAccumulator::<T>::new();

        if b[i] != T::ZERO {
            let b_dr = KernelScalar::div_fast(b[i], T::from_real(dr));

            if !b_dr.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            acc.add_term(b_dr);
        }

        for (j, &xj) in x.iter().enumerate().take(n) {
            sub_scaled_row_product(&mut acc, a[(i, j)], xj, dr);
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

/// Compute extended-precision equilibrated residual `r_eq = D_r^{-1} (b - A * x)` in `FP64`
/// using exact [`ProductAccumulator`] arithmetic. Uses a zero-allocation 16-row column-streaming
/// fast path on column-major matrices in normal exponent range (avoiding `O(n^2)` divisions and
/// cache-strided reads) and falls back to [`compute_equilibrated_residual_fp64_guarded`] for
/// extreme exponents.
pub(crate) fn compute_equilibrated_residual_fp64<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    b: VectorView<'_, T>,
    x: &[T],
    eq: &Equilibration<f64>,
    r_eq_out: &mut [T],
) -> Result<f64, SolveError> {
    const STRIP: usize = 16;

    let n = x.len();
    let mut x_max = 0.0_f64;
    let mut b_max = 0.0_f64;

    for i in 0..n {
        let ax = x[i].abs();

        if ax > x_max {
            x_max = ax;
        }

        let ab = b[i].abs();

        if ab > b_max {
            b_max = ab;
        }
    }

    let safe_direct = equilibration_gemv_safe(eq)
        && x_max.is_finite()
        && b_max.is_finite()
        && (x_max == 0.0 || (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&x_max))
        && (b_max == 0.0 || (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&b_max));

    if safe_direct && a.layout().row_stride() == 1 {
        let mut max_eq = 0.0_f64;
        let mut i0 = 0usize;

        while i0 < n {
            let rows = STRIP.min(n - i0);
            let mut accs = core::array::from_fn::<_, STRIP, _>(|_| ProductAccumulator::<T>::new());

            for (r, acc) in accs.iter_mut().enumerate().take(rows) {
                let bi = b[i0 + r];

                if bi != T::ZERO {
                    acc.add_term(bi);
                }
            }

            for (j, &xj) in x.iter().enumerate() {
                if xj == T::ZERO {
                    continue;
                }

                let col = a.column(j)?;

                if let Some(col_slice) = col.as_slice() {
                    let strip = &col_slice[i0..i0 + rows];

                    for (acc, &aij) in accs.iter_mut().zip(strip) {
                        acc.sub_product(aij, xj);
                    }
                } else {
                    for (r, acc) in accs.iter_mut().enumerate().take(rows) {
                        acc.sub_product(col[i0 + r], xj);
                    }
                }
            }

            for (r, acc) in accs.into_iter().enumerate().take(rows) {
                let raw = acc.rounded();
                let dr = eq.row_scales[i0 + r];
                let val = if dr == 1.0 {
                    raw
                } else {
                    KernelScalar::div_fast(raw, T::from_real(dr))
                };

                if !val.is_finite() {
                    return compute_equilibrated_residual_fp64_guarded(a, b, x, eq, r_eq_out);
                }

                r_eq_out[i0 + r] = val;
                let av = val.abs();

                if av > max_eq {
                    max_eq = av;
                }
            }

            i0 += rows;
        }

        return Ok(max_eq);
    }

    compute_equilibrated_residual_fp64_guarded(a, b, x, eq, r_eq_out)
}

/// Apply equilibrated low-precision LU solve `z = factor_scale * D_c^{-1} (L U)^{-1} P r_eq` into
/// `z_out` where `r_eq = D_r^{-1} r` has already been scaled into equilibrated residual space.
#[allow(clippy::too_many_arguments)]
fn apply_lu32_precond<T: MixedPrecisionScalar>(
    lu32: &Lu<T::Inner>,
    eq: &Equilibration<f64>,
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

    // Split only when a single scale would push a nonzero row below normal FP32 range.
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

        lu32.solve_vec_in_place(
            VectorViewMut::from_slice(work32),
            ConjTrans::NoTrans,
            exec,
            &mut *stack,
        )?;
        accumulate_scaled_solution(&eq.col_scales, work32, r_eq_scale, factor_scale, z_out)?;
        r_eq_scale = next_scale;
    }

    Ok(())
}

pub(crate) fn accumulate_scaled_solution<T: MixedPrecisionScalar>(
    col_scales: &[f64],
    work32: &[T::Inner],
    r_eq_scale: f64,
    factor_scale: f64,
    z_out: &mut [T],
) -> Result<(), SolveError> {
    for j in 0..work32.len() {
        if work32[j] == T::Inner::ZERO {
            continue;
        }

        let promoted = T::promote(work32[j]);
        let p = if factor_scale == 1.0 {
            promoted
        } else {
            let scaled = promoted.scale(factor_scale);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            scaled
        };

        let dc = col_scales[j];
        let dc_t = T::from_real(dc);
        let s1 = p.scale(r_eq_scale);

        let v = if s1.is_finite() && s1.abs() >= f64::MIN_POSITIVE {
            KernelScalar::div_fast(s1, dc_t)
        } else {
            let s2 = KernelScalar::div_fast(p, dc_t);

            if s2.is_finite() && s2.abs() >= f64::MIN_POSITIVE {
                s2.scale(r_eq_scale)
            } else {
                let ratio = r_eq_scale / dc;

                if !ratio.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                p.scale(ratio)
            }
        };

        z_out[j] += v;

        if !z_out[j].is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok(())
}

/// Reusable Ruiz-equilibrated low-precision (`FP32`, `FP16`, or `BF16`) LU factorization paired
/// with `FP64` iterative refinement and Carson–Higham 3-precision `GMRES-IR`.
///
/// Reuse storage through [`MixedLuWorkspace`].
#[derive(Clone, Debug)]
pub struct MixedLu<T: MixedPrecisionScalar> {
    n: usize,
    factor_precision: MixedFactorPrecision,
    factor_scale: f64,
    equilibration: Equilibration<f64>,
    lu32: Lu<T::Inner>,
    work64: Mat<T>,
    a32: Mat<T::Inner>,
    row_nz: Vec<bool>,
    col_nz: Vec<bool>,
}

impl<T: MixedPrecisionScalar> MixedLu<T> {
    /// Construct an empty [`MixedLu<T>`] workspace ready for [`MixedLuWorkspace::factor`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            n: 0,
            factor_precision: MixedFactorPrecision::Fp32,
            factor_scale: 1.0,
            equilibration: Equilibration::empty(),
            lu32: Lu::empty(),
            work64: Mat::empty(),
            a32: Mat::empty(),
            row_nz: Vec::new(),
            col_nz: Vec::new(),
        }
    }

    /// Scratch memory required only for [`MixedLu::factor`] and [`MixedLuWorkspace::factor`]
    /// using default (`FP32`) precision.
    pub fn factor_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        Lu::<T::Inner>::factor_scratch_req(n, exec)
    }

    /// Scratch memory required for [`MixedLu::factor_with_options`] and
    /// [`MixedLuWorkspace::factor_with_options`].
    pub fn factor_scratch_req_with_options(
        n: usize,
        options: MixedLuOptions,
        exec: Executor<'_>,
    ) -> StackReq {
        match options.factor_precision {
            MixedFactorPrecision::Fp32 => Lu::<T::Inner>::factor_scratch_req(n, exec),
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => {
                lowprec_lu_factor_scratch_req::<T>(n, exec)
            }
        }
    }

    /// Scratch memory required for [`MixedLu::factor`], [`MixedLuWorkspace::factor`],
    /// [`MixedLu::solve_with_original`], or [`MixedLu::solve_equilibrated`]
    /// (covers default options, low-precision factorization scratch, and up to `24` FGMRES steps
    /// with zero heap allocation).
    pub fn scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        let defaults = MixedLuOptions::default();
        Self::scratch_req_with_options(
            n,
            MixedLuOptions {
                max_fgmres_steps: defaults.max_fgmres_steps.max(DEFAULT_SCRATCH_FGMRES_STEPS),
                ..defaults
            },
            exec,
        )
        .or(lowprec_lu_factor_scratch_req::<T>(n, exec))
    }

    /// Size the shared workspace for factorization, refinement and direct fallback.
    pub fn scratch_req_with_options(
        n: usize,
        options: MixedLuOptions,
        exec: Executor<'_>,
    ) -> StackReq {
        Self::factor_scratch_req_with_options(n, options, exec)
            .or(Self::solve_scratch_req(n, options, exec))
            .or(Self::fallback_req(n, exec))
    }

    fn fallback_req(n: usize, exec: Executor<'_>) -> StackReq {
        Lu::<T>::factor_scratch_req(n, exec)
            .or(Lu::<T>::solve_scratch_req_for(n, 1, exec))
            .or(Lu::<T>::refine_scratch_req(n, exec))
    }

    /// Workspace for allocation-free [`Self::solve_with_original`], including
    /// the largest permitted GMRES basis. Set `max_fgmres_steps` to zero for IR alone.
    pub fn solve_scratch_req(n: usize, options: MixedLuOptions, exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        let lu32_solve_req = Lu::<T::Inner>::solve_scratch_req_for(n, 1, exec);
        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let ir_req = v
            .and(v)
            .and(v)
            .and(v)
            .and(StackReq::new_aligned::<T::Inner>(n, LANE_ALIGN));
        let fgmres_req = FlexibleArnoldiCycle::<T>::scratch_req(n, options.max_fgmres_steps);

        ir_req.and(fgmres_req).and(lu32_solve_req)
    }

    /// One-shot mixed-precision factorization with the default `FP32` precision and Ruiz sweep
    /// budget (`5`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, demotion underflows
    /// into singularity ([`SolveError::OutOfRange`]), or allocation fails.
    pub fn new(a: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::factor(
            a,
            MixedLuOptions::default().ruiz_sweeps,
            Executor::Seq,
            &mut gemmstone_core::MemBuffer::new(StackReq::EMPTY),
        )
    }

    /// Equilibrate `a` in `FP64` via multi-pass Ruiz scaling and factor `A_hat` in `FP32` (`SME2`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, demotion underflows
    /// into singularity ([`SolveError::OutOfRange`]), scratch is insufficient, allocation fails,
    /// or execution is cancelled.
    pub fn factor<'s>(
        a: MatrixView<'_, T>,
        ruiz_sweeps: usize,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::factor_with_options(
            a,
            MixedLuOptions {
                ruiz_sweeps,
                ..MixedLuOptions::default()
            },
            exec,
            scratch,
        )
    }

    /// Equilibrate `a` in `FP64` via multi-pass Ruiz scaling and factor `A_hat` in the precision
    /// specified by `options.factor_precision` (`Fp32`, `Fp16`, or `Bf16`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, low-precision scaling
    /// or demotion overflows/underflows into singularity ([`SolveError::OutOfRange`]), scratch is
    /// insufficient, allocation fails, or execution is cancelled.
    pub fn factor_with_options<'s>(
        a: MatrixView<'_, T>,
        options: MixedLuOptions,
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
        mixed.factor_into_with_options(a, options, exec, &mut *stack)?;

        Ok(mixed)
    }

    /// Equilibrate `a` and factor in `options.factor_precision` into `self`, reusing all owned
    /// equilibration and factor buffers with **zero heap allocations** on warm calls.
    pub(crate) fn factor_into_with_options(
        &mut self,
        a: MatrixView<'_, T>,
        options: MixedLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = a.nrows();

        match options.factor_precision {
            MixedFactorPrecision::Fp32 => {
                let had_underflow = equilibrate_and_demote_into(
                    a,
                    options.ruiz_sweeps,
                    &mut self.equilibration,
                    &mut self.work64,
                    &mut self.a32,
                    &mut self.row_nz,
                    &mut self.col_nz,
                )?;

                match self.lu32.factor_with_pivot_tol_into(
                    self.a32.view(),
                    false,
                    Some(0.0),
                    exec,
                    &mut *stack,
                ) {
                    Ok(()) => {}
                    Err(SolveError::Numeric(gemmstone_core::NumericError::Singular { .. }))
                        if had_underflow =>
                    {
                        return Err(SolveError::OutOfRange);
                    }
                    Err(e) => return Err(e),
                }

                self.n = n;
                self.factor_precision = MixedFactorPrecision::Fp32;
                self.factor_scale = 1.0;

                Ok(())
            }
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => {
                let format = options
                    .factor_precision
                    .lowprec_format()
                    .expect("lowprec format");

                if n == 0 {
                    self.equilibration.row_scales.clear();
                    self.equilibration.col_scales.clear();
                    self.lu32.factor_custom_into(0, |_, _| Ok(()))?;
                    self.n = 0;
                    self.factor_precision = options.factor_precision;
                    self.factor_scale = 1.0;

                    return Ok(());
                }

                self.work64.try_resize_and_copy_from(a)?;
                let max_sweeps = options.ruiz_sweeps.min(RUIZ_MAX_SWEEPS);
                let _had_underflow = self
                    .equilibration
                    .compute_and_apply_tracked_reuse(self.work64.view_mut(), max_sweeps)?;

                let mut max_abs = 0.0_f64;

                for i in 0..n {
                    for j in 0..n {
                        let v = self.work64[(i, j)];

                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let av = v.abs();

                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }

                if max_abs == 0.0 {
                    return Err(SolveError::singular(0));
                }

                // Higham–Pranesh–Zounon (2019) global safe scaling:
                // FP16 starts at theta_max = 0.1 * 65504 and backs off on growth overflow;
                // BF16 has full FP32 exponent range so theta_max = 1.0 is already safe.
                let theta_candidates: &[f64] = match options.factor_precision {
                    MixedFactorPrecision::Fp16 => &[FP16_SAFE_THETA_MAX, 64.0, 1.0],
                    MixedFactorPrecision::Bf16 => &[1.0],
                    MixedFactorPrecision::Fp32 => unreachable!(),
                };

                let mut last_err = SolveError::OutOfRange;

                for &theta_max in theta_candidates {
                    let scale = theta_max / max_abs;

                    if !scale.is_finite() || scale == 0.0 {
                        last_err = SolveError::OutOfRange;
                        continue;
                    }

                    let work64_view = self.work64.view();
                    let attempt = self.lu32.factor_custom_into(n, |mut factors, row_perm| {
                        for j in 0..n {
                            for i in 0..n {
                                factors[(i, j)] =
                                    demote_scaled_lowprec(work64_view[(i, j)], scale, format)?;
                            }
                        }

                        factor_lowprec_lu_blocked::<T>(format, factors, row_perm, exec, stack)
                    });

                    match attempt {
                        Ok(()) => {
                            self.n = n;
                            self.factor_precision = options.factor_precision;
                            self.factor_scale = scale;

                            return Ok(());
                        }
                        Err(SolveError::Numeric(gemmstone_core::NumericError::OutOfRange)) => {
                            last_err = SolveError::OutOfRange;
                        }
                        Err(e) => return Err(e),
                    }
                }

                Err(last_err)
            }
        }
    }

    /// Order of the last successfully factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Inner factorization precision used to build this [`MixedLu`] preconditioner.
    #[inline]
    pub fn factor_precision(&self) -> MixedFactorPrecision {
        self.factor_precision
    }

    /// Double-precision row and column divisors applied before demotion.
    #[inline]
    pub fn equilibration(&self) -> &Equilibration<f64> {
        &self.equilibration
    }

    /// Solve `A * x = b` using this equilibrated low-precision factorization + `FP64` iterative
    /// refinement and automatic `GMRES-IR` escalation (`FP64` right-preconditioned FGMRES via
    /// [`FlexibleArnoldiCycle`]). Supply [`Self::solve_scratch_req`] to avoid a temporary
    /// allocation.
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
        options: MixedLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedSolveReport, SolveError> {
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
            return Ok(MixedSolveReport {
                mode: MixedSolveMode::for_ir(self.factor_precision),
                ir_iterations: 0,
                fgmres_iterations: 0,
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
                KernelScalar::div_fast(rhs[i], T::from_real(self.equilibration.row_scales[i]))
            };

            if !ri.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            r_eq[i] = ri;
        }

        apply_lu32_precond(
            &self.lu32,
            &self.equilibration,
            self.factor_scale,
            &r_eq,
            &mut x,
            &mut work32,
            exec,
            ws_stack,
        )?;
        let mut omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
        let mut ir_iters = 0usize;

        // Stage 1: Classic FP64 iterative refinement
        for step in 1..=options.max_ir_steps {
            exec.check_cancelled()?;

            if omega <= ir_stop_tol {
                break;
            }

            let prev_r_eq = compute_equilibrated_residual_fp64(
                original,
                rhs,
                &x,
                &self.equilibration,
                &mut r_eq,
            )?;
            apply_lu32_precond(
                &self.lu32,
                &self.equilibration,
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

            let cand_omega =
                componentwise_backward_error(original, rhs, VectorView::from_slice(&cand))?;

            if cand_omega < omega {
                let improved_ratio = cand_omega / omega.max(f64::MIN_POSITIVE);
                x.copy_from_slice(&cand);
                omega = cand_omega;
                ir_iters = step;

                if omega <= ir_stop_tol {
                    break;
                }

                if improved_ratio > 0.5 {
                    let next_r_eq = compute_equilibrated_residual_fp64(
                        original,
                        rhs,
                        &x,
                        &self.equilibration,
                        &mut r_eq,
                    )?;

                    if !(next_r_eq.is_finite() && next_r_eq < 0.1 * prev_r_eq) {
                        break;
                    }
                }
            } else if cand_omega == omega {
                let next_r_eq = compute_equilibrated_residual_fp64(
                    original,
                    rhs,
                    &cand,
                    &self.equilibration,
                    &mut r_eq,
                )?;

                if next_r_eq.is_finite() && next_r_eq < 0.1 * prev_r_eq {
                    x.copy_from_slice(&cand);
                    ir_iters = step;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        if omega <= target_tol {
            for j in 0..n {
                sol[j] = x[j];
            }

            return Ok(MixedSolveReport {
                mode: MixedSolveMode::for_ir(self.factor_precision),
                ir_iterations: ir_iters,
                fgmres_iterations: 0,
                backward_error: omega,
                converged: true,
            });
        }

        // Stage 2: Carson–Higham 3-precision right-preconditioned FGMRES (`GMRES-IR`).
        // If the initial low-precision solve overshot (omega > 1), reset to x = 0 before GMRES.
        let mut fgmres_iters = 0usize;

        if options.max_fgmres_steps > 0 {
            let gemv_scales_safe = equilibration_gemv_safe(&self.equilibration);

            if !omega.is_finite() || omega > 1.0 {
                x.fill(T::ZERO);
                omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
            }

            while fgmres_iters < options.max_fgmres_steps && omega > target_tol {
                let remaining = options.max_fgmres_steps - fgmres_iters;
                let prev_omega = omega;
                compute_equilibrated_residual_fp64(
                    original,
                    rhs,
                    &x,
                    &self.equilibration,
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
                        let mut converged_cand_omega: Option<f64> = None;

                        loop {
                            exec.check_cancelled()?;
                            let result = cycle.advance(|vj, zj, w| {
                                apply_lu32_precond(
                                    &self.lu32,
                                    &self.equilibration,
                                    self.factor_scale,
                                    vj,
                                    zj,
                                    &mut work32,
                                    exec,
                                    sub_stack,
                                )?;

                                apply_equilibrated_matvec(
                                    original,
                                    &self.equilibration,
                                    gemv_scales_safe,
                                    zj,
                                    w,
                                )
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
                                && let Ok(co) = componentwise_backward_error(
                                    original,
                                    rhs,
                                    VectorView::from_slice(&cand),
                                )
                                && co <= target_tol
                            {
                                converged_cand_omega = Some(co);
                                break;
                            }

                            if step.est_residual <= 1e-12 * beta {
                                break;
                            }
                        }

                        if let Some(cand_omega) = converged_cand_omega {
                            if cand_omega < omega {
                                x.copy_from_slice(&cand);
                                omega = cand_omega;
                            }
                        } else if cycle.steps_done() > 0
                            && cycle.write_candidate(&x, &mut cand).is_ok()
                            && let Ok(cand_omega) = componentwise_backward_error(
                                original,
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

        Ok(MixedSolveReport {
            mode: if fgmres_iters > 0 {
                MixedSolveMode::for_fgmres(self.factor_precision)
            } else {
                MixedSolveMode::for_ir(self.factor_precision)
            },
            ir_iterations: ir_iters,
            fgmres_iterations: fgmres_iters,
            backward_error: omega,
            converged: omega <= target_tol,
        })
    }

    /// One-shot Ruiz-equilibrated `FP32 -> FP64` dense solve with automatic `GMRES-IR` escalation
    /// and guaranteed `FP64` fallback (`componentwise_backward_error <= 64 * n * f64::EPSILON`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, `rhs` or `sol` length
    /// mismatches, scratch is insufficient, execution is cancelled, or even the `FP64` fallback
    /// fails to meet the target backward error ([`SolveError::Inaccurate`]).
    pub fn solve_equilibrated<'s>(
        a: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedSolveReport, SolveError> {
        Self::solve_equilibrated_with_options(a, rhs, sol, MixedLuOptions::default(), exec, scratch)
    }

    /// Configurable one-shot Ruiz-equilibrated mixed-precision solve (`Fp32`, `Fp16`, or `Bf16`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, `rhs` or `sol` length
    /// mismatches, `options` are invalid, scratch is insufficient, execution is cancelled, or the
    /// final backward error exceeds the target tolerance ([`SolveError::Inaccurate`]).
    pub fn solve_equilibrated_with_options<'s>(
        a: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        options: MixedLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedSolveReport, SolveError> {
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
            return Ok(MixedSolveReport {
                mode: MixedSolveMode::Fp64Direct,
                ir_iterations: 0,
                fgmres_iterations: 0,
                backward_error: 0.0,
                converged: true,
            });
        }

        let try_mixed = options.force_mixed
            || options.factor_precision != MixedFactorPrecision::Fp32
            || n >= T::default_min_dim(exec);

        if try_mixed {
            let work_stack = &mut *stack;

            if let Ok(mixed) = Self::factor_with_options(a, options, exec, &mut *work_stack)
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

        // Guaranteed full-FP64 fallback (equilibrated Lu<T> + iterative refinement).
        let lu64 = Lu::<T>::factor_with_scratch(
            a,
            crate::LuOptions::default().pivot_tolerance(0.0),
            exec,
            &mut *stack,
        )?;

        for i in 0..n {
            sol[i] = rhs[i];
        }

        lu64.solve_vec_in_place(sol.reborrow(), ConjTrans::NoTrans, exec, &mut *stack)?;
        let ref_rep = lu64.refine_in_place(a, rhs, sol.reborrow(), 3, exec, &mut *stack)?;

        if !ref_rep.final_backward_error.is_finite() || ref_rep.final_backward_error > target_tol {
            return Err(SolveError::Inaccurate);
        }

        Ok(MixedSolveReport {
            mode: MixedSolveMode::Fp64Direct,
            ir_iterations: ref_rep.iterations,
            fgmres_iterations: 0,
            backward_error: ref_rep.final_backward_error,
            converged: ref_rep.final_backward_error <= target_tol,
        })
    }
}

/// Reusable factor storage for [`MixedLu`]. Only a successful update yields a factor.
pub struct MixedLuWorkspace<T: MixedPrecisionScalar> {
    factor: MixedLu<T>,
    valid: bool,
}

/// A factor borrowed until the next mutable use of the workspace.
pub type MixedLuRef<'a, T> = &'a MixedLu<T>;

impl<T: MixedPrecisionScalar> Default for MixedLuWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: MixedPrecisionScalar> MixedLuWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: MixedLu::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<MixedLuRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and check scratch before any buffers are overwritten (default `FP32` factor).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, demotion underflows
    /// into singularity ([`SolveError::OutOfRange`]), scratch is insufficient, allocation fails,
    /// or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        a: MatrixView<'_, T>,
        ruiz_sweeps: usize,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<MixedLuRef<'_, T>, SolveError> {
        self.factor_with_options(
            a,
            MixedLuOptions {
                ruiz_sweeps,
                ..MixedLuOptions::default()
            },
            ctx,
        )
    }

    /// Reuse storage and factor `a` under explicit [`MixedLuOptions`] (`Fp32`, `Fp16`, or `Bf16`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, low-precision scaling
    /// or demotion overflows/underflows into singularity ([`SolveError::OutOfRange`]), scratch is
    /// insufficient, allocation fails, or execution is cancelled.
    pub fn factor_with_options<'c>(
        &mut self,
        a: MatrixView<'_, T>,
        options: MixedLuOptions,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<MixedLuRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let stack = scratch.try_as_stack(MixedLu::<T>::factor_scratch_req_with_options(
            a.nrows(),
            options,
            exec,
        ))?;
        self.valid = false;
        self.factor
            .factor_into_with_options(a, options, exec, &mut *stack)?;
        self.valid = true;

        Ok(&self.factor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equilibrate_respects_caller_ruiz_sweeps_instead_of_forcing_max() {
        let a = Mat::from_row_major_vec(
            3,
            3,
            vec![
                1e8_f64, 1.0, 1e-4, //
                1.0, 1e-2, 1.0, //
                1e-4, 1.0, 1e6, //
            ],
        )
        .unwrap();

        let mut eq1 = Equilibration::empty();
        let mut w1 = Mat::zeros(0, 0);
        let mut a32_1 = Mat::zeros(0, 0);
        let mut rnz = Vec::new();
        let mut cnz = Vec::new();
        equilibrate_and_demote_into(
            a.view(),
            1,
            &mut eq1,
            &mut w1,
            &mut a32_1,
            &mut rnz,
            &mut cnz,
        )
        .unwrap();

        let mut eq10 = Equilibration::empty();
        let mut w10 = Mat::zeros(0, 0);
        let mut a32_10 = Mat::zeros(0, 0);
        equilibrate_and_demote_into(
            a.view(),
            RUIZ_MAX_SWEEPS,
            &mut eq10,
            &mut w10,
            &mut a32_10,
            &mut rnz,
            &mut cnz,
        )
        .unwrap();

        assert_ne!(
            eq1.row_scales, eq10.row_scales,
            "ruiz_sweeps=1 must stop after 1 sweep rather than running RUIZ_MAX_SWEEPS"
        );
    }
}
