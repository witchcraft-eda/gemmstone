//! Automatic condition-number-driven adaptive-precision linear solver (`FP16`/`BF16`/`FP32`
//! GMRES-IR -> `FP64` LU + compensated iterative refinement -> `~105`-bit `DoubleDouble` silent
//! escalation).
//!
//! [`AdaptiveSolver`] automatically selects the lowest numerical precision capable of certifying
//! both componentwise backward error and estimated forward error for `A x = b` (single or
//! multiple right-hand sides, `f64` or `Complex<f64>`):
//!
//! 1. **Stage 1 (Reduced-precision `GMRES-IR`, when `mixed-lu` is enabled)**: estimates the 1-norm
//!    reciprocal condition number `rcond_1` in `O(n^2)` on an equilibrated `FP16`/`BF16` or `FP32`
//!    factorization via Hager–Higham [`crate::rcond::estimate_rcond_1_with`] and returns directly
//!    when `1 / rcond_1` and the achieved backward/forward error satisfy [`AdaptiveOptions`].
//! 2. **Stage 2 (`FP64` `Lu` + compensated `ProductAccumulator` IR)**: factors `A` with damped
//!    Ruiz equilibration, computes exact Hager–Higham `rcond_1`, solves in `FP64`, and runs
//!    compensated `ProductAccumulator` iterative refinement whenever needed to certify the forward
//!    error bound.
//! 3. **Stage 3 (`~105`-bit `DoubleDouble` silent escalation, when `double-double` is enabled)**:
//!    triggers transparently when `cond_1(A) > fp64_max_cond`, when `FP64` cannot certify
//!    `target_forward_error`, or when `FP64` [`Lu`] encounters near-singularity on a non-singular
//!    ultra-ill-conditioned system. Real systems promote losslessly to `n × n` `DoubleDouble`, and
//!    `Complex<f64>` systems solve the exact equivalent `2n × 2n` real block system via `DdLu`
//!    with a `DoubleDouble` refinement step before rounding back.
#![forbid(unsafe_code)]

use crate::col::Col;
use crate::error::{ConjTrans, SolveError};
use crate::lu::{Lu, LuOptions};
use crate::mat::Mat;
use crate::rcond::matrix_norm_1;
use crate::refine::{componentwise_backward_error, compute_residual_scaled_trans};
use alloc::vec;
#[cfg(any(feature = "mixed-lu", feature = "double-double"))]
use gemmstone_core::Zero;
use gemmstone_core::{
    Complex, Executor, KernelScalar, MatrixView, MatrixViewMut, NumericError, VectorView,
};

#[cfg(feature = "double-double")]
use crate::double_double::{DdLu, DoubleDouble};
#[cfg(feature = "double-double")]
use crate::rcond::{estimate_rcond_1_with, rcond_estimate_scratch_req};
#[cfg(feature = "double-double")]
use alloc::vec::Vec;
#[cfg(feature = "double-double")]
use gemmstone_core::{MemBuffer, MemStack, One, StackReq};

#[cfg(feature = "mixed-lu")]
use crate::equilibrate::{Equilibration, RUIZ_MAX_SWEEPS};
#[cfg(feature = "mixed-lu")]
use crate::error::{Diag, OpSide, Side};
#[cfg(feature = "mixed-lu")]
use crate::mixed_lu::{
    MixedFactorPrecision, MixedPrecisionScalar, accumulate_scaled_solution, add_scaled_row_product,
    decode_lowprec_f32, demote_scaled_lowprec, encode_f32_lowprec, lowprec_block_size,
    sub_scaled_row_product,
};
#[cfg(feature = "mixed-lu")]
use crate::trsm::{trsm, trsm_scratch_req};
#[cfg(feature = "mixed-lu")]
use gemmstone_core::scaled::ProductAccumulator;
#[cfg(feature = "mixed-lu")]
use gemmstone_core::{Arithmetic, LANE_ALIGN, VectorViewMut};
#[cfg(feature = "mixed-lu")]
use gemmstone_kernels::{Accum, LowPrecFormat, gemm_lowprec_to_f32};
#[cfg(feature = "mixed-lu")]
use gemmstone_krylov::cycle::FlexibleArnoldiCycle;

/// Conservative `DoubleDouble` residual unit (`~1e-31`) used as the residual-precision floor
/// for compensated iterative refinement and `DoubleDoubleLu` forward-error estimation.
const DD_RESIDUAL_UNIT: f64 = 1.0e-31;

#[cfg(feature = "double-double")]
const DD_EPS_F64: f64 = 2.465_190_328_815_662e-32;

#[cfg(feature = "double-double")]
const DD_EQUIL_EXP_LIMIT: i32 = 480;

#[cfg(feature = "mixed-lu")]
const LOWPREC_TILE: usize = 128;

#[cfg(feature = "mixed-lu")]
const FP16_MAX: f64 = 65_504.0;

#[cfg(feature = "mixed-lu")]
const FP16_SAFE_THETA_MAX: f64 = 0.1 * FP16_MAX;

#[cfg(feature = "mixed-lu")]
const STAGE1_RUIZ_SWEEPS: usize = 5;

#[cfg(feature = "mixed-lu")]
const STAGE1_MAX_IR_STEPS: usize = 4;

#[cfg(feature = "mixed-lu")]
const STAGE1_FP32_FGMRES_STEPS: usize = 8;

#[cfg(feature = "mixed-lu")]
const STAGE1_LOWPREC_FGMRES_STEPS: usize = 24;

/// Numerical precision path that delivered the certified [`AdaptiveSolver`] solution.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdaptiveMode {
    /// Equilibrated `FP16` blocked LU paired with `FP64` iterative refinement / `GMRES-IR`.
    Fp16GmresIr,
    /// Equilibrated `BF16` blocked LU paired with `FP64` iterative refinement / `GMRES-IR`.
    Bf16GmresIr,
    /// Equilibrated `FP32` LU paired with `FP64` iterative refinement / `GMRES-IR`.
    Fp32GmresIr,
    /// Equilibrated `FP64` [`Lu`] direct solve without additional iterative refinement steps.
    Fp64Lu,
    /// Equilibrated `FP64` [`Lu`] paired with compensated `ProductAccumulator` iterative
    /// refinement.
    Fp64Refined,
    /// Silent escalation to `~105`-bit [`crate::double_double::DdLu`] with `DoubleDouble`
    /// iterative refinement (using an exact `2n × 2n` real block formulation for `Complex<f64>`).
    #[cfg(feature = "double-double")]
    DoubleDoubleLu,
}

/// Configuration for [`AdaptiveSolver::solve_with_options`] and
/// [`AdaptiveSolver::solve_mat_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveOptions {
    /// Componentwise backward-error limit (`None` defaults to `64 * n * f64::EPSILON`).
    pub target_backward_error: Option<f64>,
    /// Target relative forward-error threshold (default `1e-13`). When the estimated forward error
    /// exceeds this threshold, [`AdaptiveSolver`] refines or escalates to higher precision.
    pub target_forward_error: f64,
    /// Maximum estimated 1-norm condition number permitted for `FP16`/`BF16` `GMRES-IR`
    /// (default `5e2`).
    pub fp16_max_cond: f64,
    /// Maximum estimated 1-norm condition number permitted for `FP32` `GMRES-IR` (default `1e6`).
    pub fp32_max_cond: f64,
    /// Maximum estimated 1-norm condition number permitted before escalating immediately from
    /// `FP64` to `DoubleDouble` (default `1e11`).
    pub fp64_max_cond: f64,
    /// Minimum matrix order `n` for attempting Stage 1 reduced-precision `GMRES-IR` (default
    /// `64`).
    pub min_lowprec_dim: usize,
    /// Whether Stage 1 reduced-precision `FP16`/`BF16`/`FP32` `GMRES-IR` is enabled (default
    /// `true`).
    pub allow_reduced_precision: bool,
    /// When `true`, try `BF16` before `FP32` instead of `FP16` in Stage 1 (default `false`).
    pub prefer_bf16_over_fp16: bool,
    /// Whether silent escalation to `~105`-bit `DoubleDouble` is permitted when `double-double`
    /// is compiled in (default `true`).
    pub allow_double_double_escalation: bool,
    /// Maximum number of compensated `ProductAccumulator` iterative refinement steps in Stage 2
    /// (`FP64`, default `6`).
    pub max_fp64_ir_steps: usize,
}

impl Default for AdaptiveOptions {
    fn default() -> Self {
        Self {
            target_backward_error: None,
            target_forward_error: 1.0e-13,
            fp16_max_cond: 5.0e2,
            fp32_max_cond: 1.0e6,
            fp64_max_cond: 1.0e11,
            min_lowprec_dim: 64,
            allow_reduced_precision: true,
            prefer_bf16_over_fp16: false,
            allow_double_double_escalation: true,
            max_fp64_ir_steps: 6,
        }
    }
}

impl AdaptiveOptions {
    /// Override the componentwise backward-error limit.
    #[inline]
    #[must_use]
    pub const fn target_backward_error(mut self, tol: f64) -> Self {
        self.target_backward_error = Some(tol);
        self
    }

    /// Set the target relative forward-error bound.
    #[inline]
    #[must_use]
    pub const fn target_forward_error(mut self, tol: f64) -> Self {
        self.target_forward_error = tol;
        self
    }

    /// Set the maximum condition number permitted for `FP16`/`BF16` `GMRES-IR`.
    #[inline]
    #[must_use]
    pub const fn fp16_max_cond(mut self, max_cond: f64) -> Self {
        self.fp16_max_cond = max_cond;
        self
    }

    /// Set the maximum condition number permitted for `FP32` `GMRES-IR`.
    #[inline]
    #[must_use]
    pub const fn fp32_max_cond(mut self, max_cond: f64) -> Self {
        self.fp32_max_cond = max_cond;
        self
    }

    /// Set the maximum condition number permitted before escalating to `DoubleDouble`.
    #[inline]
    #[must_use]
    pub const fn fp64_max_cond(mut self, max_cond: f64) -> Self {
        self.fp64_max_cond = max_cond;
        self
    }

    /// Set the minimum matrix order `n` for attempting Stage 1 reduced-precision `GMRES-IR`.
    #[inline]
    #[must_use]
    pub const fn min_lowprec_dim(mut self, min_dim: usize) -> Self {
        self.min_lowprec_dim = min_dim;
        self
    }

    /// Enable or disable Stage 1 reduced-precision (`FP16`/`BF16`/`FP32`) dispatch.
    #[inline]
    #[must_use]
    pub const fn allow_reduced_precision(mut self, allow: bool) -> Self {
        self.allow_reduced_precision = allow;
        self
    }

    /// Choose `BF16` instead of `FP16` as the lowest precision tried in Stage 1.
    #[inline]
    #[must_use]
    pub const fn prefer_bf16_over_fp16(mut self, prefer: bool) -> Self {
        self.prefer_bf16_over_fp16 = prefer;
        self
    }

    /// Enable or disable silent escalation to `~105`-bit `DoubleDouble`.
    #[inline]
    #[must_use]
    pub const fn allow_double_double_escalation(mut self, allow: bool) -> Self {
        self.allow_double_double_escalation = allow;
        self
    }

    /// Set the maximum number of compensated `FP64` iterative refinement steps.
    #[inline]
    #[must_use]
    pub const fn max_fp64_ir_steps(mut self, steps: usize) -> Self {
        self.max_fp64_ir_steps = steps;
        self
    }

    /// Validate all numeric thresholds in `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any configured tolerance or condition threshold is
    /// negative or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if let Some(tol) = self.target_backward_error
            && (!tol.is_finite() || tol < 0.0)
        {
            return Err(SolveError::InvalidOption {
                name: "target_backward_error",
                requirement: "finite and nonnegative",
            });
        }

        if !self.target_forward_error.is_finite() || self.target_forward_error < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "target_forward_error",
                requirement: "finite and nonnegative",
            });
        }

        if !self.fp16_max_cond.is_finite() || self.fp16_max_cond < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "fp16_max_cond",
                requirement: "finite and nonnegative",
            });
        }

        if !self.fp32_max_cond.is_finite() || self.fp32_max_cond < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "fp32_max_cond",
                requirement: "finite and nonnegative",
            });
        }

        if !self.fp64_max_cond.is_finite() || self.fp64_max_cond < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "fp64_max_cond",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }

    #[inline]
    fn resolved_backward_error(&self, n: usize) -> f64 {
        self.target_backward_error
            .unwrap_or(64.0 * (n.max(1) as f64) * f64::EPSILON)
    }
}

/// Diagnostic summary returned by [`AdaptiveSolver`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveReport {
    /// Numerical precision path that produced the returned solution.
    pub mode: AdaptiveMode,
    /// Estimated 1-norm condition number `1 / rcond_1` (`f64::INFINITY` if `rcond_1 == 0`).
    pub estimated_cond_1: f64,
    /// Estimated 1-norm reciprocal condition number `0 <= rcond_1 <= 1`.
    pub rcond_1: f64,
    /// Worst componentwise backward error across all right-hand side columns.
    pub backward_error: f64,
    /// Estimated relative forward error (`estimated_cond_1 * backward_error`, tightened by
    /// compensated iterative refinement certification or `estimated_cond_1 * 1e-31` in
    /// `DoubleDoubleLu`).
    pub estimated_forward_error: f64,
    /// Number of precision escalations performed before certifying the solution.
    pub escalations: usize,
    /// Total iterative refinement and `GMRES-IR` iterations performed by the winning stage.
    pub refinement_iterations: usize,
}

mod sealed {
    use super::*;

    pub trait Sealed: KernelScalar<Real = f64> + Sized {
        #[cfg(feature = "mixed-lu")]
        fn try_stage1_reduced(
            a: MatrixView<'_, Self>,
            rhs: MatrixView<'_, Self>,
            norm_1: f64,
            target_berr: f64,
            opts: AdaptiveOptions,
            exec: Executor<'_>,
            escalations: &mut usize,
        ) -> Result<Option<(Mat<Self>, AdaptiveReport)>, SolveError>;

        #[cfg(feature = "double-double")]
        fn solve_stage3_double_double(
            a: MatrixView<'_, Self>,
            rhs: MatrixView<'_, Self>,
            norm_1: f64,
            known_rcond_1: Option<f64>,
            escalations: usize,
            exec: Executor<'_>,
        ) -> Result<(Mat<Self>, AdaptiveReport), SolveError>;
    }

    impl Sealed for f64 {
        #[cfg(feature = "mixed-lu")]
        fn try_stage1_reduced(
            a: MatrixView<'_, Self>,
            rhs: MatrixView<'_, Self>,
            norm_1: f64,
            target_berr: f64,
            opts: AdaptiveOptions,
            exec: Executor<'_>,
            escalations: &mut usize,
        ) -> Result<Option<(Mat<Self>, AdaptiveReport)>, SolveError> {
            try_stage1_reduced_impl(a, rhs, norm_1, target_berr, opts, exec, escalations)
        }

        #[cfg(feature = "double-double")]
        fn solve_stage3_double_double(
            a: MatrixView<'_, Self>,
            rhs: MatrixView<'_, Self>,
            norm_1: f64,
            known_rcond_1: Option<f64>,
            escalations: usize,
            exec: Executor<'_>,
        ) -> Result<(Mat<Self>, AdaptiveReport), SolveError> {
            solve_stage3_dd_real(a, rhs, norm_1, known_rcond_1, escalations, exec)
        }
    }

    impl Sealed for Complex<f64> {
        #[cfg(feature = "mixed-lu")]
        fn try_stage1_reduced(
            a: MatrixView<'_, Self>,
            rhs: MatrixView<'_, Self>,
            norm_1: f64,
            target_berr: f64,
            opts: AdaptiveOptions,
            exec: Executor<'_>,
            escalations: &mut usize,
        ) -> Result<Option<(Mat<Self>, AdaptiveReport)>, SolveError> {
            try_stage1_reduced_impl(a, rhs, norm_1, target_berr, opts, exec, escalations)
        }

        #[cfg(feature = "double-double")]
        fn solve_stage3_double_double(
            a: MatrixView<'_, Self>,
            rhs: MatrixView<'_, Self>,
            norm_1: f64,
            known_rcond_1: Option<f64>,
            escalations: usize,
            exec: Executor<'_>,
        ) -> Result<(Mat<Self>, AdaptiveReport), SolveError> {
            solve_stage3_dd_complex(a, rhs, norm_1, known_rcond_1, escalations, exec)
        }
    }
}

/// Sealed trait for `FP64` scalars supported by [`AdaptiveSolver`] (`f64` and `Complex<f64>`).
pub trait AdaptiveScalar: sealed::Sealed + KernelScalar<Real = f64> {}

impl AdaptiveScalar for f64 {}
impl AdaptiveScalar for Complex<f64> {}

/// Automatic condition-number-driven adaptive-precision dense linear solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct AdaptiveSolver;

impl AdaptiveSolver {
    /// Solve `A x = b` with default [`AdaptiveOptions`] on [`Executor::Seq`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is non-square, `b.len() != a.nrows()`, inputs contain
    /// non-finite values, `a` is genuinely singular, allocation fails, or the solver cannot meet
    /// the target backward-error tolerance when `DoubleDouble` escalation is disabled or
    /// unavailable.
    pub fn solve<T: AdaptiveScalar>(
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
    ) -> Result<(Col<T>, AdaptiveReport), SolveError> {
        Self::solve_with_options(a, b, AdaptiveOptions::default(), Executor::Seq)
    }

    /// Solve `A x = b` with explicit [`AdaptiveOptions`] and [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `opts` are invalid, `a` is non-square, `b.len() != a.nrows()`,
    /// inputs contain non-finite values, execution is cancelled, `a` is genuinely singular,
    /// allocation fails, or the solver cannot certify the solution within the allowed precision
    /// stages.
    pub fn solve_with_options<T: AdaptiveScalar>(
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
        opts: AdaptiveOptions,
        exec: Executor<'_>,
    ) -> Result<(Col<T>, AdaptiveReport), SolveError> {
        let (x_mat, report) = Self::solve_mat_with_options(a, b.as_matrix(), opts, exec)?;
        let n = x_mat.nrows();
        let mut x = Col::<T>::try_zeros(n)?;

        for i in 0..n {
            x[i] = x_mat[(i, 0)];
        }

        Ok((x, report))
    }

    /// Solve `A X = rhs` (multi-RHS) with default [`AdaptiveOptions`] on [`Executor::Seq`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is non-square, `rhs.nrows() != a.nrows()`, inputs contain
    /// non-finite values, `a` is genuinely singular, allocation fails, or the solver cannot certify
    /// all right-hand side columns within the allowed precision stages.
    pub fn solve_mat<T: AdaptiveScalar>(
        a: MatrixView<'_, T>,
        rhs: MatrixView<'_, T>,
    ) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
        Self::solve_mat_with_options(a, rhs, AdaptiveOptions::default(), Executor::Seq)
    }

    /// Solve `A X = rhs` (multi-RHS) with explicit [`AdaptiveOptions`] and [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `opts` are invalid, `a` is non-square, `rhs.nrows() != a.nrows()`,
    /// inputs contain non-finite values, execution is cancelled, `a` is genuinely singular,
    /// allocation fails, or the solver cannot certify all right-hand side columns within the
    /// allowed precision stages.
    pub fn solve_mat_with_options<T: AdaptiveScalar>(
        a: MatrixView<'_, T>,
        rhs: MatrixView<'_, T>,
        opts: AdaptiveOptions,
        exec: Executor<'_>,
    ) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
        exec.check_cancelled()?;
        opts.validate()?;

        let (n, ncols) = a.shape();

        if n != ncols {
            return Err(SolveError::NonSquare);
        }

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, rhs.ncols()),
                actual: rhs.shape(),
            });
        }

        let nrhs = rhs.ncols();

        if n == 0 {
            let x = Mat::<T>::try_zeros(0, nrhs)?;

            return Ok((
                x,
                AdaptiveReport {
                    mode: AdaptiveMode::Fp64Lu,
                    estimated_cond_1: 1.0,
                    rcond_1: 1.0,
                    backward_error: 0.0,
                    estimated_forward_error: 0.0,
                    escalations: 0,
                    refinement_iterations: 0,
                },
            ));
        }

        crate::owned::check_finite(a)?;
        crate::owned::check_finite(rhs)?;

        let norm_1 = matrix_norm_1(a)?;

        if norm_1 == 0.0 {
            return Err(SolveError::singular(0));
        }

        let target_berr = opts.resolved_backward_error(n);
        #[cfg_attr(not(feature = "mixed-lu"), allow(unused_mut))]
        let mut escalations = 0usize;

        // Stage 1: Cheap condition screening & fast reduced-precision GMRES-IR.
        #[cfg(feature = "mixed-lu")]
        if opts.allow_reduced_precision
            && n >= opts.min_lowprec_dim
            && nrhs > 0
            && let Some(result) =
                T::try_stage1_reduced(a, rhs, norm_1, target_berr, opts, exec, &mut escalations)?
        {
            return Ok(result);
        }

        // Stage 2: FP64 equilibrated Lu + Hager–Higham rcond_1 + compensated ProductAccumulator IR,
        // escalating silently to Stage 3 (~105-bit DoubleDoubleLu) when required.
        run_stage2_fp64(a, rhs, norm_1, target_berr, opts, exec, escalations)
    }
}

#[inline]
fn cond_from_rcond(rcond_1: f64) -> f64 {
    if rcond_1 > 0.0 && rcond_1.is_finite() {
        1.0 / rcond_1
    } else {
        f64::INFINITY
    }
}

/// Stage 2: Equilibrated `FP64` [`Lu`] + exact Hager–Higham `rcond_1` + compensated
/// `ProductAccumulator` iterative refinement, with silent escalation to Stage 3 (`DoubleDoubleLu`).
fn run_stage2_fp64<T: AdaptiveScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    norm_1: f64,
    target_berr: f64,
    opts: AdaptiveOptions,
    exec: Executor<'_>,
    mut escalations: usize,
) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
    exec.check_cancelled()?;

    let n = a.nrows();
    let nrhs = rhs.ncols();

    #[cfg(feature = "double-double")]
    let can_dd_escalate = opts.allow_double_double_escalation;
    #[cfg(not(feature = "double-double"))]
    let can_dd_escalate = false;

    let mut scratch = crate::owned::scratch();
    let lu = match Lu::<T>::factor_with_scratch(
        a,
        LuOptions::default().equilibrate(true),
        exec,
        &mut scratch,
    ) {
        Ok(lu) => lu,
        Err(
            err @ (SolveError::Numeric(NumericError::Singular { .. })
            | SolveError::Numeric(NumericError::OutOfRange)),
        ) => {
            if can_dd_escalate {
                escalations += 1;
                return escalate_to_stage3(a, rhs, norm_1, None, escalations, exec);
            }

            return Err(err);
        }
        Err(err) => return Err(err),
    };

    let rcond_1 = lu.estimate_rcond_1(norm_1, exec, &mut scratch)?;
    let cond_est = cond_from_rcond(rcond_1);

    if nrhs == 0 {
        if cond_est > opts.fp64_max_cond && can_dd_escalate {
            escalations += 1;
            return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
        }

        let x = Mat::<T>::try_zeros(n, 0)?;

        return Ok((
            x,
            AdaptiveReport {
                mode: AdaptiveMode::Fp64Lu,
                estimated_cond_1: cond_est,
                rcond_1,
                backward_error: 0.0,
                estimated_forward_error: 0.0,
                escalations,
                refinement_iterations: 0,
            },
        ));
    }

    if cond_est > opts.fp64_max_cond && can_dd_escalate {
        escalations += 1;
        return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
    }

    let mut x = Mat::<T>::try_from_view(rhs)?;

    match lu.solve_in_place(x.view_mut(), ConjTrans::NoTrans, exec, &mut scratch) {
        Ok(()) => {}
        Err(err @ SolveError::Numeric(NumericError::OutOfRange)) => {
            if can_dd_escalate {
                escalations += 1;
                return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
            }

            return Err(err);
        }
        Err(err) => return Err(err),
    }

    let mut res_buf = vec![T::ZERO; n];
    let mut cand_buf = vec![T::ZERO; n];
    let mut worst_berr = 0.0_f64;
    let mut worst_est_fwd = 0.0_f64;
    let mut total_ir_iters = 0usize;
    let mut all_certified = true;

    let lu_contraction_ok = cond_est.is_finite() && cond_est * f64::EPSILON < 0.1;

    for col in 0..nrhs {
        exec.check_cancelled()?;

        let b_col = rhs.column(col)?;
        let mut x_col = x.column_mut(col)?;

        let mut berr = match componentwise_backward_error(a, b_col, x_col.as_view()) {
            Ok(val) => val,
            Err(SolveError::Numeric(NumericError::Inaccurate | NumericError::OutOfRange)) => {
                f64::INFINITY
            }
            Err(err) => return Err(err),
        };

        let mut est_fwd = cond_est * berr;
        let mut col_ir_iters = 0usize;
        let mut certified_fwd: Option<f64> = None;

        if (!berr.is_finite() || berr > target_berr || est_fwd > opts.target_forward_error)
            && opts.max_fp64_ir_steps > 0
        {
            let mut prev_rel_dx: Option<f64> = None;

            for step in 1..=opts.max_fp64_ir_steps {
                exec.check_cancelled()?;

                match compute_residual_scaled_trans(
                    a,
                    ConjTrans::NoTrans,
                    b_col,
                    x_col.as_view(),
                    &mut res_buf,
                ) {
                    Ok(()) => {}
                    Err(SolveError::Numeric(NumericError::OutOfRange)) => break,
                    Err(err) => return Err(err),
                }

                {
                    let res_mat = MatrixViewMut::from_row_major(&mut res_buf, n, 1)?;

                    match lu.solve_in_place(res_mat, ConjTrans::NoTrans, exec, &mut scratch) {
                        Ok(()) => {}
                        Err(SolveError::Numeric(NumericError::OutOfRange)) => break,
                        Err(err) => return Err(err),
                    }
                }

                let mut dx_norm = 0.0_f64;
                let mut x_norm = 0.0_f64;
                let mut cand_finite = true;

                for i in 0..n {
                    let d = res_buf[i];
                    let updated = x_col[i] + d;

                    if !d.is_finite() || !updated.is_finite() {
                        cand_finite = false;
                        break;
                    }

                    dx_norm = dx_norm.max(d.abs());
                    x_norm = x_norm.max(updated.abs());
                    cand_buf[i] = updated;
                }

                if !cand_finite {
                    break;
                }

                let rel_dx = if x_norm == 0.0 {
                    dx_norm
                } else {
                    dx_norm / x_norm
                };

                let cand_berr =
                    match componentwise_backward_error(a, b_col, VectorView::from_slice(&cand_buf))
                    {
                        Ok(val) => val,
                        Err(SolveError::Numeric(
                            NumericError::Inaccurate | NumericError::OutOfRange,
                        )) => break,
                        Err(err) => return Err(err),
                    };

                let step_contracting = prev_rel_dx.is_some_and(|prev| rel_dx <= 0.5 * prev);
                let accept = cand_berr < berr
                    || (cand_berr <= target_berr
                        && (step == 1 || step_contracting || rel_dx <= 4.0 * f64::EPSILON));

                if !accept {
                    break;
                }

                for i in 0..n {
                    x_col[i] = cand_buf[i];
                }

                berr = cand_berr;
                col_ir_iters = step;
                est_fwd = cond_est * berr;

                if lu_contraction_ok && berr <= target_berr {
                    let residual_floor = cond_est * DD_RESIDUAL_UNIT;

                    if rel_dx <= 4.0 * f64::EPSILON {
                        let factor = 1.0 - (cond_est * f64::EPSILON).min(0.5);
                        let bound = (rel_dx / factor).max(residual_floor);
                        certified_fwd = Some(bound);
                        break;
                    }

                    if let Some(prev) = prev_rel_dx {
                        let rho = rel_dx / prev.max(f64::MIN_POSITIVE);

                        if rho < 0.5 {
                            let rem = (rel_dx * (rho / (1.0 - rho)))
                                .max(f64::EPSILON)
                                .max(residual_floor);

                            if rem <= opts.target_forward_error
                                && rel_dx <= opts.target_forward_error
                            {
                                certified_fwd = Some(rem);
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }

                prev_rel_dx = Some(rel_dx);
            }
        }

        if let Some(cert) = certified_fwd {
            est_fwd = est_fwd.min(cert);
        }

        total_ir_iters += col_ir_iters;

        if berr > worst_berr {
            worst_berr = berr;
        }

        if est_fwd > worst_est_fwd {
            worst_est_fwd = est_fwd;
        }

        if !berr.is_finite()
            || berr > target_berr
            || !est_fwd.is_finite()
            || est_fwd > opts.target_forward_error
        {
            all_certified = false;

            if can_dd_escalate {
                break;
            }
        }
    }

    if !all_certified && can_dd_escalate {
        escalations += 1;
        return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
    }

    if !worst_berr.is_finite() || worst_berr > target_berr {
        return Err(SolveError::Inaccurate);
    }

    let mode = if total_ir_iters > 0 {
        AdaptiveMode::Fp64Refined
    } else {
        AdaptiveMode::Fp64Lu
    };

    Ok((
        x,
        AdaptiveReport {
            mode,
            estimated_cond_1: cond_est,
            rcond_1,
            backward_error: worst_berr,
            estimated_forward_error: worst_est_fwd,
            escalations,
            refinement_iterations: total_ir_iters,
        },
    ))
}

#[cfg(feature = "double-double")]
fn escalate_to_stage3<T: AdaptiveScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    norm_1: f64,
    known_rcond_1: Option<f64>,
    escalations: usize,
    exec: Executor<'_>,
) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
    T::solve_stage3_double_double(a, rhs, norm_1, known_rcond_1, escalations, exec)
}

#[cfg(not(feature = "double-double"))]
fn escalate_to_stage3<T: AdaptiveScalar>(
    _a: MatrixView<'_, T>,
    _rhs: MatrixView<'_, T>,
    _norm_1: f64,
    _known_rcond_1: Option<f64>,
    _escalations: usize,
    _exec: Executor<'_>,
) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
    Err(SolveError::Inaccurate)
}

// ============================================================================
// Stage 1: Cheap condition screening & reduced-precision GMRES-IR (`mixed-lu`)
// ============================================================================

#[cfg(feature = "mixed-lu")]
fn adaptive_mode_for_lowprec(precision: MixedFactorPrecision) -> AdaptiveMode {
    match precision {
        MixedFactorPrecision::Fp16 => AdaptiveMode::Fp16GmresIr,
        MixedFactorPrecision::Bf16 => AdaptiveMode::Bf16GmresIr,
        MixedFactorPrecision::Fp32 => AdaptiveMode::Fp32GmresIr,
    }
}

#[cfg(feature = "mixed-lu")]
fn lowprec_panel_fp32<S: KernelScalar<Real = f32>>(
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

#[cfg(feature = "mixed-lu")]
fn lowprec_schur_update<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    mut l21: MatrixViewMut<'_, T::Inner>,
    mut u12: MatrixViewMut<'_, T::Inner>,
    mut a22: MatrixViewMut<'_, T::Inner>,
    exec: Executor<'_>,
    stack: &mut gemmstone_core::MemStack,
) -> Result<(), SolveError> {
    let (rem, kb) = l21.shape();
    let tile = rem.min(LOWPREC_TILE);

    if T::IS_REAL {
        let (mut l_bits, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
        let (mut u_bits, stack) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);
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

        for k in 0..kb {
            for j in 0..rem {
                let bits = encode_f32_lowprec(u12[(k, j)].real(), format);
                let q = decode_lowprec_f32(bits, format);

                if !q.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                u_bits[k * rem + j] = bits;
                u12[(k, j)] = T::Inner::from_real(q);
            }
        }

        let l_view = MatrixView::from_row_major(&l_bits, rem, kb)?;
        let u_view = MatrixView::from_row_major(&u_bits, kb, rem)?;

        for bi in (0..rem).step_by(tile) {
            let bm = tile.min(rem - bi);
            let l_sub = l_view.slice(bi..bi + bm, 0..kb)?;

            for bj in (0..rem).step_by(tile) {
                let bn = tile.min(rem - bj);
                let u_sub = u_view.slice(0..kb, bj..bj + bn)?;
                let c_view = MatrixViewMut::from_row_major(&mut c_tile[..bm * bn], bm, bn)?;

                gemm_lowprec_to_f32(format, l_sub, u_sub, c_view, Accum::Replace, -1.0_f32, exec)?;

                for i in 0..bm {
                    for j in 0..bn {
                        let updated =
                            a22[(bi + i, bj + j)] + T::Inner::from_real(c_tile[i * bn + j]);

                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        a22[(bi + i, bj + j)] = updated;
                    }
                }
            }
        }
    } else {
        let (mut l_re, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
        let (mut l_im, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
        let (mut u_re, stack) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);
        let (mut u_im, stack) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);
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

        for k in 0..kb {
            for j in 0..rem {
                let v = u12[(k, j)];
                let rb = encode_f32_lowprec(v.real(), format);
                let ib = encode_f32_lowprec(v.imag(), format);
                let rq = decode_lowprec_f32(rb, format);
                let iq = decode_lowprec_f32(ib, format);

                if !rq.is_finite() || !iq.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                u_re[k * rem + j] = rb;
                u_im[k * rem + j] = ib;
                u12[(k, j)] = T::Inner::from_real_imag(rq, iq);
            }
        }

        let lr_view = MatrixView::from_row_major(&l_re, rem, kb)?;
        let li_view = MatrixView::from_row_major(&l_im, rem, kb)?;
        let ur_view = MatrixView::from_row_major(&u_re, kb, rem)?;
        let ui_view = MatrixView::from_row_major(&u_im, kb, rem)?;

        for bi in (0..rem).step_by(tile) {
            let bm = tile.min(rem - bi);
            let lr_sub = lr_view.slice(bi..bi + bm, 0..kb)?;
            let li_sub = li_view.slice(bi..bi + bm, 0..kb)?;

            for bj in (0..rem).step_by(tile) {
                let bn = tile.min(rem - bj);
                let ur_sub = ur_view.slice(0..kb, bj..bj + bn)?;
                let ui_sub = ui_view.slice(0..kb, bj..bj + bn)?;

                let mut cr = MatrixViewMut::from_row_major(&mut c_re[..bm * bn], bm, bn)?;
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

                let mut ci = MatrixViewMut::from_row_major(&mut c_im[..bm * bn], bm, bn)?;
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

                for i in 0..bm {
                    for j in 0..bn {
                        let delta = T::Inner::from_real_imag(c_re[i * bn + j], c_im[i * bn + j]);
                        let updated = a22[(bi + i, bj + j)] + delta;

                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        a22[(bi + i, bj + j)] = updated;
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(feature = "mixed-lu")]
fn lowprec_factor_scratch_req<T: MixedPrecisionScalar>(
    n: usize,
    exec: Executor<'_>,
) -> gemmstone_core::StackReq {
    use gemmstone_core::StackReq;

    let nb = lowprec_block_size(n);

    if n <= nb {
        return StackReq::EMPTY;
    }

    let rem = n - nb;
    let pivots_req = StackReq::new::<usize>(nb);
    let trsm_req = trsm_scratch_req::<T::Inner>(OpSide::Left, nb, rem, exec);
    let tile = rem.min(LOWPREC_TILE);
    let panel_elems = rem.saturating_mul(nb);
    let tile_elems = tile.saturating_mul(tile);

    let gemm_req = if T::IS_REAL {
        StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
            .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
            .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
    } else {
        StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
            .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
            .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
            .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
            .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
            .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
    };

    pivots_req.and(trsm_req.or(gemm_req))
}

#[cfg(feature = "mixed-lu")]
fn factor_lowprec_blocked<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    mut mat: MatrixViewMut<'_, T::Inner>,
    row_perm: &mut [usize],
    exec: Executor<'_>,
    stack: &mut gemmstone_core::MemStack,
) -> Result<(), SolveError> {
    let n = mat.nrows();

    if n == 0 {
        return Ok(());
    }

    let nb = lowprec_block_size(n);

    if n <= nb {
        return lowprec_panel_fp32(mat, row_perm, None);
    }

    let (mut panel_pivs, stack) = stack.make_with::<usize>(nb, |_| 0);

    for step in (0..n).step_by(nb) {
        exec.check_cancelled()?;
        let kb = nb.min(n - step);

        {
            let panel = mat.slice_mut(step..n, step..step + kb)?;
            lowprec_panel_fp32(panel, &mut row_perm[step..n], Some(&mut panel_pivs[..kb]))
                .map_err(|e| e.map_pivot(|j| step + j))?;
        }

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

            lowprec_schur_update::<T>(format, l21, u12, a22, exec, stack)?;
        }
    }

    Ok(())
}

#[cfg(feature = "mixed-lu")]
struct LowPrecFactor<'a, T: MixedPrecisionScalar> {
    precision: MixedFactorPrecision,
    factor_scale: f64,
    equilibration: &'a Equilibration<f64>,
    lu32: Lu<T::Inner>,
}

#[cfg(feature = "mixed-lu")]
impl<'a, T: MixedPrecisionScalar> LowPrecFactor<'a, T> {
    fn factor_from_equilibrated(
        work64: MatrixView<'_, T>,
        equilibration: &'a Equilibration<f64>,
        had_eq_underflow: bool,
        precision: MixedFactorPrecision,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let n = work64.nrows();
        let mut lu32 = Lu::<T::Inner>::empty();

        match precision {
            MixedFactorPrecision::Fp32 => {
                let mut a32 = Mat::<T::Inner>::try_zeros(n, n)?;
                let mut row_nz = vec![false; n];
                let mut col_nz = vec![false; n];
                let mut had_underflow = had_eq_underflow;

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

                let mut buf =
                    gemmstone_core::MemBuffer::new(Lu::<T::Inner>::factor_scratch_req(n, exec));
                let stack = gemmstone_core::MemStack::new(&mut buf);

                match lu32.factor_with_pivot_tol_into(a32.view(), false, Some(0.0), exec, stack) {
                    Ok(()) => Ok(Self {
                        precision,
                        factor_scale: 1.0,
                        equilibration,
                        lu32,
                    }),
                    Err(SolveError::Numeric(NumericError::Singular { .. })) if had_underflow => {
                        Err(SolveError::OutOfRange)
                    }
                    Err(err) => Err(err),
                }
            }
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => {
                let format = precision.lowprec_format().expect("lowprec format");
                let mut max_abs = 0.0_f64;

                for i in 0..n {
                    for j in 0..n {
                        let av = work64[(i, j)].abs();

                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }

                if max_abs == 0.0 {
                    return Err(SolveError::singular(0));
                }

                let theta_candidates: &[f64] = match precision {
                    MixedFactorPrecision::Fp16 => &[FP16_SAFE_THETA_MAX, 64.0, 1.0],
                    MixedFactorPrecision::Bf16 => &[1.0],
                    MixedFactorPrecision::Fp32 => unreachable!(),
                };

                let mut buf =
                    gemmstone_core::MemBuffer::new(lowprec_factor_scratch_req::<T>(n, exec));
                let mut last_err = SolveError::OutOfRange;

                for &theta_max in theta_candidates {
                    let scale = theta_max / max_abs;

                    if !scale.is_finite() || scale == 0.0 {
                        last_err = SolveError::OutOfRange;
                        continue;
                    }

                    let stack = gemmstone_core::MemStack::new(&mut buf);
                    let attempt = lu32.factor_custom_into(n, |mut factors, row_perm| {
                        for j in 0..n {
                            for i in 0..n {
                                factors[(i, j)] =
                                    demote_scaled_lowprec(work64[(i, j)], scale, format)?;
                            }
                        }

                        factor_lowprec_blocked::<T>(format, factors, row_perm, exec, stack)
                    });

                    match attempt {
                        Ok(()) => {
                            return Ok(Self {
                                precision,
                                factor_scale: scale,
                                equilibration,
                                lu32,
                            });
                        }
                        Err(SolveError::Numeric(NumericError::OutOfRange)) => {
                            last_err = SolveError::OutOfRange;
                        }
                        Err(err) => return Err(err),
                    }
                }

                Err(last_err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_precond_equilibrated(
        &self,
        trans: ConjTrans,
        r_eq: &[T],
        z_out: &mut [T],
        work32: &mut [T::Inner],
        exec: Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) -> Result<(), SolveError> {
        let (_, out_scales) = self.equilibration.scales_for(trans);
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

            self.lu32.solve_vec_in_place(
                VectorViewMut::from_slice(work32),
                trans,
                exec,
                &mut *stack,
            )?;
            accumulate_scaled_solution(out_scales, work32, r_eq_scale, self.factor_scale, z_out)?;
            r_eq_scale = next_scale;
        }

        Ok(())
    }

    /// Estimate the 1-norm reciprocal condition number of the original matrix `A` in `O(n^2)`
    /// via Hager–Higham [`crate::rcond::estimate_rcond_1_with`] using this low-precision factor.
    fn estimate_rcond_1(&self, norm_1: f64, exec: Executor<'_>) -> Result<f64, SolveError> {
        let n = self.lu32.nrows();
        let solve_inner_req = Lu::<T::Inner>::solve_scratch_req_for(n, 1, exec);
        let op_req = gemmstone_core::StackReq::new_aligned::<T>(n, LANE_ALIGN)
            .and(gemmstone_core::StackReq::new_aligned::<T>(n, LANE_ALIGN))
            .and(gemmstone_core::StackReq::new_aligned::<T::Inner>(
                n, LANE_ALIGN,
            ))
            .and(solve_inner_req);
        let total_req = crate::rcond::rcond_estimate_scratch_req::<T>(n, op_req);
        let mut buf = gemmstone_core::MemBuffer::new(total_req);
        let stack = gemmstone_core::MemStack::new(&mut buf);

        crate::rcond::estimate_rcond_1_with::<T, _>(n, norm_1, stack, |trans, mut v, sub_stack| {
            let (in_scales, _) = self.equilibration.scales_for(trans);
            let (mut r_eq, sub_stack) =
                sub_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut z_out, sub_stack) =
                sub_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut work32, sub_stack) =
                sub_stack.make_aligned_with::<T::Inner>(n, LANE_ALIGN, |_| T::Inner::ZERO);

            for i in 0..n {
                let vi = v[i];
                let scaled = if vi == T::ZERO {
                    T::ZERO
                } else {
                    KernelScalar::div_fast(vi, T::from_real(in_scales[i]))
                };

                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                r_eq[i] = scaled;
            }

            self.apply_precond_equilibrated(
                trans,
                &r_eq,
                &mut z_out,
                &mut work32,
                exec,
                sub_stack,
            )?;

            for i in 0..n {
                v[i] = z_out[i];
            }

            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_col_gmres_ir(
        &self,
        original: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        target_berr: f64,
        cond_est: f64,
        target_fwd: f64,
        exec: Executor<'_>,
    ) -> Result<(f64, f64, usize), SolveError> {
        let n = self.lu32.nrows();
        let max_fgmres_steps = match self.precision {
            MixedFactorPrecision::Fp32 => STAGE1_FP32_FGMRES_STEPS,
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => STAGE1_LOWPREC_FGMRES_STEPS,
        };

        let lu32_solve_req = Lu::<T::Inner>::solve_scratch_req_for(n, 1, exec);
        let v_req = gemmstone_core::StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let ir_req =
            v_req
                .and(v_req)
                .and(v_req)
                .and(v_req)
                .and(gemmstone_core::StackReq::new_aligned::<T::Inner>(
                    n, LANE_ALIGN,
                ));
        let fgmres_req = FlexibleArnoldiCycle::<T>::scratch_req(n, max_fgmres_steps);
        let mut buf = gemmstone_core::MemBuffer::new(ir_req.and(fgmres_req).and(lu32_solve_req));
        let ws_stack = gemmstone_core::MemStack::new(&mut buf);

        let (mut x, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut r_eq, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut delta, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work32, ws_stack) =
            ws_stack.make_aligned_with::<T::Inner>(n, LANE_ALIGN, |_| T::Inner::ZERO);

        // Aim tightly enough that well-conditioned systems satisfy cond_est * berr <= target_fwd
        // directly without early GMRES termination at a loose backward tolerance.
        let goal_berr = target_berr
            .min(target_fwd / cond_est.max(1.0))
            .max(4.0 * f64::EPSILON)
            .min(target_berr);
        let ir_stop_tol = goal_berr.min(8.0 * f64::EPSILON);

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

        self.apply_precond_equilibrated(
            ConjTrans::NoTrans,
            &r_eq,
            &mut x,
            &mut work32,
            exec,
            ws_stack,
        )?;
        let mut omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
        let mut ir_iters = 0usize;

        for step in 1..=STAGE1_MAX_IR_STEPS {
            exec.check_cancelled()?;

            if omega <= ir_stop_tol {
                break;
            }

            let prev_r_eq =
                compute_equilibrated_residual(original, rhs, &x, self.equilibration, &mut r_eq)?;
            self.apply_precond_equilibrated(
                ConjTrans::NoTrans,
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
                    let next_r_eq = compute_equilibrated_residual(
                        original,
                        rhs,
                        &x,
                        self.equilibration,
                        &mut r_eq,
                    )?;

                    if !(next_r_eq.is_finite() && next_r_eq < 0.1 * prev_r_eq) {
                        break;
                    }
                }
            } else if cand_omega == omega {
                let next_r_eq = compute_equilibrated_residual(
                    original,
                    rhs,
                    &cand,
                    self.equilibration,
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

        let mut fgmres_iters = 0usize;

        if omega > goal_berr && max_fgmres_steps > 0 {
            if !omega.is_finite() || omega > 1.0 {
                x.fill(T::ZERO);
                omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
            }

            while fgmres_iters < max_fgmres_steps && omega > goal_berr {
                let remaining = max_fgmres_steps - fgmres_iters;
                let prev_omega = omega;
                compute_equilibrated_residual(original, rhs, &x, self.equilibration, &mut r_eq)?;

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
                                self.apply_precond_equilibrated(
                                    ConjTrans::NoTrans,
                                    vj,
                                    zj,
                                    &mut work32,
                                    exec,
                                    sub_stack,
                                )?;

                                for (i, w_slot) in w.iter_mut().enumerate() {
                                    let dr = self.equilibration.row_scales[i];
                                    let mut acc = ProductAccumulator::<T>::new();

                                    for (col, &z_col) in zj.iter().enumerate() {
                                        add_scaled_row_product(
                                            &mut acc,
                                            original[(i, col)],
                                            z_col,
                                            dr,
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

                            if step.est_residual <= goal_berr * beta * 0.25
                                && cycle.write_candidate(&x, &mut cand).is_ok()
                                && let Ok(co) = componentwise_backward_error(
                                    original,
                                    rhs,
                                    VectorView::from_slice(&cand),
                                )
                                && co <= goal_berr
                            {
                                break;
                            }

                            if step.est_residual <= 1.0e-12 * beta {
                                break;
                            }
                        }

                        if cycle.steps_done() > 0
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

                if cycle_steps == 0 || omega <= goal_berr || omega >= 0.5 * prev_omega {
                    break;
                }
            }
        }

        if !omega.is_finite() || omega > target_berr {
            return Err(SolveError::Inaccurate);
        }

        let mut est_fwd = cond_est * omega;

        // When cond_est * omega > target_fwd but the reduced-precision preconditioner is well
        // inside its contraction regime (cond_est * u_factor < 0.25), polish/certify the forward
        // error using compensated ProductAccumulator residuals.
        let prec_contraction = cond_est * self.precision.unit_roundoff();

        if est_fwd > target_fwd && prec_contraction < 0.25 {
            let mut prev_rel_dx: Option<f64> = None;

            for _ in 0..3 {
                exec.check_cancelled()?;
                compute_equilibrated_residual(original, rhs, &x, self.equilibration, &mut r_eq)?;
                self.apply_precond_equilibrated(
                    ConjTrans::NoTrans,
                    &r_eq,
                    &mut delta,
                    &mut work32,
                    exec,
                    ws_stack,
                )?;

                let mut dx_norm = 0.0_f64;
                let mut x_norm = 0.0_f64;
                let mut ok_finite = true;

                for j in 0..n {
                    let updated = x[j] + delta[j];

                    if !delta[j].is_finite() || !updated.is_finite() {
                        ok_finite = false;
                        break;
                    }

                    dx_norm = dx_norm.max(delta[j].abs());
                    x_norm = x_norm.max(updated.abs());
                    cand[j] = updated;
                }

                if !ok_finite {
                    break;
                }

                let rel_dx = if x_norm == 0.0 {
                    dx_norm
                } else {
                    dx_norm / x_norm
                };

                let cand_omega =
                    componentwise_backward_error(original, rhs, VectorView::from_slice(&cand))?;

                if cand_omega > target_berr {
                    break;
                }

                x.copy_from_slice(&cand);
                omega = cand_omega;
                ir_iters += 1;

                let residual_floor = cond_est * DD_RESIDUAL_UNIT;

                if rel_dx <= 4.0 * f64::EPSILON {
                    let bound = (rel_dx / (1.0 - prec_contraction)).max(residual_floor);
                    est_fwd = est_fwd.min(bound);
                    break;
                }

                if let Some(prev) = prev_rel_dx {
                    let rho = rel_dx / prev.max(f64::MIN_POSITIVE);

                    if rho < 0.5 {
                        let bound = (rel_dx * (rho / (1.0 - rho)))
                            .max(f64::EPSILON)
                            .max(residual_floor);

                        if bound <= target_fwd && rel_dx <= target_fwd {
                            est_fwd = est_fwd.min(bound);
                            break;
                        }
                    } else {
                        break;
                    }
                }

                prev_rel_dx = Some(rel_dx);
            }
        }

        if !est_fwd.is_finite() || est_fwd > target_fwd {
            return Err(SolveError::Inaccurate);
        }

        for j in 0..n {
            sol[j] = x[j];
        }

        Ok((omega, est_fwd, ir_iters + fgmres_iters))
    }
}

#[cfg(feature = "mixed-lu")]
fn compute_equilibrated_residual<T: MixedPrecisionScalar>(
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

#[cfg(feature = "mixed-lu")]
fn equilibration_spread(eq: &Equilibration<f64>) -> f64 {
    let spread = |scales: &[f64]| -> f64 {
        let mut min_s = f64::INFINITY;
        let mut max_s = 0.0_f64;

        for &s in scales {
            if s < min_s {
                min_s = s;
            }

            if s > max_s {
                max_s = s;
            }
        }

        if min_s > 0.0 && min_s.is_finite() && max_s.is_finite() {
            max_s / min_s
        } else {
            f64::INFINITY
        }
    };

    spread(&eq.row_scales).max(spread(&eq.col_scales))
}

#[cfg(feature = "mixed-lu")]
fn try_stage1_reduced_impl<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    norm_1: f64,
    target_berr: f64,
    opts: AdaptiveOptions,
    exec: Executor<'_>,
    escalations: &mut usize,
) -> Result<Option<(Mat<T>, AdaptiveReport)>, SolveError> {
    let n = a.nrows();
    let nrhs = rhs.ncols();

    let mut work64 = Mat::<T>::try_from_view(a)?;
    let mut eq = Equilibration::<f64>::empty();

    let had_eq_underflow = match eq
        .compute_and_apply_tracked_reuse(work64.view_mut(), STAGE1_RUIZ_SWEEPS.min(RUIZ_MAX_SWEEPS))
    {
        Ok(underflow) => underflow,
        Err(err @ SolveError::Numeric(NumericError::Singular { .. })) => return Err(err),
        Err(SolveError::Numeric(NumericError::OutOfRange)) => {
            *escalations += 1;
            return Ok(None);
        }
        Err(err) => return Err(err),
    };

    let eq_spread = equilibration_spread(&eq);
    let low_prec = if opts.prefer_bf16_over_fp16 {
        MixedFactorPrecision::Bf16
    } else {
        MixedFactorPrecision::Fp16
    };

    let try_lowprec =
        !had_eq_underflow && opts.fp16_max_cond >= 1.0 && eq_spread <= opts.fp16_max_cond * 64.0;
    let try_fp32 = opts.fp32_max_cond >= 1.0 && eq_spread <= opts.fp32_max_cond * 64.0;

    let mut candidates = [None, None];
    let mut count = 0usize;

    if try_lowprec {
        candidates[count] = Some((low_prec, opts.fp16_max_cond));
        count += 1;
    }

    if try_fp32 {
        candidates[count] = Some((MixedFactorPrecision::Fp32, opts.fp32_max_cond));
        count += 1;
    }

    if count == 0 {
        return Ok(None);
    }

    let mut x = Mat::<T>::try_zeros(n, nrhs)?;

    for &(precision, max_cond) in candidates[..count].iter().flatten() {
        exec.check_cancelled()?;

        let factor = match LowPrecFactor::<T>::factor_from_equilibrated(
            work64.view(),
            &eq,
            had_eq_underflow,
            precision,
            exec,
        ) {
            Ok(f) => f,
            Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
            Err(SolveError::Shape(err)) => return Err(SolveError::Shape(err)),
            Err(_) => {
                *escalations += 1;
                continue;
            }
        };

        let rcond_1 = factor.estimate_rcond_1(norm_1, exec)?;
        let cond_est = cond_from_rcond(rcond_1);

        if !(rcond_1 > 0.0 && cond_est <= max_cond) {
            *escalations += 1;
            continue;
        }

        let mut worst_berr = 0.0_f64;
        let mut worst_est_fwd = 0.0_f64;
        let mut total_iters = 0usize;
        let mut all_ok = true;

        for col in 0..nrhs {
            exec.check_cancelled()?;

            let b_col = rhs.column(col)?;
            let x_col = x.column_mut(col)?;

            match factor.solve_col_gmres_ir(
                a,
                b_col,
                x_col,
                target_berr,
                cond_est,
                opts.target_forward_error,
                exec,
            ) {
                Ok((berr, est_fwd, iters)) => {
                    worst_berr = worst_berr.max(berr);
                    worst_est_fwd = worst_est_fwd.max(est_fwd);
                    total_iters += iters;
                }
                Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
                Err(_) => {
                    all_ok = false;
                    break;
                }
            }
        }

        if all_ok {
            return Ok(Some((
                x,
                AdaptiveReport {
                    mode: adaptive_mode_for_lowprec(precision),
                    estimated_cond_1: cond_est,
                    rcond_1,
                    backward_error: worst_berr,
                    estimated_forward_error: worst_est_fwd,
                    escalations: *escalations,
                    refinement_iterations: total_iters,
                },
            )));
        }

        *escalations += 1;
    }

    Ok(None)
}

// ============================================================================
// Stage 3: ~105-bit DoubleDouble silent escalation (`double-double`)
// ============================================================================

#[cfg(feature = "double-double")]
#[inline]
fn dd_unbiased_exponent(x: DoubleDouble) -> Option<i32> {
    let lead = x.rounded().abs();

    if !lead.is_finite() || lead == 0.0 {
        return None;
    }

    let bits = lead.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;

    if biased > 0 {
        Some(biased - 1023)
    } else {
        let lifted = lead * DoubleDouble::ONE.shifted(100).rounded();
        let lifted_biased = ((lifted.to_bits() >> 52) & 0x7ff) as i32;

        Some(lifted_biased - 1023 - 100)
    }
}

#[cfg(feature = "double-double")]
struct DdEquilibratedSystem {
    lu: DdLu,
    a_eq: Mat<DoubleDouble>,
    row_exp: Vec<i32>,
    col_exp: Vec<i32>,
}

/// Power-of-2 damped Ruiz equilibration in `DoubleDouble` (zero mantissa rounding error!) paired
/// with [`DdLu`] factorization and `~105`-bit singularity screening.
#[cfg(feature = "double-double")]
fn factor_dd_equilibrated(
    mut a_eq: Mat<DoubleDouble>,
    pivot_mod: usize,
    exec: Executor<'_>,
) -> Result<DdEquilibratedSystem, SolveError> {
    exec.check_cancelled()?;
    let m = a_eq.nrows();

    // Detect structurally zero rows or columns upfront.
    for i in 0..m {
        let mut rmax = DoubleDouble::ZERO;

        for j in 0..m {
            let v = a_eq[(i, j)].abs();

            if v > rmax {
                rmax = v;
            }
        }

        if rmax.is_zero() {
            return Err(SolveError::singular(i % pivot_mod));
        }
    }

    for j in 0..m {
        let mut cmax = DoubleDouble::ZERO;

        for i in 0..m {
            let v = a_eq[(i, j)].abs();

            if v > cmax {
                cmax = v;
            }
        }

        if cmax.is_zero() {
            return Err(SolveError::singular(j % pivot_mod));
        }
    }

    let mut row_exp = vec![0_i32; m];
    let mut col_exp = vec![0_i32; m];

    // 4 damped power-of-2 Ruiz passes + 1 full-exponent polish pass (all shifts are bit-exact).
    for sweep in 0..5 {
        let mut changed = false;
        let damped = sweep < 4;

        for (i, r_exp) in row_exp.iter_mut().enumerate() {
            let mut rmax = DoubleDouble::ZERO;

            for j in 0..m {
                let v = a_eq[(i, j)].abs();

                if v > rmax {
                    rmax = v;
                }
            }

            if let Some(e) = dd_unbiased_exponent(rmax) {
                let step = if damped { e / 2 } else { e };
                let clamped =
                    (*r_exp + step).clamp(-DD_EQUIL_EXP_LIMIT, DD_EQUIL_EXP_LIMIT) - *r_exp;

                if clamped != 0 {
                    changed = true;
                    *r_exp += clamped;

                    for j in 0..m {
                        a_eq[(i, j)] = a_eq[(i, j)].shifted(-clamped);
                    }
                }
            }
        }

        for (j, c_exp) in col_exp.iter_mut().enumerate() {
            let mut cmax = DoubleDouble::ZERO;

            for i in 0..m {
                let v = a_eq[(i, j)].abs();

                if v > cmax {
                    cmax = v;
                }
            }

            if let Some(e) = dd_unbiased_exponent(cmax) {
                let step = if damped { e / 2 } else { e };
                let clamped =
                    (*c_exp + step).clamp(-DD_EQUIL_EXP_LIMIT, DD_EQUIL_EXP_LIMIT) - *c_exp;

                if clamped != 0 {
                    changed = true;
                    *c_exp += clamped;

                    for i in 0..m {
                        a_eq[(i, j)] = a_eq[(i, j)].shifted(-clamped);
                    }
                }
            }
        }

        if damped && !changed {
            break;
        }
    }

    exec.check_cancelled()?;
    let lu = DdLu::factor(a_eq.view()).map_err(|err| err.map_pivot(|p| p % pivot_mod))?;

    // Reject matrices that remain numerically rank-deficient even at ~105-bit precision.
    let factors = lu.factors();
    let mut u_max = 0.0_f64;

    for k in 0..m {
        let diag = factors[(k, k)].abs().rounded();

        if !diag.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if diag > u_max {
            u_max = diag;
        }
    }

    let dd_sing_tol = (m.max(1) as f64) * 64.0 * DD_EPS_F64 * u_max.max(1.0);

    for k in 0..m {
        let diag = factors[(k, k)].abs().rounded();

        if diag <= dd_sing_tol {
            return Err(SolveError::singular(k % pivot_mod));
        }
    }

    Ok(DdEquilibratedSystem {
        lu,
        a_eq,
        row_exp,
        col_exp,
    })
}

/// Solve `A_orig X = B_orig` in `DoubleDouble` using `sys` with 1 `DoubleDouble` iterative
/// refinement step per column, returning `(X_dd, worst_dd_berr)`.
#[cfg(feature = "double-double")]
fn solve_dd_equilibrated(
    sys: &DdEquilibratedSystem,
    b_orig: MatrixView<'_, DoubleDouble>,
    exec: Executor<'_>,
) -> Result<(Mat<DoubleDouble>, f64), SolveError> {
    let m = sys.lu.nrows();
    let nrhs = b_orig.ncols();
    let mut x_out = Mat::try_from_fn(m, nrhs, |_, _| DoubleDouble::ZERO)?;

    if nrhs == 0 {
        return Ok((x_out, 0.0));
    }

    let mut b_eq = vec![DoubleDouble::ZERO; m];
    let mut r_eq = vec![DoubleDouble::ZERO; m];
    let mut worst_dd_berr = 0.0_f64;

    for col in 0..nrhs {
        exec.check_cancelled()?;

        // Normalize column scale by exact power of two so extreme RHS magnitudes never underflow.
        let mut col_max = DoubleDouble::ZERO;

        for i in 0..m {
            let scaled = b_orig[(i, col)].shifted(-sys.row_exp[i]).abs();

            if scaled > col_max {
                col_max = scaled;
            }
        }

        let rhs_exp = dd_unbiased_exponent(col_max).unwrap_or(0);

        for i in 0..m {
            b_eq[i] = b_orig[(i, col)].shifted(-sys.row_exp[i] - rhs_exp);
        }

        let mut y = sys.lu.solve_vec(&b_eq)?;

        // One ~105-bit DoubleDouble iterative refinement step so residual reaches < 1e-31.
        for i in 0..m {
            let mut acc = b_eq[i];

            for (j, &yj) in y.iter().enumerate() {
                acc -= sys.a_eq[(i, j)] * yj;
            }

            r_eq[i] = acc;
        }

        if let Ok(dy) = sys.lu.solve_vec(&r_eq) {
            let mut refined_ok = true;

            for i in 0..m {
                let cand = y[i] + dy[i];

                if !cand.rounded().is_finite() || !cand.lo().is_finite() {
                    refined_ok = false;
                    break;
                }
            }

            if refined_ok {
                for i in 0..m {
                    y[i] += dy[i];
                }
            }
        }

        // Measure equilibrated DoubleDouble componentwise backward error.
        let mut col_dd_berr = 0.0_f64;

        for i in 0..m {
            let mut res = b_eq[i];
            let mut mag = b_eq[i].abs();

            for (j, &yj) in y.iter().enumerate() {
                let aij = sys.a_eq[(i, j)];
                res -= aij * yj;
                mag += aij.abs() * yj.abs();
            }

            let r_abs = res.abs().rounded();
            let m_abs = mag.rounded();

            if r_abs > 0.0 && m_abs > 0.0 {
                let ratio = r_abs / m_abs;

                if ratio > col_dd_berr {
                    col_dd_berr = ratio;
                }
            }
        }

        worst_dd_berr = worst_dd_berr.max(col_dd_berr);

        for i in 0..m {
            let unscaled = y[i].shifted(rhs_exp - sys.col_exp[i]);

            if !unscaled.rounded().is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x_out[(i, col)] = unscaled;
        }
    }

    Ok((x_out, worst_dd_berr))
}

#[cfg(feature = "double-double")]
fn dd_apply_solve_vec(
    sys: &DdEquilibratedSystem,
    trans: ConjTrans,
    rhs_dd: &[DoubleDouble],
) -> Result<Vec<DoubleDouble>, SolveError> {
    let m = sys.lu.nrows();
    let (in_exp, out_exp) = match trans {
        ConjTrans::NoTrans => (&sys.row_exp, &sys.col_exp),
        ConjTrans::Trans | ConjTrans::ConjTrans => (&sys.col_exp, &sys.row_exp),
    };

    let mut scaled_rhs = vec![DoubleDouble::ZERO; m];

    for i in 0..m {
        scaled_rhs[i] = rhs_dd[i].shifted(-in_exp[i]);
    }

    let mut sol_dd = match trans {
        ConjTrans::NoTrans => sys.lu.solve_vec(&scaled_rhs)?,
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let rhs_mat = Mat::try_from_fn(m, 1, |i, _| scaled_rhs[i])?;
            let sol_mat = sys.lu.solve_trans(rhs_mat.view())?;
            (0..m).map(|i| sol_mat[(i, 0)]).collect()
        }
    };

    for i in 0..m {
        sol_dd[i] = sol_dd[i].shifted(-out_exp[i]);
    }

    Ok(sol_dd)
}

#[cfg(feature = "double-double")]
fn estimate_dd_rcond_1_real(sys: &DdEquilibratedSystem, norm_1: f64) -> Result<f64, SolveError> {
    let n = sys.lu.nrows();
    let mut buf = MemBuffer::new(rcond_estimate_scratch_req::<f64>(n, StackReq::EMPTY));
    let stack = MemStack::new(&mut buf);

    estimate_rcond_1_with::<f64, _>(n, norm_1, stack, |trans, mut v, _| {
        let rhs_dd: Vec<DoubleDouble> = (0..n).map(|i| DoubleDouble::from(v[i])).collect();
        let sol_dd = dd_apply_solve_vec(sys, trans, &rhs_dd)?;

        for i in 0..n {
            v[i] = sol_dd[i].rounded();
        }

        Ok(())
    })
}

#[cfg(feature = "double-double")]
fn estimate_dd_rcond_1_complex(
    sys: &DdEquilibratedSystem,
    n: usize,
    norm_1: f64,
) -> Result<f64, SolveError> {
    let mut buf = MemBuffer::new(rcond_estimate_scratch_req::<Complex<f64>>(
        n,
        StackReq::EMPTY,
    ));
    let stack = MemStack::new(&mut buf);

    estimate_rcond_1_with::<Complex<f64>, _>(n, norm_1, stack, |trans, mut v, _| {
        let mut rhs_dd = vec![DoubleDouble::ZERO; 2 * n];

        for i in 0..n {
            rhs_dd[i] = DoubleDouble::from(v[i].re);
            rhs_dd[n + i] = DoubleDouble::from(v[i].im);
        }

        // The transpose of the 2n x 2n real block [[A_r, -A_i], [A_i, A_r]] is
        // [[A_r^T, A_i^T], [-A_i^T, A_r^T]], which is the exact real block form of A^H.
        let sol_dd = dd_apply_solve_vec(sys, trans, &rhs_dd)?;

        for i in 0..n {
            v[i] = Complex::from_cartesian(sol_dd[i].rounded(), sol_dd[n + i].rounded());
        }

        Ok(())
    })
}

#[cfg(feature = "double-double")]
fn worst_f64_backward_error<T: AdaptiveScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
) -> Result<f64, SolveError> {
    let mut worst = 0.0_f64;

    for col in 0..rhs.ncols() {
        let berr = componentwise_backward_error(a, rhs.column(col)?, x.column(col)?)?;

        if berr > worst {
            worst = berr;
        }
    }

    Ok(worst)
}

#[cfg(feature = "double-double")]
fn solve_stage3_dd_real(
    a: MatrixView<'_, f64>,
    rhs: MatrixView<'_, f64>,
    norm_1: f64,
    known_rcond_1: Option<f64>,
    escalations: usize,
    exec: Executor<'_>,
) -> Result<(Mat<f64>, AdaptiveReport), SolveError> {
    let n = a.nrows();
    let nrhs = rhs.ncols();

    let a_dd = Mat::try_from_fn(n, n, |i, j| DoubleDouble::from(a[(i, j)]))?;
    let sys = factor_dd_equilibrated(a_dd, n, exec)?;

    let b_dd = Mat::try_from_fn(n, nrhs, |i, c| DoubleDouble::from(rhs[(i, c)]))?;
    let (x_dd, dd_berr) = solve_dd_equilibrated(&sys, b_dd.view(), exec)?;

    let mut x = Mat::<f64>::try_zeros(n, nrhs)?;

    for c in 0..nrhs {
        for i in 0..n {
            let v = x_dd[(i, c)].rounded();

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x[(i, c)] = v;
        }
    }

    let rcond_1 = match known_rcond_1 {
        Some(rc) if rc > 0.0 && rc.is_finite() => rc,
        _ => estimate_dd_rcond_1_real(&sys, norm_1)?,
    };
    let cond_est = cond_from_rcond(rcond_1);
    let backward_error = worst_f64_backward_error(a, rhs, x.view())?;
    let estimated_forward_error = if nrhs == 0 {
        0.0
    } else {
        cond_est * dd_berr.max(DD_RESIDUAL_UNIT)
    };

    Ok((
        x,
        AdaptiveReport {
            mode: AdaptiveMode::DoubleDoubleLu,
            estimated_cond_1: cond_est,
            rcond_1,
            backward_error,
            estimated_forward_error,
            escalations,
            refinement_iterations: nrhs,
        },
    ))
}

#[cfg(feature = "double-double")]
fn solve_stage3_dd_complex(
    a: MatrixView<'_, Complex<f64>>,
    rhs: MatrixView<'_, Complex<f64>>,
    norm_1: f64,
    known_rcond_1: Option<f64>,
    escalations: usize,
    exec: Executor<'_>,
) -> Result<(Mat<Complex<f64>>, AdaptiveReport), SolveError> {
    let n = a.nrows();
    let nrhs = rhs.ncols();
    let m = n
        .checked_mul(2)
        .ok_or(gemmstone_core::ShapeError::DimensionOverflow { rows: n, cols: 2 })?;

    // Build exact equivalent 2n x 2n real block system:
    //   [ A_r  -A_i ] [ x_r ] = [ b_r ]
    //   [ A_i   A_r ] [ x_i ]   [ b_i ]
    let a_block = Mat::try_from_fn(m, m, |r, c| {
        let i = if r < n { r } else { r - n };
        let j = if c < n { c } else { c - n };
        let entry = a[(i, j)];

        match (r < n, c < n) {
            (true, true) | (false, false) => DoubleDouble::from(entry.re),
            (true, false) => DoubleDouble::from(-entry.im),
            (false, true) => DoubleDouble::from(entry.im),
        }
    })?;

    let sys = factor_dd_equilibrated(a_block, n, exec)?;

    let b_block = Mat::try_from_fn(m, nrhs, |r, col| {
        if r < n {
            DoubleDouble::from(rhs[(r, col)].re)
        } else {
            DoubleDouble::from(rhs[(r - n, col)].im)
        }
    })?;

    let (x_block, dd_berr) = solve_dd_equilibrated(&sys, b_block.view(), exec)?;
    let mut x = Mat::<Complex<f64>>::try_zeros(n, nrhs)?;

    for col in 0..nrhs {
        for i in 0..n {
            let re = x_block[(i, col)].rounded();
            let im = x_block[(n + i, col)].rounded();

            if !re.is_finite() || !im.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x[(i, col)] = Complex::from_cartesian(re, im);
        }
    }

    let rcond_1 = match known_rcond_1 {
        Some(rc) if rc > 0.0 && rc.is_finite() => rc,
        _ => estimate_dd_rcond_1_complex(&sys, n, norm_1)?,
    };
    let cond_est = cond_from_rcond(rcond_1);
    let backward_error = worst_f64_backward_error(a, rhs, x.view())?;
    let estimated_forward_error = if nrhs == 0 {
        0.0
    } else {
        cond_est * dd_berr.max(DD_RESIDUAL_UNIT)
    };

    Ok((
        x,
        AdaptiveReport {
            mode: AdaptiveMode::DoubleDoubleLu,
            estimated_cond_1: cond_est,
            rcond_1,
            backward_error,
            estimated_forward_error,
            escalations,
            refinement_iterations: nrhs,
        },
    ))
}
