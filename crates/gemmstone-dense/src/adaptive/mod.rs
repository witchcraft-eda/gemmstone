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
//!    `target_forward_error`, or when `FP64` [`Lu`](crate::lu::Lu) encounters near-singularity on
//!    a non-singular ultra-ill-conditioned system. Real systems promote losslessly to `n × n`
//!    `DoubleDouble`, and `Complex<f64>` systems solve the exact equivalent `2n × 2n` real block
//!    system via `DdLu` with a `DoubleDouble` refinement step before rounding back.
#![forbid(unsafe_code)]

#[cfg(feature = "mixed-lu")]
mod stage1;
mod stage2;
#[cfg(feature = "double-double")]
mod stage3;

use crate::col::Col;
use crate::error::SolveError;
use crate::mat::Mat;
use crate::rcond::matrix_norm_1;
use gemmstone_core::{Complex, Executor, KernelScalar, MatrixView, VectorView};

/// Conservative `DoubleDouble` residual unit (`~1e-31`) used as the residual-precision floor
/// for compensated iterative refinement and `DoubleDoubleLu` forward-error estimation.
pub(super) const DD_RESIDUAL_UNIT: f64 = 1.0e-31;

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
    /// Equilibrated `FP64` [`Lu`](crate::lu::Lu) direct solve without additional iterative
    /// refinement steps.
    Fp64Lu,
    /// Equilibrated `FP64` [`Lu`](crate::lu::Lu) paired with compensated `ProductAccumulator`
    /// iterative refinement.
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
            stage1::try_stage1_reduced_impl(a, rhs, norm_1, target_berr, opts, exec, escalations)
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
            stage3::solve_stage3_dd_real(a, rhs, norm_1, known_rcond_1, escalations, exec)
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
            stage1::try_stage1_reduced_impl(a, rhs, norm_1, target_berr, opts, exec, escalations)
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
            stage3::solve_stage3_dd_complex(a, rhs, norm_1, known_rcond_1, escalations, exec)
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
        stage2::run_stage2_fp64(a, rhs, norm_1, target_berr, opts, exec, escalations)
    }
}

#[inline]
pub(super) fn cond_from_rcond(rcond_1: f64) -> f64 {
    if rcond_1 > 0.0 && rcond_1.is_finite() {
        1.0 / rcond_1
    } else {
        f64::INFINITY
    }
}
