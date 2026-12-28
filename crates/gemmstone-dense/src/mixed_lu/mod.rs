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
//! 3. `FP64` iterative refinement with compensated
//!    [`ProductAccumulator`](gemmstone_core::scaled::ProductAccumulator) residuals, escalating
//!    automatically to `FP64` right-preconditioned Flexible GMRES (`GMRES-IR` via
//!    [`FlexibleArnoldiCycle`]), and falling back transparently to full `FP64` [`Lu`] if extreme
//!    conditioning prevents certifying `backward_error <= 64 * n * f64::EPSILON`.

mod lowprec;
mod residual;
mod solve;

pub use lowprec::MixedPrecisionScalar;
pub(crate) use lowprec::{
    decode_lowprec_f32, demote_scaled_lowprec, encode_f32_lowprec, factor_lowprec_lu_blocked,
    lowprec_block_size, lowprec_lu_factor_scratch_req,
};
pub(crate) use residual::{
    accumulate_scaled_solution, add_scaled_row_product, apply_equilibrated_matvec,
    compute_equilibrated_residual_fp64, equilibration_gemv_safe, sub_scaled_row_product,
};

use crate::equilibrate::{Equilibration, RUIZ_MAX_SWEEPS};
use crate::error::SolveError;
use crate::lu::Lu;
use crate::mat::Mat;
use alloc::vec::Vec;
use gemmstone_core::{Executor, LANE_ALIGN, MatrixView, MemStack, StackReq};
use gemmstone_kernels::LowPrecFormat;
use gemmstone_krylov::cycle::FlexibleArnoldiCycle;
use residual::equilibrate_and_demote_into;

const FP16_MAX: f64 = 65_504.0;
const FP16_SAFE_THETA_MAX: f64 = 0.1 * FP16_MAX;
const DEFAULT_SCRATCH_FGMRES_STEPS: usize = 24;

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
    pub(super) const fn for_ir(precision: MixedFactorPrecision) -> Self {
        match precision {
            MixedFactorPrecision::Fp32 => Self::Fp32IterativeRefinement,
            MixedFactorPrecision::Fp16 => Self::Fp16IterativeRefinement,
            MixedFactorPrecision::Bf16 => Self::Bf16IterativeRefinement,
        }
    }

    #[inline]
    pub(super) const fn for_fgmres(precision: MixedFactorPrecision) -> Self {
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

    pub(super) fn validate_solve(
        &self,
        n: usize,
        rhs_len: usize,
        sol_len: usize,
    ) -> Result<f64, SolveError> {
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

/// Reusable Ruiz-equilibrated low-precision (`FP32`, `FP16`, or `BF16`) LU factorization paired
/// with `FP64` iterative refinement and Carson–Higham 3-precision `GMRES-IR`.
///
/// Reuse storage through [`MixedLuWorkspace`].
#[derive(Clone, Debug)]
pub struct MixedLu<T: MixedPrecisionScalar> {
    pub(super) n: usize,
    pub(super) factor_precision: MixedFactorPrecision,
    pub(super) factor_scale: f64,
    pub(super) equilibration: Equilibration<f64>,
    pub(super) lu32: Lu<T::Inner>,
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
