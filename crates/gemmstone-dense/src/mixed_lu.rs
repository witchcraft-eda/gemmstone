//! Ruiz-equilibrated mixed-precision dense LU solver (`FP64`-outer / `FP32`-inner).
//!
//! Solves `A * x = b` for `f64` and `Complex<f64>` by:
//! 1. Multi-pass damped (`sqrt`) Ruiz row/column equilibration `A_hat = D_r^{-1} A D_c^{-1}` via
//!    [`Equilibration`] in full `FP64` so extreme MNA dynamic range (`1e-12 .. 1e2`) maps safely
//!    into `[-1, 1]` without `fp32` underflow.
//! 2. Demoting `A_hat -> A_32` (`f32` / `Complex<f32>`) and factoring via `SME2 f32` [`Lu`].
//! 3. Performing `FP64` iterative refinement (up to `4` steps) with `ProductAccumulator` backward error.
//! 4. Automatically escalating to `FP64` right-preconditioned Flexible GMRES (`GMRES-IR`, up to `8`
//!    steps via [`FlexibleArnoldiCycle`]) for high-condition-number matrices (`kappa ~ 1e6..1e10`),
//!    and falling back transparently to full `FP64` [`Lu`] if `fp32` cannot reach `<= 64 * n * f64::EPSILON`.
use crate::equilibrate::{Equilibration, RUIZ_MAX_SWEEPS};
use crate::error::{ConjTrans, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use crate::refine::componentwise_backward_error;
use alloc::vec::Vec;
use gemmstone_core::Arithmetic;
use gemmstone_core::scaled::ProductAccumulator;
use gemmstone_core::{
    Complex, Executor, KernelScalar, LANE_ALIGN, MatrixView, MemStack, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_krylov::cycle::FlexibleArnoldiCycle;

/// Which numerical path completed a [`MixedLu`] solve.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedSolveMode {
    /// Equilibrated `FP32` factor + `FP64` iterative refinement reached full `FP64` accuracy.
    Fp32IterativeRefinement,
    /// Equilibrated `FP32` factor + `FP64` right-preconditioned `FGMRES` (`GMRES-IR`) converged.
    Fp32FgmresIr,
    /// Matrix was small (`< AccelPolicy` cutoff) or ill-conditioned beyond `fp32`; solved in `FP64`.
    Fp64Direct,
}

/// Configuration for [`MixedLu::solve_equilibrated_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedLuOptions {
    /// Maximum multi-pass Ruiz equilibration sweeps (typically `4–6`).
    pub ruiz_sweeps: usize,
    /// Maximum classic `FP64` iterative refinement steps before escalating to `GMRES-IR`.
    pub max_ir_steps: usize,
    /// Maximum right-preconditioned `FGMRES` steps (`GMRES-IR`) before `FP64` fallback.
    pub max_fgmres_steps: usize,
    /// When `true`, bypass `AccelPolicy` minimum-dimension cutoffs and always run the `FP32` path
    /// (useful for testing and benchmarking small matrices).
    pub force_mixed: bool,
    /// Override the componentwise backward-error limit (default `64 * n * f64::EPSILON`).
    /// Solves return [`SolveError::Inaccurate`] if they cannot meet it.
    pub backward_tol: Option<f64>,
}

impl Default for MixedLuOptions {
    fn default() -> Self {
        Self {
            ruiz_sweeps: 5,
            max_ir_steps: 4,
            max_fgmres_steps: 8,
            force_mixed: false,
            backward_tol: None,
        }
    }
}

impl MixedLuOptions {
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
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for gemmstone_core::Complex<f64> {}
}

/// Sealed trait linking `FP64` outer scalars (`f64`, `Complex<f64>`) to their `FP32` inner types.
pub trait MixedPrecisionScalar: sealed::Sealed + KernelScalar<Real = f64> {
    /// Single-precision counterpart used for factorization.
    type Inner: KernelScalar<Real = f32>;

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
fn sub_scaled_row_product<T: MixedPrecisionScalar>(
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
fn add_scaled_row_product<T: MixedPrecisionScalar>(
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

/// Compute extended-precision equilibrated residual `r_eq = D_r^{-1} (b - A * x)` in `FP64`
/// using [`ProductAccumulator`] directly in row-equilibrated space so tiny row scales never
/// underflow `A[i, j] * x[j]` before dividing by `D_r[i]`.
fn compute_equilibrated_residual_fp64<T: MixedPrecisionScalar>(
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

/// Apply equilibrated `FP32` LU solve `z = D_c^{-1} (L_{32} U_{32})^{-1} P r_eq` into `z_out`
/// where `r_eq = D_r^{-1} r` has already been scaled into equilibrated residual space.
#[allow(clippy::too_many_arguments)]
fn apply_fp32_precond<T: MixedPrecisionScalar>(
    lu32: &Lu<T::Inner>,
    eq: &Equilibration<f64>,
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

    // A roundoff-sized residual in one row can dwarf the entire right-hand
    // side of another. Split only when a single scale would push a nonzero
    // row below the normal FP32 range. Linearity lets us add the solutions.
    z_out.fill(T::ZERO);
    while r_eq_scale > 0.0 {
        let min = r_eq_scale * f64::from(f32::MIN_POSITIVE);
        let scale_t = T::from_real(r_eq_scale);
        let mut next_scale = 0.0_f64;
        for (slot, &ri) in work32.iter_mut().zip(r_eq) {
            let magnitude = ri.abs();
            *slot = if magnitude > r_eq_scale {
                T::Inner::ZERO // Already solved at a larger scale.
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
        accumulate_solution(eq, work32, r_eq_scale, z_out)?;
        r_eq_scale = next_scale;
    }
    Ok(())
}

fn accumulate_solution<T: MixedPrecisionScalar>(
    eq: &Equilibration<f64>,
    work32: &[T::Inner],
    r_eq_scale: f64,
    z_out: &mut [T],
) -> Result<(), SolveError> {
    for j in 0..work32.len() {
        if work32[j] != T::Inner::ZERO {
            let p = T::promote(work32[j]);
            let dc = eq.col_scales[j];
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
    }
    Ok(())
}

const DEFAULT_SCRATCH_FGMRES_STEPS: usize = 16;

/// Reusable Ruiz-equilibrated `FP32` LU factorization paired with `FP64` refinement / `GMRES-IR`.
///
/// Reuse storage through [`MixedLuWorkspace`].
#[derive(Clone, Debug)]
pub struct MixedLu<T: MixedPrecisionScalar> {
    n: usize,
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
            equilibration: Equilibration::empty(),
            lu32: Lu::empty(),
            work64: Mat::empty(),
            a32: Mat::empty(),
            row_nz: Vec::new(),
            col_nz: Vec::new(),
        }
    }

    /// Scratch memory required only for [`MixedLu::factor`] and [`MixedLuWorkspace::factor`].
    pub fn factor_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        Lu::<T::Inner>::factor_scratch_req(n, exec)
    }

    /// Scratch memory required for [`MixedLu::factor`], [`MixedLuWorkspace::factor`],
    /// [`MixedLu::solve_with_original`], or [`MixedLu::solve_equilibrated`]
    /// (covers default options and up to `16` FGMRES steps with zero heap allocation).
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
    }

    /// Size the shared workspace for factorization, refinement and direct fallback.
    pub fn scratch_req_with_options(
        n: usize,
        options: MixedLuOptions,
        exec: Executor<'_>,
    ) -> StackReq {
        Lu::<T::Inner>::factor_scratch_req(n, exec)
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

    /// One-shot mixed-precision factorization with the default Ruiz sweep budget (`5`).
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
        exec.check_cancelled()?;
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(a.nrows(), exec))?;
        let mut mixed = Self::empty();
        mixed.factor_into(a, ruiz_sweeps, exec, &mut *stack)?;
        Ok(mixed)
    }

    /// Equilibrate `a` and factor in `FP32` into `self`, reusing all owned equilibration and
    /// `FP32` factor buffers with **zero heap allocations** on warm calls.
    ///
    pub(crate) fn factor_into(
        &mut self,
        a: MatrixView<'_, T>,
        ruiz_sweeps: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = a.nrows();
        let had_underflow = equilibrate_and_demote_into(
            a,
            ruiz_sweeps,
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
        Ok(())
    }

    /// Order of the last successfully factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Double-precision row and column divisors applied before demotion.
    #[inline]
    pub fn equilibration(&self) -> &Equilibration<f64> {
        &self.equilibration
    }

    /// Solve `A * x = b` using this equilibrated `FP32` factorization + `FP64` iterative refinement
    /// and automatic `GMRES-IR` escalation (`FP64` right-preconditioned FGMRES via [`FlexibleArnoldiCycle`]).
    /// Supply [`Self::solve_scratch_req`] to avoid a temporary allocation.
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
                mode: MixedSolveMode::Fp32IterativeRefinement,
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

        apply_fp32_precond(
            &self.lu32,
            &self.equilibration,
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
            apply_fp32_precond(
                &self.lu32,
                &self.equilibration,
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
                mode: MixedSolveMode::Fp32IterativeRefinement,
                ir_iterations: ir_iters,
                fgmres_iterations: 0,
                backward_error: omega,
                converged: true,
            });
        }

        // Stage 2: FP64 right-preconditioned Flexible GMRES (`GMRES-IR`, Carson & Higham 2018)
        let mut fgmres_iters = 0usize;
        if options.max_fgmres_steps > 0 {
            compute_equilibrated_residual_fp64(original, rhs, &x, &self.equilibration, &mut r_eq)?;
            FlexibleArnoldiCycle::with(
                n,
                options.max_fgmres_steps,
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
                            apply_fp32_precond(
                                &self.lu32,
                                &self.equilibration,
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
                                    add_scaled_row_product(&mut acc, original[(i, col)], z_col, dr);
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
                        fgmres_iters = cycle.steps_done();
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
        }

        if !omega.is_finite() || omega > target_tol {
            return Err(SolveError::Inaccurate);
        }
        for j in 0..n {
            sol[j] = x[j];
        }
        Ok(MixedSolveReport {
            mode: if fgmres_iters > 0 {
                MixedSolveMode::Fp32FgmresIr
            } else {
                MixedSolveMode::Fp32IterativeRefinement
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

    /// Configurable one-shot Ruiz-equilibrated mixed-precision solve.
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

        let try_mixed = options.force_mixed || n >= T::default_min_dim(exec);

        if try_mixed {
            let work_stack = &mut *stack;
            if let Ok(mixed) = Self::factor(a, options.ruiz_sweeps, exec, &mut *work_stack)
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
        // Guaranteed full-FP64 fallback (equilibrated Lu<T> + iterative refinement)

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

    /// Reuse storage and check scratch before any buffers are overwritten.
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
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }
        let stack = scratch.try_as_stack(MixedLu::<T>::factor_scratch_req(a.nrows(), exec))?;
        self.valid = false;
        self.factor.factor_into(a, ruiz_sweeps, exec, &mut *stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equilibrate_respects_caller_ruiz_sweeps_instead_of_forcing_max() {
        // Skewed non-equilibrated matrix whose row/column scales still evolve after 1 sweep.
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

        // Previously `sweeps.max(RUIZ_MAX_SWEEPS)` forced 10 sweeps even when `sweeps == 1`.
        assert_ne!(
            eq1.row_scales, eq10.row_scales,
            "ruiz_sweeps=1 must stop after 1 sweep rather than running RUIZ_MAX_SWEEPS"
        );
    }
}
