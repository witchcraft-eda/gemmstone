//! Checked Krylov configuration and reusable matrix-free solves.
use super::{
    BiCgStab, Cg, Fgmres, FlexibleCg, Gmres, IterativeOptions, IterativeOutcome, Minres,
    NonConvergence, StoppingNorm, TerminationReason, stopping_norm, view_stopping_norm,
};
use gemmstone_core::{
    Accum, Arithmetic, ExecContext, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN, LinOp,
    MemBuffer, MemStack, Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
    Zero,
};
use gemmstone_matrix::Col;

/// Failure of a solve that requires a converged solution.
#[derive(Debug, thiserror::Error)]
pub enum KrylovError<R: KernelReal> {
    /// Invalid inputs, cancellation, storage failure or operator failure.
    #[error("{0}")]
    Solve(#[from] SolveError),
    /// The method stopped before reaching the requested tolerance.
    #[error("{0}")]
    NotConverged(#[from] NonConvergence<R>),
}

/// Select a solver dynamically when the method is chosen at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KrylovMethod {
    /// Conjugate gradients for positive definite systems.
    Cg,
    /// Flexible conjugate gradients (`FCG(1)`) for positive definite systems with variable or
    /// mixed-precision preconditioners.
    FlexibleCg,
    /// Minimum residual for symmetric or Hermitian systems.
    Minres,
    /// Stabilized biconjugate gradients.
    BiCgStab,
    /// Restarted GMRES.
    Gmres,
    /// Restarted GMRES with variable preconditioning.
    Fgmres,
}

impl<R: KernelReal> IterativeOptions<R> {
    pub(super) fn cycle_len(&self) -> usize {
        self.restart.min(self.max_iterations)
    }

    /// Validate the stopping criteria before sizing storage or starting an iteration.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `rtol` or `atol` is negative or non-finite.
    pub fn validate_tolerances(&self) -> Result<(), SolveError> {
        for (name, value) in [("rtol", self.rtol), ("atol", self.atol)] {
            if !value.is_finite() || value < R::ZERO {
                return Err(SolveError::InvalidOption {
                    name,
                    requirement: "finite and nonnegative",
                });
            }
        }
        Ok(())
    }

    pub(crate) fn validate(&self, restarted: bool) -> Result<(), SolveError> {
        self.validate_tolerances()?;
        if restarted && self.restart == 0 {
            return Err(SolveError::InvalidOption {
                name: "restart",
                requirement: "at least one",
            });
        }
        Ok(())
    }
}

// A zero budget checks only the initial residual. This path is shared by
// every method, including FGMRES with a caller-provided preconditioner.
pub(super) fn initial_scratch_req<T: KernelScalar>(
    op: &(impl LinOp<T> + ?Sized),
    exec: Executor<'_>,
) -> StackReq {
    if op.nrows() == 0 {
        return StackReq::EMPTY;
    }

    StackReq::new_aligned::<T>(op.nrows(), LANE_ALIGN).and(op.apply_scratch_req(exec))
}

pub(crate) fn compute_tolerance<R: KernelReal>(
    options: IterativeOptions<R>,
    b_norm: R,
) -> Result<R, SolveError> {
    let rel = options.rtol * b_norm;
    if !rel.is_finite() {
        return Err(SolveError::OutOfRange);
    }
    let tol = options.atol.max(rel);
    if !tol.is_finite() {
        return Err(SolveError::OutOfRange);
    }
    Ok(tol)
}

pub(super) fn check_initial_guess<T: KernelScalar>(
    op: &(impl LinOp<T> + ?Sized),
    rhs: VectorView<'_, T>,
    x: VectorView<'_, T>,
    options: IterativeOptions<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<IterativeOutcome<T::Real>, SolveError> {
    if rhs.is_empty() {
        return Ok(IterativeOutcome::Converged {
            iterations: 0,
            residual: T::Real::ZERO,
        });
    }

    let b_norm = view_stopping_norm(rhs, options.norm);
    if !b_norm.is_finite() || rhs.iter().any(|v| !v.is_finite()) || x.iter().any(|v| !v.is_finite())
    {
        return Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            iterations: 0,
            last_residual: T::Real::from_f64(f64::NAN),
        });
    }
    let tolerance = compute_tolerance(options, b_norm)?;

    let (mut r, stack) = stack.make_aligned_with::<T>(rhs.len(), LANE_ALIGN, |i| rhs[i]);
    op.apply(
        x,
        VectorViewMut::from_slice(&mut r),
        Accum::Add,
        -T::ONE,
        exec,
        stack,
    )?;
    let residual = stopping_norm(&r, options.norm);

    if residual.is_finite() && residual <= tolerance {
        return Ok(IterativeOutcome::Converged {
            iterations: 0,
            residual,
        });
    }

    Ok(IterativeOutcome::NotConverged {
        reason: if residual.is_finite() {
            TerminationReason::MaxIterations
        } else {
            TerminationReason::NonFinite
        },
        iterations: 0,
        last_residual: residual,
    })
}

pub(crate) fn check_length(n: usize, actual: usize) -> Result<(), SolveError> {
    if n != actual {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (actual, 1),
        });
    }
    Ok(())
}

fn check_system<T: KernelScalar>(
    op: &(impl LinOp<T> + ?Sized),
    precond: &(impl Preconditioner<T> + ?Sized),
) -> Result<(), SolveError> {
    if op.ncols() != op.nrows() {
        return Err(SolveError::NonSquare);
    }
    check_length(op.nrows(), precond.dim())
}

/// Method-specific configuration. Only GMRES and FGMRES expose a restart length.
///
/// ```compile_fail
/// use gemmstone_krylov::Cg;
/// let config = Cg::new::<f64>().restart(40);
/// ```
#[must_use = "call prepare to bind an operator and preconditioner"]
#[derive(Clone, Copy, Debug)]
pub struct KrylovConfig<R: KernelReal, const RESTARTED: bool> {
    method: KrylovMethod,
    options: IterativeOptions<R>,
}

impl<R: KernelReal> KrylovConfig<R, true> {
    /// Maximum Arnoldi steps per cycle. Must be positive.
    pub fn restart(mut self, restart: usize) -> Self {
        self.options.restart = restart;
        self
    }
}

impl<R: KernelReal, const RESTARTED: bool> KrylovConfig<R, RESTARTED> {
    /// Set the total iteration budget. Zero checks just the initial guess.
    pub fn max_iterations(mut self, limit: usize) -> Self {
        self.options.max_iterations = limit;
        self
    }

    /// Set the tolerance relative to the norm of the right-hand side.
    pub fn rtol(mut self, value: R) -> Self {
        self.options.rtol = value;
        self
    }

    /// Set the absolute residual tolerance.
    pub fn atol(mut self, value: R) -> Self {
        self.options.atol = value;
        self
    }

    /// Set the residual norm used for stopping checks.
    pub fn stopping_norm(mut self, norm: StoppingNorm) -> Self {
        self.options.norm = norm;
        self
    }

    /// Validate the solver and borrow the operator and preconditioner for repeated solves.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond.dim()` does not match `op.nrows()`,
    /// or the configured tolerances or restart length are invalid.
    pub fn prepare<
        'a,
        T: KernelScalar<Real = R>,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        self,
        op: &'a A,
        precond: &'a P,
    ) -> Result<KrylovPlan<'a, T, A, P>, SolveError> {
        self.method.prepare(op, precond, self.options)
    }
}

/// A checked system and method. Reuse this plan with any right-hand side of the same size.
///
/// The operator and preconditioner must keep the same dimensions while borrowed.
/// Pass the same executor to [`Self::scratch_req`] and [`Self::solve_in_place`].
pub struct KrylovPlan<'a, T: KernelScalar, A: ?Sized, P: ?Sized> {
    op: &'a A,
    precond: &'a P,
    options: IterativeOptions<T::Real>,
    method: KrylovMethod,
}

impl KrylovMethod {
    /// Prepare a runtime-selected method with explicit options.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond.dim()` does not match `op.nrows()`,
    /// or `options` are invalid (including zero `restart` for [`Self::Gmres`] / [`Self::Fgmres`]).
    pub fn prepare<'a, T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        self,
        op: &'a A,
        precond: &'a P,
        options: IterativeOptions<T::Real>,
    ) -> Result<KrylovPlan<'a, T, A, P>, SolveError> {
        check_system(op, precond)?;
        options.validate(matches!(self, Self::Gmres | Self::Fgmres))?;
        Ok(KrylovPlan {
            op,
            precond,
            options,
            method: self,
        })
    }

    /// Size a runtime-selected solve, including the operator and preconditioner.
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        self,
        op: &A,
        precond: &P,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
    ) -> StackReq {
        if options.max_iterations == 0 {
            return initial_scratch_req(op, exec);
        }

        match self {
            Self::Cg => Cg::scratch_req(op, precond, exec),
            Self::FlexibleCg => FlexibleCg::scratch_req(op, precond, exec),
            Self::Minres => Minres::scratch_req(op, precond, exec),
            Self::BiCgStab => BiCgStab::scratch_req(op, precond, exec),
            Self::Gmres => Gmres::scratch_req(op, precond, options.cycle_len(), exec),
            Self::Fgmres => Fgmres::scratch_req(op, precond, options.cycle_len(), exec),
        }
    }
}

impl<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized> KrylovPlan<'_, T, A, P> {
    /// Size scratch for the chosen executor, limiting the basis to the iteration budget.
    pub fn scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.method
            .scratch_req(self.op, self.precond, self.options, exec)
    }

    /// Start at zero and return only a converged solution.
    ///
    /// # Errors
    /// Returns [`KrylovError::Solve`] if validation, allocation, cancellation, or operator /
    /// preconditioner application fails, or [`KrylovError::NotConverged`] if the solver terminates
    /// without converging.
    pub fn solve(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, KrylovError<T::Real>> {
        let (x, outcome) = self.solve_with_outcome(rhs)?;
        outcome.ensure_converged()?;
        Ok(x)
    }

    /// Keep the last iterate even if convergence was not achieved.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` has mismatched length, allocation fails, or
    /// [`Self::solve_in_place`] fails.
    pub fn solve_with_outcome(
        &self,
        rhs: VectorView<'_, T>,
    ) -> Result<(Col<T>, IterativeOutcome<T::Real>), SolveError> {
        check_length(self.op.nrows(), rhs.len())?;
        let mut x = Col::try_zeros(rhs.len())?;
        let mut buf = MemBuffer::new(StackReq::EMPTY);
        let outcome = self.solve_in_place(rhs, x.view_mut(), Executor::Seq, &mut buf)?;
        Ok((x, outcome))
    }

    /// Reuse a prepared or growable solve workspace, retaining the supplied initial guess.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_with_workspace(
        &self,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        workspace: &mut gemmstone_core::SolveWorkspace<'_>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        self.solve_in_place(rhs, x, workspace.executor(), workspace.scratch())
    }

    /// Solve in place using a borrowed [`ExecContext`] (e.g., `&mut SolveWorkspace`,
    /// `&mut MemBuffer`, `&mut MemStack`, or `(exec, scratch)`), retaining the initial guess.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_with_context<'c>(
        &self,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let ctx = ctx.into();
        self.solve_in_place(rhs, x, ctx.exec, ctx.scratch)
    }

    /// Use the supplied initial guess, returning the final iterate and convergence diagnostics.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` or `x` has mismatched length, scratch is insufficient,
    /// tolerance scaling overflows, execution is cancelled, or the operator / preconditioner
    /// fails.
    pub fn solve_in_place<'s>(
        &self,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        check_length(self.op.nrows(), rhs.len())?;
        check_length(self.op.nrows(), x.len())?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.scratch_req(exec))?;
        if self.options.max_iterations == 0 {
            return check_initial_guess(self.op, rhs, x.as_view(), self.options, exec, stack);
        }

        let solve = match self.method {
            KrylovMethod::Cg => Cg::solve_inner::<T, A, P>,
            KrylovMethod::FlexibleCg => FlexibleCg::solve_inner::<T, A, P>,
            KrylovMethod::Minres => Minres::solve_inner::<T, A, P>,
            KrylovMethod::BiCgStab => BiCgStab::solve_inner::<T, A, P>,
            KrylovMethod::Gmres => Gmres::solve_inner::<T, A, P>,
            KrylovMethod::Fgmres => Fgmres::solve_inner::<T, A, P>,
        };
        solve(self.op, self.precond, rhs, x, self.options, exec, stack)
    }
}

macro_rules! solver {
    ($solver:ident, $restarted:literal) => {
        impl $solver {
            /// Configure this method with the default convergence criteria.
            #[allow(clippy::new_ret_no_self)]
            pub fn new<R: KernelReal>() -> KrylovConfig<R, $restarted> {
                KrylovConfig {
                    method: KrylovMethod::$solver,
                    options: IterativeOptions::default(),
                }
            }

            /// Solve from the initial guess in `x` with checked fixed or growable scratch.
            ///
            /// # Errors
            /// Returns [`SolveError`] if `op` is non-square, `precond`, `rhs`, or `x` has
            /// mismatched dimension, `options` are invalid, tolerance scaling overflows, scratch
            /// is insufficient, execution is cancelled, or the operator / preconditioner fails.
            #[allow(clippy::too_many_arguments)]
            pub fn solve_in_place<
                's,
                T: KernelScalar,
                A: LinOp<T> + ?Sized,
                P: Preconditioner<T> + ?Sized,
            >(
                op: &A,
                precond: &P,
                rhs: VectorView<'_, T>,
                x: VectorViewMut<'_, T>,
                options: IterativeOptions<T::Real>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<IterativeOutcome<T::Real>, SolveError> {
                exec.check_cancelled()?;
                KrylovMethod::$solver
                    .prepare(op, precond, options)?
                    .solve_in_place(rhs, x, exec, scratch)
            }

            /// Start at zero and require convergence. Use a plan's
            /// [`KrylovPlan::solve_with_outcome`] to retain an incomplete iterate.
            ///
            /// # Errors
            /// Returns [`KrylovError::Solve`] if validation, allocation, cancellation, or
            /// operator / preconditioner application fails, or [`KrylovError::NotConverged`] if
            /// the solver stops without converging.
            pub fn solve<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
                op: &A,
                precond: &P,
                rhs: VectorView<'_, T>,
                options: IterativeOptions<T::Real>,
            ) -> Result<Col<T>, KrylovError<T::Real>> {
                KrylovMethod::$solver
                    .prepare(op, precond, options)?
                    .solve(rhs)
            }
        }
    };
}

solver!(Cg, false);
solver!(FlexibleCg, false);
solver!(Minres, false);
solver!(BiCgStab, false);
solver!(Gmres, true);
solver!(Fgmres, true);

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_core::IdentityPreconditioner;
    use gemmstone_matrix::Mat;

    #[test]
    fn rtol_times_b_norm_overflow_returns_out_of_range_instead_of_false_convergence() {
        let a = Mat::identity(2);
        let precond = IdentityPreconditioner::new(2);
        let rhs = [1e200_f64, 0.0];
        let rhs_view = VectorView::from_slice(&rhs);

        for method in [
            KrylovMethod::Cg,
            KrylovMethod::FlexibleCg,
            KrylovMethod::Minres,
            KrylovMethod::BiCgStab,
            KrylovMethod::Gmres,
            KrylovMethod::Fgmres,
        ] {
            for max_iterations in [0usize, 10] {
                let opts = IterativeOptions {
                    max_iterations,
                    rtol: 1e200,
                    atol: 0.0,
                    restart: 2,
                    ..IterativeOptions::default()
                };
                let plan = method.prepare(&a, &precond, opts).unwrap();
                let mut x = [0.0_f64; 2];
                let mut buf = MemBuffer::new(plan.scratch_req(Executor::Seq));
                let res = plan.solve_in_place(
                    rhs_view,
                    VectorViewMut::from_slice(&mut x),
                    Executor::Seq,
                    &mut buf,
                );
                assert_eq!(
                    res,
                    Err(SolveError::OutOfRange),
                    "method={method:?} max_iterations={max_iterations}"
                );
            }
        }
    }

    #[test]
    fn fgmres_detects_stagnation_matching_gmres() {
        // Skew-symmetric 2x2 matrix with restart=1 stagnates because A*r is orthogonal to r.
        let a = Mat::from_row_major_vec(2, 2, vec![0.0_f64, 1.0, -1.0, 0.0]).unwrap();
        let precond = IdentityPreconditioner::new(2);
        let rhs = [1.0_f64, 0.0];
        let opts = IterativeOptions {
            max_iterations: 50,
            rtol: 1e-12,
            atol: 0.0,
            restart: 1,
            ..IterativeOptions::default()
        };

        let (_, gmres_out) = KrylovMethod::Gmres
            .prepare(&a, &precond, opts)
            .unwrap()
            .solve_with_outcome(VectorView::from_slice(&rhs))
            .unwrap();
        let (_, fgmres_out) = KrylovMethod::Fgmres
            .prepare(&a, &precond, opts)
            .unwrap()
            .solve_with_outcome(VectorView::from_slice(&rhs))
            .unwrap();

        assert!(matches!(
            gmres_out,
            IterativeOutcome::NotConverged {
                reason: TerminationReason::Stagnated,
                iterations,
                ..
            } if iterations < 50
        ));
        assert!(matches!(
            fgmres_out,
            IterativeOutcome::NotConverged {
                reason: TerminationReason::Stagnated,
                iterations,
                ..
            } if iterations < 50
        ));
    }
}
