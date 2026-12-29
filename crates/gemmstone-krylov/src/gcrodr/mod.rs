//! Parks et al. (2006) deflated and recycled Krylov solver (`GCRO-DR`) for sequential shifted
//! and perturbed linear systems.
//!
//! [`GcroDr`] solves sequences of related nonsymmetric / non-Hermitian linear systems
//! `A_s x_s = b_s` (over `f32`, `f64`, `Complex32`, or `Complex64`) by extracting a
//! `k`-dimensional harmonic Ritz subspace `(U_k, C_k)` satisfying `A M⁻¹ U_k = C_k` and
//! `C_kᴴ C_k = I_k`, carrying it across both inner restart cycles and subsequent calls to
//! [`GcroDr::solve_in_place`] / [`GcroDr::solve`].
#![forbid(unsafe_code)]

mod block;
mod kernels;
mod recycle;
mod schur;
mod solve;
#[cfg(test)]
mod tests;

pub use block::{BlockGcroDr, BlockGcroDrOptions, BlockGcroDrOutcome, BlockGcroDrWorkspace};

use crate::{IterativeOutcome, KrylovError, StoppingNorm};
use alloc::vec::Vec;
use gemmstone_core::{
    ExecContext, Executor, KernelReal, KernelScalar, LinOp, MemBuffer, MemStack, Preconditioner,
    Scratch, SolveError, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_matrix::Col;
use kernels::{full_solve_scratch_req, validate_system};

/// Configuration options for [`GcroDr`] (Parks et al., 2006).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GcroDrOptions<R: KernelReal> {
    /// Maximum number of inner Arnoldi iterations per solve (default `500`).
    /// Zero checks only the initial residual without applying the preconditioner.
    pub max_iterations: usize,
    /// Relative residual tolerance: converge when `||b - A x|| <= max(atol, rtol * ||b||)`
    /// in the norm selected by [`Self::norm`] (default `R::EPSILON.sqrt()`).
    pub rtol: R,
    /// Absolute residual tolerance floor (default `0`).
    pub atol: R,
    /// Total subspace dimension `m` per cycle (`k` recycled + `m - k` new Arnoldi vectors,
    /// default `30`).
    pub subspace_dim: usize,
    /// Maximum number of harmonic Ritz vectors `k < m` retained across restarts and subsequent
    /// linear systems (default `10`).
    pub recycle_dim: usize,
    /// Residual norm used for stopping checks (defaults to [`StoppingNorm::L2`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub norm: StoppingNorm,
}

impl<R: KernelReal> Default for GcroDrOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            max_iterations: 500,
            rtol: R::EPSILON.sqrt(),
            atol: R::ZERO,
            subspace_dim: 30,
            recycle_dim: 10,
            norm: StoppingNorm::L2,
        }
    }
}

impl<R: KernelReal> GcroDrOptions<R> {
    /// Return a copy with [`Self::max_iterations`] updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Return a copy with [`Self::rtol`] updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.rtol = rtol;
        self
    }

    /// Return a copy with [`Self::atol`] updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.atol = atol;
        self
    }

    /// Return a copy with [`Self::subspace_dim`] (`m`) updated.
    #[inline]
    pub fn with_subspace_dim(mut self, subspace_dim: usize) -> Self {
        self.subspace_dim = subspace_dim;
        self
    }

    /// Return a copy with [`Self::recycle_dim`] (`k`) updated.
    #[inline]
    pub fn with_recycle_dim(mut self, recycle_dim: usize) -> Self {
        self.recycle_dim = recycle_dim;
        self
    }

    /// Return a copy with [`Self::norm`] updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Validate all option fields before starting a solve.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `rtol` or `atol` is negative or non-finite,
    /// `subspace_dim == 0`, or `recycle_dim >= subspace_dim`.
    pub fn validate(&self) -> Result<(), SolveError> {
        for (name, value) in [("rtol", self.rtol), ("atol", self.atol)] {
            if !value.is_finite() || value < R::ZERO {
                return Err(SolveError::InvalidOption {
                    name,
                    requirement: "finite and nonnegative",
                });
            }
        }

        if self.subspace_dim == 0 {
            return Err(SolveError::InvalidOption {
                name: "subspace_dim",
                requirement: "at least one",
            });
        }

        if self.recycle_dim >= self.subspace_dim {
            return Err(SolveError::InvalidOption {
                name: "recycle_dim",
                requirement: "strictly less than subspace_dim",
            });
        }

        Ok(())
    }
}

/// Right-preconditioned GCRO-DR (`Generalized Conjugate Residual with inner Orthogonalization
/// and Deflated Restarting`) solver maintaining a persistent harmonic Ritz recycled subspace
/// `(U_k, C_k)` across restarts and sequential linear systems.
#[derive(Clone, Debug)]
pub struct GcroDr<T: KernelScalar> {
    dim: usize,
    recycled_cols: usize,
    u_data: Vec<T>,
    c_data: Vec<T>,
    options: GcroDrOptions<T::Real>,
}

impl<T: KernelScalar> Default for GcroDr<T> {
    #[inline]
    fn default() -> Self {
        Self::new(GcroDrOptions::default())
    }
}

impl<T: KernelScalar> GcroDr<T> {
    /// Create a new [`GcroDr`] solver with an empty recycled subspace and the given `options`.
    #[inline]
    pub fn new(options: GcroDrOptions<T::Real>) -> Self {
        Self {
            dim: 0,
            recycled_cols: 0,
            u_data: Vec::new(),
            c_data: Vec::new(),
            options,
        }
    }

    /// Return the current solver options.
    #[inline]
    pub fn options(&self) -> GcroDrOptions<T::Real> {
        self.options
    }

    /// Replace the solver options while preserving any recycled subspace.
    #[inline]
    pub fn set_options(&mut self, options: GcroDrOptions<T::Real>) {
        self.options = options;
    }

    /// Discard the stored recycled subspace (e.g. before solving an unrelated linear system).
    #[inline]
    pub fn clear_subspace(&mut self) {
        self.dim = 0;
        self.recycled_cols = 0;
        self.u_data.clear();
        self.c_data.clear();
    }

    /// Number of harmonic Ritz basis vectors `k` currently retained in the recycled subspace.
    #[inline]
    pub fn recycled_dim(&self) -> usize {
        self.recycled_cols
    }

    /// Problem dimension `n` associated with the currently stored recycled subspace (`0` if empty).
    #[inline]
    pub fn subspace_problem_dim(&self) -> usize {
        self.dim
    }

    /// Borrow the `index`-th recycled preconditioned-space basis column `u_index` of `U_k`.
    #[inline]
    pub fn u_column(&self, index: usize) -> Option<&[T]> {
        if index < self.recycled_cols {
            let start = index * self.dim;
            Some(&self.u_data[start..start + self.dim])
        } else {
            None
        }
    }

    /// Borrow the `index`-th recycled image basis column `c_index` of `C_k` (`A M⁻¹ u_index = c_index`).
    #[inline]
    pub fn c_column(&self, index: usize) -> Option<&[T]> {
        if index < self.recycled_cols {
            let start = index * self.dim;
            Some(&self.c_data[start..start + self.dim])
        } else {
            None
        }
    }

    /// Transient scratch required by [`Self::solve_in_place`] for operator `op` and
    /// preconditioner `precond` under executor `exec`.
    #[inline]
    pub fn scratch_req<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        if op.nrows() == 0 {
            return StackReq::EMPTY;
        }

        op.apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec))
    }

    /// Transient scratch required by [`Self::solve_same_operator_in_place`] (and zero-allocation
    /// warm solves with [`Self::solve_in_place`]) for operator `op`, preconditioner `precond`,
    /// and the current [`Self::options`] under executor `exec`.
    #[inline]
    pub fn solve_same_operator_scratch_req<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &self,
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();
        let m = self.options.subspace_dim.min(n);

        if n == 0 || m == 0 {
            return StackReq::EMPTY;
        }

        let op_precond_req = Self::scratch_req(op, precond, exec);

        full_solve_scratch_req::<T>(
            n,
            self.options.subspace_dim,
            self.options.recycle_dim,
            op_precond_req,
            false,
        )
    }

    /// Start from a zero initial guess and return both the iterate and [`IterativeOutcome`],
    /// updating the recycled subspace `(U_k, C_k)` for subsequent solves.
    ///
    /// # Errors
    /// Returns [`SolveError`] if validation, allocation, cancellation, or operator /
    /// preconditioner application fails.
    pub fn solve_with_outcome<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<(Col<T>, IterativeOutcome<T::Real>), SolveError> {
        validate_system(op, precond, rhs.len(), rhs.len())?;
        self.options.validate()?;

        let mut x = Col::try_zeros(rhs.len())?;
        let mut buf = MemBuffer::new(Self::scratch_req(op, precond, exec));
        let outcome = self.solve_in_place(op, precond, rhs, x.view_mut(), exec, &mut buf)?;

        Ok((x, outcome))
    }

    /// Start from a zero initial guess and require convergence, updating the recycled subspace
    /// `(U_k, C_k)` for subsequent solves.
    ///
    /// # Errors
    /// Returns [`KrylovError::Solve`] if validation, allocation, cancellation, or operator /
    /// preconditioner application fails, or [`KrylovError::NotConverged`] if the solver stops
    /// without converging.
    pub fn solve<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
    ) -> Result<Col<T>, KrylovError<T::Real>> {
        let (x, outcome) = self.solve_with_outcome(op, precond, rhs, Executor::Seq)?;
        outcome.ensure_converged()?;

        Ok(x)
    }

    /// Solve in place using a borrowed [`ExecContext`], retaining the initial guess in `x` and
    /// updating the recycled subspace `(U_k, C_k)` for subsequent solves.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_with_context<'c, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let ctx = ctx.into();

        self.solve_in_place(op, precond, rhs, x, ctx.exec, ctx.scratch)
    }

    /// Solve `A x = b` in place starting from the initial guess in `x` using right-preconditioned
    /// GCRO-DR (Parks et al., 2006), recycling and updating `(U_k, C_k)` across restarts and
    /// consecutive linear systems.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond`, `rhs`, or `x` has mismatched
    /// length, `options` are invalid, tolerance scaling overflows, `scratch` is insufficient for
    /// [`Self::scratch_req`], execution is cancelled, or an operator / preconditioner call fails.
    pub fn solve_in_place<'s, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let n = validate_system(op, precond, rhs.len(), x.len())?;
        self.options.validate()?;

        if n == 0 {
            self.clear_subspace();

            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let min_req = Self::scratch_req(op, precond, exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(min_req)?;

        let full_req = full_solve_scratch_req::<T>(
            n,
            self.options.subspace_dim,
            self.options.recycle_dim,
            min_req,
            true,
        );

        if stack.can_hold(full_req) {
            self.solve_core(op, precond, rhs, x, false, exec, stack)
        } else {
            let mut owned_buf = MemBuffer::new(full_req);

            self.solve_core(
                op,
                precond,
                rhs,
                x,
                false,
                exec,
                MemStack::new(&mut owned_buf),
            )
        }
    }

    /// Solve `A x = b` in place for a new right-hand side with the **exact same** `(op, precond)`
    /// pair as the previous solve, skipping the `k` redundant operator and preconditioner applies
    /// used to re-project `U_k` onto a changed operator.
    ///
    /// When `scratch` is sized via [`Self::solve_same_operator_scratch_req`] and the recycled
    /// subspace storage is already warmed up for the current dimension and options, this fast path
    /// executes with **zero heap allocations**.
    ///
    /// Callers must only use this method when `(op, precond)` is identical to the pair that
    /// produced the stored `(U_k, C_k)` subspace; use [`Self::solve_in_place`] whenever `op` or
    /// `precond` has changed.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond`, `rhs`, or `x` has mismatched
    /// length, `options` are invalid, tolerance scaling overflows, `scratch` is insufficient for
    /// [`Self::solve_same_operator_scratch_req`], execution is cancelled, or an operator /
    /// preconditioner call fails.
    pub fn solve_same_operator_in_place<'s, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let n = validate_system(op, precond, rhs.len(), x.len())?;
        self.options.validate()?;

        if n == 0 {
            self.clear_subspace();

            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let req = self.solve_same_operator_scratch_req(op, precond, exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(req)?;

        self.solve_core(op, precond, rhs, x, true, exec, stack)
    }
}
