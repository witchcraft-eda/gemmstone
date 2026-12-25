//! Condition estimates for reusable dense factors.
use crate::{Cholesky, Lu};
pub use gemmstone_core::rcond::*;
use gemmstone_core::{Executor, KernelScalar, SolveError, StackReq};
impl<T: KernelScalar> Lu<T> {
    /// Scratch memory required for [`Lu::estimate_rcond_1`].
    pub fn rcond_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        rcond_estimate_scratch_req::<T>(n, Self::solve_scratch_req_for(n, 1, exec))
    }

    /// Estimate the 1-norm reciprocal condition number `0 ≤ rcond₁(A) ≤ 1`
    /// given `a_norm_1 = ||A||_1` (computed via [`matrix_norm_1`] before factorization)
    /// in `<= 5` triangular solve pairs with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a_norm_1` is negative or non-finite, scratch is insufficient,
    /// execution is cancelled, or an internal triangular solve fails.
    pub fn estimate_rcond_1<'s>(
        &self,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<T::Real, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::rcond_scratch_req(self.nrows(), exec))?;
        let n = self.nrows();
        estimate_rcond_1_with(n, a_norm_1, stack, |trans, v, sub_stack| {
            self.solve_vec_in_place(v, trans, exec, sub_stack)
        })
    }
}

impl<T: KernelScalar> Cholesky<T> {
    /// Scratch memory required for [`Cholesky::estimate_rcond_1`].
    pub fn rcond_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        rcond_estimate_scratch_req::<T>(n, Self::solve_scratch_req_for(n, 1, exec))
    }

    /// Estimate the 1-norm reciprocal condition number `0 ≤ rcond₁(A) ≤ 1`
    /// of a symmetric/Hermitian positive-definite matrix given `a_norm_1 = ||A||_1`
    /// (computed via [`matrix_norm_1`] or [`matrix_hermitian_norm_1`])
    /// with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a_norm_1` is negative or non-finite, scratch is insufficient,
    /// execution is cancelled, or an internal triangular solve fails.
    pub fn estimate_rcond_1<'s>(
        &self,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<T::Real, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::rcond_scratch_req(self.nrows(), exec))?;
        let n = self.nrows();
        // Since A = A^H for SPD/HPD matrices, both NoTrans and ConjTrans solves are A^{-1} v.
        estimate_rcond_1_with(n, a_norm_1, stack, |_trans, v, sub_stack| {
            self.solve_vec_in_place(v, exec, sub_stack)
        })
    }
}
