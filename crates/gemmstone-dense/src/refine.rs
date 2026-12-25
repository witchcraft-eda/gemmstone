//! Composable componentwise backward-error validation and iterative refinement
//! using extended-range [`gemmstone_core::ProductAccumulator`] and [`gemmstone_core::ScaledSum`] arithmetic from `gemmstone-core`.
use crate::error::{ConjTrans, SolveError};
use crate::lu::Lu;

use gemmstone_core::Float;

use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, StackReq, VectorView,
    VectorViewMut,
};

pub use gemmstone_core::refine::*;

impl<T: KernelScalar> Lu<T> {
    /// Scratch memory required for [`Lu::refine_in_place`].
    pub fn refine_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        let res_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let cand_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let solve_req = Self::solve_scratch_req_for(n, 1, exec);
        res_req.and(cand_req).and(solve_req)
    }

    /// Perform iterative refinement on `sol` in place for `A * x = b` using extended-range
    /// [`gemmstone_core::ProductAccumulator`] residuals and caller-supplied `&original` (without cloning `original`).
    ///
    /// Never worsens `sol`: a step is accepted only if it strictly reduces the componentwise
    /// backward error.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `original`, `rhs`, or `sol` dimensions mismatch, inputs contain
    /// non-finite values, scratch is insufficient, execution is cancelled, or an internal solve
    /// fails.
    pub fn refine_in_place<'s>(
        &self,
        original: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        max_steps: usize,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<RefinementReport<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::refine_scratch_req(self.nrows(), exec))?;
        self.refine_with_trans_in_place(
            original,
            ConjTrans::NoTrans,
            rhs,
            sol,
            max_steps,
            exec,
            &mut *stack,
        )
    }

    /// Perform iterative refinement on `sol` in place for `op(A) * x = b` (`NoTrans`, `Trans`,
    /// or `ConjTrans`) using extended-range [`gemmstone_core::ProductAccumulator`] residuals.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `original`, `rhs`, or `sol` dimensions mismatch, inputs contain
    /// non-finite values, scratch is insufficient, execution is cancelled, or an internal solve
    /// fails.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_with_trans_in_place<'s>(
        &self,
        original: MatrixView<'_, T>,
        trans: ConjTrans,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        max_steps: usize,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<RefinementReport<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::refine_scratch_req(self.nrows(), exec))?;
        let n = self.nrows();
        if original.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: original.shape(),
            });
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

        let initial_err = componentwise_backward_error_trans(original, trans, rhs, sol.as_view())?;
        let target = T::Real::EPSILON * T::Real::from_f64(4.0);
        if initial_err <= target || n == 0 {
            return Ok(RefinementReport {
                status: RefinementStatus::Converged,
                iterations: 0,
                initial_backward_error: initial_err,
                final_backward_error: initial_err,
            });
        }
        if max_steps == 0 {
            return Ok(RefinementReport {
                status: RefinementStatus::MaxIterations,
                iterations: 0,
                initial_backward_error: initial_err,
                final_backward_error: initial_err,
            });
        }

        let (mut res_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let mut best_err = initial_err;
        let half = T::Real::from_f64(0.5);

        for iter in 1..=max_steps {
            match compute_residual_scaled_trans(original, trans, rhs, sol.as_view(), &mut res_buf) {
                Ok(()) => {}
                Err(SolveError::OutOfRange) => {
                    return Ok(RefinementReport {
                        status: RefinementStatus::Stagnated,
                        iterations: iter,
                        initial_backward_error: initial_err,
                        final_backward_error: best_err,
                    });
                }
                Err(err) => return Err(err),
            }
            {
                let res_mat = MatrixViewMut::from_row_major(&mut res_buf, n, 1)?;
                match self.solve_in_place(res_mat, trans, exec, &mut *stack) {
                    Ok(()) => {}
                    Err(SolveError::OutOfRange) => {
                        return Ok(RefinementReport {
                            status: RefinementStatus::Stagnated,
                            iterations: iter,
                            initial_backward_error: initial_err,
                            final_backward_error: best_err,
                        });
                    }
                    Err(err) => return Err(err),
                }
            }

            for i in 0..n {
                let updated = sol[i] + res_buf[i];
                if !updated.is_finite() {
                    return Ok(RefinementReport {
                        status: RefinementStatus::Stagnated,
                        iterations: iter,
                        initial_backward_error: initial_err,
                        final_backward_error: best_err,
                    });
                }
                cand_buf[i] = updated;
            }

            let cand_view = VectorView::from_slice(&cand_buf);
            let cand_err = match componentwise_backward_error_trans(original, trans, rhs, cand_view)
            {
                Ok(err) => err,
                Err(SolveError::OutOfRange) => {
                    return Ok(RefinementReport {
                        status: RefinementStatus::Stagnated,
                        iterations: iter,
                        initial_backward_error: initial_err,
                        final_backward_error: best_err,
                    });
                }
                Err(err) => return Err(err),
            };

            if cand_err < best_err {
                for (dst, &src) in sol.iter_mut().zip(cand_buf.iter()) {
                    *dst = src;
                }
                let improved_significantly = cand_err <= best_err * half;
                best_err = cand_err;
                if best_err <= target {
                    return Ok(RefinementReport {
                        status: RefinementStatus::Converged,
                        iterations: iter,
                        initial_backward_error: initial_err,
                        final_backward_error: best_err,
                    });
                }
                if !improved_significantly {
                    return Ok(RefinementReport {
                        status: RefinementStatus::Stagnated,
                        iterations: iter,
                        initial_backward_error: initial_err,
                        final_backward_error: best_err,
                    });
                }
            } else {
                return Ok(RefinementReport {
                    status: RefinementStatus::Stagnated,
                    iterations: iter,
                    initial_backward_error: initial_err,
                    final_backward_error: best_err,
                });
            }
        }

        Ok(RefinementReport {
            status: RefinementStatus::MaxIterations,
            iterations: max_steps,
            initial_backward_error: initial_err,
            final_backward_error: best_err,
        })
    }
}
