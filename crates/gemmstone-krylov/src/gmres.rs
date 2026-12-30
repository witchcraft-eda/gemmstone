//! Right-preconditioned restarted GMRES(`m`) with Modified Gram-Schmidt reorthogonalization
//! and unitary Givens rotations for general real and complex linear operators.
use crate::arnoldi::ArnoldiHessenberg;
use crate::vec_ops::{par_norm_inf, par_norm2};
use crate::{
    IterativeOptions, IterativeOutcome, StoppingNorm, TerminationReason, view_stopping_norm,
};
use gemmstone_core::Accum;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::{
    Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, StackReq, VectorView, VectorViewMut,
    Zero,
};
use gemmstone_core::{LinOp, Preconditioner};

/// Restarted right-preconditioned GMRES solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gmres;

impl Gmres {
    /// Transient scratch required by [`Gmres::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        restart: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();
        let m = restart.max(1).min(n.max(1));
        if n == 0 {
            return StackReq::EMPTY;
        }
        let v_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let sub = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec));
        ArnoldiHessenberg::<T>::scratch_req(n, m)
            .and(v_req) // r / w
            .and(v_req) // z
            .and(v_req) // dx
            .and(sub)
    }

    /// Solve `A * x = b` starting from the initial guess in `x` with **zero heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_inner<
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let n = op.nrows();
        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let m = options.cycle_len().min(n);
        let b_norm = view_stopping_norm(rhs, options.norm);
        if !b_norm.is_finite()
            || rhs.iter().any(|v| !v.is_finite())
            || x.as_view().iter().any(|v| !v.is_finite())
        {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: T::Real::from_f64(f64::NAN),
            });
        }
        let tol = crate::plan::compute_tolerance(options, b_norm)?;

        ArnoldiHessenberg::<T>::with_stack(n, m, stack, |mut arnoldi, stack| {
            let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut dx, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            let mut total_iters = 0usize;
            let mut prev_cycle_beta = T::Real::ZERO;
            let mut stagnant_cycles = 0usize;

            loop {
                for i in 0..n {
                    w[i] = rhs[i];
                }
                op.apply(
                    x.as_view(),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Add,
                    -T::ONE,
                    exec,
                    stack,
                )?;

                let beta = par_norm2(&w, exec);
                let res_norm = match options.norm {
                    StoppingNorm::L2 => beta,
                    StoppingNorm::LInf => par_norm_inf(&w, exec),
                };
                if !beta.is_finite() || !res_norm.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: res_norm,
                    });
                }
                if res_norm <= tol {
                    if x.as_view().iter().any(|v| !v.is_finite()) {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: T::Real::from_f64(f64::NAN),
                        });
                    }
                    return Ok(IterativeOutcome::Converged {
                        iterations: total_iters,
                        residual: res_norm,
                    });
                }
                if total_iters >= options.max_iterations {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::MaxIterations,
                        iterations: total_iters,
                        last_residual: res_norm,
                    });
                }
                if total_iters > 0
                    && beta
                        >= prev_cycle_beta
                            * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
                {
                    stagnant_cycles += 1;
                    if stagnant_cycles >= 3 {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::Stagnated,
                            iterations: total_iters,
                            last_residual: res_norm,
                        });
                    }
                } else {
                    stagnant_cycles = 0;
                }
                prev_cycle_beta = beta;
                let last_res = res_norm;

                arnoldi.init_cycle(&w, beta, exec);
                let steps_this_cycle = m.min(options.max_iterations - total_iters);

                for _ in 0..steps_this_cycle {
                    exec.check_cancelled()?;
                    let Some(v) = arnoldi.current_vector() else {
                        break;
                    };
                    total_iters += 1;

                    precond.apply(
                        VectorView::from_slice(v),
                        VectorViewMut::from_slice(&mut z),
                        exec,
                        stack,
                    )?;
                    if z.iter().any(|v| !v.is_finite()) {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }
                    op.apply(
                        VectorView::from_slice(&z),
                        VectorViewMut::from_slice(&mut w),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;

                    let step = match arnoldi
                        .advance_step(&mut w, exec)
                        .map_err(crate::arnoldi::termination_reason)
                    {
                        Ok(s) => s,
                        Err(reason) => {
                            return Ok(IterativeOutcome::NotConverged {
                                reason,
                                iterations: total_iters,
                                last_residual: last_res,
                            });
                        }
                    };
                    if step.est_residual <= tol || step.happy_breakdown {
                        break;
                    }
                }

                if let Err(error) = arnoldi.compute_direction(&mut dx, exec) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: crate::arnoldi::termination_reason(error),
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                precond.apply(
                    VectorView::from_slice(&dx),
                    VectorViewMut::from_slice(&mut z),
                    exec,
                    stack,
                )?;
                if z.iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }
                for row in 0..n {
                    x[row] += z[row];
                }
                if x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }
            }
        })
    }
}
