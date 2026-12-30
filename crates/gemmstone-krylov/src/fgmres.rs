//! Restarted Flexible GMRES (`FGMRES(m)`, Saad 1993) in full outer precision (`FP64` / `Complex<f64>`).
//!
//! Unlike standard GMRES, `FGMRES` retains the preconditioned search basis `Z_m = [z_0, ..., z_{m-1}]`
//! explicitly, allowing **variable, nonlinear, or `FP32` inner right-preconditioners** `z_j = M_j^{-1}(v_j)`
//! (e.g., `FP32` block-circulant `HB`/`PAC` preconditioners or `FP32` AMG V-cycles) while keeping
//! Arnoldi orthogonalization and final residual verification in full `FP64`.
use crate::arnoldi::{ArnoldiHessenberg, accumulate_columns};
use crate::vec_ops::{par_norm_inf, par_norm2, par_stopping_norm};
use crate::{IterativeOptions, IterativeOutcome, StoppingNorm, TerminationReason};
use gemmstone_core::Accum;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::{
    Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, StackReq, VectorView, VectorViewMut,
    Zero,
};
use gemmstone_core::{LinOp, Preconditioner};

/// Restarted Flexible GMRES (`FGMRES(m)`) supporting variable / mixed-precision right preconditioners.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fgmres;

impl Fgmres {
    /// Transient scratch required by [`Fgmres::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        restart: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        Self::scratch_req_with_parts::<T>(
            op.nrows(),
            restart,
            op.apply_scratch_req(exec),
            precond.apply_scratch_req(exec),
        )
    }

    /// Transient scratch required by [`Fgmres::solve_with_fn`] on a system of dimension `n`
    /// with Krylov restart `restart` and explicit operator / preconditioner scratch requirements.
    pub fn scratch_req_with_parts<T: KernelScalar>(
        n: usize,
        restart: usize,
        op_scratch: StackReq,
        precond_scratch: StackReq,
    ) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        let m = restart.max(1).min(n.max(1));
        let z_basis = StackReq::new_aligned::<T>(n.saturating_mul(m), LANE_ALIGN);
        let vecs = StackReq::new_aligned::<T>(n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN));
        ArnoldiHessenberg::<T>::scratch_req(n, m)
            .and(z_basis)
            .and(vecs)
            .and(op_scratch.or(precond_scratch))
    }

    pub(super) fn solve_inner<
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
        stack: &mut MemStack,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        Self::solve_with_callback(
            op,
            |src, dst, e, s| precond.apply(src, dst, e, s),
            rhs,
            x,
            options,
            exec,
            stack,
        )
    }

    /// Solve `A * x = b` with an arbitrary variable / `FP32` right-preconditioner callback
    /// `apply_precond(v_j, z_j, exec, stack)`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `rhs` or `x` has mismatched length, `options`
    /// (including `restart`) are invalid, tolerance scaling overflows, scratch is insufficient,
    /// execution is cancelled, or `op.apply` / `apply_precond` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_fn<'s, T, A, F>(
        op: &A,
        precond_scratch: StackReq,
        apply_precond: F,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        F: FnMut(
            VectorView<'_, T>,
            VectorViewMut<'_, T>,
            Executor<'_>,
            &mut MemStack,
        ) -> Result<(), SolveError>,
    {
        exec.check_cancelled()?;
        let n = op.nrows();
        if op.ncols() != n {
            return Err(SolveError::NonSquare);
        }
        crate::plan::check_length(n, rhs.len())?;
        crate::plan::check_length(n, x.len())?;
        options.validate(true)?;
        let mut scratch = scratch.into();
        if options.max_iterations == 0 {
            let stack = scratch.try_as_stack(crate::plan::initial_scratch_req(op, exec))?;
            return crate::plan::check_initial_guess(op, rhs, x.as_view(), options, exec, stack);
        }

        let stack = scratch.try_as_stack(Self::scratch_req_with_parts::<T>(
            n,
            options.cycle_len(),
            op.apply_scratch_req(exec),
            precond_scratch,
        ))?;
        Self::solve_with_callback(op, apply_precond, rhs, x, options, exec, stack)
    }

    fn solve_with_callback<T, A, F>(
        op: &A,
        mut apply_precond: F,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<IterativeOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        F: FnMut(
            VectorView<'_, T>,
            VectorViewMut<'_, T>,
            Executor<'_>,
            &mut MemStack,
        ) -> Result<(), SolveError>,
    {
        let n = op.nrows();
        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let m = options.cycle_len().min(n);
        ArnoldiHessenberg::<T>::with_stack(n, m, stack, |mut arnoldi, stack| {
            let (mut z_basis, stack) = stack.make_aligned_with::<T>(n * m, LANE_ALIGN, |_| T::ZERO);
            let (mut r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut w, sub_stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            for i in 0..n {
                if !rhs[i].is_finite() || !x[i].is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: 0,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }
                w[i] = rhs[i];
            }
            let b_norm = par_stopping_norm(&w, options.norm, exec);
            if !b_norm.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: b_norm,
                });
            }
            let tol = crate::plan::compute_tolerance(options, b_norm)?;

            let mut total_iters = 0usize;
            let mut prev_cycle_beta = T::Real::ZERO;
            let mut stagnant_cycles = 0usize;

            loop {
                for i in 0..n {
                    w[i] = x[i];
                }
                op.apply(
                    VectorView::from_slice(&w),
                    VectorViewMut::from_slice(&mut r),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    sub_stack,
                )?;
                for i in 0..n {
                    r[i] = rhs[i] - r[i];
                }
                let beta = par_norm2(&r, exec);
                let res_norm = match options.norm {
                    StoppingNorm::L2 => beta,
                    StoppingNorm::LInf => par_norm_inf(&r, exec),
                };
                let mut last_res = res_norm;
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

                arnoldi.init_cycle(&r, beta, exec);
                for _ in 0..m {
                    exec.check_cancelled()?;
                    if total_iters >= options.max_iterations {
                        break;
                    }
                    let Some(v) = arnoldi.current_vector() else {
                        break;
                    };
                    let j = arnoldi.steps_done();
                    let z_j = &mut z_basis[j * n..(j + 1) * n];
                    apply_precond(
                        VectorView::from_slice(v),
                        VectorViewMut::from_slice(z_j),
                        exec,
                        sub_stack,
                    )?;
                    if z_j.iter().any(|v| !v.is_finite()) {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }
                    op.apply(
                        VectorView::from_slice(z_j),
                        VectorViewMut::from_slice(&mut w),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        sub_stack,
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
                    total_iters += 1;
                    if options.norm == StoppingNorm::L2 {
                        last_res = step.est_residual;
                    }
                    if step.est_residual <= tol || step.happy_breakdown {
                        break;
                    }
                }

                let y = match arnoldi
                    .solve_least_squares()
                    .map_err(crate::arnoldi::termination_reason)
                {
                    Ok(y) => y,
                    Err(reason) => {
                        return Ok(IterativeOutcome::NotConverged {
                            reason,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }
                };
                for i in 0..n {
                    w[i] = x[i];
                }
                accumulate_columns(&z_basis, n, y, &mut w, exec);
                for i in 0..n {
                    x[i] = w[i];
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
