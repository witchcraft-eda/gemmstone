//! Preconditioned Conjugate Gradient (`Cg`) for real SPD and complex HPD linear operators.
use crate::{
    IterativeOptions, IterativeOutcome, MaxGain, TerminationReason, check_hermitian_positive,
    inner_product_scaled_with_norms, stopping_norm, view_stopping_norm,
};
use gemmstone_core::Accum;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_core::{LinOp, Preconditioner};

/// Preconditioned Conjugate Gradient solver (`A` and `M` must be SPD/HPD).
#[derive(Clone, Copy, Debug, Default)]
pub struct Cg;

impl Cg {
    /// Transient scratch required by [`Cg::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();
        if n == 0 {
            return StackReq::EMPTY;
        }
        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let sub = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec));
        // r, z, p, ap
        v.and(v).and(v).and(v).and(sub)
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

        let (mut r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i]);
        let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut ap, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        // r = b - A * x
        op.apply(
            x.as_view(),
            VectorViewMut::from_slice(&mut r),
            Accum::Add,
            -T::ONE,
            exec,
            stack,
        )?;
        let mut res_norm = stopping_norm(&r, options.norm);
        if !res_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }
        if res_norm <= tol {
            if x.as_view().iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: T::Real::from_f64(f64::NAN),
                });
            }
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: res_norm,
            });
        }

        precond.apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z),
            exec,
            stack,
        )?;
        if z.iter().any(|v| !v.is_finite()) {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }
        p.copy_from_slice(&z);

        let sqrt_n = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE).sqrt();
        let mut max_precond_gain: MaxGain<T::Real> = None;
        let mut max_op_gain: MaxGain<T::Real> = None;

        let (mut rz, r_inf, z_inf) = inner_product_scaled_with_norms(&r, &z)?;
        if !rz.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }
        if !check_hermitian_positive(rz, r_inf, z_inf, sqrt_n, &mut max_precond_gain) {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NotPositiveDefinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }

        for iter in 1..=options.max_iterations {
            exec.check_cancelled()?;
            op.apply(
                VectorView::from_slice(&p),
                VectorViewMut::from_slice(&mut ap),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let (pap, p_inf, ap_inf) = inner_product_scaled_with_norms(&p, &ap)?;
            if !pap.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            if !check_hermitian_positive(pap, p_inf, ap_inf, sqrt_n, &mut max_op_gain) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            let alpha = rz.div_real(pap);
            if !alpha.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            let alpha_t = T::from_real(alpha);
            let neg_alpha_t = -alpha_t;
            for i in 0..n {
                x[i] = gemmstone_core::Arithmetic::mul_add(alpha_t, p[i], x[i]);
                r[i] = gemmstone_core::Arithmetic::mul_add(neg_alpha_t, ap[i], r[i]);
            }
            if x.as_view().iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: T::Real::from_f64(f64::NAN),
                });
            }

            res_norm = stopping_norm(&r, options.norm);
            if !res_norm.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            if res_norm <= tol {
                // Verify true residual `b - A * x` before reporting convergence.
                for i in 0..n {
                    r[i] = rhs[i];
                }
                op.apply(
                    x.as_view(),
                    VectorViewMut::from_slice(&mut r),
                    Accum::Add,
                    -T::ONE,
                    exec,
                    stack,
                )?;
                res_norm = stopping_norm(&r, options.norm);
                if !res_norm.is_finite() || x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: res_norm,
                    });
                }
                if res_norm <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: iter,
                        residual: res_norm,
                    });
                }
            }

            // Form the next search direction only if another step is allowed.
            if iter == options.max_iterations {
                break;
            }

            precond.apply(
                VectorView::from_slice(&r),
                VectorViewMut::from_slice(&mut z),
                exec,
                stack,
            )?;
            if z.iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            let (rz_new, rn_inf, zn_inf) = inner_product_scaled_with_norms(&r, &z)?;
            if !rz_new.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            if !check_hermitian_positive(rz_new, rn_inf, zn_inf, sqrt_n, &mut max_precond_gain) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            let beta = rz_new.div_real(rz);
            if !beta.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            let beta_t = T::from_real(beta);
            for i in 0..n {
                p[i] = gemmstone_core::Arithmetic::mul_add(beta_t, p[i], z[i]);
            }
            rz = rz_new;
        }

        Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.max_iterations,
            last_residual: res_norm,
        })
    }
}
