//! Right-preconditioned BiCGSTAB for general unsymmetric real and complex linear operators.
use crate::{
    IterativeOptions, IterativeOutcome, ScaledDot, TerminationReason, inner_product_scaled,
    stopping_norm, view_stopping_norm,
};
use gemmstone_core::Accum;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, StackReq, VectorView, VectorViewMut,
    Zero,
};
use gemmstone_core::{LinOp, Preconditioner};

/// Right-preconditioned BiCGSTAB solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct BiCgStab;

impl BiCgStab {
    /// Transient scratch required by [`BiCgStab::solve_in_place`].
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
        // r, r_hat, p, v, s, t, y, z (8 vectors)
        v.and(v).and(v).and(v).and(v).and(v).and(v).and(v).and(sub)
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
        let (mut r_hat, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut s, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut t, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut y, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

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
            if x.as_view().iter().any(|val| !val.is_finite()) {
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

        r_hat.copy_from_slice(&r);
        let mut rho_prev = ScaledDot {
            mantissa: T::ONE,
            scale: Scaled::new(T::Real::ONE),
        };
        let mut alpha = T::ONE;
        let mut omega = T::ONE;
        let mut fresh_cycle = true;

        for iter in 1..=options.max_iterations {
            exec.check_cancelled()?;
            let rho = inner_product_scaled(&r_hat, &r)?;
            if !rho.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            if rho.is_zero() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            if fresh_cycle {
                p.copy_from_slice(&r);
                fresh_cycle = false;
            } else {
                let beta = rho.times(alpha).ratio(rho_prev.times(omega));
                if !beta.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::Breakdown,
                        iterations: iter,
                        last_residual: res_norm,
                    });
                }
                let neg_omega = -omega;
                for i in 0..n {
                    let pv = gemmstone_core::Arithmetic::mul_add(neg_omega, v[i], p[i]);
                    p[i] = gemmstone_core::Arithmetic::mul_add(beta, pv, r[i]);
                }
            }

            // y = M^{-1} p, v = A y
            precond.apply(
                VectorView::from_slice(&p),
                VectorViewMut::from_slice(&mut y),
                exec,
                stack,
            )?;
            if y.iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            op.apply(
                VectorView::from_slice(&y),
                VectorViewMut::from_slice(&mut v),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let r_hat_v = inner_product_scaled(&r_hat, &v)?;
            if !r_hat_v.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            if r_hat_v.is_zero() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            alpha = rho.ratio(r_hat_v);
            if !alpha.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            // s = r - alpha * v
            let neg_alpha = -alpha;
            for i in 0..n {
                s[i] = gemmstone_core::Arithmetic::mul_add(neg_alpha, v[i], r[i]);
            }

            let s_norm = stopping_norm(&s, options.norm);
            if !s_norm.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: s_norm,
                });
            }
            if s_norm <= tol {
                for i in 0..n {
                    x[i] = gemmstone_core::Arithmetic::mul_add(alpha, y[i], x[i]);
                }
                if x.as_view().iter().any(|val| !val.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }
                // Verify true residual `b - A * x` before declaring convergence.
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
                if !res_norm.is_finite() || x.as_view().iter().any(|val| !val.is_finite()) {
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
                r_hat.copy_from_slice(&r);
                fresh_cycle = true;
                continue;
            }

            // z = M^{-1} s, t = A z
            precond.apply(
                VectorView::from_slice(&s),
                VectorViewMut::from_slice(&mut z),
                exec,
                stack,
            )?;
            if z.iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: s_norm,
                });
            }
            op.apply(
                VectorView::from_slice(&z),
                VectorViewMut::from_slice(&mut t),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let tt = inner_product_scaled(&t, &t)?;
            let ts = inner_product_scaled(&t, &s)?;
            if !tt.is_finite() || !ts.is_finite() || tt.is_zero() {
                // Commit the valid half-step `x += alpha * y` so `x` matches `last_residual: s_norm`.
                let mut half_ok = true;
                for i in 0..n {
                    let cand = gemmstone_core::Arithmetic::mul_add(alpha, y[i], x[i]);
                    if !cand.is_finite() {
                        half_ok = false;
                        break;
                    }
                    z[i] = cand;
                }
                let reported_res = if half_ok {
                    for i in 0..n {
                        x[i] = z[i];
                    }
                    s_norm
                } else {
                    res_norm
                };
                let reason = if !tt.is_finite() || !ts.is_finite() {
                    TerminationReason::NonFinite
                } else {
                    TerminationReason::Breakdown
                };
                return Ok(IterativeOutcome::NotConverged {
                    reason,
                    iterations: iter,
                    last_residual: reported_res,
                });
            }

            omega = ts.ratio(tt);
            if !omega.is_finite() {
                let mut half_ok = true;
                for i in 0..n {
                    let cand = gemmstone_core::Arithmetic::mul_add(alpha, y[i], x[i]);
                    if !cand.is_finite() {
                        half_ok = false;
                        break;
                    }
                    z[i] = cand;
                }
                let reported_res = if half_ok {
                    for i in 0..n {
                        x[i] = z[i];
                    }
                    s_norm
                } else {
                    res_norm
                };
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: reported_res,
                });
            }

            // x += alpha * y + omega * z; r = s - omega * t
            let neg_omega = -omega;
            for i in 0..n {
                let xi = gemmstone_core::Arithmetic::mul_add(alpha, y[i], x[i]);
                x[i] = gemmstone_core::Arithmetic::mul_add(omega, z[i], xi);
                r[i] = gemmstone_core::Arithmetic::mul_add(neg_omega, t[i], s[i]);
            }
            if x.as_view().iter().any(|val| !val.is_finite()) {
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
                if !res_norm.is_finite() || x.as_view().iter().any(|val| !val.is_finite()) {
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
                r_hat.copy_from_slice(&r);
                fresh_cycle = true;
                continue;
            }
            if omega == T::ZERO {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            rho_prev = rho;
        }

        Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.max_iterations,
            last_residual: res_norm,
        })
    }
}
