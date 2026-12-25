//! Flexible Preconditioned Conjugate Gradient (`FlexibleCg`, truncated `FCG(1)` / Notay 2000)
//! for real SPD and complex HPD linear operators with variable, nonlinear, or mixed-precision
//! preconditioners.
//!
//! Unlike standard [`crate::Cg`], `FlexibleCg` explicitly `A`-orthogonalizes each new
//! preconditioned residual `z_{k+1}` against the previous search direction `p_k` using
//! `β_k = -⟨A p_k, z_{k+1}⟩ / ⟨p_k, A p_k⟩` and computes exact 1D `A`-norm minimizing steps
//! `α_k = ⟨p_k, r_k⟩ / ⟨p_k, A p_k⟩`, tolerating `FP32` or varying inner preconditioners while
//! requiring only four aligned scratch vectors (`r`, `z`, `p`, `ap`).
use crate::{
    IterativeOptions, IterativeOutcome, MaxGain, ScaledDot, TerminationReason,
    check_hermitian_positive, inner_product_scaled, inner_product_scaled_with_norms, stopping_norm,
    view_stopping_norm,
};
use gemmstone_core::Accum;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, LinOp, MemStack, One, Preconditioner,
    Scratch, StackReq, VectorView, VectorViewMut, Zero,
};

/// Period (in iterations) for exact `r = b - A * x` residual refreshes in [`FlexibleCg`].
const RESIDUAL_REFRESH_PERIOD: usize = 16;

/// Flexible Preconditioned Conjugate Gradient (`FCG(1)`) solver for SPD / HPD operators
/// paired with fixed, variable, or mixed-precision (`FP32`) preconditioners.
#[derive(Clone, Copy, Debug, Default)]
pub struct FlexibleCg;

impl FlexibleCg {
    /// Transient scratch required by [`FlexibleCg::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        Self::scratch_req_with_parts::<T>(
            op.nrows(),
            op.apply_scratch_req(exec),
            precond.apply_scratch_req(exec),
        )
    }

    /// Transient scratch required by [`FlexibleCg::solve_with_fn`] for a system of dimension `n`
    /// with explicit operator and preconditioner scratch requirements.
    pub fn scratch_req_with_parts<T: KernelScalar>(
        n: usize,
        op_scratch: StackReq,
        precond_scratch: StackReq,
    ) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        // r, z, p, ap
        v.and(v).and(v).and(v).and(op_scratch.or(precond_scratch))
    }

    /// Solve `A * x = b` starting from the initial guess in `x` with an arbitrary variable or
    /// mixed-precision preconditioner callback `apply_precond(r_k, z_k, exec, stack)` and
    /// **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `rhs` or `x` has mismatched length, `options`
    /// are invalid, tolerance scaling overflows, scratch is insufficient, execution is cancelled,
    /// or `op.apply` / `apply_precond` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_fn<'s, T, A, F>(
        op: &A,
        precond_scratch: StackReq,
        apply_precond: F,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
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
        options.validate(false)?;
        let mut scratch = scratch.into();
        if options.max_iterations == 0 {
            let stack = scratch.try_as_stack(crate::plan::initial_scratch_req(op, exec))?;
            return crate::plan::check_initial_guess(op, rhs, x.as_view(), options, exec, stack);
        }

        let stack = scratch.try_as_stack(Self::scratch_req_with_parts::<T>(
            n,
            op.apply_scratch_req(exec),
            precond_scratch,
        ))?;
        Self::solve_with_callback(op, apply_precond, rhs, x, options, exec, stack)
    }

    #[allow(clippy::too_many_arguments)]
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

        // Initial exact residual r = b - A * x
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

        apply_precond(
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
        let mut max_op_gain: MaxGain<T::Real> = None;

        let rz0 = inner_product_scaled(&r, &z)?;
        if !rz0.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }
        if rz0.is_zero() || rz0.mantissa.real() <= T::Real::ZERO {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NotPositiveDefinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }
        // `p == z` initially, so `<p, r> = conj(<r, z>)`.
        let mut pr = ScaledDot {
            mantissa: rz0.mantissa.conj(),
            scale: rz0.scale,
        };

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

            // Exact 1D A-norm minimizing step: alpha = <p, r> / <p, A p>.
            let alpha = if T::IS_REAL {
                T::from_real(pr.div_real(pap))
            } else {
                pr.ratio(pap)
            };
            if !alpha.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            let neg_alpha = -alpha;
            for i in 0..n {
                x[i] = Arithmetic::mul_add(alpha, p[i], x[i]);
                r[i] = Arithmetic::mul_add(neg_alpha, ap[i], r[i]);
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

            let refreshed = iter % RESIDUAL_REFRESH_PERIOD == 0 || res_norm <= tol;
            if refreshed {
                // Recompute exact true residual `r = b - A * x` without disturbing `ap`.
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

            apply_precond(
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

            let rz_new = inner_product_scaled(&r, &z)?;
            if !rz_new.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            if rz_new.is_zero() || rz_new.mantissa.real() <= T::Real::ZERO {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            // Notay FCG(1) A-orthogonalization: p_new = z_new - (<A p, z_new> / <p, A p>) * p.
            let ap_z = inner_product_scaled(&ap, &z)?;
            if !ap_z.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            let beta = if T::IS_REAL {
                T::from_real(-ap_z.div_real(pap))
            } else {
                -ap_z.ratio(pap)
            };
            if !beta.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            for i in 0..n {
                p[i] = Arithmetic::mul_add(beta, p[i], z[i]);
            }

            // Exact numerator `<p_new, r_new>` for the next 1D line search; if numerical drift
            // or a residual refresh compromised descent along `p`, restart from steepest
            // preconditioned direction `p = z`.
            let pr_cand = inner_product_scaled(&p, &r)?;
            if !pr_cand.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }
            if pr_cand.is_zero() || pr_cand.mantissa.real() <= T::Real::ZERO {
                p.copy_from_slice(&z);
                pr = ScaledDot {
                    mantissa: rz_new.mantissa.conj(),
                    scale: rz_new.scale,
                };
            } else {
                pr = pr_cand;
            }
        }

        Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.max_iterations,
            last_residual: res_norm,
        })
    }
}
