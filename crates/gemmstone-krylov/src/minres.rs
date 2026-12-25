//! Preconditioned Paige–Saunders Minimum Residual (`Minres`) solver for real symmetric
//! (`A = Aᵀ`) and complex Hermitian (`A = Aᴴ`) **indefinite** linear operators.
//!
//! Solves `A x = b` (including saddle-point KKT / MNA systems and indefinite Helmholtz operators
//! where [`crate::Cg`] terminates with [`TerminationReason::NotPositiveDefinite`])
//! using a 3-term Hermitian Lanczos recurrence in the SPD/HPD preconditioner inner product
//! `⟨v, z⟩ = vᴴ M⁻¹ v > 0` and incremental real Givens QR updates on the
//! tridiagonal Lanczos matrix with **zero heap allocations**.
use crate::{
    IterativeOptions, IterativeOutcome, MaxGain, ScaledDot, TerminationReason,
    check_hermitian_positive, check_hermitian_real, inner_product_scaled_with_norms, norm2,
    stopping_norm, view_stopping_norm,
};
use gemmstone_core::Accum;
use gemmstone_core::Arithmetic;
use gemmstone_core::Givens;
use gemmstone_core::Magnitude;
use gemmstone_core::SolveError;
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_core::{LinOp, Preconditioner};

/// Validate bilinear Hermitian symmetry `⟨u, Op w⟩ = ⟨Op u, w⟩`
/// across consecutive Lanczos vectors (detecting real non-symmetric as well as complex non-Hermitian
/// operators without extra `SpMV`s).
#[inline]
fn check_bilinear_symmetry<T: KernelScalar>(
    u: &[T],
    op_w: &[T],
    op_u: &[T],
    w: &[T],
    sqrt_n: T::Real,
    cancel_factor: T::Real,
) -> Result<bool, SolveError> {
    let (lhs, u_inf, op_w_inf) = inner_product_scaled_with_norms(u, op_w)?;
    let (rhs, op_u_inf, w_inf) = inner_product_scaled_with_norms(op_u, w)?;
    if !lhs.is_finite() || !rhs.is_finite() {
        return Ok(false);
    }
    let scale_s = Scaled::new(u_inf)
        .product(Scaled::new(op_w_inf))
        .plus(Scaled::new(op_u_inf).product(Scaled::new(w_inf)));
    if scale_s.is_zero() {
        return Ok(true);
    }
    // Normalize both inner products by `scale_s` so extreme-scale inputs (`1e200` / `1e-200`) never overflow!
    let lhs_norm = if lhs.is_zero() {
        T::ZERO
    } else {
        let m_abs = lhs.mantissa.abs();
        let unit = KernelScalar::div_fast(lhs.mantissa, T::from_real(m_abs));
        unit.scale(lhs.scale.product(Scaled::new(m_abs)).ratio(scale_s))
    };
    let rhs_norm = if rhs.is_zero() {
        T::ZERO
    } else {
        let m_abs = rhs.mantissa.abs();
        let unit = KernelScalar::div_fast(rhs.mantissa, T::from_real(m_abs));
        unit.scale(rhs.scale.product(Scaled::new(m_abs)).ratio(scale_s))
    };
    let diff = (lhs_norm - rhs_norm).abs();
    if !diff.is_finite() {
        return Ok(false);
    }
    let n_scale = sqrt_n * sqrt_n;
    let base_bound = T::Real::from_f64(1024.0) * n_scale * T::Real::EPSILON;
    let cancel_rel = (T::Real::from_f64(64.0) * n_scale * T::Real::EPSILON * cancel_factor)
        .min(T::Real::from_f64(0.05));
    Ok(diff <= base_bound.max(cancel_rel))
}

/// Compute √Re(vᴴz) without rounding the dot to the exponent range of the field.
#[inline]
fn scaled_positive_sqrt<T: KernelScalar>(dot: ScaledDot<T>) -> T::Real {
    dot.scale
        .product(Scaled::new(dot.mantissa.real()))
        .sqrt()
        .rounded()
}

#[inline]
fn scale_inv_in_place<T: KernelScalar>(vec: &mut [T], beta: T::Real) -> bool {
    let inv = KernelScalar::div_fast(T::Real::ONE, beta);
    let use_mul = inv.is_finite() && inv > T::Real::ZERO;
    let beta_t = T::from_real(beta);
    for slot in vec.iter_mut() {
        let q = if use_mul {
            let prod = slot.scale(inv);
            if prod.is_finite() {
                prod
            } else {
                KernelScalar::div_fast(*slot, beta_t)
            }
        } else {
            KernelScalar::div_fast(*slot, beta_t)
        };
        if !q.is_finite() {
            return false;
        }
        *slot = q;
    }
    true
}

/// Paige–Saunders Preconditioned Minimum Residual (`Minres`) solver for symmetric / Hermitian
/// (possibly indefinite) linear systems `A x = b` with an SPD / HPD preconditioner `M`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Minres;

impl Minres {
    /// Transient scratch required by [`Minres::solve_in_place`] (8 aligned vectors of length `n`
    /// plus operator/preconditioner scratch; **zero heap allocations**).
    pub fn scratch_req<T: KernelScalar, O: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &O,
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
        // v_prev, v, z_prev, z, az_prev, p, w_prev2, w_prev1
        v.and(v).and(v).and(v).and(v).and(v).and(v).and(v).and(sub)
    }

    /// Solve `A * x = b` starting from the initial guess in `x` with **zero heap allocations**.
    ///
    /// - `op` must be real symmetric (`A = Aᵀ`) or complex Hermitian (`A = Aᴴ`), and may be
    ///   positive definite, negative definite, or indefinite. Non-Hermitian operators are
    ///   rejected with [`TerminationReason::Breakdown`] (or [`TerminationReason::NotPositiveDefinite`]
    ///   if `precond` violates SPD/HPD positivity/symmetry).
    /// - `precond` must be symmetric / Hermitian positive definite (`⟨v, M⁻¹v⟩ > 0`);
    ///   indefinite or non-Hermitian preconditioners return [`TerminationReason::NotPositiveDefinite`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_inner<
        T: KernelScalar,
        O: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &O,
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

        let (mut v_prev, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i]);
        let (mut z_prev, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut az_prev, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_prev2, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_prev1, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        // Initial residual v = r_0 = b - A * x_0
        op.apply(
            x.as_view(),
            VectorViewMut::from_slice(&mut v),
            Accum::Add,
            -T::ONE,
            exec,
            stack,
        )?;
        let res0_norm = stopping_norm(&v, options.norm);
        if !res0_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res0_norm,
            });
        }
        if res0_norm <= tol {
            if x.as_view().iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: T::Real::from_f64(f64::NAN),
                });
            }
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: res0_norm,
            });
        }

        // z = M^{-1} v
        precond.apply(
            VectorView::from_slice(&v),
            VectorViewMut::from_slice(&mut z),
            exec,
            stack,
        )?;
        if z.iter().any(|val| !val.is_finite()) {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res0_norm,
            });
        }

        let sqrt_n = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE).sqrt();
        let mut max_precond_gain: MaxGain<T::Real> = None;
        let mut max_op_gain: MaxGain<T::Real> = None;

        let (vz0, v0_inf, z0_inf) = inner_product_scaled_with_norms(&v, &z)?;
        if !vz0.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res0_norm,
            });
        }
        if !check_hermitian_positive(vz0, v0_inf, z0_inf, sqrt_n, &mut max_precond_gain) {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NotPositiveDefinite,
                iterations: 0,
                last_residual: res0_norm,
            });
        }

        let beta1 = scaled_positive_sqrt(vz0);
        if !beta1.is_finite() || beta1 <= T::Real::ZERO {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res0_norm,
            });
        }
        if !scale_inv_in_place(&mut v, beta1) || !scale_inv_in_place(&mut z, beta1) {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res0_norm,
            });
        }

        let mut phi = beta1;
        let mut res_scale_ratio = {
            let r = Scaled::new(res0_norm).ratio(Scaled::new(beta1));
            if r.is_finite() && r > T::Real::ZERO {
                r
            } else {
                T::Real::ONE
            }
        };
        let mut last_true_res = res0_norm;

        let mut beta_k = T::Real::ZERO;
        let mut c_prev2 = T::Real::ONE;
        let mut s_prev2 = T::Real::ZERO;
        let mut c_prev1 = T::Real::ONE;
        let mut s_prev1 = T::Real::ZERO;

        for iter in 1..=options.max_iterations {
            exec.check_cancelled()?;
            // 1. p = A * z_k
            op.apply(
                VectorView::from_slice(&z),
                VectorViewMut::from_slice(&mut p),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let (zap, z_inf, p_inf) = inner_product_scaled_with_norms(&z, &p)?;
            if !zap.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }
            if !check_hermitian_real(zap, z_inf, p_inf, sqrt_n, &mut max_op_gain) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }
            let op_cancel = match max_op_gain {
                Some((max_sb, max_sa)) if z_inf > T::Real::ZERO && p_inf > T::Real::ZERO => {
                    let r = max_sb
                        .product(Scaled::new(z_inf))
                        .ratio(max_sa.product(Scaled::new(p_inf)));
                    if r.is_finite() && r > T::Real::ONE {
                        r
                    } else {
                        T::Real::ONE
                    }
                }
                _ => T::Real::ONE,
            };
            if iter >= 2 && !check_bilinear_symmetry(&z_prev, &p, &az_prev, &z, sqrt_n, op_cancel)?
            {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }

            let alpha_k = zap
                .scale
                .product(Scaled::new(zap.mantissa.real()))
                .rounded();
            if !alpha_k.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }

            // 2. Three-term Lanczos update: overwrite `v_prev` with `v_next = p - alpha_k * v_k - beta_k * v_{k-1}`,
            //    and rotate `p` into `az_prev` for step `iter + 1` (freeing `p` as residual scratch!).
            let neg_alpha = T::from_real(-alpha_k);
            let neg_beta = T::from_real(-beta_k);
            for i in 0..n {
                let tmp = gemmstone_core::Arithmetic::mul_add(neg_alpha, v[i], p[i]);
                v_prev[i] = gemmstone_core::Arithmetic::mul_add(neg_beta, v_prev[i], tmp);
            }
            core::mem::swap(&mut az_prev, &mut p);

            // 3. Apply SPD preconditioner `z_next = M^{-1} v_next` (stored into `z_prev`) and compute `beta_{k+1}`.
            let v_next_norm = norm2(&v_prev);
            if !v_next_norm.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }

            let beta_next = if v_next_norm == T::Real::ZERO {
                z_prev.fill(T::ZERO);
                T::Real::ZERO
            } else {
                precond.apply(
                    VectorView::from_slice(&v_prev),
                    VectorViewMut::from_slice(&mut z_prev),
                    exec,
                    stack,
                )?;
                if z_prev.iter().any(|val| !val.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: last_true_res,
                    });
                }

                let (vz_next, vn_inf, zn_inf) = inner_product_scaled_with_norms(&v_prev, &z_prev)?;
                if !vz_next.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: last_true_res,
                    });
                }
                if !check_hermitian_positive(vz_next, vn_inf, zn_inf, sqrt_n, &mut max_precond_gain)
                {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NotPositiveDefinite,
                        iterations: iter,
                        last_residual: last_true_res,
                    });
                }

                let pre_cancel = match max_precond_gain {
                    Some((max_sb, max_sa)) if vn_inf > T::Real::ZERO && zn_inf > T::Real::ZERO => {
                        let r = max_sb
                            .product(Scaled::new(vn_inf))
                            .ratio(max_sa.product(Scaled::new(zn_inf)));
                        if r.is_finite() && r > T::Real::ONE {
                            r
                        } else {
                            T::Real::ONE
                        }
                    }
                    _ => T::Real::ONE,
                };
                if !check_bilinear_symmetry(&v, &z_prev, &z, &v_prev, sqrt_n, pre_cancel)? {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NotPositiveDefinite,
                        iterations: iter,
                        last_residual: last_true_res,
                    });
                }

                let bn = scaled_positive_sqrt(vz_next);
                if !bn.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: last_true_res,
                    });
                }
                if bn > T::Real::ZERO
                    && (!scale_inv_in_place(&mut v_prev, bn)
                        || !scale_inv_in_place(&mut z_prev, bn))
                {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: last_true_res,
                    });
                }
                bn
            };

            // 4. Apply previous Givens rotations G_{k-2} and G_{k-1} to column `k` of tridiagonal `T_k`:
            //    [eps_k, tilde_delta_k]^T = G_{k-2} * [0, beta_k]^T
            //    [delta_k, tilde_gamma_k]^T = G_{k-1} * [tilde_delta_k, alpha_k]^T
            let eps_k = s_prev2 * beta_k;
            let tilde_delta_k = c_prev2 * beta_k;
            let delta_k =
                gemmstone_core::Arithmetic::mul_add(c_prev1, tilde_delta_k, s_prev1 * alpha_k);
            let tilde_gamma_k =
                gemmstone_core::Arithmetic::mul_add(-s_prev1, tilde_delta_k, c_prev1 * alpha_k);

            // Compute new real Givens rotation G_k eliminating `beta_next` against `tilde_gamma_k`.
            let (g_k, gamma_k) = Givens::<T::Real>::lartg(tilde_gamma_k, beta_next);
            let c_k = g_k.c;
            let s_k = g_k.s;
            if !gamma_k.is_finite() || !c_k.is_finite() || !s_k.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }
            if gamma_k == T::Real::ZERO {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }

            let tau_k = c_k * phi;
            let phi_k = -s_k * phi;
            if !tau_k.is_finite() || !phi_k.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: last_true_res,
                });
            }

            // 5. Update direction `w_k = (z_k - delta_k * w_{k-1} - eps_k * w_{k-2}) / gamma_k`
            //    in place in `w_prev2` and advance solution `x_k = x_{k-1} + tau_k * w_k`.
            let neg_delta = T::from_real(-delta_k);
            let neg_eps = T::from_real(-eps_k);
            let inv_gamma = KernelScalar::div_fast(T::Real::ONE, gamma_k);
            let use_inv_gamma = inv_gamma.is_finite() && inv_gamma != T::Real::ZERO;
            let gamma_t = T::from_real(gamma_k);
            let tau_t = T::from_real(tau_k);

            for i in 0..n {
                let num = gemmstone_core::Arithmetic::mul_add(
                    neg_eps,
                    w_prev2[i],
                    gemmstone_core::Arithmetic::mul_add(neg_delta, w_prev1[i], z[i]),
                );
                let wk_i = if use_inv_gamma {
                    let prod = num.scale(inv_gamma);
                    if prod.is_finite() {
                        prod
                    } else {
                        KernelScalar::div_fast(num, gamma_t)
                    }
                } else {
                    KernelScalar::div_fast(num, gamma_t)
                };
                if !wk_i.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::Breakdown,
                        iterations: iter,
                        last_residual: last_true_res,
                    });
                }
                w_prev2[i] = wk_i;
                x[i] = gemmstone_core::Arithmetic::mul_add(tau_t, wk_i, x[i]);
            }
            if x.as_view().iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: T::Real::from_f64(f64::NAN),
                });
            }
            core::mem::swap(&mut w_prev2, &mut w_prev1);

            // 6. Check estimated unpreconditioned residual (or invariant-subspace termination)
            //    and always verify true `||b - A * x||_2 <= tol` before declaring convergence.
            let phi_abs = phi_k.abs();
            let est_res = Scaled::new(res_scale_ratio)
                .product(Scaled::new(phi_abs))
                .rounded();
            last_true_res = est_res;

            if est_res <= tol || phi_abs <= tol || beta_next == T::Real::ZERO {
                for i in 0..n {
                    p[i] = rhs[i];
                }
                op.apply(
                    x.as_view(),
                    VectorViewMut::from_slice(&mut p),
                    Accum::Add,
                    -T::ONE,
                    exec,
                    stack,
                )?;
                let true_res = stopping_norm(&p, options.norm);
                if !true_res.is_finite() || x.as_view().iter().any(|val| !val.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: true_res,
                    });
                }
                last_true_res = true_res;
                if true_res <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: iter,
                        residual: true_res,
                    });
                }
                if beta_next == T::Real::ZERO {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::Breakdown,
                        iterations: iter,
                        last_residual: true_res,
                    });
                }
                if phi_abs > T::Real::ZERO {
                    let updated_ratio = Scaled::new(true_res).ratio(Scaled::new(phi_abs));
                    if updated_ratio.is_finite() && updated_ratio > T::Real::ZERO {
                        res_scale_ratio = updated_ratio;
                    }
                }
            }

            // 7. Advance Lanczos vectors and QR state to step `k + 1`.
            core::mem::swap(&mut v_prev, &mut v);
            core::mem::swap(&mut z_prev, &mut z);
            beta_k = beta_next;
            c_prev2 = c_prev1;
            s_prev2 = s_prev1;
            c_prev1 = c_k;
            s_prev1 = s_k;
            phi = phi_k;
        }

        // Recompute exact true residual `||b - A * x||_2` on `MaxIterations` exit.
        for i in 0..n {
            p[i] = rhs[i];
        }
        op.apply(
            x.as_view(),
            VectorViewMut::from_slice(&mut p),
            Accum::Add,
            -T::ONE,
            exec,
            stack,
        )?;
        let final_res = stopping_norm(&p, options.norm);
        if !final_res.is_finite() || x.as_view().iter().any(|val| !val.is_finite()) {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: options.max_iterations,
                last_residual: final_res,
            });
        }
        if final_res <= tol {
            return Ok(IterativeOutcome::Converged {
                iterations: options.max_iterations,
                residual: final_res,
            });
        }

        Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.max_iterations,
            last_residual: final_res,
        })
    }
}
