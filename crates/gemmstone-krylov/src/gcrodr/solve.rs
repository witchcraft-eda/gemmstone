use super::GcroDr;
use super::kernels::{
    basis_axpy_add_tiled, basis_axpy_sub_tiled, basis_dot_conj_tiled, compute_tolerance,
    compute_true_residual, max_recycled_dim, scale_div_in_place, scale_div_slice,
    solve_upper_triangular,
};
use crate::{
    IterativeOutcome, StoppingNorm, TerminationReason, norm_inf, norm2, stopping_norm,
    view_stopping_norm,
};
use gemmstone_core::{
    Accum, Arithmetic, Executor, Float, Givens, KernelScalar, LANE_ALIGN, LinOp, MemStack, One,
    Preconditioner, SolveError, VectorView, VectorViewMut, Zero,
};

impl<T: KernelScalar> GcroDr<T> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_core<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        same_operator: bool,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let n = op.nrows();

        let b_norm = view_stopping_norm(rhs, self.options.norm);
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

        let tol = compute_tolerance(self.options, b_norm)?;

        let m = self.options.subspace_dim.min(n);
        let k_target = self.options.recycle_dim.min(m.saturating_sub(1));
        let k_max = max_recycled_dim::<T>(m, k_target);
        let k_slot = k_max.max(1);

        let (mut r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut dx_u, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut v_basis, stack) =
            stack.make_aligned_with::<T>((m + 1) * n, LANE_ALIGN, |_| T::ZERO);
        let (mut h_raw, stack) = stack.make_aligned_with::<T>((m + 1) * m, LANE_ALIGN, |_| T::ZERO);
        let (mut h_rot, stack) = stack.make_aligned_with::<T>((m + 1) * m, LANE_ALIGN, |_| T::ZERO);
        let (mut b_mat, stack) = stack.make_aligned_with::<T>(k_slot * m, LANE_ALIGN, |_| T::ZERO);
        let (mut rotations, stack) = stack.make_with::<Givens<T>>(m, |_| Givens::IDENTITY);
        let (mut g_rhs, stack) = stack.make_aligned_with::<T>(m + 1, LANE_ALIGN, |_| T::ZERO);
        let (mut y_v, stack) = stack.make_aligned_with::<T>(m, LANE_ALIGN, |_| T::ZERO);
        let (mut hy, stack) = stack.make_aligned_with::<T>(m + 1, LANE_ALIGN, |_| T::ZERO);
        let (mut t_u, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);
        let (mut delta_c, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);
        let (mut delta_v, stack) = stack.make_aligned_with::<T>(m + 1, LANE_ALIGN, |_| T::ZERO);

        compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;

        let init_res = stopping_norm(&r, self.options.norm);
        if !init_res.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: init_res,
            });
        }

        if init_res <= tol {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: init_res,
            });
        }

        if self.options.max_iterations == 0 {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                last_residual: init_res,
            });
        }

        if self.dim != n || k_target == 0 {
            self.clear_subspace();
        } else if self.recycled_cols > k_max {
            self.recycled_cols = k_max;
            self.u_data.truncate(k_max * n);
            self.c_data.truncate(k_max * n);
        }

        // Phase 1: Unless `same_operator` is set (so `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k`
        // already hold), refresh any stored recycled subspace for the new `(op, precond)`.
        // Then project `r` orthogonally to `C_k`.
        if self.recycled_cols > 0 {
            if !same_operator
                && let Err(reason) =
                    self.refresh_recycled_subspace(op, precond, &mut z, &mut w, exec, stack)?
            {
                return Ok(IterativeOutcome::NotConverged {
                    reason,
                    iterations: 0,
                    last_residual: init_res,
                });
            }

            if self.recycled_cols > 0 {
                if let Err(reason) = self.project_residual_onto_recycled(
                    precond,
                    &mut r,
                    x.reborrow(),
                    &mut dx_u,
                    &mut z,
                    &mut delta_c,
                    exec,
                    stack,
                )? {
                    return Ok(IterativeOutcome::NotConverged {
                        reason,
                        iterations: 0,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }

                let proj_res = stopping_norm(&r, self.options.norm);
                if !proj_res.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: 0,
                        last_residual: proj_res,
                    });
                }

                if proj_res <= tol {
                    compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                    let true_res = stopping_norm(&r, self.options.norm);

                    if !true_res.is_finite() {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: 0,
                            last_residual: true_res,
                        });
                    }

                    if true_res <= tol {
                        return Ok(IterativeOutcome::Converged {
                            iterations: 0,
                            residual: true_res,
                        });
                    }

                    // Re-orthogonalize against `C_k` after true residual refresh.
                    if let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
                        &mut delta_c,
                        exec,
                        stack,
                    )? {
                        return Ok(IterativeOutcome::NotConverged {
                            reason,
                            iterations: 0,
                            last_residual: T::Real::from_f64(f64::NAN),
                        });
                    }
                }
            }
        }

        let mut total_iters = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;
        let mut completed_cycles = 0usize;
        let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

        loop {
            exec.check_cancelled()?;

            let beta = norm2(&r);
            let cur_res = match self.options.norm {
                StoppingNorm::L2 => beta,
                StoppingNorm::LInf => norm_inf(&r),
            };

            if !beta.is_finite() || !cur_res.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: cur_res,
                });
            }

            if cur_res <= tol {
                compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                let true_res = stopping_norm(&r, self.options.norm);

                if !true_res.is_finite() || x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }

                if true_res <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: total_iters,
                        residual: true_res,
                    });
                }

                if self.recycled_cols > 0
                    && let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
                        &mut delta_c,
                        exec,
                        stack,
                    )?
                {
                    return Ok(IterativeOutcome::NotConverged {
                        reason,
                        iterations: total_iters,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }

                continue;
            }

            if total_iters >= self.options.max_iterations {
                compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                let true_res = stopping_norm(&r, self.options.norm);

                if true_res.is_finite() && true_res <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: total_iters,
                        residual: true_res,
                    });
                }

                return Ok(IterativeOutcome::NotConverged {
                    reason: if true_res.is_finite() {
                        TerminationReason::MaxIterations
                    } else {
                        TerminationReason::NonFinite
                    },
                    iterations: total_iters,
                    last_residual: true_res,
                });
            }

            if completed_cycles > 0
                && beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
            {
                stagnant_cycles += 1;

                if stagnant_cycles >= 3 {
                    compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                    let true_res = stopping_norm(&r, self.options.norm);

                    return Ok(IterativeOutcome::NotConverged {
                        reason: if true_res.is_finite() {
                            TerminationReason::Stagnated
                        } else {
                            TerminationReason::NonFinite
                        },
                        iterations: total_iters,
                        last_residual: true_res,
                    });
                }
            } else {
                stagnant_cycles = 0;
            }

            prev_cycle_beta = beta;
            let last_res = cur_res;

            let k = self.recycled_cols;
            let s_max = (m - k).min(self.options.max_iterations - total_iters);
            let h_stride = s_max + 1;

            // Initialize v_0 = r / ||r||_2 (maintaining strict orthogonality to C_k when k > 0).
            scale_div_slice(&r, beta, &mut v_basis[..n]);

            if k > 0 {
                let v0 = &mut v_basis[..n];

                basis_dot_conj_tiled(&self.c_data, n, k, v0, T::Real::ONE, &mut delta_c[..k])?;

                if delta_c[..k].iter().any(|val| !val.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                basis_axpy_sub_tiled(&self.c_data, n, k, &delta_c[..k], v0);

                let v0_norm = norm2(v0);
                if !v0_norm.is_finite() || v0_norm == T::Real::ZERO {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::Breakdown,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }
                scale_div_in_place(v0, v0_norm);
            }

            h_raw[..h_stride * s_max].fill(T::ZERO);
            h_rot[..h_stride * s_max].fill(T::ZERO);
            if k > 0 {
                b_mat[..k * s_max].fill(T::ZERO);
            }
            g_rhs[..=s_max].fill(T::ZERO);
            g_rhs[0] = T::from_real(beta);

            let mut steps = 0usize;
            let mut est_res = beta;
            let mut happy_breakdown = false;

            // Inner right-preconditioned Arnoldi cycle (standard when k == 0,
            // deflated against C_k when k > 0) with blocked 4-way BLAS-2 DGKS.
            for j in 0..s_max {
                exec.check_cancelled()?;
                total_iters += 1;

                let vj = &v_basis[j * n..(j + 1) * n];
                precond.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut z),
                    exec,
                    stack,
                )?;

                if z.iter().any(|val| !val.is_finite()) {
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

                let w_norm = norm2(&w);
                if !w_norm.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                // Blocked 4-way tiled DGKS (CGS2) orthogonalization against [C_k, V_{0..=j}].
                let mut cur_norm = w_norm;
                let mut h_next = T::Real::ZERO;

                for _pass in 0..3 {
                    if k > 0 {
                        basis_dot_conj_tiled(&self.c_data, n, k, &w, cur_norm, &mut delta_c[..k])?;

                        if delta_c[..k].iter().any(|val| !val.is_finite()) {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: total_iters,
                                last_residual: last_res,
                            });
                        }

                        for i in 0..k {
                            b_mat[j * k + i] += delta_c[i];
                        }
                    }

                    basis_dot_conj_tiled(&v_basis, n, j + 1, &w, cur_norm, &mut delta_v[..=j])?;

                    if delta_v[..=j].iter().any(|val| !val.is_finite()) {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    for i in 0..=j {
                        h_raw[j * h_stride + i] += delta_v[i];
                    }

                    if k > 0 {
                        basis_axpy_sub_tiled(&self.c_data, n, k, &delta_c[..k], &mut w);
                    }

                    basis_axpy_sub_tiled(&v_basis, n, j + 1, &delta_v[..=j], &mut w);

                    h_next = norm2(&w);
                    if !h_next.is_finite() {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    if h_next >= dgks_eta * cur_norm || h_next <= T::Real::EPSILON * w_norm {
                        break;
                    }

                    cur_norm = h_next;
                }

                let is_breakdown = h_next <= T::Real::EPSILON * w_norm;
                let next_dst = &mut v_basis[(j + 1) * n..(j + 2) * n];

                if is_breakdown {
                    h_raw[j * h_stride + (j + 1)] = T::ZERO;
                    next_dst.fill(T::ZERO);
                } else {
                    h_raw[j * h_stride + (j + 1)] = T::from_real(h_next);
                    scale_div_slice(&w, h_next, next_dst);
                }

                // Copy column j into `h_rot` and incrementally triangularize with Givens rotations.
                let col_start = j * h_stride;
                let rot_col = &mut h_rot[col_start..col_start + j + 2];
                rot_col.copy_from_slice(&h_raw[col_start..col_start + j + 2]);

                for (i, rot) in rotations.iter().copied().enumerate().take(j) {
                    let (a, b) = rot.apply_2(rot_col[i], rot_col[i + 1]);
                    rot_col[i] = a;
                    rot_col[i + 1] = b;
                }

                let (rot_j, r_jj) = Givens::lartg(rot_col[j], rot_col[j + 1]);
                if !r_jj.is_finite() || !rot_j.c.is_finite() || !rot_j.s.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                rotations[j] = rot_j;
                rot_col[j] = r_jj;
                rot_col[j + 1] = T::ZERO;

                let (g0, g1) = rot_j.apply_2(g_rhs[j], g_rhs[j + 1]);
                est_res = g1.abs();
                if !g0.is_finite() || !est_res.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }
                g_rhs[j] = g0;
                g_rhs[j + 1] = g1;

                steps = j + 1;
                happy_breakdown = is_breakdown;

                if est_res <= tol || happy_breakdown {
                    break;
                }
            }

            // Solve upper-triangular `R_steps * y_v = g_rhs[0..steps]`.
            if let Err(err) =
                solve_upper_triangular(&h_rot, h_stride, &g_rhs, steps, &mut y_v[..steps])
            {
                return Ok(IterativeOutcome::NotConverged {
                    reason: match err {
                        SolveError::Numeric(gemmstone_core::NumericError::NonFinite) => {
                            TerminationReason::NonFinite
                        }
                        _ => TerminationReason::Breakdown,
                    },
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            // Form preconditioned-space update `dx_u = V_steps y_v - U_k (B_steps y_v)`.
            dx_u.fill(T::ZERO);
            basis_axpy_add_tiled(&v_basis, n, steps, &y_v[..steps], &mut dx_u);

            if k > 0 {
                for (i, slot) in t_u.iter_mut().enumerate().take(k) {
                    let mut acc = T::ZERO;

                    for (j, &yj) in y_v.iter().enumerate().take(steps) {
                        acc = Arithmetic::mul_add(b_mat[j * k + i], yj, acc);
                    }

                    *slot = acc;
                }

                basis_axpy_sub_tiled(&self.u_data, n, k, &t_u[..k], &mut dx_u);
            }

            precond.apply(
                VectorView::from_slice(&dx_u),
                VectorViewMut::from_slice(&mut z),
                exec,
                stack,
            )?;

            if z.iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            for row in 0..n {
                x[row] += z[row];
            }

            if x.as_view().iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            // Update residual `r <- r - V_{steps+1} (H_raw_steps * y_v)`.
            hy[..=steps].fill(T::ZERO);

            for (j, &yj) in y_v.iter().enumerate().take(steps) {
                let col_start = j * h_stride;

                for (i, slot) in hy.iter_mut().enumerate().take(j + 2) {
                    *slot = Arithmetic::mul_add(h_raw[col_start + i], yj, *slot);
                }
            }

            basis_axpy_sub_tiled(&v_basis, n, steps + 1, &hy[..=steps], &mut r);

            // ALWAYS update the recycled harmonic Ritz subspace (both at restarts AND upon
            // convergence!) so subsequent linear systems receive the refined subspace.
            if k_target > 0 && steps > 0 {
                self.update_harmonic_ritz_subspace(
                    n,
                    m,
                    &v_basis[..(steps + 1) * n],
                    &b_mat[..k * steps],
                    &h_raw,
                    h_stride,
                    steps,
                    k_target,
                    k_max,
                    stack,
                )?;
            }

            let updated_res = stopping_norm(&r, self.options.norm);
            let should_verify = !updated_res.is_finite()
                || updated_res <= tol
                || est_res <= tol
                || happy_breakdown
                || total_iters >= self.options.max_iterations;

            if should_verify {
                compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                let true_res = stopping_norm(&r, self.options.norm);

                if !true_res.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: true_res,
                    });
                }

                if true_res <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: total_iters,
                        residual: true_res,
                    });
                }

                if total_iters >= self.options.max_iterations {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::MaxIterations,
                        iterations: total_iters,
                        last_residual: true_res,
                    });
                }

                // True residual drifted above tolerance: project against updated `C_k` before
                // continuing into the next cycle.
                if self.recycled_cols > 0
                    && let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
                        &mut delta_c,
                        exec,
                        stack,
                    )?
                {
                    return Ok(IterativeOutcome::NotConverged {
                        reason,
                        iterations: total_iters,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }
            }

            completed_cycles += 1;
        }
    }
}
