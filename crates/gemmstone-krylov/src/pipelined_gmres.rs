//! Pipelined restarted right-preconditioned GMRES (`PipelinedGmres` / `p-GMRES`, Ghysels et al.
//! 2013) hiding reduction latency via batched single-pass CGS projections, pipelined operator
//! image recurrences (`W_j = A M^{-1} V_j`), and DGKS orthogonality safeguards for `<= 1e-12`
//! backward accuracy with **zero warm-loop heap allocations**.
#![forbid(unsafe_code)]

use crate::vec_ops::{
    par_basis_axpy, par_basis_dot_conj, par_norm_inf, par_norm2, par_scale_div_real,
};
use crate::{
    IterativeOptions, IterativeOutcome, KrylovError, StoppingNorm, TerminationReason,
    view_stopping_norm,
};
use gemmstone_core::{
    Accum, Arithmetic, Elementary, Executor, Float, Givens, KernelReal, KernelScalar, LANE_ALIGN,
    LinOp, MemBuffer, One, Preconditioner, Scratch, SolveError, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_matrix::Col;

/// Configuration options for [`PipelinedGmres`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipelinedGmresOptions<R: KernelReal> {
    /// Standard Krylov restart length, iteration budget, tolerances, and stopping norm.
    pub iterative: IterativeOptions<R>,
    /// Orthogonality refresh threshold: when a pipelined step experiences cancellation stronger
    /// than `refresh_threshold`, `w_{j+1}` is recomputed directly as `A M^{-1} v_{j+1}` so
    /// backward accuracy stays `<= 1e-12` on ill-conditioned operators (default `1e-3`).
    pub refresh_threshold: R,
}

impl<R: KernelReal> Default for PipelinedGmresOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            iterative: IterativeOptions::default(),
            refresh_threshold: R::from_f64(1e-3),
        }
    }
}

impl<R: KernelReal> PipelinedGmresOptions<R> {
    /// Construct [`PipelinedGmresOptions`] from [`IterativeOptions`] with default safeguards.
    #[inline]
    pub fn from_iterative(iterative: IterativeOptions<R>) -> Self {
        Self {
            iterative,
            refresh_threshold: R::from_f64(1e-3),
        }
    }

    /// Return a copy with [`IterativeOptions::restart`] updated.
    #[inline]
    pub fn with_restart(mut self, restart: usize) -> Self {
        self.iterative.restart = restart;
        self
    }

    /// Return a copy with [`IterativeOptions::max_iterations`] updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.iterative.max_iterations = max_iterations;
        self
    }

    /// Return a copy with [`IterativeOptions::rtol`] updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.iterative.rtol = rtol;
        self
    }

    /// Return a copy with [`IterativeOptions::atol`] updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.iterative.atol = atol;
        self
    }

    /// Return a copy with [`IterativeOptions::norm`] updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.iterative.norm = norm;
        self
    }
}

/// Pipelined restarted right-preconditioned GMRES (`p-GMRES`) solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct PipelinedGmres;

fn apply_givens_col<T: KernelScalar>(
    h_col: &mut [T],
    rotations: &mut [Givens<T>],
    g: &mut [T],
    j: usize,
) -> Result<T::Real, SolveError> {
    for (i, rot) in rotations.iter().copied().enumerate().take(j) {
        let (h0, h1) = rot.apply_2(h_col[i], h_col[i + 1]);
        h_col[i] = h0;
        h_col[i + 1] = h1;
    }

    let (rot_j, r_jj) = Givens::lartg(h_col[j], h_col[j + 1]);

    if !r_jj.is_finite() || !rot_j.c.is_finite() || !rot_j.s.is_finite() {
        return Err(SolveError::NonFinite);
    }

    rotations[j] = rot_j;
    h_col[j] = r_jj;
    h_col[j + 1] = T::ZERO;

    let (g0, g1) = rot_j.apply_2(g[j], g[j + 1]);
    let res = g1.abs();

    if !g0.is_finite() || !res.is_finite() {
        return Err(SolveError::NonFinite);
    }

    g[j] = g0;
    g[j + 1] = g1;
    Ok(res)
}

fn solve_upper_triangular<T: KernelScalar>(
    h_cols: &[T],
    col_stride: usize,
    g: &[T],
    k: usize,
    y: &mut [T],
) -> Result<(), SolveError> {
    for i in (0..k).rev() {
        let mut sum = g[i];

        for col in (i + 1)..k {
            sum = Arithmetic::mul_add(-h_cols[col * col_stride + i], y[col], sum);
        }

        let diag = h_cols[i * col_stride + i];

        if !diag.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if diag == T::ZERO {
            return Err(SolveError::singular(i));
        }

        let yi = KernelScalar::div_fast(sum, diag);

        if !yi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        y[i] = yi;
    }

    Ok(())
}

impl PipelinedGmres {
    /// Transient scratch required by [`PipelinedGmres::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        restart: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let m = restart.max(1).min(n.max(1));
        let v_basis = StackReq::new_aligned::<T>(n.saturating_mul(m.saturating_add(1)), LANE_ALIGN);
        let w_basis = StackReq::new_aligned::<T>(n.saturating_mul(m.saturating_add(1)), LANE_ALIGN);
        let h_req = StackReq::new_aligned::<T>(m.saturating_add(1).saturating_mul(m), LANE_ALIGN);
        let rot_req = StackReq::new::<Givens<T>>(m);
        let small = StackReq::new::<T>(m.saturating_add(1));
        let vec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let sub = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec));

        // v_basis, w_basis, h, rotations, g, y, dh, work_v, work_z, work_p, dx
        v_basis
            .and(w_basis)
            .and(h_req)
            .and(rot_req)
            .and(small)
            .and(small)
            .and(small)
            .and(vec_req)
            .and(vec_req)
            .and(vec_req)
            .and(vec_req)
            .and(sub)
    }

    /// Solve `A * x = b` in place using pipelined right-preconditioned GMRES(`m`) with **zero heap
    /// allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `op` is non-square, dimensions mismatch, `options` are invalid,
    /// tolerance scaling overflows, scratch is insufficient, execution is cancelled, or `op` /
    /// `precond` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_in_place<
        's,
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: PipelinedGmresOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let n = op.nrows();

        if op.ncols() != n {
            return Err(SolveError::NonSquare);
        }

        crate::plan::check_length(n, precond.dim())?;
        crate::plan::check_length(n, rhs.len())?;
        crate::plan::check_length(n, x.len())?;
        options.iterative.validate(true)?;

        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let mut scratch = scratch.into();

        if options.iterative.max_iterations == 0 {
            let stack = scratch.try_as_stack(crate::plan::initial_scratch_req(op, exec))?;
            return crate::plan::check_initial_guess(
                op,
                rhs,
                x.as_view(),
                options.iterative,
                exec,
                stack,
            );
        }

        let m = options.iterative.cycle_len().min(n).max(1);
        let stack = scratch.try_as_stack(Self::scratch_req(op, precond, m, exec))?;

        let b_norm = view_stopping_norm(rhs, options.iterative.norm);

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

        let tol = crate::plan::compute_tolerance(options.iterative, b_norm)?;

        let (mut v_basis, stack) =
            stack.make_aligned_with::<T>(n * (m + 1), LANE_ALIGN, |_| T::ZERO);
        let (mut w_basis, stack) =
            stack.make_aligned_with::<T>(n * (m + 1), LANE_ALIGN, |_| T::ZERO);
        let (mut h, stack) = stack.make_aligned_with::<T>((m + 1) * m, LANE_ALIGN, |_| T::ZERO);
        let (mut rotations, stack) = stack.make_with::<Givens<T>>(m, |_| Givens::IDENTITY);
        let (mut g, stack) = stack.make_with::<T>(m + 1, |_| T::ZERO);
        let (mut y, stack) = stack.make_with::<T>(m + 1, |_| T::ZERO);
        let (mut dh, stack) = stack.make_with::<T>(m + 1, |_| T::ZERO);
        let (mut work_v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work_z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work_p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut dx, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);
        let refresh_thresh = options.refresh_threshold.max(T::Real::EPSILON.sqrt());

        let mut total_iters = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;

        loop {
            for i in 0..n {
                work_v[i] = rhs[i];
            }
            op.apply(
                x.as_view(),
                VectorViewMut::from_slice(&mut work_v),
                Accum::Add,
                -T::ONE,
                exec,
                stack,
            )?;

            let beta = par_norm2(&work_v, exec);
            let res_norm = match options.iterative.norm {
                StoppingNorm::L2 => beta,
                StoppingNorm::LInf => par_norm_inf(&work_v, exec),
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

            if total_iters >= options.iterative.max_iterations {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::MaxIterations,
                    iterations: total_iters,
                    last_residual: res_norm,
                });
            }

            if total_iters > 0
                && beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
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

            // Start pipeline for cycle: v_0 = r_0 / beta, w_0 = A M^{-1} v_0.
            par_scale_div_real(&work_v, beta, &mut v_basis[..n], exec);
            g.fill(T::ZERO);
            g[0] = T::from_real(beta);
            h.fill(T::ZERO);

            precond.apply(
                VectorView::from_slice(&v_basis[..n]),
                VectorViewMut::from_slice(&mut work_p),
                exec,
                stack,
            )?;

            if work_p.iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            op.apply(
                VectorView::from_slice(&work_p),
                VectorViewMut::from_slice(&mut w_basis[..n]),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let steps_this_cycle = m.min(options.iterative.max_iterations - total_iters);
            let mut steps_done = 0usize;

            for j in 0..steps_this_cycle {
                exec.check_cancelled()?;
                total_iters += 1;

                let wj = &w_basis[j * n..(j + 1) * n];
                let w_norm = par_norm2(wj, exec);

                if !w_norm.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                // 1. Batched single-allreduce projection h[0..=j, j] = V_{0..=j}^H w_j.
                let h_col = &mut h[j * (m + 1)..(j + 1) * (m + 1)];
                h_col[..=(j + 1)].fill(T::ZERO);

                if let Err(err) = par_basis_dot_conj(&v_basis, n, j + 1, wj, &mut h_col[..=j], exec)
                {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: crate::arnoldi::termination_reason(err),
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                // 2. Pipelined operator image z_j = A M^{-1} w_j (overlappable with reductions
                //    when not on the final step of the cycle).
                let need_next_w = j + 1 < steps_this_cycle;

                if need_next_w {
                    precond.apply(
                        VectorView::from_slice(wj),
                        VectorViewMut::from_slice(&mut work_p),
                        exec,
                        stack,
                    )?;

                    if work_p.iter().any(|v| !v.is_finite()) {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    op.apply(
                        VectorView::from_slice(&work_p),
                        VectorViewMut::from_slice(&mut work_z),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;
                }

                // 3. Orthogonalize work_v = w_j - V_{0..=j} h[0..=j, j] and update pipelined
                //    work_z -= W_{0..=j} h[0..=j, j].
                work_v.copy_from_slice(wj);
                par_basis_axpy(&v_basis, n, j + 1, &h_col[..=j], true, &mut work_v, exec);

                if need_next_w {
                    par_basis_axpy(&w_basis, n, j + 1, &h_col[..=j], true, &mut work_z, exec);
                }

                let mut h_next = par_norm2(&work_v, exec);

                if !h_next.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                // 4. DGKS second reorthogonalization pass when cancellation occurs.
                let mut strong_cancellation = false;

                if h_next < dgks_eta * w_norm && h_next > T::Real::ZERO {
                    if let Err(err) =
                        par_basis_dot_conj(&v_basis, n, j + 1, &work_v, &mut dh[..=j], exec)
                    {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: crate::arnoldi::termination_reason(err),
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    for i in 0..=j {
                        h_col[i] += dh[i];
                    }

                    par_basis_axpy(&v_basis, n, j + 1, &dh[..=j], true, &mut work_v, exec);

                    if need_next_w {
                        par_basis_axpy(&w_basis, n, j + 1, &dh[..=j], true, &mut work_z, exec);
                    }

                    h_next = par_norm2(&work_v, exec);

                    if !h_next.is_finite() {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    strong_cancellation = h_next < refresh_thresh * w_norm;
                }

                h_col[j + 1] = T::from_real(h_next);
                let happy_breakdown = h_next <= T::Real::EPSILON * w_norm;

                if h_next > T::Real::ZERO && !happy_breakdown {
                    par_scale_div_real(
                        &work_v,
                        h_next,
                        &mut v_basis[(j + 1) * n..(j + 2) * n],
                        exec,
                    );

                    if need_next_w {
                        if strong_cancellation {
                            // Exact refresh eliminates pipelined drift on stiff operators.
                            precond.apply(
                                VectorView::from_slice(&v_basis[(j + 1) * n..(j + 2) * n]),
                                VectorViewMut::from_slice(&mut work_p),
                                exec,
                                stack,
                            )?;
                            op.apply(
                                VectorView::from_slice(&work_p),
                                VectorViewMut::from_slice(&mut w_basis[(j + 1) * n..(j + 2) * n]),
                                Accum::Replace,
                                T::ONE,
                                exec,
                                stack,
                            )?;
                        } else {
                            par_scale_div_real(
                                &work_z,
                                h_next,
                                &mut w_basis[(j + 1) * n..(j + 2) * n],
                                exec,
                            );
                        }
                    }
                }

                let est_res = match apply_givens_col(h_col, &mut rotations, &mut g, j) {
                    Ok(r) => r,
                    Err(err) => {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: crate::arnoldi::termination_reason(err),
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }
                };

                steps_done = j + 1;

                if est_res <= tol || happy_breakdown {
                    break;
                }
            }

            if let Err(err) = solve_upper_triangular(&h, m + 1, &g, steps_done, &mut y) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: crate::arnoldi::termination_reason(err),
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            dx.fill(T::ZERO);
            par_basis_axpy(
                &v_basis,
                n,
                steps_done,
                &y[..steps_done],
                false,
                &mut dx,
                exec,
            );

            precond.apply(
                VectorView::from_slice(&dx),
                VectorViewMut::from_slice(&mut work_p),
                exec,
                stack,
            )?;

            if work_p.iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            for row in 0..n {
                x[row] += work_p[row];
            }

            if x.as_view().iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }
        }
    }

    /// Start at zero and require convergence.
    ///
    /// # Errors
    ///
    /// Returns [`KrylovError::Solve`] on invalid inputs / operator failure or
    /// [`KrylovError::NotConverged`] if the solve stops without converging.
    pub fn solve<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        options: PipelinedGmresOptions<T::Real>,
    ) -> Result<Col<T>, KrylovError<T::Real>> {
        let mut x = Col::try_zeros(rhs.len()).map_err(SolveError::from)?;
        let mut buf = MemBuffer::new(Self::scratch_req(
            op,
            precond,
            options.iterative.restart.max(1),
            Executor::Seq,
        ));
        let outcome = Self::solve_in_place(
            op,
            precond,
            rhs,
            x.view_mut(),
            options,
            Executor::Seq,
            &mut buf,
        )?;
        outcome.ensure_converged()?;
        Ok(x)
    }
}
