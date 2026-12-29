//! Core multi-RHS block Arnoldi and restart cycle solver for [`BlockGcroDr`].
#![forbid(unsafe_code)]

use super::recycle::initial_block_qr_orth_c;
use super::{BlockGcroDr, BlockGcroDrOutcome, BlockGcroDrWorkspace, block_basis_dims};
use crate::gcrodr::kernels::{
    basis_axpy_add_tiled, basis_axpy_sub_tiled, basis_dot_conj_tiled, scale_div_slice,
    solve_upper_triangular,
};
use crate::{StoppingNorm, TerminationReason, inner_product as dot_conj, norm_inf, norm2};
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, LinOp,
    MatrixView, MatrixViewMut, MemBuffer, MemStack, One, Preconditioner, SolveError, Zero,
};

impl<T: KernelScalar> BlockGcroDr<T> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_impl<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: MatrixView<'_, T>,
        mut x: MatrixViewMut<'_, T>,
        same_operator: bool,
        work: &mut BlockGcroDrWorkspace<T>,
        exec: Executor<'_>,
    ) -> Result<BlockGcroDrOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        self.options.validate()?;

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = op.nrows();
        let nrhs = rhs.ncols();

        if precond.dim() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (precond.dim(), 1),
            });
        }

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        if x.shape() != (n, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: x.shape(),
            });
        }

        work.column_residuals.clear();
        work.column_residuals.resize(nrhs, T::Real::ZERO);

        if n == 0 || nrhs == 0 {
            if n == 0 {
                self.clear_subspace();
            }

            return Ok(BlockGcroDrOutcome {
                converged: true,
                reason: None,
                iterations: 0,
                max_residual: T::Real::ZERO,
                deflated_columns: 0,
                recycled_dim: self.recycled_cols,
            });
        }

        let req = Self::scratch_req(op, precond, nrhs, self.options, exec);
        if !MemStack::new(&mut work.scratch).can_hold(req) {
            work.scratch = MemBuffer::new(req);
        }

        let stack = MemStack::new(&mut work.scratch);
        let (max_h, max_v, k_target, k_max) = block_basis_dims::<T>(n, nrhs, self.options);
        let k_slot = k_max.max(1);
        let refl_stride = nrhs + 1;
        let max_blk_cols = nrhs.max(k_slot);

        let (mut v_basis, stack) = stack.make_aligned_with::<T>(n * max_v, LANE_ALIGN, |_| T::ZERO);
        let (mut r_all, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut w_blk, stack) =
            stack.make_aligned_with::<T>(n * max_blk_cols, LANE_ALIGN, |_| T::ZERO);
        let (mut z_blk, stack) =
            stack.make_aligned_with::<T>(n * max_blk_cols, LANE_ALIGN, |_| T::ZERO);
        let (mut h_raw, stack) =
            stack.make_aligned_with::<T>(max_v * max_h, LANE_ALIGN, |_| T::ZERO);
        let (mut r_qr, stack) =
            stack.make_aligned_with::<T>(max_h * max_h, LANE_ALIGN, |_| T::ZERO);
        let (mut b_mat, stack) =
            stack.make_aligned_with::<T>(k_slot * max_h, LANE_ALIGN, |_| T::ZERO);
        let (mut g_qr, stack) = stack.make_aligned_with::<T>(max_v * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut y_ls, stack) = stack.make_aligned_with::<T>(max_h * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut r_col, stack) = stack.make_aligned_with::<T>(max_v, LANE_ALIGN, |_| T::ZERO);
        let (mut refl_vecs, stack) =
            stack.make_aligned_with::<T>(max_h * refl_stride, LANE_ALIGN, |_| T::ZERO);
        let (mut refl_tau, stack) = stack.make_with::<T::Real>(max_h, |_| T::Real::ZERO);
        let (mut refl_end, stack) = stack.make_with::<usize>(max_h, |_| 0usize);
        let (mut tols, stack) = stack.make_with::<T::Real>(nrhs, |_| T::Real::ZERO);
        let (mut col_norms, stack) = stack.make_with::<T::Real>(nrhs, |_| T::Real::ZERO);
        let (mut active_idx, stack) = stack.make_with::<usize>(nrhs, |_| 0usize);
        let (mut piv_used, stack) = stack.make_with::<bool>(nrhs, |_| false);
        let (mut delta_c, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);
        let (mut delta_v, stack) = stack.make_aligned_with::<T>(max_v, LANE_ALIGN, |_| T::ZERO);

        // Validate finiteness and compute per-column stopping tolerances.
        let mut nonfinite = false;
        for c in 0..nrhs {
            for r in 0..n {
                let bv = rhs[(r, c)];
                let xv = x[(r, c)];
                r_all[c * n + r] = bv;
                nonfinite |= !bv.is_finite() || !xv.is_finite();
            }
        }

        if nonfinite {
            work.column_residuals.fill(T::Real::from_f64(f64::NAN));
            return Ok(BlockGcroDrOutcome {
                converged: false,
                reason: Some(TerminationReason::NonFinite),
                iterations: 0,
                max_residual: T::Real::from_f64(f64::NAN),
                deflated_columns: 0,
                recycled_dim: self.recycled_cols,
            });
        }

        for c in 0..nrhs {
            let b_slice = &r_all[c * n..(c + 1) * n];
            let b_norm = match self.options.norm {
                StoppingNorm::L2 => norm2(b_slice),
                StoppingNorm::LInf => norm_inf(b_slice),
            };

            if !b_norm.is_finite() {
                work.column_residuals.fill(T::Real::from_f64(f64::NAN));
                return Ok(BlockGcroDrOutcome {
                    converged: false,
                    reason: Some(TerminationReason::NonFinite),
                    iterations: 0,
                    max_residual: T::Real::from_f64(f64::NAN),
                    deflated_columns: 0,
                    recycled_dim: self.recycled_cols,
                });
            }

            let rel = self.options.rtol * b_norm;
            if !rel.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            tols[c] = self.options.atol.max(rel);
        }

        if self.dim != n || k_target == 0 {
            self.clear_subspace();
        } else if self.recycled_cols > k_max {
            self.recycled_cols = k_max;
            self.u_data.truncate(k_max * n);
            self.c_data.truncate(k_max * n);
        }

        // Refresh recycled subspace when operator/preconditioner may have changed.
        if self.recycled_cols > 0 && !same_operator {
            self.refresh_recycled_block(op, precond, &mut z_blk, &mut w_blk, exec, stack)?;
        }

        let defl_tol = (T::Real::EPSILON * T::Real::from_f64(16.0))
            .max(self.options.rtol * T::Real::from_f64(1e-2))
            .min(T::Real::EPSILON.sqrt());
        let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

        let mut total_iters = 0usize;
        let mut deflated_columns = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;
        let mut did_initial_proj = false;

        loop {
            exec.check_cancelled()?;

            // True residual: R = B - A * X via batched SpMM.
            for c in 0..nrhs {
                for r in 0..n {
                    r_all[c * n + r] = rhs[(r, c)];
                }
            }

            op.apply_block(
                ConjTrans::NoTrans,
                x.as_view(),
                MatrixViewMut::from_col_major(&mut r_all, n, nrhs)?,
                Accum::Add,
                -T::ONE,
                exec,
                stack,
            )?;

            // Project initial residual block onto recycled subspace `C_k` once before first cycle.
            if !did_initial_proj && self.recycled_cols > 0 {
                did_initial_proj = true;
                self.project_block_onto_recycled(
                    precond,
                    nrhs,
                    &mut r_all,
                    x.reborrow(),
                    &mut w_blk[..nrhs * n],
                    &mut z_blk[..nrhs * n],
                    &mut delta_c,
                    exec,
                    stack,
                )?;
            }

            let mut cycle_beta = T::Real::ZERO;
            let mut max_res = T::Real::ZERO;
            let mut s_act = 0usize;

            for c in 0..nrhs {
                let r_slice = &r_all[c * n..(c + 1) * n];
                let beta_c = norm2(r_slice);
                let res_c = match self.options.norm {
                    StoppingNorm::L2 => beta_c,
                    StoppingNorm::LInf => norm_inf(r_slice),
                };
                work.column_residuals[c] = res_c;

                if !beta_c.is_finite() || !res_c.is_finite() {
                    return Ok(BlockGcroDrOutcome {
                        converged: false,
                        reason: Some(TerminationReason::NonFinite),
                        iterations: total_iters,
                        max_residual: T::Real::from_f64(f64::NAN),
                        deflated_columns,
                        recycled_dim: self.recycled_cols,
                    });
                }

                if res_c > max_res {
                    max_res = res_c;
                }

                cycle_beta = cycle_beta.hypot(beta_c);

                if res_c > tols[c] {
                    active_idx[s_act] = c;
                    s_act += 1;
                }
            }

            if s_act == 0 {
                return Ok(BlockGcroDrOutcome {
                    converged: true,
                    reason: None,
                    iterations: total_iters,
                    max_residual: max_res,
                    deflated_columns,
                    recycled_dim: self.recycled_cols,
                });
            }

            if total_iters >= self.options.max_iterations {
                return Ok(BlockGcroDrOutcome {
                    converged: false,
                    reason: Some(TerminationReason::MaxIterations),
                    iterations: total_iters,
                    max_residual: max_res,
                    deflated_columns,
                    recycled_dim: self.recycled_cols,
                });
            }

            if total_iters > 0
                && cycle_beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
            {
                stagnant_cycles += 1;

                if stagnant_cycles >= 3 {
                    return Ok(BlockGcroDrOutcome {
                        converged: false,
                        reason: Some(TerminationReason::Stagnated),
                        iterations: total_iters,
                        max_residual: max_res,
                        deflated_columns,
                        recycled_dim: self.recycled_cols,
                    });
                }
            } else {
                stagnant_cycles = 0;
            }
            prev_cycle_beta = cycle_beta;

            let k = self.recycled_cols;

            // Gather active residuals into `w_blk` and ensure strict orthogonality to `C_k`.
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                let dst = &mut w_blk[slot * n..(slot + 1) * n];
                dst.copy_from_slice(&r_all[orig_c * n..(orig_c + 1) * n]);

                if k > 0 {
                    let rn = norm2(dst);
                    if rn > T::Real::ZERO {
                        basis_dot_conj_tiled(&self.c_data, n, k, dst, rn, &mut delta_c[..k])?;
                        basis_axpy_sub_tiled(&self.c_data, n, k, &delta_c[..k], dst);
                    }
                }
            }

            let (p0, init_defl) = initial_block_qr_orth_c(
                &mut w_blk[..s_act * n],
                &self.c_data,
                k,
                &mut v_basis,
                n,
                s_act,
                max_v,
                &mut col_norms[..s_act],
                &mut piv_used[..s_act],
                &mut delta_c[..k_slot],
                defl_tol,
            )?;
            deflated_columns += init_defl;

            if p0 == 0 {
                return Ok(BlockGcroDrOutcome {
                    converged: false,
                    reason: Some(TerminationReason::Breakdown),
                    iterations: total_iters,
                    max_residual: max_res,
                    deflated_columns,
                    recycled_dim: self.recycled_cols,
                });
            }

            // Initialize rotated RHS `g_qr = [V_0ᴴ R_act; 0]`.
            g_qr[..max_v * s_act].fill(T::ZERO);
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                let r_orig = &r_all[orig_c * n..(orig_c + 1) * n];
                let g_col = &mut g_qr[slot * max_v..(slot + 1) * max_v];

                for i in 0..p0 {
                    let vi = &v_basis[i * n..(i + 1) * n];
                    g_col[i] = dot_conj(vi, r_orig)?;
                }
            }

            h_raw[..max_v * max_h].fill(T::ZERO);
            if k > 0 {
                b_mat[..k * max_h].fill(T::ZERO);
            }

            let mut v_cols = p0;
            let mut h_cols = 0usize;
            let steps_this_cycle = self
                .options
                .block_restart
                .min(self.options.max_iterations - total_iters);

            for _step in 0..steps_this_cycle {
                exec.check_cancelled()?;

                let blk_start = h_cols;
                let avail = v_cols.saturating_sub(h_cols);
                let blk_width = avail.min(max_h.saturating_sub(h_cols));

                if blk_width == 0 {
                    break;
                }

                total_iters += 1;

                // Batched right preconditioning `Z_cur = M⁻¹ V_cur`.
                precond.apply_block(
                    ConjTrans::NoTrans,
                    MatrixView::from_col_major(
                        &v_basis[blk_start * n..(blk_start + blk_width) * n],
                        n,
                        blk_width,
                    )?,
                    MatrixViewMut::from_col_major(&mut z_blk[..blk_width * n], n, blk_width)?,
                    exec,
                    stack,
                )?;

                // Batched SpMM operator application `W_cur = A Z_cur`.
                op.apply_block(
                    ConjTrans::NoTrans,
                    MatrixView::from_col_major(&z_blk[..blk_width * n], n, blk_width)?,
                    MatrixViewMut::from_col_major(&mut w_blk[..blk_width * n], n, blk_width)?,
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                // Two-pass blocked DGKS against `[C_k, V[:, 0..v_cols]]` + incremental Householder QR.
                for c in 0..blk_width {
                    let j = h_cols;
                    let w_col = &mut w_blk[c * n..(c + 1) * n];
                    let w_norm = norm2(w_col);

                    if !w_norm.is_finite() {
                        return Ok(BlockGcroDrOutcome {
                            converged: false,
                            reason: Some(TerminationReason::NonFinite),
                            iterations: total_iters,
                            max_residual: T::Real::from_f64(f64::NAN),
                            deflated_columns,
                            recycled_dim: self.recycled_cols,
                        });
                    }

                    r_col[..max_v].fill(T::ZERO);
                    let mut cur_norm = w_norm;
                    let mut h_next = T::Real::ZERO;

                    for _pass in 0..3 {
                        if k > 0 {
                            basis_dot_conj_tiled(
                                &self.c_data,
                                n,
                                k,
                                w_col,
                                cur_norm,
                                &mut delta_c[..k],
                            )?;

                            for i in 0..k {
                                b_mat[j * k + i] += delta_c[i];
                            }
                        }

                        basis_dot_conj_tiled(
                            &v_basis,
                            n,
                            v_cols,
                            w_col,
                            cur_norm,
                            &mut delta_v[..v_cols],
                        )?;

                        for i in 0..v_cols {
                            r_col[i] += delta_v[i];
                        }

                        if k > 0 {
                            basis_axpy_sub_tiled(&self.c_data, n, k, &delta_c[..k], w_col);
                        }

                        basis_axpy_sub_tiled(&v_basis, n, v_cols, &delta_v[..v_cols], w_col);

                        h_next = norm2(w_col);
                        if !h_next.is_finite() {
                            return Ok(BlockGcroDrOutcome {
                                converged: false,
                                reason: Some(TerminationReason::NonFinite),
                                iterations: total_iters,
                                max_residual: T::Real::from_f64(f64::NAN),
                                deflated_columns,
                                recycled_dim: self.recycled_cols,
                            });
                        }

                        if h_next >= dgks_eta * cur_norm || h_next <= T::Real::EPSILON * w_norm {
                            break;
                        }

                        cur_norm = h_next;
                    }

                    if h_next > defl_tol * w_norm && v_cols < max_v {
                        scale_div_slice(w_col, h_next, &mut v_basis[v_cols * n..(v_cols + 1) * n]);
                        r_col[v_cols] = T::from_real(h_next);
                        v_cols += 1;
                    } else if v_cols < n && h_next <= defl_tol * w_norm {
                        deflated_columns += 1;
                    }

                    // Store unrotated Hessenberg column `j` into `h_raw` for harmonic Ritz recycling.
                    for i in 0..v_cols {
                        h_raw[j * max_v + i] = r_col[i];
                    }

                    // Apply previous Householder reflectors `0..j` to `r_col[0..v_cols]`.
                    for q in 0..j {
                        let tau_q = refl_tau[q];
                        if tau_q == T::Real::ZERO {
                            continue;
                        }

                        let end_q = refl_end[q];
                        let u_q = &refl_vecs[q * refl_stride..q * refl_stride + (end_q - q)];
                        let mut dot = T::ZERO;

                        for (off, &uq) in u_q.iter().enumerate() {
                            dot = Arithmetic::mul_add(uq.conj(), r_col[q + off], dot);
                        }

                        let scaled = dot.scale(tau_q);
                        for (off, &uq) in u_q.iter().enumerate() {
                            r_col[q + off] = Arithmetic::mul_add(-uq, scaled, r_col[q + off]);
                        }
                    }

                    // Compute Householder reflector `j` eliminating `r_col[j+1..v_cols]`.
                    let len = v_cols - j;
                    refl_end[j] = v_cols;

                    if len <= 1 {
                        refl_tau[j] = T::Real::ZERO;
                    } else {
                        let tail_norm = norm2(&r_col[j + 1..v_cols]);

                        if tail_norm == T::Real::ZERO {
                            refl_tau[j] = T::Real::ZERO;
                        } else {
                            let x0 = r_col[j];
                            let x0_abs = x0.abs();
                            let x_norm = x0_abs.hypot(tail_norm);
                            let phase = if x0_abs == T::Real::ZERO {
                                T::ONE
                            } else {
                                x0.scale(KernelScalar::div_fast(T::Real::ONE, x0_abs))
                            };
                            let beta = -phase.scale(x_norm);
                            let v0 = x0 - beta;

                            let u_j = &mut refl_vecs[j * refl_stride..j * refl_stride + len];
                            u_j[0] = T::ONE;
                            let mut u_sq = T::Real::ONE;

                            for idx_k in 1..len {
                                let uk = KernelScalar::div_fast(r_col[j + idx_k], v0);
                                u_j[idx_k] = uk;
                                u_sq += uk.abs_sq();
                            }

                            let tau_j = KernelScalar::div_fast(T::Real::from_f64(2.0), u_sq);
                            refl_tau[j] = tau_j;
                            r_col[j] = beta;
                            for slot in &mut r_col[j + 1..v_cols] {
                                *slot = T::ZERO;
                            }

                            for slot in 0..s_act {
                                let g_col = &mut g_qr[slot * max_v..(slot + 1) * max_v];
                                let mut dot = T::ZERO;

                                for (off, &uj) in u_j.iter().enumerate() {
                                    dot = Arithmetic::mul_add(uj.conj(), g_col[j + off], dot);
                                }

                                let scaled = dot.scale(tau_j);
                                for (off, &uj) in u_j.iter().enumerate() {
                                    g_col[j + off] =
                                        Arithmetic::mul_add(-uj, scaled, g_col[j + off]);
                                }
                            }
                        }
                    }

                    for i in 0..=j {
                        r_qr[j * max_h + i] = r_col[i];
                    }

                    h_cols += 1;
                }

                // Check unitary least-squares residual estimates across all active columns.
                let mut all_est_ok = true;
                for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                    let est = if h_cols < v_cols {
                        norm2(&g_qr[slot * max_v + h_cols..slot * max_v + v_cols])
                    } else {
                        T::Real::ZERO
                    };

                    if est > tols[orig_c] {
                        all_est_ok = false;
                        break;
                    }
                }

                if all_est_ok || h_cols >= max_h {
                    break;
                }
            }

            // Solve upper-triangular `R_qr * Y_ls = G_qr[0..h_cols, 0..s_act]`.
            if h_cols > 0 {
                for slot in 0..s_act {
                    let g_col = &g_qr[slot * max_v..slot * max_v + h_cols];
                    let y_col = &mut y_ls[slot * max_h..slot * max_h + h_cols];

                    if solve_upper_triangular(&r_qr, max_h, g_col, h_cols, y_col).is_err() {
                        return Ok(BlockGcroDrOutcome {
                            converged: false,
                            reason: Some(TerminationReason::Breakdown),
                            iterations: total_iters,
                            max_residual: max_res,
                            deflated_columns,
                            recycled_dim: self.recycled_cols,
                        });
                    }
                }

                // Form preconditioned-space update `W_blk[:, 0..s_act] = V_{0..h_cols} Y_ls - U_k (B_mat Y_ls)`.
                for slot in 0..s_act {
                    let y_col = &y_ls[slot * max_h..slot * max_h + h_cols];
                    let dx_u = &mut w_blk[slot * n..(slot + 1) * n];
                    dx_u.fill(T::ZERO);
                    basis_axpy_add_tiled(&v_basis, n, h_cols, y_col, dx_u);

                    if k > 0 {
                        for (i, dc_slot) in delta_c.iter_mut().enumerate().take(k) {
                            let mut acc = T::ZERO;

                            for (j, &yj) in y_col.iter().enumerate() {
                                acc = Arithmetic::mul_add(b_mat[j * k + i], yj, acc);
                            }

                            *dc_slot = acc;
                        }

                        basis_axpy_sub_tiled(&self.u_data, n, k, &delta_c[..k], dx_u);
                    }
                }

                // One batched `precond.apply_block` for all `s_act` updates.
                precond.apply_block(
                    ConjTrans::NoTrans,
                    MatrixView::from_col_major(&w_blk[..s_act * n], n, s_act)?,
                    MatrixViewMut::from_col_major(&mut z_blk[..s_act * n], n, s_act)?,
                    exec,
                    stack,
                )?;

                for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                    let z_col = &z_blk[slot * n..(slot + 1) * n];

                    for (r, &zr) in z_col.iter().enumerate() {
                        x[(r, orig_c)] += zr;
                    }
                }

                // Update shared harmonic Ritz recycled subspace `(U_k, C_k)` using zero-alloc scratch.
                if k_target > 0 {
                    self.update_harmonic_ritz_block(
                        n, &v_basis, &b_mat, &h_raw, max_v, h_cols, v_cols, k_target, k_max, stack,
                    )?;
                }
            }
        }
    }
}
