//! Restarted right-preconditioned Deflated Block GMRES(`m`) (`BlockGmres`) with two-pass DGKS
//! block Arnoldi orthogonalization, numerical column deflation, and incremental unitary
//! Householder QR least-squares updates for general real and complex multi-RHS systems `A * X = B`.

use crate::{
    BlockIterativeOutcome, IterativeOptions, KrylovError, StoppingNorm, TerminationReason,
    inner_product as dot_conj, norm_inf, norm2,
};
use alloc::vec;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Elementary, ExecContext, Executor, Float, KernelScalar,
    LANE_ALIGN, LinOp, MatrixView, MatrixViewMut, MemBuffer, One, Preconditioner, Scratch,
    SolveError, StackReq, Zero,
};
use gemmstone_matrix::Mat;

#[inline]
fn fast_dot_conj<T: KernelScalar>(a: &[T], b: &[T]) -> Result<T, SolveError> {
    let mut s0 = T::ZERO;
    let mut s1 = T::ZERO;
    let mut s2 = T::ZERO;
    let mut s3 = T::ZERO;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();

    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 = Arithmetic::mul_add(ac[0].conj(), bc[0], s0);
        s1 = Arithmetic::mul_add(ac[1].conj(), bc[1], s1);
        s2 = Arithmetic::mul_add(ac[2].conj(), bc[2], s2);
        s3 = Arithmetic::mul_add(ac[3].conj(), bc[3], s3);
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    for (&ai, &bi) in a_rem.iter().zip(b_rem.iter()) {
        sum = Arithmetic::mul_add(ai.conj(), bi, sum);
    }

    if sum.is_finite() {
        Ok(sum)
    } else {
        Ok(dot_conj(a, b)?)
    }
}

/// Restarted right-preconditioned Deflated Block GMRES(`m`) solver for general real and complex
/// multi-RHS linear systems `A * X = B` via [`LinOp::apply_block`] and
/// [`Preconditioner::apply_block`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockGmres;

#[inline]
fn scale_div_slice<T: KernelScalar>(src: &[T], denom: T::Real, dst: &mut [T]) {
    let inv = KernelScalar::div_fast(T::Real::ONE, denom);

    if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = val.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = KernelScalar::div_fast(val, denom_t);
        }
    }
}

#[inline]
fn scale_div_in_place<T: KernelScalar>(v: &mut [T], denom: T::Real) {
    let inv = KernelScalar::div_fast(T::Real::ONE, denom);

    if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
        for slot in v.iter_mut() {
            *slot = slot.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for slot in v.iter_mut() {
            *slot = KernelScalar::div_fast(*slot, denom_t);
        }
    }
}

/// Column-normalized pivoted two-pass DGKS thin QR of `work` (`n × k` col-major) into
/// `v_basis[0..rank * n]` (`rank <= min(k, max_v)`). Returns `(rank, deflated_count)`.
#[allow(clippy::too_many_arguments)]
fn initial_block_qr<T: KernelScalar>(
    work: &mut [T],
    v_basis: &mut [T],
    n: usize,
    k: usize,
    max_v: usize,
    col_norms: &mut [T::Real],
    piv_used: &mut [bool],
    defl_tol: T::Real,
) -> Result<(usize, usize), SolveError> {
    for c in 0..k {
        let col = &mut work[c * n..(c + 1) * n];
        let cn = norm2(col);
        if !cn.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if cn == T::Real::ZERO {
            piv_used[c] = true;
            col_norms[c] = T::Real::ZERO;
        } else {
            scale_div_in_place(col, cn);
            piv_used[c] = false;
            col_norms[c] = T::Real::ONE;
        }
    }

    let max_rank = k.min(max_v);
    let mut rank = 0usize;

    while rank < max_rank {
        let mut best_col = None;
        let mut best_norm = T::Real::ZERO;

        for c in 0..k {
            if !piv_used[c] && col_norms[c] > best_norm {
                best_norm = col_norms[c];
                best_col = Some(c);
            }
        }

        let Some(piv) = best_col else {
            break;
        };

        if !best_norm.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if best_norm <= defl_tol {
            break;
        }

        piv_used[piv] = true;

        let (prev, rest) = v_basis.split_at_mut(rank * n);
        let cur = &mut rest[..n];
        cur.copy_from_slice(&work[piv * n..(piv + 1) * n]);

        for _pass in 0..2 {
            for i in 0..rank {
                let qi = &prev[i * n..(i + 1) * n];
                let proj = dot_conj(qi, cur)?;
                if !proj.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let neg_p = -proj;
                for r in 0..n {
                    cur[r] = Arithmetic::mul_add(neg_p, qi[r], cur[r]);
                }
            }
        }

        let rem = norm2(cur);
        if !rem.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if rem <= defl_tol {
            continue;
        }

        scale_div_in_place(cur, rem);

        let q_new = &v_basis[rank * n..(rank + 1) * n];
        rank += 1;

        for c in 0..k {
            if piv_used[c] {
                continue;
            }

            let wc = &mut work[c * n..(c + 1) * n];
            let proj = dot_conj(q_new, wc)?;
            if !proj.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let neg_p = -proj;
            for r in 0..n {
                wc[r] = Arithmetic::mul_add(neg_p, q_new[r], wc[r]);
            }

            let rem_c = norm2(wc);
            if !rem_c.is_finite() {
                return Err(SolveError::NonFinite);
            }
            col_norms[c] = rem_c;
        }
    }

    Ok((rank, k - rank))
}

fn validate_block_system<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
    op: &A,
    precond: &P,
    rhs_shape: (usize, usize),
    x_shape: (usize, usize),
) -> Result<(usize, usize), SolveError> {
    if op.ncols() != op.nrows() {
        return Err(SolveError::NonSquare);
    }

    let n = op.nrows();
    if precond.dim() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (precond.dim(), 1),
        });
    }

    let nrhs = rhs_shape.1;
    if rhs_shape.0 != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nrhs),
            actual: rhs_shape,
        });
    }

    if x_shape != (n, nrhs) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nrhs),
            actual: x_shape,
        });
    }

    Ok((n, nrhs))
}

#[inline]
fn basis_dims(n: usize, nrhs: usize, restart: usize) -> (usize, usize) {
    let m_steps = restart.max(1);
    let max_h = m_steps.saturating_mul(nrhs).min(n);
    let max_v = max_h.saturating_add(nrhs).min(n);
    (max_h, max_v)
}

impl BlockGmres {
    /// Transient scratch required by [`BlockGmres::solve_in_place`] for `nrhs` right-hand sides
    /// and block restart length `restart`.
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        nrhs: usize,
        restart: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();
        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let (max_h, max_v) = basis_dims(n, nrhs, restart);
        let refl_stride = nrhs.saturating_add(1);

        let v_req = StackReq::new_aligned::<T>(n.saturating_mul(max_v), LANE_ALIGN);
        let blk = StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN);
        let r_qr_req = StackReq::new_aligned::<T>(max_h.saturating_mul(max_h), LANE_ALIGN);
        let g_qr_req = StackReq::new_aligned::<T>(max_v.saturating_mul(nrhs), LANE_ALIGN);
        let y_ls_req = StackReq::new_aligned::<T>(max_h.saturating_mul(nrhs), LANE_ALIGN);
        let r_col_req = StackReq::new_aligned::<T>(max_v, LANE_ALIGN);
        let refl_req = StackReq::new_aligned::<T>(max_h.saturating_mul(refl_stride), LANE_ALIGN);
        let tau_req = StackReq::new::<T::Real>(max_h);
        let end_req = StackReq::new::<usize>(max_h);
        let reals_nrhs = StackReq::new::<T::Real>(nrhs);
        let idx_nrhs = StackReq::new::<usize>(nrhs);
        let flags_nrhs = StackReq::new::<bool>(nrhs);
        let sub = op
            .apply_block_scratch_req(ConjTrans::NoTrans, nrhs, exec)
            .or(op.apply_scratch_req(exec))
            .or(precond.apply_block_scratch_req(ConjTrans::NoTrans, nrhs, exec))
            .or(precond.apply_scratch_req(exec));

        // v_basis, r_all, w_blk, z_blk, r_qr, g_qr, y_ls, r_col, refl_vecs
        v_req
            .and(blk)
            .and(blk)
            .and(blk)
            .and(r_qr_req)
            .and(g_qr_req)
            .and(y_ls_req)
            .and(r_col_req)
            .and(refl_req)
            // refl_tau, refl_end
            .and(tau_req)
            .and(end_req)
            // tols, col_norms
            .and(reals_nrhs)
            .and(reals_nrhs)
            // active_idx, piv_used, zero_rhs
            .and(idx_nrhs)
            .and(flags_nrhs)
            .and(flags_nrhs)
            .and(sub)
    }

    /// Solve `A * X = B` in place starting from the initial guess in `x` with checked fixed or
    /// growable scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond`, `rhs`, or `x` has mismatched
    /// dimensions, `options` are invalid (including `restart == 0`), tolerance scaling overflows,
    /// scratch is insufficient, execution is cancelled, or an operator / preconditioner
    /// application fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_in_place<
        's,
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &A,
        precond: &P,
        rhs: MatrixView<'_, T>,
        mut x: MatrixViewMut<'_, T>,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<BlockIterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let (n, nrhs) = validate_block_system(op, precond, rhs.shape(), x.shape())?;
        options.validate(true)?;

        if n == 0 || nrhs == 0 {
            return Ok(BlockIterativeOutcome::Converged {
                iterations: 0,
                column_residuals: vec![T::Real::ZERO; nrhs],
                deflated_columns: 0,
            });
        }

        let cycle_restart = options.cycle_len().max(1);
        let (max_h, max_v) = basis_dims(n, nrhs, cycle_restart);
        let refl_stride = nrhs + 1;

        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Self::scratch_req(op, precond, nrhs, cycle_restart, exec))?;

        let (mut v_basis, stack) = stack.make_aligned_with::<T>(n * max_v, LANE_ALIGN, |_| T::ZERO);
        let (mut r_all, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut w_blk, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut z_blk, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut r_qr, stack) =
            stack.make_aligned_with::<T>(max_h * max_h, LANE_ALIGN, |_| T::ZERO);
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
        let (mut zero_rhs, stack) = stack.make_with::<bool>(nrhs, |_| false);

        // Validate finiteness of `rhs` and `x` and compute per-column stopping tolerances.
        let mut nonfinite_input = false;
        for c in 0..nrhs {
            for r in 0..n {
                let bv = rhs[(r, c)];
                let xv = x[(r, c)];
                r_all[c * n + r] = bv;
                nonfinite_input |= !bv.is_finite() || !xv.is_finite();
            }
        }

        if nonfinite_input {
            return Ok(BlockIterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                column_residuals: vec![T::Real::from_f64(f64::NAN); nrhs],
                deflated_columns: 0,
            });
        }

        for c in 0..nrhs {
            let b_slice = &r_all[c * n..(c + 1) * n];
            let b_norm = match options.norm {
                StoppingNorm::L2 => norm2(b_slice),
                StoppingNorm::LInf => norm_inf(b_slice),
            };
            if !b_norm.is_finite() {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    column_residuals: vec![T::Real::from_f64(f64::NAN); nrhs],
                    deflated_columns: 0,
                });
            }
            zero_rhs[c] = b_norm == T::Real::ZERO;
            tols[c] = crate::plan::compute_tolerance(options, b_norm)?;
        }

        let defl_tol = (T::Real::EPSILON * T::Real::from_f64(16.0))
            .max(options.rtol * T::Real::from_f64(1e-2))
            .min(T::Real::EPSILON.sqrt());

        let mut col_res = vec![T::Real::ZERO; nrhs];
        let mut total_iters = 0usize;
        let mut deflated_columns = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;
        let mut first_cycle = true;

        loop {
            exec.check_cancelled()?;

            // True residual: R = B - A * X.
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

            let mut cycle_beta = T::Real::ZERO;
            let mut s_act = 0usize;

            for c in 0..nrhs {
                let r_slice = &r_all[c * n..(c + 1) * n];
                let beta_c = norm2(r_slice);
                let res_c = match options.norm {
                    StoppingNorm::L2 => beta_c,
                    StoppingNorm::LInf => norm_inf(r_slice),
                };
                col_res[c] = res_c;

                if !beta_c.is_finite() || !res_c.is_finite() {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }

                cycle_beta = cycle_beta.hypot(beta_c);

                if res_c > tols[c] {
                    active_idx[s_act] = c;
                    s_act += 1;
                }
            }

            if s_act == 0 {
                if x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        column_residuals: vec![T::Real::from_f64(f64::NAN); nrhs],
                        deflated_columns,
                    });
                }
                return Ok(BlockIterativeOutcome::Converged {
                    iterations: total_iters,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            if total_iters >= options.max_iterations {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::MaxIterations,
                    iterations: total_iters,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            if first_cycle {
                first_cycle = false;
                for c in 0..nrhs {
                    if zero_rhs[c] && col_res[c] == T::Real::ZERO {
                        deflated_columns += 1;
                    }
                }
            }

            if total_iters > 0
                && cycle_beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
            {
                stagnant_cycles += 1;
                if stagnant_cycles >= 3 {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::Stagnated,
                        iterations: total_iters,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }
            } else {
                stagnant_cycles = 0;
            }
            prev_cycle_beta = cycle_beta;

            // Gather active residuals into `w_blk` and form initial orthonormal block `V_0`.
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                w_blk[slot * n..(slot + 1) * n]
                    .copy_from_slice(&r_all[orig_c * n..(orig_c + 1) * n]);
            }

            let (p0, init_defl) = match initial_block_qr(
                &mut w_blk[..s_act * n],
                &mut v_basis,
                n,
                s_act,
                max_v,
                &mut col_norms[..s_act],
                &mut piv_used[..s_act],
                defl_tol,
            ) {
                Ok(pair) => pair,
                Err(SolveError::Numeric(gemmstone_core::NumericError::NonFinite)) => {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }
                Err(e) => return Err(e),
            };
            deflated_columns += init_defl;

            if p0 == 0 {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: total_iters,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            // Initialize rotated RHS `g_qr = [V_0ᴴ R_act; 0]` (`max_v × s_act`).
            g_qr[..max_v * s_act].fill(T::ZERO);
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                let r_orig = &r_all[orig_c * n..(orig_c + 1) * n];
                let g_col = &mut g_qr[slot * max_v..(slot + 1) * max_v];

                for i in 0..p0 {
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let coeff = dot_conj(vi, r_orig)?;
                    if !coeff.is_finite() {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }
                    g_col[i] = coeff;
                }
            }

            let mut v_cols = p0;
            let mut h_cols = 0usize;
            let steps_this_cycle = cycle_restart.min(options.max_iterations - total_iters);

            for _step in 0..steps_this_cycle {
                exec.check_cancelled()?;

                let blk_start = h_cols;
                let avail = v_cols.saturating_sub(h_cols);
                let blk_width = avail.min(max_h.saturating_sub(h_cols));
                if blk_width == 0 {
                    break;
                }

                total_iters += 1;

                // Right preconditioning: Z_cur = M^{-1} V_cur (`n × blk_width`).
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

                if z_blk[..blk_width * n].iter().any(|v| !v.is_finite()) {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }

                // Operator application: W_cur = A * Z_cur (`n × blk_width`).
                op.apply_block(
                    ConjTrans::NoTrans,
                    MatrixView::from_col_major(&z_blk[..blk_width * n], n, blk_width)?,
                    MatrixViewMut::from_col_major(&mut w_blk[..blk_width * n], n, blk_width)?,
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                // Orthogonalize each column of W_cur against V[:, 0..v_cols] with two-pass DGKS,
                // deflate rank-deficient columns, and incrementally update Householder QR of H_bar.
                for c in 0..blk_width {
                    let j = h_cols;
                    let w_col = &mut w_blk[c * n..(c + 1) * n];
                    let w_norm = norm2(w_col);
                    if !w_norm.is_finite() {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }

                    r_col[..max_v].fill(T::ZERO);

                    let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                    let mut h_next = T::Real::ZERO;

                    for pass in 0..2 {
                        for i in 0..v_cols {
                            let vi = &v_basis[i * n..(i + 1) * n];
                            let hij = fast_dot_conj(vi, w_col)?;
                            if !hij.is_finite() {
                                return Ok(BlockIterativeOutcome::NotConverged {
                                    reason: TerminationReason::NonFinite,
                                    iterations: total_iters,
                                    column_residuals: col_res,
                                    deflated_columns,
                                });
                            }

                            r_col[i] += hij;
                            let neg_h = -hij;
                            for (wr, &vr) in w_col.iter_mut().zip(vi.iter()) {
                                *wr = Arithmetic::mul_add(neg_h, vr, *wr);
                            }
                        }

                        h_next = norm2(w_col);
                        if !h_next.is_finite() {
                            return Ok(BlockIterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: total_iters,
                                column_residuals: col_res,
                                deflated_columns,
                            });
                        }

                        if pass == 0 && h_next >= dgks_eta * w_norm {
                            break;
                        }
                    }

                    if h_next > defl_tol * w_norm && v_cols < max_v {
                        scale_div_slice(w_col, h_next, &mut v_basis[v_cols * n..(v_cols + 1) * n]);
                        r_col[v_cols] = T::from_real(h_next);
                        v_cols += 1;
                    } else if v_cols < n && h_next <= defl_tol * w_norm {
                        deflated_columns += 1;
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

                    // Compute Householder reflector `j` eliminating `r_col[j + 1 .. v_cols]`.
                    let len = v_cols - j;
                    refl_end[j] = v_cols;

                    if len <= 1 {
                        refl_tau[j] = T::Real::ZERO;
                    } else {
                        let tail_norm = norm2(&r_col[j + 1..v_cols]);
                        if !tail_norm.is_finite() {
                            return Ok(BlockIterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: total_iters,
                                column_residuals: col_res,
                                deflated_columns,
                            });
                        }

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
                            for k in 1..len {
                                let uk = KernelScalar::div_fast(r_col[j + k], v0);
                                u_j[k] = uk;
                                u_sq += uk.abs_sq();
                            }

                            let tau_j = KernelScalar::div_fast(T::Real::from_f64(2.0), u_sq);
                            if !tau_j.is_finite() || !beta.is_finite() {
                                return Ok(BlockIterativeOutcome::NotConverged {
                                    reason: TerminationReason::NonFinite,
                                    iterations: total_iters,
                                    column_residuals: col_res,
                                    deflated_columns,
                                });
                            }

                            refl_tau[j] = tau_j;
                            r_col[j] = beta;
                            for slot in &mut r_col[j + 1..v_cols] {
                                *slot = T::ZERO;
                            }

                            // Rotate every active column of `g_qr` by reflector `j`.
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

                    // Store upper-triangular column `j` of `R_qr`.
                    for i in 0..=j {
                        r_qr[j * max_h + i] = r_col[i];
                    }

                    h_cols += 1;
                }

                // Check unitary least-squares residual estimates across all active columns.
                let mut all_est_converged = true;
                for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                    let est = if h_cols < v_cols {
                        norm2(&g_qr[slot * max_v + h_cols..slot * max_v + v_cols])
                    } else {
                        T::Real::ZERO
                    };
                    if !est.is_finite() {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }
                    if est > tols[orig_c] {
                        all_est_converged = false;
                    }
                }

                if all_est_converged || v_cols == h_cols {
                    break;
                }
            }

            if h_cols == 0 {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: total_iters,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            // Back-substitute `R_qr[0..h_cols, 0..h_cols] * Y = g_qr[0..h_cols, 0..s_act]`.
            for slot in 0..s_act {
                let g_col = &g_qr[slot * max_v..(slot + 1) * max_v];
                let y_col = &mut y_ls[slot * max_h..(slot + 1) * max_h];

                for i in (0..h_cols).rev() {
                    let mut sum = g_col[i];
                    for col in (i + 1)..h_cols {
                        sum = Arithmetic::mul_add(-r_qr[col * max_h + i], y_col[col], sum);
                    }

                    let diag = r_qr[i * max_h + i];
                    if !diag.is_finite() {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }
                    if diag == T::ZERO {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::Breakdown,
                            iterations: total_iters,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }

                    let yi = KernelScalar::div_fast(sum, diag);
                    if !yi.is_finite() {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::Breakdown,
                            iterations: total_iters,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }
                    y_col[i] = yi;
                }
            }

            // Form D = V[:, 0..h_cols] * Y (`n × s_act`) in `w_blk` and apply right preconditioner.
            w_blk[..s_act * n].fill(T::ZERO);
            for slot in 0..s_act {
                let dst = &mut w_blk[slot * n..(slot + 1) * n];
                let y_col = &y_ls[slot * max_h..slot * max_h + h_cols];
                crate::arnoldi::accumulate_columns(&v_basis, n, y_col, dst, exec);
            }

            precond.apply_block(
                ConjTrans::NoTrans,
                MatrixView::from_col_major(&w_blk[..s_act * n], n, s_act)?,
                MatrixViewMut::from_col_major(&mut z_blk[..s_act * n], n, s_act)?,
                exec,
                stack,
            )?;

            if z_blk[..s_act * n].iter().any(|v| !v.is_finite()) {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            // Update X[:, active] += M^{-1} D.
            let mut x_nonfinite = false;
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                let z_col = &z_blk[slot * n..(slot + 1) * n];
                for row in 0..n {
                    let xv = x[(row, orig_c)] + z_col[row];
                    x[(row, orig_c)] = xv;
                    x_nonfinite |= !xv.is_finite();
                }
            }

            if x_nonfinite {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    column_residuals: vec![T::Real::from_f64(f64::NAN); nrhs],
                    deflated_columns,
                });
            }
        }
    }

    /// Solve in place using a borrowed [`ExecContext`] (e.g. `&mut SolveWorkspace`,
    /// `&mut MemBuffer`, `&mut MemStack`, or `(exec, scratch)`), retaining the initial guess in `x`.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_with_context<
        'c,
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &A,
        precond: &P,
        rhs: MatrixView<'_, T>,
        x: MatrixViewMut<'_, T>,
        options: IterativeOptions<T::Real>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<BlockIterativeOutcome<T::Real>, SolveError> {
        let ctx = ctx.into();
        Self::solve_in_place(op, precond, rhs, x, options, ctx.exec, ctx.scratch)
    }

    /// Start at zero and return both the final iterate matrix and [`BlockIterativeOutcome`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if validation, allocation, cancellation, or operator /
    /// preconditioner application fails.
    pub fn solve_with_outcome<
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &A,
        precond: &P,
        rhs: MatrixView<'_, T>,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<(Mat<T>, BlockIterativeOutcome<T::Real>), SolveError> {
        let (n, nrhs) = validate_block_system(op, precond, rhs.shape(), rhs.shape())?;
        options.validate(true)?;
        let mut x = Mat::try_zeros(n, nrhs)?;
        let cycle_restart = options.cycle_len().max(1);
        let mut buf = MemBuffer::new(Self::scratch_req(op, precond, nrhs, cycle_restart, exec));
        let outcome =
            Self::solve_in_place(op, precond, rhs, x.view_mut(), options, exec, &mut buf)?;
        Ok((x, outcome))
    }

    /// Start at zero and require convergence across all right-hand sides.
    ///
    /// # Errors
    /// Returns [`KrylovError::Solve`] if validation, allocation, cancellation, or operator /
    /// preconditioner application fails, or [`KrylovError::NotConverged`] if any column stops
    /// without converging.
    pub fn solve<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        rhs: MatrixView<'_, T>,
        options: IterativeOptions<T::Real>,
    ) -> Result<Mat<T>, KrylovError<T::Real>> {
        let (x, outcome) = Self::solve_with_outcome(op, precond, rhs, options, Executor::Seq)?;
        outcome.ensure_converged()?;
        Ok(x)
    }
}
