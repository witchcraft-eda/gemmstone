//! Deflated Preconditioned Block Conjugate Gradient (`BlockCg`) for real SPD and complex HPD
//! linear operators across multiple right-hand sides (`A * X = B`).
//!
//! Uses a breakdown-free dynamic-width orthonormal search basis (Ji & Li, 2017) with pivoted
//! two-pass DGKS rank-revealing orthogonalization so linearly dependent, duplicate, or zero
//! right-hand side columns deflate cleanly without producing singular small normal systems.

use crate::{
    BlockIterativeOutcome, IterativeOptions, KrylovError, MaxGain, TerminationReason,
    check_hermitian_positive, inner_product as dot_conj, inner_product_scaled_with_norms, norm2,
    stopping_norm,
};
use alloc::vec;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Elementary, ExecContext, Executor, Float, KernelScalar,
    LANE_ALIGN, LinOp, Magnitude, MatrixView, MatrixViewMut, MemBuffer, One, Preconditioner,
    Scratch, SolveError, StackReq, Zero,
};
use gemmstone_matrix::Mat;

/// Deflated Preconditioned Block Conjugate Gradient solver (`A` and `M` must be SPD/HPD)
/// solving `A * X = B` across multiple right-hand sides via [`LinOp::apply_block`] and
/// [`Preconditioner::apply_block`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockCg;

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

/// Column-normalized pivoted two-pass DGKS rank-revealing orthogonalization of `work` (`n × k`
/// col-major) into `out` (`n × rank` col-major, `rank <= min(n, k)`).
///
/// Returns `(rank, deflated_count)` where `deflated_count = k - rank`.
fn orthonormalize_block_rrqr<T: KernelScalar>(
    work: &mut [T],
    out: &mut [T],
    n: usize,
    k: usize,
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

    let max_rank = k.min(n);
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

        let (prev, rest) = out.split_at_mut(rank * n);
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

        let q_new = &out[rank * n..(rank + 1) * n];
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

/// Verify Hermitian symmetry & positive definiteness of `g` (`p × p` col-major) and overwrite its
/// lower triangle with its Cholesky factor `L` (`G = L Lᴴ`).
fn cholesky_hermitian_small<T: KernelScalar>(
    g: &mut [T],
    p: usize,
    sqrt_n: T::Real,
) -> Result<(), TerminationReason> {
    let mut g_max = T::Real::ZERO;

    for &entry in g.iter().take(p * p) {
        if !entry.is_finite() {
            return Err(TerminationReason::NonFinite);
        }
        g_max = g_max.max(entry.abs());
    }

    if g_max == T::Real::ZERO {
        return Err(TerminationReason::NotPositiveDefinite);
    }

    let herm_tol = T::Real::from_f64(1024.0) * sqrt_n * T::Real::EPSILON;

    for i in 0..p {
        let diag = g[i * p + i];
        if diag.real() <= T::Real::ZERO || diag.imag().abs() > herm_tol * g_max {
            return Err(TerminationReason::NotPositiveDefinite);
        }
        g[i * p + i] = T::from_real(diag.real());

        for j in (i + 1)..p {
            let g_ij = g[j * p + i];
            let g_ji = g[i * p + j];
            if (g_ij - g_ji.conj()).abs() > herm_tol * g_max {
                return Err(TerminationReason::NotPositiveDefinite);
            }
            let half = T::Real::from_f64(0.5);
            let sym_ji = (g_ji + g_ij.conj()).scale(half);
            g[i * p + j] = sym_ji;
        }
    }

    for j in 0..p {
        let mut s = g[j * p + j].real();
        for k in 0..j {
            s -= g[k * p + j].abs_sq();
        }

        if !s.is_finite() {
            return Err(TerminationReason::NonFinite);
        }
        if s <= T::Real::ZERO {
            return Err(TerminationReason::NotPositiveDefinite);
        }

        let l_jj = s.sqrt();
        g[j * p + j] = T::from_real(l_jj);
        let inv = KernelScalar::div_fast(T::Real::ONE, l_jj);
        let l_jj_t = T::from_real(l_jj);

        for i in (j + 1)..p {
            let mut sum = g[j * p + i];
            for k in 0..j {
                sum = Arithmetic::mul_add(-g[k * p + i], g[k * p + j].conj(), sum);
            }

            let val = if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
                sum.scale(inv)
            } else {
                KernelScalar::div_fast(sum, l_jj_t)
            };

            if !val.is_finite() {
                return Err(TerminationReason::NonFinite);
            }
            g[j * p + i] = val;
        }
    }

    Ok(())
}

/// Solve `L Lᴴ X = Y` in place where `L` (`p × p` col-major lower triangle) was produced by
/// [`cholesky_hermitian_small`] and `y` is `p × ncols` col-major.
fn cholesky_solve_small<T: KernelScalar>(
    l: &[T],
    p: usize,
    y: &mut [T],
    ncols: usize,
) -> Result<(), TerminationReason> {
    for col in 0..ncols {
        let y_col = &mut y[col * p..(col + 1) * p];

        for i in 0..p {
            let mut sum = y_col[i];
            for k in 0..i {
                sum = Arithmetic::mul_add(-l[k * p + i], y_col[k], sum);
            }

            let val = KernelScalar::div_fast(sum, l[i * p + i]);
            if !val.is_finite() {
                return Err(TerminationReason::Breakdown);
            }
            y_col[i] = val;
        }

        for i in (0..p).rev() {
            let mut sum = y_col[i];
            for k in (i + 1)..p {
                sum = Arithmetic::mul_add(-l[i * p + k].conj(), y_col[k], sum);
            }

            let val = KernelScalar::div_fast(sum, l[i * p + i]);
            if !val.is_finite() {
                return Err(TerminationReason::Breakdown);
            }
            y_col[i] = val;
        }
    }

    Ok(())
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

impl BlockCg {
    /// Transient scratch required by [`BlockCg::solve_in_place`] for `nrhs` right-hand sides.
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();
        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let blk = StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN);
        let small = StackReq::new_aligned::<T>(nrhs.saturating_mul(nrhs), LANE_ALIGN);
        let reals = StackReq::new::<T::Real>(nrhs);
        let flags = StackReq::new::<bool>(nrhs);
        let indices = StackReq::new::<usize>(nrhs);
        let sub = op
            .apply_block_scratch_req(ConjTrans::NoTrans, nrhs, exec)
            .or(op.apply_scratch_req(exec))
            .or(precond.apply_block_scratch_req(ConjTrans::NoTrans, nrhs, exec))
            .or(precond.apply_scratch_req(exec));

        // r_all, r_act, z_buf, p_buf, q_buf, p_next
        blk.and(blk)
            .and(blk)
            .and(blk)
            .and(blk)
            .and(blk)
            // g_mat, coeff_mat
            .and(small)
            .and(small)
            // tols, col_norms
            .and(reals)
            .and(reals)
            // active_flags, piv_used, zero_rhs
            .and(flags)
            .and(flags)
            .and(flags)
            // active_idx
            .and(indices)
            .and(sub)
    }

    /// Solve `A * X = B` in place starting from the initial guess in `x` with checked fixed or
    /// growable scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond`, `rhs`, or `x` has mismatched
    /// dimensions, `options` are invalid, tolerance scaling overflows, scratch is insufficient,
    /// execution is cancelled, or an operator / preconditioner application fails.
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
        options.validate(false)?;

        if n == 0 || nrhs == 0 {
            return Ok(BlockIterativeOutcome::Converged {
                iterations: 0,
                column_residuals: vec![T::Real::ZERO; nrhs],
                deflated_columns: 0,
            });
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::scratch_req(op, precond, nrhs, exec))?;

        let (mut r_all, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut r_act, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut z_buf, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut p_buf, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut q_buf, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut p_next, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut g_mat, stack) = stack.make_aligned_with::<T>(nrhs * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut coeff_mat, stack) =
            stack.make_aligned_with::<T>(nrhs * nrhs, LANE_ALIGN, |_| T::ZERO);
        let (mut tols, stack) = stack.make_with::<T::Real>(nrhs, |_| T::Real::ZERO);
        let (mut col_norms, stack) = stack.make_with::<T::Real>(nrhs, |_| T::Real::ZERO);
        let (mut active_flags, stack) = stack.make_with::<bool>(nrhs, |_| false);
        let (mut piv_used, stack) = stack.make_with::<bool>(nrhs, |_| false);
        let (mut zero_rhs, stack) = stack.make_with::<bool>(nrhs, |_| false);
        let (mut active_idx, stack) = stack.make_with::<usize>(nrhs, |_| 0usize);

        // Copy RHS into `r_all` and validate finiteness of `rhs` and `x`.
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
            let b_norm = stopping_norm(&r_all[c * n..(c + 1) * n], options.norm);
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

        // Initial residual: R = B - A * X.
        op.apply_block(
            ConjTrans::NoTrans,
            x.as_view(),
            MatrixViewMut::from_col_major(&mut r_all, n, nrhs)?,
            Accum::Add,
            -T::ONE,
            exec,
            stack,
        )?;

        let mut col_res = vec![T::Real::ZERO; nrhs];
        let mut s_act = 0usize;

        for c in 0..nrhs {
            let rn = stopping_norm(&r_all[c * n..(c + 1) * n], options.norm);
            col_res[c] = rn;
            if !rn.is_finite() {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    column_residuals: col_res,
                    deflated_columns: 0,
                });
            }
            if rn > tols[c] {
                active_flags[c] = true;
                active_idx[s_act] = c;
                s_act += 1;
            }
        }

        if s_act == 0 {
            return Ok(BlockIterativeOutcome::Converged {
                iterations: 0,
                column_residuals: col_res,
                deflated_columns: 0,
            });
        }

        if options.max_iterations == 0 {
            return Ok(BlockIterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                column_residuals: col_res,
                deflated_columns: 0,
            });
        }

        let mut deflated_columns = 0usize;
        for c in 0..nrhs {
            if zero_rhs[c] && col_res[c] == T::Real::ZERO {
                deflated_columns += 1;
            }
        }

        let sqrt_n = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE).sqrt();
        let defl_tol = T::Real::EPSILON.sqrt();
        let mut max_precond_gain: MaxGain<T::Real> = None;

        // Gather active residuals and apply preconditioner: Z_0 = M^{-1} R_0^{act}.
        for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
            r_act[slot * n..(slot + 1) * n].copy_from_slice(&r_all[orig_c * n..(orig_c + 1) * n]);
        }

        precond.apply_block(
            ConjTrans::NoTrans,
            MatrixView::from_col_major(&r_act[..s_act * n], n, s_act)?,
            MatrixViewMut::from_col_major(&mut z_buf[..s_act * n], n, s_act)?,
            exec,
            stack,
        )?;

        if z_buf[..s_act * n].iter().any(|v| !v.is_finite()) {
            return Ok(BlockIterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                column_residuals: col_res,
                deflated_columns,
            });
        }

        for slot in 0..s_act {
            let (rz, r_inf, z_inf) = inner_product_scaled_with_norms(
                &r_act[slot * n..(slot + 1) * n],
                &z_buf[slot * n..(slot + 1) * n],
            )?;
            if !rz.is_finite() {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }
            if !check_hermitian_positive(rz, r_inf, z_inf, sqrt_n, &mut max_precond_gain) {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: 0,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }
        }

        // Initial rank-revealing orthonormalization of Z_0 into P_0.
        p_next[..s_act * n].copy_from_slice(&z_buf[..s_act * n]);
        let (mut p_cur, n_defl) = match orthonormalize_block_rrqr(
            &mut p_next[..s_act * n],
            &mut p_buf[..s_act * n],
            n,
            s_act,
            &mut col_norms[..s_act],
            &mut piv_used[..s_act],
            defl_tol,
        ) {
            Ok(pair) => pair,
            Err(SolveError::Numeric(gemmstone_core::NumericError::NonFinite)) => {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }
            Err(e) => return Err(e),
        };
        deflated_columns += n_defl;

        if p_cur == 0 {
            return Ok(BlockIterativeOutcome::NotConverged {
                reason: TerminationReason::Breakdown,
                iterations: 0,
                column_residuals: col_res,
                deflated_columns,
            });
        }

        for iter in 1..=options.max_iterations {
            exec.check_cancelled()?;

            // Q_k = A * P_k (`n × p_cur`).
            op.apply_block(
                ConjTrans::NoTrans,
                MatrixView::from_col_major(&p_buf[..p_cur * n], n, p_cur)?,
                MatrixViewMut::from_col_major(&mut q_buf[..p_cur * n], n, p_cur)?,
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            // Form G_k = P_kᴴ Q_k (`p_cur × p_cur`).
            for col in 0..p_cur {
                let q_col = &q_buf[col * n..(col + 1) * n];
                for row in 0..p_cur {
                    let p_row = &p_buf[row * n..(row + 1) * n];
                    g_mat[col * p_cur + row] = dot_conj(p_row, q_col)?;
                }
            }

            if let Err(reason) =
                cholesky_hermitian_small(&mut g_mat[..p_cur * p_cur], p_cur, sqrt_n)
            {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason,
                    iterations: iter,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            // Form C_k = P_kᴴ R_k^{act} (`p_cur × s_act`) and solve G_k * alpha = C_k.
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                let r_col = &r_all[orig_c * n..(orig_c + 1) * n];
                for row in 0..p_cur {
                    let p_row = &p_buf[row * n..(row + 1) * n];
                    let val = dot_conj(p_row, r_col)?;
                    if !val.is_finite() {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: iter,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }
                    coeff_mat[slot * p_cur + row] = val;
                }
            }

            if let Err(reason) = cholesky_solve_small(
                &g_mat[..p_cur * p_cur],
                p_cur,
                &mut coeff_mat[..p_cur * s_act],
                s_act,
            ) {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason,
                    iterations: iter,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            // Update X^{act} += P_k * alpha and R^{act} -= Q_k * alpha.
            let mut x_nonfinite = false;
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                let alpha_col = &coeff_mat[slot * p_cur..(slot + 1) * p_cur];
                let r_dst = &mut r_all[orig_c * n..(orig_c + 1) * n];

                for k in 0..p_cur {
                    let a_k = alpha_col[k];
                    let neg_a_k = -a_k;
                    let p_col = &p_buf[k * n..(k + 1) * n];
                    let q_col = &q_buf[k * n..(k + 1) * n];

                    for row in 0..n {
                        let xv = Arithmetic::mul_add(a_k, p_col[row], x[(row, orig_c)]);
                        let rv = Arithmetic::mul_add(neg_a_k, q_col[row], r_dst[row]);
                        x[(row, orig_c)] = xv;
                        r_dst[row] = rv;
                        x_nonfinite |= !xv.is_finite();
                    }
                }
            }

            if x_nonfinite {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    column_residuals: vec![T::Real::from_f64(f64::NAN); nrhs],
                    deflated_columns,
                });
            }

            // Update active column residuals and retire newly converged columns.
            let mut next_s_act = 0usize;
            for c in 0..nrhs {
                if !active_flags[c] {
                    continue;
                }

                let rn = stopping_norm(&r_all[c * n..(c + 1) * n], options.norm);
                col_res[c] = rn;
                if !rn.is_finite() {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }

                if rn <= tols[c] {
                    active_flags[c] = false;
                } else {
                    active_idx[next_s_act] = c;
                    next_s_act += 1;
                }
            }

            let mut force_restart_p = false;

            if next_s_act == 0 {
                // Verify true residuals `B - A * X` before declaring convergence.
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

                for c in 0..nrhs {
                    let rn = stopping_norm(&r_all[c * n..(c + 1) * n], options.norm);
                    col_res[c] = rn;
                    if !rn.is_finite() {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: iter,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }
                    if rn > tols[c] {
                        active_flags[c] = true;
                        active_idx[next_s_act] = c;
                        next_s_act += 1;
                    }
                }

                if next_s_act == 0 {
                    return Ok(BlockIterativeOutcome::Converged {
                        iterations: iter,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }

                force_restart_p = true;
            }

            s_act = next_s_act;

            if iter == options.max_iterations {
                break;
            }

            // Precondition remaining active residuals: Z_{k+1} = M^{-1} R_{k+1}^{act}.
            for (slot, &orig_c) in active_idx[..s_act].iter().enumerate() {
                r_act[slot * n..(slot + 1) * n]
                    .copy_from_slice(&r_all[orig_c * n..(orig_c + 1) * n]);
            }

            precond.apply_block(
                ConjTrans::NoTrans,
                MatrixView::from_col_major(&r_act[..s_act * n], n, s_act)?,
                MatrixViewMut::from_col_major(&mut z_buf[..s_act * n], n, s_act)?,
                exec,
                stack,
            )?;

            if z_buf[..s_act * n].iter().any(|v| !v.is_finite()) {
                return Ok(BlockIterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    column_residuals: col_res,
                    deflated_columns,
                });
            }

            for slot in 0..s_act {
                let (rz, r_inf, z_inf) = inner_product_scaled_with_norms(
                    &r_act[slot * n..(slot + 1) * n],
                    &z_buf[slot * n..(slot + 1) * n],
                )?;
                if !rz.is_finite() {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }
                if !check_hermitian_positive(rz, r_inf, z_inf, sqrt_n, &mut max_precond_gain) {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NotPositiveDefinite,
                        iterations: iter,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }
            }

            if force_restart_p {
                p_next[..s_act * n].copy_from_slice(&z_buf[..s_act * n]);
            } else {
                // Enforce A-conjugacy: (P_kᴴ A P_k) * beta = -Q_kᴴ Z_{k+1}.
                for slot in 0..s_act {
                    let z_col = &z_buf[slot * n..(slot + 1) * n];
                    for row in 0..p_cur {
                        let q_row = &q_buf[row * n..(row + 1) * n];
                        let val = -dot_conj(q_row, z_col)?;
                        if !val.is_finite() {
                            return Ok(BlockIterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: iter,
                                column_residuals: col_res,
                                deflated_columns,
                            });
                        }
                        coeff_mat[slot * p_cur + row] = val;
                    }
                }

                if let Err(reason) = cholesky_solve_small(
                    &g_mat[..p_cur * p_cur],
                    p_cur,
                    &mut coeff_mat[..p_cur * s_act],
                    s_act,
                ) {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason,
                        iterations: iter,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }

                // P_tilde = Z_{k+1} + P_k * beta.
                p_next[..s_act * n].copy_from_slice(&z_buf[..s_act * n]);
                for slot in 0..s_act {
                    let beta_col = &coeff_mat[slot * p_cur..(slot + 1) * p_cur];
                    let dst = &mut p_next[slot * n..(slot + 1) * n];

                    for k in 0..p_cur {
                        let b_k = beta_col[k];
                        let p_col = &p_buf[k * n..(k + 1) * n];
                        for row in 0..n {
                            dst[row] = Arithmetic::mul_add(b_k, p_col[row], dst[row]);
                        }
                    }
                }
            }

            // Deflated rank-revealing orthonormalization of P_tilde into P_{k+1}.
            let (mut p_new, n_defl_step) = match orthonormalize_block_rrqr(
                &mut p_next[..s_act * n],
                &mut p_buf[..s_act * n],
                n,
                s_act,
                &mut col_norms[..s_act],
                &mut piv_used[..s_act],
                defl_tol,
            ) {
                Ok(pair) => pair,
                Err(SolveError::Numeric(gemmstone_core::NumericError::NonFinite)) => {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }
                Err(e) => return Err(e),
            };
            deflated_columns += n_defl_step;

            // Safety restart from Z_{k+1} directly if all A-conjugate directions deflated.
            if p_new == 0 {
                p_next[..s_act * n].copy_from_slice(&z_buf[..s_act * n]);
                let (p_restart, _) = match orthonormalize_block_rrqr(
                    &mut p_next[..s_act * n],
                    &mut p_buf[..s_act * n],
                    n,
                    s_act,
                    &mut col_norms[..s_act],
                    &mut piv_used[..s_act],
                    defl_tol,
                ) {
                    Ok(pair) => pair,
                    Err(SolveError::Numeric(gemmstone_core::NumericError::NonFinite)) => {
                        return Ok(BlockIterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: iter,
                            column_residuals: col_res,
                            deflated_columns,
                        });
                    }
                    Err(e) => return Err(e),
                };

                if p_restart == 0 {
                    return Ok(BlockIterativeOutcome::NotConverged {
                        reason: TerminationReason::Breakdown,
                        iterations: iter,
                        column_residuals: col_res,
                        deflated_columns,
                    });
                }
                p_new = p_restart;
            }

            p_cur = p_new;
        }

        Ok(BlockIterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.max_iterations,
            column_residuals: col_res,
            deflated_columns,
        })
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
        options.validate(false)?;
        let mut x = Mat::try_zeros(n, nrhs)?;
        let mut buf = MemBuffer::new(Self::scratch_req(op, precond, nrhs, exec));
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
