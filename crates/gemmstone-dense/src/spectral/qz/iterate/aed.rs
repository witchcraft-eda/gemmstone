//! Kågström–Kressner Aggressive Early Deflation (`LAQZ3`) for real and complex QZ iteration.

use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    Zero,
};
use gemmstone_kernels::Conj;

use crate::error::SolveError;
use crate::givens::Givens;

use super::super::hessenberg::{
    apply_block_left_gemm, apply_block_right_gemm, apply_right_givens_cols_view, copy_view_fast,
};
use super::swap::{swap_adjacent_qz_blocks_view, swap_qz_1x1_view};
use super::{
    QZ_AED_MAX_NW, ShiftPair, frob_est_view, qz_iterate_complex_view, qz_iterate_real_view,
};

#[inline]
fn choose_aed_window(m: usize) -> usize {
    (m / 4).clamp(16, QZ_AED_MAX_NW).min(m - 2)
}

/// Complex Aggressive Early Deflation (`ZLAQZ3`) on the trailing `nw × nw` window of `l..=iu`.
/// Returns `(nd_deflated, n_shift_pairs_extracted, nw)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn aed_deflate_complex<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    l: usize,
    iu: usize,
    eps: T::Real,
    small_num: T::Real,
    s_frob: T::Real,
    pairs_out: &mut [ShiftPair<T>; QZ_AED_MAX_NW / 2],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(usize, usize, usize), SolveError> {
    let n = s.nrows();
    let m = iu - l + 1;
    let nw = choose_aed_window(m);
    let kw = iu + 1 - nw;
    let spike_scalar = s[(kw, kw - 1)];

    if spike_scalar == T::ZERO {
        return Ok((0, 0, nw));
    }

    let nw2 = nw * nw;
    let (mut sw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut tw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut qw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut zw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut spike, stack) = stack.make_aligned_with::<T>(nw, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp_buf, gemm_stack) = stack.make_aligned_with::<T>(nw * n, LANE_ALIGN, |_| T::ZERO);

    let mut sw = MatrixViewMut::from_col_major(&mut sw_buf, nw, nw)?;
    let mut tw = MatrixViewMut::from_col_major(&mut tw_buf, nw, nw)?;
    let mut qw = MatrixViewMut::from_col_major(&mut qw_buf, nw, nw)?;
    let mut zw = MatrixViewMut::from_col_major(&mut zw_buf, nw, nw)?;

    copy_view_fast(
        s.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        sw.reborrow(),
    );
    copy_view_fast(
        t.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        tw.reborrow(),
    );

    for i in 0..nw {
        qw[(i, i)] = T::ONE;
        zw[(i, i)] = T::ONE;
    }

    if qz_iterate_complex_view(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        false,
        exec,
        gemm_stack,
    )
    .is_err()
    {
        return Ok((0, 0, nw));
    }

    let win_s_frob = frob_est_view(sw.as_view());
    let mut kw_top = 0usize;
    let mut kw_bot = nw;
    let mut swap_budget = nw * nw;

    'deflate: while kw_bot > kw_top {
        let pos = kw_bot - 1;
        let spike_mag = KernelScalar::mul_fast(qw[(0, pos)].conj(), spike_scalar).abs();
        let local_s = sw[(pos, pos)].abs();
        let tst = if local_s > T::Real::ZERO {
            local_s
        } else {
            s_frob.max(win_s_frob)
        };

        if spike_mag <= (eps * tst).max(small_num) {
            kw_bot -= 1;
            continue;
        }

        if pos == kw_top {
            kw_top += 1;
            continue;
        }

        let mut cur = pos;

        while cur > kw_top {
            if swap_budget == 0 {
                break 'deflate;
            }
            swap_budget -= 1;

            if swap_qz_1x1_view(
                sw.reborrow(),
                tw.reborrow(),
                qw.reborrow(),
                zw.reborrow(),
                cur - 1,
            )
            .is_err()
            {
                break 'deflate;
            }

            cur -= 1;
        }

        kw_top += 1;
    }

    let ns = kw_bot;
    let nd = nw - ns;

    // Pair well-conditioned complex shifts from `0..ns` (bottom-up) into `2 × 2` shift pairs.
    let mut t_win_max = T::Real::ZERO;

    for i in 0..ns {
        t_win_max = t_win_max.max(tw[(i, i)].abs());
    }

    let eps_sqrt = eps.sqrt();
    let t_min_accept = eps_sqrt * t_win_max;
    let mut n_pairs = 0usize;
    let mut pending: Option<(T, T)> = None;

    for k in (0..ns).rev() {
        if n_pairs >= pairs_out.len() {
            break;
        }

        let s_val = sw[(k, k)];
        let t_val = tw[(k, k)];

        if t_val.abs() > T::Real::ZERO && t_val.abs() >= t_min_accept {
            if let Some((s_prev, t_prev)) = pending.take() {
                let t_lo = t_val.abs().min(t_prev.abs());
                let t_hi = t_val.abs().max(t_prev.abs());

                if t_lo > eps_sqrt * t_hi {
                    pairs_out[n_pairs] = ShiftPair {
                        s11: s_val,
                        s12: T::ZERO,
                        s21: T::ZERO,
                        s22: s_prev,
                        t11: t_val,
                        t12: T::ZERO,
                        t22: t_prev,
                    };
                    n_pairs += 1;
                } else {
                    pending = Some((s_val, t_val));
                }
            } else {
                pending = Some((s_val, t_val));
            }
        }
    }

    if nd == 0 {
        return Ok((0, n_pairs, nw));
    }

    let spike_out = re_hessenbergize_aed_window(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        &mut spike,
        spike_scalar,
        ns,
        nw,
    );

    flush_aed_window_gemm(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        z.reborrow(),
        sw.as_view(),
        tw.as_view(),
        qw.as_view(),
        zw.as_view(),
        spike_out,
        kw,
        iu,
        &mut tmp_buf,
        exec,
        gemm_stack,
    )?;

    Ok((nd, n_pairs, nw))
}

/// Real Aggressive Early Deflation (`DLAQZ3`) on the trailing `nw × nw` window of `l..=iu`.
/// Returns `(nd_deflated, n_shift_pairs_extracted, nw)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn aed_deflate_real<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    l: usize,
    iu: usize,
    eps: T::Real,
    small_num: T::Real,
    s_frob: T::Real,
    pairs_out: &mut [ShiftPair<T>; QZ_AED_MAX_NW / 2],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(usize, usize, usize), SolveError> {
    let n = s.nrows();
    let m = iu - l + 1;
    let nw = choose_aed_window(m);
    let kw = iu + 1 - nw;
    let spike_scalar = s[(kw, kw - 1)];

    if spike_scalar == T::ZERO {
        return Ok((0, 0, nw));
    }

    let nw2 = nw * nw;
    let (mut sw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut tw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut qw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut zw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut spike, stack) = stack.make_aligned_with::<T>(nw, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp_buf, gemm_stack) = stack.make_aligned_with::<T>(nw * n, LANE_ALIGN, |_| T::ZERO);

    let mut sw = MatrixViewMut::from_col_major(&mut sw_buf, nw, nw)?;
    let mut tw = MatrixViewMut::from_col_major(&mut tw_buf, nw, nw)?;
    let mut qw = MatrixViewMut::from_col_major(&mut qw_buf, nw, nw)?;
    let mut zw = MatrixViewMut::from_col_major(&mut zw_buf, nw, nw)?;

    copy_view_fast(
        s.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        sw.reborrow(),
    );
    copy_view_fast(
        t.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        tw.reborrow(),
    );

    for i in 0..nw {
        qw[(i, i)] = T::ONE;
        zw[(i, i)] = T::ONE;
    }

    if qz_iterate_real_view(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        false,
        exec,
        gemm_stack,
    )
    .is_err()
    {
        return Ok((0, 0, nw));
    }

    let win_s_frob = frob_est_view(sw.as_view());
    let mut kw_top = 0usize;
    let mut kw_bot = nw;
    let mut swap_budget = nw * nw;

    'deflate: while kw_bot > kw_top {
        let sz = if kw_bot >= kw_top + 2 && sw[(kw_bot - 1, kw_bot - 2)] != T::ZERO {
            2
        } else {
            1
        };
        let pos = kw_bot - sz;

        let spike_mag = if sz == 1 {
            KernelScalar::mul_fast(qw[(0, pos)].conj(), spike_scalar).abs()
        } else {
            KernelScalar::mul_fast(qw[(0, pos)].conj(), spike_scalar)
                .abs()
                .max(KernelScalar::mul_fast(qw[(0, pos + 1)].conj(), spike_scalar).abs())
        };

        let local_s = if sz == 1 {
            sw[(pos, pos)].abs()
        } else {
            sw[(pos, pos)].abs()
                + sw[(pos, pos + 1)].abs()
                + sw[(pos + 1, pos)].abs()
                + sw[(pos + 1, pos + 1)].abs()
        };

        let tst = if local_s > T::Real::ZERO {
            local_s
        } else {
            s_frob.max(win_s_frob)
        };

        if spike_mag <= (eps * tst).max(small_num) {
            kw_bot -= sz;
            continue;
        }

        if pos == kw_top {
            kw_top += sz;
            continue;
        }

        let mut cur_pos = pos;
        let cur_sz = sz;
        let mut split_during_swap = false;

        while cur_pos > kw_top {
            if swap_budget == 0 {
                break 'deflate;
            }
            swap_budget -= 1;

            let prev_sz = if cur_pos >= kw_top + 2 && sw[(cur_pos - 1, cur_pos - 2)] != T::ZERO {
                2
            } else {
                1
            };
            let prev_pos = cur_pos - prev_sz;

            if swap_adjacent_qz_blocks_view(
                sw.reborrow(),
                tw.reborrow(),
                qw.reborrow(),
                zw.reborrow(),
                prev_pos,
                prev_sz,
                cur_sz,
            )
            .is_err()
            {
                break 'deflate;
            }

            cur_pos = prev_pos;

            if cur_sz == 2 && sw[(cur_pos + 1, cur_pos)] == T::ZERO {
                split_during_swap = true;
                break;
            }
        }

        if !split_during_swap {
            kw_top += cur_sz;
        }
    }

    let ns = kw_bot;
    let nd = nw - ns;

    let mut t_win_max = T::Real::ZERO;

    for i in 0..ns {
        t_win_max = t_win_max.max(tw[(i, i)].abs());
    }

    let eps_sqrt = eps.sqrt();
    let t_min_accept = eps_sqrt * t_win_max;
    let mut n_pairs = 0usize;
    let mut pending_1x1: Option<(T, T)> = None;
    let mut k = ns;

    while k > 0 && n_pairs < pairs_out.len() {
        let is_2x2 = k >= 2 && sw[(k - 1, k - 2)] != T::ZERO;

        if is_2x2 {
            let p = k - 2;
            let t11 = tw[(p, p)];
            let t12 = tw[(p, p + 1)];
            let t22 = tw[(p + 1, p + 1)];
            let t_lo = t11.abs().min(t22.abs());
            let t_hi = t11.abs().max(t22.abs());

            if t_lo > T::Real::ZERO && t_lo > eps_sqrt * t_hi && t_hi >= t_min_accept {
                pairs_out[n_pairs] = ShiftPair {
                    s11: sw[(p, p)],
                    s12: sw[(p, p + 1)],
                    s21: sw[(p + 1, p)],
                    s22: sw[(p + 1, p + 1)],
                    t11,
                    t12,
                    t22,
                };
                n_pairs += 1;
            }

            k -= 2;
        } else {
            let p = k - 1;
            let s_val = sw[(p, p)];
            let t_val = tw[(p, p)];

            if t_val.abs() > T::Real::ZERO && t_val.abs() >= t_min_accept {
                if let Some((s_prev, t_prev)) = pending_1x1.take() {
                    let t_lo = t_val.abs().min(t_prev.abs());
                    let t_hi = t_val.abs().max(t_prev.abs());

                    if t_lo > eps_sqrt * t_hi {
                        pairs_out[n_pairs] = ShiftPair {
                            s11: s_val,
                            s12: T::ZERO,
                            s21: T::ZERO,
                            s22: s_prev,
                            t11: t_val,
                            t12: T::ZERO,
                            t22: t_prev,
                        };
                        n_pairs += 1;
                    } else {
                        pending_1x1 = Some((s_val, t_val));
                    }
                } else {
                    pending_1x1 = Some((s_val, t_val));
                }
            }

            k -= 1;
        }
    }

    if nd == 0 {
        return Ok((0, n_pairs, nw));
    }

    let spike_out = re_hessenbergize_aed_window(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        &mut spike,
        spike_scalar,
        ns,
        nw,
    );

    flush_aed_window_gemm(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        z.reborrow(),
        sw.as_view(),
        tw.as_view(),
        qw.as_view(),
        zw.as_view(),
        spike_out,
        kw,
        iu,
        &mut tmp_buf,
        exec,
        gemm_stack,
    )?;

    Ok((nd, n_pairs, nw))
}

/// Re-reduce the undeflated `ns × ns` top-left corner `(sw[0..ns, 0..ns], tw[0..ns, 0..ns])`
/// and spike vector `spike[0..ns]` back to upper Hessenberg–Triangular form.
#[allow(clippy::too_many_arguments)]
fn re_hessenbergize_aed_window<T: KernelScalar>(
    mut sw: MatrixViewMut<'_, T>,
    mut tw: MatrixViewMut<'_, T>,
    mut qw: MatrixViewMut<'_, T>,
    mut zw: MatrixViewMut<'_, T>,
    spike: &mut [T],
    spike_scalar: T,
    ns: usize,
    nw: usize,
) -> T {
    if ns == 0 {
        return T::ZERO;
    }

    for (i, slot) in spike.iter_mut().enumerate().take(ns) {
        *slot = KernelScalar::mul_fast(qw[(0, i)].conj(), spike_scalar);
    }

    if ns == 1 {
        return spike[0];
    }

    for i in (1..ns).rev() {
        let y = spike[i];
        if y == T::ZERO {
            continue;
        }

        let x = spike[i - 1];
        let (gl, rl) = Givens::lartg(x, y);
        spike[i - 1] = rl;
        spike[i] = T::ZERO;

        gl.apply_rows(sw.reborrow(), i - 1, i, 0..nw);
        gl.apply_rows(tw.reborrow(), i - 1, i, (i - 1)..nw);
        apply_right_givens_cols_view(qw.reborrow(), i - 1, i, 0, nw, gl.adjoint());

        let tx = tw[(i, i - 1)];
        if tx != T::ZERO {
            let ty = tw[(i, i)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
            apply_right_givens_cols_view(sw.reborrow(), i - 1, i, 0, ns, gr);
            apply_right_givens_cols_view(tw.reborrow(), i - 1, i, 0, i + 1, gr);
            apply_right_givens_cols_view(zw.reborrow(), i - 1, i, 0, nw, gr);
            tw[(i, i - 1)] = T::ZERO;
            tw[(i, i)] = rr;
        }
    }

    for j in 0..ns.saturating_sub(2) {
        for i in ((j + 2)..ns).rev() {
            let y = sw[(i, j)];
            if y == T::ZERO {
                continue;
            }

            let x = sw[(i - 1, j)];
            let (gl, rl) = Givens::lartg(x, y);
            gl.apply_rows(sw.reborrow(), i - 1, i, j..nw);
            gl.apply_rows(tw.reborrow(), i - 1, i, (i - 1)..nw);
            apply_right_givens_cols_view(qw.reborrow(), i - 1, i, 0, nw, gl.adjoint());
            sw[(i - 1, j)] = rl;
            sw[(i, j)] = T::ZERO;

            let tx = tw[(i, i - 1)];
            if tx != T::ZERO {
                let ty = tw[(i, i)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
                apply_right_givens_cols_view(sw.reborrow(), i - 1, i, 0, ns, gr);
                apply_right_givens_cols_view(tw.reborrow(), i - 1, i, 0, i + 1, gr);
                apply_right_givens_cols_view(zw.reborrow(), i - 1, i, 0, nw, gr);
                tw[(i, i - 1)] = T::ZERO;
                tw[(i, i)] = rr;
            }
        }
    }

    spike[0]
}

/// Apply the converged AED window `(sw, tw, qw, zw)` back to `(S, T, Q, Z)` via BLAS-3 GEMM.
#[allow(clippy::too_many_arguments)]
fn flush_aed_window_gemm<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    sw: MatrixView<'_, T>,
    tw: MatrixView<'_, T>,
    qw: MatrixView<'_, T>,
    zw: MatrixView<'_, T>,
    spike_out: T,
    kw: usize,
    iu: usize,
    tmp_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let end = iu + 1;

    copy_view_fast(sw, s.slice_mut(kw..end, kw..end)?);
    copy_view_fast(tw, t.slice_mut(kw..end, kw..end)?);

    s[(kw, kw - 1)] = spike_out;
    for r in (kw + 1)..end {
        s[(r, kw - 1)] = T::ZERO;
    }

    if end < n {
        apply_block_left_gemm(
            qw.transpose(),
            Conj::Yes,
            s.slice_mut(kw..end, end..n)?,
            tmp_buf,
            exec,
            stack,
        )?;
        apply_block_left_gemm(
            qw.transpose(),
            Conj::Yes,
            t.slice_mut(kw..end, end..n)?,
            tmp_buf,
            exec,
            stack,
        )?;
    }

    apply_block_right_gemm(
        s.slice_mut(0..kw, kw..end)?,
        zw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;
    apply_block_right_gemm(
        t.slice_mut(0..kw, kw..end)?,
        zw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;
    apply_block_right_gemm(
        q.slice_mut(0..n, kw..end)?,
        qw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;
    apply_block_right_gemm(
        z.slice_mut(0..n, kw..end)?,
        zw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;

    Ok(())
}
