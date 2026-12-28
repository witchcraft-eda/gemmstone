//! Unified real and complex blocked multi-shift double-shift QZ bulge chasing (`LAQZ4`).

use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut,
    MemStack, Zero,
};
use gemmstone_kernels::Conj;

use crate::error::SolveError;
use crate::givens::Givens;

use super::super::hessenberg::{
    apply_block_left_gemm, apply_block_right_gemm, apply_givens_cols_col_major_slice,
    apply_right_givens_cols_view,
};
use super::bulge::compute_double_shift_bulge_from_pair;
use super::{QZ_LAQZ4_MAX_WIN, ShiftPair};

/// Compute a 2- or 3-element Hermitian unitary Householder reflector `H = I - tau * v * v^H`
/// with purely real `tau = 2 / ||v||_2^2` mapping `x[0..nr]` to `[alpha, 0, ...]^T` across
/// both real and complex `KernelScalar` types.
#[inline]
fn householder_small_field<T: KernelScalar>(x: &[T; 3], nr: usize) -> ([T; 3], T::Real, T) {
    let mut scale = x[0].abs().max(x[1].abs());
    if nr == 3 {
        scale = scale.max(x[2].abs());
    }

    if scale == T::Real::ZERO {
        return ([T::ZERO; 3], T::Real::ZERO, T::ZERO);
    }

    let sc = T::from_real(scale);
    let x0 = KernelScalar::div_fast(x[0], sc);
    let x1 = KernelScalar::div_fast(x[1], sc);
    let x2 = if nr == 3 {
        KernelScalar::div_fast(x[2], sc)
    } else {
        T::ZERO
    };

    let tail_sq = x1.abs_sq() + x2.abs_sq();
    if tail_sq == T::Real::ZERO {
        return ([T::ZERO; 3], T::Real::ZERO, x[0]);
    }

    let x0_abs = x0.abs();
    let norm = (x0.abs_sq() + tail_sq).sqrt();
    let sign_x0 = if x0_abs == T::Real::ZERO {
        T::ONE
    } else {
        KernelScalar::div_fast(x0, T::from_real(x0_abs))
    };

    let beta = -sign_x0.scale(norm);
    let v0 = x0 - beta;
    let vtv = v0.abs_sq() + tail_sq;
    let tau = KernelScalar::div_fast(T::Real::from_f64(2.0), vtv);

    ([v0, x1, x2], tau, beta.scale(scale))
}

/// Apply a `2`- or `3`-element Hermitian left Householder reflector `I - tau * v * v^H`
/// (with real `tau`) to rows `r0..r0+nr` across columns `c_lo..c_hi` of a row-major buffer.
#[inline]
fn apply_householder_rows_row_major_slice<T: KernelScalar>(
    buf: &mut [T],
    stride: usize,
    r0: usize,
    nr: usize,
    cols: core::ops::Range<usize>,
    v: &[T; 3],
    tau: T::Real,
) {
    let (c_lo, c_hi) = (cols.start, cols.end);
    if nr == 3 {
        let (v0c, v1c, v2c) = (v[0].conj(), v[1].conj(), v[2].conj());
        let (t0, t1, t2) = (v[0].scale(tau), v[1].scale(tau), v[2].scale(tau));
        let (top, bot2) = buf.split_at_mut((r0 + 2) * stride);
        let (top0, mid1) = top.split_at_mut((r0 + 1) * stride);
        let row0 = &mut top0[(r0 * stride + c_lo)..(r0 * stride + c_hi)];
        let row1 = &mut mid1[c_lo..c_hi];
        let row2 = &mut bot2[c_lo..c_hi];

        for ((x0, x1), x2) in row0.iter_mut().zip(row1.iter_mut()).zip(row2.iter_mut()) {
            let dot = Arithmetic::mul_add(
                v2c,
                *x2,
                Arithmetic::mul_add(v1c, *x1, KernelScalar::mul_fast(v0c, *x0)),
            );
            *x0 = Arithmetic::mul_add(-t0, dot, *x0);
            *x1 = Arithmetic::mul_add(-t1, dot, *x1);
            *x2 = Arithmetic::mul_add(-t2, dot, *x2);
        }
    } else {
        let (v0c, v1c) = (v[0].conj(), v[1].conj());
        let (t0, t1) = (v[0].scale(tau), v[1].scale(tau));
        let (top0, mid1) = buf.split_at_mut((r0 + 1) * stride);
        let row0 = &mut top0[(r0 * stride + c_lo)..(r0 * stride + c_hi)];
        let row1 = &mut mid1[c_lo..c_hi];

        for (x0, x1) in row0.iter_mut().zip(row1.iter_mut()) {
            let dot = Arithmetic::mul_add(v1c, *x1, KernelScalar::mul_fast(v0c, *x0));
            *x0 = Arithmetic::mul_add(-t0, dot, *x0);
            *x1 = Arithmetic::mul_add(-t1, dot, *x1);
        }
    }
}

/// Flush accumulated diagonal-window transforms `(u_left, u_right)` (`w_len × w_len`, acting on
/// `w_lo..w_hi`) to the off-diagonal panels of `S`, `T`, `Q`, and `Z` via BLAS-3 GEMM.
#[allow(clippy::too_many_arguments)]
fn flush_chase_window_gemm<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    u_left: &[T],
    u_right: &[T],
    w_lo: usize,
    w_hi: usize,
    any_left: bool,
    any_right: bool,
    tmp_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let w_len = w_hi - w_lo;

    if any_left {
        let u_left_view = MatrixView::from_row_major(u_left, w_len, w_len)?;

        if w_hi < n {
            apply_block_left_gemm(
                u_left_view,
                Conj::No,
                s.slice_mut(w_lo..w_hi, w_hi..n)?,
                tmp_buf,
                exec,
                stack,
            )?;
            apply_block_left_gemm(
                u_left_view,
                Conj::No,
                t.slice_mut(w_lo..w_hi, w_hi..n)?,
                tmp_buf,
                exec,
                stack,
            )?;
        }

        apply_block_right_gemm(
            q.slice_mut(0..n, w_lo..w_hi)?,
            u_left_view.transpose(),
            Conj::Yes,
            tmp_buf,
            exec,
            stack,
        )?;
    }

    if any_right {
        let u_right_view = MatrixView::from_col_major(u_right, w_len, w_len)?;

        if w_lo > 0 {
            apply_block_right_gemm(
                s.slice_mut(0..w_lo, w_lo..w_hi)?,
                u_right_view,
                Conj::No,
                tmp_buf,
                exec,
                stack,
            )?;
            apply_block_right_gemm(
                t.slice_mut(0..w_lo, w_lo..w_hi)?,
                u_right_view,
                Conj::No,
                tmp_buf,
                exec,
                stack,
            )?;
        }

        apply_block_right_gemm(
            z.slice_mut(0..n, w_lo..w_hi)?,
            u_right_view,
            Conj::No,
            tmp_buf,
            exec,
            stack,
        )?;
    }

    Ok(())
}

#[inline]
fn init_window_accumulators<T: KernelScalar>(
    u_left: &mut [T],
    u_right: &mut [T],
    w_len: usize,
    l_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    l_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
) {
    u_left.fill(T::ZERO);
    u_right.fill(T::ZERO);

    for i in 0..w_len {
        u_left[i * w_len + i] = T::ONE;
        u_right[i * w_len + i] = T::ONE;
        l_lo[i] = i;
        l_hi[i] = i + 1;
        r_lo[i] = i;
        r_hi[i] = i + 1;
    }
}

/// Apply one local real or complex double-shift bulge step (`nr in {2, 3}`) at index `k` inside
/// diagonal window `[w_lo, w_hi)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn chase_double_bulge_step_local<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    u_left: &mut [T],
    u_right: &mut [T],
    l_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    l_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
    any_left: &mut bool,
    any_right: &mut bool,
    k: usize,
    w_lo: usize,
    w_hi: usize,
    iu: usize,
    intro_v: Option<[T; 3]>,
) {
    let w_len = w_hi - w_lo;
    let nr = (iu - k + 1).min(3);

    let v = match intro_v {
        Some(v_init) => v_init,
        None => [
            s[(k, k - 1)],
            s[(k + 1, k - 1)],
            if nr == 3 { s[(k + 2, k - 1)] } else { T::ZERO },
        ],
    };

    let (refl, tau_r, alpha) = householder_small_field(&v, nr);

    if tau_r != T::Real::ZERO {
        *any_left = true;

        if intro_v.is_none() {
            s[(k, k - 1)] = alpha;
            s[(k + 1, k - 1)] = T::ZERO;

            if nr == 3 {
                s[(k + 2, k - 1)] = T::ZERO;
            }
        }

        if nr == 3 {
            let (v0c, v1c, v2c) = (refl[0].conj(), refl[1].conj(), refl[2].conj());
            let (t0, t1, t2) = (
                refl[0].scale(tau_r),
                refl[1].scale(tau_r),
                refl[2].scale(tau_r),
            );

            for c in k..w_hi {
                let dot_s = Arithmetic::mul_add(
                    v2c,
                    s[(k + 2, c)],
                    Arithmetic::mul_add(v1c, s[(k + 1, c)], KernelScalar::mul_fast(v0c, s[(k, c)])),
                );
                s[(k, c)] = Arithmetic::mul_add(-t0, dot_s, s[(k, c)]);
                s[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_s, s[(k + 1, c)]);
                s[(k + 2, c)] = Arithmetic::mul_add(-t2, dot_s, s[(k + 2, c)]);

                let dot_t = Arithmetic::mul_add(
                    v2c,
                    t[(k + 2, c)],
                    Arithmetic::mul_add(v1c, t[(k + 1, c)], KernelScalar::mul_fast(v0c, t[(k, c)])),
                );
                t[(k, c)] = Arithmetic::mul_add(-t0, dot_t, t[(k, c)]);
                t[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_t, t[(k + 1, c)]);
                t[(k + 2, c)] = Arithmetic::mul_add(-t2, dot_t, t[(k + 2, c)]);
            }

            let r0 = k - w_lo;
            let c_lo = l_lo[r0].min(l_lo[r0 + 1]).min(l_lo[r0 + 2]);
            let c_hi = l_hi[r0].max(l_hi[r0 + 1]).max(l_hi[r0 + 2]);
            apply_householder_rows_row_major_slice(u_left, w_len, r0, 3, c_lo..c_hi, &refl, tau_r);
            l_lo[r0] = c_lo;
            l_hi[r0] = c_hi;
            l_lo[r0 + 1] = c_lo;
            l_hi[r0 + 1] = c_hi;
            l_lo[r0 + 2] = c_lo;
            l_hi[r0 + 2] = c_hi;
        } else {
            let (v0c, v1c) = (refl[0].conj(), refl[1].conj());
            let (t0, t1) = (refl[0].scale(tau_r), refl[1].scale(tau_r));

            for c in k..w_hi {
                let dot_s =
                    Arithmetic::mul_add(v1c, s[(k + 1, c)], KernelScalar::mul_fast(v0c, s[(k, c)]));
                s[(k, c)] = Arithmetic::mul_add(-t0, dot_s, s[(k, c)]);
                s[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_s, s[(k + 1, c)]);

                let dot_t =
                    Arithmetic::mul_add(v1c, t[(k + 1, c)], KernelScalar::mul_fast(v0c, t[(k, c)]));
                t[(k, c)] = Arithmetic::mul_add(-t0, dot_t, t[(k, c)]);
                t[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_t, t[(k + 1, c)]);
            }

            let r0 = k - w_lo;
            let c_lo = l_lo[r0].min(l_lo[r0 + 1]);
            let c_hi = l_hi[r0].max(l_hi[r0 + 1]);
            apply_householder_rows_row_major_slice(u_left, w_len, r0, 2, c_lo..c_hi, &refl, tau_r);
            l_lo[r0] = c_lo;
            l_hi[r0] = c_hi;
            l_lo[r0 + 1] = c_lo;
            l_hi[r0 + 1] = c_hi;
        }
    }

    let mut apply_local_right = |s_m: &mut MatrixViewMut<'_, T>,
                                 t_m: &mut MatrixViewMut<'_, T>,
                                 c1: usize,
                                 c2: usize,
                                 s_end: usize,
                                 t_end: usize,
                                 gr: Givens<T>| {
        if gr.is_identity() {
            return;
        }
        *any_right = true;
        apply_right_givens_cols_view(s_m.reborrow(), c1, c2, w_lo, s_end, gr);
        apply_right_givens_cols_view(t_m.reborrow(), c1, c2, w_lo, t_end + 1, gr);

        let lc1 = c1 - w_lo;
        let lc2 = c2 - w_lo;
        let row_lo = r_lo[lc1].min(r_lo[lc2]);
        let row_hi = r_hi[lc1].max(r_hi[lc2]);
        apply_givens_cols_col_major_slice(u_right, w_len, lc1, lc2, row_lo, row_hi, gr);
        r_lo[lc1] = row_lo;
        r_hi[lc1] = row_hi;
        r_lo[lc2] = row_lo;
        r_hi[lc2] = row_hi;
    };

    if nr == 3 {
        let t20 = t[(k + 2, k)];
        if t20 != T::ZERO {
            let t21 = t[(k + 2, k + 1)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(t20, t21);
            apply_local_right(&mut s, &mut t, k, k + 1, (k + 4).min(iu + 1), k + 2, gr);
            t[(k + 2, k)] = T::ZERO;
            t[(k + 2, k + 1)] = rr;
        }

        let t21 = t[(k + 2, k + 1)];
        if t21 != T::ZERO {
            let t22 = t[(k + 2, k + 2)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(t21, t22);
            apply_local_right(&mut s, &mut t, k + 1, k + 2, (k + 4).min(iu + 1), k + 2, gr);
            t[(k + 2, k + 1)] = T::ZERO;
            t[(k + 2, k + 2)] = rr;
        }
    }

    let t10 = t[(k + 1, k)];
    if t10 != T::ZERO {
        let t11 = t[(k + 1, k + 1)];
        let (gr, rr) = Givens::lartg_eliminate_first_col(t10, t11);
        let s_end = (k + nr + 1).min(iu + 1);
        apply_local_right(&mut s, &mut t, k, k + 1, s_end, k + 1, gr);
        t[(k + 1, k)] = T::ZERO;
        t[(k + 1, k + 1)] = rr;
    }
}

/// Tightly-coupled Level-3 real and complex multi-shift double-shift bulge chasing (`DLAQZ4` /
/// `ZLAQZ4`) chasing `pairs.len()` `2 × 2` shift pairs simultaneously across `l..=iu` with stride `4`.
#[allow(clippy::too_many_arguments)]
pub(super) fn multi_shift_qz_sweep_double<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    l: usize,
    iu: usize,
    pairs: &[ShiftPair<T>],
    block_iter: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let nb = pairs.len();
    let max_win = QZ_LAQZ4_MAX_WIN.min(n);

    let (mut u_left_buf, stack) =
        stack.make_aligned_with::<T>(max_win * max_win, LANE_ALIGN, |_| T::ZERO);
    let (mut u_right_buf, stack) =
        stack.make_aligned_with::<T>(max_win * max_win, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp_buf, gemm_stack) =
        stack.make_aligned_with::<T>(max_win * n, LANE_ALIGN, |_| T::ZERO);

    let mut l_lo = [0usize; QZ_LAQZ4_MAX_WIN];
    let mut l_hi = [0usize; QZ_LAQZ4_MAX_WIN];
    let mut r_lo = [0usize; QZ_LAQZ4_MAX_WIN];
    let mut r_hi = [0usize; QZ_LAQZ4_MAX_WIN];

    // Phase 1: Intro window — introduce all `nb` double-shift bulges at `l` separated by stride `4`.
    let w_lo_intro = l;
    let w_hi_intro = (l + 4 * (nb - 1) + 3).min(iu + 1);
    let w_len_intro = w_hi_intro - w_lo_intro;
    {
        let u_left = &mut u_left_buf[..(w_len_intro * w_len_intro)];
        let u_right = &mut u_right_buf[..(w_len_intro * w_len_intro)];
        init_window_accumulators(
            u_left,
            u_right,
            w_len_intro,
            &mut l_lo,
            &mut l_hi,
            &mut r_lo,
            &mut r_hi,
        );

        let mut any_left = false;
        let mut any_right = false;

        for (b, &pair) in pairs.iter().enumerate() {
            let v_init = compute_double_shift_bulge_from_pair(
                s.as_view(),
                t.as_view(),
                l,
                pair,
                block_iter + b,
            );
            let k_stop = l + 4 * (nb - 1 - b);

            chase_double_bulge_step_local(
                s.reborrow(),
                t.reborrow(),
                u_left,
                u_right,
                &mut l_lo,
                &mut l_hi,
                &mut r_lo,
                &mut r_hi,
                &mut any_left,
                &mut any_right,
                l,
                w_lo_intro,
                w_hi_intro,
                iu,
                Some(v_init),
            );

            for k in (l + 1)..=k_stop {
                chase_double_bulge_step_local(
                    s.reborrow(),
                    t.reborrow(),
                    u_left,
                    u_right,
                    &mut l_lo,
                    &mut l_hi,
                    &mut r_lo,
                    &mut r_hi,
                    &mut any_left,
                    &mut any_right,
                    k,
                    w_lo_intro,
                    w_hi_intro,
                    iu,
                    None,
                );
            }
        }

        flush_chase_window_gemm(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            u_left,
            u_right,
            w_lo_intro,
            w_hi_intro,
            any_left,
            any_right,
            &mut tmp_buf,
            exec,
            gemm_stack,
        )?;
    }

    // Phase 2: Middle windows — advance the entire `nb`-bulge train down the diagonal.
    let train_span = 4 * (nb - 1);
    let mut pos_back = l + 1;
    let mut pos_front = pos_back + train_span;
    let max_step = (max_win - (train_span + 2)).max(1);

    while pos_front < iu {
        let step = max_step.min(iu - pos_front);
        let w_lo = pos_back;
        let w_hi = (pos_front + step + 2).min(iu + 1);
        let w_len = w_hi - w_lo;
        let u_left = &mut u_left_buf[..(w_len * w_len)];
        let u_right = &mut u_right_buf[..(w_len * w_len)];
        init_window_accumulators(
            u_left, u_right, w_len, &mut l_lo, &mut l_hi, &mut r_lo, &mut r_hi,
        );

        let mut any_left = false;
        let mut any_right = false;

        for b in 0..nb {
            let p = pos_back + 4 * (nb - 1 - b);
            for k in p..(p + step) {
                chase_double_bulge_step_local(
                    s.reborrow(),
                    t.reborrow(),
                    u_left,
                    u_right,
                    &mut l_lo,
                    &mut l_hi,
                    &mut r_lo,
                    &mut r_hi,
                    &mut any_left,
                    &mut any_right,
                    k,
                    w_lo,
                    w_hi,
                    iu,
                    None,
                );
            }
        }

        flush_chase_window_gemm(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            u_left,
            u_right,
            w_lo,
            w_hi,
            any_left,
            any_right,
            &mut tmp_buf,
            exec,
            gemm_stack,
        )?;

        pos_back += step;
        pos_front += step;
    }

    // Phase 3: Exit window — chase remaining `nb - 1` bulges off the bottom `iu`.
    let w_lo_exit = pos_back;
    let w_hi_exit = iu + 1;
    let w_len_exit = w_hi_exit - w_lo_exit;
    {
        let u_left = &mut u_left_buf[..(w_len_exit * w_len_exit)];
        let u_right = &mut u_right_buf[..(w_len_exit * w_len_exit)];
        init_window_accumulators(
            u_left, u_right, w_len_exit, &mut l_lo, &mut l_hi, &mut r_lo, &mut r_hi,
        );

        let mut any_left = false;
        let mut any_right = false;

        for b in 1..nb {
            let p = pos_back + 4 * (nb - 1 - b);
            for k in p..iu {
                chase_double_bulge_step_local(
                    s.reborrow(),
                    t.reborrow(),
                    u_left,
                    u_right,
                    &mut l_lo,
                    &mut l_hi,
                    &mut r_lo,
                    &mut r_hi,
                    &mut any_left,
                    &mut any_right,
                    k,
                    w_lo_exit,
                    w_hi_exit,
                    iu,
                    None,
                );
            }
        }

        flush_chase_window_gemm(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            u_left,
            u_right,
            w_lo_exit,
            w_hi_exit,
            any_left,
            any_right,
            &mut tmp_buf,
            exec,
            gemm_stack,
        )?;
    }

    Ok(())
}
