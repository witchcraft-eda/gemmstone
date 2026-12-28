//! BLAS-3 left-looking supernodal Cholesky (`L Lᴴ`) and static `L D Lᴴ` factorization kernels.

use super::deterministic_gemm_options;
use crate::cholesky::symbolic::{
    LowerPanelEntry, MAX_SUPERNODE_WIDTH, NONE, SnodeTask, SupernodalSymbolic, SymbolicCholesky,
};
use crate::index::SparseIndex;
use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Diag, Elementary, Executor, Float, KernelPreference,
    KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut, MemStack, One, OpSide, Side,
    SolveError, Zero,
};
use gemmstone_kernels::{
    GemmBackendPolicy, GemmDispatchOptions, HerkTrans, gemm_conj_with_options, herk_with_options,
    panel::axpy_contiguous, potrf, trsm_validated_with_options,
};

#[inline(always)]
fn gather_lower_entry_value<T: KernelScalar>(vals: &[T], entry: &LowerPanelEntry) -> T {
    let raw = vals[entry.src_offset];

    if T::IS_REAL {
        if entry.mirror_offset != NONE {
            let m = vals[entry.mirror_offset];

            if raw == m {
                raw
            } else {
                let half = T::Real::from_f64(0.5);
                raw.scale(half) + m.scale(half)
            }
        } else {
            raw
        }
    } else {
        let v0 = if entry.conj { raw.conj() } else { raw };

        let b_upper = if entry.mirror_offset != NONE {
            let m_conj = vals[entry.mirror_offset].conj();
            if v0 == m_conj {
                v0
            } else {
                let half = T::Real::from_f64(0.5);
                v0.scale(half) + m_conj.scale(half)
            }
        } else {
            v0
        };

        if entry.is_diag {
            b_upper
        } else {
            b_upper.conj()
        }
    }
}

#[inline(always)]
fn safe_inv_real<R: gemmstone_core::KernelReal>(d: R) -> R {
    let inv = KernelScalar::div_fast(R::ONE, d);

    if !inv.is_finite() || inv == R::ZERO {
        return R::ZERO;
    }

    let min_norm = R::MIN_POSITIVE * R::from_f64(1024.0);

    if d.abs() >= min_norm && inv.abs() >= min_norm {
        inv
    } else {
        R::ZERO
    }
}

/// Deterministic shape-gated backend promotion: promotes `Auto` (mapped to `ForceVector`) to
/// `ForceSme2` on dense tiles (`m >= 16, n >= 8, k >= 16, m*n*k >= 8_192`) matching the native
/// `f64` SME2 microkernel's minimum dimensions where SME2 amortizes streaming-mode entry cleanly,
/// preserving `0 ULP` `Seq == Par` parity.
#[inline]
fn deterministic_gemm_options_for_shape(
    exec: Executor<'_>,
    base: GemmDispatchOptions,
    m: usize,
    n: usize,
    k: usize,
) -> GemmDispatchOptions {
    if exec.kernel_preference() == KernelPreference::Auto
        && m >= 16
        && n >= 8
        && k >= 16
        && m.saturating_mul(n).saturating_mul(k) >= 8_192
    {
        GemmDispatchOptions {
            backend: GemmBackendPolicy::ForceSme2,
            ..base
        }
    } else {
        base
    }
}

/// Shared read-only context passed across supernodal factorization tasks and parallel subtrees.
pub(super) struct SnodeFactorCtx<'a, T: KernelScalar, I: SparseIndex> {
    pub(super) vals: &'a [T],
    pub(super) symbolic: &'a SymbolicCholesky<I>,
    pub(super) sn: &'a SupernodalSymbolic,
    pub(super) local_a_scale: &'a [T::Real],
    pub(super) eps_imag_scale: T::Real,
    pub(super) max_diag_abs: T::Real,
    pub(super) tiny_pivot_tol: T::Real,
}

/// Extract CSC `l_diag` (for Cholesky) and strict-lower `l_values` from packed supernode panels
/// with zero heap allocations.
pub(super) fn extract_csc_from_supernodes_raw<T: KernelScalar, I: SparseIndex>(
    l_ptrs: &[usize],
    l_rows: &[I],
    sn: &SupernodalSymbolic,
    snode_vals: &[T],
    mut l_diag: Option<&mut [T::Real]>,
    l_values: &mut [T],
) {
    let num_snodes = sn.num_supernodes();

    for s in 0..num_snodes {
        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];

        for c in 0..w {
            let col = c0 + c;
            let col_slice = &panel_s[c * m..(c + 1) * m];

            if let Some(diag) = l_diag.as_deref_mut() {
                diag[col] = col_slice[c].real();
            }

            let l_start = l_ptrs[col];
            let l_end = l_ptrs[col + 1];
            let nnz_col = l_end - l_start;
            if nnz_col == 0 {
                continue;
            }

            if nnz_col == m - c - 1 {
                l_values[l_start..l_end].copy_from_slice(&col_slice[c + 1..m]);
            } else {
                let mut r_pos = c + 1;
                for pos in l_start..l_end {
                    let target_r = l_rows[pos].to_usize();
                    while s_rows[r_pos] < target_r {
                        r_pos += 1;
                    }
                    debug_assert_eq!(s_rows[r_pos], target_r);
                    l_values[pos] = col_slice[r_pos];
                    r_pos += 1;
                }
            }
        }
    }
}

/// Factor a closed contiguous supernode range `[s_start..s_end)` of `SparseCholesky` via BLAS-3
/// left-looking `herk` + `gemm_conj` + `potrf` + `trsm` with zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_snode_chol_range<T: KernelScalar, I: SparseIndex>(
    s_start: usize,
    s_end: usize,
    base_s: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    snode_vals: &mut [T],
    snode_inv_diag: &mut [T::Real],
    exec: Executor<'_>,
    allow_intra_par: bool,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let sn = ctx.sn;
    let n = ctx.symbolic.nrows();
    let col_base = sn.col_ptrs[base_s];
    let val_base = sn.val_ptrs[base_s];
    let kernel_exec = if allow_intra_par { exec } else { Executor::Seq };
    let gemm_opts = deterministic_gemm_options(kernel_exec, allow_intra_par);

    let (mut row_map, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut rel_map, stack) = stack.make_with::<usize>(sn.max_panel_rows, |_| 0);
    let (mut upd_buf, kernel_stack) =
        stack.make_aligned_with::<T>(sn.max_upd_elems, LANE_ALIGN, |_| T::ZERO);

    for s in s_start..s_end {
        if s.is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let h = m - w;

        let panel_start = sn.val_ptrs[s] - val_base;
        let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];
        let (prev_vals, cur_and_after) = snode_vals.split_at_mut(panel_start);
        let panel_s = &mut cur_and_after[..panel_len];
        panel_s.fill(T::ZERO);

        // 1. Scatter pre-resolved lower-triangle input entries of B = P A P^T into panel_s.
        for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
            panel_s[entry.panel_offset] = gather_lower_entry_value(ctx.vals, entry);
        }

        for c in 0..w {
            let global_k = c0 + c;
            let b_kk = panel_s[c * m + c];
            let b_re = b_kk.real();
            if b_re <= T::Real::ZERO {
                return Err(SolveError::not_positive_definite(
                    ctx.symbolic.perm()[global_k],
                ));
            }
            if b_kk.imag() != T::Real::ZERO {
                let local_scale = ctx.local_a_scale[global_k].max(b_re);
                let imag_tol = ctx.eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }
            panel_s[c * m + c] = T::from_real(b_re);
        }

        // Populate O(1) CHOLMOD-style row map for off-diagonal rows of supernode `s`.
        let upds = &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]];
        if !upds.is_empty() && h > 0 {
            for (i, &r) in s_rows[w..m].iter().enumerate() {
                row_map[r] = w + i;
            }
        }

        // 2. Apply left-looking Hermitian rank-k updates from all descendant supernodes k < s.
        for upd in upds {
            let k = upd.src_snode;
            let w_k = sn.col_ptrs[k + 1] - sn.col_ptrs[k];
            let k_rows = &sn.rows[sn.row_ptrs[k]..sn.row_ptrs[k + 1]];
            let m_k = k_rows.len();
            let p_start = upd.p_start;
            let p_end = upd.p_end;
            let r_top = p_end - p_start;
            let r_bot = m_k - p_end;
            let r_tot = m_k - p_start;

            let k_start = sn.val_ptrs[k] - val_base;
            let k_end = sn.val_ptrs[k + 1] - val_base;
            let panel_k = &prev_vals[k_start..k_end];

            // Fast path for single-column updates (`r_top == 1`): bypass BLAS-3 dispatch/packing.
            if r_top == 1 {
                let dst_col_idx = k_rows[p_start] - c0;
                let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];

                let mut diag_sum = T::Real::ZERO;
                if T::IS_REAL {
                    for p in 0..w_k {
                        let v = panel_k[p * m_k + p_start].real();
                        diag_sum = Arithmetic::mul_add(v, v, diag_sum);
                    }
                } else {
                    for p in 0..w_k {
                        let v = panel_k[p * m_k + p_start];
                        diag_sum += v.abs_sq();
                    }
                }
                dst_col[dst_col_idx] = T::from_real(dst_col[dst_col_idx].real() - diag_sum);

                if r_bot > 0 {
                    if r_bot == h {
                        let dst_tail = &mut dst_col[w..m];
                        for p in 0..w_k {
                            let a1 = panel_k[p * m_k + p_start];
                            if a1 != T::ZERO {
                                let src_tail = &panel_k[p * m_k + p_end..(p + 1) * m_k];
                                axpy_contiguous(-a1.conj(), src_tail, dst_tail)?;
                            }
                        }
                    } else if w_k == 1 {
                        let a1 = panel_k[p_start];
                        if a1 != T::ZERO {
                            let neg_a1_conj = -a1.conj();
                            let src_tail = &panel_k[p_end..m_k];
                            for (&r_global, &v) in k_rows[p_end..m_k].iter().zip(src_tail.iter()) {
                                let dst_r = row_map[r_global];
                                dst_col[dst_r] =
                                    Arithmetic::mul_add(neg_a1_conj, v, dst_col[dst_r]);
                            }
                        }
                    } else {
                        let upd_tail = &mut upd_buf[..r_bot];
                        upd_tail.fill(T::ZERO);
                        for p in 0..w_k {
                            let a1 = panel_k[p * m_k + p_start];
                            if a1 != T::ZERO {
                                let src_tail = &panel_k[p * m_k + p_end..(p + 1) * m_k];
                                axpy_contiguous(a1.conj(), src_tail, upd_tail)?;
                            }
                        }
                        for (&r_global, &v) in k_rows[p_end..m_k].iter().zip(upd_tail.iter()) {
                            dst_col[row_map[r_global]] -= v;
                        }
                    }
                }

                continue;
            }

            let lk_view = MatrixView::from_col_major(panel_k, m_k, w_k)?;
            let a1 = lk_view.slice(p_start..p_end, 0..w_k)?;

            if r_top == w {
                if w <= 24 && r_bot > 0 && r_bot == h {
                    let a_all = lk_view.slice(p_start..m_k, 0..w_k)?;
                    let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                    let opts_u =
                        deterministic_gemm_options_for_shape(kernel_exec, gemm_opts, r_tot, w, w_k);
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1.transpose(),
                        Conj::Yes,
                        panel_view,
                        Accum::Add,
                        -T::ONE,
                        kernel_exec,
                        opts_u,
                        kernel_stack,
                    )?;
                } else {
                    {
                        let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                        let (mut l11, mut l21) = panel_view.split_at_rows(w)?;

                        let opts_h =
                            deterministic_gemm_options_for_shape(kernel_exec, gemm_opts, w, w, w_k);
                        herk_with_options(
                            Side::Lower,
                            HerkTrans::NoTrans,
                            a1,
                            l11.reborrow(),
                            Accum::Add,
                            -T::Real::ONE,
                            kernel_exec,
                            opts_h,
                            kernel_stack,
                        )?;

                        if r_bot > 0 && r_bot == h {
                            let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                            let opts_u = deterministic_gemm_options_for_shape(
                                kernel_exec,
                                gemm_opts,
                                r_bot,
                                w,
                                w_k,
                            );
                            gemm_conj_with_options(
                                a2,
                                Conj::No,
                                a1.transpose(),
                                Conj::Yes,
                                l21.reborrow(),
                                Accum::Add,
                                -T::ONE,
                                kernel_exec,
                                opts_u,
                                kernel_stack,
                            )?;
                        }
                    }

                    if r_bot > 0 && r_bot < h {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        let upd_bot_len = r_bot * w;
                        let upd_bot_view =
                            MatrixViewMut::from_col_major(&mut upd_buf[..upd_bot_len], r_bot, w)?;
                        let opts_u = deterministic_gemm_options_for_shape(
                            kernel_exec,
                            gemm_opts,
                            r_bot,
                            w,
                            w_k,
                        );
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            upd_bot_view,
                            Accum::Replace,
                            T::ONE,
                            kernel_exec,
                            opts_u,
                            kernel_stack,
                        )?;

                        for (dst, &r_global) in
                            rel_map[..r_bot].iter_mut().zip(k_rows[p_end..m_k].iter())
                        {
                            *dst = row_map[r_global];
                        }

                        for j in 0..w {
                            let dst_col = &mut panel_s[j * m..(j + 1) * m];
                            let src_col = &upd_buf[j * r_bot..(j + 1) * r_bot];
                            let (r_chunks, r_rem) = rel_map[..r_bot].as_chunks::<4>();
                            let (v_chunks, v_rem) = src_col.as_chunks::<4>();

                            for (&[r0, r1, r2, r3], &[v0, v1, v2, v3]) in
                                r_chunks.iter().zip(v_chunks.iter())
                            {
                                dst_col[r0] -= v0;
                                dst_col[r1] -= v1;
                                dst_col[r2] -= v2;
                                dst_col[r3] -= v3;
                            }

                            for (&dst_r, &v) in r_rem.iter().zip(v_rem.iter()) {
                                dst_col[dst_r] -= v;
                            }
                        }
                    }
                }
            } else {
                let upd_len = r_tot * r_top;
                if r_top <= 32 && (r_bot > 0 || r_top >= 8) {
                    let a_all = lk_view.slice(p_start..m_k, 0..w_k)?;
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    let opts_u = deterministic_gemm_options_for_shape(
                        kernel_exec,
                        gemm_opts,
                        r_tot,
                        r_top,
                        w_k,
                    );
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1.transpose(),
                        Conj::Yes,
                        upd_view,
                        Accum::Replace,
                        T::ONE,
                        kernel_exec,
                        opts_u,
                        kernel_stack,
                    )?;
                } else {
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    let (mut upd_top, mut upd_bot) = upd_view.split_at_rows(r_top)?;

                    let opts_h = deterministic_gemm_options_for_shape(
                        kernel_exec,
                        gemm_opts,
                        r_top,
                        r_top,
                        w_k,
                    );
                    herk_with_options(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        a1,
                        upd_top.reborrow(),
                        Accum::Replace,
                        T::Real::ONE,
                        kernel_exec,
                        opts_h,
                        kernel_stack,
                    )?;

                    if r_bot > 0 {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        let opts_u = deterministic_gemm_options_for_shape(
                            kernel_exec,
                            gemm_opts,
                            r_bot,
                            r_top,
                            w_k,
                        );
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            upd_bot.reborrow(),
                            Accum::Replace,
                            T::ONE,
                            kernel_exec,
                            opts_u,
                            kernel_stack,
                        )?;
                    }
                }

                for (dst, &r_global) in rel_map[..r_top]
                    .iter_mut()
                    .zip(k_rows[p_start..p_end].iter())
                {
                    *dst = r_global - c0;
                }
                if r_bot > 0 {
                    for (dst, &r_global) in rel_map[r_top..r_tot]
                        .iter_mut()
                        .zip(k_rows[p_end..m_k].iter())
                    {
                        *dst = row_map[r_global];
                    }
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    dst_col[dst_col_idx] =
                        T::from_real(dst_col[dst_col_idx].real() - src_col[j].real());

                    let (r_chunks, r_rem) = rel_map[(j + 1)..r_tot].as_chunks::<4>();
                    let (v_chunks, v_rem) = src_col[(j + 1)..r_tot].as_chunks::<4>();

                    for (&[r0, r1, r2, r3], &[v0, v1, v2, v3]) in
                        r_chunks.iter().zip(v_chunks.iter())
                    {
                        dst_col[r0] -= v0;
                        dst_col[r1] -= v1;
                        dst_col[r2] -= v2;
                        dst_col[r3] -= v3;
                    }

                    for (&dst_r, &v) in r_rem.iter().zip(v_rem.iter()) {
                        dst_col[dst_r] -= v;
                    }
                }
            }
        }

        // 3. Factor diagonal panel L_11 with potrf and solve off-diagonal panel L_21 with trsm.
        let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
        let (mut l11, l21) = panel_view.split_at_rows(w)?;

        let opts_p = deterministic_gemm_options_for_shape(exec, gemm_opts, w, w, w);
        potrf::factor_in_place_with_options(
            l11.reborrow(),
            Side::Lower,
            potrf::HermitianDiagPolicy::ProjectReal,
            Executor::Seq,
            opts_p,
            kernel_stack,
        )
        .map_err(|e| e.map_pivot(|local_i| ctx.symbolic.perm()[c0 + local_i]))?;

        if h > 0 {
            let opts_t = deterministic_gemm_options_for_shape(exec, gemm_opts, h, w, w);
            trsm_validated_with_options(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                l11.as_view(),
                l21,
                Executor::Seq,
                opts_t,
                kernel_stack,
            )?;
        }

        let inv_dst = &mut snode_inv_diag[c0 - col_base..c1 - col_base];
        for c in 0..w {
            inv_dst[c] = safe_inv_real(panel_s[c * m + c].real());
        }
    }

    Ok(())
}

/// Recursively execute the supernode parallel fork-join plan for `SparseCholesky`.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_snode_chol_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_s: usize,
    depth: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    snode_vals: &mut [T],
    snode_inv_diag: &mut [T::Real],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    match ctx.sn.snode_plan.nodes[node_idx] {
        SnodeTask::Seq { s_start, s_end } => factor_snode_chol_range(
            s_start,
            s_end,
            base_s,
            ctx,
            snode_vals,
            snode_inv_diag,
            exec,
            depth == 0,
            stack,
        ),
        SnodeTask::Fork {
            left,
            right,
            s_start,
            s_mid,
            s_sep,
            s_end,
        } => {
            if exec.lanes() <= 1 {
                return factor_snode_chol_range(
                    s_start,
                    s_end,
                    base_s,
                    ctx,
                    snode_vals,
                    snode_inv_diag,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            debug_assert_eq!(s_start, base_s);
            let col_base = ctx.sn.col_ptrs[s_start];
            let col_mid = ctx.sn.col_ptrs[s_mid] - col_base;
            let col_sep = ctx.sn.col_ptrs[s_sep] - col_base;
            let val_base = ctx.sn.val_ptrs[s_start];
            let val_mid = ctx.sn.val_ptrs[s_mid] - val_base;
            let val_sep = ctx.sn.val_ptrs[s_sep] - val_base;

            {
                let (inv_l, inv_rem) = snode_inv_diag.split_at_mut(col_mid);
                let (inv_r, _) = inv_rem.split_at_mut(col_sep - col_mid);
                let (vals_l, rem) = snode_vals.split_at_mut(val_mid);
                let (vals_r, _) = rem.split_at_mut(val_sep - val_mid);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| {
                        factor_snode_chol_node(left, s_start, depth + 1, ctx, vals_l, inv_l, el, sl)
                    },
                    |er, sr| {
                        factor_snode_chol_node(right, s_mid, depth + 1, ctx, vals_r, inv_r, er, sr)
                    },
                );
                res_l?;
                res_r?;
            }

            if s_sep < s_end {
                factor_snode_chol_range(
                    s_sep,
                    s_end,
                    base_s,
                    ctx,
                    snode_vals,
                    snode_inv_diag,
                    exec,
                    depth == 0,
                    stack,
                )?;
            }

            Ok(())
        }
    }
}

/// Factor a closed contiguous supernode range `[s_start..s_end)` of static `SparseLdlt`
/// (`L D L^H` with `1 × 1` real pivots), returning `Ok(false)` to request dynamic `2 × 2`
/// Bunch–Kaufman fallback if any pivot is zero, tiny, or produces unstable growth.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_snode_ldlt_range<T: KernelScalar, I: SparseIndex>(
    s_start: usize,
    s_end: usize,
    base_s: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    d: &mut [T::Real],
    snode_vals: &mut [T],
    exec: Executor<'_>,
    allow_intra_par: bool,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let sn = ctx.sn;
    let n = ctx.symbolic.nrows();
    let col_base = sn.col_ptrs[base_s];
    let val_base = sn.val_ptrs[base_s];
    let kernel_exec = if allow_intra_par { exec } else { Executor::Seq };
    let gemm_opts = deterministic_gemm_options(kernel_exec, allow_intra_par);

    let (mut row_map, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut rel_map, stack) = stack.make_with::<usize>(sn.max_panel_rows, |_| 0);
    let (mut upd_buf, stack) =
        stack.make_aligned_with::<T>(sn.max_upd_elems, LANE_ALIGN, |_| T::ZERO);
    let (mut a1_scaled, kernel_stack) =
        stack.make_aligned_with::<T>(sn.max_upd_a1_elems, LANE_ALIGN, |_| T::ZERO);

    let inv_sqrt_eps = KernelScalar::div_fast(T::Real::ONE, T::Real::EPSILON.sqrt());
    let indef_growth_limit = inv_sqrt_eps.min(T::Real::from_f64(1e4));
    let general_growth_limit = inv_sqrt_eps;

    for s in s_start..s_end {
        if s.is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let h = m - w;

        let panel_start = sn.val_ptrs[s] - val_base;
        let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];
        let (prev_vals, cur_and_after) = snode_vals.split_at_mut(panel_start);
        let panel_s = &mut cur_and_after[..panel_len];
        panel_s.fill(T::ZERO);

        let (prev_d, cur_and_after_d) = d.split_at_mut(c0 - col_base);
        let d_s = &mut cur_and_after_d[..w];

        // 1. Scatter pre-resolved lower-triangle input entries and validate diagonal Hermiticity.
        for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
            panel_s[entry.panel_offset] = gather_lower_entry_value(ctx.vals, entry);
        }

        let mut diag_scale = [T::Real::ZERO; MAX_SUPERNODE_WIDTH];
        for c in 0..w {
            let global_k = c0 + c;
            let b_kk = panel_s[c * m + c];
            let b_re_abs = b_kk.real().abs();
            if b_kk.imag() != T::Real::ZERO {
                let local_scale = ctx.local_a_scale[global_k].max(b_re_abs);
                let imag_tol = ctx.eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }
            panel_s[c * m + c] = T::from_real(b_kk.real());
            diag_scale[c] = ctx.max_diag_abs.max(b_re_abs);
        }

        // Populate O(1) CHOLMOD-style row map for off-diagonal rows of supernode `s`.
        let upds = &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]];
        if !upds.is_empty() && h > 0 {
            for (i, &r) in s_rows[w..m].iter().enumerate() {
                row_map[r] = w + i;
            }
        }

        // 2. Apply left-looking indefinite-safe BLAS-3 updates `A_s -= L_k * D_k * L_k^H`.
        for upd in upds {
            let k = upd.src_snode;
            let k_c0 = sn.col_ptrs[k];
            let w_k = sn.col_ptrs[k + 1] - k_c0;
            let k_rows = &sn.rows[sn.row_ptrs[k]..sn.row_ptrs[k + 1]];
            let m_k = k_rows.len();
            let p_start = upd.p_start;
            let p_end = upd.p_end;
            let r_top = p_end - p_start;
            let r_bot = m_k - p_end;
            let r_tot = m_k - p_start;

            let panel_k = &prev_vals[sn.val_ptrs[k] - val_base..sn.val_ptrs[k + 1] - val_base];
            let d_k = &prev_d[k_c0 - col_base..k_c0 + w_k - col_base];

            let a1_len = r_top * w_k;
            for p in 0..w_k {
                let dp = d_k[p];
                let src = &panel_k[p * m_k + p_start..p * m_k + p_end];
                let dst = &mut a1_scaled[p * r_top..(p + 1) * r_top];
                for (out, &v) in dst.iter_mut().zip(src.iter()) {
                    *out = v.scale(dp);
                }
            }

            let lk_view = MatrixView::from_col_major(panel_k, m_k, w_k)?;
            let a_all = lk_view.slice(p_start..m_k, 0..w_k)?;
            let a1_sc_view = MatrixView::from_col_major(&a1_scaled[..a1_len], r_top, w_k)?;

            if r_top == w && r_tot == m {
                {
                    let mut panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1_sc_view.transpose(),
                        Conj::Yes,
                        panel_view.reborrow(),
                        Accum::Add,
                        -T::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for c in 0..w {
                    let diag_re = panel_s[c * m + c].real();
                    if !diag_re.is_finite() {
                        return Ok(false);
                    }
                    diag_scale[c] = diag_scale[c].max(diag_re.abs());
                    panel_s[c * m + c] = T::from_real(diag_re);
                }
            } else {
                let upd_len = r_tot * r_top;
                {
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1_sc_view.transpose(),
                        Conj::Yes,
                        upd_view,
                        Accum::Replace,
                        T::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for (dst, &r_global) in rel_map[..r_top]
                    .iter_mut()
                    .zip(k_rows[p_start..p_end].iter())
                {
                    *dst = r_global - c0;
                }
                if r_bot > 0 {
                    for (dst, &r_global) in rel_map[r_top..r_tot]
                        .iter_mut()
                        .zip(k_rows[p_end..m_k].iter())
                    {
                        *dst = row_map[r_global];
                    }
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    let upd_re = src_col[j].real();
                    let new_diag = dst_col[dst_col_idx].real() - upd_re;
                    if !new_diag.is_finite() {
                        return Ok(false);
                    }
                    diag_scale[dst_col_idx] = diag_scale[dst_col_idx].max(upd_re.abs());
                    dst_col[dst_col_idx] = T::from_real(new_diag);

                    for i in (j + 1)..r_tot {
                        dst_col[rel_map[i]] -= src_col[i];
                    }
                }
            }
        }

        // 3. Factor diagonal block L_11 * D_11 * L_11^H in place.
        for j in 0..w {
            let global_k = c0 + j;
            let dj = panel_s[j * m + j].real();
            let has_lower_coupling =
                ctx.symbolic.l_col_ptrs[global_k + 1] > ctx.symbolic.l_col_ptrs[global_k];

            let unstable_1x1 = !dj.is_finite()
                || dj == T::Real::ZERO
                || (has_lower_coupling && dj.abs() <= ctx.tiny_pivot_tol * diag_scale[j]);
            if unstable_1x1 {
                return Ok(false);
            }

            d_s[j] = dj;
            panel_s[j * m + j] = T::ONE;

            let dj_t = T::from_real(dj);
            let growth_cap = if dj < T::Real::ZERO {
                indef_growth_limit
            } else {
                general_growth_limit
            };

            for v in &mut panel_s[j * m + j + 1..j * m + w] {
                let l_ij = KernelScalar::div_fast(*v, dj_t);
                if !l_ij.is_finite() || l_ij.abs() > growth_cap {
                    return Ok(false);
                }
                *v = l_ij;
            }

            let (left_cols, right_cols) = panel_s.split_at_mut((j + 1) * m);
            let col_j = &left_cols[j * m..(j + 1) * m];

            for c_rel in 0..(w - j - 1) {
                let col = j + 1 + c_rel;
                let l_col_j = col_j[col];
                if l_col_j == T::ZERO {
                    continue;
                }

                let dst_col = &mut right_cols[c_rel * m..(c_rel + 1) * m];
                let upd_re = dj * l_col_j.abs_sq();
                let new_diag = dst_col[col].real() - upd_re;
                if !new_diag.is_finite() {
                    return Ok(false);
                }
                diag_scale[col] = diag_scale[col].max(upd_re.abs());
                dst_col[col] = T::from_real(new_diag);

                if col + 1 < w {
                    let neg_w_conj = -(l_col_j.scale(dj)).conj();
                    axpy_contiguous(neg_w_conj, &col_j[col + 1..w], &mut dst_col[col + 1..w])?;
                }
            }
        }

        // 4. Solve off-diagonal panel L_21 * D_11 * L_11^H = A_21 via trsm + D_11^{-1}.
        if h > 0 {
            {
                let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;
                match trsm_validated_with_options(
                    OpSide::Right,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::ConjTrans,
                    l11.as_view(),
                    l21,
                    Executor::Seq,
                    gemm_opts,
                    kernel_stack,
                ) {
                    Ok(()) => {}
                    Err(SolveError::OutOfRange | SolveError::NonFinite) => return Ok(false),
                    Err(e) => return Err(e),
                }
            }

            for (c, &dc) in d_s.iter().enumerate() {
                let dc_t = T::from_real(dc);
                let growth_cap = if dc < T::Real::ZERO {
                    indef_growth_limit
                } else {
                    general_growth_limit
                };
                let off_col = &mut panel_s[c * m + w..(c + 1) * m];
                for v in off_col.iter_mut() {
                    if *v == T::ZERO {
                        continue;
                    }
                    let q = KernelScalar::div_fast(*v, dc_t);
                    if !q.is_finite() || q.abs() > growth_cap {
                        return Ok(false);
                    }
                    *v = q;
                }
            }
        }
    }

    Ok(true)
}

/// Recursively execute the supernode parallel fork-join plan for static `SparseLdlt`.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_snode_ldlt_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_s: usize,
    depth: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    d: &mut [T::Real],
    snode_vals: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    match ctx.sn.snode_plan.nodes[node_idx] {
        SnodeTask::Seq { s_start, s_end } => factor_snode_ldlt_range(
            s_start,
            s_end,
            base_s,
            ctx,
            d,
            snode_vals,
            exec,
            depth == 0,
            stack,
        ),
        SnodeTask::Fork {
            left,
            right,
            s_start,
            s_mid,
            s_sep,
            s_end,
        } => {
            if exec.lanes() <= 1 {
                return factor_snode_ldlt_range(
                    s_start,
                    s_end,
                    base_s,
                    ctx,
                    d,
                    snode_vals,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            debug_assert_eq!(s_start, base_s);
            let col_base = ctx.sn.col_ptrs[s_start];
            let col_mid = ctx.sn.col_ptrs[s_mid] - col_base;
            let col_sep = ctx.sn.col_ptrs[s_sep] - col_base;

            let val_base = ctx.sn.val_ptrs[s_start];
            let val_mid = ctx.sn.val_ptrs[s_mid] - val_base;
            let val_sep = ctx.sn.val_ptrs[s_sep] - val_base;

            {
                let (d_l, d_rem) = d.split_at_mut(col_mid);
                let (d_r, _) = d_rem.split_at_mut(col_sep - col_mid);

                let (vals_l, v_rem) = snode_vals.split_at_mut(val_mid);
                let (vals_r, _) = v_rem.split_at_mut(val_sep - val_mid);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| {
                        factor_snode_ldlt_node(left, s_start, depth + 1, ctx, d_l, vals_l, el, sl)
                    },
                    |er, sr| {
                        factor_snode_ldlt_node(right, s_mid, depth + 1, ctx, d_r, vals_r, er, sr)
                    },
                );
                let ok_l = res_l?;
                let ok_r = res_r?;
                if !ok_l || !ok_r {
                    return Ok(false);
                }
            }

            if s_sep < s_end {
                return factor_snode_ldlt_range(
                    s_sep,
                    s_end,
                    base_s,
                    ctx,
                    d,
                    snode_vals,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            Ok(true)
        }
    }
}
