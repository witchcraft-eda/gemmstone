//! Supernodal BLAS-3 complex-symmetric `LDLᵀ` factorization and triangular solve kernels.

use crate::index::SparseIndex;
use gemmstone_core::{
    Accum, Arithmetic, Complex, Conj, ConjTrans, Diag, Executor, KernelPreference, KernelReal,
    KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut, MemStack, OpSide, Side,
    SolveError, checked_div_field,
};
use gemmstone_kernels::{
    GemmBackendPolicy, GemmDispatchOptions, gemm_conj_with_options, panel::axpy_contiguous, trsm,
};

use super::symbolic::{LowerPanelEntry, SnodeTask, SupernodalSymbolic};
use super::{MAX_SUPERNODE_WIDTH, NONE, SUPERNODAL_SOLVE_RHS_BLK, SymbolicComplexSymmetric};

#[inline]
fn gather_lower_panel_value<R: KernelReal>(
    vals: &[Complex<R>],
    entry: &LowerPanelEntry,
) -> Complex<R> {
    let v0 = vals[entry.src_offset];

    if entry.mirror_offset != NONE {
        let v1 = vals[entry.mirror_offset];

        if v0 == v1 {
            v0
        } else {
            let half = R::from_f64(0.5);
            v0.scale(half) + v1.scale(half)
        }
    } else {
        v0
    }
}

#[inline]
fn deterministic_gemm_options(exec: Executor<'_>, allow_intra_par: bool) -> GemmDispatchOptions {
    let backend = match exec.kernel_preference() {
        KernelPreference::Scalar => GemmBackendPolicy::ForceScalar,
        KernelPreference::MatrixUnit => GemmBackendPolicy::ForceSme2,
        KernelPreference::Auto | KernelPreference::Vector => GemmBackendPolicy::ForceVector,
    };

    GemmDispatchOptions {
        backend,
        min_parallel_flops: None,
        max_parallel_lanes: if allow_intra_par { None } else { Some(1) },
    }
}

pub(super) struct SnodeFactorCtx<'a, R: KernelReal, I: SparseIndex> {
    pub(super) vals: &'a [Complex<R>],
    pub(super) symbolic: &'a SymbolicComplexSymmetric<I>,
    pub(super) sn: &'a SupernodalSymbolic,
    pub(super) local_a_scale: &'a [R],
    pub(super) max_entry_abs: R,
    pub(super) pivot_threshold: R,
    pub(super) min_piv: R,
    pub(super) tiny_pivot_tol: R,
    pub(super) sing_eps: R,
}

#[inline]
fn map_sorted_subset(needle: &[usize], haystack: &[usize], offset: usize, out: &mut [usize]) {
    if needle.len() == haystack.len() {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = offset + i;
        }
        return;
    }

    let mut pos = 0usize;
    let use_binary = haystack.len() > needle.len().saturating_mul(8);

    for (dst, &target) in out.iter_mut().zip(needle.iter()) {
        if use_binary {
            let rel = haystack[pos..]
                .binary_search(&target)
                .expect("supernodal inclusion guarantees target in haystack");
            pos += rel;
        } else {
            while haystack[pos] < target {
                pos += 1;
            }
            debug_assert_eq!(haystack[pos], target);
        }

        *dst = offset + pos;
        pos += 1;
    }
}

/// Factor a closed contiguous supernode range `[s_start..s_end)` of static complex-symmetric
/// `L D Lᵀ` (unconjugated!) using BLAS-3 `gemm_conj(..., Conj::No, ..., Conj::No, ...)` and
/// `trsm(..., ConjTrans::Trans, ...)`.
///
/// Returns `Ok(false)` to request dynamic sparse Bunch–Kaufman `1 × 1` / `2 × 2` fallback whenever
/// any diagonal pivot fails `|d_k| > pivot_threshold * col_scale`, `|d_k| > min_pivot_abs`, or
/// produces unstable factor growth.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_snode_csym_range<R: KernelReal, I: SparseIndex>(
    s_start: usize,
    s_end: usize,
    base_s: usize,
    ctx: &SnodeFactorCtx<'_, R, I>,
    d: &mut [Complex<R>],
    snode_vals: &mut [Complex<R>],
    exec: Executor<'_>,
    allow_intra_par: bool,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let sn = ctx.sn;
    let col_base = sn.col_ptrs[base_s];
    let val_base = sn.val_ptrs[base_s];
    let kernel_exec = if allow_intra_par { exec } else { Executor::Seq };
    let gemm_opts = deterministic_gemm_options(kernel_exec, allow_intra_par);

    let (mut rel_map, stack) = stack.make_with::<usize>(sn.max_panel_rows, |_| 0);
    let (mut upd_buf, stack) =
        stack.make_aligned_with::<Complex<R>>(sn.max_upd_elems, LANE_ALIGN, |_| Complex::<R>::ZERO);
    let (mut a1_scaled, kernel_stack) =
        stack.make_aligned_with::<Complex<R>>(sn.max_upd_a1_elems, LANE_ALIGN, |_| {
            Complex::<R>::ZERO
        });

    let growth_cap = KernelScalar::div_fast(R::ONE, R::EPSILON.sqrt());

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
        panel_s.fill(Complex::<R>::ZERO);

        let (prev_d, cur_and_after_d) = d.split_at_mut(c0 - col_base);
        let d_s = &mut cur_and_after_d[..w];

        // 1. Scatter pre-resolved lower-triangle input entries of B = P A Pᵀ into panel_s.
        for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
            panel_s[entry.panel_offset] = gather_lower_panel_value(ctx.vals, entry);
        }

        let mut diag_scale = [R::ZERO; MAX_SUPERNODE_WIDTH];

        for c in 0..w {
            let global_k = c0 + c;
            diag_scale[c] = ctx.local_a_scale[global_k].max(panel_s[c * m + c].abs());
        }

        // 2. Apply left-looking unconjugated BLAS-3 updates `A_s -= L_k * D_k * L_kᵀ`.
        for upd in &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]] {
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
                    *out = KernelScalar::mul_fast(v, dp);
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
                        Conj::No,
                        panel_view.reborrow(),
                        Accum::Add,
                        -Complex::<R>::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for c in 0..w {
                    let diag_val = panel_s[c * m + c];

                    if !diag_val.is_finite() {
                        return Ok(false);
                    }

                    diag_scale[c] = diag_scale[c].max(diag_val.abs());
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
                        Conj::No,
                        upd_view,
                        Accum::Replace,
                        Complex::<R>::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for (i, &r_global) in k_rows[p_start..p_end].iter().enumerate() {
                    rel_map[i] = r_global - c0;
                }

                if r_bot > 0 {
                    map_sorted_subset(
                        &k_rows[p_end..m_k],
                        &s_rows[w..m],
                        w,
                        &mut rel_map[r_top..r_tot],
                    );
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    let upd_diag = src_col[j];
                    let new_diag = dst_col[dst_col_idx] - upd_diag;

                    if !new_diag.is_finite() {
                        return Ok(false);
                    }

                    diag_scale[dst_col_idx] = diag_scale[dst_col_idx].max(upd_diag.abs());
                    dst_col[dst_col_idx] = new_diag;

                    for i in (j + 1)..r_tot {
                        dst_col[rel_map[i]] -= src_col[i];
                    }
                }
            }
        }

        // 3. Factor dense lower-triangular diagonal block L_11 * D_11 * L_11ᵀ in place.
        for j in 0..w {
            let global_k = c0 + j;
            let dj = panel_s[j * m + j];
            let dj_abs = dj.abs();
            let has_lower_coupling =
                ctx.symbolic.l_col_ptrs[global_k + 1] > ctx.symbolic.l_col_ptrs[global_k];

            let mut diag_col_max = R::ZERO;

            for &v in &panel_s[j * m + j + 1..j * m + w] {
                let a = v.abs();

                if a > diag_col_max {
                    diag_col_max = a;
                }
            }

            let unstable_1x1 = !dj_abs.is_finite()
                || dj_abs == R::ZERO
                || dj_abs <= ctx.min_piv
                || dj_abs <= ctx.sing_eps * diag_scale[j]
                || (ctx.pivot_threshold > R::ZERO && dj_abs <= ctx.pivot_threshold * diag_col_max)
                || (has_lower_coupling
                    && dj_abs <= ctx.tiny_pivot_tol * diag_scale[j].max(ctx.max_entry_abs));

            if unstable_1x1 {
                return Ok(false);
            }

            d_s[j] = dj;
            panel_s[j * m + j] = Complex::<R>::ONE;

            for v in &mut panel_s[j * m + j + 1..j * m + w] {
                let l_ij = KernelScalar::div_fast(*v, dj);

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

                if l_col_j == Complex::<R>::ZERO {
                    continue;
                }

                let dst_col = &mut right_cols[c_rel * m..(c_rel + 1) * m];
                // Unconjugated symmetric update: A[r, col] -= L[r, j] * (d_j * L[col, j]).
                let w_c = KernelScalar::mul_fast(l_col_j, dj);
                let upd_diag = KernelScalar::mul_fast(l_col_j, w_c);
                let new_diag = dst_col[col] - upd_diag;

                if !new_diag.is_finite() {
                    return Ok(false);
                }

                diag_scale[col] = diag_scale[col].max(upd_diag.abs());
                dst_col[col] = new_diag;

                if col + 1 < w {
                    let neg_wc = -w_c;
                    axpy_contiguous(neg_wc, &col_j[col + 1..w], &mut dst_col[col + 1..w])?;
                }
            }
        }

        // 4. Solve off-diagonal panel L_21 = A_21 * L_11⁻ᵀ * D_11⁻¹ (unconjugated!) and check
        //    pivot stability against the exact active off-diagonal column scale.
        if h > 0 {
            {
                let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;

                match trsm(
                    OpSide::Right,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::Trans,
                    l11.as_view(),
                    l21,
                    Executor::Seq,
                    kernel_stack,
                ) {
                    Ok(()) => {}
                    Err(SolveError::OutOfRange | SolveError::NonFinite) => return Ok(false),
                    Err(e) => return Err(e),
                }
            }

            // `panel_s[c*m + w .. (c+1)*m]` now holds `W_21[:, c] = L_21[:, c] * d_s[c]`, which is
            // identically the active off-diagonal Schur-complement column before dividing by d_s[c].
            for (c, &dc) in d_s.iter().enumerate() {
                let dc_abs = dc.abs();
                let off_col = &mut panel_s[c * m + w..(c + 1) * m];

                if ctx.pivot_threshold > R::ZERO {
                    let mut off_col_max = R::ZERO;

                    for &v in off_col.iter() {
                        let a = v.abs();

                        if a > off_col_max {
                            off_col_max = a;
                        }
                    }

                    if dc_abs <= ctx.pivot_threshold * off_col_max {
                        return Ok(false);
                    }
                }

                for v in off_col.iter_mut() {
                    if *v == Complex::<R>::ZERO {
                        continue;
                    }

                    let q = KernelScalar::div_fast(*v, dc);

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

#[allow(clippy::too_many_arguments)]
pub(super) fn factor_snode_csym_node<R: KernelReal, I: SparseIndex>(
    node_idx: usize,
    base_s: usize,
    depth: usize,
    ctx: &SnodeFactorCtx<'_, R, I>,
    d: &mut [Complex<R>],
    snode_vals: &mut [Complex<R>],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    match ctx.sn.snode_plan.nodes[node_idx] {
        SnodeTask::Seq { s_start, s_end } => factor_snode_csym_range(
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
                return factor_snode_csym_range(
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
                        factor_snode_csym_node(left, s_start, depth + 1, ctx, d_l, vals_l, el, sl)
                    },
                    |er, sr| {
                        factor_snode_csym_node(right, s_mid, depth + 1, ctx, d_r, vals_r, er, sr)
                    },
                );

                if !res_l? || !res_r? {
                    return Ok(false);
                }
            }

            if s_sep < s_end {
                return factor_snode_csym_range(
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

/// Supernodal forward (`L Z = P B`), complex diagonal (`D Y = Z`), and unconjugated backward
/// (`Lᵀ U = Y`) solve with zero heap allocations.
pub(super) fn solve_supernodal_in_place<R: KernelReal, I: SparseIndex>(
    symbolic: &SymbolicComplexSymmetric<I>,
    sn: &SupernodalSymbolic,
    snode_vals: &[Complex<R>],
    d: &[Complex<R>],
    mut rhs: MatrixViewMut<'_, Complex<R>>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = symbolic.dim();
    let nrhs = rhs.ncols();

    if exec.lanes() > 1 && nrhs > SUPERNODAL_SOLVE_RHS_BLK {
        let per_lane = SymbolicComplexSymmetric::<I>::supernodal_solve_tile_scratch_req::<R>(
            n,
            sn,
            SUPERNODAL_SOLVE_RHS_BLK,
        );

        if stack.can_hold(exec.fission_scratch_req(per_lane)) {
            let ntiles = nrhs.div_ceil(SUPERNODAL_SOLVE_RHS_BLK);
            let mid_col = (ntiles / 2) * SUPERNODAL_SOLVE_RHS_BLK;
            let (left_rhs, right_rhs) = rhs.reborrow().split_at_columns(mid_col)?;
            let (res_l, res_r) = exec.join(
                stack,
                |el, sl| solve_supernodal_in_place(symbolic, sn, snode_vals, d, left_rhs, el, sl),
                |er, sr| solve_supernodal_in_place(symbolic, sn, snode_vals, d, right_rhs, er, sr),
            );
            res_l?;
            return res_r;
        }
    }

    let blk = nrhs.min(SUPERNODAL_SOLVE_RHS_BLK);
    let (mut work, stack) =
        stack.make_aligned_with::<Complex<R>>(n * blk, LANE_ALIGN, |_| Complex::<R>::ZERO);
    let (mut tmp, kernel_stack) =
        stack.make_aligned_with::<Complex<R>>(sn.max_offdiag_rows * blk, LANE_ALIGN, |_| {
            Complex::<R>::ZERO
        });

    let perm = symbolic.perm();
    let num_snodes = sn.num_supernodes();
    let gemm_opts = deterministic_gemm_options(exec, false);

    for col0 in (0..nrhs).step_by(blk) {
        exec.check_cancelled()?;
        let bcols = blk.min(nrhs - col0);
        let work_slice = &mut work[..n * bcols];

        for c in 0..bcols {
            let dst_col = &mut work_slice[c * n..(c + 1) * n];

            for (k, &orig) in perm.iter().enumerate() {
                dst_col[k] = rhs[(orig, col0 + c)];
            }
        }

        // 1. Forward solve: L * Z = P * B.
        for s in 0..num_snodes {
            if s.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let c0 = sn.col_ptrs[s];
            let c1 = sn.col_ptrs[s + 1];
            let w = c1 - c0;
            let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
            let m = s_rows.len();
            let h = m - w;
            let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
            let (l11, l21) = panel_view.split_at_rows(w)?;

            if bcols == 1 {
                let x_s = MatrixViewMut::from_col_major(&mut work_slice[c0..c1], w, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::NoTrans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;

                if h > 0 {
                    let tmp_h = &mut tmp[..h];
                    tmp_h.fill(Complex::<R>::ZERO);

                    for c in 0..w {
                        let xc = work_slice[c0 + c];

                        if xc != Complex::<R>::ZERO {
                            let l21_col = &panel_s[c * m + w..(c + 1) * m];
                            axpy_contiguous(xc, l21_col, tmp_h)?;
                        }
                    }

                    for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                        let updated = work_slice[global_r] - tmp_h[i];

                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        work_slice[global_r] = updated;
                    }
                }
            } else {
                {
                    let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                        .into_slice(c0..c1, 0..bcols)?;
                    trsm(
                        OpSide::Left,
                        Side::Lower,
                        Diag::Unit,
                        ConjTrans::NoTrans,
                        l11,
                        x_s.reborrow(),
                        Executor::Seq,
                        kernel_stack,
                    )?;

                    if h > 0 {
                        let tmp_view =
                            MatrixViewMut::from_col_major(&mut tmp[..h * bcols], h, bcols)?;
                        gemm_conj_with_options(
                            l21,
                            Conj::No,
                            x_s.as_view(),
                            Conj::No,
                            tmp_view,
                            Accum::Replace,
                            Complex::<R>::ONE,
                            Executor::Seq,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                if h > 0 {
                    for c in 0..bcols {
                        let dst_col = &mut work_slice[c * n..(c + 1) * n];
                        let src_col = &tmp[c * h..(c + 1) * h];

                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            let updated = dst_col[global_r] - src_col[i];

                            if !updated.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }

                            dst_col[global_r] = updated;
                        }
                    }
                }
            }
        }

        // 2. Complex diagonal solve: D * Y = Z.
        for c in 0..bcols {
            let col_slice = &mut work_slice[c * n..(c + 1) * n];

            for (j, &dj) in d.iter().enumerate() {
                col_slice[j] = checked_div_field(col_slice[j], dj)?;
            }
        }

        // 3. Unconjugated backward solve: Lᵀ * U = Y.
        for s in (0..num_snodes).rev() {
            if s.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let c0 = sn.col_ptrs[s];
            let c1 = sn.col_ptrs[s + 1];
            let w = c1 - c0;
            let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
            let m = s_rows.len();
            let h = m - w;
            let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
            let (l11, l21) = panel_view.split_at_rows(w)?;

            if bcols == 1 {
                if h > 0 {
                    let tmp_h = &mut tmp[..h];

                    for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                        tmp_h[i] = work_slice[global_r];
                    }

                    for c in 0..w {
                        let l21_col = &panel_s[c * m + w..(c + 1) * m];
                        let mut sum = work_slice[c0 + c];

                        for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                            sum = Arithmetic::mul_add(-lv, tv, sum);
                        }

                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        work_slice[c0 + c] = sum;
                    }
                }

                let x_s = MatrixViewMut::from_col_major(&mut work_slice[c0..c1], w, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::Trans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;
            } else {
                if h > 0 {
                    for c in 0..bcols {
                        let src_col = &work_slice[c * n..(c + 1) * n];
                        let dst_col = &mut tmp[c * h..(c + 1) * h];

                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            dst_col[i] = src_col[global_r];
                        }
                    }
                }

                let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                    .into_slice(c0..c1, 0..bcols)?;

                if h > 0 {
                    let tmp_view = MatrixView::from_col_major(&tmp[..h * bcols], h, bcols)?;
                    gemm_conj_with_options(
                        l21.transpose(),
                        Conj::No,
                        tmp_view,
                        Conj::No,
                        x_s.reborrow(),
                        Accum::Add,
                        -Complex::<R>::ONE,
                        Executor::Seq,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    for c in 0..bcols {
                        for r in 0..w {
                            if !x_s[(r, c)].is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }

                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::Trans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;
            }
        }

        for c in 0..bcols {
            let src_col = &work_slice[c * n..(c + 1) * n];

            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col0 + c)] = src_col[k];
            }
        }
    }

    Ok(())
}
