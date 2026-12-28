//! Task-DAG parallel intra-block multifrontal / elimination-tree sparse LU factorization
//! and zero-allocation parallel refactorization for large single BTF diagonal blocks.

use crate::index::SparseIndex;
use crate::lu::NumericLuOptions;
use crate::lu::symbolic::{LuEtreeParallelPlan, LuEtreeTask, MAX_SUPERNODE_PANEL};
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, SolveError, StackReq,
    Zero,
};

use super::supernodal::solve_unit_lower_tile;
use super::tape::{RefactorPanelPlan, RefactorUpdateStep, SupernodePanel, gemm_l21_u_tile};
use super::{
    BlockFactor, UNPIVOTED, div_with_inv, fast_mag, fast_mag_in_range, fast_tol,
    safe_inv_diag_from, sort_sparse_lane,
};

/// Factor columns accumulated by a closed elimination-tree subtree `[col_start..col_end)`.
struct SubtreeLu<T: KernelScalar, I: SparseIndex> {
    col_start: usize,
    col_end: usize,
    l_ptrs: Vec<usize>,
    l_indices: Vec<I>,
    l_values: Vec<T>,
    u_ptrs: Vec<usize>,
    u_indices: Vec<I>,
    u_values: Vec<T>,
    snodes: Vec<SupernodePanel<T>>,
    col_to_snode: Vec<usize>,
}

impl<T: KernelScalar, I: SparseIndex> SubtreeLu<T, I> {
    fn with_capacity(col_start: usize, col_cap: usize, nnz_est: usize) -> Self {
        let mut l_ptrs = Vec::with_capacity(col_cap + 1);
        l_ptrs.push(0);

        let mut u_ptrs = Vec::with_capacity(col_cap + 1);
        u_ptrs.push(0);

        Self {
            col_start,
            col_end: col_start,
            l_ptrs,
            l_indices: Vec::with_capacity(nnz_est),
            l_values: Vec::with_capacity(nnz_est),
            u_ptrs,
            u_indices: Vec::with_capacity(nnz_est),
            u_values: Vec::with_capacity(nnz_est),
            snodes: Vec::new(),
            col_to_snode: Vec::with_capacity(col_cap),
        }
    }
}

enum SubtreeOutcome<T: KernelScalar, I: SparseIndex> {
    Factored(Box<SubtreeLu<T, I>>),
    NeedsFullPivoting,
}

/// Shared read-only context passed down parallel elimination-tree factor tasks.
struct LuEtreeCtx<'a, T: KernelScalar, I: SparseIndex> {
    n: usize,
    col_ptrs: &'a [usize],
    local_rows: &'a [I],
    src_indices: &'a [usize],
    supernodes: &'a [(usize, usize)],
    etree_plan: &'a LuEtreeParallelPlan,
    mat_values: &'a [T],
    piv_tol: T::Real,
    min_piv: T::Real,
}

#[inline(always)]
fn inv_row_perm_at(r: usize, base_start: usize, base_end: usize, inv_slice: &[usize]) -> usize {
    if r >= base_start && r < base_end {
        inv_slice[r - base_start]
    } else {
        UNPIVOTED
    }
}

fn merge_subtree_lu<T: KernelScalar, I: SparseIndex>(
    mut left: SubtreeLu<T, I>,
    right: SubtreeLu<T, I>,
    target_end: usize,
) -> SubtreeLu<T, I> {
    debug_assert_eq!(left.col_end, right.col_start);

    let l_base = left.l_indices.len();
    let u_base = left.u_indices.len();
    let snode_base = left.snodes.len();

    left.l_indices.extend_from_slice(&right.l_indices);
    left.l_values.extend_from_slice(&right.l_values);
    left.l_ptrs.reserve(target_end - left.col_end);

    for &p in &right.l_ptrs[1..] {
        left.l_ptrs.push(l_base + p);
    }

    left.u_indices.extend_from_slice(&right.u_indices);
    left.u_values.extend_from_slice(&right.u_values);
    left.u_ptrs.reserve(target_end - left.col_end);

    for &p in &right.u_ptrs[1..] {
        left.u_ptrs.push(u_base + p);
    }

    left.snodes.extend(right.snodes);
    left.col_to_snode.reserve(target_end - left.col_end);

    for sid in right.col_to_snode {
        left.col_to_snode.push(if sid == UNPIVOTED {
            UNPIVOTED
        } else {
            snode_base + sid
        });
    }

    left.col_end = right.col_end;
    left
}

/// Factor columns `col_begin..col_end` appended onto `buf` (`buf.col_start == base_start`,
/// `buf.col_end == col_begin`), restricting pivot selection strictly to interior rows
/// `r ∈ [base_start..base_end)` while enforcing full-column threshold partial pivoting
/// `|x[piv]| >= piv_tol * max_{all unpivoted r} |x[r]|`.
///
/// Returns `Ok(true)` on success, `Ok(false)` if any column requires an exterior separator pivot
/// (signaling clean fallback to sequential unrestricted full pivoting).
#[allow(clippy::too_many_arguments)]
fn factor_range_into<T: KernelScalar, I: SparseIndex>(
    ctx: &LuEtreeCtx<'_, T, I>,
    base_start: usize,
    base_end: usize,
    col_begin: usize,
    col_end: usize,
    buf: &mut SubtreeLu<T, I>,
    row_perm: &mut [usize],
    inv_row_perm: &mut [usize],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    if col_begin >= col_end {
        return Ok(true);
    }

    if !ctx.supernodes.is_empty() {
        let n = ctx.n;
        let pw_cap = ctx
            .supernodes
            .iter()
            .map(|&(s0, s1)| s1.saturating_sub(s0))
            .max()
            .unwrap_or(1)
            .clamp(1, MAX_SUPERNODE_PANEL);
        let need = StackReq::new_aligned::<T>(n * pw_cap, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(pw_cap * pw_cap, LANE_ALIGN))
            .and(StackReq::new_aligned::<T>(n * pw_cap, LANE_ALIGN))
            .and(StackReq::new::<usize>(n))
            .and(StackReq::new::<usize>(n))
            .and(StackReq::new::<usize>(n))
            .and(StackReq::new::<usize>(n))
            .and(StackReq::new::<usize>(n))
            .and(StackReq::new::<u64>(n));

        if stack.can_hold(need) {
            return factor_range_supernodal_into(
                ctx,
                base_start,
                base_end,
                col_begin,
                col_end,
                pw_cap,
                buf,
                row_perm,
                inv_row_perm,
                u_diag,
                u_inv_diag,
                exec,
                stack,
            );
        }
    }

    factor_range_scalar_into(
        ctx,
        base_start,
        base_end,
        col_begin,
        col_end,
        buf,
        row_perm,
        inv_row_perm,
        u_diag,
        u_inv_diag,
        exec,
        stack,
    )
}

#[allow(clippy::too_many_arguments)]
fn factor_range_scalar_into<T: KernelScalar, I: SparseIndex>(
    ctx: &LuEtreeCtx<'_, T, I>,
    base_start: usize,
    base_end: usize,
    col_begin: usize,
    col_end: usize,
    buf: &mut SubtreeLu<T, I>,
    row_perm: &mut [usize],
    inv_row_perm: &mut [usize],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let n = ctx.n;
    let sub_len = base_end - base_start;
    let (mut x, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut mark, stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);
    let (mut scratch_list, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut dfs_ptr, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut reach, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut l_prune_end, stack) = stack.make_with::<usize>(sub_len, |_| UNPIVOTED);
    let (mut row_mark, _) = stack.make_with::<usize>(n, |_| 0);

    for (local_r, &piv_col) in inv_row_perm.iter().take(sub_len).enumerate() {
        if piv_col != UNPIVOTED {
            row_mark[base_start + local_r] = UNPIVOTED;
        }
    }

    for k in col_begin..col_end {
        if (k - col_begin).is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        let tag = k + 1;
        let c_start = ctx.col_ptrs[k];
        let c_end = ctx.col_ptrs[k + 1];

        // 1. Gather local column `k` into `x` and run iterative DFS reachability across
        //    symmetrically pruned `L[:, base_start..k]`.
        let mut top = n;
        {
            let dfs_stack = &mut *scratch_list;

            for pos in c_start..c_end {
                let v = ctx.mat_values[ctx.src_indices[pos]];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let orig_r = ctx.local_rows[pos].to_usize();
                x[orig_r] = v;
                let j_root = inv_row_perm_at(orig_r, base_start, base_end, inv_row_perm);

                if j_root != UNPIVOTED && mark[j_root] != k {
                    mark[j_root] = k;
                    dfs_stack[0] = j_root;
                    dfs_ptr[0] = buf.l_ptrs[j_root - base_start];
                    let mut sp = 1usize;

                    while sp > 0 {
                        let u = dfs_stack[sp - 1];
                        let u_loc = u - base_start;
                        let mut p = dfs_ptr[sp - 1];
                        let u_end = l_prune_end[u_loc].min(buf.l_ptrs[u_loc + 1]);
                        let mut pushed = false;

                        while p < u_end {
                            let r_child = buf.l_indices[p].to_usize();
                            p += 1;
                            let j_child =
                                inv_row_perm_at(r_child, base_start, base_end, inv_row_perm);

                            if j_child != UNPIVOTED && mark[j_child] != k {
                                dfs_ptr[sp - 1] = p;
                                mark[j_child] = k;
                                dfs_stack[sp] = j_child;
                                dfs_ptr[sp] = buf.l_ptrs[j_child - base_start];
                                sp += 1;
                                pushed = true;
                                break;
                            }
                        }

                        if !pushed {
                            sp -= 1;
                            top -= 1;
                            reach[top] = u;
                        }
                    }
                }
            }
        }

        let unpivoted_rows = &mut *scratch_list;

        // 2. Record unpivoted rows present in original column `k` (values already in `x`).
        let mut unpiv_count = 0usize;

        for &r_i in &ctx.local_rows[c_start..c_end] {
            let orig_r = r_i.to_usize();

            if row_mark[orig_r] < tag {
                row_mark[orig_r] = tag;
                unpivoted_rows[unpiv_count] = orig_r;
                unpiv_count += 1;
            }
        }

        // 3. Sparse triangular solve in topological order `reach[top..n]`.
        let u_col_start = buf.u_indices.len();
        let reach_len = n - top;
        buf.u_indices.reserve(reach_len);
        buf.u_values.reserve(reach_len);

        for &j in &reach[top..n] {
            let j_loc = j - base_start;
            let piv_orig_r = row_perm[j_loc];
            let xj = x[piv_orig_r];

            if !xj.is_finite() {
                return Err(SolveError::NonFinite);
            }

            x[piv_orig_r] = T::ZERO;

            let j_idx = I::try_from_usize(j).ok_or(SolveError::OutOfRange)?;
            buf.u_indices.push(j_idx);
            buf.u_values.push(xj);

            let neg_xj = -xj;
            let ls = buf.l_ptrs[j_loc];
            let le = buf.l_ptrs[j_loc + 1];
            let split = if l_prune_end[j_loc] != UNPIVOTED {
                l_prune_end[j_loc]
            } else {
                ls
            };

            let (p_idx_chunks, p_idx_rem) = buf.l_indices[ls..split].as_chunks::<4>();
            let (p_val_chunks, p_val_rem) = buf.l_values[ls..split].as_chunks::<4>();

            for (&[i0, i1, i2, i3], &[l0, l1, l2, l3]) in
                p_idx_chunks.iter().zip(p_val_chunks.iter())
            {
                let r0 = i0.to_usize();
                let r1 = i1.to_usize();
                let r2 = i2.to_usize();
                let r3 = i3.to_usize();

                x[r0] = Arithmetic::mul_add(l0, neg_xj, x[r0]);
                x[r1] = Arithmetic::mul_add(l1, neg_xj, x[r1]);
                x[r2] = Arithmetic::mul_add(l2, neg_xj, x[r2]);
                x[r3] = Arithmetic::mul_add(l3, neg_xj, x[r3]);
            }

            for (&idx, &lv) in p_idx_rem.iter().zip(p_val_rem.iter()) {
                let r_child = idx.to_usize();
                x[r_child] = Arithmetic::mul_add(lv, neg_xj, x[r_child]);
            }

            let (t_idx_chunks, t_idx_rem) = buf.l_indices[split..le].as_chunks::<4>();
            let (t_val_chunks, t_val_rem) = buf.l_values[split..le].as_chunks::<4>();

            for (&[i0, i1, i2, i3], &[l0, l1, l2, l3]) in
                t_idx_chunks.iter().zip(t_val_chunks.iter())
            {
                let r0 = i0.to_usize();
                let r1 = i1.to_usize();
                let r2 = i2.to_usize();
                let r3 = i3.to_usize();

                x[r0] = Arithmetic::mul_add(l0, neg_xj, x[r0]);
                x[r1] = Arithmetic::mul_add(l1, neg_xj, x[r1]);
                x[r2] = Arithmetic::mul_add(l2, neg_xj, x[r2]);
                x[r3] = Arithmetic::mul_add(l3, neg_xj, x[r3]);

                if row_mark[r0] < tag {
                    row_mark[r0] = tag;
                    unpivoted_rows[unpiv_count] = r0;
                    unpiv_count += 1;
                }
                if row_mark[r1] < tag {
                    row_mark[r1] = tag;
                    unpivoted_rows[unpiv_count] = r1;
                    unpiv_count += 1;
                }
                if row_mark[r2] < tag {
                    row_mark[r2] = tag;
                    unpivoted_rows[unpiv_count] = r2;
                    unpiv_count += 1;
                }
                if row_mark[r3] < tag {
                    row_mark[r3] = tag;
                    unpivoted_rows[unpiv_count] = r3;
                    unpiv_count += 1;
                }
            }

            for (&idx, &lv) in t_idx_rem.iter().zip(t_val_rem.iter()) {
                let r_child = idx.to_usize();
                x[r_child] = Arithmetic::mul_add(lv, neg_xj, x[r_child]);

                if row_mark[r_child] < tag {
                    row_mark[r_child] = tag;
                    unpivoted_rows[unpiv_count] = r_child;
                    unpiv_count += 1;
                }
            }
        }

        let u_col_end = buf.u_indices.len();
        buf.u_ptrs.push(u_col_end);
        sort_sparse_lane(
            &mut buf.u_indices[u_col_start..u_col_end],
            &mut buf.u_values[u_col_start..u_col_end],
        );

        // 4. Restricted-interior threshold partial pivoting against full-column `max_abs`.
        let mut max_abs = T::Real::ZERO;
        let mut best_int_abs = T::Real::ZERO;
        let mut best_int_row = UNPIVOTED;

        for &r in &unpivoted_rows[..unpiv_count] {
            let a = x[r].abs();

            if !a.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if a > max_abs {
                max_abs = a;
            }

            if r >= base_start && r < base_end && a > best_int_abs {
                best_int_abs = a;
                best_int_row = r;
            }
        }

        if max_abs == T::Real::ZERO || max_abs < ctx.min_piv {
            return Err(SolveError::singular(k));
        }

        let piv_row = if row_mark[k] == tag
            && x[k].abs() >= ctx.piv_tol * max_abs
            && x[k].abs() >= ctx.min_piv
            && x[k].abs() > T::Real::ZERO
        {
            k
        } else if best_int_row != UNPIVOTED
            && best_int_abs >= ctx.piv_tol * max_abs
            && best_int_abs >= ctx.min_piv
        {
            best_int_row
        } else {
            return Ok(false);
        };

        let diag = x[piv_row];
        x[piv_row] = T::ZERO;

        if !diag.is_finite() || diag == T::ZERO {
            return Err(SolveError::singular(k));
        }

        row_perm[k - base_start] = piv_row;
        inv_row_perm[piv_row - base_start] = k;
        row_mark[piv_row] = UNPIVOTED;
        u_diag[k - base_start] = diag;

        // Eisenstat–Liu symmetric pruning inside `[base_start..base_end)`.
        let piv_row_idx = I::try_from_usize(piv_row).ok_or(SolveError::OutOfRange)?;

        for &j in &reach[top..n] {
            let j_loc = j - base_start;

            if l_prune_end[j_loc] != UNPIVOTED {
                continue;
            }

            let ls = buf.l_ptrs[j_loc];
            let le = buf.l_ptrs[j_loc + 1];

            if buf.l_indices[ls..le].contains(&piv_row_idx) {
                let mut write = ls;

                for p in ls..le {
                    let r = buf.l_indices[p].to_usize();

                    if inv_row_perm_at(r, base_start, base_end, inv_row_perm) != UNPIVOTED {
                        buf.l_indices.swap(write, p);
                        buf.l_values.swap(write, p);
                        write += 1;
                    }
                }

                l_prune_end[j_loc] = write;
            }
        }

        let inv_diag = KernelScalar::div_fast(T::ONE, diag);
        let safe_inv = safe_inv_diag_from(diag, inv_diag);
        u_inv_diag[k - base_start] = safe_inv;
        buf.l_indices.reserve(unpiv_count);
        buf.l_values.reserve(unpiv_count);

        if safe_inv != T::ZERO {
            for &r in &unpivoted_rows[..unpiv_count] {
                if r == piv_row {
                    continue;
                }

                let xr = x[r];
                x[r] = T::ZERO;
                let val = KernelScalar::mul_fast(xr, safe_inv);

                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                let r_idx = I::try_from_usize(r).ok_or(SolveError::OutOfRange)?;
                buf.l_indices.push(r_idx);
                buf.l_values.push(val);
            }
        } else {
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

            for &r in &unpivoted_rows[..unpiv_count] {
                if r == piv_row {
                    continue;
                }

                let xr = x[r];
                x[r] = T::ZERO;
                let val = div_with_inv(xr, diag, inv_diag, use_mul);

                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                let r_idx = I::try_from_usize(r).ok_or(SolveError::OutOfRange)?;
                buf.l_indices.push(r_idx);
                buf.l_values.push(val);
            }
        }

        buf.l_ptrs.push(buf.l_indices.len());
        buf.col_to_snode.push(UNPIVOTED);
    }

    buf.col_end = col_end;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn factor_range_supernodal_into<T: KernelScalar, I: SparseIndex>(
    ctx: &LuEtreeCtx<'_, T, I>,
    base_start: usize,
    base_end: usize,
    col_begin: usize,
    col_end: usize,
    pw_cap: usize,
    buf: &mut SubtreeLu<T, I>,
    row_perm: &mut [usize],
    inv_row_perm: &mut [usize],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let n = ctx.n;
    let (mut p_work, stack) = stack.make_aligned_with::<T>(n * pw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut u_tile, stack) =
        stack.make_aligned_with::<T>(pw_cap * pw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut t_tile, stack) = stack.make_aligned_with::<T>(n * pw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut col_mark, stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);
    let (mut dfs_stack, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut dfs_ptr, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut reach, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut touched_rows, stack) = stack.make_with::<usize>(n, |_| 0);
    const { assert!(MAX_SUPERNODE_PANEL <= u64::BITS as usize) };
    let (mut row_mask, gemm_stack) = stack.make_with::<u64>(n, |_| 0);

    // Clip symbolic supernodes to `[col_begin..col_end)`.
    let mut panels: Vec<(usize, usize)> = Vec::new();

    for &(s0, s1) in ctx.supernodes {
        let a = s0.max(col_begin);
        let b = s1.min(col_end);

        if a < b {
            let mut c0 = a;

            while c0 < b {
                let c1 = (c0 + pw_cap).min(b);
                panels.push((c0, c1));
                c0 = c1;
            }
        }
    }

    // Safety fallback if symbolic supernodes do not cover the full span.
    if panels.is_empty()
        || panels.first().unwrap().0 != col_begin
        || panels.last().unwrap().1 != col_end
    {
        panels.clear();
        let mut c0 = col_begin;

        while c0 < col_end {
            let c1 = (c0 + pw_cap).min(col_end);
            panels.push((c0, c1));
            c0 = c1;
        }
    }

    let mut snode_mark = vec![UNPIVOTED; buf.snodes.len()];
    let mut panel_u: Vec<Vec<(usize, T)>> = (0..pw_cap).map(|_| Vec::new()).collect();
    let mut pack_row_mark = vec![UNPIVOTED; n];
    let mut pack_rows: Vec<u32> = Vec::new();
    let mut pack_tag = 0usize;

    for (panel_id, &(k0, k1)) in panels.iter().enumerate() {
        exec.check_cancelled()?;
        let pw = k1 - k0;

        for pu in panel_u.iter_mut().take(pw) {
            pu.clear();
        }

        // 1. Shared iterative DFS reach over all `pw` columns of panel `[k0..k1)`.
        let mut reach_len = 0usize;
        let mut touched_len = 0usize;

        for pc in 0..pw {
            let k = k0 + pc;

            for pos in ctx.col_ptrs[k]..ctx.col_ptrs[k + 1] {
                let v = ctx.mat_values[ctx.src_indices[pos]];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let orig_r = ctx.local_rows[pos].to_usize();
                p_work[orig_r * pw + pc] = v;

                if row_mask[orig_r] == 0 {
                    touched_rows[touched_len] = orig_r;
                    touched_len += 1;
                }

                row_mask[orig_r] |= 1 << pc;
                let j_root = inv_row_perm_at(orig_r, base_start, base_end, inv_row_perm);

                if j_root != UNPIVOTED && col_mark[j_root] != panel_id {
                    col_mark[j_root] = panel_id;
                    dfs_stack[0] = j_root;
                    dfs_ptr[0] = 0;
                    let mut sp = 1usize;

                    while sp > 0 {
                        let u = dfs_stack[sp - 1];
                        let p_off = dfs_ptr[sp - 1];
                        let sid_u = buf.col_to_snode[u - base_start];

                        if sid_u != UNPIVOTED {
                            let s_u = &buf.snodes[sid_u];
                            let sw_u = s_u.width;
                            let h_sub_u = s_u.rows.len() - sw_u;

                            if p_off == 0 {
                                for c_in_s in s_u.col_start..s_u.col_start + sw_u {
                                    col_mark[c_in_s] = panel_id;
                                }
                            }

                            if p_off < h_sub_u {
                                dfs_ptr[sp - 1] = p_off + 1;
                                let r_child = s_u.rows[sw_u + p_off] as usize;
                                let j_child =
                                    inv_row_perm_at(r_child, base_start, base_end, inv_row_perm);

                                if j_child != UNPIVOTED && col_mark[j_child] != panel_id {
                                    col_mark[j_child] = panel_id;
                                    dfs_stack[sp] = j_child;
                                    dfs_ptr[sp] = 0;
                                    sp += 1;
                                }
                            } else {
                                sp -= 1;
                                reach[reach_len] = s_u.col_start;
                                reach_len += 1;
                            }
                        } else {
                            let abs_p = buf.l_ptrs[u - base_start] + p_off;

                            if abs_p < buf.l_ptrs[u - base_start + 1] {
                                dfs_ptr[sp - 1] = p_off + 1;
                                let r_child = buf.l_indices[abs_p].to_usize();
                                let j_child =
                                    inv_row_perm_at(r_child, base_start, base_end, inv_row_perm);

                                if j_child != UNPIVOTED && col_mark[j_child] != panel_id {
                                    col_mark[j_child] = panel_id;
                                    dfs_stack[sp] = j_child;
                                    dfs_ptr[sp] = 0;
                                    sp += 1;
                                }
                            } else {
                                sp -= 1;
                                reach[reach_len] = u;
                                reach_len += 1;
                            }
                        }
                    }
                }
            }
        }

        // 2. Ascending column order is a valid topological order of `L`.
        reach[..reach_len].sort_unstable();

        // 3. Apply upstream supernode (`SME2` GEMM) and standalone column updates to `p_work`.
        for &j in &reach[..reach_len] {
            let sid = buf.col_to_snode[j - base_start];

            if sid != UNPIVOTED {
                if snode_mark[sid] == panel_id {
                    continue;
                }

                snode_mark[sid] = panel_id;
                let snode = &buf.snodes[sid];
                let sw = snode.width;
                let s0 = snode.col_start;
                let h_sub = snode.rows.len() - sw;

                let mut active_mask = 0u64;

                for c in s0..s0 + sw {
                    let mask = row_mask[row_perm[c - base_start]];

                    if mask == 0 {
                        continue;
                    }

                    active_mask |= mask;

                    for &row in
                        &buf.l_indices[buf.l_ptrs[c - base_start]..buf.l_ptrs[c - base_start + 1]]
                    {
                        let r = row.to_usize();

                        if row_mask[r] == 0 {
                            touched_rows[touched_len] = r;
                            touched_len += 1;
                        }

                        row_mask[r] |= mask;
                    }
                }

                let mut active_pw = 0usize;
                let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];

                for pc in 0..pw {
                    if active_mask & (1 << pc) != 0 {
                        active_cols[active_pw] = pc;
                        active_pw += 1;
                    }
                }

                if active_pw == 0 {
                    continue;
                }

                for r in 0..sw {
                    let orig_r = snode.rows[r] as usize;
                    let src = &mut p_work[orig_r * pw..(orig_r + 1) * pw];
                    let dst = &mut u_tile[r * active_pw..(r + 1) * active_pw];

                    for a_idx in 0..active_pw {
                        let pc = active_cols[a_idx];
                        dst[a_idx] = src[pc];
                        src[pc] = T::ZERO;
                    }
                }

                solve_unit_lower_tile(&snode.l_dense, sw, &mut u_tile, active_pw);

                for r in 0..sw {
                    let u_col_j = s0 + r;
                    let row_r = &u_tile[r * active_pw..(r + 1) * active_pw];

                    for (a_idx, &v) in row_r.iter().enumerate() {
                        let pc = active_cols[a_idx];

                        if row_mask[row_perm[u_col_j - base_start]] & (1 << pc) != 0 {
                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            panel_u[pc].push((u_col_j, v));
                        }
                    }
                }

                if h_sub > 0 {
                    let l21 = &snode.l_dense[sw * sw..];
                    let use_gemm = h_sub >= 16
                        && ((sw >= 16 && active_pw >= 4) || (sw >= 8 && active_pw >= 6));

                    if use_gemm
                        && gemm_l21_u_tile(
                            l21,
                            &u_tile[..sw * active_pw],
                            &mut t_tile[..h_sub * active_pw],
                            h_sub,
                            sw,
                            active_pw,
                            exec,
                            gemm_stack,
                        )
                    {
                        for r in 0..h_sub {
                            let orig_r = snode.rows[sw + r] as usize;
                            let dst = &mut p_work[orig_r * pw..(orig_r + 1) * pw];
                            let t_row = &t_tile[r * active_pw..(r + 1) * active_pw];

                            if active_pw == pw {
                                for pc in 0..pw {
                                    dst[pc] -= t_row[pc];
                                }
                            } else {
                                for a_idx in 0..active_pw {
                                    let pc = active_cols[a_idx];
                                    dst[pc] -= t_row[a_idx];
                                }
                            }
                        }
                    } else {
                        for r in 0..h_sub {
                            let orig_r = snode.rows[sw + r] as usize;
                            let l_row = &l21[r * sw..(r + 1) * sw];
                            let dst = &mut p_work[orig_r * pw..(orig_r + 1) * pw];

                            for c in 0..sw {
                                let lrc = l_row[c];

                                if lrc == T::ZERO {
                                    continue;
                                }

                                let neg_l = -lrc;
                                let u_row = &u_tile[c * active_pw..(c + 1) * active_pw];

                                for a_idx in 0..active_pw {
                                    let pc = active_cols[a_idx];
                                    dst[pc] = Arithmetic::mul_add(neg_l, u_row[a_idx], dst[pc]);
                                }
                            }
                        }
                    }
                }
            } else {
                let piv_orig_r = row_perm[j - base_start];
                let p_row = &mut p_work[piv_orig_r * pw..(piv_orig_r + 1) * pw];
                let mut active_cnt = 0usize;
                let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];
                let mut active_vals = [T::ZERO; MAX_SUPERNODE_PANEL];

                for pc in 0..pw {
                    let xj = p_row[pc];

                    if row_mask[piv_orig_r] & (1 << pc) != 0 {
                        if !xj.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        p_row[pc] = T::ZERO;
                        panel_u[pc].push((j, xj));
                        active_cols[active_cnt] = pc;
                        active_vals[active_cnt] = -xj;
                        active_cnt += 1;
                    }
                }

                if active_cnt == 0 {
                    continue;
                }

                for p in buf.l_ptrs[j - base_start]..buf.l_ptrs[j - base_start + 1] {
                    let r_child = buf.l_indices[p].to_usize();

                    if row_mask[r_child] == 0 {
                        touched_rows[touched_len] = r_child;
                        touched_len += 1;
                    }

                    row_mask[r_child] |= row_mask[piv_orig_r];
                    let lv = buf.l_values[p];
                    let dst = &mut p_work[r_child * pw..(r_child + 1) * pw];

                    for a_idx in 0..active_cnt {
                        let pc = active_cols[a_idx];
                        dst[pc] = Arithmetic::mul_add(lv, active_vals[a_idx], dst[pc]);
                    }
                }
            }
        }

        // 4. Intra-panel factorization (`pc = 0..pw`) with restricted-interior threshold pivoting.
        for pc in 0..pw {
            let k = k0 + pc;
            let u_col_start = buf.u_indices.len();

            for &(j, v) in &panel_u[pc] {
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                buf.u_indices
                    .push(I::try_from_usize(j).ok_or(SolveError::OutOfRange)?);
                buf.u_values.push(v);
            }

            for prev_pc in 0..pc {
                let j = k0 + prev_pc;
                let piv_orig_r = row_perm[j - base_start];
                let xj = p_work[piv_orig_r * pw + pc];

                if row_mask[piv_orig_r] & (1 << pc) == 0 {
                    continue;
                }

                if !xj.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                p_work[piv_orig_r * pw + pc] = T::ZERO;
                buf.u_indices
                    .push(I::try_from_usize(j).ok_or(SolveError::OutOfRange)?);
                buf.u_values.push(xj);
                let neg_xj = -xj;

                for p in buf.l_ptrs[j - base_start]..buf.l_ptrs[j - base_start + 1] {
                    let r_child = buf.l_indices[p].to_usize();

                    if row_mask[r_child] == 0 {
                        touched_rows[touched_len] = r_child;
                        touched_len += 1;
                    }

                    row_mask[r_child] |= 1 << pc;
                    let updated =
                        Arithmetic::mul_add(buf.l_values[p], neg_xj, p_work[r_child * pw + pc]);

                    if !updated.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    p_work[r_child * pw + pc] = updated;
                }
            }

            let u_col_end = buf.u_indices.len();
            buf.u_ptrs.push(u_col_end);
            sort_sparse_lane(
                &mut buf.u_indices[u_col_start..u_col_end],
                &mut buf.u_values[u_col_start..u_col_end],
            );

            let mut max_abs = T::Real::ZERO;
            let mut best_int_abs = T::Real::ZERO;
            let mut best_int_row = UNPIVOTED;

            for &r in &touched_rows[..touched_len] {
                if inv_row_perm_at(r, base_start, base_end, inv_row_perm) != UNPIVOTED {
                    continue;
                }

                let a = p_work[r * pw + pc].abs();

                if !a.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if a > max_abs {
                    max_abs = a;
                }

                if r >= base_start && r < base_end && a > best_int_abs {
                    best_int_abs = a;
                    best_int_row = r;
                }
            }

            if max_abs == T::Real::ZERO || max_abs < ctx.min_piv {
                return Err(SolveError::singular(k));
            }

            let diag_k_abs =
                if inv_row_perm[k - base_start] == UNPIVOTED && row_mask[k] & (1 << pc) != 0 {
                    p_work[k * pw + pc].abs()
                } else {
                    T::Real::ZERO
                };

            let piv_row = if diag_k_abs >= ctx.piv_tol * max_abs
                && diag_k_abs >= ctx.min_piv
                && diag_k_abs > T::Real::ZERO
            {
                k
            } else if best_int_row != UNPIVOTED
                && best_int_abs >= ctx.piv_tol * max_abs
                && best_int_abs >= ctx.min_piv
            {
                best_int_row
            } else {
                for &r in &touched_rows[..touched_len] {
                    row_mask[r] = 0;
                    p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
                }

                return Ok(false);
            };

            let diag = p_work[piv_row * pw + pc];
            p_work[piv_row * pw + pc] = T::ZERO;

            if !diag.is_finite() || diag == T::ZERO {
                return Err(SolveError::singular(k));
            }

            row_perm[k - base_start] = piv_row;
            inv_row_perm[piv_row - base_start] = k;
            u_diag[k - base_start] = diag;

            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            u_inv_diag[k - base_start] = safe_inv_diag_from(diag, inv_diag);
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

            for &r in &touched_rows[..touched_len] {
                if inv_row_perm_at(r, base_start, base_end, inv_row_perm) != UNPIVOTED
                    || row_mask[r] & (1 << pc) == 0
                {
                    continue;
                }

                let v = p_work[r * pw + pc];
                p_work[r * pw + pc] = T::ZERO;
                let val = div_with_inv(v, diag, inv_diag, use_mul);

                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                buf.l_indices
                    .push(I::try_from_usize(r).ok_or(SolveError::OutOfRange)?);
                buf.l_values.push(val);
            }

            buf.l_ptrs.push(buf.l_indices.len());
            buf.col_to_snode.push(UNPIVOTED);
        }

        for &r in &touched_rows[..touched_len] {
            row_mask[r] = 0;
            p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
        }

        // 5. Pack completed panel `[k0..k1)` into a dense `SupernodePanel` if `pw >= 4`.
        if pw >= 4 {
            pack_tag += 1;
            pack_rows.clear();

            for &pr in &row_perm[(k0 - base_start)..(k1 - base_start)] {
                pack_row_mark[pr] = pack_tag;
                pack_rows.push(pr as u32);
            }

            let mut total_l_nnz = 0usize;

            for k in k0..k1 {
                for &index in
                    &buf.l_indices[buf.l_ptrs[k - base_start]..buf.l_ptrs[k - base_start + 1]]
                {
                    total_l_nnz += 1;
                    let r = index.to_usize();

                    if pack_row_mark[r] != pack_tag {
                        pack_row_mark[r] = pack_tag;
                        pack_rows.push(r as u32);
                    }
                }
            }

            let h_tot = pack_rows.len();
            let h_sub = h_tot - pw;
            let max_entries = pw * h_sub + (pw * (pw - 1)) / 2;

            if h_sub >= 8 && max_entries > 0 && total_l_nnz * 100 >= max_entries * 20 {
                let mut l_dense = vec![T::ZERO; h_tot * pw];

                for pc in 0..pw {
                    l_dense[pc * pw + pc] = T::ONE;
                }

                for (r_loc, &orig_r) in pack_rows.iter().enumerate() {
                    dfs_ptr[orig_r as usize] = r_loc;
                }

                for pc in 0..pw {
                    let k = k0 + pc;

                    for p in buf.l_ptrs[k - base_start]..buf.l_ptrs[k - base_start + 1] {
                        let r_loc = dfs_ptr[buf.l_indices[p].to_usize()];
                        l_dense[r_loc * pw + pc] = buf.l_values[p];
                    }
                }

                let sid = buf.snodes.len();
                buf.col_to_snode[(k0 - base_start)..(k1 - base_start)].fill(sid);
                buf.snodes.push(SupernodePanel {
                    col_start: k0,
                    width: pw,
                    rows: pack_rows.clone(),
                    l_dense,
                });
                snode_mark.push(UNPIVOTED);
            }
        }
    }

    buf.col_end = col_end;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn factor_etree_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    ctx: &LuEtreeCtx<'_, T, I>,
    row_perm: &mut [usize],
    inv_row_perm: &mut [usize],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<SubtreeOutcome<T, I>, SolveError> {
    match ctx.etree_plan.nodes[node_idx] {
        LuEtreeTask::Seq { start, end } => {
            let len = end - start;
            let nnz_est = (ctx.col_ptrs[end] - ctx.col_ptrs[start])
                .saturating_mul(2)
                .saturating_add(len);
            let mut buf = SubtreeLu::with_capacity(start, len, nnz_est);

            let ok = factor_range_into(
                ctx,
                start,
                end,
                start,
                end,
                &mut buf,
                row_perm,
                inv_row_perm,
                u_diag,
                u_inv_diag,
                exec,
                stack,
            )?;

            if ok {
                Ok(SubtreeOutcome::Factored(Box::new(buf)))
            } else {
                Ok(SubtreeOutcome::NeedsFullPivoting)
            }
        }
        LuEtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                let len = end - start;
                let nnz_est = (ctx.col_ptrs[end] - ctx.col_ptrs[start])
                    .saturating_mul(2)
                    .saturating_add(len);
                let mut buf = SubtreeLu::with_capacity(start, len, nnz_est);

                let ok = factor_range_into(
                    ctx,
                    start,
                    end,
                    start,
                    end,
                    &mut buf,
                    row_perm,
                    inv_row_perm,
                    u_diag,
                    u_inv_diag,
                    exec,
                    stack,
                )?;

                return if ok {
                    Ok(SubtreeOutcome::Factored(Box::new(buf)))
                } else {
                    Ok(SubtreeOutcome::NeedsFullPivoting)
                };
            }

            let left_len = mid - start;
            let right_len = sep - mid;

            let (out_l, out_r) = {
                let (rp_l, rem) = row_perm.split_at_mut(left_len);
                let (rp_r, _) = rem.split_at_mut(right_len);

                let (irp_l, rem) = inv_row_perm.split_at_mut(left_len);
                let (irp_r, _) = rem.split_at_mut(right_len);

                let (ud_l, rem) = u_diag.split_at_mut(left_len);
                let (ud_r, _) = rem.split_at_mut(right_len);

                let (uid_l, rem) = u_inv_diag.split_at_mut(left_len);
                let (uid_r, _) = rem.split_at_mut(right_len);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| factor_etree_node(left, ctx, rp_l, irp_l, ud_l, uid_l, el, sl),
                    |er, sr| factor_etree_node(right, ctx, rp_r, irp_r, ud_r, uid_r, er, sr),
                );

                (res_l?, res_r?)
            };

            let (SubtreeOutcome::Factored(buf_l), SubtreeOutcome::Factored(buf_r)) = (out_l, out_r)
            else {
                return Ok(SubtreeOutcome::NeedsFullPivoting);
            };

            let mut merged = merge_subtree_lu(*buf_l, *buf_r, end);

            if sep < end {
                let ok = factor_range_into(
                    ctx,
                    start,
                    end,
                    sep,
                    end,
                    &mut merged,
                    row_perm,
                    inv_row_perm,
                    u_diag,
                    u_inv_diag,
                    exec,
                    stack,
                )?;

                if !ok {
                    return Ok(SubtreeOutcome::NeedsFullPivoting);
                }
            }

            Ok(SubtreeOutcome::Factored(Box::new(merged)))
        }
    }
}

/// Read-only context for zero-allocation parallel elimination-tree fixed-pivot `refactor`.
struct LuRefactorCtx<'a, T: KernelScalar, I: SparseIndex> {
    n: usize,
    col_ptrs: &'a [usize],
    scatter_pairs: &'a [(u32, u32)],
    l_ptrs: &'a [usize],
    l_indices: &'a [I],
    u_ptrs: &'a [usize],
    u_indices: &'a [I],
    etree_plan: &'a LuEtreeParallelPlan,
    mat_values: &'a [T],
    piv_tol: T::Real,
    refac_tol: T::Real,
    min_piv: T::Real,
}

#[allow(clippy::too_many_arguments)]
fn refactor_etree_range<T: KernelScalar, I: SparseIndex>(
    ctx: &LuRefactorCtx<'_, T, I>,
    base_col: usize,
    col_begin: usize,
    col_end: usize,
    l_values: &mut [T],
    u_values: &mut [T],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let n = ctx.n;
    let l_base = ctx.l_ptrs[base_col];
    let u_base = ctx.u_ptrs[base_col];
    let (mut x, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    let piv_tol_m = fast_tol::<T>(ctx.piv_tol);
    let refac_tol_m = fast_tol::<T>(ctx.refac_tol);
    let min_piv_m = fast_tol::<T>(ctx.min_piv);

    for k in col_begin..col_end {
        if (k - col_begin).is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        let c_start = ctx.col_ptrs[k];
        let c_end = ctx.col_ptrs[k + 1];
        let mut col_max_m = T::Real::ZERO;

        for &(src, piv_r) in &ctx.scatter_pairs[c_start..c_end] {
            let v = ctx.mat_values[src as usize];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let a = fast_mag(v);

            if a > col_max_m {
                col_max_m = a;
            }

            x[piv_r as usize] = v;
        }

        let mut nonfinite = false;
        let us = ctx.u_ptrs[k];
        let ue = ctx.u_ptrs[k + 1];

        for (&u_idx, u_slot) in ctx.u_indices[us..ue]
            .iter()
            .zip(&mut u_values[(us - u_base)..(ue - u_base)])
        {
            let j = u_idx.to_usize();
            let xj = x[j];
            x[j] = T::ZERO;

            if !xj.is_finite() {
                nonfinite = true;
            }

            *u_slot = xj;

            if xj == T::ZERO {
                continue;
            }

            let neg_xj = -xj;
            let ls = ctx.l_ptrs[j];
            let le = ctx.l_ptrs[j + 1];

            for (&l_idx, &lv) in ctx.l_indices[ls..le]
                .iter()
                .zip(&l_values[(ls - l_base)..(le - l_base)])
            {
                let i = l_idx.to_usize();
                x[i] = Arithmetic::mul_add(lv, neg_xj, x[i]);
            }
        }

        let diag = x[k];
        x[k] = T::ZERO;

        if nonfinite || !diag.is_finite() || diag == T::ZERO {
            return Ok(true);
        }

        let diag_m = fast_mag(diag);
        let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, ctx.min_piv);

        if col_fast_ok {
            if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                return Ok(true);
            }
        } else {
            let diag_abs = diag.abs();
            let mut col_max = T::Real::ZERO;

            for &(src, _) in &ctx.scatter_pairs[c_start..c_end] {
                let a = ctx.mat_values[src as usize].abs();

                if a > col_max {
                    col_max = a;
                }
            }

            if diag_abs < ctx.min_piv || diag_abs < ctx.refac_tol * col_max {
                return Ok(true);
            }
        }

        u_diag[k - base_col] = diag;
        let inv_diag = KernelScalar::div_fast(T::ONE, diag);
        let safe_inv = safe_inv_diag_from(diag, inv_diag);
        u_inv_diag[k - base_col] = safe_inv;

        let l_start = ctx.l_ptrs[k];
        let l_end = ctx.l_ptrs[k + 1];
        let mut max_below_m = T::Real::ZERO;
        let mut need_exact_below = !T::IS_REAL && !col_fast_ok;
        let mut l_nonfinite = false;

        if safe_inv != T::ZERO {
            for (&r_idx, l_slot) in ctx.l_indices[l_start..l_end]
                .iter()
                .zip(&mut l_values[(l_start - l_base)..(l_end - l_base)])
            {
                let i = r_idx.to_usize();
                let xi = x[i];
                x[i] = T::ZERO;

                let a = fast_mag(xi);

                if !a.is_finite() {
                    need_exact_below = true;
                } else if a > max_below_m {
                    max_below_m = a;
                }

                let val = KernelScalar::mul_fast(xi, safe_inv);
                l_nonfinite |= !xi.is_finite() || !val.is_finite();
                *l_slot = val;
            }
        } else {
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

            for (&r_idx, l_slot) in ctx.l_indices[l_start..l_end]
                .iter()
                .zip(&mut l_values[(l_start - l_base)..(l_end - l_base)])
            {
                let i = r_idx.to_usize();
                let xi = x[i];
                x[i] = T::ZERO;

                let a = fast_mag(xi);

                if !a.is_finite() {
                    need_exact_below = true;
                } else if a > max_below_m {
                    max_below_m = a;
                }

                let val = div_with_inv(xi, diag, inv_diag, use_mul);
                l_nonfinite |= !xi.is_finite() || !val.is_finite();
                *l_slot = val;
            }
        }

        if l_nonfinite {
            return Ok(true);
        }

        if need_exact_below || !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, ctx.min_piv)
        {
            let mut max_l_ratio = T::Real::ZERO;

            for &lv in &l_values[(l_start - l_base)..(l_end - l_base)] {
                let a = lv.abs();

                if !a.is_finite() {
                    return Ok(true);
                }

                if a > max_l_ratio {
                    max_l_ratio = a;
                }
            }

            if max_l_ratio > T::Real::ZERO && T::Real::ONE < ctx.piv_tol * max_l_ratio {
                return Ok(true);
            }
        } else if max_below_m > T::Real::ZERO && diag_m < piv_tol_m * max_below_m {
            return Ok(true);
        }
    }

    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn refactor_etree_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_col: usize,
    ctx: &LuRefactorCtx<'_, T, I>,
    l_values: &mut [T],
    u_values: &mut [T],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    match ctx.etree_plan.nodes[node_idx] {
        LuEtreeTask::Seq { start, end } => refactor_etree_range(
            ctx, base_col, start, end, l_values, u_values, u_diag, u_inv_diag, exec, stack,
        ),
        LuEtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                return refactor_etree_range(
                    ctx, base_col, start, end, l_values, u_values, u_diag, u_inv_diag, exec, stack,
                );
            }

            debug_assert_eq!(start, base_col);
            let left_len = mid - start;
            let right_len = sep - mid;
            let l_base = ctx.l_ptrs[start];
            let l_mid = ctx.l_ptrs[mid] - l_base;
            let l_sep = ctx.l_ptrs[sep] - l_base;
            let u_base = ctx.u_ptrs[start];
            let u_mid = ctx.u_ptrs[mid] - u_base;
            let u_sep = ctx.u_ptrs[sep] - u_base;

            let repivot_children = {
                let (lv_l, rem) = l_values.split_at_mut(l_mid);
                let (lv_r, _) = rem.split_at_mut(l_sep - l_mid);

                let (uv_l, rem) = u_values.split_at_mut(u_mid);
                let (uv_r, _) = rem.split_at_mut(u_sep - u_mid);

                let (ud_l, rem) = u_diag.split_at_mut(left_len);
                let (ud_r, _) = rem.split_at_mut(right_len);

                let (uid_l, rem) = u_inv_diag.split_at_mut(left_len);
                let (uid_r, _) = rem.split_at_mut(right_len);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| refactor_etree_node(left, start, ctx, lv_l, uv_l, ud_l, uid_l, el, sl),
                    |er, sr| refactor_etree_node(right, mid, ctx, lv_r, uv_r, ud_r, uid_r, er, sr),
                );

                res_l? | res_r?
            };

            if repivot_children {
                return Ok(true);
            }

            if sep < end {
                return refactor_etree_range(
                    ctx, base_col, sep, end, l_values, u_values, u_diag, u_inv_diag, exec, stack,
                );
            }

            Ok(false)
        }
    }
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Attempt lock-free task-DAG elimination-tree parallel factorization for a large diagonal
    /// block when `exec.lanes() > 1` and `etree_plan.has_parallelism()`.
    ///
    /// Returns `Ok(true)` if parallel factorization completed with exact threshold partial
    /// pivoting stability, or `Ok(false)` to request seamless sequential unrestricted pivoting.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_factor_block_etree_parallel(
        &mut self,
        col_ptrs: &[usize],
        local_rows: &[I],
        src_indices: &[usize],
        source_id: u64,
        supernodes: &[(usize, usize)],
        etree_plan: &LuEtreeParallelPlan,
        mat_values: &[T],
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let n = self.size;

        if exec.lanes() <= 1 || !etree_plan.has_parallelism() || n == 0 {
            return Ok(false);
        }

        if self.inv_row_perm.len() != n {
            self.inv_row_perm.resize(n, UNPIVOTED);
        }

        self.inv_row_perm.fill(UNPIVOTED);
        self.row_perm.fill(0);
        self.u_diag.fill(T::ZERO);
        self.u_inv_diag.fill(T::ZERO);
        self.etree_pivots_isolated = false;
        self.snode_plan.enabled = false;
        self.snode_plan.snodes.clear();
        self.snode_plan.panels.clear();

        let ctx = LuEtreeCtx {
            n,
            col_ptrs,
            local_rows,
            src_indices,
            supernodes,
            etree_plan,
            mat_values,
            piv_tol: T::Real::from_f64(options.pivot_tolerance),
            min_piv: T::Real::from_f64(options.min_pivot_abs),
        };

        let outcome = factor_etree_node(
            0,
            &ctx,
            &mut self.row_perm,
            &mut self.inv_row_perm,
            &mut self.u_diag,
            &mut self.u_inv_diag,
            exec,
            stack,
        )?;

        let SubtreeOutcome::Factored(mut root) = outcome else {
            return Ok(false);
        };

        debug_assert_eq!(root.col_start, 0);
        debug_assert_eq!(root.col_end, n);
        debug_assert_eq!(root.l_ptrs.len(), n + 1);
        debug_assert_eq!(root.u_ptrs.len(), n + 1);

        // Remap `l_indices` and packed `SupernodePanel::rows` to pivoted coordinates.
        for idx in &mut root.l_indices {
            let piv_r = self.inv_row_perm[idx.to_usize()];
            debug_assert!(piv_r < n);
            *idx = I::try_from_usize(piv_r).ok_or(SolveError::OutOfRange)?;
        }

        for s in &mut root.snodes {
            for r in &mut s.rows {
                let piv_r = self.inv_row_perm[*r as usize];
                debug_assert!(piv_r < n);
                *r = piv_r as u32;
            }
        }

        self.l_ptrs = root.l_ptrs;
        self.l_indices = root.l_indices;
        self.l_values = root.l_values;
        self.u_ptrs = root.u_ptrs;
        self.u_indices = root.u_indices;
        self.u_values = root.u_values;

        self.compile_refactor_tape(local_rows, src_indices, source_id);
        self.compile_supernodal_refactor_plan(root.snodes, &root.col_to_snode);
        self.etree_pivots_isolated = true;
        Ok(true)
    }
}

/// Read-only context for zero-allocation parallel supernodal `SME2` elimination-tree refactor.
struct LuSnodeRefactorCtx<'a, T: KernelScalar, I: SparseIndex> {
    n: usize,
    col_ptrs: &'a [usize],
    scatter_pairs: &'a [(u32, u32)],
    l_ptrs: &'a [usize],
    l_indices: &'a [I],
    u_ptrs: &'a [usize],
    u_indices: &'a [I],
    panels: &'a [RefactorPanelPlan],
    max_pw: usize,
    max_sw: usize,
    max_h_sub: usize,
    etree_plan: &'a LuEtreeParallelPlan,
    mat_values: &'a [T],
    piv_tol: T::Real,
    refac_tol: T::Real,
    min_piv: T::Real,
}

#[allow(clippy::too_many_arguments)]
fn refactor_snode_etree_range<T: KernelScalar, I: SparseIndex>(
    ctx: &LuSnodeRefactorCtx<'_, T, I>,
    base_col: usize,
    snode_base: usize,
    p_begin: usize,
    p_end: usize,
    snodes: &mut [SupernodePanel<T>],
    l_values: &mut [T],
    u_values: &mut [T],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    if p_begin >= p_end {
        return Ok(false);
    }

    let n = ctx.n;
    let l_base = ctx.l_ptrs[base_col];
    let u_base = ctx.u_ptrs[base_col];
    let max_pw = ctx.max_pw;
    let max_sw = ctx.max_sw;
    let max_h = ctx.max_h_sub;

    let (mut p_work, stack) = stack.make_aligned_with::<T>(n * max_pw, LANE_ALIGN, |_| T::ZERO);
    let (mut u_tile, stack) =
        stack.make_aligned_with::<T>(max_sw * max_pw, LANE_ALIGN, |_| T::ZERO);
    let (mut t_tile, stack) = stack.make_aligned_with::<T>(max_h * max_pw, LANE_ALIGN, |_| T::ZERO);
    let (mut touched_rows, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut row_mark, gemm_stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);

    let mut col_max_buf = [T::Real::ZERO; MAX_SUPERNODE_PANEL];
    let piv_tol_m = fast_tol::<T>(ctx.piv_tol);
    let refac_tol_m = fast_tol::<T>(ctx.refac_tol);
    let min_piv_m = fast_tol::<T>(ctx.min_piv);

    for (local_pid, panel) in ctx.panels[p_begin..p_end].iter().enumerate() {
        exec.check_cancelled()?;
        let panel_id = local_pid;
        let k0 = panel.col_start;
        let pw = panel.width;

        // Width-1 standalone leaf/twig column fast path.
        if pw == 1 && panel.target_snode.is_none() {
            let k = k0;
            let c_start = ctx.col_ptrs[k];
            let c_end = ctx.col_ptrs[k + 1];
            let mut col_max_m = T::Real::ZERO;

            for &(src, piv_r) in &ctx.scatter_pairs[c_start..c_end] {
                let v = ctx.mat_values[src as usize];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let a = fast_mag(v);

                if a > col_max_m {
                    col_max_m = a;
                }

                p_work[piv_r as usize] = v;
            }

            let mut nonfinite = false;
            let us = ctx.u_ptrs[k];
            let ue = ctx.u_ptrs[k + 1];

            for (&u_idx, u_slot) in ctx.u_indices[us..ue]
                .iter()
                .zip(&mut u_values[(us - u_base)..(ue - u_base)])
            {
                let j = u_idx.to_usize();
                let xj = p_work[j];
                p_work[j] = T::ZERO;

                if !xj.is_finite() {
                    nonfinite = true;
                }

                *u_slot = xj;

                if xj == T::ZERO {
                    continue;
                }

                let neg_xj = -xj;
                let ls = ctx.l_ptrs[j];
                let le = ctx.l_ptrs[j + 1];

                for (&l_idx, &lv) in ctx.l_indices[ls..le]
                    .iter()
                    .zip(&l_values[(ls - l_base)..(le - l_base)])
                {
                    let i = l_idx.to_usize();
                    p_work[i] = Arithmetic::mul_add(lv, neg_xj, p_work[i]);
                }
            }

            let diag = p_work[k];
            p_work[k] = T::ZERO;

            if nonfinite || !diag.is_finite() || diag == T::ZERO {
                p_work[..n].fill(T::ZERO);
                return Ok(true);
            }

            let diag_m = fast_mag(diag);
            let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, ctx.min_piv);

            if col_fast_ok {
                if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                    p_work[..n].fill(T::ZERO);
                    return Ok(true);
                }
            } else {
                let diag_abs = diag.abs();
                let mut col_max = T::Real::ZERO;

                for &(src, _) in &ctx.scatter_pairs[c_start..c_end] {
                    let a = ctx.mat_values[src as usize].abs();

                    if a > col_max {
                        col_max = a;
                    }
                }

                if diag_abs < ctx.min_piv || diag_abs < ctx.refac_tol * col_max {
                    p_work[..n].fill(T::ZERO);
                    return Ok(true);
                }
            }

            u_diag[k - base_col] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            u_inv_diag[k - base_col] = safe_inv_diag_from(diag, inv_diag);
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

            let l_start = ctx.l_ptrs[k];
            let l_end = ctx.l_ptrs[k + 1];
            let mut max_below_m = T::Real::ZERO;
            let mut need_exact_below = !T::IS_REAL && !col_fast_ok;

            for (&r_idx, l_slot) in ctx.l_indices[l_start..l_end]
                .iter()
                .zip(&mut l_values[(l_start - l_base)..(l_end - l_base)])
            {
                let i = r_idx.to_usize();
                let xi = p_work[i];
                p_work[i] = T::ZERO;

                if !xi.is_finite() {
                    p_work[..n].fill(T::ZERO);
                    return Ok(true);
                }

                let a = fast_mag(xi);

                if !a.is_finite() {
                    need_exact_below = true;
                } else if a > max_below_m {
                    max_below_m = a;
                }

                let val = div_with_inv(xi, diag, inv_diag, use_mul);

                if !val.is_finite() {
                    p_work[..n].fill(T::ZERO);
                    return Ok(true);
                }

                *l_slot = val;
            }

            if need_exact_below
                || !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, ctx.min_piv)
            {
                let mut max_l_ratio = T::Real::ZERO;

                for &lv in &l_values[(l_start - l_base)..(l_end - l_base)] {
                    let a = lv.abs();

                    if !a.is_finite() {
                        return Ok(true);
                    }

                    if a > max_l_ratio {
                        max_l_ratio = a;
                    }
                }

                if max_l_ratio > T::Real::ZERO && T::Real::ONE < ctx.piv_tol * max_l_ratio {
                    return Ok(true);
                }
            } else if max_below_m > T::Real::ZERO && diag_m < piv_tol_m * max_below_m {
                return Ok(true);
            }

            continue;
        }

        let mut touched_len = 0usize;
        let mut panel_nonfinite = false;

        for pc in 0..pw {
            let k = k0 + pc;
            let mut cmax = T::Real::ZERO;

            for &(src, piv_u32) in &ctx.scatter_pairs[ctx.col_ptrs[k]..ctx.col_ptrs[k + 1]] {
                let v = ctx.mat_values[src as usize];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let a = v.abs();

                if a > cmax {
                    cmax = a;
                }

                let piv_r = piv_u32 as usize;
                p_work[piv_r * pw + pc] = v;

                if row_mark[piv_r] != panel_id {
                    row_mark[piv_r] = panel_id;
                    touched_rows[touched_len] = piv_r;
                    touched_len += 1;
                }
            }

            col_max_buf[pc] = cmax;
        }

        for step in &panel.upstream {
            match step {
                RefactorUpdateStep::Supernode {
                    snode_id,
                    active_cols,
                    u_slots,
                } => {
                    let snode = &snodes[*snode_id - snode_base];
                    let sw = snode.width;
                    let h_sub = snode.rows.len() - sw;
                    let active_pw = active_cols.len();

                    if active_pw == 0 {
                        continue;
                    }

                    let mut any_nz = false;

                    if active_pw == pw {
                        for r in 0..sw {
                            let piv_r = snode.rows[r] as usize;
                            let src = &mut p_work[piv_r * pw..(piv_r + 1) * pw];
                            let dst = &mut u_tile[r * pw..(r + 1) * pw];

                            for pc in 0..pw {
                                let v = src[pc];
                                dst[pc] = v;
                                src[pc] = T::ZERO;

                                if v != T::ZERO {
                                    any_nz = true;
                                }
                            }
                        }
                    } else {
                        for r in 0..sw {
                            let piv_r = snode.rows[r] as usize;
                            let src = &mut p_work[piv_r * pw..(piv_r + 1) * pw];
                            let dst = &mut u_tile[r * active_pw..(r + 1) * active_pw];

                            for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                let pc = pc_u16 as usize;
                                let v = src[pc];
                                dst[a_idx] = v;
                                src[pc] = T::ZERO;

                                if v != T::ZERO {
                                    any_nz = true;
                                }
                            }
                        }
                    }

                    if !any_nz {
                        for &(_, _, u_pos) in u_slots {
                            u_values[(u_pos as usize) - u_base] = T::ZERO;
                        }

                        continue;
                    }

                    solve_unit_lower_tile(&snode.l_dense, sw, &mut u_tile, active_pw);

                    for &(r_in_s, a_idx, u_pos) in u_slots {
                        let v = u_tile[(r_in_s as usize) * active_pw + (a_idx as usize)];

                        if !v.is_finite() {
                            panel_nonfinite = true;
                        }

                        u_values[(u_pos as usize) - u_base] = v;
                    }

                    if h_sub > 0 {
                        let l21 = &snode.l_dense[sw * sw..];
                        let use_gemm = h_sub >= 16
                            && ((sw >= 16 && active_pw >= 4) || (sw >= 8 && active_pw >= 6));

                        if use_gemm
                            && gemm_l21_u_tile(
                                l21,
                                &u_tile[..sw * active_pw],
                                &mut t_tile[..h_sub * active_pw],
                                h_sub,
                                sw,
                                active_pw,
                                exec,
                                gemm_stack,
                            )
                        {
                            for r in 0..h_sub {
                                let piv_r = snode.rows[sw + r] as usize;

                                if row_mark[piv_r] != panel_id {
                                    row_mark[piv_r] = panel_id;
                                    touched_rows[touched_len] = piv_r;
                                    touched_len += 1;
                                }

                                let dst = &mut p_work[piv_r * pw..(piv_r + 1) * pw];
                                let t_row = &t_tile[r * active_pw..(r + 1) * active_pw];

                                if active_pw == pw {
                                    for pc in 0..pw {
                                        dst[pc] -= t_row[pc];
                                    }
                                } else {
                                    for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                        let pc = pc_u16 as usize;
                                        dst[pc] -= t_row[a_idx];
                                    }
                                }
                            }
                        } else {
                            for r in 0..h_sub {
                                let piv_r = snode.rows[sw + r] as usize;

                                if row_mark[piv_r] != panel_id {
                                    row_mark[piv_r] = panel_id;
                                    touched_rows[touched_len] = piv_r;
                                    touched_len += 1;
                                }

                                let l_row = &l21[r * sw..(r + 1) * sw];
                                let dst = &mut p_work[piv_r * pw..(piv_r + 1) * pw];

                                for c in 0..sw {
                                    let lrc = l_row[c];

                                    if lrc == T::ZERO {
                                        continue;
                                    }

                                    let neg_l = -lrc;
                                    let u_row = &u_tile[c * active_pw..(c + 1) * active_pw];

                                    if active_pw == pw {
                                        for pc in 0..pw {
                                            dst[pc] =
                                                Arithmetic::mul_add(neg_l, u_row[pc], dst[pc]);
                                        }
                                    } else {
                                        for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                            let pc = pc_u16 as usize;
                                            dst[pc] =
                                                Arithmetic::mul_add(neg_l, u_row[a_idx], dst[pc]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                RefactorUpdateStep::Column { col, u_slots } => {
                    let j = *col as usize;
                    let mut active_cnt = 0usize;
                    let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];
                    let mut active_vals = [T::ZERO; MAX_SUPERNODE_PANEL];
                    let p_row = &mut p_work[j * pw..(j + 1) * pw];

                    for &(pc_u16, u_pos) in u_slots {
                        let pc = pc_u16 as usize;
                        let xj = p_row[pc];
                        p_row[pc] = T::ZERO;

                        if !xj.is_finite() {
                            panel_nonfinite = true;
                        }

                        u_values[(u_pos as usize) - u_base] = xj;

                        if xj != T::ZERO {
                            active_cols[active_cnt] = pc;
                            active_vals[active_cnt] = -xj;
                            active_cnt += 1;
                        }
                    }

                    if active_cnt == 0 {
                        continue;
                    }

                    for l_pos in ctx.l_ptrs[j]..ctx.l_ptrs[j + 1] {
                        let i = ctx.l_indices[l_pos].to_usize();

                        if row_mark[i] != panel_id {
                            row_mark[i] = panel_id;
                            touched_rows[touched_len] = i;
                            touched_len += 1;
                        }

                        let lv = l_values[l_pos - l_base];
                        let dst = &mut p_work[i * pw..(i + 1) * pw];

                        for a_idx in 0..active_cnt {
                            let pc = active_cols[a_idx];
                            dst[pc] = Arithmetic::mul_add(lv, active_vals[a_idx], dst[pc]);
                        }
                    }
                }
            }
        }

        if let Some(sid) = panel.target_snode {
            let s = &mut snodes[sid - snode_base];
            s.l_dense.fill(T::ZERO);

            for pc in 0..pw {
                s.l_dense[pc * pw + pc] = T::ONE;
            }
        }

        let mut intra_idx = 0usize;

        for pc in 0..pw {
            let k = k0 + pc;
            let diag = p_work[k * pw + pc];
            p_work[k * pw + pc] = T::ZERO;
            let diag_abs = diag.abs();
            let l_start = ctx.l_ptrs[k];
            let l_end = ctx.l_ptrs[k + 1];
            let mut max_below = T::Real::ZERO;
            let mut nonfinite = panel_nonfinite || !diag.is_finite();

            for &r_idx in &ctx.l_indices[l_start..l_end] {
                let a = p_work[r_idx.to_usize() * pw + pc].abs();

                if !a.is_finite() {
                    nonfinite = true;
                } else if a > max_below {
                    max_below = a;
                }
            }

            if nonfinite
                || diag == T::ZERO
                || diag_abs < ctx.min_piv
                || diag_abs < ctx.refac_tol * col_max_buf[pc]
                || (max_below > T::Real::ZERO && diag_abs < ctx.piv_tol * max_below)
            {
                for &r in &touched_rows[..touched_len] {
                    p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
                }

                return Ok(true);
            }

            u_diag[k - base_col] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            u_inv_diag[k - base_col] = safe_inv_diag_from(diag, inv_diag);
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
            let target_snode = panel.target_snode;
            let panel_l_base = panel.l_base_pos;

            for l_pos in l_start..l_end {
                let i = ctx.l_indices[l_pos].to_usize();
                let xi = p_work[i * pw + pc];
                p_work[i * pw + pc] = T::ZERO;
                let val = div_with_inv(xi, diag, inv_diag, use_mul);

                if !val.is_finite() {
                    for &r in &touched_rows[..touched_len] {
                        p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
                    }

                    return Ok(true);
                }

                l_values[l_pos - l_base] = val;

                if let Some(sid) = target_snode {
                    let off = panel.l_dense_offsets[l_pos - panel_l_base] as usize;
                    snodes[sid - snode_base].l_dense[off] = val;
                }
            }

            if pc + 1 < pw {
                let mut active_cnt = 0usize;
                let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];
                let mut active_vals = [T::ZERO; MAX_SUPERNODE_PANEL];
                let row_k = &mut p_work[k * pw..(k + 1) * pw];

                for (next_pc, entry) in row_k.iter_mut().enumerate().skip(pc + 1) {
                    let xj = *entry;

                    if !xj.is_finite() {
                        panel_nonfinite = true;
                    }

                    if xj != T::ZERO {
                        *entry = T::ZERO;
                        active_cols[active_cnt] = next_pc;
                        active_vals[active_cnt] = -xj;
                        active_cnt += 1;
                    }
                }

                while intra_idx < panel.intra_u_slots.len()
                    && panel.intra_u_slots[intra_idx].0 as usize == pc
                {
                    let (_, dst_pc, u_pos) = panel.intra_u_slots[intra_idx];
                    let mut val = T::ZERO;

                    for a_idx in 0..active_cnt {
                        if active_cols[a_idx] == dst_pc as usize {
                            val = -active_vals[a_idx];
                            break;
                        }
                    }

                    u_values[(u_pos as usize) - u_base] = val;
                    intra_idx += 1;
                }

                if active_cnt > 0 {
                    for l_pos in l_start..l_end {
                        let i = ctx.l_indices[l_pos].to_usize();

                        if row_mark[i] != panel_id {
                            row_mark[i] = panel_id;
                            touched_rows[touched_len] = i;
                            touched_len += 1;
                        }

                        let lv = l_values[l_pos - l_base];
                        let dst = &mut p_work[i * pw..(i + 1) * pw];

                        for a_idx in 0..active_cnt {
                            let dst_pc = active_cols[a_idx];
                            dst[dst_pc] = Arithmetic::mul_add(lv, active_vals[a_idx], dst[dst_pc]);
                        }
                    }
                }
            }
        }

        for &r in &touched_rows[..touched_len] {
            p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
        }
    }

    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn refactor_snode_etree_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_col: usize,
    snode_base: usize,
    ctx: &LuSnodeRefactorCtx<'_, T, I>,
    snodes: &mut [SupernodePanel<T>],
    l_values: &mut [T],
    u_values: &mut [T],
    u_diag: &mut [T],
    u_inv_diag: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let p_at = |col: usize| ctx.panels.partition_point(|p| p.col_start < col);

    match ctx.etree_plan.nodes[node_idx] {
        LuEtreeTask::Seq { start, end } => refactor_snode_etree_range(
            ctx,
            base_col,
            snode_base,
            p_at(start),
            p_at(end),
            snodes,
            l_values,
            u_values,
            u_diag,
            u_inv_diag,
            exec,
            stack,
        ),
        LuEtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                return refactor_snode_etree_range(
                    ctx,
                    base_col,
                    snode_base,
                    p_at(start),
                    p_at(end),
                    snodes,
                    l_values,
                    u_values,
                    u_diag,
                    u_inv_diag,
                    exec,
                    stack,
                );
            }

            debug_assert_eq!(start, base_col);
            let s_mid_rel = snodes.partition_point(|s| s.col_start < mid);
            let s_sep_rel = snodes.partition_point(|s| s.col_start < sep);

            let left_len = mid - start;
            let right_len = sep - mid;
            let l_base = ctx.l_ptrs[start];
            let l_mid = ctx.l_ptrs[mid] - l_base;
            let l_sep = ctx.l_ptrs[sep] - l_base;
            let u_base = ctx.u_ptrs[start];
            let u_mid = ctx.u_ptrs[mid] - u_base;
            let u_sep = ctx.u_ptrs[sep] - u_base;

            let repivot_children = {
                let (sn_l, rem) = snodes.split_at_mut(s_mid_rel);
                let (sn_r, _) = rem.split_at_mut(s_sep_rel - s_mid_rel);

                let (lv_l, rem) = l_values.split_at_mut(l_mid);
                let (lv_r, _) = rem.split_at_mut(l_sep - l_mid);

                let (uv_l, rem) = u_values.split_at_mut(u_mid);
                let (uv_r, _) = rem.split_at_mut(u_sep - u_mid);

                let (ud_l, rem) = u_diag.split_at_mut(left_len);
                let (ud_r, _) = rem.split_at_mut(right_len);

                let (uid_l, rem) = u_inv_diag.split_at_mut(left_len);
                let (uid_r, _) = rem.split_at_mut(right_len);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| {
                        refactor_snode_etree_node(
                            left, start, snode_base, ctx, sn_l, lv_l, uv_l, ud_l, uid_l, el, sl,
                        )
                    },
                    |er, sr| {
                        refactor_snode_etree_node(
                            right,
                            mid,
                            snode_base + s_mid_rel,
                            ctx,
                            sn_r,
                            lv_r,
                            uv_r,
                            ud_r,
                            uid_r,
                            er,
                            sr,
                        )
                    },
                );

                res_l? | res_r?
            };

            if repivot_children {
                return Ok(true);
            }

            if sep < end {
                return refactor_snode_etree_range(
                    ctx,
                    base_col,
                    snode_base,
                    p_at(sep),
                    p_at(end),
                    snodes,
                    l_values,
                    u_values,
                    u_diag,
                    u_inv_diag,
                    exec,
                    stack,
                );
            }

            Ok(false)
        }
    }
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Zero-allocation parallel fixed-pivot elimination-tree refactorization for blocks whose
    /// pivots remain isolated within their elimination-tree subtrees.
    ///
    /// Returns `Ok(true)` if any column failed stability checks and requires full repivoting.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refactor_block_etree_parallel(
        &mut self,
        col_ptrs: &[usize],
        etree_plan: &LuEtreeParallelPlan,
        mat_values: &[T],
        piv_tol: T::Real,
        refac_tol: T::Real,
        min_piv: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let n = self.size;

        // Fast supernodal SME2 parallel etree refactor when supernode panels are active and
        // fissioned scratch holds the panel working buffers.
        if self.snode_plan.enabled {
            let max_pw = self.snode_plan.max_pw;
            let max_sw = self.snode_plan.max_sw;
            let max_h = self.snode_plan.max_h_sub;
            let per_lane = StackReq::new_aligned::<T>(n * max_pw, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(max_sw * max_pw, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(max_h * max_pw, LANE_ALIGN))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n));

            if stack.can_hold(exec.fission_scratch_req(per_lane)) {
                let ctx = LuSnodeRefactorCtx {
                    n,
                    col_ptrs,
                    scatter_pairs: &self.tape.scatter_pairs,
                    l_ptrs: &self.l_ptrs,
                    l_indices: &self.l_indices,
                    u_ptrs: &self.u_ptrs,
                    u_indices: &self.u_indices,
                    panels: &self.snode_plan.panels,
                    max_pw,
                    max_sw,
                    max_h_sub: max_h,
                    etree_plan,
                    mat_values,
                    piv_tol,
                    refac_tol,
                    min_piv,
                };

                return refactor_snode_etree_node(
                    0,
                    0,
                    0,
                    &ctx,
                    &mut self.snode_plan.snodes,
                    &mut self.l_values,
                    &mut self.u_values,
                    &mut self.u_diag,
                    &mut self.u_inv_diag,
                    exec,
                    stack,
                );
            }
        }

        // Invalidate dense supernode panels when falling back to scalar parallel etree refactor.
        self.snode_plan.enabled = false;

        let ctx = LuRefactorCtx {
            n,
            col_ptrs,
            scatter_pairs: &self.tape.scatter_pairs,
            l_ptrs: &self.l_ptrs,
            l_indices: &self.l_indices,
            u_ptrs: &self.u_ptrs,
            u_indices: &self.u_indices,
            etree_plan,
            mat_values,
            piv_tol,
            refac_tol,
            min_piv,
        };

        refactor_etree_node(
            0,
            0,
            &ctx,
            &mut self.l_values,
            &mut self.u_values,
            &mut self.u_diag,
            &mut self.u_inv_diag,
            exec,
            stack,
        )
    }
}
