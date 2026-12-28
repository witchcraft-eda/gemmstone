//! Elimination-tree reachability, constrained ordering, supernode amalgamation, and
//! parallel fork-join scheduling for sparse complex-symmetric `LDLᵀ`.

use crate::index::SparseIndex;
use crate::lu::ordering::amd_order_raw;
use gemmstone_core::{SolveError, StructureError};

use super::symbolic::{
    LowerPanelEntry, PermutedSymEntry, SnodeParallelPlan, SnodeTask, SupernodalSymbolic,
    SupernodeUpdate,
};
use super::{MAX_SUPERNODE_WIDTH, NONE};

/// Minimum columns per leaf subtree to fork a parallel supernode task.
const MIN_ETREE_PARALLEL_COLS: usize = 64;
/// Maximum binary fork depth for parallel supernode scheduling.
const MAX_ETREE_PARALLEL_DEPTH: usize = 6;
/// Relaxed amalgamation width tiers (`nrelax = [4, 16, 48]`).
const RELAX_WIDTH_SMALL: usize = 4;
const RELAX_WIDTH_MED: usize = 16;
const RELAX_WIDTH_LARGE: usize = 48;

#[inline]
pub(super) fn ereach_row<I: SparseIndex>(
    k: usize,
    b_col_k: &[PermutedSymEntry<I>],
    etree: &[usize],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
) -> usize {
    let n = etree.len();
    let mut top = n;
    flag[k] = k;

    for entry in b_col_k {
        let mut r = entry.row.to_usize();

        if r >= k {
            continue;
        }

        let mut len = 0usize;

        while r != NONE && flag[r] != k {
            reach_tmp[len] = r;
            len += 1;
            flag[r] = k;
            r = etree[r];
        }

        while len > 0 {
            len -= 1;
            top -= 1;
            s_stack[top] = reach_tmp[len];
        }
    }

    top
}

pub(super) fn partitioned_amd_order<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    is_primal: &[bool],
) -> Vec<usize> {
    let mut deg = vec![0usize; n];

    for u in 0..n {
        for &v_i in &indices[ptrs[u].to_usize()..ptrs[u + 1].to_usize()] {
            let v = v_i.to_usize();

            if v != u {
                deg[u] += 1;
                deg[v] += 1;
            }
        }
    }

    let mut sym_ptrs = vec![0usize; n + 1];

    for u in 0..n {
        sym_ptrs[u + 1] = sym_ptrs[u] + deg[u];
    }

    let mut sym_adj = vec![0usize; sym_ptrs[n]];
    let mut cur = sym_ptrs[..n].to_vec();

    for u in 0..n {
        for &v_i in &indices[ptrs[u].to_usize()..ptrs[u + 1].to_usize()] {
            let v = v_i.to_usize();

            if v != u {
                sym_adj[cur[u]] = v;
                cur[u] += 1;
                sym_adj[cur[v]] = u;
                cur[v] += 1;
            }
        }
    }

    let mut adj_end = vec![0usize; n];

    for u in 0..n {
        let s = sym_ptrs[u];
        let e = sym_ptrs[u + 1];
        sym_adj[s..e].sort_unstable();
        let mut write = s;
        let mut prev = NONE;

        for idx in s..e {
            let v = sym_adj[idx];

            if v != prev {
                sym_adj[write] = v;
                write += 1;
                prev = v;
            }
        }

        adj_end[u] = write;
    }

    let mut local_id = vec![0usize; n];
    let mut tier_of = vec![0usize; n];
    let mut tier_tag = 0usize;

    let mut order_tier = |nodes: &[usize], eliminated: &[bool]| -> Vec<usize> {
        let m = nodes.len();

        if m <= 1 {
            return nodes.to_vec();
        }

        if m == 2 {
            let u0 = nodes[0];
            let u1 = nodes[1];
            let rem_deg = |u: usize| -> usize {
                sym_adj[sym_ptrs[u]..adj_end[u]]
                    .iter()
                    .filter(|&&w| !eliminated[w])
                    .count()
            };

            if rem_deg(u1) < rem_deg(u0) {
                return vec![u1, u0];
            }

            return vec![u0, u1];
        }

        tier_tag += 1;
        let tag = tier_tag;

        for (i, &u) in nodes.iter().enumerate() {
            tier_of[u] = tag;
            local_id[u] = i;
        }

        let mut sub_ptrs = Vec::with_capacity(m + 1);
        let mut sub_idx = Vec::new();
        sub_ptrs.push(0usize);

        for &orig_u in nodes {
            for &orig_v in &sym_adj[sym_ptrs[orig_u]..adj_end[orig_u]] {
                if tier_of[orig_v] == tag {
                    sub_idx.push(local_id[orig_v]);
                }
            }

            sub_ptrs.push(sub_idx.len());
        }

        let local_perm = amd_order_raw(m, &sub_ptrs, &sub_idx);
        local_perm.into_iter().map(|lp| nodes[lp]).collect()
    };

    let mut primal = Vec::new();
    let mut queued = vec![false; n];
    let mut eliminated = vec![false; n];

    for (v, &p) in is_primal.iter().enumerate() {
        if p {
            primal.push(v);
            queued[v] = true;
        }
    }

    let mut out = Vec::with_capacity(n);
    let ordered_primal = order_tier(&primal, &eliminated);

    for &v in &ordered_primal {
        eliminated[v] = true;
    }

    out.extend_from_slice(&ordered_primal);
    let mut frontier = ordered_primal;

    while !frontier.is_empty() && out.len() < n {
        let mut next_tier = Vec::new();

        for &u in &frontier {
            for &v in &sym_adj[sym_ptrs[u]..adj_end[u]] {
                if !queued[v] {
                    queued[v] = true;
                    next_tier.push(v);
                }
            }
        }

        if next_tier.is_empty() {
            break;
        }

        next_tier.sort_unstable();
        let ordered_tier = order_tier(&next_tier, &eliminated);

        for &v in &ordered_tier {
            eliminated[v] = true;
        }

        out.extend_from_slice(&ordered_tier);
        frontier = ordered_tier;
    }

    if out.len() < n {
        let rem: Vec<usize> = (0..n).filter(|&v| !queued[v]).collect();
        let ordered_rem = order_tier(&rem, &eliminated);
        out.extend_from_slice(&ordered_rem);
    }

    debug_assert_eq!(out.len(), n);
    out
}

pub(super) fn compute_permuted_etree_postorder<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    perm: &[usize],
) -> Vec<usize> {
    let mut inv_p = vec![0usize; n];

    for (k, &orig) in perm.iter().enumerate() {
        inv_p[orig] = k;
    }

    let mut upper_counts = vec![0usize; n];

    for lane in 0..n {
        let u = inv_p[lane];

        for &m_i in &indices[ptrs[lane].to_usize()..ptrs[lane + 1].to_usize()] {
            let v = inv_p[m_i.to_usize()];

            if u < v {
                upper_counts[v] += 1;
            } else if v < u {
                upper_counts[u] += 1;
            }
        }
    }

    let mut up_ptrs = vec![0usize; n + 1];

    for k in 0..n {
        up_ptrs[k + 1] = up_ptrs[k] + upper_counts[k];
    }

    let mut up_rows = vec![0usize; up_ptrs[n]];
    let mut cursor = up_ptrs[..n].to_vec();

    for lane in 0..n {
        let u = inv_p[lane];

        for &m_i in &indices[ptrs[lane].to_usize()..ptrs[lane + 1].to_usize()] {
            let v = inv_p[m_i.to_usize()];

            if u < v {
                up_rows[cursor[v]] = u;
                cursor[v] += 1;
            } else if v < u {
                up_rows[cursor[u]] = v;
                cursor[u] += 1;
            }
        }
    }

    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];

    for k in 0..n {
        for &i in &up_rows[up_ptrs[k]..up_ptrs[k + 1]] {
            let mut r = i;

            while r != NONE && r < k {
                let next = ancestor[r];
                ancestor[r] = k;

                if next == NONE {
                    parent[r] = k;
                    break;
                }

                r = next;
            }
        }
    }

    let mut first_child = vec![NONE; n];
    let mut next_sib = vec![NONE; n];

    for j in (0..n).rev() {
        let p = parent[j];

        if p != NONE {
            next_sib[j] = first_child[p];
            first_child[p] = j;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut dfs_stack = Vec::with_capacity(n);
    let mut child_cursor = first_child;

    for (root, &p) in parent.iter().enumerate() {
        if p != NONE {
            continue;
        }

        dfs_stack.push(root);

        while let Some(&u) = dfs_stack.last() {
            let ch = child_cursor[u];

            if ch != NONE {
                child_cursor[u] = next_sib[ch];
                dfs_stack.push(ch);
            } else {
                dfs_stack.pop();
                post.push(u);
            }
        }
    }

    debug_assert_eq!(post.len(), n);
    post
}

#[derive(Clone, Copy)]
struct TempSnode {
    start: usize,
    end: usize,
    nz: usize,
    trap: usize,
}

pub(super) fn amalgamate_supernodes(
    n: usize,
    etree: &[usize],
    l_col_ptrs: &[usize],
) -> (Vec<usize>, usize) {
    if n == 0 {
        return (vec![0], 0);
    }

    let total_l_nnz = l_col_ptrs[n];
    let allow_relax = total_l_nnz > n.saturating_mul(2);
    let mut stack: Vec<TempSnode> = Vec::with_capacity(n);

    for j in 0..n {
        let h_c = l_col_ptrs[j + 1] - l_col_ptrs[j];
        let mut cur = TempSnode {
            start: j,
            end: j + 1,
            nz: 1 + h_c,
            trap: 1 + h_c,
        };

        while let Some(&top) = stack.last() {
            debug_assert_eq!(top.end, cur.start);
            let p_top = etree[top.end - 1];

            if p_top == NONE || p_top < cur.start || p_top >= cur.end {
                break;
            }

            let new_w = cur.end - top.start;

            if new_w > MAX_SUPERNODE_WIDTH {
                break;
            }

            let h_cur = l_col_ptrs[cur.end] - l_col_ptrs[cur.end - 1];
            let new_trap = new_w * (new_w + 1) / 2 + new_w * h_cur;
            let new_nz = top.nz + cur.nz;
            debug_assert!(new_trap >= new_nz);
            let new_zeros = new_trap - new_nz;
            let added_zeros = new_trap.saturating_sub(top.trap + cur.trap);

            let allow_merge = added_zeros == 0
                || (allow_relax
                    && (new_w <= RELAX_WIDTH_SMALL
                        || (new_w <= RELAX_WIDTH_MED
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(25))
                        || (new_w <= RELAX_WIDTH_LARGE
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(10))
                        || new_zeros.saturating_mul(100) <= new_trap.saturating_mul(5)));

            if !allow_merge {
                break;
            }

            stack.pop();
            cur = TempSnode {
                start: top.start,
                end: cur.end,
                nz: new_nz,
                trap: new_trap,
            };
        }

        stack.push(cur);
    }

    let mut col_ptrs = Vec::with_capacity(stack.len() + 1);
    col_ptrs.push(0usize);
    let mut max_w = 0usize;

    for s in &stack {
        let w = s.end - s.start;

        if w > max_w {
            max_w = w;
        }

        col_ptrs.push(s.end);
    }

    debug_assert_eq!(*col_ptrs.last().unwrap(), n);
    (col_ptrs, max_w)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_supernodal_symbolic<I: SparseIndex>(
    n: usize,
    etree: &[usize],
    b_col_ptrs: &[usize],
    b_entries: &[PermutedSymEntry<I>],
    l_col_ptrs: &[usize],
    l_row_indices: &[I],
    col_ptrs: Vec<usize>,
    max_width: usize,
) -> Result<SupernodalSymbolic, SolveError> {
    let num_snodes = col_ptrs.len().saturating_sub(1);
    let mut col_to_snode = vec![0usize; n];

    for s in 0..num_snodes {
        for slot in &mut col_to_snode[col_ptrs[s]..col_ptrs[s + 1]] {
            *slot = s;
        }
    }

    let mut parent = vec![NONE; num_snodes];

    for (s, slot) in parent.iter_mut().enumerate() {
        let last_col = col_ptrs[s + 1] - 1;
        let p_col = etree[last_col];

        if p_col != NONE {
            let p_snode = col_to_snode[p_col];
            debug_assert!(p_snode > s);
            *slot = p_snode;
        }
    }

    let mut row_ptrs = Vec::with_capacity(num_snodes + 1);
    let mut rows = Vec::new();
    let mut val_ptrs = Vec::with_capacity(num_snodes + 1);
    row_ptrs.push(0usize);
    val_ptrs.push(0usize);

    let mut total_vals = 0usize;
    let mut max_panel_rows = 0usize;
    let mut max_offdiag_rows = 0usize;

    for s in 0..num_snodes {
        let c0 = col_ptrs[s];
        let c1 = col_ptrs[s + 1];
        let w = c1 - c0;
        let tail_start = l_col_ptrs[c1 - 1];
        let tail_end = l_col_ptrs[c1];
        let h = tail_end - tail_start;
        let m = w + h;

        rows.reserve(m);
        rows.extend(c0..c1);

        for &r_i in &l_row_indices[tail_start..tail_end] {
            rows.push(r_i.to_usize());
        }

        row_ptrs.push(rows.len());

        let panel_elems = m.checked_mul(w).ok_or(StructureError::IndexOverflow)?;
        total_vals = total_vals
            .checked_add(panel_elems)
            .ok_or(StructureError::IndexOverflow)?;
        val_ptrs.push(total_vals);

        if m > max_panel_rows {
            max_panel_rows = m;
        }

        if h > max_offdiag_rows {
            max_offdiag_rows = h;
        }
    }

    // Build pre-resolved lower-triangle input scatter table grouped by owning supernode.
    let mut lower_counts = vec![0usize; num_snodes];

    for col in 0..n {
        for entry in &b_entries[b_col_ptrs[col]..b_col_ptrs[col + 1]] {
            let c = entry.row.to_usize();
            lower_counts[col_to_snode[c]] += 1;
        }
    }

    let mut lower_ptrs = Vec::with_capacity(num_snodes + 1);
    lower_ptrs.push(0usize);
    let mut total_lower = 0usize;

    for &cnt in &lower_counts {
        total_lower += cnt;
        lower_ptrs.push(total_lower);
    }

    let mut lower_entries = vec![
        LowerPanelEntry {
            panel_offset: 0,
            src_offset: 0,
            mirror_offset: NONE,
        };
        total_lower
    ];
    let mut lower_cursor = lower_ptrs[..num_snodes].to_vec();

    for col in 0..n {
        let r = col;

        for entry in &b_entries[b_col_ptrs[col]..b_col_ptrs[col + 1]] {
            let c = entry.row.to_usize();
            let s = col_to_snode[c];
            let c0 = col_ptrs[s];
            let c1 = col_ptrs[s + 1];
            let w = c1 - c0;
            let r0 = row_ptrs[s];
            let r1 = row_ptrs[s + 1];
            let m = r1 - r0;

            let local_c = c - c0;
            let local_r = if r < c1 {
                r - c0
            } else {
                let pos = rows[r0 + w..r1]
                    .binary_search(&r)
                    .expect("lower input entry must lie in supernode row structure");
                w + pos
            };

            let dst = lower_cursor[s];
            lower_entries[dst] = LowerPanelEntry {
                panel_offset: local_c * m + local_r,
                src_offset: entry.src_offset,
                mirror_offset: entry.mirror_offset,
            };
            lower_cursor[s] = dst + 1;
        }
    }

    debug_assert_eq!(lower_cursor, lower_ptrs[1..]);

    // Build precomputed ascending descendant update lists for each target supernode.
    let mut upd_counts = vec![0usize; num_snodes];

    for k in 0..num_snodes {
        let w_k = col_ptrs[k + 1] - col_ptrs[k];
        let k_rows = &rows[row_ptrs[k]..row_ptrs[k + 1]];
        let m_k = k_rows.len();
        let mut p = w_k;

        while p < m_k {
            let target_s = col_to_snode[k_rows[p]];
            let target_end = col_ptrs[target_s + 1];

            while p < m_k && k_rows[p] < target_end {
                p += 1;
            }

            upd_counts[target_s] += 1;
        }
    }

    let mut upd_ptrs = Vec::with_capacity(num_snodes + 1);
    upd_ptrs.push(0usize);
    let mut total_upds = 0usize;

    for &cnt in &upd_counts {
        total_upds += cnt;
        upd_ptrs.push(total_upds);
    }

    let mut upd_entries = vec![
        SupernodeUpdate {
            src_snode: 0,
            p_start: 0,
            p_end: 0,
        };
        total_upds
    ];
    let mut upd_cursor = upd_ptrs[..num_snodes].to_vec();
    let mut max_upd_cols = 0usize;
    let mut max_upd_elems = 0usize;
    let mut max_upd_a1_elems = 0usize;

    for k in 0..num_snodes {
        let w_k = col_ptrs[k + 1] - col_ptrs[k];
        let k_rows = &rows[row_ptrs[k]..row_ptrs[k + 1]];
        let m_k = k_rows.len();
        let mut p = w_k;

        while p < m_k {
            let target_s = col_to_snode[k_rows[p]];
            let target_end = col_ptrs[target_s + 1];
            let p_start = p;

            while p < m_k && k_rows[p] < target_end {
                p += 1;
            }

            let p_end = p;
            let r_top = p_end - p_start;
            let r_tot = m_k - p_start;

            if r_top > max_upd_cols {
                max_upd_cols = r_top;
            }

            let upd_elems = r_tot.saturating_mul(r_top);

            if upd_elems > max_upd_elems {
                max_upd_elems = upd_elems;
            }

            let a1_elems = r_top.saturating_mul(w_k);

            if a1_elems > max_upd_a1_elems {
                max_upd_a1_elems = a1_elems;
            }

            let dst = upd_cursor[target_s];
            upd_entries[dst] = SupernodeUpdate {
                src_snode: k,
                p_start,
                p_end,
            };
            upd_cursor[target_s] = dst + 1;
        }
    }

    debug_assert_eq!(upd_cursor, upd_ptrs[1..]);

    let snode_plan = build_snode_parallel_plan(
        num_snodes,
        &parent,
        &col_ptrs,
        &val_ptrs,
        &upd_ptrs,
        &upd_entries,
    );

    Ok(SupernodalSymbolic {
        col_ptrs,
        row_ptrs,
        rows,
        val_ptrs,
        lower_ptrs,
        lower_entries,
        upd_ptrs,
        upd_entries,
        max_width,
        max_panel_rows,
        max_offdiag_rows,
        max_upd_cols,
        max_upd_elems,
        max_upd_a1_elems,
        snode_plan,
    })
}

fn build_snode_parallel_plan(
    num_snodes: usize,
    parent: &[usize],
    col_ptrs: &[usize],
    val_ptrs: &[usize],
    upd_ptrs: &[usize],
    upd_entries: &[SupernodeUpdate],
) -> SnodeParallelPlan {
    let mut nodes = Vec::new();

    if num_snodes == 0 {
        return SnodeParallelPlan { nodes };
    }

    build_snode_node(
        0,
        num_snodes,
        0,
        parent,
        col_ptrs,
        val_ptrs,
        upd_ptrs,
        upd_entries,
        &mut nodes,
    );

    SnodeParallelPlan { nodes }
}

#[allow(clippy::too_many_arguments)]
fn build_snode_node(
    s_start: usize,
    s_end: usize,
    depth: usize,
    parent: &[usize],
    col_ptrs: &[usize],
    val_ptrs: &[usize],
    upd_ptrs: &[usize],
    upd_entries: &[SupernodeUpdate],
    nodes: &mut Vec<SnodeTask>,
) -> usize {
    let my_idx = nodes.len();
    nodes.push(SnodeTask::Seq { s_start, s_end });

    let col_start = col_ptrs[s_start];
    let col_end = col_ptrs[s_end];
    let col_len = col_end - col_start;

    if depth >= MAX_ETREE_PARALLEL_DEPTH
        || col_len < 2 * MIN_ETREE_PARALLEL_COLS
        || s_end - s_start < 2
    {
        return my_idx;
    }

    let min_cols = (col_len / 2).max(2 * MIN_ETREE_PARALLEL_COLS);
    let s_sep_floor = (s_start..=s_end)
        .find(|&s| col_ptrs[s] - col_start >= min_cols)
        .unwrap_or(s_end);

    let mut best_split: Option<(usize, usize)> = None;
    let mut s_sep = s_end;
    let mut checked = 0usize;

    while s_sep >= s_sep_floor && checked < 64 {
        checked += 1;

        if let Some(s_mid) = find_balanced_snode_cut(s_start, s_sep, parent, col_ptrs, val_ptrs) {
            best_split = Some((s_mid, s_sep));
            break;
        }

        if s_sep <= s_sep_floor {
            break;
        }

        let step = if checked < 16 {
            1
        } else {
            ((s_sep - s_sep_floor) / 16).max(1)
        };

        if s_sep < step {
            break;
        }

        s_sep -= step;
    }

    let Some((s_mid, s_sep)) = best_split else {
        return my_idx;
    };

    for s in s_start..s_mid {
        for u in &upd_entries[upd_ptrs[s]..upd_ptrs[s + 1]] {
            if u.src_snode < s_start || u.src_snode >= s {
                return my_idx;
            }
        }
    }

    for s in s_mid..s_sep {
        for u in &upd_entries[upd_ptrs[s]..upd_ptrs[s + 1]] {
            if u.src_snode < s_mid || u.src_snode >= s {
                return my_idx;
            }
        }
    }

    let left = build_snode_node(
        s_start,
        s_mid,
        depth + 1,
        parent,
        col_ptrs,
        val_ptrs,
        upd_ptrs,
        upd_entries,
        nodes,
    );
    let right = build_snode_node(
        s_mid,
        s_sep,
        depth + 1,
        parent,
        col_ptrs,
        val_ptrs,
        upd_ptrs,
        upd_entries,
        nodes,
    );

    nodes[my_idx] = SnodeTask::Fork {
        left,
        right,
        s_start,
        s_mid,
        s_sep,
        s_end,
    };

    my_idx
}

fn find_balanced_snode_cut(
    s_start: usize,
    s_sep: usize,
    parent: &[usize],
    col_ptrs: &[usize],
    val_ptrs: &[usize],
) -> Option<usize> {
    let c_start = col_ptrs[s_start];
    let c_sep = col_ptrs[s_sep];
    let total_work = (val_ptrs[s_sep] - val_ptrs[s_start]) + (c_sep - c_start);

    let mut running_max = s_start;
    let mut best_mid: Option<usize> = None;
    let mut best_imbalance = usize::MAX;

    for (s, &p) in parent.iter().enumerate().take(s_sep).skip(s_start) {
        let target = if p != NONE && p < s_sep { p } else { s };

        if target > running_max {
            running_max = target;
        }

        let s_mid = s + 1;

        if s_mid < s_sep
            && col_ptrs[s_mid] - c_start >= MIN_ETREE_PARALLEL_COLS
            && c_sep - col_ptrs[s_mid] >= MIN_ETREE_PARALLEL_COLS
            && running_max < s_mid
        {
            let left_work = (val_ptrs[s_mid] - val_ptrs[s_start]) + (col_ptrs[s_mid] - c_start);
            let right_work = total_work.saturating_sub(left_work);
            let imbalance = left_work.abs_diff(right_work);

            if imbalance < best_imbalance {
                best_imbalance = imbalance;
                best_mid = Some(s_mid);
            }
        }
    }

    best_mid
}
