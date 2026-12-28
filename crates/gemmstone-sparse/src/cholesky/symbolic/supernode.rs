//! Supernode amalgamation, compressed supernode panel metadata, and parallel supernode scheduling.

use super::{
    MAX_ETREE_PARALLEL_DEPTH, MAX_SUPERNODE_WIDTH, MIN_ETREE_PARALLEL_COLS, NONE,
    PermutedUpperEntry,
};
use crate::index::SparseIndex;
use gemmstone_core::{SolveError, StructureError};

/// CHOLMOD-style relaxed amalgamation width tiers (`nrelax = [4, 16, 48]`).
const RELAX_WIDTH_SMALL: usize = 4;
const RELAX_WIDTH_MED: usize = 16;
const RELAX_WIDTH_LARGE: usize = 48;

/// Static binary fork-join task node over contiguous post-ordered supernode ranges.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SnodeTask {
    /// Factor supernodes `s_start..s_end` sequentially.
    Seq { s_start: usize, s_end: usize },
    /// Factor disjoint independent supernode subtrees `[s_start..s_mid)` and `[s_mid..s_sep)`
    /// concurrently via `Executor::join`, then factor separator supernodes `s_sep..s_end`.
    Fork {
        left: usize,
        right: usize,
        s_start: usize,
        s_mid: usize,
        s_sep: usize,
        s_end: usize,
    },
}

/// Precomputed static fork-join schedule for lock-free, zero-allocation parallel
/// supernodal factorization.
#[derive(Clone, Debug)]
pub(crate) struct SnodeParallelPlan {
    pub(crate) nodes: Vec<SnodeTask>,
}

impl SnodeParallelPlan {
    #[inline]
    pub(crate) fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(SnodeTask::Fork { .. }))
    }
}

/// Pre-resolved lower-triangle input scatter entry mapping `mat.values()` directly into a
/// supernode's column-major dense panel buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LowerPanelEntry {
    pub(crate) panel_offset: usize,
    pub(crate) src_offset: usize,
    pub(crate) mirror_offset: usize,
    pub(crate) conj: bool,
    pub(crate) is_diag: bool,
}

/// Precomputed descendant-to-ancestor update descriptor for left-looking supernodal factorization.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SupernodeUpdate {
    /// Source descendant supernode `k < target_s`.
    pub(crate) src_snode: usize,
    /// Inclusive start index within `src_snode`'s row list where rows enter `target_s`.
    pub(crate) p_start: usize,
    /// Exclusive end index within `src_snode`'s row list where rows leave `target_s`'s diagonal columns.
    pub(crate) p_end: usize,
}

/// Precomputed supernodal symbolic representation shared by supernodal [`crate::SparseCholesky`]
/// and [`crate::SparseLdlt`].
#[derive(Clone, Debug)]
pub(crate) struct SupernodalSymbolic {
    /// Column boundaries (`len == num_snodes + 1`): supernode `s` covers `col_ptrs[s]..col_ptrs[s + 1]`.
    pub(crate) col_ptrs: Vec<usize>,
    /// Supernode elimination tree parent (`NONE` for tree roots).
    pub(crate) parent: Vec<usize>,
    /// Compressed row structure boundaries (`len == num_snodes + 1`) into `rows`.
    pub(crate) row_ptrs: Vec<usize>,
    /// Strictly ascending permuted row indices per supernode (first `w_s` entries are `col_ptrs[s]..col_ptrs[s + 1]`).
    pub(crate) rows: Vec<usize>,
    /// Dense column-major panel value offsets (`len == num_snodes + 1`).
    pub(crate) val_ptrs: Vec<usize>,
    /// Pre-resolved lower-triangle input scatter boundaries (`len == num_snodes + 1`).
    pub(crate) lower_ptrs: Vec<usize>,
    pub(crate) lower_entries: Vec<LowerPanelEntry>,
    /// Precomputed ascending descendant update list boundaries (`len == num_snodes + 1`).
    pub(crate) upd_ptrs: Vec<usize>,
    pub(crate) upd_entries: Vec<SupernodeUpdate>,
    /// Maximum supernode width `max_s w_s` (`<= MAX_SUPERNODE_WIDTH`).
    pub(crate) max_width: usize,
    /// Maximum total rows `max_s m_s` in any supernode panel.
    pub(crate) max_panel_rows: usize,
    /// Maximum off-diagonal rows `max_s (m_s - w_s)` in any supernode panel.
    pub(crate) max_offdiag_rows: usize,
    /// Maximum diagonal columns touched by a single descendant update `max_u (p_end - p_start)`.
    pub(crate) max_upd_cols: usize,
    /// Maximum dense update tile elements `max_u ((m_k - p_start) * (p_end - p_start))`.
    pub(crate) max_upd_elems: usize,
    /// Maximum scaled `A1 * D_k` buffer elements `max_u ((p_end - p_start) * w_k)` for supernodal LDLT.
    pub(crate) max_upd_a1_elems: usize,
    /// Static fork-join parallel schedule over disjoint supernode subtrees.
    pub(crate) snode_plan: SnodeParallelPlan,
}

impl SupernodalSymbolic {
    #[inline]
    pub(crate) fn num_supernodes(&self) -> usize {
        self.col_ptrs.len().saturating_sub(1)
    }

    #[inline]
    pub(crate) fn total_panel_len(&self) -> usize {
        self.val_ptrs.last().copied().unwrap_or(0)
    }
}

#[derive(Clone, Copy)]
struct TempSnode {
    start: usize,
    end: usize,
    nz: usize,
    trap: usize,
}

/// Perform bottom-up fundamental and relaxed supernode amalgamation along connected
/// elimination-tree subtrees.
///
/// Only merges a contiguous child supernode `[a..b)` into its parent `[b..c)` when
/// `etree[b - 1] ∈ [b..c)`, guaranteeing the supernodal inclusion property:
/// every merged supernode `[a..c)` has off-diagonal row set identically equal to
/// `struct(L[:, c - 1])`.
pub(super) fn amalgamate_supernodes(
    n: usize,
    etree: &[usize],
    l_col_ptrs: &[usize],
) -> (Vec<usize>, usize) {
    if n == 0 {
        return (vec![0], 0);
    }

    let total_l_nnz = l_col_ptrs[n];
    // Preserve exact fundamental supernodes (zero relaxed padding) on 1D chains, trees,
    // and narrow bandwidth-<=2 circuits where every column averages <= 2 strict-lower entries.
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

            // Exact fundamental extension (`added_zeros == 0`) always merges up to `MAX_SUPERNODE_WIDTH`.
            // Relaxed Ashcraft–Grimes / CHOLMOD amalgamation (`nrelax = [4, 16, 48]`,
            // `zrelax = [0.80, 0.15, 0.05]`) merges connected subtrees when fill density warrants BLAS-3.
            let allow_merge = added_zeros == 0
                || (allow_relax
                    && (new_w <= RELAX_WIDTH_SMALL
                        || (new_w <= RELAX_WIDTH_MED
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(80))
                        || (new_w <= RELAX_WIDTH_LARGE
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(15))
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
        debug_assert_eq!(s.start, *col_ptrs.last().unwrap());
        let w = s.end - s.start;
        if w > max_w {
            max_w = w;
        }
        col_ptrs.push(s.end);
    }

    debug_assert_eq!(*col_ptrs.last().unwrap(), n);
    (col_ptrs, max_w)
}

/// Build compressed supernode row structures directly from the supernode elimination tree
/// (`O(nnz(B) + nnz(S))`, without materializing simplicial `l_row_indices`), panel storage offsets,
/// pre-resolved lower-triangle input scatter tables, precomputed left-looking descendant update
/// lists, and the parallel supernode fork-join tree plan.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_supernodal_symbolic<I: SparseIndex>(
    n: usize,
    etree: &[usize],
    b_col_ptrs: &[usize],
    b_entries: &[PermutedUpperEntry<I>],
    bl_ptrs: &[usize],
    bl_rows: &[usize],
    l_col_ptrs: &[usize],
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
    let mut first_child = vec![NONE; num_snodes];
    let mut next_sib = vec![NONE; num_snodes];

    for s in 0..num_snodes {
        let last_col = col_ptrs[s + 1] - 1;
        let p_col = etree[last_col];

        if p_col != NONE {
            let p_snode = col_to_snode[p_col];
            debug_assert!(p_snode > s);
            parent[s] = p_snode;
            next_sib[s] = first_child[p_snode];
            first_child[p_snode] = s;
        }
    }

    let total_rows_est: usize = (0..num_snodes)
        .map(|s| {
            let c0 = col_ptrs[s];
            let c1 = col_ptrs[s + 1];
            (c1 - c0) + (l_col_ptrs[c1] - l_col_ptrs[c1 - 1])
        })
        .sum();

    let mut row_ptrs = Vec::with_capacity(num_snodes + 1);
    let mut rows = Vec::with_capacity(total_rows_est);
    let mut val_ptrs = Vec::with_capacity(num_snodes + 1);
    row_ptrs.push(0usize);
    val_ptrs.push(0usize);

    let mut total_vals = 0usize;
    let mut max_panel_rows = 0usize;
    let mut max_offdiag_rows = 0usize;
    let mut row_mark = vec![NONE; n];

    // Construct each supernode's strict-lower tail rows bottom-up from direct `B_lower` entries
    // in `[c0..c1)` unioned with child supernode tails (`r >= c1`).
    for s in 0..num_snodes {
        let c0 = col_ptrs[s];
        let c1 = col_ptrs[s + 1];
        let w = c1 - c0;
        let h_expected = l_col_ptrs[c1] - l_col_ptrs[c1 - 1];

        rows.extend(c0..c1);
        let tail_start = rows.len();

        for c in c0..c1 {
            for &r in &bl_rows[bl_ptrs[c]..bl_ptrs[c + 1]] {
                if r >= c1 && row_mark[r] != s {
                    row_mark[r] = s;
                    rows.push(r);
                }
            }
        }

        let mut ch = first_child[s];
        while ch != NONE {
            let ch_w = col_ptrs[ch + 1] - col_ptrs[ch];
            let ch_tail_start = row_ptrs[ch] + ch_w;
            let ch_tail_end = row_ptrs[ch + 1];

            for pos in ch_tail_start..ch_tail_end {
                let r = rows[pos];

                if r >= c1 && row_mark[r] != s {
                    row_mark[r] = s;
                    rows.push(r);
                }
            }

            ch = next_sib[ch];
        }

        let h = rows.len() - tail_start;
        debug_assert_eq!(h, h_expected);

        if h > 1 {
            rows[tail_start..].sort_unstable();
        }

        row_ptrs.push(rows.len());

        let m = w + h;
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
            conj: false,
            is_diag: false,
        };
        total_lower
    ];
    let mut lower_cursor = lower_ptrs[..num_snodes].to_vec();

    // Monotonic per-supernode cursor into `rows[r0 + w .. r1]`: since `r = col` ascends
    // monotonically from `0` to `n - 1`, total cursor advances across all supernodes are O(|rows|).
    let mut row_cursor: Vec<usize> = (0..num_snodes)
        .map(|s| row_ptrs[s] + (col_ptrs[s + 1] - col_ptrs[s]))
        .collect();

    for col in 0..n {
        let r = col;

        for entry in &b_entries[b_col_ptrs[col]..b_col_ptrs[col + 1]] {
            let c = entry.row.to_usize();
            let s = col_to_snode[c];
            let c0 = col_ptrs[s];
            let c1 = col_ptrs[s + 1];
            let r0 = row_ptrs[s];
            let m = row_ptrs[s + 1] - r0;

            let local_c = c - c0;
            let local_r = if r < c1 {
                r - c0
            } else {
                let mut pos = row_cursor[s];

                while rows[pos] < r {
                    pos += 1;
                }

                debug_assert_eq!(rows[pos], r);
                row_cursor[s] = pos;
                pos - r0
            };

            let dst = lower_cursor[s];
            lower_entries[dst] = LowerPanelEntry {
                panel_offset: local_c * m + local_r,
                src_offset: entry.src_offset,
                mirror_offset: entry.mirror_offset,
                conj: entry.conj,
                is_diag: r == c,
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
        parent,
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

/// Build a static binary fork-join plan over disjoint supernode subtrees.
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

    // Explicitly verify update-source closure so parallel `split_at_mut` slices are provably
    // disjoint across `[s_start..s_mid)` and `[s_mid..s_sep)`.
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

/// Find the most work-balanced supernode cut `s_mid ∈ (s_start..s_sep)` where no supernode in
/// `[s_start..s_mid)` has its supernode parent inside `[s_mid..s_sep)`.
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
