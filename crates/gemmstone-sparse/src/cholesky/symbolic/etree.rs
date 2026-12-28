//! Elimination tree construction, post-ordering, Gilbert–Ng–Peyton column counts, reach,
//! and static binary fork-join parallel scheduling.

use super::{MAX_ETREE_PARALLEL_DEPTH, MIN_ETREE_PARALLEL_COLS, NONE, PermutedUpperEntry};
use crate::index::SparseIndex;

/// Static binary fork-join task node over contiguous post-ordered elimination-tree column ranges.
#[derive(Clone, Copy, Debug)]
pub(crate) enum EtreeTask {
    /// Factor columns `start..end` sequentially.
    Seq { start: usize, end: usize },
    /// Factor disjoint independent subtrees `[start..mid)` and `[mid..sep)` concurrently via
    /// `Executor::join`, then factor separator columns `sep..end` sequentially.
    Fork {
        left: usize,
        right: usize,
        start: usize,
        mid: usize,
        sep: usize,
        end: usize,
    },
}

/// Precomputed static fork-join schedule for lock-free, zero-allocation parallel
/// [`crate::SparseCholesky`] and [`crate::SparseLdlt`] factorization.
#[derive(Clone, Debug)]
pub(crate) struct EtreeParallelPlan {
    pub(crate) nodes: Vec<EtreeTask>,
}

impl EtreeParallelPlan {
    pub(super) fn empty() -> Self {
        Self { nodes: Vec::new() }
    }

    #[inline]
    pub(crate) fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(EtreeTask::Fork { .. }))
    }
}

/// Compute the topological reach of row `k` in `L` (`s_stack[top..n]`), returning `top`.
///
/// Every child `j` precedes all of its ancestors in `s_stack[top..n]`.
#[inline]
pub(crate) fn ereach_row<I: SparseIndex>(
    k: usize,
    b_col_k: &[PermutedUpperEntry<I>],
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

/// Compute the topological reach of row `k` inside the closed subtree `[base_col .. base_col + len)`.
///
/// Every index visited satisfies `base_col <= r < k`, and `flag` / `reach_tmp` / `s_stack` have
/// length `len` indexed by `r - base_col`. Returned `s_stack[top..len]` holds absolute column IDs.
#[inline]
pub(crate) fn ereach_row_shifted<I: SparseIndex>(
    k: usize,
    base_col: usize,
    b_col_k: &[PermutedUpperEntry<I>],
    etree: &[usize],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
) -> usize {
    let len = flag.len();
    let mut top = len;
    flag[k - base_col] = k;

    for entry in b_col_k {
        let mut r = entry.row.to_usize();
        if r >= k {
            continue;
        }
        debug_assert!(r >= base_col);
        let mut rlen = 0usize;
        while r != NONE && r >= base_col && flag[r - base_col] != k {
            reach_tmp[rlen] = r;
            rlen += 1;
            flag[r - base_col] = k;
            r = etree[r];
        }
        while rlen > 0 {
            rlen -= 1;
            top -= 1;
            s_stack[top] = reach_tmp[rlen];
        }
    }

    top
}

/// Build a static binary fork-join plan over disjoint elimination-tree subtrees.
pub(super) fn build_etree_parallel_plan<I: SparseIndex>(
    n: usize,
    etree: &[usize],
    b_col_ptrs: &[usize],
    b_entries: &[PermutedUpperEntry<I>],
    l_col_ptrs: &[usize],
) -> EtreeParallelPlan {
    let mut nodes = Vec::new();
    if n == 0 {
        return EtreeParallelPlan { nodes };
    }

    build_etree_node(
        0, n, 0, etree, b_col_ptrs, b_entries, l_col_ptrs, &mut nodes,
    );

    EtreeParallelPlan { nodes }
}

#[allow(clippy::too_many_arguments)]
fn build_etree_node<I: SparseIndex>(
    start: usize,
    end: usize,
    depth: usize,
    etree: &[usize],
    b_col_ptrs: &[usize],
    b_entries: &[PermutedUpperEntry<I>],
    l_col_ptrs: &[usize],
    nodes: &mut Vec<EtreeTask>,
) -> usize {
    let my_idx = nodes.len();
    nodes.push(EtreeTask::Seq { start, end });

    let len = end - start;
    if depth >= MAX_ETREE_PARALLEL_DEPTH || len < 2 * MIN_ETREE_PARALLEL_COLS {
        return my_idx;
    }

    // Peel off a top separator chain `[sep..end)` (at most half the range) to expose >= 2
    // independent subtrees in `[start..sep)`.
    let min_sep = start + 2 * MIN_ETREE_PARALLEL_COLS;
    let sep_floor = (start + len / 2).max(min_sep);
    let mut best_split: Option<(usize, usize)> = None;

    // Candidate separators: start at `end` (disconnected roots), then walk down single-child
    // chain from `end - 1` if applicable, plus stride-sampled check up to `sep_floor`.
    let mut sep = end;
    let mut checked = 0usize;
    while sep >= sep_floor && checked < 64 {
        checked += 1;
        if let Some(mid) = find_balanced_independent_cut(start, sep, etree, l_col_ptrs) {
            best_split = Some((mid, sep));
            break;
        }
        // Step down along the top separator chain.
        let step = if checked < 16 {
            1
        } else {
            ((sep - sep_floor) / 16).max(1)
        };
        if sep < step {
            break;
        }
        sep -= step;
    }

    let Some((mid, sep)) = best_split else {
        return my_idx;
    };

    // Double-check the exact disjointness invariant on `b_entries` so `split_at_mut` and
    // `ereach_row_shifted` are provably closed over `[start..mid)` and `[mid..sep)`.
    for k in start..mid {
        for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
            if entry.row.to_usize() < start {
                return my_idx;
            }
        }
    }
    for k in mid..sep {
        for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
            if entry.row.to_usize() < mid {
                return my_idx;
            }
        }
    }

    let left = build_etree_node(
        start,
        mid,
        depth + 1,
        etree,
        b_col_ptrs,
        b_entries,
        l_col_ptrs,
        nodes,
    );
    let right = build_etree_node(
        mid,
        sep,
        depth + 1,
        etree,
        b_col_ptrs,
        b_entries,
        l_col_ptrs,
        nodes,
    );

    nodes[my_idx] = EtreeTask::Fork {
        left,
        right,
        start,
        mid,
        sep,
        end,
    };

    my_idx
}

/// Find the most work-balanced cut `mid ∈ [start + MIN ..= sep - MIN]` such that no column in
/// `[start..mid)` has an `etree` parent inside `[mid..sep)`.
fn find_balanced_independent_cut(
    start: usize,
    sep: usize,
    etree: &[usize],
    l_col_ptrs: &[usize],
) -> Option<usize> {
    let total_work = (l_col_ptrs[sep] - l_col_ptrs[start]) + (sep - start);
    let mut running_max = start;
    let mut best_mid: Option<usize> = None;
    let mut best_imbalance = usize::MAX;

    for (j, &p) in etree.iter().enumerate().take(sep).skip(start) {
        let target = if p != NONE && p < sep { p } else { j };
        if target > running_max {
            running_max = target;
        }

        let mid = j + 1;
        if mid >= start + MIN_ETREE_PARALLEL_COLS
            && sep - mid >= MIN_ETREE_PARALLEL_COLS
            && running_max < mid
        {
            let left_work = (l_col_ptrs[mid] - l_col_ptrs[start]) + (mid - start);
            let right_work = total_work.saturating_sub(left_work);
            let imbalance = left_work.abs_diff(right_work);
            if imbalance < best_imbalance {
                best_imbalance = imbalance;
                best_mid = Some(mid);
            }
        }
    }

    best_mid
}

/// Compute iterative DFS post-ordering of a rooted forest `parent[0..n]`, returning
/// `(post, post_parent)` where `post[new_k]` is the old node placed at `new_k` and
/// `post_parent[new_k]` is its remapped parent in post-order coordinates.
fn etree_postorder(parent: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let n = parent.len();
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

    let mut inv_post = vec![0usize; n];
    for (new_k, &old_k) in post.iter().enumerate() {
        inv_post[old_k] = new_k;
    }

    let mut post_parent = vec![NONE; n];
    for new_k in 0..n {
        let old_p = parent[post[new_k]];

        if old_p != NONE {
            post_parent[new_k] = inv_post[old_p];
        }
    }

    (post, post_parent)
}

/// Compute an iterative DFS post-ordering of the elimination tree of `P * (A + A^T) * P^T`,
/// returning `(post, post_etree)` so the caller reuses the exact post-ordered `etree` directly.
pub(super) fn compute_permuted_etree_postorder<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    perm: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut inv_p = vec![0usize; n];
    for (k, &orig) in perm.iter().enumerate() {
        inv_p[orig] = k;
    }

    // Build upper-triangular adjacency lists of `P * (A + A^T) * P^T`.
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

    // Liu's path-compressed elimination tree construction.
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

    etree_postorder(&parent)
}

/// Build the elimination tree of `B` in `O(nnz(B) * α(n))` via Liu's path-compressed algorithm.
pub(super) fn compute_etree_from_b<I: SparseIndex>(
    n: usize,
    b_col_ptrs: &[usize],
    b_entries: &[PermutedUpperEntry<I>],
) -> Vec<usize> {
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];

    for k in 0..n {
        for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
            let mut r = entry.row.to_usize();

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

    parent
}

/// Transpose the strict upper triangle `b_entries` (`row < col`) into strict lower CSC columns
/// `(bl_ptrs, bl_rows)` in `O(n + nnz(B))` with strictly ascending rows in each column.
pub(super) fn build_strict_lower_b<I: SparseIndex>(
    n: usize,
    b_col_ptrs: &[usize],
    b_entries: &[PermutedUpperEntry<I>],
) -> (Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; n];

    for k in 0..n {
        for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
            let j = entry.row.to_usize();

            if j < k {
                counts[j] += 1;
            }
        }
    }

    let mut bl_ptrs = Vec::with_capacity(n + 1);
    bl_ptrs.push(0usize);
    let mut total = 0usize;

    for &c in &counts {
        total += c;
        bl_ptrs.push(total);
    }

    let mut bl_rows = vec![0usize; total];
    let mut cursor = bl_ptrs[..n].to_vec();

    for k in 0..n {
        for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
            let j = entry.row.to_usize();

            if j < k {
                let dst = cursor[j];
                bl_rows[dst] = k;
                cursor[j] = dst + 1;
            }
        }
    }

    (bl_ptrs, bl_rows)
}

#[inline]
fn dsu_find(ancestor: &mut [usize], mut x: usize) -> usize {
    let mut r = x;

    while ancestor[r] != r {
        r = ancestor[r];
    }

    while x != r {
        let next = ancestor[x];
        ancestor[x] = r;
        x = next;
    }

    r
}

/// Compute exact strict-lower column counts `l_col_counts[0..n]` of `L` in `O(nnz(B) * α(n))`
/// using the Gilbert–Ng–Peyton skeleton-graph / Tarjan offline LCA algorithm (`cs_counts`).
pub(super) fn compute_l_col_counts_gnp(
    n: usize,
    etree: &[usize],
    etree_is_postordered: bool,
    bl_ptrs: &[usize],
    bl_rows: &[usize],
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }

    let (post_opt, post_parent_owned);
    let post_parent: &[usize] = if etree_is_postordered {
        post_opt = None;
        etree
    } else {
        let (post, pp) = etree_postorder(etree);
        let mut inv_post = vec![0usize; n];
        for (pk, &old_k) in post.iter().enumerate() {
            inv_post[old_k] = pk;
        }
        post_opt = Some((post, inv_post));
        post_parent_owned = pp;
        &post_parent_owned
    };

    // First (smallest) descendant of every node in post-order coordinates (`O(n)`).
    let mut first = vec![NONE; n];
    for pk in 0..n {
        let mut r = pk;

        while r != NONE && first[r] == NONE {
            first[r] = pk;
            r = post_parent[r];
        }
    }

    let mut delta = vec![0isize; n];
    let mut maxfirst = vec![NONE; n];
    let mut prevleaf = vec![NONE; n];
    let mut ancestor: Vec<usize> = (0..n).collect();

    if let Some((ref post, ref inv_post)) = post_opt {
        for pk in 0..n {
            let j = post[pk];
            let f_pk = first[pk];

            for &i in &bl_rows[bl_ptrs[j]..bl_ptrs[j + 1]] {
                let pi = inv_post[i];
                debug_assert!(pi > pk);

                let prev = prevleaf[pi];

                if prev == NONE {
                    delta[pk] += 1;
                    delta[pi] -= 1;
                    prevleaf[pi] = pk;
                } else if f_pk > maxfirst[pi] {
                    let q = dsu_find(&mut ancestor, prev);
                    delta[pk] += 1;
                    delta[q] -= 1;
                    prevleaf[pi] = pk;
                }

                maxfirst[pi] = pk;
            }

            let p = post_parent[pk];
            if p != NONE {
                ancestor[pk] = p;
            }
        }
    } else {
        for pk in 0..n {
            let f_pk = first[pk];

            for &pi in &bl_rows[bl_ptrs[pk]..bl_ptrs[pk + 1]] {
                debug_assert!(pi > pk);

                let prev = prevleaf[pi];

                if prev == NONE {
                    delta[pk] += 1;
                    delta[pi] -= 1;
                    prevleaf[pi] = pk;
                } else if f_pk > maxfirst[pi] {
                    let q = dsu_find(&mut ancestor, prev);
                    delta[pk] += 1;
                    delta[q] -= 1;
                    prevleaf[pi] = pk;
                }

                maxfirst[pi] = pk;
            }

            let p = post_parent[pk];
            if p != NONE {
                ancestor[pk] = p;
            }
        }
    }

    for pk in 0..n {
        let p = post_parent[pk];

        if p != NONE {
            delta[p] += delta[pk];
        }
    }

    if let Some((post, _)) = post_opt {
        let mut out = vec![0usize; n];
        for (pk, &d) in delta.iter().enumerate() {
            debug_assert!(d >= 0);
            out[post[pk]] = d as usize;
        }
        out
    } else {
        delta
            .into_iter()
            .map(|d| {
                debug_assert!(d >= 0);
                d as usize
            })
            .collect()
    }
}

/// Populate exact strictly-ascending simplicial `l_row_indices` for every column of `L`.
pub(super) fn build_l_row_indices<I: SparseIndex>(
    n: usize,
    etree: &[usize],
    b_col_ptrs: &[usize],
    b_entries: &[PermutedUpperEntry<I>],
    l_col_ptrs: &[usize],
) -> Vec<I> {
    let total_l_nnz = l_col_ptrs[n];
    let mut l_row_indices = vec![I::zero(); total_l_nnz];
    let mut cursor = l_col_ptrs[..n].to_vec();
    let mut flag = vec![NONE; n];

    for k in 0..n {
        let k_idx = I::try_from_usize(k).expect("n fits in SparseIndex");
        flag[k] = k;

        for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
            let mut i = entry.row.to_usize();

            while i < k && flag[i] != k {
                flag[i] = k;
                let dst = cursor[i];
                l_row_indices[dst] = k_idx;
                cursor[i] = dst + 1;
                i = etree[i];
            }
        }
    }

    debug_assert_eq!(cursor, l_col_ptrs[1..]);
    l_row_indices
}
