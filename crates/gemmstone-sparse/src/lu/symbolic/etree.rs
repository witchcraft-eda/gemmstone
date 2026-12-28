//! Elimination tree, supernode amalgamation, and parallel etree scheduling for symbolic LU.

use super::*;

/// Maximum panel/supernode width used by frontal `SME2` sparse LU (aligned with `32`-row
/// `SME2` micro-panels and compact `256`-byte `f64` L1-resident panel rows).
pub(crate) const MAX_SUPERNODE_PANEL: usize = 32;

/// Minimum single-block dimension to construct a task-DAG elimination-tree parallel plan.
pub(super) const MIN_LU_ETREE_BLOCK_DIM: usize = 256;

/// Minimum columns per leaf subtree in an LU elimination-tree parallel fork.
pub(super) const MIN_LU_ETREE_COLS: usize = 64;

/// Maximum fork depth (`2^6 = 64` leaf subtrees) for parallel multifrontal LU.
pub(super) const MAX_LU_ETREE_DEPTH: usize = 6;

/// Static binary fork-join task node over contiguous post-ordered elimination-tree column ranges
/// inside a single BTF diagonal block.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LuEtreeTask {
    /// Factor columns `start..end` sequentially.
    Seq { start: usize, end: usize },
    /// Factor disjoint independent subtrees `[start..mid)` and `[mid..sep)` concurrently via
    /// `Executor::join` (each restricting pivots to its own interior rows), then factor separator
    /// columns `sep..end` sequentially.
    Fork {
        left: usize,
        right: usize,
        start: usize,
        mid: usize,
        sep: usize,
        end: usize,
    },
}

/// Precomputed static elimination-tree task-DAG plan for parallel intra-block [`crate::SparseLu`]
/// factorization and zero-allocation refactorization.
#[derive(Clone, Debug, Default)]
pub(crate) struct LuEtreeParallelPlan {
    pub(crate) nodes: Vec<LuEtreeTask>,
}

impl LuEtreeParallelPlan {
    #[inline]
    pub(crate) fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(LuEtreeTask::Fork { .. }))
    }
}

pub(super) fn etree_scratch_req(n: usize) -> StackReq {
    if n <= 2 {
        return StackReq::EMPTY;
    }
    let idx = StackReq::new::<usize>(n);
    let idx_p1 = StackReq::new::<usize>(n + 1);
    // `parent` + (`upper_counts + upper_ptrs + fill` OR `ancestor` OR `first_child + next_sib + child_cursor + dfs_stack` OR `inv_post + post_parent + child_deg`).
    let upper_build = idx.and(idx_p1).and(idx);
    let post_dfs = idx.and(idx).and(idx).and(idx);
    let remap = idx.and(idx).and(idx);
    idx.and(upper_build.or(idx).or(post_dfs).or(remap))
}

// Below this size the cost of packing a panel is seldom recovered.
pub(super) const MIN_PANEL_DIM: usize = 128;

/// Build the elimination tree of the symmetrized block. Estimate fill by
/// counting distinct ancestors reached by each row, stopping as soon as
/// the mean reaches 12 strict lower entries per column. This bounds the
/// extra work for dense blocks. Pivoting may change the actual fill.
pub(super) fn build_tree(
    n: usize,
    local_ptrs: &[usize],
    local_rows: &[usize],
    parent: &mut [usize],
    stack: &mut MemStack,
) -> bool {
    const NONE: usize = usize::MAX;
    let (upper_ptrs_vec, upper_rows) = {
        let (mut upper_counts, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut upper_ptrs, stack) = stack.make_with::<usize>(n + 1, |_| 0);
        let (mut fill, _) = stack.make_with::<usize>(n, |_| 0);
        for j in 0..n {
            for &i in &local_rows[local_ptrs[j]..local_ptrs[j + 1]] {
                if i < j {
                    upper_counts[j] += 1;
                } else if i > j {
                    upper_counts[i] += 1;
                }
            }
        }
        for j in 0..n {
            upper_ptrs[j + 1] = upper_ptrs[j] + upper_counts[j];
        }
        fill.copy_from_slice(&upper_ptrs[..n]);
        let mut upper_rows = vec![0usize; upper_ptrs[n]];
        for j in 0..n {
            for &i in &local_rows[local_ptrs[j]..local_ptrs[j + 1]] {
                if i < j {
                    upper_rows[fill[j]] = i;
                    fill[j] += 1;
                } else if i > j {
                    upper_rows[fill[i]] = j;
                    fill[i] += 1;
                }
            }
        }
        (upper_ptrs.to_vec(), upper_rows)
    };

    {
        let (mut ancestor, _) = stack.make_with::<usize>(n, |_| NONE);
        for j in 0..n {
            for &i in &upper_rows[upper_ptrs_vec[j]..upper_ptrs_vec[j + 1]] {
                let mut r = i;
                while r != NONE && r < j {
                    let next = ancestor[r];
                    ancestor[r] = j;
                    if next == NONE {
                        parent[r] = j;
                        break;
                    }
                    r = next;
                }
            }
        }
    }

    if n < MIN_PANEL_DIM {
        return false;
    }
    let (mut seen, _) = stack.make_with::<usize>(n, |_| NONE);
    let mut remaining = n.saturating_mul(18);
    for j in 0..n {
        for &i in &upper_rows[upper_ptrs_vec[j]..upper_ptrs_vec[j + 1]] {
            let mut k = i;
            while k < j && seen[k] != j {
                seen[k] = j;
                remaining -= 1;
                if remaining == 0 {
                    return true;
                }
                k = parent[k];
            }
        }
    }
    false
}

/// Compute the symmetric elimination tree `parent[0..n]` of the undirected graph of `A + A^T`
/// using Liu's path-compressed algorithm (`O(nnz × α(n))`), then compute a deterministic
/// iterative DFS post-ordering `post[0..n]`, remapped `post_parent[0..n]`, and relaxed
/// supernode column spans.
pub(super) fn compute_etree_postorder_and_supernodes(
    n: usize,
    local_ptrs: &[usize],
    local_rows: &[usize],
    target_width: usize,
    stack: &mut MemStack,
) -> (Vec<usize>, Vec<usize>, Vec<(usize, usize)>) {
    const NONE: usize = usize::MAX;
    if n <= 2 {
        return ((0..n).collect(), vec![NONE; n], Vec::new());
    }

    let (mut parent, stack) = stack.make_with::<usize>(n, |_| NONE);

    let prefer_panels = build_tree(n, local_ptrs, local_rows, &mut parent, stack);

    let mut post = Vec::with_capacity(n);
    {
        let (mut first_child, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut next_sib, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut child_cursor, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut dfs_stack, _) = stack.make_with::<usize>(n, |_| 0);
        for j in (0..n).rev() {
            let p = parent[j];
            if p != NONE {
                next_sib[j] = first_child[p];
                first_child[p] = j;
            }
        }
        child_cursor.copy_from_slice(&first_child);
        let mut sp = 0usize;
        for root in 0..n {
            if parent[root] != NONE {
                continue;
            }
            dfs_stack[0] = root;
            sp = 1;
            while sp > 0 {
                let u = dfs_stack[sp - 1];
                let ch = child_cursor[u];
                if ch != NONE {
                    child_cursor[u] = next_sib[ch];
                    dfs_stack[sp] = ch;
                    sp += 1;
                } else {
                    sp -= 1;
                    post.push(u);
                }
            }
        }
        let _ = sp;
    }
    debug_assert_eq!(post.len(), n);

    let (mut inv_post, stack) = stack.make_with::<usize>(n, |_| 0);
    let mut post_parent = vec![NONE; n];
    let (mut child_deg, _) = stack.make_with::<usize>(n, |_| 0);

    for (new_k, &old_k) in post.iter().enumerate() {
        inv_post[old_k] = new_k;
    }

    for new_k in 0..n {
        let old_p = parent[post[new_k]];
        if old_p != NONE {
            let new_p = inv_post[old_p];
            post_parent[new_k] = new_p;
            child_deg[new_p] += 1;
        }
    }

    if !prefer_panels {
        return (post, post_parent, Vec::new());
    }

    // Fundamental supernodes (single-child chains where parent[k] == k + 1 and child_deg[k + 1] == 1),
    // followed by relaxed amalgamation strictly along connected tree branches (plus trailing
    // high-fill AMD separator clustering for large meshes).
    let max_w = MAX_SUPERNODE_PANEL;
    let relax_w = if n >= 1024 {
        (target_width * 2).clamp(16, max_w)
    } else {
        target_width.clamp(16, max_w)
    };
    let mut raw_spans: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let mut end = start + 1;
        while end < n && end - start < max_w && post_parent[end - 1] == end && child_deg[end] == 1 {
            end += 1;
        }
        raw_spans.push((start, end));
        start = end;
    }

    // Relaxed amalgamation: merge adjacent spans ONLY when connected in the elimination tree,
    // or in the dense trailing top separator quarter (`s >= 3*n/4`) where AMD fill concentrates.
    let dense_tail_start = (n * 3) / 4;
    let mut supernodes: Vec<(usize, usize)> = Vec::with_capacity(raw_spans.len());
    for (s, e) in raw_spans {
        if let Some(last) = supernodes.last_mut() {
            let cur_w = last.1 - last.0;
            let next_w = e - s;
            let connected = post_parent[last.1 - 1] == s
                || post_parent[last.1 - 1] == post_parent[e - 1]
                || s >= dense_tail_start;
            if connected && cur_w + next_w <= relax_w {
                last.1 = e;
                continue;
            }
        }
        supernodes.push((s, e));
    }

    (post, post_parent, supernodes)
}

/// Per-block symbolic metadata inside [`SymbolicLu`].
#[derive(Clone, Debug)]
pub(crate) enum BlockSymbolic<I: SparseIndex> {
    /// `1 × 1` BTF singleton solved directly by scalar division without LU overhead.
    Singleton {
        offset: usize,
        /// Direct index into `mat.values()` of the `(offset, offset)` diagonal entry, if present.
        diag_src: Option<usize>,
    },
    /// General `size × size` diagonal block (`size >= 2`, or the whole matrix when `use_btf == false`).
    Block {
        offset: usize,
        size: usize,
        /// Local CSC column pointers (`len = size + 1`).
        col_ptrs: Vec<usize>,
        /// Local row indices (`0..size`) in the block's ordered row coordinates.
        local_rows: Vec<I>,
        /// Direct source index into `mat.values()` for every entry in `local_rows`.
        src_indices: Vec<usize>,
        /// Relaxed spans covering the block, empty for scalar Gilbert-Peierls.
        supernodes: Vec<(usize, usize)>,
        /// Static elimination-tree binary fork-join plan for intra-block multi-core parallelism.
        etree_plan: LuEtreeParallelPlan,
        est_nnz: usize,
    },
}

/// Build a static binary elimination-tree task-DAG plan for a finalized `bs × bs` diagonal block,
/// reusing a precomputed `etree` parent slice when already constructed during block ordering.
pub(super) fn build_lu_etree_parallel_plan<I: SparseIndex>(
    bs: usize,
    col_ptrs: &[usize],
    local_rows: &[I],
    precomputed_parent: Option<&[usize]>,
) -> LuEtreeParallelPlan {
    const NONE: usize = usize::MAX;

    if bs < MIN_LU_ETREE_BLOCK_DIM {
        return LuEtreeParallelPlan::default();
    }

    let computed_parent;
    let parent: &[usize] = if let Some(p) = precomputed_parent {
        p
    } else {
        // Build upper-triangular adjacency of the symmetrized block graph `B + B^T` in final
        // coordinates and compute its elimination tree via Liu's path compression.
        let mut upper_counts = vec![0usize; bs];

        for j in 0..bs {
            for &r_i in &local_rows[col_ptrs[j]..col_ptrs[j + 1]] {
                let i = r_i.to_usize();

                if i < j {
                    upper_counts[j] += 1;
                } else if i > j {
                    upper_counts[i] += 1;
                }
            }
        }

        let mut upper_ptrs = vec![0usize; bs + 1];

        for j in 0..bs {
            upper_ptrs[j + 1] = upper_ptrs[j] + upper_counts[j];
        }

        let mut fill = upper_ptrs[..bs].to_vec();
        let mut upper_rows = vec![0usize; upper_ptrs[bs]];

        for j in 0..bs {
            for &r_i in &local_rows[col_ptrs[j]..col_ptrs[j + 1]] {
                let i = r_i.to_usize();

                if i < j {
                    upper_rows[fill[j]] = i;
                    fill[j] += 1;
                } else if i > j {
                    upper_rows[fill[i]] = j;
                    fill[i] += 1;
                }
            }
        }

        let mut p_vec = vec![NONE; bs];
        let mut ancestor = vec![NONE; bs];

        for j in 0..bs {
            for &i in &upper_rows[upper_ptrs[j]..upper_ptrs[j + 1]] {
                let mut r = i;

                while r != NONE && r < j {
                    let next = ancestor[r];
                    ancestor[r] = j;

                    if next == NONE {
                        p_vec[r] = j;
                        break;
                    }

                    r = next;
                }
            }
        }

        computed_parent = p_vec;
        &computed_parent
    };

    let mut col_work_prefix = Vec::with_capacity(bs + 1);
    col_work_prefix.push(0usize);

    for j in 0..bs {
        let w = (col_ptrs[j + 1] - col_ptrs[j]).saturating_add(1);
        col_work_prefix.push(col_work_prefix[j].saturating_add(w));
    }

    let mut nodes = Vec::new();
    build_lu_etree_node(
        0,
        bs,
        0,
        parent,
        col_ptrs,
        local_rows,
        &col_work_prefix,
        &mut nodes,
    );

    LuEtreeParallelPlan { nodes }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_lu_etree_node<I: SparseIndex>(
    start: usize,
    end: usize,
    depth: usize,
    parent: &[usize],
    col_ptrs: &[usize],
    local_rows: &[I],
    col_work_prefix: &[usize],
    nodes: &mut Vec<LuEtreeTask>,
) -> usize {
    const NONE: usize = usize::MAX;

    let my_idx = nodes.len();
    nodes.push(LuEtreeTask::Seq { start, end });

    let len = end - start;

    if depth >= MAX_LU_ETREE_DEPTH || len < 2 * MIN_LU_ETREE_COLS {
        return my_idx;
    }

    let min_sep = start + 2 * MIN_LU_ETREE_COLS;
    let sep_floor = (start + len / 2).max(min_sep);

    // Count intra-range children so we can jump straight to branching separator nodes.
    let mut child_count = vec![0usize; len];

    for &p in parent.iter().take(end).skip(start) {
        if p != NONE && p < end {
            child_count[p - start] += 1;
        }
    }

    let mut best_split: Option<(usize, usize)> = None;

    // 1. Check disconnected components first (`sep = end`).
    if let Some(mid) = find_lu_balanced_cut(start, end, parent, col_work_prefix)
        && lu_subtrees_structurally_isolated(start, mid, end, col_ptrs, local_rows)
    {
        best_split = Some((mid, end));
    }

    // 2. Walk down from `end - 1` to `sep_floor`, probing every branching node (`child_count >= 2`)
    //    so we peel the exact minimal top separator (e.g. the 16x16 separator of a 3D grid).
    if best_split.is_none() {
        let mut checked = 0usize;
        let stride = ((end - sep_floor) / 32).max(1);

        for u in (sep_floor..end).rev() {
            let is_branch = child_count[u - start] >= 2;
            let is_sample = (end - u).is_multiple_of(stride);

            if !is_branch && !is_sample {
                continue;
            }

            checked += 1;

            if let Some(mid) = find_lu_balanced_cut(start, u, parent, col_work_prefix)
                && lu_subtrees_structurally_isolated(start, mid, u, col_ptrs, local_rows)
            {
                best_split = Some((mid, u));
                break;
            }

            if checked >= 64 {
                break;
            }
        }
    }

    let Some((mid, sep)) = best_split else {
        return my_idx;
    };

    let left = build_lu_etree_node(
        start,
        mid,
        depth + 1,
        parent,
        col_ptrs,
        local_rows,
        col_work_prefix,
        nodes,
    );
    let right = build_lu_etree_node(
        mid,
        sep,
        depth + 1,
        parent,
        col_ptrs,
        local_rows,
        col_work_prefix,
        nodes,
    );

    nodes[my_idx] = LuEtreeTask::Fork {
        left,
        right,
        start,
        mid,
        sep,
        end,
    };

    my_idx
}

/// Find the most work-balanced cut `mid` in `[start + MIN_LU_ETREE_COLS ..= sep - MIN_LU_ETREE_COLS]`
/// such that no column in `[start..mid)` has an elimination-tree parent inside `[mid..sep)`.
pub(super) fn find_lu_balanced_cut(
    start: usize,
    sep: usize,
    parent: &[usize],
    col_work_prefix: &[usize],
) -> Option<usize> {
    const NONE: usize = usize::MAX;

    let total_work = col_work_prefix[sep] - col_work_prefix[start];
    let mut running_max = start;
    let mut best_mid: Option<usize> = None;
    let mut best_imbalance = usize::MAX;

    for (j, &p) in parent.iter().enumerate().take(sep).skip(start) {
        let target = if p != NONE && p < sep { p } else { j };

        if target > running_max {
            running_max = target;
        }

        let mid = j + 1;

        if mid >= start + MIN_LU_ETREE_COLS && sep - mid >= MIN_LU_ETREE_COLS && running_max < mid {
            let left_work = col_work_prefix[mid] - col_work_prefix[start];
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

/// Explicitly verify that unsymmetric block columns in `[start..mid)` and `[mid..sep)` have
/// zero direct coupling to each other or to earlier rows `< start`.
pub(super) fn lu_subtrees_structurally_isolated<I: SparseIndex>(
    start: usize,
    mid: usize,
    sep: usize,
    col_ptrs: &[usize],
    local_rows: &[I],
) -> bool {
    for c in start..mid {
        for &r_i in &local_rows[col_ptrs[c]..col_ptrs[c + 1]] {
            let r = r_i.to_usize();

            if r < start || (r >= mid && r < sep) {
                return false;
            }
        }
    }

    for c in mid..sep {
        for &r_i in &local_rows[col_ptrs[c]..col_ptrs[c + 1]] {
            let r = r_i.to_usize();

            if r < mid {
                return false;
            }
        }
    }

    true
}

impl<I: SparseIndex> BlockSymbolic<I> {
    #[inline]
    pub(crate) fn work_weight(&self) -> usize {
        match self {
            Self::Singleton { .. } => 1,
            Self::Block {
                size, src_indices, ..
            } => src_indices.len().max(*size),
        }
    }
}
