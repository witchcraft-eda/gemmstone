//! Stage 1 (`SymbolicLu::analyze`): pattern validation, BTF decomposition, AMD / COLAMD
//! fill-reducing orderings, block extraction, and workspace sizing.
use std::sync::Arc;

use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::btf::{
    btf_decompose_weighted_with_scratch, btf_decompose_with_scratch, btf_scratch_req,
    btf_weighted_scratch_req,
};
use crate::lu::ordering::{
    amd_order_raw, colamd_order_raw, markowitz_order_raw, nested_dissection_order_raw,
    rcm_order_raw,
};
use crate::lu::{Ordering, SymbolicLuOptions};
use crate::memory::{FrontMemoryTelemetry, MemoryBudget};
use crate::order::{MultilevelNdOptions, multilevel_nested_dissection_order_raw};
use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MemBuffer, MemStack, SolveError, StackReq, StructureError,
};
use std::mem::size_of;

/// Maximum panel/supernode width used by frontal `SME2` sparse LU (aligned with `32`-row
/// `SME2` micro-panels and compact `256`-byte `f64` L1-resident panel rows).
pub(crate) const MAX_SUPERNODE_PANEL: usize = 32;

/// Minimum single-block dimension to construct a task-DAG elimination-tree parallel plan.
const MIN_LU_ETREE_BLOCK_DIM: usize = 256;

/// Minimum columns per leaf subtree in an LU elimination-tree parallel fork.
const MIN_LU_ETREE_COLS: usize = 64;

/// Maximum fork depth (`2^6 = 64` leaf subtrees) for parallel multifrontal LU.
const MAX_LU_ETREE_DEPTH: usize = 6;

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

fn etree_scratch_req(n: usize) -> StackReq {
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
const MIN_PANEL_DIM: usize = 128;

/// Build the elimination tree of the symmetrized block. Estimate fill by
/// counting distinct ancestors reached by each row, stopping as soon as
/// the mean reaches 12 strict lower entries per column. This bounds the
/// extra work for dense blocks. Pivoting may change the actual fill.
fn build_tree(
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
fn compute_etree_postorder_and_supernodes(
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
fn build_lu_etree_parallel_plan<I: SparseIndex>(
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
fn build_lu_etree_node<I: SparseIndex>(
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
fn find_lu_balanced_cut(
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
fn lu_subtrees_structurally_isolated<I: SparseIndex>(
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

type EquilibrationScales = (Arc<[f64]>, Arc<[f64]>);

/// Persistent symbolic analysis result shared across numeric factorizations and solves.
#[derive(Clone, Debug)]
pub struct SymbolicLu<I: SparseIndex = usize> {
    n: usize,
    nnz: usize,
    // Cloning a plan preserves its permutations, block layout and identity.
    pub(crate) plan: Arc<()>,
    coordinates: CompressedPattern<I>,
    ordering: Ordering,
    use_btf: bool,
    structural_rank: usize,
    num_singletons: usize,
    pinned_prefix_len: usize,
    unmatched_rows: Arc<[usize]>,
    unmatched_cols: Arc<[usize]>,
    /// `row_perm[k]` is the original row placed at ordered BTF position `k`.
    row_perm: Arc<[usize]>,
    /// `col_perm[k]` is the original column placed at ordered BTF position `k`.
    col_perm: Arc<[I]>,
    /// `inv_col_perm[orig_c]` is the ordered position of original column `orig_c`.
    inv_col_perm: Arc<[I]>,
    /// Block boundaries (`len = num_blocks + 1`).
    block_offsets: Arc<[usize]>,
    max_block_size: usize,
    max_panel_block: usize,
    num_supernodes: usize,
    max_supernode_width: usize,
    has_etree_parallelism: bool,
    pub(crate) blocks: Arc<[BlockSymbolic<I>]>,
    /// Upper off-diagonal block entries in ordered coordinates (CSC across all `n` ordered columns).
    pub(crate) off_ptrs: Arc<[usize]>,
    pub(crate) off_rows: Arc<[I]>,
    pub(crate) off_src_indices: Arc<[usize]>,
    /// Optional MC64 dual equilibration scales `(row_scale, col_scale)` retained from
    /// [`SymbolicLu::analyze_matrix`].
    mc64_scales: Option<EquilibrationScales>,
}

impl<I: SparseIndex> SymbolicLu<I> {
    /// Reuse this ordering with fresh numeric storage for a specific scalar and pivot policy.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn workspace<T: KernelScalar>(
        &self,
        options: super::NumericLuOptions,
    ) -> Result<super::SparseLuWorkspace<T, I>, SolveError> {
        super::SparseLuWorkspace::from_symbolic(self.clone(), options)
    }

    /// Analyze a square CSC sparsity pattern using [`SymbolicLuOptions::default()`] and an internal
    /// scratch buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, or [`SolveError`] if
    /// internal CSC conversion fails.
    pub fn new(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        Self::with_options(pattern, SymbolicLuOptions::default())
    }

    /// Analyze a square CSC pattern sequentially with caller-selected ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, or [`SolveError`] if
    /// internal CSC conversion fails.
    pub fn with_options(
        pattern: &CompressedPattern<I>,
        options: SymbolicLuOptions,
    ) -> Result<Self, SolveError> {
        Self::analyze(
            pattern,
            options,
            Executor::Seq,
            &mut MemBuffer::new(StackReq::EMPTY),
        )
    }

    /// Analyze a square CSC or CSR pattern sequentially with caller-selected ordering and a
    /// pinned prefix of `(row, col)` pivot pairs eliminated first in exact caller order.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, or
    /// [`SolveError::InvalidOption`] if `pinned_pivots` exceeds the matrix dimension, contains
    /// duplicate or out-of-bounds indices, or references coordinates absent from `pattern`.
    pub fn with_pinned_pivots(
        pattern: &CompressedPattern<I>,
        pinned_pivots: &[(usize, usize)],
        options: SymbolicLuOptions,
    ) -> Result<Self, SolveError> {
        Self::analyze_with_pinned_pivots(
            pattern,
            pinned_pivots,
            options,
            Executor::Seq,
            &mut MemBuffer::new(StackReq::EMPTY),
        )
    }

    /// Analyze a square CSC or CSR pattern placing `pinned_pivots` (`(orig_row, orig_col)` pairs)
    /// at the front of the elimination order (`0..pinned_pivots.len()`), then applying
    /// `options.ordering` to the remaining unpinned rows and columns.
    ///
    /// When `pinned_pivots` is empty, delegates directly to [`Self::analyze`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `pattern` is not square, [`SolveError::InvalidOption`] if `pinned_pivots` exceeds the
    /// matrix dimension, contains duplicate or out-of-bounds indices, or references coordinates
    /// absent from `pattern`, or [`SolveError::InsufficientScratch`] if fixed scratch is smaller
    /// than [`Self::analyze_scratch_req`].
    pub fn analyze_with_pinned_pivots<'s>(
        pattern: &CompressedPattern<I>,
        pinned_pivots: &[(usize, usize)],
        options: SymbolicLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        if pinned_pivots.is_empty() {
            return Self::analyze(pattern, options, exec, scratch);
        }
        exec.check_cancelled()?;
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = pattern.nrows();
        let k = pinned_pivots.len();
        if k > n {
            return Err(SolveError::InvalidOption {
                name: "pinned_pivots",
                requirement: "at most matrix dimension distinct (row, col) pairs",
            });
        }

        let (csc_pattern, src_remap) = pattern.to_major_with_perm(Major::Col)?;
        let ptrs = csc_pattern.ptrs();
        let indices = csc_pattern.indices();

        let mut row_used = vec![false; n];
        let mut col_used = vec![false; n];
        let mut row_perm = Vec::with_capacity(n);
        let mut col_perm = Vec::with_capacity(n);
        for &(r, c) in pinned_pivots {
            if r >= n || c >= n || row_used[r] || col_used[c] {
                return Err(SolveError::InvalidOption {
                    name: "pinned_pivots",
                    requirement: "distinct in-bounds (row, col) pairs",
                });
            }
            if csc_pattern.find_offset(c, r).is_none() {
                return Err(SolveError::InvalidOption {
                    name: "pinned_pivots",
                    requirement: "each pinned (row, col) must be structurally present in pattern",
                });
            }
            row_used[r] = true;
            col_used[c] = true;
            row_perm.push(r);
            col_perm.push(c);
        }

        let rem = n - k;
        let mut rem_rows = Vec::with_capacity(rem);
        let mut rem_cols = Vec::with_capacity(rem);
        for i in 0..n {
            if !row_used[i] {
                rem_rows.push(i);
            }
            if !col_used[i] {
                rem_cols.push(i);
            }
        }

        // Apply fill-reducing ordering to the unpinned suffix (`rem × rem`) while keeping the
        // pinned prefix strictly in caller order at `0..k`.
        if rem > 2 && options.ordering != Ordering::Natural {
            let mut inv_rem_row = vec![usize::MAX; n];
            for (local_r, &orig_r) in rem_rows.iter().enumerate() {
                inv_rem_row[orig_r] = local_r;
            }
            let mut local_ptrs = Vec::with_capacity(rem + 1);
            let mut local_rows = Vec::new();
            local_ptrs.push(0usize);
            for &orig_c in &rem_cols {
                let p_start = ptrs[orig_c].to_usize();
                let p_end = ptrs[orig_c + 1].to_usize();
                for &r_i in &indices[p_start..p_end] {
                    let lr = inv_rem_row[r_i.to_usize()];
                    if lr != usize::MAX {
                        local_rows.push(lr);
                    }
                }
                local_ptrs.push(local_rows.len());
            }
            let perm = match options.ordering {
                Ordering::Amd => amd_order_raw(rem, &local_ptrs, &local_rows),
                Ordering::Colamd => colamd_order_raw(rem, rem, &local_ptrs, &local_rows),
                Ordering::Rcm => rcm_order_raw(rem, &local_ptrs, &local_rows),
                Ordering::NestedDissection => {
                    nested_dissection_order_raw(rem, &local_ptrs, &local_rows)
                }
                Ordering::MultilevelNd => multilevel_nested_dissection_order_raw(
                    rem,
                    &local_ptrs,
                    &local_rows,
                    MultilevelNdOptions::default(),
                    exec,
                ),
                Ordering::Markowitz => markowitz_order_raw(rem, &local_ptrs, &local_rows),
                Ordering::Natural => unreachable!(),
            };
            for &pk in &perm {
                row_perm.push(rem_rows[pk]);
                col_perm.push(rem_cols[pk]);
            }
        } else {
            row_perm.extend_from_slice(&rem_rows);
            col_perm.extend_from_slice(&rem_cols);
        }

        let req = Self::analyze_scratch_req(n, exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(req)?;

        // Build as a single block with `Ordering::Natural` inside `build_from_btf` so the pinned
        // prefix and ordered suffix permutations are preserved verbatim.
        let inner_opts = SymbolicLuOptions {
            ordering: Ordering::Natural,
            use_btf: false,
        };
        let mut plan = Self::build_from_btf(
            gemmstone_core::KernelThresholds::for_executor(exec).supernode_min_cols,
            exec,
            n,
            pattern.nnz(),
            pattern.clone(),
            ptrs,
            indices,
            src_remap.as_deref(),
            inner_opts,
            row_perm,
            col_perm,
            vec![0, n],
            n,
            usize::from(n == 1),
            Vec::new(),
            Vec::new(),
            None,
            stack,
        )?;
        plan.ordering = options.ordering;
        plan.pinned_prefix_len = k;
        Ok(plan)
    }

    /// Analyze a square CSC matrix with value-aware MC64 matching and default ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError::NonFinite`] if
    /// any matrix entry is NaN or infinite.
    pub fn from_matrix<T: KernelScalar>(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::from_matrix_with_options(mat, SymbolicLuOptions::default())
    }

    /// Analyze a matrix sequentially using its entries for matching.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError::NonFinite`] if
    /// any matrix entry is NaN or infinite.
    pub fn from_matrix_with_options<T: KernelScalar>(
        mat: CompressedView<'_, T, I>,
        options: SymbolicLuOptions,
    ) -> Result<Self, SolveError> {
        Self::analyze_matrix(
            mat,
            options,
            Executor::Seq,
            &mut MemBuffer::new(StackReq::EMPTY),
        )
    }

    /// Scratch memory required for [`SymbolicLu::analyze`] (`O(n)` temporary BTF, permutation,
    /// and elimination-tree workspaces).
    pub fn analyze_scratch_req(n: usize, _exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        let idx = StackReq::new::<usize>(n);
        let block_order = idx.and(idx).and(idx).and(etree_scratch_req(n));
        btf_scratch_req(n).or(idx.and(block_order))
    }

    /// Scratch memory required for [`SymbolicLu::analyze_matrix`].
    pub fn analyze_matrix_scratch_req(n: usize, nnz: usize, _exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        let idx = StackReq::new::<usize>(n);
        let block_order = idx.and(idx).and(idx).and(etree_scratch_req(n));
        btf_weighted_scratch_req(n, nnz).or(idx.and(block_order))
    }

    fn empty_plan(coordinates: CompressedPattern<I>, options: SymbolicLuOptions) -> Self {
        Self {
            n: 0,
            nnz: 0,
            plan: Arc::new(()),
            coordinates,
            ordering: options.ordering,
            use_btf: options.use_btf,
            structural_rank: 0,
            num_singletons: 0,
            pinned_prefix_len: 0,
            unmatched_rows: Vec::new().into(),
            unmatched_cols: Vec::new().into(),
            row_perm: Vec::new().into(),
            col_perm: Vec::new().into(),
            inv_col_perm: Vec::new().into(),
            block_offsets: vec![0].into(),
            max_block_size: 0,
            max_panel_block: 0,
            num_supernodes: 0,
            max_supernode_width: 0,
            has_etree_parallelism: false,
            blocks: Vec::new().into(),
            off_ptrs: vec![0].into(),
            off_rows: Vec::new().into(),
            off_src_indices: Vec::new().into(),
            mc64_scales: None,
        }
    }

    /// Stage 1: Validate a square CSC or CSR pattern, optionally decompose into BTF, compute
    /// AMD / COLAMD fill-reducing orderings, and build block-local value-gathering maps.
    ///
    /// CSR patterns are transposed once during symbolic analysis so subsequent `factor`,
    /// `refactor`, and `solve` calls read directly from the caller's CSR value slice with zero
    /// runtime transpose or allocation overhead.
    ///
    /// Pass a growable buffer or a fixed stack sized with [`Self::analyze_scratch_req`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `pattern` is not square, [`SolveError::InsufficientScratch`] if fixed scratch is smaller
    /// than [`Self::analyze_scratch_req`], or [`SolveError`] if internal CSC conversion fails.
    pub fn analyze<'s>(
        pattern: &CompressedPattern<I>,
        options: SymbolicLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = pattern.nrows();
        let nnz = pattern.nnz();
        let coordinates = pattern.clone();

        if n == 0 {
            return Ok(Self::empty_plan(coordinates, options));
        }

        let (csc_pattern, src_remap) = pattern.to_major_with_perm(Major::Col)?;
        let ptrs = csc_pattern.ptrs();
        let indices = csc_pattern.indices();

        let req = Self::analyze_scratch_req(n, exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(req)?;

        // 1. Compute BTF (if enabled) or single full block.
        let (
            row_perm,
            col_perm_usize,
            block_offsets,
            structural_rank,
            num_singletons,
            unmatched_rows,
            unmatched_cols,
        ) = if options.use_btf {
            let btf = btf_decompose_with_scratch(n, ptrs, indices, stack);
            (
                btf.row_perm,
                btf.col_perm,
                btf.block_offsets,
                btf.structural_rank,
                btf.num_singletons,
                btf.unmatched_rows,
                btf.unmatched_cols,
            )
        } else {
            (
                (0..n).collect(),
                (0..n).collect(),
                vec![0, n],
                n,
                usize::from(n == 1),
                Vec::new(),
                Vec::new(),
            )
        };

        Self::build_from_btf(
            gemmstone_core::KernelThresholds::for_executor(exec).supernode_min_cols,
            exec,
            n,
            nnz,
            coordinates,
            ptrs,
            indices,
            src_remap.as_deref(),
            options,
            row_perm,
            col_perm_usize,
            block_offsets,
            structural_rank,
            num_singletons,
            unmatched_rows,
            unmatched_cols,
            None,
            stack,
        )
    }

    /// Value-aware Stage 1 analysis of a square `CSC` or `CSR` matrix view: runs
    /// [`crate::lu::max_product_transversal`] (`MC64`) whether `options.use_btf` is `true` or
    /// `false` so dominant physical entries sit directly on the diagonal instead of tiny leakage
    /// entries, and retains the resulting MC64 dual row/column equilibration scales
    /// ([`Self::row_equilibration`], [`Self::col_equilibration`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `mat` is not square, [`SolveError::NonFinite`] if any entry is NaN or infinite, or
    /// [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::analyze_matrix_scratch_req`].
    pub fn analyze_matrix<'s, T: KernelScalar>(
        mat: CompressedView<'_, T, I>,
        options: SymbolicLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        for &v in mat.values() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
        let n = mat.nrows();
        let nnz = mat.nnz();
        let coordinates = mat.to_pattern();
        if n == 0 {
            let mut plan = Self::empty_plan(coordinates, options);
            plan.mc64_scales = Some((Vec::new().into(), Vec::new().into()));
            return Ok(plan);
        }

        let req = Self::analyze_matrix_scratch_req(n, nnz, exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(req)?;

        let (csc_pattern, src_remap) = coordinates.to_major_with_perm(Major::Col)?;
        let csc_vals_owned: Option<Vec<T>> = src_remap
            .as_ref()
            .map(|map| map.iter().map(|&idx| mat.values()[idx]).collect());
        let csc_view = match &csc_vals_owned {
            Some(vals) => CompressedView::from_parts(&csc_pattern, vals)?,
            None => mat,
        };
        let ptrs = csc_pattern.ptrs();
        let indices = csc_pattern.indices();
        let (btf, row_scale, col_scale) =
            btf_decompose_weighted_with_scratch(csc_view, options.use_btf, stack)?;

        Self::build_from_btf(
            gemmstone_core::KernelThresholds::for_executor(exec).supernode_min_cols,
            exec,
            n,
            nnz,
            coordinates,
            ptrs,
            indices,
            src_remap.as_deref(),
            options,
            btf.row_perm,
            btf.col_perm,
            btf.block_offsets,
            btf.structural_rank,
            btf.num_singletons,
            btf.unmatched_rows,
            btf.unmatched_cols,
            Some((row_scale.into(), col_scale.into())),
            stack,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_btf(
        target_sn_w: usize,
        exec: Executor<'_>,
        n: usize,
        nnz: usize,
        coordinates: CompressedPattern<I>,
        ptrs: &[I],
        indices: &[I],
        src_remap: Option<&[usize]>,
        options: SymbolicLuOptions,
        mut row_perm: Vec<usize>,
        mut col_perm_usize: Vec<usize>,
        block_offsets: Vec<usize>,
        structural_rank: usize,
        num_singletons: usize,
        unmatched_rows: Vec<usize>,
        unmatched_cols: Vec<usize>,
        mc64_scales: Option<EquilibrationScales>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let num_blocks = block_offsets.len() - 1;
        let (mut inv_row, stack) = stack.make_with::<usize>(n, |_| 0);

        // 2. Apply fill-reducing ordering (`Amd` or `Colamd`) + elimination-tree post-ordering
        //    within each non-trivial block, and record relaxed supernode panel spans and etrees.
        let mut block_supernodes: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_blocks];
        let mut block_etrees: Vec<Option<Vec<usize>>> = vec![None; num_blocks];
        {
            for (k, &orig_r) in row_perm.iter().enumerate() {
                inv_row[orig_r] = k;
            }

            let (mut old_rows, stack) = stack.make_with::<usize>(n, |_| 0);
            let (mut old_cols, stack) = stack.make_with::<usize>(n, |_| 0);
            let (mut inv_p, etree_stack) = stack.make_with::<usize>(n, |_| 0);

            for b in 0..num_blocks {
                let start = block_offsets[b];
                let end = block_offsets[b + 1];
                let bs = end - start;
                if bs <= 2 {
                    continue;
                }

                // Extract local bs × bs CSC pattern for block `b`.
                let mut local_ptrs = Vec::with_capacity(bs + 1);
                let mut local_rows = Vec::new();
                local_ptrs.push(0usize);
                for local_c in 0..bs {
                    let orig_c = col_perm_usize[start + local_c];
                    let p_start = ptrs[orig_c].to_usize();
                    let p_end = ptrs[orig_c + 1].to_usize();
                    for &r_i in &indices[p_start..p_end] {
                        let ord_r = inv_row[r_i.to_usize()];
                        if ord_r >= start && ord_r < end {
                            local_rows.push(ord_r - start);
                        }
                    }
                    local_ptrs.push(local_rows.len());
                }

                match options.ordering {
                    Ordering::Natural => {
                        if bs < MIN_PANEL_DIM {
                            continue;
                        }
                        let (mut parent, stack) =
                            etree_stack.make_with::<usize>(bs, |_| usize::MAX);
                        if !build_tree(bs, &local_ptrs, &local_rows, &mut parent, stack) {
                            continue;
                        }
                        let mut spans = Vec::new();
                        let step = target_sn_w.clamp(8, MAX_SUPERNODE_PANEL);
                        let mut c0 = 0;
                        while c0 < bs {
                            let c1 = (c0 + step).min(bs);
                            spans.push((c0, c1));
                            c0 = c1;
                        }
                        block_supernodes[b] = spans;
                    }
                    Ordering::Amd
                    | Ordering::Colamd
                    | Ordering::Rcm
                    | Ordering::NestedDissection
                    | Ordering::MultilevelNd
                    | Ordering::Markowitz => {
                        let perm = match options.ordering {
                            Ordering::Amd => amd_order_raw(bs, &local_ptrs, &local_rows),
                            Ordering::Colamd => colamd_order_raw(bs, bs, &local_ptrs, &local_rows),
                            Ordering::Rcm => rcm_order_raw(bs, &local_ptrs, &local_rows),
                            Ordering::NestedDissection => {
                                nested_dissection_order_raw(bs, &local_ptrs, &local_rows)
                            }
                            Ordering::MultilevelNd => multilevel_nested_dissection_order_raw(
                                bs,
                                &local_ptrs,
                                &local_rows,
                                MultilevelNdOptions::default(),
                                exec,
                            ),
                            Ordering::Markowitz => {
                                markowitz_order_raw(bs, &local_ptrs, &local_rows)
                            }
                            Ordering::Natural => unreachable!(),
                        };
                        old_rows[..bs].copy_from_slice(&row_perm[start..end]);
                        old_cols[..bs].copy_from_slice(&col_perm_usize[start..end]);
                        for (k, &pk) in perm.iter().enumerate() {
                            row_perm[start + k] = old_rows[pk];
                            col_perm_usize[start + k] = old_cols[pk];
                        }

                        if bs >= 8 {
                            for (k, &pk) in perm.iter().enumerate() {
                                inv_p[pk] = k;
                            }
                            let mut ord_ptrs = Vec::with_capacity(bs + 1);
                            let mut ord_rows = Vec::with_capacity(local_rows.len());
                            ord_ptrs.push(0);
                            for &pk in &perm {
                                for &r in &local_rows[local_ptrs[pk]..local_ptrs[pk + 1]] {
                                    ord_rows.push(inv_p[r]);
                                }
                                ord_ptrs.push(ord_rows.len());
                            }
                            let (post, post_parent, spans) = compute_etree_postorder_and_supernodes(
                                bs,
                                &ord_ptrs,
                                &ord_rows,
                                target_sn_w,
                                etree_stack,
                            );
                            old_rows[..bs].copy_from_slice(&row_perm[start..end]);
                            old_cols[..bs].copy_from_slice(&col_perm_usize[start..end]);
                            for (k, &pk) in post.iter().enumerate() {
                                row_perm[start + k] = old_rows[pk];
                                col_perm_usize[start + k] = old_cols[pk];
                            }
                            block_supernodes[b] = spans;
                            block_etrees[b] = Some(post_parent);
                        }
                    }
                }
            }
        }

        // 3. Build inverse row map and partition every nonzero of `mat` into either its
        //    diagonal block (Singleton or Block) or the upper off-diagonal CSC structure.
        for (k, &orig_r) in row_perm.iter().enumerate() {
            inv_row[orig_r] = k;
        }

        let mut col_perm = Vec::with_capacity(n);
        let mut inv_col_perm = vec![I::zero(); n];
        for (k, &orig_c) in col_perm_usize.iter().enumerate() {
            let c_i = I::try_from_usize(orig_c).ok_or(StructureError::IndexOverflow)?;
            let k_i = I::try_from_usize(k).ok_or(StructureError::IndexOverflow)?;
            col_perm.push(c_i);
            inv_col_perm[orig_c] = k_i;
        }

        let mut blocks = Vec::with_capacity(num_blocks);
        let mut off_ptrs = Vec::with_capacity(n + 1);
        let mut off_rows = Vec::new();
        let mut off_src_indices = Vec::new();
        off_ptrs.push(0);

        let mut max_block_size = 0usize;
        let mut max_panel_block = 0;
        let mut num_supernodes = 0usize;
        let mut max_supernode_width = 0usize;
        let mut has_etree_parallelism = false;

        for b in 0..num_blocks {
            let start = block_offsets[b];
            let end = block_offsets[b + 1];
            let bs = end - start;
            if bs > max_block_size {
                max_block_size = bs;
            }

            if bs == 1 {
                let orig_c = col_perm_usize[start];
                let p_start = ptrs[orig_c].to_usize();
                let p_end = ptrs[orig_c + 1].to_usize();
                let mut diag_src = None;
                for pos in p_start..p_end {
                    let src_pos = src_remap.map_or(pos, |m| m[pos]);
                    let ord_r = inv_row[indices[pos].to_usize()];
                    if ord_r == start {
                        diag_src = Some(src_pos);
                    } else {
                        debug_assert!(ord_r < start, "BTF must be block upper triangular");
                        let r_i = I::try_from_usize(ord_r).ok_or(StructureError::IndexOverflow)?;
                        off_rows.push(r_i);
                        off_src_indices.push(src_pos);
                    }
                }
                off_ptrs.push(off_rows.len());
                blocks.push(BlockSymbolic::Singleton {
                    offset: start,
                    diag_src,
                });
            } else {
                let mut col_ptrs = Vec::with_capacity(bs + 1);
                let mut local_rows = Vec::new();
                let mut src_indices = Vec::new();
                col_ptrs.push(0);

                for local_c in 0..bs {
                    let orig_c = col_perm_usize[start + local_c];
                    let p_start = ptrs[orig_c].to_usize();
                    let p_end = ptrs[orig_c + 1].to_usize();
                    for pos in p_start..p_end {
                        let src_pos = src_remap.map_or(pos, |m| m[pos]);
                        let ord_r = inv_row[indices[pos].to_usize()];
                        if ord_r >= start && ord_r < end {
                            let lr = I::try_from_usize(ord_r - start)
                                .ok_or(StructureError::IndexOverflow)?;
                            local_rows.push(lr);
                            src_indices.push(src_pos);
                        } else {
                            debug_assert!(ord_r < start, "BTF must be block upper triangular");
                            let r_i =
                                I::try_from_usize(ord_r).ok_or(StructureError::IndexOverflow)?;
                            off_rows.push(r_i);
                            off_src_indices.push(src_pos);
                        }
                    }
                    col_ptrs.push(local_rows.len());
                    off_ptrs.push(off_rows.len());
                }

                let est_nnz = src_indices.len().saturating_mul(4).saturating_add(bs);
                let supernodes = std::mem::take(&mut block_supernodes[b]);
                if !supernodes.is_empty() {
                    max_panel_block = max_panel_block.max(bs);
                }
                num_supernodes += supernodes.len();
                for &(s0, s1) in &supernodes {
                    max_supernode_width = max_supernode_width.max(s1 - s0);
                }
                let etree_plan = build_lu_etree_parallel_plan(
                    bs,
                    &col_ptrs,
                    &local_rows,
                    block_etrees[b].as_deref(),
                );
                has_etree_parallelism |= etree_plan.has_parallelism();
                blocks.push(BlockSymbolic::Block {
                    offset: start,
                    size: bs,
                    col_ptrs,
                    local_rows,
                    src_indices,
                    supernodes,
                    etree_plan,
                    est_nnz,
                });
            }
        }

        Ok(Self {
            n,
            nnz,
            plan: Arc::new(()),
            coordinates,
            ordering: options.ordering,
            use_btf: options.use_btf,
            structural_rank,
            num_singletons,
            pinned_prefix_len: 0,
            unmatched_rows: unmatched_rows.into(),
            unmatched_cols: unmatched_cols.into(),
            row_perm: row_perm.into(),
            col_perm: col_perm.into(),
            inv_col_perm: inv_col_perm.into(),
            block_offsets: block_offsets.into(),
            max_block_size,
            max_panel_block,
            num_supernodes,
            max_supernode_width,
            has_etree_parallelism,
            blocks: blocks.into(),
            off_ptrs: off_ptrs.into(),
            off_rows: off_rows.into(),
            off_src_indices: off_src_indices.into(),
            mc64_scales,
        })
    }

    /// Immutable coordinates shared with every workspace and completed factor.
    pub fn pattern(&self) -> &CompressedPattern<I> {
        &self.coordinates
    }

    /// Order of the analyzed matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Number of stored input entries before fill-in.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    #[inline]
    pub(crate) fn pattern_hash(&self) -> u128 {
        self.coordinates.pattern_hash()
    }

    /// Ordering strategy requested for the diagonal blocks.
    #[inline]
    pub fn ordering(&self) -> Ordering {
        self.ordering
    }

    /// Whether block triangular decomposition was requested.
    #[inline]
    pub fn use_btf(&self) -> bool {
        self.use_btf
    }

    /// Number of matched entries in the transversal used for analysis.
    #[inline]
    pub fn structural_rank(&self) -> usize {
        self.structural_rank
    }

    /// Original row indices left unmatched by the maximum transversal (empty when full rank
    /// or when matching was skipped with `use_btf == false` in [`Self::analyze`]).
    #[inline]
    pub fn unmatched_rows(&self) -> &[usize] {
        &self.unmatched_rows
    }

    /// Original column indices left unmatched by the maximum transversal (empty when full rank
    /// or when matching was skipped with `use_btf == false` in [`Self::analyze`]).
    #[inline]
    pub fn unmatched_cols(&self) -> &[usize] {
        &self.unmatched_cols
    }

    /// Pair of `(unmatched_rows, unmatched_cols)` in original 0-based matrix coordinates.
    #[inline]
    pub fn unmatched_indices(&self) -> (&[usize], &[usize]) {
        (&self.unmatched_rows, &self.unmatched_cols)
    }

    /// Number of leading pinned `(row, col)` pivot pairs fixed by
    /// [`Self::analyze_with_pinned_pivots`] (`0` for standard analysis).
    #[inline]
    pub fn pinned_prefix_len(&self) -> usize {
        self.pinned_prefix_len
    }

    /// Number of diagonal blocks, including singletons.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Number of diagonal blocks of order one.
    #[inline]
    pub fn num_singletons(&self) -> usize {
        self.num_singletons
    }

    /// Number of non-trivial (`size >= 2`) BTF diagonal blocks eligible for parallel factorization.
    #[inline]
    pub fn num_nontrivial_blocks(&self) -> usize {
        self.blocks.len().saturating_sub(self.num_singletons)
    }

    /// Estimated aggregate factorization work across all BTF blocks (`sum(max(size^2, block_nnz))`),
    /// compared against `SchedulerPolicy::min_parallel_block_work` to gate parallel BTF dispatch.
    #[inline]
    pub fn total_btf_work(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                BlockSymbolic::Singleton { .. } => 1,
                BlockSymbolic::Block {
                    size, src_indices, ..
                } => size.saturating_mul(*size).max(src_indices.len()),
            })
            .sum()
    }

    /// Order of the largest diagonal block, or zero for an empty matrix.
    #[inline]
    pub fn max_block_size(&self) -> usize {
        self.max_block_size
    }

    /// Number of BTF blocks selected for panel factorization, assuming
    /// sufficient scratch. Low-fill blocks use scalar Gilbert-Peierls.
    pub fn num_supernodal_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(
                |b| matches!(b, BlockSymbolic::Block {supernodes, ..} if !supernodes.is_empty()),
            )
            .count()
    }

    /// Total relaxed supernode panels planned across all BTF blocks.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.num_supernodes
    }

    /// Largest relaxed supernode panel width across all non-trivial BTF blocks.
    #[inline]
    pub fn max_supernode_width(&self) -> usize {
        self.max_supernode_width
    }

    /// Whether at least one diagonal block contains an intra-block elimination-tree task-DAG
    /// parallel schedule for multi-core factorization and refactorization.
    #[inline]
    pub fn has_etree_parallelism(&self) -> bool {
        self.has_etree_parallelism
    }

    /// Boundaries of the diagonal blocks in permutation order, including the final size.
    #[inline]
    pub fn block_offsets(&self) -> &[usize] {
        &self.block_offsets
    }

    /// Original row at each permuted position before numerical pivoting.
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Original column at each permuted position.
    #[inline]
    pub fn col_perm(&self) -> &[I] {
        &self.col_perm
    }

    /// Permuted position of each original column.
    #[inline]
    pub fn inv_col_perm(&self) -> &[I] {
        &self.inv_col_perm
    }

    /// Dual MC64 row equilibration multipliers (`len == nrows()`), present when constructed via
    /// [`Self::analyze_matrix`] / [`Self::from_matrix`] / [`Self::from_matrix_with_options`].
    #[inline]
    pub fn row_equilibration(&self) -> Option<&[f64]> {
        self.mc64_scales.as_ref().map(|(r, _)| r.as_ref())
    }

    /// Dual MC64 column equilibration multipliers (`len == nrows()`), present when constructed via
    /// [`Self::analyze_matrix`] / [`Self::from_matrix`] / [`Self::from_matrix_with_options`].
    #[inline]
    pub fn col_equilibration(&self) -> Option<&[f64]> {
        self.mc64_scales.as_ref().map(|(_, c)| c.as_ref())
    }

    /// Per-lane Gilbert-Peierls + supernodal `SME2` frontal panel workspace requirement for
    /// a block of dimension `dim`.
    fn block_factor_scratch_req<T: KernelScalar>(dim: usize, panel_dim: usize) -> StackReq {
        if dim == 0 {
            return StackReq::EMPTY;
        }
        let x_req = StackReq::new_aligned::<T>(dim, LANE_ALIGN);
        let idx_req = StackReq::new::<usize>(dim);
        let scalar_req = x_req
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req);
        if panel_dim < MIN_PANEL_DIM {
            return scalar_req;
        }
        let dim = panel_dim;
        let idx_req = StackReq::new::<usize>(dim);
        let pw = MAX_SUPERNODE_PANEL;
        // Row-major panel workspace P(dim × pw), U_tile(pw × pw), T_tile(dim × pw),
        // SME2 GEMM packing scratch (~2 * dim * pw + 64 KiB), plus mark/reach/touched index slices.
        let panel_req = StackReq::new_aligned::<T>(dim.saturating_mul(pw), LANE_ALIGN);
        let u_req = StackReq::new_aligned::<T>(pw.saturating_mul(pw), LANE_ALIGN);
        let t_req = StackReq::new_aligned::<T>(dim.saturating_mul(pw), LANE_ALIGN);
        let gemm_pack_elems = dim
            .saturating_mul(pw)
            .saturating_mul(2)
            .saturating_add(8192);
        let gemm_req = StackReq::new_aligned::<T>(gemm_pack_elems, LANE_ALIGN);
        let supernodal_req = panel_req
            .and(u_req)
            .and(t_req)
            .and(gemm_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(StackReq::new::<u64>(dim))
            .and(idx_req);
        scalar_req.or(supernodal_req)
    }

    /// Static upper-bound scratch requirement for [`crate::lu::SparseLu::factor`] on an `n × n`
    /// matrix before [`SymbolicLu::analyze`] has been called.
    pub fn factor_scratch_req_for_dim<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        exec.fission_scratch_req(Self::block_factor_scratch_req::<T>(n, n))
    }

    /// Recommended transient scratch for panel updates in [`crate::lu::SparseLu::factor`]
    /// (scales with `max_block_size` and `exec.lanes()` via 128-byte-aligned fission).
    pub fn factor_scratch_req<T: KernelScalar>(&self, exec: Executor<'_>) -> StackReq {
        if self.max_block_size <= 1 {
            return StackReq::EMPTY;
        }
        let per_lane =
            Self::block_factor_scratch_req::<T>(self.max_block_size, self.max_panel_block);
        if self.blocks.len() <= 1 && !self.has_etree_parallelism {
            per_lane
        } else {
            exec.fission_scratch_req(per_lane)
        }
    }

    /// Minimum workspace for scalar LU. With additional space dense panels may run.
    pub fn scalar_factor_scratch_req<T: KernelScalar>(&self, exec: Executor<'_>) -> StackReq {
        if self.max_block_size <= 1 {
            return StackReq::EMPTY;
        }
        let per_lane = Self::block_factor_scratch_req::<T>(self.max_block_size, 0);
        if self.blocks.len() <= 1 && !self.has_etree_parallelism {
            per_lane
        } else {
            exec.fission_scratch_req(per_lane)
        }
    }

    /// Exact transient scratch required by [`crate::lu::SparseLu::refactor`], covering both
    /// fast pattern reuse and automatic [`crate::lu::RefactorStatus::Repivoted`] fallback.
    pub fn refactor_scratch_req<T: KernelScalar>(&self, exec: Executor<'_>) -> StackReq {
        self.factor_scratch_req::<T>(exec)
    }

    // Use identical policy for sizing and execution, including custom executors.
    pub(super) fn rhs_block_width(nrhs: usize, exec: Executor<'_>) -> usize {
        let policy = gemmstone_core::KernelThresholds::for_executor(exec);
        if nrhs >= policy.multi_rhs_batch_min {
            policy.multi_rhs_block_cols.clamp(8, 32).min(nrhs)
        } else {
            1
        }
    }

    /// Exact transient scratch required by [`crate::lu::SparseLu::solve_in_place`] (including
    /// coalesced multi-RHS panel buffers when `nrhs >= multi_rhs_batch_min`).
    pub fn solve_scratch_req<T: KernelScalar>(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if self.n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let blk = Self::rhs_block_width(nrhs, exec);
        let global = StackReq::new_aligned::<T>(self.n.saturating_mul(blk), LANE_ALIGN);
        let per_lane = if self.max_block_size <= 1 {
            global
        } else {
            global.and(StackReq::new_aligned::<T>(
                self.max_block_size.saturating_mul(blk),
                LANE_ALIGN,
            ))
        };

        if blk > 1 && exec.lanes() > 1 && nrhs >= blk.saturating_mul(2) {
            exec.fission_scratch_req(per_lane)
        } else {
            per_lane
        }
    }

    /// Exact transient scratch required by [`crate::lu::SparseLu::estimate_rcond_1`].
    pub fn rcond_scratch_req<T: KernelScalar>(&self, exec: Executor<'_>) -> StackReq {
        gemmstone_core::rcond::rcond_estimate_scratch_req::<T>(
            self.n,
            self.solve_scratch_req::<T>(1, exec),
        )
    }

    /// Estimate persistent factor storage, peak dense front panel size, and single-lane scratch
    /// memory in bytes for scalar type `T` prior to numeric factorization.
    pub fn memory_telemetry<T: KernelScalar>(&self) -> FrontMemoryTelemetry {
        if self.n == 0 {
            return FrontMemoryTelemetry::default();
        }

        let t_size = size_of::<T>();
        let i_size = size_of::<I>();
        let u_size = size_of::<usize>();

        let mut estimated_factor_bytes = self.off_src_indices.len().saturating_mul(t_size);

        for block in self.blocks.iter() {
            match block {
                BlockSymbolic::Singleton { .. } => {
                    estimated_factor_bytes =
                        estimated_factor_bytes.saturating_add(t_size.saturating_mul(2));
                }
                BlockSymbolic::Block {
                    size,
                    est_nnz,
                    src_indices,
                    ..
                } => {
                    let val_bytes = est_nnz
                        .saturating_mul(2)
                        .saturating_add(size.saturating_mul(2))
                        .saturating_mul(t_size);
                    let idx_bytes = est_nnz.saturating_mul(2).saturating_mul(i_size);
                    let ptr_bytes = size
                        .saturating_mul(4)
                        .saturating_add(2)
                        .saturating_mul(u_size);
                    let tape_bytes = src_indices.len().saturating_mul(size_of::<(u32, u32)>());

                    estimated_factor_bytes = estimated_factor_bytes
                        .saturating_add(val_bytes)
                        .saturating_add(idx_bytes)
                        .saturating_add(ptr_bytes)
                        .saturating_add(tape_bytes);
                }
            }
        }

        let peak_scratch_bytes = self.factor_scratch_req::<T>(Executor::Seq).size_bytes();

        let (max_front_dim, peak_front_bytes) = if self.max_panel_block > 0 {
            let pw = self.max_supernode_width.clamp(1, MAX_SUPERNODE_PANEL);
            (
                self.max_panel_block,
                self.max_panel_block
                    .saturating_mul(pw)
                    .saturating_mul(t_size),
            )
        } else if self.max_block_size > 1 {
            (
                self.max_block_size,
                self.max_block_size.saturating_mul(t_size),
            )
        } else {
            (1, t_size)
        };

        let estimated_total_bytes = estimated_factor_bytes.saturating_add(peak_scratch_bytes);

        FrontMemoryTelemetry {
            estimated_factor_bytes,
            peak_front_bytes,
            peak_scratch_bytes,
            estimated_total_bytes,
            num_supernodes: self.num_supernodes,
            max_front_dim,
        }
    }

    /// Compute [`Self::memory_telemetry`] for scalar type `T` and verify it fits within `budget`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if any configured ceiling in `budget` is
    /// exceeded by the estimated factor, peak front, or total memory footprint.
    pub fn check_memory_budget<T: KernelScalar>(
        &self,
        budget: MemoryBudget,
    ) -> Result<FrontMemoryTelemetry, SolveError> {
        let telemetry = self.memory_telemetry::<T>();
        telemetry.check_budget(budget)?;
        Ok(telemetry)
    }
}
