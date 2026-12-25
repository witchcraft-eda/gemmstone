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
use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MemBuffer, MemStack, SolveError, StackReq, StructureError,
};

/// Maximum panel/supernode width used by frontal `SME2` sparse LU.
pub(crate) const MAX_SUPERNODE_PANEL: usize = 32;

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
    let mut remaining = n.saturating_mul(12);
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
/// using Liu's path-compressed algorithm (`O(nnz × α(n))`), then compute a
/// deterministic iterative DFS post-ordering `post[0..n]` and relaxed supernode column spans.
fn compute_etree_postorder_and_supernodes(
    n: usize,
    local_ptrs: &[usize],
    local_rows: &[usize],
    target_width: usize,
    stack: &mut MemStack,
) -> (Vec<usize>, Vec<(usize, usize)>) {
    const NONE: usize = usize::MAX;
    if n <= 2 {
        return ((0..n).collect(), Vec::new());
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

    if !prefer_panels {
        return (post, Vec::new());
    }

    let (mut inv_post, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut post_parent, stack) = stack.make_with::<usize>(n, |_| NONE);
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

    (post, supernodes)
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
        est_nnz: usize,
    },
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
        //    within each non-trivial block, and record relaxed supernode panel spans.
        let mut block_supernodes: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_blocks];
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
                    | Ordering::Markowitz => {
                        let perm = match options.ordering {
                            Ordering::Amd => amd_order_raw(bs, &local_ptrs, &local_rows),
                            Ordering::Colamd => colamd_order_raw(bs, bs, &local_ptrs, &local_rows),
                            Ordering::Rcm => rcm_order_raw(bs, &local_ptrs, &local_rows),
                            Ordering::NestedDissection => {
                                nested_dissection_order_raw(bs, &local_ptrs, &local_rows)
                            }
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
                            let (post, spans) = compute_etree_postorder_and_supernodes(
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

                let est_nnz = src_indices.len().saturating_mul(2).saturating_add(bs);
                let supernodes = std::mem::take(&mut block_supernodes[b]);
                if !supernodes.is_empty() {
                    max_panel_block = max_panel_block.max(bs);
                }
                num_supernodes += supernodes.len();
                for &(s0, s1) in &supernodes {
                    max_supernode_width = max_supernode_width.max(s1 - s0);
                }
                blocks.push(BlockSymbolic::Block {
                    offset: start,
                    size: bs,
                    col_ptrs,
                    local_rows,
                    src_indices,
                    supernodes,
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
            .and(idx_req)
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
        if self.blocks.len() <= 1 {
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
        if self.blocks.len() <= 1 {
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
}
