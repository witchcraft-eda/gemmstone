//! Generic sparse least squares by COLAMD-ordered elimination-tree supernodal / blocked
//! Householder QR over real and complex scalars (`f32`, `f64`, `Complex32`, `Complex64`),
//! with reusable [`SymbolicSparseQr`] analysis, [`SparseQrWorkspace`] zero-allocation
//! numerical refactorization, Compact-WY Level-3 BLAS frontal updates, `R`-factor extraction,
//! multi-RHS solves, and rank-deficiency detection.

use crate::lu::ordering::colamd_order_raw;
use crate::memory::{FrontMemoryTelemetry, MemoryBudget};
use crate::{CompressedMat, CompressedPattern, CompressedView, Major, SolveError, SparseIndex};
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, NumericError, One, StackReq, Zero, checked_div_field,
};
use gemmstone_kernels::{Accum, Conj, gemm_conj, gemm_scratch_req, panel::axpy_contiguous};
use gemmstone_matrix::Mat;
use std::mem::size_of;

const NONE: usize = usize::MAX;

/// Minimum pivot columns per leaf front-subtree to fork a parallel QR task.
const MIN_QR_PARALLEL_COLS: usize = 32;

/// Maximum binary fork depth (`2^6 = 64` leaf subtrees) for parallel multifrontal QR.
const MAX_QR_PARALLEL_DEPTH: usize = 6;

/// Static binary fork-join task node over contiguous post-ordered supernodal QR front ranges.
#[derive(Clone, Copy, Debug)]
enum QrFrontTask {
    /// Factor fronts `f_start..f_end` sequentially.
    Seq { f_start: usize, f_end: usize },
    /// Factor disjoint front subtrees `[f_start..f_mid)` and `[f_mid..f_sep)` concurrently via
    /// `Executor::join`, then factor separator fronts `f_sep..f_end`.
    Fork {
        left: usize,
        right: usize,
        f_start: usize,
        f_mid: usize,
        f_sep: usize,
        f_end: usize,
    },
}

/// Precomputed static fork-join schedule for parallel elimination-tree [`SparseQr`] factorization.
#[derive(Clone, Debug, Default)]
struct QrFrontParallelPlan {
    nodes: Vec<QrFrontTask>,
}

impl QrFrontParallelPlan {
    #[inline]
    fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(QrFrontTask::Fork { .. }))
    }
}

/// Maximum pivot columns amalgamated into a single column front.
const MAX_FRONT_PIVOTS: usize = 64;

/// Maximum subtree size merged into a single relaxed leaf front.
const RELAX_SUBTREE_SIZE: usize = 8;

/// Maximum pivot width for relaxed chain amalgamation.
const RELAX_CHAIN_MAX_WIDTH: usize = 8;

/// Panel width for blocked Compact-WY Householder reflections inside a front.
const QR_FRONT_BLOCK: usize = 32;

/// Minimum live reflectors in a panel to dispatch Compact-WY `gemm_conj`.
const QR_WY_MIN_PANEL: usize = 4;

/// Minimum trailing columns (or RHS columns) to dispatch Compact-WY `gemm_conj`.
const QR_WY_MIN_TRAILING: usize = 8;

/// Minimum active rows in a front to dispatch Compact-WY `gemm_conj`.
const QR_WY_MIN_ROWS: usize = 8;

/// Configuration options for [`SparseQr`] numeric factorization.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SparseQrOptions {
    /// Optional explicit absolute rank tolerance.
    ///
    /// When `None` (default), each column `k` uses an automatic pivot threshold
    /// `EPSILON * nonzero_rows * max_abs_col[k]`. When `Some(tol)`, every column uses
    /// `tol` directly. Must be finite and nonnegative when provided.
    pub rank_tolerance: Option<f64>,
    /// When `true`, factorization succeeds on rank-deficient matrices so [`SparseQr::rank`],
    /// [`SparseQr::is_full_rank`], and [`SparseQr::r_factor`] can be inspected. When `false`
    /// (default), rank-deficient matrices fail with [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`].
    pub allow_rank_deficient: bool,
}

impl SparseQrOptions {
    /// Construct options that allow rank-deficient factorizations for rank inspection and
    /// `R`-factor extraction.
    #[inline]
    pub fn rank_revealing() -> Self {
        Self {
            rank_tolerance: None,
            allow_rank_deficient: true,
        }
    }

    /// Set an explicit absolute rank tolerance.
    #[inline]
    pub fn with_rank_tolerance(mut self, tol: f64) -> Self {
        self.rank_tolerance = Some(tol);
        self
    }

    /// Configure whether factorization should succeed on rank-deficient inputs.
    #[inline]
    pub fn with_allow_rank_deficient(mut self, allow: bool) -> Self {
        self.allow_rank_deficient = allow;
        self
    }
}

/// Symbolic description of one supernodal column front in the column elimination tree.
#[derive(Debug, Clone)]
struct FrontPlan {
    col_start: usize,
    pivot_cols: usize,
    col_ptr: usize,
    width: usize,
    orig_row_start: usize,
    orig_row_end: usize,
    parent_front: usize,
    parent_col_map_ptr: usize,
    child_ptr: usize,
    child_end: usize,
    max_rows: usize,
}

/// Numeric metadata recorded per front during factorization for `Q^H` application in solves.
#[derive(Debug, Clone, Copy)]
struct FrontFactorMeta {
    col_start: usize,
    pivot_cols: usize,
    m_c: usize,
    r_piv_end: usize,
    num_reflectors: usize,
    contrib_rows: usize,
    orig_row_start: usize,
    orig_row_end: usize,
    child_ptr: usize,
    child_end: usize,
    v_start: usize,
    tau_start: usize,
}

/// Reusable symbolic analysis for [`SparseQr<T>`], caching the COLAMD + postordered column
/// permutation, column elimination tree of `A^T A`, supernodal front hierarchy, pre-mapped
/// front-local column indices, and source value gather offsets.
#[derive(Debug, Clone)]
pub struct SymbolicSparseQr {
    rows: usize,
    cols: usize,
    major: Major,
    nnz: usize,
    pattern_hash: u128,
    /// `col_perm[k]` is the original column index placed at ordered column `k`.
    col_perm: Vec<usize>,
    /// Elementary transpositions that map a permuted solution `y` back into original column order.
    unperm_swaps: Vec<(usize, usize)>,
    /// Column elimination tree parent array in postordered COLAMD coordinates (`usize::MAX` for roots).
    etree: Vec<usize>,
    /// Sorted unique original indices of active rows (for untouched-row residual norm scanning).
    sorted_active_rows: Vec<usize>,
    /// Supernodal front plans in bottom-up topological order.
    fronts: Vec<FrontPlan>,
    /// Concatenated ordered column lists for all fronts.
    front_cols: Vec<usize>,
    /// Original row indices grouped contiguously by owning front.
    front_orig_rows: Vec<usize>,
    /// Child front indices grouped contiguously by parent front.
    front_children: Vec<usize>,
    /// Mapping from each front's trailing column index to its local column in `parent_front`.
    child_to_parent_col: Vec<usize>,
    /// Row boundaries (`len == front_orig_rows.len() + 1`) into `in_cols`, `in_local_cols`,
    /// and `in_src_offsets`.
    in_ptrs: Vec<usize>,
    /// Ordered COLAMD column indices for each entry in front-ordered original rows.
    in_cols: Vec<usize>,
    /// Local column index (`0..front.width`) within the owning front for each entry.
    in_local_cols: Vec<usize>,
    /// Direct offset into `CompressedView::values()` for each entry.
    in_src_offsets: Vec<usize>,
    /// Static fork-join schedule over disjoint column-elimination-tree front subtrees.
    front_plan: QrFrontParallelPlan,
}

/// Build a static binary fork-join schedule over disjoint supernodal QR front subtrees.
fn build_qr_front_parallel_plan(
    ncols: usize,
    fronts: &[FrontPlan],
    front_children: &[usize],
) -> QrFrontParallelPlan {
    let num_fronts = fronts.len();

    if num_fronts < 2 || ncols < 2 * MIN_QR_PARALLEL_COLS {
        return QrFrontParallelPlan::default();
    }

    let mut col_prefix = Vec::with_capacity(num_fronts + 1);

    for f in fronts {
        col_prefix.push(f.col_start);
    }

    col_prefix.push(ncols);

    let mut work_prefix = Vec::with_capacity(num_fronts + 1);
    work_prefix.push(0usize);

    for (idx, plan) in fronts.iter().enumerate() {
        let w = plan
            .max_rows
            .saturating_mul(plan.width)
            .saturating_mul(plan.pivot_cols.max(1))
            .max(1);
        work_prefix.push(work_prefix[idx].saturating_add(w));
    }

    let mut nodes = Vec::new();
    build_qr_front_node(
        0,
        num_fronts,
        0,
        fronts,
        front_children,
        &col_prefix,
        &work_prefix,
        &mut nodes,
    );

    QrFrontParallelPlan { nodes }
}

#[allow(clippy::too_many_arguments)]
fn build_qr_front_node(
    f_start: usize,
    f_end: usize,
    depth: usize,
    fronts: &[FrontPlan],
    front_children: &[usize],
    col_prefix: &[usize],
    work_prefix: &[usize],
    nodes: &mut Vec<QrFrontTask>,
) -> usize {
    let my_idx = nodes.len();
    nodes.push(QrFrontTask::Seq { f_start, f_end });

    let col_start = col_prefix[f_start];
    let col_end = col_prefix[f_end];
    let col_len = col_end - col_start;

    if depth >= MAX_QR_PARALLEL_DEPTH || col_len < 2 * MIN_QR_PARALLEL_COLS || f_end - f_start < 2 {
        return my_idx;
    }

    let min_cols = (col_len / 2).max(2 * MIN_QR_PARALLEL_COLS);
    let f_sep_floor = (f_start..=f_end)
        .find(|&f| col_prefix[f] - col_start >= min_cols)
        .unwrap_or(f_end);

    let mut best_split: Option<(usize, usize)> = None;

    if let Some(f_mid) = find_balanced_qr_front_cut(f_start, f_end, fronts, col_prefix, work_prefix)
        && qr_front_subtrees_closed(f_start, f_mid, f_end, fronts, front_children)
    {
        best_split = Some((f_mid, f_end));
    }

    if best_split.is_none() {
        let mut checked = 0usize;
        let stride = ((f_end - f_sep_floor) / 32).max(1);

        for f_sep in (f_sep_floor..f_end).rev() {
            let plan = &fronts[f_sep];
            let is_branch = plan.child_end.saturating_sub(plan.child_ptr) >= 2;
            let is_sample = (f_end - f_sep).is_multiple_of(stride);

            if !is_branch && !is_sample {
                continue;
            }

            checked += 1;

            if let Some(f_mid) =
                find_balanced_qr_front_cut(f_start, f_sep, fronts, col_prefix, work_prefix)
                && qr_front_subtrees_closed(f_start, f_mid, f_sep, fronts, front_children)
            {
                best_split = Some((f_mid, f_sep));
                break;
            }

            if checked >= 64 {
                break;
            }
        }
    }

    let Some((f_mid, f_sep)) = best_split else {
        return my_idx;
    };

    let left = build_qr_front_node(
        f_start,
        f_mid,
        depth + 1,
        fronts,
        front_children,
        col_prefix,
        work_prefix,
        nodes,
    );
    let right = build_qr_front_node(
        f_mid,
        f_sep,
        depth + 1,
        fronts,
        front_children,
        col_prefix,
        work_prefix,
        nodes,
    );

    nodes[my_idx] = QrFrontTask::Fork {
        left,
        right,
        f_start,
        f_mid,
        f_sep,
        f_end,
    };

    my_idx
}

fn find_balanced_qr_front_cut(
    f_start: usize,
    f_sep: usize,
    fronts: &[FrontPlan],
    col_prefix: &[usize],
    work_prefix: &[usize],
) -> Option<usize> {
    let c_start = col_prefix[f_start];
    let c_sep = col_prefix[f_sep];
    let total_work = work_prefix[f_sep] - work_prefix[f_start];

    let mut running_max = f_start;
    let mut best_mid: Option<usize> = None;
    let mut best_imbalance = usize::MAX;

    for (f, plan) in fronts.iter().enumerate().take(f_sep).skip(f_start) {
        let p = plan.parent_front;
        let target = if p != NONE && p < f_sep { p } else { f };

        if target > running_max {
            running_max = target;
        }

        let f_mid = f + 1;

        if f_mid < f_sep
            && col_prefix[f_mid] - c_start >= MIN_QR_PARALLEL_COLS
            && c_sep - col_prefix[f_mid] >= MIN_QR_PARALLEL_COLS
            && running_max < f_mid
        {
            let left_work = work_prefix[f_mid] - work_prefix[f_start];
            let right_work = total_work.saturating_sub(left_work);
            let imbalance = left_work.abs_diff(right_work);

            if imbalance < best_imbalance {
                best_imbalance = imbalance;
                best_mid = Some(f_mid);
            }
        }
    }

    best_mid
}

fn qr_front_subtrees_closed(
    f_start: usize,
    f_mid: usize,
    f_sep: usize,
    fronts: &[FrontPlan],
    front_children: &[usize],
) -> bool {
    for (f, p) in fronts.iter().enumerate().take(f_mid).skip(f_start) {
        for &child in &front_children[p.child_ptr..p.child_end] {
            if child < f_start || child >= f {
                return false;
            }
        }
    }

    for (f, p) in fronts.iter().enumerate().take(f_sep).skip(f_mid) {
        for &child in &front_children[p.child_ptr..p.child_end] {
            if child < f_mid || child >= f {
                return false;
            }
        }
    }

    true
}

/// Decompose the unpermutation `out[orig] = y[inv_col_perm[orig]]` into `< n` in-place swaps.
fn build_unperm_swaps(inv_col_perm: &[usize]) -> Vec<(usize, usize)> {
    let n = inv_col_perm.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut pos: Vec<usize> = (0..n).collect();
    let mut swaps = Vec::new();

    for (i, &want) in inv_col_perm.iter().enumerate() {
        let j = pos[want];

        if i != j {
            swaps.push((i, j));
            let cur_i = cur[i];
            cur.swap(i, j);
            pos[want] = i;
            pos[cur_i] = j;
        }
    }

    swaps
}

/// Compute DFS postordering of an elimination forest (`parent[i] > i` or `NONE`).
fn postorder_etree(parent: &[usize]) -> Vec<usize> {
    let n = parent.len();
    let mut first_child = vec![NONE; n];
    let mut next_sibling = vec![NONE; n];

    for j in (0..n).rev() {
        let p = parent[j];

        if p != NONE {
            next_sibling[j] = first_child[p];
            first_child[p] = j;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);

    for (root, &p) in parent.iter().enumerate().take(n) {
        if p != NONE {
            continue;
        }

        stack.push(root);

        while let Some(&u) = stack.last() {
            let child = first_child[u];

            if child != NONE {
                first_child[u] = next_sibling[child];
                stack.push(child);
            } else {
                stack.pop();
                post.push(u);
            }
        }
    }

    post
}

impl SymbolicSparseQr {
    /// Analyze a tall (`nrows >= ncols`) CSR or CSC sparsity pattern, computing the COLAMD
    /// column permutation, column elimination tree of `A^T A`, postordering, and supernodal
    /// front hierarchy once for reuse across repeated numeric factorizations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern.nrows() < pattern.ncols()`.
    pub fn analyze<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        let (m, n) = (pattern.nrows(), pattern.ncols());

        if m < n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (m, n),
            });
        }

        let major = pattern.major();
        let nnz = pattern.nnz();
        let pattern_hash = pattern.pattern_hash();

        if n == 0 {
            return Ok(Self {
                rows: m,
                cols: 0,
                major,
                nnz,
                pattern_hash,
                col_perm: Vec::new(),
                unperm_swaps: Vec::new(),
                etree: Vec::new(),
                sorted_active_rows: Vec::new(),
                fronts: Vec::new(),
                front_cols: Vec::new(),
                front_orig_rows: Vec::new(),
                front_children: Vec::new(),
                child_to_parent_col: Vec::new(),
                in_ptrs: vec![0],
                in_cols: Vec::new(),
                in_local_cols: Vec::new(),
                in_src_offsets: Vec::new(),
                front_plan: QrFrontParallelPlan::default(),
            });
        }

        // Collect structural coordinates with their source offset in `O(nnz + n)` memory
        // (never allocating `O(m)` buffers so sparse matrices with huge empty row spaces stay lean).
        let mut entries: Vec<(usize, usize, usize)> = Vec::with_capacity(nnz);
        let ptrs = pattern.ptrs();
        let indices = pattern.indices();

        for lane in 0..pattern.major_dim() {
            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();

            for (local, &minor) in indices[start..end].iter().enumerate() {
                let offset = start + local;
                let (i, j) = match major {
                    Major::Row => (lane, minor.to_usize()),
                    Major::Col => (minor.to_usize(), lane),
                };
                entries.push((i, j, offset));
            }
        }

        let mut sorted_active_rows: Vec<usize> = entries.iter().map(|&(i, _, _)| i).collect();
        sorted_active_rows.sort_unstable();
        sorted_active_rows.dedup();
        let active_rows = sorted_active_rows.len();

        if active_rows == 0 {
            let col_perm: Vec<usize> = (0..n).collect();
            return Ok(Self {
                rows: m,
                cols: n,
                major,
                nnz,
                pattern_hash,
                col_perm,
                unperm_swaps: Vec::new(),
                etree: vec![NONE; n],
                sorted_active_rows,
                fronts: Vec::new(),
                front_cols: Vec::new(),
                front_orig_rows: Vec::new(),
                front_children: Vec::new(),
                child_to_parent_col: Vec::new(),
                in_ptrs: vec![0],
                in_cols: Vec::new(),
                in_local_cols: Vec::new(),
                in_src_offsets: Vec::new(),
                front_plan: QrFrontParallelPlan::default(),
            });
        }

        // Compact original rows into `0..active_rows` and run COLAMD on the bipartite graph.
        let mut col_counts = vec![0usize; n];
        let mut compact_orig: Vec<(usize, usize, usize)> = Vec::with_capacity(entries.len());

        for &(orig_r, orig_c, src_off) in &entries {
            let cr = sorted_active_rows
                .binary_search(&orig_r)
                .expect("active row recorded");
            col_counts[orig_c] += 1;
            compact_orig.push((cr, orig_c, src_off));
        }

        let col_perm_0 = if n > 2 {
            let mut csc_ptrs = Vec::with_capacity(n + 1);
            csc_ptrs.push(0usize);

            for &cnt in &col_counts {
                csc_ptrs.push(csc_ptrs.last().unwrap() + cnt);
            }

            let mut cursor = csc_ptrs[..n].to_vec();
            let mut csc_rows = vec![0usize; compact_orig.len()];

            for &(cr, orig_c, _) in &compact_orig {
                let pos = cursor[orig_c];
                csc_rows[pos] = cr;
                cursor[orig_c] = pos + 1;
            }

            colamd_order_raw(active_rows, n, &csc_ptrs, &csc_rows)
        } else {
            (0..n).collect()
        };

        let mut inv_col_perm_0 = vec![0usize; n];

        for (ord_c, &orig_c) in col_perm_0.iter().enumerate() {
            inv_col_perm_0[orig_c] = ord_c;
        }

        // Build CSC column lists in COLAMD order to compute the exact column elimination tree
        // of `A^T A` without forming `A^T A` (Davis `cs_etree(A, ata = true)`).
        let mut ord_col_counts = vec![0usize; n];

        for &(_, orig_c, _) in &compact_orig {
            ord_col_counts[inv_col_perm_0[orig_c]] += 1;
        }

        let mut ord_csc_ptrs = Vec::with_capacity(n + 1);
        ord_csc_ptrs.push(0usize);

        for &cnt in &ord_col_counts {
            ord_csc_ptrs.push(ord_csc_ptrs.last().unwrap() + cnt);
        }

        let mut ord_cursor = ord_csc_ptrs[..n].to_vec();
        let mut ord_csc_rows = vec![0usize; compact_orig.len()];

        for &(cr, orig_c, _) in &compact_orig {
            let ord_c = inv_col_perm_0[orig_c];
            let pos = ord_cursor[ord_c];
            ord_csc_rows[pos] = cr;
            ord_cursor[ord_c] = pos + 1;
        }

        let mut raw_etree = vec![NONE; n];
        let mut ancestor = vec![NONE; n];
        let mut prev_col = vec![NONE; active_rows];

        for k in 0..n {
            for &cr in &ord_csc_rows[ord_csc_ptrs[k]..ord_csc_ptrs[k + 1]] {
                let mut i = prev_col[cr];

                while i != NONE && i < k {
                    let inext = ancestor[i];
                    ancestor[i] = k;

                    if inext == NONE {
                        raw_etree[i] = k;
                    }

                    i = inext;
                }

                prev_col[cr] = k;
            }
        }

        // Postorder the column elimination tree so every subtree and supernode is contiguous.
        let post = postorder_etree(&raw_etree);
        let mut inv_post = vec![0usize; n];

        for (new_k, &old_k) in post.iter().enumerate() {
            inv_post[old_k] = new_k;
        }

        let mut col_perm = vec![0usize; n];
        let mut inv_col_perm = vec![0usize; n];
        let mut etree = vec![NONE; n];

        for (new_k, &old_k) in post.iter().enumerate() {
            let orig_c = col_perm_0[old_k];
            col_perm[new_k] = orig_c;
            inv_col_perm[orig_c] = new_k;

            let old_p = raw_etree[old_k];
            if old_p != NONE {
                etree[new_k] = inv_post[old_p];
            }
        }

        let unperm_swaps = build_unperm_swaps(&inv_col_perm);

        // Build per-compact-row sorted entries and CSC lists in final postordered coordinates.
        let mut row_counts = vec![0usize; active_rows];
        let mut final_col_counts = vec![0usize; n];

        for &(cr, orig_c, _) in &compact_orig {
            row_counts[cr] += 1;
            final_col_counts[inv_col_perm[orig_c]] += 1;
        }

        let mut raw_ptrs = Vec::with_capacity(active_rows + 1);
        raw_ptrs.push(0usize);

        for &cnt in &row_counts {
            raw_ptrs.push(raw_ptrs.last().unwrap() + cnt);
        }

        let mut final_csc_ptrs = Vec::with_capacity(n + 1);
        final_csc_ptrs.push(0usize);

        for &cnt in &final_col_counts {
            final_csc_ptrs.push(final_csc_ptrs.last().unwrap() + cnt);
        }

        let mut row_cursor = raw_ptrs[..active_rows].to_vec();
        let mut col_cursor = final_csc_ptrs[..n].to_vec();
        let mut raw_entries = vec![(0usize, 0usize); compact_orig.len()];
        let mut final_csc_rows = vec![0usize; compact_orig.len()];

        for &(cr, orig_c, src_off) in &compact_orig {
            let ord_c = inv_col_perm[orig_c];
            let rp = row_cursor[cr];
            raw_entries[rp] = (ord_c, src_off);
            row_cursor[cr] = rp + 1;

            let cp = col_cursor[ord_c];
            final_csc_rows[cp] = cr;
            col_cursor[ord_c] = cp + 1;
        }

        let mut row_first_col = vec![0usize; active_rows];

        for cr in 0..active_rows {
            let slice = &mut raw_entries[raw_ptrs[cr]..raw_ptrs[cr + 1]];
            slice.sort_unstable_by_key(|&(c, _)| c);
            row_first_col[cr] = slice[0].0;
        }

        // Compute exact upper-bound row nonzero counts of `R` (column counts of `L` for `A^T A`)
        // to detect fundamental supernodes with zero spurious fill.
        let mut r_row_counts = vec![1usize; n];
        let mut mark = vec![NONE; n];

        for k in 0..n {
            mark[k] = k;

            for &cr in &final_csc_rows[final_csc_ptrs[k]..final_csc_ptrs[k + 1]] {
                let mut j = row_first_col[cr];

                while j != NONE && j < k && mark[j] != k {
                    mark[j] = k;
                    r_row_counts[j] += 1;
                    j = etree[j];
                }
            }
        }

        // Compute etree child counts and subtree sizes for fundamental + relaxed amalgamation.
        let mut child_count = vec![0usize; n];
        let mut subtree_size = vec![1usize; n];

        for j in 0..n {
            let p = etree[j];

            if p != NONE {
                child_count[p] += 1;
                subtree_size[p] += subtree_size[j];
            }
        }

        let in_small_subtree: Vec<bool> = subtree_size
            .iter()
            .map(|&sz| sz <= RELAX_SUBTREE_SIZE)
            .collect();

        // Partition `0..n` into contiguous supernodal column fronts `[col_start..col_end)`.
        let mut front_bounds: Vec<(usize, usize)> = Vec::new();
        let mut j = 0usize;

        while j < n {
            if in_small_subtree[j] {
                // Find the highest ancestor of `j` still inside a small subtree.
                // In postorder, `j` is the leftmost node of that subtree `[j..=root]`.
                let mut root = j;

                while etree[root] != NONE && in_small_subtree[etree[root]] {
                    root = etree[root];
                }

                debug_assert_eq!(root + 1 - subtree_size[root], j);
                front_bounds.push((j, root + 1));
                j = root + 1;
            } else {
                let start = j;
                let mut end = j + 1;

                while end < n && !in_small_subtree[end] && (end - start) < MAX_FRONT_PIVOTS {
                    if etree[end - 1] != end || child_count[end] != 1 {
                        break;
                    }

                    let is_fundamental = r_row_counts[end - 1] == r_row_counts[end] + 1;
                    let is_relaxed = (end - start) < RELAX_CHAIN_MAX_WIDTH
                        && r_row_counts[end] <= r_row_counts[end - 1].saturating_add(1);

                    if !is_fundamental && !is_relaxed {
                        break;
                    }

                    end += 1;
                }

                front_bounds.push((start, end));
                j = end;
            }
        }

        let num_fronts = front_bounds.len();
        let mut owner_front = vec![0usize; n];

        for (f, &(start, end)) in front_bounds.iter().enumerate() {
            for slot in &mut owner_front[start..end] {
                *slot = f;
            }
        }

        // Assign each active row to the front owning its leftmost ordered column.
        let mut front_row_counts = vec![0usize; num_fronts];

        for &first_c in &row_first_col {
            front_row_counts[owner_front[first_c]] += 1;
        }

        let mut front_orig_ptrs = Vec::with_capacity(num_fronts + 1);
        front_orig_ptrs.push(0usize);

        for &cnt in &front_row_counts {
            front_orig_ptrs.push(front_orig_ptrs.last().unwrap() + cnt);
        }

        let mut front_row_cursor = front_orig_ptrs[..num_fronts].to_vec();
        let mut front_compact_rows = vec![0usize; active_rows];

        for (cr, &first_c) in row_first_col.iter().enumerate() {
            let f = owner_front[first_c];
            let pos = front_row_cursor[f];
            front_compact_rows[pos] = cr;
            front_row_cursor[f] = pos + 1;
        }

        for f in 0..num_fronts {
            front_compact_rows[front_orig_ptrs[f]..front_orig_ptrs[f + 1]]
                .sort_unstable_by_key(|&cr| (row_first_col[cr], sorted_active_rows[cr]));
        }

        // Bottom-up symbolic front column assembly, parent-front linkage, and upper-bound row counts.
        let mut fronts: Vec<FrontPlan> = Vec::with_capacity(num_fronts);
        let mut front_cols: Vec<usize> = Vec::new();
        let mut child_lists: Vec<Vec<usize>> = vec![Vec::new(); num_fronts];
        let mut col_scratch: Vec<usize> = Vec::new();
        let mut max_contrib = vec![0usize; num_fronts];

        for (f, &(col_start, col_end)) in front_bounds.iter().enumerate() {
            let pivot_cols = col_end - col_start;
            let orig_row_start = front_orig_ptrs[f];
            let orig_row_end = front_orig_ptrs[f + 1];
            let n_orig = orig_row_end - orig_row_start;

            col_scratch.clear();
            col_scratch.extend(col_start..col_end);

            for &cr in &front_compact_rows[orig_row_start..orig_row_end] {
                for &(ord_c, _) in &raw_entries[raw_ptrs[cr]..raw_ptrs[cr + 1]] {
                    if ord_c >= col_end {
                        col_scratch.push(ord_c);
                    }
                }
            }

            let mut max_rows = n_orig;

            for &c in &child_lists[f] {
                let c_plan = &fronts[c];
                let c_tail_start = c_plan.col_ptr + c_plan.pivot_cols;
                let c_tail_end = c_plan.col_ptr + c_plan.width;
                col_scratch.extend_from_slice(&front_cols[c_tail_start..c_tail_end]);
                max_rows += max_contrib[c];
            }

            col_scratch.sort_unstable();
            col_scratch.dedup();

            let col_ptr = front_cols.len();
            let width = col_scratch.len();
            front_cols.extend_from_slice(&col_scratch);

            let trailing_cols = width - pivot_cols;
            let parent_front = if trailing_cols > 0 {
                let p = owner_front[front_cols[col_ptr + pivot_cols]];
                child_lists[p].push(f);
                p
            } else {
                NONE
            };

            max_contrib[f] = max_rows.min(trailing_cols);

            fronts.push(FrontPlan {
                col_start,
                pivot_cols,
                col_ptr,
                width,
                orig_row_start,
                orig_row_end,
                parent_front,
                parent_col_map_ptr: 0,
                child_ptr: 0,
                child_end: 0,
                max_rows,
            });
        }

        // Flatten child lists and precompute exact child-to-parent local column mappings.
        let mut front_children = Vec::with_capacity(num_fronts);

        for (f, children) in child_lists.iter().enumerate() {
            fronts[f].child_ptr = front_children.len();
            front_children.extend_from_slice(children);
            fronts[f].child_end = front_children.len();
        }

        let mut child_to_parent_col = Vec::new();
        let mut col_to_local = vec![NONE; n];

        for f in 0..num_fronts {
            let p = fronts[f].parent_front;

            if p == NONE {
                continue;
            }

            let p_plan = &fronts[p];
            let p_cols = &front_cols[p_plan.col_ptr..p_plan.col_ptr + p_plan.width];

            for (local_idx, &ord_c) in p_cols.iter().enumerate() {
                col_to_local[ord_c] = local_idx;
            }

            let map_ptr = child_to_parent_col.len();
            let c_tail_start = fronts[f].col_ptr + fronts[f].pivot_cols;
            let c_tail_end = fronts[f].col_ptr + fronts[f].width;

            for &ord_c in &front_cols[c_tail_start..c_tail_end] {
                child_to_parent_col.push(col_to_local[ord_c]);
            }

            for &ord_c in p_cols {
                col_to_local[ord_c] = NONE;
            }

            fronts[f].parent_col_map_ptr = map_ptr;
        }

        // Build front-ordered original row gather tables with pre-mapped local column indices.
        let mut front_orig_rows = Vec::with_capacity(active_rows);
        let mut in_ptrs = Vec::with_capacity(active_rows + 1);
        let mut in_cols = Vec::with_capacity(entries.len());
        let mut in_local_cols = Vec::with_capacity(entries.len());
        let mut in_src_offsets = Vec::with_capacity(entries.len());
        in_ptrs.push(0usize);

        for plan in &fronts {
            let f_cols = &front_cols[plan.col_ptr..plan.col_ptr + plan.width];

            for (local_idx, &ord_c) in f_cols.iter().enumerate() {
                col_to_local[ord_c] = local_idx;
            }

            for &cr in &front_compact_rows[plan.orig_row_start..plan.orig_row_end] {
                front_orig_rows.push(sorted_active_rows[cr]);

                for &(ord_c, src_off) in &raw_entries[raw_ptrs[cr]..raw_ptrs[cr + 1]] {
                    in_cols.push(ord_c);
                    in_local_cols.push(col_to_local[ord_c]);
                    in_src_offsets.push(src_off);
                }

                in_ptrs.push(in_cols.len());
            }

            for &ord_c in f_cols {
                col_to_local[ord_c] = NONE;
            }
        }

        let front_plan = build_qr_front_parallel_plan(n, &fronts, &front_children);

        Ok(Self {
            rows: m,
            cols: n,
            major,
            nnz,
            pattern_hash,
            col_perm,
            unperm_swaps,
            etree,
            sorted_active_rows,
            fronts,
            front_cols,
            front_orig_rows,
            front_children,
            child_to_parent_col,
            in_ptrs,
            in_cols,
            in_local_cols,
            in_src_offsets,
            front_plan,
        })
    }

    /// Convenience wrapper analyzing the structural pattern of `mat`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `mat.nrows() < mat.ncols()`.
    pub fn from_matrix<T: KernelScalar, I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        Self::analyze(&mat.to_pattern())
    }

    /// Number of rows `m` of the analyzed matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns `n` of the analyzed matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// COLAMD + etree-postorder column permutation (`col_perm[k]` is the original column at
    /// ordered index `k`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Structural fingerprint of the analyzed sparsity pattern.
    #[inline]
    pub fn pattern_hash(&self) -> u128 {
        self.pattern_hash
    }

    /// Number of supernodal column fronts in the elimination-tree decomposition.
    #[inline]
    pub fn num_fronts(&self) -> usize {
        self.fronts.len()
    }

    /// Column elimination tree parent array in ordered coordinates (`usize::MAX` for roots).
    #[inline]
    pub fn etree(&self) -> &[usize] {
        &self.etree
    }

    /// Whether the column elimination tree exposes independent front subtrees for multi-core
    /// factorization via [`SparseQr::factor_with_executor`].
    #[inline]
    pub fn has_parallel_fronts(&self) -> bool {
        self.front_plan.has_parallelism()
    }

    /// Estimate persistent factor storage (`R` + frontal Householder reflectors), peak dense
    /// frontal matrix size, and single-lane transient scratch memory in bytes for scalar type `T`.
    pub fn memory_telemetry<T: KernelScalar>(&self) -> FrontMemoryTelemetry {
        if self.cols == 0 || self.fronts.is_empty() {
            return FrontMemoryTelemetry::default();
        }

        let t_size = size_of::<T>();
        let r_size = size_of::<T::Real>();
        let u_size = size_of::<usize>();

        let mut total_r_nnz = 0usize;
        let mut total_v_elems = 0usize;
        let mut total_tau = 0usize;
        let mut total_contrib_elems = 0usize;
        let mut max_front_elems = 0usize;
        let mut max_front_dim = 0usize;
        let mut max_front_rows = 0usize;
        let mut max_front_width = 0usize;

        for plan in &self.fronts {
            let m_c = plan.max_rows;
            let width_c = plan.width;
            let w_c = plan.pivot_cols;
            let t_c = width_c.saturating_sub(w_c);

            let front_elems = m_c.saturating_mul(width_c);

            if front_elems > max_front_elems {
                max_front_elems = front_elems;
            }

            let fdim = m_c.max(width_c);

            if fdim > max_front_dim {
                max_front_dim = fdim;
            }

            if m_c > max_front_rows {
                max_front_rows = m_c;
            }

            if width_c > max_front_width {
                max_front_width = width_c;
            }

            let piv_rows = w_c.min(m_c);
            let r_front = piv_rows
                .saturating_mul(t_c)
                .saturating_add(piv_rows.saturating_mul(piv_rows.saturating_add(1)) / 2);
            total_r_nnz = total_r_nnz.saturating_add(r_front);

            let k_max = m_c.min(width_c);
            let v_front = k_max.saturating_mul(
                m_c.saturating_mul(2)
                    .saturating_sub(k_max)
                    .saturating_sub(1),
            ) / 2;
            total_v_elems = total_v_elems.saturating_add(v_front);
            total_tau = total_tau.saturating_add(k_max);

            if plan.parent_front != NONE && t_c > 0 {
                let c_rows = m_c.saturating_sub(piv_rows).min(t_c);
                total_contrib_elems =
                    total_contrib_elems.saturating_add(c_rows.saturating_mul(t_c));
            }
        }

        let estimated_factor_bytes = total_r_nnz
            .saturating_add(total_v_elems)
            .saturating_add(total_tau)
            .saturating_mul(t_size)
            .saturating_add(
                total_r_nnz
                    .saturating_add(self.cols)
                    .saturating_add(1)
                    .saturating_mul(u_size),
            );

        let peak_front_bytes = max_front_elems.saturating_mul(t_size);

        let kb = QR_FRONT_BLOCK.min(max_front_width);
        let wy_elems = max_front_rows
            .saturating_mul(kb)
            .saturating_add(kb.saturating_mul(kb))
            .saturating_add(kb.saturating_mul(max_front_width).saturating_mul(2));
        let peak_scratch_bytes = peak_front_bytes
            .saturating_add(total_contrib_elems.saturating_mul(t_size))
            .saturating_add(wy_elems.saturating_mul(t_size))
            .saturating_add(self.cols.saturating_mul(2).saturating_mul(r_size));

        let estimated_total_bytes = estimated_factor_bytes.saturating_add(peak_scratch_bytes);

        FrontMemoryTelemetry {
            estimated_factor_bytes,
            peak_front_bytes,
            peak_scratch_bytes,
            estimated_total_bytes,
            num_supernodes: self.fronts.len(),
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

/// Overflow- and underflow-safe Euclidean 2-norm of a contiguous slice `x`.
fn col_norm_scaled<T: KernelScalar>(x: &[T]) -> Result<T::Real, SolveError> {
    let mut scale = T::Real::ZERO;

    for &v in x {
        let a = v.abs();

        if !a.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if a > scale {
            scale = a;
        }
    }

    if scale == T::Real::ZERO {
        return Ok(T::Real::ZERO);
    }

    let scale_t = T::from_real(scale);
    let mut sum_sq = T::Real::ZERO;

    for &v in x {
        let s = KernelScalar::div_fast(v, scale_t);
        sum_sq = Arithmetic::mul_add(s.real(), s.real(), sum_sq);

        if !T::IS_REAL {
            sum_sq = Arithmetic::mul_add(s.imag(), s.imag(), sum_sq);
        }
    }

    let norm = scale * sum_sq.sqrt();

    if !norm.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok(norm)
}

/// Generate a Householder reflector `H = I - tau * v * v^H` in place on `x` (`H x = beta * e_0`),
/// writing real `beta` into `x[0]` and normalized tail `v[1..]` into `x[1..]` (implicit `v[0] = 1`).
fn householder_vec_in_place<T: KernelScalar>(x: &mut [T]) -> Result<(T::Real, T), SolveError> {
    if x.is_empty() {
        return Ok((T::Real::ZERO, T::ZERO));
    }

    let x0 = x[0];

    if !x0.is_finite() {
        return Err(SolveError::NonFinite);
    }

    let mut tail_scale = T::Real::ZERO;

    for &xr in &x[1..] {
        let a = xr.abs();

        if !a.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if a > tail_scale {
            tail_scale = a;
        }
    }

    if tail_scale == T::Real::ZERO && x0.imag() == T::Real::ZERO {
        return Ok((x0.real(), T::ZERO));
    }

    let full_scale = tail_scale.max(x0.abs());

    if full_scale == T::Real::ZERO {
        return Ok((T::Real::ZERO, T::ZERO));
    }

    let fs_t = T::from_real(full_scale);
    let mut sum_sq = T::Real::ZERO;

    for &xr in x.iter() {
        let s = KernelScalar::div_fast(xr, fs_t);
        sum_sq = Arithmetic::mul_add(s.real(), s.real(), sum_sq);

        if !T::IS_REAL {
            sum_sq = Arithmetic::mul_add(s.imag(), s.imag(), sum_sq);
        }
    }

    let norm_s = sum_sq.sqrt();
    let norm = full_scale * norm_s;

    if !norm.is_finite() || norm == T::Real::ZERO {
        return Err(SolveError::OutOfRange);
    }

    let beta_s = if x0.real() >= T::Real::ZERO {
        -norm_s
    } else {
        norm_s
    };
    let beta = full_scale * beta_s;

    if !beta.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let x0_s = KernelScalar::div_fast(x0, fs_t);
    let beta_s_t = T::from_real(beta_s);
    let v0_s = x0_s - beta_s_t;
    let tau = KernelScalar::div_fast(beta_s_t - x0_s.conj(), beta_s_t);

    if !tau.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    x[0] = T::from_real(beta);

    for xr in &mut x[1..] {
        let xr_s = KernelScalar::div_fast(*xr, fs_t);
        let scaled = KernelScalar::div_fast(xr_s, v0_s);

        if !scaled.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        *xr = scaled;
    }

    Ok((beta, tau))
}

/// Apply a contiguous packed sequence of `taus.len()` Householder reflectors
/// `H_{k-1} ... H_0` (where reflector `p` acts on `col_slice[p..rem_m]`) to a single column.
fn apply_packed_reflectors_to_col<T: KernelScalar>(
    packed_v: &[T],
    taus: &[T],
    rem_m: usize,
    col_slice: &mut [T],
) -> Result<(), SolveError> {
    let mut v_off = 0usize;

    for (p, &tp) in taus.iter().enumerate() {
        let tail_len = rem_m - 1 - p;
        let v_tail = &packed_v[v_off..v_off + tail_len];
        v_off += tail_len;

        if tp == T::ZERO {
            continue;
        }

        let (top, tail) = col_slice[p..rem_m]
            .split_first_mut()
            .expect("nonempty reflector subcolumn");
        let mut dot = *top;

        for (&vr, &entry) in v_tail.iter().zip(tail.iter()) {
            dot = Arithmetic::mul_add(vr.conj(), entry, dot);
        }

        let w = KernelScalar::mul_fast(tp, dot);
        let updated_top = *top - w;

        if !w.is_finite() || !updated_top.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        *top = updated_top;

        if !tail.is_empty() {
            axpy_contiguous(-w, v_tail, tail)?;

            if tail.iter().any(|entry| !entry.is_finite()) {
                return Err(SolveError::OutOfRange);
            }
        }
    }

    Ok(())
}

/// Apply a packed panel of `taus.len()` Householder reflectors `Q_b^H = I - Y T^H Y^H` to the
/// column-major slice `mat[r0..r0 + rem_m, col_start..col_start + nc]` via Compact-WY `gemm_conj`.
#[allow(clippy::too_many_arguments)]
fn apply_packed_wy_left_col_major<T: KernelScalar>(
    packed_v: &[T],
    taus: &[T],
    rem_m: usize,
    mat_buf: &mut [T],
    mat_rows: usize,
    mat_cols: usize,
    r0: usize,
    col_start: usize,
    nc: usize,
    wy_t: &mut Vec<T>,
    wy_y: &mut Vec<T>,
    wy_w: &mut Vec<T>,
    wy_w2: &mut Vec<T>,
    gemm_scratch: &mut MemBuffer,
) -> Result<(), SolveError> {
    let kb = taus.len();

    if kb == 0 || rem_m == 0 || nc == 0 {
        return Ok(());
    }

    // Materialize unit-lower-trapezoidal `Y` (`rem_m × kb`) in column-major layout.
    wy_y.clear();
    wy_y.resize(rem_m * kb, T::ZERO);
    let mut v_off = 0usize;

    for p in 0..kb {
        let tail_len = rem_m - 1 - p;
        let col_base = p * rem_m;
        wy_y[col_base + p] = T::ONE;

        if tail_len > 0 {
            wy_y[col_base + p + 1..col_base + rem_m]
                .copy_from_slice(&packed_v[v_off..v_off + tail_len]);
        }

        v_off += tail_len;
    }

    // Build upper-triangular Compact-WY factor `T` (`kb × kb`, row-major) such that
    // `Q_b = H_0^H ... H_{kb-1}^H = I - Y T Y^H` and `Q_b^H = I - Y T^H Y^H`.
    wy_t.clear();
    wy_t.resize(kb * kb, T::ZERO);

    for j in 0..kb {
        let t_jj = taus[j].conj();

        if t_jj == T::ZERO {
            continue;
        }

        let col_j = &wy_y[j * rem_m..(j + 1) * rem_m];

        for i in 0..j {
            let col_i = &wy_y[i * rem_m..(i + 1) * rem_m];
            let mut dot = col_i[j].conj();

            for r in (j + 1)..rem_m {
                dot = Arithmetic::mul_add(col_i[r].conj(), col_j[r], dot);
            }

            wy_t[i * kb + j] = dot;
        }

        let neg_tjj = -t_jj;

        for i in 0..j {
            let mut sum = T::ZERO;

            for l in i..j {
                sum = Arithmetic::mul_add(wy_t[i * kb + l], wy_t[l * kb + j], sum);
            }

            wy_t[i * kb + j] = KernelScalar::mul_fast(neg_tjj, sum);
        }

        wy_t[j * kb + j] = t_jj;
    }

    wy_w.clear();
    wy_w.resize(kb * nc, T::ZERO);
    wy_w2.clear();
    wy_w2.resize(kb * nc, T::ZERO);

    let g1 = gemm_scratch_req::<T>(kb, rem_m, nc, Executor::Seq);
    let g2 = gemm_scratch_req::<T>(kb, kb, nc, Executor::Seq);
    let g3 = gemm_scratch_req::<T>(rem_m, kb, nc, Executor::Seq);
    let need = g1.or(g2).or(g3);

    if !MemStack::new(gemm_scratch).can_hold(need) {
        *gemm_scratch = MemBuffer::new(need);
    }

    let stack = MemStack::new(gemm_scratch);
    let y_view = MatrixView::from_col_major(wy_y.as_slice(), rem_m, kb)?;
    let t_view = MatrixView::from_row_major(wy_t.as_slice(), kb, kb)?;

    let mat_view = MatrixViewMut::from_col_major(mat_buf, mat_rows, mat_cols)?;
    let c_mut = mat_view.into_slice(r0..(r0 + rem_m), col_start..(col_start + nc))?;

    // 1. W = Y^H * C (`kb × nc`)
    {
        let w_mut = MatrixViewMut::from_row_major(wy_w.as_mut_slice(), kb, nc)?;
        gemm_conj(
            y_view.transpose(),
            Conj::Yes,
            c_mut.as_view(),
            Conj::No,
            w_mut,
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;
    }

    // 2. W2 = T^H * W (`kb × nc`)
    {
        let w_view = MatrixView::from_row_major(wy_w.as_slice(), kb, nc)?;
        let w2_mut = MatrixViewMut::from_row_major(wy_w2.as_mut_slice(), kb, nc)?;
        gemm_conj(
            t_view.transpose(),
            Conj::Yes,
            w_view,
            Conj::No,
            w2_mut,
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;
    }

    // 3. C -= Y * W2 (`rem_m × nc`)
    {
        let w2_view = MatrixView::from_row_major(wy_w2.as_slice(), kb, nc)?;
        gemm_conj(
            y_view,
            Conj::No,
            w2_view,
            Conj::No,
            c_mut,
            Accum::Add,
            -T::ONE,
            Executor::Seq,
            stack,
        )?;
    }

    for c in col_start..(col_start + nc) {
        let col_slice = &mat_buf[c * mat_rows + r0..c * mat_rows + r0 + rem_m];

        if col_slice.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok(())
}

/// Factor columns `col_begin..col_end` of a column-major dense front (`m_c × width_c`) using
/// blocked Compact-WY Householder reflections, updating trailing columns through `width_c`.
#[allow(clippy::too_many_arguments)]
fn factor_front_columns<T: KernelScalar>(
    front_buf: &mut [T],
    m_c: usize,
    width_c: usize,
    col_begin: usize,
    col_end: usize,
    r_cur: &mut usize,
    col_tols: Option<&[T::Real]>,
    mut pivot_rows_out: Option<&mut [usize]>,
    v_data: &mut Vec<T>,
    tau: &mut Vec<T>,
    wy_t: &mut Vec<T>,
    wy_y: &mut Vec<T>,
    wy_w: &mut Vec<T>,
    wy_w2: &mut Vec<T>,
    gemm_scratch: &mut MemBuffer,
) -> Result<(), SolveError> {
    let mut col = col_begin;

    while col < col_end && *r_cur < m_c {
        let r0 = *r_cur;
        let rem_m = m_c - r0;
        let max_panel = QR_FRONT_BLOCK.min(col_end - col).min(rem_m);

        let panel_v_start = v_data.len();
        let panel_tau_start = tau.len();
        let mut panel_live = 0usize;
        let mut panel_end_col = col;

        for offset in 0..max_panel {
            let c = col + offset;
            panel_end_col = c + 1;

            if panel_live > 0 {
                let col_slice = &mut front_buf[c * m_c + r0..(c + 1) * m_c];
                apply_packed_reflectors_to_col(
                    &v_data[panel_v_start..],
                    &tau[panel_tau_start..panel_tau_start + panel_live],
                    rem_m,
                    col_slice,
                )?;
            }

            let row = r0 + panel_live;
            let subcol = &mut front_buf[c * m_c + row..(c + 1) * m_c];
            let norm = col_norm_scaled(subcol)?;

            let is_dead = match col_tols {
                Some(tols) => norm <= tols[c - col_begin],
                None => norm == T::Real::ZERO,
            };

            if is_dead {
                if let Some(ref mut pivs) = pivot_rows_out {
                    pivs[c - col_begin] = NONE;
                }

                break;
            }

            let (_, t_val) = householder_vec_in_place(subcol)?;
            tau.push(t_val);
            v_data.extend_from_slice(&subcol[1..]);
            // Clear the Householder reflector tail from `front_buf` (which stores the
            // reduced matrix `Q_f^H F`) so subsequent contribution-block extraction copies
            // exact zeros below the diagonal rather than reflector entries.
            subcol[1..].fill(T::ZERO);

            if let Some(ref mut pivs) = pivot_rows_out {
                pivs[c - col_begin] = row;
            }

            panel_live += 1;
        }

        if panel_live > 0 && panel_end_col < width_c {
            let trailing_cols = width_c - panel_end_col;

            if panel_live >= QR_WY_MIN_PANEL
                && trailing_cols >= QR_WY_MIN_TRAILING
                && rem_m >= QR_WY_MIN_ROWS
            {
                apply_packed_wy_left_col_major(
                    &v_data[panel_v_start..],
                    &tau[panel_tau_start..panel_tau_start + panel_live],
                    rem_m,
                    front_buf,
                    m_c,
                    width_c,
                    r0,
                    panel_end_col,
                    trailing_cols,
                    wy_t,
                    wy_y,
                    wy_w,
                    wy_w2,
                    gemm_scratch,
                )?;
            } else {
                for tc in panel_end_col..width_c {
                    let col_slice = &mut front_buf[tc * m_c + r0..(tc + 1) * m_c];
                    apply_packed_reflectors_to_col(
                        &v_data[panel_v_start..],
                        &tau[panel_tau_start..panel_tau_start + panel_live],
                        rem_m,
                        col_slice,
                    )?;
                }
            }
        }

        *r_cur += panel_live;
        col = panel_end_col;
    }

    if let Some(pivs) = pivot_rows_out {
        pivs[col - col_begin..col_end - col_begin].fill(NONE);
    }

    Ok(())
}

/// COLAMD-ordered elimination-tree supernodal / blocked Householder sparse QR of a tall
/// (`nrows >= ncols`) real or complex matrix (`T: KernelScalar`).
///
/// The factor stores the upper-triangular `R` factor in flat CSR arrays (`r_ptrs`, `r_cols`,
/// `r_vals`) in COLAMD-ordered column coordinates (`A P = Q R`) alongside packed frontal
/// Householder reflectors, without forming normal equations or the dense `m × m` matrix `Q`.
/// Supports single-RHS solves ([`Self::solve`], [`Self::solve_into`]), multi-RHS solves
/// ([`Self::solve_multi_rhs`], [`Self::solve_multi_rhs_into`]), `R`-factor extraction
/// ([`Self::r_factor`]), and rank-deficiency detection ([`Self::rank`], [`Self::is_full_rank`]).
#[derive(Debug, Clone)]
pub struct SparseQr<T: KernelScalar = f64> {
    rows: usize,
    cols: usize,
    rank: usize,
    rank_tolerance: T::Real,
    /// `col_perm[k]` is the original column index placed at ordered column `k`.
    col_perm: Vec<usize>,
    /// Elementary transpositions that map a permuted solution `y` back into original column order.
    unperm_swaps: Vec<(usize, usize)>,
    /// Flat CSR row pointers for upper-triangular `R` (`len == cols + 1`).
    r_ptrs: Vec<usize>,
    /// Flat CSR column indices for `R` (`r_cols[r_ptrs[i]] == i` when row `i` is live).
    r_cols: Vec<usize>,
    /// Flat CSR numerical values for `R`.
    r_vals: Vec<T>,
    /// Sorted unique original indices of active rows (for untouched-row residual norm scanning).
    sorted_active_rows: Vec<usize>,
    /// Numeric metadata for each supernodal front.
    front_metas: Vec<FrontFactorMeta>,
    /// Original row indices grouped contiguously by owning front.
    front_orig_rows: Vec<usize>,
    /// Child front indices grouped contiguously by parent front.
    front_children: Vec<usize>,
    /// For each ordered column `0..cols`, its local pivot row within its front (`NONE` if dead).
    pivot_rows: Vec<usize>,
    /// Flat packed Householder reflector tails `v_k[1..]` across all fronts.
    v_data: Vec<T>,
    /// Flat Householder reflector scalars `tau` across all fronts.
    tau: Vec<T>,
}

/// Reusable numeric factorization workspace for [`SparseQr<T>`] avoiding repeated COLAMD
/// analysis and scratch reallocations across numeric updates sharing the same sparsity pattern.
pub struct SparseQrWorkspace<T: KernelScalar = f64> {
    factor: SparseQr<T>,
    valid: bool,
    front_buf: Vec<T>,
    contrib_pool: Vec<T>,
    child_contrib_offset: Vec<usize>,
    child_contrib_rows: Vec<usize>,
    col_scale: Vec<T::Real>,
    col_tols: Vec<T::Real>,
    wy_t: Vec<T>,
    wy_y: Vec<T>,
    wy_w: Vec<T>,
    wy_w2: Vec<T>,
    gemm_scratch: MemBuffer,
}

impl<T: KernelScalar> std::fmt::Debug for SparseQrWorkspace<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseQrWorkspace")
            .field("valid", &self.valid)
            .field("rows", &self.factor.nrows())
            .field("cols", &self.factor.ncols())
            .field("rank", &self.factor.rank())
            .field("gemm_scratch_bytes", &self.gemm_scratch.len())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar> Clone for SparseQrWorkspace<T> {
    fn clone(&self) -> Self {
        Self {
            factor: self.factor.clone(),
            valid: self.valid,
            front_buf: self.front_buf.clone(),
            contrib_pool: self.contrib_pool.clone(),
            child_contrib_offset: self.child_contrib_offset.clone(),
            child_contrib_rows: self.child_contrib_rows.clone(),
            col_scale: self.col_scale.clone(),
            col_tols: self.col_tols.clone(),
            wy_t: self.wy_t.clone(),
            wy_y: self.wy_y.clone(),
            wy_w: self.wy_w.clone(),
            wy_w2: self.wy_w2.clone(),
            gemm_scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }
}

impl<T: KernelScalar> Default for SparseQrWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SparseQrWorkspace<T> {
    /// Create an empty reusable workspace without allocating.
    pub fn new() -> Self {
        Self {
            factor: SparseQr::empty(),
            valid: false,
            front_buf: Vec::new(),
            contrib_pool: Vec::new(),
            child_contrib_offset: Vec::new(),
            child_contrib_rows: Vec::new(),
            col_scale: Vec::new(),
            col_tols: Vec::new(),
            wy_t: Vec::new(),
            wy_y: Vec::new(),
            wy_w: Vec::new(),
            wy_w2: Vec::new(),
            gemm_scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }

    /// Borrow the most recent valid [`SparseQr<T>`] factor, if any.
    #[inline]
    pub fn current(&self) -> Option<&SparseQr<T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `a` against a precomputed [`SymbolicSparseQr`], reusing internal frontal,
    /// reflector, `R`, and Compact-WY scratch buffers with zero heap allocations once warm.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a`'s shape differs from `symbolic`,
    /// [`SolveError::SymbolicMismatch`] if `a`'s orientation, nonzero count, or pattern hash
    /// differs from `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_symbolic<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.factor_with_symbolic_options(a, symbolic, SparseQrOptions::default())
    }

    /// Factor `a` against a precomputed [`SymbolicSparseQr`] using explicit [`SparseQrOptions`],
    /// reusing internal scratch buffers with zero heap allocations once warm.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does not match
    /// `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank and
    /// `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_options<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.factor_with_symbolic_executor(a, symbolic, options, Executor::Seq)
    }

    /// Factor `a` against a precomputed [`SymbolicSparseQr`] using explicit [`SparseQrOptions`]
    /// and a parallel [`Executor`], executing disjoint column-elimination-tree front subtrees
    /// concurrently via `Executor::join` when `exec.lanes() > 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `options.rank_tolerance` is negative or non-finite, [`SolveError::DimensionMismatch`] or
    /// [`SolveError::SymbolicMismatch`] if `a` does not match `symbolic`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow, or [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`]
    /// if `a` lacks full column rank and `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_executor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
        exec: Executor<'_>,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.valid = false;
        factor_qr_into(
            a,
            symbolic,
            options,
            exec,
            &mut self.factor,
            &mut self.front_buf,
            &mut self.contrib_pool,
            &mut self.child_contrib_offset,
            &mut self.child_contrib_rows,
            &mut self.col_scale,
            &mut self.col_tols,
            &mut self.wy_t,
            &mut self.wy_y,
            &mut self.wy_w,
            &mut self.wy_w2,
            &mut self.gemm_scratch,
        )?;
        self.valid = true;
        Ok(&self.factor)
    }

    /// Analyze and factor `a` into this workspace in one call using `exec` for parallel
    /// elimination-tree front execution.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::factor_with_symbolic_executor`].
    pub fn factor_with_executor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        exec: Executor<'_>,
    ) -> Result<&SparseQr<T>, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        self.factor_with_symbolic_executor(a, &sym, SparseQrOptions::default(), exec)
    }

    /// Analyze and factor `a` into this workspace in one call.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`] if
    /// a Householder reflection overflows, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
    ) -> Result<&SparseQr<T>, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        self.factor_with_symbolic(a, &sym)
    }

    /// Analyze and factor `a` into this workspace using explicit [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`, [`SolveError::NonFinite`] if
    /// `a` contains a non-finite entry, [`SolveError::OutOfRange`] on numerical overflow, or
    /// [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] when rank-deficient and
    /// `!options.allow_rank_deficient`.
    pub fn factor_with_options<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        options: SparseQrOptions,
    ) -> Result<&SparseQr<T>, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        self.factor_with_symbolic_options(a, &sym, options)
    }

    /// Analyze and factor `a` into this workspace allowing rank-deficient matrices so
    /// [`SparseQr::rank`] and [`SparseQr::r_factor`] can be inspected.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, or [`SolveError::OutOfRange`]
    /// on numerical overflow.
    pub fn factor_rank_revealing<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.factor_with_options(a, SparseQrOptions::rank_revealing())
    }
}

/// Local outputs produced by a closed front subtree `[f_start..f_end)` during parallel QR.
struct QrSubtreeOut<T: KernelScalar> {
    r_row_lens: Vec<usize>,
    r_cols: Vec<usize>,
    r_vals: Vec<T>,
    v_data: Vec<T>,
    tau: Vec<T>,
    front_metas: Vec<FrontFactorMeta>,
    contrib_pool: Vec<T>,
    child_contrib_offset: Vec<usize>,
    child_contrib_rows: Vec<usize>,
    rank: usize,
}

impl<T: KernelScalar> QrSubtreeOut<T> {
    fn new(num_fronts: usize, num_cols: usize) -> Self {
        Self {
            r_row_lens: Vec::with_capacity(num_cols),
            r_cols: Vec::new(),
            r_vals: Vec::new(),
            v_data: Vec::new(),
            tau: Vec::new(),
            front_metas: Vec::with_capacity(num_fronts),
            contrib_pool: Vec::new(),
            child_contrib_offset: Vec::with_capacity(num_fronts),
            child_contrib_rows: Vec::with_capacity(num_fronts),
            rank: 0,
        }
    }

    fn merge(&mut self, right: Self) {
        let v_shift = self.v_data.len();
        let tau_shift = self.tau.len();
        let c_shift = self.contrib_pool.len();

        self.r_row_lens.extend_from_slice(&right.r_row_lens);
        self.r_cols.extend_from_slice(&right.r_cols);
        self.r_vals.extend_from_slice(&right.r_vals);
        self.v_data.extend_from_slice(&right.v_data);
        self.tau.extend_from_slice(&right.tau);
        self.contrib_pool.extend_from_slice(&right.contrib_pool);
        self.child_contrib_rows
            .extend_from_slice(&right.child_contrib_rows);

        for off in right.child_contrib_offset {
            self.child_contrib_offset.push(off + c_shift);
        }

        for mut meta in right.front_metas {
            meta.v_start += v_shift;
            meta.tau_start += tau_shift;
            self.front_metas.push(meta);
        }

        self.rank += right.rank;
    }
}

/// Factor fronts `f_begin..f_end` sequentially into `sub` (whose base front is `base_front` and
/// whose base ordered column is `base_col`).
#[allow(clippy::too_many_arguments)]
fn factor_qr_fronts_into<T: KernelScalar>(
    vals: &[T],
    symbolic: &SymbolicSparseQr,
    col_tols: &[T::Real],
    base_front: usize,
    base_col: usize,
    f_begin: usize,
    f_end: usize,
    pivot_rows: &mut [usize],
    sub: &mut QrSubtreeOut<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let mut front_buf: Vec<T> = Vec::new();
    let mut wy_t: Vec<T> = Vec::new();
    let mut wy_y: Vec<T> = Vec::new();
    let mut wy_w: Vec<T> = Vec::new();
    let mut wy_w2: Vec<T> = Vec::new();
    let mut gemm_scratch = MemBuffer::new(StackReq::EMPTY);

    for f in f_begin..f_end {
        exec.check_cancelled()?;
        let plan = &symbolic.fronts[f];
        let w_c = plan.pivot_cols;
        let width_c = plan.width;
        let t_c = width_c - w_c;
        let n_orig = plan.orig_row_end - plan.orig_row_start;

        let mut m_c = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            m_c += sub.child_contrib_rows[child - base_front];
        }

        let v_start = sub.v_data.len();
        let tau_start = sub.tau.len();
        let local_col_start = plan.col_start - base_col;

        if m_c == 0 {
            pivot_rows[local_col_start..local_col_start + w_c].fill(NONE);
            sub.r_row_lens.resize(sub.r_row_lens.len() + w_c, 0);
            sub.child_contrib_offset.push(0);
            sub.child_contrib_rows.push(0);
            sub.front_metas.push(FrontFactorMeta {
                col_start: plan.col_start,
                pivot_cols: w_c,
                m_c: 0,
                r_piv_end: 0,
                num_reflectors: 0,
                contrib_rows: 0,
                orig_row_start: plan.orig_row_start,
                orig_row_end: plan.orig_row_end,
                child_ptr: plan.child_ptr,
                child_end: plan.child_end,
                v_start,
                tau_start,
            });
            continue;
        }

        front_buf.clear();
        front_buf.resize(m_c * width_c, T::ZERO);

        for (local_r, row_idx) in (plan.orig_row_start..plan.orig_row_end).enumerate() {
            let start = symbolic.in_ptrs[row_idx];
            let end = symbolic.in_ptrs[row_idx + 1];

            for p in start..end {
                let v = vals[symbolic.in_src_offsets[p]];

                if v != T::ZERO {
                    let lc = symbolic.in_local_cols[p];
                    front_buf[lc * m_c + local_r] = v;
                }
            }
        }

        let mut row_off = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            let cr = sub.child_contrib_rows[child - base_front];

            if cr == 0 {
                continue;
            }

            let c_plan = &symbolic.fronts[child];
            let c_tc = c_plan.width - c_plan.pivot_cols;
            let c_off = sub.child_contrib_offset[child - base_front];
            let map_ptr = c_plan.parent_col_map_ptr;

            for k in 0..c_tc {
                let dst_col = symbolic.child_to_parent_col[map_ptr + k];
                let src = &sub.contrib_pool[c_off + k * cr..c_off + (k + 1) * cr];
                front_buf[dst_col * m_c + row_off..dst_col * m_c + row_off + cr]
                    .copy_from_slice(src);
            }

            row_off += cr;
        }

        let mut r_cur = 0usize;
        factor_front_columns(
            &mut front_buf,
            m_c,
            width_c,
            0,
            w_c,
            &mut r_cur,
            Some(&col_tols[plan.col_start..plan.col_start + w_c]),
            Some(&mut pivot_rows[local_col_start..local_col_start + w_c]),
            &mut sub.v_data,
            &mut sub.tau,
            &mut wy_t,
            &mut wy_y,
            &mut wy_w,
            &mut wy_w2,
            &mut gemm_scratch,
        )?;

        let r_piv_end = r_cur;
        let f_cols = &symbolic.front_cols[plan.col_ptr..plan.col_ptr + width_c];

        for k in 0..w_c {
            let pr = pivot_rows[local_col_start + k];
            let before = sub.r_vals.len();

            if pr != NONE {
                sub.rank += 1;
                let diag_val = front_buf[k * m_c + pr];
                sub.r_cols.push(f_cols[k]);
                sub.r_vals.push(diag_val);

                for c in (k + 1)..width_c {
                    let v = front_buf[c * m_c + pr];

                    if v != T::ZERO {
                        sub.r_cols.push(f_cols[c]);
                        sub.r_vals.push(v);
                    }
                }
            }

            sub.r_row_lens.push(sub.r_vals.len() - before);
        }

        let rem = m_c - r_piv_end;
        let contrib_rows = if plan.parent_front != NONE && t_c > 0 && rem > 0 {
            if rem > t_c {
                factor_front_columns(
                    &mut front_buf,
                    m_c,
                    width_c,
                    w_c,
                    width_c,
                    &mut r_cur,
                    None,
                    None,
                    &mut sub.v_data,
                    &mut sub.tau,
                    &mut wy_t,
                    &mut wy_y,
                    &mut wy_w,
                    &mut wy_w2,
                    &mut gemm_scratch,
                )?;
                r_cur - r_piv_end
            } else {
                rem
            }
        } else {
            0
        };

        let num_reflectors = r_cur;

        if contrib_rows > 0 {
            let off = sub.contrib_pool.len();

            for k in 0..t_c {
                let col_idx = w_c + k;
                let slice =
                    &front_buf[col_idx * m_c + r_piv_end..col_idx * m_c + r_piv_end + contrib_rows];
                sub.contrib_pool.extend_from_slice(slice);
            }

            sub.child_contrib_offset.push(off);
            sub.child_contrib_rows.push(contrib_rows);
        } else {
            sub.child_contrib_offset.push(0);
            sub.child_contrib_rows.push(0);
        }

        sub.front_metas.push(FrontFactorMeta {
            col_start: plan.col_start,
            pivot_cols: w_c,
            m_c,
            r_piv_end,
            num_reflectors,
            contrib_rows,
            orig_row_start: plan.orig_row_start,
            orig_row_end: plan.orig_row_end,
            child_ptr: plan.child_ptr,
            child_end: plan.child_end,
            v_start,
            tau_start,
        });
    }

    Ok(())
}

fn factor_qr_parallel_node<T: KernelScalar>(
    node_idx: usize,
    vals: &[T],
    symbolic: &SymbolicSparseQr,
    col_tols: &[T::Real],
    pivot_rows: &mut [usize],
    exec: Executor<'_>,
) -> Result<QrSubtreeOut<T>, SolveError> {
    let front_col_start = |f: usize| {
        if f < symbolic.fronts.len() {
            symbolic.fronts[f].col_start
        } else {
            symbolic.cols
        }
    };

    match symbolic.front_plan.nodes[node_idx] {
        QrFrontTask::Seq { f_start, f_end } => {
            let base_col = front_col_start(f_start);
            let end_col = front_col_start(f_end);
            let mut sub = QrSubtreeOut::new(f_end - f_start, end_col - base_col);
            factor_qr_fronts_into(
                vals, symbolic, col_tols, f_start, base_col, f_start, f_end, pivot_rows, &mut sub,
                exec,
            )?;
            Ok(sub)
        }
        QrFrontTask::Fork {
            left,
            right,
            f_start,
            f_mid,
            f_sep,
            f_end,
        } => {
            let base_col = front_col_start(f_start);
            let end_col = front_col_start(f_end);

            if exec.lanes() <= 1 {
                let mut sub = QrSubtreeOut::new(f_end - f_start, end_col - base_col);
                factor_qr_fronts_into(
                    vals, symbolic, col_tols, f_start, base_col, f_start, f_end, pivot_rows,
                    &mut sub, exec,
                )?;
                return Ok(sub);
            }

            let mid_col = front_col_start(f_mid);
            let sep_col = front_col_start(f_sep);
            let left_cols = mid_col - base_col;
            let right_cols = sep_col - mid_col;

            let (mut merged, right_sub) = {
                let (piv_l, rem) = pivot_rows.split_at_mut(left_cols);
                let (piv_r, _) = rem.split_at_mut(right_cols);

                let (res_l, res_r) = exec.join(
                    MemStack::new(&mut []),
                    |el, _| factor_qr_parallel_node(left, vals, symbolic, col_tols, piv_l, el),
                    |er, _| factor_qr_parallel_node(right, vals, symbolic, col_tols, piv_r, er),
                );

                (res_l?, res_r?)
            };

            merged.merge(right_sub);

            if f_sep < f_end {
                factor_qr_fronts_into(
                    vals,
                    symbolic,
                    col_tols,
                    f_start,
                    base_col,
                    f_sep,
                    f_end,
                    pivot_rows,
                    &mut merged,
                    exec,
                )?;
            }

            Ok(merged)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_qr_into<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    symbolic: &SymbolicSparseQr,
    options: SparseQrOptions,
    exec: Executor<'_>,
    out: &mut SparseQr<T>,
    front_buf: &mut Vec<T>,
    contrib_pool: &mut Vec<T>,
    child_contrib_offset: &mut Vec<usize>,
    child_contrib_rows: &mut Vec<usize>,
    col_scale: &mut Vec<T::Real>,
    col_tols: &mut Vec<T::Real>,
    wy_t: &mut Vec<T>,
    wy_y: &mut Vec<T>,
    wy_w: &mut Vec<T>,
    wy_w2: &mut Vec<T>,
    gemm_scratch: &mut MemBuffer,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if let Some(tol) = options.rank_tolerance
        && (!tol.is_finite() || tol < 0.0)
    {
        return Err(SolveError::InvalidOption {
            name: "rank_tolerance",
            requirement: "finite and nonnegative",
        });
    }

    let (m, n) = (a.nrows(), a.ncols());

    if m != symbolic.rows || n != symbolic.cols {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.rows, symbolic.cols),
            actual: (m, n),
        });
    }

    if a.major() != symbolic.major
        || a.nnz() != symbolic.nnz
        || a.pattern_hash() != symbolic.pattern_hash
    {
        return Err(SolveError::SymbolicMismatch);
    }

    let vals = a.values();

    for &v in vals {
        if !v.is_finite() {
            return Err(NumericError::NonFinite.into());
        }
    }

    out.rows = m;
    out.cols = n;
    out.rank = 0;
    out.rank_tolerance = T::Real::ZERO;
    out.col_perm.clear();
    out.col_perm.extend_from_slice(&symbolic.col_perm);
    out.unperm_swaps.clear();
    out.unperm_swaps.extend_from_slice(&symbolic.unperm_swaps);
    out.sorted_active_rows.clear();
    out.sorted_active_rows
        .extend_from_slice(&symbolic.sorted_active_rows);
    out.r_ptrs.clear();
    out.r_cols.clear();
    out.r_vals.clear();
    out.front_metas.clear();
    out.front_orig_rows.clear();
    out.front_orig_rows
        .extend_from_slice(&symbolic.front_orig_rows);
    out.front_children.clear();
    out.front_children
        .extend_from_slice(&symbolic.front_children);
    out.pivot_rows.clear();
    out.pivot_rows.resize(n, NONE);
    out.v_data.clear();
    out.tau.clear();

    if n == 0 {
        out.r_ptrs.push(0);
        out.rank_tolerance = options
            .rank_tolerance
            .map_or(T::Real::ZERO, T::Real::from_f64);
        return Ok(());
    }

    let active_rows = symbolic.front_orig_rows.len();

    if active_rows == 0 {
        out.r_ptrs.resize(n + 1, 0);
        out.rank = 0;
        out.rank_tolerance = options
            .rank_tolerance
            .map_or(T::Real::ZERO, T::Real::from_f64);

        if !options.allow_rank_deficient {
            return Err(SolveError::rank_deficient(0, n));
        }

        return Ok(());
    }

    // Compute per-column max magnitude and nonzero row count for rank tolerance scaling.
    col_scale.clear();
    col_scale.resize(n, T::Real::ZERO);
    let mut nonzero_rows = 0usize;

    for row_idx in 0..active_rows {
        let start = symbolic.in_ptrs[row_idx];
        let end = symbolic.in_ptrs[row_idx + 1];
        let mut row_has_nz = false;

        for p in start..end {
            let v = vals[symbolic.in_src_offsets[p]];

            if v != T::ZERO {
                row_has_nz = true;
                let ord_c = symbolic.in_cols[p];
                let mag = v.abs();

                if mag > col_scale[ord_c] {
                    col_scale[ord_c] = mag;
                }
            }
        }

        if row_has_nz {
            nonzero_rows += 1;
        }
    }

    let row_scale = T::Real::from_usize(nonzero_rows.max(1)).unwrap_or(T::Real::ONE);
    let eps_row = T::Real::EPSILON * row_scale;
    let mut max_col_scale = T::Real::ZERO;

    for &s in col_scale.iter() {
        if s > max_col_scale {
            max_col_scale = s;
        }
    }

    col_tols.clear();
    col_tols.resize(n, T::Real::ZERO);

    match options.rank_tolerance {
        Some(user_tol) => {
            let tol = T::Real::from_f64(user_tol);
            col_tols.fill(tol);
            out.rank_tolerance = tol;
        }
        None => {
            for (dst, &s) in col_tols.iter_mut().zip(col_scale.iter()) {
                *dst = eps_row * s;
            }

            out.rank_tolerance = eps_row * max_col_scale;
        }
    }

    let num_fronts = symbolic.fronts.len();

    if exec.lanes() > 1 && symbolic.front_plan.has_parallelism() {
        let root = factor_qr_parallel_node(0, vals, symbolic, col_tols, &mut out.pivot_rows, exec)?;

        out.r_ptrs.reserve(n + 1);
        out.r_ptrs.push(0usize);
        let mut acc = 0usize;

        for &len in &root.r_row_lens {
            acc += len;
            out.r_ptrs.push(acc);
        }

        out.r_cols = root.r_cols;
        out.r_vals = root.r_vals;
        out.v_data = root.v_data;
        out.tau = root.tau;
        out.front_metas = root.front_metas;
        out.rank = root.rank;

        if out.rank < n && !options.allow_rank_deficient {
            return Err(SolveError::rank_deficient(out.rank, n));
        }

        return Ok(());
    }

    contrib_pool.clear();
    child_contrib_offset.clear();
    child_contrib_offset.resize(num_fronts, 0);
    child_contrib_rows.clear();
    child_contrib_rows.resize(num_fronts, 0);

    out.r_ptrs.reserve(n + 1);
    out.r_ptrs.push(0usize);
    out.front_metas.reserve(num_fronts);

    let mut total_rank = 0usize;

    for (f, plan) in symbolic.fronts.iter().enumerate() {
        let w_c = plan.pivot_cols;
        let width_c = plan.width;
        let t_c = width_c - w_c;
        let n_orig = plan.orig_row_end - plan.orig_row_start;

        let mut m_c = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            m_c += child_contrib_rows[child];
        }

        debug_assert!(m_c <= plan.max_rows);

        let v_start = out.v_data.len();
        let tau_start = out.tau.len();

        if m_c == 0 {
            out.pivot_rows[plan.col_start..plan.col_start + w_c].fill(NONE);
            out.r_ptrs.resize(out.r_ptrs.len() + w_c, out.r_vals.len());

            out.front_metas.push(FrontFactorMeta {
                col_start: plan.col_start,
                pivot_cols: w_c,
                m_c: 0,
                r_piv_end: 0,
                num_reflectors: 0,
                contrib_rows: 0,
                orig_row_start: plan.orig_row_start,
                orig_row_end: plan.orig_row_end,
                child_ptr: plan.child_ptr,
                child_end: plan.child_end,
                v_start,
                tau_start,
            });
            continue;
        }

        // Assemble dense column-major frontal matrix `front_buf` (`m_c × width_c`).
        front_buf.clear();
        front_buf.resize(m_c * width_c, T::ZERO);

        for (local_r, row_idx) in (plan.orig_row_start..plan.orig_row_end).enumerate() {
            let start = symbolic.in_ptrs[row_idx];
            let end = symbolic.in_ptrs[row_idx + 1];

            for p in start..end {
                let v = vals[symbolic.in_src_offsets[p]];

                if v != T::ZERO {
                    let lc = symbolic.in_local_cols[p];
                    front_buf[lc * m_c + local_r] = v;
                }
            }
        }

        let mut row_off = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            let cr = child_contrib_rows[child];

            if cr == 0 {
                continue;
            }

            let c_plan = &symbolic.fronts[child];
            let c_tc = c_plan.width - c_plan.pivot_cols;
            let c_off = child_contrib_offset[child];
            let map_ptr = c_plan.parent_col_map_ptr;

            for k in 0..c_tc {
                let dst_col = symbolic.child_to_parent_col[map_ptr + k];
                let src = &contrib_pool[c_off + k * cr..c_off + (k + 1) * cr];
                front_buf[dst_col * m_c + row_off..dst_col * m_c + row_off + cr]
                    .copy_from_slice(src);
            }

            row_off += cr;
        }

        // Eliminate pivot columns `0..w_c` using blocked Compact-WY Householder reflections.
        let mut r_cur = 0usize;
        factor_front_columns(
            front_buf,
            m_c,
            width_c,
            0,
            w_c,
            &mut r_cur,
            Some(&col_tols[plan.col_start..plan.col_start + w_c]),
            Some(&mut out.pivot_rows[plan.col_start..plan.col_start + w_c]),
            &mut out.v_data,
            &mut out.tau,
            wy_t,
            wy_y,
            wy_w,
            wy_w2,
            gemm_scratch,
        )?;

        let r_piv_end = r_cur;

        // Extract sparse upper-triangular `R` rows `plan.col_start..plan.col_start + w_c`.
        let f_cols = &symbolic.front_cols[plan.col_ptr..plan.col_ptr + width_c];

        for k in 0..w_c {
            let pr = out.pivot_rows[plan.col_start + k];

            if pr != NONE {
                total_rank += 1;
                let diag_val = front_buf[k * m_c + pr];
                out.r_cols.push(f_cols[k]);
                out.r_vals.push(diag_val);

                for c in (k + 1)..width_c {
                    let v = front_buf[c * m_c + pr];

                    if v != T::ZERO {
                        out.r_cols.push(f_cols[c]);
                        out.r_vals.push(v);
                    }
                }
            }

            out.r_ptrs.push(out.r_vals.len());
        }

        // Compress (if tall) and emit the contribution block for `plan.parent_front`.
        let rem = m_c - r_piv_end;
        let contrib_rows = if plan.parent_front != NONE && t_c > 0 && rem > 0 {
            if rem > t_c {
                factor_front_columns(
                    front_buf,
                    m_c,
                    width_c,
                    w_c,
                    width_c,
                    &mut r_cur,
                    None,
                    None,
                    &mut out.v_data,
                    &mut out.tau,
                    wy_t,
                    wy_y,
                    wy_w,
                    wy_w2,
                    gemm_scratch,
                )?;
                r_cur - r_piv_end
            } else {
                rem
            }
        } else {
            0
        };

        let num_reflectors = r_cur;

        if contrib_rows > 0 {
            let off = contrib_pool.len();

            for k in 0..t_c {
                let col_idx = w_c + k;
                let slice =
                    &front_buf[col_idx * m_c + r_piv_end..col_idx * m_c + r_piv_end + contrib_rows];
                contrib_pool.extend_from_slice(slice);
            }

            child_contrib_offset[f] = off;
            child_contrib_rows[f] = contrib_rows;
        }

        out.front_metas.push(FrontFactorMeta {
            col_start: plan.col_start,
            pivot_cols: w_c,
            m_c,
            r_piv_end,
            num_reflectors,
            contrib_rows,
            orig_row_start: plan.orig_row_start,
            orig_row_end: plan.orig_row_end,
            child_ptr: plan.child_ptr,
            child_end: plan.child_end,
            v_start,
            tau_start,
        });
    }

    out.rank = total_rank;

    if total_rank < n && !options.allow_rank_deficient {
        return Err(SolveError::rank_deficient(total_rank, n));
    }

    Ok(())
}

impl<T: KernelScalar> SparseQr<T> {
    fn empty() -> Self {
        Self {
            rows: 0,
            cols: 0,
            rank: 0,
            rank_tolerance: T::Real::ZERO,
            col_perm: Vec::new(),
            unperm_swaps: Vec::new(),
            r_ptrs: vec![0],
            r_cols: Vec::new(),
            r_vals: Vec::new(),
            sorted_active_rows: Vec::new(),
            front_metas: Vec::new(),
            front_orig_rows: Vec::new(),
            front_children: Vec::new(),
            pivot_rows: Vec::new(),
            v_data: Vec::new(),
            tau: Vec::new(),
        }
    }

    /// Factor a real or complex CSR or CSC matrix requiring full column rank.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`] if
    /// a Householder reflection overflows, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn new<I: SparseIndex>(a: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        Self::factor_with_symbolic(a, &sym)
    }

    /// Alias for [`Self::new`], factoring a real or complex CSR or CSC matrix.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::new`].
    pub fn factor<I: SparseIndex>(a: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::new(a)
    }

    /// Factor `a` using explicit [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`, [`SolveError::NonFinite`] if
    /// `a` contains a non-finite entry, [`SolveError::OutOfRange`] on numerical overflow, or
    /// [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if `a` lacks full column
    /// rank and `!options.allow_rank_deficient`.
    pub fn factor_with_options<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        options: SparseQrOptions,
    ) -> Result<Self, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        Self::factor_with_symbolic_options(a, &sym, options)
    }

    /// Factor `a` allowing rank-deficient matrices so callers can inspect [`Self::rank`],
    /// [`Self::is_full_rank`], and [`Self::r_factor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, or [`SolveError::OutOfRange`]
    /// on numerical overflow.
    pub fn factor_rank_revealing<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        Self::factor_with_options(a, SparseQrOptions::rank_revealing())
    }

    /// Factor `a` using a precomputed [`SymbolicSparseQr`] analysis (skipping COLAMD and
    /// elimination-tree symbolic analysis).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does
    /// not match `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_symbolic<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<Self, SolveError> {
        Self::factor_with_symbolic_options(a, symbolic, SparseQrOptions::default())
    }

    /// Factor `a` using a precomputed [`SymbolicSparseQr`] analysis and explicit
    /// [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does not match
    /// `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] on numerical overflow, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank and
    /// `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_options<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
    ) -> Result<Self, SolveError> {
        let mut qr = Self::empty();
        qr.refactor_with_options(a, symbolic, options)?;
        Ok(qr)
    }

    /// Factor `a` using `exec` to execute independent column-elimination-tree front subtrees in
    /// parallel when `exec.lanes() > 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `a.nrows() < a.ncols()`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] on numerical overflow, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_executor<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        Self::factor_with_symbolic_executor(a, &sym, SparseQrOptions::default(), exec)
    }

    /// Factor `a` using a precomputed [`SymbolicSparseQr`] analysis, explicit [`SparseQrOptions`],
    /// and a parallel [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `options.rank_tolerance` is invalid, [`SolveError::DimensionMismatch`] or
    /// [`SolveError::SymbolicMismatch`] if `a` does not match `symbolic`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow, or [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`]
    /// if `a` lacks full column rank and `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_executor<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let mut qr = Self::empty();
        qr.refactor_with_executor(a, symbolic, options, exec)?;
        Ok(qr)
    }

    /// Recompute numeric frontal reflectors and flat CSR `R` in place for a matrix matching
    /// `symbolic`, requiring full column rank.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does
    /// not match `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn refactor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<(), SolveError> {
        self.refactor_with_options(a, symbolic, SparseQrOptions::default())
    }

    /// Recompute numeric frontal reflectors and flat CSR `R` in place for a matrix matching
    /// `symbolic` using explicit [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does not match
    /// `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] on numerical overflow, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank and
    /// `!options.allow_rank_deficient`.
    pub fn refactor_with_options<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
    ) -> Result<(), SolveError> {
        self.refactor_with_executor(a, symbolic, options, Executor::Seq)
    }

    /// Recompute numeric frontal reflectors and flat CSR `R` in place for a matrix matching
    /// `symbolic` using explicit [`SparseQrOptions`] and a parallel [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `options.rank_tolerance` is invalid, [`SolveError::DimensionMismatch`] or
    /// [`SolveError::SymbolicMismatch`] if `a` does not match `symbolic`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow, or [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`]
    /// if `a` lacks full column rank and `!options.allow_rank_deficient`.
    pub fn refactor_with_executor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let mut front_buf = Vec::new();
        let mut contrib_pool = Vec::new();
        let mut child_contrib_offset = Vec::new();
        let mut child_contrib_rows = Vec::new();
        let mut col_scale = Vec::new();
        let mut col_tols = Vec::new();
        let mut wy_t = Vec::new();
        let mut wy_y = Vec::new();
        let mut wy_w = Vec::new();
        let mut wy_w2 = Vec::new();
        let mut gemm_scratch = MemBuffer::new(StackReq::EMPTY);

        factor_qr_into(
            a,
            symbolic,
            options,
            exec,
            self,
            &mut front_buf,
            &mut contrib_pool,
            &mut child_contrib_offset,
            &mut child_contrib_rows,
            &mut col_scale,
            &mut col_tols,
            &mut wy_t,
            &mut wy_y,
            &mut wy_w,
            &mut wy_w2,
            &mut gemm_scratch,
        )
    }

    /// Number of rows `m` of the factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Detected numerical column rank (`<= ncols()`).
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Returns `true` if all `ncols()` columns are numerically independent (`rank() == ncols()`).
    #[inline]
    pub fn is_full_rank(&self) -> bool {
        self.rank == self.cols
    }

    /// Representative rank tolerance used during factorization (either the explicit
    /// `SparseQrOptions::rank_tolerance` or `EPSILON * nonzero_rows * max_abs_entry`).
    #[inline]
    pub fn rank_tolerance(&self) -> T::Real {
        self.rank_tolerance
    }

    /// Number of stored nonzeros in the flat CSR upper-triangular factor `R`.
    #[inline]
    pub fn r_nnz(&self) -> usize {
        self.r_vals.len()
    }

    /// Number of stored elementary Householder reflections across all fronts.
    #[inline]
    pub fn num_rotations(&self) -> usize {
        self.tau.len()
    }

    /// Number of stored elementary Householder reflections across all fronts.
    #[inline]
    pub fn num_reflectors(&self) -> usize {
        self.tau.len()
    }

    /// COLAMD + etree-postorder column permutation (`col_perm[k]` is the original column at
    /// ordered index `k`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Extract the upper-triangular `ncols × ncols` CSR factor `R` in COLAMD-ordered column
    /// coordinates, satisfying `R^H R = P^T A^H A P` where `P` is defined by [`Self::col_perm`].
    pub fn r_factor(&self) -> CompressedMat<T, usize> {
        let pattern = CompressedPattern::from_validated(
            Major::Row,
            self.cols,
            self.cols,
            self.r_ptrs.clone(),
            self.r_cols.clone(),
        );
        CompressedMat::from_pattern_and_values(pattern, self.r_vals.clone())
            .expect("internal R factor matches validated pattern")
    }

    /// Solve `min_x ||A x - rhs||_2`, returning the least-squares solution vector `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow/underflow, or [`SolveError::singular`] if a zero diagonal is hit.
    pub fn solve(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        let mut x = vec![T::ZERO; self.cols];
        self.solve_into(rhs, &mut x)?;
        Ok(x)
    }

    /// Solve `min_x ||A x - rhs||_2` into caller storage `x`, returning the optimal residual
    /// Euclidean 2-norm `||A x - rhs||_2`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()` or
    /// `x.len() != self.ncols()`, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if back-substitution or residual norm computation overflows or
    /// underflows out of representable range, or [`SolveError::singular`] if a zero diagonal entry
    /// is encountered in `R`.
    pub fn solve_into(&self, rhs: &[T], x: &mut [T]) -> Result<T::Real, SolveError> {
        if !self.is_full_rank() {
            return Err(SolveError::rank_deficient(self.rank, self.cols));
        }

        if rhs.len() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, 1),
                actual: (rhs.len(), 1),
            });
        }

        if x.len() != self.cols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.cols, 1),
                actual: (x.len(), 1),
            });
        }

        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::NonFinite.into());
        }

        x.fill(T::ZERO);
        let mut norm = T::Real::ZERO;

        // 1. Apply stored frontal Householder reflectors Q^H to `rhs` without forming dense `Q`.
        let num_fronts = self.front_metas.len();
        let mut front_rhs: Vec<T> = Vec::new();
        let mut contrib_rhs: Vec<T> = Vec::new();
        let mut contrib_off: Vec<usize> = vec![0usize; num_fronts];

        for (f, meta) in self.front_metas.iter().enumerate() {
            if meta.m_c == 0 {
                continue;
            }

            front_rhs.clear();
            front_rhs.resize(meta.m_c, T::ZERO);

            let n_orig = meta.orig_row_end - meta.orig_row_start;

            for (local_r, &orig_row) in self.front_orig_rows[meta.orig_row_start..meta.orig_row_end]
                .iter()
                .enumerate()
            {
                front_rhs[local_r] = rhs[orig_row];
            }

            let mut row_off = n_orig;

            for &child in &self.front_children[meta.child_ptr..meta.child_end] {
                let cr = self.front_metas[child].contrib_rows;

                if cr == 0 {
                    continue;
                }

                let off = contrib_off[child];
                front_rhs[row_off..row_off + cr].copy_from_slice(&contrib_rhs[off..off + cr]);
                row_off += cr;
            }

            if meta.num_reflectors > 0 {
                apply_packed_reflectors_to_col(
                    &self.v_data[meta.v_start..],
                    &self.tau[meta.tau_start..meta.tau_start + meta.num_reflectors],
                    meta.m_c,
                    &mut front_rhs,
                )?;
            }

            for k in 0..meta.pivot_cols {
                let ord_c = meta.col_start + k;
                let pr = self.pivot_rows[ord_c];

                if pr != NONE {
                    x[ord_c] = front_rhs[pr];
                }
            }

            let contrib_end = meta.r_piv_end + meta.contrib_rows;

            if meta.contrib_rows > 0 {
                contrib_off[f] = contrib_rhs.len();
                contrib_rhs.extend_from_slice(&front_rhs[meta.r_piv_end..contrib_end]);
            }

            for &res_entry in &front_rhs[contrib_end..meta.m_c] {
                norm = norm.hypot(res_entry.abs());
            }
        }

        // 2. Include untouched (empty-in-A) rows in the residual Euclidean norm.
        let mut active_pos = 0usize;
        let num_active = self.sorted_active_rows.len();

        for (i, &value) in rhs.iter().enumerate() {
            if active_pos < num_active && self.sorted_active_rows[active_pos] == i {
                active_pos += 1;
                continue;
            }

            norm = norm.hypot(value.abs());
        }

        // 3. Back-substitute flat CSR `R * y = c_1` in place in `x`.
        for i in (0..self.cols).rev() {
            let start = self.r_ptrs[i];
            let end = self.r_ptrs[i + 1];

            if start == end || self.r_cols[start] != i {
                return Err(SolveError::singular(self.col_perm[i]));
            }

            let diag = self.r_vals[start];
            let mut v = x[i];

            for p in (start + 1)..end {
                v = Arithmetic::mul_add(-self.r_vals[p], x[self.r_cols[p]], v);
            }

            x[i] = checked_div_field(v, diag)?;
        }

        // 4. Unpermute `x` from COLAMD order back into original column order in place.
        for &(a, b) in &self.unperm_swaps {
            x.swap(a, b);
        }

        if !norm.is_finite() {
            return Err(NumericError::OutOfRange.into());
        }

        Ok(norm)
    }

    /// Solve the multi-RHS least-squares problem `min_X ||A X - rhs||_F`, returning a newly
    /// allocated column-major [`Mat<T>`] of shape `(self.ncols(), rhs.ncols())`.
    ///
    /// Uses Compact-WY Level-3 BLAS updates (`gemm_conj`) to apply frontal Householder blocks
    /// across multiple right-hand sides simultaneously without forming dense `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow/underflow, [`SolveError::singular`] if a zero diagonal is hit, or
    /// [`SolveError::Shape`] if allocating the output matrix fails.
    pub fn solve_multi_rhs(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        if !self.is_full_rank() {
            return Err(SolveError::rank_deficient(self.rank, self.cols));
        }

        let nrhs = rhs.ncols();

        if rhs.nrows() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, nrhs),
                actual: rhs.shape(),
            });
        }

        let mut x = Mat::<T>::try_zeros(self.cols, nrhs)?;
        self.solve_multi_rhs_into(rhs, x.view_mut())?;
        Ok(x)
    }

    /// Solve the multi-RHS least-squares problem `min_X ||A X - rhs||_F` into caller matrix `x`
    /// of shape `(self.ncols(), rhs.ncols())`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()` or
    /// `x.shape() != (self.ncols(), rhs.ncols())`, [`SolveError::NonFinite`] if `rhs` contains a
    /// non-finite entry, [`SolveError::OutOfRange`] on numerical overflow/underflow, or
    /// [`SolveError::singular`] if a zero diagonal is hit.
    pub fn solve_multi_rhs_into(
        &self,
        rhs: MatrixView<'_, T>,
        mut x: MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        if !self.is_full_rank() {
            return Err(SolveError::rank_deficient(self.rank, self.cols));
        }

        let nrhs = rhs.ncols();

        if rhs.nrows() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, nrhs),
                actual: rhs.shape(),
            });
        }

        if x.shape() != (self.cols, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.cols, nrhs),
                actual: x.shape(),
            });
        }

        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::NonFinite.into());
        }

        if nrhs == 0 || self.cols == 0 {
            return Ok(());
        }

        let n = self.cols;
        let num_fronts = self.front_metas.len();
        let mut x_work = vec![T::ZERO; n * nrhs];
        let mut front_rhs: Vec<T> = Vec::new();
        let mut contrib_rhs: Vec<T> = Vec::new();
        let mut contrib_off: Vec<usize> = vec![0usize; num_fronts];

        let mut wy_t: Vec<T> = Vec::new();
        let mut wy_y: Vec<T> = Vec::new();
        let mut wy_w: Vec<T> = Vec::new();
        let mut wy_w2: Vec<T> = Vec::new();
        let mut gemm_scratch = MemBuffer::new(StackReq::EMPTY);

        // 1. Apply Q^H to all `nrhs` right-hand sides front-by-front.
        for (f, meta) in self.front_metas.iter().enumerate() {
            if meta.m_c == 0 {
                continue;
            }

            let m_c = meta.m_c;
            front_rhs.clear();
            front_rhs.resize(m_c * nrhs, T::ZERO);

            let n_orig = meta.orig_row_end - meta.orig_row_start;

            for col in 0..nrhs {
                let dst_col = &mut front_rhs[col * m_c..(col + 1) * m_c];

                for (local_r, &orig_row) in self.front_orig_rows
                    [meta.orig_row_start..meta.orig_row_end]
                    .iter()
                    .enumerate()
                {
                    dst_col[local_r] = rhs[(orig_row, col)];
                }

                let mut row_off = n_orig;

                for &child in &self.front_children[meta.child_ptr..meta.child_end] {
                    let cr = self.front_metas[child].contrib_rows;

                    if cr == 0 {
                        continue;
                    }

                    let off = contrib_off[child] + col * cr;
                    dst_col[row_off..row_off + cr].copy_from_slice(&contrib_rhs[off..off + cr]);
                    row_off += cr;
                }
            }

            if meta.num_reflectors > 0 {
                let use_wy = meta.num_reflectors >= QR_WY_MIN_PANEL
                    && nrhs >= QR_WY_MIN_PANEL
                    && m_c >= QR_WY_MIN_ROWS;

                if use_wy {
                    let mut v_off = meta.v_start;
                    let mut k0 = 0usize;

                    while k0 < meta.num_reflectors {
                        let kb = QR_FRONT_BLOCK.min(meta.num_reflectors - k0);
                        let rem_m = m_c - k0;

                        if kb >= QR_WY_MIN_PANEL && rem_m >= QR_WY_MIN_ROWS {
                            apply_packed_wy_left_col_major(
                                &self.v_data[v_off..],
                                &self.tau[meta.tau_start + k0..meta.tau_start + k0 + kb],
                                rem_m,
                                &mut front_rhs,
                                m_c,
                                nrhs,
                                k0,
                                0,
                                nrhs,
                                &mut wy_t,
                                &mut wy_y,
                                &mut wy_w,
                                &mut wy_w2,
                                &mut gemm_scratch,
                            )?;
                        } else {
                            for col in 0..nrhs {
                                apply_packed_reflectors_to_col(
                                    &self.v_data[v_off..],
                                    &self.tau[meta.tau_start + k0..meta.tau_start + k0 + kb],
                                    rem_m,
                                    &mut front_rhs[col * m_c + k0..(col + 1) * m_c],
                                )?;
                            }
                        }

                        v_off += kb * (2 * rem_m - kb - 1) / 2;
                        k0 += kb;
                    }
                } else {
                    for col in 0..nrhs {
                        apply_packed_reflectors_to_col(
                            &self.v_data[meta.v_start..],
                            &self.tau[meta.tau_start..meta.tau_start + meta.num_reflectors],
                            m_c,
                            &mut front_rhs[col * m_c..(col + 1) * m_c],
                        )?;
                    }
                }
            }

            for k in 0..meta.pivot_cols {
                let ord_c = meta.col_start + k;
                let pr = self.pivot_rows[ord_c];

                if pr != NONE {
                    for col in 0..nrhs {
                        x_work[col * n + ord_c] = front_rhs[col * m_c + pr];
                    }
                }
            }

            if meta.contrib_rows > 0 {
                let contrib_end = meta.r_piv_end + meta.contrib_rows;
                contrib_off[f] = contrib_rhs.len();

                for col in 0..nrhs {
                    contrib_rhs.extend_from_slice(
                        &front_rhs[col * m_c + meta.r_piv_end..col * m_c + contrib_end],
                    );
                }
            }
        }

        // 2. Back-substitute flat CSR `R * Y = C_1` across all RHS columns.
        for col in 0..nrhs {
            let y_col = &mut x_work[col * n..(col + 1) * n];

            for i in (0..n).rev() {
                let start = self.r_ptrs[i];
                let end = self.r_ptrs[i + 1];

                if start == end || self.r_cols[start] != i {
                    return Err(SolveError::singular(self.col_perm[i]));
                }

                let diag = self.r_vals[start];
                let mut v = y_col[i];

                for p in (start + 1)..end {
                    v = Arithmetic::mul_add(-self.r_vals[p], y_col[self.r_cols[p]], v);
                }

                y_col[i] = checked_div_field(v, diag)?;
            }

            for &(a, b) in &self.unperm_swaps {
                y_col.swap(a, b);
            }
        }

        // 3. Copy validated solutions into caller output matrix `x`.
        for col in 0..nrhs {
            let y_col = &x_work[col * n..(col + 1) * n];

            for (row, &val) in y_col.iter().enumerate() {
                x[(row, col)] = val;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_rows_do_not_require_storage_or_change_rank() {
        let pattern = crate::CompressedPattern::new(
            Major::Col,
            isize::MAX as usize,
            1,
            vec![0usize, 1],
            vec![0],
        )
        .unwrap();
        let a = pattern.filled(1.0);
        SparseQr::new(a.as_view()).unwrap();
    }

    #[test]
    fn invalid_rhs_preserves_output() {
        let pattern =
            crate::CompressedPattern::new(Major::Col, 3, 1, vec![0usize, 1], vec![1]).unwrap();
        let a = pattern.filled(2.0);
        let qr = SparseQr::new(a.as_view()).unwrap();
        let mut x = [42.0];
        assert!(matches!(
            qr.solve_into(&[1., 4., f64::NAN], &mut x),
            Err(SolveError::NonFinite)
        ));
        assert_eq!(x, [42.0]);

        assert_eq!(qr.solve_into(&[3., 4., 4.], &mut x).unwrap(), 5.);
        assert_eq!(x, [2.]);
    }

    #[test]
    fn inconsistent_constraints_and_repeated_rhs() {
        let mut c = crate::Coo::<f64>::new(3, 2);

        for (i, j) in [(0, 0), (1, 1), (2, 0), (2, 1)] {
            c.push(i, j, 1.0);
        }

        let matrix = c.compile_csc().unwrap().0;
        let f = SparseQr::new(matrix.as_view()).unwrap();
        let mut x = [0.0; 2];
        let residual = f.solve_into(&[1.0, 2.0, 6.0], &mut x).unwrap();
        assert!((residual - 3.0_f64.sqrt()).abs() < 1e-14);
        assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
        assert!(f.solve_into(&[2.0, 3.0, 5.0], &mut x).unwrap() < 1e-14);
        assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);

        let mut c = crate::Coo::<f64>::new(2, 2);

        for i in 0..2 {
            for j in 0..2 {
                c.push(i, j, 1.0);
            }
        }

        assert!(matches!(
            SparseQr::new(c.compile_csc().unwrap().0.as_view()),
            Err(SolveError::Numeric(NumericError::RankDeficient {
                rank: 1,
                expected: 2
            }))
        ));
    }

    #[test]
    fn sparse_qr_rejects_silent_solution_underflow_with_out_of_range() {
        let mut c = crate::Coo::<f64>::new(2, 2);
        c.push(0, 0, 1e200);
        c.push(1, 1, 1.0);
        let matrix = c.compile_csc().unwrap().0;
        let qr = SparseQr::new(matrix.as_view()).unwrap();
        let mut x = [0.0_f64; 2];
        assert_eq!(
            qr.solve_into(&[1e-200, 1.0], &mut x),
            Err(SolveError::OutOfRange)
        );
    }

    #[test]
    fn colamd_sparse_qr_solves_overdetermined_arrowhead_mesh_accurately() {
        let n = 40usize;
        let m = 2 * n;
        let mut coo = crate::Coo::<f64, u32>::new(m, n);

        for i in 0..n {
            coo.push(i, i, 3.0 + (i % 5) as f64);

            if i > 0 {
                coo.push(i, 0, 0.5);
                coo.push(n + i, i, 1.0);
                coo.push(n + i, i - 1, -0.25);
            } else {
                coo.push(n, 0, 2.0);
            }
        }

        let (mat, _) = coo.compile_csr().unwrap();
        let qr = SparseQr::new(mat.as_view()).unwrap();
        assert_eq!(qr.nrows(), m);
        assert_eq!(qr.ncols(), n);
        assert!(
            qr.r_nnz() < 200,
            "expected COLAMD to prevent dense arrowhead fill, got r_nnz={}",
            qr.r_nnz()
        );

        let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let mut b = vec![0.0_f64; m];
        crate::spmv(
            mat.as_view(),
            gemmstone_core::ConjTrans::NoTrans,
            gemmstone_core::VectorView::from_slice(&x_true),
            gemmstone_core::VectorViewMut::from_slice(&mut b),
            gemmstone_core::Accum::Replace,
            1.0,
        )
        .unwrap();

        let mut x = vec![0.0_f64; n];
        let res = qr.solve_into(&b, &mut x).unwrap();
        assert!(res < 1e-12, "exact RHS residual={res:e}");

        for i in 0..n {
            assert!((x[i] - x_true[i]).abs() < 1e-12, "i={i}");
        }
    }
}
