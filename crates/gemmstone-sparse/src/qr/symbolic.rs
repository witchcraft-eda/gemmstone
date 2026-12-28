//! COLAMD ordering, column elimination tree, supernodal front hierarchy, and memory telemetry
//! for [`SparseQr<T>`].

use std::mem::size_of;

use crate::lu::ordering::colamd_order_raw;
use crate::memory::{FrontMemoryTelemetry, MemoryBudget};
use crate::{CompressedPattern, CompressedView, Major, SolveError, SparseIndex};
use gemmstone_core::KernelScalar;

use super::NONE;
#[cfg(doc)]
use super::SparseQr;
use super::householder::QR_FRONT_BLOCK;

/// Minimum pivot columns per leaf front-subtree to fork a parallel QR task.
const MIN_QR_PARALLEL_COLS: usize = 32;

/// Maximum binary fork depth (`2^6 = 64` leaf subtrees) for parallel multifrontal QR.
const MAX_QR_PARALLEL_DEPTH: usize = 6;

/// Static binary fork-join task node over contiguous post-ordered supernodal QR front ranges.
#[derive(Clone, Copy, Debug)]
pub(super) enum QrFrontTask {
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
pub(super) struct QrFrontParallelPlan {
    pub(super) nodes: Vec<QrFrontTask>,
}

impl QrFrontParallelPlan {
    #[inline]
    pub(super) fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(QrFrontTask::Fork { .. }))
    }
}

/// Maximum pivot columns amalgamated into a single column front.
const MAX_FRONT_PIVOTS: usize = 64;

/// Maximum subtree size merged into a single relaxed leaf front.
const RELAX_SUBTREE_SIZE: usize = 8;

/// Maximum pivot width for relaxed chain amalgamation.
const RELAX_CHAIN_MAX_WIDTH: usize = 8;

/// Symbolic description of one supernodal column front in the column elimination tree.
#[derive(Debug, Clone)]
pub(super) struct FrontPlan {
    pub(super) col_start: usize,
    pub(super) pivot_cols: usize,
    pub(super) col_ptr: usize,
    pub(super) width: usize,
    pub(super) orig_row_start: usize,
    pub(super) orig_row_end: usize,
    pub(super) parent_front: usize,
    pub(super) parent_col_map_ptr: usize,
    pub(super) child_ptr: usize,
    pub(super) child_end: usize,
    pub(super) max_rows: usize,
}

/// Reusable symbolic analysis for [`SparseQr<T>`], caching the COLAMD + postordered column
/// permutation, column elimination tree of `A^T A`, supernodal front hierarchy, pre-mapped
/// front-local column indices, and source value gather offsets.
#[derive(Debug, Clone)]
pub struct SymbolicSparseQr {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) major: Major,
    pub(super) nnz: usize,
    pub(super) pattern_hash: u128,
    /// `col_perm[k]` is the original column index placed at ordered column `k`.
    pub(super) col_perm: Vec<usize>,
    /// Elementary transpositions that map a permuted solution `y` back into original column order.
    pub(super) unperm_swaps: Vec<(usize, usize)>,
    /// Column elimination tree parent array in postordered COLAMD coordinates (`usize::MAX` for roots).
    pub(super) etree: Vec<usize>,
    /// Sorted unique original indices of active rows (for untouched-row residual norm scanning).
    pub(super) sorted_active_rows: Vec<usize>,
    /// Supernodal front plans in bottom-up topological order.
    pub(super) fronts: Vec<FrontPlan>,
    /// Concatenated ordered column lists for all fronts.
    pub(super) front_cols: Vec<usize>,
    /// Original row indices grouped contiguously by owning front.
    pub(super) front_orig_rows: Vec<usize>,
    /// Child front indices grouped contiguously by parent front.
    pub(super) front_children: Vec<usize>,
    /// Mapping from each front's trailing column index to its local column in `parent_front`.
    pub(super) child_to_parent_col: Vec<usize>,
    /// Row boundaries (`len == front_orig_rows.len() + 1`) into `in_cols`, `in_local_cols`,
    /// and `in_src_offsets`.
    pub(super) in_ptrs: Vec<usize>,
    /// Ordered COLAMD column indices for each entry in front-ordered original rows.
    pub(super) in_cols: Vec<usize>,
    /// Local column index (`0..front.width`) within the owning front for each entry.
    pub(super) in_local_cols: Vec<usize>,
    /// Direct offset into `CompressedView::values()` for each entry.
    pub(super) in_src_offsets: Vec<usize>,
    /// Static fork-join schedule over disjoint column-elimination-tree front subtrees.
    pub(super) front_plan: QrFrontParallelPlan,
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
