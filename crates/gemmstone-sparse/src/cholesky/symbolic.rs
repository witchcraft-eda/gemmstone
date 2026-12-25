//! Stage 1 (`SymbolicCholesky::analyze`): symmetric `AMD` fill-reducing permutation,
//! elimination tree (`etree`) + post-ordering, pre-resolved input value gather map, and
//! exact CSC sparsity pattern of the lower triangular factor `L`.
use crate::cholesky::CholeskyOptions;
use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::lu::ordering::{amd_order_raw, nested_dissection_order_raw, rcm_order_raw};
use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MemStack, SolveError, StackReq, StructureError,
};
use std::sync::Arc;

pub(crate) const NONE: usize = usize::MAX;

/// Minimum columns per leaf subtree to fork an elimination-tree parallel task.
const MIN_ETREE_PARALLEL_COLS: usize = 64;
/// Maximum fork depth (`2^4 = 16` leaf subtrees).
const MAX_ETREE_PARALLEL_DEPTH: usize = 4;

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
    fn empty() -> Self {
        Self { nodes: Vec::new() }
    }

    #[inline]
    pub(crate) fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(EtreeTask::Fork { .. }))
    }
}

/// Pre-resolved source entry mapping `B[row, col] = A[perm[row], perm[col]]` (`row <= col`)
/// directly to `mat.values()[src_offset]` (optionally conjugated if read from the opposite
/// triangle, and carrying `mirror_offset` when both triangles store the coupling).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PermutedUpperEntry<I: SparseIndex> {
    pub(crate) row: I,
    pub(crate) src_offset: usize,
    pub(crate) mirror_offset: usize,
    pub(crate) conj: bool,
}

/// Persistent symbolic factorization shared by [`crate::cholesky::SparseCholesky`] and
/// [`crate::cholesky::SparseLdlt`].
#[derive(Clone, Debug)]
pub struct SymbolicCholesky<I: SparseIndex = usize> {
    pub(crate) plan: Arc<()>,
    /// Both offsets when the input stores a coupling in both triangles.
    pub(crate) mirrors: Arc<[(usize, usize)]>,
    n: usize,
    nnz: usize,
    major: Major,
    coordinates: CompressedPattern<I>,
    ordering: Ordering,
    /// `perm[k]` is the original matrix index placed at permuted row/column `k`.
    perm: Arc<[usize]>,
    /// `inv_perm[orig]` is the permuted position `k` of original vertex `orig`.
    inv_perm: Arc<[usize]>,
    /// Elimination tree parent of each permuted column `0..n` (`usize::MAX` for tree roots).
    etree: Arc<[usize]>,
    /// Column pointers (`len == n + 1`) into `b_entries` for the upper triangle of `B = P * A * P^T`.
    pub(crate) b_col_ptrs: Arc<[usize]>,
    pub(crate) b_entries: Arc<[PermutedUpperEntry<I>]>,
    /// CSC column pointers (`len == n + 1`) for the strict lower triangle of `L` (`row > col`).
    pub(crate) l_col_ptrs: Arc<[usize]>,
    /// Strictly ascending row indices (`row > col`) within each column of `L`.
    pub(crate) l_row_indices: Arc<[I]>,
    /// Precomputed elimination-tree fork-join plan for parallel factorization.
    pub(crate) etree_plan: Arc<EtreeParallelPlan>,
}

impl<I: SparseIndex> SymbolicCholesky<I> {
    /// Analyze a square `CSC` or `CSR` sparsity pattern using [`CholeskyOptions::default()`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, [`SolveError::NotHermitian`]
    /// if a mixed-triangle pattern is structurally asymmetric, or [`SolveError::Structure`]
    /// wrapping [`StructureError::IndexOverflow`] if factor index counts overflow `I`.
    pub fn new(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        Self::analyze(
            pattern,
            CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
    }

    /// Analyze a square `CSC` or `CSR` matrix view using [`CholeskyOptions::default()`],
    /// automatically deferring structurally omitted or numerical `0.0` diagonal constraint rows.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` contains a non-finite value, [`SolveError::OutOfRange`] if a lane index exceeds `I`,
    /// [`SolveError::NotHermitian`] if a mixed-triangle pattern is structurally asymmetric, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] on index overflow.
    pub fn from_matrix<T: KernelScalar>(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::analyze_matrix(
            mat,
            CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
    }

    /// Scratch memory required for [`SymbolicCholesky::analyze`].
    pub fn analyze_scratch_req(_n: usize, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Analyze a square `CSC` or `CSR` sparsity pattern, computing its symmetric `AMD`
    /// permutation, elimination tree `etree`, and exact `L` factor sparsity structure.
    ///
    /// Supports full symmetric/Hermitian patterns and single-triangle (strictly lower-only or
    /// strictly upper-only) patterns; structurally asymmetric mixed-triangle patterns are
    /// rejected with `SolveError::NotHermitian`.
    ///
    /// Vertices lacking a structural `(v, v)` slot are automatically treated as dual
    /// saddle-point constraints and deferred behind primal vertices. When zero-diagonal
    /// constraints pre-allocate a numerical `0.0` `(v, v)` stamp slot, use
    /// [`SymbolicCholesky::analyze_matrix`] or [`SymbolicCholesky::analyze_with_dual_mask`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `pattern` is not square, [`SolveError::NotHermitian`] if a mixed-triangle pattern is
    /// structurally asymmetric, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if factor index counts overflow `I`.
    pub fn analyze(
        pattern: &CompressedPattern<I>,
        options: CholeskyOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        Self::analyze_with_dual_mask(pattern, None, options, exec, stack)
    }

    /// Analyze a square `CSC` or `CSR` sparsity pattern with an optional explicit `dual_mask`
    /// marking zero-diagonal saddle-point / MNA constraint vertices (`dual_mask[v] == true`)
    /// so they are deferred in topological fill-in dependency order behind primal vertices.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `pattern` is not square, [`SolveError::DimensionMismatch`] if `dual_mask` is provided with
    /// length different from `pattern.nrows()`, [`SolveError::NotHermitian`] if a mixed-triangle
    /// pattern is structurally asymmetric, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] on index overflow.
    pub fn analyze_with_dual_mask(
        pattern: &CompressedPattern<I>,
        dual_mask: Option<&[bool]>,
        options: CholeskyOptions,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = pattern.nrows();
        if let Some(mask) = dual_mask
            && mask.len() != n
        {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (mask.len(), 1),
            });
        }
        Self::analyze_raw(pattern.clone(), dual_mask, options, exec)
    }

    /// Analyze a square `CSC` or `CSR` matrix view, automatically treating both structurally
    /// omitted diagonals and pre-allocated numerical `0.0` diagonals (e.g. pattern-locked MNA
    /// voltage-source or inductor branch stamp slots) as deferred saddle-point dual constraints.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `mat` is not square, [`SolveError::NonFinite`] if `mat` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a lane index exceeds `I`, [`SolveError::NotHermitian`] if a
    /// mixed-triangle pattern is structurally asymmetric, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] on index overflow.
    pub fn analyze_matrix<T: KernelScalar>(
        mat: CompressedView<'_, T, I>,
        options: CholeskyOptions,
        exec: Executor<'_>,
        _stack: &mut MemStack,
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
        let mut dual_mask = vec![false; n];
        for (lane, slot) in dual_mask.iter_mut().enumerate() {
            let (idxs, vals) = mat.lane(lane);
            let target = I::try_from_usize(lane).ok_or(SolveError::OutOfRange)?;
            *slot = match idxs.binary_search(&target) {
                Ok(pos) => vals[pos] == T::ZERO,
                Err(_) => true,
            };
        }
        Self::analyze_raw(mat.to_pattern(), Some(&dual_mask), options, exec)
    }

    fn analyze_raw(
        coordinates: CompressedPattern<I>,
        dual_mask: Option<&[bool]>,
        options: CholeskyOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let major = coordinates.major();
        let n = coordinates.nrows();
        let ptrs = coordinates.ptrs();
        let indices = coordinates.indices();
        let nnz = indices.len();

        let ordering = match options.ordering {
            Ordering::Colamd | Ordering::Markowitz => Ordering::Amd,
            other => other,
        };
        let mut mirrors = Vec::new();
        if n == 0 {
            return Ok(Self {
                plan: Arc::new(()),
                mirrors: mirrors.into(),
                n: 0,
                nnz: 0,
                major,
                coordinates,
                ordering,
                perm: Vec::new().into(),
                inv_perm: Vec::new().into(),
                etree: Vec::new().into(),
                b_col_ptrs: vec![0].into(),
                b_entries: Vec::new().into(),
                l_col_ptrs: vec![0].into(),
                l_row_indices: Vec::new().into(),
                etree_plan: Arc::new(EtreeParallelPlan::empty()),
            });
        }

        // Identify primal (`is_primal[v] == true`) vs dual/constraint (`is_primal[v] == false`)
        // vertices, treating either missing structural `(v, v)` entries or explicit `dual_mask`
        // flags (such as numerical `0.0` MNA branch stamp slots) as deferred dual constraints.
        let mut is_primal = vec![false; n];
        let mut primal_count = 0usize;
        for lane in 0..n {
            if lane % 128 == 0 {
                exec.check_cancelled()?;
            }
            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();
            let target = I::try_from_usize(lane).ok_or(StructureError::IndexOverflow)?;
            let has_struct_diag = indices[start..end].binary_search(&target).is_ok();
            let forced_dual = dual_mask.is_some_and(|m| m[lane]);
            if has_struct_diag && !forced_dual {
                is_primal[lane] = true;
                primal_count += 1;
            }
        }

        let mut perm = match options.ordering {
            Ordering::Natural => (0..n).collect::<Vec<usize>>(),
            Ordering::Amd | Ordering::Colamd | Ordering::Markowitz => {
                if primal_count == n || primal_count == 0 {
                    amd_order_raw(n, ptrs, indices)
                } else {
                    partitioned_amd_order(n, ptrs, indices, &is_primal)
                }
            }
            Ordering::Rcm => {
                let raw = rcm_order_raw(n, ptrs, indices);
                if primal_count == n || primal_count == 0 {
                    raw
                } else {
                    // Keep primal vertices ordered by RCM ahead of deferred dual constraints.
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
            Ordering::NestedDissection => {
                let raw = nested_dissection_order_raw(n, ptrs, indices);
                if primal_count == n || primal_count == 0 {
                    raw
                } else {
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
        };

        // When using AMD or Nested Dissection on a full-primal graph, post-order the elimination
        // tree so every subtree of `L` occupies contiguous columns for cache-optimal traversal.
        if matches!(ordering, Ordering::Amd | Ordering::NestedDissection)
            && (primal_count == n || primal_count == 0)
            && n > 2
        {
            let post = compute_permuted_etree_postorder(n, ptrs, indices, &perm);
            let old_perm = perm;
            perm = post.into_iter().map(|p| old_perm[p]).collect();
        }

        let mut inv_perm = vec![0usize; n];
        for (k, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = k;
        }

        // Build permuted upper-triangular gather structure `B[i, k] = A[perm[i], perm[k]]` (`i <= k`).
        // Prefer direct unconjugated `(orig_r, orig_c)` entries when both triangles are stored,
        // falling back to conjugated mirror `(orig_c, orig_r)` when only one triangle is stored.
        let mut strict_upper_nnz = 0usize;
        let mut strict_lower_nnz = 0usize;
        let mut col_lists: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); n];
        for lane in 0..n {
            if lane % 128 == 0 {
                exec.check_cancelled()?;
            }
            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();
            for (offset, &index) in indices[start..end].iter().enumerate() {
                let pos = start + offset;
                let minor = index.to_usize();
                let (orig_r, orig_c) = match major {
                    Major::Col => (minor, lane),
                    Major::Row => (lane, minor),
                };
                if orig_r < orig_c {
                    strict_upper_nnz += 1;
                } else if orig_r > orig_c {
                    strict_lower_nnz += 1;
                }
                let pi = inv_perm[orig_r];
                let pk = inv_perm[orig_c];
                if pi <= pk {
                    col_lists[pk].push((pi, pos, false));
                } else {
                    col_lists[pi].push((pk, pos, true));
                }
            }
        }

        if strict_upper_nnz > 0 && strict_lower_nnz > 0 && strict_upper_nnz != strict_lower_nnz {
            return Err(SolveError::NotHermitian);
        }

        let mut b_col_ptrs = Vec::with_capacity(n + 1);
        let mut b_entries: Vec<PermutedUpperEntry<I>> = Vec::new();
        b_col_ptrs.push(0);
        for col_items in &mut col_lists {
            // Sort by ascending row `i`, placing direct (`conj == false`) before mirror (`conj == true`)
            // so deduplicating by `i` always keeps the direct unconjugated entry first!
            col_items.sort_unstable_by_key(|&(row, _, conj)| (row, conj));
            let mut last_entry: Option<(usize, usize, usize)> = None;
            for &(row, src_offset, conj) in col_items.iter() {
                if let Some((prev_row, prev_offset, b_idx)) = last_entry
                    && row == prev_row
                {
                    mirrors.push((prev_offset, src_offset));
                    b_entries[b_idx].mirror_offset = src_offset;
                    continue;
                }
                let b_idx = b_entries.len();
                last_entry = Some((row, src_offset, b_idx));
                let row_i = I::try_from_usize(row).ok_or(StructureError::IndexOverflow)?;
                b_entries.push(PermutedUpperEntry {
                    row: row_i,
                    src_offset,
                    mirror_offset: NONE,
                    conj,
                });
            }
            b_col_ptrs.push(b_entries.len());
        }

        let pattern_valid = strict_upper_nnz == 0
            || strict_lower_nnz == 0
            || (mirrors.len() == strict_upper_nnz && strict_upper_nnz == strict_lower_nnz);
        if !pattern_valid {
            return Err(SolveError::NotHermitian);
        }

        // Compute exact elimination tree `etree[0..n]` and column nonzeros `l_col_counts[0..n]`
        // via Davis's `LDL_symbolic` traversal.
        let mut etree = vec![NONE; n];
        let mut flag = vec![NONE; n];
        let mut l_col_counts = vec![0usize; n];
        for k in 0..n {
            if k % 128 == 0 {
                exec.check_cancelled()?;
            }
            flag[k] = k;
            for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
                let mut i = entry.row.to_usize();
                while i < k && flag[i] != k {
                    if etree[i] == NONE {
                        etree[i] = k;
                    }
                    l_col_counts[i] += 1;
                    flag[i] = k;
                    i = etree[i];
                }
            }
        }

        let mut l_col_ptrs = Vec::with_capacity(n + 1);
        l_col_ptrs.push(0);
        let mut total_l_nnz = 0usize;
        for &cnt in &l_col_counts {
            total_l_nnz = total_l_nnz
                .checked_add(cnt)
                .ok_or(StructureError::IndexOverflow)?;
            l_col_ptrs.push(total_l_nnz);
        }

        // Populate exact strictly-ascending `l_row_indices` for every column `j` of `L`
        // by sweeping `k = 0..n` in ascending order and appending `k` to each reached `j < k`.
        let mut l_row_indices = vec![I::zero(); total_l_nnz];
        let mut cursor = l_col_ptrs[..n].to_vec();
        let mut reach_tmp = vec![0usize; n];
        let mut s_stack = vec![0usize; n];
        flag.fill(NONE);

        for k in 0..n {
            if k % 128 == 0 {
                exec.check_cancelled()?;
            }
            let k_idx = I::try_from_usize(k).ok_or(StructureError::IndexOverflow)?;
            let top = ereach_row(
                k,
                &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]],
                &etree,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );
            for &j in &s_stack[top..n] {
                let dst = cursor[j];
                l_row_indices[dst] = k_idx;
                cursor[j] = dst + 1;
            }
        }
        debug_assert_eq!(cursor, l_col_ptrs[1..]);

        let etree_plan = Arc::new(build_etree_parallel_plan(
            n,
            &etree,
            &b_col_ptrs,
            &b_entries,
            &l_col_ptrs,
        ));

        Ok(Self {
            plan: Arc::new(()),
            mirrors: mirrors.into(),
            n,
            nnz,
            major,
            coordinates,
            ordering,
            perm: perm.into(),
            inv_perm: inv_perm.into(),
            etree: etree.into(),
            b_col_ptrs: b_col_ptrs.into(),
            b_entries: b_entries.into(),
            l_col_ptrs: l_col_ptrs.into(),
            l_row_indices: l_row_indices.into(),
            etree_plan,
        })
    }

    /// Coordinates used to build this ordering.
    pub fn pattern(&self) -> &CompressedPattern<I> {
        &self.coordinates
    }

    /// Order of the square matrix analyzed for factorization.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Number of structural nonzeros in the analyzed input pattern.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Number of strict lower-triangular nonzeros in the factor `L` (excluding the diagonal).
    #[inline]
    pub fn l_nnz(&self) -> usize {
        self.l_row_indices.len()
    }

    #[inline]
    pub(crate) fn major(&self) -> Major {
        self.major
    }

    #[inline]
    pub(crate) fn pattern_hash(&self) -> u128 {
        self.coordinates.pattern_hash()
    }

    /// Effective ordering. The symmetric analysis maps COLAMD requests to AMD.
    #[inline]
    pub fn ordering(&self) -> Ordering {
        self.ordering
    }

    /// Symmetric fill-reducing permutation (`perm[k]` is the original index at step `k`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse permutation (`inv_perm[orig]` is the eliminated position `k`).
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// Raw elimination tree parent array (`usize::MAX` denotes a root).
    #[inline]
    pub fn etree_raw(&self) -> &[usize] {
        &self.etree
    }

    /// Elimination tree parent of permuted column `col` (`None` if `col` is a root).
    #[inline]
    pub fn etree_parent(&self, col: usize) -> Option<usize> {
        let p = self.etree[col];
        (p != NONE).then_some(p)
    }

    /// CSC column pointers (`len == n + 1`) of the strict lower factor `L`.
    #[inline]
    pub fn l_col_ptrs(&self) -> &[usize] {
        &self.l_col_ptrs
    }

    /// CSC row indices of the strict lower factor `L`.
    #[inline]
    pub fn l_row_indices(&self) -> &[I] {
        &self.l_row_indices
    }

    /// Exact transient scratch memory required by `SparseCholesky::factor` / `refactor`
    /// and `SparseLdlt::factor` / `refactor` (**zero heap allocations** in `refactor`).
    pub fn factor_scratch_req<T: KernelScalar>(&self, _exec: Executor<'_>) -> StackReq {
        if self.n == 0 {
            return StackReq::EMPTY;
        }
        let y_req = StackReq::new_aligned::<T>(self.n, LANE_ALIGN);
        let scale_req = StackReq::new_aligned::<T::Real>(self.n, LANE_ALIGN);
        let idx_req = StackReq::new::<usize>(self.n);
        // y, local_a_scale, flag, reach_tmp, s_stack, col_cursor
        y_req
            .and(scale_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
    }

    /// Exact transient scratch memory required by `SparseCholesky::refactor` or `SparseLdlt::refactor`.
    #[inline]
    pub fn refactor_scratch_req<T: KernelScalar>(&self, exec: Executor<'_>) -> StackReq {
        self.factor_scratch_req::<T>(exec)
    }

    /// Exact transient scratch memory required by `solve_in_place` / `solve_vec_in_place`.
    pub fn solve_scratch_req<T: KernelScalar>(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if self.n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }
        let lanes = if nrhs > 1 {
            exec.lanes().clamp(1, 8)
        } else {
            1
        };
        let blk = nrhs.min(16 * lanes);
        StackReq::new_aligned::<T>(self.n.saturating_mul(blk), LANE_ALIGN)
    }

    /// Exact transient scratch memory required by `estimate_rcond_1`.
    pub fn rcond_scratch_req<T: KernelScalar>(&self, exec: Executor<'_>) -> StackReq {
        gemmstone_core::rcond::rcond_estimate_scratch_req::<T>(
            self.n,
            self.solve_scratch_req::<T>(1, exec),
        )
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
fn build_etree_parallel_plan<I: SparseIndex>(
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

/// Partitioned AMD ordering placing nonzero-diagonal primal variables first (via `amd_order_raw`)
/// and zero-diagonal saddle-point / KKT constraint variables second in topological fill-in
/// dependency tiers so multi-tier coupled constraints receive Schur fill-in before elimination.
fn partitioned_amd_order<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    is_primal: &[bool],
) -> Vec<usize> {
    // Build symmetrized, duplicate-free, self-loop-free adjacency lists of `A + A^T`.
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

    // Repeatedly advance across dual tiers connected to already-eliminated vertices so every
    // dual constraint receives Schur-complement diagonal fill-in prior to its elimination step.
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

/// Compute an iterative DFS post-ordering of the elimination tree of `P * (A + A^T) * P^T`.
fn compute_permuted_etree_postorder<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    perm: &[usize],
) -> Vec<usize> {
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

    // Iterative DFS post-order traversal across all tree roots.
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
