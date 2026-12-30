//! Stage 1 (`SymbolicCholesky::analyze`): symmetric `AMD` fill-reducing permutation,
//! elimination tree (`etree`) + post-ordering, pre-resolved input value gather map, and
//! exact CSC sparsity pattern of the lower triangular factor `L`.

mod amd;
mod etree;
mod supernode;
#[cfg(test)]
mod tests;

pub(crate) use etree::{
    EtreeParallelPlan, EtreeTask, compute_l_col_counts_gnp, ereach_row, ereach_row_shifted,
};
pub(crate) use supernode::{LowerPanelEntry, SnodeTask, SupernodalSymbolic};

use self::amd::partitioned_amd_order;
use self::etree::{
    build_etree_parallel_plan, build_l_row_indices, build_strict_lower_b, compute_etree_from_b,
    compute_permuted_etree_postorder,
};
use self::supernode::{amalgamate_supernodes, build_supernodal_symbolic};
use crate::cholesky::CholeskyOptions;
use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::lu::ordering::{amd_order_raw, nested_dissection_order_raw, rcm_order_raw};
use crate::memory::{FrontMemoryTelemetry, MemoryBudget};
use crate::order::{MultilevelNdOptions, multilevel_nested_dissection_order_raw};
use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MemStack, OpSide, SolveError, StackReq, StructureError,
};
use std::mem::size_of;
use std::sync::{Arc, OnceLock};

pub(crate) const NONE: usize = usize::MAX;

/// Minimum columns per leaf subtree to fork an elimination-tree parallel task.
const MIN_ETREE_PARALLEL_COLS: usize = 64;
/// Maximum fork depth (`2^6 = 64` leaf subtrees).
const MAX_ETREE_PARALLEL_DEPTH: usize = 6;
/// Maximum columns in one amalgamated supernode (aligned with `potrf` and `trsm` block size `64`).
pub(crate) const MAX_SUPERNODE_WIDTH: usize = 64;
/// Deterministic fixed multi-RHS column tile width for BLAS-3 supernodal solves.
pub(crate) const SUPERNODAL_SOLVE_RHS_BLK: usize = 4;
/// Minimum matrix dimension for automatic supernodal dispatch.
const MIN_SUPERNODAL_DIM: usize = 16;
/// Minimum average supernode width for automatic supernodal dispatch.
const MIN_SUPERNODAL_AVG_WIDTH: f64 = 3.0;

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

#[derive(Debug)]
struct LazyLRowIndicesInner<I: SparseIndex> {
    n: usize,
    etree: Arc<[usize]>,
    b_col_ptrs: Arc<[usize]>,
    b_entries: Arc<[PermutedUpperEntry<I>]>,
    l_col_ptrs: Arc<[usize]>,
    cell: OnceLock<Arc<[I]>>,
}

/// Lazily materialized strict-lower CSC row indices for [`SymbolicCholesky`].
///
/// Supernodal Cholesky and LDLᵀ build their supernode row lists directly in `O(nnz(A) + nnz(S))`
/// without ever allocating or scattering the full simplicial `l_row_indices` array; callers that
/// inspect [`SymbolicCholesky::l_row_indices`] or CSC factor views materialize it once on demand.
#[derive(Clone, Debug)]
pub(crate) struct LazyLRowIndices<I: SparseIndex>(Arc<LazyLRowIndicesInner<I>>);

impl<I: SparseIndex> LazyLRowIndices<I> {
    fn eager(
        n: usize,
        etree: Arc<[usize]>,
        b_col_ptrs: Arc<[usize]>,
        b_entries: Arc<[PermutedUpperEntry<I>]>,
        l_col_ptrs: Arc<[usize]>,
        rows: Arc<[I]>,
    ) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(rows);

        Self(Arc::new(LazyLRowIndicesInner {
            n,
            etree,
            b_col_ptrs,
            b_entries,
            l_col_ptrs,
            cell,
        }))
    }

    fn deferred(
        n: usize,
        etree: Arc<[usize]>,
        b_col_ptrs: Arc<[usize]>,
        b_entries: Arc<[PermutedUpperEntry<I>]>,
        l_col_ptrs: Arc<[usize]>,
    ) -> Self {
        Self(Arc::new(LazyLRowIndicesInner {
            n,
            etree,
            b_col_ptrs,
            b_entries,
            l_col_ptrs,
            cell: OnceLock::new(),
        }))
    }

    #[inline]
    pub(crate) fn get(&self) -> &[I] {
        let inner = &*self.0;
        inner
            .cell
            .get_or_init(|| {
                build_l_row_indices(
                    inner.n,
                    &inner.etree,
                    &inner.b_col_ptrs,
                    &inner.b_entries,
                    &inner.l_col_ptrs,
                )
                .into()
            })
            .as_ref()
    }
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
    /// Strictly ascending row indices (`row > col`) within each column of `L` (materialized on demand for supernodal plans).
    pub(crate) l_row_indices: LazyLRowIndices<I>,
    /// Precomputed elimination-tree fork-join plan for parallel simplicial factorization (materialized on demand for supernodal plans).
    etree_plan: Arc<OnceLock<Arc<EtreeParallelPlan>>>,
    /// Number of amalgamated supernodes (`0` when `n == 0`).
    num_supernodes: usize,
    /// Width of the widest amalgamated supernode (`0` when `n == 0`).
    max_supernode_width: usize,
    /// Average columns per supernode (`0.0` when `n == 0`).
    avg_supernode_width: f64,
    /// Whether numeric factorization and solves dispatch to the BLAS-3 supernodal kernel.
    use_supernodal: bool,
    /// Full supernodal panel metadata, populated whenever `use_supernodal` is active.
    supernodal: Option<Arc<SupernodalSymbolic>>,
    /// Whether `perm` deferred zero-diagonal vertices behind primal vertices.
    is_partitioned: bool,
    /// Number of vertices classified as zero-diagonal / dual constraints during analysis.
    dual_count: usize,
}

impl<I: SparseIndex> SymbolicCholesky<I> {
    /// Analyze a square decoupled `(P, I)` [`CsrPattern`](crate::CsrPattern) using
    /// [`CholeskyOptions`] and caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, or propagates any
    /// [`SolveError`] from pattern conversion or symbolic analysis.
    pub fn analyze_decoupled<P: SparseIndex>(
        pattern: &crate::decoupled::CsrPattern<P, I>,
        options: CholeskyOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let compressed = pattern.to_compressed_pattern::<I>()?;
        Self::analyze(&compressed, options, exec, stack)
    }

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

    /// Analyze a square `CSC` or `CSR` sparsity pattern using joint fill-reducing ordering over
    /// all variables without deferring zero-diagonal vertices behind primal vertices.
    ///
    /// Designed for large indefinite saddle-point KKT systems solved by [`crate::SparseLdlt`]'s
    /// sparse `1 × 1` / `2 × 2` Bunch–Kaufman pivoting, where local primal-dual ordering avoids
    /// forming a dense trailing Schur complement.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `pattern` is not square, [`SolveError::NotHermitian`] if a mixed-triangle pattern is
    /// structurally asymmetric, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if factor index counts overflow `I`.
    pub fn analyze_indefinite(
        pattern: &CompressedPattern<I>,
        options: CholeskyOptions,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        Self::analyze_raw(pattern.clone(), None, options, None, false, exec)
    }

    /// Analyze a square `CSC` or `CSR` sparsity pattern with an explicit supernodal dispatch
    /// override (`None` = automatic heuristic `n >= 16 && avg_supernode_width >= 3.0`,
    /// `Some(true)` = force BLAS-3 supernodal whenever `n > 0`, `Some(false)` = force simplicial).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `pattern` is not square, [`SolveError::NotHermitian`] if a mixed-triangle pattern is
    /// structurally asymmetric, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if factor index counts overflow `I`.
    pub fn analyze_with_supernodal(
        pattern: &CompressedPattern<I>,
        options: CholeskyOptions,
        supernodal: Option<bool>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        Self::analyze_raw(pattern.clone(), None, options, supernodal, true, exec)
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
        Self::analyze_raw(pattern.clone(), dual_mask, options, None, true, exec)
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
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        Self::analyze_matrix_with_supernodal(mat, options, None, exec, stack)
    }

    /// Like [`Self::analyze_matrix`], with an explicit supernodal dispatch override (`None` =
    /// automatic heuristic, `Some(true)` = force supernodal whenever `n > 0`, `Some(false)` =
    /// force simplicial).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `mat` is not square, [`SolveError::NonFinite`] if `mat` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a lane index exceeds `I`, [`SolveError::NotHermitian`] if a
    /// mixed-triangle pattern is structurally asymmetric, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] on index overflow.
    pub fn analyze_matrix_with_supernodal<T: KernelScalar>(
        mat: CompressedView<'_, T, I>,
        options: CholeskyOptions,
        supernodal: Option<bool>,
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
        Self::analyze_raw(
            mat.to_pattern(),
            Some(&dual_mask),
            options,
            supernodal,
            true,
            exec,
        )
    }

    /// Return a copy of this symbolic analysis with a fresh plan identity and explicit supernodal
    /// dispatch toggle (`enabled == true` forces BLAS-3 supernodal when `n > 0`; `enabled == false`
    /// forces the simplicial fast path), without recomputing AMD or the elimination tree.
    pub fn with_supernodal(&self, enabled: bool) -> Self {
        let mut cloned = self.clone();
        cloned.plan = Arc::new(());

        if !enabled || self.n == 0 {
            cloned.use_supernodal = false;

            if self.n > 0 {
                let _ = cloned.l_row_indices.get();
                let _ = cloned.etree_plan();
            }

            return cloned;
        }

        if cloned.supernodal.is_none() {
            let (col_ptrs, max_w) = amalgamate_supernodes(self.n, &self.etree, &self.l_col_ptrs);
            let (bl_ptrs, bl_rows) =
                build_strict_lower_b(self.n, &self.b_col_ptrs, &self.b_entries);

            if let Ok(sn) = build_supernodal_symbolic(
                self.n,
                &self.etree,
                &self.b_col_ptrs,
                &self.b_entries,
                &bl_ptrs,
                &bl_rows,
                &self.l_col_ptrs,
                col_ptrs,
                max_w,
            ) {
                cloned.supernodal = Some(Arc::new(sn));
                cloned.use_supernodal = true;
            } else {
                cloned.use_supernodal = false;
            }
        } else {
            cloned.use_supernodal = true;
        }

        cloned
    }

    fn analyze_raw(
        coordinates: CompressedPattern<I>,
        dual_mask: Option<&[bool]>,
        options: CholeskyOptions,
        supernodal_override: Option<bool>,
        defer_zero_diag: bool,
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
            let etree: Arc<[usize]> = Vec::new().into();
            let b_col_ptrs: Arc<[usize]> = vec![0].into();
            let b_entries: Arc<[PermutedUpperEntry<I>]> = Vec::new().into();
            let l_col_ptrs: Arc<[usize]> = vec![0].into();
            let l_row_indices = LazyLRowIndices::eager(
                0,
                Arc::clone(&etree),
                Arc::clone(&b_col_ptrs),
                Arc::clone(&b_entries),
                Arc::clone(&l_col_ptrs),
                Vec::new().into(),
            );
            let etree_plan_cell = OnceLock::new();
            let _ = etree_plan_cell.set(Arc::new(EtreeParallelPlan::empty()));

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
                etree,
                b_col_ptrs,
                b_entries,
                l_col_ptrs,
                l_row_indices,
                etree_plan: Arc::new(etree_plan_cell),
                num_supernodes: 0,
                max_supernode_width: 0,
                avg_supernode_width: 0.0,
                use_supernodal: false,
                supernodal: None,
                is_partitioned: false,
                dual_count: 0,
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

        let dual_count = n - primal_count;
        let partition_dual = defer_zero_diag && primal_count > 0 && primal_count < n;

        let mut perm = match options.ordering {
            Ordering::Natural => (0..n).collect::<Vec<usize>>(),
            Ordering::Amd | Ordering::Colamd | Ordering::Markowitz => {
                if !partition_dual {
                    amd_order_raw(n, ptrs, indices)
                } else {
                    partitioned_amd_order(n, ptrs, indices, &is_primal)
                }
            }
            Ordering::Rcm => {
                let raw = rcm_order_raw(n, ptrs, indices);
                if !partition_dual {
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
                if !partition_dual {
                    raw
                } else {
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
            Ordering::MultilevelNd => {
                let raw = multilevel_nested_dissection_order_raw(
                    n,
                    ptrs,
                    indices,
                    MultilevelNdOptions::default(),
                    exec,
                );
                if !partition_dual {
                    raw
                } else {
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
        };

        // When using joint AMD or Nested Dissection, post-order the elimination tree so every
        // subtree of `L` occupies contiguous columns for cache-optimal traversal, retaining the
        // exact post-ordered `etree` to avoid rebuilding it a second time.
        let precomputed_post_etree = if matches!(
            ordering,
            Ordering::Amd | Ordering::NestedDissection | Ordering::MultilevelNd
        ) && !partition_dual
            && n > 2
        {
            let (post, post_etree) = compute_permuted_etree_postorder(n, ptrs, indices, &perm);
            let old_perm = perm;
            perm = post.into_iter().map(|p| old_perm[p]).collect();
            Some(post_etree)
        } else {
            None
        };

        let mut inv_perm = vec![0usize; n];
        for (k, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = k;
        }

        // Build permuted upper-triangular gather structure `B[i, k] = A[perm[i], perm[k]]` (`i <= k`)
        // using a flat two-pass counting bucket sort (eliminates `n` per-column `Vec` heap allocations).
        let mut strict_upper_nnz = 0usize;
        let mut strict_lower_nnz = 0usize;
        let mut col_counts = vec![0usize; n];

        for lane in 0..n {
            if lane % 128 == 0 {
                exec.check_cancelled()?;
            }

            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();

            for &index in &indices[start..end] {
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
                col_counts[pi.max(pk)] += 1;
            }
        }

        if strict_upper_nnz > 0 && strict_lower_nnz > 0 && strict_upper_nnz != strict_lower_nnz {
            return Err(SolveError::NotHermitian);
        }

        let mut bucket_ptrs = Vec::with_capacity(n + 1);
        bucket_ptrs.push(0usize);
        let mut total_bucket = 0usize;

        for &cnt in &col_counts {
            total_bucket += cnt;
            bucket_ptrs.push(total_bucket);
        }

        // Pack `(row, (src_offset << 1) | conj)` into 16 bytes instead of 24 bytes so sorting
        // orders by ascending `row` and places direct (`conj == 0`) before mirror (`conj == 1`).
        let mut flat_items: Vec<(usize, usize)> = vec![(0, 0); total_bucket];
        let mut bucket_cur = bucket_ptrs[..n].to_vec();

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
                let pi = inv_perm[orig_r];
                let pk = inv_perm[orig_c];

                if pi <= pk {
                    let dst = bucket_cur[pk];
                    flat_items[dst] = (pi, pos << 1);
                    bucket_cur[pk] = dst + 1;
                } else {
                    let dst = bucket_cur[pi];
                    flat_items[dst] = (pk, (pos << 1) | 1);
                    bucket_cur[pi] = dst + 1;
                }
            }
        }

        mirrors.reserve(strict_upper_nnz.min(strict_lower_nnz));
        let mut b_col_ptrs = Vec::with_capacity(n + 1);
        let mut b_entries: Vec<PermutedUpperEntry<I>> =
            Vec::with_capacity(total_bucket.saturating_sub(strict_upper_nnz.min(strict_lower_nnz)));
        b_col_ptrs.push(0);

        for col in 0..n {
            let col_items = &mut flat_items[bucket_ptrs[col]..bucket_ptrs[col + 1]];

            if col_items.len() > 1 {
                col_items.sort_unstable_by_key(|&(row, packed)| (row, packed & 1));
            }

            let mut last_entry: Option<(usize, usize, usize)> = None;

            for &(row, packed) in col_items.iter() {
                let src_offset = packed >> 1;
                let conj = (packed & 1) != 0;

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

        // Reuse the post-ordered `etree` when available; otherwise build `etree` in
        // `O(nnz(B) * α(n))` via Liu's path-compressed algorithm.
        let (etree, etree_is_postordered) = match precomputed_post_etree {
            Some(et) => (et, true),
            None => (compute_etree_from_b(n, &b_col_ptrs, &b_entries), false),
        };

        exec.check_cancelled()?;

        // Compute exact strict-lower column counts of `L` in `O(nnz(B) * α(n))` via
        // Gilbert–Ng–Peyton (`cs_counts`) rather than `O(nnz(L))` reach traversal.
        let (bl_ptrs, bl_rows) = build_strict_lower_b(n, &b_col_ptrs, &b_entries);
        let l_col_counts =
            compute_l_col_counts_gnp(n, &etree, etree_is_postordered, &bl_ptrs, &bl_rows);

        let mut l_col_ptrs = Vec::with_capacity(n + 1);
        l_col_ptrs.push(0);
        let mut total_l_nnz = 0usize;

        for &cnt in &l_col_counts {
            total_l_nnz = total_l_nnz
                .checked_add(cnt)
                .ok_or(StructureError::IndexOverflow)?;
            l_col_ptrs.push(total_l_nnz);
        }

        let (snode_col_ptrs, max_supernode_width) = amalgamate_supernodes(n, &etree, &l_col_ptrs);
        let num_supernodes = snode_col_ptrs.len().saturating_sub(1);
        let avg_supernode_width = if num_supernodes > 0 {
            (n as f64) / (num_supernodes as f64)
        } else {
            0.0
        };

        let effective_snode_override = if !defer_zero_diag && dual_count > 0 {
            supernodal_override.or(Some(false))
        } else {
            supernodal_override
        };

        let use_supernodal = match effective_snode_override {
            Some(forced) => forced,
            None => n >= MIN_SUPERNODAL_DIM && avg_supernode_width >= MIN_SUPERNODAL_AVG_WIDTH,
        };

        let supernodal = if use_supernodal {
            Some(Arc::new(build_supernodal_symbolic(
                n,
                &etree,
                &b_col_ptrs,
                &b_entries,
                &bl_ptrs,
                &bl_rows,
                &l_col_ptrs,
                snode_col_ptrs,
                max_supernode_width,
            )?))
        } else {
            None
        };

        let etree_arc: Arc<[usize]> = etree.into();
        let b_col_ptrs_arc: Arc<[usize]> = b_col_ptrs.into();
        let b_entries_arc: Arc<[PermutedUpperEntry<I>]> = b_entries.into();
        let l_col_ptrs_arc: Arc<[usize]> = l_col_ptrs.into();

        // Supernodal factorization/solves never read simplicial `l_row_indices` or `etree_plan`,
        // so defer both via `OnceLock` on supernodal plans and populate them eagerly on simplicial
        // plans so warm simplicial `refactor` remains strictly zero-allocation.
        let (l_row_indices, etree_plan) = if use_supernodal {
            (
                LazyLRowIndices::deferred(
                    n,
                    Arc::clone(&etree_arc),
                    Arc::clone(&b_col_ptrs_arc),
                    Arc::clone(&b_entries_arc),
                    Arc::clone(&l_col_ptrs_arc),
                ),
                Arc::new(OnceLock::new()),
            )
        } else {
            exec.check_cancelled()?;
            let rows = build_l_row_indices(
                n,
                &etree_arc,
                &b_col_ptrs_arc,
                &b_entries_arc,
                &l_col_ptrs_arc,
            );
            let plan = Arc::new(build_etree_parallel_plan(
                n,
                &etree_arc,
                &b_col_ptrs_arc,
                &b_entries_arc,
                &l_col_ptrs_arc,
            ));
            let plan_cell = OnceLock::new();
            let _ = plan_cell.set(plan);

            (
                LazyLRowIndices::eager(
                    n,
                    Arc::clone(&etree_arc),
                    Arc::clone(&b_col_ptrs_arc),
                    Arc::clone(&b_entries_arc),
                    Arc::clone(&l_col_ptrs_arc),
                    rows.into(),
                ),
                Arc::new(plan_cell),
            )
        };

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
            etree: etree_arc,
            b_col_ptrs: b_col_ptrs_arc,
            b_entries: b_entries_arc,
            l_col_ptrs: l_col_ptrs_arc,
            l_row_indices,
            etree_plan,
            num_supernodes,
            max_supernode_width,
            avg_supernode_width,
            use_supernodal,
            supernodal,
            is_partitioned: partition_dual,
            dual_count,
        })
    }

    #[inline]
    pub(crate) fn is_partitioned(&self) -> bool {
        self.is_partitioned
    }

    #[inline]
    pub(crate) fn dual_count(&self) -> usize {
        self.dual_count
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
        self.l_col_ptrs[self.n]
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
        self.l_row_indices.get()
    }

    #[inline]
    pub(crate) fn etree_plan(&self) -> &EtreeParallelPlan {
        self.etree_plan
            .get_or_init(|| {
                Arc::new(build_etree_parallel_plan(
                    self.n,
                    &self.etree,
                    &self.b_col_ptrs,
                    &self.b_entries,
                    &self.l_col_ptrs,
                ))
            })
            .as_ref()
    }

    /// Number of amalgamated supernodes over the elimination tree (`0` when `n == 0`).
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.num_supernodes
    }

    /// Whether numeric factorization and solves dispatch to the BLAS-3 supernodal kernel.
    #[inline]
    pub fn uses_supernodal(&self) -> bool {
        self.use_supernodal && self.supernodal.is_some()
    }

    /// Average number of columns per amalgamated supernode (`0.0` when `n == 0`).
    #[inline]
    pub fn avg_supernode_width(&self) -> f64 {
        self.avg_supernode_width
    }

    /// Width of the widest amalgamated supernode (`0` when `n == 0`).
    #[inline]
    pub fn max_supernode_width(&self) -> usize {
        self.max_supernode_width
    }

    /// Total dense column-major panel elements stored across all supernodes (`0` when simplicial).
    #[inline]
    pub fn supernode_panel_len(&self) -> usize {
        self.supernodal_data()
            .map_or(0, SupernodalSymbolic::total_panel_len)
    }

    /// Parent of supernode `snode` in the supernode elimination tree (`None` for roots or
    /// when supernodal metadata is inactive).
    #[inline]
    pub fn supernode_parent(&self, snode: usize) -> Option<usize> {
        let sn = self.supernodal_data()?;
        let p = *sn.parent.get(snode)?;
        (p != NONE).then_some(p)
    }

    #[inline]
    pub(crate) fn supernodal_data(&self) -> Option<&SupernodalSymbolic> {
        if self.use_supernodal {
            self.supernodal.as_deref()
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn supernodal_arc(&self) -> Option<&Arc<SupernodalSymbolic>> {
        if self.use_supernodal {
            self.supernodal.as_ref()
        } else {
            None
        }
    }

    fn snode_kernel_scratch_req<T: KernelScalar>(
        sn: &SupernodalSymbolic,
        exec: Executor<'_>,
    ) -> StackReq {
        let herk_req =
            gemmstone_kernels::herk_scratch_req::<T>(sn.max_upd_cols, sn.max_width, exec);
        let gemm_req = gemmstone_kernels::gemm_scratch_req::<T>(
            sn.max_panel_rows,
            sn.max_width,
            sn.max_upd_cols,
            exec,
        );
        let potrf_req = gemmstone_kernels::potrf::factor_scratch_req::<T>(sn.max_width, exec);
        let trsm_req = gemmstone_kernels::trsm_scratch_req::<T>(
            OpSide::Right,
            sn.max_offdiag_rows,
            sn.max_width,
            exec,
        );

        herk_req.or(gemm_req).or(potrf_req).or(trsm_req)
    }

    /// Exact transient scratch memory required by `SparseCholesky::factor` / `refactor`
    /// and `SparseLdlt::factor` / `refactor` (**zero heap allocations** in `refactor`).
    pub fn factor_scratch_req<T: KernelScalar>(&self, exec: Executor<'_>) -> StackReq {
        if self.n == 0 {
            return StackReq::EMPTY;
        }

        if let Some(sn) = self.supernodal_data() {
            let scale_req = StackReq::new_aligned::<T::Real>(self.n, LANE_ALIGN);
            let row_map_req = StackReq::new::<usize>(self.n);
            let rel_map_req = StackReq::new::<usize>(sn.max_panel_rows);
            let upd_req = StackReq::new_aligned::<T>(sn.max_upd_elems, LANE_ALIGN);
            let a1_scaled_req = StackReq::new_aligned::<T>(sn.max_upd_a1_elems, LANE_ALIGN);

            let kernel_seq = Self::snode_kernel_scratch_req::<T>(sn, Executor::Seq);
            let per_lane = row_map_req
                .and(rel_map_req)
                .and(upd_req)
                .and(a1_scaled_req)
                .and(kernel_seq);

            let body = if exec.lanes() > 1 {
                let kernel_par = Self::snode_kernel_scratch_req::<T>(sn, exec);
                let sep_req = row_map_req
                    .and(rel_map_req)
                    .and(upd_req)
                    .and(a1_scaled_req)
                    .and(kernel_par);
                exec.fission_scratch_req(per_lane).or(sep_req)
            } else {
                per_lane
            };

            return scale_req.and(body);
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

    pub(crate) fn supernodal_solve_tile_scratch_req<T: KernelScalar>(
        n: usize,
        sn: &SupernodalSymbolic,
        bcols: usize,
    ) -> StackReq {
        let work_req = StackReq::new_aligned::<T>(n.saturating_mul(bcols), LANE_ALIGN);
        let tmp_req =
            StackReq::new_aligned::<T>(sn.max_offdiag_rows.saturating_mul(bcols), LANE_ALIGN);
        let trsm_req = gemmstone_kernels::trsm_scratch_req::<T>(
            OpSide::Left,
            sn.max_width,
            bcols,
            Executor::Seq,
        );
        let gemm_req = if bcols > 1 {
            gemmstone_kernels::gemm_scratch_req::<T>(
                sn.max_offdiag_rows,
                sn.max_width,
                bcols,
                Executor::Seq,
            )
            .or(gemmstone_kernels::gemm_scratch_req::<T>(
                sn.max_width,
                sn.max_offdiag_rows,
                bcols,
                Executor::Seq,
            ))
        } else {
            StackReq::EMPTY
        };

        work_req.and(tmp_req).and(trsm_req.or(gemm_req))
    }

    /// Exact transient scratch memory required by `solve_in_place` / `solve_vec_in_place`.
    pub fn solve_scratch_req<T: KernelScalar>(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if self.n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        if let Some(sn) = self.supernodal_data() {
            let bcols = nrhs.min(SUPERNODAL_SOLVE_RHS_BLK);
            let per_lane = Self::supernodal_solve_tile_scratch_req::<T>(self.n, sn, bcols);

            if exec.lanes() > 1 && nrhs > SUPERNODAL_SOLVE_RHS_BLK {
                return exec.fission_scratch_req(per_lane);
            }

            return per_lane;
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

    /// Estimate persistent factor storage, peak dense front working set, and single-lane scratch
    /// memory in bytes for scalar type `T` prior to numeric factorization.
    pub fn memory_telemetry<T: KernelScalar>(&self) -> FrontMemoryTelemetry {
        if self.n == 0 {
            return FrontMemoryTelemetry::default();
        }

        let t_size = size_of::<T>();
        let r_size = size_of::<T::Real>();
        let i_size = size_of::<I>();
        let u_size = size_of::<usize>();
        let peak_scratch_bytes = self.factor_scratch_req::<T>(Executor::Seq).size_bytes();

        if let Some(sn) = self.supernodal_data() {
            let num_snodes = sn.num_supernodes();
            let panel_bytes = sn.total_panel_len().saturating_mul(t_size);
            let diag_bytes = self.n.saturating_mul(r_size);
            let meta_bytes = sn
                .rows
                .len()
                .saturating_add(num_snodes.saturating_add(1).saturating_mul(2))
                .saturating_mul(u_size);
            let estimated_factor_bytes = panel_bytes
                .saturating_add(diag_bytes)
                .saturating_add(meta_bytes);

            let mut max_panel_elems = 0usize;

            for s in 0..num_snodes {
                let elems = sn.val_ptrs[s + 1] - sn.val_ptrs[s];

                if elems > max_panel_elems {
                    max_panel_elems = elems;
                }
            }

            let peak_front_bytes = max_panel_elems
                .saturating_add(sn.max_upd_elems)
                .saturating_mul(t_size);
            let estimated_total_bytes = estimated_factor_bytes.saturating_add(peak_scratch_bytes);

            return FrontMemoryTelemetry {
                estimated_factor_bytes,
                peak_front_bytes,
                peak_scratch_bytes,
                estimated_total_bytes,
                num_supernodes: num_snodes,
                max_front_dim: sn.max_panel_rows,
            };
        }

        let l_nnz = self.l_nnz();
        let estimated_factor_bytes = l_nnz
            .saturating_mul(t_size)
            .saturating_add(self.n.saturating_mul(r_size))
            .saturating_add(l_nnz.saturating_mul(i_size))
            .saturating_add(self.n.saturating_add(1).saturating_mul(u_size));

        let mut max_col_len = 0usize;

        for j in 0..self.n {
            let col_len = (self.l_col_ptrs[j + 1] - self.l_col_ptrs[j]).saturating_add(1);

            if col_len > max_col_len {
                max_col_len = col_len;
            }
        }

        let peak_front_bytes = max_col_len.saturating_mul(t_size);
        let estimated_total_bytes = estimated_factor_bytes.saturating_add(peak_scratch_bytes);

        FrontMemoryTelemetry {
            estimated_factor_bytes,
            peak_front_bytes,
            peak_scratch_bytes,
            estimated_total_bytes,
            num_supernodes: self.num_supernodes,
            max_front_dim: max_col_len,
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
