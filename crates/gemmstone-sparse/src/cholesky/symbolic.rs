//! Stage 1 (`SymbolicCholesky::analyze`): symmetric `AMD` fill-reducing permutation,
//! elimination tree (`etree`) + post-ordering, pre-resolved input value gather map, and
//! exact CSC sparsity pattern of the lower triangular factor `L`.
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
/// CHOLMOD-style relaxed amalgamation width tiers (`nrelax = [4, 16, 48]`).
const RELAX_WIDTH_SMALL: usize = 4;
const RELAX_WIDTH_MED: usize = 16;
const RELAX_WIDTH_LARGE: usize = 48;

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
fn compute_permuted_etree_postorder<I: SparseIndex>(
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
fn compute_etree_from_b<I: SparseIndex>(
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
fn build_strict_lower_b<I: SparseIndex>(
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
fn compute_l_col_counts_gnp(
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
fn build_l_row_indices<I: SparseIndex>(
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
fn amalgamate_supernodes(n: usize, etree: &[usize], l_col_ptrs: &[usize]) -> (Vec<usize>, usize) {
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
fn build_supernodal_symbolic<I: SparseIndex>(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coo::Coo;

    fn reference_ldl_symbolic<I: SparseIndex>(
        n: usize,
        b_col_ptrs: &[usize],
        b_entries: &[PermutedUpperEntry<I>],
    ) -> (Vec<usize>, Vec<usize>) {
        let mut etree = vec![NONE; n];
        let mut flag = vec![NONE; n];
        let mut counts = vec![0usize; n];

        for k in 0..n {
            flag[k] = k;

            for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
                let mut i = entry.row.to_usize();

                while i < k && flag[i] != k {
                    if etree[i] == NONE {
                        etree[i] = k;
                    }

                    counts[i] += 1;
                    flag[i] = k;
                    i = etree[i];
                }
            }
        }

        (etree, counts)
    }

    #[test]
    fn gnp_column_counts_and_lazy_supernode_rows_match_reference_ldl_symbolic() {
        // 1. 2D 9-point grid + disconnected 5-node block tested across post-ordered and
        //    non-post-ordered orderings (`Amd`, `Natural`, `Rcm`, `NestedDissection`).
        let side = 16usize;
        let grid_n = side * side;
        let n = grid_n + 5;
        let mut coo = Coo::<f64, u32>::new(n, n);

        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                coo.push(u, u, 8.0);

                if c + 1 < side {
                    coo.push(u, u + 1, -1.0);
                    coo.push(u + 1, u, -1.0);
                }
                if r + 1 < side {
                    coo.push(u, u + side, -1.0);
                    coo.push(u + side, u, -1.0);
                }
                if r + 1 < side && c + 1 < side {
                    coo.push(u, u + side + 1, -0.2);
                    coo.push(u + side + 1, u, -0.2);
                }
            }
        }

        // Disconnected 5-node cycle component.
        for i in 0..5 {
            let u = grid_n + i;
            let v = grid_n + ((i + 1) % 5);
            coo.push(u, u, 4.0);
            coo.push(u, v, -0.5);
            coo.push(v, u, -0.5);
        }

        let (mat, _) = coo.compile_csc().unwrap();

        for ordering in [
            Ordering::Amd,
            Ordering::Natural,
            Ordering::Rcm,
            Ordering::NestedDissection,
        ] {
            let sym = SymbolicCholesky::analyze(
                mat.pattern(),
                CholeskyOptions { ordering },
                Executor::Seq,
                MemStack::new(&mut []),
            )
            .unwrap();

            let (ref_etree, ref_counts) =
                reference_ldl_symbolic(n, &sym.b_col_ptrs, &sym.b_entries);

            assert_eq!(sym.etree_raw(), ref_etree.as_slice(), "{ordering:?} etree");

            let got_counts: Vec<usize> = (0..n)
                .map(|j| sym.l_col_ptrs[j + 1] - sym.l_col_ptrs[j])
                .collect();
            assert_eq!(got_counts, ref_counts, "{ordering:?} l_col_counts");
            assert_eq!(sym.l_nnz(), ref_counts.iter().sum::<usize>());

            // Materialize lazy `l_row_indices` and verify every supernode's tail rows match
            // the last column's exact simplicial row list.
            let l_rows = sym.l_row_indices();
            assert_eq!(l_rows.len(), sym.l_nnz());

            if let Some(sn) = sym.supernodal_data() {
                for s in 0..sn.num_supernodes() {
                    let c0 = sn.col_ptrs[s];
                    let c1 = sn.col_ptrs[s + 1];
                    let w = c1 - c0;
                    let tail = &sn.rows[sn.row_ptrs[s] + w..sn.row_ptrs[s + 1]];
                    let ref_tail: Vec<usize> = l_rows[sym.l_col_ptrs[c1 - 1]..sym.l_col_ptrs[c1]]
                        .iter()
                        .map(|r| r.to_usize())
                        .collect();
                    assert_eq!(tail, ref_tail.as_slice(), "{ordering:?} snode {s} tail");
                }
            }

            // Lazy `etree_plan()` must also initialize cleanly on supernodal plans.
            assert!(!sym.etree_plan().nodes.is_empty());
        }

        // 2. Saddle-point zero-diagonal dual-partitioned pattern (`partition_dual == true`).
        let np = 12usize;
        let nd = 4usize;
        let nk = np + nd;
        let mut coo_kkt = Coo::<f64, u32>::new(nk, nk);

        for i in 0..np {
            coo_kkt.push(i, i, 4.0);
            if i + 1 < np {
                coo_kkt.push(i, i + 1, -1.0);
                coo_kkt.push(i + 1, i, -1.0);
            }
        }
        for d in 0..nd {
            let r = np + d;
            for offset in 0..3 {
                let p = (d * 3 + offset) % np;
                coo_kkt.push(r, p, 1.0);
                coo_kkt.push(p, r, 1.0);
            }
        }

        let (mat_kkt, _) = coo_kkt.compile_csc().unwrap();
        let sym_kkt = SymbolicCholesky::new(mat_kkt.pattern()).unwrap();
        let (ref_etree, ref_counts) =
            reference_ldl_symbolic(nk, &sym_kkt.b_col_ptrs, &sym_kkt.b_entries);
        let got_counts: Vec<usize> = (0..nk)
            .map(|j| sym_kkt.l_col_ptrs[j + 1] - sym_kkt.l_col_ptrs[j])
            .collect();

        assert!(sym_kkt.is_partitioned());
        assert_eq!(sym_kkt.etree_raw(), ref_etree.as_slice());
        assert_eq!(got_counts, ref_counts);
    }
}
