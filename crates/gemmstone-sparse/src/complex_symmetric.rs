//! Sparse complex-symmetric (`A = Aᵀ`, non-Hermitian) supernodal and Bunch–Kaufman `LDLᵀ` solver.
//!
//! Passive reciprocal RF networks (`.sp` / AC / harmonic-balance `Y`-matrices) and 3D-EM BEM/FEM
//! impedance matrices are **complex-symmetric** (`A = Aᵀ`, *not* Hermitian `A = Aᴴ`): imaginary
//! parts do not flip sign across the diagonal (`Y_ij = G_ij + j ω C_ij = Y_ji`).
//!
//! Storing only the lower triangular factor `L` and factoring `P A Pᵀ = L D Lᵀ` with complex
//! diagonal/block-diagonal `D` and **unconjugated** inner products, Schur updates, and triangular
//! solves cuts both factor storage and factorization FLOPs by roughly `2×` compared to general
//! unsymmetric complex `SparseLu`.
//!
//! ## Static Supernodal Fast Path vs. Dynamic Bunch–Kaufman `1 × 1` / `2 × 2` Pivoting
//! - [`SymbolicComplexSymmetric`] computes a symmetric fill-reducing ordering (`Ordering::Amd`,
//!   `Ordering::NestedDissection`, `Ordering::MultilevelNd`, `Ordering::Rcm`, or
//!   `Ordering::Natural`), elimination tree with
//!   post-ordering, exact lower-triangle CSC pattern of `L`, amalgamated supernodes, and
//!   pre-resolved input value gather maps so [`SparseComplexSymmetricLdlt::refactor`] needs zero
//!   symbolic rebuild across AC frequency sweeps.
//! - [`SparseComplexSymmetricLdlt`] first attempts the static BLAS-3 supernodal fast path (or
//!   simplicial fast path when supernodes are disabled or small), applying trailing Schur updates
//!   `A_t -= L_s1 D_ss L_s2ᵀ` via unconjugated `gemmstone_kernels::gemm_conj(..., Conj::No, ...,
//!   Conj::No, ...)`.
//! - If any static `1 × 1` pivot violates `|d_k| > pivot_threshold * col_scale` or
//!   `|d_k| > min_pivot_abs` (for instance on lossless resonant LC tanks, zero-diagonal ideal
//!   branches, or complex-symmetric cancellation), the solver cleanly switches to the dynamic
//!   sparse Bunch–Kaufman `1 × 1` / `2 × 2` complex-symmetric pivot engine with an explicit
//!   complex-symmetric `2 × 2` determinant guard (`|d_1 d_2 - e²| > τ max(|d_1|, |d_2|, |e|)²`).
//!
//! ## Lower-Triangle and Full-Symmetric Inputs
//! Both full symmetric compressed patterns (storing `A[i, j]` and `A[j, i]` with `A[i, j] ==
//! A[j, i]`, validated without conjugation) and single-triangle compressed patterns (lower-only or
//! upper-only) are accepted cleanly.
#![forbid(unsafe_code)]

use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::lu::ordering::{amd_order_raw, nested_dissection_order_raw, rcm_order_raw};
use crate::order::{MultilevelNdOptions, multilevel_nested_dissection_order_raw};
use gemmstone_core::{
    Accum, Arithmetic, Complex, Conj, ConjTrans, Diag, DirectWorkspace, ExecContext, Executor,
    Factorization, KernelPreference, KernelReal, KernelScalar, LANE_ALIGN, Magnitude, MatrixView,
    MatrixViewMut, MemBuffer, MemStack, OpSide, Preconditioner, Scratch, Side, SolveError,
    StackReq, StructureError, VectorView, VectorViewMut, checked_div_field,
};
use gemmstone_kernels::{
    GemmBackendPolicy, GemmDispatchOptions, gemm_conj_with_options, gemm_scratch_req,
    panel::axpy_contiguous, trsm, trsm_scratch_req,
};
use gemmstone_matrix::{Col, Mat};
use std::sync::Arc;

const NONE: usize = usize::MAX;

/// Maximum columns in one amalgamated supernode.
const MAX_SUPERNODE_WIDTH: usize = 64;
/// Deterministic fixed multi-RHS column tile width for BLAS-3 supernodal solves.
const SUPERNODAL_SOLVE_RHS_BLK: usize = 4;
/// Minimum matrix dimension for automatic supernodal dispatch.
const MIN_SUPERNODAL_DIM: usize = 16;
/// Minimum average supernode width for automatic supernodal dispatch.
const MIN_SUPERNODAL_AVG_WIDTH: f64 = 2.5;
/// Minimum columns per leaf subtree to fork a parallel supernode task.
const MIN_ETREE_PARALLEL_COLS: usize = 64;
/// Maximum binary fork depth for parallel supernode scheduling.
const MAX_ETREE_PARALLEL_DEPTH: usize = 6;
/// Relaxed amalgamation width tiers (`nrelax = [4, 16, 48]`).
const RELAX_WIDTH_SMALL: usize = 4;
const RELAX_WIDTH_MED: usize = 16;
const RELAX_WIDTH_LARGE: usize = 48;

/// Configuration options for [`SymbolicComplexSymmetric`] and [`SparseComplexSymmetricLdlt`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexSymmetricOptions {
    /// Fill-reducing symmetric permutation policy (`Ordering::Amd` by default).
    ///
    /// Supports `Ordering::Natural`, `Ordering::Amd`, `Ordering::Rcm`,
    /// `Ordering::NestedDissection`, and `Ordering::MultilevelNd`. Unsymmetric orderings
    /// (`Colamd`, `Markowitz`) fall back to `Ordering::Amd` on the symmetrized graph.
    pub ordering: Ordering,
    /// Relative stability threshold in `[0.0, 1.0]` (default `0.01`).
    ///
    /// During static supernodal/simplicial `1 × 1` factorization, any pivot failing
    /// `|d_k| > pivot_threshold * col_scale` triggers a clean fallback to dynamic sparse
    /// Bunch–Kaufman `1 × 1` / `2 × 2` complex-symmetric pivoting with threshold
    /// `((1 + sqrt(17)) / 8) * pivot_threshold`.
    pub pivot_threshold: f64,
    /// Nonnegative finite absolute pivot floor (default `0.0`).
    pub min_pivot_abs: f64,
    /// Enable the BLAS-3 supernodal fast path when supernode amalgamation exposes dense fronts
    /// (default `true`).
    pub use_supernodal: bool,
}

impl Default for ComplexSymmetricOptions {
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
            pivot_threshold: 0.01,
            min_pivot_abs: 0.0,
            use_supernodal: true,
        }
    }
}

impl ComplexSymmetricOptions {
    /// Return a copy with `ordering` updated.
    #[inline]
    pub fn with_ordering(mut self, ordering: Ordering) -> Self {
        self.ordering = ordering;
        self
    }

    /// Return a copy with `pivot_threshold` updated.
    #[inline]
    pub fn with_pivot_threshold(mut self, pivot_threshold: f64) -> Self {
        self.pivot_threshold = pivot_threshold;
        self
    }

    /// Return a copy with `min_pivot_abs` updated.
    #[inline]
    pub fn with_min_pivot_abs(mut self, min_pivot_abs: f64) -> Self {
        self.min_pivot_abs = min_pivot_abs;
        self
    }

    /// Return a copy with `use_supernodal` updated.
    #[inline]
    pub fn with_use_supernodal(mut self, use_supernodal: bool) -> Self {
        self.use_supernodal = use_supernodal;
        self
    }

    /// Validate all configuration fields before symbolic analysis or numeric factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `pivot_threshold` is non-finite or outside
    /// `[0.0, 1.0]`, or if `min_pivot_abs` is non-finite or negative.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.pivot_threshold.is_finite()
            || self.pivot_threshold < 0.0
            || self.pivot_threshold > 1.0
        {
            return Err(SolveError::InvalidOption {
                name: "pivot_threshold",
                requirement: "finite and in [0.0, 1.0]",
            });
        }

        if !self.min_pivot_abs.is_finite() || self.min_pivot_abs < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "min_pivot_abs",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }
}

/// Static binary fork-join task node over contiguous post-ordered supernode ranges.
#[derive(Clone, Copy, Debug)]
enum SnodeTask {
    Seq {
        s_start: usize,
        s_end: usize,
    },
    Fork {
        left: usize,
        right: usize,
        s_start: usize,
        s_mid: usize,
        s_sep: usize,
        s_end: usize,
    },
}

/// Precomputed static fork-join schedule for parallel supernodal factorization.
#[derive(Clone, Debug)]
struct SnodeParallelPlan {
    nodes: Vec<SnodeTask>,
}

impl SnodeParallelPlan {
    #[inline]
    fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(SnodeTask::Fork { .. }))
    }
}

/// Pre-resolved source entry mapping `B[row, col] = B[col, row] = A[perm[row], perm[col]]`
/// (`row <= col`) directly to `mat.values()[src_offset]` without conjugation.
#[derive(Clone, Copy, Debug)]
struct PermutedSymEntry<I: SparseIndex> {
    row: I,
    src_offset: usize,
    mirror_offset: usize,
}

/// Pre-resolved lower-triangle input scatter entry mapping `mat.values()` directly into a
/// supernode's dense lower-triangle column-major panel buffer without conjugation.
#[derive(Clone, Copy, Debug)]
struct LowerPanelEntry {
    panel_offset: usize,
    src_offset: usize,
    mirror_offset: usize,
}

/// Precomputed descendant-to-ancestor update descriptor for left-looking supernodal factorization.
#[derive(Clone, Copy, Debug)]
struct SupernodeUpdate {
    src_snode: usize,
    p_start: usize,
    p_end: usize,
}

/// Precomputed supernodal symbolic representation storing only lower-triangle panels.
#[derive(Clone, Debug)]
struct SupernodalSymbolic {
    col_ptrs: Vec<usize>,
    row_ptrs: Vec<usize>,
    rows: Vec<usize>,
    val_ptrs: Vec<usize>,
    lower_ptrs: Vec<usize>,
    lower_entries: Vec<LowerPanelEntry>,
    upd_ptrs: Vec<usize>,
    upd_entries: Vec<SupernodeUpdate>,
    max_width: usize,
    max_panel_rows: usize,
    max_offdiag_rows: usize,
    max_upd_cols: usize,
    max_upd_elems: usize,
    max_upd_a1_elems: usize,
    snode_plan: SnodeParallelPlan,
}

impl SupernodalSymbolic {
    #[inline]
    fn num_supernodes(&self) -> usize {
        self.col_ptrs.len().saturating_sub(1)
    }

    #[inline]
    fn total_panel_len(&self) -> usize {
        self.val_ptrs.last().copied().unwrap_or(0)
    }
}

/// Persistent symbolic factorization for sparse complex-symmetric (`A = Aᵀ`) `LDLᵀ`.
///
/// Captures the fill-reducing symmetric permutation, elimination tree, exact strict-lower CSC
/// pattern of `L`, amalgamated supernode metadata, and pre-resolved input value gather maps so
/// repeated numeric factorizations and AC frequency-sweep refactorizations perform zero symbolic
/// rebuild.
#[derive(Clone, Debug)]
pub struct SymbolicComplexSymmetric<I: SparseIndex = usize> {
    plan: Arc<()>,
    mirrors: Arc<[(usize, usize)]>,
    n: usize,
    nnz: usize,
    major: Major,
    pattern: CompressedPattern<I>,
    ordering: Ordering,
    perm: Arc<[usize]>,
    inv_perm: Arc<[usize]>,
    etree: Arc<[usize]>,
    b_col_ptrs: Arc<[usize]>,
    b_entries: Arc<[PermutedSymEntry<I>]>,
    l_col_ptrs: Arc<[usize]>,
    l_row_indices: Arc<[I]>,
    num_supernodes: usize,
    max_supernode_width: usize,
    avg_supernode_width: f64,
    use_supernodal: bool,
    supernodal: Option<Arc<SupernodalSymbolic>>,
}

impl<I: SparseIndex> SymbolicComplexSymmetric<I> {
    /// Analyze a square symmetric CSC or CSR pattern using [`ComplexSymmetricOptions::default()`].
    ///
    /// Accepts either a full symmetric pattern or a single-triangle (lower-only or upper-only)
    /// pattern.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, [`SolveError::NotHermitian`]
    /// if a mixed-triangle pattern is structurally asymmetric, or [`SolveError::Structure`]
    /// wrapping [`StructureError::IndexOverflow`] if factor index counts overflow `I`.
    pub fn new(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        Self::analyze(
            pattern,
            ComplexSymmetricOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
    }

    /// Scratch memory required for [`Self::analyze`].
    #[inline]
    pub fn analyze_scratch_req(_n: usize, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Analyze a square symmetric CSC or CSR pattern using `options`.
    ///
    /// Accepts both full symmetric patterns (storing both triangles) and single-triangle
    /// (lower-triangle-only or upper-triangle-only) patterns. Structurally asymmetric
    /// mixed-triangle patterns are rejected with [`SolveError::NotHermitian`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`]
    /// if `options` is invalid, [`SolveError::NonSquare`] if `pattern` is not square,
    /// [`SolveError::NotHermitian`] if a mixed-triangle pattern is structurally asymmetric, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] on index overflow.
    pub fn analyze<'s>(
        pattern: &CompressedPattern<I>,
        options: ComplexSymmetricOptions,
        exec: Executor<'_>,
        _scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        let major = pattern.major();
        let n = pattern.nrows();
        let ptrs = pattern.ptrs();
        let indices = pattern.indices();
        let nnz = indices.len();

        let ordering = match options.ordering {
            Ordering::Colamd | Ordering::Markowitz => Ordering::Amd,
            other => other,
        };

        if n == 0 {
            return Ok(Self {
                plan: Arc::new(()),
                mirrors: Vec::new().into(),
                n: 0,
                nnz: 0,
                major,
                pattern: pattern.clone(),
                ordering,
                perm: Vec::new().into(),
                inv_perm: Vec::new().into(),
                etree: Vec::new().into(),
                b_col_ptrs: vec![0].into(),
                b_entries: Vec::new().into(),
                l_col_ptrs: vec![0].into(),
                l_row_indices: Vec::new().into(),
                num_supernodes: 0,
                max_supernode_width: 0,
                avg_supernode_width: 0.0,
                use_supernodal: false,
                supernodal: None,
            });
        }

        // Identify structurally present vs omitted diagonals so missing-diagonal constraint rows
        // are ordered behind primal rows when using fill-reducing orderings.
        let mut is_primal = vec![false; n];
        let mut primal_count = 0usize;

        for (lane, slot) in is_primal.iter_mut().enumerate() {
            if lane.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();
            let target = I::try_from_usize(lane).ok_or(StructureError::IndexOverflow)?;

            if indices[start..end].binary_search(&target).is_ok() {
                *slot = true;
                primal_count += 1;
            }
        }

        let mut perm = match ordering {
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
            Ordering::MultilevelNd => {
                let raw = multilevel_nested_dissection_order_raw(
                    n,
                    ptrs,
                    indices,
                    MultilevelNdOptions::default(),
                    exec,
                );

                if primal_count == n || primal_count == 0 {
                    raw
                } else {
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
        };

        // Post-order the elimination tree for AMD and Nested Dissection so every subtree of `L`
        // occupies contiguous columns, maximizing supernode amalgamation and cache locality.
        if matches!(
            ordering,
            Ordering::Amd | Ordering::NestedDissection | Ordering::MultilevelNd
        ) && (primal_count == n || primal_count == 0)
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

        // Build permuted symmetric upper-triangle gather structure `B[i, k] = A[perm[i], perm[k]]`
        // (`i <= k`) with no conjugation flags (complex-symmetric: `A[r, c] == A[c, r]`).
        let mut strict_upper_nnz = 0usize;
        let mut strict_lower_nnz = 0usize;
        let mut col_lists: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];

        for lane in 0..n {
            if lane.is_multiple_of(128) {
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
                    col_lists[pk].push((pi, pos));
                } else {
                    col_lists[pi].push((pk, pos));
                }
            }
        }

        if strict_upper_nnz > 0 && strict_lower_nnz > 0 && strict_upper_nnz != strict_lower_nnz {
            return Err(SolveError::NotHermitian);
        }

        let mut mirrors = Vec::new();
        let mut b_col_ptrs = Vec::with_capacity(n + 1);
        let mut b_entries: Vec<PermutedSymEntry<I>> = Vec::new();
        b_col_ptrs.push(0);

        for col_items in &mut col_lists {
            col_items.sort_unstable_by_key(|&(row, pos)| (row, pos));
            let mut last_entry: Option<(usize, usize, usize)> = None;

            for &(row, src_offset) in col_items.iter() {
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
                b_entries.push(PermutedSymEntry {
                    row: row_i,
                    src_offset,
                    mirror_offset: NONE,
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

        // Compute elimination tree `etree` and exact lower-triangle column counts of `L`.
        let mut etree = vec![NONE; n];
        let mut flag = vec![NONE; n];
        let mut l_col_counts = vec![0usize; n];

        for k in 0..n {
            if k.is_multiple_of(128) {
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

        // Populate strictly-ascending CSC row indices of strict-lower `L`.
        let mut l_row_indices = vec![I::zero(); total_l_nnz];
        let mut cursor = l_col_ptrs[..n].to_vec();
        let mut reach_tmp = vec![0usize; n];
        let mut s_stack = vec![0usize; n];
        flag.fill(NONE);

        for k in 0..n {
            if k.is_multiple_of(128) {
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

        // Amalgamate supernodes over the elimination tree and build lower-panel metadata when
        // enabled and justified by front density.
        let (snode_col_ptrs, max_supernode_width) = amalgamate_supernodes(n, &etree, &l_col_ptrs);
        let num_supernodes = snode_col_ptrs.len().saturating_sub(1);
        let avg_supernode_width = if num_supernodes > 0 {
            (n as f64) / (num_supernodes as f64)
        } else {
            0.0
        };

        let use_supernodal = options.use_supernodal
            && n >= MIN_SUPERNODAL_DIM
            && avg_supernode_width >= MIN_SUPERNODAL_AVG_WIDTH;

        let supernodal = if use_supernodal {
            Some(Arc::new(build_supernodal_symbolic(
                n,
                &etree,
                &b_col_ptrs,
                &b_entries,
                &l_col_ptrs,
                &l_row_indices,
                snode_col_ptrs,
                max_supernode_width,
            )?))
        } else {
            None
        };

        Ok(Self {
            plan: Arc::new(()),
            mirrors: mirrors.into(),
            n,
            nnz,
            major,
            pattern: pattern.clone(),
            ordering,
            perm: perm.into(),
            inv_perm: inv_perm.into(),
            etree: etree.into(),
            b_col_ptrs: b_col_ptrs.into(),
            b_entries: b_entries.into(),
            l_col_ptrs: l_col_ptrs.into(),
            l_row_indices: l_row_indices.into(),
            num_supernodes,
            max_supernode_width,
            avg_supernode_width,
            use_supernodal,
            supernodal,
        })
    }

    /// Order `n` of the square matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Number of stored structural nonzeros in the analyzed input pattern.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Number of strict lower-triangular nonzeros in the static factor `L` (excluding the unit
    /// diagonal).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.l_row_indices.len()
    }

    /// Number of amalgamated supernodes over the elimination tree (`0` when `dim() == 0`).
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.num_supernodes
    }

    /// Average number of columns per amalgamated supernode (`0.0` when `dim() == 0`).
    #[inline]
    pub fn avg_supernode_width(&self) -> f64 {
        self.avg_supernode_width
    }

    /// Width of the widest amalgamated supernode (`0` when `dim() == 0`).
    #[inline]
    pub fn max_supernode_width(&self) -> usize {
        self.max_supernode_width
    }

    /// Whether the symbolic analysis prepared dense BLAS-3 supernode panels.
    #[inline]
    pub fn uses_supernodal(&self) -> bool {
        self.use_supernodal && self.supernodal.is_some()
    }

    /// Effective fill-reducing ordering used during analysis.
    #[inline]
    pub fn ordering(&self) -> Ordering {
        self.ordering
    }

    /// Underlying analyzed sparsity pattern.
    #[inline]
    pub fn pattern(&self) -> &CompressedPattern<I> {
        &self.pattern
    }

    /// Symmetric fill-reducing permutation (`perm()[k]` is the original vertex at step `k`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse symmetric permutation (`inv_perm()[orig]` is the eliminated step `k`).
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// Elimination tree parent array (`usize::MAX` denotes a root).
    #[inline]
    pub fn etree_raw(&self) -> &[usize] {
        &self.etree
    }

    /// CSC column pointers (`len == dim() + 1`) of strict lower-triangular `L`.
    #[inline]
    pub fn l_col_ptrs(&self) -> &[usize] {
        &self.l_col_ptrs
    }

    /// CSC row indices of strict lower-triangular `L`.
    #[inline]
    pub fn l_row_indices(&self) -> &[I] {
        &self.l_row_indices
    }

    /// Total dense lower-panel storage elements across all supernodes (`0` when simplicial).
    #[inline]
    pub fn supernode_panel_len(&self) -> usize {
        self.supernodal
            .as_deref()
            .map_or(0, SupernodalSymbolic::total_panel_len)
    }

    #[inline]
    fn supernodal_data(&self) -> Option<&SupernodalSymbolic> {
        if self.use_supernodal {
            self.supernodal.as_deref()
        } else {
            None
        }
    }

    fn snode_kernel_scratch_req<R: KernelReal>(
        sn: &SupernodalSymbolic,
        exec: Executor<'_>,
    ) -> StackReq {
        let gemm_req =
            gemm_scratch_req::<Complex<R>>(sn.max_panel_rows, sn.max_width, sn.max_upd_cols, exec);
        let trsm_req =
            trsm_scratch_req::<Complex<R>>(OpSide::Right, sn.max_offdiag_rows, sn.max_width, exec);

        gemm_req.or(trsm_req)
    }

    /// Transient scratch memory required by [`SparseComplexSymmetricLdlt::factor`] and
    /// [`SparseComplexSymmetricLdlt::refactor`].
    pub fn factor_scratch_req<R: KernelReal>(&self, exec: Executor<'_>) -> StackReq {
        if self.n == 0 {
            return StackReq::EMPTY;
        }

        let y_req = StackReq::new_aligned::<Complex<R>>(self.n, LANE_ALIGN);
        let scale_req = StackReq::new_aligned::<R>(self.n, LANE_ALIGN);
        let idx_req = StackReq::new::<usize>(self.n);
        let simp_req = y_req
            .and(scale_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req);

        let Some(sn) = self.supernodal_data() else {
            return simp_req;
        };

        let rel_map_req = StackReq::new::<usize>(sn.max_panel_rows);
        let upd_req = StackReq::new_aligned::<Complex<R>>(sn.max_upd_elems, LANE_ALIGN);
        let a1_scaled_req = StackReq::new_aligned::<Complex<R>>(sn.max_upd_a1_elems, LANE_ALIGN);

        let kernel_seq = Self::snode_kernel_scratch_req::<R>(sn, Executor::Seq);
        let per_lane = rel_map_req.and(upd_req).and(a1_scaled_req).and(kernel_seq);

        let body = if exec.lanes() > 1 {
            let kernel_par = Self::snode_kernel_scratch_req::<R>(sn, exec);
            let sep_req = rel_map_req.and(upd_req).and(a1_scaled_req).and(kernel_par);
            exec.fission_scratch_req(per_lane).or(sep_req)
        } else {
            per_lane
        };

        scale_req.and(body).or(simp_req)
    }

    /// Transient scratch memory required by [`SparseComplexSymmetricLdlt::refactor`].
    #[inline]
    pub fn refactor_scratch_req<R: KernelReal>(&self, exec: Executor<'_>) -> StackReq {
        self.factor_scratch_req::<R>(exec)
    }

    fn supernodal_solve_tile_scratch_req<R: KernelReal>(
        n: usize,
        sn: &SupernodalSymbolic,
        bcols: usize,
    ) -> StackReq {
        let work_req = StackReq::new_aligned::<Complex<R>>(n.saturating_mul(bcols), LANE_ALIGN);
        let tmp_req = StackReq::new_aligned::<Complex<R>>(
            sn.max_offdiag_rows.saturating_mul(bcols),
            LANE_ALIGN,
        );
        let trsm_req =
            trsm_scratch_req::<Complex<R>>(OpSide::Left, sn.max_width, bcols, Executor::Seq);
        let gemm_req = if bcols > 1 {
            gemm_scratch_req::<Complex<R>>(sn.max_offdiag_rows, sn.max_width, bcols, Executor::Seq)
                .or(gemm_scratch_req::<Complex<R>>(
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

    /// Transient scratch memory required by [`SparseComplexSymmetricLdlt::solve_in_place`] and
    /// [`SparseComplexSymmetricLdlt::solve_vec_in_place`].
    pub fn solve_scratch_req<R: KernelReal>(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if self.n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let lanes = if nrhs > 1 {
            exec.lanes().clamp(1, 8)
        } else {
            1
        };
        let blk = nrhs.min(16 * lanes);
        let simp_req = StackReq::new_aligned::<Complex<R>>(self.n.saturating_mul(blk), LANE_ALIGN);

        let Some(sn) = self.supernodal_data() else {
            return simp_req;
        };

        let bcols = nrhs.min(SUPERNODAL_SOLVE_RHS_BLK);
        let per_lane = Self::supernodal_solve_tile_scratch_req::<R>(self.n, sn, bcols);

        let snode_req = if exec.lanes() > 1 && nrhs > SUPERNODAL_SOLVE_RHS_BLK {
            exec.fission_scratch_req(per_lane)
        } else {
            per_lane
        };

        snode_req.or(simp_req)
    }
}

/// Dynamic sparse Bunch–Kaufman `P A Pᵀ = L D Lᵀ` complex-symmetric factor with `1 × 1` and
/// `2 × 2` complex-symmetric diagonal blocks.
#[derive(Clone, Debug)]
struct DynamicBkComplexSymFactor<R: KernelReal> {
    perm: Vec<usize>,
    l_col_ptrs: Vec<usize>,
    l_row_indices: Vec<usize>,
    l_values: Vec<Complex<R>>,
    d: Vec<Complex<R>>,
    d_off: Vec<Complex<R>>,
    pivot_size: Vec<u8>,
    num_2x2: usize,
}

/// Direct sparse complex-symmetric (`A = Aᵀ`, non-Hermitian) `P A Pᵀ = L D Lᵀ` factorization.
///
/// Stores only the lower-triangular factor `L` and complex diagonal/block-diagonal `D` (`1 × 1`
/// and `2 × 2` complex-symmetric blocks), automatically choosing between the BLAS-3 supernodal
/// fast path, the simplicial fast path, and the dynamic sparse Bunch–Kaufman complex-symmetric
/// pivot engine.
#[derive(Clone, Debug)]
pub struct SparseComplexSymmetricLdlt<R: KernelReal, I: SparseIndex = usize> {
    symbolic: SymbolicComplexSymmetric<I>,
    valid: bool,
    active_supernodal: bool,
    d: Vec<Complex<R>>,
    l_values: Vec<Complex<R>>,
    snode_vals: Vec<Complex<R>>,
    bk: Option<DynamicBkComplexSymFactor<R>>,
}

impl<R: KernelReal, I: SparseIndex> SparseComplexSymmetricLdlt<R, I> {
    /// Analyze and factor a square complex-symmetric matrix with default options.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicComplexSymmetric::new`] and [`Self::factor`].
    pub fn new(mat: CompressedView<'_, Complex<R>, I>) -> Result<Self, SolveError> {
        let options = ComplexSymmetricOptions::default();
        let symbolic = SymbolicComplexSymmetric::analyze(
            &mat.to_pattern(),
            options,
            Executor::Seq,
            MemStack::new(&mut []),
        )?;
        let mut scratch = MemBuffer::new(symbolic.factor_scratch_req::<R>(Executor::Seq));

        Self::factor(mat, &symbolic, options, Executor::Seq, &mut scratch)
    }

    /// Factor a complex-symmetric matrix (`A = Aᵀ`) against an existing [`SymbolicComplexSymmetric`]
    /// plan.
    ///
    /// Accepts either a full symmetric CSC/CSR matrix (verifying `A[i, j] == A[j, i]` without
    /// conjugation) or a lower-triangle-only / upper-triangle-only compressed matrix matching
    /// `symbolic`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`]
    /// if `options` fails validation, [`SolveError::NonSquare`], [`SolveError::DimensionMismatch`],
    /// or [`SolveError::SymbolicMismatch`] if `mat` does not match `symbolic`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::NotHermitian`] if symmetric mirror
    /// entries disagree (`A[i, j] != A[j, i]`), [`SolveError::Numeric`] wrapping
    /// [`gemmstone_core::NumericError::Singular`] if the matrix is singular, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn factor<'s>(
        mat: CompressedView<'_, Complex<R>, I>,
        symbolic: &SymbolicComplexSymmetric<I>,
        options: ComplexSymmetricOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;
        validate_input(mat, symbolic)?;

        let want_supernodal = options.use_supernodal && symbolic.uses_supernodal();

        let mut factor = Self {
            symbolic: symbolic.clone(),
            valid: false,
            active_supernodal: false,
            d: vec![Complex::<R>::ZERO; symbolic.dim()],
            l_values: if want_supernodal {
                Vec::new()
            } else {
                vec![Complex::<R>::ZERO; symbolic.nnz_l()]
            },
            snode_vals: if want_supernodal {
                vec![Complex::<R>::ZERO; symbolic.supernode_panel_len()]
            } else {
                Vec::new()
            },
            bk: None,
        };

        factor.refactor(mat, symbolic, options, exec, scratch)?;

        Ok(factor)
    }

    /// Recompute numeric complex-symmetric `L D Lᵀ` factors in place for an updated matrix sharing
    /// `symbolic`'s sparsity pattern (e.g., across AC frequency sweeps `ω₁, ω₂, …`), reusing
    /// factor buffers without rebuilding symbolic analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`]
    /// if `options` fails validation, [`SolveError::SymbolicMismatch`] if `symbolic` differs from
    /// the plan used to construct this factor or `mat` does not match `symbolic`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::NotHermitian`] if symmetric mirror
    /// entries disagree (`A[i, j] != A[j, i]`), [`SolveError::Numeric`] wrapping
    /// [`gemmstone_core::NumericError::Singular`] if the matrix is singular, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn refactor<'s>(
        &mut self,
        mat: CompressedView<'_, Complex<R>, I>,
        symbolic: &SymbolicComplexSymmetric<I>,
        options: ComplexSymmetricOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        if !Arc::ptr_eq(&self.symbolic.plan, &symbolic.plan) {
            return Err(SolveError::SymbolicMismatch);
        }

        validate_input(mat, symbolic)?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(symbolic.factor_scratch_req::<R>(exec))?;
        let n = symbolic.dim();

        if n == 0 {
            self.valid = true;
            self.active_supernodal = false;
            self.bk = None;
            return Ok(());
        }

        let vals = mat.values();
        let mut max_entry_abs = R::ZERO;

        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let a = v.abs();

            if a > max_entry_abs {
                max_entry_abs = a;
            }
        }

        let min_piv = R::from_f64(options.min_pivot_abs);

        if max_entry_abs == R::ZERO || max_entry_abs <= min_piv {
            self.valid = false;
            return Err(SolveError::singular(symbolic.perm()[0]));
        }

        let pivot_threshold = R::from_f64(options.pivot_threshold);
        let tiny_pivot_tol = R::EPSILON * R::from_f64(1e4);
        let sing_mult = if R::IS_F32 {
            R::from_f64(16.0)
        } else {
            R::from_f64(64.0)
        };
        let sing_eps = R::EPSILON * sing_mult;

        self.valid = false;
        self.active_supernodal = false;
        self.bk = None;

        if options.use_supernodal
            && let Some(sn) = symbolic.supernodal_data()
        {
            let needed = sn.total_panel_len();

            if self.snode_vals.len() != needed {
                self.snode_vals.resize(needed, Complex::<R>::ZERO);
            }

            let (mut local_a_scale, stack) =
                stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);
            compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

            let ctx = SnodeFactorCtx {
                vals,
                symbolic,
                sn,
                local_a_scale: &local_a_scale,
                max_entry_abs,
                pivot_threshold,
                min_piv,
                tiny_pivot_tol,
                sing_eps,
            };

            let static_ok = if exec.lanes() > 1 && sn.snode_plan.has_parallelism() {
                factor_snode_csym_node(
                    0,
                    0,
                    0,
                    &ctx,
                    &mut self.d,
                    &mut self.snode_vals,
                    exec,
                    stack,
                )?
            } else {
                factor_snode_csym_range(
                    0,
                    sn.num_supernodes(),
                    0,
                    &ctx,
                    &mut self.d,
                    &mut self.snode_vals,
                    exec,
                    true,
                    stack,
                )?
            };

            if !static_ok {
                let bk = factor_sparse_complex_symmetric_bk(vals, symbolic, options, exec)?;
                self.bk = Some(bk);
                self.valid = true;
                return Ok(());
            }

            self.active_supernodal = true;
            self.valid = true;
            return Ok(());
        }

        // Static simplicial complex-symmetric LDL^T fast path with automatic BK fallback.
        if self.l_values.len() != symbolic.nnz_l() {
            self.l_values.resize(symbolic.nnz_l(), Complex::<R>::ZERO);
        }

        let (mut y, stack) =
            stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);
        let (mut local_a_scale, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

        let inv_sqrt_eps = KernelScalar::div_fast(R::ONE, R::EPSILON.sqrt());
        let growth_cap = inv_sqrt_eps;
        let mut needs_bk = false;

        'static_path: for k in 0..n {
            if k.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let mut b_kk = Complex::<R>::ZERO;

            for entry in b_slice {
                let row = entry.row.to_usize();
                let v = gather_sym_value(vals, entry);

                if row == k {
                    b_kk = v;
                } else {
                    y[row] = v;
                }
            }

            let top = ereach_row(
                k,
                b_slice,
                &symbolic.etree,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            let mut d_k = b_kk;
            let mut schur_scale = local_a_scale[k];

            for &j in &s_stack[top..n] {
                let wj = y[j];
                y[j] = Complex::<R>::ZERO;

                let neg_wj = -wj;
                let col_end = col_cursor[j];

                for pos in symbolic.l_col_ptrs[j]..col_end {
                    let i = symbolic.l_row_indices[pos].to_usize();
                    y[i] = Arithmetic::mul_add(self.l_values[pos], neg_wj, y[i]);
                }

                let dj = self.d[j];
                let dj_abs = dj.abs();
                let wj_abs = wj.abs();

                if pivot_threshold > R::ZERO && dj_abs <= pivot_threshold * wj_abs {
                    needs_bk = true;
                    break 'static_path;
                }

                // Unconjugated quotient: L_{k, j} = w_j / d_j.
                let l_kj = KernelScalar::div_fast(wj, dj);

                if !l_kj.is_finite() || l_kj.abs() > growth_cap {
                    needs_bk = true;
                    break 'static_path;
                }

                self.l_values[col_end] = l_kj;
                col_cursor[j] = col_end + 1;

                // Unconjugated complex-symmetric Schur update: d_k -= L_{k, j} * d_j * L_{k, j}.
                let upd = KernelScalar::mul_fast(l_kj, wj);
                let upd_abs = upd.abs();

                if upd_abs > schur_scale {
                    schur_scale = upd_abs;
                }

                d_k -= upd;

                if !d_k.is_finite() {
                    needs_bk = true;
                    break 'static_path;
                }
            }

            let d_abs = d_k.abs();
            let has_lower_coupling = symbolic.l_col_ptrs[k + 1] > symbolic.l_col_ptrs[k];
            let unstable_1x1 = !d_abs.is_finite()
                || d_abs == R::ZERO
                || d_abs <= min_piv
                || d_abs <= sing_eps * schur_scale
                || (has_lower_coupling && d_abs <= tiny_pivot_tol * schur_scale.max(max_entry_abs));

            if unstable_1x1 {
                needs_bk = true;
                break 'static_path;
            }

            self.d[k] = d_k;
        }

        if needs_bk {
            let bk = factor_sparse_complex_symmetric_bk(vals, symbolic, options, exec)?;
            self.bk = Some(bk);
            self.valid = true;
            return Ok(());
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.valid = true;

        Ok(())
    }

    /// Transfer these factor buffers into a reusable [`SparseComplexSymmetricLdltWorkspace`]
    /// without copying them.
    pub fn into_workspace(
        self,
        options: ComplexSymmetricOptions,
    ) -> SparseComplexSymmetricLdltWorkspace<R, I> {
        SparseComplexSymmetricLdltWorkspace {
            symbolic: self.symbolic.clone(),
            options,
            storage: Some(self),
        }
    }

    /// Borrow the underlying symbolic plan.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicComplexSymmetric<I> {
        &self.symbolic
    }

    /// Whether this factorization is currently valid (false after a failed refactor until a
    /// subsequent successful refactor).
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Order `n` of the factored system.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Number of strict lower-triangular nonzeros stored in `L` (`0` when invalid).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        if !self.valid {
            return 0;
        }

        match &self.bk {
            Some(bk) => bk.l_values.len(),
            None => self.symbolic.nnz_l(),
        }
    }

    /// Total number of scalar entries allocated in the active lower factor storage
    /// (`snode_vals.len()` when supernodal, `l_values.len()` when simplicial or Bunch–Kaufman).
    #[inline]
    pub fn stored_l_len(&self) -> usize {
        if !self.valid {
            return 0;
        }

        if let Some(bk) = &self.bk {
            bk.l_values.len()
        } else if self.active_supernodal {
            self.snode_vals.len()
        } else {
            self.l_values.len()
        }
    }

    /// Whether the active factorization used the BLAS-3 supernodal fast path without dynamic
    /// Bunch–Kaufman fallback.
    #[inline]
    pub fn uses_supernodal(&self) -> bool {
        self.valid && self.bk.is_none() && self.active_supernodal
    }

    /// Whether the active factorization used any `2 × 2` complex-symmetric Bunch–Kaufman pivots.
    #[inline]
    pub fn has_2x2_pivots(&self) -> bool {
        self.valid && self.bk.as_ref().is_some_and(|bk| bk.num_2x2 > 0)
    }

    /// Number of `2 × 2` complex-symmetric diagonal pivot blocks in the active factorization.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        if !self.valid {
            return 0;
        }

        self.bk.as_ref().map_or(0, |bk| bk.num_2x2)
    }

    /// Complex diagonal entries of `D` in pivot order (`&[]` when invalid).
    ///
    /// When [`Self::num_2x2_pivots`] is nonzero, entries `d()[k]` and `d()[k + 1]` correspond to
    /// the diagonal entries of the `2 × 2` complex-symmetric pivot block at `(k, k + 1)`.
    #[inline]
    pub fn d(&self) -> &[Complex<R>] {
        if !self.valid {
            return &[];
        }

        match &self.bk {
            Some(bk) => &bk.d,
            None => &self.d,
        }
    }

    /// Solve `A * X = rhs`, allocating the output matrix and temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output matrix fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve(&self, rhs: MatrixView<'_, Complex<R>>) -> Result<Mat<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve(self, rhs)
    }

    /// Solve `op(A) * X = rhs`, allocating the output matrix and temporary scratch.
    ///
    /// Because `A = Aᵀ`:
    /// - `ConjTrans::NoTrans` and `ConjTrans::Trans` solve `A X = rhs` directly via
    ///   `Pᵀ L⁻ᵀ D⁻¹ L⁻¹ P rhs` (unconjugated).
    /// - `ConjTrans::ConjTrans` solves `Aᴴ X = conj(A) X = rhs` via zero-allocation in-place
    ///   conjugation `X = conj(A⁻¹ conj(rhs))`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output matrix fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_trans(
        &self,
        rhs: MatrixView<'_, Complex<R>>,
        mode: ConjTrans,
    ) -> Result<Mat<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_trans(self, mode, rhs)
    }

    /// Solve `Aᴴ * X = rhs`, allocating the output matrix and temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns the same error variants as [`Self::solve_trans`].
    pub fn solve_conj_trans(
        &self,
        rhs: MatrixView<'_, Complex<R>>,
    ) -> Result<Mat<Complex<R>>, SolveError> {
        self.solve_trans(rhs, ConjTrans::ConjTrans)
    }

    /// Solve `A * x = rhs` for a single vector, allocating the output vector and temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output vector fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Col<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_vec(self, rhs)
    }

    /// Solve `op(A) * x = rhs` for a single vector, allocating the output vector and temporary
    /// scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output vector fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec_trans(
        &self,
        rhs: VectorView<'_, Complex<R>>,
        mode: ConjTrans,
    ) -> Result<Col<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_vec_trans(self, mode, rhs)
    }

    /// Solve `Aᴴ * x = rhs` for a single vector, allocating the output vector and temporary
    /// scratch.
    ///
    /// # Errors
    ///
    /// Returns the same error variants as [`Self::solve_vec_trans`].
    pub fn solve_vec_conj_trans(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Col<Complex<R>>, SolveError> {
        self.solve_vec_trans(rhs, ConjTrans::ConjTrans)
    }

    /// Solve `op(A) * X = rhs` in place with checked scratch and zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`]
    /// on numeric overflow.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs, mode, exec, scratch.into())
    }

    /// Solve `op(A) * x = rhs` in place for a single vector with checked scratch and zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`]
    /// on numeric overflow.
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_vec_with_scratch(rhs, mode, exec, scratch.into())
    }

    fn solve_direct_in_place(
        &self,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        let nrhs = rhs.ncols();

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        if let Some(bk) = &self.bk {
            return solve_bk_in_place(bk, n, rhs, exec, stack);
        }

        if self.active_supernodal
            && let Some(sn) = self.symbolic.supernodal_data()
        {
            return solve_supernodal_in_place(
                &self.symbolic,
                sn,
                &self.snode_vals,
                &self.d,
                rhs,
                exec,
                stack,
            );
        }

        // Parallelize multi-RHS column batches across lanes when scratch permits.
        if nrhs >= 2
            && exec.lanes() > 1
            && stack.can_hold(StackReq::new_aligned::<Complex<R>>(
                n.saturating_mul(2),
                LANE_ALIGN,
            ))
        {
            let mid = nrhs / 2;

            if let Ok((left_rhs, right_rhs)) = rhs.reborrow().split_at_columns(mid) {
                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| self.solve_direct_in_place(left_rhs, el, sl),
                    |er, sr| self.solve_direct_in_place(right_rhs, er, sr),
                );
                res_l?;
                res_r?;
                return Ok(());
            }
        }

        let perm = self.symbolic.perm();
        let l_ptrs = self.symbolic.l_col_ptrs();
        let l_rows = self.symbolic.l_row_indices();

        let blk = nrhs.min(16);

        if blk > 1 && stack.can_hold(StackReq::new_aligned::<Complex<R>>(n * blk, LANE_ALIGN)) {
            let (mut work, _) =
                stack.make_aligned_with::<Complex<R>>(n * blk, LANE_ALIGN, |_| Complex::<R>::ZERO);

            for col0 in (0..nrhs).step_by(blk) {
                exec.check_cancelled()?;
                let bcols = blk.min(nrhs - col0);

                for (k, &orig) in perm.iter().enumerate() {
                    let dst = &mut work[k * bcols..(k + 1) * bcols];

                    for c in 0..bcols {
                        dst[c] = rhs[(orig, col0 + c)];
                    }
                }

                // 1. Forward solve: L * Z = P * B.
                for j in 0..n {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &head[j * bcols..(j + 1) * bcols];

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[off..off + bcols];

                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = Arithmetic::mul_add(neg_lij, zj, *dst);
                        }
                    }
                }

                // 2. Complex diagonal solve: D * Y = Z.
                for j in 0..n {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let dj = self.d[j];

                    for v in &mut work[j * bcols..(j + 1) * bcols] {
                        *v = checked_div_field(*v, dj)?;
                    }
                }

                // 3. Unconjugated backward solve: Lᵀ * U = Y.
                for j in (0..n).rev() {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &tail[off..off + bcols];

                        for (dst, &ui) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = Arithmetic::mul_add(neg_lij, ui, *dst);

                            if !dst.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }

                for (k, &orig) in perm.iter().enumerate() {
                    let src = &work[k * bcols..(k + 1) * bcols];

                    for c in 0..bcols {
                        rhs[(orig, col0 + c)] = src[c];
                    }
                }
            }

            return Ok(());
        }

        let (mut work, _) =
            stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);

        for col in 0..nrhs {
            exec.check_cancelled()?;

            for (k, &orig) in perm.iter().enumerate() {
                work[k] = rhs[(orig, col)];
            }

            // 1. Forward solve: L * z = P * b.
            for j in 0..n {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                let zj = work[j];

                if zj != Complex::<R>::ZERO {
                    let neg_zj = -zj;

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        work[i] = Arithmetic::mul_add(self.l_values[pos], neg_zj, work[i]);
                    }
                }
            }

            // 2. Complex diagonal solve: D * y = z.
            for j in 0..n {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                work[j] = checked_div_field(work[j], self.d[j])?;
            }

            // 3. Unconjugated backward solve: Lᵀ * u = y.
            for j in (0..n).rev() {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                let mut sum = work[j];

                for pos in l_ptrs[j]..l_ptrs[j + 1] {
                    let i = l_rows[pos].to_usize();
                    sum = Arithmetic::mul_add(-self.l_values[pos], work[i], sum);
                }

                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                work[j] = sum;
            }

            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[k];
            }
        }

        Ok(())
    }
}

impl<R: KernelReal, I: SparseIndex> Factorization<Complex<R>> for SparseComplexSymmetricLdlt<R, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        self.symbolic.solve_scratch_req::<R>(nrhs, exec)
    }

    fn solve_with_scratch(
        &self,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if !self.valid {
            return Err(SolveError::InvalidFactorization);
        }

        let n = self.dim();
        let (m, nrhs) = rhs.shape();

        if m != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (m, nrhs),
            });
        }

        let stack = scratch.try_as_stack(self.solve_scratch_req(nrhs, exec))?;

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        for j in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        match mode {
            ConjTrans::NoTrans | ConjTrans::Trans => self.solve_direct_in_place(rhs, exec, stack),
            ConjTrans::ConjTrans => {
                // A = Aᵀ => Aᴴ = conj(A) => Aᴴ X = B <=> A conj(X) = conj(B).
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }

                let res = self.solve_direct_in_place(rhs.reborrow(), exec, stack);

                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }

                res
            }
        }
    }
}

impl<R: KernelReal, I: SparseIndex> Preconditioner<Complex<R>>
    for SparseComplexSymmetricLdlt<R, I>
{
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.solve_scratch_req(1, exec)
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.solve_scratch_req(nrhs, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, Complex<R>>,
        mut z: MatrixViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let expected = (self.dim(), r.ncols());

        for actual in [r.shape(), z.shape()] {
            if actual != expected {
                return Err(SolveError::DimensionMismatch { expected, actual });
            }
        }

        z.copy_from(r)?;
        self.solve_with_scratch(z, trans, exec, Scratch::Fixed(stack))
    }
}

/// Reusable workspace tying one immutable [`SymbolicComplexSymmetric`] ordering to persistent
/// numeric factor storage for repeated AC frequency-sweep updates.
#[derive(Clone, Debug)]
pub struct SparseComplexSymmetricLdltWorkspace<R: KernelReal, I: SparseIndex = usize> {
    symbolic: SymbolicComplexSymmetric<I>,
    options: ComplexSymmetricOptions,
    storage: Option<SparseComplexSymmetricLdlt<R, I>>,
}

impl<R: KernelReal, I: SparseIndex> SparseComplexSymmetricLdltWorkspace<R, I> {
    /// Analyze a square symmetric CSC or CSR pattern using [`ComplexSymmetricOptions::default()`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicComplexSymmetric::analyze`].
    pub fn analyze(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        Self::analyze_with_options(pattern, ComplexSymmetricOptions::default())
    }

    /// Analyze a square symmetric CSC or CSR pattern using custom [`ComplexSymmetricOptions`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicComplexSymmetric::analyze`].
    pub fn analyze_with_options(
        pattern: &CompressedPattern<I>,
        options: ComplexSymmetricOptions,
    ) -> Result<Self, SolveError> {
        let symbolic = SymbolicComplexSymmetric::analyze(
            pattern,
            options,
            Executor::Seq,
            MemStack::new(&mut []),
        )?;

        Ok(Self::from_symbolic(symbolic, options))
    }

    /// Construct a workspace from an owned immutable symbolic plan and options.
    pub fn from_symbolic(
        symbolic: SymbolicComplexSymmetric<I>,
        options: ComplexSymmetricOptions,
    ) -> Self {
        Self {
            symbolic,
            options,
            storage: None,
        }
    }

    /// Share an existing symbolic plan across numeric updates.
    pub fn new(symbolic: &SymbolicComplexSymmetric<I>, options: ComplexSymmetricOptions) -> Self {
        Self::from_symbolic(symbolic.clone(), options)
    }

    /// Create an independent numeric workspace in precision `U` sharing the same symbolic plan.
    pub fn fork<U: KernelReal>(&self) -> SparseComplexSymmetricLdltWorkspace<U, I> {
        SparseComplexSymmetricLdltWorkspace {
            symbolic: self.symbolic.clone(),
            options: self.options,
            storage: None,
        }
    }

    /// Borrow the immutable symbolic analysis.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicComplexSymmetric<I> {
        &self.symbolic
    }

    /// Active numeric options used during [`Self::factor`].
    #[inline]
    pub fn options(&self) -> ComplexSymmetricOptions {
        self.options
    }

    /// Update numeric pivot and supernodal dispatch options for subsequent factorizations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn set_options(&mut self, options: ComplexSymmetricOptions) -> Result<(), SolveError> {
        options.validate()?;
        self.options = options;
        Ok(())
    }

    /// Scratch required for [`Self::factor`] followed by sequential vector solves.
    pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.symbolic
            .factor_scratch_req::<R>(exec)
            .or(self.symbolic.solve_scratch_req::<R>(1, Executor::Seq))
    }

    /// Borrow the last valid completed factorization, if any.
    #[inline]
    pub fn current(&self) -> Option<&SparseComplexSymmetricLdlt<R, I>> {
        self.storage.as_ref().filter(|f| f.is_valid())
    }

    /// Factor or refactor `mat` in place using `ctx` (`&mut SolveWorkspace`, `&mut MemBuffer`,
    /// `&mut MemStack`, or `(Executor, scratch)`), reusing factor buffers across updates.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SparseComplexSymmetricLdlt::factor`] or
    /// [`SparseComplexSymmetricLdlt::refactor`].
    pub fn factor<'a, 'c>(
        &'a mut self,
        mat: CompressedView<'_, Complex<R>, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<&'a SparseComplexSymmetricLdlt<R, I>, SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        let stack = scratch.try_as_stack(self.symbolic.factor_scratch_req::<R>(exec))?;

        match &mut self.storage {
            Some(f) => {
                f.refactor(mat, &self.symbolic, self.options, exec, stack)?;
                Ok(f)
            }
            slot @ None => Ok(slot.insert(SparseComplexSymmetricLdlt::factor(
                mat,
                &self.symbolic,
                self.options,
                exec,
                stack,
            )?)),
        }
    }
}

impl<R: KernelReal, I: SparseIndex> DirectWorkspace for SparseComplexSymmetricLdltWorkspace<R, I> {
    type Scalar = Complex<R>;
    type Input<'a> = CompressedView<'a, Complex<R>, I>;
    type Factor = SparseComplexSymmetricLdlt<R, I>;

    fn factor_with_context(
        &mut self,
        input: CompressedView<'_, Complex<R>, I>,
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(input, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

// ---------------------------------------------------------------------------
// Internal numeric helpers
// ---------------------------------------------------------------------------

#[inline]
fn gather_sym_value<R: KernelReal, I: SparseIndex>(
    vals: &[Complex<R>],
    entry: &PermutedSymEntry<I>,
) -> Complex<R> {
    let v0 = vals[entry.src_offset];

    if entry.mirror_offset != NONE {
        let v1 = vals[entry.mirror_offset];

        if v0 == v1 {
            v0
        } else {
            let half = R::from_f64(0.5);
            v0.scale(half) + v1.scale(half)
        }
    } else {
        v0
    }
}

#[inline]
fn gather_lower_panel_value<R: KernelReal>(
    vals: &[Complex<R>],
    entry: &LowerPanelEntry,
) -> Complex<R> {
    let v0 = vals[entry.src_offset];

    if entry.mirror_offset != NONE {
        let v1 = vals[entry.mirror_offset];

        if v0 == v1 {
            v0
        } else {
            let half = R::from_f64(0.5);
            v0.scale(half) + v1.scale(half)
        }
    } else {
        v0
    }
}

#[inline]
fn deterministic_gemm_options(exec: Executor<'_>, allow_intra_par: bool) -> GemmDispatchOptions {
    let backend = match exec.kernel_preference() {
        KernelPreference::Scalar => GemmBackendPolicy::ForceScalar,
        KernelPreference::MatrixUnit => GemmBackendPolicy::ForceSme2,
        KernelPreference::Auto | KernelPreference::Vector => GemmBackendPolicy::ForceVector,
    };

    GemmDispatchOptions {
        backend,
        min_parallel_flops: None,
        max_parallel_lanes: if allow_intra_par { None } else { Some(1) },
    }
}

fn validate_input<R: KernelReal, I: SparseIndex>(
    mat: CompressedView<'_, Complex<R>, I>,
    symbolic: &SymbolicComplexSymmetric<I>,
) -> Result<(), SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if mat.nrows() != symbolic.dim() {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.dim(), symbolic.dim()),
            actual: mat.shape(),
        });
    }

    if mat.major() != symbolic.major
        || mat.nnz() != symbolic.nnz
        || mat.pattern_hash() != symbolic.pattern.pattern_hash()
    {
        return Err(SolveError::SymbolicMismatch);
    }

    // Single-triangle inputs have no mirrors. When both triangles are stored, verify exact
    // complex-symmetric agreement `A[i, j] == A[j, i]` (NO conjugation!) within stamping roundoff.
    let values = mat.values();
    let tol_scale = R::EPSILON * R::from_f64(64.0);
    let quarter = R::from_f64(0.25);
    let overflow_guard = R::MAX * quarter;

    for &(off_a, off_b) in symbolic.mirrors.iter() {
        let a = values[off_a];
        let b = values[off_b];

        if !a.is_finite() || !b.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if a != b {
            let a_abs = a.abs();
            let b_abs = b.abs();
            let exceeds = if a_abs > overflow_guard || b_abs > overflow_guard {
                let diff_q = (a.scale(quarter) - b.scale(quarter)).abs();
                let mag_q = a_abs * quarter + b_abs * quarter;
                !diff_q.is_finite() || diff_q > tol_scale * mag_q
            } else {
                let diff = (a - b).abs();
                let mag = a_abs + b_abs;
                !diff.is_finite() || diff > tol_scale * mag
            };

            if exceeds {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    Ok(())
}

fn compute_local_a_scale<R: KernelReal, I: SparseIndex>(
    vals: &[Complex<R>],
    symbolic: &SymbolicComplexSymmetric<I>,
    local_a_scale: &mut [R],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = symbolic.dim();

    for k in 0..n {
        if k.is_multiple_of(128) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];

        for entry in b_slice {
            let row = entry.row.to_usize();
            let mag = gather_sym_value(vals, entry).abs();

            if mag > local_a_scale[k] {
                local_a_scale[k] = mag;
            }

            if mag > local_a_scale[row] {
                local_a_scale[row] = mag;
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Supernodal BLAS-3 complex-symmetric LDL^T factorization and solve
// ---------------------------------------------------------------------------

struct SnodeFactorCtx<'a, R: KernelReal, I: SparseIndex> {
    vals: &'a [Complex<R>],
    symbolic: &'a SymbolicComplexSymmetric<I>,
    sn: &'a SupernodalSymbolic,
    local_a_scale: &'a [R],
    max_entry_abs: R,
    pivot_threshold: R,
    min_piv: R,
    tiny_pivot_tol: R,
    sing_eps: R,
}

#[inline]
fn map_sorted_subset(needle: &[usize], haystack: &[usize], offset: usize, out: &mut [usize]) {
    if needle.len() == haystack.len() {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = offset + i;
        }
        return;
    }

    let mut pos = 0usize;
    let use_binary = haystack.len() > needle.len().saturating_mul(8);

    for (dst, &target) in out.iter_mut().zip(needle.iter()) {
        if use_binary {
            let rel = haystack[pos..]
                .binary_search(&target)
                .expect("supernodal inclusion guarantees target in haystack");
            pos += rel;
        } else {
            while haystack[pos] < target {
                pos += 1;
            }
            debug_assert_eq!(haystack[pos], target);
        }

        *dst = offset + pos;
        pos += 1;
    }
}

/// Factor a closed contiguous supernode range `[s_start..s_end)` of static complex-symmetric
/// `L D Lᵀ` (unconjugated!) using BLAS-3 `gemm_conj(..., Conj::No, ..., Conj::No, ...)` and
/// `trsm(..., ConjTrans::Trans, ...)`.
///
/// Returns `Ok(false)` to request dynamic sparse Bunch–Kaufman `1 × 1` / `2 × 2` fallback whenever
/// any diagonal pivot fails `|d_k| > pivot_threshold * col_scale`, `|d_k| > min_pivot_abs`, or
/// produces unstable factor growth.
#[allow(clippy::too_many_arguments)]
fn factor_snode_csym_range<R: KernelReal, I: SparseIndex>(
    s_start: usize,
    s_end: usize,
    base_s: usize,
    ctx: &SnodeFactorCtx<'_, R, I>,
    d: &mut [Complex<R>],
    snode_vals: &mut [Complex<R>],
    exec: Executor<'_>,
    allow_intra_par: bool,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let sn = ctx.sn;
    let col_base = sn.col_ptrs[base_s];
    let val_base = sn.val_ptrs[base_s];
    let kernel_exec = if allow_intra_par { exec } else { Executor::Seq };
    let gemm_opts = deterministic_gemm_options(kernel_exec, allow_intra_par);

    let (mut rel_map, stack) = stack.make_with::<usize>(sn.max_panel_rows, |_| 0);
    let (mut upd_buf, stack) =
        stack.make_aligned_with::<Complex<R>>(sn.max_upd_elems, LANE_ALIGN, |_| Complex::<R>::ZERO);
    let (mut a1_scaled, kernel_stack) =
        stack.make_aligned_with::<Complex<R>>(sn.max_upd_a1_elems, LANE_ALIGN, |_| {
            Complex::<R>::ZERO
        });

    let growth_cap = KernelScalar::div_fast(R::ONE, R::EPSILON.sqrt());

    for s in s_start..s_end {
        if s.is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let h = m - w;

        let panel_start = sn.val_ptrs[s] - val_base;
        let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];
        let (prev_vals, cur_and_after) = snode_vals.split_at_mut(panel_start);
        let panel_s = &mut cur_and_after[..panel_len];
        panel_s.fill(Complex::<R>::ZERO);

        let (prev_d, cur_and_after_d) = d.split_at_mut(c0 - col_base);
        let d_s = &mut cur_and_after_d[..w];

        // 1. Scatter pre-resolved lower-triangle input entries of B = P A Pᵀ into panel_s.
        for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
            panel_s[entry.panel_offset] = gather_lower_panel_value(ctx.vals, entry);
        }

        let mut diag_scale = [R::ZERO; MAX_SUPERNODE_WIDTH];

        for c in 0..w {
            let global_k = c0 + c;
            diag_scale[c] = ctx.local_a_scale[global_k].max(panel_s[c * m + c].abs());
        }

        // 2. Apply left-looking unconjugated BLAS-3 updates `A_s -= L_k * D_k * L_kᵀ`.
        for upd in &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]] {
            let k = upd.src_snode;
            let k_c0 = sn.col_ptrs[k];
            let w_k = sn.col_ptrs[k + 1] - k_c0;
            let k_rows = &sn.rows[sn.row_ptrs[k]..sn.row_ptrs[k + 1]];
            let m_k = k_rows.len();
            let p_start = upd.p_start;
            let p_end = upd.p_end;
            let r_top = p_end - p_start;
            let r_bot = m_k - p_end;
            let r_tot = m_k - p_start;

            let panel_k = &prev_vals[sn.val_ptrs[k] - val_base..sn.val_ptrs[k + 1] - val_base];
            let d_k = &prev_d[k_c0 - col_base..k_c0 + w_k - col_base];

            let a1_len = r_top * w_k;

            for p in 0..w_k {
                let dp = d_k[p];
                let src = &panel_k[p * m_k + p_start..p * m_k + p_end];
                let dst = &mut a1_scaled[p * r_top..(p + 1) * r_top];

                for (out, &v) in dst.iter_mut().zip(src.iter()) {
                    *out = KernelScalar::mul_fast(v, dp);
                }
            }

            let lk_view = MatrixView::from_col_major(panel_k, m_k, w_k)?;
            let a_all = lk_view.slice(p_start..m_k, 0..w_k)?;
            let a1_sc_view = MatrixView::from_col_major(&a1_scaled[..a1_len], r_top, w_k)?;

            if r_top == w && r_tot == m {
                {
                    let mut panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1_sc_view.transpose(),
                        Conj::No,
                        panel_view.reborrow(),
                        Accum::Add,
                        -Complex::<R>::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for c in 0..w {
                    let diag_val = panel_s[c * m + c];

                    if !diag_val.is_finite() {
                        return Ok(false);
                    }

                    diag_scale[c] = diag_scale[c].max(diag_val.abs());
                }
            } else {
                let upd_len = r_tot * r_top;

                {
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1_sc_view.transpose(),
                        Conj::No,
                        upd_view,
                        Accum::Replace,
                        Complex::<R>::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for (i, &r_global) in k_rows[p_start..p_end].iter().enumerate() {
                    rel_map[i] = r_global - c0;
                }

                if r_bot > 0 {
                    map_sorted_subset(
                        &k_rows[p_end..m_k],
                        &s_rows[w..m],
                        w,
                        &mut rel_map[r_top..r_tot],
                    );
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    let upd_diag = src_col[j];
                    let new_diag = dst_col[dst_col_idx] - upd_diag;

                    if !new_diag.is_finite() {
                        return Ok(false);
                    }

                    diag_scale[dst_col_idx] = diag_scale[dst_col_idx].max(upd_diag.abs());
                    dst_col[dst_col_idx] = new_diag;

                    for i in (j + 1)..r_tot {
                        dst_col[rel_map[i]] -= src_col[i];
                    }
                }
            }
        }

        // 3. Factor dense lower-triangular diagonal block L_11 * D_11 * L_11ᵀ in place.
        for j in 0..w {
            let global_k = c0 + j;
            let dj = panel_s[j * m + j];
            let dj_abs = dj.abs();
            let has_lower_coupling =
                ctx.symbolic.l_col_ptrs[global_k + 1] > ctx.symbolic.l_col_ptrs[global_k];

            let mut diag_col_max = R::ZERO;

            for &v in &panel_s[j * m + j + 1..j * m + w] {
                let a = v.abs();

                if a > diag_col_max {
                    diag_col_max = a;
                }
            }

            let unstable_1x1 = !dj_abs.is_finite()
                || dj_abs == R::ZERO
                || dj_abs <= ctx.min_piv
                || dj_abs <= ctx.sing_eps * diag_scale[j]
                || (ctx.pivot_threshold > R::ZERO && dj_abs <= ctx.pivot_threshold * diag_col_max)
                || (has_lower_coupling
                    && dj_abs <= ctx.tiny_pivot_tol * diag_scale[j].max(ctx.max_entry_abs));

            if unstable_1x1 {
                return Ok(false);
            }

            d_s[j] = dj;
            panel_s[j * m + j] = Complex::<R>::ONE;

            for v in &mut panel_s[j * m + j + 1..j * m + w] {
                let l_ij = KernelScalar::div_fast(*v, dj);

                if !l_ij.is_finite() || l_ij.abs() > growth_cap {
                    return Ok(false);
                }

                *v = l_ij;
            }

            let (left_cols, right_cols) = panel_s.split_at_mut((j + 1) * m);
            let col_j = &left_cols[j * m..(j + 1) * m];

            for c_rel in 0..(w - j - 1) {
                let col = j + 1 + c_rel;
                let l_col_j = col_j[col];

                if l_col_j == Complex::<R>::ZERO {
                    continue;
                }

                let dst_col = &mut right_cols[c_rel * m..(c_rel + 1) * m];
                // Unconjugated symmetric update: A[r, col] -= L[r, j] * (d_j * L[col, j]).
                let w_c = KernelScalar::mul_fast(l_col_j, dj);
                let upd_diag = KernelScalar::mul_fast(l_col_j, w_c);
                let new_diag = dst_col[col] - upd_diag;

                if !new_diag.is_finite() {
                    return Ok(false);
                }

                diag_scale[col] = diag_scale[col].max(upd_diag.abs());
                dst_col[col] = new_diag;

                if col + 1 < w {
                    let neg_wc = -w_c;
                    axpy_contiguous(neg_wc, &col_j[col + 1..w], &mut dst_col[col + 1..w])?;
                }
            }
        }

        // 4. Solve off-diagonal panel L_21 = A_21 * L_11⁻ᵀ * D_11⁻¹ (unconjugated!) and check
        //    pivot stability against the exact active off-diagonal column scale.
        if h > 0 {
            {
                let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;

                match trsm(
                    OpSide::Right,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::Trans,
                    l11.as_view(),
                    l21,
                    Executor::Seq,
                    kernel_stack,
                ) {
                    Ok(()) => {}
                    Err(SolveError::OutOfRange | SolveError::NonFinite) => return Ok(false),
                    Err(e) => return Err(e),
                }
            }

            // `panel_s[c*m + w .. (c+1)*m]` now holds `W_21[:, c] = L_21[:, c] * d_s[c]`, which is
            // identically the active off-diagonal Schur-complement column before dividing by d_s[c].
            for (c, &dc) in d_s.iter().enumerate() {
                let dc_abs = dc.abs();
                let off_col = &mut panel_s[c * m + w..(c + 1) * m];

                if ctx.pivot_threshold > R::ZERO {
                    let mut off_col_max = R::ZERO;

                    for &v in off_col.iter() {
                        let a = v.abs();

                        if a > off_col_max {
                            off_col_max = a;
                        }
                    }

                    if dc_abs <= ctx.pivot_threshold * off_col_max {
                        return Ok(false);
                    }
                }

                for v in off_col.iter_mut() {
                    if *v == Complex::<R>::ZERO {
                        continue;
                    }

                    let q = KernelScalar::div_fast(*v, dc);

                    if !q.is_finite() || q.abs() > growth_cap {
                        return Ok(false);
                    }

                    *v = q;
                }
            }
        }
    }

    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn factor_snode_csym_node<R: KernelReal, I: SparseIndex>(
    node_idx: usize,
    base_s: usize,
    depth: usize,
    ctx: &SnodeFactorCtx<'_, R, I>,
    d: &mut [Complex<R>],
    snode_vals: &mut [Complex<R>],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    match ctx.sn.snode_plan.nodes[node_idx] {
        SnodeTask::Seq { s_start, s_end } => factor_snode_csym_range(
            s_start,
            s_end,
            base_s,
            ctx,
            d,
            snode_vals,
            exec,
            depth == 0,
            stack,
        ),
        SnodeTask::Fork {
            left,
            right,
            s_start,
            s_mid,
            s_sep,
            s_end,
        } => {
            if exec.lanes() <= 1 {
                return factor_snode_csym_range(
                    s_start,
                    s_end,
                    base_s,
                    ctx,
                    d,
                    snode_vals,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            debug_assert_eq!(s_start, base_s);
            let col_base = ctx.sn.col_ptrs[s_start];
            let col_mid = ctx.sn.col_ptrs[s_mid] - col_base;
            let col_sep = ctx.sn.col_ptrs[s_sep] - col_base;

            let val_base = ctx.sn.val_ptrs[s_start];
            let val_mid = ctx.sn.val_ptrs[s_mid] - val_base;
            let val_sep = ctx.sn.val_ptrs[s_sep] - val_base;

            {
                let (d_l, d_rem) = d.split_at_mut(col_mid);
                let (d_r, _) = d_rem.split_at_mut(col_sep - col_mid);

                let (vals_l, v_rem) = snode_vals.split_at_mut(val_mid);
                let (vals_r, _) = v_rem.split_at_mut(val_sep - val_mid);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| {
                        factor_snode_csym_node(left, s_start, depth + 1, ctx, d_l, vals_l, el, sl)
                    },
                    |er, sr| {
                        factor_snode_csym_node(right, s_mid, depth + 1, ctx, d_r, vals_r, er, sr)
                    },
                );

                if !res_l? || !res_r? {
                    return Ok(false);
                }
            }

            if s_sep < s_end {
                return factor_snode_csym_range(
                    s_sep,
                    s_end,
                    base_s,
                    ctx,
                    d,
                    snode_vals,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            Ok(true)
        }
    }
}

/// Supernodal forward (`L Z = P B`), complex diagonal (`D Y = Z`), and unconjugated backward
/// (`Lᵀ U = Y`) solve with zero heap allocations.
fn solve_supernodal_in_place<R: KernelReal, I: SparseIndex>(
    symbolic: &SymbolicComplexSymmetric<I>,
    sn: &SupernodalSymbolic,
    snode_vals: &[Complex<R>],
    d: &[Complex<R>],
    mut rhs: MatrixViewMut<'_, Complex<R>>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = symbolic.dim();
    let nrhs = rhs.ncols();

    if exec.lanes() > 1 && nrhs > SUPERNODAL_SOLVE_RHS_BLK {
        let per_lane = SymbolicComplexSymmetric::<I>::supernodal_solve_tile_scratch_req::<R>(
            n,
            sn,
            SUPERNODAL_SOLVE_RHS_BLK,
        );

        if stack.can_hold(exec.fission_scratch_req(per_lane)) {
            let ntiles = nrhs.div_ceil(SUPERNODAL_SOLVE_RHS_BLK);
            let mid_col = (ntiles / 2) * SUPERNODAL_SOLVE_RHS_BLK;
            let (left_rhs, right_rhs) = rhs.reborrow().split_at_columns(mid_col)?;
            let (res_l, res_r) = exec.join(
                stack,
                |el, sl| solve_supernodal_in_place(symbolic, sn, snode_vals, d, left_rhs, el, sl),
                |er, sr| solve_supernodal_in_place(symbolic, sn, snode_vals, d, right_rhs, er, sr),
            );
            res_l?;
            return res_r;
        }
    }

    let blk = nrhs.min(SUPERNODAL_SOLVE_RHS_BLK);
    let (mut work, stack) =
        stack.make_aligned_with::<Complex<R>>(n * blk, LANE_ALIGN, |_| Complex::<R>::ZERO);
    let (mut tmp, kernel_stack) =
        stack.make_aligned_with::<Complex<R>>(sn.max_offdiag_rows * blk, LANE_ALIGN, |_| {
            Complex::<R>::ZERO
        });

    let perm = symbolic.perm();
    let num_snodes = sn.num_supernodes();
    let gemm_opts = deterministic_gemm_options(exec, false);

    for col0 in (0..nrhs).step_by(blk) {
        exec.check_cancelled()?;
        let bcols = blk.min(nrhs - col0);
        let work_slice = &mut work[..n * bcols];

        for c in 0..bcols {
            let dst_col = &mut work_slice[c * n..(c + 1) * n];

            for (k, &orig) in perm.iter().enumerate() {
                dst_col[k] = rhs[(orig, col0 + c)];
            }
        }

        // 1. Forward solve: L * Z = P * B.
        for s in 0..num_snodes {
            if s.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let c0 = sn.col_ptrs[s];
            let c1 = sn.col_ptrs[s + 1];
            let w = c1 - c0;
            let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
            let m = s_rows.len();
            let h = m - w;
            let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
            let (l11, l21) = panel_view.split_at_rows(w)?;

            if bcols == 1 {
                let x_s = MatrixViewMut::from_col_major(&mut work_slice[c0..c1], w, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::NoTrans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;

                if h > 0 {
                    let tmp_h = &mut tmp[..h];
                    tmp_h.fill(Complex::<R>::ZERO);

                    for c in 0..w {
                        let xc = work_slice[c0 + c];

                        if xc != Complex::<R>::ZERO {
                            let l21_col = &panel_s[c * m + w..(c + 1) * m];
                            axpy_contiguous(xc, l21_col, tmp_h)?;
                        }
                    }

                    for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                        let updated = work_slice[global_r] - tmp_h[i];

                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        work_slice[global_r] = updated;
                    }
                }
            } else {
                {
                    let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                        .into_slice(c0..c1, 0..bcols)?;
                    trsm(
                        OpSide::Left,
                        Side::Lower,
                        Diag::Unit,
                        ConjTrans::NoTrans,
                        l11,
                        x_s.reborrow(),
                        Executor::Seq,
                        kernel_stack,
                    )?;

                    if h > 0 {
                        let tmp_view =
                            MatrixViewMut::from_col_major(&mut tmp[..h * bcols], h, bcols)?;
                        gemm_conj_with_options(
                            l21,
                            Conj::No,
                            x_s.as_view(),
                            Conj::No,
                            tmp_view,
                            Accum::Replace,
                            Complex::<R>::ONE,
                            Executor::Seq,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                if h > 0 {
                    for c in 0..bcols {
                        let dst_col = &mut work_slice[c * n..(c + 1) * n];
                        let src_col = &tmp[c * h..(c + 1) * h];

                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            let updated = dst_col[global_r] - src_col[i];

                            if !updated.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }

                            dst_col[global_r] = updated;
                        }
                    }
                }
            }
        }

        // 2. Complex diagonal solve: D * Y = Z.
        for c in 0..bcols {
            let col_slice = &mut work_slice[c * n..(c + 1) * n];

            for (j, &dj) in d.iter().enumerate() {
                col_slice[j] = checked_div_field(col_slice[j], dj)?;
            }
        }

        // 3. Unconjugated backward solve: Lᵀ * U = Y.
        for s in (0..num_snodes).rev() {
            if s.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let c0 = sn.col_ptrs[s];
            let c1 = sn.col_ptrs[s + 1];
            let w = c1 - c0;
            let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
            let m = s_rows.len();
            let h = m - w;
            let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
            let (l11, l21) = panel_view.split_at_rows(w)?;

            if bcols == 1 {
                if h > 0 {
                    let tmp_h = &mut tmp[..h];

                    for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                        tmp_h[i] = work_slice[global_r];
                    }

                    for c in 0..w {
                        let l21_col = &panel_s[c * m + w..(c + 1) * m];
                        let mut sum = work_slice[c0 + c];

                        for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                            sum = Arithmetic::mul_add(-lv, tv, sum);
                        }

                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        work_slice[c0 + c] = sum;
                    }
                }

                let x_s = MatrixViewMut::from_col_major(&mut work_slice[c0..c1], w, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::Trans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;
            } else {
                if h > 0 {
                    for c in 0..bcols {
                        let src_col = &work_slice[c * n..(c + 1) * n];
                        let dst_col = &mut tmp[c * h..(c + 1) * h];

                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            dst_col[i] = src_col[global_r];
                        }
                    }
                }

                let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                    .into_slice(c0..c1, 0..bcols)?;

                if h > 0 {
                    let tmp_view = MatrixView::from_col_major(&tmp[..h * bcols], h, bcols)?;
                    gemm_conj_with_options(
                        l21.transpose(),
                        Conj::No,
                        tmp_view,
                        Conj::No,
                        x_s.reborrow(),
                        Accum::Add,
                        -Complex::<R>::ONE,
                        Executor::Seq,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    for c in 0..bcols {
                        for r in 0..w {
                            if !x_s[(r, c)].is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }

                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::Trans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;
            }
        }

        for c in 0..bcols {
            let src_col = &work_slice[c * n..(c + 1) * n];

            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col0 + c)] = src_col[k];
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Dynamic sparse Bunch–Kaufman 1×1 / 2×2 complex-symmetric pivot engine
// ---------------------------------------------------------------------------

/// Evaluate the scaled complex-symmetric `2 × 2` determinant guard
/// `|d0 * d1 - e²| > tau * max(|d0|, |d1|, |e|)²` (unconjugated!) and optional `min_piv` floor.
///
/// Returns `Some((scale, scaled_det_abs))` when well-conditioned, or `None` when the pair suffers
/// complex-symmetric cancellation (such as `d0 = 1, d1 = -1, e = i`) or falls below `min_piv`.
#[inline]
fn check_complex_sym_2x2_det<R: KernelReal>(
    d0: Complex<R>,
    d1: Complex<R>,
    e: Complex<R>,
    tau: R,
    min_piv: R,
) -> Option<(R, R)> {
    let scale = d0.abs().max(d1.abs()).max(e.abs());

    if scale == R::ZERO || !scale.is_finite() {
        return None;
    }

    let inv_s = KernelScalar::div_fast(R::ONE, scale);
    let a_s = d0.scale(inv_s);
    let b_s = d1.scale(inv_s);
    let e_s = e.scale(inv_s);
    let det_s = KernelScalar::mul_fast(a_s, b_s) - KernelScalar::mul_fast(e_s, e_s);
    let det_abs = det_s.abs();

    if !det_abs.is_finite() || det_abs <= tau {
        return None;
    }

    if min_piv > R::ZERO && scale * det_abs <= min_piv {
        return None;
    }

    Some((scale, det_abs))
}

/// Solve a `2 × 2` complex-symmetric block `[[d0, e], [e, d1]] [y0, y1]ᵀ = [z0, z1]ᵀ`
/// (unconjugated!) with overflow-safe scaling.
#[inline]
fn solve_2x2_complex_sym_block<R: KernelReal>(
    d0: Complex<R>,
    d1: Complex<R>,
    e: Complex<R>,
    z0: Complex<R>,
    z1: Complex<R>,
) -> Result<(Complex<R>, Complex<R>), SolveError> {
    let scale = d0.abs().max(d1.abs()).max(e.abs());

    if scale == R::ZERO {
        return Err(SolveError::singular(0));
    }

    let inv_s = KernelScalar::div_fast(R::ONE, scale);
    let a_s = d0.scale(inv_s);
    let b_s = d1.scale(inv_s);
    let e_s = e.scale(inv_s);
    let det_s = KernelScalar::mul_fast(a_s, b_s) - KernelScalar::mul_fast(e_s, e_s);

    if det_s == Complex::<R>::ZERO || !det_s.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let num0 = Arithmetic::mul_add(-e_s, z1, KernelScalar::mul_fast(b_s, z0));
    let num1 = Arithmetic::mul_add(-e_s, z0, KernelScalar::mul_fast(a_s, z1));
    let scale_c = Complex::new(scale, R::ZERO);

    let y0 = checked_div_field(checked_div_field(num0, det_s)?, scale_c)?;
    let y1 = checked_div_field(checked_div_field(num1, det_s)?, scale_c)?;

    Ok((y0, y1))
}

fn solve_bk_in_place<R: KernelReal>(
    bk: &DynamicBkComplexSymFactor<R>,
    n: usize,
    mut rhs: MatrixViewMut<'_, Complex<R>>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let nrhs = rhs.ncols();
    let (mut work, _) =
        stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);

    for col in 0..nrhs {
        exec.check_cancelled()?;

        for (k, &orig) in bk.perm.iter().enumerate() {
            work[k] = rhs[(orig, col)];
        }

        // 1. Forward solve: unit-lower L * z = P * b.
        for j in 0..n {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let zj = work[j];

            if zj != Complex::<R>::ZERO {
                let neg_zj = -zj;

                for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                    let i = bk.l_row_indices[pos];
                    work[i] = Arithmetic::mul_add(bk.l_values[pos], neg_zj, work[i]);
                }
            }
        }

        // 2. Block-diagonal solve: D * y = z (`1 × 1` and `2 × 2` complex-symmetric blocks).
        let mut j = 0usize;

        while j < n {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            if bk.pivot_size[j] == 2 {
                let (y0, y1) = solve_2x2_complex_sym_block(
                    bk.d[j],
                    bk.d[j + 1],
                    bk.d_off[j],
                    work[j],
                    work[j + 1],
                )?;
                work[j] = y0;
                work[j + 1] = y1;
                j += 2;
            } else {
                work[j] = checked_div_field(work[j], bk.d[j])?;
                j += 1;
            }
        }

        // 3. Unconjugated backward solve: unit-upper Lᵀ * u = y.
        for j in (0..n).rev() {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let mut sum = work[j];

            for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                let i = bk.l_row_indices[pos];
                sum = Arithmetic::mul_add(-bk.l_values[pos], work[i], sum);
            }

            if !sum.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            work[j] = sum;
        }

        for (k, &orig) in bk.perm.iter().enumerate() {
            rhs[(orig, col)] = work[k];
        }
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct BkUnionEntry<R: KernelReal> {
    v: usize,
    a_vu: Complex<R>,
    a_vw: Complex<R>,
    l0: Complex<R>,
    l1: Complex<R>,
}

#[derive(Clone, Copy)]
enum BkChoice {
    One(usize),
    Two(usize, usize),
}

#[inline]
fn clean_adj_and_max<R: KernelReal>(
    adj_u: &mut Vec<(usize, Complex<R>)>,
    eliminated: &[bool],
) -> (R, usize, Complex<R>) {
    adj_u.retain(|&(v, val)| !eliminated[v] && val != Complex::<R>::ZERO);

    let mut omega = R::ZERO;
    let mut r_best = NONE;
    let mut e_best = Complex::<R>::ZERO;

    for &(v, val) in adj_u.iter() {
        let a = val.abs();

        if a > omega {
            omega = a;
            r_best = v;
            e_best = val;
        }
    }

    (omega, r_best, e_best)
}

#[inline]
fn swap_order_pos(order: &mut [usize], inv_order: &mut [usize], pos_a: usize, pos_b: usize) {
    if pos_a != pos_b {
        order.swap(pos_a, pos_b);
        inv_order[order[pos_a]] = pos_a;
        inv_order[order[pos_b]] = pos_b;
    }
}

/// Sparse complex-symmetric threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᵀ` with
/// explicit complex-symmetric `2 × 2` determinant guard and alternative candidate search.
fn factor_sparse_complex_symmetric_bk<R: KernelReal, I: SparseIndex>(
    vals: &[Complex<R>],
    symbolic: &SymbolicComplexSymmetric<I>,
    options: ComplexSymmetricOptions,
    exec: Executor<'_>,
) -> Result<DynamicBkComplexSymFactor<R>, SolveError> {
    let n = symbolic.dim();
    let sym_perm = symbolic.perm();

    let mut diag = vec![Complex::<R>::ZERO; n];
    let mut local_scale = vec![R::ZERO; n];
    let mut adj: Vec<Vec<(usize, Complex<R>)>> = vec![Vec::new(); n];

    // Scatter upper-triangle entries of `B = P_sym A P_symᵀ` into active symmetric adjacency
    // without conjugation (`B[row, col] = B[col, row] = v`).
    for col in 0..n {
        if col.is_multiple_of(128) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]];

        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_sym_value(vals, entry);
            let mag = v.abs();

            if row == col {
                diag[col] = v;

                if mag > local_scale[col] {
                    local_scale[col] = mag;
                }
            } else {
                if mag > local_scale[row] {
                    local_scale[row] = mag;
                }

                if mag > local_scale[col] {
                    local_scale[col] = mag;
                }

                if v != Complex::<R>::ZERO {
                    adj[row].push((col, v));
                    adj[col].push((row, v));
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    let mut inv_order: Vec<usize> = (0..n).collect();
    let mut eliminated = vec![false; n];
    let mut mark = vec![NONE; n];

    let mut raw_l: Vec<Vec<(usize, Complex<R>)>> = vec![Vec::new(); n];
    let mut d = vec![Complex::<R>::ZERO; n];
    let mut d_off = vec![Complex::<R>::ZERO; n];
    let mut pivot_size = vec![1u8; n];
    let mut num_2x2 = 0usize;

    // Bunch–Kaufman constant `alpha = (1 + sqrt(17)) / 8` scaled by `options.pivot_threshold`.
    let bk_alpha = R::from_f64((1.0 + 17.0_f64.sqrt()) / 8.0);
    let piv_t = R::from_f64(options.pivot_threshold);
    let u_bk = (bk_alpha * piv_t).max(R::from_f64(1e-12)).min(bk_alpha);
    let min_piv = R::from_f64(options.min_pivot_abs);
    let det_tau = (u_bk * u_bk * R::from_f64(1e-2)).max(R::EPSILON * R::from_f64(128.0));
    let sing_mult = if R::IS_F32 {
        R::from_f64(16.0)
    } else {
        R::from_f64(64.0)
    };
    let sing_eps = R::EPSILON * sing_mult;

    let mut k = 0usize;

    while k < n {
        if k.is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        let u = order[k];
        let (omega1, r_vert, e_ur) = clean_adj_and_max(&mut adj[u], &eliminated);
        let d_u = diag[u];
        let d_u_abs = d_u.abs();
        let u_sing_tol = (sing_eps * local_scale[u]).max(min_piv);

        if d_u_abs <= u_sing_tol && omega1 <= u_sing_tol {
            return Err(SolveError::singular(sym_perm[u]));
        }

        // 1. Primary Bunch–Kaufman complex-symmetric pivot test anchored at `u`.
        let mut choice: Option<BkChoice> = None;

        if omega1 == R::ZERO {
            if d_u_abs > u_sing_tol {
                choice = Some(BkChoice::One(u));
            }
        } else if d_u_abs > u_sing_tol && d_u_abs >= u_bk * omega1 {
            choice = Some(BkChoice::One(u));
        } else if r_vert != NONE {
            let (omega_r, _, _) = clean_adj_and_max(&mut adj[r_vert], &eliminated);
            let d_r = diag[r_vert];
            let d_r_abs = d_r.abs();
            let r_sing_tol = (sing_eps * local_scale[r_vert]).max(min_piv);

            if d_u_abs > u_sing_tol && d_u_abs * omega_r >= u_bk * omega1 * omega1 {
                choice = Some(BkChoice::One(u));
            } else if d_r_abs > r_sing_tol && d_r_abs >= u_bk * omega_r {
                choice = Some(BkChoice::One(r_vert));
            } else if check_complex_sym_2x2_det(d_u, d_r, e_ur, det_tau, min_piv).is_some() {
                choice = Some(BkChoice::Two(u, r_vert));
            }
        }

        // 2. Alternative candidate search if `(u, r_vert)` suffered complex-symmetric `2 × 2`
        //    determinant cancellation (`d_u * d_r - e² ≈ 0`) or violated `min_pivot_abs`.
        if choice.is_none() {
            // 2a. Inspect other active neighbors of `u` in descending coupling magnitude.
            let mut neighbors: Vec<(usize, Complex<R>)> = adj[u].clone();
            neighbors.sort_unstable_by(|a, b| {
                b.1.abs()
                    .partial_cmp(&a.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut best_2x2: Option<(usize, R)> = None;

            for &(v, e_uv) in &neighbors {
                if v == r_vert {
                    continue;
                }

                let (omega_v, _, _) = clean_adj_and_max(&mut adj[v], &eliminated);
                let d_v = diag[v];
                let d_v_abs = d_v.abs();
                let v_sing_tol = (sing_eps * local_scale[v]).max(min_piv);

                if d_v_abs > v_sing_tol && d_v_abs >= u_bk * omega_v {
                    choice = Some(BkChoice::One(v));
                    break;
                }

                if e_uv.abs() >= u_bk * omega1
                    && let Some((_, det_abs)) =
                        check_complex_sym_2x2_det(d_u, d_v, e_uv, det_tau, min_piv)
                    && best_2x2.is_none_or(|(_, best)| det_abs > best)
                {
                    best_2x2 = Some((v, det_abs));
                }
            }

            if choice.is_none()
                && let Some((v, _)) = best_2x2
            {
                choice = Some(BkChoice::Two(u, v));
            }
        }

        // 2b. Scan remaining uneliminated vertices in fill-reducing order for a well-conditioned
        //     `1 × 1` or `2 × 2` pivot.
        if choice.is_none() {
            for &w in &order[(k + 1)..n] {
                let (omega_w, r_w, e_wr) = clean_adj_and_max(&mut adj[w], &eliminated);
                let d_w = diag[w];
                let d_w_abs = d_w.abs();
                let w_sing_tol = (sing_eps * local_scale[w]).max(min_piv);

                if d_w_abs > w_sing_tol && (omega_w == R::ZERO || d_w_abs >= u_bk * omega_w) {
                    choice = Some(BkChoice::One(w));
                    break;
                }

                if r_w != NONE
                    && check_complex_sym_2x2_det(d_w, diag[r_w], e_wr, det_tau, min_piv).is_some()
                {
                    choice = Some(BkChoice::Two(w, r_w));
                    break;
                }
            }
        }

        // 2c. Final rescue pass over the entire active submatrix with relaxed determinant floor
        //     `sing_eps`, picking the best-conditioned nonsingular `1 × 1` or `2 × 2` pivot.
        if choice.is_none() {
            let mut best_score = R::ZERO;
            let mut best_choice: Option<BkChoice> = None;

            for &w in &order[k..n] {
                let (omega_w, _, _) = clean_adj_and_max(&mut adj[w], &eliminated);
                let d_w = diag[w];
                let d_w_abs = d_w.abs();
                let w_sing_tol = (sing_eps * local_scale[w]).max(min_piv);

                if d_w_abs > w_sing_tol {
                    let denom = d_w_abs.max(omega_w);
                    let score = KernelScalar::div_fast(d_w_abs, denom);

                    if score > best_score {
                        best_score = score;
                        best_choice = Some(BkChoice::One(w));
                    }
                }

                for &(v, e_wv) in &adj[w] {
                    if let Some((_, det_abs)) =
                        check_complex_sym_2x2_det(d_w, diag[v], e_wv, sing_eps, min_piv)
                        && det_abs > best_score
                    {
                        best_score = det_abs;
                        best_choice = Some(BkChoice::Two(w, v));
                    }
                }
            }

            choice = best_choice;
        }

        let Some(selected) = choice else {
            return Err(SolveError::singular(sym_perm[u]));
        };

        match selected {
            BkChoice::One(piv_u) => {
                let pos_u = inv_order[piv_u];
                swap_order_pos(&mut order, &mut inv_order, k, pos_u);
                eliminated[piv_u] = true;

                let du = diag[piv_u];

                if du == Complex::<R>::ZERO || !du.is_finite() || du.abs() <= min_piv {
                    return Err(SolveError::singular(sym_perm[piv_u]));
                }

                d[k] = du;
                pivot_size[k] = 1;

                let col_entries = std::mem::take(&mut adj[piv_u]);
                let mut front: Vec<(usize, Complex<R>, Complex<R>)> =
                    Vec::with_capacity(col_entries.len());

                for (v, a_vu) in col_entries {
                    if eliminated[v] || a_vu == Complex::<R>::ZERO {
                        continue;
                    }

                    // Unconjugated multiplier: L_{v, k} = A_{v, piv_u} / d_u.
                    let l_vu = KernelScalar::div_fast(a_vu, du);

                    if !l_vu.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    raw_l[k].push((v, l_vu));
                    front.push((v, a_vu, l_vu));
                }

                // Rank-1 complex-symmetric Schur update: A[vi, vj] -= l_vi * a_vj (unconjugated!).
                for &(vi, a_vi, l_vi) in &front {
                    diag[vi] -= KernelScalar::mul_fast(l_vi, a_vi);

                    if !diag[vi].is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                }

                for (j_idx, &(vj, a_vj, _)) in front.iter().enumerate() {
                    let adj_vj = &mut adj[vj];
                    adj_vj.retain(|&(v, _)| !eliminated[v]);

                    for (slot, &(v, _)) in adj_vj.iter().enumerate() {
                        mark[v] = slot;
                    }

                    let neg_a_vj = -a_vj;

                    for (i_idx, &(vi, _, l_vi)) in front.iter().enumerate() {
                        if i_idx == j_idx {
                            continue;
                        }

                        let delta = KernelScalar::mul_fast(l_vi, neg_a_vj);
                        let slot = mark[vi];

                        if slot != NONE {
                            adj_vj[slot].1 += delta;
                        } else if delta != Complex::<R>::ZERO {
                            mark[vi] = adj_vj.len();
                            adj_vj.push((vi, delta));
                        }
                    }

                    for &(v, _) in adj_vj.iter() {
                        mark[v] = NONE;
                    }
                }

                k += 1;
            }
            BkChoice::Two(piv_u, piv_w) => {
                debug_assert_ne!(piv_u, piv_w);
                let pos_u = inv_order[piv_u];
                swap_order_pos(&mut order, &mut inv_order, k, pos_u);
                let pos_w = inv_order[piv_w];
                swap_order_pos(&mut order, &mut inv_order, k + 1, pos_w);

                eliminated[piv_u] = true;
                eliminated[piv_w] = true;

                let d0 = diag[piv_u];
                let d1 = diag[piv_w];
                let col_u = std::mem::take(&mut adj[piv_u]);
                let col_w = std::mem::take(&mut adj[piv_w]);

                let mut e_wu = Complex::<R>::ZERO;

                for &(v, val) in &col_u {
                    if v == piv_w {
                        e_wu = val;
                        break;
                    }
                }

                let scale = d0.abs().max(d1.abs()).max(e_wu.abs());

                if scale == R::ZERO {
                    return Err(SolveError::singular(sym_perm[piv_u]));
                }

                let inv_s = KernelScalar::div_fast(R::ONE, scale);
                let a_s = d0.scale(inv_s);
                let b_s = d1.scale(inv_s);
                let e_s = e_wu.scale(inv_s);
                let det_s = KernelScalar::mul_fast(a_s, b_s) - KernelScalar::mul_fast(e_s, e_s);

                if det_s == Complex::<R>::ZERO
                    || !det_s.is_finite()
                    || (min_piv > R::ZERO && scale * det_s.abs() <= min_piv)
                {
                    return Err(SolveError::singular(sym_perm[piv_u]));
                }

                d[k] = d0;
                d[k + 1] = d1;
                d_off[k] = e_wu;
                pivot_size[k] = 2;
                pivot_size[k + 1] = 0;
                num_2x2 += 1;

                // Union of active neighbors of `piv_u` and `piv_w`.
                let mut union_front: Vec<BkUnionEntry<R>> =
                    Vec::with_capacity(col_u.len() + col_w.len());

                for (v, val) in col_u {
                    if eliminated[v] || val == Complex::<R>::ZERO {
                        continue;
                    }

                    mark[v] = union_front.len();
                    union_front.push(BkUnionEntry {
                        v,
                        a_vu: val,
                        a_vw: Complex::<R>::ZERO,
                        l0: Complex::<R>::ZERO,
                        l1: Complex::<R>::ZERO,
                    });
                }

                for (v, val) in col_w {
                    if eliminated[v] || val == Complex::<R>::ZERO {
                        continue;
                    }

                    let slot = mark[v];

                    if slot != NONE {
                        union_front[slot].a_vw = val;
                    } else {
                        mark[v] = union_front.len();
                        union_front.push(BkUnionEntry {
                            v,
                            a_vu: Complex::<R>::ZERO,
                            a_vw: val,
                            l0: Complex::<R>::ZERO,
                            l1: Complex::<R>::ZERO,
                        });
                    }
                }

                for entry in &union_front {
                    mark[entry.v] = NONE;
                }

                // Compute `[L_{v, k}, L_{v, k+1}] = [a_vu, a_vw] * D_2⁻¹` (unconjugated!):
                //   L_{v, k}   = ( b_s * a_vu - e_s * a_vw) / (scale * det_s)
                //   L_{v, k+1} = (-e_s * a_vu + a_s * a_vw) / (scale * det_s)
                let scale_c = Complex::new(scale, R::ZERO);

                for entry in &mut union_front {
                    let num0 = Arithmetic::mul_add(
                        -e_s,
                        entry.a_vw,
                        KernelScalar::mul_fast(b_s, entry.a_vu),
                    );
                    let num1 = Arithmetic::mul_add(
                        -e_s,
                        entry.a_vu,
                        KernelScalar::mul_fast(a_s, entry.a_vw),
                    );
                    entry.l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_s), scale_c);
                    entry.l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_s), scale_c);

                    if !entry.l0.is_finite() || !entry.l1.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    if entry.l0 != Complex::<R>::ZERO {
                        raw_l[k].push((entry.v, entry.l0));
                    }

                    if entry.l1 != Complex::<R>::ZERO {
                        raw_l[k + 1].push((entry.v, entry.l1));
                    }
                }

                // Rank-2 complex-symmetric Schur update (unconjugated!):
                //   A[vi, vj] -= a_vi_u * l_vj_0 + a_vi_w * l_vj_1.
                for entry in &union_front {
                    let upd = Arithmetic::mul_add(
                        entry.a_vu,
                        entry.l0,
                        KernelScalar::mul_fast(entry.a_vw, entry.l1),
                    );
                    diag[entry.v] -= upd;

                    if !diag[entry.v].is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                }

                for (j_idx, ej) in union_front.iter().enumerate() {
                    let adj_vj = &mut adj[ej.v];
                    adj_vj.retain(|&(v, _)| !eliminated[v]);

                    for (slot, &(v, _)) in adj_vj.iter().enumerate() {
                        mark[v] = slot;
                    }

                    let neg_l0 = -ej.l0;
                    let neg_l1 = -ej.l1;

                    for (i_idx, ei) in union_front.iter().enumerate() {
                        if i_idx == j_idx {
                            continue;
                        }

                        let delta = Arithmetic::mul_add(
                            ei.a_vu,
                            neg_l0,
                            KernelScalar::mul_fast(ei.a_vw, neg_l1),
                        );
                        let slot = mark[ei.v];

                        if slot != NONE {
                            adj_vj[slot].1 += delta;
                        } else if delta != Complex::<R>::ZERO {
                            mark[ei.v] = adj_vj.len();
                            adj_vj.push((ei.v, delta));
                        }
                    }

                    for &(v, _) in adj_vj.iter() {
                        mark[v] = NONE;
                    }
                }

                k += 2;
            }
        }
    }

    // Assemble final permuted strict-lower CSC factor `L` in finalized pivot coordinates.
    let mut total_perm = Vec::with_capacity(n);

    for &v in &order {
        total_perm.push(sym_perm[v]);
    }

    let mut l_col_ptrs = Vec::with_capacity(n + 1);
    let mut l_row_indices = Vec::new();
    let mut l_values = Vec::new();
    l_col_ptrs.push(0usize);

    for col_entries in &mut raw_l {
        for (v, _) in col_entries.iter_mut() {
            *v = inv_order[*v];
        }

        col_entries.sort_unstable_by_key(|&(row, _)| row);

        for &(row, val) in col_entries.iter() {
            l_row_indices.push(row);
            l_values.push(val);
        }

        l_col_ptrs.push(l_values.len());
    }

    Ok(DynamicBkComplexSymFactor {
        perm: total_perm,
        l_col_ptrs,
        l_row_indices,
        l_values,
        d,
        d_off,
        pivot_size,
        num_2x2,
    })
}

// ---------------------------------------------------------------------------
// Symbolic elimination-tree and supernode construction helpers
// ---------------------------------------------------------------------------

#[inline]
fn ereach_row<I: SparseIndex>(
    k: usize,
    b_col_k: &[PermutedSymEntry<I>],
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

fn partitioned_amd_order<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    is_primal: &[bool],
) -> Vec<usize> {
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

#[derive(Clone, Copy)]
struct TempSnode {
    start: usize,
    end: usize,
    nz: usize,
    trap: usize,
}

fn amalgamate_supernodes(n: usize, etree: &[usize], l_col_ptrs: &[usize]) -> (Vec<usize>, usize) {
    if n == 0 {
        return (vec![0], 0);
    }

    let total_l_nnz = l_col_ptrs[n];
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

            let allow_merge = added_zeros == 0
                || (allow_relax
                    && (new_w <= RELAX_WIDTH_SMALL
                        || (new_w <= RELAX_WIDTH_MED
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(25))
                        || (new_w <= RELAX_WIDTH_LARGE
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(10))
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
        let w = s.end - s.start;

        if w > max_w {
            max_w = w;
        }

        col_ptrs.push(s.end);
    }

    debug_assert_eq!(*col_ptrs.last().unwrap(), n);
    (col_ptrs, max_w)
}

#[allow(clippy::too_many_arguments)]
fn build_supernodal_symbolic<I: SparseIndex>(
    n: usize,
    etree: &[usize],
    b_col_ptrs: &[usize],
    b_entries: &[PermutedSymEntry<I>],
    l_col_ptrs: &[usize],
    l_row_indices: &[I],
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

    for (s, slot) in parent.iter_mut().enumerate() {
        let last_col = col_ptrs[s + 1] - 1;
        let p_col = etree[last_col];

        if p_col != NONE {
            let p_snode = col_to_snode[p_col];
            debug_assert!(p_snode > s);
            *slot = p_snode;
        }
    }

    let mut row_ptrs = Vec::with_capacity(num_snodes + 1);
    let mut rows = Vec::new();
    let mut val_ptrs = Vec::with_capacity(num_snodes + 1);
    row_ptrs.push(0usize);
    val_ptrs.push(0usize);

    let mut total_vals = 0usize;
    let mut max_panel_rows = 0usize;
    let mut max_offdiag_rows = 0usize;

    for s in 0..num_snodes {
        let c0 = col_ptrs[s];
        let c1 = col_ptrs[s + 1];
        let w = c1 - c0;
        let tail_start = l_col_ptrs[c1 - 1];
        let tail_end = l_col_ptrs[c1];
        let h = tail_end - tail_start;
        let m = w + h;

        rows.reserve(m);
        rows.extend(c0..c1);

        for &r_i in &l_row_indices[tail_start..tail_end] {
            rows.push(r_i.to_usize());
        }

        row_ptrs.push(rows.len());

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
        };
        total_lower
    ];
    let mut lower_cursor = lower_ptrs[..num_snodes].to_vec();

    for col in 0..n {
        let r = col;

        for entry in &b_entries[b_col_ptrs[col]..b_col_ptrs[col + 1]] {
            let c = entry.row.to_usize();
            let s = col_to_snode[c];
            let c0 = col_ptrs[s];
            let c1 = col_ptrs[s + 1];
            let w = c1 - c0;
            let r0 = row_ptrs[s];
            let r1 = row_ptrs[s + 1];
            let m = r1 - r0;

            let local_c = c - c0;
            let local_r = if r < c1 {
                r - c0
            } else {
                let pos = rows[r0 + w..r1]
                    .binary_search(&r)
                    .expect("lower input entry must lie in supernode row structure");
                w + pos
            };

            let dst = lower_cursor[s];
            lower_entries[dst] = LowerPanelEntry {
                panel_offset: local_c * m + local_r,
                src_offset: entry.src_offset,
                mirror_offset: entry.mirror_offset,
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
