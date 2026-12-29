//! Spectre APS-style dense-row/column Schur separation for high-degree global hub nets.
//!
//! Post-layout DSPF and power-delivery-network (PDN) circuit matrices frequently contain a handful
//! of high-degree global hub nets (`VDD`, `VSS`, clock, or global bias buses) coupled to hundreds
//! or thousands of sparse local subcircuits. Factoring such a matrix directly with AMD/COLAMD LU
//! merges decoupled subcircuits into a single strongly connected component and produces severe
//! fill-in in `L` and `U`.
//!
//! [`SymbolicSchurBorder`] automatically detects (or accepts explicitly specified) global hub
//! nodes, partitions the system into sparse interior `A_ii` and compact border `A_bb`, and
//! precomputes zero-copy source-value gather maps. [`SchurBorderSolver`] factors `A_ii` with
//! [`SparseLu`], forms and factors the small dense Schur complement
//! `S = A_bb - A_bi A_ii^{-1} A_ib` using self-contained partial-pivoting LU, and supports fast
//! zero-symbolic-rebuild [`SchurBorderSolver::refactor`] plus `NoTrans`, `Trans`, and `ConjTrans`
//! single- and multi-RHS solves.
#![forbid(unsafe_code)]

use std::cmp::Reverse;

use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, Ordering, RefactorStatus, SparseLu, SymbolicLu};
use gemmstone_core::{
    Arithmetic, ConjTrans, Executor, Factorization, Float, KernelScalar, LANE_ALIGN, Magnitude,
    MatrixView, MatrixViewMut, MemBuffer, MemStack, Preconditioner, ProductAccumulator, Scratch,
    SolveError, StackReq, StructureError, VectorView, VectorViewMut, Zero, checked_count,
};
use gemmstone_matrix::Mat;

/// Configuration for [`SymbolicSchurBorder::analyze`] and [`SchurBorderSolver`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct SchurBorderOptions {
    /// Explicit undirected off-diagonal degree cutoff for hub selection.
    ///
    /// When `None`, automatic detection selects nodes with
    /// `deg(i) >= min_auto_degree.max((degree_ratio * avg_degree) as usize)`.
    pub degree_threshold: Option<usize>,
    /// Multiplier over the mean undirected node degree used for automatic hub detection
    /// (default `8.0`).
    pub degree_ratio: f64,
    /// Minimum absolute undirected degree required for automatic hub detection (default `32`).
    pub min_auto_degree: usize,
    /// Maximum fraction of `n` allowed in the dense border block (default `0.25`).
    pub max_border_fraction: f64,
    /// Caller-forced border node indices (e.g., known `VDD` / `VSS` / clock bus indices).
    pub explicit_border_nodes: Vec<usize>,
    /// Symbolic ordering and numeric pivot policy for the interior [`SparseLu`] solver
    /// (defaults to `Ordering::Amd`, `use_btf: true`).
    pub interior_options: LuOptions,
}

impl Default for SchurBorderOptions {
    fn default() -> Self {
        Self {
            degree_threshold: None,
            degree_ratio: 8.0,
            min_auto_degree: 32,
            max_border_fraction: 0.25,
            explicit_border_nodes: Vec::new(),
            interior_options: LuOptions::new(Ordering::Amd, true),
        }
    }
}

impl SchurBorderOptions {
    /// Return a copy with `degree_threshold` updated.
    #[inline]
    pub fn with_degree_threshold(mut self, degree_threshold: Option<usize>) -> Self {
        self.degree_threshold = degree_threshold;
        self
    }

    /// Return a copy with `degree_ratio` updated.
    #[inline]
    pub fn with_degree_ratio(mut self, degree_ratio: f64) -> Self {
        self.degree_ratio = degree_ratio;
        self
    }

    /// Return a copy with `min_auto_degree` updated.
    #[inline]
    pub fn with_min_auto_degree(mut self, min_auto_degree: usize) -> Self {
        self.min_auto_degree = min_auto_degree;
        self
    }

    /// Return a copy with `max_border_fraction` updated.
    #[inline]
    pub fn with_max_border_fraction(mut self, max_border_fraction: f64) -> Self {
        self.max_border_fraction = max_border_fraction;
        self
    }

    /// Return a copy with `explicit_border_nodes` updated.
    #[inline]
    pub fn with_explicit_border_nodes(mut self, explicit_border_nodes: Vec<usize>) -> Self {
        self.explicit_border_nodes = explicit_border_nodes;
        self
    }

    /// Return a copy with `interior_options` updated.
    #[inline]
    pub fn with_interior_options(mut self, interior_options: LuOptions) -> Self {
        self.interior_options = interior_options;
        self
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `degree_ratio` is non-finite or negative,
    /// `max_border_fraction` is non-finite or outside `[0.0, 1.0]`, or
    /// `interior_options.numeric` fails validation.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.degree_ratio.is_finite() || self.degree_ratio < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "degree_ratio",
                requirement: "finite and nonnegative",
            });
        }

        if !self.max_border_fraction.is_finite()
            || self.max_border_fraction < 0.0
            || self.max_border_fraction > 1.0
        {
            return Err(SolveError::InvalidOption {
                name: "max_border_fraction",
                requirement: "finite and in [0.0, 1.0]",
            });
        }

        self.interior_options.numeric.validate()
    }
}

/// Structural and fill-in diagnostics reported by [`SchurBorderSolver::stats`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchurBorderStats {
    /// Total system dimension `n`.
    pub dim: usize,
    /// Sparse interior block dimension `n_i`.
    pub interior_dim: usize,
    /// Dense Schur border block dimension `n_b`.
    pub border_dim: usize,
    /// Global node indices automatically detected as high-degree hubs and placed in the border.
    pub detected_hub_nodes: Vec<usize>,
    /// Number of stored nonzeros in the original matrix.
    pub original_nnz: usize,
    /// Number of stored nonzeros in the interior block `A_ii`.
    pub interior_nnz: usize,
    /// Total stored factor entries (`L + U + off-diagonal BTF`) of the interior [`SparseLu`].
    pub interior_factor_nnz: usize,
    /// Dense entries (`border_dim * border_dim`) stored in the factored Schur complement `S`.
    pub schur_dense_entries: usize,
    /// Combined factor storage (`interior_factor_nnz + schur_dense_entries`).
    pub total_factor_entries: usize,
}

/// Reusable symbolic partition, interior [`SymbolicLu`] plan, and precomputed source-value gather
/// maps for [`SchurBorderSolver`].
#[derive(Clone, Debug)]
pub struct SymbolicSchurBorder {
    orig_major: Major,
    orig_dim: usize,
    orig_nnz: usize,
    orig_pattern_hash: u128,
    options: SchurBorderOptions,
    interior_nodes: Vec<usize>,
    border_nodes: Vec<usize>,
    detected_hub_nodes: Vec<usize>,
    interior_pattern: CompressedPattern<usize>,
    interior_symbolic: SymbolicLu<usize>,
    interior_src: Vec<usize>,
    // Sparse A_ib (n_i x n_b) in CSC: column j (0..n_b) holds (local_row_i, orig_val_offset).
    ib_col_ptrs: Vec<usize>,
    ib_row_idx: Vec<usize>,
    ib_src: Vec<usize>,
    // Sparse A_bi (n_b x n_i) in CSR: row i (0..n_b) holds (local_col_i, orig_val_offset).
    bi_row_ptrs: Vec<usize>,
    bi_col_idx: Vec<usize>,
    bi_src: Vec<usize>,
    // Entries of A_bb (n_b x n_b): (local_row_b, local_col_b, orig_val_offset).
    bb_entries: Vec<(usize, usize, usize)>,
}

impl SymbolicSchurBorder {
    /// Analyze a square compressed sparsity pattern, detect high-degree global hub nodes,
    /// partition the matrix into interior `A_ii` and border `A_bb`, and prepare symbolic LU
    /// analysis on `A_ii` together with zero-allocation value gather maps.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::NonSquare`]
    /// if `pattern` is not square, [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOutOfBounds`] if any index in `options.explicit_border_nodes` is
    /// `>= pattern.nrows()`, [`SolveError::Shape`] if `border_dim * border_dim` overflows layout
    /// bounds, or propagates [`SolveError`] from [`SymbolicLu::analyze`].
    pub fn analyze<I: SparseIndex>(
        pattern: &CompressedPattern<I>,
        options: SchurBorderOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = pattern.nrows();
        let orig_major = pattern.major();
        let orig_nnz = pattern.nnz();
        let orig_pattern_hash = pattern.pattern_hash();

        let (csc_pattern, src_remap) = pattern.to_major_with_perm(Major::Col)?;

        // Compute exact undirected off-diagonal degree deg(i) in A + A^T.
        let deg = compute_undirected_degrees(&csc_pattern);
        let avg_degree = if n == 0 {
            0.0
        } else {
            deg.iter().sum::<usize>() as f64 / n as f64
        };

        let mut is_border = vec![false; n];
        let mut explicit_count = 0usize;

        for &node in &options.explicit_border_nodes {
            let slot = is_border
                .get_mut(node)
                .ok_or(StructureError::IndexOutOfBounds {
                    index: node,
                    bound: n,
                })?;

            if !*slot {
                *slot = true;
                explicit_count += 1;
            }
        }

        let threshold = match options.degree_threshold {
            Some(t) => t,
            None => options
                .min_auto_degree
                .max((options.degree_ratio * avg_degree) as usize),
        };

        let max_border = ((options.max_border_fraction * n as f64).floor() as usize).min(n);
        let auto_budget = max_border.saturating_sub(explicit_count);

        let mut candidates: Vec<usize> = (0..n)
            .filter(|&i| !is_border[i] && deg[i] >= threshold)
            .collect();
        candidates.sort_unstable_by_key(|&i| (Reverse(deg[i]), i));
        candidates.truncate(auto_budget);

        for &node in &candidates {
            is_border[node] = true;
        }

        candidates.sort_unstable();
        let detected_hub_nodes = candidates;

        let mut interior_nodes = Vec::with_capacity(n);
        let mut border_nodes = Vec::new();
        let mut local_idx = vec![0usize; n];

        for (node, &border) in is_border.iter().enumerate() {
            if border {
                local_idx[node] = border_nodes.len();
                border_nodes.push(node);
            } else {
                local_idx[node] = interior_nodes.len();
                interior_nodes.push(node);
            }
        }

        let n_i = interior_nodes.len();
        let n_b = border_nodes.len();
        checked_count(n_b, n_b)?;
        checked_count(n_i, n_b)?;

        let mut ii_ptrs = Vec::with_capacity(n_i + 1);
        let mut ii_rows = Vec::new();
        let mut interior_src = Vec::new();
        ii_ptrs.push(0);

        let mut ib_col_ptrs = Vec::with_capacity(n_b + 1);
        let mut ib_row_idx = Vec::new();
        let mut ib_src = Vec::new();
        ib_col_ptrs.push(0);

        let mut bi_rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_b];
        let mut bb_entries = Vec::new();

        for col in 0..n {
            let col_is_border = is_border[col];
            let col_local = local_idx[col];

            for pos in csc_pattern.lane_range(col) {
                let row = csc_pattern.indices()[pos].to_usize();
                let orig_src = src_remap.as_ref().map_or(pos, |m| m[pos]);

                match (is_border[row], col_is_border) {
                    (false, false) => {
                        ii_rows.push(local_idx[row]);
                        interior_src.push(orig_src);
                    }
                    (false, true) => {
                        ib_row_idx.push(local_idx[row]);
                        ib_src.push(orig_src);
                    }
                    (true, false) => {
                        bi_rows[local_idx[row]].push((col_local, orig_src));
                    }
                    (true, true) => {
                        bb_entries.push((local_idx[row], col_local, orig_src));
                    }
                }
            }

            if col_is_border {
                ib_col_ptrs.push(ib_row_idx.len());
            } else {
                ii_ptrs.push(ii_rows.len());
            }
        }

        let total_bi: usize = bi_rows.iter().map(Vec::len).sum();
        let mut bi_row_ptrs = Vec::with_capacity(n_b + 1);
        let mut bi_col_idx = Vec::with_capacity(total_bi);
        let mut bi_src = Vec::with_capacity(total_bi);
        bi_row_ptrs.push(0);

        for row_entries in bi_rows {
            for (c_i, src) in row_entries {
                bi_col_idx.push(c_i);
                bi_src.push(src);
            }
            bi_row_ptrs.push(bi_col_idx.len());
        }

        let interior_pattern = CompressedPattern::new(Major::Col, n_i, n_i, ii_ptrs, ii_rows)?;
        let mut sym_scratch = MemBuffer::new(StackReq::EMPTY);
        let interior_symbolic = SymbolicLu::analyze(
            &interior_pattern,
            options.interior_options.symbolic,
            Executor::Seq,
            &mut sym_scratch,
        )?;

        Ok(Self {
            orig_major,
            orig_dim: n,
            orig_nnz,
            orig_pattern_hash,
            options,
            interior_nodes,
            border_nodes,
            detected_hub_nodes,
            interior_pattern,
            interior_symbolic,
            interior_src,
            ib_col_ptrs,
            ib_row_idx,
            ib_src,
            bi_row_ptrs,
            bi_col_idx,
            bi_src,
            bb_entries,
        })
    }

    /// Total dimension `n` of the analyzed matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.orig_dim
    }

    /// Number of stored nonzeros in the analyzed pattern.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.orig_nnz
    }

    /// Dimension `n_i` of the sparse interior block `A_ii`.
    #[inline]
    pub fn interior_dim(&self) -> usize {
        self.interior_nodes.len()
    }

    /// Dimension `n_b` of the dense Schur border block `A_bb`.
    #[inline]
    pub fn border_dim(&self) -> usize {
        self.border_nodes.len()
    }

    /// Sorted global indices assigned to the dense border block.
    #[inline]
    pub fn border_nodes(&self) -> &[usize] {
        &self.border_nodes
    }

    /// Sorted global indices assigned to the sparse interior block.
    #[inline]
    pub fn interior_nodes(&self) -> &[usize] {
        &self.interior_nodes
    }

    /// Sorted global indices automatically detected as high-degree hub nodes.
    #[inline]
    pub fn detected_hub_nodes(&self) -> &[usize] {
        &self.detected_hub_nodes
    }

    /// Symbolic LU plan computed on the interior block `A_ii`.
    #[inline]
    pub fn interior_symbolic(&self) -> &SymbolicLu<usize> {
        &self.interior_symbolic
    }

    /// Sparsity pattern of the interior CSC block `A_ii`.
    #[inline]
    pub fn interior_pattern(&self) -> &CompressedPattern<usize> {
        &self.interior_pattern
    }

    /// Configuration options used during symbolic analysis.
    #[inline]
    pub fn options(&self) -> &SchurBorderOptions {
        &self.options
    }

    fn check_view<T: KernelScalar, I: SparseIndex>(
        &self,
        mat: CompressedView<'_, T, I>,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if mat.nrows() != self.orig_dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.orig_dim, self.orig_dim),
                actual: mat.shape(),
            });
        }

        if mat.major() != self.orig_major
            || mat.nnz() != self.orig_nnz
            || mat.pattern_hash() != self.orig_pattern_hash
        {
            return Err(SolveError::SymbolicMismatch);
        }

        Ok(())
    }
}

/// Direct sparse-plus-dense-border Schur complement solver for matrices with global hub nets.
///
/// Supports real (`f32`, `f64`) and complex (`Complex32`, `Complex64`) systems, fast
/// zero-symbolic-rebuild [`Self::refactor`], single- and multi-RHS solves in `NoTrans`, `Trans`,
/// and `ConjTrans` modes, and implements both [`Factorization`] and [`Preconditioner`].
pub struct SchurBorderSolver<T: KernelScalar> {
    symbolic: SymbolicSchurBorder,
    interior_values: Vec<T>,
    ib_values: Vec<T>,
    bi_values: Vec<T>,
    interior_lu: Option<SparseLu<T, usize>>,
    // Column-major dense LU of S = A_bb - A_bi A_ii^{-1} A_ib (length border_dim * border_dim).
    schur_lu: Vec<T>,
    schur_piv: Vec<usize>,
    // Reusable column-major workspace (n_i * n_b) for X = A_ii^{-1} A_ib during factor/refactor.
    schur_work: Vec<T>,
    lu_scratch: MemBuffer,
}

impl<T: KernelScalar> Clone for SchurBorderSolver<T> {
    fn clone(&self) -> Self {
        Self {
            symbolic: self.symbolic.clone(),
            interior_values: self.interior_values.clone(),
            ib_values: self.ib_values.clone(),
            bi_values: self.bi_values.clone(),
            interior_lu: self.interior_lu.clone(),
            schur_lu: self.schur_lu.clone(),
            schur_piv: self.schur_piv.clone(),
            schur_work: self.schur_work.clone(),
            lu_scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }
}

impl<T: KernelScalar> core::fmt::Debug for SchurBorderSolver<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SchurBorderSolver")
            .field("dim", &self.symbolic.dim())
            .field("interior_dim", &self.symbolic.interior_dim())
            .field("border_dim", &self.symbolic.border_dim())
            .field("has_interior_lu", &self.interior_lu.is_some())
            .field("lu_scratch_bytes", &self.lu_scratch.len())
            .finish()
    }
}

impl<T: KernelScalar> SchurBorderSolver<T> {
    /// Numerically factor a matrix matching `symbolic`, assembling and factoring the dense Schur
    /// complement `S = A_bb - A_bi A_ii^{-1} A_ib` via batched multi-RHS interior solves.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`],
    /// [`SolveError::DimensionMismatch`], or [`SolveError::SymbolicMismatch`] if `mat` does not
    /// match `symbolic`, [`SolveError::NonFinite`] if `mat` contains NaN or infinity,
    /// [`SolveError::singular`] if `A_ii` or `S` is singular, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn factor<I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicSchurBorder,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        symbolic.check_view(mat)?;

        let values = mat.values();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }

        let n_i = symbolic.interior_dim();
        let n_b = symbolic.border_dim();

        let mut interior_values = vec![T::ZERO; symbolic.interior_src.len()];
        gather_values(values, &symbolic.interior_src, &mut interior_values);

        let mut ib_values = vec![T::ZERO; symbolic.ib_src.len()];
        gather_values(values, &symbolic.ib_src, &mut ib_values);

        let mut bi_values = vec![T::ZERO; symbolic.bi_src.len()];
        gather_values(values, &symbolic.bi_src, &mut bi_values);

        let factor_req = symbolic.interior_symbolic.factor_scratch_req::<T>(exec);
        let solve_req = if n_i > 0 && n_b > 0 {
            symbolic.interior_symbolic.solve_scratch_req::<T>(n_b, exec)
        } else {
            StackReq::EMPTY
        };
        let mut lu_scratch = MemBuffer::new(factor_req.or(solve_req));

        let interior_lu = if n_i > 0 {
            let interior_view =
                CompressedView::from_parts(&symbolic.interior_pattern, &interior_values)?;
            let lu = SparseLu::factor(
                interior_view,
                &symbolic.interior_symbolic,
                symbolic.options.interior_options.numeric,
                exec,
                &mut lu_scratch,
            )
            .map_err(|err| err.map_pivot(|p| symbolic.interior_nodes[p]))?;
            Some(lu)
        } else {
            None
        };

        let mut schur_lu = vec![T::ZERO; n_b * n_b];
        let mut schur_piv = vec![0usize; n_b];
        let mut schur_work = vec![T::ZERO; n_i * n_b];

        if n_b > 0 {
            assemble_and_factor_schur(
                symbolic,
                values,
                &ib_values,
                &bi_values,
                interior_lu.as_ref(),
                &mut schur_work,
                &mut schur_lu,
                &mut schur_piv,
                exec,
                &mut lu_scratch,
            )?;
        }

        Ok(Self {
            symbolic: symbolic.clone(),
            interior_values,
            ib_values,
            bi_values,
            interior_lu,
            schur_lu,
            schur_piv,
            schur_work,
            lu_scratch,
        })
    }

    /// Refactor the system with updated numeric values sharing the exact same sparsity pattern,
    /// performing zero symbolic analysis and reusing interior [`SparseLu`] and dense Schur buffers.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`],
    /// [`SolveError::DimensionMismatch`], or [`SolveError::SymbolicMismatch`] if `mat` does not
    /// match the analyzed pattern, [`SolveError::InvalidFactorization`] if a previous refactor
    /// left the interior factor invalidated, [`SolveError::NonFinite`] if `mat` contains NaN or
    /// infinity, [`SolveError::singular`] if `A_ii` or `S` is singular, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn refactor<I: SparseIndex>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        exec: Executor<'_>,
    ) -> Result<RefactorStatus, SolveError> {
        exec.check_cancelled()?;
        self.symbolic.check_view(mat)?;
        self.refactor_values_unchecked(mat.values(), exec)
    }

    /// Pattern-locked counterpart of [`Self::refactor`] accepting a flat value slice aligned with
    /// the analyzed sparsity pattern (length `self.symbolic().nnz()`), skipping CSC pattern
    /// equality validation on warm Newton iterations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::Structure`] if
    /// `values.len() != self.symbolic().nnz()`, [`SolveError::InvalidFactorization`] if a previous
    /// refactor left the interior factor invalidated, [`SolveError::NonFinite`] if `values`
    /// contains NaN or infinity, [`SolveError::singular`] if `A_ii` or `S` is singular, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn refactor_slots(
        &mut self,
        values: &[T],
        exec: Executor<'_>,
    ) -> Result<RefactorStatus, SolveError> {
        exec.check_cancelled()?;
        let expected = self.symbolic.nnz();
        if values.len() != expected {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: expected,
                values_len: values.len(),
            }
            .into());
        }
        self.refactor_values_unchecked(values, exec)
    }

    fn refactor_values_unchecked(
        &mut self,
        values: &[T],
        exec: Executor<'_>,
    ) -> Result<RefactorStatus, SolveError> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }

        let n_i = self.symbolic.interior_dim();
        let n_b = self.symbolic.border_dim();

        gather_values(
            values,
            &self.symbolic.interior_src,
            &mut self.interior_values,
        );
        gather_values(values, &self.symbolic.ib_src, &mut self.ib_values);
        gather_values(values, &self.symbolic.bi_src, &mut self.bi_values);

        let status = if n_i > 0 {
            let lu = self
                .interior_lu
                .take()
                .ok_or(SolveError::InvalidFactorization)?;
            let interior_view =
                CompressedView::from_parts(&self.symbolic.interior_pattern, &self.interior_values)?;
            let lu = lu
                .refactor(interior_view, exec, &mut self.lu_scratch)
                .map_err(|err| err.map_pivot(|p| self.symbolic.interior_nodes[p]))?;
            let st = lu.status().unwrap_or(RefactorStatus::Reused);
            self.interior_lu = Some(lu);
            st
        } else {
            RefactorStatus::Reused
        };

        if n_b > 0 {
            let prev_piv = if n_i == 0 {
                Some(self.schur_piv.clone())
            } else {
                None
            };

            assemble_and_factor_schur(
                &self.symbolic,
                values,
                &self.ib_values,
                &self.bi_values,
                self.interior_lu.as_ref(),
                &mut self.schur_work,
                &mut self.schur_lu,
                &mut self.schur_piv,
                exec,
                &mut self.lu_scratch,
            )?;

            if let Some(old) = prev_piv {
                return Ok(if old == self.schur_piv {
                    RefactorStatus::Reused
                } else {
                    RefactorStatus::Repivoted
                });
            }
        }

        Ok(status)
    }

    /// Total dimension `n` of the factored linear system.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Borrow the underlying [`SymbolicSchurBorder`] plan.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicSchurBorder {
        &self.symbolic
    }

    /// Report structural partition and factor fill-in statistics.
    pub fn stats(&self) -> SchurBorderStats {
        let interior_factor_nnz = self
            .interior_lu
            .as_ref()
            .map_or(0, |lu| lu.l_nnz() + lu.u_nnz() + lu.off_diag_nnz());
        let border_dim = self.symbolic.border_dim();
        let schur_dense_entries = border_dim.saturating_mul(border_dim);

        SchurBorderStats {
            dim: self.symbolic.dim(),
            interior_dim: self.symbolic.interior_dim(),
            border_dim,
            detected_hub_nodes: self.symbolic.detected_hub_nodes.clone(),
            original_nnz: self.symbolic.orig_nnz,
            interior_nnz: self.symbolic.interior_pattern.nnz(),
            interior_factor_nnz,
            schur_dense_entries,
            total_factor_entries: interior_factor_nnz.saturating_add(schur_dense_entries),
        }
    }

    /// Transient scratch required by [`Self::solve_in_place`] for `nrhs` right-hand sides.
    pub fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        let n = self.symbolic.dim();
        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let n_i = self.symbolic.interior_dim();
        let n_b = self.symbolic.border_dim();

        if n_b == 0 {
            return self
                .interior_lu
                .as_ref()
                .map_or(StackReq::EMPTY, |lu| lu.solve_scratch_req(nrhs, exec));
        }

        if n_i == 0 {
            return StackReq::new_aligned::<T>(n_b, LANE_ALIGN);
        }

        let y_req = StackReq::new_aligned::<T>(n_i.saturating_mul(nrhs), LANE_ALIGN);
        let w_req = StackReq::new_aligned::<T>(n_i.saturating_mul(nrhs), LANE_ALIGN);
        let rb_req = StackReq::new_aligned::<T>(n_b.saturating_mul(nrhs), LANE_ALIGN);
        let lu_req = self
            .interior_lu
            .as_ref()
            .map_or(StackReq::EMPTY, |lu| lu.solve_scratch_req(nrhs, exec));

        y_req.and(w_req).and(rb_req).and(lu_req)
    }

    /// Solve `A * x = rhs` for a single contiguous right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::NonFinite`] if
    /// `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        self.solve_vec_mode(ConjTrans::NoTrans, rhs)
    }

    /// Solve `A^T * x = rhs` for a single contiguous right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::NonFinite`] if
    /// `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_trans(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        self.solve_vec_mode(ConjTrans::Trans, rhs)
    }

    /// Solve `A^H * x = rhs` for a single contiguous right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::NonFinite`] if
    /// `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_conj_trans(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        self.solve_vec_mode(ConjTrans::ConjTrans, rhs)
    }

    /// Solve `op(A) * X = rhs` for a multi-RHS matrix view, returning a newly allocated [`Mat`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::NonFinite`] if
    /// `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_mat(&self, mode: ConjTrans, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        gemmstone_matrix::solve::solve_trans(self, mode, rhs)
    }

    /// Solve `op(A) * x = rhs` in place for a strided vector view with caller-provided scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.dim()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`]
    /// on numeric overflow.
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_in_place(rhs.into_matrix(), mode, exec, scratch)
    }

    /// Solve `op(A) * X = rhs` in place for one or more right-hand sides with caller-provided
    /// scratch and zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.nrows() != self.dim()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`]
    /// on numeric overflow.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs, mode, exec, scratch.into())
    }

    fn solve_vec_mode(&self, mode: ConjTrans, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        let n = self.dim();
        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        let mut out = rhs.to_vec();
        let mut buf = MemBuffer::new(self.solve_scratch_req(1, Executor::Seq));
        self.solve_vec_in_place(
            VectorViewMut::from_slice(&mut out),
            mode,
            Executor::Seq,
            &mut buf,
        )?;

        Ok(out)
    }
}

impl<T: KernelScalar> Factorization<T> for SchurBorderSolver<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        SchurBorderSolver::solve_scratch_req(self, nrhs, exec)
    }

    fn solve_with_scratch(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.symbolic.dim();
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let n_i = self.symbolic.interior_dim();
        let n_b = self.symbolic.border_dim();

        // Fast pass-through when there are no border nodes.
        if n_b == 0 {
            let lu = self
                .interior_lu
                .as_ref()
                .ok_or(SolveError::InvalidFactorization)?;
            return lu.solve_in_place(rhs, mode, exec, scratch);
        }

        // Pure dense border case when all nodes are in the border.
        if n_i == 0 {
            let stack = scratch.try_as_stack(self.solve_scratch_req(nrhs, exec))?;
            let (mut col_buf, _) = stack.make_aligned_with::<T>(n_b, LANE_ALIGN, |_| T::ZERO);

            for col in 0..nrhs {
                exec.check_cancelled()?;
                for row in 0..n_b {
                    let v = rhs[(row, col)];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    col_buf[row] = v;
                }

                solve_dense_lu_col(n_b, &self.schur_lu, &self.schur_piv, mode, &mut col_buf)?;

                for row in 0..n_b {
                    rhs[(row, col)] = col_buf[row];
                }
            }

            return Ok(());
        }

        let lu = self
            .interior_lu
            .as_ref()
            .ok_or(SolveError::InvalidFactorization)?;
        let stack = scratch.try_as_stack(self.solve_scratch_req(nrhs, exec))?;

        let (mut y_i, stack) =
            stack.make_aligned_with::<T>(n_i.saturating_mul(nrhs), LANE_ALIGN, |_| T::ZERO);
        let (mut w_i, stack) =
            stack.make_aligned_with::<T>(n_i.saturating_mul(nrhs), LANE_ALIGN, |_| T::ZERO);
        let (mut r_b, stack) =
            stack.make_aligned_with::<T>(n_b.saturating_mul(nrhs), LANE_ALIGN, |_| T::ZERO);

        // 1. Gather interior and border blocks of the right-hand side.
        for col in 0..nrhs {
            let y_col = &mut y_i[col * n_i..(col + 1) * n_i];
            for (li, &orig_i) in self.symbolic.interior_nodes.iter().enumerate() {
                let v = rhs[(orig_i, col)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                y_col[li] = v;
            }

            let rb_col = &mut r_b[col * n_b..(col + 1) * n_b];
            for (lb, &orig_b) in self.symbolic.border_nodes.iter().enumerate() {
                let v = rhs[(orig_b, col)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                rb_col[lb] = v;
            }
        }

        // 2. Interior solve: y_i = op(A_ii)^{-1} b_i.
        lu.solve_in_place(
            MatrixViewMut::from_col_major(&mut y_i, n_i, nrhs)?,
            mode,
            exec,
            &mut *stack,
        )?;

        // 3. Reduce border RHS:
        //    NoTrans:   r_b = b_b - A_bi * y_i
        //    Trans:     r_b = b_b - A_ib^T * y_i
        //    ConjTrans: r_b = b_b - A_ib^H * y_i
        for col in 0..nrhs {
            let y_col = &y_i[col * n_i..(col + 1) * n_i];
            let rb_col = &mut r_b[col * n_b..(col + 1) * n_b];

            match mode {
                ConjTrans::NoTrans => {
                    for (row_b, rb_slot) in rb_col.iter_mut().enumerate() {
                        let s = self.symbolic.bi_row_ptrs[row_b];
                        let e = self.symbolic.bi_row_ptrs[row_b + 1];
                        let mut acc = ProductAccumulator::<T>::new();
                        acc.add_term(*rb_slot);

                        for (&c_i, &val) in self.symbolic.bi_col_idx[s..e]
                            .iter()
                            .zip(&self.bi_values[s..e])
                        {
                            acc.add_product(-val, y_col[c_i]);
                        }

                        let updated = acc.rounded();
                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        *rb_slot = updated;
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let conj = mode == ConjTrans::ConjTrans;
                    for (col_b, rb_slot) in rb_col.iter_mut().enumerate() {
                        let s = self.symbolic.ib_col_ptrs[col_b];
                        let e = self.symbolic.ib_col_ptrs[col_b + 1];
                        let mut acc = ProductAccumulator::<T>::new();
                        acc.add_term(*rb_slot);

                        for (&r_i, &val) in self.symbolic.ib_row_idx[s..e]
                            .iter()
                            .zip(&self.ib_values[s..e])
                        {
                            let coeff = if conj { val.conj() } else { val };
                            acc.add_product(-coeff, y_col[r_i]);
                        }

                        let updated = acc.rounded();
                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        *rb_slot = updated;
                    }
                }
            }
        }

        // 4. Solve dense Schur complement: x_b = op(S)^{-1} r_b.
        for col in 0..nrhs {
            exec.check_cancelled()?;
            let rb_col = &mut r_b[col * n_b..(col + 1) * n_b];
            solve_dense_lu_col(n_b, &self.schur_lu, &self.schur_piv, mode, rb_col)?;
        }

        // 5. Form interior coupling right-hand side:
        //    NoTrans:   w_i = A_ib * x_b
        //    Trans:     w_i = A_bi^T * x_b
        //    ConjTrans: w_i = A_bi^H * x_b
        for col in 0..nrhs {
            let xb_col = &r_b[col * n_b..(col + 1) * n_b];
            let w_col = &mut w_i[col * n_i..(col + 1) * n_i];

            match mode {
                ConjTrans::NoTrans => {
                    for (col_b, &xb_val) in xb_col.iter().enumerate() {
                        if xb_val == T::ZERO {
                            continue;
                        }
                        let s = self.symbolic.ib_col_ptrs[col_b];
                        let e = self.symbolic.ib_col_ptrs[col_b + 1];

                        for (&r_i, &val) in self.symbolic.ib_row_idx[s..e]
                            .iter()
                            .zip(&self.ib_values[s..e])
                        {
                            w_col[r_i] = Arithmetic::mul_add(val, xb_val, w_col[r_i]);
                        }
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let conj = mode == ConjTrans::ConjTrans;
                    for (row_b, &xb_val) in xb_col.iter().enumerate() {
                        if xb_val == T::ZERO {
                            continue;
                        }
                        let s = self.symbolic.bi_row_ptrs[row_b];
                        let e = self.symbolic.bi_row_ptrs[row_b + 1];

                        for (&c_i, &val) in self.symbolic.bi_col_idx[s..e]
                            .iter()
                            .zip(&self.bi_values[s..e])
                        {
                            let coeff = if conj { val.conj() } else { val };
                            w_col[c_i] = Arithmetic::mul_add(coeff, xb_val, w_col[c_i]);
                        }
                    }
                }
            }
        }

        if w_i.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::OutOfRange);
        }

        // 6. Second interior solve: w_i = op(A_ii)^{-1} w_i.
        lu.solve_in_place(
            MatrixViewMut::from_col_major(&mut w_i, n_i, nrhs)?,
            mode,
            exec,
            stack,
        )?;

        // 7. Reconstruct full solution: x_i = y_i - w_i, x_b = r_b.
        for col in 0..nrhs {
            let y_col = &y_i[col * n_i..(col + 1) * n_i];
            let w_col = &w_i[col * n_i..(col + 1) * n_i];
            let xb_col = &r_b[col * n_b..(col + 1) * n_b];

            for (li, &orig_i) in self.symbolic.interior_nodes.iter().enumerate() {
                let xi = y_col[li] - w_col[li];
                if !xi.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                rhs[(orig_i, col)] = xi;
            }

            for (lb, &orig_b) in self.symbolic.border_nodes.iter().enumerate() {
                rhs[(orig_b, col)] = xb_col[lb];
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar> Preconditioner<T> for SchurBorderSolver<T> {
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
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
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

/// Compute the exact undirected off-diagonal degree `|{j != i : A[i,j] != 0 or A[j,i] != 0}|`
/// for every node `i in 0..n` in `O(n + nnz)` time without hash maps.
fn compute_undirected_degrees<I: SparseIndex>(csc: &CompressedPattern<I>) -> Vec<usize> {
    let n = csc.nrows();
    if n == 0 {
        return Vec::new();
    }

    let mut counts = vec![0usize; n];
    for col in 0..n {
        for &row_idx in csc.lane_indices(col) {
            let row = row_idx.to_usize();
            if row != col {
                counts[row] += 1;
                counts[col] += 1;
            }
        }
    }

    let mut ptrs = vec![0usize; n + 1];
    for i in 0..n {
        ptrs[i + 1] = ptrs[i] + counts[i];
    }

    let mut flat = vec![0usize; ptrs[n]];
    let mut cursor = ptrs[..n].to_vec();

    for col in 0..n {
        for &row_idx in csc.lane_indices(col) {
            let row = row_idx.to_usize();
            if row != col {
                flat[cursor[row]] = col;
                cursor[row] += 1;
                flat[cursor[col]] = row;
                cursor[col] += 1;
            }
        }
    }

    let mut deg = vec![0usize; n];
    let mut seen = vec![usize::MAX; n];

    for u in 0..n {
        let mut unique = 0usize;
        for &v in &flat[ptrs[u]..ptrs[u + 1]] {
            if seen[v] != u {
                seen[v] = u;
                unique += 1;
            }
        }
        deg[u] = unique;
    }

    deg
}

#[inline]
fn gather_values<T: Copy>(src: &[T], map: &[usize], dst: &mut [T]) {
    for (slot, &k) in dst.iter_mut().zip(map) {
        *slot = src[k];
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_and_factor_schur<T: KernelScalar>(
    symbolic: &SymbolicSchurBorder,
    orig_values: &[T],
    ib_values: &[T],
    bi_values: &[T],
    interior_lu: Option<&SparseLu<T, usize>>,
    schur_work: &mut [T],
    schur_lu: &mut [T],
    schur_piv: &mut [usize],
    exec: Executor<'_>,
    lu_scratch: &mut MemBuffer,
) -> Result<(), SolveError> {
    let n_i = symbolic.interior_dim();
    let n_b = symbolic.border_dim();

    schur_lu.fill(T::ZERO);
    for &(row_b, col_b, src_k) in &symbolic.bb_entries {
        schur_lu[col_b * n_b + row_b] = orig_values[src_k];
    }

    if n_i > 0 {
        let lu = interior_lu.ok_or(SolveError::InvalidFactorization)?;

        // Scatter A_ib into dense column-major buffer (n_i x n_b) and solve A_ii * X = A_ib.
        schur_work.fill(T::ZERO);
        for col_b in 0..n_b {
            let s = symbolic.ib_col_ptrs[col_b];
            let e = symbolic.ib_col_ptrs[col_b + 1];
            let dst_col = &mut schur_work[col_b * n_i..(col_b + 1) * n_i];

            for (&row_i, &val) in symbolic.ib_row_idx[s..e].iter().zip(&ib_values[s..e]) {
                dst_col[row_i] = val;
            }
        }

        lu.solve_in_place(
            MatrixViewMut::from_col_major(schur_work, n_i, n_b)?,
            ConjTrans::NoTrans,
            exec,
            lu_scratch,
        )?;

        // Form S = A_bb - A_bi * X using extended-range dot accumulation per Schur entry.
        for col_b in 0..n_b {
            let x_col = &schur_work[col_b * n_i..(col_b + 1) * n_i];
            let s_col = &mut schur_lu[col_b * n_b..(col_b + 1) * n_b];

            for (row_b, s_slot) in s_col.iter_mut().enumerate() {
                let s = symbolic.bi_row_ptrs[row_b];
                let e = symbolic.bi_row_ptrs[row_b + 1];
                if s == e {
                    continue;
                }

                let mut acc = ProductAccumulator::<T>::new();
                acc.add_term(*s_slot);

                for (&col_i, &val) in symbolic.bi_col_idx[s..e].iter().zip(&bi_values[s..e]) {
                    acc.add_product(-val, x_col[col_i]);
                }

                let entry = acc.rounded();
                if !entry.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                *s_slot = entry;
            }
        }
    }

    let min_pivot = T::Real::from_f64(symbolic.options.interior_options.numeric.min_pivot_abs);
    factor_dense_lu(n_b, schur_lu, schur_piv, min_pivot, &symbolic.border_nodes)
}

/// Self-contained partial-pivoting dense LU factorization (`P * S = L * U`) on a column-major
/// `b × b` buffer in safe Rust.
fn factor_dense_lu<T: KernelScalar>(
    b: usize,
    a: &mut [T],
    piv: &mut [usize],
    min_pivot_abs: T::Real,
    border_nodes: &[usize],
) -> Result<(), SolveError> {
    for k in 0..b {
        let col_k_off = k * b;
        let mut best_row = k;
        let mut best_mag = T::Real::ZERO;

        for r in k..b {
            let v = a[col_k_off + r];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let mag = Magnitude::abs(v);
            if mag > best_mag {
                best_mag = mag;
                best_row = r;
            }
        }

        if best_mag == T::Real::ZERO || best_mag < min_pivot_abs {
            return Err(SolveError::singular(border_nodes[k]));
        }

        piv[k] = best_row;

        if best_row != k {
            for j in 0..b {
                let col_off = j * b;
                a.swap(col_off + k, col_off + best_row);
            }
        }

        let diag = a[col_k_off + k];
        let inv_diag = KernelScalar::div_fast(T::ONE, diag);
        if !inv_diag.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        for r in (k + 1)..b {
            let l_rk = KernelScalar::mul_fast(a[col_k_off + r], inv_diag);
            if !l_rk.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            a[col_k_off + r] = l_rk;
        }

        for j in (k + 1)..b {
            let col_j_off = j * b;
            let u_kj = a[col_j_off + k];
            if u_kj == T::ZERO {
                continue;
            }

            let neg_u_kj = -u_kj;
            for r in (k + 1)..b {
                let l_rk = a[col_k_off + r];
                a[col_j_off + r] = Arithmetic::mul_add(l_rk, neg_u_kj, a[col_j_off + r]);
            }
        }
    }

    Ok(())
}

/// Solve `op(S) * x = b` in place for a single column vector `x` of length `b` using the
/// partial-pivoting LU factors (`P * S = L * U`) stored in column-major `a`.
fn solve_dense_lu_col<T: KernelScalar>(
    b: usize,
    a: &[T],
    piv: &[usize],
    mode: ConjTrans,
    x: &mut [T],
) -> Result<(), SolveError> {
    match mode {
        ConjTrans::NoTrans => {
            // 1. Apply row permutation P forward.
            for (k, &p) in piv.iter().enumerate() {
                if p != k {
                    x.swap(k, p);
                }
            }

            // 2. Unit lower-triangular forward solve: L * y = P * b.
            for k in 0..b {
                let xk = x[k];
                if xk == T::ZERO {
                    continue;
                }

                let neg_xk = -xk;
                let col_off = k * b;
                for r in (k + 1)..b {
                    x[r] = Arithmetic::mul_add(a[col_off + r], neg_xk, x[r]);
                }
            }

            // 3. Upper-triangular backward solve: U * x = y.
            for k in (0..b).rev() {
                let col_off = k * b;
                let diag = a[col_off + k];
                let xk = KernelScalar::div_fast(x[k], diag);
                if !xk.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[k] = xk;

                if xk == T::ZERO {
                    continue;
                }

                let neg_xk = -xk;
                for r in 0..k {
                    x[r] = Arithmetic::mul_add(a[col_off + r], neg_xk, x[r]);
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let conj = mode == ConjTrans::ConjTrans;

            // 1. Solve U^T * y = b (or U^H * y = b) forward.
            for k in 0..b {
                let col_off = k * b;
                let mut sum = x[k];

                for r in 0..k {
                    let u_rk = a[col_off + r];
                    let coeff = if conj { u_rk.conj() } else { u_rk };
                    sum = Arithmetic::mul_add(-coeff, x[r], sum);
                }

                let diag = a[col_off + k];
                let diag_op = if conj { diag.conj() } else { diag };
                let yk = KernelScalar::div_fast(sum, diag_op);
                if !yk.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[k] = yk;
            }

            // 2. Solve L^T * z = y (or L^H * z = y) backward.
            for k in (0..b).rev() {
                let col_off = k * b;
                let mut sum = x[k];

                for r in (k + 1)..b {
                    let l_rk = a[col_off + r];
                    let coeff = if conj { l_rk.conj() } else { l_rk };
                    sum = Arithmetic::mul_add(-coeff, x[r], sum);
                }

                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[k] = sum;
            }

            // 3. Apply inverse row permutation P^T backward.
            for (k, &p) in piv.iter().enumerate().rev() {
                if p != k {
                    x.swap(k, p);
                }
            }
        }
    }

    Ok(())
}
