//! CKTSO-style Speculative Parallel Fast-LU with wide guessed EGraph, Cluster Mode + Pipeline
//! Mode scheduling, pivot stability checks, atomic interrupt handling, and ETree Tail Restart
//! with full pivoting (arXiv:2411.14082v1).
#![forbid(unsafe_code)]

mod egraph;
mod factor;
mod tail;

use self::egraph::{AtomicScalarBuf, EGraphBlock, NONE, RawBlockFactors};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::lu::numeric::{BlockNumeric, safe_inv_diag};
use crate::lu::symbolic::BlockSymbolic;
use crate::lu::{LuOptions, RefactorStatus, SparseLu, SymbolicLu};
use gemmstone_core::{
    Arithmetic, ConjTrans, Executor, Float, KernelScalar, LANE_ALIGN, MemBuffer, StackReq,
    VectorView, VectorViewMut, Zero, checked_div_field,
};
use gemmstone_matrix::Col;
use std::sync::atomic::AtomicU8;

/// Default minimum EGraph level width kept in Cluster Mode before transitioning to Pipeline Mode.
pub const DEFAULT_CLUSTER_MIN_WIDTH: usize = 8;

/// Configuration for [`SpeculativeEGraphLu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeculativeLuOptions {
    /// Pivot stability threshold `eps` in `(0, 1]`: a speculative pivot fails if
    /// `|x_i| < eps * max_{k > i} |x_k|` (default `0.01`).
    pub pivot_tolerance: f64,
    /// Nonnegative absolute pivot floor (default `0.0`).
    pub min_pivot_abs: f64,
    /// Minimum EGraph level width routed to Cluster Mode; narrower trailing levels switch to
    /// Pipeline Mode (default `8`).
    pub cluster_min_width: usize,
    /// Maximum worker lanes used in Pipeline Mode (`0` = use all `exec.lanes()`).
    pub pipeline_max_workers: usize,
}

impl Default for SpeculativeLuOptions {
    #[inline]
    fn default() -> Self {
        Self {
            pivot_tolerance: 0.01,
            min_pivot_abs: 0.0,
            cluster_min_width: DEFAULT_CLUSTER_MIN_WIDTH,
            pipeline_max_workers: 0,
        }
    }
}

impl SpeculativeLuOptions {
    /// Return a copy with `pivot_tolerance` updated.
    #[inline]
    pub const fn with_pivot_tolerance(mut self, pivot_tolerance: f64) -> Self {
        self.pivot_tolerance = pivot_tolerance;
        self
    }

    /// Return a copy with `min_pivot_abs` updated.
    #[inline]
    pub const fn with_min_pivot_abs(mut self, min_pivot_abs: f64) -> Self {
        self.min_pivot_abs = min_pivot_abs;
        self
    }

    /// Return a copy with `cluster_min_width` updated.
    #[inline]
    pub const fn with_cluster_min_width(mut self, cluster_min_width: usize) -> Self {
        self.cluster_min_width = cluster_min_width;
        self
    }

    /// Return a copy with `pipeline_max_workers` updated.
    #[inline]
    pub const fn with_pipeline_max_workers(mut self, pipeline_max_workers: usize) -> Self {
        self.pipeline_max_workers = pipeline_max_workers;
        self
    }

    /// Validate all option invariants.
    ///
    /// # Errors
    ///
    /// Returns [`gemmstone_core::SolveError::InvalidOption`] if `pivot_tolerance` is not in
    /// `(0, 1]` or `min_pivot_abs` is negative or non-finite.
    pub fn validate(&self) -> Result<(), gemmstone_core::SolveError> {
        use gemmstone_core::SolveError;

        if !(self.pivot_tolerance > 0.0 && self.pivot_tolerance <= 1.0) {
            return Err(SolveError::InvalidOption {
                name: "pivot_tolerance",
                requirement: "in (0, 1]",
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

/// Telemetry returned by [`SpeculativeEGraphLu::refactor_with_workspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativeFactorReport {
    /// `RefactorStatus::Reused` on the zero-alloc fast path; `RefactorStatus::Repivoted` when
    /// one or more blocks tripped the pivot check and completed via ETree Tail Restart.
    pub status: RefactorStatus,
    /// Number of columns factored in Cluster Mode.
    pub cluster_cols: usize,
    /// Number of columns factored in Pipeline Mode.
    pub pipeline_cols: usize,
    /// Number of columns retained across the factorization without re-pivoting (`== n` on fast path).
    pub kept_cols: usize,
    /// Number of columns re-factored with full pivoting in ETree Tail Restart (`0` on fast path).
    pub tail_repivoted_cols: usize,
    /// `true` iff pivoting occurred and one or more guessed EGraphs were rebuilt.
    pub egraph_rebuilt: bool,
    /// Lowest column index within its block that first failed the pivot stability check, if any.
    pub first_bad_pivot_col: Option<usize>,
}

/// Caller-owned reusable workspace for zero-allocation warm [`SpeculativeEGraphLu`] fast-path
/// refactorizations and solves.
pub struct SpeculativeEGraphWorkspace<T: KernelScalar> {
    pub(in crate::lu::speculative) stack_buf: MemBuffer,
    pub(in crate::lu::speculative) solve_work: Vec<T>,
    pub(in crate::lu::speculative) solve_local: Vec<T>,
    pub(in crate::lu::speculative) col_state: Vec<AtomicU8>,
    pub(in crate::lu::speculative) atomic_l_vals: AtomicScalarBuf<T>,
    pub(in crate::lu::speculative) atomic_u_vals: AtomicScalarBuf<T>,
    pub(in crate::lu::speculative) atomic_u_diag: AtomicScalarBuf<T>,
    pub(in crate::lu::speculative) atomic_u_inv_diag: AtomicScalarBuf<T>,
}

impl<T: KernelScalar> std::fmt::Debug for SpeculativeEGraphWorkspace<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeculativeEGraphWorkspace")
            .field("stack_bytes", &self.stack_buf.len())
            .field("solve_work_len", &self.solve_work.len())
            .field("col_state_len", &self.col_state.len())
            .finish()
    }
}

impl<T: KernelScalar> Default for SpeculativeEGraphWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SpeculativeEGraphWorkspace<T> {
    /// Create an empty workspace without allocating.
    #[inline]
    pub fn new() -> Self {
        Self {
            stack_buf: MemBuffer::new(StackReq::EMPTY),
            solve_work: Vec::new(),
            solve_local: Vec::new(),
            col_state: Vec::new(),
            atomic_l_vals: AtomicScalarBuf::default(),
            atomic_u_vals: AtomicScalarBuf::default(),
            atomic_u_diag: AtomicScalarBuf::default(),
            atomic_u_inv_diag: AtomicScalarBuf::default(),
        }
    }

    /// Pre-size a workspace for `lu` and `exec` so subsequent fast-path calls execute with
    /// **zero heap allocations**.
    pub fn for_solver<I: SparseIndex>(lu: &SpeculativeEGraphLu<T, I>, exec: Executor<'_>) -> Self {
        let mut ws = Self::new();
        ws.prepare(lu, exec);
        ws
    }

    /// Ensure all scratch, state-flag, and lock-free pipeline buffers are large enough for `lu`
    /// under `exec`.
    pub fn prepare<I: SparseIndex>(&mut self, lu: &SpeculativeEGraphLu<T, I>, exec: Executor<'_>) {
        let n = lu.nrows();
        let max_bs = lu.max_block_size();
        let max_tail_cols = lu.max_tail_cols();
        let max_tail_l = lu.max_tail_l_nnz();
        let max_tail_u = lu.max_tail_u_nnz();

        let per_lane = StackReq::new_aligned::<T>(max_bs, LANE_ALIGN);
        let req = exec.fission_scratch_req(per_lane);

        if self.stack_buf.len() < req.size_bytes() {
            self.stack_buf = MemBuffer::new(req);
        }

        if self.solve_work.len() < n {
            self.solve_work.resize(n, T::ZERO);
        }

        if self.solve_local.len() < max_bs {
            self.solve_local.resize(max_bs, T::ZERO);
        }

        if self.col_state.len() < max_bs {
            self.col_state.resize_with(max_bs, || AtomicU8::new(0));
        }

        self.atomic_l_vals.ensure_len(max_tail_l);
        self.atomic_u_vals.ensure_len(max_tail_u);
        self.atomic_u_diag.ensure_len(max_tail_cols);
        self.atomic_u_inv_diag.ensure_len(max_tail_cols);
    }
}

#[derive(Clone, Debug)]
enum SpecBlock<T: KernelScalar, I: SparseIndex> {
    Singleton {
        offset: usize,
        diag_src: Option<usize>,
        diag: T,
        inv_diag: T,
    },
    EGraph(Box<EGraphBlock<T, I>>),
}

/// Speculative parallel circuit LU solver combining a wide guessed EGraph, Cluster Mode +
/// Pipeline Mode execution over `cauldrun` threads, per-column pivot stability checks, and
/// deadlock-free ETree Tail Restart with full pivoting.
#[derive(Clone, Debug)]
pub struct SpeculativeEGraphLu<T: KernelScalar, I: SparseIndex = usize> {
    symbolic: SymbolicLu<I>,
    options: SpeculativeLuOptions,
    blocks: Vec<SpecBlock<T, I>>,
    off_values: Vec<T>,
}

impl<T: KernelScalar, I: SparseIndex> SpeculativeEGraphLu<T, I> {
    /// Construct a [`SpeculativeEGraphLu`] by extracting the wide guessed EGraph and ETree
    /// directly from a prior pivoted [`SparseLu`] factorization.
    ///
    /// # Errors
    ///
    /// Returns [`gemmstone_core::SolveError::InvalidOption`] if `options` fails validation, or
    /// [`gemmstone_core::SolveError::InvalidFactorization`] if `lu` is invalid.
    pub fn from_sparse_lu(
        lu: &SparseLu<T, I>,
        options: SpeculativeLuOptions,
    ) -> Result<Self, gemmstone_core::SolveError> {
        options.validate()?;

        let symbolic = lu.symbolic().clone();
        let numeric = lu.numeric();
        numeric.check_factors(&symbolic)?;

        let mut blocks = Vec::with_capacity(symbolic.blocks.len());

        for (sb, nb) in symbolic.blocks.iter().zip(numeric.blocks.iter()) {
            match (sb, nb) {
                (
                    BlockSymbolic::Singleton { offset, diag_src },
                    BlockNumeric::Singleton { diag, inv_diag },
                ) => {
                    blocks.push(SpecBlock::Singleton {
                        offset: *offset,
                        diag_src: *diag_src,
                        diag: *diag,
                        inv_diag: *inv_diag,
                    });
                }
                (
                    BlockSymbolic::Block {
                        offset,
                        size,
                        col_ptrs,
                        local_rows,
                        src_indices,
                        ..
                    },
                    BlockNumeric::Factor(bf),
                ) => {
                    let bs = *size;
                    let mut inv_row_perm = vec![NONE; bs];

                    for (k, &orig_r) in bf.row_perm.iter().enumerate() {
                        if orig_r < bs {
                            inv_row_perm[orig_r] = k;
                        }
                    }

                    let raw = RawBlockFactors {
                        col_perm: (0..bs).collect(),
                        row_perm: bf.row_perm.clone(),
                        inv_row_perm,
                        l_ptrs: bf.l_ptrs.clone(),
                        l_indices: bf.l_indices.clone(),
                        l_values: bf.l_values.clone(),
                        u_ptrs: bf.u_ptrs.clone(),
                        u_indices: bf.u_indices.clone(),
                        u_values: bf.u_values.clone(),
                        u_diag: bf.u_diag.clone(),
                        u_inv_diag: bf.u_inv_diag.clone(),
                    };

                    let eg = EGraphBlock::build(
                        *offset,
                        bs,
                        col_ptrs.clone(),
                        local_rows.clone(),
                        src_indices.clone(),
                        raw,
                        options.cluster_min_width,
                    );
                    blocks.push(SpecBlock::EGraph(Box::new(eg)));
                }
                _ => return Err(gemmstone_core::SolveError::InvalidFactorization),
            }
        }

        Ok(Self {
            symbolic,
            options,
            blocks,
            off_values: numeric.off_values.clone(),
        })
    }

    /// Perform an initial pivoted [`SparseLu`] factorization of `view` and build the wide
    /// guessed EGraph for subsequent speculative parallel refactorizations.
    ///
    /// # Errors
    ///
    /// Returns [`gemmstone_core::SolveError`] if options are invalid, `view` is non-square or
    /// non-finite, or initial factorization fails.
    pub fn factor_with_options(
        view: CompressedView<'_, T, I>,
        lu_options: LuOptions,
        spec_options: SpeculativeLuOptions,
        exec: Executor<'_>,
    ) -> Result<Self, gemmstone_core::SolveError> {
        spec_options.validate()?;
        lu_options.numeric.validate()?;

        let pattern = view.to_pattern();
        let mut sym_buf =
            MemBuffer::new(SymbolicLu::<I>::analyze_scratch_req(pattern.nrows(), exec));
        let symbolic = SymbolicLu::analyze(&pattern, lu_options.symbolic, exec, &mut sym_buf)?;
        let mut fac_buf = MemBuffer::new(symbolic.factor_scratch_req::<T>(exec));
        let lu = SparseLu::factor(view, &symbolic, lu_options.numeric, exec, &mut fac_buf)?;

        Self::from_sparse_lu(&lu, spec_options)
    }

    /// Immutable symbolic BTF analysis backing this speculative LU factorization.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicLu<I> {
        &self.symbolic
    }

    /// Order `n` of the square matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.symbolic.nrows()
    }

    /// Active [`SpeculativeLuOptions`].
    #[inline]
    pub const fn options(&self) -> SpeculativeLuOptions {
        self.options
    }

    /// Number of BTF diagonal blocks (1 when `use_btf == false`).
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Total strict-lower nonzeros stored across all blocks.
    pub fn l_nnz(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 0,
                SpecBlock::EGraph(eg) => eg.l_nnz(),
            })
            .sum()
    }

    /// Total upper-triangular nonzeros (including diagonals) stored across all blocks.
    pub fn u_nnz(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 1,
                SpecBlock::EGraph(eg) => eg.u_nnz(),
            })
            .sum()
    }

    /// Maximum number of EGraph levels across all non-singleton blocks.
    pub fn egraph_levels(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 1,
                SpecBlock::EGraph(eg) => eg.num_levels(),
            })
            .max()
            .unwrap_or(0)
    }

    /// Total columns currently scheduled in Cluster Mode across all blocks.
    pub fn cluster_cols(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 1,
                SpecBlock::EGraph(eg) => eg.tail_slot_start,
            })
            .sum()
    }

    /// Total columns currently scheduled in Pipeline Mode across all blocks.
    pub fn pipeline_cols(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 0,
                SpecBlock::EGraph(eg) => eg.size.saturating_sub(eg.tail_slot_start),
            })
            .sum()
    }

    fn max_block_size(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 1,
                SpecBlock::EGraph(eg) => eg.size,
            })
            .max()
            .unwrap_or(0)
    }

    fn max_tail_cols(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 0,
                SpecBlock::EGraph(eg) => eg.size.saturating_sub(eg.tail_slot_start),
            })
            .max()
            .unwrap_or(0)
    }

    fn max_tail_l_nnz(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 0,
                SpecBlock::EGraph(eg) => eg.tail_l_len(),
            })
            .max()
            .unwrap_or(0)
    }

    fn max_tail_u_nnz(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                SpecBlock::Singleton { .. } => 0,
                SpecBlock::EGraph(eg) => eg.tail_u_len(),
            })
            .max()
            .unwrap_or(0)
    }

    /// Speculatively refactorize `view` (sharing the same sparsity pattern) using caller workspace
    /// `work` and `cauldrun` executor `exec`.
    ///
    /// Executes with **zero warm-loop heap allocations** whenever pivots remain stable (fast
    /// path, `work` prepared via [`SpeculativeEGraphWorkspace::for_solver`] or
    /// [`SpeculativeEGraphWorkspace::prepare`]). If any column violates
    /// `|x_i| >= eps * max_{k>i} |x_k|`, aborts speculative threads via the atomic interrupt
    /// flag, finishes cleanly via ETree Tail Restart with pivoting, and updates the EGraph only
    /// when pivoting actually occurred.
    ///
    /// # Errors
    ///
    /// Returns [`gemmstone_core::SolveError`] if cancelled, `view` mismatches the symbolic
    /// pattern, any value is non-finite, or a singular pivot is encountered.
    pub fn refactor_with_workspace(
        &mut self,
        view: CompressedView<'_, T, I>,
        work: &mut SpeculativeEGraphWorkspace<T>,
        exec: Executor<'_>,
    ) -> Result<SpeculativeFactorReport, gemmstone_core::SolveError> {
        use gemmstone_core::SolveError;

        exec.check_cancelled()?;
        view.check_pattern(self.symbolic.pattern())?;

        work.prepare(self, exec);

        let vals = view.values();

        // Update inter-block off-diagonal values without allocating.
        for (dst, &src) in self
            .off_values
            .iter_mut()
            .zip(self.symbolic.off_src_indices.iter())
        {
            let v = vals[src];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            *dst = v;
        }

        let min_piv = T::Real::from_f64(self.options.min_pivot_abs);
        let mut total_cluster = 0usize;
        let mut total_pipeline = 0usize;
        let mut total_kept = 0usize;
        let mut total_tail_repiv = 0usize;
        let mut any_repivoted = false;
        let mut any_rebuilt = false;
        let mut first_bad: Option<usize> = None;

        for blk in &mut self.blocks {
            exec.check_cancelled()?;

            match blk {
                SpecBlock::Singleton {
                    offset,
                    diag_src,
                    diag,
                    inv_diag,
                } => {
                    let Some(src) = *diag_src else {
                        return Err(SolveError::singular(self.symbolic.row_perm()[*offset]));
                    };

                    let v = vals[src];

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    if v == T::ZERO || (min_piv > T::Real::ZERO && v.abs() < min_piv) {
                        return Err(SolveError::singular(self.symbolic.row_perm()[*offset]));
                    }

                    *diag = v;
                    *inv_diag = safe_inv_diag(v);
                    total_cluster += 1;
                    total_kept += 1;
                }
                SpecBlock::EGraph(eg) => {
                    let out = eg.refactor_speculative(vals, self.options, work, exec)?;
                    total_cluster += out.cluster_cols;
                    total_pipeline += out.pipeline_cols;
                    total_kept += out.kept_cols;
                    total_tail_repiv += out.tail_repivoted_cols;
                    any_repivoted |= out.repivoted;
                    any_rebuilt |= out.egraph_rebuilt;

                    if let Some(col) = out.first_bad_pivot_col {
                        first_bad = Some(match first_bad {
                            Some(prev) => prev.min(eg.offset + col),
                            None => eg.offset + col,
                        });
                    }
                }
            }
        }

        if any_rebuilt {
            work.prepare(self, exec);
        }

        Ok(SpeculativeFactorReport {
            status: if any_repivoted {
                RefactorStatus::Repivoted
            } else {
                RefactorStatus::Reused
            },
            cluster_cols: total_cluster,
            pipeline_cols: total_pipeline,
            kept_cols: total_kept,
            tail_repivoted_cols: total_tail_repiv,
            egraph_rebuilt: any_rebuilt,
            first_bad_pivot_col: first_bad,
        })
    }

    /// Solve `op(A) * x = rhs` in place (`rhs` is overwritten with `x`) using caller workspace
    /// `work` with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`gemmstone_core::SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`gemmstone_core::SolveError::NonFinite`] if `rhs` contains non-finite values, or
    /// [`gemmstone_core::SolveError::OutOfRange`] on numerical overflow.
    pub fn solve_vec_in_place(
        &self,
        mut rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        work: &mut SpeculativeEGraphWorkspace<T>,
    ) -> Result<(), gemmstone_core::SolveError> {
        use gemmstone_core::SolveError;

        let n = self.nrows();

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        if n == 0 {
            return Ok(());
        }

        for v in rhs.as_view().iter() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let max_bs = self.max_block_size();

        if work.solve_work.len() < n {
            work.solve_work.resize(n, T::ZERO);
        }

        if work.solve_local.len() < max_bs {
            work.solve_local.resize(max_bs, T::ZERO);
        }

        let w = &mut work.solve_work[..n];
        let loc = &mut work.solve_local[..max_bs];
        let row_perm = self.symbolic.row_perm();
        let col_perm = self.symbolic.col_perm();
        let off_ptrs = &self.symbolic.off_ptrs;
        let off_rows = &self.symbolic.off_rows;
        let off_vals = &self.off_values;

        match mode {
            ConjTrans::NoTrans => {
                for (k, &orig_r) in row_perm.iter().enumerate() {
                    w[k] = rhs[orig_r];
                }

                for blk in self.blocks.iter().rev() {
                    let (start, end) = match blk {
                        SpecBlock::Singleton {
                            offset,
                            diag,
                            inv_diag,
                            ..
                        } => {
                            w[*offset] = div_scalar_cached(w[*offset], *diag, *inv_diag)?;
                            (*offset, *offset + 1)
                        }
                        SpecBlock::EGraph(eg) => {
                            let s = eg.offset;
                            let e = s + eg.size;
                            solve_egraph_block_notrans(eg, &mut w[s..e], &mut loc[..eg.size])?;
                            (s, e)
                        }
                    };

                    for k in start..end {
                        let xk = w[k];

                        if xk == T::ZERO {
                            continue;
                        }

                        let neg_xk = -xk;
                        let os = off_ptrs[k];
                        let oe = off_ptrs[k + 1];

                        for (&r_idx, &ov) in off_rows[os..oe].iter().zip(&off_vals[os..oe]) {
                            let r = r_idx.to_usize();
                            w[r] = Arithmetic::mul_add(ov, neg_xk, w[r]);
                        }
                    }
                }

                for (k, &orig_c) in col_perm.iter().enumerate() {
                    rhs[orig_c.to_usize()] = w[k];
                }
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                let conj = matches!(mode, ConjTrans::ConjTrans);

                for (k, &orig_c) in col_perm.iter().enumerate() {
                    w[k] = rhs[orig_c.to_usize()];
                }

                for blk in &self.blocks {
                    let (start, end) = match blk {
                        SpecBlock::Singleton { offset, .. } => (*offset, *offset + 1),
                        SpecBlock::EGraph(eg) => (eg.offset, eg.offset + eg.size),
                    };

                    for k in start..end {
                        let mut sum = w[k];
                        let os = off_ptrs[k];
                        let oe = off_ptrs[k + 1];

                        for (&r_idx, &ov) in off_rows[os..oe].iter().zip(&off_vals[os..oe]) {
                            let v = if conj { ov.conj() } else { ov };
                            sum = Arithmetic::mul_add(-v, w[r_idx.to_usize()], sum);
                        }

                        w[k] = sum;
                    }

                    match blk {
                        SpecBlock::Singleton {
                            offset,
                            diag,
                            inv_diag,
                            ..
                        } => {
                            let (d, inv) = if conj {
                                (diag.conj(), inv_diag.conj())
                            } else {
                                (*diag, *inv_diag)
                            };
                            w[*offset] = div_scalar_cached(w[*offset], d, inv)?;
                        }
                        SpecBlock::EGraph(eg) => {
                            let s = eg.offset;
                            let e = s + eg.size;
                            solve_egraph_block_trans(eg, &mut w[s..e], &mut loc[..eg.size], conj)?;
                        }
                    }
                }

                for (k, &orig_r) in row_perm.iter().enumerate() {
                    rhs[orig_r] = w[k];
                }
            }
        }

        Ok(())
    }

    /// Solve `A * x = rhs` allocating the solution vector.
    ///
    /// # Errors
    ///
    /// Propagates any [`gemmstone_core::SolveError`] from [`Self::solve_vec_in_place`].
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, gemmstone_core::SolveError> {
        let mut out = Col::try_zeros(rhs.len())?;

        for i in 0..rhs.len() {
            out[i] = rhs[i];
        }

        let mut work = SpeculativeEGraphWorkspace::new();
        self.solve_vec_in_place(out.view_mut(), ConjTrans::NoTrans, &mut work)?;
        Ok(out)
    }
}

#[inline]
fn div_scalar_cached<T: KernelScalar>(
    v: T,
    diag: T,
    inv_diag: T,
) -> Result<T, gemmstone_core::SolveError> {
    if inv_diag != T::ZERO {
        let m = KernelScalar::mul_fast(v, inv_diag);

        if m.is_finite() && (m != T::ZERO || v == T::ZERO) {
            return Ok(m);
        }
    }

    checked_div_field(v, diag)
}

fn solve_egraph_block_notrans<T: KernelScalar, I: SparseIndex>(
    eg: &EGraphBlock<T, I>,
    rhs: &mut [T],
    loc: &mut [T],
) -> Result<(), gemmstone_core::SolveError> {
    let n = eg.size;

    // 1. Permute local RHS by `row_perm`: `loc[k] = rhs[row_perm[k]]`.
    for (k, &orig_r) in eg.row_perm.iter().enumerate() {
        loc[k] = rhs[orig_r];
    }

    // 2. Forward unit-lower solve `L * y = P_r * b` (`k = 0..n`).
    for k in 0..n {
        let yk = loc[k];

        if !yk.is_finite() {
            return Err(gemmstone_core::SolveError::OutOfRange);
        }

        if yk == T::ZERO {
            continue;
        }

        let neg_yk = -yk;
        let slot = eg.slot_of_col[k];
        let ls = eg.slot_l_ptrs[slot];
        let le = eg.slot_l_ptrs[slot + 1];

        for (&r_idx, &lv) in eg.slot_l_indices[ls..le]
            .iter()
            .zip(&eg.slot_l_values[ls..le])
        {
            let r = r_idx.to_usize();
            loc[r] = Arithmetic::mul_add(lv, neg_yk, loc[r]);
        }
    }

    // 3. Backward upper solve `U * z = y` (`k = n-1..0`).
    for k in (0..n).rev() {
        let slot = eg.slot_of_col[k];
        let zk = div_scalar_cached(loc[k], eg.slot_u_diag[slot], eg.slot_u_inv_diag[slot])?;
        loc[k] = zk;

        if zk == T::ZERO {
            continue;
        }

        let neg_zk = -zk;
        let us = eg.slot_u_ptrs[slot];
        let ue = eg.slot_u_ptrs[slot + 1];

        for (&r_idx, &uv) in eg.slot_u_indices[us..ue]
            .iter()
            .zip(&eg.slot_u_values[us..ue])
        {
            let r = r_idx.to_usize();
            loc[r] = Arithmetic::mul_add(uv, neg_zk, loc[r]);
        }
    }

    // 4. Unpermute block columns via `col_perm`: `rhs[col_perm[k]] = loc[k]`.
    for (k, &orig_c) in eg.col_perm.iter().enumerate() {
        rhs[orig_c] = loc[k];
    }

    Ok(())
}

fn solve_egraph_block_trans<T: KernelScalar, I: SparseIndex>(
    eg: &EGraphBlock<T, I>,
    rhs: &mut [T],
    loc: &mut [T],
    conj: bool,
) -> Result<(), gemmstone_core::SolveError> {
    let n = eg.size;

    for (k, &orig_c) in eg.col_perm.iter().enumerate() {
        loc[k] = rhs[orig_c];
    }

    // 1. Forward solve `op(U) * y = Q^T * b`.
    for k in 0..n {
        let slot = eg.slot_of_col[k];
        let mut sum = loc[k];
        let us = eg.slot_u_ptrs[slot];
        let ue = eg.slot_u_ptrs[slot + 1];

        for (&j_idx, &uv) in eg.slot_u_indices[us..ue]
            .iter()
            .zip(&eg.slot_u_values[us..ue])
        {
            let v = if conj { uv.conj() } else { uv };
            sum = Arithmetic::mul_add(-v, loc[j_idx.to_usize()], sum);
        }

        let (d, inv) = if conj {
            (eg.slot_u_diag[slot].conj(), eg.slot_u_inv_diag[slot].conj())
        } else {
            (eg.slot_u_diag[slot], eg.slot_u_inv_diag[slot])
        };
        loc[k] = div_scalar_cached(sum, d, inv)?;
    }

    // 2. Backward solve `op(L) * z = y`.
    for k in (0..n).rev() {
        let slot = eg.slot_of_col[k];
        let mut sum = loc[k];
        let ls = eg.slot_l_ptrs[slot];
        let le = eg.slot_l_ptrs[slot + 1];

        for (&r_idx, &lv) in eg.slot_l_indices[ls..le]
            .iter()
            .zip(&eg.slot_l_values[ls..le])
        {
            let v = if conj { lv.conj() } else { lv };
            sum = Arithmetic::mul_add(-v, loc[r_idx.to_usize()], sum);
        }

        if !sum.is_finite() {
            return Err(gemmstone_core::SolveError::OutOfRange);
        }

        loc[k] = sum;
    }

    for (k, &orig_r) in eg.row_perm.iter().enumerate() {
        rhs[orig_r] = loc[k];
    }

    Ok(())
}
