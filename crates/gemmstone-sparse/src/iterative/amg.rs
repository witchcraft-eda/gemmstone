//! Configurable Aggregation Algebraic Multigrid (`AMG`) V-cycle preconditioner backed by
//! standard [`CompressedMat`] storage and [`MemStack`] scratch (zero per-cycle allocations).
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, ConjTrans, ExecContext, Executor, MemBuffer, MemStack, Preconditioner, Scratch, Side,
    SolveError, StackReq, StructureError, VectorView, VectorViewMut,
};
use gemmstone_kernels::potrf;

const UNASSIGNED: u32 = u32::MAX;

/// Configuration for [`AmgPreconditioner`].
///
/// Defaults build a pure variational Galerkin hierarchy (`A_c = Pᵀ A P`, `coarse_scale = 1.0`)
/// with strong-connection threshold `0.25`, up to `10` coarse levels, `2` symmetric Gauss–Seidel
/// pre-/post-smoothing sweeps, and a direct `FP64` Cholesky coarse solve for grids up to `512`
/// unknowns.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmgOptions {
    /// Strong-connection aggregation threshold `θ ∈ [0, 1]` (default `0.25`).
    pub strength_threshold: f32,
    /// Maximum number of coarse levels above the coarsest grid (default `10`).
    pub max_levels: usize,
    /// Stop coarsening once the active grid has at most `max_coarse_size` unknowns (default `128`).
    pub max_coarse_size: usize,
    /// Number of symmetric Gauss–Seidel pre- and post-smoothing sweeps per level (default `2`).
    pub pre_post_sweeps: usize,
    /// Maximum coarsest-grid dimension for direct `FP64` Cholesky factorization (default `512`).
    pub coarse_cholesky_limit: usize,
    /// Number of symmetric Gauss–Seidel fallback sweeps when direct coarse Cholesky is skipped or
    /// fails (default `12`).
    pub coarse_smoother_sweeps: usize,
    /// Multiplicative factor applied to Galerkin coarse operators `A_c = coarse_scale * Pᵀ A P`
    /// (default `1.0` — exact variational Galerkin).
    pub coarse_scale: f32,
}

impl Default for AmgOptions {
    fn default() -> Self {
        Self {
            strength_threshold: 0.25,
            max_levels: 10,
            max_coarse_size: 128,
            pre_post_sweeps: 2,
            coarse_cholesky_limit: 512,
            coarse_smoother_sweeps: 12,
            coarse_scale: 1.0,
        }
    }
}

impl AmgOptions {
    /// Return a copy with `strength_threshold` updated.
    #[inline]
    pub fn with_strength_threshold(mut self, strength_threshold: f32) -> Self {
        self.strength_threshold = strength_threshold;
        self
    }

    /// Return a copy with `max_levels` updated.
    #[inline]
    pub fn with_max_levels(mut self, max_levels: usize) -> Self {
        self.max_levels = max_levels;
        self
    }

    /// Return a copy with `max_coarse_size` updated.
    #[inline]
    pub fn with_max_coarse_size(mut self, max_coarse_size: usize) -> Self {
        self.max_coarse_size = max_coarse_size;
        self
    }

    /// Return a copy with `pre_post_sweeps` updated.
    #[inline]
    pub fn with_pre_post_sweeps(mut self, pre_post_sweeps: usize) -> Self {
        self.pre_post_sweeps = pre_post_sweeps;
        self
    }

    /// Return a copy with `coarse_cholesky_limit` updated.
    #[inline]
    pub fn with_coarse_cholesky_limit(mut self, coarse_cholesky_limit: usize) -> Self {
        self.coarse_cholesky_limit = coarse_cholesky_limit;
        self
    }

    /// Return a copy with `coarse_smoother_sweeps` updated.
    #[inline]
    pub fn with_coarse_smoother_sweeps(mut self, coarse_smoother_sweeps: usize) -> Self {
        self.coarse_smoother_sweeps = coarse_smoother_sweeps;
        self
    }

    /// Return a copy with `coarse_scale` updated.
    #[inline]
    pub fn with_coarse_scale(mut self, coarse_scale: f32) -> Self {
        self.coarse_scale = coarse_scale;
        self
    }

    /// Validate all AMG configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `strength_threshold` is not finite or outside
    /// `[0, 1]`, any of `max_coarse_size`, `pre_post_sweeps`, or `coarse_smoother_sweeps` is zero,
    /// or `coarse_scale` is not finite and strictly positive.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.strength_threshold.is_finite()
            || self.strength_threshold < 0.0
            || self.strength_threshold > 1.0
        {
            return Err(SolveError::InvalidOption {
                name: "strength_threshold",
                requirement: "finite and in [0, 1]",
            });
        }
        if self.max_coarse_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_coarse_size",
                requirement: "at least one",
            });
        }
        if self.pre_post_sweeps == 0 {
            return Err(SolveError::InvalidOption {
                name: "pre_post_sweeps",
                requirement: "at least one",
            });
        }
        if self.coarse_smoother_sweeps == 0 {
            return Err(SolveError::InvalidOption {
                name: "coarse_smoother_sweeps",
                requirement: "at least one",
            });
        }
        if !self.coarse_scale.is_finite() || self.coarse_scale <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "coarse_scale",
                requirement: "finite and strictly positive",
            });
        }
        Ok(())
    }
}

/// One level of an aggregation `FP32` Algebraic Multigrid (`AMG`) hierarchy.
#[derive(Clone, Debug)]
pub struct AmgLevel {
    /// Square CSR matrix at this level.
    pub matrix: CompressedMat<f32, u32>,
    /// Positive reciprocal diagonal weights (`1 / A_ii`, or `1.0` for missing/nonpositive diagonals).
    pub inv_diag: Vec<f32>,
    /// `agg_of[fine_node] = coarse_node` (piecewise-constant prolongation `P`, restriction `R = Pᵀ`).
    pub agg_of: Vec<u32>,
    /// Number of aggregates at the next coarser level.
    pub n_coarse: usize,
}

/// Configurable Aggregation Algebraic Multigrid (`AMG`) V-cycle preconditioner for real SPD
/// matrices.
///
/// Uses `FP32` symmetric Gauss–Seidel smoothing on fine/intermediate levels, pure variational
/// Galerkin coarsening (`A_c = Pᵀ A P` by default), and an `FP64` Cholesky direct solve on small
/// coarse grids. All V-cycle work buffers come from caller-provided [`MemStack`] / [`MemBuffer`]
/// / [`ExecContext`] scratch with **zero per-cycle heap allocations**.
#[derive(Clone, Debug)]
pub struct AmgPreconditioner {
    levels: Vec<AmgLevel>,
    coarse_matrix: CompressedMat<f32, u32>,
    coarse_inv_diag: Vec<f32>,
    coarse_chol: Option<gemmstone_matrix::Mat<f64>>,
    options: AmgOptions,
}

impl AmgPreconditioner {
    /// Build a multi-level `FP32` aggregation AMG hierarchy from a square `CSR` or `CSC` matrix
    /// using [`AmgOptions::default()`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `fine` is not square, [`SolveError::NonFinite`] if
    /// `fine` contains a non-finite entry, [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if dimensions or nonzeros exceed `u32::MAX`, or
    /// [`SolveError::OutOfRange`] if a fine-level reciprocal diagonal overflows `f32`.
    pub fn build<I: SparseIndex>(fine: CompressedView<'_, f32, I>) -> Result<Self, SolveError> {
        Self::build_with_options(fine, AmgOptions::default())
    }

    /// Build a multi-level `FP32` aggregation AMG hierarchy with explicit [`AmgOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::NonSquare`] if
    /// `fine` is not square, [`SolveError::NonFinite`] if `fine` contains a non-finite entry,
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if dimensions or
    /// nonzeros exceed `u32::MAX`, or [`SolveError::OutOfRange`] if a fine-level reciprocal
    /// diagonal overflows `f32`.
    pub fn build_with_options<I: SparseIndex>(
        fine: CompressedView<'_, f32, I>,
        options: AmgOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        if fine.nrows() != fine.ncols() {
            return Err(SolveError::NonSquare);
        }
        for &v in fine.values() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut cur = to_u32_csr(fine)?;
        let mut cur_inv_diag = compute_inv_diag(&cur)?;
        let mut levels = Vec::new();

        while cur.nrows() > options.max_coarse_size && levels.len() < options.max_levels {
            let (agg_of, n_coarse) =
                build_strong_aggregates(&cur, &cur_inv_diag, options.strength_threshold);
            if n_coarse == 0 || n_coarse >= cur.nrows() - cur.nrows() / 5 {
                // Insufficient coarsening ratio: stop hierarchy here.
                break;
            }
            let Ok(next) = build_galerkin_coarse(&cur, &agg_of, n_coarse, options.coarse_scale)
            else {
                break;
            };
            let Ok(next_inv_diag) = compute_inv_diag(&next) else {
                break;
            };
            levels.push(AmgLevel {
                matrix: cur,
                inv_diag: cur_inv_diag,
                agg_of,
                n_coarse,
            });
            cur = next;
            cur_inv_diag = next_inv_diag;
        }

        let coarse_chol = if cur.nrows() > 0 && cur.nrows() <= options.coarse_cholesky_limit {
            let nc = cur.nrows();
            let mut dense = gemmstone_matrix::Mat::<f64>::zeros(nc, nc);
            for r in 0..nc {
                let (cols, vals) = cur.as_view().lane(r);
                for (&c, &v) in cols.iter().zip(vals) {
                    dense[(r, c as usize)] += f64::from(v);
                }
            }
            for r in 0..nc {
                for c in (r + 1)..nc {
                    let avg = 0.5 * (dense[(r, c)] + dense[(c, r)]);
                    dense[(r, c)] = avg;
                    dense[(c, r)] = avg;
                }
            }
            let mut buf = MemBuffer::new(potrf::factor_scratch_req::<f64>(nc, Executor::Seq));
            potrf::factor_in_place(
                dense.view_mut(),
                Side::Lower,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .ok()
            .map(|()| dense)
        } else {
            None
        };

        Ok(Self {
            levels,
            coarse_matrix: cur,
            coarse_inv_diag: cur_inv_diag,
            coarse_chol,
            options,
        })
    }

    /// Fine-level operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.levels
            .first()
            .map_or(self.coarse_matrix.nrows(), |lvl| lvl.matrix.nrows())
    }

    /// Number of multigrid levels, including the coarsest grid.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    /// Active configuration used to construct this hierarchy.
    #[inline]
    pub fn options(&self) -> AmgOptions {
        self.options
    }

    /// Read-only fine and intermediate hierarchy levels (for GPU/external accelerator backends).
    #[inline]
    pub fn levels(&self) -> &[AmgLevel] {
        &self.levels
    }

    /// Coarsest-level matrix (solved directly by `FP64` Cholesky when factored, or by SGS sweeps).
    #[inline]
    pub fn coarse_matrix(&self) -> &CompressedMat<f32, u32> {
        &self.coarse_matrix
    }

    /// Exact transient scratch required by [`Self::solve_from_level`] starting from `start_level`.
    pub fn cycle_scratch_req(&self, start_level: usize, exec: Executor<'_>) -> StackReq {
        if start_level >= self.num_levels() {
            return StackReq::EMPTY;
        }
        let n = self.coarse_matrix.nrows();
        let mut req = if self.coarse_chol.is_some() {
            StackReq::new::<f64>(n).and(potrf::solve_scratch_req::<f64>(n, 1, exec))
        } else {
            StackReq::EMPTY
        };

        // Residuals are consumed during restriction; the next level reuses their storage while
        // the coarse RHS and correction vectors remain live.
        for level in self.levels[start_level..].iter().rev() {
            let vectors = StackReq::new::<f32>(level.n_coarse).array(2);
            let residual = StackReq::new::<f32>(level.matrix.nrows());
            req = vectors.and(residual.or(req));
        }
        req
    }

    /// Solve from hierarchy level `start_level` (including the coarsest level) using any borrowed
    /// [`ExecContext`] (e.g., `&mut MemBuffer`, `&mut MemStack`, `&mut SolveWorkspace`, or
    /// `(exec, scratch)`). Invalid levels and mismatched lengths leave `x` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::Structure`]
    /// wrapping [`StructureError::IndexOutOfBounds`] if `start_level >= self.num_levels()`,
    /// [`SolveError::DimensionMismatch`] if `rhs` or `x` does not match the level dimension, or
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small.
    pub fn solve_from_level<'s>(
        &self,
        start_level: usize,
        rhs: &[f32],
        x: &mut [f32],
        ctx: impl Into<ExecContext<'s>>,
    ) -> Result<(), SolveError> {
        let mut ctx = ctx.into();
        ctx.exec.check_cancelled()?;
        if start_level >= self.num_levels() {
            return Err(StructureError::IndexOutOfBounds {
                index: start_level,
                bound: self.num_levels(),
            }
            .into());
        }
        let n = self
            .levels
            .get(start_level)
            .map_or(self.coarse_matrix.nrows(), |lvl| lvl.matrix.nrows());
        check_vectors(n, rhs.len(), x.len())?;
        let stack = ctx
            .scratch
            .try_as_stack(self.cycle_scratch_req(start_level, ctx.exec))?;
        self.v_cycle(start_level, rhs, x, ctx.exec, stack)
    }

    /// Apply one fine-level V-cycle (`z = B^{-1} r`) to contiguous slices using any borrowed
    /// [`ExecContext`] (`&mut MemBuffer`, `&mut MemStack`, `(exec, scratch)`, etc.).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `r` or `z` does not have length `self.dim()`, or
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small.
    #[inline]
    pub fn apply_slices<'s>(
        &self,
        r: &[f32],
        z: &mut [f32],
        ctx: impl Into<ExecContext<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_from_level(0, r, z, ctx)
    }

    fn v_cycle(
        &self,
        lvl: usize,
        rhs: &[f32],
        x: &mut [f32],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        x.fill(0.0);

        let Some(level) = self.levels.get(lvl) else {
            return self.solve_coarse(rhs, x, exec, stack);
        };
        sgs_smooth_csr(
            level.matrix.as_view(),
            &level.inv_diag,
            rhs,
            x,
            self.options.pre_post_sweeps,
            exec,
        )?;

        let nc = level.n_coarse;
        let (mut coarse_rhs, stack) = stack.make_with::<f32>(nc, |_| 0.0);
        let (mut correction, stack) = stack.make_with::<f32>(nc, |_| 0.0);

        {
            let (mut product, _) = stack.make_with::<f32>(rhs.len(), |_| 0.0);
            spmv_with_executor(
                level.matrix.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(x),
                VectorViewMut::from_slice(&mut product),
                Accum::Replace,
                1.0,
                exec,
            )?;
            for i in 0..rhs.len() {
                coarse_rhs[level.agg_of[i] as usize] += rhs[i] - product[i];
            }
        }

        self.v_cycle(lvl + 1, &coarse_rhs, &mut correction, exec, stack)?;
        for (value, &aggregate) in x.iter_mut().zip(&level.agg_of) {
            *value += correction[aggregate as usize];
        }

        sgs_smooth_csr(
            level.matrix.as_view(),
            &level.inv_diag,
            rhs,
            x,
            self.options.pre_post_sweeps,
            exec,
        )
    }

    fn solve_coarse(
        &self,
        rhs: &[f32],
        x: &mut [f32],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if let Some(chol) = &self.coarse_chol {
            let (mut x64, stack) = stack.make_with::<f64>(rhs.len(), |i| f64::from(rhs[i]));
            match potrf::solve_with_cholesky_in_place(
                chol.view(),
                Side::Lower,
                VectorViewMut::from_slice(&mut x64).into_matrix(),
                exec,
                stack,
            ) {
                Ok(()) => {
                    for (value, &solution) in x.iter_mut().zip(x64.iter()) {
                        *value = solution as f32;
                    }
                    return Ok(());
                }
                Err(SolveError::Numeric(_)) => {}
                Err(error) => return Err(error),
            }
        }

        sgs_smooth_csr(
            self.coarse_matrix.as_view(),
            &self.coarse_inv_diag,
            rhs,
            x,
            self.options.coarse_smoother_sweeps,
            exec,
        )
    }
}

impl Preconditioner<f32> for AmgPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        StackReq::new::<f32>(self.dim())
            .array(2)
            .and(self.cycle_scratch_req(0, exec))
    }

    fn apply(
        &self,
        r: VectorView<'_, f32>,
        mut z: VectorViewMut<'_, f32>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.dim();
        check_vectors(n, r.len(), z.len())?;

        if let (Some(r_slice), Some(z_slice)) = (r.as_slice(), z.as_mut_slice()) {
            let mut scratch = Scratch::Fixed(stack);
            let stack = scratch.try_as_stack(self.cycle_scratch_req(0, exec))?;
            return self.v_cycle(0, r_slice, z_slice, exec, stack);
        }

        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (rhs, stack) = stack.make_with::<f32>(n, |i| r[i]);
        let (mut solution, stack) = stack.make_with::<f32>(n, |_| 0.0);
        self.v_cycle(0, &rhs, &mut solution, exec, stack)?;

        for (dst, &value) in z.iter_mut().zip(solution.iter()) {
            *dst = value;
        }
        Ok(())
    }
}

#[inline]
fn check_vectors(n: usize, input: usize, output: usize) -> Result<(), SolveError> {
    for len in [input, output] {
        if len != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (len, 1),
            });
        }
    }
    Ok(())
}

/// Convert any square `CompressedView<'_, f32, I>` into a CSR `CompressedMat<f32, u32>`.
fn to_u32_csr<I: SparseIndex>(
    view: CompressedView<'_, f32, I>,
) -> Result<CompressedMat<f32, u32>, SolveError> {
    let n = view.nrows();
    if n > u32::MAX as usize || view.nnz() > u32::MAX as usize {
        return Err(StructureError::IndexOverflow.into());
    }
    let csr_i = view.to_csr()?;
    let ptrs: Vec<u32> = csr_i
        .pattern()
        .ptrs()
        .iter()
        .map(|p| u32::try_from(p.to_usize()).map_err(|_| StructureError::IndexOverflow))
        .collect::<Result<_, _>>()?;
    let indices: Vec<u32> = csr_i
        .pattern()
        .indices()
        .iter()
        .map(|idx| u32::try_from(idx.to_usize()).map_err(|_| StructureError::IndexOverflow))
        .collect::<Result<_, _>>()?;
    let pattern = CompressedPattern::new(Major::Row, n, n, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(
        pattern,
        csr_i.values().to_vec(),
    )?)
}

fn compute_inv_diag(mat: &CompressedMat<f32, u32>) -> Result<Vec<f32>, SolveError> {
    let n = mat.nrows();
    let mut inv_diag = Vec::with_capacity(n);
    for row in 0..n {
        let d = mat
            .pattern()
            .find_offset(row, row)
            .map_or(0.0, |p| mat.values()[p]);
        let weight = if d > 0.0 { d.recip() } else { 1.0 };
        if !weight.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        inv_diag.push(weight);
    }
    Ok(inv_diag)
}

/// Forward + backward symmetric Gauss–Seidel smoother on a square CSR `FP32` matrix.
fn sgs_smooth_csr(
    a: CompressedView<'_, f32, u32>,
    inv_diag: &[f32],
    rhs: &[f32],
    x: &mut [f32],
    sweeps: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = a.nrows();
    for _ in 0..sweeps {
        for r in (0..n).chain((0..n).rev()) {
            if r % 128 == 0 {
                exec.check_cancelled()?;
            }
            let (cols, vals) = a.lane(r);
            let mut sum = rhs[r];
            for (&c_u32, &v) in cols.iter().zip(vals) {
                let c = c_u32 as usize;
                if c != r {
                    sum -= v * x[c];
                }
            }
            x[r] = sum * inv_diag[r];
        }
    }
    Ok(())
}

/// Greedy strong-connection aggregation (`~4:1` coarsening on 2D meshes, `~6–8:1` on 3D meshes).
fn build_strong_aggregates(
    a: &CompressedMat<f32, u32>,
    inv_diag: &[f32],
    theta: f32,
) -> (Vec<u32>, usize) {
    let n = a.nrows();
    let mut agg_of = vec![UNASSIGNED; n];
    let sqrt_diag: Vec<f32> = inv_diag
        .iter()
        .map(|&d| if d > 0.0 { (1.0 / d).sqrt() } else { 1.0 })
        .collect();

    let view = a.as_view();
    let mut next_agg = 0u32;

    // Pass 1: Seed aggregates from unassigned nodes with all unassigned strong neighbors.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }
        let (cols, vals) = view.lane(u);
        let sqrt_du = sqrt_diag[u];
        let mut has_strong_unassigned = false;
        let mut all_strong_unassigned = true;
        for (&c_u32, &val) in cols.iter().zip(vals) {
            let v = c_u32 as usize;
            if v == u {
                continue;
            }
            let aij = -val;
            if aij > theta * (sqrt_du * sqrt_diag[v]) {
                if agg_of[v] != UNASSIGNED {
                    all_strong_unassigned = false;
                } else {
                    has_strong_unassigned = true;
                }
            }
        }
        if has_strong_unassigned && all_strong_unassigned {
            let id = next_agg;
            next_agg += 1;
            agg_of[u] = id;
            for (&c_u32, &val) in cols.iter().zip(vals) {
                let v = c_u32 as usize;
                if v != u && agg_of[v] == UNASSIGNED {
                    let aij = -val;
                    if aij > theta * (sqrt_du * sqrt_diag[v]) {
                        agg_of[v] = id;
                    }
                }
            }
        }
    }

    // Pass 2: Attach remaining unassigned nodes to their strongest already-assigned neighbor,
    // or create a small pair/singleton aggregate.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }
        let (cols, vals) = view.lane(u);
        let mut best_agg = UNASSIGNED;
        let mut best_strength = 0.0_f32;
        for (&c_u32, &val) in cols.iter().zip(vals) {
            let v = c_u32 as usize;
            if v != u && agg_of[v] != UNASSIGNED {
                let w = val.abs();
                if w > best_strength {
                    best_strength = w;
                    best_agg = agg_of[v];
                }
            }
        }
        if best_agg != UNASSIGNED {
            agg_of[u] = best_agg;
        } else {
            let id = next_agg;
            next_agg += 1;
            agg_of[u] = id;
            for &c_u32 in cols {
                let v = c_u32 as usize;
                if v != u && agg_of[v] == UNASSIGNED {
                    agg_of[v] = id;
                }
            }
        }
    }

    (agg_of, next_agg as usize)
}

/// Variational Galerkin coarse matrix `A_c = coarse_scale * Pᵀ A_f P` for piecewise-constant
/// aggregation `P`, scattered into one flat buffer to avoid per-row heap allocations.
fn build_galerkin_coarse(
    a: &CompressedMat<f32, u32>,
    agg_of: &[u32],
    n_coarse: usize,
    coarse_scale: f32,
) -> Result<CompressedMat<f32, u32>, SolveError> {
    let view = a.as_view();
    let mut offsets = vec![0usize; n_coarse + 1];
    for (&aggregate, row) in agg_of.iter().zip(a.pattern().ptrs().windows(2)) {
        offsets[aggregate as usize + 1] += (row[1] - row[0]) as usize;
    }
    for cr in 0..n_coarse {
        offsets[cr + 1] += offsets[cr];
    }

    let total = offsets[n_coarse];
    let mut flat: Vec<(u32, f32)> = vec![(0, 0.0); total];
    let mut cursor = offsets[..n_coarse].to_vec();
    for (r, &aggregate) in agg_of.iter().enumerate() {
        let cr = aggregate as usize;
        let mut pos = cursor[cr];
        let (cols, vals) = view.lane(r);
        for (&c, &v) in cols.iter().zip(vals) {
            flat[pos] = (agg_of[c as usize], v);
            pos += 1;
        }
        cursor[cr] = pos;
    }

    let mut row_ptr = Vec::with_capacity(n_coarse + 1);
    let mut col_idx = Vec::with_capacity((total / 2).max(n_coarse));
    let mut values = Vec::with_capacity((total / 2).max(n_coarse));

    row_ptr.push(0u32);
    for cr in 0..n_coarse {
        let entries = &mut flat[offsets[cr]..offsets[cr + 1]];
        entries.sort_unstable_by_key(|&(c, _)| c);

        let mut idx = 0usize;
        while idx < entries.len() {
            let c = entries[idx].0;
            let mut sum = 0.0_f32;
            while idx < entries.len() && entries[idx].0 == c {
                sum += entries[idx].1;
                idx += 1;
            }
            let scaled = sum * coarse_scale;
            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            if scaled != 0.0 || c as usize == cr {
                col_idx.push(c);
                values.push(scaled);
            }
        }

        let end = u32::try_from(col_idx.len()).map_err(|_| StructureError::IndexOverflow)?;
        row_ptr.push(end);
    }

    let pattern = CompressedPattern::new(Major::Row, n_coarse, n_coarse, row_ptr, col_idx)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_strong_aggregates_avoids_diag_product_overflow_for_large_f32_entries() {
        let d = 1e25_f32;
        let off = -0.45 * d;
        let csr = CompressedMat::<f32, u32>::new(
            Major::Row,
            4,
            4,
            vec![0, 2, 5, 8, 10],
            vec![0, 1, 0, 1, 2, 1, 2, 3, 2, 3],
            vec![d, off, off, d, off, off, d, off, off, d],
        )
        .unwrap();
        let inv_diag = compute_inv_diag(&csr).unwrap();
        let (agg_of, n_coarse) = build_strong_aggregates(&csr, &inv_diag, 0.25);
        assert!(
            n_coarse <= 2,
            "strong connections at scale 1e25_f32 must coarsen 4 nodes to <= 2 aggregates, got {n_coarse} ({agg_of:?})"
        );
    }
}
