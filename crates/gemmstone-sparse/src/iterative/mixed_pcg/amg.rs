//! Aggregation multigrid with a single stack-backed V-cycle.
use super::{
    Fp32Csr, check_vectors,
    coarsening::{build_galerkin_coarse, build_strong_aggregates},
};
use gemmstone_core::{
    Executor, MemBuffer, MemStack, Preconditioner, Scratch, Side, SolveError, StackReq,
    StructureError, VectorView, VectorViewMut,
};
use gemmstone_kernels::potrf;

/// One level of an unsmoothed aggregation `FP32` Algebraic Multigrid (`AMG`) hierarchy.
#[derive(Clone, Debug)]
pub struct AmgLevel {
    /// System matrix at this level.
    pub a: Fp32Csr,
    /// `agg_of[fine_node] = coarse_node` (piecewise-constant prolongation `P`, restriction `R = P^T`).
    pub agg_of: Vec<u32>,
    /// Number of aggregates at the next coarser level.
    pub n_coarse: usize,
}

/// Aggregation multigrid V-cycle for symmetric positive definite systems.
///
/// The hierarchy uses FP32 smoothing and, on small coarse grids, an FP64
/// Cholesky solve. Reuse an [`AmgScratch`] or provide the stack requested
/// by [`Preconditioner::apply_scratch_req`] to avoid allocations during solves.
#[derive(Clone, Debug)]
pub struct Fp32AmgPreconditioner {
    levels: Vec<AmgLevel>,
    coarse_a: Fp32Csr,
    coarse_chol: Option<gemmstone_matrix::Mat<f64>>,
    pre_post_sweeps: usize,
}

impl Fp32AmgPreconditioner {
    /// Build a multi-level `FP32` aggregation AMG hierarchy from an equilibrated `FP32` SPD CSR matrix.
    pub fn build(fine: Fp32Csr) -> Self {
        let mut levels = Vec::new();
        let mut cur = fine;
        let max_coarse = 128usize;

        while cur.dim() > max_coarse && levels.len() < 10 {
            let (agg_of, n_coarse) = build_strong_aggregates(&cur, 0.25);
            if n_coarse == 0 || n_coarse >= cur.dim() - cur.dim() / 5 {
                // Insufficient coarsening ratio: stop hierarchy here.
                break;
            }
            // Keep the current level if further coarsening exceeds FP32 range.
            let Ok(next) = build_galerkin_coarse(&cur, &agg_of, n_coarse) else {
                break;
            };
            levels.push(AmgLevel {
                a: cur,
                agg_of,
                n_coarse,
            });
            cur = next;
        }

        // Use smoothing instead if the coarse grid is too large or factorization fails.
        let coarse_chol = if cur.dim() > 0 && cur.dim() <= 512 {
            let mut dense = gemmstone_matrix::Mat::<f64>::zeros(cur.dim(), cur.dim());
            for r in 0..cur.dim() {
                for k in cur.row_ptr()[r] as usize..cur.row_ptr()[r + 1] as usize {
                    let c = cur.col_idx()[k] as usize;
                    dense[(r, c)] += cur.values()[k] as f64;
                }
            }
            // Ensure exact symmetry on coarse matrix
            for r in 0..cur.dim() {
                for c in (r + 1)..cur.dim() {
                    let avg = 0.5 * (dense[(r, c)] + dense[(c, r)]);
                    dense[(r, c)] = avg;
                    dense[(c, r)] = avg;
                }
            }
            let mut buf =
                MemBuffer::new(potrf::factor_scratch_req::<f64>(cur.dim(), Executor::Seq));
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

        Self {
            levels,
            coarse_a: cur,
            coarse_chol,
            pre_post_sweeps: 2,
        }
    }

    /// Fine-level operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.levels
            .first()
            .map_or(self.coarse_a.dim(), |lvl| lvl.a.dim())
    }

    /// Number of multigrid levels, including the coarsest grid.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    /// Read-only hierarchy for external accelerator backends.
    #[inline]
    pub fn levels(&self) -> &[AmgLevel] {
        &self.levels
    }
}

/// Reusable storage for the active hierarchy. A default buffer grows on first use.
#[derive(Clone, Debug, Default)]
pub struct AmgScratch {
    bytes: Vec<std::mem::MaybeUninit<u8>>,
}

impl AmgScratch {
    fn prepare(&mut self, req: StackReq) -> Result<&mut MemStack, SolveError> {
        let available_bytes = self.bytes.len();
        if req.layout().is_err() {
            return Err(SolveError::InsufficientScratch {
                required_bytes: usize::MAX,
                available_bytes,
            });
        }

        if !MemStack::new(&mut self.bytes).can_hold(req) {
            let required_bytes = req.unaligned_bytes_required();
            self.bytes
                .try_reserve_exact(required_bytes - available_bytes)
                .map_err(|_| SolveError::InsufficientScratch {
                    required_bytes,
                    available_bytes,
                })?;
            self.bytes
                .resize(required_bytes, std::mem::MaybeUninit::uninit());
        }

        Ok(MemStack::new(&mut self.bytes))
    }
}

impl Fp32AmgPreconditioner {
    /// Allocate storage for repeated V-cycles on contiguous vectors.
    /// Use [`AmgScratch::default`] for fallible growth during the first application.
    pub fn alloc_scratch(&self) -> AmgScratch {
        let bytes = self.cycle_req(0, Executor::Seq).unaligned_bytes_required();
        AmgScratch {
            bytes: vec![std::mem::MaybeUninit::uninit(); bytes],
        }
    }

    fn cycle_req(&self, start: usize, exec: Executor<'_>) -> StackReq {
        let n = self.coarse_a.dim();
        let mut req = if self.coarse_chol.is_some() {
            StackReq::new::<f64>(n).and(potrf::solve_scratch_req::<f64>(n, 1, exec))
        } else {
            StackReq::EMPTY
        };

        // Residuals are consumed during restriction. The next level reuses
        // their storage while the coarse RHS and solution remain live.
        for level in self.levels[start..].iter().rev() {
            let vectors = StackReq::new::<f32>(level.n_coarse).array(2);
            let residual = StackReq::new::<f32>(level.a.dim());
            req = vectors.and(residual.or(req));
        }
        req
    }

    /// Solve from a hierarchy level, including the coarsest level, using
    /// caller-owned scratch. Invalid levels and lengths leave `x` untouched.
    pub fn solve_from_level_with_scratch(
        &self,
        start: usize,
        rhs: &[f32],
        x: &mut [f32],
        scratch: &mut AmgScratch,
    ) -> Result<(), SolveError> {
        self.solve_level(start, rhs, x, Executor::Seq, scratch)
    }

    pub(super) fn solve_level(
        &self,
        start: usize,
        rhs: &[f32],
        x: &mut [f32],
        exec: Executor<'_>,
        scratch: &mut AmgScratch,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        if start >= self.num_levels() {
            return Err(StructureError::IndexOutOfBounds {
                index: start,
                bound: self.num_levels(),
            }
            .into());
        }
        let n = self
            .levels
            .get(start)
            .map_or(self.coarse_a.dim(), |level| level.a.dim());
        check_vectors(n, rhs.len(), x.len())?;
        let stack = scratch.prepare(self.cycle_req(start, exec))?;
        self.v_cycle(start, rhs, x, exec, stack)
    }

    /// Apply one V-cycle, growing scratch only when the current buffer is too small.
    pub fn try_apply_with_scratch(
        &self,
        r: &[f32],
        z: &mut [f32],
        scratch: &mut AmgScratch,
    ) -> Result<(), SolveError> {
        self.solve_from_level_with_scratch(0, r, z, scratch)
    }

    /// Apply one V-cycle with temporary storage.
    pub fn try_apply(&self, r: &[f32], z: &mut [f32]) -> Result<(), SolveError> {
        self.try_apply_with_scratch(r, z, &mut AmgScratch::default())
    }

    /// Apply one V-cycle using reusable storage.
    ///
    /// # Panics
    /// Panics on invalid lengths or insufficient storage. Use [`Self::try_apply_with_scratch`]
    /// to handle errors.
    pub fn apply_with_scratch(&self, r: &[f32], z: &mut [f32], scratch: &mut AmgScratch) {
        self.try_apply_with_scratch(r, z, scratch)
            .expect("AMG V-cycle failed");
    }

    /// Apply one V-cycle using temporary storage.
    ///
    /// # Panics
    /// Panics on invalid lengths or insufficient storage. Use [`Self::try_apply`] to handle errors.
    pub fn apply(&self, r: &[f32], z: &mut [f32]) {
        self.try_apply(r, z).expect("AMG V-cycle failed");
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
        level
            .a
            .smooth_with_executor(rhs, x, self.pre_post_sweeps, exec)?;

        let nc = level.n_coarse;
        let (mut coarse_rhs, stack) = stack.make_with::<f32>(nc, |_| 0.0);
        let (mut correction, stack) = stack.make_with::<f32>(nc, |_| 0.0);

        {
            let (mut product, _) = stack.make_with::<f32>(rhs.len(), |_| 0.0);
            level.a.spmv_with_executor(x, &mut product, exec)?;
            for i in 0..rhs.len() {
                coarse_rhs[level.agg_of[i] as usize] += rhs[i] - product[i];
            }
        }

        self.v_cycle(lvl + 1, &coarse_rhs, &mut correction, exec, stack)?;
        for (value, &aggregate) in x.iter_mut().zip(&level.agg_of) {
            *value += correction[aggregate as usize];
        }

        level
            .a
            .smooth_with_executor(rhs, x, self.pre_post_sweeps, exec)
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
                // Retry a failed numeric solve with the smoother.
                Err(SolveError::Numeric(_)) => {}
                Err(error) => return Err(error),
            }
        }

        self.coarse_a.smooth_with_executor(rhs, x, 12, exec)
    }
}

impl Preconditioner<f32> for Fp32AmgPreconditioner {
    fn dim(&self) -> usize {
        self.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        StackReq::new::<f32>(self.dim())
            .array(2)
            .and(self.cycle_req(0, exec))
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
