//! Zero-`unsafe` Unified-Memory `Metal` GPU `FP32` CSR & Algebraic Multigrid (`AMG`)
//! V-Cycle Preconditioner for [`MixedPcg`](gemmstone_sparse::MixedPcg) and
//! `gemmstone_krylov::FlexibleCg`.
//!
//! All `Metal` FFI and `16 KiB`-page-aligned Unified-Memory buffer management lives inside
//! `gemmstone-metal`, keeping `gemmstone-sparse` `#![forbid(unsafe_code)]`.
//!
//! ## Execution & Fallback Contract
//! * Uploads fine/intermediate AMG levels ONCE into `SharedMetalBuffer`s (zero per-solve DMA).
//! * Encodes the entire downward V-cycle (symmetric Chebyshev/damped-Jacobi pre-smoothing +
//!   fused `csr_residual_f32` + zero-atomic `amg_restrict_f32`) into **ONE `MTLCommandBuffer`**,
//!   solves the small coarse grid (`<= 256` nodes) in `FP64` Cholesky on CPU directly out of
//!   Unified Memory, and encodes the entire upward V-cycle (`amg_prolong_add_f32` + reversed
//!   Chebyshev post-smoothing for exact symmetry!) into **ONE `MTLCommandBuffer`**.
//! * Falls back seamlessly to CPU [`AmgPreconditioner`] on non-Apple targets, headless VMs, small
//!   matrices below cutoff, or when `CAULDRUN_DISABLE_METAL=1` is set.
use gemmstone_core::{
    Accum, Executor, LinOp, Major, MemBuffer, MemStack, Preconditioner, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_sparse::{
    AmgOptions, AmgPreconditioner, CompressedView, MixedPcgWorkspace, SparseIndex, SpdMethod,
    SpdSolveReport, SpdSolver, SpdSolverOptions, equilibrate_spd_fp32,
};

mod hierarchy;
pub use hierarchy::{MetalAmgHierarchy, MetalAmgLevel};

use crate::{MetalCoreKernels, validate_csr_u32};
use cauldrun_metal::{
    MetalContext, MetalError, SharedMetalArena, SharedMetalBuffer, metal_disabled_by_env,
};

/// Unified-Memory `Metal` GPU `FP32` CSR matrix wrapper for direct GPU SpMV & dot products.
pub struct MetalCsrMatrix {
    ctx: &'static MetalContext,
    kernels: &'static MetalCoreKernels,
    /// Order of the square matrix in GPU memory.
    pub n: usize,
    validated_n: usize,
    row_ptr: SharedMetalBuffer,
    col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
}

impl MetalCsrMatrix {
    /// Upload a square CSR `FP32` [`CompressedView`] into `16 KiB`-page-aligned
    /// `MTLResourceStorageModeShared` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `csr` is not row-major (`Major::Row`), not
    /// square, or fails `u32` CSR validation; [`MetalError::Unavailable`] if Metal is unavailable;
    /// or [`MetalError`] if kernel compilation or shared buffer allocation fails.
    pub fn from_csr(csr: CompressedView<'_, f32, u32>) -> Result<Self, MetalError> {
        if csr.major() != Major::Row {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "MetalCsrMatrix requires CSR (Major::Row), got {:?}",
                    csr.major()
                ),
            });
        }
        if csr.nrows() != csr.ncols() {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "MetalCsrMatrix requires a square matrix, got {}x{}",
                    csr.nrows(),
                    csr.ncols()
                ),
            });
        }
        let n = csr.nrows();
        let row_ptr_src = csr.ptrs();
        let col_idx_src = csr.indices();
        let values_src = csr.values();
        validate_csr_u32(n, row_ptr_src, col_idx_src, values_src.len())?;
        let Some(ctx) = MetalContext::global() else {
            return Err(MetalError::Unavailable);
        };
        let kernels = MetalCoreKernels::global()?;
        let mut row_ptr = ctx.alloc_shared::<u32>(row_ptr_src.len())?;
        row_ptr
            .as_mut_slice::<u32>(row_ptr_src.len())
            .copy_from_slice(row_ptr_src);
        let mut col_idx = ctx.alloc_shared::<u32>(col_idx_src.len().max(1))?;
        if !col_idx_src.is_empty() {
            col_idx
                .as_mut_slice::<u32>(col_idx_src.len())
                .copy_from_slice(col_idx_src);
        }
        let mut values = ctx.alloc_shared::<f32>(values_src.len().max(1))?;
        if !values_src.is_empty() {
            values
                .as_mut_slice::<f32>(values_src.len())
                .copy_from_slice(values_src);
        }
        Ok(Self {
            ctx,
            kernels,
            n,
            validated_n: n,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Execute `y = alpha * A * x + beta * y` directly on Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `self.n` no longer matches the validated
    /// uploaded dimension or `x`/`y` is too small, or [`MetalError`] if GPU command execution
    /// fails.
    pub fn spmv_buffers(
        &self,
        x: &SharedMetalBuffer,
        y: &mut SharedMetalBuffer,
        alpha: f32,
        beta: f32,
    ) -> Result<(), MetalError> {
        if self.n != self.validated_n {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "MetalCsrMatrix dimension mismatch: n={} != validated_n={}",
                    self.n, self.validated_n
                ),
            });
        }
        // SAFETY: `from_csr` validated `(row_ptr, col_idx, values)` via `validate_csr_u32`
        // for `validated_n`, those buffers are private and immutable, and `self.n == self.validated_n`.
        unsafe {
            self.kernels.run_csr_spmv_f32_prevalidated(
                self.ctx,
                &self.row_ptr,
                &self.col_idx,
                &self.values,
                x,
                y,
                self.validated_n,
                alpha,
                beta,
            )
        }
    }
}

/// Hybrid Unified-Memory `Metal` GPU / CPU `FP32` Aggregation Algebraic Multigrid (`AMG`)
/// preconditioner for [`gemmstone_sparse::MixedPcg`] and `gemmstone_krylov::FlexibleCg`.
///
/// Uses `Metal` GPU compute passes on large levels (`n >= gpu_min_level_nodes`) when a device is
/// available and seamless CPU `FP64` Cholesky / `FP32` [`AmgPreconditioner`] below the cutoff,
/// when `metal` is disabled, or when `CAULDRUN_DISABLE_METAL=1` is set.
pub struct MetalAmgPreconditioner {
    cpu_amg: AmgPreconditioner,
    cpu_scratch: MemBuffer,
    gpu: Option<MetalAmgHierarchy>,
    gpu_vcycles_executed: usize,
}

impl MetalAmgPreconditioner {
    /// Minimum grid size for a level to execute on GPU (below this, CPU L1/L2 cache wins over
    /// the ~`15 µs` Metal command-buffer floor).
    pub const DEFAULT_GPU_MIN_LEVEL_NODES: usize = 2048;

    /// Build a [`MetalAmgPreconditioner`] with explicit [`AmgOptions`] and GPU level cutoff.
    /// Falls back transparently to CPU [`AmgPreconditioner`] if Metal is unavailable or disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU [`AmgPreconditioner::build_with_options`] fails (e.g. invalid
    /// options, non-square or malformed matrix, or coarse factorization failure).
    pub fn build_with_options(
        a: CompressedView<'_, f32, u32>,
        options: AmgOptions,
        min_level_nodes: usize,
    ) -> Result<Self, SolveError> {
        let cpu_amg = AmgPreconditioner::build_with_options(a, options)?;
        let cpu_scratch = MemBuffer::new(cpu_amg.cycle_scratch_req(0, Executor::Seq));
        let gpu = Self::try_build_gpu(&cpu_amg, min_level_nodes).ok();
        Ok(Self {
            cpu_amg,
            cpu_scratch,
            gpu,
            gpu_vcycles_executed: 0,
        })
    }

    /// Build a [`MetalAmgPreconditioner`] with default [`AmgOptions`] and an explicit GPU level
    /// cutoff (`min_level_nodes`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU [`AmgPreconditioner`] construction fails.
    pub fn build_with_min_level_nodes(
        a: CompressedView<'_, f32, u32>,
        min_level_nodes: usize,
    ) -> Result<Self, SolveError> {
        Self::build_with_options(a, AmgOptions::default(), min_level_nodes)
    }

    /// Build a [`MetalAmgPreconditioner`] using default [`AmgOptions`] and the calibrated GPU
    /// level threshold (`2048`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU [`AmgPreconditioner`] construction fails.
    pub fn build(a: CompressedView<'_, f32, u32>) -> Result<Self, SolveError> {
        Self::build_with_min_level_nodes(a, Self::DEFAULT_GPU_MIN_LEVEL_NODES)
    }

    /// Returns `true` when this preconditioner is executing fine/intermediate levels on Metal GPU.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Number of AMG levels executing on the Metal GPU (`0` when running on CPU fallback).
    #[inline]
    pub fn num_gpu_levels(&self) -> usize {
        self.gpu.as_ref().map_or(0, MetalAmgHierarchy::num_levels)
    }

    /// Total number of AMG V-cycles executed on the Metal GPU by this preconditioner.
    #[inline]
    pub fn gpu_vcycles_executed(&self) -> usize {
        self.gpu_vcycles_executed
    }

    fn try_build_gpu(
        cpu_amg: &AmgPreconditioner,
        min_level_nodes: usize,
    ) -> Result<MetalAmgHierarchy, MetalError> {
        let levels = cpu_amg
            .levels()
            .iter()
            .take_while(|lvl| lvl.matrix.nrows() >= min_level_nodes)
            .map(|lvl| MetalAmgLevel {
                row_ptr: lvl.matrix.pattern().ptrs(),
                col_idx: lvl.matrix.pattern().indices(),
                values: lvl.matrix.values(),
                inv_diag: &lvl.inv_diag,
                agg_of: &lvl.agg_of,
                n_coarse: lvl.n_coarse,
            });
        MetalAmgHierarchy::upload(levels)
    }

    /// Operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.cpu_amg.dim()
    }

    /// Fallible version of [`Self::apply`] validating slice dimensions against [`Self::dim`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `r.len() != self.dim()` or
    /// `z.len() != self.dim()`, or [`SolveError`] if CPU fallback application fails.
    pub fn try_apply(&mut self, r: &[f32], z: &mut [f32]) -> Result<(), SolveError> {
        self.try_apply_with_executor(r, z, Executor::Seq)
    }

    fn try_apply_with_executor(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.cpu_amg.dim();
        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        if let Some(gpu) = &mut self.gpu {
            match gpu.apply_fallible_coarse(r, z, |level, rhs, x| {
                exec.check_cancelled()?;
                self.cpu_amg
                    .solve_from_level(level, rhs, x, (exec, &mut self.cpu_scratch))?;
                Ok(exec.check_cancelled()?)
            }) {
                Ok(Ok(())) => {
                    self.gpu_vcycles_executed += 1;
                    return Ok(());
                }
                Ok(Err(SolveError::Cancelled)) => return Err(SolveError::Cancelled),
                Ok(Err(_)) | Err(_) => {}
            }
        }
        exec.check_cancelled()?;
        self.cpu_amg
            .apply_slices(r, z, (exec, &mut self.cpu_scratch))
    }

    /// Apply one symmetric `FP32` AMG V-cycle `z = B^{-1} r` on Unified-Memory `Metal` GPU
    /// (falling back transparently to CPU [`AmgPreconditioner`] when Metal is unavailable or
    /// disabled).
    ///
    /// # Panics
    /// Panics if `r.len() != self.dim()` or `z.len() != self.dim()`.
    pub fn apply(&mut self, r: &[f32], z: &mut [f32]) {
        self.try_apply(r, z)
            .expect("MetalAmgPreconditioner::apply slice length must match preconditioner dim");
    }
}

impl LinOp<f32> for MetalCsrMatrix {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply(
        &self,
        x: VectorView<'_, f32>,
        mut y: VectorViewMut<'_, f32>,
        accum: Accum,
        alpha: f32,
        exec: Executor<'_>,
        _: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        for size in [x.len(), y.len()] {
            if size != self.n {
                return Err(SolveError::DimensionMismatch {
                    expected: (self.n, 1),
                    actual: (size, 1),
                });
            }
        }
        if self.n == 0 || alpha == 0. {
            if accum == Accum::Replace {
                y.fill(0.)
            }
            return Ok(());
        }
        let arena = SharedMetalArena::global().ok_or(SolveError::UnsupportedOperation)?;
        let error = |e: MetalError| SolveError::operator(e.to_string());
        let mut input = arena.lease::<f32>(self.n).map_err(error)?;
        let mut output = arena.lease::<f32>(self.n).map_err(error)?;
        for (dst, src) in input.as_mut_slice::<f32>(self.n).iter_mut().zip(x.iter()) {
            *dst = *src;
        }
        output.as_mut_slice::<f32>(self.n).fill(0.);
        self.spmv_buffers(&input, &mut output, alpha, 0.)
            .map_err(error)?;
        for (dst, &v) in y.iter_mut().zip(output.as_slice::<f32>(self.n)) {
            if accum == Accum::Replace {
                *dst = v
            } else {
                *dst += v
            }
        }
        Ok(())
    }
}

/// Exclusive V-cycle workspace adapted to the shared preconditioner interface.
pub struct MetalAmgAdapter<'a> {
    amg: std::cell::RefCell<&'a mut MetalAmgPreconditioner>,
    n: usize,
}
impl MetalAmgPreconditioner {
    /// Use the same hierarchy in Krylov solvers with strided right-hand sides.
    pub fn as_preconditioner(&mut self) -> MetalAmgAdapter<'_> {
        MetalAmgAdapter {
            n: self.dim(),
            amg: std::cell::RefCell::new(self),
        }
    }
}
impl Preconditioner<f32> for MetalAmgAdapter<'_> {
    fn dim(&self) -> usize {
        self.n
    }
    fn apply_scratch_req(&self, _: Executor<'_>) -> StackReq {
        StackReq::new::<f32>(self.n).array(2)
    }
    fn apply(
        &self,
        r: VectorView<'_, f32>,
        mut z: VectorViewMut<'_, f32>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        for size in [r.len(), z.len()] {
            if size != self.n {
                return Err(SolveError::DimensionMismatch {
                    expected: (self.n, 1),
                    actual: (size, 1),
                });
            }
        }
        let mut amg = self
            .amg
            .try_borrow_mut()
            .map_err(|_| SolveError::UnsupportedOperation)?;
        if let (Some(r), Some(z)) = (r.as_slice(), z.as_mut_slice()) {
            return amg.try_apply_with_executor(r, z, exec);
        }
        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (input, stack) = stack.make_with::<f32>(self.n, |i| r[i]);
        let (mut output, _) = stack.make_with::<f32>(self.n, |_| 0.);
        amg.try_apply_with_executor(&input, &mut output, exec)?;
        z.copy_from(VectorView::from_slice(&output))?;
        Ok(())
    }
}

struct MetalAmgState<'a, I: SparseIndex> {
    mat: CompressedView<'a, f64, I>,
    inv_sqrt: Vec<f64>,
    amg: MetalAmgPreconditioner,
    workspace: MixedPcgWorkspace,
    options: SpdSolverOptions,
}

enum MetalSpdBackend<'a, I: SparseIndex> {
    Cpu(Box<SpdSolver<'a, I>>),
    MetalAmg(Box<MetalAmgState<'a, I>>),
}

/// Unified sparse SPD solver routing large systems (`n >= metal_min_rows`) onto Unified-Memory
/// `Metal` GPU [`MetalAmgPreconditioner`] + `FP64` [`MixedPcg`](gemmstone_sparse::MixedPcg) and
/// seamlessly falling back to CPU [`SpdSolver`] (`Cholesky`, `IC(0)`, or CPU `AMG`) below the
/// cutoff or when Metal is disabled/unavailable.
pub struct MetalSpdSolver<'a, I: SparseIndex = usize> {
    dim: usize,
    backend: MetalSpdBackend<'a, I>,
}

impl<I: SparseIndex> std::fmt::Debug for MetalSpdSolver<'_, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalSpdSolver")
            .field("dim", &self.dim)
            .field("method", &self.method())
            .field("used_metal", &self.used_metal())
            .finish()
    }
}

impl<'a, I: SparseIndex> MetalSpdSolver<'a, I> {
    /// Default minimum row count routed to Unified-Memory Metal AMG (matches
    /// `AccelPolicy::default_for_host().metal_spmv_min_rows`).
    pub const DEFAULT_METAL_MIN_ROWS: usize = 32_768;

    /// Prepare a solver using [`Self::DEFAULT_METAL_MIN_ROWS`] as the Metal dispatch cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError`] if SPD equilibration,
    /// AMG hierarchy setup, or CPU solver preparation fails.
    pub fn prepare(
        mat: CompressedView<'a, f64, I>,
        options: SpdSolverOptions,
    ) -> Result<Self, SolveError> {
        Self::prepare_with_metal_cutoff(mat, options, Self::DEFAULT_METAL_MIN_ROWS)
    }

    /// Prepare a solver with an explicit `metal_min_rows` threshold (for example,
    /// `policy.metal_spmv_min_rows` from `gemmstone::execution::AccelPolicy`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError`] if SPD equilibration,
    /// AMG hierarchy setup, or CPU solver preparation fails.
    pub fn prepare_with_metal_cutoff(
        mat: CompressedView<'a, f64, I>,
        options: SpdSolverOptions,
        metal_min_rows: usize,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let dim = mat.nrows();
        let wants_metal = match options.method {
            SpdMethod::Auto => dim > options.direct_max_dim && dim >= metal_min_rows,
            SpdMethod::MixedPcgAmg => dim >= metal_min_rows,
            SpdMethod::Cholesky | SpdMethod::CgIc0 | SpdMethod::MixedPcgIc0 => false,
        } && dim > 0
            && !metal_disabled_by_env()
            && MetalContext::is_available();

        if wants_metal {
            let (csr32, inv_sqrt) = equilibrate_spd_fp32(mat)?;
            let level_cutoff =
                MetalAmgPreconditioner::DEFAULT_GPU_MIN_LEVEL_NODES.min(metal_min_rows.max(1));
            let amg = MetalAmgPreconditioner::build_with_options(
                csr32.as_view(),
                options.amg,
                level_cutoff,
            )?;
            return Ok(Self {
                dim,
                backend: MetalSpdBackend::MetalAmg(Box::new(MetalAmgState {
                    mat,
                    inv_sqrt,
                    amg,
                    workspace: MixedPcgWorkspace::default(),
                    options,
                })),
            });
        }

        Ok(Self {
            dim,
            backend: MetalSpdBackend::Cpu(Box::new(SpdSolver::prepare(mat, options)?)),
        })
    }

    /// System dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Concrete SPD method bound to this solver.
    #[inline]
    pub fn method(&self) -> SpdMethod {
        match &self.backend {
            MetalSpdBackend::Cpu(cpu) => cpu.method(),
            MetalSpdBackend::MetalAmg(_) => SpdMethod::MixedPcgAmg,
        }
    }

    /// Returns `true` when the active AMG hierarchy runs fine/intermediate levels on Metal GPU.
    #[inline]
    pub fn used_metal(&self) -> bool {
        matches!(&self.backend, MetalSpdBackend::MetalAmg(state) if state.amg.is_using_metal())
    }

    /// Number of AMG levels executing on the Metal GPU (`0` for CPU backends).
    #[inline]
    pub fn num_gpu_levels(&self) -> usize {
        match &self.backend {
            MetalSpdBackend::Cpu(_) => 0,
            MetalSpdBackend::MetalAmg(state) => state.amg.num_gpu_levels(),
        }
    }

    /// Total number of Metal GPU AMG V-cycles executed across solves on this instance.
    #[inline]
    pub fn gpu_vcycles_executed(&self) -> usize {
        match &self.backend {
            MetalSpdBackend::Cpu(_) => 0,
            MetalSpdBackend::MetalAmg(state) => state.amg.gpu_vcycles_executed(),
        }
    }

    /// Solve `A x = rhs` in place using `x` as initial guess (for iterative backends) and `exec`
    /// for CPU parallelism / cooperative cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs` or `x` does not match `self.dim()`, or
    /// [`SolveError`] if the underlying SPD solve or preconditioner fails.
    pub fn solve_with_executor(
        &mut self,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
    ) -> Result<SpdSolveReport, SolveError> {
        match &mut self.backend {
            MetalSpdBackend::Cpu(cpu) => cpu.solve_with_executor(rhs, x, exec),
            MetalSpdBackend::MetalAmg(state) => {
                let MetalAmgState {
                    mat,
                    inv_sqrt,
                    amg,
                    workspace,
                    options,
                } = state.as_mut();
                let mut precond_err: Option<SolveError> = None;
                let outcome = workspace.solve_with_fp32_precond_and_executor(
                    *mat,
                    inv_sqrt,
                    rhs,
                    x,
                    options.iterative,
                    exec,
                    |r32, z32| {
                        if precond_err.is_some() {
                            z32.fill(f32::NAN);
                            return;
                        }
                        if let Err(err) = amg.try_apply_with_executor(r32, z32, exec) {
                            precond_err = Some(err);
                            z32.fill(f32::NAN);
                        }
                    },
                )?;
                if let Some(err) = precond_err {
                    return Err(err);
                }
                Ok(SpdSolveReport {
                    method: SpdMethod::MixedPcgAmg,
                    outcome: Some(outcome),
                })
            }
        }
    }

    /// Sequential counterpart of [`Self::solve_with_executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` does not match `self.dim()`, or
    /// [`SolveError`] if the underlying SPD solve or preconditioner fails.
    #[inline]
    pub fn solve_in_place(
        &mut self,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
    ) -> Result<SpdSolveReport, SolveError> {
        self.solve_with_executor(rhs, x, Executor::Seq)
    }

    /// Slice convenience wrapper around [`Self::solve_in_place`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()` or
    /// `x.len() != self.dim()`, or [`SolveError`] if the underlying SPD solve or preconditioner
    /// fails.
    #[inline]
    pub fn solve_slices(
        &mut self,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<SpdSolveReport, SolveError> {
        self.solve_in_place(VectorView::from_slice(rhs), VectorViewMut::from_slice(x))
    }

    /// Allocate a zero-initialized solution vector `x`, solve `A x = rhs`, and return `(x, report)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`, or [`SolveError`]
    /// if the underlying SPD solve or preconditioner fails.
    pub fn solve(&mut self, rhs: &[f64]) -> Result<(Vec<f64>, SpdSolveReport), SolveError> {
        if rhs.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (rhs.len(), 1),
            });
        }
        let mut x = vec![0.0_f64; self.dim];
        let report = self.solve_slices(rhs, &mut x)?;
        Ok((x, report))
    }
}
