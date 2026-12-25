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
//!   matrices below cutoff, or when `GEMMSTONE_DISABLE_METAL=1` / `EDA_DISABLE_METAL=1` is set.
use gemmstone_core::{
    Accum, Executor, LinOp, Major, MemBuffer, MemStack, Preconditioner, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_sparse::{AmgOptions, AmgPreconditioner, CompressedView};

mod hierarchy;
pub use hierarchy::{MetalAmgHierarchy, MetalAmgLevel};

use crate::{MetalContext, MetalCoreKernels, MetalError, SharedMetalBuffer, validate_csr_u32};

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
/// when `metal` is disabled, or when `GEMMSTONE_DISABLE_METAL=1` / `EDA_DISABLE_METAL=1` is set.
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
    pub fn build_with_min_level_nodes(
        a: CompressedView<'_, f32, u32>,
        min_level_nodes: usize,
    ) -> Result<Self, SolveError> {
        Self::build_with_options(a, AmgOptions::default(), min_level_nodes)
    }

    /// Build a [`MetalAmgPreconditioner`] using default [`AmgOptions`] and the calibrated GPU
    /// level threshold (`2048`).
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
                exec.check_cancelled()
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
        let arena = crate::SharedMetalArena::global().ok_or(SolveError::UnsupportedOperation)?;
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
