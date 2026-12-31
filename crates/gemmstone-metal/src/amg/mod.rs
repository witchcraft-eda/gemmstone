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

mod block_sa_amg;
mod hierarchy;
pub use block_sa_amg::MetalBlockSaAmgPreconditioner;
pub use hierarchy::{MetalAmgHierarchy, MetalAmgLevel};

pub use crate::{MetalAmgAsyncBatch, MetalAmgSlot as MetalAmgVcycleSlot};
use crate::{MetalAmgSlot, MetalCoreKernels, validate_csr_u32};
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
    nnz: usize,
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
            nnz: values_src.len(),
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

    #[inline]
    pub(crate) const fn core_kernels(&self) -> &'static MetalCoreKernels {
        self.kernels
    }

    #[inline]
    pub(crate) const fn validated_dim(&self) -> usize {
        self.validated_n
    }

    #[inline]
    pub(crate) const fn nnz(&self) -> usize {
        self.nnz
    }

    #[inline]
    pub(crate) const fn row_ptr_buf(&self) -> &SharedMetalBuffer {
        &self.row_ptr
    }

    #[inline]
    pub(crate) const fn col_idx_buf(&self) -> &SharedMetalBuffer {
        &self.col_idx
    }

    #[inline]
    pub(crate) const fn values_buf(&self) -> &SharedMetalBuffer {
        &self.values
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

    #[inline]
    pub(crate) fn try_apply_with_exec(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        self.try_apply_with_executor(r, z, exec)
    }

    /// Execute one AMG V-cycle reading directly from GPU buffer `r_buf` and writing into `z_buf`
    /// with zero fine-grid host vector copies. Returns `Ok(true)` when GPU executed directly, or
    /// `Ok(false)` when no GPU hierarchy is active and caller should use CPU slice fallback.
    pub(crate) fn try_apply_buffers(
        &mut self,
        r_buf: &SharedMetalBuffer,
        z_buf: &mut SharedMetalBuffer,
        exec: Executor<'_>,
    ) -> Result<bool, SolveError> {
        exec.check_cancelled()?;

        let Some(gpu) = &mut self.gpu else {
            return Ok(false);
        };

        match gpu.apply_buffers_fallible_coarse(r_buf, z_buf, |level, rhs, x| {
            exec.check_cancelled()?;
            self.cpu_amg
                .solve_from_level(level, rhs, x, (exec, &mut self.cpu_scratch))?;
            exec.check_cancelled()?;
            Ok(())
        }) {
            Ok(Ok(())) => {
                self.gpu_vcycles_executed += 1;
                Ok(true)
            }
            Ok(Err(SolveError::Cancelled)) => Err(SolveError::Cancelled),
            Ok(Err(_)) | Err(_) => Ok(false),
        }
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

struct MetalDeviceSpdCache {
    ctx: &'static MetalContext,
    kernels: &'static crate::device_algebra::MetalVectorKernels,
    space: crate::device_algebra::MetalDsVectorSpace,
    op: crate::device_algebra::MetalDsCsrMatrix,
    inv_sqrt_ds: SharedMetalBuffer,
    inv_sqrt_max: f64,
    r_f32: std::cell::RefCell<SharedMetalBuffer>,
    z_f32: std::cell::RefCell<SharedMetalBuffer>,
    rhs_dev: crate::device_algebra::MetalDsDeviceVec,
    x_dev: crate::device_algebra::MetalDsDeviceVec,
    cg_ws: gemmstone_krylov::DeviceCgWorkspace<f64, crate::device_algebra::MetalDsVectorSpace>,
}

struct MetalAmgState<'a, I: SparseIndex> {
    mat: CompressedView<'a, f64, I>,
    single_triangle: bool,
    inv_sqrt: Vec<f64>,
    amg: MetalAmgPreconditioner,
    workspace: MixedPcgWorkspace,
    options: SpdSolverOptions,
    device_cache: Option<MetalDeviceSpdCache>,
}

struct MetalDsAmgBorrowPrecond<'a> {
    ctx: &'static MetalContext,
    kernels: &'static crate::device_algebra::MetalVectorKernels,
    dim: usize,
    inv_sqrt_ds: &'a SharedMetalBuffer,
    inv_sqrt_max: f64,
    r_f32: &'a std::cell::RefCell<SharedMetalBuffer>,
    z_f32: &'a std::cell::RefCell<SharedMetalBuffer>,
    amg: std::cell::RefCell<&'a mut MetalAmgPreconditioner>,
    exec: Executor<'a>,
}

impl gemmstone_core::DevicePreconditioner<f64, crate::device_algebra::MetalDsVectorSpace>
    for MetalDsAmgBorrowPrecond<'_>
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_device(
        &self,
        space: &crate::device_algebra::MetalDsVectorSpace,
        r: &crate::device_algebra::MetalDsDeviceVec,
        z: &mut crate::device_algebra::MetalDsDeviceVec,
        scratch: &mut crate::device_algebra::MetalDsVectorScratch,
    ) -> Result<(), SolveError> {
        let mut amg = self
            .amg
            .try_borrow_mut()
            .map_err(|_| SolveError::UnsupportedOperation)?;
        let mut r_f32 = self
            .r_f32
            .try_borrow_mut()
            .map_err(|_| SolveError::UnsupportedOperation)?;
        let mut z_f32 = self
            .z_f32
            .try_borrow_mut()
            .map_err(|_| SolveError::UnsupportedOperation)?;

        crate::device_algebra::apply_ds_amg_buffers(
            self.ctx,
            self.kernels,
            space,
            &mut amg,
            self.inv_sqrt_ds,
            self.inv_sqrt_max,
            &mut r_f32,
            &mut z_f32,
            r,
            z,
            scratch,
            self.exec,
        )
    }
}

/// Execution and CPU↔GPU overlap telemetry returned by [`MetalSpdSolver::solve_batch_pipelined`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalSpdBatchReport {
    /// Concrete SPD method executed across the batch.
    pub method: SpdMethod,
    /// Number of right-hand sides solved.
    pub nrhs: usize,
    /// Number of right-hand sides that converged to the configured tolerance.
    pub converged_rhs: usize,
    /// Total Flexible PCG / solver iterations summed across all right-hand sides.
    pub total_iterations: usize,
    /// Maximum iterations performed by any single right-hand side.
    pub max_iterations: usize,
    /// Maximum final relative residual across all right-hand sides.
    pub max_relative_residual: f64,
    /// Total asynchronous [`cauldrun_metal::MetalFlight`] submissions issued (`0` on CPU fallback).
    pub gpu_flights_submitted: usize,
    /// Number of GPU AMG V-cycle flights overlapped with CPU coarse solves or `FP64` Flexible PCG
    /// SpMV / dot-product / vector updates on the companion right-hand side.
    pub overlapped_flights: usize,
    /// `true` when Metal GPU async AMG flights executed; `false` on CPU fallback.
    pub used_gpu: bool,
}

fn detect_single_triangle<I: SparseIndex>(mat: CompressedView<'_, f64, I>) -> bool {
    let n = mat.nrows();
    let mut has_lower = false;
    let mut has_upper = false;

    match mat.major() {
        Major::Row => {
            for r in 0..n {
                let (cols, _) = mat.lane(r);
                for &c_i in cols {
                    let c = c_i.to_usize();
                    if r > c {
                        has_lower = true;
                    } else if r < c {
                        has_upper = true;
                    }
                    if has_lower && has_upper {
                        return false;
                    }
                }
            }
        }
        Major::Col => {
            for c in 0..n {
                let (rows, _) = mat.lane(c);
                for &r_i in rows {
                    let r = r_i.to_usize();
                    if r > c {
                        has_lower = true;
                    } else if r < c {
                        has_upper = true;
                    }
                    if has_lower && has_upper {
                        return false;
                    }
                }
            }
        }
    }

    has_lower ^ has_upper
}

fn spmv_spd_f64<I: SparseIndex>(
    mat: CompressedView<'_, f64, I>,
    single_triangle: bool,
    x: &[f64],
    y: &mut [f64],
) {
    let n = mat.nrows();
    if !single_triangle {
        match mat.major() {
            Major::Row => {
                for (r, y_r) in y.iter_mut().enumerate().take(n) {
                    let (cols, vals) = mat.lane(r);
                    let mut acc = 0.0_f64;
                    for (&c_i, &v) in cols.iter().zip(vals) {
                        acc = v.mul_add(x[c_i.to_usize()], acc);
                    }
                    *y_r = acc;
                }
            }
            Major::Col => {
                y.fill(0.0);
                for (c, &xc) in x.iter().enumerate().take(n) {
                    let (rows, vals) = mat.lane(c);
                    for (&r_i, &v) in rows.iter().zip(vals) {
                        let r = r_i.to_usize();
                        y[r] = v.mul_add(xc, y[r]);
                    }
                }
            }
        }
        return;
    }

    y.fill(0.0);
    match mat.major() {
        Major::Row => {
            for r in 0..n {
                let xr = x[r];
                let (cols, vals) = mat.lane(r);
                let mut acc = 0.0_f64;
                for (&c_i, &v) in cols.iter().zip(vals) {
                    let c = c_i.to_usize();
                    acc = v.mul_add(x[c], acc);
                    if c != r {
                        y[c] = v.mul_add(xr, y[c]);
                    }
                }
                y[r] += acc;
            }
        }
        Major::Col => {
            for c in 0..n {
                let xc = x[c];
                let (rows, vals) = mat.lane(c);
                let mut acc = 0.0_f64;
                for (&r_i, &v) in rows.iter().zip(vals) {
                    let r = r_i.to_usize();
                    acc = v.mul_add(x[r], acc);
                    if r != c {
                        y[r] = v.mul_add(xc, y[r]);
                    }
                }
                y[c] += acc;
            }
        }
    }
}

fn vec_norm_f64(v: &[f64], use_linf: bool) -> f64 {
    if use_linf {
        v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
    } else {
        let mut scale = 0.0_f64;
        let mut sumsq = 1.0_f64;
        for &x in v {
            let ax = x.abs();
            if ax == 0.0 {
                continue;
            }
            if !ax.is_finite() {
                return f64::INFINITY;
            }
            if ax > scale {
                let ratio = scale / ax;
                sumsq = 1.0 + sumsq * ratio * ratio;
                scale = ax;
            } else {
                let ratio = ax / scale;
                sumsq += ratio * ratio;
            }
        }
        scale * sumsq.sqrt()
    }
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = x.mul_add(y, acc);
    }
    acc
}

fn pack_equilibrated_rhs_into_slot(
    slot: &mut MetalAmgSlot,
    r: &[f64],
    inv_sqrt: &[f64],
) -> Option<f64> {
    let mut s_max = 0.0_f64;
    for (&ri, &si) in r.iter().zip(inv_sqrt.iter()) {
        let a = (ri * si).abs();
        if !a.is_finite() {
            return None;
        }
        if a > s_max {
            s_max = a;
        }
    }

    if s_max == 0.0 {
        return Some(0.0);
    }

    let inv_s_max = 1.0 / s_max;
    let dst = slot.rhs_mut_slice();
    for ((d, &ri), &si) in dst.iter_mut().zip(r.iter()).zip(inv_sqrt.iter()) {
        let scaled = ((ri * si) * inv_s_max) as f32;
        if !scaled.is_finite() {
            return None;
        }
        *d = scaled;
    }

    Some(s_max)
}

struct PcgBatchWork {
    r_all: Vec<f64>,
    p_all: Vec<f64>,
    ap_all: Vec<f64>,
    z_work: Vec<f64>,
    ax_work: Vec<f64>,
    b_norms: Vec<f64>,
    tols: Vec<f64>,
    p_ap: Vec<f64>,
    has_prev: Vec<bool>,
    converged: Vec<bool>,
    stopped: Vec<bool>,
    iters: Vec<usize>,
    final_rel_res: Vec<f64>,
}

impl PcgBatchWork {
    #[allow(clippy::too_many_arguments)]
    fn finish_step<I: SparseIndex>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
        single_triangle: bool,
        inv_sqrt: &[f64],
        rhs_batch: &[f64],
        x_batch: &mut [f64],
        use_linf: bool,
        exec: Executor<'_>,
        k: usize,
        slot: &MetalAmgSlot,
        s_max: f64,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = mat.nrows();

        let b_k = &rhs_batch[k * n..(k + 1) * n];
        let x_k = &mut x_batch[k * n..(k + 1) * n];
        let r_k = &mut self.r_all[k * n..(k + 1) * n];
        let p_k = &mut self.p_all[k * n..(k + 1) * n];
        let ap_k = &mut self.ap_all[k * n..(k + 1) * n];

        if s_max == 0.0 {
            self.converged[k] = true;
            self.final_rel_res[k] = 0.0;
            return Ok(());
        }

        let z32 = slot.x_slice();
        for i in 0..n {
            let zi = f64::from(z32[i]) * s_max * inv_sqrt[i];
            if !zi.is_finite() {
                self.stopped[k] = true;
                return Ok(());
            }
            self.z_work[i] = zi;
        }

        if self.has_prev[k] {
            let ap_z = dot_f64(ap_k, &self.z_work);
            let beta = -ap_z / self.p_ap[k];
            if beta.is_finite() {
                for i in 0..n {
                    p_k[i] = beta.mul_add(p_k[i], self.z_work[i]);
                }
            } else {
                p_k.copy_from_slice(&self.z_work);
            }
        } else {
            p_k.copy_from_slice(&self.z_work);
        }

        spmv_spd_f64(mat, single_triangle, p_k, ap_k);
        let mut pr = dot_f64(p_k, r_k);
        let mut pap = dot_f64(p_k, ap_k);

        if (!pap.is_finite() || pap <= 0.0 || !pr.is_finite()) && self.has_prev[k] {
            p_k.copy_from_slice(&self.z_work);
            spmv_spd_f64(mat, single_triangle, p_k, ap_k);
            pr = dot_f64(p_k, r_k);
            pap = dot_f64(p_k, ap_k);
        }

        if !pap.is_finite() || pap <= 0.0 || !pr.is_finite() {
            self.stopped[k] = true;
            return Ok(());
        }

        let alpha = pr / pap;
        if !alpha.is_finite() {
            self.stopped[k] = true;
            return Ok(());
        }

        for i in 0..n {
            x_k[i] = alpha.mul_add(p_k[i], x_k[i]);
        }

        self.iters[k] += 1;
        self.p_ap[k] = pap;
        self.has_prev[k] = true;

        let refreshed = self.iters[k].is_multiple_of(16);
        if refreshed {
            spmv_spd_f64(mat, single_triangle, x_k, &mut self.ax_work);
            for i in 0..n {
                r_k[i] = b_k[i] - self.ax_work[i];
            }
        } else {
            for i in 0..n {
                r_k[i] = (-alpha).mul_add(ap_k[i], r_k[i]);
            }
        }

        let mut r_norm = vec_norm_f64(r_k, use_linf);
        if !r_norm.is_finite() {
            self.stopped[k] = true;
            return Ok(());
        }

        if r_norm <= self.tols[k] && !refreshed {
            spmv_spd_f64(mat, single_triangle, x_k, &mut self.ax_work);
            for i in 0..n {
                r_k[i] = b_k[i] - self.ax_work[i];
            }
            r_norm = vec_norm_f64(r_k, use_linf);
        }

        self.final_rel_res[k] = if self.b_norms[k] > 0.0 {
            r_norm / self.b_norms[k]
        } else {
            r_norm
        };

        if r_norm <= self.tols[k] {
            self.converged[k] = true;
        }

        Ok(())
    }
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
            let single_triangle = detect_single_triangle(mat);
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
                    single_triangle,
                    inv_sqrt,
                    amg,
                    workspace: MixedPcgWorkspace::default(),
                    options,
                    device_cache: None,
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
                    single_triangle: _,
                    inv_sqrt,
                    amg,
                    workspace,
                    options,
                    device_cache: _,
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

    /// Solve `A x = rhs` fully GPU-resident on Metal (`MetalDsVectorSpace` + `MetalDsCsrMatrix` +
    /// GPU-resident `MetalAmgPreconditioner` via [`gemmstone_krylov::DeviceCg`]) with **zero
    /// per-iteration host↔GPU fine-vector copies**.
    ///
    /// Only uploads `rhs`/`x` once before the loop and downloads `x` once at convergence. Falls
    /// back seamlessly to [`Self::solve_slices`] when Metal is disabled
    /// (`CAULDRUN_DISABLE_METAL=1`), unavailable, or below the GPU cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()` or
    /// `x.len() != self.dim()`, or propagates [`SolveError`] from the active backend.
    pub fn solve_device_resident(
        &mut self,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<SpdSolveReport, SolveError> {
        self.solve_device_resident_with_executor(rhs, x, Executor::Seq)
    }

    /// Executor-aware counterpart of [`Self::solve_device_resident`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()` or `x.len() != self.dim()`,
    /// or propagates [`SolveError`] from the active backend.
    pub fn solve_device_resident_with_executor(
        &mut self,
        rhs: &[f64],
        x: &mut [f64],
        exec: Executor<'_>,
    ) -> Result<SpdSolveReport, SolveError> {
        use gemmstone_core::DeviceVectorSpace;

        exec.check_cancelled()?;

        if rhs.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (rhs.len(), 1),
            });
        }

        if x.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (x.len(), 1),
            });
        }

        let MetalSpdBackend::MetalAmg(state) = &mut self.backend else {
            return self.solve_with_executor(
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(x),
                exec,
            );
        };

        if !state.amg.is_using_metal() || self.dim == 0 {
            return self.solve_with_executor(
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(x),
                exec,
            );
        }

        if state.device_cache.is_none() {
            let built = (|| -> Result<MetalDeviceSpdCache, SolveError> {
                let space = crate::device_algebra::MetalDsVectorSpace::new(self.dim)
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                let ctx = space.context();
                let kernels = crate::device_algebra::MetalVectorKernels::global()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                let op = crate::device_algebra::MetalDsCsrMatrix::from_symmetric_csr(
                    state.mat,
                    state.single_triangle,
                )
                .map_err(|e| SolveError::operator(e.to_string()))?;
                let (inv_sqrt_ds, inv_sqrt_max, r_f32, z_f32) =
                    crate::device_algebra::upload_equil_buffers(ctx, &state.inv_sqrt)
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                let rhs_dev = space.alloc_zero()?;
                let x_dev = space.alloc_zero()?;
                let cg_ws = gemmstone_krylov::DeviceCgWorkspace::new(&space)?;

                Ok(MetalDeviceSpdCache {
                    ctx,
                    kernels,
                    space,
                    op,
                    inv_sqrt_ds,
                    inv_sqrt_max,
                    r_f32: std::cell::RefCell::new(r_f32),
                    z_f32: std::cell::RefCell::new(z_f32),
                    rhs_dev,
                    x_dev,
                    cg_ws,
                })
            })();

            match built {
                Ok(cache) => state.device_cache = Some(cache),
                Err(_) => {
                    return self.solve_with_executor(
                        VectorView::from_slice(rhs),
                        VectorViewMut::from_slice(x),
                        exec,
                    );
                }
            }
        }

        let Some(cache) = state.device_cache.as_mut() else {
            return self.solve_with_executor(
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(x),
                exec,
            );
        };

        cache.space.upload(rhs, &mut cache.rhs_dev)?;
        cache.space.upload(x, &mut cache.x_dev)?;

        let precond = MetalDsAmgBorrowPrecond {
            ctx: cache.ctx,
            kernels: cache.kernels,
            dim: self.dim,
            inv_sqrt_ds: &cache.inv_sqrt_ds,
            inv_sqrt_max: cache.inv_sqrt_max,
            r_f32: &cache.r_f32,
            z_f32: &cache.z_f32,
            amg: std::cell::RefCell::new(&mut state.amg),
            exec,
        };

        let outcome = gemmstone_krylov::DeviceCg::solve_with_workspace(
            &cache.space,
            &cache.op,
            &precond,
            &cache.rhs_dev,
            &mut cache.x_dev,
            state.options.iterative,
            &mut cache.cg_ws,
        )?;

        cache.space.download(&cache.x_dev, x)?;

        Ok(SpdSolveReport {
            method: SpdMethod::MixedPcgAmg,
            outcome: Some(outcome),
        })
    }

    /// Solve a batch of `nrhs` right-hand sides `A X = B` in place using double-buffered
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU pipelining when Metal AMG is active.
    ///
    /// `rhs_batch` and `x_batch` are laid out contiguously as `nrhs` vectors of length
    /// `self.dim()` (`rhs_batch[k * n..(k + 1) * n]`, `x_batch[k * n..(k + 1) * n]`). Each
    /// Flexible PCG sweep pairs active right-hand sides across two disjoint [`MetalAmgSlot`]
    /// buffers so asynchronous GPU downward/upward AMG V-cycles on RHS `k + 1` overlap directly
    /// with CPU coarse-grid Cholesky solves and CPU `FP64` SpMV / dot-product / vector updates on
    /// RHS `k`. Falls back seamlessly to CPU solves when Metal is disabled
    /// (`CAULDRUN_DISABLE_METAL=1`) or below the GPU cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] on dimension overflow,
    /// [`SolveError::DimensionMismatch`] if `rhs_batch.len()` or `x_batch.len()` does not equal
    /// `nrhs * self.dim()`, or propagates [`SolveError`] from the active backend.
    pub fn solve_batch_pipelined(
        &mut self,
        rhs_batch: &[f64],
        x_batch: &mut [f64],
        nrhs: usize,
    ) -> Result<MetalSpdBatchReport, SolveError> {
        self.solve_batch_pipelined_with_executor(rhs_batch, x_batch, nrhs, Executor::Seq)
    }

    /// Executor-aware counterpart of [`Self::solve_batch_pipelined`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::OutOfRange`] on
    /// dimension overflow, [`SolveError::DimensionMismatch`] if slice lengths do not match
    /// `nrhs * self.dim()`, or propagates [`SolveError`] from the active backend.
    pub fn solve_batch_pipelined_with_executor(
        &mut self,
        rhs_batch: &[f64],
        x_batch: &mut [f64],
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<MetalSpdBatchReport, SolveError> {
        exec.check_cancelled()?;
        let n = self.dim;
        let expected = nrhs.checked_mul(n).ok_or(SolveError::OutOfRange)?;
        if rhs_batch.len() != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, 1),
                actual: (rhs_batch.len(), 1),
            });
        }
        if x_batch.len() != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, 1),
                actual: (x_batch.len(), 1),
            });
        }

        if nrhs == 0 || n == 0 {
            return Ok(MetalSpdBatchReport {
                method: self.method(),
                nrhs,
                converged_rhs: nrhs,
                total_iterations: 0,
                max_iterations: 0,
                max_relative_residual: 0.0,
                gpu_flights_submitted: 0,
                overlapped_flights: 0,
                used_gpu: false,
            });
        }

        if let MetalSpdBackend::MetalAmg(state) = &mut self.backend
            && state.amg.gpu.is_some()
        {
            return Self::solve_batch_pipelined_metal(state, rhs_batch, x_batch, nrhs, exec);
        }

        // Seamless CPU fallback (CAULDRUN_DISABLE_METAL=1, below GPU cutoff, or direct Cholesky).
        let method = self.method();
        let mut converged_rhs = 0usize;
        let mut total_iterations = 0usize;
        let mut max_iterations = 0usize;
        let mut max_relative_residual = 0.0_f64;

        for k in 0..nrhs {
            exec.check_cancelled()?;
            let b_k = &rhs_batch[k * n..(k + 1) * n];
            let x_k = &mut x_batch[k * n..(k + 1) * n];
            let rep = self.solve_with_executor(
                VectorView::from_slice(b_k),
                VectorViewMut::from_slice(x_k),
                exec,
            )?;

            if rep.is_converged() {
                converged_rhs += 1;
            }
            let iters = rep.iterations();
            total_iterations += iters;
            if iters > max_iterations {
                max_iterations = iters;
            }
            if let Some(res) = rep.residual() {
                let b_norm = vec_norm_f64(b_k, false);
                let rel = if b_norm > 0.0 { res / b_norm } else { res };
                if rel > max_relative_residual {
                    max_relative_residual = rel;
                }
            }
        }

        Ok(MetalSpdBatchReport {
            method,
            nrhs,
            converged_rhs,
            total_iterations,
            max_iterations,
            max_relative_residual,
            gpu_flights_submitted: 0,
            overlapped_flights: 0,
            used_gpu: false,
        })
    }

    fn solve_batch_pipelined_metal(
        state: &mut MetalAmgState<'_, I>,
        rhs_batch: &[f64],
        x_batch: &mut [f64],
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<MetalSpdBatchReport, SolveError> {
        let n = state.mat.nrows();
        let mat = state.mat;
        let single_triangle = state.single_triangle;
        let inv_sqrt = &state.inv_sqrt;
        let max_iters = state.options.iterative.max_iterations;
        let rtol = state.options.iterative.rtol;
        let atol = state.options.iterative.atol;
        let use_linf = format!("{:?}", state.options.iterative.norm) == "LInf";

        let Some(hier) = state.amg.gpu.as_ref() else {
            return Err(SolveError::UnsupportedOperation);
        };
        let num_g = hier.num_levels();

        let (mut slot0, mut slot1) = match (hier.alloc_slot(), hier.alloc_slot()) {
            (Ok(s0), Ok(s1)) => (s0, s1),
            _ => {
                // Fall back to sequential GPU/CPU solve if slot allocation fails.
                let mut converged_rhs = 0usize;
                let mut total_iterations = 0usize;
                let mut max_iterations_seen = 0usize;
                let mut max_relative_residual = 0.0_f64;

                for k in 0..nrhs {
                    exec.check_cancelled()?;
                    let b_k = &rhs_batch[k * n..(k + 1) * n];
                    let x_k = &mut x_batch[k * n..(k + 1) * n];
                    let mut precond_err: Option<SolveError> = None;
                    let outcome = state.workspace.solve_with_fp32_precond_and_executor(
                        mat,
                        inv_sqrt,
                        VectorView::from_slice(b_k),
                        VectorViewMut::from_slice(x_k),
                        state.options.iterative,
                        exec,
                        |r32, z32| {
                            if precond_err.is_some() {
                                z32.fill(f32::NAN);
                                return;
                            }
                            if let Err(err) = state.amg.try_apply_with_executor(r32, z32, exec) {
                                precond_err = Some(err);
                                z32.fill(f32::NAN);
                            }
                        },
                    )?;
                    if let Some(err) = precond_err {
                        return Err(err);
                    }
                    if outcome.is_converged() {
                        converged_rhs += 1;
                    }
                    let iters = outcome.iterations();
                    total_iterations += iters;
                    max_iterations_seen = max_iterations_seen.max(iters);
                    let b_norm = vec_norm_f64(b_k, use_linf);
                    let rel = if b_norm > 0.0 {
                        outcome.residual() / b_norm
                    } else {
                        outcome.residual()
                    };
                    max_relative_residual = max_relative_residual.max(rel);
                }

                return Ok(MetalSpdBatchReport {
                    method: SpdMethod::MixedPcgAmg,
                    nrhs,
                    converged_rhs,
                    total_iterations,
                    max_iterations: max_iterations_seen,
                    max_relative_residual,
                    gpu_flights_submitted: 0,
                    overlapped_flights: 0,
                    used_gpu: state.amg.is_using_metal(),
                });
            }
        };

        // Per-RHS Flexible PCG (`FCG(1)`) state vectors.
        let mut work = PcgBatchWork {
            r_all: vec![0.0_f64; nrhs * n],
            p_all: vec![0.0_f64; nrhs * n],
            ap_all: vec![0.0_f64; nrhs * n],
            z_work: vec![0.0_f64; n],
            ax_work: vec![0.0_f64; n],
            b_norms: vec![0.0_f64; nrhs],
            tols: vec![0.0_f64; nrhs],
            p_ap: vec![0.0_f64; nrhs],
            has_prev: vec![false; nrhs],
            converged: vec![false; nrhs],
            stopped: vec![false; nrhs],
            iters: vec![0usize; nrhs],
            final_rel_res: vec![0.0_f64; nrhs],
        };

        for k in 0..nrhs {
            exec.check_cancelled()?;
            let b_k = &rhs_batch[k * n..(k + 1) * n];
            let x_k = &x_batch[k * n..(k + 1) * n];
            let r_k = &mut work.r_all[k * n..(k + 1) * n];

            let b_norm = vec_norm_f64(b_k, use_linf);
            work.b_norms[k] = b_norm;
            work.tols[k] = atol.max(rtol * b_norm);

            spmv_spd_f64(mat, single_triangle, x_k, &mut work.ax_work);
            for i in 0..n {
                r_k[i] = b_k[i] - work.ax_work[i];
            }

            let r_norm = vec_norm_f64(r_k, use_linf);
            work.final_rel_res[k] = if b_norm > 0.0 {
                r_norm / b_norm
            } else {
                r_norm
            };
            if !r_norm.is_finite() {
                work.stopped[k] = true;
            } else if r_norm <= work.tols[k] {
                work.converged[k] = true;
            }
        }

        let mut gpu_flights_submitted = 0usize;
        let mut overlapped_flights = 0usize;
        let mut vcycles_executed = 0usize;
        let mut active = Vec::with_capacity(nrhs);

        let cpu_amg = &state.amg.cpu_amg;
        let cpu_scratch = &mut state.amg.cpu_scratch;

        for _sweep in 0..max_iters {
            exec.check_cancelled()?;
            active.clear();
            for k in 0..nrhs {
                if !work.converged[k] && !work.stopped[k] {
                    active.push(k);
                }
            }

            if active.is_empty() {
                break;
            }

            let mut pos = 0usize;
            while pos + 1 < active.len() {
                let k0 = active[pos];
                let k1 = active[pos + 1];

                let Some(s0) = pack_equilibrated_rhs_into_slot(
                    &mut slot0,
                    &work.r_all[k0 * n..(k0 + 1) * n],
                    inv_sqrt,
                ) else {
                    work.stopped[k0] = true;
                    pos += 1;
                    continue;
                };

                let Some(s1) = pack_equilibrated_rhs_into_slot(
                    &mut slot1,
                    &work.r_all[k1 * n..(k1 + 1) * n],
                    inv_sqrt,
                ) else {
                    work.stopped[k1] = true;
                    // Run k0 alone on this slot.
                    let mut down0_batch = hier
                        .prepare_downward_async(&mut slot0)
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    let down0 = down0_batch
                        .dispatch_async()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    gpu_flights_submitted += 1;
                    down0
                        .wait()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    drop(down0_batch);

                    {
                        let (c_rhs, c_x) = slot0.coarse_slices_mut();
                        cpu_amg.solve_from_level(num_g, c_rhs, c_x, (exec, &mut *cpu_scratch))?;
                    }

                    let mut up0_batch = hier
                        .prepare_upward_async(&mut slot0)
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    let up0 = up0_batch
                        .dispatch_async()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    gpu_flights_submitted += 1;
                    up0.wait()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    drop(up0_batch);

                    vcycles_executed += 1;
                    work.finish_step(
                        mat,
                        single_triangle,
                        inv_sqrt,
                        rhs_batch,
                        x_batch,
                        use_linf,
                        exec,
                        k0,
                        &slot0,
                        s0,
                    )?;
                    pos += 2;
                    continue;
                };

                // 1. Submit downward V-cycle flights for both RHS `k0` (`slot0`) and `k1` (`slot1`).
                let mut down0_batch = hier
                    .prepare_downward_async(&mut slot0)
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                let down0 = down0_batch
                    .dispatch_async()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                gpu_flights_submitted += 1;

                let mut down1_batch = hier
                    .prepare_downward_async(&mut slot1)
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                let down1 = down1_batch
                    .dispatch_async()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                gpu_flights_submitted += 1;

                // 2. Wait for `down0` and run CPU coarse Cholesky on `slot0` WHILE `down1` runs on GPU.
                down0
                    .wait()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                drop(down0_batch);

                {
                    let (c_rhs, c_x) = slot0.coarse_slices_mut();
                    cpu_amg.solve_from_level(num_g, c_rhs, c_x, (exec, &mut *cpu_scratch))?;
                }
                overlapped_flights += 1;

                // 3. Launch `up0` (`slot0`) on GPU before waiting for `down1`.
                let mut up0_batch = hier
                    .prepare_upward_async(&mut slot0)
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                let up0 = up0_batch
                    .dispatch_async()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                gpu_flights_submitted += 1;

                // 4. Wait for `down1` and run CPU coarse Cholesky on `slot1` WHILE `up0` runs on GPU.
                down1
                    .wait()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                drop(down1_batch);

                {
                    let (c_rhs, c_x) = slot1.coarse_slices_mut();
                    cpu_amg.solve_from_level(num_g, c_rhs, c_x, (exec, &mut *cpu_scratch))?;
                }
                overlapped_flights += 1;

                // 5. Launch `up1` (`slot1`) on GPU before waiting for `up0`.
                let mut up1_batch = hier
                    .prepare_upward_async(&mut slot1)
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                let up1 = up1_batch
                    .dispatch_async()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                gpu_flights_submitted += 1;

                // 6. Wait for `up0` and run CPU FP64 Flexible PCG SpMV + dots + axpy on `k0`
                //    CONCURRENTLY WHILE `up1` executes on GPU.
                up0.wait()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                drop(up0_batch);
                work.finish_step(
                    mat,
                    single_triangle,
                    inv_sqrt,
                    rhs_batch,
                    x_batch,
                    use_linf,
                    exec,
                    k0,
                    &slot0,
                    s0,
                )?;
                overlapped_flights += 1;

                // 7. Wait for `up1` and run CPU FP64 Flexible PCG update on `k1`.
                up1.wait()
                    .map_err(|e| SolveError::operator(e.to_string()))?;
                drop(up1_batch);
                work.finish_step(
                    mat,
                    single_triangle,
                    inv_sqrt,
                    rhs_batch,
                    x_batch,
                    use_linf,
                    exec,
                    k1,
                    &slot1,
                    s1,
                )?;

                vcycles_executed += 2;
                pos += 2;
            }

            if pos < active.len() {
                let k = active[pos];
                if let Some(s0) = pack_equilibrated_rhs_into_slot(
                    &mut slot0,
                    &work.r_all[k * n..(k + 1) * n],
                    inv_sqrt,
                ) {
                    let mut down0_batch = hier
                        .prepare_downward_async(&mut slot0)
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    let down0 = down0_batch
                        .dispatch_async()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    gpu_flights_submitted += 1;
                    down0
                        .wait()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    drop(down0_batch);

                    {
                        let (c_rhs, c_x) = slot0.coarse_slices_mut();
                        cpu_amg.solve_from_level(num_g, c_rhs, c_x, (exec, &mut *cpu_scratch))?;
                    }

                    let mut up0_batch = hier
                        .prepare_upward_async(&mut slot0)
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    let up0 = up0_batch
                        .dispatch_async()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    gpu_flights_submitted += 1;
                    up0.wait()
                        .map_err(|e| SolveError::operator(e.to_string()))?;
                    drop(up0_batch);

                    vcycles_executed += 1;
                    work.finish_step(
                        mat,
                        single_triangle,
                        inv_sqrt,
                        rhs_batch,
                        x_batch,
                        use_linf,
                        exec,
                        k,
                        &slot0,
                        s0,
                    )?;
                } else {
                    work.stopped[k] = true;
                }
            }
        }

        state.amg.gpu_vcycles_executed += vcycles_executed;

        let converged_rhs = work.converged.iter().filter(|&&c| c).count();
        let total_iterations: usize = work.iters.iter().sum();
        let max_iterations_seen = work.iters.iter().copied().max().unwrap_or(0);
        let max_relative_residual = work
            .final_rel_res
            .iter()
            .copied()
            .fold(0.0_f64, |acc, v| if v.is_nan() { v } else { acc.max(v) });

        Ok(MetalSpdBatchReport {
            method: SpdMethod::MixedPcgAmg,
            nrhs,
            converged_rhs,
            total_iterations,
            max_iterations: max_iterations_seen,
            max_relative_residual,
            gpu_flights_submitted,
            overlapped_flights,
            used_gpu: gpu_flights_submitted > 0,
        })
    }
}
