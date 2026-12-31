//! Metal GPU-resident vector-space, operator, and preconditioner algebra implementing
//! [`DeviceVectorSpace`], [`DeviceLinOp`], and [`DevicePreconditioner`] with zero per-iteration
//! host↔GPU vector copies and zero warm-loop Rust heap allocations.
//!
//! Provides two precisions over Apple Silicon Unified Memory:
//! - [`MetalVectorSpace`] (`DeviceVectorSpace<f32>`): native `FP32` GPU vectors and operators
//!   (`MetalCsrMatrix`, [`MetalJacobiPreconditioner`], `MetalDeviceAmgPreconditioner`).
//! - [`MetalDsVectorSpace`] (`DeviceVectorSpace<f64>`): ~48-bit double-single (`float2(hi, lo)`)
//!   GPU vectors and operators ([`MetalDsCsrMatrix`], [`MetalDsJacobiPreconditioner`],
//!   `MetalDsAmgPreconditioner`) delivering `<= 1e-12` relative residual parity with CPU `f64`
//!   solvers directly on Metal GPUs without native `f64` hardware.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod shaders;

#[cfg(feature = "sparse")]
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MtlSize, SharedMetalBuffer, ds_to_f64, f64_to_ds,
};
use gemmstone_core::{
    Accum, ConjTrans, DeviceLinOp, DevicePreconditioner, DeviceVectorSpace, SolveError,
};

#[cfg(feature = "sparse")]
use gemmstone_core::{Executor, Major};
#[cfg(feature = "sparse")]
use gemmstone_sparse::{CompressedView, SparseIndex};

use shaders::{
    CsrSpmvDsParams, DEVICE_ALGEBRA_MSL_BODY, DotManyParams, GemvBasis4DsParams,
    GemvBasis4F32Params, VecAxpbyDsParams, VecAxpbyF32Params, VecAxpbypczDsParams,
    VecAxpbypczF32Params, VecScaleDsParams, VecScaleF32Params,
};

#[cfg(feature = "sparse")]
use crate::amg::{MetalAmgPreconditioner, MetalCsrMatrix};
#[cfg(feature = "sparse")]
use crate::kernels::CsrSpmvParams;
use crate::telemetry::{
    JobPriority, MetalQueueKind, RooflineRecorder, execute_specs_with_priority, record_gpu_receipt,
    resolve_queue_kind,
};

/// Maximum number of 4-vector passes batched into a single Metal command buffer (`16 * 4 = 64`).
const MAX_BATCH_PASSES: usize = 16;

/// Map a [`MetalError`] into a [`SolveError`].
#[inline]
fn map_metal_err(err: MetalError) -> SolveError {
    match err {
        MetalError::Unavailable => SolveError::UnsupportedOperation,
        other => SolveError::operator(other.to_string()),
    }
}

/// Round `max_threads.min(cap)` down to the largest power of two.
#[inline]
fn reduce_threadgroup_size(max_threads: usize, cap: usize) -> usize {
    let capped = max_threads.min(cap);

    if capped == 0 {
        return 0;
    }

    1usize << (usize::BITS - 1 - capped.leading_zeros())
}

/// Pop a compiled pipeline from `pipes` without panicking.
fn pop_pipe(pipes: &mut Vec<Arc<MetalPipeline>>) -> Result<Arc<MetalPipeline>, MetalError> {
    pipes.pop().ok_or_else(|| MetalError::CompileFailed {
        kernel: "gemmstone_device_algebra_msl".into(),
        message: "compiled Metal device-algebra library returned fewer pipelines than expected"
            .into(),
    })
}

/// Validate a general rectangular `nrows x ncols` `u32` CSR matrix pattern.
fn validate_rect_csr_u32(
    nrows: usize,
    ncols: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    values_len: usize,
) -> Result<(), MetalError> {
    if nrows >= u32::MAX as usize
        || ncols >= u32::MAX as usize
        || row_ptr.len() != nrows + 1
        || row_ptr[0] != 0
        || row_ptr[nrows] as usize != col_idx.len()
        || col_idx.len() != values_len
        || !row_ptr.is_sorted()
        || col_idx.iter().any(|&c| c as usize >= ncols)
    {
        return Err(MetalError::InvalidArgument {
            message: "invalid rectangular u32 CSR pattern for Metal device algebra".into(),
        });
    }

    Ok(())
}

/// Compute an exact power-of-two scale `2^e` close to `magnitude` so scaling/unscaling by
/// `2^{-e}` and `2^e` incurs zero IEEE-754 mantissa rounding when bridging `ds` and `f32`.
#[cfg(feature = "sparse")]
#[inline]
pub(crate) fn exact_pow2_scale(magnitude: f64) -> f64 {
    if !magnitude.is_finite() || magnitude <= 0.0 {
        return 1.0;
    }

    let bits = magnitude.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let exp = (biased_exp - 1023).clamp(-100, 100);
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// `OnceLock`-cached compiled MSL compute pipelines for [`MetalVectorSpace`] and
/// [`MetalDsVectorSpace`].
pub struct MetalVectorKernels {
    vec_zero_f32: Arc<MetalPipeline>,
    vec_copy_f32: Arc<MetalPipeline>,
    vec_scale_f32: Arc<MetalPipeline>,
    vec_axpby_dev_f32: Arc<MetalPipeline>,
    vec_axpbypcz_f32: Arc<MetalPipeline>,
    vec_dot_reduce_f32: Arc<MetalPipeline>,
    vec_norm2_reduce_f32: Arc<MetalPipeline>,
    vec_dot_many4_reduce_f32: Arc<MetalPipeline>,
    vec_gemv_basis4_f32: Arc<MetalPipeline>,
    vec_cg_update_norm2_f32: Arc<MetalPipeline>,
    vec_diag_precond_f32: Arc<MetalPipeline>,
    vec_zero_ds: Arc<MetalPipeline>,
    vec_copy_ds: Arc<MetalPipeline>,
    vec_scale_ds: Arc<MetalPipeline>,
    vec_axpby_ds: Arc<MetalPipeline>,
    vec_axpbypcz_ds: Arc<MetalPipeline>,
    vec_dot_reduce_ds: Arc<MetalPipeline>,
    vec_norm2_reduce_ds: Arc<MetalPipeline>,
    vec_dot_many4_reduce_ds: Arc<MetalPipeline>,
    vec_gemv_basis4_ds: Arc<MetalPipeline>,
    vec_cg_update_norm2_ds: Arc<MetalPipeline>,
    csr_spmv_ds: Arc<MetalPipeline>,
    vec_diag_precond_ds: Arc<MetalPipeline>,
    #[allow(dead_code)]
    vec_ds_to_f32: Arc<MetalPipeline>,
    #[allow(dead_code)]
    vec_f32_to_ds: Arc<MetalPipeline>,
    #[cfg_attr(not(feature = "sparse"), allow(dead_code))]
    vec_ds_equil_to_f32: Arc<MetalPipeline>,
    #[cfg_attr(not(feature = "sparse"), allow(dead_code))]
    vec_f32_unequil_to_ds: Arc<MetalPipeline>,
}

impl MetalVectorKernels {
    /// Return the globally compiled `OnceLock`-cached device-algebra Metal kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable or disabled, or [`MetalError`]
    /// if shader compilation fails.
    pub fn global() -> Result<&'static Self, MetalError> {
        static KERNELS: OnceLock<Result<MetalVectorKernels, MetalError>> = OnceLock::new();
        let Some(ctx) = MetalContext::global() else {
            return Err(MetalError::Unavailable);
        };

        let res = KERNELS.get_or_init(|| Self::compile(ctx));
        match res {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }

    fn compile(ctx: &MetalContext) -> Result<Self, MetalError> {
        let mut src =
            String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + DEVICE_ALGEBRA_MSL_BODY.len() + 64);
        src.push_str("#include <metal_stdlib>\n");
        src.push_str(DS_FLOAT2_MSL_HEADER);
        src.push_str(DEVICE_ALGEBRA_MSL_BODY);

        let names: &[&str] = &[
            "vec_zero_f32",
            "vec_copy_f32",
            "vec_scale_f32",
            "vec_axpby_dev_f32",
            "vec_axpbypcz_f32",
            "vec_dot_reduce_f32",
            "vec_norm2_reduce_f32",
            "vec_dot_many4_reduce_f32",
            "vec_gemv_basis4_f32",
            "vec_cg_update_norm2_f32",
            "vec_diag_precond_f32",
            "vec_zero_ds",
            "vec_copy_ds",
            "vec_scale_ds",
            "vec_axpby_ds",
            "vec_axpbypcz_ds",
            "vec_dot_reduce_ds",
            "vec_norm2_reduce_ds",
            "vec_dot_many4_reduce_ds",
            "vec_gemv_basis4_ds",
            "vec_cg_update_norm2_ds",
            "csr_spmv_ds",
            "vec_diag_precond_ds",
            "vec_ds_to_f32",
            "vec_f32_to_ds",
            "vec_ds_equil_to_f32",
            "vec_f32_unequil_to_ds",
        ];

        // Compile with `fast_math = false` so Knuth TwoSum / Dekker TwoProd remain exact IEEE-754.
        let mut pipes = ctx.compile_library_kernels_with_options(
            "gemmstone_device_algebra_msl",
            &src,
            names,
            false,
        )?;

        let vec_f32_unequil_to_ds = pop_pipe(&mut pipes)?;
        let vec_ds_equil_to_f32 = pop_pipe(&mut pipes)?;
        let vec_f32_to_ds = pop_pipe(&mut pipes)?;
        let vec_ds_to_f32 = pop_pipe(&mut pipes)?;
        let vec_diag_precond_ds = pop_pipe(&mut pipes)?;
        let csr_spmv_ds = pop_pipe(&mut pipes)?;
        let vec_cg_update_norm2_ds = pop_pipe(&mut pipes)?;
        let vec_gemv_basis4_ds = pop_pipe(&mut pipes)?;
        let vec_dot_many4_reduce_ds = pop_pipe(&mut pipes)?;
        let vec_norm2_reduce_ds = pop_pipe(&mut pipes)?;
        let vec_dot_reduce_ds = pop_pipe(&mut pipes)?;
        let vec_axpbypcz_ds = pop_pipe(&mut pipes)?;
        let vec_axpby_ds = pop_pipe(&mut pipes)?;
        let vec_scale_ds = pop_pipe(&mut pipes)?;
        let vec_copy_ds = pop_pipe(&mut pipes)?;
        let vec_zero_ds = pop_pipe(&mut pipes)?;
        let vec_diag_precond_f32 = pop_pipe(&mut pipes)?;
        let vec_cg_update_norm2_f32 = pop_pipe(&mut pipes)?;
        let vec_gemv_basis4_f32 = pop_pipe(&mut pipes)?;
        let vec_dot_many4_reduce_f32 = pop_pipe(&mut pipes)?;
        let vec_norm2_reduce_f32 = pop_pipe(&mut pipes)?;
        let vec_dot_reduce_f32 = pop_pipe(&mut pipes)?;
        let vec_axpbypcz_f32 = pop_pipe(&mut pipes)?;
        let vec_axpby_dev_f32 = pop_pipe(&mut pipes)?;
        let vec_scale_f32 = pop_pipe(&mut pipes)?;
        let vec_copy_f32 = pop_pipe(&mut pipes)?;
        let vec_zero_f32 = pop_pipe(&mut pipes)?;

        Ok(Self {
            vec_zero_f32,
            vec_copy_f32,
            vec_scale_f32,
            vec_axpby_dev_f32,
            vec_axpbypcz_f32,
            vec_dot_reduce_f32,
            vec_norm2_reduce_f32,
            vec_dot_many4_reduce_f32,
            vec_gemv_basis4_f32,
            vec_cg_update_norm2_f32,
            vec_diag_precond_f32,
            vec_zero_ds,
            vec_copy_ds,
            vec_scale_ds,
            vec_axpby_ds,
            vec_axpbypcz_ds,
            vec_dot_reduce_ds,
            vec_norm2_reduce_ds,
            vec_dot_many4_reduce_ds,
            vec_gemv_basis4_ds,
            vec_cg_update_norm2_ds,
            csr_spmv_ds,
            vec_diag_precond_ds,
            vec_ds_to_f32,
            vec_f32_to_ds,
            vec_ds_equil_to_f32,
            vec_f32_unequil_to_ds,
        })
    }
}

// ================================================================================================
// 1. Native FP32 Metal Device Vector Space (`MetalVectorSpace`)
// ================================================================================================

/// Unified-Memory `FP32` GPU-resident vector managed by [`MetalVectorSpace`].
pub struct MetalDeviceVec {
    len: usize,
    buf: SharedMetalBuffer,
}

impl MetalDeviceVec {
    /// Logical vector length `n`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when the vector has length zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the underlying [`SharedMetalBuffer`].
    #[inline]
    pub const fn buffer(&self) -> &SharedMetalBuffer {
        &self.buf
    }

    /// Mutably borrow the underlying [`SharedMetalBuffer`].
    #[inline]
    pub fn buffer_mut(&mut self) -> &mut SharedMetalBuffer {
        &mut self.buf
    }

    /// Zero-copy host read view of the Unified-Memory `f32` elements.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.buf.as_slice::<f32>(self.len)
    }

    /// Zero-copy host mutable view of the Unified-Memory `f32` elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.buf.as_mut_slice::<f32>(self.len)
    }
}

/// Reusable GPU partial-reduction scratch buffer for [`MetalVectorSpace`], sized once so warm
/// Krylov iterations perform **zero Rust heap allocations**.
pub struct MetalVectorScratch {
    partials: SharedMetalBuffer,
    num_groups_dot: usize,
    num_groups_dot4: usize,
    stride_elems: usize,
    tg_dot: usize,
    tg_dot4: usize,
}

/// Metal GPU-resident `FP32` implementation of [`DeviceVectorSpace<f32>`].
#[derive(Clone, Copy)]
pub struct MetalVectorSpace {
    ctx: &'static MetalContext,
    kernels: &'static MetalVectorKernels,
    dim: usize,
    priority: Option<JobPriority>,
    roofline: Option<&'static RooflineRecorder>,
}

impl std::fmt::Debug for MetalVectorSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalVectorSpace")
            .field("dim", &self.dim)
            .field("device", &self.ctx.device_name())
            .field("priority", &self.priority)
            .field("roofline_attached", &self.roofline.is_some())
            .finish()
    }
}

impl MetalVectorSpace {
    /// Construct a [`MetalVectorSpace`] of logical dimension `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable (including
    /// when `CAULDRUN_DISABLE_METAL=1`), [`MetalError::InvalidArgument`] if `dim >= u32::MAX`,
    /// or [`MetalError`] if shader compilation fails.
    pub fn new(dim: usize) -> Result<Self, MetalError> {
        if dim >= u32::MAX as usize {
            return Err(MetalError::InvalidArgument {
                message: format!("MetalVectorSpace dimension {dim} exceeds u32::MAX"),
            });
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalVectorKernels::global()?;

        Ok(Self {
            ctx,
            kernels,
            dim,
            priority: None,
            roofline: None,
        })
    }

    /// Route dispatches from this vector space onto the dedicated Metal command queue for
    /// `priority` (`JobPriority::Interactive` vs `JobPriority::Batch`).
    #[inline]
    pub const fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = Some(priority);
        self
    }

    /// Explicitly configured [`JobPriority`], or `None` when using the ambient scheduler priority.
    #[inline]
    pub const fn priority(&self) -> Option<JobPriority> {
        self.priority
    }

    /// Effective [`MetalQueueKind`] selected for dispatches on this vector space.
    #[inline]
    pub fn queue_kind(&self) -> MetalQueueKind {
        resolve_queue_kind(self.priority)
    }

    /// Attach a static [`RooflineRecorder`] (such as [`RooflineRecorder::global`]) to record
    /// hardware GPU roofline telemetry for every dispatch with zero heap allocations.
    #[inline]
    pub const fn with_roofline_recorder(mut self, recorder: &'static RooflineRecorder) -> Self {
        self.roofline = Some(recorder);
        self
    }

    /// Attached static [`RooflineRecorder`], if any.
    #[inline]
    pub const fn roofline_recorder(&self) -> Option<&'static RooflineRecorder> {
        self.roofline
    }

    /// Borrow the underlying [`MetalContext`].
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_1d(
        &self,
        pipeline: &MetalPipeline,
        buffers: &[MetalBufferBinding<'_>],
        bytes: &[MetalBytesBinding<'_>],
        threads: usize,
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
    ) -> Result<(), SolveError> {
        let tg = pipeline.recommended_1d_threadgroup(threads);
        let spec = MetalDispatchSpec {
            pipeline,
            buffers,
            bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(threads),
            threadgroup: MtlSize::new_1d(tg),
            memory_barrier: false,
        };

        // SAFETY: Forwarded under caller's buffer-bounds and aliasing contract.
        let receipt = unsafe { execute_specs_with_priority(self.ctx, &[spec], self.priority) }
            .map_err(map_metal_err)?;
        let _ = record_gpu_receipt(self.roofline, kernel_name, flops, bytes_moved, receipt);

        Ok(())
    }

    unsafe fn run_batch(
        &self,
        specs: &[MetalDispatchSpec<'_>],
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
    ) -> Result<(), SolveError> {
        // SAFETY: Forwarded under caller's buffer-bounds and aliasing contract.
        let receipt = unsafe { execute_specs_with_priority(self.ctx, specs, self.priority) }
            .map_err(map_metal_err)?;
        let _ = record_gpu_receipt(self.roofline, kernel_name, flops, bytes_moved, receipt);

        Ok(())
    }

    unsafe fn run_batch_concurrent(
        &self,
        specs: &[MetalDispatchSpec<'_>],
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
    ) -> Result<(), SolveError> {
        if self.priority.is_none() {
            // SAFETY: Forwarded under caller's disjoint-output concurrent dispatch contract.
            let receipt =
                unsafe { self.ctx.execute_batch_concurrent(specs) }.map_err(map_metal_err)?;
            let _ = record_gpu_receipt(self.roofline, kernel_name, flops, bytes_moved, receipt);

            return Ok(());
        }

        // SAFETY: Forwarded under caller's buffer-bounds and aliasing contract.
        unsafe { self.run_batch(specs, kernel_name, flops, bytes_moved) }
    }

    #[inline]
    fn check_vec(&self, v: &MetalDeviceVec) -> Result<(), SolveError> {
        if v.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (v.len, 1),
            });
        }

        Ok(())
    }

    fn ensure_scratch(&self, scratch: &mut MetalVectorScratch) -> Result<(), SolveError> {
        let need_dot = self.dim.max(1).div_ceil(scratch.tg_dot.max(1));
        let need_dot4 = self.dim.max(1).div_ceil(scratch.tg_dot4.max(1));
        let need_stride = (4 * need_dot4).next_multiple_of(64);
        let need_elems = (MAX_BATCH_PASSES * need_stride).max(need_dot).max(64);

        if scratch.partials.logical_bytes() < need_elems * size_of::<f32>()
            || scratch.num_groups_dot < need_dot
            || scratch.num_groups_dot4 < need_dot4
        {
            scratch.partials = self
                .ctx
                .alloc_shared::<f32>(need_elems)
                .map_err(map_metal_err)?;
            scratch.num_groups_dot = need_dot;
            scratch.num_groups_dot4 = need_dot4;
            scratch.stride_elems = need_stride;
        }

        Ok(())
    }
}

impl DeviceVectorSpace<f32> for MetalVectorSpace {
    type Vec = MetalDeviceVec;
    type Scratch = MetalVectorScratch;

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn alloc_zero(&self) -> Result<Self::Vec, SolveError> {
        let mut buf = self
            .ctx
            .alloc_shared::<f32>(self.dim.max(1))
            .map_err(map_metal_err)?;

        buf.as_mut_slice::<f32>(self.dim.max(1)).fill(0.0);

        Ok(MetalDeviceVec { len: self.dim, buf })
    }

    fn alloc_scratch(&self) -> Result<Self::Scratch, SolveError> {
        let tg_dot = reduce_threadgroup_size(
            self.kernels
                .vec_dot_reduce_f32
                .max_threads_per_threadgroup(),
            256,
        );
        let tg_dot4 = reduce_threadgroup_size(
            self.kernels
                .vec_dot_many4_reduce_f32
                .max_threads_per_threadgroup(),
            256,
        );

        if tg_dot == 0 || tg_dot4 == 0 {
            return Err(SolveError::operator(
                "Metal reduction pipeline reported zero max threadgroup size",
            ));
        }

        let num_groups_dot = self.dim.max(1).div_ceil(tg_dot);
        let num_groups_dot4 = self.dim.max(1).div_ceil(tg_dot4);
        // Align each 4-slot reduction stride to 64 floats (256 bytes) for Metal buffer offsets.
        let stride_elems = (4 * num_groups_dot4).next_multiple_of(64);
        let total_elems = (MAX_BATCH_PASSES * stride_elems)
            .max(num_groups_dot)
            .max(64);
        let partials = self
            .ctx
            .alloc_shared::<f32>(total_elems)
            .map_err(map_metal_err)?;

        Ok(MetalVectorScratch {
            partials,
            num_groups_dot,
            num_groups_dot4,
            stride_elems,
            tg_dot,
            tg_dot4,
        })
    }

    fn upload(&self, src: &[f32], dst: &mut Self::Vec) -> Result<(), SolveError> {
        if src.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (src.len(), 1),
            });
        }

        self.check_vec(dst)?;

        if self.dim > 0 {
            dst.buf.as_mut_slice::<f32>(self.dim).copy_from_slice(src);
        }

        Ok(())
    }

    fn download(&self, src: &Self::Vec, dst: &mut [f32]) -> Result<(), SolveError> {
        self.check_vec(src)?;

        if dst.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (dst.len(), 1),
            });
        }

        if self.dim > 0 {
            dst.copy_from_slice(src.buf.as_slice::<f32>(self.dim));
        }

        Ok(())
    }

    fn zero(&self, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;
        let bytes = (self.dim * size_of::<f32>()) as u64;

        // SAFETY: `dst.buf` holds at least `self.dim` `f32` elements and is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_zero_f32,
                &[MetalBufferBinding::new(0, &dst.buf)],
                &[MetalBytesBinding::from_pod(1, &n_u32)],
                self.dim,
                "metal_vec_zero_f32",
                0,
                bytes,
            )
        }
    }

    fn copy(&self, src: &Self::Vec, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(src)?;
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;
        let bytes = (2 * self.dim * size_of::<f32>()) as u64;

        // SAFETY: Both buffers hold at least `self.dim` `f32` elements; `dst` is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_copy_f32,
                &[
                    MetalBufferBinding::new(0, &src.buf),
                    MetalBufferBinding::new(1, &dst.buf),
                ],
                &[MetalBytesBinding::from_pod(2, &n_u32)],
                self.dim,
                "metal_vec_copy_f32",
                0,
                bytes,
            )
        }
    }

    fn scale(&self, alpha: f32, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(y)?;

        if self.dim == 0 || alpha == 1.0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.zero(y);
        }

        let params = VecScaleF32Params {
            n: self.dim as u32,
            alpha,
            _pad0: 0,
            _pad1: 0,
        };
        let flops = self.dim as u64;
        let bytes = (2 * self.dim * size_of::<f32>()) as u64;

        // SAFETY: `y.buf` holds at least `self.dim` `f32` elements and is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_scale_f32,
                &[MetalBufferBinding::new(0, &y.buf)],
                &[MetalBytesBinding::from_pod(1, &params)],
                self.dim,
                "metal_vec_scale_f32",
                flops,
                bytes,
            )
        }
    }

    fn axpy(&self, alpha: f32, x: &Self::Vec, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.axpby(alpha, x, 1.0, y)
    }

    fn axpby(
        &self,
        alpha: f32,
        x: &Self::Vec,
        beta: f32,
        y: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.scale(beta, y);
        }

        let params = VecAxpbyF32Params {
            n: self.dim as u32,
            alpha,
            beta,
            _pad: 0,
        };
        let flops = (3 * self.dim) as u64;
        let bytes = (3 * self.dim * size_of::<f32>()) as u64;

        // SAFETY: `x.buf` and `y.buf` hold at least `self.dim` `f32` elements; `y` is exclusive.
        unsafe {
            self.run_1d(
                &self.kernels.vec_axpby_dev_f32,
                &[
                    MetalBufferBinding::new(0, &x.buf),
                    MetalBufferBinding::new(1, &y.buf),
                ],
                &[MetalBytesBinding::from_pod(2, &params)],
                self.dim,
                "metal_vec_axpby_f32",
                flops,
                bytes,
            )
        }
    }

    fn axpbypcz(
        &self,
        alpha: f32,
        x: &Self::Vec,
        beta: f32,
        y: &Self::Vec,
        gamma: f32,
        z: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;
        self.check_vec(z)?;

        if self.dim == 0 {
            return Ok(());
        }

        let params = VecAxpbypczF32Params {
            n: self.dim as u32,
            alpha,
            beta,
            gamma,
        };
        let flops = (5 * self.dim) as u64;
        let bytes = (4 * self.dim * size_of::<f32>()) as u64;

        // SAFETY: `x`, `y`, `z` hold at least `self.dim` `f32` elements and `z` is exclusive.
        unsafe {
            self.run_1d(
                &self.kernels.vec_axpbypcz_f32,
                &[
                    MetalBufferBinding::new(0, &x.buf),
                    MetalBufferBinding::new(1, &y.buf),
                    MetalBufferBinding::new(2, &z.buf),
                ],
                &[MetalBytesBinding::from_pod(3, &params)],
                self.dim,
                "metal_vec_axpbypcz_f32",
                flops,
                bytes,
            )
        }
    }

    fn dot(
        &self,
        x: &Self::Vec,
        y: &Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f32, SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg);
        let n_u32 = self.dim as u32;
        let smem_bytes = (tg * size_of::<f32>()).next_multiple_of(16);

        // SAFETY: `x`/`y` hold `self.dim` floats; `scratch.partials` holds at least `num_groups`
        // floats and is exclusively borrowed through synchronous completion.
        unsafe {
            self.run_batch(
                &[MetalDispatchSpec {
                    pipeline: &self.kernels.vec_dot_reduce_f32,
                    buffers: &[
                        MetalBufferBinding::new(0, &x.buf),
                        MetalBufferBinding::new(1, &y.buf),
                        MetalBufferBinding::new(2, &scratch.partials),
                    ],
                    bytes: &[MetalBytesBinding::from_pod(3, &n_u32)],
                    threadgroup_mem: &[(0, smem_bytes)],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(num_groups),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }],
                "metal_vec_dot_f32",
                (2 * self.dim) as u64,
                (2 * self.dim * size_of::<f32>()) as u64,
            )?;
        }

        let mut acc = 0.0_f64;

        for &p in scratch.partials.as_slice::<f32>(num_groups) {
            acc += f64::from(p);
        }

        Ok(acc as f32)
    }

    fn dot_many(
        &self,
        basis: &[&Self::Vec],
        y: &Self::Vec,
        out: &mut [f32],
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if out.len() != basis.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (out.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if basis.is_empty() {
            return Ok(());
        }

        if self.dim == 0 {
            out.fill(0.0);
            return Ok(());
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot4;
        let num_groups = self.dim.div_ceil(tg);
        let stride_elems = scratch.stride_elems;
        let smem_bytes = (4 * tg * size_of::<f32>()).next_multiple_of(16);
        let dummy_spec_bufs: [MetalBufferBinding<'_>; 0] = [];
        let dummy_spec_bytes: [MetalBytesBinding<'_>; 0] = [];

        let mut offset = 0usize;

        while offset < basis.len() {
            let batch_vecs = (basis.len() - offset).min(MAX_BATCH_PASSES * 4);
            let num_passes = batch_vecs.div_ceil(4);

            let mut pass_bufs = [[MetalBufferBinding::new(0, &y.buf); 6]; MAX_BATCH_PASSES];
            let mut pass_params = [DotManyParams {
                n: self.dim as u32,
                count: 0,
                num_groups: num_groups as u32,
                _pad: 0,
            }; MAX_BATCH_PASSES];

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let v0 = basis[base];
                let v1 = if cnt > 1 { basis[base + 1] } else { v0 };
                let v2 = if cnt > 2 { basis[base + 2] } else { v0 };
                let v3 = if cnt > 3 { basis[base + 3] } else { v0 };
                let byte_offset = p * stride_elems * size_of::<f32>();

                pass_bufs[p] = [
                    MetalBufferBinding::new(0, &v0.buf),
                    MetalBufferBinding::new(1, &v1.buf),
                    MetalBufferBinding::new(2, &v2.buf),
                    MetalBufferBinding::new(3, &v3.buf),
                    MetalBufferBinding::new(4, &y.buf),
                    MetalBufferBinding::with_offset(5, &scratch.partials, byte_offset),
                ];
                pass_params[p].count = cnt as u32;
            }

            let mut pass_bytes =
                [MetalBytesBinding::from_pod(6, &pass_params[0]); MAX_BATCH_PASSES];

            for p in 0..num_passes {
                pass_bytes[p] = MetalBytesBinding::from_pod(6, &pass_params[p]);
            }

            let mut specs = [MetalDispatchSpec {
                pipeline: &self.kernels.vec_dot_many4_reduce_f32,
                buffers: &dummy_spec_bufs,
                bytes: &dummy_spec_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(num_groups),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: false,
            }; MAX_BATCH_PASSES];

            let tg_mem = [(0usize, smem_bytes)];

            for p in 0..num_passes {
                specs[p].buffers = &pass_bufs[p];
                specs[p].bytes = &pass_bytes[p..p + 1];
                specs[p].threadgroup_mem = &tg_mem;
            }

            // SAFETY: Every basis vector and `y` hold `self.dim` floats; pass `p` writes to a
            // disjoint 256-byte-aligned region `p * stride_elems` of `scratch.partials`.
            unsafe {
                self.run_batch_concurrent(
                    &specs[..num_passes],
                    "metal_vec_dot_many_f32",
                    (2 * batch_vecs * self.dim) as u64,
                    ((batch_vecs + 1) * self.dim * size_of::<f32>()) as u64,
                )?;
            }

            let all_partials = scratch.partials.as_slice::<f32>(num_passes * stride_elems);

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let region = &all_partials[p * stride_elems..];

                for slot in 0..cnt {
                    let mut acc = 0.0_f64;

                    for &val in &region[slot * num_groups..(slot + 1) * num_groups] {
                        acc += f64::from(val);
                    }

                    out[base + slot] = acc as f32;
                }
            }

            offset += batch_vecs;
        }

        Ok(())
    }

    fn norm2(&self, x: &Self::Vec, scratch: &mut Self::Scratch) -> Result<f32, SolveError> {
        self.check_vec(x)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg);
        let n_u32 = self.dim as u32;
        let smem_bytes = (tg * size_of::<f32>()).next_multiple_of(16);

        // SAFETY: `x.buf` holds `self.dim` floats and `scratch.partials` holds `>= num_groups`.
        unsafe {
            self.run_batch(
                &[MetalDispatchSpec {
                    pipeline: &self.kernels.vec_norm2_reduce_f32,
                    buffers: &[
                        MetalBufferBinding::new(0, &x.buf),
                        MetalBufferBinding::new(1, &scratch.partials),
                    ],
                    bytes: &[MetalBytesBinding::from_pod(2, &n_u32)],
                    threadgroup_mem: &[(0, smem_bytes)],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(num_groups),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }],
                "metal_vec_norm2_f32",
                (2 * self.dim) as u64,
                (self.dim * size_of::<f32>()) as u64,
            )?;
        }

        let mut acc = 0.0_f64;

        for &p in scratch.partials.as_slice::<f32>(num_groups) {
            acc += f64::from(p);
        }

        Ok(acc.max(0.0).sqrt() as f32)
    }

    fn gemv_basis(
        &self,
        basis: &[&Self::Vec],
        coeffs: &[f32],
        beta: f32,
        y: &mut Self::Vec,
        _scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if basis.len() != coeffs.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (coeffs.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if self.dim == 0 {
            return Ok(());
        }

        if basis.is_empty() {
            return self.scale(beta, y);
        }

        let tg = self
            .kernels
            .vec_gemv_basis4_f32
            .recommended_1d_threadgroup(self.dim);
        let dummy_bufs: [MetalBufferBinding<'_>; 0] = [];
        let dummy_bytes: [MetalBytesBinding<'_>; 0] = [];

        let mut offset = 0usize;

        while offset < basis.len() {
            let batch_vecs = (basis.len() - offset).min(MAX_BATCH_PASSES * 4);
            let num_passes = batch_vecs.div_ceil(4);

            let mut pass_bufs = [[MetalBufferBinding::new(0, &y.buf); 5]; MAX_BATCH_PASSES];
            let mut pass_params = [GemvBasis4F32Params {
                n: self.dim as u32,
                count: 0,
                beta: 1.0,
                _pad: 0,
                c0: 0.0,
                c1: 0.0,
                c2: 0.0,
                c3: 0.0,
            }; MAX_BATCH_PASSES];

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let v0 = basis[base];
                let v1 = if cnt > 1 { basis[base + 1] } else { v0 };
                let v2 = if cnt > 2 { basis[base + 2] } else { v0 };
                let v3 = if cnt > 3 { basis[base + 3] } else { v0 };

                pass_bufs[p] = [
                    MetalBufferBinding::new(0, &v0.buf),
                    MetalBufferBinding::new(1, &v1.buf),
                    MetalBufferBinding::new(2, &v2.buf),
                    MetalBufferBinding::new(3, &v3.buf),
                    MetalBufferBinding::new(4, &y.buf),
                ];
                pass_params[p] = GemvBasis4F32Params {
                    n: self.dim as u32,
                    count: cnt as u32,
                    beta: if offset == 0 && p == 0 { beta } else { 1.0 },
                    _pad: 0,
                    c0: coeffs[base],
                    c1: if cnt > 1 { coeffs[base + 1] } else { 0.0 },
                    c2: if cnt > 2 { coeffs[base + 2] } else { 0.0 },
                    c3: if cnt > 3 { coeffs[base + 3] } else { 0.0 },
                };
            }

            let mut pass_bytes =
                [MetalBytesBinding::from_pod(5, &pass_params[0]); MAX_BATCH_PASSES];

            for p in 0..num_passes {
                pass_bytes[p] = MetalBytesBinding::from_pod(5, &pass_params[p]);
            }

            let mut specs = [MetalDispatchSpec {
                pipeline: &self.kernels.vec_gemv_basis4_f32,
                buffers: &dummy_bufs,
                bytes: &dummy_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(self.dim),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: false,
            }; MAX_BATCH_PASSES];

            for p in 0..num_passes {
                specs[p].buffers = &pass_bufs[p];
                specs[p].bytes = &pass_bytes[p..p + 1];
                specs[p].memory_barrier = p > 0;
            }

            // SAFETY: All basis vectors and `y` hold `self.dim` floats; `y` is exclusively
            // borrowed and `memory_barrier: p > 0` orders sequential accumulation into `y`.
            unsafe {
                self.run_batch(
                    &specs[..num_passes],
                    "metal_vec_gemv_basis_f32",
                    (2 * batch_vecs * self.dim) as u64,
                    ((batch_vecs + 2) * self.dim * size_of::<f32>()) as u64,
                )?;
            }

            offset += batch_vecs;
        }

        Ok(())
    }

    fn fused_cg_update_and_norm2(
        &self,
        alpha: f32,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f32, SolveError> {
        self.check_vec(p)?;
        self.check_vec(ap)?;
        self.check_vec(x)?;
        self.check_vec(r)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg);
        let params = VecScaleF32Params {
            n: self.dim as u32,
            alpha,
            _pad0: 0,
            _pad1: 0,
        };
        let smem_bytes = (tg * size_of::<f32>()).next_multiple_of(16);

        // SAFETY: `p`, `ap`, `x`, `r` hold `self.dim` floats; `x`, `r`, and `scratch.partials`
        // are exclusively borrowed through synchronous completion.
        unsafe {
            self.run_batch(
                &[MetalDispatchSpec {
                    pipeline: &self.kernels.vec_cg_update_norm2_f32,
                    buffers: &[
                        MetalBufferBinding::new(0, &p.buf),
                        MetalBufferBinding::new(1, &ap.buf),
                        MetalBufferBinding::new(2, &x.buf),
                        MetalBufferBinding::new(3, &r.buf),
                        MetalBufferBinding::new(4, &scratch.partials),
                    ],
                    bytes: &[MetalBytesBinding::from_pod(5, &params)],
                    threadgroup_mem: &[(0, smem_bytes)],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(num_groups),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }],
                "metal_cg_update_norm2_f32",
                (6 * self.dim) as u64,
                (6 * self.dim * size_of::<f32>()) as u64,
            )?;
        }

        let mut acc = 0.0_f64;

        for &val in scratch.partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc.max(0.0).sqrt() as f32)
    }
}

/// GPU-resident `FP32` diagonal Jacobi preconditioner for [`MetalVectorSpace`].
pub struct MetalJacobiPreconditioner {
    kernels: &'static MetalVectorKernels,
    dim: usize,
    inv_diag: SharedMetalBuffer,
}

impl MetalJacobiPreconditioner {
    /// Upload reciprocal diagonal weights `inv_diag` (`len == dim`) into Unified Memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, or [`MetalError`] if buffer
    /// allocation or shader compilation fails.
    pub fn from_inv_diag(inv_diag: &[f32]) -> Result<Self, MetalError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalVectorKernels::global()?;
        let dim = inv_diag.len();
        let mut buf = ctx.alloc_shared::<f32>(dim.max(1))?;

        if dim > 0 {
            buf.as_mut_slice::<f32>(dim).copy_from_slice(inv_diag);
        }

        Ok(Self {
            kernels,
            dim,
            inv_diag: buf,
        })
    }
}

impl DevicePreconditioner<f32, MetalVectorSpace> for MetalJacobiPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_device(
        &self,
        space: &MetalVectorSpace,
        r: &MetalDeviceVec,
        z: &mut MetalDeviceVec,
        _scratch: &mut MetalVectorScratch,
    ) -> Result<(), SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;

        // SAFETY: `inv_diag`, `r`, `z` hold `self.dim` floats; `z` is exclusively borrowed.
        unsafe {
            space.run_1d(
                &self.kernels.vec_diag_precond_f32,
                &[
                    MetalBufferBinding::new(0, &self.inv_diag),
                    MetalBufferBinding::new(1, &r.buf),
                    MetalBufferBinding::new(2, &z.buf),
                ],
                &[MetalBytesBinding::from_pod(3, &n_u32)],
                self.dim,
                "metal_jacobi_f32",
                self.dim as u64,
                (3 * self.dim * size_of::<f32>()) as u64,
            )
        }
    }

    fn apply_and_dot_device(
        &self,
        space: &MetalVectorSpace,
        r: &MetalDeviceVec,
        z: &mut MetalDeviceVec,
        scratch: &mut MetalVectorScratch,
    ) -> Result<f32, SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(0.0);
        }

        space.ensure_scratch(scratch)?;
        let n_u32 = self.dim as u32;
        let tg_diag = self
            .kernels
            .vec_diag_precond_f32
            .recommended_1d_threadgroup(self.dim);
        let tg_dot = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg_dot);
        let smem_bytes = (tg_dot * size_of::<f32>()).next_multiple_of(16);

        let diag_bufs = [
            MetalBufferBinding::new(0, &self.inv_diag),
            MetalBufferBinding::new(1, &r.buf),
            MetalBufferBinding::new(2, &z.buf),
        ];
        let dot_bufs = [
            MetalBufferBinding::new(0, &r.buf),
            MetalBufferBinding::new(1, &z.buf),
            MetalBufferBinding::new(2, &scratch.partials),
        ];
        let bytes = [MetalBytesBinding::from_pod(3, &n_u32)];
        let tg_mem = [(0usize, smem_bytes)];

        // SAFETY: Single command buffer runs diagonal scaling then dot reduction with memory barrier.
        unsafe {
            space.run_batch(
                &[
                    MetalDispatchSpec {
                        pipeline: &self.kernels.vec_diag_precond_f32,
                        buffers: &diag_bufs,
                        bytes: &bytes,
                        threadgroup_mem: &[],
                        dispatch_by_threadgroups: false,
                        grid: MtlSize::new_1d(self.dim),
                        threadgroup: MtlSize::new_1d(tg_diag),
                        memory_barrier: false,
                    },
                    MetalDispatchSpec {
                        pipeline: &self.kernels.vec_dot_reduce_f32,
                        buffers: &dot_bufs,
                        bytes: &bytes,
                        threadgroup_mem: &tg_mem,
                        dispatch_by_threadgroups: true,
                        grid: MtlSize::new_1d(num_groups),
                        threadgroup: MtlSize::new_1d(tg_dot),
                        memory_barrier: true,
                    },
                ],
                "metal_jacobi_dot_f32",
                (3 * self.dim) as u64,
                (4 * self.dim * size_of::<f32>()) as u64,
            )?;
        }

        let mut acc = 0.0_f64;

        for &val in scratch.partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc as f32)
    }
}

#[cfg(feature = "sparse")]
impl DeviceLinOp<f32, MetalVectorSpace> for MetalCsrMatrix {
    #[inline]
    fn nrows(&self) -> usize {
        self.n
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.n
    }

    fn apply_device(
        &self,
        space: &MetalVectorSpace,
        x: &MetalDeviceVec,
        y: &mut MetalDeviceVec,
        accum: Accum,
        alpha: f32,
        _scratch: &mut MetalVectorScratch,
    ) -> Result<(), SolveError> {
        let n = self.validated_dim();

        if self.n != n || space.dim != n || x.len != n || y.len != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len, 1),
            });
        }

        if n == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            if accum == Accum::Replace {
                space.zero(y)?;
            }

            return Ok(());
        }

        let beta = match accum {
            Accum::Replace => 0.0,
            Accum::Add => 1.0,
        };
        let spmv_params = CsrSpmvParams {
            n: n as u32,
            alpha,
            beta,
            _pad: 0,
        };
        let nnz = self.nnz();
        let flops = (2 * nnz) as u64;
        let bytes_moved = (nnz * (size_of::<u32>() + size_of::<f32>())
            + (n + 1) * size_of::<u32>()
            + 2 * n * size_of::<f32>()) as u64;

        // SAFETY: CSR pattern was validated on upload in `MetalCsrMatrix::from_csr`; `x` and `y`
        // dimensions were verified above and `y` is exclusively borrowed.
        unsafe {
            space.run_1d(
                self.core_kernels().csr_spmv_f32_pipeline(),
                &[
                    MetalBufferBinding::new(0, self.row_ptr_buf()),
                    MetalBufferBinding::new(1, self.col_idx_buf()),
                    MetalBufferBinding::new(2, self.values_buf()),
                    MetalBufferBinding::new(3, &x.buf),
                    MetalBufferBinding::new(4, &y.buf),
                ],
                &[MetalBytesBinding::from_pod(5, &spmv_params)],
                n,
                "metal_csr_spmv_f32",
                flops,
                bytes_moved,
            )
        }
    }

    fn apply_and_dot_device(
        &self,
        space: &MetalVectorSpace,
        x: &MetalDeviceVec,
        y: &mut MetalDeviceVec,
        scratch: &mut MetalVectorScratch,
    ) -> Result<f32, SolveError> {
        let n = self.validated_dim();

        if self.n != n || space.dim != n || x.len != n || y.len != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len, 1),
            });
        }

        if n == 0 {
            return Ok(0.0);
        }

        space.ensure_scratch(scratch)?;
        let spmv_pipe = self.core_kernels().csr_spmv_f32_pipeline();
        let tg_spmv = spmv_pipe.recommended_1d_threadgroup(n);
        let tg_dot = scratch.tg_dot;
        let num_groups = n.div_ceil(tg_dot);
        let smem_bytes = (tg_dot * size_of::<f32>()).next_multiple_of(16);

        let spmv_params = CsrSpmvParams {
            n: n as u32,
            alpha: 1.0,
            beta: 0.0,
            _pad: 0,
        };
        let n_u32 = n as u32;

        let spmv_bufs = [
            MetalBufferBinding::new(0, self.row_ptr_buf()),
            MetalBufferBinding::new(1, self.col_idx_buf()),
            MetalBufferBinding::new(2, self.values_buf()),
            MetalBufferBinding::new(3, &x.buf),
            MetalBufferBinding::new(4, &y.buf),
        ];
        let dot_bufs = [
            MetalBufferBinding::new(0, &x.buf),
            MetalBufferBinding::new(1, &y.buf),
            MetalBufferBinding::new(2, &scratch.partials),
        ];
        let spmv_bytes = [MetalBytesBinding::from_pod(5, &spmv_params)];
        let dot_bytes = [MetalBytesBinding::from_pod(3, &n_u32)];
        let tg_mem = [(0usize, smem_bytes)];

        let nnz = self.nnz();
        let flops = (2 * nnz + 2 * n) as u64;
        let bytes_moved = (nnz * (size_of::<u32>() + size_of::<f32>())
            + (n + 1) * size_of::<u32>()
            + 3 * n * size_of::<f32>()) as u64;

        // SAFETY: CSR indices were validated on upload in `MetalCsrMatrix::from_csr`; single
        // command buffer runs SpMV followed by memory-barriered dot reduction.
        unsafe {
            space.run_batch(
                &[
                    MetalDispatchSpec {
                        pipeline: spmv_pipe,
                        buffers: &spmv_bufs,
                        bytes: &spmv_bytes,
                        threadgroup_mem: &[],
                        dispatch_by_threadgroups: false,
                        grid: MtlSize::new_1d(n),
                        threadgroup: MtlSize::new_1d(tg_spmv),
                        memory_barrier: false,
                    },
                    MetalDispatchSpec {
                        pipeline: &space.kernels.vec_dot_reduce_f32,
                        buffers: &dot_bufs,
                        bytes: &dot_bytes,
                        threadgroup_mem: &tg_mem,
                        dispatch_by_threadgroups: true,
                        grid: MtlSize::new_1d(num_groups),
                        threadgroup: MtlSize::new_1d(tg_dot),
                        memory_barrier: true,
                    },
                ],
                "metal_csr_spmv_dot_f32",
                flops,
                bytes_moved,
            )?;
        }

        let mut acc = 0.0_f64;

        for &val in scratch.partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc as f32)
    }
}

// ================================================================================================
// 2. Extended-Precision Double-Single (`ds_float2`, ~48-bit) Metal Device Vector Space
// ================================================================================================

/// Unified-Memory ~48-bit double-single (`float2(hi, lo)`) GPU-resident vector implementing
/// `f64`-equivalent precision (`<= 1e-12` Krylov residual) for [`MetalDsVectorSpace`].
pub struct MetalDsDeviceVec {
    len: usize,
    buf: SharedMetalBuffer,
}

impl MetalDsDeviceVec {
    /// Logical vector length `n`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when the vector has length zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the underlying `float2` [`SharedMetalBuffer`].
    #[inline]
    pub const fn buffer(&self) -> &SharedMetalBuffer {
        &self.buf
    }

    /// Mutably borrow the underlying `float2` [`SharedMetalBuffer`].
    #[inline]
    pub fn buffer_mut(&mut self) -> &mut SharedMetalBuffer {
        &mut self.buf
    }
}

/// Reusable GPU partial-reduction scratch buffer for [`MetalDsVectorSpace`], sized once so warm
/// `f64` Krylov loops execute with **zero Rust heap allocations**.
pub struct MetalDsVectorScratch {
    partials: SharedMetalBuffer,
    num_groups_dot: usize,
    num_groups_dot4: usize,
    stride_elems: usize,
    tg_dot: usize,
    tg_dot4: usize,
}

/// Metal GPU-resident ~48-bit double-single (`ds_float2`) implementation of
/// [`DeviceVectorSpace<f64>`], achieving `<= 1e-12` relative residual parity with CPU `f64`
/// solvers directly on Apple Silicon GPUs with zero per-iteration host vector copies.
#[derive(Clone, Copy)]
pub struct MetalDsVectorSpace {
    ctx: &'static MetalContext,
    kernels: &'static MetalVectorKernels,
    dim: usize,
    priority: Option<JobPriority>,
    roofline: Option<&'static RooflineRecorder>,
}

impl std::fmt::Debug for MetalDsVectorSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalDsVectorSpace")
            .field("dim", &self.dim)
            .field("device", &self.ctx.device_name())
            .field("priority", &self.priority)
            .field("roofline_attached", &self.roofline.is_some())
            .finish()
    }
}

impl MetalDsVectorSpace {
    /// Construct a [`MetalDsVectorSpace`] of logical dimension `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable (including
    /// when `CAULDRUN_DISABLE_METAL=1`), [`MetalError::InvalidArgument`] if `dim >= u32::MAX`,
    /// or [`MetalError`] if shader compilation fails.
    pub fn new(dim: usize) -> Result<Self, MetalError> {
        if dim >= u32::MAX as usize {
            return Err(MetalError::InvalidArgument {
                message: format!("MetalDsVectorSpace dimension {dim} exceeds u32::MAX"),
            });
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalVectorKernels::global()?;

        Ok(Self {
            ctx,
            kernels,
            dim,
            priority: None,
            roofline: None,
        })
    }

    /// Route dispatches from this vector space onto the dedicated Metal command queue for
    /// `priority` (`JobPriority::Interactive` vs `JobPriority::Batch`).
    #[inline]
    pub const fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = Some(priority);
        self
    }

    /// Explicitly configured [`JobPriority`], or `None` when using the ambient scheduler priority.
    #[inline]
    pub const fn priority(&self) -> Option<JobPriority> {
        self.priority
    }

    /// Effective [`MetalQueueKind`] selected for dispatches on this vector space.
    #[inline]
    pub fn queue_kind(&self) -> MetalQueueKind {
        resolve_queue_kind(self.priority)
    }

    /// Attach a static [`RooflineRecorder`] (such as [`RooflineRecorder::global`]) to record
    /// hardware GPU roofline telemetry for every dispatch with zero heap allocations.
    #[inline]
    pub const fn with_roofline_recorder(mut self, recorder: &'static RooflineRecorder) -> Self {
        self.roofline = Some(recorder);
        self
    }

    /// Attached static [`RooflineRecorder`], if any.
    #[inline]
    pub const fn roofline_recorder(&self) -> Option<&'static RooflineRecorder> {
        self.roofline
    }

    /// Borrow the underlying [`MetalContext`].
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_1d(
        &self,
        pipeline: &MetalPipeline,
        buffers: &[MetalBufferBinding<'_>],
        bytes: &[MetalBytesBinding<'_>],
        threads: usize,
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
    ) -> Result<(), SolveError> {
        let tg = pipeline.recommended_1d_threadgroup(threads);
        let spec = MetalDispatchSpec {
            pipeline,
            buffers,
            bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(threads),
            threadgroup: MtlSize::new_1d(tg),
            memory_barrier: false,
        };

        // SAFETY: Forwarded under caller's buffer-bounds and aliasing contract.
        let receipt = unsafe { execute_specs_with_priority(self.ctx, &[spec], self.priority) }
            .map_err(map_metal_err)?;
        let _ = record_gpu_receipt(self.roofline, kernel_name, flops, bytes_moved, receipt);

        Ok(())
    }

    unsafe fn run_batch(
        &self,
        specs: &[MetalDispatchSpec<'_>],
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
    ) -> Result<(), SolveError> {
        // SAFETY: Forwarded under caller's buffer-bounds and aliasing contract.
        let receipt = unsafe { execute_specs_with_priority(self.ctx, specs, self.priority) }
            .map_err(map_metal_err)?;
        let _ = record_gpu_receipt(self.roofline, kernel_name, flops, bytes_moved, receipt);

        Ok(())
    }

    unsafe fn run_batch_concurrent(
        &self,
        specs: &[MetalDispatchSpec<'_>],
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
    ) -> Result<(), SolveError> {
        if self.priority.is_none() {
            // SAFETY: Forwarded under caller's disjoint-output concurrent dispatch contract.
            let receipt =
                unsafe { self.ctx.execute_batch_concurrent(specs) }.map_err(map_metal_err)?;
            let _ = record_gpu_receipt(self.roofline, kernel_name, flops, bytes_moved, receipt);

            return Ok(());
        }

        // SAFETY: Forwarded under caller's buffer-bounds and aliasing contract.
        unsafe { self.run_batch(specs, kernel_name, flops, bytes_moved) }
    }

    #[inline]
    fn check_vec(&self, v: &MetalDsDeviceVec) -> Result<(), SolveError> {
        if v.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (v.len, 1),
            });
        }

        Ok(())
    }

    fn ensure_scratch(&self, scratch: &mut MetalDsVectorScratch) -> Result<(), SolveError> {
        let need_dot = self.dim.max(1).div_ceil(scratch.tg_dot.max(1));
        let need_dot4 = self.dim.max(1).div_ceil(scratch.tg_dot4.max(1));
        // Align each 4-slot `float2` stride to 32 pairs (256 bytes) for Metal buffer offsets.
        let need_stride = (4 * need_dot4).next_multiple_of(32);
        let need_elems = (MAX_BATCH_PASSES * need_stride).max(need_dot).max(32);

        if scratch.partials.logical_bytes() < need_elems * size_of::<[f32; 2]>()
            || scratch.num_groups_dot < need_dot
            || scratch.num_groups_dot4 < need_dot4
        {
            scratch.partials = self
                .ctx
                .alloc_shared::<[f32; 2]>(need_elems)
                .map_err(map_metal_err)?;
            scratch.num_groups_dot = need_dot;
            scratch.num_groups_dot4 = need_dot4;
            scratch.stride_elems = need_stride;
        }

        Ok(())
    }

    fn sum_ds_partials(partials: &[[f32; 2]]) -> f64 {
        let mut acc = 0.0_f64;

        for &pair in partials {
            acc += ds_to_f64(pair);
        }

        acc
    }
}

impl DeviceVectorSpace<f64> for MetalDsVectorSpace {
    type Vec = MetalDsDeviceVec;
    type Scratch = MetalDsVectorScratch;

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn alloc_zero(&self) -> Result<Self::Vec, SolveError> {
        let mut buf = self
            .ctx
            .alloc_shared::<[f32; 2]>(self.dim.max(1))
            .map_err(map_metal_err)?;

        buf.as_mut_slice::<[f32; 2]>(self.dim.max(1))
            .fill([0.0, 0.0]);

        Ok(MetalDsDeviceVec { len: self.dim, buf })
    }

    fn alloc_scratch(&self) -> Result<Self::Scratch, SolveError> {
        let tg_dot = reduce_threadgroup_size(
            self.kernels.vec_dot_reduce_ds.max_threads_per_threadgroup(),
            256,
        );
        let tg_dot4 = reduce_threadgroup_size(
            self.kernels
                .vec_dot_many4_reduce_ds
                .max_threads_per_threadgroup(),
            256,
        );

        if tg_dot == 0 || tg_dot4 == 0 {
            return Err(SolveError::operator(
                "Metal ds reduction pipeline reported zero max threadgroup size",
            ));
        }

        let num_groups_dot = self.dim.max(1).div_ceil(tg_dot);
        let num_groups_dot4 = self.dim.max(1).div_ceil(tg_dot4);
        let stride_elems = (4 * num_groups_dot4).next_multiple_of(32);
        let total_elems = (MAX_BATCH_PASSES * stride_elems)
            .max(num_groups_dot)
            .max(32);
        let partials = self
            .ctx
            .alloc_shared::<[f32; 2]>(total_elems)
            .map_err(map_metal_err)?;

        Ok(MetalDsVectorScratch {
            partials,
            num_groups_dot,
            num_groups_dot4,
            stride_elems,
            tg_dot,
            tg_dot4,
        })
    }

    fn upload(&self, src: &[f64], dst: &mut Self::Vec) -> Result<(), SolveError> {
        if src.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (src.len(), 1),
            });
        }

        self.check_vec(dst)?;

        if self.dim > 0 {
            let dst_slice = dst.buf.as_mut_slice::<[f32; 2]>(self.dim);

            for (d, &s) in dst_slice.iter_mut().zip(src.iter()) {
                *d = f64_to_ds(s);
            }
        }

        Ok(())
    }

    fn download(&self, src: &Self::Vec, dst: &mut [f64]) -> Result<(), SolveError> {
        self.check_vec(src)?;

        if dst.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (dst.len(), 1),
            });
        }

        if self.dim > 0 {
            let src_slice = src.buf.as_slice::<[f32; 2]>(self.dim);

            for (d, &s) in dst.iter_mut().zip(src_slice.iter()) {
                *d = ds_to_f64(s);
            }
        }

        Ok(())
    }

    fn zero(&self, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;
        let bytes = (self.dim * size_of::<[f32; 2]>()) as u64;

        // SAFETY: `dst.buf` holds `self.dim` `float2` pairs and is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_zero_ds,
                &[MetalBufferBinding::new(0, &dst.buf)],
                &[MetalBytesBinding::from_pod(1, &n_u32)],
                self.dim,
                "metal_vec_zero_ds",
                0,
                bytes,
            )
        }
    }

    fn copy(&self, src: &Self::Vec, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(src)?;
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;
        let bytes = (2 * self.dim * size_of::<[f32; 2]>()) as u64;

        // SAFETY: Both buffers hold `self.dim` `float2` pairs; `dst` is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_copy_ds,
                &[
                    MetalBufferBinding::new(0, &src.buf),
                    MetalBufferBinding::new(1, &dst.buf),
                ],
                &[MetalBytesBinding::from_pod(2, &n_u32)],
                self.dim,
                "metal_vec_copy_ds",
                0,
                bytes,
            )
        }
    }

    fn scale(&self, alpha: f64, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(y)?;

        if self.dim == 0 || alpha == 1.0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.zero(y);
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let params = VecScaleDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
        };
        let flops = self.dim as u64;
        let bytes = (2 * self.dim * size_of::<[f32; 2]>()) as u64;

        // SAFETY: `y.buf` holds `self.dim` `float2` pairs and is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_scale_ds,
                &[MetalBufferBinding::new(0, &y.buf)],
                &[MetalBytesBinding::from_pod(1, &params)],
                self.dim,
                "metal_vec_scale_ds",
                flops,
                bytes,
            )
        }
    }

    fn axpy(&self, alpha: f64, x: &Self::Vec, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.axpby(alpha, x, 1.0, y)
    }

    fn axpby(
        &self,
        alpha: f64,
        x: &Self::Vec,
        beta: f64,
        y: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.scale(beta, y);
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let [beta_hi, beta_lo] = f64_to_ds(beta);
        let params = VecAxpbyDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
            beta_hi,
            beta_lo,
            _pad2: 0,
            _pad3: 0,
        };
        let flops = (3 * self.dim) as u64;
        let bytes = (3 * self.dim * size_of::<[f32; 2]>()) as u64;

        // SAFETY: `x` and `y` hold `self.dim` `float2` pairs; `y` is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_axpby_ds,
                &[
                    MetalBufferBinding::new(0, &x.buf),
                    MetalBufferBinding::new(1, &y.buf),
                ],
                &[MetalBytesBinding::from_pod(2, &params)],
                self.dim,
                "metal_vec_axpby_ds",
                flops,
                bytes,
            )
        }
    }

    fn axpbypcz(
        &self,
        alpha: f64,
        x: &Self::Vec,
        beta: f64,
        y: &Self::Vec,
        gamma: f64,
        z: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;
        self.check_vec(z)?;

        if self.dim == 0 {
            return Ok(());
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let [beta_hi, beta_lo] = f64_to_ds(beta);
        let [gamma_hi, gamma_lo] = f64_to_ds(gamma);
        let params = VecAxpbypczDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
            beta_hi,
            beta_lo,
            gamma_hi,
            gamma_lo,
        };
        let flops = (5 * self.dim) as u64;
        let bytes = (4 * self.dim * size_of::<[f32; 2]>()) as u64;

        // SAFETY: `x`, `y`, `z` hold `self.dim` `float2` pairs; `z` is exclusively borrowed.
        unsafe {
            self.run_1d(
                &self.kernels.vec_axpbypcz_ds,
                &[
                    MetalBufferBinding::new(0, &x.buf),
                    MetalBufferBinding::new(1, &y.buf),
                    MetalBufferBinding::new(2, &z.buf),
                ],
                &[MetalBytesBinding::from_pod(3, &params)],
                self.dim,
                "metal_vec_axpbypcz_ds",
                flops,
                bytes,
            )
        }
    }

    fn dot(
        &self,
        x: &Self::Vec,
        y: &Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f64, SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg);
        let n_u32 = self.dim as u32;
        let smem_bytes = (tg * size_of::<[f32; 2]>()).next_multiple_of(16);

        // SAFETY: `x`/`y` hold `self.dim` `float2`s and `scratch.partials` holds `>= num_groups`.
        unsafe {
            self.run_batch(
                &[MetalDispatchSpec {
                    pipeline: &self.kernels.vec_dot_reduce_ds,
                    buffers: &[
                        MetalBufferBinding::new(0, &x.buf),
                        MetalBufferBinding::new(1, &y.buf),
                        MetalBufferBinding::new(2, &scratch.partials),
                    ],
                    bytes: &[MetalBytesBinding::from_pod(3, &n_u32)],
                    threadgroup_mem: &[(0, smem_bytes)],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(num_groups),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }],
                "metal_vec_dot_ds",
                (2 * self.dim) as u64,
                (2 * self.dim * size_of::<[f32; 2]>()) as u64,
            )?;
        }

        Ok(Self::sum_ds_partials(
            scratch.partials.as_slice::<[f32; 2]>(num_groups),
        ))
    }

    fn dot_many(
        &self,
        basis: &[&Self::Vec],
        y: &Self::Vec,
        out: &mut [f64],
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if out.len() != basis.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (out.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if basis.is_empty() {
            return Ok(());
        }

        if self.dim == 0 {
            out.fill(0.0);
            return Ok(());
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot4;
        let num_groups = self.dim.div_ceil(tg);
        let stride_elems = scratch.stride_elems;
        let smem_bytes = (4 * tg * size_of::<[f32; 2]>()).next_multiple_of(16);
        let dummy_bufs: [MetalBufferBinding<'_>; 0] = [];
        let dummy_bytes: [MetalBytesBinding<'_>; 0] = [];

        let mut offset = 0usize;

        while offset < basis.len() {
            let batch_vecs = (basis.len() - offset).min(MAX_BATCH_PASSES * 4);
            let num_passes = batch_vecs.div_ceil(4);

            let mut pass_bufs = [[MetalBufferBinding::new(0, &y.buf); 6]; MAX_BATCH_PASSES];
            let mut pass_params = [DotManyParams {
                n: self.dim as u32,
                count: 0,
                num_groups: num_groups as u32,
                _pad: 0,
            }; MAX_BATCH_PASSES];

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let v0 = basis[base];
                let v1 = if cnt > 1 { basis[base + 1] } else { v0 };
                let v2 = if cnt > 2 { basis[base + 2] } else { v0 };
                let v3 = if cnt > 3 { basis[base + 3] } else { v0 };
                let byte_offset = p * stride_elems * size_of::<[f32; 2]>();

                pass_bufs[p] = [
                    MetalBufferBinding::new(0, &v0.buf),
                    MetalBufferBinding::new(1, &v1.buf),
                    MetalBufferBinding::new(2, &v2.buf),
                    MetalBufferBinding::new(3, &v3.buf),
                    MetalBufferBinding::new(4, &y.buf),
                    MetalBufferBinding::with_offset(5, &scratch.partials, byte_offset),
                ];
                pass_params[p].count = cnt as u32;
            }

            let mut pass_bytes =
                [MetalBytesBinding::from_pod(6, &pass_params[0]); MAX_BATCH_PASSES];

            for p in 0..num_passes {
                pass_bytes[p] = MetalBytesBinding::from_pod(6, &pass_params[p]);
            }

            let mut specs = [MetalDispatchSpec {
                pipeline: &self.kernels.vec_dot_many4_reduce_ds,
                buffers: &dummy_bufs,
                bytes: &dummy_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(num_groups),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: false,
            }; MAX_BATCH_PASSES];

            let tg_mem = [(0usize, smem_bytes)];

            for p in 0..num_passes {
                specs[p].buffers = &pass_bufs[p];
                specs[p].bytes = &pass_bytes[p..p + 1];
                specs[p].threadgroup_mem = &tg_mem;
            }

            // SAFETY: All basis vectors and `y` hold `self.dim` `float2` pairs; pass `p` writes
            // to a disjoint 256-byte-aligned region `p * stride_elems` of `scratch.partials`.
            unsafe {
                self.run_batch_concurrent(
                    &specs[..num_passes],
                    "metal_vec_dot_many_ds",
                    (2 * batch_vecs * self.dim) as u64,
                    ((batch_vecs + 1) * self.dim * size_of::<[f32; 2]>()) as u64,
                )?;
            }

            let all_partials = scratch
                .partials
                .as_slice::<[f32; 2]>(num_passes * stride_elems);

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let region = &all_partials[p * stride_elems..];

                for slot in 0..cnt {
                    out[base + slot] =
                        Self::sum_ds_partials(&region[slot * num_groups..(slot + 1) * num_groups]);
                }
            }

            offset += batch_vecs;
        }

        Ok(())
    }

    fn norm2(&self, x: &Self::Vec, scratch: &mut Self::Scratch) -> Result<f64, SolveError> {
        self.check_vec(x)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg);
        let n_u32 = self.dim as u32;
        let smem_bytes = (tg * size_of::<[f32; 2]>()).next_multiple_of(16);

        // SAFETY: `x.buf` holds `self.dim` `float2` pairs and `scratch.partials` holds `>= num_groups`.
        unsafe {
            self.run_batch(
                &[MetalDispatchSpec {
                    pipeline: &self.kernels.vec_norm2_reduce_ds,
                    buffers: &[
                        MetalBufferBinding::new(0, &x.buf),
                        MetalBufferBinding::new(1, &scratch.partials),
                    ],
                    bytes: &[MetalBytesBinding::from_pod(2, &n_u32)],
                    threadgroup_mem: &[(0, smem_bytes)],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(num_groups),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }],
                "metal_vec_norm2_ds",
                (2 * self.dim) as u64,
                (self.dim * size_of::<[f32; 2]>()) as u64,
            )?;
        }

        let sum = Self::sum_ds_partials(scratch.partials.as_slice::<[f32; 2]>(num_groups));

        Ok(sum.max(0.0).sqrt())
    }

    fn gemv_basis(
        &self,
        basis: &[&Self::Vec],
        coeffs: &[f64],
        beta: f64,
        y: &mut Self::Vec,
        _scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if basis.len() != coeffs.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (coeffs.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if self.dim == 0 {
            return Ok(());
        }

        if basis.is_empty() {
            return self.scale(beta, y);
        }

        let tg = self
            .kernels
            .vec_gemv_basis4_ds
            .recommended_1d_threadgroup(self.dim);
        let dummy_bufs: [MetalBufferBinding<'_>; 0] = [];
        let dummy_bytes: [MetalBytesBinding<'_>; 0] = [];

        let mut offset = 0usize;

        while offset < basis.len() {
            let batch_vecs = (basis.len() - offset).min(MAX_BATCH_PASSES * 4);
            let num_passes = batch_vecs.div_ceil(4);

            let mut pass_bufs = [[MetalBufferBinding::new(0, &y.buf); 5]; MAX_BATCH_PASSES];
            let mut pass_params = [GemvBasis4DsParams {
                n: self.dim as u32,
                count: 0,
                beta_hi: 1.0,
                beta_lo: 0.0,
                c0_hi: 0.0,
                c0_lo: 0.0,
                c1_hi: 0.0,
                c1_lo: 0.0,
                c2_hi: 0.0,
                c2_lo: 0.0,
                c3_hi: 0.0,
                c3_lo: 0.0,
            }; MAX_BATCH_PASSES];

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let v0 = basis[base];
                let v1 = if cnt > 1 { basis[base + 1] } else { v0 };
                let v2 = if cnt > 2 { basis[base + 2] } else { v0 };
                let v3 = if cnt > 3 { basis[base + 3] } else { v0 };
                let [beta_hi, beta_lo] = if offset == 0 && p == 0 {
                    f64_to_ds(beta)
                } else {
                    [1.0, 0.0]
                };
                let [c0_hi, c0_lo] = f64_to_ds(coeffs[base]);
                let [c1_hi, c1_lo] = if cnt > 1 {
                    f64_to_ds(coeffs[base + 1])
                } else {
                    [0.0, 0.0]
                };
                let [c2_hi, c2_lo] = if cnt > 2 {
                    f64_to_ds(coeffs[base + 2])
                } else {
                    [0.0, 0.0]
                };
                let [c3_hi, c3_lo] = if cnt > 3 {
                    f64_to_ds(coeffs[base + 3])
                } else {
                    [0.0, 0.0]
                };

                pass_bufs[p] = [
                    MetalBufferBinding::new(0, &v0.buf),
                    MetalBufferBinding::new(1, &v1.buf),
                    MetalBufferBinding::new(2, &v2.buf),
                    MetalBufferBinding::new(3, &v3.buf),
                    MetalBufferBinding::new(4, &y.buf),
                ];
                pass_params[p] = GemvBasis4DsParams {
                    n: self.dim as u32,
                    count: cnt as u32,
                    beta_hi,
                    beta_lo,
                    c0_hi,
                    c0_lo,
                    c1_hi,
                    c1_lo,
                    c2_hi,
                    c2_lo,
                    c3_hi,
                    c3_lo,
                };
            }

            let mut pass_bytes =
                [MetalBytesBinding::from_pod(5, &pass_params[0]); MAX_BATCH_PASSES];

            for p in 0..num_passes {
                pass_bytes[p] = MetalBytesBinding::from_pod(5, &pass_params[p]);
            }

            let mut specs = [MetalDispatchSpec {
                pipeline: &self.kernels.vec_gemv_basis4_ds,
                buffers: &dummy_bufs,
                bytes: &dummy_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(self.dim),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: false,
            }; MAX_BATCH_PASSES];

            for p in 0..num_passes {
                specs[p].buffers = &pass_bufs[p];
                specs[p].bytes = &pass_bytes[p..p + 1];
                specs[p].memory_barrier = p > 0;
            }

            // SAFETY: All basis vectors and `y` hold `self.dim` `float2` pairs; `y` is exclusively
            // borrowed and `memory_barrier: p > 0` orders sequential accumulation into `y`.
            unsafe {
                self.run_batch(
                    &specs[..num_passes],
                    "metal_vec_gemv_basis_ds",
                    (2 * batch_vecs * self.dim) as u64,
                    ((batch_vecs + 2) * self.dim * size_of::<[f32; 2]>()) as u64,
                )?;
            }

            offset += batch_vecs;
        }

        Ok(())
    }

    fn fused_cg_update_and_norm2(
        &self,
        alpha: f64,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f64, SolveError> {
        self.check_vec(p)?;
        self.check_vec(ap)?;
        self.check_vec(x)?;
        self.check_vec(r)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let tg = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg);
        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let params = VecScaleDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
        };
        let smem_bytes = (tg * size_of::<[f32; 2]>()).next_multiple_of(16);

        // SAFETY: `p`, `ap`, `x`, `r` hold `self.dim` `float2` pairs; `x`, `r`, and
        // `scratch.partials` are exclusively borrowed through synchronous completion.
        unsafe {
            self.run_batch(
                &[MetalDispatchSpec {
                    pipeline: &self.kernels.vec_cg_update_norm2_ds,
                    buffers: &[
                        MetalBufferBinding::new(0, &p.buf),
                        MetalBufferBinding::new(1, &ap.buf),
                        MetalBufferBinding::new(2, &x.buf),
                        MetalBufferBinding::new(3, &r.buf),
                        MetalBufferBinding::new(4, &scratch.partials),
                    ],
                    bytes: &[MetalBytesBinding::from_pod(5, &params)],
                    threadgroup_mem: &[(0, smem_bytes)],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(num_groups),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }],
                "metal_cg_update_norm2_ds",
                (6 * self.dim) as u64,
                (6 * self.dim * size_of::<[f32; 2]>()) as u64,
            )?;
        }

        let sum = Self::sum_ds_partials(scratch.partials.as_slice::<[f32; 2]>(num_groups));

        Ok(sum.max(0.0).sqrt())
    }
}

/// GPU-resident ~48-bit double-single (`ds_float2`) CSR matrix (square or rectangular, with
/// optional pre-uploaded transpose CSR for [`ConjTrans::Trans`] / [`ConjTrans::ConjTrans`] in
/// `DeviceRandomizedSvd`).
pub struct MetalDsCsrMatrix {
    ctx: &'static MetalContext,
    kernels: &'static MetalVectorKernels,
    nrows: usize,
    ncols: usize,
    nnz: usize,
    row_ptr: SharedMetalBuffer,
    col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
    transpose: Option<MetalDsCsrTranspose>,
}

struct MetalDsCsrTranspose {
    row_ptr: SharedMetalBuffer,
    col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
}

impl MetalDsCsrMatrix {
    /// Validate and upload a general `nrows x ncols` `f64` CSR matrix into Unified-Memory
    /// `ds_float2` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if the CSR structure is malformed,
    /// [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable, or [`MetalError`]
    /// if shader compilation or buffer allocation fails.
    pub fn from_raw_csr(
        nrows: usize,
        ncols: usize,
        row_ptr_src: &[u32],
        col_idx_src: &[u32],
        values_src: &[f64],
    ) -> Result<Self, MetalError> {
        validate_rect_csr_u32(nrows, ncols, row_ptr_src, col_idx_src, values_src.len())?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalVectorKernels::global()?;
        let (row_ptr, col_idx, values) =
            Self::upload_csr_buffers(ctx, row_ptr_src, col_idx_src, values_src)?;

        Ok(Self {
            ctx,
            kernels,
            nrows,
            ncols,
            nnz: values_src.len(),
            row_ptr,
            col_idx,
            values,
            transpose: None,
        })
    }

    /// Validate and upload both `A` and its explicit CSR transpose `A^T` into Unified Memory so
    /// [`DeviceLinOp::apply_trans_device`] supports [`ConjTrans::Trans`] and
    /// [`ConjTrans::ConjTrans`] directly on GPU (for example, in `DeviceRandomizedSvd`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if the CSR structure is malformed,
    /// [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable, or [`MetalError`]
    /// if shader compilation or buffer allocation fails.
    pub fn from_raw_csr_with_transpose(
        nrows: usize,
        ncols: usize,
        row_ptr_src: &[u32],
        col_idx_src: &[u32],
        values_src: &[f64],
    ) -> Result<Self, MetalError> {
        let mut mat = Self::from_raw_csr(nrows, ncols, row_ptr_src, col_idx_src, values_src)?;
        let (t_ptrs, t_cols, t_vals) =
            transpose_raw_csr_u32(nrows, ncols, row_ptr_src, col_idx_src, values_src);
        let (row_ptr, col_idx, values) =
            Self::upload_csr_buffers(mat.ctx, &t_ptrs, &t_cols, &t_vals)?;

        mat.transpose = Some(MetalDsCsrTranspose {
            row_ptr,
            col_idx,
            values,
        });

        Ok(mat)
    }

    fn upload_csr_buffers(
        ctx: &MetalContext,
        row_ptr_src: &[u32],
        col_idx_src: &[u32],
        values_src: &[f64],
    ) -> Result<(SharedMetalBuffer, SharedMetalBuffer, SharedMetalBuffer), MetalError> {
        let mut row_ptr = ctx.alloc_shared::<u32>(row_ptr_src.len().max(1))?;
        row_ptr
            .as_mut_slice::<u32>(row_ptr_src.len())
            .copy_from_slice(row_ptr_src);

        let mut col_idx = ctx.alloc_shared::<u32>(col_idx_src.len().max(1))?;

        if !col_idx_src.is_empty() {
            col_idx
                .as_mut_slice::<u32>(col_idx_src.len())
                .copy_from_slice(col_idx_src);
        }

        let mut values = ctx.alloc_shared::<[f32; 2]>(values_src.len().max(1))?;

        if !values_src.is_empty() {
            let dst = values.as_mut_slice::<[f32; 2]>(values_src.len());

            for (d, &v) in dst.iter_mut().zip(values_src.iter()) {
                *d = f64_to_ds(v);
            }
        }

        Ok((row_ptr, col_idx, values))
    }

    /// Upload a `gemmstone-sparse` [`CompressedView<'_, f64, I>`] (CSR or CSC) into GPU `ds_float2`
    /// CSR buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if dimensions or `nnz` exceed `u32::MAX`, or
    /// [`MetalError`] if Metal is unavailable or allocation fails.
    #[cfg(feature = "sparse")]
    pub fn from_csr<I: SparseIndex>(mat: CompressedView<'_, f64, I>) -> Result<Self, MetalError> {
        let (ptrs, cols, vals) = compressed_to_raw_csr_u32(mat, false)?;
        Self::from_raw_csr(mat.nrows(), mat.ncols(), &ptrs, &cols, &vals)
    }

    /// Upload a [`CompressedView<'_, f64, I>`] together with its GPU transpose CSR so `NoTrans`,
    /// `Trans`, and `ConjTrans` all execute GPU-resident.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if dimensions or `nnz` exceed `u32::MAX`, or
    /// [`MetalError`] if Metal is unavailable or allocation fails.
    #[cfg(feature = "sparse")]
    pub fn from_csr_with_transpose<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
    ) -> Result<Self, MetalError> {
        let (ptrs, cols, vals) = compressed_to_raw_csr_u32(mat, false)?;
        Self::from_raw_csr_with_transpose(mat.nrows(), mat.ncols(), &ptrs, &cols, &vals)
    }

    /// Upload a symmetric [`CompressedView<'_, f64, I>`] (expanding single-triangle storage to
    /// full CSR when `expand_single_triangle` is `true`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if dimensions or `nnz` exceed `u32::MAX`, or
    /// [`MetalError`] if Metal is unavailable or allocation fails.
    #[cfg(feature = "sparse")]
    pub(crate) fn from_symmetric_csr<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
        expand_single_triangle: bool,
    ) -> Result<Self, MetalError> {
        let (ptrs, cols, vals) = compressed_to_raw_csr_u32(mat, expand_single_triangle)?;
        Self::from_raw_csr(mat.nrows(), mat.ncols(), &ptrs, &cols, &vals)
    }

    /// Dispatch `y = alpha * op(A) * x + beta * y` directly on `ds_float2` GPU buffers.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_spmv(
        &self,
        space: &MetalDsVectorSpace,
        out_rows: usize,
        in_cols: usize,
        row_ptr: &SharedMetalBuffer,
        col_idx: &SharedMetalBuffer,
        values: &SharedMetalBuffer,
        x: &SharedMetalBuffer,
        y: &mut SharedMetalBuffer,
        alpha: f64,
        beta: f64,
    ) -> Result<(), SolveError> {
        if out_rows == 0 {
            return Ok(());
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let [beta_hi, beta_lo] = f64_to_ds(beta);
        let params = CsrSpmvDsParams {
            n: out_rows as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
            beta_hi,
            beta_lo,
            _pad2: 0,
            _pad3: 0,
        };
        let flops = (2 * self.nnz) as u64;
        let bytes_moved = (self.nnz * (size_of::<u32>() + size_of::<[f32; 2]>())
            + (out_rows + 1) * size_of::<u32>()
            + (out_rows + in_cols) * size_of::<[f32; 2]>()) as u64;

        // SAFETY: CSR pattern was validated on upload for `(out_rows, in_cols)`; `x` and `y`
        // dimensions were checked by caller and `y` is exclusively borrowed.
        unsafe {
            space.run_1d(
                &self.kernels.csr_spmv_ds,
                &[
                    MetalBufferBinding::new(0, row_ptr),
                    MetalBufferBinding::new(1, col_idx),
                    MetalBufferBinding::new(2, values),
                    MetalBufferBinding::new(3, x),
                    MetalBufferBinding::new(4, y),
                ],
                &[MetalBytesBinding::from_pod(5, &params)],
                out_rows,
                "metal_csr_spmv_ds",
                flops,
                bytes_moved,
            )
        }
    }
}

type RawCsrF64 = (Vec<u32>, Vec<u32>, Vec<f64>);

fn transpose_raw_csr_u32(
    nrows: usize,
    ncols: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    values: &[f64],
) -> RawCsrF64 {
    let nnz = col_idx.len();
    let mut counts = vec![0u32; ncols];

    for &c in col_idx {
        counts[c as usize] += 1;
    }

    let mut t_ptrs = vec![0u32; ncols + 1];

    for c in 0..ncols {
        t_ptrs[c + 1] = t_ptrs[c] + counts[c];
    }

    let mut cursor = t_ptrs[..ncols].to_vec();
    let mut t_cols = vec![0u32; nnz];
    let mut t_vals = vec![0.0_f64; nnz];

    for r in 0..nrows {
        let s = row_ptr[r] as usize;
        let e = row_ptr[r + 1] as usize;

        for k in s..e {
            let c = col_idx[k] as usize;
            let dst = cursor[c] as usize;
            t_cols[dst] = r as u32;
            t_vals[dst] = values[k];
            cursor[c] += 1;
        }
    }

    (t_ptrs, t_cols, t_vals)
}

#[cfg(feature = "sparse")]
fn compressed_to_raw_csr_u32<I: SparseIndex>(
    mat: CompressedView<'_, f64, I>,
    expand_single_triangle: bool,
) -> Result<RawCsrF64, MetalError> {
    let nrows = mat.nrows();
    let ncols = mat.ncols();

    if nrows >= u32::MAX as usize || ncols >= u32::MAX as usize {
        return Err(MetalError::InvalidArgument {
            message: format!("matrix shape {nrows}x{ncols} exceeds u32::MAX"),
        });
    }

    if !expand_single_triangle && mat.major() == Major::Row {
        let nnz = mat.nnz();

        if nnz > u32::MAX as usize {
            return Err(MetalError::InvalidArgument {
                message: format!("matrix nnz {nnz} exceeds u32::MAX"),
            });
        }

        let ptrs: Vec<u32> = mat.ptrs().iter().map(|&p| p.to_usize() as u32).collect();
        let cols: Vec<u32> = mat.indices().iter().map(|&c| c.to_usize() as u32).collect();
        let vals = mat.values().to_vec();

        return Ok((ptrs, cols, vals));
    }

    let mut counts = vec![0usize; nrows];

    match mat.major() {
        Major::Row => {
            for r in 0..nrows {
                let (cols, _) = mat.lane(r);

                for &c_i in cols {
                    let c = c_i.to_usize();
                    counts[r] += 1;

                    if expand_single_triangle && c != r {
                        counts[c] += 1;
                    }
                }
            }
        }
        Major::Col => {
            for c in 0..ncols {
                let (rows, _) = mat.lane(c);

                for &r_i in rows {
                    let r = r_i.to_usize();
                    counts[r] += 1;

                    if expand_single_triangle && r != c {
                        counts[c] += 1;
                    }
                }
            }
        }
    }

    let total_nnz: usize = counts.iter().sum();

    if total_nnz > u32::MAX as usize {
        return Err(MetalError::InvalidArgument {
            message: format!("expanded matrix nnz {total_nnz} exceeds u32::MAX"),
        });
    }

    let mut ptrs = vec![0u32; nrows + 1];

    for r in 0..nrows {
        ptrs[r + 1] = ptrs[r] + counts[r] as u32;
    }

    let mut cursor = ptrs[..nrows].to_vec();
    let mut cols_out = vec![0u32; total_nnz];
    let mut vals_out = vec![0.0_f64; total_nnz];

    match mat.major() {
        Major::Row => {
            for r in 0..nrows {
                let (cols, vals) = mat.lane(r);

                for (&c_i, &v) in cols.iter().zip(vals) {
                    let c = c_i.to_usize();
                    let pos = cursor[r] as usize;
                    cols_out[pos] = c as u32;
                    vals_out[pos] = v;
                    cursor[r] += 1;

                    if expand_single_triangle && c != r {
                        let sym = cursor[c] as usize;
                        cols_out[sym] = r as u32;
                        vals_out[sym] = v;
                        cursor[c] += 1;
                    }
                }
            }
        }
        Major::Col => {
            for c in 0..ncols {
                let (rows, vals) = mat.lane(c);

                for (&r_i, &v) in rows.iter().zip(vals) {
                    let r = r_i.to_usize();
                    let pos = cursor[r] as usize;
                    cols_out[pos] = c as u32;
                    vals_out[pos] = v;
                    cursor[r] += 1;

                    if expand_single_triangle && r != c {
                        let sym = cursor[c] as usize;
                        cols_out[sym] = r as u32;
                        vals_out[sym] = v;
                        cursor[c] += 1;
                    }
                }
            }
        }
    }

    Ok((ptrs, cols_out, vals_out))
}

impl DeviceLinOp<f64, MetalDsVectorSpace> for MetalDsCsrMatrix {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    fn apply_device(
        &self,
        space: &MetalDsVectorSpace,
        x: &MetalDsDeviceVec,
        y: &mut MetalDsDeviceVec,
        accum: Accum,
        alpha: f64,
        _scratch: &mut MetalDsVectorScratch,
    ) -> Result<(), SolveError> {
        if x.len != self.ncols || y.len != self.nrows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: (y.len, x.len),
            });
        }

        if self.nrows == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            if accum == Accum::Replace {
                if space.dim == self.nrows {
                    space.zero(y)?;
                } else {
                    let n_u32 = self.nrows as u32;

                    // SAFETY: `y.buf` holds `self.nrows` `float2` pairs and is exclusive.
                    unsafe {
                        space.run_1d(
                            &self.kernels.vec_zero_ds,
                            &[MetalBufferBinding::new(0, &y.buf)],
                            &[MetalBytesBinding::from_pod(1, &n_u32)],
                            self.nrows,
                            "metal_vec_zero_ds",
                            0,
                            (self.nrows * size_of::<[f32; 2]>()) as u64,
                        )?;
                    }
                }
            }

            return Ok(());
        }

        let beta = match accum {
            Accum::Replace => 0.0,
            Accum::Add => 1.0,
        };

        self.dispatch_spmv(
            space,
            self.nrows,
            self.ncols,
            &self.row_ptr,
            &self.col_idx,
            &self.values,
            &x.buf,
            &mut y.buf,
            alpha,
            beta,
        )
    }

    fn apply_trans_device(
        &self,
        space: &MetalDsVectorSpace,
        trans: ConjTrans,
        x: &MetalDsDeviceVec,
        y: &mut MetalDsDeviceVec,
        accum: Accum,
        alpha: f64,
        scratch: &mut MetalDsVectorScratch,
    ) -> Result<(), SolveError> {
        match trans {
            ConjTrans::NoTrans => self.apply_device(space, x, y, accum, alpha, scratch),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                let Some(t) = &self.transpose else {
                    return Err(SolveError::UnsupportedOperation);
                };

                if x.len != self.nrows || y.len != self.ncols {
                    return Err(SolveError::DimensionMismatch {
                        expected: (self.ncols, self.nrows),
                        actual: (y.len, x.len),
                    });
                }

                if self.ncols == 0 {
                    return Ok(());
                }

                if alpha == 0.0 {
                    if accum == Accum::Replace {
                        let n_u32 = self.ncols as u32;

                        // SAFETY: `y.buf` holds `self.ncols` `float2` pairs and is exclusive.
                        unsafe {
                            space.run_1d(
                                &self.kernels.vec_zero_ds,
                                &[MetalBufferBinding::new(0, &y.buf)],
                                &[MetalBytesBinding::from_pod(1, &n_u32)],
                                self.ncols,
                                "metal_vec_zero_ds",
                                0,
                                (self.ncols * size_of::<[f32; 2]>()) as u64,
                            )?;
                        }
                    }

                    return Ok(());
                }

                let beta = match accum {
                    Accum::Replace => 0.0,
                    Accum::Add => 1.0,
                };

                self.dispatch_spmv(
                    space, self.ncols, self.nrows, &t.row_ptr, &t.col_idx, &t.values, &x.buf,
                    &mut y.buf, alpha, beta,
                )
            }
        }
    }

    fn apply_and_dot_device(
        &self,
        space: &MetalDsVectorSpace,
        x: &MetalDsDeviceVec,
        y: &mut MetalDsDeviceVec,
        scratch: &mut MetalDsVectorScratch,
    ) -> Result<f64, SolveError> {
        if self.nrows != self.ncols
            || space.dim != self.nrows
            || x.len != self.nrows
            || y.len != self.nrows
        {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: (y.len, x.len),
            });
        }

        let n = self.nrows;

        if n == 0 {
            return Ok(0.0);
        }

        space.ensure_scratch(scratch)?;
        let tg_spmv = self.kernels.csr_spmv_ds.recommended_1d_threadgroup(n);
        let tg_dot = scratch.tg_dot;
        let num_groups = n.div_ceil(tg_dot);
        let smem_bytes = (tg_dot * size_of::<[f32; 2]>()).next_multiple_of(16);

        let spmv_params = CsrSpmvDsParams {
            n: n as u32,
            _pad: 0,
            alpha_hi: 1.0,
            alpha_lo: 0.0,
            beta_hi: 0.0,
            beta_lo: 0.0,
            _pad2: 0,
            _pad3: 0,
        };
        let n_u32 = n as u32;

        let spmv_bufs = [
            MetalBufferBinding::new(0, &self.row_ptr),
            MetalBufferBinding::new(1, &self.col_idx),
            MetalBufferBinding::new(2, &self.values),
            MetalBufferBinding::new(3, &x.buf),
            MetalBufferBinding::new(4, &y.buf),
        ];
        let dot_bufs = [
            MetalBufferBinding::new(0, &x.buf),
            MetalBufferBinding::new(1, &y.buf),
            MetalBufferBinding::new(2, &scratch.partials),
        ];
        let spmv_bytes = [MetalBytesBinding::from_pod(5, &spmv_params)];
        let dot_bytes = [MetalBytesBinding::from_pod(3, &n_u32)];
        let tg_mem = [(0usize, smem_bytes)];

        let flops = (2 * self.nnz + 2 * n) as u64;
        let bytes_moved = (self.nnz * (size_of::<u32>() + size_of::<[f32; 2]>())
            + (n + 1) * size_of::<u32>()
            + 3 * n * size_of::<[f32; 2]>()) as u64;

        // SAFETY: CSR pattern was validated on upload; single command buffer runs `csr_spmv_ds`
        // followed by a memory-barriered `vec_dot_reduce_ds`.
        unsafe {
            space.run_batch(
                &[
                    MetalDispatchSpec {
                        pipeline: &self.kernels.csr_spmv_ds,
                        buffers: &spmv_bufs,
                        bytes: &spmv_bytes,
                        threadgroup_mem: &[],
                        dispatch_by_threadgroups: false,
                        grid: MtlSize::new_1d(n),
                        threadgroup: MtlSize::new_1d(tg_spmv),
                        memory_barrier: false,
                    },
                    MetalDispatchSpec {
                        pipeline: &self.kernels.vec_dot_reduce_ds,
                        buffers: &dot_bufs,
                        bytes: &dot_bytes,
                        threadgroup_mem: &tg_mem,
                        dispatch_by_threadgroups: true,
                        grid: MtlSize::new_1d(num_groups),
                        threadgroup: MtlSize::new_1d(tg_dot),
                        memory_barrier: true,
                    },
                ],
                "metal_csr_spmv_dot_ds",
                flops,
                bytes_moved,
            )?;
        }

        Ok(MetalDsVectorSpace::sum_ds_partials(
            scratch.partials.as_slice::<[f32; 2]>(num_groups),
        ))
    }
}

/// GPU-resident ~48-bit double-single (`ds_float2`) diagonal Jacobi preconditioner for
/// [`MetalDsVectorSpace`].
pub struct MetalDsJacobiPreconditioner {
    kernels: &'static MetalVectorKernels,
    dim: usize,
    inv_diag: SharedMetalBuffer,
}

impl MetalDsJacobiPreconditioner {
    /// Upload reciprocal diagonal weights `inv_diag` (`len == dim`) as `ds_float2` in Unified
    /// Memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable, or
    /// [`MetalError`] if shader compilation or buffer allocation fails.
    pub fn from_inv_diag(inv_diag: &[f64]) -> Result<Self, MetalError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalVectorKernels::global()?;
        let dim = inv_diag.len();
        let mut buf = ctx.alloc_shared::<[f32; 2]>(dim.max(1))?;

        if dim > 0 {
            let dst = buf.as_mut_slice::<[f32; 2]>(dim);

            for (d, &v) in dst.iter_mut().zip(inv_diag.iter()) {
                *d = f64_to_ds(v);
            }
        }

        Ok(Self {
            kernels,
            dim,
            inv_diag: buf,
        })
    }
}

impl DevicePreconditioner<f64, MetalDsVectorSpace> for MetalDsJacobiPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_device(
        &self,
        space: &MetalDsVectorSpace,
        r: &MetalDsDeviceVec,
        z: &mut MetalDsDeviceVec,
        _scratch: &mut MetalDsVectorScratch,
    ) -> Result<(), SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;

        // SAFETY: `inv_diag`, `r`, `z` hold `self.dim` `float2` pairs; `z` is exclusive.
        unsafe {
            space.run_1d(
                &self.kernels.vec_diag_precond_ds,
                &[
                    MetalBufferBinding::new(0, &self.inv_diag),
                    MetalBufferBinding::new(1, &r.buf),
                    MetalBufferBinding::new(2, &z.buf),
                ],
                &[MetalBytesBinding::from_pod(3, &n_u32)],
                self.dim,
                "metal_jacobi_ds",
                self.dim as u64,
                (3 * self.dim * size_of::<[f32; 2]>()) as u64,
            )
        }
    }

    fn apply_and_dot_device(
        &self,
        space: &MetalDsVectorSpace,
        r: &MetalDsDeviceVec,
        z: &mut MetalDsDeviceVec,
        scratch: &mut MetalDsVectorScratch,
    ) -> Result<f64, SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(0.0);
        }

        space.ensure_scratch(scratch)?;
        let n_u32 = self.dim as u32;
        let tg_diag = self
            .kernels
            .vec_diag_precond_ds
            .recommended_1d_threadgroup(self.dim);
        let tg_dot = scratch.tg_dot;
        let num_groups = self.dim.div_ceil(tg_dot);
        let smem_bytes = (tg_dot * size_of::<[f32; 2]>()).next_multiple_of(16);

        let diag_bufs = [
            MetalBufferBinding::new(0, &self.inv_diag),
            MetalBufferBinding::new(1, &r.buf),
            MetalBufferBinding::new(2, &z.buf),
        ];
        let dot_bufs = [
            MetalBufferBinding::new(0, &r.buf),
            MetalBufferBinding::new(1, &z.buf),
            MetalBufferBinding::new(2, &scratch.partials),
        ];
        let bytes = [MetalBytesBinding::from_pod(3, &n_u32)];
        let tg_mem = [(0usize, smem_bytes)];

        // SAFETY: Single command buffer executes `vec_diag_precond_ds` then barriered `vec_dot_reduce_ds`.
        unsafe {
            space.run_batch(
                &[
                    MetalDispatchSpec {
                        pipeline: &self.kernels.vec_diag_precond_ds,
                        buffers: &diag_bufs,
                        bytes: &bytes,
                        threadgroup_mem: &[],
                        dispatch_by_threadgroups: false,
                        grid: MtlSize::new_1d(self.dim),
                        threadgroup: MtlSize::new_1d(tg_diag),
                        memory_barrier: false,
                    },
                    MetalDispatchSpec {
                        pipeline: &self.kernels.vec_dot_reduce_ds,
                        buffers: &dot_bufs,
                        bytes: &bytes,
                        threadgroup_mem: &tg_mem,
                        dispatch_by_threadgroups: true,
                        grid: MtlSize::new_1d(num_groups),
                        threadgroup: MtlSize::new_1d(tg_dot),
                        memory_barrier: true,
                    },
                ],
                "metal_jacobi_dot_ds",
                (3 * self.dim) as u64,
                (4 * self.dim * size_of::<[f32; 2]>()) as u64,
            )?;
        }

        Ok(MetalDsVectorSpace::sum_ds_partials(
            scratch.partials.as_slice::<[f32; 2]>(num_groups),
        ))
    }
}

// ================================================================================================
// 3. GPU-Resident Metal AMG Preconditioner Adapters (`FP32` and `ds_float2`)
// ================================================================================================

/// Device-resident `FP32` adapter wrapping [`MetalAmgPreconditioner`] for [`MetalVectorSpace`],
/// executing fine/intermediate AMG V-cycle levels directly on GPU buffers with zero fine-grid host
/// vector copies.
#[cfg(feature = "sparse")]
pub struct MetalDeviceAmgPreconditioner {
    dim: usize,
    amg: RefCell<MetalAmgPreconditioner>,
}

#[cfg(feature = "sparse")]
impl MetalDeviceAmgPreconditioner {
    /// Wrap a built [`MetalAmgPreconditioner`] for use with [`MetalVectorSpace`].
    #[inline]
    pub fn new(amg: MetalAmgPreconditioner) -> Self {
        let dim = amg.dim();

        Self {
            dim,
            amg: RefCell::new(amg),
        }
    }

    /// Borrow the inner [`MetalAmgPreconditioner`] via [`RefCell`].
    #[inline]
    pub fn inner(&self) -> std::cell::Ref<'_, MetalAmgPreconditioner> {
        self.amg.borrow()
    }

    /// Unwrap and return the inner [`MetalAmgPreconditioner`].
    #[inline]
    pub fn into_inner(self) -> MetalAmgPreconditioner {
        self.amg.into_inner()
    }
}

#[cfg(feature = "sparse")]
impl DevicePreconditioner<f32, MetalVectorSpace> for MetalDeviceAmgPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_device(
        &self,
        space: &MetalVectorSpace,
        r: &MetalDeviceVec,
        z: &mut MetalDeviceVec,
        _scratch: &mut MetalVectorScratch,
    ) -> Result<(), SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(());
        }

        let mut amg = self
            .amg
            .try_borrow_mut()
            .map_err(|_| SolveError::UnsupportedOperation)?;

        if amg.try_apply_buffers(&r.buf, &mut z.buf, Executor::Seq)? {
            return Ok(());
        }

        // Seamless CPU fallback when GPU AMG levels were not uploaded.
        amg.try_apply(r.as_slice(), z.as_mut_slice())
    }
}

/// Device-resident equilibrated `ds_float2` ↔ `FP32` AMG V-cycle preconditioner for
/// [`MetalDsVectorSpace`], bridging `ds_float2` Krylov vectors into the `FP32` Metal AMG hierarchy
/// entirely on GPU via exact power-of-two equilibration with zero fine-grid host vector copies.
#[cfg(feature = "sparse")]
pub struct MetalDsAmgPreconditioner {
    ctx: &'static MetalContext,
    kernels: &'static MetalVectorKernels,
    dim: usize,
    inv_sqrt_ds: SharedMetalBuffer,
    inv_sqrt_max: f64,
    r_f32: RefCell<SharedMetalBuffer>,
    z_f32: RefCell<SharedMetalBuffer>,
    amg: RefCell<MetalAmgPreconditioner>,
}

#[cfg(feature = "sparse")]
impl MetalDsAmgPreconditioner {
    /// Construct a GPU-resident [`MetalDsAmgPreconditioner`] from a [`MetalAmgPreconditioner`]
    /// built on the equilibrated `FP32` matrix `D^{-1/2} A D^{-1/2}` together with `inv_sqrt`
    /// (`D^{-1/2}`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `inv_sqrt.len() != amg.dim()`,
    /// [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable, or [`MetalError`]
    /// if shader compilation or shared buffer allocation fails.
    pub fn new(amg: MetalAmgPreconditioner, inv_sqrt: &[f64]) -> Result<Self, MetalError> {
        let dim = amg.dim();

        if inv_sqrt.len() != dim {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "MetalDsAmgPreconditioner inv_sqrt length {} != AMG dim {}",
                    inv_sqrt.len(),
                    dim
                ),
            });
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalVectorKernels::global()?;
        let (inv_sqrt_ds, inv_sqrt_max, r_f32, z_f32) = upload_equil_buffers(ctx, inv_sqrt)?;

        Ok(Self {
            ctx,
            kernels,
            dim,
            inv_sqrt_ds,
            inv_sqrt_max,
            r_f32: RefCell::new(r_f32),
            z_f32: RefCell::new(z_f32),
            amg: RefCell::new(amg),
        })
    }

    /// Borrow the inner [`MetalAmgPreconditioner`] via [`RefCell`].
    #[inline]
    pub fn inner(&self) -> std::cell::Ref<'_, MetalAmgPreconditioner> {
        self.amg.borrow()
    }

    /// Unwrap and return the inner [`MetalAmgPreconditioner`].
    #[inline]
    pub fn into_inner(self) -> MetalAmgPreconditioner {
        self.amg.into_inner()
    }
}

#[cfg(feature = "sparse")]
pub(crate) fn upload_equil_buffers(
    ctx: &MetalContext,
    inv_sqrt: &[f64],
) -> Result<(SharedMetalBuffer, f64, SharedMetalBuffer, SharedMetalBuffer), MetalError> {
    let dim = inv_sqrt.len();
    let mut inv_sqrt_ds = ctx.alloc_shared::<[f32; 2]>(dim.max(1))?;
    let mut inv_sqrt_max = 0.0_f64;

    if dim > 0 {
        let dst = inv_sqrt_ds.as_mut_slice::<[f32; 2]>(dim);

        for (d, &s) in dst.iter_mut().zip(inv_sqrt.iter()) {
            *d = f64_to_ds(s);
            let a = s.abs();

            if a.is_finite() && a > inv_sqrt_max {
                inv_sqrt_max = a;
            }
        }
    }

    let r_f32 = ctx.alloc_shared::<f32>(dim.max(1))?;
    let z_f32 = ctx.alloc_shared::<f32>(dim.max(1))?;

    Ok((inv_sqrt_ds, inv_sqrt_max.max(1e-30), r_f32, z_f32))
}

/// Apply an equilibrated `FP32` [`MetalAmgPreconditioner`] directly to `ds_float2` GPU buffers
/// with exact power-of-two scaling and zero fine-grid host vector copies.
#[cfg(feature = "sparse")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_ds_amg_buffers(
    _ctx: &'static MetalContext,
    kernels: &'static MetalVectorKernels,
    space: &MetalDsVectorSpace,
    amg: &mut MetalAmgPreconditioner,
    inv_sqrt_ds: &SharedMetalBuffer,
    inv_sqrt_max: f64,
    r_f32: &mut SharedMetalBuffer,
    z_f32: &mut SharedMetalBuffer,
    r: &MetalDsDeviceVec,
    z: &mut MetalDsDeviceVec,
    scratch: &mut MetalDsVectorScratch,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let dim = amg.dim();

    if dim == 0 {
        return Ok(());
    }

    let r_norm = space.norm2(r, scratch)?;

    if !r_norm.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if r_norm == 0.0 {
        return space.zero(z);
    }

    // Power-of-two scaling preserves every FP32 mantissa bit while keeping values in normal range.
    let scale = exact_pow2_scale(r_norm * inv_sqrt_max);
    let inv_scale_f32 = (1.0 / scale) as f32;

    if !inv_scale_f32.is_finite() || inv_scale_f32 == 0.0 {
        return Err(SolveError::OutOfRange);
    }

    let equil_params = VecScaleF32Params {
        n: dim as u32,
        alpha: inv_scale_f32,
        _pad0: 0,
        _pad1: 0,
    };

    // SAFETY: `r`, `inv_sqrt_ds`, and `r_f32` hold `dim` elements; `r_f32` is exclusive.
    unsafe {
        space.run_1d(
            &kernels.vec_ds_equil_to_f32,
            &[
                MetalBufferBinding::new(0, &r.buf),
                MetalBufferBinding::new(1, inv_sqrt_ds),
                MetalBufferBinding::new(2, r_f32),
            ],
            &[MetalBytesBinding::from_pod(3, &equil_params)],
            dim,
            "metal_ds_equil_to_f32",
            (2 * dim) as u64,
            (dim * (2 * size_of::<[f32; 2]>() + size_of::<f32>())) as u64,
        )?;
    }

    if !amg.try_apply_buffers(r_f32, z_f32, exec)? {
        amg.try_apply_with_exec(
            r_f32.as_slice::<f32>(dim),
            z_f32.as_mut_slice::<f32>(dim),
            exec,
        )?;
    }

    let [scale_hi, scale_lo] = f64_to_ds(scale);
    let unequil_params = VecScaleDsParams {
        n: dim as u32,
        _pad: 0,
        alpha_hi: scale_hi,
        alpha_lo: scale_lo,
    };

    // SAFETY: `z_f32`, `inv_sqrt_ds`, and `z` hold `dim` elements; `z` is exclusive.
    unsafe {
        space.run_1d(
            &kernels.vec_f32_unequil_to_ds,
            &[
                MetalBufferBinding::new(0, z_f32),
                MetalBufferBinding::new(1, inv_sqrt_ds),
                MetalBufferBinding::new(2, &z.buf),
            ],
            &[MetalBytesBinding::from_pod(3, &unequil_params)],
            dim,
            "metal_f32_unequil_to_ds",
            (2 * dim) as u64,
            (dim * (2 * size_of::<[f32; 2]>() + size_of::<f32>())) as u64,
        )
    }
}

#[cfg(feature = "sparse")]
impl DevicePreconditioner<f64, MetalDsVectorSpace> for MetalDsAmgPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_device(
        &self,
        space: &MetalDsVectorSpace,
        r: &MetalDsDeviceVec,
        z: &mut MetalDsDeviceVec,
        scratch: &mut MetalDsVectorScratch,
    ) -> Result<(), SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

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

        apply_ds_amg_buffers(
            self.ctx,
            self.kernels,
            space,
            &mut amg,
            &self.inv_sqrt_ds,
            self.inv_sqrt_max,
            &mut r_f32,
            &mut z_f32,
            r,
            z,
            scratch,
            Executor::Seq,
        )
    }
}
