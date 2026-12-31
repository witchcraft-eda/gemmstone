//! Pre-encoded `MTLIndirectCommandBuffer` Chebyshev / damped-Jacobi iterative CSR smoother
//! ([`MetalChebyshevSmootherGraph`]) powered by [`MetalComputeGraph::execute_repeat`].
//!
//! Binds all uniform [`SmoothParams`] from a `256`-byte-aligned Unified-Memory buffer (no inline
//! `setBytes`), allowing Apple Silicon Metal to encode the two-step symmetric smoothing cycle
//! directly into a hardware `MTLIndirectCommandBuffer` and replay `sweeps` consecutive cycles
//! inside a **single** `MTLCommandBuffer` and **single** compute encoder with zero mid-loop CPU
//! submits.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::Arc;

use cauldrun_core::{ComputeDispatchReceipt, JobPriority};
use cauldrun_metal::{
    MetalBufferBinding, MetalComputeGraph, MetalContext, MetalDispatchSpec, MetalError,
    MetalQueueKind, MtlSize, SharedMetalBuffer,
};
use cauldrun_scheduler::RooflineRecorder;

use super::{MetalCoreKernels, SmoothParams, validate_csr_u32};
use crate::telemetry::{record_gpu_receipt, resolve_queue_kind};

/// Constant-buffer offset stride in bytes (`256` satisfies Metal's strictest alignment under
/// `MTL_DEBUG_LAYER=1`).
const SMOOTHER_PARAM_STRIDE: usize = 256;

/// Heap-pinned UMA buffers referenced by the compiled [`MetalComputeGraph`].
struct SmootherBuffers {
    row_ptr: SharedMetalBuffer,
    col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
    inv_diag: SharedMetalBuffer,
    rhs: SharedMetalBuffer,
    x_a: SharedMetalBuffer,
    x_b: SharedMetalBuffer,
    params: SharedMetalBuffer,
}

/// Self-contained compiled ICB smoother graph.
///
/// Field declaration order is safety-critical: `graph` drops strictly BEFORE `_pass_bindings`,
/// which drops strictly BEFORE `_buffers`.
struct SmootherIcbState {
    graph: MetalComputeGraph<'static>,
    _pass_bindings: Box<[[MetalBufferBinding<'static>; 8]; 2]>,
    _buffers: Box<SmootherBuffers>,
    rhs_ptr: *mut f32,
    x_a_ptr: *mut f32,
}

// SAFETY: `SmootherIcbState` owns all referenced UMA buffers exclusively, synchronizes every GPU
// replay under `&mut self`, and never aliases raw UMA pointers across threads.
unsafe impl Send for SmootherIcbState {}

/// Reusable hardware-ICB two-step Chebyshev / damped-Jacobi iterative CSR smoother executing
/// `sweeps` consecutive cycles (`2 * sweeps` smoothing steps) inside a single `MTLCommandBuffer`
/// via [`MetalComputeGraph::execute_repeat`].
pub struct MetalChebyshevSmootherGraph {
    n: usize,
    nnz: usize,
    omega_0: f32,
    omega_1: f32,
    priority: Option<JobPriority>,
    roofline: Option<Arc<RooflineRecorder>>,
    state: SmootherIcbState,
}

impl std::fmt::Debug for MetalChebyshevSmootherGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalChebyshevSmootherGraph")
            .field("n", &self.n)
            .field("nnz", &self.nnz)
            .field("omega_0", &self.omega_0)
            .field("omega_1", &self.omega_1)
            .field("priority", &self.priority)
            .field("uses_icb", &self.uses_indirect_command_buffer())
            .finish()
    }
}

fn write_smooth_param(dst: &mut [u8], slot: usize, param: &SmoothParams) {
    let off = slot * SMOOTHER_PARAM_STRIDE;
    let size = std::mem::size_of::<SmoothParams>();

    // SAFETY: `SmoothParams: MetalPod` is `#[repr(C)]` plain old data with zero uninitialized padding.
    let src =
        unsafe { std::slice::from_raw_parts((param as *const SmoothParams).cast::<u8>(), size) };
    dst[off..off + size].copy_from_slice(src);
}

impl MetalChebyshevSmootherGraph {
    /// Validate a square `n × n` `u32` CSR matrix and compile a 2-pass ping-pong smoothing cycle
    /// `(omega_0, omega_1)` into a replayable [`MetalComputeGraph`] (`MTLIndirectCommandBuffer`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `n == 0`, CSR arrays fail validation,
    /// `inv_diag.len() != n`, or weights are non-finite; [`MetalError::Unavailable`] if Metal or
    /// Unified Memory is unavailable; or [`MetalError`] on shader compile/buffer allocation failure.
    pub fn compile(
        row_ptr_src: &[u32],
        col_idx_src: &[u32],
        values_src: &[f32],
        inv_diag_src: &[f32],
        omega_0: f32,
        omega_1: f32,
    ) -> Result<Self, MetalError> {
        let n = inv_diag_src.len();

        if n == 0 || !omega_0.is_finite() || !omega_1.is_finite() {
            return Err(MetalError::InvalidArgument {
                message: "MetalChebyshevSmootherGraph requires n > 0 and finite omega weights"
                    .into(),
            });
        }

        validate_csr_u32(n, row_ptr_src, col_idx_src, values_src.len())?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalCoreKernels::global()?;
        let nnz = values_src.len();

        let mut row_ptr = ctx.alloc_shared::<u32>(row_ptr_src.len())?;
        row_ptr
            .as_mut_slice::<u32>(row_ptr_src.len())
            .copy_from_slice(row_ptr_src);

        let mut col_idx = ctx.alloc_shared::<u32>(nnz.max(1))?;

        if nnz > 0 {
            col_idx
                .as_mut_slice::<u32>(nnz)
                .copy_from_slice(col_idx_src);
        }

        let mut values = ctx.alloc_shared::<f32>(nnz.max(1))?;

        if nnz > 0 {
            values.as_mut_slice::<f32>(nnz).copy_from_slice(values_src);
        }

        let mut inv_diag = ctx.alloc_shared::<f32>(n)?;
        inv_diag
            .as_mut_slice::<f32>(n)
            .copy_from_slice(inv_diag_src);

        let mut rhs = ctx.alloc_shared::<f32>(n)?;
        rhs.as_mut_slice::<f32>(n).fill(0.0);

        let mut x_a = ctx.alloc_shared::<f32>(n)?;
        x_a.as_mut_slice::<f32>(n).fill(0.0);

        let mut x_b = ctx.alloc_shared::<f32>(n)?;
        x_b.as_mut_slice::<f32>(n).fill(0.0);

        let params_len = 2 * SMOOTHER_PARAM_STRIDE;
        let mut params = ctx.alloc_shared_bytes(params_len)?;
        {
            let p_bytes = params.as_mut_slice::<u8>(params_len);
            p_bytes.fill(0);
            write_smooth_param(
                p_bytes,
                0,
                &SmoothParams {
                    n: n as u32,
                    omega: omega_0,
                    _pad0: 0,
                    _pad1: 0,
                },
            );
            write_smooth_param(
                p_bytes,
                1,
                &SmoothParams {
                    n: n as u32,
                    omega: omega_1,
                    _pad0: 0,
                    _pad1: 0,
                },
            );
        }

        let mut buffers = Box::new(SmootherBuffers {
            row_ptr,
            col_idx,
            values,
            inv_diag,
            rhs,
            x_a,
            x_b,
            params,
        });

        let rhs_ptr = buffers.rhs.as_mut_ptr().cast::<f32>();
        let x_a_ptr = buffers.x_a.as_mut_ptr().cast::<f32>();

        // SAFETY: `buffers` is heap-pinned inside `Box` and stored in `SmootherIcbState` AFTER
        // `graph` and `_pass_bindings`, guaranteeing buffer lifetimes outlive the graph.
        let bufs_ref: &'static SmootherBuffers = unsafe { &*(&*buffers as *const SmootherBuffers) };

        let pass_bindings = Box::new([
            [
                MetalBufferBinding::new(0, &bufs_ref.row_ptr),
                MetalBufferBinding::new(1, &bufs_ref.col_idx),
                MetalBufferBinding::new(2, &bufs_ref.values),
                MetalBufferBinding::new(3, &bufs_ref.inv_diag),
                MetalBufferBinding::new(4, &bufs_ref.rhs),
                MetalBufferBinding::new(5, &bufs_ref.x_a),
                MetalBufferBinding::new(6, &bufs_ref.x_b),
                MetalBufferBinding::with_offset(7, &bufs_ref.params, 0),
            ],
            [
                MetalBufferBinding::new(0, &bufs_ref.row_ptr),
                MetalBufferBinding::new(1, &bufs_ref.col_idx),
                MetalBufferBinding::new(2, &bufs_ref.values),
                MetalBufferBinding::new(3, &bufs_ref.inv_diag),
                MetalBufferBinding::new(4, &bufs_ref.rhs),
                MetalBufferBinding::new(5, &bufs_ref.x_b),
                MetalBufferBinding::new(6, &bufs_ref.x_a),
                MetalBufferBinding::with_offset(7, &bufs_ref.params, SMOOTHER_PARAM_STRIDE),
            ],
        ]);

        // SAFETY: `pass_bindings` is heap-pinned inside `Box` and stored AFTER `graph`.
        let bindings_ref: &'static [[MetalBufferBinding<'static>; 8]; 2] =
            unsafe { &*(&*pass_bindings as *const [[MetalBufferBinding<'static>; 8]; 2]) };

        let pipe = &kernels.jacobi_chebyshev_smooth_f32;
        let tg = pipe.recommended_1d_threadgroup(n);
        let grid_tgs = n.div_ceil(tg);

        let specs = [
            MetalDispatchSpec {
                pipeline: pipe,
                buffers: &bindings_ref[0],
                bytes: &[],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(grid_tgs),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: false,
            },
            MetalDispatchSpec {
                pipeline: pipe,
                buffers: &bindings_ref[1],
                bytes: &[],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(grid_tgs),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: true,
            },
        ];

        // SAFETY: CSR indices were validated by `validate_csr_u32`, `params` holds valid
        // `SmoothParams` at both 256-byte-aligned slots, pass 0 writes `x_b` from `x_a`, and pass
        // 1 inserts a buffer memory barrier before writing `x_a` from `x_b`.
        let graph = unsafe { MetalComputeGraph::new(ctx, &specs)? };

        Ok(Self {
            n,
            nnz,
            omega_0,
            omega_1,
            priority: None,
            roofline: None,
            state: SmootherIcbState {
                graph,
                _pass_bindings: pass_bindings,
                _buffers: buffers,
                rhs_ptr,
                x_a_ptr,
            },
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Number of stored structural nonzeros.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.nnz
    }

    /// Return `true` when this smoother replays through a hardware `MTLIndirectCommandBuffer`.
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.state.graph.uses_indirect_command_buffer()
    }

    /// Configure explicit scheduler [`JobPriority`] routing (`Interactive` vs `Batch`) onto the
    /// dedicated Metal hardware command queue.
    #[must_use]
    #[inline]
    pub const fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = Some(priority);
        self
    }

    /// Update or clear the explicit [`JobPriority`] override (`None` follows ambient scheduler
    /// priority).
    #[inline]
    pub fn set_priority(&mut self, priority: Option<JobPriority>) {
        self.priority = priority;
    }

    /// Effective [`MetalQueueKind`] targeted by this smoother.
    #[inline]
    pub fn queue_kind(&self) -> MetalQueueKind {
        resolve_queue_kind(self.priority)
    }

    /// Attach a [`RooflineRecorder`] to receive zero-allocation hardware GPU timing samples from
    /// every [`Self::smooth_repeat`] execution.
    #[must_use]
    #[inline]
    pub fn with_roofline_recorder(mut self, recorder: Arc<RooflineRecorder>) -> Self {
        self.roofline = Some(recorder);
        self
    }

    /// Update or clear the attached [`RooflineRecorder`].
    #[inline]
    pub fn set_roofline_recorder(&mut self, recorder: Option<Arc<RooflineRecorder>>) {
        self.roofline = recorder;
    }

    /// Execute `sweeps` consecutive 2-step Chebyshev/Jacobi cycles (`2 * sweeps` smoothing steps
    /// total) inside a **single** `MTLCommandBuffer` via [`MetalComputeGraph::execute_repeat`],
    /// returning the hardware GPU timing [`ComputeDispatchReceipt`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `rhs.len() != self.dim()` or
    /// `x_in_out.len() != self.dim()`, or [`MetalError`] on GPU execution failure.
    pub fn smooth_repeat(
        &mut self,
        rhs: &[f32],
        x_in_out: &mut [f32],
        sweeps: usize,
    ) -> Result<ComputeDispatchReceipt, MetalError> {
        if rhs.len() != self.n || x_in_out.len() != self.n {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "MetalChebyshevSmootherGraph length mismatch: expected {}, got rhs={}, x={}",
                    self.n,
                    rhs.len(),
                    x_in_out.len()
                ),
            });
        }

        if sweeps == 0 {
            return Ok(ComputeDispatchReceipt::default());
        }

        // SAFETY: `&mut self` guarantees GPU is idle; `rhs_ptr` and `x_a_ptr` point to live UMA
        // allocations of length `self.n`.
        unsafe {
            std::slice::from_raw_parts_mut(self.state.rhs_ptr, self.n).copy_from_slice(rhs);
            std::slice::from_raw_parts_mut(self.state.x_a_ptr, self.n).copy_from_slice(x_in_out);
        }

        let receipt = match self.priority {
            Some(prio) => self
                .state
                .graph
                .execute_repeat_with_priority(sweeps, prio)?,
            None => self.state.graph.execute_repeat(sweeps)?,
        };

        // SAFETY: Synchronous command-buffer completion finished above; `x_a_ptr` holds `self.n` floats.
        unsafe {
            x_in_out.copy_from_slice(std::slice::from_raw_parts(self.state.x_a_ptr, self.n));
        }

        let steps = (sweeps as u64).saturating_mul(2);
        let flops_per_step = (self.nnz as u64)
            .saturating_mul(2)
            .saturating_add((self.n as u64).saturating_mul(3));
        let bytes_per_step = (self.nnz as u64)
            .saturating_mul(8)
            .saturating_add((self.n as u64).saturating_mul(24));

        let core_receipt = record_gpu_receipt(
            self.roofline.as_deref(),
            "metal_chebyshev_smooth_icb_repeat",
            flops_per_step.saturating_mul(steps),
            bytes_per_step.saturating_mul(steps),
            receipt,
        );

        Ok(core_receipt)
    }
}
