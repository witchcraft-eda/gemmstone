//! Unified-Memory Metal GPU execution engine for [`BatchRefactorTape`] supporting both
//! single-precision (`Fp32`) and ~`48`-bit double-single (`DoubleSingle`, `ds_float2`)
//! lockstep SoA batched sparse LU refactorization and triangular solves, with transparent CPU
//! fallback when Metal is unavailable or disabled.
#![deny(unsafe_op_in_unsafe_fn)]
use std::sync::{Arc, OnceLock};

use gemmstone_core::SolveError;
use gemmstone_sparse::{BatchRefactorTape, TapeDivOp, TapeFmaOp, TapeTriOp};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MetalPod, MtlSize, SharedMetalArena, SharedMetalBuffer, ds_to_f64,
    f64_to_ds,
};

// Local transparent newtypes satisfy the orphan rule for `cauldrun_metal::MetalPod` while
// preserving the exact `#[repr(C)]` MSL ABI layout of `gemmstone_sparse` tape ops.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct PodTapeDivOp(#[allow(dead_code)] TapeDivOp);

#[repr(transparent)]
#[derive(Clone, Copy)]
struct PodTapeFmaOp(#[allow(dead_code)] TapeFmaOp);

#[repr(transparent)]
#[derive(Clone, Copy)]
struct PodTapeTriOp(#[allow(dead_code)] TapeTriOp);

// SAFETY: `TapeDivOp`, `TapeFmaOp`, and `TapeTriOp` are `#[repr(C)]` structs containing only `u32`
// fields with no padding and all bit patterns valid. Verify exact sizes against the MSL ABI.
const _: () = assert!(std::mem::size_of::<PodTapeDivOp>() == 2 * std::mem::size_of::<u32>());
const _: () = assert!(std::mem::size_of::<PodTapeFmaOp>() == 3 * std::mem::size_of::<u32>());
const _: () = assert!(std::mem::size_of::<PodTapeTriOp>() == 3 * std::mem::size_of::<u32>());
unsafe impl MetalPod for PodTapeDivOp {}
unsafe impl MetalPod for PodTapeFmaOp {}
unsafe impl MetalPod for PodTapeTriOp {}

#[inline]
fn pod_div_ops(ops: &[TapeDivOp]) -> &[PodTapeDivOp] {
    // SAFETY: `PodTapeDivOp` is `#[repr(transparent)]` over `TapeDivOp`.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<PodTapeDivOp>(), ops.len()) }
}

#[inline]
fn pod_fma_ops(ops: &[TapeFmaOp]) -> &[PodTapeFmaOp] {
    // SAFETY: `PodTapeFmaOp` is `#[repr(transparent)]` over `TapeFmaOp`.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<PodTapeFmaOp>(), ops.len()) }
}

#[inline]
fn pod_tri_ops(ops: &[TapeTriOp]) -> &[PodTapeTriOp] {
    // SAFETY: `PodTapeTriOp` is `#[repr(transparent)]` over `TapeTriOp`.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<PodTapeTriOp>(), ops.len()) }
}

/// Uniform dispatch descriptor bound at `[[buffer(11)]]` (`fp32`) or `[[buffer(13)]]` (`ds`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedLuParams {
    n: u32,
    num_slots: u32,
    batch_size: u32,
    stride: u32,
    num_fwd_ops: u32,
    min_pivot_f32: f32,
    /// `0` = factor + solve, `1` = factor only, `2` = solve only.
    mode: u32,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<BatchedLuParams>() == 8 * std::mem::size_of::<u32>());
// SAFETY: `BatchedLuParams` is `#[repr(C)]` of `u32`/`f32` words with explicit padding.
unsafe impl MetalPod for BatchedLuParams {}

const MODE_FACTOR_AND_SOLVE: u32 = 0;
const MODE_FACTOR_ONLY: u32 = 1;
const MODE_SOLVE_ONLY: u32 = 2;

const BATCHED_LU_MSL_FP32: &str = r#"
struct TapeDivOp {
    uint dst_slot;
    uint piv_slot;
};

struct TapeFmaOp {
    uint dst_slot;
    uint l_slot;
    uint u_slot;
};

struct TapeTriOp {
    uint dst_row;
    uint src_row;
    uint slot;
};

struct BatchedLuParams {
    uint n;
    uint num_slots;
    uint batch_size;
    uint stride;
    uint num_fwd_ops;
    float min_pivot_f32;
    uint mode;
    uint _pad;
};

kernel void batched_taped_lu_f32(
    device const uint* diag_slots [[buffer(0)]],
    device const uint* div_ptr [[buffer(1)]],
    device const TapeDivOp* div_ops [[buffer(2)]],
    device const uint* fma_ptr [[buffer(3)]],
    device const TapeFmaOp* fma_ops [[buffer(4)]],
    device const TapeTriOp* fwd_ops [[buffer(5)]],
    device const uint* back_ptr [[buffer(6)]],
    device const TapeTriOp* back_ops [[buffer(7)]],
    device float* slots [[buffer(8)]],
    device float* rhs [[buffer(9)]],
    device uint* status_out [[buffer(10)]],
    constant BatchedLuParams& p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint S = p.stride;
    const uint N = p.n;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            float piv = slots[diag_slots[k] * S + tid];
            if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                ok = 0u;
                break;
            }
            float inv_piv = 1.0f / piv;
            if (!metal::isfinite(inv_piv)) {
                ok = 0u;
                break;
            }
            uint ds = div_ptr[k];
            uint de = div_ptr[k + 1u];
            for (uint op = ds; op < de; ++op) {
                slots[div_ops[op].dst_slot * S + tid] *= inv_piv;
            }
            uint fs = fma_ptr[k];
            uint fe = fma_ptr[k + 1u];
            for (uint op = fs; op < fe; ++op) {
                float lv = slots[fma_ops[op].l_slot * S + tid];
                float uv = slots[fma_ops[op].u_slot * S + tid];
                uint dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = metal::fma(-lv, uv, slots[dst]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint op = 0u; op < p.num_fwd_ops; ++op) {
            uint dst = fwd_ops[op].dst_row * S + tid;
            uint src = fwd_ops[op].src_row * S + tid;
            float lv = slots[fwd_ops[op].slot * S + tid];
            rhs[dst] = metal::fma(-lv, rhs[src], rhs[dst]);
        }
        for (uint step = 0u; step < N; ++step) {
            uint k = N - 1u - step;
            float sum = rhs[k * S + tid];
            uint bs = back_ptr[step];
            uint be = back_ptr[step + 1u];
            for (uint op = bs; op < be; ++op) {
                float uv = slots[back_ops[op].slot * S + tid];
                float xv = rhs[back_ops[op].src_row * S + tid];
                sum = metal::fma(-uv, xv, sum);
            }
            float diag = slots[diag_slots[k] * S + tid];
            if (!metal::isfinite(diag) || diag == 0.0f || metal::fabs(diag) < min_piv) {
                ok = 0u;
                break;
            }
            float xk = sum / diag;
            if (!metal::isfinite(xk)) {
                ok = 0u;
                break;
            }
            rhs[k * S + tid] = xk;
        }
    }

    status_out[tid] = ok;
}
"#;

const BATCHED_LU_MSL_DS_BODY: &str = r#"
struct TapeDivOp {
    uint dst_slot;
    uint piv_slot;
};

struct TapeFmaOp {
    uint dst_slot;
    uint l_slot;
    uint u_slot;
};

struct TapeTriOp {
    uint dst_row;
    uint src_row;
    uint slot;
};

struct BatchedLuParams {
    uint n;
    uint num_slots;
    uint batch_size;
    uint stride;
    uint num_fwd_ops;
    float min_pivot_f32;
    uint mode;
    uint _pad;
};

kernel void batched_taped_lu_ds(
    device const uint* diag_slots [[buffer(0)]],
    device const uint* div_ptr [[buffer(1)]],
    device const TapeDivOp* div_ops [[buffer(2)]],
    device const uint* fma_ptr [[buffer(3)]],
    device const TapeFmaOp* fma_ops [[buffer(4)]],
    device const TapeTriOp* fwd_ops [[buffer(5)]],
    device const uint* back_ptr [[buffer(6)]],
    device const TapeTriOp* back_ops [[buffer(7)]],
    device float* slots_hi [[buffer(8)]],
    device float* slots_lo [[buffer(9)]],
    device float* rhs_hi [[buffer(10)]],
    device float* rhs_lo [[buffer(11)]],
    device uint* status_out [[buffer(12)]],
    constant BatchedLuParams& p [[buffer(13)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint S = p.stride;
    const uint N = p.n;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            uint p_idx = diag_slots[k] * S + tid;
            float2 piv = float2(slots_hi[p_idx], slots_lo[p_idx]);
            if (!metal::isfinite(piv.x) || !metal::isfinite(piv.y)
                || piv.x == 0.0f || metal::fabs(piv.x) < min_piv)
            {
                ok = 0u;
                break;
            }
            float2 inv_piv = ds_div(float2(1.0f, 0.0f), piv);
            if (!metal::isfinite(inv_piv.x) || !metal::isfinite(inv_piv.y)) {
                ok = 0u;
                break;
            }
            uint ds = div_ptr[k];
            uint de = div_ptr[k + 1u];
            for (uint op = ds; op < de; ++op) {
                uint d_idx = div_ops[op].dst_slot * S + tid;
                float2 v = float2(slots_hi[d_idx], slots_lo[d_idx]);
                float2 q = ds_mul(v, inv_piv);
                slots_hi[d_idx] = q.x;
                slots_lo[d_idx] = q.y;
            }
            uint fs = fma_ptr[k];
            uint fe = fma_ptr[k + 1u];
            for (uint op = fs; op < fe; ++op) {
                uint l_idx = fma_ops[op].l_slot * S + tid;
                uint u_idx = fma_ops[op].u_slot * S + tid;
                uint d_idx = fma_ops[op].dst_slot * S + tid;
                float2 lv = float2(slots_hi[l_idx], slots_lo[l_idx]);
                float2 uv = float2(slots_hi[u_idx], slots_lo[u_idx]);
                float2 dv = float2(slots_hi[d_idx], slots_lo[d_idx]);
                float2 res = ds_sub(dv, ds_mul(lv, uv));
                slots_hi[d_idx] = res.x;
                slots_lo[d_idx] = res.y;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint op = 0u; op < p.num_fwd_ops; ++op) {
            uint dst_idx = fwd_ops[op].dst_row * S + tid;
            uint src_idx = fwd_ops[op].src_row * S + tid;
            uint s_idx = fwd_ops[op].slot * S + tid;
            float2 lv = float2(slots_hi[s_idx], slots_lo[s_idx]);
            float2 sv = float2(rhs_hi[src_idx], rhs_lo[src_idx]);
            float2 dv = float2(rhs_hi[dst_idx], rhs_lo[dst_idx]);
            float2 res = ds_sub(dv, ds_mul(lv, sv));
            rhs_hi[dst_idx] = res.x;
            rhs_lo[dst_idx] = res.y;
        }
        for (uint step = 0u; step < N; ++step) {
            uint k = N - 1u - step;
            uint k_idx = k * S + tid;
            float2 sum = float2(rhs_hi[k_idx], rhs_lo[k_idx]);
            uint bs = back_ptr[step];
            uint be = back_ptr[step + 1u];
            for (uint op = bs; op < be; ++op) {
                uint s_idx = back_ops[op].slot * S + tid;
                uint src_idx = back_ops[op].src_row * S + tid;
                float2 uv = float2(slots_hi[s_idx], slots_lo[s_idx]);
                float2 xv = float2(rhs_hi[src_idx], rhs_lo[src_idx]);
                sum = ds_sub(sum, ds_mul(uv, xv));
            }
            uint d_idx = diag_slots[k] * S + tid;
            float2 diag = float2(slots_hi[d_idx], slots_lo[d_idx]);
            if (!metal::isfinite(diag.x) || !metal::isfinite(diag.y)
                || diag.x == 0.0f || metal::fabs(diag.x) < min_piv)
            {
                ok = 0u;
                break;
            }
            float2 xk = ds_div(sum, diag);
            if (!metal::isfinite(xk.x) || !metal::isfinite(xk.y)) {
                ok = 0u;
                break;
            }
            rhs_hi[k_idx] = xk.x;
            rhs_lo[k_idx] = xk.y;
        }
    }

    status_out[tid] = ok;
}
"#;

struct BatchedLuPipelines {
    f32_pipe: Arc<MetalPipeline>,
    ds_pipe: Arc<MetalPipeline>,
}

static BATCHED_LU_PIPELINES: OnceLock<Result<BatchedLuPipelines, String>> = OnceLock::new();

fn batched_lu_pipelines(ctx: &MetalContext) -> Result<&'static BatchedLuPipelines, MetalError> {
    let res = BATCHED_LU_PIPELINES.get_or_init(|| {
        let mut f32_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_taped_lu_f32_v1",
                BATCHED_LU_MSL_FP32,
                &["batched_taped_lu_f32"],
                false,
            )
            .map_err(|e| e.to_string())?;
        let ds_src = format!("{DS_FLOAT2_MSL_HEADER}\n{BATCHED_LU_MSL_DS_BODY}");
        let mut ds_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_taped_lu_ds_v1",
                &ds_src,
                &["batched_taped_lu_ds"],
                false,
            )
            .map_err(|e| e.to_string())?;
        Ok(BatchedLuPipelines {
            f32_pipe: f32_pipes.pop().expect("f32 pipeline"),
            ds_pipe: ds_pipes.pop().expect("ds pipeline"),
        })
    });
    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "batched_taped_lu".into(),
        message: msg.clone(),
    })
}

/// GPU numeric precision selected for [`BatchedTapedLu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedTapedPrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, highest throughput).
    Fp32,
    /// Double-single (`float2(hi, lo)`, ~`48`-bit mantissa, `< 1e-13` relative accuracy vs `f64`).
    DoubleSingle,
}

/// Execution summary returned by [`BatchedTapedLu::factor_and_solve_pivoted_f64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedTapedReport {
    /// Number of batch lanes whose pivots stayed stable (`ok_lanes[t] == true`).
    pub stable_lanes: usize,
    /// `true` if the batch executed on Metal GPU; `false` on CPU fallback.
    pub used_metal: bool,
    /// Precision requested for the batch.
    pub precision: BatchedTapedPrecision,
}

struct UploadedMetalTape {
    ctx: &'static MetalContext,
    pipes: &'static BatchedLuPipelines,
    diag_slots: SharedMetalBuffer,
    div_ptr: SharedMetalBuffer,
    div_ops: SharedMetalBuffer,
    fma_ptr: SharedMetalBuffer,
    fma_ops: SharedMetalBuffer,
    fwd_ops: SharedMetalBuffer,
    back_ptr: SharedMetalBuffer,
    back_ops: SharedMetalBuffer,
}

/// Reusable Unified-Memory Metal GPU / CPU executor for [`BatchRefactorTape`].
///
/// Uploads the compiled elimination and triangular-solve bytecode once into `SharedMetalBuffer`s
/// when Metal is available, and falls back transparently to CPU 8-wide SoA SIMD execution on
/// non-Apple platforms, headless VMs, or when `CAULDRUN_DISABLE_METAL=1` is set.
pub struct BatchedTapedLu {
    tape: BatchRefactorTape,
    gpu: Option<UploadedMetalTape>,
}

impl std::fmt::Debug for BatchedTapedLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedTapedLu")
            .field("nrows", &self.tape.nrows())
            .field("num_slots", &self.tape.num_slots())
            .field("using_metal", &self.gpu.is_some())
            .finish()
    }
}

impl BatchedTapedLu {
    /// Upload `tape` to Unified-Memory Metal when available, retaining `tape` for CPU fallback.
    pub fn new(tape: BatchRefactorTape) -> Self {
        let gpu = Self::try_upload(&tape).ok();
        Self { tape, gpu }
    }

    fn try_upload(tape: &BatchRefactorTape) -> Result<UploadedMetalTape, MetalError> {
        let Some(ctx) = MetalContext::global() else {
            return Err(MetalError::Unavailable);
        };
        let pipes = batched_lu_pipelines(ctx)?;
        let diag_slots = ctx.upload_shared(tape.diag_slots())?;
        let div_ptr = ctx.upload_shared(tape.div_ptr())?;
        let div_ops = ctx.upload_shared(pod_div_ops(tape.div_ops()))?;
        let fma_ptr = ctx.upload_shared(tape.fma_ptr())?;
        let fma_ops = ctx.upload_shared(pod_fma_ops(tape.fma_ops()))?;
        let fwd_ops = ctx.upload_shared(pod_tri_ops(tape.fwd_ops()))?;
        let back_ptr = ctx.upload_shared(tape.back_ptr())?;
        let back_ops = ctx.upload_shared(pod_tri_ops(tape.back_ops()))?;
        Ok(UploadedMetalTape {
            ctx,
            pipes,
            diag_slots,
            div_ptr,
            div_ops,
            fma_ptr,
            fma_ops,
            fwd_ops,
            back_ptr,
            back_ops,
        })
    }

    /// Borrow the underlying [`BatchRefactorTape`].
    #[inline]
    pub fn tape(&self) -> &BatchRefactorTape {
        &self.tape
    }

    /// Returns `true` when this instance has uploaded bytecode ready on Metal GPU.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Dispatch `fp32` taped LU directly on caller-owned Unified-Memory buffers (`mode`:
    /// `0` = factor + solve, `1` = factor only, `2` = solve only).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_f32(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, batch_size, stride, min_pivot)?;
        if batch_size == 0 || self.tape.nrows() == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }
        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = self
            .tape
            .nrows()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "rhs buffer size overflow".into(),
            })?;
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;
        if slots_hi.logical_bytes() < need_slots_bytes
            || rhs_hi.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required SoA batch dimensions".into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad: 0,
        };
        let tg = gpu.pipes.f32_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots_hi),
            MetalBufferBinding::new(9, rhs_hi),
            MetalBufferBinding::new(10, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(11, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: &gpu.pipes.f32_pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };
        // SAFETY: `BatchRefactorTape` guarantees all slot indices `< num_slots`, row indices `< n`,
        // and step pointers within their op-array lengths. We validated `batch_size <= stride` and
        // exact byte capacities of every bound working buffer, and hold exclusive `&mut` borrows
        // to every GPU-written buffer for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    /// Dispatch `ds_float2` (~48-bit) taped LU directly on caller-owned Unified-Memory buffers.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_ds(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, batch_size, stride, min_pivot)?;
        if batch_size == 0 || self.tape.nrows() == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }
        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = self
            .tape
            .nrows()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "rhs buffer size overflow".into(),
            })?;
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;
        if slots_hi.logical_bytes() < need_slots_bytes
            || slots_lo.logical_bytes() < need_slots_bytes
            || rhs_hi.logical_bytes() < need_rhs_bytes
            || rhs_lo.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required SoA batch dimensions".into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad: 0,
        };
        let tg = gpu.pipes.ds_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots_hi),
            MetalBufferBinding::new(9, slots_lo),
            MetalBufferBinding::new(10, rhs_hi),
            MetalBufferBinding::new(11, rhs_lo),
            MetalBufferBinding::new(12, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(13, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: &gpu.pipes.ds_pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };
        // SAFETY: `BatchRefactorTape` guarantees all slot indices `< num_slots`, row indices `< n`,
        // and step pointers within their op-array lengths. We validated `batch_size <= stride` and
        // exact byte capacities of every bound working buffer, and hold exclusive `&mut` borrows
        // to every GPU-written buffer for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    /// Factor and solve `batch_size` systems directly in caller-owned `FP32` Unified-Memory SoA
    /// buffers (`slots_hi[slot * stride + lane]`, `rhs_hi[piv_row * stride + lane]`,
    /// `status_out[lane] ∈ {0, 1}`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    pub fn factor_and_solve_buffers_f32(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_hi,
            status_out,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor `batch_size` systems in place inside caller-owned `FP32` Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    pub fn factor_buffers_f32(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_scratch: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_scratch,
            status_out,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` systems using already-factored `FP32` Unified-Memory `slots_hi`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    pub fn solve_buffers_f32(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_hi,
            status_out,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor and solve `batch_size` systems directly in caller-owned double-single (`ds_float2`)
    /// Unified-Memory SoA buffers (`(slots_hi, slots_lo)` and `(rhs_hi, rhs_lo)`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_ds(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_ds(
            slots_hi,
            slots_lo,
            rhs_hi,
            rhs_lo,
            status_out,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor `batch_size` systems in place inside caller-owned double-single Unified-Memory
    /// buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_ds(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi_scratch: &mut SharedMetalBuffer,
        rhs_lo_scratch: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_ds(
            slots_hi,
            slots_lo,
            rhs_hi_scratch,
            rhs_lo_scratch,
            status_out,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` systems using already-factored double-single Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_ds(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_ds(
            slots_hi,
            slots_lo,
            rhs_hi,
            rhs_lo,
            status_out,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor and solve `batch_size` systems in SoA `f64` host slices
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`), running on Metal GPU
    /// in the requested `precision` (`Fp32` or `DoubleSingle`) when available, and falling back
    /// seamlessly to CPU `BatchRefactorTape::factor_and_solve_pivoted_soa` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on size overflow, or [`SolveError::DimensionMismatch`] if
    /// `stride < batch_size`, `ok_lanes.len() < batch_size`, `slots` is shorter than
    /// `tape.num_slots() * stride`, or `rhs_piv` is shorter than `tape.nrows() * stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_f64(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedReport, SolveError> {
        if !min_pivot.is_finite() || min_pivot < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "min_pivot",
                requirement: "finite and nonnegative",
            });
        }
        if stride < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (stride, 1),
            });
        }
        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let total_slots = num_slots
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;
        let total_rhs = n.checked_mul(stride).ok_or(SolveError::OutOfRange)?;
        if slots.len() < total_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (total_slots, 1),
                actual: (slots.len(), 1),
            });
        }
        if rhs_piv.len() < total_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (total_rhs, 1),
                actual: (rhs_piv.len(), 1),
            });
        }

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedReport {
                stable_lanes: batch_size,
                used_metal: false,
                precision,
            });
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
        {
            let gpu_res = match precision {
                BatchedTapedPrecision::Fp32 => self.run_host_f32(
                    arena,
                    slots,
                    rhs_piv,
                    batch_size,
                    stride,
                    min_pivot as f32,
                    ok_lanes,
                ),
                BatchedTapedPrecision::DoubleSingle => self.run_host_ds(
                    arena,
                    slots,
                    rhs_piv,
                    batch_size,
                    stride,
                    min_pivot as f32,
                    ok_lanes,
                ),
            };
            if let Ok(stable_lanes) = gpu_res {
                return Ok(BatchedTapedReport {
                    stable_lanes,
                    used_metal: true,
                    precision,
                });
            }
        }

        let stable_lanes = self.tape.factor_and_solve_pivoted_soa(
            slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
        )?;
        Ok(BatchedTapedReport {
            stable_lanes,
            used_metal: false,
            precision,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_f32(
        &self,
        arena: &SharedMetalArena,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let total_slots = self.tape.num_slots() * stride;
        let total_rhs = self.tape.nrows() * stride;
        let mut s_buf = arena.lease::<f32>(total_slots.max(1))?;
        let mut r_buf = arena.lease::<f32>(total_rhs.max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let dst = s_buf.as_mut_slice::<f32>(total_slots);
            for (d, &src) in dst.iter_mut().zip(&slots[..total_slots]) {
                *d = src as f32;
            }
        }
        {
            let dst = r_buf.as_mut_slice::<f32>(total_rhs);
            for (d, &src) in dst.iter_mut().zip(&rhs_piv[..total_rhs]) {
                *d = src as f32;
            }
        }

        self.factor_and_solve_buffers_f32(
            &mut s_buf,
            &mut r_buf,
            &mut status_buf,
            batch_size,
            stride,
            min_pivot,
        )?;

        let s_out = s_buf.as_slice::<f32>(total_slots);
        for (dst, &src) in slots[..total_slots].iter_mut().zip(s_out) {
            *dst = f64::from(src);
        }
        let r_out = r_buf.as_slice::<f32>(total_rhs);
        for (dst, &src) in rhs_piv[..total_rhs].iter_mut().zip(r_out) {
            *dst = f64::from(src);
        }
        let status = status_buf.as_slice::<u32>(batch_size);
        let mut stable = 0usize;
        for (dst_ok, &st) in ok_lanes[..batch_size].iter_mut().zip(status) {
            let ok = st == 1;
            *dst_ok = ok;
            stable += usize::from(ok);
        }
        Ok(stable)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_ds(
        &self,
        arena: &SharedMetalArena,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let total_slots = self.tape.num_slots() * stride;
        let total_rhs = self.tape.nrows() * stride;
        let mut s_hi = arena.lease::<f32>(total_slots.max(1))?;
        let mut s_lo = arena.lease::<f32>(total_slots.max(1))?;
        let mut r_hi = arena.lease::<f32>(total_rhs.max(1))?;
        let mut r_lo = arena.lease::<f32>(total_rhs.max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let hi = s_hi.as_mut_slice::<f32>(total_slots);
            let lo = s_lo.as_mut_slice::<f32>(total_slots);
            for i in 0..total_slots {
                let [h, l] = f64_to_ds(slots[i]);
                hi[i] = h;
                lo[i] = l;
            }
        }
        {
            let hi = r_hi.as_mut_slice::<f32>(total_rhs);
            let lo = r_lo.as_mut_slice::<f32>(total_rhs);
            for i in 0..total_rhs {
                let [h, l] = f64_to_ds(rhs_piv[i]);
                hi[i] = h;
                lo[i] = l;
            }
        }

        self.factor_and_solve_buffers_ds(
            &mut s_hi,
            &mut s_lo,
            &mut r_hi,
            &mut r_lo,
            &mut status_buf,
            batch_size,
            stride,
            min_pivot,
        )?;

        let s_hi_s = s_hi.as_slice::<f32>(total_slots);
        let s_lo_s = s_lo.as_slice::<f32>(total_slots);
        for i in 0..total_slots {
            slots[i] = ds_to_f64([s_hi_s[i], s_lo_s[i]]);
        }
        let r_hi_s = r_hi.as_slice::<f32>(total_rhs);
        let r_lo_s = r_lo.as_slice::<f32>(total_rhs);
        for i in 0..total_rhs {
            rhs_piv[i] = ds_to_f64([r_hi_s[i], r_lo_s[i]]);
        }
        let status = status_buf.as_slice::<u32>(batch_size);
        let mut stable = 0usize;
        for (dst_ok, &st) in ok_lanes[..batch_size].iter_mut().zip(status) {
            let ok = st == 1;
            *dst_ok = ok;
            stable += usize::from(ok);
        }
        Ok(stable)
    }
}

fn validate_gpu_batch_args(
    tape: &BatchRefactorTape,
    batch_size: usize,
    stride: usize,
    min_pivot: f32,
) -> Result<(), MetalError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(MetalError::InvalidArgument {
            message: "min_pivot must be finite and nonnegative".into(),
        });
    }
    if stride < batch_size {
        return Err(MetalError::InvalidArgument {
            message: format!("stride ({stride}) must be >= batch_size ({batch_size})"),
        });
    }
    if tape.nrows() > u32::MAX as usize
        || tape.num_slots() > u32::MAX as usize
        || batch_size > u32::MAX as usize
        || stride > u32::MAX as usize
        || tape.fwd_ops().len() > u32::MAX as usize
    {
        return Err(MetalError::InvalidArgument {
            message: "batched LU parameter exceeds u32 GPU index range".into(),
        });
    }
    Ok(())
}
