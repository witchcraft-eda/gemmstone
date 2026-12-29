//! Unified-Memory Metal GPU execution engine for [`BatchRefactorTape`] supporting real (`Fp32`,
//! ~`48`-bit `DoubleSingle`) and complex (`Complex32`, ~`48`-bit `DoubleSingleComplex`) lockstep
//! SoA batched sparse LU refactorization and single-/multi-RHS triangular solves, paired with CPU
//! `f64`/`Complex<f64>` iterative refinement polish and transparent CPU fallback when Metal is
//! unavailable or disabled.
#![deny(unsafe_op_in_unsafe_fn)]

mod cpu_polish;
mod gpu_complex;
mod gpu_real;
mod shaders;

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MetalError,
    MetalFlight, MetalPipeline, MetalPod, MtlSize, SharedMetalBuffer,
};
use gemmstone_core::{Complex, SolveError};
use gemmstone_sparse::{BatchRefactorTape, TapeDivOp, TapeFmaOp, TapeTriOp};

use crate::batched_harness::{
    MODE_FACTOR_ONLY, check_exact_len, check_min_len, checked_batch_rhs_len, checked_mul4,
    checked_soa_bytes, checked_status_bytes, ensure_buffer_bytes, ensure_u32_dims,
    validate_gpu_stride_and_pivot, validate_min_pivot_f64,
};

use shaders::{BatchedLuPipelines, batched_lu_pipelines};

/// Transparent Metal-uploadable POD wrapper over [`TapeDivOp`] (`#[repr(C)]` `2 × u32`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PodTapeDivOp {
    /// Underlying [`TapeDivOp`] instruction.
    pub op: TapeDivOp,
}

/// Transparent Metal-uploadable POD wrapper over [`TapeFmaOp`] (`#[repr(C)]` `3 × u32`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PodTapeFmaOp {
    /// Underlying [`TapeFmaOp`] instruction.
    pub op: TapeFmaOp,
}

/// Transparent Metal-uploadable POD wrapper over [`TapeTriOp`] (`#[repr(C)]` `3 × u32`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PodTapeTriOp {
    /// Underlying [`TapeTriOp`] instruction.
    pub op: TapeTriOp,
}

impl PodTapeDivOp {
    /// Zero-copy view of a [`TapeDivOp`] slice as Metal POD records.
    #[inline]
    pub fn as_pod_slice(ops: &[TapeDivOp]) -> &[Self] {
        pod_div_ops(ops)
    }
}

impl PodTapeFmaOp {
    /// Zero-copy view of a [`TapeFmaOp`] slice as Metal POD records.
    #[inline]
    pub fn as_pod_slice(ops: &[TapeFmaOp]) -> &[Self] {
        pod_fma_ops(ops)
    }
}

impl PodTapeTriOp {
    /// Zero-copy view of a [`TapeTriOp`] slice as Metal POD records.
    #[inline]
    pub fn as_pod_slice(ops: &[TapeTriOp]) -> &[Self] {
        pod_tri_ops(ops)
    }
}

// SAFETY: `TapeDivOp`, `TapeFmaOp`, and `TapeTriOp` are `#[repr(C)]` structs containing only `u32`
// fields with no padding and all bit patterns valid. Verify exact sizes and offsets against MSL.
const _: () = {
    assert!(std::mem::size_of::<PodTapeDivOp>() == 2 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<PodTapeDivOp>() == 4);
    assert!(std::mem::offset_of!(TapeDivOp, dst_slot) == 0);
    assert!(std::mem::offset_of!(TapeDivOp, piv_slot) == 4);

    assert!(std::mem::size_of::<PodTapeFmaOp>() == 3 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<PodTapeFmaOp>() == 4);
    assert!(std::mem::offset_of!(TapeFmaOp, dst_slot) == 0);
    assert!(std::mem::offset_of!(TapeFmaOp, l_slot) == 4);
    assert!(std::mem::offset_of!(TapeFmaOp, u_slot) == 8);

    assert!(std::mem::size_of::<PodTapeTriOp>() == 3 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<PodTapeTriOp>() == 4);
    assert!(std::mem::offset_of!(TapeTriOp, dst_row) == 0);
    assert!(std::mem::offset_of!(TapeTriOp, src_row) == 4);
    assert!(std::mem::offset_of!(TapeTriOp, slot) == 8);
};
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

/// Uniform dispatch descriptor bound at `[[buffer(11)]]` (`fp32`/`c32`/`dsc`) or `[[buffer(13)]]`
/// (`ds`).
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
    nrhs: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedLuParams>() == 8 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<BatchedLuParams>() == 4);
    assert!(std::mem::offset_of!(BatchedLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedLuParams, num_slots) == 4);
    assert!(std::mem::offset_of!(BatchedLuParams, batch_size) == 8);
    assert!(std::mem::offset_of!(BatchedLuParams, stride) == 12);
    assert!(std::mem::offset_of!(BatchedLuParams, num_fwd_ops) == 16);
    assert!(std::mem::offset_of!(BatchedLuParams, min_pivot_f32) == 20);
    assert!(std::mem::offset_of!(BatchedLuParams, mode) == 24);
    assert!(std::mem::offset_of!(BatchedLuParams, nrhs) == 28);
};
// SAFETY: `BatchedLuParams` is `#[repr(C)]` of `u32`/`f32` words with zero padding.
unsafe impl MetalPod for BatchedLuParams {}

#[derive(Clone, Copy)]
struct TapedDispatchConfig {
    nrhs: usize,
    batch_size: usize,
    stride: usize,
    min_pivot: f32,
    mode: u32,
}

impl TapedDispatchConfig {
    #[inline]
    const fn new(nrhs: usize, batch_size: usize, stride: usize, min_pivot: f32, mode: u32) -> Self {
        Self {
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        }
    }

    #[inline]
    const fn with_batch_size(self, batch_size: usize) -> Self {
        Self { batch_size, ..self }
    }
}

struct TapedSingleBufs<'a> {
    slots: &'a SharedMetalBuffer,
    rhs: &'a SharedMetalBuffer,
    status: &'a mut SharedMetalBuffer,
}

impl<'a> TapedSingleBufs<'a> {
    #[inline]
    fn new(
        slots: &'a SharedMetalBuffer,
        rhs: &'a SharedMetalBuffer,
        status: &'a mut SharedMetalBuffer,
    ) -> Self {
        Self { slots, rhs, status }
    }
}

#[derive(Clone, Copy)]
struct TapedSingleBufsAsync<'a> {
    slots: &'a SharedMetalBuffer,
    rhs: &'a SharedMetalBuffer,
    status: &'a SharedMetalBuffer,
}

struct TapedDsBufs<'a> {
    slots_hi: &'a SharedMetalBuffer,
    slots_lo: &'a SharedMetalBuffer,
    rhs_hi: &'a SharedMetalBuffer,
    rhs_lo: &'a SharedMetalBuffer,
    status: &'a mut SharedMetalBuffer,
}

impl<'a> TapedDsBufs<'a> {
    #[inline]
    fn new(
        slots_hi: &'a SharedMetalBuffer,
        slots_lo: &'a SharedMetalBuffer,
        rhs_hi: &'a SharedMetalBuffer,
        rhs_lo: &'a SharedMetalBuffer,
        status: &'a mut SharedMetalBuffer,
    ) -> Self {
        Self {
            slots_hi,
            slots_lo,
            rhs_hi,
            rhs_lo,
            status,
        }
    }
}

#[derive(Clone, Copy)]
struct TapedDsBufsAsync<'a> {
    slots_hi: &'a SharedMetalBuffer,
    slots_lo: &'a SharedMetalBuffer,
    rhs_hi: &'a SharedMetalBuffer,
    rhs_lo: &'a SharedMetalBuffer,
    status: &'a SharedMetalBuffer,
}

#[derive(Clone, Copy)]
struct TapedBatchShape {
    batch_size: usize,
    stride: usize,
    nrhs: usize,
}

impl TapedBatchShape {
    #[inline]
    const fn new(batch_size: usize, stride: usize, nrhs: usize) -> Self {
        Self {
            batch_size,
            stride,
            nrhs,
        }
    }
}

#[derive(Clone, Copy)]
struct TapedRefinedOpts<P> {
    precision: P,
    min_pivot: f64,
    min_pivot_f32: f32,
}

impl<P> TapedRefinedOpts<P> {
    #[inline]
    const fn new(precision: P, min_pivot: f64, min_pivot_f32: f32) -> Self {
        Self {
            precision,
            min_pivot,
            min_pivot_f32,
        }
    }
}

struct TapedRealHostBatch<'a> {
    slots: &'a [f64],
    rhs_batch: &'a mut [f64],
    ok_lanes: &'a mut [bool],
}

impl<'a> TapedRealHostBatch<'a> {
    #[inline]
    fn new(slots: &'a [f64], rhs_batch: &'a mut [f64], ok_lanes: &'a mut [bool]) -> Self {
        Self {
            slots,
            rhs_batch,
            ok_lanes,
        }
    }
}

struct TapedRealPivotedBatch<'a> {
    slots: &'a mut [f64],
    rhs_piv: &'a mut [f64],
    ok_lanes: &'a mut [bool],
}

impl<'a> TapedRealPivotedBatch<'a> {
    #[inline]
    fn new(slots: &'a mut [f64], rhs_piv: &'a mut [f64], ok_lanes: &'a mut [bool]) -> Self {
        Self {
            slots,
            rhs_piv,
            ok_lanes,
        }
    }
}

struct TapedComplexHostBatch<'a> {
    slots_re: &'a [f64],
    slots_im: &'a [f64],
    rhs_batch: &'a mut [Complex<f64>],
    ok_lanes: &'a mut [bool],
}

impl<'a> TapedComplexHostBatch<'a> {
    #[inline]
    fn new(
        slots_re: &'a [f64],
        slots_im: &'a [f64],
        rhs_batch: &'a mut [Complex<f64>],
        ok_lanes: &'a mut [bool],
    ) -> Self {
        Self {
            slots_re,
            slots_im,
            rhs_batch,
            ok_lanes,
        }
    }
}

struct TapedComplexPivotedBatch<'a> {
    slots_re: &'a mut [f64],
    slots_im: &'a mut [f64],
    rhs_re: &'a mut [f64],
    rhs_im: &'a mut [f64],
    ok_lanes: &'a mut [bool],
}

impl<'a> TapedComplexPivotedBatch<'a> {
    #[inline]
    fn new(
        slots_re: &'a mut [f64],
        slots_im: &'a mut [f64],
        rhs_re: &'a mut [f64],
        rhs_im: &'a mut [f64],
        ok_lanes: &'a mut [bool],
    ) -> Self {
        Self {
            slots_re,
            slots_im,
            rhs_re,
            rhs_im,
            ok_lanes,
        }
    }
}

#[derive(Clone, Copy)]
struct TapedPolishRange {
    lane_offset: usize,
    chunk_len: usize,
    stride: usize,
    nrhs: usize,
    min_pivot: f64,
}

impl TapedPolishRange {
    #[inline]
    const fn new(
        lane_offset: usize,
        chunk_len: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
    ) -> Self {
        Self {
            lane_offset,
            chunk_len,
            stride,
            nrhs,
            min_pivot,
        }
    }
}

#[derive(Clone, Copy)]
struct TapedPivotedPolish {
    batch_size: usize,
    stride: usize,
    min_pivot: f64,
}

impl TapedPivotedPolish {
    #[inline]
    const fn new(batch_size: usize, stride: usize, min_pivot: f64) -> Self {
        Self {
            batch_size,
            stride,
            min_pivot,
        }
    }
}

/// GPU numeric precision selected for real [`BatchedTapedLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedTapedPrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, highest throughput).
    Fp32,
    /// Double-single (`float2(hi, lo)`, ~`48`-bit mantissa, `< 1e-13` relative accuracy vs `f64`).
    DoubleSingle,
}

/// GPU numeric precision selected for complex [`BatchedTapedLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedTapedComplexPrecision {
    /// IEEE-754 single-precision complex (`float2(re, im)` with overflow-safe Smith division).
    Complex32,
    /// ~`48`-bit double-single complex (`ds_complex2 { re: ds_float2, im: ds_float2 }`).
    DoubleSingleComplex,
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

/// Execution summary returned by [`BatchedTapedLu::solve_batch_multi_rhs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedTapedMultiRhsReport {
    /// Number of batch lanes whose factorization and multi-RHS solves remained stable and finite.
    pub stable_lanes: usize,
    /// Number of batch lanes polished with CPU `f64` iterative refinement.
    pub refined_lanes: usize,
    /// Number of batch lanes solved via CPU `f64` fallback.
    pub fallback_lanes: usize,
    /// Number of right-hand sides solved per matrix in the batch.
    pub nrhs: usize,
    /// `true` if the batch executed its GPU pass on Metal; `false` on full CPU fallback.
    pub used_metal: bool,
    /// Precision requested for the batch.
    pub precision: BatchedTapedPrecision,
}

/// Execution summary returned by complex [`BatchedTapedLu`] batch solve methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedTapedComplexReport {
    /// Number of batch lanes whose factorization and solves remained stable and finite.
    pub stable_lanes: usize,
    /// Number of batch lanes polished with CPU `Complex<f64>` iterative refinement.
    pub refined_lanes: usize,
    /// Number of batch lanes solved via CPU `Complex<f64>` fallback.
    pub fallback_lanes: usize,
    /// Number of right-hand sides solved per matrix in the batch.
    pub nrhs: usize,
    /// `true` if the batch executed its GPU pass on Metal; `false` on full CPU fallback.
    pub used_metal: bool,
    /// Complex precision requested for the batch.
    pub precision: BatchedTapedComplexPrecision,
}

/// Execution and CPU↔GPU overlap telemetry returned by pipelined [`BatchedTapedLu`] solves
/// (`factor_and_solve_pipelined_f64` and `factor_and_solve_pipelined_complex64`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchedTapedPipelinedReport {
    /// Total number of batch chunks executed.
    pub chunks_executed: usize,
    /// Total asynchronous [`MetalFlight`] submissions issued to the GPU (`0` on CPU fallback).
    pub gpu_flights_submitted: usize,
    /// Number of chunks whose CPU `FP64`/`Complex<f64>` iterative refinement overlapped with
    /// the next chunk's asynchronous GPU flight.
    pub overlapped_chunks: usize,
    /// Number of non-singular, finite lanes solved across the entire batch.
    pub stable_lanes: usize,
    /// Number of lanes polished with CPU `FP64`/`Complex<f64>` iterative refinement.
    pub refined_lanes: usize,
    /// Number of lanes solved via CPU fallback (GPU unavailability or ill-conditioning).
    pub fallback_lanes: usize,
    /// Number of right-hand sides solved per system.
    pub nrhs: usize,
    /// Maximum normwise backward error observed across all solved lanes and right-hand sides.
    pub max_backward_error: f64,
    /// Total number of singular or non-finite lanes (`ok_lanes[lane] == false`).
    pub total_singular_lanes: usize,
    /// `true` when Metal GPU async flights executed; `false` on full CPU fallback.
    pub used_gpu: bool,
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
/// when Metal is available, and falls back transparently to CPU SoA SIMD execution on
/// non-Apple platforms, headless VMs, or when `CAULDRUN_DISABLE_METAL=1` is set.
pub struct BatchedTapedLu {
    tape: BatchRefactorTape,
    piv_row_ptr: Vec<usize>,
    piv_col_idx: Vec<u32>,
    piv_slot_idx: Vec<u32>,
    gpu: Option<UploadedMetalTape>,
}

fn build_pivoted_csr(tape: &BatchRefactorTape) -> (Vec<usize>, Vec<u32>, Vec<u32>) {
    let n = tape.nrows();
    if n == 0 {
        return (vec![0], Vec::new(), Vec::new());
    }

    let mut counts = vec![1usize; n];
    for op in tape.fwd_ops() {
        counts[op.dst_row as usize] += 1;
    }
    for op in tape.back_ops() {
        counts[op.dst_row as usize] += 1;
    }

    let mut row_ptr = Vec::with_capacity(n + 1);
    row_ptr.push(0usize);
    for &c in &counts {
        row_ptr.push(row_ptr.last().copied().unwrap_or(0) + c);
    }

    let total = *row_ptr.last().unwrap_or(&0);
    let mut col_idx = vec![0u32; total];
    let mut slot_idx = vec![0u32; total];
    let mut cursor = row_ptr[..n].to_vec();

    for op in tape.fwd_ops() {
        let r = op.dst_row as usize;
        let pos = cursor[r];
        col_idx[pos] = op.src_row;
        slot_idx[pos] = op.slot;
        cursor[r] += 1;
    }

    for (k, &diag_slot) in tape.diag_slots().iter().enumerate() {
        let pos = cursor[k];
        col_idx[pos] = k as u32;
        slot_idx[pos] = diag_slot;
        cursor[k] += 1;
    }

    for op in tape.back_ops() {
        let r = op.dst_row as usize;
        let pos = cursor[r];
        col_idx[pos] = op.src_row;
        slot_idx[pos] = op.slot;
        cursor[r] += 1;
    }

    (row_ptr, col_idx, slot_idx)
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
        let (piv_row_ptr, piv_col_idx, piv_slot_idx) = build_pivoted_csr(&tape);
        let gpu = Self::try_upload(&tape).ok();
        Self {
            tape,
            piv_row_ptr,
            piv_col_idx,
            piv_slot_idx,
            gpu,
        }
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

    fn validate_multi_rhs_host_args(
        &self,
        slots_len: usize,
        rhs_len: usize,
        ok_len: usize,
        shape: TapedBatchShape,
        min_pivot: f64,
    ) -> Result<(), SolveError> {
        let TapedBatchShape {
            batch_size,
            stride,
            nrhs,
        } = shape;

        validate_min_pivot_f64(min_pivot)?;
        check_min_len(stride, batch_size)?;
        check_min_len(ok_len, batch_size)?;

        let total_slots = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;
        check_min_len(slots_len, total_slots)?;

        let expected_rhs = checked_batch_rhs_len(batch_size, nrhs, self.tape.nrows())?;
        check_exact_len(rhs_len, expected_rhs)?;

        Ok(())
    }

    fn dispatch_buffers_single_slot(
        &self,
        pipe: &MetalPipeline,
        elem_size: usize,
        bufs: TapedSingleBufs<'_>,
        cfg: TapedDispatchConfig,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, cfg)?;

        if cfg.batch_size == 0 || self.tape.nrows() == 0 {
            if cfg.batch_size > 0 {
                bufs.status.as_mut_slice::<u32>(cfg.batch_size).fill(1);
            }
            return Ok(());
        }

        let (need_slots_bytes, need_rhs_bytes, need_status_bytes) =
            required_taped_buffer_bytes(&self.tape, cfg, elem_size)?;
        let size_err = "SharedMetalBuffer smaller than required SoA batch dimensions";

        ensure_buffer_bytes(bufs.slots, need_slots_bytes, size_err)?;
        ensure_buffer_bytes(bufs.rhs, need_rhs_bytes, size_err)?;
        ensure_buffer_bytes(bufs.status, need_status_bytes, size_err)?;

        let params = self.make_params(cfg);
        let tg = pipe.recommended_1d_threadgroup(cfg.batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, bufs.slots),
            MetalBufferBinding::new(9, bufs.rhs),
            MetalBufferBinding::new(10, bufs.status),
        ];
        let bytes = [MetalBytesBinding::from_pod(11, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(cfg.batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };

        // SAFETY: `BatchRefactorTape` guarantees all slot indices `< num_slots`, row indices `< n`,
        // and step pointers within their op-array lengths. We validated `batch_size <= stride` and
        // exact byte capacities of every bound working buffer, and callers hold exclusive `&mut`
        // borrows to every GPU-written buffer for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    fn dispatch_buffers_single_slot_async<'a>(
        &'a self,
        pipe: &'static MetalPipeline,
        elem_size: usize,
        bufs: TapedSingleBufsAsync<'a>,
        cfg: TapedDispatchConfig,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, cfg)?;

        let (need_slots_bytes, need_rhs_bytes, need_status_bytes) =
            required_taped_buffer_bytes(&self.tape, cfg, elem_size)?;
        let size_err = "SharedMetalBuffer smaller than required SoA batch dimensions";

        ensure_buffer_bytes(bufs.slots, need_slots_bytes, size_err)?;
        ensure_buffer_bytes(bufs.rhs, need_rhs_bytes, size_err)?;
        ensure_buffer_bytes(bufs.status, need_status_bytes, size_err)?;

        let params = self.make_params(cfg);
        let tg = pipe.recommended_1d_threadgroup(cfg.batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, bufs.slots),
            MetalBufferBinding::new(9, bufs.rhs),
            MetalBufferBinding::new(10, bufs.status),
        ];
        let bytes = [MetalBytesBinding::from_pod(11, &params)];

        // SAFETY: All tape index buffers are immutable and bounds-validated when constructing
        // `BatchRefactorTape`. Working buffers were capacity-validated above, and the caller
        // owns this ping-pong slot exclusively and waits for the returned `MetalFlight<'a>` before
        // reading or reusing the slot.
        unsafe {
            gpu.ctx
                .dispatch_1d_async(pipe, &buffers, &bytes, cfg.batch_size, tg)
        }
    }

    #[inline]
    fn make_params(&self, cfg: TapedDispatchConfig) -> BatchedLuParams {
        BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: cfg.batch_size as u32,
            stride: cfg.stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: cfg.min_pivot,
            mode: cfg.mode,
            nrhs: cfg.nrhs as u32,
        }
    }
}

fn validate_gpu_batch_args(
    tape: &BatchRefactorTape,
    cfg: TapedDispatchConfig,
) -> Result<(), MetalError> {
    validate_gpu_stride_and_pivot(cfg.batch_size, cfg.stride, cfg.min_pivot)?;
    ensure_u32_dims(
        &[
            tape.nrows(),
            tape.num_slots(),
            cfg.nrhs,
            cfg.batch_size,
            cfg.stride,
            tape.fwd_ops().len(),
        ],
        "batched LU parameter exceeds u32 GPU index range",
    )
}

fn required_taped_buffer_bytes(
    tape: &BatchRefactorTape,
    cfg: TapedDispatchConfig,
    elem_size: usize,
) -> Result<(usize, usize, usize), MetalError> {
    let need_slots_bytes = checked_soa_bytes(tape.num_slots(), cfg.stride, elem_size)?;
    let need_rhs_bytes = if cfg.mode == MODE_FACTOR_ONLY || cfg.nrhs == 0 {
        0
    } else {
        checked_mul4(
            tape.nrows(),
            cfg.nrhs,
            cfg.stride,
            elem_size,
            "rhs buffer size overflow",
        )?
    };
    let need_status_bytes = checked_status_bytes(cfg.batch_size)?;

    Ok((need_slots_bytes, need_rhs_bytes, need_status_bytes))
}
