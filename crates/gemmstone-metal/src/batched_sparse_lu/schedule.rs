//! GPU schedule compilation, POD uniform descriptors, persistent VRAM/ping-pong arenas, and
//! low-level Metal compute dispatch bindings for [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MetalError,
    MetalFlight, MetalPipeline, MetalPod, MtlSize, SharedMetalBuffer, ds_to_f64,
};
use gemmstone_core::{Complex, SolveError, StructureError};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedPattern, Major, SparseIndex, TapeFmaOp, TapeTriOp,
};

use crate::batched_dense_lu::DsComplex2;
use crate::batched_harness::{
    aligned_soa_stride, checked_mul2, checked_mul3, checked_mul4, checked_status_bytes,
    upload_nonempty,
};

use super::shaders::batched_sparse_lu_pipelines;
use super::{BatchedSparseLuOptions, BatchedSparsePrecision};

/// `#[repr(C, align(8))]` pair of `u32` slot indices matching MSL `uint2`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU32Pair {
    x: u32,
    y: u32,
}

/// `#[repr(C, align(4))]` pair of `u16` indices matching MSL `ushort2`.
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU16Pair {
    x: u16,
    y: u16,
}

/// `#[repr(C, align(8))]` compact 16-bit FMA slot triple matching MSL `ushort4`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU16Quad {
    dst_slot: u16,
    l_slot: u16,
    u_slot: u16,
    _pad: u16,
}

/// `#[repr(C, align(8))]` double-single pair matching MSL `float2(hi, lo)`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct DsFloat2Pod {
    pub(super) hi: f32,
    pub(super) lo: f32,
}

impl DsFloat2Pod {
    #[inline(always)]
    pub(super) fn from_f64(v: f64) -> Self {
        let hi = v as f32;
        let lo = (v - f64::from(hi)) as f32;
        Self { hi, lo }
    }

    #[inline(always)]
    pub(super) fn to_f64(self) -> f64 {
        ds_to_f64([self.hi, self.lo])
    }
}

#[inline(always)]
pub(super) fn dsc_from_c64_fast(z: Complex<f64>) -> DsComplex2 {
    let re_hi = z.re as f32;
    let re_lo = (z.re - f64::from(re_hi)) as f32;
    let im_hi = z.im as f32;
    let im_lo = (z.im - f64::from(im_hi)) as f32;
    DsComplex2::new([re_hi, re_lo], [im_hi, im_lo])
}

/// Uniform dispatch descriptor bound at `[[buffer(14)]]` (cooperative SRAM), `[[buffer(18)]]`
/// (mixed-precision cooperative SRAM with GPU DS IR), or `[[buffer(17)]]` (Doolittle fallback).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct BatchedSparseLuParams {
    pub(super) n: u32,
    pub(super) nnz: u32,
    pub(super) num_slots: u32,
    pub(super) batch_size: u32,
    pub(super) slot_stride: u32,
    pub(super) work_stride: u32,
    pub(super) lane_offset: u32,
    pub(super) nrhs: u32,
    pub(super) min_pivot_f32: f32,
    pub(super) mode: u32,
    pub(super) write_slots: u32,
    pub(super) has_val_pos: u32,
    pub(super) target_berr_f32: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<PodU32Pair>() == 8);
    assert!(std::mem::align_of::<PodU32Pair>() == 8);
    assert!(std::mem::offset_of!(PodU32Pair, x) == 0);
    assert!(std::mem::offset_of!(PodU32Pair, y) == 4);

    assert!(std::mem::size_of::<PodU16Pair>() == 4);
    assert!(std::mem::align_of::<PodU16Pair>() == 4);
    assert!(std::mem::offset_of!(PodU16Pair, x) == 0);
    assert!(std::mem::offset_of!(PodU16Pair, y) == 2);

    assert!(std::mem::size_of::<PodU16Quad>() == 8);
    assert!(std::mem::align_of::<PodU16Quad>() == 8);
    assert!(std::mem::offset_of!(PodU16Quad, dst_slot) == 0);
    assert!(std::mem::offset_of!(PodU16Quad, l_slot) == 2);
    assert!(std::mem::offset_of!(PodU16Quad, u_slot) == 4);
    assert!(std::mem::offset_of!(PodU16Quad, _pad) == 6);

    assert!(std::mem::size_of::<DsFloat2Pod>() == 8);
    assert!(std::mem::align_of::<DsFloat2Pod>() == 8);
    assert!(std::mem::offset_of!(DsFloat2Pod, hi) == 0);
    assert!(std::mem::offset_of!(DsFloat2Pod, lo) == 4);

    assert!(std::mem::size_of::<BatchedSparseLuParams>() == 64);
    assert!(std::mem::align_of::<BatchedSparseLuParams>() == 4);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nnz) == 4);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, num_slots) == 8);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, batch_size) == 12);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, slot_stride) == 16);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, work_stride) == 20);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, lane_offset) == 24);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nrhs) == 28);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, min_pivot_f32) == 32);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, mode) == 36);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, write_slots) == 40);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, has_val_pos) == 44);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, target_berr_f32) == 48);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, _pad0) == 52);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, _pad1) == 56);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, _pad2) == 60);
};

// SAFETY: Every POD struct below is `#[repr(C)]` over initialized integer/`f32` scalars with
// zero uninitialized padding and all bit patterns valid.
unsafe impl MetalPod for PodU32Pair {}
unsafe impl MetalPod for PodU16Pair {}
unsafe impl MetalPod for PodU16Quad {}
unsafe impl MetalPod for DsFloat2Pod {}
unsafe impl MetalPod for BatchedSparseLuParams {}

enum UploadedScheduleBuffers {
    CoopSram {
        tg_mem: [(usize, usize); 2],
        slot_src_idx: SharedMetalBuffer,
        diag_slots: SharedMetalBuffer,
        div_ptr: SharedMetalBuffer,
        div_l_ops: SharedMetalBuffer,
        fma_ptr: SharedMetalBuffer,
        fma_ops: SharedMetalBuffer,
        u_col_ptr: SharedMetalBuffer,
        u_col_ops: SharedMetalBuffer,
        row_perm: SharedMetalBuffer,
        col_perm: SharedMetalBuffer,
    },
    CoopSramIr {
        tg_mem: [(usize, usize); 3],
        slot_src_idx: SharedMetalBuffer,
        diag_slots: SharedMetalBuffer,
        div_ptr: SharedMetalBuffer,
        div_l_ops: SharedMetalBuffer,
        fma_ptr: SharedMetalBuffer,
        fma_ops: SharedMetalBuffer,
        u_col_ptr: SharedMetalBuffer,
        u_col_ops: SharedMetalBuffer,
        row_perm: SharedMetalBuffer,
        col_perm: SharedMetalBuffer,
        inv_row_perm: SharedMetalBuffer,
        csr_row_ptr: SharedMetalBuffer,
        csr_col_idx: SharedMetalBuffer,
        csr_val_pos: SharedMetalBuffer,
    },
    DeviceDoolittle {
        slot_src_idx: SharedMetalBuffer,
        slot_row_ptr: SharedMetalBuffer,
        slot_col_idx: SharedMetalBuffer,
        diag_slots: SharedMetalBuffer,
        dot_ptr: SharedMetalBuffer,
        dot_ops: SharedMetalBuffer,
        fwd_ptr: SharedMetalBuffer,
        fwd_ops: SharedMetalBuffer,
        back_ptr: SharedMetalBuffer,
        back_ops: SharedMetalBuffer,
        row_perm: SharedMetalBuffer,
        col_perm: SharedMetalBuffer,
    },
}

pub(super) struct UploadedSparseSchedule {
    ctx: &'static MetalContext,
    pipeline: &'static MetalPipeline,
    io_elem_size: usize,
    slot_elem_size: usize,
    coop_tg_size: usize,
    pub(super) use_coop_sram: bool,
    pub(super) use_gpu_ir: bool,
    bufs: UploadedScheduleBuffers,
}

#[derive(Clone, Copy)]
pub(super) struct SlotBindings<'a> {
    bufs: [MetalBufferBinding<'a>; 19],
    len: usize,
}

#[derive(Clone, Copy)]
pub(super) struct DispatchBuffers<'a> {
    pub(super) vals_in: &'a SharedMetalBuffer,
    pub(super) slots: &'a SharedMetalBuffer,
    pub(super) rhs_io: &'a SharedMetalBuffer,
    pub(super) rhs_work: &'a SharedMetalBuffer,
    pub(super) status_out: &'a SharedMetalBuffer,
}

impl<'a> DispatchBuffers<'a> {
    #[inline]
    pub(super) fn from_chunk_slot(slot: &'a MetalChunkSlot) -> Self {
        Self {
            vals_in: &slot.vals_in,
            slots: &slot.slots,
            rhs_io: &slot.rhs_io,
            rhs_work: &slot.rhs_work,
            status_out: &slot.status,
        }
    }

    #[inline]
    pub(super) fn from_vram_solve(
        vram_vals: &'a SharedMetalBuffer,
        vram_slots: &'a SharedMetalBuffer,
        slot: &'a MetalChunkSlot,
    ) -> Self {
        Self {
            vals_in: vram_vals,
            slots: vram_slots,
            rhs_io: &slot.rhs_io,
            rhs_work: &slot.rhs_work,
            status_out: &slot.status,
        }
    }

    #[inline]
    pub(super) fn from_vram_factor(vram: &'a MetalVramFactorSlot) -> Self {
        Self {
            vals_in: &vram.vals_in,
            slots: &vram.slots,
            rhs_io: &vram.dummy_rhs,
            rhs_work: &vram.dummy_rhs,
            status_out: &vram.status,
        }
    }
}

impl UploadedSparseSchedule {
    #[inline]
    fn simd_threadgroup_width(&self) -> usize {
        let simd = self.pipeline.thread_execution_width().max(32);
        simd.min(self.pipeline.max_threads_per_threadgroup()).max(1)
    }

    pub(super) fn bind_buffers<'a>(
        &'a self,
        bufs: DispatchBuffers<'a>,
        params_buf: &'a SharedMetalBuffer,
    ) -> SlotBindings<'a> {
        let DispatchBuffers {
            vals_in,
            slots,
            rhs_io,
            rhs_work,
            status_out,
        } = bufs;

        let dummy = MetalBufferBinding::new(0, params_buf);

        match &self.bufs {
            UploadedScheduleBuffers::CoopSram {
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
                ..
            } => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, vals_in),
                    MetalBufferBinding::new(11, slots),
                    MetalBufferBinding::new(12, rhs_io),
                    MetalBufferBinding::new(13, status_out),
                    MetalBufferBinding::new(14, params_buf),
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                ],
                len: 15,
            },
            UploadedScheduleBuffers::CoopSramIr {
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
                inv_row_perm,
                csr_row_ptr,
                csr_col_idx,
                csr_val_pos,
                ..
            } => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, inv_row_perm),
                    MetalBufferBinding::new(11, csr_row_ptr),
                    MetalBufferBinding::new(12, csr_col_idx),
                    MetalBufferBinding::new(13, csr_val_pos),
                    MetalBufferBinding::new(14, vals_in),
                    MetalBufferBinding::new(15, slots),
                    MetalBufferBinding::new(16, rhs_io),
                    MetalBufferBinding::new(17, status_out),
                    MetalBufferBinding::new(18, params_buf),
                ],
                len: 19,
            },
            UploadedScheduleBuffers::DeviceDoolittle {
                slot_src_idx,
                slot_row_ptr,
                slot_col_idx,
                diag_slots,
                dot_ptr,
                dot_ops,
                fwd_ptr,
                fwd_ops,
                back_ptr,
                back_ops,
                row_perm,
                col_perm,
            } => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, slot_row_ptr),
                    MetalBufferBinding::new(2, slot_col_idx),
                    MetalBufferBinding::new(3, diag_slots),
                    MetalBufferBinding::new(4, dot_ptr),
                    MetalBufferBinding::new(5, dot_ops),
                    MetalBufferBinding::new(6, fwd_ptr),
                    MetalBufferBinding::new(7, fwd_ops),
                    MetalBufferBinding::new(8, back_ptr),
                    MetalBufferBinding::new(9, back_ops),
                    MetalBufferBinding::new(10, row_perm),
                    MetalBufferBinding::new(11, col_perm),
                    MetalBufferBinding::new(12, vals_in),
                    MetalBufferBinding::new(13, slots),
                    MetalBufferBinding::new(14, rhs_io),
                    MetalBufferBinding::new(15, rhs_work),
                    MetalBufferBinding::new(16, status_out),
                    MetalBufferBinding::new(17, params_buf),
                    dummy,
                ],
                len: 18,
            },
        }
    }

    pub(super) fn dispatch_bound_async<'a>(
        &'a self,
        bindings: &'a SlotBindings<'a>,
        batch_size: usize,
        solve_only: bool,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let coop_tg = if solve_only { 32 } else { self.coop_tg_size };
        let spec = match &self.bufs {
            UploadedScheduleBuffers::CoopSram { tg_mem, .. } => MetalDispatchSpec {
                pipeline: self.pipeline,
                buffers: &bindings.bufs[..bindings.len],
                bytes: &[],
                threadgroup_mem: tg_mem,
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(batch_size),
                threadgroup: MtlSize::new_1d(coop_tg),
                memory_barrier: false,
            },
            UploadedScheduleBuffers::CoopSramIr { tg_mem, .. } => MetalDispatchSpec {
                pipeline: self.pipeline,
                buffers: &bindings.bufs[..bindings.len],
                bytes: &[],
                threadgroup_mem: tg_mem,
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(batch_size),
                threadgroup: MtlSize::new_1d(coop_tg),
                memory_barrier: false,
            },
            UploadedScheduleBuffers::DeviceDoolittle { .. } => {
                let tg = self.simd_threadgroup_width();
                MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &bindings.bufs[..bindings.len],
                    bytes: &[],
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: false,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }
            }
        };

        // SAFETY: All schedule index buffers were compiled and bounds-checked against
        // `(n, nnz, num_slots)`; threadgroup SRAM lengths cover `(num_slots, n)` elements
        // rounded to 16-byte alignment; working buffers and `params_buf` cover `batch_size`
        // circuits; and all GPU-written buffers remain exclusively owned until the returned
        // `MetalFlight` completes.
        unsafe { self.ctx.dispatch_batch_async(&[spec]) }
    }

    pub(super) fn dispatch_timed(
        &self,
        bufs: DispatchBuffers<'_>,
        params: BatchedSparseLuParams,
    ) -> Result<u64, MetalError> {
        let DispatchBuffers {
            vals_in,
            slots,
            rhs_io,
            rhs_work,
            status_out,
        } = bufs;

        let batch_size = params.batch_size as usize;

        match &self.bufs {
            UploadedScheduleBuffers::CoopSram {
                tg_mem,
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
            } => {
                let buffers = [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, vals_in),
                    MetalBufferBinding::new(11, slots),
                    MetalBufferBinding::new(12, rhs_io),
                    MetalBufferBinding::new(13, status_out),
                ];
                let bytes = [MetalBytesBinding::from_pod(14, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: tg_mem,
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(self.coop_tg_size),
                    memory_barrier: false,
                };

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous `execute_batch_timed`.
                let receipt = unsafe { self.ctx.execute_batch_timed(&[spec]) }?;
                Ok(receipt.effective_elapsed_us())
            }
            UploadedScheduleBuffers::CoopSramIr {
                tg_mem,
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
                inv_row_perm,
                csr_row_ptr,
                csr_col_idx,
                csr_val_pos,
            } => {
                let buffers = [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, inv_row_perm),
                    MetalBufferBinding::new(11, csr_row_ptr),
                    MetalBufferBinding::new(12, csr_col_idx),
                    MetalBufferBinding::new(13, csr_val_pos),
                    MetalBufferBinding::new(14, vals_in),
                    MetalBufferBinding::new(15, slots),
                    MetalBufferBinding::new(16, rhs_io),
                    MetalBufferBinding::new(17, status_out),
                ];
                let bytes = [MetalBytesBinding::from_pod(18, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: tg_mem,
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(self.coop_tg_size),
                    memory_barrier: false,
                };

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous `execute_batch_timed`.
                let receipt = unsafe { self.ctx.execute_batch_timed(&[spec]) }?;
                Ok(receipt.effective_elapsed_us())
            }
            UploadedScheduleBuffers::DeviceDoolittle {
                slot_src_idx,
                slot_row_ptr,
                slot_col_idx,
                diag_slots,
                dot_ptr,
                dot_ops,
                fwd_ptr,
                fwd_ops,
                back_ptr,
                back_ops,
                row_perm,
                col_perm,
            } => {
                let tg = self.simd_threadgroup_width();
                let buffers = [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, slot_row_ptr),
                    MetalBufferBinding::new(2, slot_col_idx),
                    MetalBufferBinding::new(3, diag_slots),
                    MetalBufferBinding::new(4, dot_ptr),
                    MetalBufferBinding::new(5, dot_ops),
                    MetalBufferBinding::new(6, fwd_ptr),
                    MetalBufferBinding::new(7, fwd_ops),
                    MetalBufferBinding::new(8, back_ptr),
                    MetalBufferBinding::new(9, back_ops),
                    MetalBufferBinding::new(10, row_perm),
                    MetalBufferBinding::new(11, col_perm),
                    MetalBufferBinding::new(12, vals_in),
                    MetalBufferBinding::new(13, slots),
                    MetalBufferBinding::new(14, rhs_io),
                    MetalBufferBinding::new(15, rhs_work),
                    MetalBufferBinding::new(16, status_out),
                ];
                let bytes = [MetalBytesBinding::from_pod(17, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: false,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                };

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous `execute_batch_timed`.
                let receipt = unsafe { self.ctx.execute_batch_timed(&[spec]) }?;
                Ok(receipt.effective_elapsed_us())
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ChunkSlotAllocSpec {
    io_elem_size: usize,
    slot_elem_size: usize,
    n: usize,
    nnz: usize,
    num_slots: usize,
    chunk_cap: usize,
    nrhs_cap: usize,
}

pub(super) struct MetalChunkSlot {
    pub(super) vals_in: SharedMetalBuffer,
    pub(super) slots: SharedMetalBuffer,
    pub(super) rhs_io: SharedMetalBuffer,
    pub(super) rhs_work: SharedMetalBuffer,
    pub(super) status: SharedMetalBuffer,
    pub(super) params: SharedMetalBuffer,
}

impl MetalChunkSlot {
    fn alloc(ctx: &MetalContext, spec: ChunkSlotAllocSpec) -> Result<Self, MetalError> {
        let ChunkSlotAllocSpec {
            io_elem_size,
            slot_elem_size,
            n,
            nnz,
            num_slots,
            chunk_cap,
            nrhs_cap,
        } = spec;

        let stride = aligned_soa_stride(chunk_cap);
        let overflow = "VRAM buffer byte length overflow";
        let vals_bytes = checked_mul3(stride, nnz.max(1), io_elem_size, overflow)?;
        let slots_bytes = checked_mul3(num_slots.max(1), stride, slot_elem_size, overflow)?;
        let rhs_io_bytes = checked_mul4(stride, nrhs_cap.max(1), n.max(1), io_elem_size, overflow)?;
        let rhs_work_bytes = checked_mul3(n.max(1), stride, slot_elem_size, overflow)?;
        let status_bytes = checked_status_bytes(chunk_cap.max(1))?;

        Ok(Self {
            vals_in: ctx.alloc_shared_bytes(vals_bytes)?,
            slots: ctx.alloc_shared_bytes(slots_bytes)?,
            rhs_io: ctx.alloc_shared_bytes(rhs_io_bytes)?,
            rhs_work: ctx.alloc_shared_bytes(rhs_work_bytes)?,
            status: ctx.alloc_shared_bytes(status_bytes)?,
            params: ctx.alloc_shared_bytes(std::mem::size_of::<BatchedSparseLuParams>())?,
        })
    }

    #[inline]
    pub(super) fn set_params(&mut self, p: BatchedSparseLuParams) {
        self.params.as_mut_slice::<BatchedSparseLuParams>(1)[0] = p;
    }
}

pub(super) struct MetalVramFactorSlot {
    pub(super) vals_in: SharedMetalBuffer,
    pub(super) slots: SharedMetalBuffer,
    pub(super) dummy_rhs: SharedMetalBuffer,
    pub(super) status: SharedMetalBuffer,
}

impl MetalVramFactorSlot {
    fn alloc(
        ctx: &MetalContext,
        io_elem_size: usize,
        slot_elem_size: usize,
        nnz: usize,
        num_slots: usize,
        vram_cap: usize,
    ) -> Result<Self, MetalError> {
        let stride = aligned_soa_stride(vram_cap);
        let overflow = "VRAM buffer byte length overflow";
        let vals_bytes = checked_mul3(stride, nnz.max(1), io_elem_size, overflow)?;
        let slots_bytes = checked_mul3(num_slots.max(1), stride, slot_elem_size, overflow)?;
        let status_bytes = checked_status_bytes(vram_cap.max(1))?;

        Ok(Self {
            vals_in: ctx.alloc_shared_bytes(vals_bytes)?,
            slots: ctx.alloc_shared_bytes(slots_bytes)?,
            dummy_rhs: ctx.alloc_shared_bytes(io_elem_size.max(16))?,
            status: ctx.alloc_shared_bytes(status_bytes)?,
        })
    }
}

pub(super) struct MetalSparseGpuState {
    pub(super) schedule: UploadedSparseSchedule,
    pub(super) ping_pong: [MetalChunkSlot; 2],
    pub(super) ping_pong_chunk_cap: usize,
    pub(super) ping_pong_nrhs_cap: usize,
    pub(super) vram: MetalVramFactorSlot,
    pub(super) vram_batch_cap: usize,
}

impl MetalSparseGpuState {
    pub(super) fn ensure_ping_pong_capacity(
        &mut self,
        n: usize,
        nnz: usize,
        num_slots: usize,
        need_chunk: usize,
        need_nrhs: usize,
        realloc_counter: &mut usize,
    ) -> Result<(), MetalError> {
        let req_chunk = need_chunk.max(1);
        let req_nrhs = need_nrhs.max(1);

        if req_chunk <= self.ping_pong_chunk_cap && req_nrhs <= self.ping_pong_nrhs_cap {
            return Ok(());
        }

        let new_chunk = req_chunk.max(self.ping_pong_chunk_cap);
        let new_nrhs = req_nrhs.max(self.ping_pong_nrhs_cap);
        let ctx = self.schedule.ctx;
        let spec = ChunkSlotAllocSpec {
            io_elem_size: self.schedule.io_elem_size,
            slot_elem_size: self.schedule.slot_elem_size,
            n,
            nnz,
            num_slots,
            chunk_cap: new_chunk,
            nrhs_cap: new_nrhs,
        };

        self.ping_pong = [
            MetalChunkSlot::alloc(ctx, spec)?,
            MetalChunkSlot::alloc(ctx, spec)?,
        ];
        self.ping_pong_chunk_cap = new_chunk;
        self.ping_pong_nrhs_cap = new_nrhs;
        *realloc_counter += 1;

        Ok(())
    }

    pub(super) fn ensure_vram_capacity(
        &mut self,
        nnz: usize,
        num_slots: usize,
        need_batch: usize,
        realloc_counter: &mut usize,
    ) -> Result<(), MetalError> {
        let req_batch = need_batch.max(1);

        if req_batch <= self.vram_batch_cap {
            return Ok(());
        }

        let ctx = self.schedule.ctx;
        let io_elem_size = self.schedule.io_elem_size;
        let slot_elem_size = self.schedule.slot_elem_size;

        self.vram = MetalVramFactorSlot::alloc(
            ctx,
            io_elem_size,
            slot_elem_size,
            nnz,
            num_slots,
            req_batch,
        )?;
        self.vram_batch_cap = req_batch;
        *realloc_counter += 1;

        Ok(())
    }
}

pub(super) struct CsrResidualMap {
    pub(super) row_ptr: Vec<usize>,
    pub(super) col_idx: Vec<usize>,
    pub(super) val_pos: Vec<usize>,
}

impl CsrResidualMap {
    pub(super) fn from_pattern(pattern: &CompressedPattern<u32>) -> Self {
        let n = pattern.nrows();
        let nnz = pattern.nnz();

        match pattern.major() {
            Major::Row => Self {
                row_ptr: pattern.ptrs().iter().map(|&p| p as usize).collect(),
                col_idx: pattern.indices().iter().map(|&c| c as usize).collect(),
                val_pos: Vec::new(),
            },
            Major::Col => {
                let ptrs = pattern.ptrs();
                let indices = pattern.indices();
                let mut counts = vec![0usize; n];
                for &r in indices {
                    counts[r as usize] += 1;
                }

                let mut row_ptr = Vec::with_capacity(n + 1);
                let mut total = 0usize;
                row_ptr.push(0);
                for &c in &counts {
                    total += c;
                    row_ptr.push(total);
                }

                let mut cursor = row_ptr[..n].to_vec();
                let mut col_idx = vec![0usize; nnz];
                let mut val_pos = vec![0usize; nnz];

                for c in 0..n {
                    let start = ptrs[c] as usize;
                    let end = ptrs[c + 1] as usize;
                    for (off, &r) in indices[start..end].iter().enumerate() {
                        let dst = cursor[r as usize];
                        col_idx[dst] = c;
                        val_pos[dst] = start + off;
                        cursor[r as usize] = dst + 1;
                    }
                }

                Self {
                    row_ptr,
                    col_idx,
                    val_pos,
                }
            }
        }
    }
}

pub(super) fn try_init_gpu_state(
    tape: &BatchRefactorTape,
    pattern_slots: &[u32],
    csr_map: &CsrResidualMap,
    nnz: usize,
    options: BatchedSparseLuOptions,
) -> Result<MetalSparseGpuState, MetalError> {
    let Some(ctx) = MetalContext::global() else {
        return Err(MetalError::Unavailable);
    };

    let pipes = batched_sparse_lu_pipelines(ctx)?;
    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let slot_elem_size = options.precision.elem_size();
    let ds_elem_size = options.precision.to_ds_domain().elem_size();

    let overflow = "VRAM buffer byte length overflow";
    let single_slots_bytes = checked_mul2(num_slots.max(1), slot_elem_size, overflow)?;
    let single_rhs_bytes = checked_mul2(n.max(1), slot_elem_size, overflow)?;
    let tg_slots_bytes = single_slots_bytes.next_multiple_of(16);
    let tg_rhs_bytes = single_rhs_bytes.next_multiple_of(16);
    let tg_x_bytes = checked_mul2(n.max(1), ds_elem_size, overflow)?.next_multiple_of(16);

    let want_gpu_ir = options.polish_fp64
        && matches!(
            options.precision,
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::Complex32
        );

    let coop_ir_pipe: &'static MetalPipeline = match options.precision {
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            &pipes.coop_f32_ir_pipe
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            &pipes.coop_c32_ir_pipe
        }
    };
    let coop_pipe: &'static MetalPipeline = match options.precision {
        BatchedSparsePrecision::Fp32 => &pipes.coop_f32_pipe,
        BatchedSparsePrecision::DoubleSingle => &pipes.coop_ds_pipe,
        BatchedSparsePrecision::Complex32 => &pipes.coop_c32_pipe,
        BatchedSparsePrecision::DoubleSingleComplex => &pipes.coop_dsc_pipe,
    };

    let fits_u16 = n <= u16::MAX as usize && num_slots <= u16::MAX as usize;
    let use_gpu_ir = want_gpu_ir
        && n > 0
        && fits_u16
        && coop_ir_pipe.thread_execution_width() == 32
        && coop_ir_pipe.max_threads_per_threadgroup() >= 32
        && tg_slots_bytes
            .saturating_add(tg_rhs_bytes)
            .saturating_add(tg_x_bytes)
            <= 28 * 1024;
    let use_coop_sram = use_gpu_ir
        || (n > 0
            && fits_u16
            && coop_pipe.thread_execution_width() == 32
            && coop_pipe.max_threads_per_threadgroup() >= 32
            && tg_slots_bytes.saturating_add(tg_rhs_bytes) <= 28 * 1024);

    let io_elem_size = if use_gpu_ir {
        ds_elem_size
    } else {
        slot_elem_size
    };

    let (pipeline, bufs) = if use_gpu_ir {
        let slot_src_idx = build_slot_src_idx(num_slots, pattern_slots);
        let div_l_ops = build_coop_div_l_ops_u16(tape);
        let (u_col_ptr, u_col_ops) =
            build_coop_u_col_ops_u16(tape).map_err(|_| MetalError::InvalidArgument {
                message: "cooperative U column op count overflow".into(),
            })?;
        let fma_pod: Vec<PodU16Quad> = tape
            .fma_ops()
            .iter()
            .map(|op| PodU16Quad {
                dst_slot: op.dst_slot as u16,
                l_slot: op.l_slot as u16,
                u_slot: op.u_slot as u16,
                _pad: 0,
            })
            .collect();

        let mut inv_row_perm = vec![0u32; n];
        for (piv_r, &orig_r) in tape.row_perm().iter().enumerate() {
            inv_row_perm[orig_r as usize] = piv_r as u32;
        }
        let csr_row_ptr_u32: Vec<u32> = csr_map.row_ptr.iter().map(|&v| v as u32).collect();
        let csr_col_idx_u32: Vec<u32> = csr_map.col_idx.iter().map(|&v| v as u32).collect();
        let csr_val_pos_u32: Vec<u32> = csr_map.val_pos.iter().map(|&v| v as u32).collect();

        let bufs = UploadedScheduleBuffers::CoopSramIr {
            tg_mem: [
                (0usize, tg_slots_bytes),
                (1usize, tg_rhs_bytes),
                (2usize, tg_x_bytes),
            ],
            slot_src_idx: upload_nonempty(ctx, &slot_src_idx)?,
            diag_slots: upload_nonempty(ctx, tape.diag_slots())?,
            div_ptr: upload_nonempty(ctx, tape.div_ptr())?,
            div_l_ops: upload_nonempty(ctx, &div_l_ops)?,
            fma_ptr: upload_nonempty(ctx, tape.fma_ptr())?,
            fma_ops: upload_nonempty(ctx, &fma_pod)?,
            u_col_ptr: upload_nonempty(ctx, &u_col_ptr)?,
            u_col_ops: upload_nonempty(ctx, &u_col_ops)?,
            row_perm: upload_nonempty(ctx, tape.row_perm())?,
            col_perm: upload_nonempty(ctx, tape.col_perm())?,
            inv_row_perm: upload_nonempty(ctx, &inv_row_perm)?,
            csr_row_ptr: upload_nonempty(ctx, &csr_row_ptr_u32)?,
            csr_col_idx: upload_nonempty(ctx, &csr_col_idx_u32)?,
            csr_val_pos: upload_nonempty(ctx, &csr_val_pos_u32)?,
        };

        (coop_ir_pipe, bufs)
    } else if use_coop_sram {
        let slot_src_idx = build_slot_src_idx(num_slots, pattern_slots);
        let div_l_ops = build_coop_div_l_ops_u16(tape);
        let (u_col_ptr, u_col_ops) =
            build_coop_u_col_ops_u16(tape).map_err(|_| MetalError::InvalidArgument {
                message: "cooperative U column op count overflow".into(),
            })?;
        let fma_pod: Vec<PodU16Quad> = tape
            .fma_ops()
            .iter()
            .map(|op| PodU16Quad {
                dst_slot: op.dst_slot as u16,
                l_slot: op.l_slot as u16,
                u_slot: op.u_slot as u16,
                _pad: 0,
            })
            .collect();

        let bufs = UploadedScheduleBuffers::CoopSram {
            tg_mem: [(0usize, tg_slots_bytes), (1usize, tg_rhs_bytes)],
            slot_src_idx: upload_nonempty(ctx, &slot_src_idx)?,
            diag_slots: upload_nonempty(ctx, tape.diag_slots())?,
            div_ptr: upload_nonempty(ctx, tape.div_ptr())?,
            div_l_ops: upload_nonempty(ctx, &div_l_ops)?,
            fma_ptr: upload_nonempty(ctx, tape.fma_ptr())?,
            fma_ops: upload_nonempty(ctx, &fma_pod)?,
            u_col_ptr: upload_nonempty(ctx, &u_col_ptr)?,
            u_col_ops: upload_nonempty(ctx, &u_col_ops)?,
            row_perm: upload_nonempty(ctx, tape.row_perm())?,
            col_perm: upload_nonempty(ctx, tape.col_perm())?,
        };

        (coop_pipe, bufs)
    } else {
        let pipe: &'static MetalPipeline = match options.precision {
            BatchedSparsePrecision::Fp32 => &pipes.f32_pipe,
            BatchedSparsePrecision::DoubleSingle => &pipes.ds_pipe,
            BatchedSparsePrecision::Complex32 => &pipes.c32_pipe,
            BatchedSparsePrecision::DoubleSingleComplex => &pipes.dsc_pipe,
        };
        let slot_src_idx = build_slot_src_idx(num_slots, pattern_slots);
        let fwd_ptr =
            build_fwd_ptr(n, tape.fwd_ops()).map_err(|_| MetalError::InvalidArgument {
                message: "Doolittle fwd_ptr overflow".into(),
            })?;
        let (dot_ptr, dot_ops) = build_doolittle_dots(num_slots, tape.fma_ops()).map_err(|_| {
            MetalError::InvalidArgument {
                message: "Doolittle dot_ops overflow".into(),
            }
        })?;
        let fwd_pairs: Vec<PodU32Pair> = tape
            .fwd_ops()
            .iter()
            .map(|op| PodU32Pair {
                x: op.src_row,
                y: op.slot,
            })
            .collect();
        let back_pairs: Vec<PodU32Pair> = tape
            .back_ops()
            .iter()
            .map(|op| PodU32Pair {
                x: op.src_row,
                y: op.slot,
            })
            .collect();

        let bufs = UploadedScheduleBuffers::DeviceDoolittle {
            slot_src_idx: upload_nonempty(ctx, &slot_src_idx)?,
            slot_row_ptr: upload_nonempty(ctx, tape.slot_row_ptr())?,
            slot_col_idx: upload_nonempty(ctx, tape.slot_col_idx())?,
            diag_slots: upload_nonempty(ctx, tape.diag_slots())?,
            dot_ptr: upload_nonempty(ctx, &dot_ptr)?,
            dot_ops: upload_nonempty(ctx, &dot_ops)?,
            fwd_ptr: upload_nonempty(ctx, &fwd_ptr)?,
            fwd_ops: upload_nonempty(ctx, &fwd_pairs)?,
            back_ptr: upload_nonempty(ctx, tape.back_ptr())?,
            back_ops: upload_nonempty(ctx, &back_pairs)?,
            row_perm: upload_nonempty(ctx, tape.row_perm())?,
            col_perm: upload_nonempty(ctx, tape.col_perm())?,
        };

        (pipe, bufs)
    };

    let coop_tg_size = 32usize;

    let schedule = UploadedSparseSchedule {
        ctx,
        pipeline,
        io_elem_size,
        slot_elem_size,
        coop_tg_size,
        use_coop_sram,
        use_gpu_ir,
        bufs,
    };

    let ping_pong_chunk_cap = options.chunk_size.min(options.max_batch_size).max(1);
    let ping_pong_nrhs_cap = options.max_nrhs.max(1);
    let vram_batch_cap = options.max_batch_size.max(1);

    let chunk_spec = ChunkSlotAllocSpec {
        io_elem_size,
        slot_elem_size,
        n,
        nnz,
        num_slots,
        chunk_cap: ping_pong_chunk_cap,
        nrhs_cap: ping_pong_nrhs_cap,
    };

    let ping_pong = [
        MetalChunkSlot::alloc(ctx, chunk_spec)?,
        MetalChunkSlot::alloc(ctx, chunk_spec)?,
    ];
    let vram = MetalVramFactorSlot::alloc(
        ctx,
        io_elem_size,
        slot_elem_size,
        nnz,
        num_slots,
        vram_batch_cap,
    )?;

    Ok(MetalSparseGpuState {
        schedule,
        ping_pong,
        ping_pong_chunk_cap,
        ping_pong_nrhs_cap,
        vram,
        vram_batch_cap,
    })
}

fn build_coop_div_l_ops_u16(tape: &BatchRefactorTape) -> Vec<PodU16Pair> {
    let mut slot_row = vec![0u16; tape.num_slots()];
    let row_ptr = tape.slot_row_ptr();

    for r in 0..tape.nrows() {
        let rs = row_ptr[r] as usize;
        let re = row_ptr[r + 1] as usize;
        slot_row[rs..re].fill(r as u16);
    }

    tape.div_ops()
        .iter()
        .map(|op| PodU16Pair {
            x: slot_row[op.dst_slot as usize],
            y: op.dst_slot as u16,
        })
        .collect()
}

fn build_coop_u_col_ops_u16(
    tape: &BatchRefactorTape,
) -> Result<(Vec<u32>, Vec<PodU16Pair>), SolveError> {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag_slots = tape.diag_slots();

    let mut counts = vec![0u32; n];
    for r in 0..n {
        let u_start = diag_slots[r] as usize + 1;
        let u_end = row_ptr[r + 1] as usize;
        for &c in &col_idx[u_start..u_end] {
            let step = n - 1 - c as usize;
            counts[step] = counts[step]
                .checked_add(1)
                .ok_or(StructureError::IndexOverflow)?;
        }
    }

    let mut u_col_ptr = Vec::with_capacity(n + 1);
    let mut total = 0u32;
    u_col_ptr.push(0u32);
    for &cnt in &counts {
        total = total
            .checked_add(cnt)
            .ok_or(StructureError::IndexOverflow)?;
        u_col_ptr.push(total);
    }

    let mut cursor = u_col_ptr[..n].to_vec();
    let mut u_col_ops = vec![PodU16Pair::default(); total as usize];
    for r in 0..n {
        let u_start = diag_slots[r] as usize + 1;
        let u_end = row_ptr[r + 1] as usize;
        for (off, &c) in col_idx[u_start..u_end].iter().enumerate() {
            let step = n - 1 - c as usize;
            let pos = cursor[step] as usize;
            u_col_ops[pos] = PodU16Pair {
                x: r as u16,
                y: (u_start + off) as u16,
            };
            cursor[step] += 1;
        }
    }

    Ok((u_col_ptr, u_col_ops))
}

fn build_slot_src_idx(num_slots: usize, pattern_slots: &[u32]) -> Vec<u32> {
    let mut slot_src_idx = vec![u32::MAX; num_slots];
    for (j, &slot) in pattern_slots.iter().enumerate() {
        slot_src_idx[slot as usize] = j as u32;
    }
    slot_src_idx
}

fn build_doolittle_dots(
    num_slots: usize,
    fma_ops: &[TapeFmaOp],
) -> Result<(Vec<u32>, Vec<PodU32Pair>), SolveError> {
    let mut counts = vec![0u32; num_slots];
    for op in fma_ops {
        counts[op.dst_slot as usize] = counts[op.dst_slot as usize]
            .checked_add(1)
            .ok_or(StructureError::IndexOverflow)?;
    }

    let mut dot_ptr = Vec::with_capacity(num_slots + 1);
    let mut total = 0u32;
    dot_ptr.push(0u32);
    for &c in &counts {
        total = total.checked_add(c).ok_or(StructureError::IndexOverflow)?;
        dot_ptr.push(total);
    }

    let mut cursor = dot_ptr[..num_slots].to_vec();
    let mut dot_ops = vec![PodU32Pair::default(); fma_ops.len()];
    for op in fma_ops {
        let dst = op.dst_slot as usize;
        let pos = cursor[dst] as usize;
        dot_ops[pos] = PodU32Pair {
            x: op.l_slot,
            y: op.u_slot,
        };
        cursor[dst] += 1;
    }

    Ok((dot_ptr, dot_ops))
}

pub(super) fn convert_pattern_to_u32<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<CompressedPattern<u32>, SolveError> {
    let mut ptrs = Vec::with_capacity(pattern.ptrs().len());
    for &p in pattern.ptrs() {
        let pu = p.try_to_usize().ok_or(StructureError::IndexOverflow)?;
        let p32 = u32::try_from(pu).map_err(|_| StructureError::IndexOverflow)?;
        ptrs.push(p32);
    }

    let mut indices = Vec::with_capacity(pattern.indices().len());
    for &idx in pattern.indices() {
        let iu = idx.try_to_usize().ok_or(StructureError::IndexOverflow)?;
        let i32_val = u32::try_from(iu).map_err(|_| StructureError::IndexOverflow)?;
        indices.push(i32_val);
    }

    Ok(CompressedPattern::new(
        pattern.major(),
        pattern.nrows(),
        pattern.ncols(),
        ptrs,
        indices,
    )?)
}

fn build_fwd_ptr(n: usize, fwd_ops: &[TapeTriOp]) -> Result<Vec<u32>, SolveError> {
    let mut ptr = vec![0u32; n + 1];
    let mut cursor = 0usize;

    for (r, slot) in ptr.iter_mut().enumerate().take(n) {
        *slot = u32::try_from(cursor).map_err(|_| StructureError::IndexOverflow)?;
        while cursor < fwd_ops.len() && fwd_ops[cursor].dst_row as usize == r {
            cursor += 1;
        }
    }

    ptr[n] = u32::try_from(fwd_ops.len()).map_err(|_| StructureError::IndexOverflow)?;
    debug_assert_eq!(cursor, fwd_ops.len());
    Ok(ptr)
}
