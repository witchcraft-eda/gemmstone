//! GPU schedule compilation, POD uniform descriptors, persistent VRAM/ping-pong arenas, and
//! low-level Metal compute dispatch bindings for [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchReceipt, MetalDispatchSpec,
    MetalError, MetalFlight, MetalPipeline, MetalPod, MtlSize, SharedMetalBuffer, ds_to_f64,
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
use crate::telemetry::{
    JobPriority, dispatch_specs_async_with_priority, execute_specs_with_priority,
};

use super::shaders::batched_sparse_lu_pipelines;
use super::{BatchedSparseLuOptions, BatchedSparsePrecision};

/// `#[repr(C, align(8))]` pair of `u32` indices matching MSL `uint2`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU32Pair {
    x: u32,
    y: u32,
}

/// `#[repr(C, align(16))]` quadruple of `u32` level offsets matching MSL `uint4`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU32Quad {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}

/// `#[repr(C, align(4))]` pair of `u16` indices matching MSL `ushort2`.
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU16Pair {
    x: u16,
    y: u16,
}

/// `#[repr(C, align(8))]` compact 16-bit wave op triple matching MSL `ushort4`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU16Quad {
    x: u16,
    y: u16,
    z: u16,
    w: u16,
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

/// Uniform dispatch descriptor bound at `[[buffer(24)]]` (level-set cooperative SRAM / IR)
/// or `[[buffer(17)]]` (device-memory Doolittle fallback).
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
    pub(super) num_elim_levels: u32,
    pub(super) num_fwd_levels: u32,
    pub(super) num_back_levels: u32,
}

const _: () = {
    assert!(std::mem::size_of::<PodU32Pair>() == 8);
    assert!(std::mem::align_of::<PodU32Pair>() == 8);
    assert!(std::mem::offset_of!(PodU32Pair, x) == 0);
    assert!(std::mem::offset_of!(PodU32Pair, y) == 4);

    assert!(std::mem::size_of::<PodU32Quad>() == 16);
    assert!(std::mem::align_of::<PodU32Quad>() == 16);
    assert!(std::mem::offset_of!(PodU32Quad, x) == 0);
    assert!(std::mem::offset_of!(PodU32Quad, y) == 4);
    assert!(std::mem::offset_of!(PodU32Quad, z) == 8);
    assert!(std::mem::offset_of!(PodU32Quad, w) == 12);

    assert!(std::mem::size_of::<PodU16Pair>() == 4);
    assert!(std::mem::align_of::<PodU16Pair>() == 4);
    assert!(std::mem::offset_of!(PodU16Pair, x) == 0);
    assert!(std::mem::offset_of!(PodU16Pair, y) == 2);

    assert!(std::mem::size_of::<PodU16Quad>() == 8);
    assert!(std::mem::align_of::<PodU16Quad>() == 8);
    assert!(std::mem::offset_of!(PodU16Quad, x) == 0);
    assert!(std::mem::offset_of!(PodU16Quad, y) == 2);
    assert!(std::mem::offset_of!(PodU16Quad, z) == 4);
    assert!(std::mem::offset_of!(PodU16Quad, w) == 6);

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
    assert!(std::mem::offset_of!(BatchedSparseLuParams, num_elim_levels) == 52);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, num_fwd_levels) == 56);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, num_back_levels) == 60);
};

// SAFETY: Every POD struct below is `#[repr(C)]` over initialized integer/`f32` scalars with
// zero uninitialized padding and all bit patterns valid.
unsafe impl MetalPod for PodU32Pair {}
unsafe impl MetalPod for PodU32Quad {}
unsafe impl MetalPod for PodU16Pair {}
unsafe impl MetalPod for PodU16Quad {}
unsafe impl MetalPod for DsFloat2Pod {}
unsafe impl MetalPod for BatchedSparseLuParams {}

struct CoopLevelSetBuffers {
    tg_mem: [(usize, usize); 3],
    tg_mem_len: usize,
    slot_src_idx: SharedMetalBuffer,
    diag_slots: SharedMetalBuffer,
    elim_lvl_meta: SharedMetalBuffer,
    piv_lvl_slots: SharedMetalBuffer,
    div_lvl_ops: SharedMetalBuffer,
    fma_wave_ptr: SharedMetalBuffer,
    fma_wave_ops: SharedMetalBuffer,
    fwd_wave_ptr: SharedMetalBuffer,
    fwd_wave_ops: SharedMetalBuffer,
    back_wave_meta: SharedMetalBuffer,
    back_scale_rows: SharedMetalBuffer,
    back_wave_ops: SharedMetalBuffer,
    row_perm: SharedMetalBuffer,
    col_perm: SharedMetalBuffer,
    aux_perm: SharedMetalBuffer,
    csr_row_ptr: SharedMetalBuffer,
    csr_col_idx: SharedMetalBuffer,
    csr_val_pos: SharedMetalBuffer,
}

struct DeviceDoolittleBuffers {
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
}

enum UploadedScheduleBuffers {
    CoopLevelSet(Box<CoopLevelSetBuffers>),
    DeviceDoolittle(Box<DeviceDoolittleBuffers>),
}

pub(super) struct UploadedSparseSchedule {
    ctx: &'static MetalContext,
    pipeline: &'static MetalPipeline,
    io_elem_size: usize,
    slot_elem_size: usize,
    pub(super) priority: Option<JobPriority>,
    pub(super) use_coop_sram: bool,
    pub(super) use_gpu_ir: bool,
    pub(super) num_elim_levels: u32,
    pub(super) num_fwd_levels: u32,
    pub(super) num_back_levels: u32,
    bufs: UploadedScheduleBuffers,
}

#[derive(Clone, Copy)]
pub(super) struct SlotBindings<'a> {
    bufs: [MetalBufferBinding<'a>; 24],
    len: usize,
}

#[derive(Clone, Copy)]
pub(super) struct DispatchBuffers<'a> {
    pub(super) vals_in: &'a SharedMetalBuffer,
    pub(super) slots: &'a SharedMetalBuffer,
    pub(super) rhs_io: &'a SharedMetalBuffer,
    pub(super) rhs_work: &'a SharedMetalBuffer,
    pub(super) status_out: &'a SharedMetalBuffer,
    pub(super) berr_out: &'a SharedMetalBuffer,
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
            berr_out: &slot.berr_out,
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
            berr_out: &slot.berr_out,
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
            berr_out: &vram.dummy_berr,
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
            berr_out,
        } = bufs;

        let dummy = MetalBufferBinding::new(0, params_buf);

        match &self.bufs {
            UploadedScheduleBuffers::CoopLevelSet(b) => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, &b.slot_src_idx),
                    MetalBufferBinding::new(1, &b.diag_slots),
                    MetalBufferBinding::new(2, &b.elim_lvl_meta),
                    MetalBufferBinding::new(3, &b.piv_lvl_slots),
                    MetalBufferBinding::new(4, &b.div_lvl_ops),
                    MetalBufferBinding::new(5, &b.fma_wave_ptr),
                    MetalBufferBinding::new(6, &b.fma_wave_ops),
                    MetalBufferBinding::new(7, &b.fwd_wave_ptr),
                    MetalBufferBinding::new(8, &b.fwd_wave_ops),
                    MetalBufferBinding::new(9, &b.back_wave_meta),
                    MetalBufferBinding::new(10, &b.back_scale_rows),
                    MetalBufferBinding::new(11, &b.back_wave_ops),
                    MetalBufferBinding::new(12, &b.row_perm),
                    MetalBufferBinding::new(13, &b.col_perm),
                    MetalBufferBinding::new(14, &b.aux_perm),
                    MetalBufferBinding::new(15, &b.csr_row_ptr),
                    MetalBufferBinding::new(16, &b.csr_col_idx),
                    MetalBufferBinding::new(17, &b.csr_val_pos),
                    MetalBufferBinding::new(18, vals_in),
                    MetalBufferBinding::new(19, slots),
                    MetalBufferBinding::new(20, rhs_io),
                    MetalBufferBinding::new(21, status_out),
                    MetalBufferBinding::new(22, berr_out),
                    MetalBufferBinding::new(23, params_buf),
                ],
                len: 24,
            },
            UploadedScheduleBuffers::DeviceDoolittle(b) => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, &b.slot_src_idx),
                    MetalBufferBinding::new(1, &b.slot_row_ptr),
                    MetalBufferBinding::new(2, &b.slot_col_idx),
                    MetalBufferBinding::new(3, &b.diag_slots),
                    MetalBufferBinding::new(4, &b.dot_ptr),
                    MetalBufferBinding::new(5, &b.dot_ops),
                    MetalBufferBinding::new(6, &b.fwd_ptr),
                    MetalBufferBinding::new(7, &b.fwd_ops),
                    MetalBufferBinding::new(8, &b.back_ptr),
                    MetalBufferBinding::new(9, &b.back_ops),
                    MetalBufferBinding::new(10, &b.row_perm),
                    MetalBufferBinding::new(11, &b.col_perm),
                    MetalBufferBinding::new(12, vals_in),
                    MetalBufferBinding::new(13, slots),
                    MetalBufferBinding::new(14, rhs_io),
                    MetalBufferBinding::new(15, rhs_work),
                    MetalBufferBinding::new(16, status_out),
                    MetalBufferBinding::new(17, params_buf),
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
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
        _solve_only: bool,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let spec = match &self.bufs {
            UploadedScheduleBuffers::CoopLevelSet(b) => MetalDispatchSpec {
                pipeline: self.pipeline,
                buffers: &bindings.bufs[..bindings.len],
                bytes: &[],
                threadgroup_mem: &b.tg_mem[..b.tg_mem_len],
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(batch_size),
                threadgroup: MtlSize::new_1d(32),
                memory_barrier: false,
            },
            UploadedScheduleBuffers::DeviceDoolittle(_) => {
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
        // `(n, nnz, num_slots)`; threadgroup SRAM lengths cover `(num_slots, n[, n])` elements
        // rounded to 16-byte alignment; working buffers and `params_buf` cover `batch_size`
        // circuits; and all GPU-written buffers remain exclusively owned until the returned
        // `MetalFlight` completes.
        unsafe { dispatch_specs_async_with_priority(self.ctx, &[spec], self.priority) }
    }

    pub(super) fn dispatch_timed(
        &self,
        bufs: DispatchBuffers<'_>,
        params: BatchedSparseLuParams,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        let DispatchBuffers {
            vals_in,
            slots,
            rhs_io,
            rhs_work,
            status_out,
            berr_out,
        } = bufs;

        let batch_size = params.batch_size as usize;

        match &self.bufs {
            UploadedScheduleBuffers::CoopLevelSet(b) => {
                let buffers = [
                    MetalBufferBinding::new(0, &b.slot_src_idx),
                    MetalBufferBinding::new(1, &b.diag_slots),
                    MetalBufferBinding::new(2, &b.elim_lvl_meta),
                    MetalBufferBinding::new(3, &b.piv_lvl_slots),
                    MetalBufferBinding::new(4, &b.div_lvl_ops),
                    MetalBufferBinding::new(5, &b.fma_wave_ptr),
                    MetalBufferBinding::new(6, &b.fma_wave_ops),
                    MetalBufferBinding::new(7, &b.fwd_wave_ptr),
                    MetalBufferBinding::new(8, &b.fwd_wave_ops),
                    MetalBufferBinding::new(9, &b.back_wave_meta),
                    MetalBufferBinding::new(10, &b.back_scale_rows),
                    MetalBufferBinding::new(11, &b.back_wave_ops),
                    MetalBufferBinding::new(12, &b.row_perm),
                    MetalBufferBinding::new(13, &b.col_perm),
                    MetalBufferBinding::new(14, &b.aux_perm),
                    MetalBufferBinding::new(15, &b.csr_row_ptr),
                    MetalBufferBinding::new(16, &b.csr_col_idx),
                    MetalBufferBinding::new(17, &b.csr_val_pos),
                    MetalBufferBinding::new(18, vals_in),
                    MetalBufferBinding::new(19, slots),
                    MetalBufferBinding::new(20, rhs_io),
                    MetalBufferBinding::new(21, status_out),
                    MetalBufferBinding::new(22, berr_out),
                ];
                let bytes = [MetalBytesBinding::from_pod(23, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &b.tg_mem[..b.tg_mem_len],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(32),
                    memory_barrier: false,
                };

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous timed dispatch.
                unsafe { execute_specs_with_priority(self.ctx, &[spec], self.priority) }
            }
            UploadedScheduleBuffers::DeviceDoolittle(b) => {
                let tg = self.simd_threadgroup_width();
                let buffers = [
                    MetalBufferBinding::new(0, &b.slot_src_idx),
                    MetalBufferBinding::new(1, &b.slot_row_ptr),
                    MetalBufferBinding::new(2, &b.slot_col_idx),
                    MetalBufferBinding::new(3, &b.diag_slots),
                    MetalBufferBinding::new(4, &b.dot_ptr),
                    MetalBufferBinding::new(5, &b.dot_ops),
                    MetalBufferBinding::new(6, &b.fwd_ptr),
                    MetalBufferBinding::new(7, &b.fwd_ops),
                    MetalBufferBinding::new(8, &b.back_ptr),
                    MetalBufferBinding::new(9, &b.back_ops),
                    MetalBufferBinding::new(10, &b.row_perm),
                    MetalBufferBinding::new(11, &b.col_perm),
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

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous timed dispatch.
                unsafe { execute_specs_with_priority(self.ctx, &[spec], self.priority) }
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
    pub(super) berr_out: SharedMetalBuffer,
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
        let berr_bytes = checked_mul2(chunk_cap.max(1), std::mem::size_of::<f32>(), overflow)?;

        Ok(Self {
            vals_in: ctx.alloc_shared_bytes(vals_bytes)?,
            slots: ctx.alloc_shared_bytes(slots_bytes)?,
            rhs_io: ctx.alloc_shared_bytes(rhs_io_bytes)?,
            rhs_work: ctx.alloc_shared_bytes(rhs_work_bytes)?,
            status: ctx.alloc_shared_bytes(status_bytes)?,
            berr_out: ctx.alloc_shared_bytes(berr_bytes)?,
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
    pub(super) dummy_berr: SharedMetalBuffer,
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
            dummy_berr: ctx.alloc_shared_bytes(16)?,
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
    let single_x_bytes = checked_mul2(n.max(1), ds_elem_size, overflow)?;
    let tg_slots_bytes = single_slots_bytes.next_multiple_of(16);
    let tg_rhs_bytes = single_rhs_bytes.next_multiple_of(16);
    let tg_x_bytes = single_x_bytes.next_multiple_of(16);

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
            <= 32 * 1024;
    let use_coop_sram = use_gpu_ir
        || (n > 0
            && fits_u16
            && coop_pipe.thread_execution_width() == 32
            && coop_pipe.max_threads_per_threadgroup() >= 32
            && tg_slots_bytes.saturating_add(tg_rhs_bytes) <= 32 * 1024);

    let io_elem_size = if use_gpu_ir {
        ds_elem_size
    } else {
        slot_elem_size
    };

    let (pipeline, bufs, num_elim_levels, num_fwd_levels, num_back_levels) = if use_coop_sram {
        let slot_src_idx = build_slot_src_idx(num_slots, pattern_slots);
        let lvl = build_coop_level_schedule(tape).map_err(|_| MetalError::InvalidArgument {
            message: "cooperative level-set schedule index overflow".into(),
        })?;

        let (tg_mem, tg_mem_len, chosen_pipe) = if use_gpu_ir {
            (
                [
                    (0usize, tg_slots_bytes),
                    (1usize, tg_rhs_bytes),
                    (2usize, tg_x_bytes),
                ],
                3usize,
                coop_ir_pipe,
            )
        } else {
            (
                [
                    (0usize, tg_slots_bytes),
                    (1usize, tg_rhs_bytes),
                    (0usize, 0usize),
                ],
                2usize,
                coop_pipe,
            )
        };

        let aux_perm_vec: Vec<u32> = if use_gpu_ir {
            let mut inv_row_perm = vec![0u32; n];
            for (piv_r, &orig_r) in tape.row_perm().iter().enumerate() {
                inv_row_perm[orig_r as usize] = piv_r as u32;
            }
            inv_row_perm
        } else {
            let mut inv_col_perm = vec![0u32; n];
            for (piv_c, &orig_c) in tape.col_perm().iter().enumerate() {
                inv_col_perm[orig_c as usize] = piv_c as u32;
            }
            inv_col_perm
        };

        let csr_row_ptr_u32: Vec<u32> = csr_map.row_ptr.iter().map(|&v| v as u32).collect();
        let csr_col_idx_u32: Vec<u32> = if use_gpu_ir {
            csr_map.col_idx.iter().map(|&v| v as u32).collect()
        } else {
            // Pre-bake `inv_col_perm[c]` into `csr_col_idx` so non-IR `cberr` indexes `tg_rhs`
            // directly without a dependent indirect load per nonzero.
            csr_map.col_idx.iter().map(|&c| aux_perm_vec[c]).collect()
        };
        let csr_val_pos_u32: Vec<u32> = csr_map.val_pos.iter().map(|&v| v as u32).collect();

        let bufs = UploadedScheduleBuffers::CoopLevelSet(Box::new(CoopLevelSetBuffers {
            tg_mem,
            tg_mem_len,
            slot_src_idx: upload_nonempty(ctx, &slot_src_idx)?,
            diag_slots: upload_nonempty(ctx, tape.diag_slots())?,
            elim_lvl_meta: upload_nonempty(ctx, &lvl.elim_lvl_meta)?,
            piv_lvl_slots: upload_nonempty(ctx, &lvl.piv_lvl_slots)?,
            div_lvl_ops: upload_nonempty(ctx, &lvl.div_lvl_ops)?,
            fma_wave_ptr: upload_nonempty(ctx, &lvl.fma_wave_ptr)?,
            fma_wave_ops: upload_nonempty(ctx, &lvl.fma_wave_ops)?,
            fwd_wave_ptr: upload_nonempty(ctx, &lvl.fwd_wave_ptr)?,
            fwd_wave_ops: upload_nonempty(ctx, &lvl.fwd_wave_ops)?,
            back_wave_meta: upload_nonempty(ctx, &lvl.back_wave_meta)?,
            back_scale_rows: upload_nonempty(ctx, &lvl.back_scale_rows)?,
            back_wave_ops: upload_nonempty(ctx, &lvl.back_wave_ops)?,
            row_perm: upload_nonempty(ctx, tape.row_perm())?,
            col_perm: upload_nonempty(ctx, tape.col_perm())?,
            aux_perm: upload_nonempty(ctx, &aux_perm_vec)?,
            csr_row_ptr: upload_nonempty(ctx, &csr_row_ptr_u32)?,
            csr_col_idx: upload_nonempty(ctx, &csr_col_idx_u32)?,
            csr_val_pos: upload_nonempty(ctx, &csr_val_pos_u32)?,
        }));

        (
            chosen_pipe,
            bufs,
            lvl.num_elim_levels,
            lvl.num_fwd_levels,
            lvl.num_back_levels,
        )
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

        let bufs = UploadedScheduleBuffers::DeviceDoolittle(Box::new(DeviceDoolittleBuffers {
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
        }));

        (pipe, bufs, 0u32, 0u32, 0u32)
    };

    let schedule = UploadedSparseSchedule {
        ctx,
        pipeline,
        io_elem_size,
        slot_elem_size,
        priority: options.priority,
        use_coop_sram,
        use_gpu_ir,
        num_elim_levels,
        num_fwd_levels,
        num_back_levels,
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

struct CoopLevelSchedule {
    num_elim_levels: u32,
    elim_lvl_meta: Vec<PodU32Quad>,
    piv_lvl_slots: Vec<u16>,
    div_lvl_ops: Vec<PodU16Pair>,
    fma_wave_ptr: Vec<u32>,
    fma_wave_ops: Vec<PodU16Quad>,
    num_fwd_levels: u32,
    fwd_wave_ptr: Vec<u32>,
    fwd_wave_ops: Vec<PodU16Quad>,
    num_back_levels: u32,
    back_wave_meta: Vec<PodU32Pair>,
    back_scale_rows: Vec<u16>,
    back_wave_ops: Vec<PodU16Quad>,
}

fn build_coop_level_schedule(tape: &BatchRefactorTape) -> Result<CoopLevelSchedule, SolveError> {
    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let row_ptr = tape.slot_row_ptr();
    let slot_col = tape.slot_col_idx();
    let diag_slots = tape.diag_slots();

    let mut slot_row = vec![0usize; num_slots];
    for r in 0..n {
        let rs = row_ptr[r] as usize;
        let re = row_ptr[r + 1] as usize;
        slot_row[rs..re].fill(r);
    }

    // 1. Exact elimination DAG level-set scheduling with flat conflict-free FMA waves:
    // Pivot `j`'s FMA updating `(r, c)` (`r > j, c > j`) must complete before pivot `r` or `c`.
    let mut piv_level = vec![0usize; n];
    let fma_ptr = tape.fma_ptr();
    let fma_ops = tape.fma_ops();

    for k in 0..n {
        let lvl_k = piv_level[k];
        let fs = fma_ptr[k] as usize;
        let fe = fma_ptr[k + 1] as usize;

        for op in &fma_ops[fs..fe] {
            let dst = op.dst_slot as usize;
            let dep = slot_row[dst].min(slot_col[dst] as usize);

            if lvl_k + 1 > piv_level[dep] {
                piv_level[dep] = lvl_k + 1;
            }
        }
    }

    let num_elim_levels = piv_level.iter().copied().max().map_or(0, |m| m + 1);
    let mut pivots_by_lvl: Vec<Vec<usize>> = vec![Vec::new(); num_elim_levels];
    for (k, &lvl) in piv_level.iter().enumerate() {
        pivots_by_lvl[lvl].push(k);
    }

    let div_ptr = tape.div_ptr();
    let div_ops = tape.div_ops();
    let mut elim_lvl_meta = Vec::with_capacity(num_elim_levels + 1);
    let mut piv_lvl_slots = Vec::with_capacity(n);
    let mut div_lvl_ops = Vec::with_capacity(div_ops.len());
    let mut fma_wave_ptr = Vec::with_capacity(num_elim_levels * 2 + 1);
    let mut fma_wave_ops = Vec::with_capacity(fma_ops.len());

    let mut slot_wave_epoch = vec![0u32; num_slots];
    let mut slot_wave_cnt = vec![0usize; num_slots];
    let mut lvl_waves: Vec<Vec<PodU16Quad>> = Vec::new();
    let mut epoch = 0u32;

    for pivs in &pivots_by_lvl {
        epoch += 1;
        let piv_start =
            u32::try_from(piv_lvl_slots.len()).map_err(|_| StructureError::IndexOverflow)?;
        let div_start =
            u32::try_from(div_lvl_ops.len()).map_err(|_| StructureError::IndexOverflow)?;
        let fma_wave_start =
            u32::try_from(fma_wave_ptr.len()).map_err(|_| StructureError::IndexOverflow)?;

        elim_lvl_meta.push(PodU32Quad {
            x: piv_start,
            y: div_start,
            z: fma_wave_start,
            w: 0,
        });

        for w in &mut lvl_waves {
            w.clear();
        }
        let mut used_waves = 0usize;

        for &k in pivs {
            let d_slot = diag_slots[k] as u16;
            piv_lvl_slots.push(d_slot);

            let ds = div_ptr[k] as usize;
            let de = div_ptr[k + 1] as usize;
            for op in &div_ops[ds..de] {
                div_lvl_ops.push(PodU16Pair {
                    x: d_slot,
                    y: op.dst_slot as u16,
                });
            }

            let fs = fma_ptr[k] as usize;
            let fe = fma_ptr[k + 1] as usize;
            for op in &fma_ops[fs..fe] {
                let dst = op.dst_slot as usize;
                let w_idx = if slot_wave_epoch[dst] == epoch {
                    let prev = slot_wave_cnt[dst];
                    slot_wave_cnt[dst] = prev + 1;
                    prev
                } else {
                    slot_wave_epoch[dst] = epoch;
                    slot_wave_cnt[dst] = 1;
                    0
                };

                if w_idx >= lvl_waves.len() {
                    lvl_waves.resize_with(w_idx + 1, Vec::new);
                }
                if w_idx + 1 > used_waves {
                    used_waves = w_idx + 1;
                }

                lvl_waves[w_idx].push(PodU16Quad {
                    x: op.dst_slot as u16,
                    y: op.l_slot as u16,
                    z: op.u_slot as u16,
                    w: 0,
                });
            }
        }

        for wave in lvl_waves.iter().take(used_waves) {
            fma_wave_ptr.push(
                u32::try_from(fma_wave_ops.len()).map_err(|_| StructureError::IndexOverflow)?,
            );
            fma_wave_ops.extend_from_slice(wave);
        }
    }

    elim_lvl_meta.push(PodU32Quad {
        x: u32::try_from(piv_lvl_slots.len()).map_err(|_| StructureError::IndexOverflow)?,
        y: u32::try_from(div_lvl_ops.len()).map_err(|_| StructureError::IndexOverflow)?,
        z: u32::try_from(fma_wave_ptr.len()).map_err(|_| StructureError::IndexOverflow)?,
        w: 0,
    });
    fma_wave_ptr
        .push(u32::try_from(fma_wave_ops.len()).map_err(|_| StructureError::IndexOverflow)?);

    // 2. Column-scatter conflict-free wave schedule for `L y = b`:
    // Runs independent leaf columns in parallel AND scatters dense-separator columns across all
    // 32 lanes without serializing on `lid == 0`.
    let mut row_last_write = vec![0usize; n];
    let mut fwd_waves: Vec<Vec<PodU16Quad>> = Vec::new();

    for k in 0..n {
        let ready_k = row_last_write[k];
        let ds = div_ptr[k] as usize;
        let de = div_ptr[k + 1] as usize;

        for op in &div_ops[ds..de] {
            let r = slot_row[op.dst_slot as usize];
            let w_idx = ready_k.max(row_last_write[r]);
            row_last_write[r] = w_idx + 1;

            if w_idx >= fwd_waves.len() {
                fwd_waves.resize_with(w_idx + 1, Vec::new);
            }
            fwd_waves[w_idx].push(PodU16Quad {
                x: r as u16,
                y: k as u16,
                z: op.dst_slot as u16,
                w: 0,
            });
        }
    }

    let num_fwd_waves = fwd_waves.len();
    let mut fwd_wave_ptr = Vec::with_capacity(num_fwd_waves + 1);
    let mut fwd_wave_ops = Vec::with_capacity(div_ops.len());
    for wave in &fwd_waves {
        fwd_wave_ptr
            .push(u32::try_from(fwd_wave_ops.len()).map_err(|_| StructureError::IndexOverflow)?);
        fwd_wave_ops.extend_from_slice(wave);
    }
    fwd_wave_ptr
        .push(u32::try_from(fwd_wave_ops.len()).map_err(|_| StructureError::IndexOverflow)?);

    // 3. Column-scatter conflict-free wave schedule for `U x = y`:
    // Each wave scales all newly-ready diagonal rows in parallel, then scatters their `U` columns
    // in conflict-free parallel waves.
    let mut u_col_counts = vec![0usize; n];
    for r in 0..n {
        let u_start = diag_slots[r] as usize + 1;
        let u_end = row_ptr[r + 1] as usize;
        for &c in &slot_col[u_start..u_end] {
            u_col_counts[c as usize] += 1;
        }
    }
    let mut u_col_ptr = Vec::with_capacity(n + 1);
    let mut u_total = 0usize;
    u_col_ptr.push(0usize);
    for &cnt in &u_col_counts {
        u_total += cnt;
        u_col_ptr.push(u_total);
    }
    let mut u_cursor = u_col_ptr[..n].to_vec();
    let mut u_col_entries = vec![(0u16, 0u16); u_total];
    for r in 0..n {
        let u_start = diag_slots[r] as usize + 1;
        let u_end = row_ptr[r + 1] as usize;
        for (off, &c) in slot_col[u_start..u_end].iter().enumerate() {
            let pos = u_cursor[c as usize];
            u_col_entries[pos] = (r as u16, (u_start + off) as u16);
            u_cursor[c as usize] = pos + 1;
        }
    }

    let mut row_next_free = vec![0usize; n];
    let mut back_scales: Vec<Vec<u16>> = Vec::new();
    let mut back_waves: Vec<Vec<PodU16Quad>> = Vec::new();

    for k in (0..n).rev() {
        let scale_w = row_next_free[k];
        if scale_w >= back_scales.len() {
            back_scales.resize_with(scale_w + 1, Vec::new);
            back_waves.resize_with(scale_w + 1, Vec::new);
        }
        back_scales[scale_w].push(k as u16);

        let us = u_col_ptr[k];
        let ue = u_col_ptr[k + 1];
        for &(r_u16, u_slot) in &u_col_entries[us..ue] {
            let r = r_u16 as usize;
            let w_idx = scale_w.max(row_next_free[r]);
            row_next_free[r] = w_idx + 1;

            if w_idx >= back_waves.len() {
                back_scales.resize_with(w_idx + 1, Vec::new);
                back_waves.resize_with(w_idx + 1, Vec::new);
            }
            back_waves[w_idx].push(PodU16Quad {
                x: r_u16,
                y: k as u16,
                z: u_slot,
                w: 0,
            });
        }
    }

    let num_back_waves = back_scales.len();
    let mut back_wave_meta = Vec::with_capacity(num_back_waves + 1);
    let mut back_scale_rows = Vec::with_capacity(n);
    let mut back_wave_ops = Vec::with_capacity(u_total);

    for w in 0..num_back_waves {
        back_wave_meta.push(PodU32Pair {
            x: u32::try_from(back_scale_rows.len()).map_err(|_| StructureError::IndexOverflow)?,
            y: u32::try_from(back_wave_ops.len()).map_err(|_| StructureError::IndexOverflow)?,
        });
        back_scale_rows.extend_from_slice(&back_scales[w]);
        back_wave_ops.extend_from_slice(&back_waves[w]);
    }
    back_wave_meta.push(PodU32Pair {
        x: u32::try_from(back_scale_rows.len()).map_err(|_| StructureError::IndexOverflow)?,
        y: u32::try_from(back_wave_ops.len()).map_err(|_| StructureError::IndexOverflow)?,
    });

    Ok(CoopLevelSchedule {
        num_elim_levels: u32::try_from(num_elim_levels)
            .map_err(|_| StructureError::IndexOverflow)?,
        elim_lvl_meta,
        piv_lvl_slots,
        div_lvl_ops,
        fma_wave_ptr,
        fma_wave_ops,
        num_fwd_levels: u32::try_from(num_fwd_waves).map_err(|_| StructureError::IndexOverflow)?,
        fwd_wave_ptr,
        fwd_wave_ops,
        num_back_levels: u32::try_from(num_back_waves)
            .map_err(|_| StructureError::IndexOverflow)?,
        back_wave_meta,
        back_scale_rows,
        back_wave_ops,
    })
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
