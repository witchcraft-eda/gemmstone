//! Persistent VRAM schedule upload, pattern conversion helpers, [`cauldrun_hip::HipArena`]
//! zero-reallocation slab leases, and [`cauldrun_hip::HipGraphExec`] capture/replay management
//! for [`super::HipBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{
    Dim3, HipBuffer, HipBufferLease, HipContext, HipError, HipFlight, HipGraphExec, HipKernelArgs,
    HipPod, PinnedBufferLease,
};
use gemmstone_core::{SolveError, StructureError};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedPattern, Major, SparseIndex, SymbolicLu, TapeFmaOp, TapeTriOp,
};

use crate::kernels::{
    PooledFlight, hip_alloc_guard, hip_graph_capture_guard, lease_arena_device_bytes,
    lease_arena_pinned_bytes,
};

use super::shaders::{BatchedSparseLuParams, SparseLuPipelines, sparse_lu_pipelines};
use super::types::{HipBatchedSparseLuOptions, HipBatchedSparsePrecision};

const SOA_ALIGN: usize = 64;

#[inline]
pub(super) fn aligned_stride(lanes: usize) -> usize {
    lanes.max(1).next_multiple_of(SOA_ALIGN)
}

fn checked_mul2(a: usize, b: usize) -> Result<usize, HipError> {
    a.checked_mul(b).ok_or_else(|| HipError::InvalidArgument {
        message: "HIP batched sparse LU buffer size overflow".into(),
    })
}

fn checked_mul3(a: usize, b: usize, c: usize) -> Result<usize, HipError> {
    checked_mul2(a, b).and_then(|ab| checked_mul2(ab, c))
}

fn checked_mul4(a: usize, b: usize, c: usize, d: usize) -> Result<usize, HipError> {
    checked_mul3(a, b, c).and_then(|abc| checked_mul2(abc, d))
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

pub(super) fn build_synthetic_nominal_values(
    pattern: &CompressedPattern<u32>,
    symbolic: &SymbolicLu<u32>,
) -> Vec<f64> {
    let n = pattern.nrows();
    let nnz = pattern.nnz();
    let mut inv_row_perm = vec![0usize; n];
    let mut inv_col_perm = vec![0usize; n];

    for (perm_r, &orig_r) in symbolic.row_perm().iter().enumerate() {
        inv_row_perm[orig_r] = perm_r;
    }

    for (perm_c, &orig_c) in symbolic.col_perm().iter().enumerate() {
        inv_col_perm[orig_c as usize] = perm_c;
    }

    let diag_boost = (n as f64) + 10.0;
    let mut vals = vec![0.0_f64; nnz];

    match pattern.major() {
        Major::Col => {
            for (c, &perm_c) in inv_col_perm.iter().enumerate() {
                let start = pattern.ptrs()[c] as usize;
                let end = pattern.ptrs()[c + 1] as usize;

                for (off, &r_u32) in pattern.indices()[start..end].iter().enumerate() {
                    let pos = start + off;
                    let r = r_u32 as usize;

                    vals[pos] = if inv_row_perm[r] == perm_c {
                        diag_boost
                    } else {
                        -1.0 / (16.0 + ((pos % 29) as f64))
                    };
                }
            }
        }
        Major::Row => {
            for (r, &perm_r) in inv_row_perm.iter().enumerate() {
                let start = pattern.ptrs()[r] as usize;
                let end = pattern.ptrs()[r + 1] as usize;

                for (off, &c_u32) in pattern.indices()[start..end].iter().enumerate() {
                    let pos = start + off;
                    let c = c_u32 as usize;

                    vals[pos] = if perm_r == inv_col_perm[c] {
                        diag_boost
                    } else {
                        -1.0 / (16.0 + ((pos % 29) as f64))
                    };
                }
            }
        }
    }

    vals
}

fn upload_or_dummy<T: HipPod>(ctx: &HipContext, data: &[T]) -> Result<HipBuffer, HipError> {
    if data.is_empty() {
        ctx.alloc_device::<T>(1)
    } else {
        ctx.upload_device(data)
    }
}

fn build_slot_meta(tape: &BatchRefactorTape, pattern_slots: &[u32]) -> Vec<[u32; 2]> {
    let num_slots = tape.num_slots();
    let mut meta = vec![[u32::MAX, 0u32]; num_slots];

    for (j, &slot) in pattern_slots.iter().enumerate() {
        meta[slot as usize][0] = j as u32;
    }

    for (s, &col) in tape.slot_col_idx().iter().enumerate() {
        meta[s][1] = col;
    }

    meta
}

fn build_doolittle_dots(
    num_slots: usize,
    fma_ops: &[TapeFmaOp],
) -> Result<(Vec<u32>, Vec<[u32; 2]>), SolveError> {
    let mut counts = vec![0u32; num_slots];

    for op in fma_ops {
        let dst = op.dst_slot as usize;
        counts[dst] = counts[dst]
            .checked_add(1)
            .ok_or(StructureError::IndexOverflow)?;
    }

    let mut dot_ptr = Vec::with_capacity(num_slots + 1);
    let mut total = 0u32;
    dot_ptr.push(0u32);

    for &cnt in &counts {
        total = total
            .checked_add(cnt)
            .ok_or(StructureError::IndexOverflow)?;
        dot_ptr.push(total);
    }

    let mut cursor = dot_ptr[..num_slots].to_vec();
    let mut dot_ops = vec![[0u32; 2]; fma_ops.len()];

    for op in fma_ops {
        let dst = op.dst_slot as usize;
        let pos = cursor[dst] as usize;
        dot_ops[pos] = [op.l_slot, op.u_slot];
        cursor[dst] += 1;
    }

    Ok((dot_ptr, dot_ops))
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
    Ok(ptr)
}

pub(super) struct UploadedHipSparseSchedule {
    pub(super) ctx: &'static HipContext,
    pub(super) pipes: &'static SparseLuPipelines,
    slot_meta: HipBuffer,
    slot_row_ptr: HipBuffer,
    diag_slots: HipBuffer,
    dot_ptr: HipBuffer,
    dot_ops: HipBuffer,
    fwd_ptr: HipBuffer,
    fwd_ops: HipBuffer,
    back_ptr: HipBuffer,
    back_ops: HipBuffer,
    perm_pair: HipBuffer,
}

pub(super) struct SparseLuBuffers<'a> {
    pub(super) vals_dev: &'a HipBuffer,
    pub(super) slots_dev: &'a HipBuffer,
    pub(super) rhs_io_dev: &'a HipBuffer,
    pub(super) rhs_work_dev: &'a HipBuffer,
    pub(super) status_dev: &'a HipBuffer,
}

#[derive(Clone, Copy)]
pub(super) struct ChunkCapacitySpec {
    pub(super) n: usize,
    pub(super) nnz: usize,
    pub(super) num_slots: usize,
    pub(super) need_chunk: usize,
    pub(super) need_nrhs: usize,
    pub(super) need_elem_bytes: usize,
}

impl UploadedHipSparseSchedule {
    fn upload(
        ctx: &'static HipContext,
        tape: &BatchRefactorTape,
        pattern_slots: &[u32],
    ) -> Result<Self, HipError> {
        let pipes = sparse_lu_pipelines(ctx)?;
        let n = tape.nrows();
        let num_slots = tape.num_slots();

        let slot_meta_host = build_slot_meta(tape, pattern_slots);
        let (dot_ptr_host, dot_ops_host) = build_doolittle_dots(num_slots, tape.fma_ops())
            .map_err(|_| HipError::InvalidArgument {
                message: "Doolittle dot schedule count overflow".into(),
            })?;
        let fwd_ptr_host =
            build_fwd_ptr(n, tape.fwd_ops()).map_err(|_| HipError::InvalidArgument {
                message: "forward-substitution pointer overflow".into(),
            })?;
        let fwd_ops_host: Vec<[u32; 2]> = tape
            .fwd_ops()
            .iter()
            .map(|op| [op.src_row, op.slot])
            .collect();
        let back_ops_host: Vec<[u32; 2]> = tape
            .back_ops()
            .iter()
            .map(|op| [op.src_row, op.slot])
            .collect();
        let perm_pair_host: Vec<[u32; 2]> = tape
            .row_perm()
            .iter()
            .zip(tape.col_perm().iter())
            .map(|(&r, &c)| [r, c])
            .collect();

        let _alloc_guard = hip_alloc_guard();

        Ok(Self {
            ctx,
            pipes,
            slot_meta: upload_or_dummy(ctx, &slot_meta_host)?,
            slot_row_ptr: upload_or_dummy(ctx, tape.slot_row_ptr())?,
            diag_slots: upload_or_dummy(ctx, tape.diag_slots())?,
            dot_ptr: upload_or_dummy(ctx, &dot_ptr_host)?,
            dot_ops: upload_or_dummy(ctx, &dot_ops_host)?,
            fwd_ptr: upload_or_dummy(ctx, &fwd_ptr_host)?,
            fwd_ops: upload_or_dummy(ctx, &fwd_ops_host)?,
            back_ptr: upload_or_dummy(ctx, tape.back_ptr())?,
            back_ops: upload_or_dummy(ctx, &back_ops_host)?,
            perm_pair: upload_or_dummy(ctx, &perm_pair_host)?,
        })
    }

    pub(super) unsafe fn enqueue(
        &self,
        flight: &HipFlight,
        precision: HipBatchedSparsePrecision,
        bufs: SparseLuBuffers<'_>,
        params: BatchedSparseLuParams,
    ) -> Result<(), HipError> {
        let (pipe, grid_x, blk, dyn_lds_bytes) = self.pipes.select_with_lds(
            precision,
            params.num_slots as usize,
            params.n as usize,
            params.batch_size as usize,
            params.mode,
            params.nrhs as usize,
        );
        let grid = Dim3::new_1d(grid_x.max(1));

        let mut args = HipKernelArgs::with_capacity(16);
        args.push_buffer(&self.slot_meta)
            .push_buffer(&self.slot_row_ptr)
            .push_buffer(&self.diag_slots)
            .push_buffer(&self.dot_ptr)
            .push_buffer(&self.dot_ops)
            .push_buffer(&self.fwd_ptr)
            .push_buffer(&self.fwd_ops)
            .push_buffer(&self.back_ptr)
            .push_buffer(&self.back_ops)
            .push_buffer(&self.perm_pair)
            .push_buffer(bufs.vals_dev)
            .push_buffer(bufs.slots_dev)
            .push_buffer(bufs.rhs_io_dev)
            .push_buffer(bufs.rhs_work_dev)
            .push_buffer(bufs.status_dev)
            .push_pod(&params);

        // SAFETY: Schedule buffers were validated at upload and caller guarantees working buffer
        // sizes and lifetimes through `flight` completion.
        unsafe { flight.launch(pipe, grid, Dim3::new_1d(blk), dyn_lds_bytes, &args) }
    }
}

pub(super) struct HipChunkSlot {
    pub(super) vals_dev: HipBufferLease<'static>,
    pub(super) slots_dev: HipBufferLease<'static>,
    pub(super) rhs_io_dev: HipBufferLease<'static>,
    pub(super) rhs_work_dev: HipBufferLease<'static>,
    pub(super) status_dev: HipBufferLease<'static>,
    pub(super) vals_pin: PinnedBufferLease<'static>,
    pub(super) slots_pin: PinnedBufferLease<'static>,
    pub(super) rhs_io_pin: PinnedBufferLease<'static>,
    pub(super) status_pin: PinnedBufferLease<'static>,
}

impl HipChunkSlot {
    fn lease(
        ctx: &'static HipContext,
        n: usize,
        nnz: usize,
        num_slots: usize,
        chunk_cap: usize,
        nrhs_cap: usize,
        elem_bytes: usize,
    ) -> Result<Self, HipError> {
        let stride = aligned_stride(chunk_cap);
        let vals_bytes = checked_mul3(nnz.max(1), stride, elem_bytes)?;
        let slots_bytes = checked_mul3(num_slots.max(1), stride, elem_bytes)?;
        let rhs_io_bytes = checked_mul4(n.max(1), nrhs_cap.max(1), stride, elem_bytes)?;
        let rhs_work_bytes = checked_mul3(n.max(1), stride, elem_bytes)?;
        let status_bytes = checked_mul2(chunk_cap.max(1), 4)?;

        Ok(Self {
            vals_dev: lease_arena_device_bytes(ctx, vals_bytes)?,
            slots_dev: lease_arena_device_bytes(ctx, slots_bytes)?,
            rhs_io_dev: lease_arena_device_bytes(ctx, rhs_io_bytes)?,
            rhs_work_dev: lease_arena_device_bytes(ctx, rhs_work_bytes)?,
            status_dev: lease_arena_device_bytes(ctx, status_bytes)?,
            vals_pin: lease_arena_pinned_bytes(ctx, vals_bytes)?,
            slots_pin: lease_arena_pinned_bytes(ctx, slots_bytes)?,
            rhs_io_pin: lease_arena_pinned_bytes(ctx, rhs_io_bytes)?,
            status_pin: lease_arena_pinned_bytes(ctx, status_bytes)?,
        })
    }
}

pub(super) struct HipVramFactorSlot {
    pub(super) vals_dev: HipBufferLease<'static>,
    pub(super) slots_dev: HipBufferLease<'static>,
    pub(super) status_dev: HipBufferLease<'static>,
    pub(super) dummy_rhs_dev: HipBufferLease<'static>,
    pub(super) vals_pin: PinnedBufferLease<'static>,
    pub(super) slots_pin: PinnedBufferLease<'static>,
    pub(super) status_pin: PinnedBufferLease<'static>,
}

impl HipVramFactorSlot {
    fn lease(
        ctx: &'static HipContext,
        nnz: usize,
        num_slots: usize,
        batch_cap: usize,
        elem_bytes: usize,
    ) -> Result<Self, HipError> {
        let stride = aligned_stride(batch_cap);
        let vals_bytes = checked_mul3(nnz.max(1), stride, elem_bytes)?;
        let slots_bytes = checked_mul3(num_slots.max(1), stride, elem_bytes)?;
        let status_bytes = checked_mul2(batch_cap.max(1), 4)?;

        Ok(Self {
            vals_dev: lease_arena_device_bytes(ctx, vals_bytes)?,
            slots_dev: lease_arena_device_bytes(ctx, slots_bytes)?,
            status_dev: lease_arena_device_bytes(ctx, status_bytes)?,
            dummy_rhs_dev: lease_arena_device_bytes(ctx, elem_bytes.max(16))?,
            vals_pin: lease_arena_pinned_bytes(ctx, vals_bytes)?,
            slots_pin: lease_arena_pinned_bytes(ctx, slots_bytes)?,
            status_pin: lease_arena_pinned_bytes(ctx, status_bytes)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StreamGraphKey {
    batch_size: usize,
    nrhs: usize,
    mode: u32,
    precision: HipBatchedSparsePrecision,
    min_pivot_bits: u64,
    work_stride: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VramFactorGraphKey {
    batch_size: usize,
    precision: HipBatchedSparsePrecision,
    min_pivot_bits: u64,
    slot_stride: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VramSolveGraphKey {
    lane_offset: usize,
    batch_size: usize,
    nrhs: usize,
    precision: HipBatchedSparsePrecision,
    min_pivot_bits: u64,
    slot_stride: usize,
    work_stride: usize,
}

/// Persistent GPU schedule, pre-allocated `HipArena` triple-buffered chunk and VRAM factor slots,
/// and cached replayable [`HipGraphExec`] instances.
pub(super) struct HipSparseGpuState {
    // Cached `HipGraphExec` handles MUST drop strictly BEFORE any captured schedule or arena lease.
    stream_graphs: Vec<(usize, StreamGraphKey, HipGraphExec)>,
    vram_factor_graph: Option<(VramFactorGraphKey, HipGraphExec)>,
    vram_solve_graphs: Vec<(usize, VramSolveGraphKey, HipGraphExec)>,
    pub(super) schedule: UploadedHipSparseSchedule,
    pub(super) resolved_real_precision: HipBatchedSparsePrecision,
    pub(super) resolved_complex_precision: HipBatchedSparsePrecision,
    pub(super) chunk_slots: [HipChunkSlot; 3],
    chunk_cap: usize,
    chunk_nrhs_cap: usize,
    chunk_elem_cap: usize,
    pub(super) vram: HipVramFactorSlot,
    vram_batch_cap: usize,
    vram_elem_cap: usize,
    pub(super) vram_slots_synced_to_host: bool,
}

impl HipSparseGpuState {
    pub(super) fn try_init(
        tape: &BatchRefactorTape,
        pattern_slots: &[u32],
        nnz: usize,
        options: HipBatchedSparseLuOptions,
        initial_elem_bytes: usize,
    ) -> Result<Self, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let schedule = UploadedHipSparseSchedule::upload(ctx, tape, pattern_slots)?;

        let n = tape.nrows();
        let num_slots = tape.num_slots();
        let chunk_cap = options.chunk_size.min(options.max_batch_size).max(1);
        let chunk_nrhs_cap = options.max_nrhs.max(1);
        let vram_batch_cap = options.max_batch_size.max(1);
        let elem_bytes = initial_elem_bytes.max(4);

        let chunk_slots = [
            HipChunkSlot::lease(
                ctx,
                n,
                nnz,
                num_slots,
                chunk_cap,
                chunk_nrhs_cap,
                elem_bytes,
            )?,
            HipChunkSlot::lease(
                ctx,
                n,
                nnz,
                num_slots,
                chunk_cap,
                chunk_nrhs_cap,
                elem_bytes,
            )?,
            HipChunkSlot::lease(
                ctx,
                n,
                nnz,
                num_slots,
                chunk_cap,
                chunk_nrhs_cap,
                elem_bytes,
            )?,
        ];
        let vram = HipVramFactorSlot::lease(ctx, nnz, num_slots, vram_batch_cap, elem_bytes)?;

        let resolved_real_precision = options.precision.resolve(Some(ctx), false);
        let resolved_complex_precision = options.precision.resolve(Some(ctx), true);

        Ok(Self {
            stream_graphs: Vec::with_capacity(8),
            vram_factor_graph: None,
            vram_solve_graphs: Vec::with_capacity(16),
            schedule,
            resolved_real_precision,
            resolved_complex_precision,
            chunk_slots,
            chunk_cap,
            chunk_nrhs_cap,
            chunk_elem_cap: elem_bytes,
            vram,
            vram_batch_cap,
            vram_elem_cap: elem_bytes,
            vram_slots_synced_to_host: false,
        })
    }

    pub(super) fn ensure_chunk_capacity(
        &mut self,
        spec: ChunkCapacitySpec,
        total_reallocs: &mut usize,
    ) -> Result<usize, HipError> {
        let ChunkCapacitySpec {
            n,
            nnz,
            num_slots,
            need_chunk,
            need_nrhs,
            need_elem_bytes,
        } = spec;
        if need_chunk <= self.chunk_cap
            && need_nrhs <= self.chunk_nrhs_cap
            && need_elem_bytes <= self.chunk_elem_cap
        {
            return Ok(0);
        }

        let new_chunk = need_chunk.max(self.chunk_cap).max(1);
        let new_nrhs = need_nrhs.max(self.chunk_nrhs_cap).max(1);
        let new_elem = need_elem_bytes.max(self.chunk_elem_cap).max(4);

        // Drop graphs referencing old chunk buffer addresses BEFORE replacing leases.
        self.stream_graphs.clear();
        self.vram_solve_graphs.clear();

        let ctx = self.schedule.ctx;
        self.chunk_slots = [
            HipChunkSlot::lease(ctx, n, nnz, num_slots, new_chunk, new_nrhs, new_elem)?,
            HipChunkSlot::lease(ctx, n, nnz, num_slots, new_chunk, new_nrhs, new_elem)?,
            HipChunkSlot::lease(ctx, n, nnz, num_slots, new_chunk, new_nrhs, new_elem)?,
        ];
        self.chunk_cap = new_chunk;
        self.chunk_nrhs_cap = new_nrhs;
        self.chunk_elem_cap = new_elem;
        *total_reallocs += 1;

        Ok(1)
    }

    pub(super) fn ensure_vram_capacity(
        &mut self,
        nnz: usize,
        num_slots: usize,
        need_batch: usize,
        need_elem_bytes: usize,
        total_reallocs: &mut usize,
    ) -> Result<usize, HipError> {
        if need_batch <= self.vram_batch_cap && need_elem_bytes <= self.vram_elem_cap {
            return Ok(0);
        }

        let new_batch = need_batch.max(self.vram_batch_cap).max(1);
        let new_elem = need_elem_bytes.max(self.vram_elem_cap).max(4);

        // Drop graphs referencing old VRAM buffer addresses BEFORE replacing leases.
        self.vram_factor_graph = None;
        self.vram_solve_graphs.clear();
        self.vram_slots_synced_to_host = false;

        let ctx = self.schedule.ctx;
        self.vram = HipVramFactorSlot::lease(ctx, nnz, num_slots, new_batch, new_elem)?;
        self.vram_batch_cap = new_batch;
        self.vram_elem_cap = new_elem;
        *total_reallocs += 1;

        Ok(1)
    }

    pub(super) fn ensure_vram_slots_on_host(
        &mut self,
        num_slots: usize,
        vram_stride: usize,
        precision: HipBatchedSparsePrecision,
    ) -> Result<(), HipError> {
        if self.vram_slots_synced_to_host || num_slots == 0 {
            return Ok(());
        }

        let bytes = checked_mul3(num_slots, vram_stride, precision.elem_bytes())?;
        let mut pf = PooledFlight::checkout(self.schedule.ctx)?;

        // SAFETY: `vram.slots_dev` and `vram.slots_pin` are owned by `self`, cover `bytes`, and
        // `pf.flight().synchronize()` completes before host reads.
        unsafe {
            pf.flight()
                .download_async(&self.vram.slots_dev, &mut self.vram.slots_pin, bytes)?;
        }

        pf.flight().synchronize()?;
        pf.mark_clean();
        self.vram_slots_synced_to_host = true;

        Ok(())
    }

    pub(super) unsafe fn launch_stream_slot(
        &mut self,
        flight: &HipFlight,
        bi: usize,
        params: BatchedSparseLuParams,
        precision: HipBatchedSparsePrecision,
        use_hip_graph: bool,
        graph_replays: &mut usize,
    ) -> Result<(), HipError> {
        let key = StreamGraphKey {
            batch_size: params.batch_size as usize,
            nrhs: params.nrhs as usize,
            mode: params.mode,
            precision,
            min_pivot_bits: params.min_pivot_f64.to_bits(),
            work_stride: params.work_stride as usize,
        };

        if use_hip_graph && self.schedule.ctx.supports_graphs() {
            if let Some((_, _, exec)) = self
                .stream_graphs
                .iter()
                .find(|(slot_bi, cached_key, _)| *slot_bi == bi && *cached_key == key)
            {
                // SAFETY: Captured schedule and `chunk_slots[bi]` stay live through `flight`.
                unsafe {
                    exec.launch(flight)?;
                }
                *graph_replays += 1;
                return Ok(());
            }

            if self.stream_graphs.len() >= 32 {
                self.stream_graphs.clear();
            }
            let captured = {
                let _cap_guard = hip_graph_capture_guard();
                let slot = &self.chunk_slots[bi];
                self.schedule
                    .ctx
                    .capture_graph(|cap| {
                        // SAFETY: Captured buffers belong to `self` and outlive the cached graph.
                        unsafe {
                            self.schedule.enqueue(
                                cap,
                                precision,
                                SparseLuBuffers {
                                    vals_dev: &slot.vals_dev,
                                    slots_dev: &slot.slots_dev,
                                    rhs_io_dev: &slot.rhs_io_dev,
                                    rhs_work_dev: &slot.rhs_work_dev,
                                    status_dev: &slot.status_dev,
                                },
                                params,
                            )
                        }
                    })
                    .and_then(|g| g.instantiate())
            };

            if let Ok(exec) = captured {
                let _ = exec.upload(flight);
                // SAFETY: Captured buffers remain live through `flight` completion.
                unsafe {
                    exec.launch(flight)?;
                }
                self.stream_graphs.push((bi, key, exec));
                return Ok(());
            }
        }

        let slot = &self.chunk_slots[bi];
        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion.
        unsafe {
            self.schedule.enqueue(
                flight,
                precision,
                SparseLuBuffers {
                    vals_dev: &slot.vals_dev,
                    slots_dev: &slot.slots_dev,
                    rhs_io_dev: &slot.rhs_io_dev,
                    rhs_work_dev: &slot.rhs_work_dev,
                    status_dev: &slot.status_dev,
                },
                params,
            )
        }
    }

    pub(super) unsafe fn launch_vram_factor(
        &mut self,
        flight: &HipFlight,
        params: BatchedSparseLuParams,
        precision: HipBatchedSparsePrecision,
        use_hip_graph: bool,
        graph_replays: &mut usize,
    ) -> Result<(), HipError> {
        let key = VramFactorGraphKey {
            batch_size: params.batch_size as usize,
            precision,
            min_pivot_bits: params.min_pivot_f64.to_bits(),
            slot_stride: params.slot_stride as usize,
        };

        if use_hip_graph && self.schedule.ctx.supports_graphs() {
            if let Some((cached_key, ref exec_g)) = self.vram_factor_graph
                && cached_key == key
            {
                // SAFETY: Captured VRAM buffers remain live through `flight` completion.
                unsafe {
                    exec_g.launch(flight)?;
                }
                *graph_replays += 1;
                return Ok(());
            }

            self.vram_factor_graph = None;
            let captured = {
                let _cap_guard = hip_graph_capture_guard();
                self.schedule
                    .ctx
                    .capture_graph(|cap| {
                        // SAFETY: Captured buffers belong to `self` and outlive the cached graph.
                        unsafe {
                            self.schedule.enqueue(
                                cap,
                                precision,
                                SparseLuBuffers {
                                    vals_dev: &self.vram.vals_dev,
                                    slots_dev: &self.vram.slots_dev,
                                    rhs_io_dev: &self.vram.dummy_rhs_dev,
                                    rhs_work_dev: &self.vram.dummy_rhs_dev,
                                    status_dev: &self.vram.status_dev,
                                },
                                params,
                            )
                        }
                    })
                    .and_then(|g| g.instantiate())
            };

            if let Ok(exec_g) = captured {
                let _ = exec_g.upload(flight);
                // SAFETY: Captured buffers remain live through `flight` completion.
                unsafe {
                    exec_g.launch(flight)?;
                }
                self.vram_factor_graph = Some((key, exec_g));
                return Ok(());
            }
        }

        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion.
        unsafe {
            self.schedule.enqueue(
                flight,
                precision,
                SparseLuBuffers {
                    vals_dev: &self.vram.vals_dev,
                    slots_dev: &self.vram.slots_dev,
                    rhs_io_dev: &self.vram.dummy_rhs_dev,
                    rhs_work_dev: &self.vram.dummy_rhs_dev,
                    status_dev: &self.vram.status_dev,
                },
                params,
            )
        }
    }

    pub(super) unsafe fn launch_vram_solve_slot(
        &mut self,
        flight: &HipFlight,
        bi: usize,
        params: BatchedSparseLuParams,
        precision: HipBatchedSparsePrecision,
        use_hip_graph: bool,
        graph_replays: &mut usize,
    ) -> Result<(), HipError> {
        let key = VramSolveGraphKey {
            lane_offset: params.lane_offset as usize,
            batch_size: params.batch_size as usize,
            nrhs: params.nrhs as usize,
            precision,
            min_pivot_bits: params.min_pivot_f64.to_bits(),
            slot_stride: params.slot_stride as usize,
            work_stride: params.work_stride as usize,
        };

        if use_hip_graph && self.schedule.ctx.supports_graphs() {
            if let Some((_, _, exec)) = self
                .vram_solve_graphs
                .iter()
                .find(|(slot_bi, cached_key, _)| *slot_bi == bi && *cached_key == key)
            {
                // SAFETY: Captured VRAM slots and `chunk_slots[bi]` stay live through `flight`.
                unsafe {
                    exec.launch(flight)?;
                }
                *graph_replays += 1;
                return Ok(());
            }

            if self.vram_solve_graphs.len() >= 32 {
                self.vram_solve_graphs.clear();
            }
            let captured = {
                let _cap_guard = hip_graph_capture_guard();
                let slot = &self.chunk_slots[bi];
                self.schedule
                    .ctx
                    .capture_graph(|cap| {
                        // SAFETY: Captured buffers belong to `self` and outlive the cached graph.
                        unsafe {
                            self.schedule.enqueue(
                                cap,
                                precision,
                                SparseLuBuffers {
                                    vals_dev: &self.vram.vals_dev,
                                    slots_dev: &self.vram.slots_dev,
                                    rhs_io_dev: &slot.rhs_io_dev,
                                    rhs_work_dev: &slot.rhs_work_dev,
                                    status_dev: &slot.status_dev,
                                },
                                params,
                            )
                        }
                    })
                    .and_then(|g| g.instantiate())
            };

            if let Ok(exec) = captured {
                let _ = exec.upload(flight);
                // SAFETY: Captured buffers remain live through `flight` completion.
                unsafe {
                    exec.launch(flight)?;
                }
                self.vram_solve_graphs.push((bi, key, exec));
                return Ok(());
            }
        }

        let slot = &self.chunk_slots[bi];
        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion.
        unsafe {
            self.schedule.enqueue(
                flight,
                precision,
                SparseLuBuffers {
                    vals_dev: &self.vram.vals_dev,
                    slots_dev: &self.vram.slots_dev,
                    rhs_io_dev: &slot.rhs_io_dev,
                    rhs_work_dev: &slot.rhs_work_dev,
                    status_dev: &slot.status_dev,
                },
                params,
            )
        }
    }
}
