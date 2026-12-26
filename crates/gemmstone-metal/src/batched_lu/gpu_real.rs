//! Real (`Fp32` and ~`48`-bit `DoubleSingle`) Metal GPU dispatch, buffer APIs, and
//! double-buffered [`MetalFlight`] pipelining for [`super::BatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalDispatchSpec, MetalError, MetalFlight, MtlSize,
    SharedBufferLease, SharedMetalArena, SharedMetalBuffer, ds_to_f64, f64_to_ds,
};
use gemmstone_core::SolveError;
#[cfg(doc)]
use gemmstone_sparse::BatchRefactorTape;

use crate::batched_harness::{
    AUTO_PIPELINE_CHUNK_SIZE, AUTO_PIPELINE_MIN_BATCH, MODE_FACTOR_AND_SOLVE, MODE_FACTOR_ONLY,
    MODE_SOLVE_ONLY, aligned_soa_stride, chunk_range, ensure_buffer_bytes, mode_for_nrhs,
    validate_chunk_size,
};

use super::{
    BatchedTapedLu, BatchedTapedMultiRhsReport, BatchedTapedPipelinedReport, BatchedTapedPrecision,
    BatchedTapedReport, required_taped_buffer_bytes, validate_gpu_batch_args,
};

struct TapedF32Slot<'a> {
    slots: SharedBufferLease<'a>,
    rhs: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

struct TapedDsSlot<'a> {
    slots_hi: SharedBufferLease<'a>,
    slots_lo: SharedBufferLease<'a>,
    rhs_hi: SharedBufferLease<'a>,
    rhs_lo: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

impl BatchedTapedLu {
    /// Dispatch `fp32` taped LU directly on caller-owned Unified-Memory buffers (`mode`:
    /// `0` = factor + solve, `1` = factor only, `2` = solve only).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_f32(
        &self,
        slots_hi: &SharedMetalBuffer,
        rhs_hi: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_buffers_single_slot(
            &gpu.pipes.f32_pipe,
            std::mem::size_of::<f32>(),
            slots_hi,
            rhs_hi,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    /// Dispatch `ds_float2` (~48-bit) taped LU directly on caller-owned Unified-Memory buffers.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_ds(
        &self,
        slots_hi: &SharedMetalBuffer,
        slots_lo: &SharedMetalBuffer,
        rhs_hi: &SharedMetalBuffer,
        rhs_lo: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        if batch_size == 0 || self.tape.nrows() == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let (need_slots_bytes, need_rhs_bytes, need_status_bytes) = required_taped_buffer_bytes(
            &self.tape,
            nrhs,
            batch_size,
            stride,
            std::mem::size_of::<f32>(),
            mode,
        )?;
        let size_err = "SharedMetalBuffer smaller than required DS SoA batch dimensions";

        ensure_buffer_bytes(slots_hi, need_slots_bytes, size_err)?;
        ensure_buffer_bytes(slots_lo, need_slots_bytes, size_err)?;
        ensure_buffer_bytes(rhs_hi, need_rhs_bytes, size_err)?;
        ensure_buffer_bytes(rhs_lo, need_rhs_bytes, size_err)?;
        ensure_buffer_bytes(status_out, need_status_bytes, size_err)?;

        let params = self.make_params(batch_size, stride, min_pivot, mode, nrhs);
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
        // exact byte capacities of every bound working buffer, and callers hold exclusive `&mut`
        // borrows to every GPU-written buffer for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_f32_async<'a>(
        &'a self,
        slots_hi: &'a SharedMetalBuffer,
        rhs_hi: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_buffers_single_slot_async(
            &gpu.pipes.f32_pipe,
            std::mem::size_of::<f32>(),
            slots_hi,
            rhs_hi,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_ds_async<'a>(
        &'a self,
        slots_hi: &'a SharedMetalBuffer,
        slots_lo: &'a SharedMetalBuffer,
        rhs_hi: &'a SharedMetalBuffer,
        rhs_lo: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        let (need_slots_bytes, need_rhs_bytes, need_status_bytes) = required_taped_buffer_bytes(
            &self.tape,
            nrhs,
            batch_size,
            stride,
            std::mem::size_of::<f32>(),
            mode,
        )?;
        let size_err = "SharedMetalBuffer smaller than required DS SoA batch dimensions";

        ensure_buffer_bytes(slots_hi, need_slots_bytes, size_err)?;
        ensure_buffer_bytes(slots_lo, need_slots_bytes, size_err)?;
        ensure_buffer_bytes(rhs_hi, need_rhs_bytes, size_err)?;
        ensure_buffer_bytes(rhs_lo, need_rhs_bytes, size_err)?;
        ensure_buffer_bytes(status_out, need_status_bytes, size_err)?;

        let params = self.make_params(batch_size, stride, min_pivot, mode, nrhs);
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

        // SAFETY: All tape index buffers are immutable and bounds-validated when constructing
        // `BatchRefactorTape`. Working buffers were capacity-validated above, and the caller
        // owns this ping-pong slot exclusively and waits for the returned `MetalFlight<'a>` before
        // reading or reusing the slot.
        unsafe {
            gpu.ctx
                .dispatch_1d_async(&gpu.pipes.ds_pipe, &buffers, &bytes, batch_size, tg)
        }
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
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor `batch_size` systems ONCE and solve `nrhs` right-hand sides per system in a single
    /// `FP32` Unified-Memory dispatch (`rhs_hi[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_f32_multi_rhs(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };
        self.dispatch_buffers_f32(
            slots_hi, rhs_hi, status_out, nrhs, batch_size, stride, min_pivot, mode,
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
            0,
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
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Solve `batch_size` systems across `nrhs` right-hand sides using already-factored `FP32`
    /// Unified-Memory `slots_hi`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_f32_multi_rhs(
        &self,
        slots_hi: &SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_hi,
            status_out,
            nrhs,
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
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor `batch_size` systems ONCE and solve `nrhs` right-hand sides per system in a single
    /// double-single (`ds_float2`) Unified-Memory dispatch
    /// (`rhs_*[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_ds_multi_rhs(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };
        self.dispatch_buffers_ds(
            slots_hi, slots_lo, rhs_hi, rhs_lo, status_out, nrhs, batch_size, stride, min_pivot,
            mode,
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
            0,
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
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Solve `batch_size` systems across `nrhs` right-hand sides using already-factored
    /// double-single Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_ds_multi_rhs(
        &self,
        slots_hi: &SharedMetalBuffer,
        slots_lo: &SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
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
            nrhs,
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

    /// Factor `batch_size` real sparse systems ONCE from SoA `slots` (`slots[slot * stride + lane]`)
    /// and solve `nrhs` right-hand sides per system in original (unpermuted) coordinates via a
    /// single Metal GPU dispatch, followed by extended-precision CPU `f64` iterative refinement
    /// polish and automatic per-lane CPU `f64` fallback.
    ///
    /// `rhs_batch` is laid out contiguously as `[lane][rhs][orig_row]` (total length
    /// `batch_size * nrhs * tape.nrows()`, i.e. `batch_size` column-major `n × nrhs` blocks) and
    /// is overwritten in place with the unpermuted `f64` solutions for every stable lane
    /// (`ok_lanes[lane] == true`). Failed lanes leave `rhs_batch` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `ok_lanes.len() < batch_size`,
    /// `slots.len() < tape.num_slots() * stride`, or
    /// `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_multi_rhs(
        &self,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedMultiRhsReport, SolveError> {
        self.validate_multi_rhs_host_args(
            slots.len(),
            rhs_batch.len(),
            batch_size,
            stride,
            nrhs,
            min_pivot,
            ok_lanes.len(),
        )?;

        let n = self.tape.nrows();

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedMultiRhsReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs,
                used_metal: false,
                precision,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
        {
            if batch_size >= AUTO_PIPELINE_MIN_BATCH
                && let Ok(piped) = self.run_pipelined_real64(
                    arena,
                    slots,
                    rhs_batch,
                    batch_size,
                    stride,
                    nrhs,
                    AUTO_PIPELINE_CHUNK_SIZE,
                    precision,
                    min_pivot,
                    min_pivot_f32,
                    ok_lanes,
                )
            {
                return Ok(BatchedTapedMultiRhsReport {
                    stable_lanes: piped.stable_lanes,
                    refined_lanes: piped.refined_lanes,
                    fallback_lanes: piped.fallback_lanes,
                    nrhs,
                    used_metal: piped.used_gpu,
                    precision,
                });
            }

            if let Ok(report) = self.run_host_multi_rhs_real(
                arena,
                slots,
                rhs_batch,
                batch_size,
                stride,
                nrhs,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            ) {
                return Ok(report);
            }
        }

        let (stable_lanes, refined_lanes, _) = self.cpu_solve_batch_multi_rhs_real(
            slots, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
        );

        Ok(BatchedTapedMultiRhsReport {
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            nrhs,
            used_metal: false,
            precision,
        })
    }

    /// Factor and solve `batch_size` real sparse systems with `nrhs` right-hand sides per system
    /// using double-buffered ping-pong [`MetalFlight`] CPU↔GPU pipelining.
    ///
    /// Splits `batch_size` into chunks of up to `chunk_size` lanes across two disjoint
    /// Unified-Memory GPU slot sets (`slot 0` and `slot 1`) so asynchronous GPU `Fp32` or
    /// `DoubleSingle` refactorization and triangular solve of chunk `k + 1` executes concurrently
    /// in flight while the CPU performs extended-precision `FP64` residual computation and
    /// iterative refinement polish on chunk `k`. Falls back seamlessly to CPU `FP64` execution
    /// when Metal is unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`), reporting
    /// `used_gpu == false`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `chunk_size == 0` or `min_pivot` is negative or
    /// non-finite, [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `ok_lanes.len() < batch_size`,
    /// `slots.len() < tape.num_slots() * stride`, or
    /// `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pipelined_f64(
        &self,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, SolveError> {
        validate_chunk_size(chunk_size)?;

        self.validate_multi_rhs_host_args(
            slots.len(),
            rhs_batch.len(),
            batch_size,
            stride,
            nrhs,
            min_pivot,
            ok_lanes.len(),
        )?;

        let n = self.tape.nrows();

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedPipelinedReport {
                chunks_executed: 0,
                gpu_flights_submitted: 0,
                overlapped_chunks: 0,
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs,
                max_backward_error: 0.0,
                total_singular_lanes: 0,
                used_gpu: false,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_pipelined_real64(
                arena,
                slots,
                rhs_batch,
                batch_size,
                stride,
                nrhs,
                chunk_size,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            )
        {
            return Ok(report);
        }

        let num_chunks = batch_size.div_ceil(chunk_size);
        let (stable_lanes, refined_lanes, max_backward_error) = self
            .cpu_solve_batch_multi_rhs_real(
                slots, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
            );

        Ok(BatchedTapedPipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            nrhs,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_multi_rhs_real(
        &self,
        arena: &SharedMetalArena,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedMultiRhsReport, MetalError> {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let gpu_stride = aligned_soa_stride(batch_size);
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let mode = mode_for_nrhs(nrhs);

        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedTapedPrecision::Fp32 => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_buf = arena.lease::<f32>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<f32>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row = &slots[s * stride..s * stride + batch_size];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + batch_size];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }
                }

                if nr > 0 {
                    let dst = r_buf.as_mut_slice::<f32>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                dst[(col * n + piv_r) * gpu_stride + lane] =
                                    col_b[orig_r as usize] as f32;
                            }
                        }
                    }
                }

                self.dispatch_buffers_f32(
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    nrhs,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<f32>(total_slots);
                let r_soa = if nr > 0 {
                    r_buf.as_slice::<f32>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(r_soa[(col * n + r) * gpu_stride + lane]);
                            }
                        },
                        |lane, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(s_soa[s * gpu_stride + lane]);
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedMultiRhsReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs,
                    used_metal: true,
                    precision,
                })
            }
            BatchedTapedPrecision::DoubleSingle => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_hi = arena.lease::<f32>(total_slots.max(1))?;
                let mut s_lo = arena.lease::<f32>(total_slots.max(1))?;
                let mut r_hi = arena.lease::<f32>(total_rhs.max(1))?;
                let mut r_lo = arena.lease::<f32>(total_rhs.max(1))?;

                {
                    let d_hi = s_hi.as_mut_slice::<f32>(total_slots);
                    let d_lo = s_lo.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row = &slots[s * stride..s * stride + batch_size];
                        let hi_row = &mut d_hi[s * gpu_stride..s * gpu_stride + batch_size];
                        let lo_row = &mut d_lo[s * gpu_stride..s * gpu_stride + batch_size];
                        for lane in 0..batch_size {
                            let [h, l] = f64_to_ds(src_row[lane]);
                            hi_row[lane] = h;
                            lo_row[lane] = l;
                        }
                    }
                }

                if nr > 0 {
                    let d_hi = r_hi.as_mut_slice::<f32>(total_rhs);
                    let d_lo = r_lo.as_mut_slice::<f32>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                let idx = (col * n + piv_r) * gpu_stride + lane;
                                let [h, l] = f64_to_ds(col_b[orig_r as usize]);
                                d_hi[idx] = h;
                                d_lo[idx] = l;
                            }
                        }
                    }
                }

                self.dispatch_buffers_ds(
                    &s_hi,
                    &s_lo,
                    &r_hi,
                    &r_lo,
                    &mut status_buf,
                    nrhs,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_hi_s = s_hi.as_slice::<f32>(total_slots);
                let s_lo_s = s_lo.as_slice::<f32>(total_slots);
                let r_hi_s = if nr > 0 {
                    r_hi.as_slice::<f32>(total_rhs)
                } else {
                    &[]
                };
                let r_lo_s = if nr > 0 {
                    r_lo.as_slice::<f32>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                let idx = (col * n + r) * gpu_stride + lane;
                                *d = ds_to_f64([r_hi_s[idx], r_lo_s[idx]]);
                            }
                        },
                        |lane, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                let idx = s * gpu_stride + lane;
                                *d = ds_to_f64([s_hi_s[idx], s_lo_s[idx]]);
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedMultiRhsReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs,
                    used_metal: true,
                    precision,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pipelined_real64(
        &self,
        arena: &SharedMetalArena,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, MetalError> {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let num_chunks = batch_size.div_ceil(chunk_size);
        let max_chunk = chunk_size.min(batch_size);
        let gpu_stride = aligned_soa_stride(max_chunk);
        let nr = n * nrhs;
        let total_slots = num_slots * gpu_stride;
        let total_rhs = nr * gpu_stride;
        let row_perm = self.tape.row_perm();
        let mode = mode_for_nrhs(nrhs);

        let chunk_range = |c: usize| chunk_range(c, chunk_size, batch_size);

        let mut gpu_flights_submitted = 0usize;
        let mut overlapped_chunks = 0usize;
        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_backward_error = 0.0_f64;

        match precision {
            BatchedTapedPrecision::Fp32 => {
                let alloc_slot = || -> Result<TapedF32Slot<'_>, MetalError> {
                    Ok(TapedF32Slot {
                        slots: arena.lease::<f32>(total_slots.max(1))?,
                        rhs: arena.lease::<f32>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_f32 = |slot: &mut TapedF32Slot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[f64]| {
                    let dst = slot.slots.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row =
                            &slots[s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + chunk_len];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }

                    if nr > 0 {
                        let dst = slot.rhs.as_mut_slice::<f32>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    dst[(col * n + piv_r) * gpu_stride + local] =
                                        col_b[orig_r as usize] as f32;
                                }
                            }
                        }
                    }
                };

                let mut refine_f32 = |slot: &TapedF32Slot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [f64],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_soa = slot.slots.as_slice::<f32>(total_slots);
                    let r_soa = if nr > 0 {
                        slot.rhs.as_slice::<f32>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(r_soa[(col * n + r) * gpu_stride + local]);
                            }
                        },
                        |local, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(s_soa[s * gpu_stride + local]);
                            }
                        },
                        ok_mut,
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_f32(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_f32_async(
                    &slot0.slots,
                    &slot0.rhs,
                    &slot0.status,
                    nrhs,
                    len0,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_f32(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_f32_async(
                            &slot1.slots,
                            &slot1.rhs,
                            &slot1.status,
                            nrhs,
                            next_len,
                            gpu_stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_f32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_f32(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_f32_async(
                                &slot0.slots,
                                &slot0.rhs,
                                &slot0.status,
                                nrhs,
                                nn_len,
                                gpu_stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_f32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_f32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_f32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        break;
                    }
                }
            }
            BatchedTapedPrecision::DoubleSingle => {
                let alloc_slot = || -> Result<TapedDsSlot<'_>, MetalError> {
                    Ok(TapedDsSlot {
                        slots_hi: arena.lease::<f32>(total_slots.max(1))?,
                        slots_lo: arena.lease::<f32>(total_slots.max(1))?,
                        rhs_hi: arena.lease::<f32>(total_rhs.max(1))?,
                        rhs_lo: arena.lease::<f32>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_ds = |slot: &mut TapedDsSlot<'_>,
                               chunk_start: usize,
                               chunk_len: usize,
                               rhs_cur: &[f64]| {
                    let d_hi = slot.slots_hi.as_mut_slice::<f32>(total_slots);
                    let d_lo = slot.slots_lo.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row =
                            &slots[s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let hi_row = &mut d_hi[s * gpu_stride..s * gpu_stride + chunk_len];
                        let lo_row = &mut d_lo[s * gpu_stride..s * gpu_stride + chunk_len];
                        for local in 0..chunk_len {
                            let [h, l] = f64_to_ds(src_row[local]);
                            hi_row[local] = h;
                            lo_row[local] = l;
                        }
                    }

                    if nr > 0 {
                        let d_hi = slot.rhs_hi.as_mut_slice::<f32>(total_rhs);
                        let d_lo = slot.rhs_lo.as_mut_slice::<f32>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    let idx = (col * n + piv_r) * gpu_stride + local;
                                    let [h, l] = f64_to_ds(col_b[orig_r as usize]);
                                    d_hi[idx] = h;
                                    d_lo[idx] = l;
                                }
                            }
                        }
                    }
                };

                let mut refine_ds = |slot: &TapedDsSlot<'_>,
                                     chunk_start: usize,
                                     chunk_len: usize,
                                     rhs_mut: &mut [f64],
                                     ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_hi_s = slot.slots_hi.as_slice::<f32>(total_slots);
                    let s_lo_s = slot.slots_lo.as_slice::<f32>(total_slots);
                    let r_hi_s = if nr > 0 {
                        slot.rhs_hi.as_slice::<f32>(total_rhs)
                    } else {
                        &[]
                    };
                    let r_lo_s = if nr > 0 {
                        slot.rhs_lo.as_slice::<f32>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                let idx = (col * n + r) * gpu_stride + local;
                                *d = ds_to_f64([r_hi_s[idx], r_lo_s[idx]]);
                            }
                        },
                        |local, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                let idx = s * gpu_stride + local;
                                *d = ds_to_f64([s_hi_s[idx], s_lo_s[idx]]);
                            }
                        },
                        ok_mut,
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_ds(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_ds_async(
                    &slot0.slots_hi,
                    &slot0.slots_lo,
                    &slot0.rhs_hi,
                    &slot0.rhs_lo,
                    &slot0.status,
                    nrhs,
                    len0,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_ds(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_ds_async(
                            &slot1.slots_hi,
                            &slot1.slots_lo,
                            &slot1.rhs_hi,
                            &slot1.rhs_lo,
                            &slot1.status,
                            nrhs,
                            next_len,
                            gpu_stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_ds(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_ds(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_ds_async(
                                &slot0.slots_hi,
                                &slot0.slots_lo,
                                &slot0.rhs_hi,
                                &slot0.rhs_lo,
                                &slot0.status,
                                nrhs,
                                nn_len,
                                gpu_stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_ds(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_ds(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_ds(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        break;
                    }
                }
            }
        }

        Ok(BatchedTapedPipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted,
            overlapped_chunks,
            stable_lanes,
            refined_lanes,
            fallback_lanes,
            nrhs,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: true,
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
