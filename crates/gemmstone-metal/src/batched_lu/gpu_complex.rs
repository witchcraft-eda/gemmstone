//! Complex (`Complex32` and ~`48`-bit `DoubleSingleComplex`) Metal GPU dispatch, buffer APIs,
//! and double-buffered [`MetalFlight`] pipelining for [`super::BatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalError, MetalFlight, MetalPipeline, SharedBufferLease, SharedMetalArena, SharedMetalBuffer,
    f64_to_ds,
};
use gemmstone_core::{Complex, SolveError};
#[cfg(doc)]
use gemmstone_sparse::BatchRefactorTape;

use crate::batched_dense_lu::{Complex32Pod, DsComplex2};
use crate::batched_harness::{
    AUTO_PIPELINE_CHUNK_SIZE, AUTO_PIPELINE_MIN_BATCH, MODE_FACTOR_AND_SOLVE, MODE_FACTOR_ONLY,
    MODE_SOLVE_ONLY, aligned_soa_stride, chunk_range, mode_for_nrhs, validate_chunk_size,
};

use super::{
    BatchedTapedComplexPrecision, BatchedTapedComplexReport, BatchedTapedLu,
    BatchedTapedPipelinedReport,
};

struct TapedComplexSlot<'a> {
    slots: SharedBufferLease<'a>,
    rhs: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

impl BatchedTapedLu {
    /// Dispatch complex (`Complex32Pod` or `DsComplex2`) taped LU directly on Unified-Memory
    /// buffers.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_complex(
        &self,
        pipe: &MetalPipeline,
        elem_size: usize,
        slots: &SharedMetalBuffer,
        rhs: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_single_slot(
            pipe, elem_size, slots, rhs, status_out, nrhs, batch_size, stride, min_pivot, mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_complex_async<'a>(
        &'a self,
        pipe: &'static MetalPipeline,
        elem_size: usize,
        slots: &'a SharedMetalBuffer,
        rhs: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        self.dispatch_buffers_single_slot_async(
            pipe, elem_size, slots, rhs, status_out, nrhs, batch_size, stride, min_pivot, mode,
        )
    }

    /// Factor `batch_size` sparse systems in place inside caller-owned [`Complex32Pod`] (`float2`)
    /// Unified-Memory SoA buffers (`slots[slot * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if buffer allocation or GPU command execution fails.
    pub fn factor_buffers_complex32(
        &self,
        slots: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<Complex32Pod>(1)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            slots,
            &dummy_rhs,
            status_out,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored [`Complex32Pod`] (`float2`) systems across `nrhs`
    /// right-hand sides (`rhs[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_complex32(
        &self,
        slots: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor `batch_size` [`Complex32Pod`] (`float2`) systems ONCE and solve `nrhs` right-hand
    /// sides per system in a single Unified-Memory GPU dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_complex32(
        &self,
        slots: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        self.dispatch_buffers_complex(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    /// Factor `batch_size` sparse systems in place inside caller-owned [`DsComplex2`] (~`48`-bit
    /// double-single complex) Unified-Memory SoA buffers (`slots[slot * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if buffer allocation or GPU command execution fails.
    pub fn factor_buffers_dsc(
        &self,
        slots: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<DsComplex2>(1)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            slots,
            &dummy_rhs,
            status_out,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored [`DsComplex2`] (~`48`-bit double-single complex) systems
    /// across `nrhs` right-hand sides (`rhs[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_dsc(
        &self,
        slots: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor `batch_size` [`DsComplex2`] (~`48`-bit double-single complex) systems ONCE and solve
    /// `nrhs` right-hand sides per system in a single Unified-Memory GPU dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_dsc(
        &self,
        slots: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        self.dispatch_buffers_complex(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    /// Factor and solve `batch_size` complex sparse systems with a single right-hand side per
    /// system from planar-SoA `(slots_re, slots_im)` (populated via
    /// [`BatchRefactorTape::scatter_compressed_batch_complex`]) in original coordinates.
    ///
    /// `rhs_batch` has length `batch_size * tape.nrows()` laid out contiguously as
    /// `[lane][orig_row]` and is overwritten in place with the unpermuted `Complex<f64>` solutions
    /// for all stable lanes (`ok_lanes[lane] == true`).
    ///
    /// Executes in `Complex32` (`float2`) or ~`48`-bit `DoubleSingleComplex` (`ds_complex2`) on
    /// Metal GPU paired with CPU `Complex<f64>` iterative refinement polish and automatic CPU
    /// fallback when Metal is unavailable or disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// any slice length or stride is incompatible with `(batch_size, tape.nrows(), tape.num_slots())`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, SolveError> {
        self.solve_batch_complex_multi_rhs(
            slots_re, slots_im, rhs_batch, batch_size, stride, 1, precision, min_pivot, ok_lanes,
        )
    }

    /// Factor `batch_size` complex sparse systems ONCE from planar-SoA `(slots_re, slots_im)` and
    /// solve `nrhs` right-hand sides per system in original (unpermuted) coordinates via a single
    /// Metal GPU dispatch (`Complex32` or ~`48`-bit `DoubleSingleComplex`), followed by
    /// extended-precision CPU `Complex<f64>` iterative refinement polish and automatic CPU
    /// `Complex<f64>` fallback.
    ///
    /// `rhs_batch` is laid out contiguously as `[lane][rhs][orig_row]` (length
    /// `batch_size * nrhs * tape.nrows()`, i.e. `batch_size` column-major `n × nrhs` blocks) and
    /// is overwritten in place with the unpermuted `Complex<f64>` solutions for every stable lane
    /// (`ok_lanes[lane] == true`). Failed lanes leave `rhs_batch` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `stride < batch_size`, `ok_lanes.len() < batch_size`, `slots_re`/`slots_im` is shorter than
    /// `tape.num_slots() * stride`, or `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex_multi_rhs(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, SolveError> {
        self.validate_multi_rhs_host_args(
            slots_re.len().min(slots_im.len()),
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
            return Ok(BatchedTapedComplexReport {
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
                && let Ok(piped) = self.run_pipelined_complex64(
                    arena,
                    slots_re,
                    slots_im,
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
                return Ok(BatchedTapedComplexReport {
                    stable_lanes: piped.stable_lanes,
                    refined_lanes: piped.refined_lanes,
                    fallback_lanes: piped.fallback_lanes,
                    nrhs,
                    used_metal: piped.used_gpu,
                    precision,
                });
            }

            if let Ok(report) = self.run_host_multi_rhs_complex(
                arena,
                slots_re,
                slots_im,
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

        let (stable_lanes, refined_lanes, _) = self.cpu_solve_batch_multi_rhs_complex(
            slots_re, slots_im, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
        );

        Ok(BatchedTapedComplexReport {
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            nrhs,
            used_metal: false,
            precision,
        })
    }

    /// Factor and solve `batch_size` complex sparse systems with `nrhs` right-hand sides per
    /// system using double-buffered ping-pong [`MetalFlight`] CPU↔GPU pipelining.
    ///
    /// Splits `batch_size` into chunks of up to `chunk_size` lanes across two disjoint
    /// Unified-Memory GPU slot sets (`slot 0` and `slot 1`) so asynchronous GPU `Complex32` or
    /// `DoubleSingleComplex` refactorization and triangular solve of chunk `k + 1` executes
    /// concurrently in flight while the CPU performs extended-precision `Complex<f64>` residual
    /// computation and iterative refinement polish on chunk `k`. Falls back seamlessly to CPU
    /// `Complex<f64>` execution when Metal is unavailable or disabled
    /// (`CAULDRUN_DISABLE_METAL=1`), reporting `used_gpu == false`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `chunk_size == 0` or `min_pivot` is negative or
    /// non-finite, [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `ok_lanes.len() < batch_size`,
    /// `slots_re`/`slots_im` is shorter than `tape.num_slots() * stride`, or
    /// `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pipelined_complex64(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, SolveError> {
        validate_chunk_size(chunk_size)?;

        self.validate_multi_rhs_host_args(
            slots_re.len().min(slots_im.len()),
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
            && let Ok(report) = self.run_pipelined_complex64(
                arena,
                slots_re,
                slots_im,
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
            .cpu_solve_batch_multi_rhs_complex(
                slots_re, slots_im, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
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

    /// Factor and solve `batch_size` complex sparse systems in pivoted planar-SoA `f64` host
    /// slices (`slots_re/im[slot * stride + lane]`, `rhs_re/im[piv_row * stride + lane]`), running
    /// on Metal GPU in `Complex32` or ~`48`-bit `DoubleSingleComplex` with CPU `Complex<f64>`
    /// iterative refinement polish and transparent CPU fallback.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on size overflow, or [`SolveError::DimensionMismatch`] if
    /// `stride < batch_size`, `ok_lanes.len() < batch_size`, `slots_re`/`slots_im` is shorter than
    /// `tape.num_slots() * stride`, or `rhs_re`/`rhs_im` is shorter than `tape.nrows() * stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_complex_f64(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, SolveError> {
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

        if slots_re.len() < total_slots || slots_im.len() < total_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (total_slots, 1),
                actual: (slots_re.len().min(slots_im.len()), 1),
            });
        }
        if rhs_re.len() < total_rhs || rhs_im.len() < total_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (total_rhs, 1),
                actual: (rhs_re.len().min(rhs_im.len()), 1),
            });
        }

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedComplexReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs: 1,
                used_metal: false,
                precision,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_host_pivoted_complex(
                arena,
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                batch_size,
                stride,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            )
        {
            return Ok(report);
        }

        let stable_lanes = self.tape.factor_and_solve_pivoted_soa_complex(
            slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
        )?;

        Ok(BatchedTapedComplexReport {
            stable_lanes,
            refined_lanes: 0,
            fallback_lanes: stable_lanes,
            nrhs: 1,
            used_metal: false,
            precision,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_multi_rhs_complex(
        &self,
        arena: &SharedMetalArena,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let gpu_stride = aligned_soa_stride(batch_size);
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let mode = mode_for_nrhs(nrhs);

        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedTapedComplexPrecision::Complex32 => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_buf = arena.lease::<Complex32Pod>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<Complex32Pod>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<Complex32Pod>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re[s * stride..s * stride + batch_size];
                        let im_row = &slots_im[s * stride..s * stride + batch_size];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + batch_size];
                        for lane in 0..batch_size {
                            dst_row[lane] =
                                Complex32Pod::new(re_row[lane] as f32, im_row[lane] as f32);
                        }
                    }
                }

                if nr > 0 {
                    let dst = r_buf.as_mut_slice::<Complex32Pod>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                dst[(col * n + piv_r) * gpu_stride + lane] =
                                    Complex32Pod::from_complex64(col_b[orig_r as usize]);
                            }
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.c32_pipe,
                    std::mem::size_of::<Complex32Pod>(),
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
                let s_soa = s_buf.as_slice::<Complex32Pod>(total_slots);
                let r_soa = if nr > 0 {
                    r_buf.as_slice::<Complex32Pod>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs,
                    used_metal: true,
                    precision,
                })
            }
            BatchedTapedComplexPrecision::DoubleSingleComplex => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_buf = arena.lease::<DsComplex2>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<DsComplex2>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<DsComplex2>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re[s * stride..s * stride + batch_size];
                        let im_row = &slots_im[s * stride..s * stride + batch_size];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + batch_size];
                        for lane in 0..batch_size {
                            dst_row[lane] =
                                DsComplex2::new(f64_to_ds(re_row[lane]), f64_to_ds(im_row[lane]));
                        }
                    }
                }

                if nr > 0 {
                    let dst = r_buf.as_mut_slice::<DsComplex2>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                dst[(col * n + piv_r) * gpu_stride + lane] =
                                    DsComplex2::from_complex64(col_b[orig_r as usize]);
                            }
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.dsc_pipe,
                    std::mem::size_of::<DsComplex2>(),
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
                let s_soa = s_buf.as_slice::<DsComplex2>(total_slots);
                let r_soa = if nr > 0 {
                    r_buf.as_slice::<DsComplex2>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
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
    fn run_host_pivoted_complex(
        &self,
        arena: &SharedMetalArena,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let gpu_stride = aligned_soa_stride(batch_size);
        let total_slots = num_slots * gpu_stride;
        let total_rhs = n * gpu_stride;

        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedTapedComplexPrecision::Complex32 => {
                let mut s_buf = arena.lease::<Complex32Pod>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<Complex32Pod>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<Complex32Pod>(total_slots);
                    for s in 0..num_slots {
                        for lane in 0..batch_size {
                            let src_idx = s * stride + lane;
                            dst[s * gpu_stride + lane] = Complex32Pod::new(
                                slots_re[src_idx] as f32,
                                slots_im[src_idx] as f32,
                            );
                        }
                    }
                }
                {
                    let dst = r_buf.as_mut_slice::<Complex32Pod>(total_rhs);
                    for r in 0..n {
                        for lane in 0..batch_size {
                            let src_idx = r * stride + lane;
                            dst[r * gpu_stride + lane] =
                                Complex32Pod::new(rhs_re[src_idx] as f32, rhs_im[src_idx] as f32);
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.c32_pipe,
                    std::mem::size_of::<Complex32Pod>(),
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    1,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    MODE_FACTOR_AND_SOLVE,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<Complex32Pod>(total_slots);
                let r_soa = r_buf.as_slice::<Complex32Pod>(total_rhs);

                let (stable_lanes, refined_lanes, fallback_lanes) = self
                    .polish_and_finalize_pivoted_complex(
                        slots_re,
                        slots_im,
                        rhs_re,
                        rhs_im,
                        batch_size,
                        stride,
                        min_pivot,
                        status,
                        |lane, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[r * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs: 1,
                    used_metal: true,
                    precision,
                })
            }
            BatchedTapedComplexPrecision::DoubleSingleComplex => {
                let mut s_buf = arena.lease::<DsComplex2>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<DsComplex2>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<DsComplex2>(total_slots);
                    for s in 0..num_slots {
                        for lane in 0..batch_size {
                            let src_idx = s * stride + lane;
                            dst[s * gpu_stride + lane] = DsComplex2::new(
                                f64_to_ds(slots_re[src_idx]),
                                f64_to_ds(slots_im[src_idx]),
                            );
                        }
                    }
                }
                {
                    let dst = r_buf.as_mut_slice::<DsComplex2>(total_rhs);
                    for r in 0..n {
                        for lane in 0..batch_size {
                            let src_idx = r * stride + lane;
                            dst[r * gpu_stride + lane] = DsComplex2::new(
                                f64_to_ds(rhs_re[src_idx]),
                                f64_to_ds(rhs_im[src_idx]),
                            );
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.dsc_pipe,
                    std::mem::size_of::<DsComplex2>(),
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    1,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    MODE_FACTOR_AND_SOLVE,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<DsComplex2>(total_slots);
                let r_soa = r_buf.as_slice::<DsComplex2>(total_rhs);

                let (stable_lanes, refined_lanes, fallback_lanes) = self
                    .polish_and_finalize_pivoted_complex(
                        slots_re,
                        slots_im,
                        rhs_re,
                        rhs_im,
                        batch_size,
                        stride,
                        min_pivot,
                        status,
                        |lane, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[r * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs: 1,
                    used_metal: true,
                    precision,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pipelined_complex64(
        &self,
        arena: &SharedMetalArena,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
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
            BatchedTapedComplexPrecision::Complex32 => {
                let pipe: &'static MetalPipeline = &gpu.pipes.c32_pipe;
                let elem_size = std::mem::size_of::<Complex32Pod>();

                let alloc_slot = || -> Result<TapedComplexSlot<'_>, MetalError> {
                    Ok(TapedComplexSlot {
                        slots: arena.lease::<Complex32Pod>(total_slots.max(1))?,
                        rhs: arena.lease::<Complex32Pod>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_c32 = |slot: &mut TapedComplexSlot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[Complex<f64>]| {
                    let dst = slot.slots.as_mut_slice::<Complex32Pod>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let im_row = &slots_im
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + chunk_len];
                        for local in 0..chunk_len {
                            dst_row[local] =
                                Complex32Pod::new(re_row[local] as f32, im_row[local] as f32);
                        }
                    }

                    if nr > 0 {
                        let dst = slot.rhs.as_mut_slice::<Complex32Pod>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    dst[(col * n + piv_r) * gpu_stride + local] =
                                        Complex32Pod::from_complex64(col_b[orig_r as usize]);
                                }
                            }
                        }
                    }
                };

                let mut refine_c32 = |slot: &TapedComplexSlot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [Complex<f64>],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_soa = slot.slots.as_slice::<Complex32Pod>(total_slots);
                    let r_soa = if nr > 0 {
                        slot.rhs.as_slice::<Complex32Pod>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + local].to_complex64();
                            }
                        },
                        |local, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + local].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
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
                pack_c32(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_complex_async(
                    pipe,
                    elem_size,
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
                        pack_c32(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_complex_async(
                            pipe,
                            elem_size,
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
                        refine_c32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_c32(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_complex_async(
                                pipe,
                                elem_size,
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
                            refine_c32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_c32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_c32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        break;
                    }
                }
            }
            BatchedTapedComplexPrecision::DoubleSingleComplex => {
                let pipe: &'static MetalPipeline = &gpu.pipes.dsc_pipe;
                let elem_size = std::mem::size_of::<DsComplex2>();

                let alloc_slot = || -> Result<TapedComplexSlot<'_>, MetalError> {
                    Ok(TapedComplexSlot {
                        slots: arena.lease::<DsComplex2>(total_slots.max(1))?,
                        rhs: arena.lease::<DsComplex2>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_dsc = |slot: &mut TapedComplexSlot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[Complex<f64>]| {
                    let dst = slot.slots.as_mut_slice::<DsComplex2>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let im_row = &slots_im
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + chunk_len];
                        for local in 0..chunk_len {
                            dst_row[local] =
                                DsComplex2::new(f64_to_ds(re_row[local]), f64_to_ds(im_row[local]));
                        }
                    }

                    if nr > 0 {
                        let dst = slot.rhs.as_mut_slice::<DsComplex2>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    dst[(col * n + piv_r) * gpu_stride + local] =
                                        DsComplex2::from_complex64(col_b[orig_r as usize]);
                                }
                            }
                        }
                    }
                };

                let mut refine_dsc = |slot: &TapedComplexSlot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [Complex<f64>],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_soa = slot.slots.as_slice::<DsComplex2>(total_slots);
                    let r_soa = if nr > 0 {
                        slot.rhs.as_slice::<DsComplex2>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + local].to_complex64();
                            }
                        },
                        |local, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + local].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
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
                pack_dsc(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_complex_async(
                    pipe,
                    elem_size,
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
                        pack_dsc(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_complex_async(
                            pipe,
                            elem_size,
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
                        refine_dsc(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_dsc(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_complex_async(
                                pipe,
                                elem_size,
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
                            refine_dsc(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_dsc(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_dsc(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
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
}
