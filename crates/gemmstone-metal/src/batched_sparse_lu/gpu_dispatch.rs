//! Real (`f64`) streaming and VRAM-resident GPU dispatch entrypoints for
//! [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(doc)]
use cauldrun_metal::MetalFlight;
use gemmstone_core::{Executor, SolveError};

use crate::batched_harness::{MODE_FACTOR_AND_SOLVE, MODE_FACTOR_ONLY, MODE_SOLVE_ONLY};
use crate::telemetry::record_gpu_receipt;

use super::pack::{
    ChunkPackSpec, ChunkWindow, PackLayout, pack_chunk_real, pack_rhs_real_contiguous,
    pack_vals_real_contiguous,
};
use super::schedule::{BatchedSparseLuParams, DispatchBuffers, MetalChunkSlot, SlotBindings};
use super::{
    BatchSliceInput, BatchSliceOutput, BatchedSparseLuReport, BatchedSparsePrecision,
    ContiguousInput, ContiguousOutput, MetalBatchedSparseLu, PerCircuitInput, PerCircuitOutput,
    SparseHostState, StreamChunkDesc, VramChunkBuffers, VramChunkDesc, VramLaneState,
};

impl MetalBatchedSparseLu {
    /// Factor and solve a batch of real `f64` sparse circuits provided as per-circuit slices.
    ///
    /// Each `values_per_circuit[lane]` must have length `self.nnz_pattern()`. Each
    /// `rhs_per_circuit[lane]` must have uniform length `nrhs * self.dim()` (with `nrhs == 1` for
    /// standard single-RHS solves or column-major `n × nrhs` blocks for multi-RHS solves).
    /// `x_out` must have length `values_per_circuit.len()`; each `x_out[lane]` is resized only if
    /// its length differs from `nrhs * self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems, or
    /// [`SolveError::DimensionMismatch`] if any slice count or length is incompatible with the
    /// prepared sparsity pattern.
    pub fn factor_and_solve_batch_f64(
        &mut self,
        values_per_circuit: &[&[f64]],
        rhs_per_circuit: &[&[f64]],
        x_out: &mut [Vec<f64>],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.factor_and_solve_batch_f64_with_executor(
            values_per_circuit,
            rhs_per_circuit,
            x_out,
            Executor::Seq,
        )
    }

    /// Factor and solve a batch of real `f64` sparse circuits and compute exact per-lane
    /// Oettli–Prager componentwise backward errors into `berr_out` (length `values_per_circuit.len()`,
    /// with `f64::INFINITY` for any singular lane).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems, or
    /// [`SolveError::DimensionMismatch`] if slice counts/lengths (including `berr_out`) do not match.
    pub fn factor_and_solve_batch_f64_with_berr(
        &mut self,
        values_per_circuit: &[&[f64]],
        rhs_per_circuit: &[&[f64]],
        x_out: &mut [Vec<f64>],
        berr_out: &mut [f64],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        if berr_out.len() != values_per_circuit.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (values_per_circuit.len(), 1),
                actual: (berr_out.len(), 1),
            });
        }

        let report = self.factor_and_solve_batch_f64(values_per_circuit, rhs_per_circuit, x_out)?;
        self.compute_lane_backward_errors_f64(
            values_per_circuit,
            rhs_per_circuit,
            x_out,
            berr_out,
        )?;

        for &s_lane in &report.singular_lanes {
            if let Some(slot) = berr_out.get_mut(s_lane) {
                *slot = f64::INFINITY;
            }
        }

        Ok(report)
    }

    /// Compute exact per-lane Oettli–Prager componentwise backward errors `max_i |b_i - (Ax)_i| / (|b_i| + (|A||x|)_i)`
    /// into `berr_out` reusing the pre-built CSR residual map with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems, or
    /// [`SolveError::DimensionMismatch`] if slice counts or dimensions do not match.
    pub fn compute_lane_backward_errors_f64(
        &mut self,
        values_per_circuit: &[&[f64]],
        rhs_per_circuit: &[&[f64]],
        x_out: &[Vec<f64>],
        berr_out: &mut [f64],
    ) -> Result<(), SolveError> {
        self.ensure_domain(false)?;
        let batch_size = values_per_circuit.len();
        if rhs_per_circuit.len() != batch_size
            || x_out.len() != batch_size
            || berr_out.len() != batch_size
        {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (berr_out.len(), 1),
            });
        }

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        for lane in 0..batch_size {
            if values_per_circuit[lane].len() != nnz
                || rhs_per_circuit[lane].len() != x_out[lane].len()
                || (n > 0 && !rhs_per_circuit[lane].len().is_multiple_of(n))
            {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (x_out[lane].len(), 1),
                });
            }

            let nrhs = rhs_per_circuit[lane].len().checked_div(n).unwrap_or(0);
            let mut worst = 0.0_f64;
            for col in 0..nrhs {
                let off = col * n;
                let (_, berr) = super::polish::compute_real_residual_and_cberr(
                    &self.host.csr_map,
                    values_per_circuit[lane],
                    &rhs_per_circuit[lane][off..off + n],
                    &x_out[lane][off..off + n],
                    &mut self.host.scratch.r_real,
                );
                if berr > worst || !berr.is_finite() {
                    worst = berr;
                }
            }
            berr_out[lane] = worst;
        }

        Ok(())
    }

    /// Executor-aware counterpart of [`Self::factor_and_solve_batch_f64`] that parallelizes host
    /// SoA packing and unpacking across `exec` lanes when `exec.lanes() > 1` and the active lane
    /// count is at least `64`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if `exec` is cancelled, [`SolveError::InvalidOption`] if
    /// this engine was prepared for complex systems, or [`SolveError::DimensionMismatch`] if any
    /// slice count or length is incompatible with the prepared sparsity pattern.
    pub fn factor_and_solve_batch_f64_with_executor(
        &mut self,
        values_per_circuit: &[&[f64]],
        rhs_per_circuit: &[&[f64]],
        x_out: &mut [Vec<f64>],
        exec: Executor<'_>,
    ) -> Result<BatchedSparseLuReport, SolveError> {
        exec.check_cancelled()?;
        self.ensure_domain(false)?;

        let batch_size = values_per_circuit.len();

        if rhs_per_circuit.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (rhs_per_circuit.len(), 1),
            });
        }

        if x_out.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (x_out.len(), 1),
            });
        }

        if batch_size == 0 {
            return Ok(self.empty_report(0, 1));
        }

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let first_rhs_len = rhs_per_circuit[0].len();
        let nrhs = if n == 0 {
            if first_rhs_len == 0 { 1 } else { 0 }
        } else {
            if !first_rhs_len.is_multiple_of(n) {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (first_rhs_len, 1),
                });
            }
            first_rhs_len / n
        };

        for (vals, rhs) in values_per_circuit.iter().zip(rhs_per_circuit.iter()) {
            if vals.len() != nnz {
                return Err(SolveError::DimensionMismatch {
                    expected: (nnz, 1),
                    actual: (vals.len(), 1),
                });
            }

            if rhs.len() != first_rhs_len {
                return Err(SolveError::DimensionMismatch {
                    expected: (first_rhs_len, 1),
                    actual: (rhs.len(), 1),
                });
            }
        }

        for dst in x_out.iter_mut() {
            if dst.len() != first_rhs_len {
                dst.resize(first_rhs_len, 0.0_f64);
            }
        }

        let input = PerCircuitInput {
            values: values_per_circuit,
            rhs: rhs_per_circuit,
        };
        let mut output = PerCircuitOutput { out: x_out };

        self.execute_factor_and_solve_real(batch_size, nrhs, &input, &mut output, exec)
    }

    /// Zero-allocation contiguous-slice real `f64` batched sparse LU factorization and solve.
    ///
    /// - `values_batch` is flat `[lane][nnz]` with length `batch_size * self.nnz_pattern()`.
    /// - `rhs_batch` and `x_out` are flat `[lane][col][orig_row]` with length
    ///   `batch_size * nrhs * self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// any slice length differs from the required contiguous size.
    pub fn factor_and_solve_contiguous_f64(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        values_batch: &[f64],
        rhs_batch: &[f64],
        x_out: &mut [f64],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.factor_and_solve_contiguous_f64_with_executor(
            batch_size,
            nrhs,
            values_batch,
            rhs_batch,
            x_out,
            Executor::Seq,
        )
    }

    /// Executor-aware counterpart of [`Self::factor_and_solve_contiguous_f64`] that parallelizes
    /// host SoA packing and unpacking across `exec` lanes when `exec.lanes() > 1` and the active
    /// lane count is at least `64`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if `exec` is cancelled, [`SolveError::InvalidOption`] if
    /// this engine was prepared for complex systems, [`SolveError::OutOfRange`] on dimension
    /// overflow, or [`SolveError::DimensionMismatch`] if any slice length differs from the
    /// required contiguous size.
    pub fn factor_and_solve_contiguous_f64_with_executor(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        values_batch: &[f64],
        rhs_batch: &[f64],
        x_out: &mut [f64],
        exec: Executor<'_>,
    ) -> Result<BatchedSparseLuReport, SolveError> {
        exec.check_cancelled()?;
        self.ensure_domain(false)?;
        self.validate_contiguous_args(
            batch_size,
            nrhs,
            values_batch.len(),
            rhs_batch.len(),
            x_out.len(),
        )?;

        if batch_size == 0 {
            return Ok(self.empty_report(0, nrhs));
        }

        let input = ContiguousInput {
            nnz: self.host.nnz_pattern,
            nr: self.host.dim * nrhs,
            values: values_batch,
            rhs: rhs_batch,
        };
        let mut output = ContiguousOutput {
            nr: self.host.dim * nrhs,
            out: x_out,
        };

        self.execute_factor_and_solve_real(batch_size, nrhs, &input, &mut output, exec)
    }

    /// Factor `batch_size` real `f64` sparse circuits ONCE into persistent VRAM factor slots.
    ///
    /// Subsequent [`Self::solve_vram_f64`] calls solve any number of right-hand-side sweeps
    /// directly against the GPU-resident `L`/`U` factors without re-uploading or re-factoring the
    /// matrices.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `values_batch.len() != batch_size * self.nnz_pattern()`.
    pub fn factor_vram_f64(
        &mut self,
        batch_size: usize,
        values_batch: &[f64],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.factor_vram_f64_with_executor(batch_size, values_batch, Executor::Seq)
    }

    /// Executor-aware counterpart of [`Self::factor_vram_f64`] that parallelizes host SoA value
    /// packing across `exec` lanes when `exec.lanes() > 1` and `batch_size >= 64`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if `exec` is cancelled, [`SolveError::InvalidOption`] if
    /// this engine was prepared for complex systems, [`SolveError::OutOfRange`] on dimension
    /// overflow, or [`SolveError::DimensionMismatch`] if
    /// `values_batch.len() != batch_size * self.nnz_pattern()`.
    pub fn factor_vram_f64_with_executor(
        &mut self,
        batch_size: usize,
        values_batch: &[f64],
        exec: Executor<'_>,
    ) -> Result<BatchedSparseLuReport, SolveError> {
        exec.check_cancelled()?;
        self.ensure_domain(false)?;

        let expected_vals = batch_size
            .checked_mul(self.host.nnz_pattern)
            .ok_or(SolveError::OutOfRange)?;

        if values_batch.len() != expected_vals {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_vals, 1),
                actual: (values_batch.len(), 1),
            });
        }

        self.host.vram_factored_batch = batch_size;
        self.host.vram_cpu_lus_f64.clear();

        if batch_size == 0 || self.host.dim == 0 {
            self.host.vram_factored_stride = batch_size.next_multiple_of(32);
            self.host.vram_gpu_status.clear();
            self.host.vram_gpu_status.resize(batch_size, 1);
            self.host.vram_lane_state.clear();
            self.host
                .vram_lane_state
                .resize(batch_size, VramLaneState::GpuFactored);
            self.host.vram_values_f64.clear();
            return Ok(self.empty_report(batch_size, 0));
        }

        // Retain original FP64 values in a reusable buffer for optional solve_vram polish and
        // CPU fallback without reallocating across sweeps of the same size.
        self.host.vram_values_f64.clear();
        self.host.vram_values_f64.extend_from_slice(values_batch);

        self.host.vram_gpu_status.clear();
        self.host.vram_gpu_status.resize(batch_size, 0);
        self.host.vram_lane_state.clear();
        self.host
            .vram_lane_state
            .resize(batch_size, VramLaneState::Singular);

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();
        let stride = batch_size.next_multiple_of(32);
        self.host.vram_factored_stride = stride;

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_vram_capacity(nnz, num_slots, batch_size, &mut self.vram_reallocations)
                .is_ok()
        {
            let io_precision = if gpu.schedule.use_gpu_ir {
                self.host.options.precision.to_ds_domain()
            } else {
                self.host.options.precision
            };
            pack_vals_real_contiguous(
                PackLayout {
                    precision: io_precision,
                    use_coop_sram: gpu.schedule.use_coop_sram,
                },
                values_batch,
                batch_size,
                nnz,
                &mut gpu.vram.vals_in,
                exec,
            );

            let params = BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: batch_size as u32,
                slot_stride: stride as u32,
                work_stride: 1,
                lane_offset: 0,
                nrhs: 0,
                min_pivot_f32: self.host.options.min_pivot_abs as f32,
                mode: MODE_FACTOR_ONLY,
                write_slots: 1,
                has_val_pos: u32::from(!self.host.csr_map.val_pos.is_empty()),
                target_berr_f32: self.host.options.target_berr as f32,
                num_elim_levels: gpu.schedule.num_elim_levels,
                num_fwd_levels: gpu.schedule.num_fwd_levels,
                num_back_levels: gpu.schedule.num_back_levels,
            };

            if let Ok(receipt) = gpu
                .schedule
                .dispatch_timed(DispatchBuffers::from_vram_factor(&gpu.vram), params)
            {
                let (flops, bytes) = self.host.estimate_batch_flops_bytes(batch_size, 0, true);
                let core_receipt = record_gpu_receipt(
                    self.roofline.as_deref(),
                    "metal_batched_sparse_lu_factor_f64",
                    flops,
                    bytes,
                    receipt,
                );
                let gpu_us = receipt.effective_elapsed_us();
                let gpu_hw_ns = core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0);

                let status = gpu.vram.status.as_slice::<u32>(batch_size);
                let mut converged = 0usize;
                let mut fallback = 0usize;
                let mut singular_lanes = Vec::new();

                for (lane, &st) in status.iter().enumerate() {
                    if st >= 1 {
                        self.host.vram_gpu_status[lane] = 1;
                        self.host.vram_lane_state[lane] = VramLaneState::GpuFactored;
                        converged += 1;
                    } else {
                        let vals_lane = &values_batch[lane * nnz..(lane + 1) * nnz];

                        match self.host.factor_cpu_fallback_lane_real(lane, vals_lane) {
                            VramLaneState::CpuTapeFactored => {
                                self.host.vram_lane_state[lane] = VramLaneState::CpuTapeFactored;
                                converged += 1;
                                fallback += 1;
                            }
                            VramLaneState::CpuSparseLuFactored => {
                                self.host.vram_lane_state[lane] =
                                    VramLaneState::CpuSparseLuFactored;
                                converged += 1;
                                fallback += 1;
                            }
                            VramLaneState::Singular | VramLaneState::GpuFactored => {
                                self.host.vram_lane_state[lane] = VramLaneState::Singular;
                                singular_lanes.push(lane);
                            }
                        }
                    }
                }

                return Ok(BatchedSparseLuReport {
                    batch_size,
                    nrhs: 0,
                    dim: n,
                    nnz_pattern: nnz,
                    num_btf_blocks: self.host.num_btf_blocks,
                    num_factor_slots: num_slots,
                    gpu_flights_submitted: 1,
                    overlapped_chunks: 0,
                    converged_lanes: converged,
                    polished_lanes: 0,
                    fallback_lanes: fallback,
                    singular_lanes,
                    max_backward_error: 0.0,
                    used_gpu: true,
                    total_gpu_us: gpu_us,
                    total_gpu_hardware_ns: gpu_hw_ns,
                });
            }
        }

        // Full CPU fallback for `factor_vram_f64`.
        let needed_cpu_slots = batch_size
            .checked_mul(num_slots)
            .ok_or(SolveError::OutOfRange)?;
        self.host.vram_cpu_slots_re.resize(needed_cpu_slots, 0.0);

        let mut converged = 0usize;
        let mut singular_lanes = Vec::new();

        for lane in 0..batch_size {
            let vals_lane = &values_batch[lane * nnz..(lane + 1) * nnz];
            let state = self.host.factor_cpu_fallback_lane_real(lane, vals_lane);
            self.host.vram_lane_state[lane] = state;

            if matches!(
                state,
                VramLaneState::CpuTapeFactored | VramLaneState::CpuSparseLuFactored
            ) {
                converged += 1;
            } else {
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs: 0,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: 0,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: 0.0,
            used_gpu: false,
            total_gpu_us: 0,
            total_gpu_hardware_ns: 0,
        })
    }

    /// Solve `nrhs` right-hand sides per circuit directly from persistent VRAM factors produced by
    /// [`Self::factor_vram_f64`] without re-uploading or re-factoring the sparse matrices.
    ///
    /// Uses double-buffered ping-pong [`MetalFlight`] pipelining against the read-only VRAM factor
    /// arena when `batch_size > options.chunk_size`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared for complex systems,
    /// [`SolveError::InvalidFactorization`] if [`Self::factor_vram_f64`] has not been called,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `rhs_batch` or `x_out` length differs from `factored_vram_batch_size * nrhs * dim`.
    pub fn solve_vram_f64(
        &mut self,
        nrhs: usize,
        rhs_batch: &[f64],
        x_out: &mut [f64],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.solve_vram_f64_with_executor(nrhs, rhs_batch, x_out, Executor::Seq)
    }

    /// Executor-aware counterpart of [`Self::solve_vram_f64`] that parallelizes host SoA RHS
    /// packing and solution unpacking across `exec` lanes when `exec.lanes() > 1` and the chunk
    /// size is at least `64`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if `exec` is cancelled, [`SolveError::InvalidOption`] if
    /// prepared for complex systems, [`SolveError::InvalidFactorization`] if
    /// [`Self::factor_vram_f64`] has not been called, [`SolveError::OutOfRange`] on dimension
    /// overflow, or [`SolveError::DimensionMismatch`] if `rhs_batch` or `x_out` length differs
    /// from `factored_vram_batch_size * nrhs * dim`.
    pub fn solve_vram_f64_with_executor(
        &mut self,
        nrhs: usize,
        rhs_batch: &[f64],
        x_out: &mut [f64],
        exec: Executor<'_>,
    ) -> Result<BatchedSparseLuReport, SolveError> {
        exec.check_cancelled()?;
        self.ensure_domain(false)?;

        let batch_size = self.host.vram_factored_batch;

        if self.host.vram_lane_state.len() != batch_size
            || (batch_size == 0 && self.host.vram_factored_stride == 0)
        {
            return Err(SolveError::InvalidFactorization);
        }

        let expected_rhs = batch_size
            .checked_mul(nrhs)
            .and_then(|v| v.checked_mul(self.host.dim))
            .ok_or(SolveError::OutOfRange)?;

        if rhs_batch.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (rhs_batch.len(), 1),
            });
        }

        if x_out.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (x_out.len(), 1),
            });
        }

        if batch_size == 0 || self.host.dim == 0 || nrhs == 0 {
            return Ok(self.empty_report(batch_size, nrhs));
        }

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();
        let chunk_size = self.host.options.chunk_size.min(batch_size).max(1);
        let vram_stride = self.host.vram_factored_stride;

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_ping_pong_capacity(
                    n,
                    nnz,
                    num_slots,
                    chunk_size,
                    nrhs,
                    &mut self.vram_reallocations,
                )
                .is_ok()
        {
            let host = &mut self.host;
            let roofline = self.roofline.as_deref();
            let (flops_per_lane, bytes_per_lane) = host.estimate_batch_flops_bytes(1, nrhs, false);
            let precision = host.options.precision;
            let schedule = &gpu.schedule;
            let vram_slots = &gpu.vram.slots;
            let vram_dummy_vals = &gpu.vram.vals_in;
            let [slot0, slot1] = &mut gpu.ping_pong;

            let num_chunks = batch_size.div_ceil(chunk_size);
            let work_stride = chunk_size.next_multiple_of(32);

            let chunk_range = |c: usize| -> (usize, usize) {
                let start = c * chunk_size;
                let len = (batch_size - start).min(chunk_size);
                (start, len)
            };

            let mut gpu_flights_submitted = 0usize;
            let mut overlapped_chunks = 0usize;
            let mut converged_lanes = 0usize;
            let mut polished_lanes = 0usize;
            let mut fallback_lanes = 0usize;
            let mut singular_lanes = Vec::new();
            let mut max_berr = 0.0_f64;
            let mut total_gpu_us = 0u64;
            let mut total_gpu_hardware_ns = 0u64;

            let min_pivot_f32 = host.options.min_pivot_abs as f32;
            let target_berr_f32 = host.options.target_berr as f32;
            let has_val_pos = u32::from(!host.csr_map.val_pos.is_empty());
            let use_coop_sram = schedule.use_coop_sram;
            let io_precision = if schedule.use_gpu_ir {
                precision.to_ds_domain()
            } else {
                precision
            };
            let make_params = |start: usize, len: usize| BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: len as u32,
                slot_stride: vram_stride as u32,
                work_stride: work_stride as u32,
                lane_offset: start as u32,
                nrhs: nrhs as u32,
                min_pivot_f32,
                mode: MODE_SOLVE_ONLY,
                write_slots: 0,
                has_val_pos,
                target_berr_f32,
                num_elim_levels: schedule.num_elim_levels,
                num_fwd_levels: schedule.num_fwd_levels,
                num_back_levels: schedule.num_back_levels,
            };

            let io_layout = PackLayout {
                precision: io_precision,
                use_coop_sram,
            };
            let pack_chunk =
                |slot: &mut MetalChunkSlot, gpu_status: &[u32], start: usize, len: usize| {
                    pack_rhs_real_contiguous(
                        io_layout,
                        rhs_batch,
                        ChunkWindow { start, len },
                        n * nrhs,
                        &mut slot.rhs_io,
                        exec,
                    );
                    slot.status
                        .as_mut_slice::<u32>(len)
                        .copy_from_slice(&gpu_status[start..start + len]);
                };

            let mut finish_chunk = |host: &mut SparseHostState,
                                    slot: &MetalChunkSlot,
                                    start: usize,
                                    len: usize,
                                    x_dst: &mut [f64]| {
                let stats = host.polish_vram_chunk_real(
                    VramChunkDesc {
                        precision,
                        start,
                        len,
                        nrhs,
                        vram_stride,
                    },
                    rhs_batch,
                    x_dst,
                    VramChunkBuffers { vram_slots, slot },
                    &mut singular_lanes,
                    exec,
                );
                converged_lanes += stats.converged;
                polished_lanes += stats.polished;
                fallback_lanes += stats.fallback;

                if stats.max_berr > max_berr {
                    max_berr = stats.max_berr;
                }
            };

            let (start0, len0) = chunk_range(0);
            pack_chunk(slot0, &host.vram_gpu_status, start0, len0);
            slot0.set_params(make_params(start0, len0));

            let mut b0: Option<SlotBindings<'_>> = None;
            let mut b1: Option<SlotBindings<'_>> = None;
            let b0_ref = b0.insert(schedule.bind_buffers(
                DispatchBuffers::from_vram_solve(vram_dummy_vals, vram_slots, slot0),
                &slot0.params,
            ));

            'gpu_dispatch: {
                let Ok(mut flight0) = schedule.dispatch_bound_async(b0_ref, len0, true) else {
                    break 'gpu_dispatch;
                };
                gpu_flights_submitted += 1;
                let mut cur_chunk = 0usize;
                let mut gpu_failed = false;

                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_chunk(slot1, &host.vram_gpu_status, next_start, next_len);
                        slot1.set_params(make_params(next_start, next_len));
                        let b1_ref = b1.insert(schedule.bind_buffers(
                            DispatchBuffers::from_vram_solve(vram_dummy_vals, vram_slots, slot1),
                            &slot1.params,
                        ));

                        let Ok(flight1) = schedule.dispatch_bound_async(b1_ref, next_len, true)
                        else {
                            let _ = flight0.wait();
                            gpu_failed = true;
                            break;
                        };
                        gpu_flights_submitted += 1;

                        let Ok(r0) = flight0.wait() else {
                            let _ = flight1.wait();
                            gpu_failed = true;
                            break;
                        };
                        b0 = None;
                        let c0 = record_gpu_receipt(
                            roofline,
                            "metal_batched_sparse_lu_solve_f64",
                            flops_per_lane.saturating_mul(cur_len as u64),
                            bytes_per_lane.saturating_mul(cur_len as u64),
                            r0,
                        );
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        total_gpu_hardware_ns = total_gpu_hardware_ns
                            .saturating_add(c0.hardware_gpu_elapsed_ns().unwrap_or(0));
                        finish_chunk(host, slot0, cur_start, cur_len, x_out);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;

                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_chunk(slot0, &host.vram_gpu_status, nn_start, nn_len);
                            slot0.set_params(make_params(nn_start, nn_len));
                            let b0_ref = b0.insert(schedule.bind_buffers(
                                DispatchBuffers::from_vram_solve(
                                    vram_dummy_vals,
                                    vram_slots,
                                    slot0,
                                ),
                                &slot0.params,
                            ));

                            let Ok(f0_next) = schedule.dispatch_bound_async(b0_ref, nn_len, true)
                            else {
                                let _ = flight1.wait();
                                gpu_failed = true;
                                break;
                            };
                            flight0 = f0_next;
                            gpu_flights_submitted += 1;

                            let Ok(r1) = flight1.wait() else {
                                let _ = flight0.wait();
                                gpu_failed = true;
                                break;
                            };
                            b1 = None;
                            let c1 = record_gpu_receipt(
                                roofline,
                                "metal_batched_sparse_lu_solve_f64",
                                flops_per_lane.saturating_mul(next_len as u64),
                                bytes_per_lane.saturating_mul(next_len as u64),
                                r1,
                            );
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            total_gpu_hardware_ns = total_gpu_hardware_ns
                                .saturating_add(c1.hardware_gpu_elapsed_ns().unwrap_or(0));
                            finish_chunk(host, slot1, next_start, next_len, x_out);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            let Ok(r1) = flight1.wait() else {
                                gpu_failed = true;
                                break;
                            };
                            let c1 = record_gpu_receipt(
                                roofline,
                                "metal_batched_sparse_lu_solve_f64",
                                flops_per_lane.saturating_mul(next_len as u64),
                                bytes_per_lane.saturating_mul(next_len as u64),
                                r1,
                            );
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            total_gpu_hardware_ns = total_gpu_hardware_ns
                                .saturating_add(c1.hardware_gpu_elapsed_ns().unwrap_or(0));
                            finish_chunk(host, slot1, next_start, next_len, x_out);
                            break;
                        }
                    } else {
                        let Ok(r0) = flight0.wait() else {
                            gpu_failed = true;
                            break;
                        };
                        let c0 = record_gpu_receipt(
                            roofline,
                            "metal_batched_sparse_lu_solve_f64",
                            flops_per_lane.saturating_mul(cur_len as u64),
                            bytes_per_lane.saturating_mul(cur_len as u64),
                            r0,
                        );
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        total_gpu_hardware_ns = total_gpu_hardware_ns
                            .saturating_add(c0.hardware_gpu_elapsed_ns().unwrap_or(0));
                        finish_chunk(host, slot0, cur_start, cur_len, x_out);
                        break;
                    }
                }

                if !gpu_failed {
                    return Ok(BatchedSparseLuReport {
                        batch_size,
                        nrhs,
                        dim: n,
                        nnz_pattern: nnz,
                        num_btf_blocks: host.num_btf_blocks,
                        num_factor_slots: num_slots,
                        gpu_flights_submitted,
                        overlapped_chunks,
                        converged_lanes,
                        polished_lanes,
                        fallback_lanes,
                        singular_lanes,
                        max_backward_error: max_berr,
                        used_gpu: true,
                        total_gpu_us,
                        total_gpu_hardware_ns,
                    });
                }
            }
        }

        // Full CPU solve against pre-factored host factors.
        let mut converged = 0usize;
        let mut polished = 0usize;
        let mut singular_lanes = Vec::new();
        let mut max_berr = 0.0_f64;
        let nr = n * nrhs;

        for lane in 0..batch_size {
            let rhs_lane = &rhs_batch[lane * nr..(lane + 1) * nr];
            let x_lane = &mut x_out[lane * nr..(lane + 1) * nr];

            let (ok, lane_pol, lane_berr) = self
                .host
                .solve_vram_cpu_lane_real(lane, nrhs, rhs_lane, x_lane);

            if ok {
                converged += 1;
                if lane_pol {
                    polished += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            } else {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: polished,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: max_berr,
            used_gpu: false,
            total_gpu_us: 0,
            total_gpu_hardware_ns: 0,
        })
    }

    fn execute_factor_and_solve_real<I, O>(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        input: &I,
        output: &mut O,
        exec: Executor<'_>,
    ) -> Result<BatchedSparseLuReport, SolveError>
    where
        I: BatchSliceInput<f64>,
        O: BatchSliceOutput<f64>,
    {
        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();

        if n == 0 {
            return Ok(self.empty_report(batch_size, nrhs));
        }

        let chunk_size = self.host.options.chunk_size.min(batch_size).max(1);
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_ping_pong_capacity(
                    n,
                    nnz,
                    num_slots,
                    chunk_size,
                    nrhs,
                    &mut self.vram_reallocations,
                )
                .is_ok()
        {
            let host = &mut self.host;
            let roofline = self.roofline.as_deref();
            let (flops_per_lane, bytes_per_lane) = host.estimate_batch_flops_bytes(1, nrhs, true);
            let precision = host.options.precision;
            let schedule = &gpu.schedule;
            let [slot0, slot1] = &mut gpu.ping_pong;

            let num_chunks = batch_size.div_ceil(chunk_size);
            let chunk_stride = chunk_size.next_multiple_of(32);

            let chunk_range = |c: usize| -> (usize, usize) {
                let start = c * chunk_size;
                let len = (batch_size - start).min(chunk_size);
                (start, len)
            };

            let mut gpu_flights_submitted = 0usize;
            let mut overlapped_chunks = 0usize;
            let mut converged_lanes = 0usize;
            let mut polished_lanes = 0usize;
            let mut fallback_lanes = 0usize;
            let mut singular_lanes = Vec::new();
            let mut max_berr = 0.0_f64;
            let mut total_gpu_us = 0u64;
            let mut total_gpu_hardware_ns = 0u64;

            let min_pivot_f32 = host.options.min_pivot_abs as f32;
            let target_berr_f32 = host.options.target_berr as f32;
            let has_val_pos = u32::from(!host.csr_map.val_pos.is_empty());
            let use_coop_sram = schedule.use_coop_sram;
            let io_precision = if schedule.use_gpu_ir {
                precision.to_ds_domain()
            } else {
                precision
            };
            let write_slots = !use_coop_sram
                || mode == MODE_FACTOR_ONLY
                || (!schedule.use_gpu_ir
                    && host.options.polish_fp64
                    && precision == BatchedSparsePrecision::Fp32);
            let make_params = |len: usize| BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: len as u32,
                slot_stride: chunk_stride as u32,
                work_stride: chunk_stride as u32,
                lane_offset: 0,
                nrhs: nrhs as u32,
                min_pivot_f32,
                mode,
                write_slots: u32::from(write_slots),
                has_val_pos,
                target_berr_f32,
                num_elim_levels: schedule.num_elim_levels,
                num_fwd_levels: schedule.num_fwd_levels,
                num_back_levels: schedule.num_back_levels,
            };

            let io_layout = PackLayout {
                precision: io_precision,
                use_coop_sram,
            };
            let pack_chunk = |slot: &mut MetalChunkSlot, start: usize, len: usize| {
                pack_chunk_real(
                    io_layout,
                    input,
                    ChunkPackSpec {
                        start,
                        len,
                        nnz,
                        nr: n * nrhs,
                    },
                    slot,
                    exec,
                );
            };

            let mut finish_chunk =
                |slot: &MetalChunkSlot, start: usize, len: usize, out: &mut O| {
                    let stats = host.polish_stream_chunk_real(
                        StreamChunkDesc {
                            precision,
                            slots_available: write_slots,
                            start,
                            len,
                            nrhs,
                            slot_stride: chunk_stride,
                        },
                        input,
                        out,
                        slot,
                        &mut singular_lanes,
                        exec,
                    );
                    converged_lanes += stats.converged;
                    polished_lanes += stats.polished;
                    fallback_lanes += stats.fallback;

                    if stats.max_berr > max_berr {
                        max_berr = stats.max_berr;
                    }
                };

            let (start0, len0) = chunk_range(0);
            pack_chunk(slot0, start0, len0);
            slot0.set_params(make_params(len0));

            let mut b0: Option<SlotBindings<'_>> = None;
            let mut b1: Option<SlotBindings<'_>> = None;
            let b0_ref = b0.insert(
                schedule.bind_buffers(DispatchBuffers::from_chunk_slot(slot0), &slot0.params),
            );

            'gpu_dispatch: {
                let Ok(mut flight0) = schedule.dispatch_bound_async(b0_ref, len0, false) else {
                    break 'gpu_dispatch;
                };
                gpu_flights_submitted += 1;
                let mut cur_chunk = 0usize;
                let mut gpu_failed = false;

                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_chunk(slot1, next_start, next_len);
                        slot1.set_params(make_params(next_len));
                        let b1_ref =
                            b1.insert(schedule.bind_buffers(
                                DispatchBuffers::from_chunk_slot(slot1),
                                &slot1.params,
                            ));

                        let Ok(flight1) = schedule.dispatch_bound_async(b1_ref, next_len, false)
                        else {
                            let _ = flight0.wait();
                            gpu_failed = true;
                            break;
                        };
                        gpu_flights_submitted += 1;

                        let Ok(r0) = flight0.wait() else {
                            let _ = flight1.wait();
                            gpu_failed = true;
                            break;
                        };
                        b0 = None;
                        let c0 = record_gpu_receipt(
                            roofline,
                            "metal_batched_sparse_lu_f64",
                            flops_per_lane.saturating_mul(cur_len as u64),
                            bytes_per_lane.saturating_mul(cur_len as u64),
                            r0,
                        );
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        total_gpu_hardware_ns = total_gpu_hardware_ns
                            .saturating_add(c0.hardware_gpu_elapsed_ns().unwrap_or(0));
                        finish_chunk(slot0, cur_start, cur_len, output);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;

                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_chunk(slot0, nn_start, nn_len);
                            slot0.set_params(make_params(nn_len));
                            let b0_ref = b0.insert(schedule.bind_buffers(
                                DispatchBuffers::from_chunk_slot(slot0),
                                &slot0.params,
                            ));

                            let Ok(f0_next) = schedule.dispatch_bound_async(b0_ref, nn_len, false)
                            else {
                                let _ = flight1.wait();
                                gpu_failed = true;
                                break;
                            };
                            flight0 = f0_next;
                            gpu_flights_submitted += 1;

                            let Ok(r1) = flight1.wait() else {
                                let _ = flight0.wait();
                                gpu_failed = true;
                                break;
                            };
                            b1 = None;
                            let c1 = record_gpu_receipt(
                                roofline,
                                "metal_batched_sparse_lu_f64",
                                flops_per_lane.saturating_mul(next_len as u64),
                                bytes_per_lane.saturating_mul(next_len as u64),
                                r1,
                            );
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            total_gpu_hardware_ns = total_gpu_hardware_ns
                                .saturating_add(c1.hardware_gpu_elapsed_ns().unwrap_or(0));
                            finish_chunk(slot1, next_start, next_len, output);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            let Ok(r1) = flight1.wait() else {
                                gpu_failed = true;
                                break;
                            };
                            let c1 = record_gpu_receipt(
                                roofline,
                                "metal_batched_sparse_lu_f64",
                                flops_per_lane.saturating_mul(next_len as u64),
                                bytes_per_lane.saturating_mul(next_len as u64),
                                r1,
                            );
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            total_gpu_hardware_ns = total_gpu_hardware_ns
                                .saturating_add(c1.hardware_gpu_elapsed_ns().unwrap_or(0));
                            finish_chunk(slot1, next_start, next_len, output);
                            break;
                        }
                    } else {
                        let Ok(r0) = flight0.wait() else {
                            gpu_failed = true;
                            break;
                        };
                        let c0 = record_gpu_receipt(
                            roofline,
                            "metal_batched_sparse_lu_f64",
                            flops_per_lane.saturating_mul(cur_len as u64),
                            bytes_per_lane.saturating_mul(cur_len as u64),
                            r0,
                        );
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        total_gpu_hardware_ns = total_gpu_hardware_ns
                            .saturating_add(c0.hardware_gpu_elapsed_ns().unwrap_or(0));
                        finish_chunk(slot0, cur_start, cur_len, output);
                        break;
                    }
                }

                if !gpu_failed {
                    return Ok(BatchedSparseLuReport {
                        batch_size,
                        nrhs,
                        dim: n,
                        nnz_pattern: nnz,
                        num_btf_blocks: host.num_btf_blocks,
                        num_factor_slots: num_slots,
                        gpu_flights_submitted,
                        overlapped_chunks,
                        converged_lanes,
                        polished_lanes,
                        fallback_lanes,
                        singular_lanes,
                        max_backward_error: max_berr,
                        used_gpu: true,
                        total_gpu_us,
                        total_gpu_hardware_ns,
                    });
                }
            }
        }

        // Full CPU FP64 fallback path.
        let mut converged = 0usize;
        let mut polished = 0usize;
        let mut singular_lanes = Vec::new();
        let mut max_berr = 0.0_f64;

        for lane in 0..batch_size {
            let vals_lane = input.vals_lane(lane);
            let rhs_lane = input.rhs_lane(lane);
            let x_lane = output.lane_mut(lane);

            let (ok, lane_pol, lane_berr) = self
                .host
                .cpu_solve_lane_real(vals_lane, nrhs, rhs_lane, x_lane);

            if ok {
                converged += 1;
                if lane_pol {
                    polished += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            } else {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: polished,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: max_berr,
            used_gpu: false,
            total_gpu_us: 0,
            total_gpu_hardware_ns: 0,
        })
    }
}
