//! Real (`f64`) componentwise backward-error verification, iterative refinement polish, and
//! CPU `SparseLu` fallback routines for [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::SharedMetalBuffer;
use gemmstone_core::{ConjTrans, Executor, VectorViewMut};
use gemmstone_sparse::{CompressedView, NumericLuOptions, SparseLu};

use crate::batched_harness::IR_MAX_ITERS;

use super::pack::{
    PARALLEL_PACK_MIN_LANES, read_lu_lane_real, read_rhs_io_real, unpack_rhs_chunk_real,
};
use super::schedule::{CsrResidualMap, MetalChunkSlot};
use super::{
    BatchSliceInput, BatchSliceOutput, BatchedSparsePrecision, OutputChunkMut, SparseHostState,
    VramLaneState,
};

pub(super) struct ChunkPolishStats {
    pub(super) converged: usize,
    pub(super) polished: usize,
    pub(super) fallback: usize,
    pub(super) max_berr: f64,
}

impl SparseHostState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn polish_stream_chunk_real<I, O>(
        &mut self,
        precision: BatchedSparsePrecision,
        slots_available: bool,
        chunk_start: usize,
        chunk_len: usize,
        nrhs: usize,
        slot_stride: usize,
        input: &I,
        output: &mut O,
        slot: &MetalChunkSlot,
        singular_lanes: &mut Vec<usize>,
        exec: Executor<'_>,
    ) -> ChunkPolishStats
    where
        I: BatchSliceInput<f64>,
        O: BatchSliceOutput<f64>,
    {
        let status = slot.status.as_slice::<u32>(chunk_len);
        let n = self.dim;
        let nr = n * nrhs;
        let use_coop_sram = self.use_coop_sram;
        let io_precision = if self.use_gpu_ir {
            precision.to_ds_domain()
        } else {
            precision
        };
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;

        let pre_unpacked = nrhs > 0 && exec.lanes() > 1 && chunk_len >= PARALLEL_PACK_MIN_LANES;
        if pre_unpacked {
            unpack_rhs_chunk_real(
                io_precision,
                use_coop_sram,
                &slot.rhs_io,
                status,
                None,
                chunk_len,
                slot_stride,
                nr,
                output.chunk_mut(chunk_start, chunk_len),
                exec,
            );
        }

        let mut stats = ChunkPolishStats {
            converged: 0,
            polished: 0,
            fallback: 0,
            max_berr: 0.0,
        };

        let mut local = 0usize;

        while local < chunk_len {
            // Fast 4-lane fused CSR backward-error verification when 4 consecutive lanes succeeded.
            if nrhs == 1
                && local + 4 <= chunk_len
                && status[local] >= 1
                && status[local + 1] >= 1
                && status[local + 2] >= 1
                && status[local + 3] >= 1
            {
                let l0 = chunk_start + local;
                if !pre_unpacked {
                    for k in 0..4 {
                        read_rhs_io_real(
                            io_precision,
                            use_coop_sram,
                            &slot.rhs_io,
                            local + k,
                            slot_stride,
                            n,
                            output.lane_mut(l0 + k),
                        );
                    }
                }

                let berrs = verify_4lanes_real_cberr(
                    &self.csr_map,
                    [
                        input.vals_lane(l0),
                        input.vals_lane(l0 + 1),
                        input.vals_lane(l0 + 2),
                        input.vals_lane(l0 + 3),
                    ],
                    [
                        input.rhs_lane(l0),
                        input.rhs_lane(l0 + 1),
                        input.rhs_lane(l0 + 2),
                        input.rhs_lane(l0 + 3),
                    ],
                    [
                        output.lane(l0),
                        output.lane(l0 + 1),
                        output.lane(l0 + 2),
                        output.lane(l0 + 3),
                    ],
                );

                for k in 0..4 {
                    let berr = berrs[k];
                    if berr.is_finite() && (!polish || berr <= target_berr) {
                        stats.converged += 1;
                        if status[local + k] == 2 {
                            stats.polished += 1;
                        }
                        if berr > stats.max_berr {
                            stats.max_berr = berr;
                        }
                        continue;
                    }

                    let lane = l0 + k;
                    let vals_lane = input.vals_lane(lane);
                    let rhs_lane = input.rhs_lane(lane);
                    let x_lane = output.lane_mut(lane);

                    let (ok, lane_pol, lane_berr) = self.verify_and_polish_lane_real(
                        precision,
                        slots_available,
                        vals_lane,
                        rhs_lane,
                        x_lane,
                        1,
                        &slot.slots,
                        slot_stride,
                        local + k,
                    );

                    if ok {
                        stats.converged += 1;
                        if lane_pol || status[local + k] == 2 {
                            stats.polished += 1;
                        }
                        if lane_berr > stats.max_berr {
                            stats.max_berr = lane_berr;
                        }
                        continue;
                    }

                    let (cpu_ok, cpu_pol, cpu_berr) =
                        self.cpu_solve_lane_real(vals_lane, 1, rhs_lane, x_lane);

                    if cpu_ok {
                        stats.converged += 1;
                        stats.fallback += 1;
                        if cpu_pol {
                            stats.polished += 1;
                        }
                        if cpu_berr > stats.max_berr {
                            stats.max_berr = cpu_berr;
                        }
                    } else {
                        x_lane.fill(0.0);
                        singular_lanes.push(lane);
                    }
                }

                local += 4;
                continue;
            }

            let st = status[local];
            let lane = chunk_start + local;
            let vals_lane = input.vals_lane(lane);
            let rhs_lane = input.rhs_lane(lane);
            let x_lane = output.lane_mut(lane);

            if st >= 1 {
                if nrhs == 0 {
                    stats.converged += 1;
                    local += 1;
                    continue;
                }

                if !pre_unpacked {
                    read_rhs_io_real(
                        io_precision,
                        use_coop_sram,
                        &slot.rhs_io,
                        local,
                        slot_stride,
                        nr,
                        x_lane,
                    );
                }

                let (ok, lane_pol, lane_berr) = self.verify_and_polish_lane_real(
                    precision,
                    slots_available,
                    vals_lane,
                    rhs_lane,
                    x_lane,
                    nrhs,
                    &slot.slots,
                    slot_stride,
                    local,
                );

                if ok {
                    stats.converged += 1;
                    if lane_pol || st == 2 {
                        stats.polished += 1;
                    }
                    if lane_berr > stats.max_berr {
                        stats.max_berr = lane_berr;
                    }
                    local += 1;
                    continue;
                }
            }

            let (cpu_ok, cpu_pol, cpu_berr) =
                self.cpu_solve_lane_real(vals_lane, nrhs, rhs_lane, x_lane);

            if cpu_ok {
                stats.converged += 1;
                stats.fallback += 1;
                if cpu_pol {
                    stats.polished += 1;
                }
                if cpu_berr > stats.max_berr {
                    stats.max_berr = cpu_berr;
                }
            } else {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
            }

            local += 1;
        }

        stats
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn polish_vram_chunk_real(
        &mut self,
        precision: BatchedSparsePrecision,
        chunk_start: usize,
        chunk_len: usize,
        nrhs: usize,
        vram_stride: usize,
        rhs_batch: &[f64],
        x_out: &mut [f64],
        status: &[u32],
        vram_slots: &SharedMetalBuffer,
        rhs_io: &SharedMetalBuffer,
        singular_lanes: &mut Vec<usize>,
        exec: Executor<'_>,
    ) -> ChunkPolishStats {
        let n = self.dim;
        let nnz = self.nnz_pattern;
        let nr = n * nrhs;
        let use_coop_sram = self.use_coop_sram;
        let io_precision = if self.use_gpu_ir {
            precision.to_ds_domain()
        } else {
            precision
        };
        let io_stride = chunk_len.next_multiple_of(32);
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;

        let pre_unpacked = nrhs > 0 && exec.lanes() > 1 && chunk_len >= PARALLEL_PACK_MIN_LANES;
        if pre_unpacked {
            unpack_rhs_chunk_real(
                io_precision,
                use_coop_sram,
                rhs_io,
                status,
                Some(&self.vram_lane_state[chunk_start..chunk_start + chunk_len]),
                chunk_len,
                io_stride,
                nr,
                OutputChunkMut::Contiguous {
                    slice: &mut x_out[chunk_start * nr..(chunk_start + chunk_len) * nr],
                    nr,
                },
                exec,
            );
        }

        let mut stats = ChunkPolishStats {
            converged: 0,
            polished: 0,
            fallback: 0,
            max_berr: 0.0,
        };

        let mut local = 0usize;

        while local < chunk_len {
            let l0 = chunk_start + local;

            if nrhs == 1
                && local + 4 <= chunk_len
                && self.vram_lane_state[l0] == VramLaneState::GpuFactored
                && self.vram_lane_state[l0 + 1] == VramLaneState::GpuFactored
                && self.vram_lane_state[l0 + 2] == VramLaneState::GpuFactored
                && self.vram_lane_state[l0 + 3] == VramLaneState::GpuFactored
                && status[local] >= 1
                && status[local + 1] >= 1
                && status[local + 2] >= 1
                && status[local + 3] >= 1
            {
                if !pre_unpacked {
                    for k in 0..4 {
                        let lane = l0 + k;
                        read_rhs_io_real(
                            io_precision,
                            use_coop_sram,
                            rhs_io,
                            local + k,
                            io_stride,
                            n,
                            &mut x_out[lane * n..(lane + 1) * n],
                        );
                    }
                }

                let berrs = verify_4lanes_real_cberr(
                    &self.csr_map,
                    [
                        &self.vram_values_f64[l0 * nnz..(l0 + 1) * nnz],
                        &self.vram_values_f64[(l0 + 1) * nnz..(l0 + 2) * nnz],
                        &self.vram_values_f64[(l0 + 2) * nnz..(l0 + 3) * nnz],
                        &self.vram_values_f64[(l0 + 3) * nnz..(l0 + 4) * nnz],
                    ],
                    [
                        &rhs_batch[l0 * n..(l0 + 1) * n],
                        &rhs_batch[(l0 + 1) * n..(l0 + 2) * n],
                        &rhs_batch[(l0 + 2) * n..(l0 + 3) * n],
                        &rhs_batch[(l0 + 3) * n..(l0 + 4) * n],
                    ],
                    [
                        &x_out[l0 * n..(l0 + 1) * n],
                        &x_out[(l0 + 1) * n..(l0 + 2) * n],
                        &x_out[(l0 + 2) * n..(l0 + 3) * n],
                        &x_out[(l0 + 3) * n..(l0 + 4) * n],
                    ],
                );

                for k in 0..4 {
                    let berr = berrs[k];
                    if berr.is_finite() && (!polish || berr <= target_berr) {
                        stats.converged += 1;
                        if status[local + k] == 2 {
                            stats.polished += 1;
                        }
                        if berr > stats.max_berr {
                            stats.max_berr = berr;
                        }
                        continue;
                    }

                    let lane = l0 + k;
                    let rhs_lane = &rhs_batch[lane * n..(lane + 1) * n];
                    let x_lane = &mut x_out[lane * n..(lane + 1) * n];
                    let vals_start = lane * nnz;
                    let vals_end = vals_start + nnz;

                    let (ok, lane_pol, lane_berr) = self.verify_and_polish_vram_lane_real(
                        precision,
                        vals_start..vals_end,
                        rhs_lane,
                        x_lane,
                        1,
                        vram_slots,
                        vram_stride,
                        lane,
                    );

                    if ok {
                        stats.converged += 1;
                        if lane_pol || status[local + k] == 2 {
                            stats.polished += 1;
                        }
                        if lane_berr > stats.max_berr {
                            stats.max_berr = lane_berr;
                        }
                        continue;
                    }

                    let vals_copy = self.vram_values_f64[vals_start..vals_end].to_vec();
                    let (cpu_ok, cpu_pol, cpu_berr) =
                        self.cpu_solve_lane_real(&vals_copy, 1, rhs_lane, x_lane);

                    if cpu_ok {
                        stats.converged += 1;
                        stats.fallback += 1;
                        if cpu_pol {
                            stats.polished += 1;
                        }
                        if cpu_berr > stats.max_berr {
                            stats.max_berr = cpu_berr;
                        }
                    } else {
                        x_lane.fill(0.0);
                        singular_lanes.push(lane);
                    }
                }

                local += 4;
                continue;
            }

            let st = status[local];
            let lane = l0;
            let rhs_lane = &rhs_batch[lane * nr..(lane + 1) * nr];
            let x_lane = &mut x_out[lane * nr..(lane + 1) * nr];

            if self.vram_lane_state[lane] == VramLaneState::Singular {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
                local += 1;
                continue;
            }

            if self.vram_lane_state[lane] == VramLaneState::GpuFactored && st >= 1 {
                if !pre_unpacked {
                    read_rhs_io_real(
                        io_precision,
                        use_coop_sram,
                        rhs_io,
                        local,
                        io_stride,
                        nr,
                        x_lane,
                    );
                }

                let vals_start = lane * nnz;
                let vals_end = vals_start + nnz;
                let (ok, lane_pol, lane_berr) = self.verify_and_polish_vram_lane_real(
                    precision,
                    vals_start..vals_end,
                    rhs_lane,
                    x_lane,
                    nrhs,
                    vram_slots,
                    vram_stride,
                    lane,
                );

                if ok {
                    stats.converged += 1;
                    if lane_pol || st == 2 {
                        stats.polished += 1;
                    }
                    if lane_berr > stats.max_berr {
                        stats.max_berr = lane_berr;
                    }
                    local += 1;
                    continue;
                }
            }

            // Lane was factored on CPU fallback or failed GPU solve precision: solve on CPU.
            let (cpu_ok, cpu_pol, cpu_berr) = if matches!(
                self.vram_lane_state[lane],
                VramLaneState::CpuTapeFactored | VramLaneState::CpuSparseLuFactored
            ) {
                self.solve_vram_cpu_lane_real(lane, nrhs, rhs_lane, x_lane)
            } else {
                let vals_copy = self.vram_values_f64[lane * nnz..(lane + 1) * nnz].to_vec();
                self.cpu_solve_lane_real(&vals_copy, nrhs, rhs_lane, x_lane)
            };

            if cpu_ok {
                stats.converged += 1;
                stats.fallback += 1;
                if cpu_pol {
                    stats.polished += 1;
                }
                if cpu_berr > stats.max_berr {
                    stats.max_berr = cpu_berr;
                }
            } else {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
            }

            local += 1;
        }

        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_polish_vram_lane_real(
        &mut self,
        precision: BatchedSparsePrecision,
        vals_range: std::ops::Range<usize>,
        rhs_lane: &[f64],
        x_lane: &mut [f64],
        nrhs: usize,
        slots_buf: &SharedMetalBuffer,
        slot_stride: usize,
        slot_lane: usize,
    ) -> (bool, bool, f64) {
        let n = self.dim;
        let num_slots = self.tape.num_slots();
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;
        let min_pivot = self.options.min_pivot_abs;

        let mut lu_loaded = false;
        let mut lane_polished = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let b_col = &rhs_lane[col * n..(col + 1) * n];
            let x_col = &mut x_lane[col * n..(col + 1) * n];

            if !x_col.iter().all(|v| v.is_finite()) {
                return (false, false, f64::INFINITY);
            }

            let vals_lane = &self.vram_values_f64[vals_range.clone()];
            let (mut r_inf, mut berr) = compute_real_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_real,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                if !lu_loaded {
                    read_lu_lane_real(
                        precision,
                        self.use_coop_sram,
                        slots_buf,
                        num_slots,
                        slot_stride,
                        slot_lane,
                        self.tape.diag_slots(),
                        &mut self.scratch.lu_re,
                    );
                    lu_loaded = true;
                }

                let row_perm = self.tape.row_perm();
                let col_perm = self.tape.col_perm();

                for iter in 0..IR_MAX_ITERS {
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        self.scratch.dx_real[piv_r] = self.scratch.r_real[orig_r as usize];
                    }

                    if !self
                        .tape
                        .solve_pivoted_single(
                            &self.scratch.lu_re,
                            &mut self.scratch.dx_real,
                            min_pivot,
                        )
                        .unwrap_or(false)
                    {
                        break;
                    }

                    let mut finite = true;
                    for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                        let oc = orig_c as usize;
                        let v = x_col[oc] + self.scratch.dx_real[piv_c];
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        self.scratch.x_cand_real[oc] = v;
                    }

                    if !finite {
                        break;
                    }

                    let vals_lane = &self.vram_values_f64[vals_range.clone()];
                    let (r_inf_new, berr_new) = compute_real_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        &self.scratch.x_cand_real,
                        &mut self.scratch.r_cand_real,
                    );

                    if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                        let prev_r_inf = r_inf;
                        x_col.copy_from_slice(&self.scratch.x_cand_real);
                        self.scratch
                            .r_real
                            .copy_from_slice(&self.scratch.r_cand_real);
                        r_inf = r_inf_new;
                        berr = berr_new;
                        lane_polished = true;

                        if berr <= target_berr {
                            break;
                        }

                        if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                            break;
                        }
                    } else {
                        break;
                    }
                }

                if berr > target_berr {
                    return (false, lane_polished, berr);
                }
            }

            if berr > lane_max_berr {
                lane_max_berr = berr;
            }
        }

        (true, lane_polished, lane_max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_polish_lane_real(
        &mut self,
        precision: BatchedSparsePrecision,
        slots_available: bool,
        vals_lane: &[f64],
        rhs_lane: &[f64],
        x_lane: &mut [f64],
        nrhs: usize,
        slots_buf: &SharedMetalBuffer,
        slot_stride: usize,
        slot_lane: usize,
    ) -> (bool, bool, f64) {
        let n = self.dim;
        let num_slots = self.tape.num_slots();
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;
        let min_pivot = self.options.min_pivot_abs;

        let mut lu_loaded = false;
        let mut lane_polished = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let b_col = &rhs_lane[col * n..(col + 1) * n];
            let x_col = &mut x_lane[col * n..(col + 1) * n];

            if !x_col.iter().all(|v| v.is_finite()) {
                return (false, false, f64::INFINITY);
            }

            let (mut r_inf, mut berr) = compute_real_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_real,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                if !slots_available {
                    return (false, false, berr);
                }

                if !lu_loaded {
                    read_lu_lane_real(
                        precision,
                        self.use_coop_sram,
                        slots_buf,
                        num_slots,
                        slot_stride,
                        slot_lane,
                        self.tape.diag_slots(),
                        &mut self.scratch.lu_re,
                    );
                    lu_loaded = true;
                }

                let row_perm = self.tape.row_perm();
                let col_perm = self.tape.col_perm();

                for iter in 0..IR_MAX_ITERS {
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        self.scratch.dx_real[piv_r] = self.scratch.r_real[orig_r as usize];
                    }

                    if !self
                        .tape
                        .solve_pivoted_single(
                            &self.scratch.lu_re,
                            &mut self.scratch.dx_real,
                            min_pivot,
                        )
                        .unwrap_or(false)
                    {
                        break;
                    }

                    let mut finite = true;
                    for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                        let oc = orig_c as usize;
                        let v = x_col[oc] + self.scratch.dx_real[piv_c];
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        self.scratch.x_cand_real[oc] = v;
                    }

                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new) = compute_real_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        &self.scratch.x_cand_real,
                        &mut self.scratch.r_cand_real,
                    );

                    if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                        let prev_r_inf = r_inf;
                        x_col.copy_from_slice(&self.scratch.x_cand_real);
                        self.scratch
                            .r_real
                            .copy_from_slice(&self.scratch.r_cand_real);
                        r_inf = r_inf_new;
                        berr = berr_new;
                        lane_polished = true;

                        if berr <= target_berr {
                            break;
                        }

                        if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                            break;
                        }
                    } else {
                        break;
                    }
                }

                if berr > target_berr {
                    return (false, lane_polished, berr);
                }
            }

            if berr > lane_max_berr {
                lane_max_berr = berr;
            }
        }

        (true, lane_polished, lane_max_berr)
    }

    pub(super) fn cpu_solve_lane_real(
        &mut self,
        vals_lane: &[f64],
        nrhs: usize,
        rhs_lane: &[f64],
        x_lane: &mut [f64],
    ) -> (bool, bool, f64) {
        if vals_lane.iter().any(|v| !v.is_finite()) || rhs_lane.iter().any(|v| !v.is_finite()) {
            return (false, false, f64::INFINITY);
        }

        let n = self.dim;
        let min_pivot = self.options.min_pivot_abs;
        let target_berr = self.options.target_berr;
        let polish = self.options.polish_fp64;

        self.scratch.lu_re.fill(0.0);
        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            self.scratch.lu_re[slot_idx as usize] = val;
        }

        if self
            .tape
            .factor_single(&mut self.scratch.lu_re, min_pivot)
            .unwrap_or(false)
        {
            if nrhs == 0 {
                return (true, false, 0.0);
            }

            let row_perm = self.tape.row_perm();
            let col_perm = self.tape.col_perm();
            let mut lane_polished = false;
            let mut lane_max_berr = 0.0_f64;
            let mut tape_ok = true;

            for col in 0..nrhs {
                let b_col = &rhs_lane[col * n..(col + 1) * n];
                let x_col = &mut x_lane[col * n..(col + 1) * n];

                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                    self.scratch.dx_real[piv_r] = b_col[orig_r as usize];
                }

                if !self
                    .tape
                    .solve_pivoted_single(&self.scratch.lu_re, &mut self.scratch.dx_real, min_pivot)
                    .unwrap_or(false)
                {
                    tape_ok = false;
                    break;
                }

                for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                    x_col[orig_c as usize] = self.scratch.dx_real[piv_c];
                }

                let (mut r_inf, mut berr) = compute_real_residual_and_cberr(
                    &self.csr_map,
                    vals_lane,
                    b_col,
                    x_col,
                    &mut self.scratch.r_real,
                );

                if !r_inf.is_finite() || !berr.is_finite() {
                    tape_ok = false;
                    break;
                }

                if polish && berr > target_berr {
                    for iter in 0..IR_MAX_ITERS {
                        for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                            self.scratch.dx_real[piv_r] = self.scratch.r_real[orig_r as usize];
                        }

                        if !self
                            .tape
                            .solve_pivoted_single(
                                &self.scratch.lu_re,
                                &mut self.scratch.dx_real,
                                min_pivot,
                            )
                            .unwrap_or(false)
                        {
                            break;
                        }

                        let mut finite = true;
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            let oc = orig_c as usize;
                            let v = x_col[oc] + self.scratch.dx_real[piv_c];
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            self.scratch.x_cand_real[oc] = v;
                        }

                        if !finite {
                            break;
                        }

                        let (r_inf_new, berr_new) = compute_real_residual_and_cberr(
                            &self.csr_map,
                            vals_lane,
                            b_col,
                            &self.scratch.x_cand_real,
                            &mut self.scratch.r_cand_real,
                        );

                        if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                            let prev_r_inf = r_inf;
                            x_col.copy_from_slice(&self.scratch.x_cand_real);
                            self.scratch
                                .r_real
                                .copy_from_slice(&self.scratch.r_cand_real);
                            r_inf = r_inf_new;
                            berr = berr_new;
                            lane_polished = true;

                            if berr <= target_berr {
                                break;
                            }

                            if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                break;
                            }
                        } else {
                            break;
                        }
                    }

                    if berr > target_berr {
                        tape_ok = false;
                        break;
                    }
                }

                if berr > lane_max_berr {
                    lane_max_berr = berr;
                }
            }

            if tape_ok {
                return (true, lane_polished, lane_max_berr);
            }
        }

        // Dynamic-pivoting `SparseLu` rescue fallback for pivot-shifted non-singular circuits.
        let Ok(view) = CompressedView::from_parts(self.symbolic.pattern(), vals_lane) else {
            return (false, false, f64::INFINITY);
        };
        let num_opts = NumericLuOptions {
            min_pivot_abs: min_pivot,
            ..NumericLuOptions::default()
        };
        let Ok(lu) = SparseLu::factor(
            view,
            &self.symbolic,
            num_opts,
            Executor::Seq,
            &mut self.scratch.sparse_lu_scratch,
        ) else {
            return (false, false, f64::INFINITY);
        };

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let b_col = &rhs_lane[col * n..(col + 1) * n];
            let x_col = &mut x_lane[col * n..(col + 1) * n];
            x_col.copy_from_slice(b_col);

            if lu
                .solve_vec_in_place(
                    VectorViewMut::from_slice(x_col),
                    ConjTrans::NoTrans,
                    Executor::Seq,
                    &mut self.scratch.sparse_lu_scratch,
                )
                .is_err()
            {
                return (false, false, f64::INFINITY);
            }

            let (_, berr) = compute_real_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_real,
            );

            if !berr.is_finite() || (polish && berr > target_berr) {
                return (false, false, berr);
            }

            if berr > lane_max_berr {
                lane_max_berr = berr;
            }
        }

        (true, false, lane_max_berr)
    }

    pub(super) fn factor_cpu_fallback_lane_real(
        &mut self,
        lane: usize,
        vals_lane: &[f64],
    ) -> VramLaneState {
        if vals_lane.iter().any(|v| !v.is_finite()) {
            return VramLaneState::Singular;
        }

        let num_slots = self.tape.num_slots();
        let min_pivot = self.options.min_pivot_abs;

        self.scratch.lu_re.fill(0.0);
        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            self.scratch.lu_re[slot_idx as usize] = val;
        }

        if self
            .tape
            .factor_single(&mut self.scratch.lu_re, min_pivot)
            .unwrap_or(false)
        {
            let need = (lane + 1) * num_slots;
            if self.vram_cpu_slots_re.len() < need {
                self.vram_cpu_slots_re.resize(need, 0.0);
            }
            self.vram_cpu_slots_re[lane * num_slots..(lane + 1) * num_slots]
                .copy_from_slice(&self.scratch.lu_re);
            return VramLaneState::CpuTapeFactored;
        }

        let Ok(view) = CompressedView::from_parts(self.symbolic.pattern(), vals_lane) else {
            return VramLaneState::Singular;
        };
        let num_opts = NumericLuOptions {
            min_pivot_abs: min_pivot,
            ..NumericLuOptions::default()
        };

        if let Ok(lu) = SparseLu::factor(
            view,
            &self.symbolic,
            num_opts,
            Executor::Seq,
            &mut self.scratch.sparse_lu_scratch,
        ) {
            self.vram_cpu_lus_f64.push((lane, lu));
            return VramLaneState::CpuSparseLuFactored;
        }

        VramLaneState::Singular
    }

    pub(super) fn solve_vram_cpu_lane_real(
        &mut self,
        lane: usize,
        nrhs: usize,
        rhs_lane: &[f64],
        x_lane: &mut [f64],
    ) -> (bool, bool, f64) {
        if rhs_lane.iter().any(|v| !v.is_finite()) {
            return (false, false, f64::INFINITY);
        }

        let n = self.dim;
        let nnz = self.nnz_pattern;
        let num_slots = self.tape.num_slots();
        let min_pivot = self.options.min_pivot_abs;
        let target_berr = self.options.target_berr;
        let polish = self.options.polish_fp64;

        match self.vram_lane_state[lane] {
            VramLaneState::Singular => (false, false, f64::INFINITY),
            VramLaneState::CpuTapeFactored => {
                let lu_slice = &self.vram_cpu_slots_re[lane * num_slots..(lane + 1) * num_slots];
                let vals_lane = &self.vram_values_f64[lane * nnz..(lane + 1) * nnz];
                let row_perm = self.tape.row_perm();
                let col_perm = self.tape.col_perm();
                let mut lane_polished = false;
                let mut lane_max_berr = 0.0_f64;

                for col in 0..nrhs {
                    let b_col = &rhs_lane[col * n..(col + 1) * n];
                    let x_col = &mut x_lane[col * n..(col + 1) * n];

                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        self.scratch.dx_real[piv_r] = b_col[orig_r as usize];
                    }

                    if !self
                        .tape
                        .solve_pivoted_single(lu_slice, &mut self.scratch.dx_real, min_pivot)
                        .unwrap_or(false)
                    {
                        return (false, false, f64::INFINITY);
                    }

                    for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                        x_col[orig_c as usize] = self.scratch.dx_real[piv_c];
                    }

                    let (mut r_inf, mut berr) = compute_real_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        x_col,
                        &mut self.scratch.r_real,
                    );

                    if !r_inf.is_finite() || !berr.is_finite() {
                        return (false, false, f64::INFINITY);
                    }

                    if polish && berr > target_berr {
                        for iter in 0..IR_MAX_ITERS {
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                self.scratch.dx_real[piv_r] = self.scratch.r_real[orig_r as usize];
                            }

                            if !self
                                .tape
                                .solve_pivoted_single(
                                    lu_slice,
                                    &mut self.scratch.dx_real,
                                    min_pivot,
                                )
                                .unwrap_or(false)
                            {
                                break;
                            }

                            let mut finite = true;
                            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                                let oc = orig_c as usize;
                                let v = x_col[oc] + self.scratch.dx_real[piv_c];
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                self.scratch.x_cand_real[oc] = v;
                            }

                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new) = compute_real_residual_and_cberr(
                                &self.csr_map,
                                vals_lane,
                                b_col,
                                &self.scratch.x_cand_real,
                                &mut self.scratch.r_cand_real,
                            );

                            if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                                let prev_r_inf = r_inf;
                                x_col.copy_from_slice(&self.scratch.x_cand_real);
                                self.scratch
                                    .r_real
                                    .copy_from_slice(&self.scratch.r_cand_real);
                                r_inf = r_inf_new;
                                berr = berr_new;
                                lane_polished = true;

                                if berr <= target_berr {
                                    break;
                                }

                                if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }

                        if berr > target_berr {
                            return (false, lane_polished, berr);
                        }
                    }

                    if berr > lane_max_berr {
                        lane_max_berr = berr;
                    }
                }

                (true, lane_polished, lane_max_berr)
            }
            VramLaneState::CpuSparseLuFactored => {
                let Some((_, lu)) = self.vram_cpu_lus_f64.iter().find(|(l, _)| *l == lane) else {
                    return (false, false, f64::INFINITY);
                };
                let vals_lane = &self.vram_values_f64[lane * nnz..(lane + 1) * nnz];
                let mut lane_max_berr = 0.0_f64;

                for col in 0..nrhs {
                    let b_col = &rhs_lane[col * n..(col + 1) * n];
                    let x_col = &mut x_lane[col * n..(col + 1) * n];
                    x_col.copy_from_slice(b_col);

                    if lu
                        .solve_vec_in_place(
                            VectorViewMut::from_slice(x_col),
                            ConjTrans::NoTrans,
                            Executor::Seq,
                            &mut self.scratch.sparse_lu_scratch,
                        )
                        .is_err()
                    {
                        return (false, false, f64::INFINITY);
                    }

                    let (_, berr) = compute_real_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        x_col,
                        &mut self.scratch.r_real,
                    );

                    if !berr.is_finite() || (polish && berr > target_berr) {
                        return (false, false, berr);
                    }

                    if berr > lane_max_berr {
                        lane_max_berr = berr;
                    }
                }

                (true, false, lane_max_berr)
            }
            VramLaneState::GpuFactored => {
                let vals_copy = self.vram_values_f64[lane * nnz..(lane + 1) * nnz].to_vec();
                self.cpu_solve_lane_real(&vals_copy, nrhs, rhs_lane, x_lane)
            }
        }
    }
}

fn verify_4lanes_real_cberr(
    csr: &CsrResidualMap,
    vals: [&[f64]; 4],
    b: [&[f64]; 4],
    x: [&[f64]; 4],
) -> [f64; 4] {
    let n = b[0].len();
    let row_ptr = &csr.row_ptr;
    let col_idx = &csr.col_idx;
    let val_pos = &csr.val_pos;

    let [v0, v1, v2, v3] = vals;
    let [b0, b1, b2, b3] = b;
    let [x0, x1, x2, x3] = x;

    let mut cberr = [0.0_f64; 4];

    if val_pos.is_empty() {
        for r in 0..n {
            let bi0 = b0[r];
            let bi1 = b1[r];
            let bi2 = b2[r];
            let bi3 = b3[r];
            let mut ax0 = 0.0_f64;
            let mut ax1 = 0.0_f64;
            let mut ax2 = 0.0_f64;
            let mut ax3 = 0.0_f64;
            let mut m0 = bi0.abs();
            let mut m1 = bi1.abs();
            let mut m2 = bi2.abs();
            let mut m3 = bi3.abs();

            for pos in row_ptr[r]..row_ptr[r + 1] {
                let c = col_idx[pos];
                let a0 = v0[pos];
                let a1 = v1[pos];
                let a2 = v2[pos];
                let a3 = v3[pos];
                let xj0 = x0[c];
                let xj1 = x1[c];
                let xj2 = x2[c];
                let xj3 = x3[c];

                ax0 = a0.mul_add(xj0, ax0);
                ax1 = a1.mul_add(xj1, ax1);
                ax2 = a2.mul_add(xj2, ax2);
                ax3 = a3.mul_add(xj3, ax3);

                m0 = a0.abs().mul_add(xj0.abs(), m0);
                m1 = a1.abs().mul_add(xj1.abs(), m1);
                m2 = a2.abs().mul_add(xj2.abs(), m2);
                m3 = a3.abs().mul_add(xj3.abs(), m3);
            }

            let ras = [
                (bi0 - ax0).abs(),
                (bi1 - ax1).abs(),
                (bi2 - ax2).abs(),
                (bi3 - ax3).abs(),
            ];
            let ms = [m0, m1, m2, m3];

            for k in 0..4 {
                let ra = ras[k];
                let m = ms[k];
                let ratio = if !ra.is_finite() {
                    f64::INFINITY
                } else if ra == 0.0 {
                    0.0
                } else if m > 0.0 && m.is_finite() {
                    ra / m
                } else {
                    f64::INFINITY
                };
                if ratio > cberr[k] {
                    cberr[k] = ratio;
                }
            }
        }
    } else {
        for r in 0..n {
            let bi0 = b0[r];
            let bi1 = b1[r];
            let bi2 = b2[r];
            let bi3 = b3[r];
            let mut ax0 = 0.0_f64;
            let mut ax1 = 0.0_f64;
            let mut ax2 = 0.0_f64;
            let mut ax3 = 0.0_f64;
            let mut m0 = bi0.abs();
            let mut m1 = bi1.abs();
            let mut m2 = bi2.abs();
            let mut m3 = bi3.abs();

            for pos in row_ptr[r]..row_ptr[r + 1] {
                let c = col_idx[pos];
                let vp = val_pos[pos];
                let a0 = v0[vp];
                let a1 = v1[vp];
                let a2 = v2[vp];
                let a3 = v3[vp];
                let xj0 = x0[c];
                let xj1 = x1[c];
                let xj2 = x2[c];
                let xj3 = x3[c];

                ax0 = a0.mul_add(xj0, ax0);
                ax1 = a1.mul_add(xj1, ax1);
                ax2 = a2.mul_add(xj2, ax2);
                ax3 = a3.mul_add(xj3, ax3);

                m0 = a0.abs().mul_add(xj0.abs(), m0);
                m1 = a1.abs().mul_add(xj1.abs(), m1);
                m2 = a2.abs().mul_add(xj2.abs(), m2);
                m3 = a3.abs().mul_add(xj3.abs(), m3);
            }

            let ras = [
                (bi0 - ax0).abs(),
                (bi1 - ax1).abs(),
                (bi2 - ax2).abs(),
                (bi3 - ax3).abs(),
            ];
            let ms = [m0, m1, m2, m3];

            for k in 0..4 {
                let ra = ras[k];
                let m = ms[k];
                let ratio = if !ra.is_finite() {
                    f64::INFINITY
                } else if ra == 0.0 {
                    0.0
                } else if m > 0.0 && m.is_finite() {
                    ra / m
                } else {
                    f64::INFINITY
                };
                if ratio > cberr[k] {
                    cberr[k] = ratio;
                }
            }
        }
    }

    cberr
}

fn compute_real_residual_and_cberr(
    csr: &CsrResidualMap,
    vals: &[f64],
    b: &[f64],
    x: &[f64],
    r_out: &mut [f64],
) -> (f64, f64) {
    let n = b.len();
    let row_ptr = &csr.row_ptr;
    let col_idx = &csr.col_idx;
    let val_pos = &csr.val_pos;

    let mut r_inf = 0.0_f64;
    let mut cberr = 0.0_f64;

    if val_pos.is_empty() {
        for r in 0..n {
            let bi = b[r];
            let mut ax = 0.0_f64;
            let mut m = bi.abs();

            for pos in row_ptr[r]..row_ptr[r + 1] {
                let a = vals[pos];
                let xj = x[col_idx[pos]];
                ax = a.mul_add(xj, ax);
                m = a.abs().mul_add(xj.abs(), m);
            }

            let ri = bi - ax;
            r_out[r] = ri;

            let ra = ri.abs();
            if !ra.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }

            if ra > r_inf {
                r_inf = ra;
            }

            let ratio = if ra == 0.0 {
                0.0
            } else if m > 0.0 && m.is_finite() {
                ra / m
            } else {
                f64::INFINITY
            };

            if ratio > cberr {
                cberr = ratio;
            }
        }
    } else {
        for r in 0..n {
            let bi = b[r];
            let mut ax = 0.0_f64;
            let mut m = bi.abs();

            for pos in row_ptr[r]..row_ptr[r + 1] {
                let a = vals[val_pos[pos]];
                let xj = x[col_idx[pos]];
                ax = a.mul_add(xj, ax);
                m = a.abs().mul_add(xj.abs(), m);
            }

            let ri = bi - ax;
            r_out[r] = ri;

            let ra = ri.abs();
            if !ra.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }

            if ra > r_inf {
                r_inf = ra;
            }

            let ratio = if ra == 0.0 {
                0.0
            } else if m > 0.0 && m.is_finite() {
                ra / m
            } else {
                f64::INFINITY
            };

            if ratio > cberr {
                cberr = ratio;
            }
        }
    }

    (r_inf, cberr)
}
