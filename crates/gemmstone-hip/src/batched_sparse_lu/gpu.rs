//! 3-stream triple-buffered [`cauldrun_hip::HipFlight`] GPU execution pipelines for one-shot
//! streaming solves and two-stage VRAM-resident `factor_vram_*` / `solve_vram_*` sweeps overlapped
//! with host `FP64`/`Complex64` iterative-refinement polish.
#![deny(unsafe_op_in_unsafe_fn)]

use std::time::Instant;

use cauldrun_hip::HipError;
use gemmstone_core::Executor;

use crate::kernels::{PooledFlight, PooledTripleStreams};
use crate::telemetry::{RooflineRecorder, receipt_from_hip_ms, record_gpu_receipt};

use super::pack::{GpuBatchScalar, GpuLaneSlots};
use super::polish::{ChunkPolishStats, SparseHostState, VramLaneState};
use super::schedule::{ChunkCapacitySpec, HipChunkSlot, HipSparseGpuState, aligned_stride};
use super::shaders::{
    BatchedSparseLuParams, MODE_FACTOR_AND_SOLVE, MODE_FACTOR_AND_SOLVE_NO_STORE, MODE_FACTOR_ONLY,
    MODE_SOLVE_ONLY,
};
use super::types::{
    BatchSliceInput, BatchSliceOutput, ContiguousInput, HipBatchedSparseLuReport,
    HipBatchedSparsePrecision,
};

#[derive(Clone, Copy)]
struct StreamChunkCtx {
    precision: HipBatchedSparsePrecision,
    slots_downloaded: bool,
    chunk_start: usize,
    chunk_len: usize,
    nrhs: usize,
    work_stride: usize,
}

#[derive(Clone, Copy)]
struct VramSolveChunkCtx {
    bi: usize,
    precision: HipBatchedSparsePrecision,
    chunk_start: usize,
    chunk_len: usize,
    nrhs: usize,
    vram_stride: usize,
    work_stride: usize,
}

fn consume_stream_chunk<T, I, O>(
    host: &mut SparseHostState,
    ctx: StreamChunkCtx,
    input: &I,
    output: &mut O,
    slot: &HipChunkSlot,
    exec: Executor<'_>,
) -> ChunkPolishStats
where
    T: GpuBatchScalar,
    I: BatchSliceInput<T>,
    O: BatchSliceOutput<T>,
{
    let StreamChunkCtx {
        precision,
        slots_downloaded,
        chunk_start,
        chunk_len,
        nrhs,
        work_stride,
    } = ctx;
    let nr = host.dim * nrhs;
    let status = slot.status_pin.as_slice::<u32>(chunk_len);
    let slots_opt = slots_downloaded.then_some(&*slot.slots_pin);

    let mut stats = ChunkPolishStats {
        gpu_lanes: 0,
        cpu_fallback_lanes: 0,
        singular_lanes: 0,
        polished_lanes: 0,
        max_berr: 0.0,
    };

    for (local, &st) in status.iter().enumerate().take(chunk_len) {
        let lane = chunk_start + local;
        let vals_lane = input.vals_lane(lane);
        let rhs_lane = input.rhs_lane(lane);
        let x_lane = output.lane_mut(lane);

        if st == 1 {
            if nrhs == 0 {
                stats.gpu_lanes += 1;
                continue;
            }

            T::unpack_lane_rhs(precision, &slot.rhs_io_pin, local, nr, work_stride, x_lane);
            let (ok, pol, berr) = T::verify_and_polish_gpu_lane(
                host,
                precision,
                vals_lane,
                rhs_lane,
                x_lane,
                nrhs,
                GpuLaneSlots {
                    slots_pin: slots_opt,
                    slot_stride: work_stride,
                    slot_lane: local,
                },
            );

            if ok {
                stats.gpu_lanes += 1;

                if pol {
                    stats.polished_lanes += 1;
                }

                stats.max_berr = stats.max_berr.max(berr);
                continue;
            }
        }

        let (cpu_ok, cpu_pol, cpu_berr) =
            T::cpu_solve_lane(host, vals_lane, nrhs, rhs_lane, x_lane, exec);

        if cpu_ok {
            stats.cpu_fallback_lanes += 1;

            if cpu_pol {
                stats.polished_lanes += 1;
            }

            stats.max_berr = stats.max_berr.max(cpu_berr);
        } else {
            x_lane.fill(T::ZERO_VAL);
            stats.singular_lanes += 1;
            host.last_singular_lanes.push(lane);
        }
    }

    stats
}

fn consume_vram_solve_chunk<T: GpuBatchScalar>(
    host: &mut SparseHostState,
    gpu: &mut HipSparseGpuState,
    ctx: VramSolveChunkCtx,
    batch_rhs: &[T],
    batch_x: &mut [T],
    exec: Executor<'_>,
) -> Result<ChunkPolishStats, HipError> {
    let VramSolveChunkCtx {
        bi,
        precision,
        chunk_start,
        chunk_len,
        nrhs,
        vram_stride,
        work_stride,
    } = ctx;
    let nr = host.dim * nrhs;
    let nnz = host.nnz_pattern;
    let num_slots = host.tape.num_slots();

    let mut stats = ChunkPolishStats {
        gpu_lanes: 0,
        cpu_fallback_lanes: 0,
        singular_lanes: 0,
        polished_lanes: 0,
        max_berr: 0.0,
    };

    let vram_vals_all = T::take_vram_vals(host);
    let loop_res: Result<(), HipError> = (|| {
        for local in 0..chunk_len {
            let lane = chunk_start + local;
            let rhs_lane = &batch_rhs[lane * nr..(lane + 1) * nr];
            let x_lane = &mut batch_x[lane * nr..(lane + 1) * nr];

            if host.vram_lane_state[lane] == VramLaneState::Singular {
                x_lane.fill(T::ZERO_VAL);
                stats.singular_lanes += 1;
                host.last_singular_lanes.push(lane);
                continue;
            }

            let st = gpu.chunk_slots[bi].status_pin.as_slice::<u32>(chunk_len)[local];
            let vals_lane = &vram_vals_all[lane * nnz..(lane + 1) * nnz];

            if host.vram_lane_state[lane] == VramLaneState::GpuFactored && st == 1 {
                T::unpack_lane_rhs(
                    precision,
                    &gpu.chunk_slots[bi].rhs_io_pin,
                    local,
                    nr,
                    work_stride,
                    x_lane,
                );

                let (mut ok, mut pol, mut berr) = T::verify_and_polish_gpu_lane(
                    host,
                    precision,
                    vals_lane,
                    rhs_lane,
                    x_lane,
                    nrhs,
                    GpuLaneSlots {
                        slots_pin: if gpu.vram_slots_synced_to_host {
                            Some(&*gpu.vram.slots_pin)
                        } else {
                            None
                        },
                        slot_stride: vram_stride,
                        slot_lane: lane,
                    },
                );

                if !ok && host.options.polish_fp64 && !gpu.vram_slots_synced_to_host {
                    gpu.ensure_vram_slots_on_host(num_slots, vram_stride, precision)?;
                    (ok, pol, berr) = T::verify_and_polish_gpu_lane(
                        host,
                        precision,
                        vals_lane,
                        rhs_lane,
                        x_lane,
                        nrhs,
                        GpuLaneSlots {
                            slots_pin: Some(&*gpu.vram.slots_pin),
                            slot_stride: vram_stride,
                            slot_lane: lane,
                        },
                    );
                }

                if ok {
                    stats.gpu_lanes += 1;

                    if pol {
                        stats.polished_lanes += 1;
                    }

                    stats.max_berr = stats.max_berr.max(berr);
                    continue;
                }
            }

            let (cpu_ok, cpu_pol, cpu_berr) = if matches!(
                host.vram_lane_state[lane],
                VramLaneState::CpuTapeFactored | VramLaneState::CpuSparseLuFactored
            ) {
                T::solve_vram_cpu_lane(host, lane, vals_lane, nrhs, rhs_lane, x_lane, exec)
            } else {
                T::cpu_solve_lane(host, vals_lane, nrhs, rhs_lane, x_lane, exec)
            };

            if cpu_ok {
                stats.cpu_fallback_lanes += 1;

                if cpu_pol {
                    stats.polished_lanes += 1;
                }

                stats.max_berr = stats.max_berr.max(cpu_berr);
            } else {
                x_lane.fill(T::ZERO_VAL);
                stats.singular_lanes += 1;
                host.last_singular_lanes.push(lane);
            }
        }
        Ok(())
    })();
    T::restore_vram_vals(host, vram_vals_all);
    loop_res?;

    Ok(stats)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_gpu_batch<T, I, O>(
    host: &mut SparseHostState,
    gpu: &mut HipSparseGpuState,
    total_reallocs: &mut usize,
    shape: (usize, usize),
    input: &I,
    output: &mut O,
    exec: Executor<'_>,
    roofline: Option<&RooflineRecorder>,
) -> Result<HipBatchedSparseLuReport, HipError>
where
    T: GpuBatchScalar,
    I: BatchSliceInput<T>,
    O: BatchSliceOutput<T>,
{
    let (batch_size, nrhs) = shape;
    let precision = if T::IS_COMPLEX {
        gpu.resolved_complex_precision
    } else {
        gpu.resolved_real_precision
    };
    let elem_bytes = precision.elem_bytes();
    let n = host.dim;
    let nnz = host.nnz_pattern;
    let num_slots = host.tape.num_slots();
    let chunk_size = host.options.chunk_size.min(batch_size).max(1);
    let download_slots = host.options.polish_fp64 && nrhs > 0;
    let use_hip_graph = host.options.use_hip_graph;
    let (flops_per_lane, bytes_per_lane) =
        host.estimate_batch_flops_bytes(1, nrhs, precision, true);
    let kernel_name = if T::IS_COMPLEX {
        "hip_batched_sparse_lu_c64"
    } else {
        "hip_batched_sparse_lu_f64"
    };

    let reallocs = gpu.ensure_chunk_capacity(
        ChunkCapacitySpec {
            n,
            nnz,
            num_slots,
            need_chunk: chunk_size,
            need_nrhs: nrhs.max(1),
            need_elem_bytes: elem_bytes,
        },
        total_reallocs,
    )?;

    host.last_singular_lanes.clear();

    let num_chunks = batch_size.div_ceil(chunk_size);
    let stream_mode = if download_slots {
        MODE_FACTOR_AND_SOLVE
    } else {
        MODE_FACTOR_AND_SOLVE_NO_STORE
    };

    let mut gpu_lanes = 0usize;
    let mut cpu_fallback_lanes = 0usize;
    let mut singular_lanes = 0usize;
    let mut polished_lanes = 0usize;
    let mut max_berr = 0.0_f64;
    let mut graph_replays = 0usize;
    let mut total_gpu_hardware_ns = 0u64;

    let mut acc_stats = |s: ChunkPolishStats| {
        gpu_lanes += s.gpu_lanes;
        cpu_fallback_lanes += s.cpu_fallback_lanes;
        singular_lanes += s.singular_lanes;
        polished_lanes += s.polished_lanes;
        max_berr = max_berr.max(s.max_berr);
    };

    if num_chunks == 1 {
        let start = 0usize;
        let end = batch_size;
        let count = end - start;
        let work_stride = aligned_stride(count);
        let nr = n * nrhs;
        let vals_bytes = nnz * work_stride * elem_bytes;
        let rhs_bytes = nr * work_stride * elem_bytes;
        let slots_bytes = num_slots * work_stride * elem_bytes;
        let st_bytes = count * 4;

        T::pack_vals(
            precision,
            input,
            start,
            count,
            nnz,
            work_stride,
            &mut gpu.chunk_slots[0].vals_pin,
        );
        T::pack_rhs(
            precision,
            input,
            start,
            count,
            nr,
            work_stride,
            &mut gpu.chunk_slots[0].rhs_io_pin,
        );

        let params = BatchedSparseLuParams {
            n: n as u32,
            nnz: nnz as u32,
            num_slots: num_slots as u32,
            batch_size: count as u32,
            slot_stride: work_stride as u32,
            work_stride: work_stride as u32,
            lane_offset: 0,
            nrhs: nrhs as u32,
            mode: stream_mode,
            min_pivot_f32: host.options.min_pivot_abs as f32,
            min_pivot_f64: host.options.min_pivot_abs,
        };

        let mut pf = PooledFlight::checkout(gpu.schedule.ctx)?;
        let t0 = Instant::now();

        // SAFETY: `chunk_slots[0]` leases remain live through `pf.flight().synchronize()`.
        unsafe {
            if vals_bytes > 0 {
                pf.flight().upload_async(
                    &gpu.chunk_slots[0].vals_pin,
                    &mut gpu.chunk_slots[0].vals_dev,
                    vals_bytes,
                )?;
            }

            if rhs_bytes > 0 {
                pf.flight().upload_async(
                    &gpu.chunk_slots[0].rhs_io_pin,
                    &mut gpu.chunk_slots[0].rhs_io_dev,
                    rhs_bytes,
                )?;
            }

            let _ = pf.flight().record_start();
            gpu.launch_stream_slot(
                pf.flight(),
                0,
                params,
                precision,
                use_hip_graph,
                &mut graph_replays,
            )?;
            let _ = pf.flight().record_end();

            if rhs_bytes > 0 {
                pf.flight().download_async(
                    &gpu.chunk_slots[0].rhs_io_dev,
                    &mut gpu.chunk_slots[0].rhs_io_pin,
                    rhs_bytes,
                )?;
            }

            if download_slots && slots_bytes > 0 {
                pf.flight().download_async(
                    &gpu.chunk_slots[0].slots_dev,
                    &mut gpu.chunk_slots[0].slots_pin,
                    slots_bytes,
                )?;
            }

            pf.flight().download_async(
                &gpu.chunk_slots[0].status_dev,
                &mut gpu.chunk_slots[0].status_pin,
                st_bytes,
            )?;
        }

        pf.flight().synchronize()?;
        let wall_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let gpu_ms = pf.flight().elapsed_ms().unwrap_or(0.0);
        let receipt = receipt_from_hip_ms(gpu_ms, wall_us);
        total_gpu_hardware_ns = total_gpu_hardware_ns.saturating_add(record_gpu_receipt(
            roofline,
            kernel_name,
            flops_per_lane.saturating_mul(count as u64),
            bytes_per_lane.saturating_mul(count as u64),
            &receipt,
        ));
        pf.mark_clean();

        let stats = consume_stream_chunk(
            host,
            StreamChunkCtx {
                precision,
                slots_downloaded: download_slots,
                chunk_start: start,
                chunk_len: count,
                nrhs,
                work_stride,
            },
            input,
            output,
            &gpu.chunk_slots[0],
            exec,
        );
        acc_stats(stats);
    } else {
        let mut streams = PooledTripleStreams::checkout(gpu.schedule.ctx)?;
        let mut in_flight: [Option<(usize, usize, usize)>; 3] = [None, None, None];

        for ci in 0..num_chunks {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(batch_size);
            let bi = ci % 3;

            if let Some((p_start, p_len, p_stride)) = in_flight[bi].take() {
                streams.ring().d2h_done[bi].synchronize()?;
                let gpu_ms = streams.ring().compute_done[bi]
                    .elapsed_ms_since(&streams.ring().compute_start[bi])
                    .unwrap_or(0.0);
                let receipt = receipt_from_hip_ms(gpu_ms, 0);
                total_gpu_hardware_ns = total_gpu_hardware_ns.saturating_add(record_gpu_receipt(
                    roofline,
                    kernel_name,
                    flops_per_lane.saturating_mul(p_len as u64),
                    bytes_per_lane.saturating_mul(p_len as u64),
                    &receipt,
                ));
                let stats = consume_stream_chunk(
                    host,
                    StreamChunkCtx {
                        precision,
                        slots_downloaded: download_slots,
                        chunk_start: p_start,
                        chunk_len: p_len,
                        nrhs,
                        work_stride: p_stride,
                    },
                    input,
                    output,
                    &gpu.chunk_slots[bi],
                    exec,
                );
                acc_stats(stats);
            }

            let count = end - start;
            let work_stride = aligned_stride(count);
            let nr = n * nrhs;
            let vals_bytes = nnz * work_stride * elem_bytes;
            let rhs_bytes = nr * work_stride * elem_bytes;
            let slots_bytes = num_slots * work_stride * elem_bytes;
            let st_bytes = count * 4;

            T::pack_vals(
                precision,
                input,
                start,
                count,
                nnz,
                work_stride,
                &mut gpu.chunk_slots[bi].vals_pin,
            );
            T::pack_rhs(
                precision,
                input,
                start,
                count,
                nr,
                work_stride,
                &mut gpu.chunk_slots[bi].rhs_io_pin,
            );

            let params = BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: count as u32,
                slot_stride: work_stride as u32,
                work_stride: work_stride as u32,
                lane_offset: 0,
                nrhs: nrhs as u32,
                mode: stream_mode,
                min_pivot_f32: host.options.min_pivot_abs as f32,
                min_pivot_f64: host.options.min_pivot_abs,
            };

            let ring = streams.ring();

            // SAFETY: Slot `bi` is idle, events order H2D -> Compute -> D2H, and `streams`
            // synchronizes all 3 streams on drop before `gpu` buffers can drop.
            unsafe {
                if vals_bytes > 0 {
                    ring.h2d.upload_async(
                        &gpu.chunk_slots[bi].vals_pin,
                        &mut gpu.chunk_slots[bi].vals_dev,
                        vals_bytes,
                    )?;
                }

                if rhs_bytes > 0 {
                    ring.h2d.upload_async(
                        &gpu.chunk_slots[bi].rhs_io_pin,
                        &mut gpu.chunk_slots[bi].rhs_io_dev,
                        rhs_bytes,
                    )?;
                }

                ring.h2d.record_event(&ring.h2d_done[bi])?;

                ring.compute.wait_event(&ring.h2d_done[bi])?;
                ring.compute.record_event(&ring.compute_start[bi])?;
                gpu.launch_stream_slot(
                    &ring.compute,
                    bi,
                    params,
                    precision,
                    use_hip_graph,
                    &mut graph_replays,
                )?;
                ring.compute.record_event(&ring.compute_done[bi])?;

                ring.d2h.wait_event(&ring.compute_done[bi])?;

                if rhs_bytes > 0 {
                    ring.d2h.download_async(
                        &gpu.chunk_slots[bi].rhs_io_dev,
                        &mut gpu.chunk_slots[bi].rhs_io_pin,
                        rhs_bytes,
                    )?;
                }

                if download_slots && slots_bytes > 0 {
                    ring.d2h.download_async(
                        &gpu.chunk_slots[bi].slots_dev,
                        &mut gpu.chunk_slots[bi].slots_pin,
                        slots_bytes,
                    )?;
                }

                ring.d2h.download_async(
                    &gpu.chunk_slots[bi].status_dev,
                    &mut gpu.chunk_slots[bi].status_pin,
                    st_bytes,
                )?;
                ring.d2h.record_event(&ring.d2h_done[bi])?;
            }

            in_flight[bi] = Some((start, count, work_stride));
        }

        let first_tail = num_chunks.saturating_sub(3);

        for tail_ci in first_tail..num_chunks {
            let bi = tail_ci % 3;

            if let Some((p_start, p_len, p_stride)) = in_flight[bi].take() {
                streams.ring().d2h_done[bi].synchronize()?;
                let gpu_ms = streams.ring().compute_done[bi]
                    .elapsed_ms_since(&streams.ring().compute_start[bi])
                    .unwrap_or(0.0);
                let receipt = receipt_from_hip_ms(gpu_ms, 0);
                total_gpu_hardware_ns = total_gpu_hardware_ns.saturating_add(record_gpu_receipt(
                    roofline,
                    kernel_name,
                    flops_per_lane.saturating_mul(p_len as u64),
                    bytes_per_lane.saturating_mul(p_len as u64),
                    &receipt,
                ));
                let stats = consume_stream_chunk(
                    host,
                    StreamChunkCtx {
                        precision,
                        slots_downloaded: download_slots,
                        chunk_start: p_start,
                        chunk_len: p_len,
                        nrhs,
                        work_stride: p_stride,
                    },
                    input,
                    output,
                    &gpu.chunk_slots[bi],
                    exec,
                );
                acc_stats(stats);
            }
        }

        streams.mark_clean();
    }

    Ok(HipBatchedSparseLuReport {
        batch_size,
        nrhs,
        chunks: num_chunks,
        gpu_lanes,
        cpu_fallback_lanes,
        singular_lanes,
        polished_lanes,
        max_berr,
        vram_reallocs: reallocs,
        graph_replays,
        used_gpu: true,
        used_precision: precision,
        total_gpu_hardware_ns,
    })
}

pub(super) fn execute_gpu_factor_vram<T: GpuBatchScalar>(
    host: &mut SparseHostState,
    gpu: &mut HipSparseGpuState,
    total_reallocs: &mut usize,
    batch_values: &[T],
    batch_size: usize,
    exec: Executor<'_>,
    roofline: Option<&RooflineRecorder>,
) -> Result<HipBatchedSparseLuReport, HipError> {
    let precision = if T::IS_COMPLEX {
        gpu.resolved_complex_precision
    } else {
        gpu.resolved_real_precision
    };
    let elem_bytes = precision.elem_bytes();
    let n = host.dim;
    let nnz = host.nnz_pattern;
    let num_slots = host.tape.num_slots();
    let vram_stride = aligned_stride(batch_size);

    let reallocs =
        gpu.ensure_vram_capacity(nnz, num_slots, batch_size, elem_bytes, total_reallocs)?;
    gpu.vram_slots_synced_to_host = false;
    host.vram_precision = precision;
    host.vram_factored_stride = vram_stride;
    host.last_singular_lanes.clear();

    let input = ContiguousInput {
        nnz,
        nr: 0,
        values: batch_values,
        rhs: &[],
    };
    T::pack_vals(
        precision,
        &input,
        0,
        batch_size,
        nnz,
        vram_stride,
        &mut gpu.vram.vals_pin,
    );

    let vals_bytes = nnz * vram_stride * elem_bytes;
    let st_bytes = batch_size * 4;
    let params = BatchedSparseLuParams {
        n: n as u32,
        nnz: nnz as u32,
        num_slots: num_slots as u32,
        batch_size: batch_size as u32,
        slot_stride: vram_stride as u32,
        work_stride: vram_stride as u32,
        lane_offset: 0,
        nrhs: 0,
        mode: MODE_FACTOR_ONLY,
        min_pivot_f32: host.options.min_pivot_abs as f32,
        min_pivot_f64: host.options.min_pivot_abs,
    };

    let mut pf = PooledFlight::checkout(gpu.schedule.ctx)?;
    let mut graph_replays = 0usize;
    let t0 = Instant::now();

    // SAFETY: `gpu.vram` leases stay live through `pf.flight().synchronize()`.
    unsafe {
        if vals_bytes > 0 {
            pf.flight()
                .upload_async(&gpu.vram.vals_pin, &mut gpu.vram.vals_dev, vals_bytes)?;
        }

        let _ = pf.flight().record_start();
        gpu.launch_vram_factor(
            pf.flight(),
            params,
            precision,
            host.options.use_hip_graph,
            &mut graph_replays,
        )?;
        let _ = pf.flight().record_end();
        pf.flight()
            .download_async(&gpu.vram.status_dev, &mut gpu.vram.status_pin, st_bytes)?;
    }

    pf.flight().synchronize()?;
    let wall_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let gpu_ms = pf.flight().elapsed_ms().unwrap_or(0.0);
    let (flops, bytes) = host.estimate_batch_flops_bytes(batch_size, 0, precision, true);
    let kernel_name = if T::IS_COMPLEX {
        "hip_batched_sparse_lu_factor_c64"
    } else {
        "hip_batched_sparse_lu_factor_f64"
    };
    let receipt = receipt_from_hip_ms(gpu_ms, wall_us);
    let total_gpu_hardware_ns = record_gpu_receipt(roofline, kernel_name, flops, bytes, &receipt);
    pf.mark_clean();

    let status = gpu.vram.status_pin.as_slice::<u32>(batch_size);
    let mut gpu_lanes = 0usize;
    let mut cpu_fallback_lanes = 0usize;

    for (lane, &st) in status.iter().enumerate() {
        if st == 1 {
            host.vram_gpu_status[lane] = 1;
            host.vram_lane_state[lane] = VramLaneState::GpuFactored;
            gpu_lanes += 1;
        } else {
            host.vram_gpu_status[lane] = 0;
            let vals_lane = &batch_values[lane * nnz..(lane + 1) * nnz];
            let state = T::factor_cpu_fallback_lane(host, lane, vals_lane, exec);
            host.vram_lane_state[lane] = state;

            if state == VramLaneState::Singular {
                host.last_singular_lanes.push(lane);
            } else {
                cpu_fallback_lanes += 1;
            }
        }
    }

    Ok(HipBatchedSparseLuReport {
        batch_size,
        nrhs: 0,
        chunks: 1,
        gpu_lanes,
        cpu_fallback_lanes,
        singular_lanes: host.last_singular_lanes.len(),
        polished_lanes: 0,
        max_berr: 0.0,
        vram_reallocs: reallocs,
        graph_replays,
        used_gpu: true,
        used_precision: precision,
        total_gpu_hardware_ns,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_gpu_solve_vram<T: GpuBatchScalar>(
    host: &mut SparseHostState,
    gpu: &mut HipSparseGpuState,
    total_reallocs: &mut usize,
    batch_rhs: &[T],
    batch_x: &mut [T],
    nrhs: usize,
    exec: Executor<'_>,
    roofline: Option<&RooflineRecorder>,
) -> Result<HipBatchedSparseLuReport, HipError> {
    let precision = host.vram_precision;
    let elem_bytes = precision.elem_bytes();
    let batch_size = host.vram_factored_batch;
    let vram_stride = host.vram_factored_stride;
    let n = host.dim;
    let nnz = host.nnz_pattern;
    let num_slots = host.tape.num_slots();
    let chunk_size = host.options.chunk_size.min(batch_size).max(1);
    let use_hip_graph = host.options.use_hip_graph;
    let (flops_per_lane, bytes_per_lane) =
        host.estimate_batch_flops_bytes(1, nrhs, precision, false);
    let kernel_name = if T::IS_COMPLEX {
        "hip_batched_sparse_lu_solve_c64"
    } else {
        "hip_batched_sparse_lu_solve_f64"
    };

    let reallocs = gpu.ensure_chunk_capacity(
        ChunkCapacitySpec {
            n,
            nnz,
            num_slots,
            need_chunk: chunk_size,
            need_nrhs: nrhs,
            need_elem_bytes: elem_bytes,
        },
        total_reallocs,
    )?;

    host.last_singular_lanes.clear();

    let num_chunks = batch_size.div_ceil(chunk_size);

    let rhs_input = ContiguousInput {
        nnz: 0,
        nr: n * nrhs,
        values: &[],
        rhs: batch_rhs,
    };

    let mut gpu_lanes = 0usize;
    let mut cpu_fallback_lanes = 0usize;
    let mut singular_lanes = 0usize;
    let mut polished_lanes = 0usize;
    let mut max_berr = 0.0_f64;
    let mut graph_replays = 0usize;
    let mut total_gpu_hardware_ns = 0u64;

    let mut acc_stats = |s: ChunkPolishStats| {
        gpu_lanes += s.gpu_lanes;
        cpu_fallback_lanes += s.cpu_fallback_lanes;
        singular_lanes += s.singular_lanes;
        polished_lanes += s.polished_lanes;
        max_berr = max_berr.max(s.max_berr);
    };

    let mut streams = PooledTripleStreams::checkout(gpu.schedule.ctx)?;
    let mut in_flight: [Option<(usize, usize, usize)>; 3] = [None, None, None];

    for ci in 0..num_chunks {
        let start = ci * chunk_size;
        let end = (start + chunk_size).min(batch_size);
        let bi = ci % 3;

        if let Some((p_start, p_len, p_stride)) = in_flight[bi].take() {
            streams.ring().d2h_done[bi].synchronize()?;
            let gpu_ms = streams.ring().compute_done[bi]
                .elapsed_ms_since(&streams.ring().compute_start[bi])
                .unwrap_or(0.0);
            let receipt = receipt_from_hip_ms(gpu_ms, 0);
            total_gpu_hardware_ns = total_gpu_hardware_ns.saturating_add(record_gpu_receipt(
                roofline,
                kernel_name,
                flops_per_lane.saturating_mul(p_len as u64),
                bytes_per_lane.saturating_mul(p_len as u64),
                &receipt,
            ));
            let stats = consume_vram_solve_chunk(
                host,
                gpu,
                VramSolveChunkCtx {
                    bi,
                    precision,
                    chunk_start: p_start,
                    chunk_len: p_len,
                    nrhs,
                    vram_stride,
                    work_stride: p_stride,
                },
                batch_rhs,
                batch_x,
                exec,
            )?;
            acc_stats(stats);
        }

        let count = end - start;
        let work_stride = aligned_stride(count);
        let nr = n * nrhs;
        let rhs_bytes = nr * work_stride * elem_bytes;
        let st_bytes = count * 4;

        T::pack_rhs(
            precision,
            &rhs_input,
            start,
            count,
            nr,
            work_stride,
            &mut gpu.chunk_slots[bi].rhs_io_pin,
        );
        gpu.chunk_slots[bi]
            .status_pin
            .as_mut_slice::<u32>(count)
            .copy_from_slice(&host.vram_gpu_status[start..end]);

        let params = BatchedSparseLuParams {
            n: n as u32,
            nnz: nnz as u32,
            num_slots: num_slots as u32,
            batch_size: count as u32,
            slot_stride: vram_stride as u32,
            work_stride: work_stride as u32,
            lane_offset: start as u32,
            nrhs: nrhs as u32,
            mode: MODE_SOLVE_ONLY,
            min_pivot_f32: host.options.min_pivot_abs as f32,
            min_pivot_f64: host.options.min_pivot_abs,
        };

        let ring = streams.ring();

        // SAFETY: Slot `bi` is idle, events serialize H2D -> Compute -> D2H, and `streams`
        // synchronizes all 3 streams on drop before any buffer lease can drop.
        unsafe {
            ring.h2d.upload_async(
                &gpu.chunk_slots[bi].rhs_io_pin,
                &mut gpu.chunk_slots[bi].rhs_io_dev,
                rhs_bytes,
            )?;
            ring.h2d.upload_async(
                &gpu.chunk_slots[bi].status_pin,
                &mut gpu.chunk_slots[bi].status_dev,
                st_bytes,
            )?;
            ring.h2d.record_event(&ring.h2d_done[bi])?;

            ring.compute.wait_event(&ring.h2d_done[bi])?;
            ring.compute.record_event(&ring.compute_start[bi])?;
            gpu.launch_vram_solve_slot(
                &ring.compute,
                bi,
                params,
                precision,
                use_hip_graph,
                &mut graph_replays,
            )?;
            ring.compute.record_event(&ring.compute_done[bi])?;

            ring.d2h.wait_event(&ring.compute_done[bi])?;
            ring.d2h.download_async(
                &gpu.chunk_slots[bi].rhs_io_dev,
                &mut gpu.chunk_slots[bi].rhs_io_pin,
                rhs_bytes,
            )?;
            ring.d2h.download_async(
                &gpu.chunk_slots[bi].status_dev,
                &mut gpu.chunk_slots[bi].status_pin,
                st_bytes,
            )?;
            ring.d2h.record_event(&ring.d2h_done[bi])?;
        }

        in_flight[bi] = Some((start, count, work_stride));
    }

    let first_tail = num_chunks.saturating_sub(3);

    for tail_ci in first_tail..num_chunks {
        let bi = tail_ci % 3;

        if let Some((p_start, p_len, p_stride)) = in_flight[bi].take() {
            streams.ring().d2h_done[bi].synchronize()?;
            let gpu_ms = streams.ring().compute_done[bi]
                .elapsed_ms_since(&streams.ring().compute_start[bi])
                .unwrap_or(0.0);
            let receipt = receipt_from_hip_ms(gpu_ms, 0);
            total_gpu_hardware_ns = total_gpu_hardware_ns.saturating_add(record_gpu_receipt(
                roofline,
                kernel_name,
                flops_per_lane.saturating_mul(p_len as u64),
                bytes_per_lane.saturating_mul(p_len as u64),
                &receipt,
            ));
            let stats = consume_vram_solve_chunk(
                host,
                gpu,
                VramSolveChunkCtx {
                    bi,
                    precision,
                    chunk_start: p_start,
                    chunk_len: p_len,
                    nrhs,
                    vram_stride,
                    work_stride: p_stride,
                },
                batch_rhs,
                batch_x,
                exec,
            )?;
            acc_stats(stats);
        }
    }

    streams.mark_clean();

    Ok(HipBatchedSparseLuReport {
        batch_size,
        nrhs,
        chunks: num_chunks,
        gpu_lanes,
        cpu_fallback_lanes,
        singular_lanes,
        polished_lanes,
        max_berr,
        vram_reallocs: reallocs,
        graph_replays,
        used_gpu: true,
        used_precision: precision,
        total_gpu_hardware_ns,
    })
}
