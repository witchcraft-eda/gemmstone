//! 3-stream triple-buffered [`cauldrun_hip::HipFlight`] GPU execution pipelines overlapped with
//! host `FP64`/`Complex64` iterative-refinement polish for [`super::HipBatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{HipBufferLease, HipError, PinnedBufferLease};
use gemmstone_core::Complex64;

use crate::kernels::{
    HipGpuPrecision, PooledFlight, PooledTripleStreams, lease_arena_device_bytes,
    lease_arena_pinned_bytes,
};

use super::HipBatchedTapedLu;
use super::pack::{
    TapedChunkOutput, TapedChunkSpec, TapedPinnedChunk, consume_complex_chunk, consume_real_chunk,
    pack_complex_chunk, pack_real_chunk,
};
use super::schedule::{TapedDeviceBuffers, UploadedHipTape};
use super::shaders::{BatchedTapedParams, taped_elem_bytes};
use super::workspace::HipBatchedTapedReport;

#[derive(Clone, Copy)]
pub(super) struct TapedRunConfig {
    pub(super) batch_size: usize,
    pub(super) stride: usize,
    pub(super) precision: HipGpuPrecision,
    pub(super) min_pivot: f64,
    pub(super) polish_steps: usize,
}

impl HipBatchedTapedLu {
    pub(super) fn run_real_hip(
        &self,
        gpu: &UploadedHipTape,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        cfg: TapedRunConfig,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, HipError> {
        let TapedRunConfig {
            batch_size,
            stride,
            precision,
            min_pivot,
            polish_steps,
        } = cfg;
        let prec = precision.resolve(gpu.ctx);
        let scalar_bytes = taped_elem_bytes(prec, false);
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();

        // Choose chunking to fill RX 9070 XT wave32s while overlapping H2D/Compute/D2H/CPU polish.
        let chunk_lanes = if polish_steps == 0 && batch_size <= 4096 {
            batch_size
        } else if batch_size > 256 {
            batch_size.div_ceil(3).next_multiple_of(64).clamp(128, 1024)
        } else {
            batch_size
        };
        let num_chunks = batch_size.div_ceil(chunk_lanes);
        let num_bufs = num_chunks.min(3);

        // Lease pinned & VRAM buffers from `HipArena::global()` into fixed stack arrays (0 allocs;
        // declared BEFORE streams so streams synchronize on drop before any arena lease is freed!).
        let mut pin_s: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_r: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_st: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_s: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_r: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_st: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        for bi in 0..num_bufs {
            pin_s[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * scalar_bytes,
            )?);
            pin_r[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                n * chunk_lanes * scalar_bytes,
            )?);
            pin_st[bi] = Some(lease_arena_pinned_bytes(gpu.ctx, chunk_lanes * 4)?);
            dev_s[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * scalar_bytes,
            )?);
            dev_r[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                n * chunk_lanes * scalar_bytes,
            )?);
            dev_st[bi] = Some(lease_arena_device_bytes(gpu.ctx, chunk_lanes * 4)?);
        }

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if polish_steps > 0 {
            scratch.ensure_real_polish(num_slots, n, chunk_lanes);
        }

        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        if num_chunks == 1 {
            let start = 0usize;
            let end = batch_size;
            let count = end - start;
            let mut pf = PooledFlight::checkout(gpu.ctx)?;
            let chunk_spec = TapedChunkSpec {
                prec,
                num_slots,
                n,
                stride,
                start,
                end,
            };
            pack_real_chunk(
                chunk_spec,
                slots,
                rhs_piv,
                pin_s[0].as_mut().expect("pin_s[0]"),
                pin_r[0].as_mut().expect("pin_r[0]"),
            );

            let s_bytes = num_slots * count * scalar_bytes;
            let r_bytes = n * count * scalar_bytes;
            let st_bytes = count * 4;
            let params = BatchedTapedParams {
                n: n as u32,
                num_slots: num_slots as u32,
                batch_size: count as u32,
                stride: count as u32,
                num_fwd_ops: self.tape.fwd_ops().len() as u32,
                min_pivot_f32: min_pivot as f32,
                mode: 0,
                lds_slots: 0,
                min_pivot_f64: min_pivot,
            };
            let fl = pf.flight();
            let ps0 = pin_s[0].as_mut().expect("pin_s[0]");
            let pr0 = pin_r[0].as_mut().expect("pin_r[0]");
            let pst0 = pin_st[0].as_mut().expect("pin_st[0]");
            let ds0 = dev_s[0].as_mut().expect("dev_s[0]");
            let dr0 = dev_r[0].as_mut().expect("dev_r[0]");
            let dst0 = dev_st[0].as_mut().expect("dev_st[0]");

            // SAFETY: Validated bytecode & arena leases live through `synchronize()`.
            unsafe {
                fl.upload_async(ps0, ds0, s_bytes)?;
                fl.upload_async(pr0, dr0, r_bytes)?;
                fl.record_start()?;
                gpu.enqueue_kernel(
                    fl,
                    prec,
                    false,
                    TapedDeviceBuffers {
                        slots: ds0,
                        rhs: dr0,
                        status: dst0,
                    },
                    params,
                    &mut scratch.kernel_args,
                )?;
                fl.record_end()?;
                fl.download_async(ds0, ps0, s_bytes)?;
                fl.download_async(dr0, pr0, r_bytes)?;
                fl.download_async(dst0, pst0, st_bytes)?;
            }
            fl.synchronize()?;
            if let Ok(ms) = fl.elapsed_ms()
                && ms.is_finite()
                && ms >= 0.0
            {
                total_ms += ms;
                any_ms = true;
            }
            pf.mark_clean();
            let (st_ok, chunk_berr) = consume_real_chunk(
                &self.tape,
                chunk_spec,
                polish_steps,
                TapedPinnedChunk {
                    ps: pin_s[0].as_ref().expect("pin_s[0]"),
                    pr: pin_r[0].as_ref().expect("pin_r[0]"),
                    pst: pin_st[0].as_ref().expect("pin_st[0]"),
                },
                TapedChunkOutput {
                    slots,
                    rhs: rhs_piv,
                    ok_lanes,
                },
                &mut scratch,
            );
            stable += st_ok;
            max_berr = max_berr.max(chunk_berr);
        } else {
            let mut streams = PooledTripleStreams::checkout(gpu.ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for ci in 0..num_chunks {
                let start = ci * chunk_lanes;
                let end = (start + chunk_lanes).min(batch_size);
                let bi = ci % num_bufs;

                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    let (st_ok, chunk_berr) = consume_real_chunk(
                        &self.tape,
                        TapedChunkSpec {
                            prec,
                            num_slots,
                            n,
                            stride,
                            start: p_start,
                            end: p_end,
                        },
                        polish_steps,
                        TapedPinnedChunk {
                            ps: pin_s[bi].as_ref().expect("pin_s[bi]"),
                            pr: pin_r[bi].as_ref().expect("pin_r[bi]"),
                            pst: pin_st[bi].as_ref().expect("pin_st[bi]"),
                        },
                        TapedChunkOutput {
                            slots,
                            rhs: rhs_piv,
                            ok_lanes,
                        },
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
                }

                pack_real_chunk(
                    TapedChunkSpec {
                        prec,
                        num_slots,
                        n,
                        stride,
                        start,
                        end,
                    },
                    slots,
                    rhs_piv,
                    pin_s[bi].as_mut().expect("pin_s[bi]"),
                    pin_r[bi].as_mut().expect("pin_r[bi]"),
                );
                let count = end - start;
                let s_bytes = num_slots * count * scalar_bytes;
                let r_bytes = n * count * scalar_bytes;
                let st_bytes = count * 4;
                let params = BatchedTapedParams {
                    n: n as u32,
                    num_slots: num_slots as u32,
                    batch_size: count as u32,
                    stride: count as u32,
                    num_fwd_ops: self.tape.fwd_ops().len() as u32,
                    min_pivot_f32: min_pivot as f32,
                    mode: 0,
                    lds_slots: 0,
                    min_pivot_f64: min_pivot,
                };
                let ring = streams.ring();
                let psb = pin_s[bi].as_mut().expect("pin_s[bi]");
                let prb = pin_r[bi].as_mut().expect("pin_r[bi]");
                let pstb = pin_st[bi].as_mut().expect("pin_st[bi]");
                let dsb = dev_s[bi].as_mut().expect("dev_s[bi]");
                let drb = dev_r[bi].as_mut().expect("dev_r[bi]");
                let dstb = dev_st[bi].as_mut().expect("dev_st[bi]");

                // SAFETY: Slot `bi` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d.upload_async(psb, dsb, s_bytes)?;
                    ring.h2d.upload_async(prb, drb, r_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[bi])?;

                    ring.compute.wait_event(&ring.h2d_done[bi])?;
                    ring.compute.record_event(&ring.compute_start[bi])?;
                    gpu.enqueue_kernel(
                        &ring.compute,
                        prec,
                        false,
                        TapedDeviceBuffers {
                            slots: dsb,
                            rhs: drb,
                            status: dstb,
                        },
                        params,
                        &mut scratch.kernel_args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[bi])?;

                    ring.d2h.wait_event(&ring.compute_done[bi])?;
                    ring.d2h.download_async(dsb, psb, s_bytes)?;
                    ring.d2h.download_async(drb, prb, r_bytes)?;
                    ring.d2h.download_async(dstb, pstb, st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[bi])?;
                }
                in_flight[bi] = Some((start, end));
            }

            let first_tail = num_chunks.saturating_sub(num_bufs);
            for tail_ci in first_tail..num_chunks {
                let bi = tail_ci % num_bufs;
                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    let (st_ok, chunk_berr) = consume_real_chunk(
                        &self.tape,
                        TapedChunkSpec {
                            prec,
                            num_slots,
                            n,
                            stride,
                            start: p_start,
                            end: p_end,
                        },
                        polish_steps,
                        TapedPinnedChunk {
                            ps: pin_s[bi].as_ref().expect("pin_s[bi]"),
                            pr: pin_r[bi].as_ref().expect("pin_r[bi]"),
                            pst: pin_st[bi].as_ref().expect("pin_st[bi]"),
                        },
                        TapedChunkOutput {
                            slots,
                            rhs: rhs_piv,
                            ok_lanes,
                        },
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
                }
            }
            streams.mark_clean();
        }

        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: true,
            precision: prec,
            max_backward_error: (polish_steps > 0).then_some(max_berr),
            gpu_ms: any_ms.then_some(total_ms),
        })
    }

    pub(super) fn run_complex_hip(
        &self,
        gpu: &UploadedHipTape,
        slots: &mut [Complex64],
        rhs_piv: &mut [Complex64],
        cfg: TapedRunConfig,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, HipError> {
        let TapedRunConfig {
            batch_size,
            stride,
            precision,
            min_pivot,
            polish_steps,
        } = cfg;
        let prec = precision.resolve(gpu.ctx);
        let elem_bytes = taped_elem_bytes(prec, true);
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();

        let chunk_lanes = if polish_steps == 0 && batch_size <= 4096 {
            batch_size
        } else if batch_size > 256 {
            batch_size.div_ceil(3).next_multiple_of(64).clamp(128, 1024)
        } else {
            batch_size
        };
        let num_chunks = batch_size.div_ceil(chunk_lanes);
        let num_bufs = num_chunks.min(3);

        let mut pin_s: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_r: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_st: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_s: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_r: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_st: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        for bi in 0..num_bufs {
            pin_s[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * elem_bytes,
            )?);
            pin_r[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                n * chunk_lanes * elem_bytes,
            )?);
            pin_st[bi] = Some(lease_arena_pinned_bytes(gpu.ctx, chunk_lanes * 4)?);
            dev_s[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * elem_bytes,
            )?);
            dev_r[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                n * chunk_lanes * elem_bytes,
            )?);
            dev_st[bi] = Some(lease_arena_device_bytes(gpu.ctx, chunk_lanes * 4)?);
        }

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if polish_steps > 0 {
            scratch.ensure_complex_polish(num_slots, n, chunk_lanes);
        }

        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        if num_chunks == 1 {
            let start = 0usize;
            let end = batch_size;
            let count = end - start;
            let mut pf = PooledFlight::checkout(gpu.ctx)?;
            let chunk_spec = TapedChunkSpec {
                prec,
                num_slots,
                n,
                stride,
                start,
                end,
            };
            pack_complex_chunk(
                chunk_spec,
                slots,
                rhs_piv,
                pin_s[0].as_mut().expect("pin_s[0]"),
                pin_r[0].as_mut().expect("pin_r[0]"),
            );

            let s_bytes = num_slots * count * elem_bytes;
            let r_bytes = n * count * elem_bytes;
            let st_bytes = count * 4;
            let params = BatchedTapedParams {
                n: n as u32,
                num_slots: num_slots as u32,
                batch_size: count as u32,
                stride: count as u32,
                num_fwd_ops: self.tape.fwd_ops().len() as u32,
                min_pivot_f32: min_pivot as f32,
                mode: 0,
                lds_slots: 0,
                min_pivot_f64: min_pivot,
            };
            let fl = pf.flight();
            let ps0 = pin_s[0].as_mut().expect("pin_s[0]");
            let pr0 = pin_r[0].as_mut().expect("pin_r[0]");
            let pst0 = pin_st[0].as_mut().expect("pin_st[0]");
            let ds0 = dev_s[0].as_mut().expect("dev_s[0]");
            let dr0 = dev_r[0].as_mut().expect("dev_r[0]");
            let dst0 = dev_st[0].as_mut().expect("dev_st[0]");

            // SAFETY: Validated tape bytecode and arena leases live through `synchronize()`.
            unsafe {
                fl.upload_async(ps0, ds0, s_bytes)?;
                fl.upload_async(pr0, dr0, r_bytes)?;
                fl.record_start()?;
                gpu.enqueue_kernel(
                    fl,
                    prec,
                    true,
                    TapedDeviceBuffers {
                        slots: ds0,
                        rhs: dr0,
                        status: dst0,
                    },
                    params,
                    &mut scratch.kernel_args,
                )?;
                fl.record_end()?;
                fl.download_async(ds0, ps0, s_bytes)?;
                fl.download_async(dr0, pr0, r_bytes)?;
                fl.download_async(dst0, pst0, st_bytes)?;
            }
            fl.synchronize()?;
            if let Ok(ms) = fl.elapsed_ms()
                && ms.is_finite()
                && ms >= 0.0
            {
                total_ms += ms;
                any_ms = true;
            }
            pf.mark_clean();
            let (st_ok, chunk_berr) = consume_complex_chunk(
                &self.tape,
                chunk_spec,
                polish_steps,
                TapedPinnedChunk {
                    ps: pin_s[0].as_ref().expect("pin_s[0]"),
                    pr: pin_r[0].as_ref().expect("pin_r[0]"),
                    pst: pin_st[0].as_ref().expect("pin_st[0]"),
                },
                TapedChunkOutput {
                    slots,
                    rhs: rhs_piv,
                    ok_lanes,
                },
                &mut scratch,
            );
            stable += st_ok;
            max_berr = max_berr.max(chunk_berr);
        } else {
            let mut streams = PooledTripleStreams::checkout(gpu.ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for ci in 0..num_chunks {
                let start = ci * chunk_lanes;
                let end = (start + chunk_lanes).min(batch_size);
                let bi = ci % num_bufs;

                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    let (st_ok, chunk_berr) = consume_complex_chunk(
                        &self.tape,
                        TapedChunkSpec {
                            prec,
                            num_slots,
                            n,
                            stride,
                            start: p_start,
                            end: p_end,
                        },
                        polish_steps,
                        TapedPinnedChunk {
                            ps: pin_s[bi].as_ref().expect("pin_s[bi]"),
                            pr: pin_r[bi].as_ref().expect("pin_r[bi]"),
                            pst: pin_st[bi].as_ref().expect("pin_st[bi]"),
                        },
                        TapedChunkOutput {
                            slots,
                            rhs: rhs_piv,
                            ok_lanes,
                        },
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
                }

                pack_complex_chunk(
                    TapedChunkSpec {
                        prec,
                        num_slots,
                        n,
                        stride,
                        start,
                        end,
                    },
                    slots,
                    rhs_piv,
                    pin_s[bi].as_mut().expect("pin_s[bi]"),
                    pin_r[bi].as_mut().expect("pin_r[bi]"),
                );
                let count = end - start;
                let s_bytes = num_slots * count * elem_bytes;
                let r_bytes = n * count * elem_bytes;
                let st_bytes = count * 4;
                let params = BatchedTapedParams {
                    n: n as u32,
                    num_slots: num_slots as u32,
                    batch_size: count as u32,
                    stride: count as u32,
                    num_fwd_ops: self.tape.fwd_ops().len() as u32,
                    min_pivot_f32: min_pivot as f32,
                    mode: 0,
                    lds_slots: 0,
                    min_pivot_f64: min_pivot,
                };
                let ring = streams.ring();
                let psb = pin_s[bi].as_mut().expect("pin_s[bi]");
                let prb = pin_r[bi].as_mut().expect("pin_r[bi]");
                let pstb = pin_st[bi].as_mut().expect("pin_st[bi]");
                let dsb = dev_s[bi].as_mut().expect("dev_s[bi]");
                let drb = dev_r[bi].as_mut().expect("dev_r[bi]");
                let dstb = dev_st[bi].as_mut().expect("dev_st[bi]");

                // SAFETY: Slot `bi` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d.upload_async(psb, dsb, s_bytes)?;
                    ring.h2d.upload_async(prb, drb, r_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[bi])?;

                    ring.compute.wait_event(&ring.h2d_done[bi])?;
                    ring.compute.record_event(&ring.compute_start[bi])?;
                    gpu.enqueue_kernel(
                        &ring.compute,
                        prec,
                        true,
                        TapedDeviceBuffers {
                            slots: dsb,
                            rhs: drb,
                            status: dstb,
                        },
                        params,
                        &mut scratch.kernel_args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[bi])?;

                    ring.d2h.wait_event(&ring.compute_done[bi])?;
                    ring.d2h.download_async(dsb, psb, s_bytes)?;
                    ring.d2h.download_async(drb, prb, r_bytes)?;
                    ring.d2h.download_async(dstb, pstb, st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[bi])?;
                }
                in_flight[bi] = Some((start, end));
            }

            let first_tail = num_chunks.saturating_sub(num_bufs);
            for tail_ci in first_tail..num_chunks {
                let bi = tail_ci % num_bufs;
                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    let (st_ok, chunk_berr) = consume_complex_chunk(
                        &self.tape,
                        TapedChunkSpec {
                            prec,
                            num_slots,
                            n,
                            stride,
                            start: p_start,
                            end: p_end,
                        },
                        polish_steps,
                        TapedPinnedChunk {
                            ps: pin_s[bi].as_ref().expect("pin_s[bi]"),
                            pr: pin_r[bi].as_ref().expect("pin_r[bi]"),
                            pst: pin_st[bi].as_ref().expect("pin_st[bi]"),
                        },
                        TapedChunkOutput {
                            slots,
                            rhs: rhs_piv,
                            ok_lanes,
                        },
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
                }
            }
            streams.mark_clean();
        }

        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: true,
            precision: prec,
            max_backward_error: (polish_steps > 0).then_some(max_berr),
            gpu_ms: any_ms.then_some(total_ms),
        })
    }
}
