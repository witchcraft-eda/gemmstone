//! Complex (`Complex64`) HIP GPU triple-buffered batched dense LU execution.
#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

impl HipBatchedDenseLu {
    pub(super) fn solve_complex_batch_hip(
        &self,
        ctx: &'static HipContext,
        pipes: &'static DenseLuPipelines,
        n: usize,
        matrices: &[Complex64],
        rhs_out: &mut [Complex64],
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedDenseLuReport, HipError> {
        let batch = ok_lanes.len();
        let prec = self.precision.resolve(ctx);
        let elem_bytes = dense_elem_bytes(prec, true);
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &pipes.cplx_f32,
            HipGpuPrecision::DoubleSingle => &pipes.cplx_ds,
            HipGpuPrecision::Fp64 => &pipes.cplx_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };

        let nn = n * n;
        let max_chunk = self.chunk_size.min(batch).max(1);
        let chunks: Vec<(usize, usize)> = (0..batch)
            .step_by(max_chunk)
            .map(|start| (start, (start + max_chunk).min(batch)))
            .collect();
        let num_slots = chunks.len().min(3);
        let need_factors = self.polish_steps > 0;

        let mut pin_mat = Vec::with_capacity(num_slots);
        let mut pin_rhs = Vec::with_capacity(num_slots);
        let mut pin_piv = Vec::with_capacity(num_slots);
        let mut pin_st = Vec::with_capacity(num_slots);
        let mut dev_mat = Vec::with_capacity(num_slots);
        let mut dev_rhs = Vec::with_capacity(num_slots);
        let mut dev_piv = Vec::with_capacity(num_slots);
        let mut dev_st = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            pin_mat.push(lease_arena_pinned_bytes(ctx, max_chunk * nn * elem_bytes)?);
            pin_rhs.push(lease_arena_pinned_bytes(ctx, max_chunk * n * elem_bytes)?);
            pin_piv.push(lease_arena_pinned_bytes(ctx, max_chunk * n * 4)?);
            pin_st.push(lease_arena_pinned_bytes(ctx, max_chunk * 4)?);
            dev_mat.push(lease_arena_device_bytes(ctx, max_chunk * nn * elem_bytes)?);
            dev_rhs.push(lease_arena_device_bytes(ctx, max_chunk * n * elem_bytes)?);
            dev_piv.push(lease_arena_device_bytes(ctx, max_chunk * n * 4)?);
            dev_st.push(lease_arena_device_bytes(ctx, max_chunk * 4)?);
        }

        let orig_rhs = rhs_out.to_vec();
        let mut lu_host_buf = vec![Complex64::new(0.0, 0.0); nn];
        let mut piv_lane = vec![0u32; n];
        let mut r_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut dx_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut x_cand_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut x_abs_scratch = vec![0.0_f64; n];
        let mut solved = 0usize;
        let mut polished = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_gpu_ms = 0.0_f32;
        let mut any_ms = false;

        let pack_cplx_soa =
            |start: usize, end: usize, pm: &mut PinnedHostBuffer, pr: &mut PinnedHostBuffer| {
                let count = end - start;
                match prec {
                    HipGpuPrecision::Fp32 => {
                        let dst_m = pm.as_mut_slice::<[f32; 2]>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, s) in src.iter().enumerate() {
                                dst_m[e * count + local] = [s.re as f32, s.im as f32];
                            }
                        }
                        let dst_r = pr.as_mut_slice::<[f32; 2]>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, s) in src.iter().enumerate() {
                                dst_r[r * count + local] = [s.re as f32, s.im as f32];
                            }
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let dst_m = pm.as_mut_slice::<[f32; 4]>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, s) in src.iter().enumerate() {
                                dst_m[e * count + local] = c64_to_dsc(s.re, s.im);
                            }
                        }
                        let dst_r = pr.as_mut_slice::<[f32; 4]>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, s) in src.iter().enumerate() {
                                dst_r[r * count + local] = c64_to_dsc(s.re, s.im);
                            }
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let dst_m = pm.as_mut_slice::<[f64; 2]>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, s) in src.iter().enumerate() {
                                dst_m[e * count + local] = [s.re, s.im];
                            }
                        }
                        let dst_r = pr.as_mut_slice::<[f64; 2]>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, s) in src.iter().enumerate() {
                                dst_r[r * count + local] = [s.re, s.im];
                            }
                        }
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }
            };

        let mut consume_cplx_chunk = |start: usize,
                                      end: usize,
                                      pm: &PinnedHostBuffer,
                                      pr: &PinnedHostBuffer,
                                      pp: &PinnedHostBuffer,
                                      ps: &PinnedHostBuffer| {
            let count = end - start;
            let status_slice = ps.as_slice::<u32>(count);
            let piv_soa = if need_factors {
                Some(pp.as_slice::<u32>(n * count))
            } else {
                None
            };
            let target = 8.0 * (n as f64) * f64::EPSILON;

            for local in 0..count {
                let idx = start + local;
                let ok = status_slice[local] == 1;
                ok_lanes[idx] = ok;
                if !ok {
                    continue;
                }
                let x = &mut rhs_out[idx * n..(idx + 1) * n];
                match prec {
                    HipGpuPrecision::Fp32 => {
                        let r_soa = pr.as_slice::<[f32; 2]>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            let v = r_soa[r * count + local];
                            *dst = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let r_soa = pr.as_slice::<[f32; 4]>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            let (re, im) = dsc_to_c64(r_soa[r * count + local]);
                            *dst = Complex64::new(re, im);
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let r_soa = pr.as_slice::<[f64; 2]>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            let v = r_soa[r * count + local];
                            *dst = Complex64::new(v[0], v[1]);
                        }
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }

                let a_orig = &matrices[idx * nn..(idx + 1) * nn];
                let b_orig = &orig_rhs[idx * n..(idx + 1) * n];
                let mut berr =
                    complex_backward_error_fast(n, a_orig, b_orig, x, &mut x_abs_scratch);
                if need_factors {
                    polished += 1;
                    if berr > target {
                        match prec {
                            HipGpuPrecision::Fp32 => {
                                let m_soa = pm.as_slice::<[f32; 2]>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    let v = m_soa[e * count + local];
                                    *dst = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                                }
                            }
                            HipGpuPrecision::DoubleSingle => {
                                let m_soa = pm.as_slice::<[f32; 4]>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    let (re, im) = dsc_to_c64(m_soa[e * count + local]);
                                    *dst = Complex64::new(re, im);
                                }
                            }
                            HipGpuPrecision::Fp64 => {
                                let m_soa = pm.as_slice::<[f64; 2]>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    let v = m_soa[e * count + local];
                                    *dst = Complex64::new(v[0], v[1]);
                                }
                            }
                            HipGpuPrecision::Auto => unreachable!(),
                        }
                        if let Some(p_soa) = piv_soa {
                            for (r, dst) in piv_lane.iter_mut().enumerate() {
                                *dst = p_soa[r * count + local];
                            }
                        }
                        berr = polish_complex_f64_scratch(
                            PolishParams {
                                n,
                                steps: self.polish_steps,
                                berr,
                                target,
                            },
                            PolishSystem {
                                a: a_orig,
                                b: b_orig,
                                lu: &lu_host_buf,
                                piv: &piv_lane,
                            },
                            x,
                            PolishScratch {
                                r_vec: &mut r_scratch,
                                dx: &mut dx_scratch,
                                x_cand: &mut x_cand_scratch,
                            },
                            &mut x_abs_scratch,
                        );
                    }
                }
                max_berr = max_berr.max(berr);
                solved += 1;
            }
        };

        if chunks.len() == 1 {
            let (start, end) = chunks[0];
            let count = end - start;
            let mut pf = PooledFlight::checkout(ctx)?;
            pack_cplx_soa(start, end, &mut pin_mat[0], &mut pin_rhs[0]);

            let mat_bytes = count * nn * elem_bytes;
            let rhs_bytes = count * n * elem_bytes;
            let piv_bytes = count * n * 4;
            let st_bytes = count * 4;
            let params = BatchedDenseLuParams {
                n: n as u32,
                batch_size: count as u32,
                stride: count as u32,
                min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                min_pivot_f64: self.min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(5);
            args.push_buffer(&dev_mat[0])
                .push_buffer(&dev_rhs[0])
                .push_buffer(&dev_piv[0])
                .push_buffer(&dev_st[0])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            let fl = pf.flight();
            // SAFETY: Arena leases outlive `pf` and synchronize before host readback.
            unsafe {
                fl.upload_async(&pin_mat[0], &mut dev_mat[0], mat_bytes)?;
                fl.upload_async(&pin_rhs[0], &mut dev_rhs[0], rhs_bytes)?;
                fl.record_start()?;
                fl.launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                fl.record_end()?;
                if need_factors {
                    fl.download_async(&dev_mat[0], &mut pin_mat[0], mat_bytes)?;
                    fl.download_async(&dev_piv[0], &mut pin_piv[0], piv_bytes)?;
                }
                fl.download_async(&dev_rhs[0], &mut pin_rhs[0], rhs_bytes)?;
                fl.download_async(&dev_st[0], &mut pin_st[0], st_bytes)?;
            }
            fl.synchronize()?;
            if let Ok(ms) = fl.elapsed_ms()
                && ms.is_finite()
                && ms >= 0.0
            {
                total_gpu_ms += ms;
                any_ms = true;
            }
            pf.mark_clean();
            consume_cplx_chunk(
                start,
                end,
                &pin_mat[0],
                &pin_rhs[0],
                &pin_piv[0],
                &pin_st[0],
            );
        } else {
            let mut streams = PooledTripleStreams::checkout(ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for (ci, &(start, end)) in chunks.iter().enumerate() {
                let slot = ci % num_slots;
                if let Some((p_start, p_end)) = in_flight[slot].take() {
                    let ring = streams.ring();
                    ring.d2h_done[slot].synchronize()?;
                    if let Ok(ms) =
                        ring.compute_done[slot].elapsed_ms_since(&ring.compute_start[slot])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_gpu_ms += ms;
                        any_ms = true;
                    }
                    consume_cplx_chunk(
                        p_start,
                        p_end,
                        &pin_mat[slot],
                        &pin_rhs[slot],
                        &pin_piv[slot],
                        &pin_st[slot],
                    );
                }

                pack_cplx_soa(start, end, &mut pin_mat[slot], &mut pin_rhs[slot]);
                let count = end - start;
                let mat_bytes = count * nn * elem_bytes;
                let rhs_bytes = count * n * elem_bytes;
                let piv_bytes = count * n * 4;
                let st_bytes = count * 4;
                let params = BatchedDenseLuParams {
                    n: n as u32,
                    batch_size: count as u32,
                    stride: count as u32,
                    min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                    min_pivot_f64: self.min_pivot,
                };
                let mut args = HipKernelArgs::with_capacity(5);
                args.push_buffer(&dev_mat[slot])
                    .push_buffer(&dev_rhs[slot])
                    .push_buffer(&dev_piv[slot])
                    .push_buffer(&dev_st[slot])
                    .push_pod(&params);
                let blk = pipe.recommended_1d_block_size(count);
                let ring = streams.ring();

                // SAFETY: Slot `slot` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d
                        .upload_async(&pin_mat[slot], &mut dev_mat[slot], mat_bytes)?;
                    ring.h2d
                        .upload_async(&pin_rhs[slot], &mut dev_rhs[slot], rhs_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[slot])?;

                    ring.compute.wait_event(&ring.h2d_done[slot])?;
                    ring.compute.record_event(&ring.compute_start[slot])?;
                    ring.compute.launch(
                        pipe,
                        Dim3::grid_1d_for(count as u32, blk),
                        Dim3::new_1d(blk),
                        0,
                        &args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[slot])?;

                    ring.d2h.wait_event(&ring.compute_done[slot])?;
                    if need_factors {
                        ring.d2h
                            .download_async(&dev_mat[slot], &mut pin_mat[slot], mat_bytes)?;
                        ring.d2h
                            .download_async(&dev_piv[slot], &mut pin_piv[slot], piv_bytes)?;
                    }
                    ring.d2h
                        .download_async(&dev_rhs[slot], &mut pin_rhs[slot], rhs_bytes)?;
                    ring.d2h
                        .download_async(&dev_st[slot], &mut pin_st[slot], st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[slot])?;
                }
                in_flight[slot] = Some((start, end));
            }

            let first_tail = chunks.len().saturating_sub(num_slots);
            for tail_ci in first_tail..chunks.len() {
                let slot = tail_ci % num_slots;
                if let Some((p_start, p_end)) = in_flight[slot].take() {
                    let ring = streams.ring();
                    ring.d2h_done[slot].synchronize()?;
                    if let Ok(ms) =
                        ring.compute_done[slot].elapsed_ms_since(&ring.compute_start[slot])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_gpu_ms += ms;
                        any_ms = true;
                    }
                    consume_cplx_chunk(
                        p_start,
                        p_end,
                        &pin_mat[slot],
                        &pin_rhs[slot],
                        &pin_piv[slot],
                        &pin_st[slot],
                    );
                }
            }
            streams.mark_clean();
        }

        Ok(HipBatchedDenseLuReport {
            solved,
            polished,
            max_backward_error: max_berr,
            used_hip: true,
            precision: prec,
            gpu_ms: any_ms.then_some(total_gpu_ms),
        })
    }
}
