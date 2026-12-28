//! VRAM-resident RDNA 4 blocked partial-pivoted LU factorization, `HipGraphExec` capture/replay,
//! and equilibrated GMRES-IR dispatch for [`HipWmmaGmresIr`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight, HipKernelArgs};
use gemmstone_core::MatrixView;

use crate::kernels::hip_graph_capture_guard;

use super::equilibration::{
    compute_higham_scale, finite_zero_f32, pivot_perturbation_thresholds,
    ruiz_equilibrate_row_major_f64_into, unscale_and_widen_lu32_into,
};
use super::refine::refine_equilibrated_gmres_ir_into;
use super::shaders::{LuPanelCfg, LuPanelParams, PackPanelParams, WmmaGemmParams, WmmaPipelines};
use super::workspace::{HipWmmaGmresIrWorkspace, wmma_prec_slot};
use super::{HipWmmaGmresIr, HipWmmaGmresIrOptions, HipWmmaGmresIrReport, HipWmmaPrecision};

struct BlockedLuBuffers<'a> {
    dev_a: &'a HipBuffer,
    dev_piv: &'a HipBuffer,
    dev_swaps: &'a HipBuffer,
    dev_ok: &'a HipBuffer,
    dev_cfg: &'a HipBuffer,
    dev_l21_packed: &'a HipBuffer,
    dev_u12_packed: &'a HipBuffer,
}

#[derive(Clone, Copy)]
struct WmmaFactorSpec {
    n: usize,
    nb: usize,
    precision: HipWmmaPrecision,
    factor_scale: f64,
    max_abs_scaled: f64,
}

#[derive(Clone, Copy)]
pub(super) struct HipWmmaRuntime {
    pub(super) ctx: &'static HipContext,
    pub(super) pipes: &'static WmmaPipelines,
}

impl HipWmmaGmresIr {
    unsafe fn enqueue_blocked_lu_kernels(
        fl: &HipFlight,
        pipes: &'static WmmaPipelines,
        bufs: BlockedLuBuffers<'_>,
        args: &mut HipKernelArgs,
        n: usize,
        nb: usize,
        precision: HipWmmaPrecision,
    ) -> Result<bool, HipError> {
        let BlockedLuBuffers {
            dev_a,
            dev_piv,
            dev_swaps,
            dev_ok,
            dev_cfg,
            dev_l21_packed,
            dev_u12_packed,
        } = bufs;
        let (pack_panel_pipe, gemm_packed_pipe, wmma_block_threads, ld_align) = match precision {
            HipWmmaPrecision::Fp16 => (&pipes.pack_panel_f16, &pipes.gemm_f16_u16, 256u32, 8usize),
            HipWmmaPrecision::Bf16 => {
                (&pipes.pack_panel_bf16, &pipes.gemm_bf16_u16, 256u32, 8usize)
            }
            HipWmmaPrecision::Fp8E4m3 => {
                (&pipes.pack_panel_fp8, &pipes.gemm_fp8_u8, 128u32, 16usize)
            }
        };

        let n_u32 = n as u32;
        let blk_init = pipes.lu_init_piv.recommended_1d_block_size(n);
        let blk_swap = pipes.lu_apply_swaps.recommended_1d_block_size(n);
        let max_trsm_blk = pipes.lu_trsm_u12.max_threads_per_block().max(32) as u32;
        let mut used_wmma = false;

        args.clear();
        args.push_buffer(dev_piv)
            .push_buffer(dev_ok)
            .push_pod(&n_u32);
        // SAFETY: Caller guarantees device buffers remain live through `fl` or graph completion.
        unsafe {
            fl.launch(
                &pipes.lu_init_piv,
                Dim3::grid_1d_for(n_u32, blk_init),
                Dim3::new_1d(blk_init),
                0,
                args,
            )?;
        }

        let mut k0 = 0usize;

        while k0 < n {
            let kb = nb.min(n - k0);
            let k1 = k0 + kb;
            let rows = n - k0;

            let panel_param = LuPanelParams {
                n: n_u32,
                k0: k0 as u32,
                kb: kb as u32,
                rows: rows as u32,
            };

            args.clear();
            args.push_buffer(dev_a)
                .push_buffer(dev_swaps)
                .push_buffer(dev_piv)
                .push_buffer(dev_ok)
                .push_buffer(dev_cfg)
                .push_pod(&panel_param);
            // SAFETY: Device buffers validated and kept live through flight/graph completion.
            unsafe {
                fl.launch(
                    &pipes.lu_factor_panel,
                    Dim3::new_1d(1),
                    Dim3::new_1d(256),
                    0,
                    args,
                )?;
            }

            args.clear();
            args.push_buffer(dev_a)
                .push_buffer(dev_swaps)
                .push_buffer(dev_ok)
                .push_pod(&panel_param);
            // SAFETY: Device buffers validated and kept live through flight/graph completion.
            unsafe {
                fl.launch(
                    &pipes.lu_apply_swaps,
                    Dim3::grid_1d_for(n_u32, blk_swap),
                    Dim3::new_1d(blk_swap),
                    0,
                    args,
                )?;
            }

            if k1 < n {
                let rem = n - k1;

                if kb > 1 {
                    let blk_trsm = if kb <= 64 {
                        64u32.min(max_trsm_blk)
                    } else {
                        32u32.min(max_trsm_blk)
                    };
                    let lds_trsm = if kb <= 128 {
                        (((kb * (kb - 1)) / 2 + kb * (blk_trsm as usize)) * 4) as u32
                    } else {
                        0u32
                    };
                    args.clear();
                    args.push_buffer(dev_a)
                        .push_buffer(dev_ok)
                        .push_pod(&panel_param);
                    // SAFETY: Dynamic LDS <= 48.9 KiB <= 64 KiB; buffers stay live.
                    unsafe {
                        fl.launch(
                            &pipes.lu_trsm_u12,
                            Dim3::grid_1d_for(rem as u32, blk_trsm),
                            Dim3::new_1d(blk_trsm),
                            lds_trsm,
                            args,
                        )?;
                    }
                }

                let off_l21 = (k1 * n + k0) * 4;
                let off_u12 = (k0 * n + k1) * 4;
                let off_a22 = (k1 * n + k1) * 4;
                let l21_ld = kb.next_multiple_of(ld_align);
                let u12_ld = rem.next_multiple_of(ld_align);

                // Pre-pack skinny `L21` (rem x kb) and `U12` (kb x rem) ONCE into 16-byte
                // aligned `u16`/`u8` panels so `gemm_{f16_u16,bf16_u16,fp8_u8}` skips per-tile
                // conversion ALU across every trailing Schur tile.
                let l21_pack = PackPanelParams {
                    rows: rem as u32,
                    cols: kb as u32,
                    src_ld: n_u32,
                    dst_ld: l21_ld as u32,
                };
                let l21_total = rem * l21_ld;
                let blk_l21 = pack_panel_pipe.recommended_1d_block_size(l21_total);
                args.clear();
                args.push_buffer_offset(dev_a, off_l21)?
                    .push_buffer(dev_l21_packed)
                    .push_buffer(dev_ok)
                    .push_pod(&l21_pack);
                // SAFETY: Sub-offsets and packed panel sizes validated in workspace setup.
                unsafe {
                    fl.launch(
                        pack_panel_pipe,
                        Dim3::grid_1d_for(l21_total as u32, blk_l21),
                        Dim3::new_1d(blk_l21),
                        0,
                        args,
                    )?;
                }

                let u12_pack = PackPanelParams {
                    rows: kb as u32,
                    cols: rem as u32,
                    src_ld: n_u32,
                    dst_ld: u12_ld as u32,
                };
                let u12_total = kb * u12_ld;
                let blk_u12 = pack_panel_pipe.recommended_1d_block_size(u12_total);
                args.clear();
                args.push_buffer_offset(dev_a, off_u12)?
                    .push_buffer(dev_u12_packed)
                    .push_buffer(dev_ok)
                    .push_pod(&u12_pack);
                // SAFETY: Sub-offsets and packed panel sizes validated in workspace setup.
                unsafe {
                    fl.launch(
                        pack_panel_pipe,
                        Dim3::grid_1d_for(u12_total as u32, blk_u12),
                        Dim3::new_1d(blk_u12),
                        0,
                        args,
                    )?;
                }

                let wmma_params = WmmaGemmParams {
                    m: rem as u32,
                    n: rem as u32,
                    k: kb as u32,
                    lda: l21_ld as u32,
                    ldb: u12_ld as u32,
                    ldc: n_u32,
                    alpha: -1.0,
                    beta: 1.0,
                };
                args.clear();
                args.push_buffer(dev_l21_packed)
                    .push_buffer(dev_u12_packed)
                    .push_buffer_offset(dev_a, off_a22)?
                    .push_pod(&wmma_params);
                let gx = (rem as u32).div_ceil(128);
                let gy = (rem as u32).div_ceil(128);
                // SAFETY: Packed panels and trailing A22 sub-offset stay live through completion.
                unsafe {
                    fl.launch(
                        gemm_packed_pipe,
                        Dim3::new_2d(gx, gy),
                        Dim3::new_1d(wmma_block_threads),
                        0,
                        args,
                    )?;
                }
                used_wmma = true;
            }

            k0 = k1;
        }

        Ok(used_wmma)
    }

    fn factor_gpu_f32_wmma_into(
        rt: HipWmmaRuntime,
        ws: &mut HipWmmaGmresIrWorkspace,
        spec: WmmaFactorSpec,
    ) -> Result<Option<bool>, HipError> {
        let HipWmmaRuntime { ctx, pipes } = rt;
        let WmmaFactorSpec {
            n,
            nb,
            precision,
            factor_scale,
            max_abs_scaled,
        } = spec;
        let enable_graph_cache = ws.enable_graph_cache;
        let _ = ws.ensure_gpu_workspace(ctx, n, nb)?;
        let gpu = ws.gpu.as_mut().expect("gpu workspace initialized");
        let mat_bytes = n * n * 4;
        let piv_bytes = n * 4;
        let cfg_bytes = std::mem::size_of::<LuPanelCfg>();
        let used_wmma = nb < n;

        {
            let a_rm = gpu.pin_a.as_mut_slice::<f32>(n * n);
            let a_hat_rm = &ws.a_hat_rm[..n * n];
            let mut fin_chk = 0.0_f32;

            if factor_scale == 1.0 {
                for (dst, &src) in a_rm.iter_mut().zip(a_hat_rm) {
                    let v = src as f32;
                    fin_chk += finite_zero_f32(v);
                    *dst = v;
                }
            } else {
                for (dst, &src) in a_rm.iter_mut().zip(a_hat_rm) {
                    let v = (src * factor_scale) as f32;
                    fin_chk += finite_zero_f32(v);
                    *dst = v;
                }
            }

            if fin_chk != 0.0 {
                return Ok(None);
            }
        }

        let (tiny_piv, tiny_pert) = pivot_perturbation_thresholds(max_abs_scaled);
        gpu.pin_cfg.as_mut_slice::<LuPanelCfg>(1)[0] = LuPanelCfg {
            tiny_piv,
            tiny_pert,
            allow_pivot_perturbation: 1,
            _pad: 0,
        };

        let slot = wmma_prec_slot(precision);
        if enable_graph_cache && ctx.supports_graphs() {
            let hit = matches!(
                gpu.graphs[slot],
                Some((cn, cnb, _)) if cn == n && cnb == nb
            );
            if !hit {
                gpu.graphs[slot] = None;
                let _cap_guard = hip_graph_capture_guard();
                let captured = ctx
                    .capture_graph(|cap| {
                        // SAFETY: Captured buffers belong to `gpu` and outlive `gpu.graphs[slot]`.
                        unsafe {
                            Self::enqueue_blocked_lu_kernels(
                                cap,
                                pipes,
                                BlockedLuBuffers {
                                    dev_a: &gpu.dev_a,
                                    dev_piv: &gpu.dev_piv,
                                    dev_swaps: &gpu.dev_swaps,
                                    dev_ok: &gpu.dev_ok,
                                    dev_cfg: &gpu.dev_cfg,
                                    dev_l21_packed: &gpu.dev_l21_packed,
                                    dev_u12_packed: &gpu.dev_u12_packed,
                                },
                                &mut gpu.kernel_args,
                                n,
                                nb,
                                precision,
                            )
                            .map(|_| ())
                        }
                    })
                    .and_then(|g| g.instantiate());
                if let Ok(exec) = captured {
                    let _ = exec.upload(gpu.flight.flight());
                    let _ = gpu.flight.flight().synchronize();
                    gpu.graphs[slot] = Some((n, nb, exec));
                }
            }
        }

        // Single-flight 100% GPU-resident blocked LU: ZERO intermediate PCIe transfers or syncs!
        let fl = gpu.flight.flight();
        // SAFETY: All arena leases live inside `gpu` and synchronize below before host reads.
        unsafe {
            fl.upload_async(&gpu.pin_a, &mut gpu.dev_a, mat_bytes)?;
            fl.upload_async(&gpu.pin_cfg, &mut gpu.dev_cfg, cfg_bytes)?;

            if let Some((cn, cnb, ref exec)) = gpu.graphs[slot]
                && cn == n
                && cnb == nb
            {
                exec.launch(fl)?;
            } else {
                Self::enqueue_blocked_lu_kernels(
                    fl,
                    pipes,
                    BlockedLuBuffers {
                        dev_a: &gpu.dev_a,
                        dev_piv: &gpu.dev_piv,
                        dev_swaps: &gpu.dev_swaps,
                        dev_ok: &gpu.dev_ok,
                        dev_cfg: &gpu.dev_cfg,
                        dev_l21_packed: &gpu.dev_l21_packed,
                        dev_u12_packed: &gpu.dev_u12_packed,
                    },
                    &mut gpu.kernel_args,
                    n,
                    nb,
                    precision,
                )?;
            }

            fl.download_async(&gpu.dev_a, &mut gpu.pin_a, mat_bytes)?;
            fl.download_async(&gpu.dev_piv, &mut gpu.pin_piv, piv_bytes)?;
            fl.download_async(&gpu.dev_ok, &mut gpu.pin_ok, 4)?;
        }

        fl.synchronize()?;
        gpu.flight.mark_clean();

        if gpu.pin_ok.as_slice::<u32>(1)[0] == 0 {
            return Ok(None);
        }

        for (dst, &p) in ws.piv[..n].iter_mut().zip(gpu.pin_piv.as_slice::<u32>(n)) {
            *dst = p as usize;
        }
        let lu32 = gpu.pin_a.as_slice::<f32>(n * n);
        if !unscale_and_widen_lu32_into(
            lu32,
            n,
            factor_scale,
            &mut ws.lu64[..n * n],
            &mut ws.inv_diag[..n],
        ) {
            return Ok(None);
        }

        Ok(Some(used_wmma))
    }

    pub(super) fn try_wmma_gmres_ir_into(
        rt: HipWmmaRuntime,
        a: MatrixView<'_, f64>,
        b: &[f64],
        x_out: &mut [f64],
        ws: &mut HipWmmaGmresIrWorkspace,
        options: HipWmmaGmresIrOptions,
        target_tol: f64,
    ) -> Result<Option<HipWmmaGmresIrReport>, HipError> {
        let n = a.nrows();

        // 1. Fast cache-friendly power-of-two FP64 Ruiz equilibration: A_hat = D_r^{-1} A D_c^{-1}.
        if !ruiz_equilibrate_row_major_f64_into(a, options.ruiz_sweeps, ws) {
            return Ok(None);
        }

        for i in 0..n {
            ws.b_hat[i] = b[i] / ws.row_scales[i];
        }

        let Some((primary_scale, max_abs)) =
            compute_higham_scale(options.wmma_precision, &ws.row_max[..n])
        else {
            return Ok(None);
        };

        let nb = options.block_size.max(16).next_multiple_of(16).min(128);

        // 2. GPU-resident blocked LU with Higham `theta` FP16 scaling (+ conservative backoff if
        //    element growth overflows FP16 on the first attempt).
        let mut factored = Self::factor_gpu_f32_wmma_into(
            rt,
            ws,
            WmmaFactorSpec {
                n,
                nb,
                precision: options.wmma_precision,
                factor_scale: primary_scale,
                max_abs_scaled: max_abs * primary_scale,
            },
        )?;

        if factored.is_none()
            && matches!(
                options.wmma_precision,
                HipWmmaPrecision::Fp16 | HipWmmaPrecision::Fp8E4m3
            )
        {
            let backoff_scale = 1.0 / max_abs;

            if backoff_scale.is_finite()
                && backoff_scale > 0.0
                && (backoff_scale - primary_scale).abs() > 1e-12 * primary_scale.abs().max(1.0)
            {
                factored = Self::factor_gpu_f32_wmma_into(
                    rt,
                    ws,
                    WmmaFactorSpec {
                        n,
                        nb,
                        precision: options.wmma_precision,
                        factor_scale: backoff_scale,
                        max_abs_scaled: 1.0,
                    },
                )?;
            }
        }

        let Some(used_wmma) = factored else {
            return Ok(None);
        };

        // 3. Certified FP64 IR + preallocated V/Z two-pass DGKS right-preconditioned GMRES-IR.
        Ok(refine_equilibrated_gmres_ir_into(
            a, b, x_out, ws, options, target_tol, used_wmma,
        ))
    }
}
