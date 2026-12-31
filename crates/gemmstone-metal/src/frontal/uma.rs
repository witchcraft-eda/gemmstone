//! UMA-resident blocked dense frontal Cholesky (`potrf`) and LU factorizations for
//! [`super::MetalFrontalOffload`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{ds_to_f64, f64_to_ds};
use gemmstone_core::{MatrixViewMut, NumericError, SolveError};

use crate::telemetry::record_gpu_receipt;

use super::cpu::{
    cpu_lu_blocked_from, cpu_lu_panel_in_place, cpu_lu_solve_u12, cpu_potrf_blocked_in_place,
    cpu_potrf_lower_diag_block,
};
use super::dispatch::{
    dispatch_lu_schur_ds_resident, dispatch_lu_schur_f32_resident,
    dispatch_potrf_panel_ds_resident, dispatch_potrf_panel_f32_resident,
};
use super::pack::{
    UploadError, apply_row_swaps_outside_panel, download_full_ds_to_view,
    download_full_f32_to_view, download_lower_ds_cols_to_view, download_lower_f32_cols_to_view,
    unpack_lower_submatrix_to_view, unpack_row_major_to_view, upload_full_f64_to_ds,
    upload_full_f64_to_f32, upload_lower_f64_to_ds, upload_lower_f64_to_f32,
};
use super::{MetalFrontalOffload, MetalFrontalPrecision, MetalFrontalStats};

/// Outcome of attempting UMA-resident GPU factorization.
pub(super) enum UmaAttempt {
    Completed(MetalFrontalStats),
    FallbackToCpu,
}

impl MetalFrontalOffload {
    pub(super) fn potrf_lower_uma(
        &self,
        n: usize,
        mut front: MatrixViewMut<'_, f64>,
    ) -> Result<UmaAttempt, SolveError> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Ok(n_u32) = u32::try_from(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Some(nn) = n.checked_mul(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.syrk_f32) {
                    return Ok(UmaAttempt::FallbackToCpu);
                }

                let Ok(mut front_buf) = gpu.arena.lease::<f32>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload lower triangle ONCE into the UMA-resident buffer.
                match upload_lower_f64_to_f32(front.as_view(), n, front_buf.as_mut_slice::<f32>(nn))
                {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut l11 = vec![0.0_f64; panel_w * panel_w];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `nb × nb` lower diagonal block `A_11` from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<f32>(nn);
                        for r in 0..nb {
                            let src_row = (k + r) * n + k;
                            for c in 0..=r {
                                l11[r * nb + c] = f64::from(src[src_row + c]);
                            }
                        }
                    }

                    cpu_potrf_lower_diag_block(&mut l11, nb, 0, nb, k)?;

                    // 2. Write ONLY factored `L_11` (`nb × nb`) back into UMA.
                    {
                        let dst = front_buf.as_mut_slice::<f32>(nn);
                        for r in 0..nb {
                            let dst_row = (k + r) * n + k;
                            for c in 0..=r {
                                let v = l11[r * nb + c] as f32;
                                if !v.is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                dst[dst_row + c] = v;
                            }
                        }
                    }

                    // 3. Fuse `TRSM(A_21)` + `SYRK(A_22)` in-place on `front_buf` in ONE command buffer.
                    if trail > 0 {
                        let Ok(receipt) = dispatch_potrf_panel_f32_resident(
                            gpu,
                            &front_buf,
                            n_u32,
                            k as u32,
                            nb as u32,
                            trail,
                            self.options.priority,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        let flops = (trail as u64)
                            .saturating_mul(nb as u64)
                            .saturating_mul((nb + trail + 1) as u64);
                        let bytes = ((nb * (nb + 1) / 2 + 2 * trail * nb + trail * (trail + 1))
                            as u64)
                            .saturating_mul(4);
                        let core_receipt = record_gpu_receipt(
                            self.roofline.as_deref(),
                            "metal_frontal_potrf_panel_f32",
                            flops,
                            bytes,
                            receipt,
                        );
                        stats.gpu_dispatches += 2;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats
                            .total_gpu_us
                            .saturating_add(receipt.effective_elapsed_us());
                        stats.total_gpu_hardware_ns = stats
                            .total_gpu_hardware_ns
                            .saturating_add(core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0));
                    }

                    k += nb;
                }

                // 4. Download ONCE from UMA; finish any remaining `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<f32>(nn);

                if k < n {
                    let rem = n - k;
                    let mut tail = vec![0.0_f64; rem * rem];
                    for r in 0..rem {
                        let src_row = (k + r) * n + k;
                        let dst_row = r * rem;
                        for c in 0..=r {
                            let v = f64::from(src[src_row + c]);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            tail[dst_row + c] = v;
                        }
                    }

                    let cpu_fb = cpu_potrf_blocked_in_place(&mut tail, rem, panel_w, k)?;
                    stats.cpu_fallbacks += cpu_fb;

                    download_lower_f32_cols_to_view(src, n, k, front.reborrow())?;
                    unpack_lower_submatrix_to_view(&tail, rem, k, front);
                } else {
                    download_lower_f32_cols_to_view(src, n, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
            MetalFrontalPrecision::DoubleSingle => {
                let Ok(mut front_buf) = gpu.arena.lease::<[f32; 2]>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload lower triangle ONCE into the UMA-resident buffer.
                match upload_lower_f64_to_ds(
                    front.as_view(),
                    n,
                    front_buf.as_mut_slice::<[f32; 2]>(nn),
                ) {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut l11 = vec![0.0_f64; panel_w * panel_w];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `nb × nb` lower diagonal block `A_11` from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<[f32; 2]>(nn);
                        for r in 0..nb {
                            let src_row = (k + r) * n + k;
                            for c in 0..=r {
                                l11[r * nb + c] = ds_to_f64(src[src_row + c]);
                            }
                        }
                    }

                    cpu_potrf_lower_diag_block(&mut l11, nb, 0, nb, k)?;

                    // 2. Write ONLY factored `L_11` (`nb × nb`) back into UMA.
                    {
                        let dst = front_buf.as_mut_slice::<[f32; 2]>(nn);
                        for r in 0..nb {
                            let dst_row = (k + r) * n + k;
                            for c in 0..=r {
                                let ds = f64_to_ds(l11[r * nb + c]);
                                if !ds[0].is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                dst[dst_row + c] = ds;
                            }
                        }
                    }

                    // 3. Fuse `TRSM(A_21)` + `SYRK(A_22)` in-place on `front_buf` in ONE command buffer.
                    if trail > 0 {
                        let Ok(receipt) = dispatch_potrf_panel_ds_resident(
                            gpu,
                            &front_buf,
                            n_u32,
                            k as u32,
                            nb as u32,
                            trail,
                            self.options.priority,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        let flops = (trail as u64)
                            .saturating_mul(nb as u64)
                            .saturating_mul((nb + trail + 1) as u64);
                        let bytes = ((nb * (nb + 1) / 2 + 2 * trail * nb + trail * (trail + 1))
                            as u64)
                            .saturating_mul(8);
                        let core_receipt = record_gpu_receipt(
                            self.roofline.as_deref(),
                            "metal_frontal_potrf_panel_ds",
                            flops,
                            bytes,
                            receipt,
                        );
                        stats.gpu_dispatches += 2;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats
                            .total_gpu_us
                            .saturating_add(receipt.effective_elapsed_us());
                        stats.total_gpu_hardware_ns = stats
                            .total_gpu_hardware_ns
                            .saturating_add(core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0));
                    }

                    k += nb;
                }

                // 4. Download ONCE from UMA; finish any remaining `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<[f32; 2]>(nn);

                if k < n {
                    let rem = n - k;
                    let mut tail = vec![0.0_f64; rem * rem];
                    for r in 0..rem {
                        let src_row = (k + r) * n + k;
                        let dst_row = r * rem;
                        for c in 0..=r {
                            let v = ds_to_f64(src[src_row + c]);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            tail[dst_row + c] = v;
                        }
                    }

                    let cpu_fb = cpu_potrf_blocked_in_place(&mut tail, rem, panel_w, k)?;
                    stats.cpu_fallbacks += cpu_fb;

                    download_lower_ds_cols_to_view(src, n, k, front.reborrow())?;
                    unpack_lower_submatrix_to_view(&tail, rem, k, front);
                } else {
                    download_lower_ds_cols_to_view(src, n, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
        }
    }

    pub(super) fn lu_uma(
        &self,
        n: usize,
        mut front: MatrixViewMut<'_, f64>,
        piv: &mut [usize],
    ) -> Result<UmaAttempt, SolveError> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Ok(n_u32) = u32::try_from(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Some(nn) = n.checked_mul(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.gemm_f32) {
                    return Ok(UmaAttempt::FallbackToCpu);
                }

                let Ok(mut front_buf) = gpu.arena.lease::<f32>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload full matrix ONCE into UMA-resident buffer.
                match upload_full_f64_to_f32(front.as_view(), n, front_buf.as_mut_slice::<f32>(nn))
                {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut panel = vec![0.0_f64; n * panel_w];
                let mut u12 = vec![0.0_f64; panel_w * n];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `rem × nb` panel from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<f32>(nn);
                        for r in 0..rem {
                            let src_row = (k + r) * n + k;
                            let dst_row = r * nb;
                            for c in 0..nb {
                                panel[dst_row + c] = f64::from(src[src_row + c]);
                            }
                        }
                    }

                    // 2. Partial-pivoted panel LU in FP64 on CPU.
                    cpu_lu_panel_in_place(&mut panel[..rem * nb], rem, nb, k, piv)?;

                    // 3. Write factored `rem × nb` panel back to UMA and apply row swaps directly
                    //    in UMA memory (cols `0..k` and `k+nb..n`) with zero f64 conversion.
                    {
                        let buf = front_buf.as_mut_slice::<f32>(nn);
                        for r in 0..rem {
                            let dst_row = (k + r) * n + k;
                            let src_row = r * nb;
                            for c in 0..nb {
                                let v = panel[src_row + c] as f32;
                                if !v.is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                buf[dst_row + c] = v;
                            }
                        }

                        apply_row_swaps_outside_panel(buf, n, k, nb, piv);
                    }

                    if trail > 0 {
                        // 4. Read ONLY `A_12` (`nb × trail`), solve `L_11 U_12 = A_12` in FP64,
                        //    and write `U_12` back to UMA.
                        {
                            let src = front_buf.as_slice::<f32>(nn);
                            for r in 0..nb {
                                let src_row = (k + r) * n + (k + nb);
                                let dst_row = r * trail;
                                for c in 0..trail {
                                    u12[dst_row + c] = f64::from(src[src_row + c]);
                                }
                            }
                        }

                        cpu_lu_solve_u12(&panel[..rem * nb], nb, trail, &mut u12[..nb * trail]);

                        {
                            let dst = front_buf.as_mut_slice::<f32>(nn);
                            for r in 0..nb {
                                let dst_row = (k + r) * n + (k + nb);
                                let src_row = r * trail;
                                for c in 0..trail {
                                    let v = u12[src_row + c] as f32;
                                    if !v.is_finite() {
                                        return Err(SolveError::Numeric(NumericError::NonFinite));
                                    }
                                    dst[dst_row + c] = v;
                                }
                            }
                        }

                        // 5. Trailing Schur complement `A_22 <- A_22 - L_21 U_12` directly in-place in UMA.
                        let Ok(receipt) = dispatch_lu_schur_f32_resident(
                            gpu,
                            &front_buf,
                            n_u32,
                            k as u32,
                            nb as u32,
                            trail,
                            self.options.priority,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        let flops = 2u64
                            .saturating_mul(trail as u64)
                            .saturating_mul(trail as u64)
                            .saturating_mul(nb as u64);
                        let bytes = ((2 * trail * nb + 2 * trail * trail) as u64).saturating_mul(4);
                        let core_receipt = record_gpu_receipt(
                            self.roofline.as_deref(),
                            "metal_frontal_lu_schur_f32",
                            flops,
                            bytes,
                            receipt,
                        );
                        stats.gpu_dispatches += 1;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats
                            .total_gpu_us
                            .saturating_add(receipt.effective_elapsed_us());
                        stats.total_gpu_hardware_ns = stats
                            .total_gpu_hardware_ns
                            .saturating_add(core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0));
                    }

                    k += nb;
                }

                // 6. Download ONCE from UMA; finish any `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<f32>(nn);
                if k < n {
                    if let Some(slice) = front.as_row_major_slice_mut() {
                        for (dst, &s) in slice.iter_mut().zip(src.iter()) {
                            let v = f64::from(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(slice, n, panel_w, k, piv)?;
                    } else {
                        let mut work = vec![0.0_f64; nn];
                        for (dst, &s) in work.iter_mut().zip(src.iter()) {
                            let v = f64::from(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(&mut work, n, panel_w, k, piv)?;
                        unpack_row_major_to_view(&work, n, n, front);
                    }
                } else {
                    download_full_f32_to_view(src, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
            MetalFrontalPrecision::DoubleSingle => {
                let Ok(mut front_buf) = gpu.arena.lease::<[f32; 2]>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload full matrix ONCE into UMA-resident buffer.
                match upload_full_f64_to_ds(
                    front.as_view(),
                    n,
                    front_buf.as_mut_slice::<[f32; 2]>(nn),
                ) {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut panel = vec![0.0_f64; n * panel_w];
                let mut u12 = vec![0.0_f64; panel_w * n];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `rem × nb` panel from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<[f32; 2]>(nn);
                        for r in 0..rem {
                            let src_row = (k + r) * n + k;
                            let dst_row = r * nb;
                            for c in 0..nb {
                                panel[dst_row + c] = ds_to_f64(src[src_row + c]);
                            }
                        }
                    }

                    // 2. Partial-pivoted panel LU in FP64 on CPU.
                    cpu_lu_panel_in_place(&mut panel[..rem * nb], rem, nb, k, piv)?;

                    // 3. Write factored `rem × nb` panel back to UMA and apply row swaps directly
                    //    in UMA memory (cols `0..k` and `k+nb..n`) with zero f64 conversion.
                    {
                        let buf = front_buf.as_mut_slice::<[f32; 2]>(nn);
                        for r in 0..rem {
                            let dst_row = (k + r) * n + k;
                            let src_row = r * nb;
                            for c in 0..nb {
                                let ds = f64_to_ds(panel[src_row + c]);
                                if !ds[0].is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                buf[dst_row + c] = ds;
                            }
                        }

                        apply_row_swaps_outside_panel(buf, n, k, nb, piv);
                    }

                    if trail > 0 {
                        // 4. Read ONLY `A_12` (`nb × trail`), solve `L_11 U_12 = A_12` in FP64,
                        //    and write `U_12` back to UMA.
                        {
                            let src = front_buf.as_slice::<[f32; 2]>(nn);
                            for r in 0..nb {
                                let src_row = (k + r) * n + (k + nb);
                                let dst_row = r * trail;
                                for c in 0..trail {
                                    u12[dst_row + c] = ds_to_f64(src[src_row + c]);
                                }
                            }
                        }

                        cpu_lu_solve_u12(&panel[..rem * nb], nb, trail, &mut u12[..nb * trail]);

                        {
                            let dst = front_buf.as_mut_slice::<[f32; 2]>(nn);
                            for r in 0..nb {
                                let dst_row = (k + r) * n + (k + nb);
                                let src_row = r * trail;
                                for c in 0..trail {
                                    let ds = f64_to_ds(u12[src_row + c]);
                                    if !ds[0].is_finite() {
                                        return Err(SolveError::Numeric(NumericError::NonFinite));
                                    }
                                    dst[dst_row + c] = ds;
                                }
                            }
                        }

                        // 5. Trailing Schur complement `A_22 <- A_22 - L_21 U_12` directly in-place in UMA.
                        let Ok(receipt) = dispatch_lu_schur_ds_resident(
                            gpu,
                            &front_buf,
                            n_u32,
                            k as u32,
                            nb as u32,
                            trail,
                            self.options.priority,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        let flops = 2u64
                            .saturating_mul(trail as u64)
                            .saturating_mul(trail as u64)
                            .saturating_mul(nb as u64);
                        let bytes = ((2 * trail * nb + 2 * trail * trail) as u64).saturating_mul(8);
                        let core_receipt = record_gpu_receipt(
                            self.roofline.as_deref(),
                            "metal_frontal_lu_schur_ds",
                            flops,
                            bytes,
                            receipt,
                        );
                        stats.gpu_dispatches += 1;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats
                            .total_gpu_us
                            .saturating_add(receipt.effective_elapsed_us());
                        stats.total_gpu_hardware_ns = stats
                            .total_gpu_hardware_ns
                            .saturating_add(core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0));
                    }

                    k += nb;
                }

                // 6. Download ONCE from UMA; finish any `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<[f32; 2]>(nn);
                if k < n {
                    if let Some(slice) = front.as_row_major_slice_mut() {
                        for (dst, &s) in slice.iter_mut().zip(src.iter()) {
                            let v = ds_to_f64(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(slice, n, panel_w, k, piv)?;
                    } else {
                        let mut work = vec![0.0_f64; nn];
                        for (dst, &s) in work.iter_mut().zip(src.iter()) {
                            let v = ds_to_f64(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(&mut work, n, panel_w, k, piv)?;
                        unpack_row_major_to_view(&work, n, n, front);
                    }
                } else {
                    download_full_ds_to_view(src, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
        }
    }
}
