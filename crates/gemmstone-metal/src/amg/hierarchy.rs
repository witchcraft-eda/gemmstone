//! Validated, zero-`unsafe` Unified-Memory GPU buffers and batched AMG V-cycle hierarchy.
use crate::{
    MetalAmgAsyncBatch, MetalAmgSlot, MetalCoreKernels, SmoothParams, ValidatedMetalAmgLevel,
    validate_csr_u32,
};
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use gemmstone_core::SolveError;

/// Host data for one square fine grid and its coarse aggregates.
pub struct MetalAmgLevel<'a> {
    /// CSR row boundaries from zero through the length of `values`.
    pub row_ptr: &'a [u32],
    /// Zero-based column index per stored entry.
    pub col_idx: &'a [u32],
    /// Fine-grid matrix entries in CSR order.
    pub values: &'a [f32],
    /// Reciprocal diagonal entry per fine-grid row.
    pub inv_diag: &'a [f32],
    /// Coarse aggregate index in `0..n_coarse` for each fine-grid row.
    pub agg_of: &'a [u32],
    /// Number of coarse unknowns produced by restriction.
    pub n_coarse: usize,
}

/// Validated AMG levels with private, reusable Unified-Memory GPU storage.
pub struct MetalAmgHierarchy {
    ctx: &'static MetalContext,
    kernels: &'static MetalCoreKernels,
    gpu_levels: Vec<ValidatedMetalAmgLevel>,
    /// Per-level degree-2 Chebyshev smoother weights `(omega_0, omega_1)` calibrated to each
    /// level's estimated spectral radius `lambda_max(D^{-1} A)`.
    level_omegas: Vec<(f32, f32)>,
    smooth_params_0: Vec<SmoothParams>,
    smooth_params_1: Vec<SmoothParams>,
    n_fine_u32: Vec<u32>,
    n_coarse_u32: Vec<u32>,
    /// Unified-Memory RHS/X buffers for the CPU coarse cutoff level (`lvl == gpu_levels.len()`).
    coarse_rhs_buf: SharedMetalBuffer,
    coarse_x_buf: SharedMetalBuffer,
    coarse_n: usize,
}

/// Estimate `lambda_max(D^{-1} A)` via an exact Gershgorin upper bound combined with 16-step
/// symmetric power iteration on `S = D^{-1/2} A D^{-1/2}` (with a 15% convergence safety margin,
/// capped above by the Gershgorin bound).
fn estimate_spectral_radius_dinv_a(
    n: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    values: &[f32],
    inv_diag: &[f32],
) -> f64 {
    if n == 0 {
        return 2.0;
    }
    let mut gershgorin_max = 0.0_f64;
    let mut row_bounds = vec![0.0_f64; n];
    let mut sqrt_inv_diag = vec![0.0_f64; n];
    for i in 0..n {
        let inv_d = f64::from(inv_diag[i]);
        if !inv_d.is_finite() || inv_d <= 0.0 {
            continue;
        }
        sqrt_inv_diag[i] = inv_d.sqrt();
        let start = row_ptr[i] as usize;
        let end = row_ptr[i + 1] as usize;
        let mut row_sum = 0.0_f64;
        for &v in &values[start..end] {
            let a = f64::from(v).abs();
            if a.is_finite() {
                row_sum += a;
            }
        }
        let bound = inv_d * row_sum;
        if bound.is_finite() {
            row_bounds[i] = bound;
            if bound > gershgorin_max {
                gershgorin_max = bound;
            }
        }
    }
    if !gershgorin_max.is_finite() || gershgorin_max <= 0.0 {
        return 2.0;
    }

    // Deterministic pseudo-random starting vector weighted toward high-Gershgorin rows so both
    // global checkerboard and localized outlier high-frequency modes are excited.
    let mut v = vec![0.0_f64; n];
    let mut v_norm_sq = 0.0_f64;
    for i in 0..n {
        let mut h = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        let unit = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        let weight = 0.25 + 0.75 * (row_bounds[i] / gershgorin_max);
        let val = unit * weight;
        v[i] = val;
        v_norm_sq += val * val;
    }
    if !v_norm_sq.is_finite() || v_norm_sq <= 0.0 {
        return gershgorin_max;
    }
    let inv_norm = v_norm_sq.sqrt().recip();
    for vi in &mut v {
        *vi *= inv_norm;
    }

    let mut u = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let mut est = 0.0_f64;
    for _ in 0..16 {
        for i in 0..n {
            u[i] = sqrt_inv_diag[i] * v[i];
        }
        let mut w_norm_sq = 0.0_f64;
        for i in 0..n {
            let start = row_ptr[i] as usize;
            let end = row_ptr[i + 1] as usize;
            let mut acc = 0.0_f64;
            for k in start..end {
                acc += f64::from(values[k]) * u[col_idx[k] as usize];
            }
            let wi = sqrt_inv_diag[i] * acc;
            w[i] = wi;
            w_norm_sq += wi * wi;
        }
        if !w_norm_sq.is_finite() || w_norm_sq <= 0.0 {
            break;
        }
        let norm_w = w_norm_sq.sqrt();
        est = norm_w;
        let inv_w = norm_w.recip();
        for i in 0..n {
            v[i] = w[i] * inv_w;
        }
    }
    if !est.is_finite() || est <= 0.0 {
        return gershgorin_max;
    }
    (est * 1.15).min(gershgorin_max)
}

/// Compute symmetric degree-2 Chebyshev smoother weights `(omega_0, omega_1)` for
/// `lambda in [0.225 * lambda_max, lambda_max]`.
///
/// The resulting error-propagation polynomial `p(lambda) = (1 - omega_0 * lambda)(1 - omega_1 * lambda)`
/// satisfies `|p(lambda)| <= 0.25` across `[0.225 * lambda_max, lambda_max]` and `|p(lambda)| < 1`
/// across `(0, 1.225 * lambda_max)`, matching `(0.564, 1.477)` when `lambda_max == 2.0`.
fn chebyshev_degree2_weights(lambda_max: f64) -> (f32, f32) {
    let upper = if lambda_max.is_finite() && lambda_max > 1e-6 {
        lambda_max
    } else {
        2.0
    };
    let lower = 0.225 * upper;
    let center = 0.5 * (upper + lower);
    let half_width = 0.5 * (upper - lower);
    let cos_pi_4 = std::f64::consts::FRAC_1_SQRT_2;
    let r0 = center + half_width * cos_pi_4;
    let r1 = center - half_width * cos_pi_4;
    ((1.0 / r0) as f32, (1.0 / r1) as f32)
}

fn invalid_hierarchy_buffer() -> MetalError {
    MetalError::InvalidArgument {
        message: "incompatible Metal buffer sizes or sparse indices".into(),
    }
}

impl MetalAmgHierarchy {
    /// Number of GPU levels, excluding the CPU coarse solve.
    pub fn num_levels(&self) -> usize {
        self.gpu_levels.len()
    }

    /// Check all indirect accesses once at upload, before running any shaders.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `levels` is empty, any level has malformed CSR
    /// structure, out-of-range aggregate indices, or mismatched inter-level dimensions;
    /// [`MetalError::Unavailable`] if Metal or unified memory is unavailable; or [`MetalError`]
    /// if shader compilation or shared buffer allocation fails.
    pub fn upload<'a>(
        levels: impl IntoIterator<Item = MetalAmgLevel<'a>>,
    ) -> Result<Self, MetalError> {
        let mut iter = levels.into_iter().peekable();
        if iter.peek().is_none() {
            return Err(MetalError::InvalidArgument {
                message: "AMG hierarchy requires at least one level".into(),
            });
        }
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }
        let kernels = MetalCoreKernels::global()?;
        let mut gpu_levels: Vec<ValidatedMetalAmgLevel> = Vec::new();
        let mut level_omegas: Vec<(f32, f32)> = Vec::new();
        for lvl in iter {
            let n_fine = lvl.inv_diag.len();
            let n_coarse = lvl.n_coarse;
            validate_csr_u32(n_fine, lvl.row_ptr, lvl.col_idx, lvl.values.len())?;
            if n_fine == 0
                || n_coarse == 0
                || n_coarse > n_fine
                || lvl.agg_of.len() != n_fine
                || lvl.agg_of.iter().any(|&c| c as usize >= n_coarse)
                || gpu_levels
                    .last()
                    .is_some_and(|prev| prev.n_coarse() != n_fine)
            {
                return Err(invalid_hierarchy_buffer());
            }
            // Build deterministic zero-atomic CSR reverse aggregate map (`agg_ptr`, `agg_members`)
            let mut counts = vec![0u32; n_coarse];
            for &c in lvl.agg_of {
                counts[c as usize] += 1;
            }
            let mut agg_ptr_host = vec![0u32; n_coarse + 1];
            for c in 0..n_coarse {
                agg_ptr_host[c + 1] = agg_ptr_host[c] + counts[c];
            }
            let mut cursor = agg_ptr_host[..n_coarse].to_vec();
            let mut agg_members_host = vec![0u32; n_fine];
            for (fine_i, &c) in lvl.agg_of.iter().enumerate() {
                let pos = cursor[c as usize] as usize;
                agg_members_host[pos] = fine_i as u32;
                cursor[c as usize] += 1;
            }

            let lambda_max = estimate_spectral_radius_dinv_a(
                n_fine,
                lvl.row_ptr,
                lvl.col_idx,
                lvl.values,
                lvl.inv_diag,
            );
            let validated = ValidatedMetalAmgLevel::upload(
                ctx,
                n_fine,
                n_coarse,
                lvl.row_ptr,
                lvl.col_idx,
                lvl.values,
                lvl.inv_diag,
                lvl.agg_of,
                &agg_ptr_host,
                &agg_members_host,
            )?;
            gpu_levels.push(validated);
            level_omegas.push(chebyshev_degree2_weights(lambda_max));
        }
        if gpu_levels.is_empty() {
            return Err(MetalError::Unavailable);
        }

        let mut smooth_params_0 = Vec::with_capacity(gpu_levels.len());
        let mut smooth_params_1 = Vec::with_capacity(gpu_levels.len());
        let mut n_fine_u32 = Vec::with_capacity(gpu_levels.len());
        let mut n_coarse_u32 = Vec::with_capacity(gpu_levels.len());
        for (lvl, &(omega_0, omega_1)) in gpu_levels.iter().zip(level_omegas.iter()) {
            smooth_params_0.push(SmoothParams {
                n: lvl.n_fine() as u32,
                omega: omega_0,
                _pad0: 0,
                _pad1: 0,
            });
            smooth_params_1.push(SmoothParams {
                n: lvl.n_fine() as u32,
                omega: omega_1,
                _pad0: 0,
                _pad1: 0,
            });
            n_fine_u32.push(lvl.n_fine() as u32);
            n_coarse_u32.push(lvl.n_coarse() as u32);
        }

        let coarse_n = gpu_levels.last().unwrap().n_coarse();
        let coarse_rhs_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        let coarse_x_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        Ok(Self {
            ctx,
            kernels,
            gpu_levels,
            level_omegas,
            smooth_params_0,
            smooth_params_1,
            n_fine_u32,
            n_coarse_u32,
            coarse_rhs_buf,
            coarse_x_buf,
            coarse_n,
        })
    }

    /// Finest grid dimension `n` uploaded to the GPU hierarchy.
    #[inline]
    pub fn n_fine(&self) -> usize {
        self.gpu_levels[0].n_fine()
    }

    /// Allocate a disjoint Unified-Memory V-cycle scratch slot for double-buffered ping-pong
    /// asynchronous [`cauldrun_metal::MetalFlight`] execution against this immutable hierarchy.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if Unified-Memory shared buffer allocation fails.
    pub fn alloc_slot(&self) -> Result<MetalAmgSlot, MetalError> {
        MetalAmgSlot::allocate(self.ctx, &self.gpu_levels)
    }

    /// Prepare an asynchronous downward V-cycle pass writing exclusively into `slot`.
    ///
    /// Call [`MetalAmgAsyncBatch::dispatch_async`] on the returned batch to launch the GPU
    /// [`cauldrun_metal::MetalFlight`] without blocking CPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `slot` dimensions do not match this hierarchy.
    pub fn prepare_downward_async<'a>(
        &'a self,
        slot: &'a mut MetalAmgSlot,
    ) -> Result<MetalAmgAsyncBatch<'a>, MetalError> {
        self.kernels.prepare_amg_downward_vcycle_async(
            self.ctx,
            &self.gpu_levels,
            slot,
            &self.smooth_params_0,
            &self.smooth_params_1,
            &self.n_fine_u32,
            &self.n_coarse_u32,
        )
    }

    /// Prepare an asynchronous upward V-cycle pass writing exclusively into `slot`.
    ///
    /// Call [`MetalAmgAsyncBatch::dispatch_async`] on the returned batch to launch the GPU
    /// [`cauldrun_metal::MetalFlight`] without blocking CPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `slot` dimensions do not match this hierarchy.
    pub fn prepare_upward_async<'a>(
        &'a self,
        slot: &'a mut MetalAmgSlot,
    ) -> Result<MetalAmgAsyncBatch<'a>, MetalError> {
        self.kernels.prepare_amg_upward_vcycle_async(
            self.ctx,
            &self.gpu_levels,
            slot,
            &self.smooth_params_0,
            &self.smooth_params_1,
            &self.n_fine_u32,
        )
    }

    /// Apply `nrhs` AMG V-cycles across contiguous `rhs_batch` (`nrhs * n_fine`) into `z_batch`
    /// using double-buffered ping-pong [`cauldrun_metal::MetalFlight`] submissions, overlapping
    /// GPU downward/upward passes on slot `k + 1` with CPU coarse solves on slot `k`.
    ///
    /// Returns `Ok(Ok((gpu_flights_submitted, overlapped_flights)))` on success, or
    /// `Ok(Err(solve_err))` if `solve_coarse` returns an error.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `rhs_batch` or `z_batch` does not match
    /// `nrhs * n_fine`, or [`MetalError`] if slot allocation or GPU command execution fails.
    pub fn apply_batch_pipelined(
        &self,
        rhs_batch: &[f32],
        z_batch: &mut [f32],
        nrhs: usize,
        mut solve_coarse: impl FnMut(usize, &[f32], &mut [f32]) -> Result<(), SolveError>,
    ) -> Result<Result<(usize, usize), SolveError>, MetalError> {
        let n0 = self.n_fine();
        let expected = nrhs.checked_mul(n0).ok_or_else(invalid_hierarchy_buffer)?;
        if rhs_batch.len() != expected || z_batch.len() != expected {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "AMG batch vector length mismatch: expected {expected}, got rhs={}, z={}",
                    rhs_batch.len(),
                    z_batch.len()
                ),
            });
        }

        if nrhs == 0 {
            return Ok(Ok((0, 0)));
        }

        let num_g = self.gpu_levels.len();
        let mut slot0 = self.alloc_slot()?;
        let mut slot1 = self.alloc_slot()?;

        let mut gpu_flights_submitted = 0usize;
        let mut overlapped_flights = 0usize;

        let mut idx = 0usize;
        while idx + 1 < nrhs {
            slot0.write_rhs(&rhs_batch[idx * n0..(idx + 1) * n0])?;
            slot1.write_rhs(&rhs_batch[(idx + 1) * n0..(idx + 2) * n0])?;

            let mut down0_batch = self.prepare_downward_async(&mut slot0)?;
            let down0 = down0_batch.dispatch_async()?;
            gpu_flights_submitted += 1;

            let mut down1_batch = self.prepare_downward_async(&mut slot1)?;
            let down1 = down1_batch.dispatch_async()?;
            gpu_flights_submitted += 1;

            down0.wait()?;
            drop(down0_batch);

            // Solve coarse grid for `idx` on CPU while `down1` executes on GPU.
            let coarse0_res = {
                let (coarse_rhs, coarse_x) = slot0.coarse_slices_mut();
                solve_coarse(num_g, coarse_rhs, coarse_x)
            };
            if let Err(err) = coarse0_res {
                return Ok(Err(err));
            }
            overlapped_flights += 1;

            let mut up0_batch = self.prepare_upward_async(&mut slot0)?;
            let up0 = up0_batch.dispatch_async()?;
            gpu_flights_submitted += 1;

            down1.wait()?;
            drop(down1_batch);

            // Solve coarse grid for `idx + 1` on CPU while `up0` executes on GPU.
            let coarse1_res = {
                let (coarse_rhs, coarse_x) = slot1.coarse_slices_mut();
                solve_coarse(num_g, coarse_rhs, coarse_x)
            };
            if let Err(err) = coarse1_res {
                return Ok(Err(err));
            }
            overlapped_flights += 1;

            let mut up1_batch = self.prepare_upward_async(&mut slot1)?;
            let up1 = up1_batch.dispatch_async()?;
            gpu_flights_submitted += 1;

            up0.wait()?;
            drop(up0_batch);
            slot0.read_x(&mut z_batch[idx * n0..(idx + 1) * n0])?;
            overlapped_flights += 1;

            up1.wait()?;
            drop(up1_batch);
            slot1.read_x(&mut z_batch[(idx + 1) * n0..(idx + 2) * n0])?;

            idx += 2;
        }

        if idx < nrhs {
            slot0.write_rhs(&rhs_batch[idx * n0..(idx + 1) * n0])?;

            let mut down0_batch = self.prepare_downward_async(&mut slot0)?;
            let down0 = down0_batch.dispatch_async()?;
            gpu_flights_submitted += 1;
            down0.wait()?;
            drop(down0_batch);

            let coarse_res = {
                let (coarse_rhs, coarse_x) = slot0.coarse_slices_mut();
                solve_coarse(num_g, coarse_rhs, coarse_x)
            };
            if let Err(err) = coarse_res {
                return Ok(Err(err));
            }

            let mut up0_batch = self.prepare_upward_async(&mut slot0)?;
            let up0 = up0_batch.dispatch_async()?;
            gpu_flights_submitted += 1;
            up0.wait()?;
            drop(up0_batch);

            slot0.read_x(&mut z_batch[idx * n0..(idx + 1) * n0])?;
        }

        Ok(Ok((gpu_flights_submitted, overlapped_flights)))
    }

    /// Execute a V-cycle, lending only the disjoint coarse vectors to the CPU solver.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `r` or `z` does not match the finest level
    /// dimension, or [`MetalError`] if GPU buffer transfer or Metal command-buffer execution
    /// fails.
    pub fn apply(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        solve_coarse: impl FnOnce(usize, &[f32], &mut [f32]),
    ) -> Result<(), MetalError> {
        let _ = self.apply_fallible_coarse(r, z, |lvl, rhs, x| {
            solve_coarse(lvl, rhs, x);
            Ok(())
        })?;
        Ok(())
    }

    /// Execute a V-cycle where the coarse CPU solve can return a [`SolveError`] (e.g.
    /// [`SolveError::Cancelled`]); abort immediately before the upward pass if it fails.
    pub(crate) fn apply_fallible_coarse(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        solve_coarse: impl FnOnce(usize, &[f32], &mut [f32]) -> Result<(), SolveError>,
    ) -> Result<Result<(), SolveError>, MetalError> {
        let num_g = self.gpu_levels.len();
        let n0 = self.gpu_levels[0].n_fine();
        if r.len() != n0 || z.len() != n0 {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "AMG hierarchy vector length mismatch: expected {n0}, got r.len()={}, z.len()={}",
                    r.len(),
                    z.len()
                ),
            });
        }
        // Zero-copy host write straight into Unified-Memory shared buffer.
        self.gpu_levels[0].write_rhs(r)?;

        // 1. Encode entire downward V-cycle into ONE MTLCommandBuffer using per-level
        //    spectrally-calibrated degree-2 Chebyshev weights `(omega_0, omega_1)`.
        self.kernels.run_amg_downward_vcycle_per_level_f32(
            self.ctx,
            &mut self.gpu_levels,
            &mut self.coarse_rhs_buf,
            &self.level_omegas,
        )?;

        // 2. Solve remaining coarse hierarchy on CPU reading/writing directly from Unified Memory.
        let coarse_res = {
            let nc = self.coarse_n;
            let coarse_rhs = self.coarse_rhs_buf.as_slice::<f32>(nc);
            let coarse_x = self.coarse_x_buf.as_mut_slice::<f32>(nc);
            solve_coarse(num_g, coarse_rhs, coarse_x)
        };
        if let Err(err) = coarse_res {
            return Ok(Err(err));
        }

        // 3. Encode entire upward V-cycle into ONE MTLCommandBuffer with reversed weights
        //    `(omega_1, omega_0)` so `B^{-1}` remains strictly symmetric positive definite.
        self.kernels.run_amg_upward_vcycle_per_level_f32(
            self.ctx,
            &mut self.gpu_levels,
            &self.coarse_x_buf,
            &self.level_omegas,
        )?;

        // Zero-copy read straight out of Unified Memory.
        self.gpu_levels[0].read_x(z)?;
        Ok(Ok(()))
    }

    /// Execute a GPU-resident AMG V-cycle reading directly from device buffer `r_buf` (`n_fine`
    /// `f32` elements) and writing directly into device buffer `z_buf` with **zero fine-grid host
    /// vector copies**.
    pub(crate) fn apply_buffers_fallible_coarse(
        &mut self,
        r_buf: &SharedMetalBuffer,
        z_buf: &mut SharedMetalBuffer,
        solve_coarse: impl FnOnce(usize, &[f32], &mut [f32]) -> Result<(), SolveError>,
    ) -> Result<Result<(), SolveError>, MetalError> {
        let num_g = self.gpu_levels.len();
        let n0 = self.gpu_levels[0].n_fine();
        let need_bytes = n0
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(invalid_hierarchy_buffer)?;

        if r_buf.logical_bytes() < need_bytes || z_buf.logical_bytes() < need_bytes {
            return Err(invalid_hierarchy_buffer());
        }

        // Copy `r_buf -> level[0].rhs_buf` directly on GPU.
        self.kernels.run_vec_axpby_f32(
            self.ctx,
            r_buf,
            self.gpu_levels[0].rhs_buf_mut(),
            n0,
            1.0,
            0.0,
        )?;

        // 1. Downward V-cycle in ONE MTLCommandBuffer.
        self.kernels.run_amg_downward_vcycle_per_level_f32(
            self.ctx,
            &mut self.gpu_levels,
            &mut self.coarse_rhs_buf,
            &self.level_omegas,
        )?;

        // 2. Small coarse-grid solve on CPU directly out of Unified Memory.
        let coarse_res = {
            let nc = self.coarse_n;
            let coarse_rhs = self.coarse_rhs_buf.as_slice::<f32>(nc);
            let coarse_x = self.coarse_x_buf.as_mut_slice::<f32>(nc);
            solve_coarse(num_g, coarse_rhs, coarse_x)
        };

        if let Err(err) = coarse_res {
            return Ok(Err(err));
        }

        // 3. Upward V-cycle in ONE MTLCommandBuffer.
        self.kernels.run_amg_upward_vcycle_per_level_f32(
            self.ctx,
            &mut self.gpu_levels,
            &self.coarse_x_buf,
            &self.level_omegas,
        )?;

        // Copy `level[0].x_buf -> z_buf` directly on GPU.
        self.kernels.run_vec_axpby_f32(
            self.ctx,
            self.gpu_levels[0].x_buf(),
            z_buf,
            n0,
            1.0,
            0.0,
        )?;

        Ok(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amg_hierarchy_validates_empty_levels_and_apply_vector_lengths() {
        let empty: [MetalAmgLevel<'_>; 0] = [];
        let err = MetalAmgHierarchy::upload(empty)
            .err()
            .expect("empty levels must fail");
        assert!(
            matches!(err, MetalError::InvalidArgument { .. }),
            "expected InvalidArgument for empty levels, got {err:?}"
        );

        if MetalContext::global().is_none() {
            return;
        }
        let row_ptr = [0u32, 2, 4];
        let col_idx = [0u32, 1, 0, 1];
        let values = [2.0_f32, -1.0, -1.0, 2.0];
        let inv_diag = [0.5_f32, 0.5];
        let agg_of = [0u32, 0];
        let mut hier = MetalAmgHierarchy::upload([MetalAmgLevel {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
            inv_diag: &inv_diag,
            agg_of: &agg_of,
            n_coarse: 1,
        }])
        .expect("upload 1-level AMG");

        let mut z_short = [0.0_f32; 1];
        let err_z = hier
            .apply(&[1.0_f32, 2.0], &mut z_short, |_, _, _| {})
            .unwrap_err();
        assert!(matches!(err_z, MetalError::InvalidArgument { .. }));

        let mut z_ok = [0.0_f32; 2];
        let err_r = hier.apply(&[1.0_f32], &mut z_ok, |_, _, _| {}).unwrap_err();
        assert!(matches!(err_r, MetalError::InvalidArgument { .. }));
    }

    #[test]
    fn chebyshev_weights_match_m_matrix_at_two_and_stay_contractive_above_2_5() {
        let (w0_m, w1_m) = chebyshev_degree2_weights(2.0);
        assert!((w0_m - 0.564).abs() < 1e-3, "w0={w0_m}");
        assert!((w1_m - 1.477).abs() < 1e-3, "w1={w1_m}");

        // Verify contraction |p(lambda)| < 1 across (0, lambda_max] for high spectral radii.
        for lambda_max in [2.0_f64, 3.15, 5.0, 12.0] {
            let (w0, w1) = chebyshev_degree2_weights(lambda_max);
            for step in 1..=200 {
                let lam = lambda_max * (step as f64) / 200.0;
                let p = (1.0 - f64::from(w0) * lam) * (1.0 - f64::from(w1) * lam);
                assert!(
                    p.abs() < 1.0,
                    "smoother unstable for lambda_max={lambda_max} at lam={lam}: p={p}"
                );
            }
        }
    }

    #[test]
    fn estimate_spectral_radius_tracks_biharmonic_lambda_max_above_2_5() {
        // 1D biharmonic stencil [1, -4, 6.05, -4, 1]: checkerboard mode gives
        // lambda_max(D^{-1} A) = 16.05 / 6.05 = 2.6529 > 2.5.
        let n = 64usize;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(5 * n);
        let mut values = Vec::with_capacity(5 * n);
        let inv_diag = vec![1.0_f32 / 6.05_f32; n];
        row_ptr.push(0u32);
        for i in 0..n {
            if i >= 2 {
                col_idx.push((i - 2) as u32);
                values.push(1.0);
            }
            if i >= 1 {
                col_idx.push((i - 1) as u32);
                values.push(-4.0);
            }
            col_idx.push(i as u32);
            values.push(6.05);
            if i + 1 < n {
                col_idx.push((i + 1) as u32);
                values.push(-4.0);
            }
            if i + 2 < n {
                col_idx.push((i + 2) as u32);
                values.push(1.0);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let est = estimate_spectral_radius_dinv_a(n, &row_ptr, &col_idx, &values, &inv_diag);
        let true_lmax = 16.05_f64 / 6.05_f64;
        assert!(
            est >= 0.95 * true_lmax && est <= true_lmax + 1e-6,
            "estimated lambda_max={est}, true={true_lmax}"
        );
        let (w0, w1) = chebyshev_degree2_weights(est);
        let p_top = (1.0 - f64::from(w0) * true_lmax) * (1.0 - f64::from(w1) * true_lmax);
        assert!(
            p_top.abs() < 0.5,
            "high-freq amplification at lmax: {p_top}"
        );
    }

    #[test]
    fn apply_fallible_coarse_aborts_immediately_on_cancelled_without_mutating_z() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        if !ctx.has_unified_memory() {
            return;
        }
        let row_ptr = [0u32, 2, 4];
        let col_idx = [0u32, 1, 0, 1];
        let values = [2.0_f32, -1.0, -1.0, 2.0];
        let inv_diag = [0.5_f32, 0.5];
        let agg_of = [0u32, 0];
        let mut hier = MetalAmgHierarchy::upload([MetalAmgLevel {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
            inv_diag: &inv_diag,
            agg_of: &agg_of,
            n_coarse: 1,
        }])
        .expect("upload 1-level AMG");

        let mut z = [42.0_f32, -7.0_f32];
        let res = hier
            .apply_fallible_coarse(&[1.0_f32, 2.0], &mut z, |_, _, _| {
                Err(SolveError::Cancelled)
            })
            .expect("Metal dispatch itself succeeds");
        assert_eq!(res, Err(SolveError::Cancelled));
        assert_eq!(z, [42.0_f32, -7.0_f32]);
    }
}
