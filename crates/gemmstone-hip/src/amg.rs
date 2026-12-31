//! AMD HIP GPU `FP32` CSR matrix wrapper ([`HipCsrMatrix`]), Aggregation Algebraic Multigrid
//! V-cycle preconditioner ([`HipAmgPreconditioner`]), and hybrid GPU-AMG / CPU-`FP64` `MixedPcg`
//! SPD solver ([`HipSpdSolver`]) with transparent CPU fallback when HIP is unavailable or
//! `CAULDRUN_DISABLE_HIP=1` is set.
#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::sync::Arc;
use std::time::Instant;

use cauldrun_hip::{
    HipBuffer, HipComputeGraph, HipContext, HipError, HipFlight, HipGraphExec, PinnedHostBuffer,
    hip_disabled_by_env,
};
use gemmstone_core::{
    Accum, Executor, LinOp, Major, MemBuffer, MemStack, Preconditioner, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_sparse::{
    AmgOptions, AmgPreconditioner, CompressedView, MixedPcgWorkspace, SparseIndex, SpdMethod,
    SpdSolveReport, SpdSolver, SpdSolverOptions, equilibrate_spd_fp32,
};

use crate::kernels::{
    HipCoreKernels, ValidatedHipAmgLevel, build_csr_adaptive_blocks, hip_alloc_guard,
    hip_graph_capture_guard, validate_csr_u32,
};
use crate::telemetry::{
    ComputeDispatchReceipt, RooflineRecorder, receipt_from_hip_ms, record_gpu_receipt,
};

/// Host descriptor for one square fine AMG grid and its coarse aggregate mapping.
pub struct HipAmgLevel<'a> {
    /// CSR row boundaries (`0..=values.len()`, length `n_fine + 1`).
    pub row_ptr: &'a [u32],
    /// Zero-based column index per stored entry.
    pub col_idx: &'a [u32],
    /// Fine-grid matrix entries in CSR order.
    pub values: &'a [f32],
    /// Reciprocal diagonal entry per fine-grid row.
    pub inv_diag: &'a [f32],
    /// Coarse aggregate index in `0..n_coarse` for each fine-grid row.
    pub agg_of: &'a [u32],
    /// Number of coarse aggregates produced by restriction.
    pub n_coarse: usize,
}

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
        let s = row_ptr[i] as usize;
        let e = row_ptr[i + 1] as usize;
        let mut row_sum = 0.0_f64;
        for &v in &values[s..e] {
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
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            let mut acc = 0.0_f64;
            for k in s..e {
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

/// Device-resident AMD HIP GPU `FP32` CSR matrix wrapper using CSR-Adaptive `wave32` SpMV for
/// regular PDE meshes and skewed power-law/circuit matrices.
pub struct HipCsrMatrix {
    kernels: &'static HipCoreKernels,
    flight: HipFlight,
    /// Order of the square matrix.
    pub n: usize,
    validated_n: usize,
    nnz: usize,
    num_row_blocks: usize,
    row_ptr: HipBuffer,
    col_idx: HipBuffer,
    values: HipBuffer,
    row_blocks: HipBuffer,
    // Reusable staging buffers for `LinOp<f32>` host slice applies.
    dev_x: RefCell<HipBuffer>,
    dev_y: RefCell<HipBuffer>,
    pin_x: RefCell<PinnedHostBuffer>,
    pin_y: RefCell<PinnedHostBuffer>,
}

impl HipCsrMatrix {
    /// Validate and upload a square `FP32` CSR [`CompressedView`] into HIP GPU VRAM along with
    /// its precomputed CSR-Adaptive `wave32` row-block schedule.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if `csr` is not square/CSR or fails `u32` validation,
    /// or [`HipError::Unavailable`] if no HIP GPU is available or `CAULDRUN_DISABLE_HIP=1`.
    pub fn from_csr(csr: CompressedView<'_, f32, u32>) -> Result<Self, HipError> {
        if csr.major() != Major::Row {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipCsrMatrix requires CSR (Major::Row), got {:?}",
                    csr.major()
                ),
            });
        }
        if csr.nrows() != csr.ncols() {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipCsrMatrix requires a square matrix, got {}x{}",
                    csr.nrows(),
                    csr.ncols()
                ),
            });
        }
        let n = csr.nrows();
        validate_csr_u32(n, csr.ptrs(), csr.indices(), csr.values().len())?;
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipCoreKernels::global()?;
        let _alloc_guard = hip_alloc_guard();
        let flight = ctx.create_flight()?;

        let row_blocks_host = build_csr_adaptive_blocks(csr.ptrs());
        let num_row_blocks = row_blocks_host.len().saturating_sub(1);

        let row_ptr = ctx.upload_device(csr.ptrs())?;
        let col_idx = if csr.indices().is_empty() {
            ctx.alloc_device::<u32>(1)?
        } else {
            ctx.upload_device(csr.indices())?
        };
        let values = if csr.values().is_empty() {
            ctx.alloc_device::<f32>(1)?
        } else {
            ctx.upload_device(csr.values())?
        };
        let row_blocks = ctx.upload_device(&row_blocks_host)?;
        let dev_x = ctx.alloc_device::<f32>(n.max(1))?;
        let dev_y = ctx.alloc_device::<f32>(n.max(1))?;
        let pin_x = ctx.alloc_pinned::<f32>(n.max(1))?;
        let pin_y = ctx.alloc_pinned::<f32>(n.max(1))?;

        Ok(Self {
            kernels,
            flight,
            n,
            validated_n: n,
            nnz: csr.values().len(),
            num_row_blocks,
            row_ptr,
            col_idx,
            values,
            row_blocks,
            dev_x: RefCell::new(dev_x),
            dev_y: RefCell::new(dev_y),
            pin_x: RefCell::new(pin_x),
            pin_y: RefCell::new(pin_y),
        })
    }

    /// Number of stored structural nonzeros.
    #[must_use]
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.nnz
    }

    /// Number of precomputed CSR-Adaptive `wave32` row blocks (`CSR-Stream` + `CSR-Vector`).
    #[must_use]
    #[inline]
    pub fn num_row_blocks(&self) -> usize {
        self.num_row_blocks
    }

    /// Enqueue `y = alpha * A * x + beta * y` asynchronously onto `flight` using CSR-Adaptive
    /// `wave32` SpMV (suitable for `HipGraph` capture or pipelined Krylov loops).
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// `self`, `x`, and `y` must remain alive and free of data races until `flight` completes.
    pub unsafe fn enqueue_spmv_buffers(
        &self,
        flight: &HipFlight,
        x: &HipBuffer,
        y: &mut HipBuffer,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if self.n != self.validated_n {
            return Err(HipError::InvalidArgument {
                message: "HipCsrMatrix dimension mismatch".into(),
            });
        }
        let need = self.n * size_of::<f32>();
        if x.logical_bytes() < need || y.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "HipCsrMatrix::enqueue_spmv_buffers buffer too small".into(),
            });
        }
        // SAFETY: CSR and row-block schedule were validated in `from_csr`; caller upholds lifetimes.
        unsafe {
            self.kernels.launch_csr_adaptive_spmv_f32(
                flight,
                &self.row_ptr,
                &self.col_idx,
                &self.values,
                &self.row_blocks,
                x,
                y,
                self.num_row_blocks,
                alpha,
                beta,
            )
        }
    }

    /// Execute `y = alpha * A * x + beta * y` directly on device-resident [`HipBuffer`]s via
    /// CSR-Adaptive `wave32` SpMV.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn spmv_buffers(
        &self,
        x: &HipBuffer,
        y: &mut HipBuffer,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        // SAFETY: `self`, `x`, and `y` remain live through `self.flight.synchronize()` below.
        unsafe {
            self.enqueue_spmv_buffers(&self.flight, x, y, alpha, beta)?;
        }
        self.flight.synchronize()
    }

    /// Replay `y = alpha * A * x + beta * y` `iterations` consecutive times on device-resident
    /// buffers using [`HipComputeGraph::launch_repeat`] when HIP Graphs are supported (falling
    /// back to a timed [`HipFlight`] loop otherwise), returning a hardware-timed
    /// [`ComputeDispatchReceipt`] and optionally recording a GPU roofline sample.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if matrix/buffer dimensions do not match,
    /// [`HipError::Unavailable`] if HIP is unavailable, or [`HipError::ExecutionFailed`] on GPU
    /// capture or execution failure.
    pub fn spmv_repeat_timed(
        &self,
        x: &HipBuffer,
        y: &mut HipBuffer,
        alpha: f32,
        beta: f32,
        iterations: usize,
        roofline: Option<&RooflineRecorder>,
    ) -> Result<ComputeDispatchReceipt, HipError> {
        if self.n != self.validated_n {
            return Err(HipError::InvalidArgument {
                message: "HipCsrMatrix dimension mismatch".into(),
            });
        }

        let need = self.n * size_of::<f32>();

        if x.logical_bytes() < need || y.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "HipCsrMatrix::spmv_repeat_timed buffer too small".into(),
            });
        }

        if self.n == 0 || iterations == 0 {
            return Ok(ComputeDispatchReceipt::default());
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

        let receipt = if ctx.supports_graphs() {
            let graph = {
                let _cap_guard = hip_graph_capture_guard();
                // SAFETY: `self`, `x`, and `y` remain borrowed for the entire scope of `graph`,
                // and `graph.launch_repeat` synchronizes before `graph` is dropped here.
                unsafe {
                    HipComputeGraph::capture(ctx, |cap| {
                        self.enqueue_spmv_buffers(cap, x, y, alpha, beta)
                    })?
                }
            };
            graph.launch_repeat(iterations)?
        } else {
            let t0 = Instant::now();
            self.flight.record_start()?;

            for _ in 0..iterations {
                // SAFETY: `self`, `x`, and `y` remain live through `self.flight.synchronize()`.
                unsafe {
                    self.enqueue_spmv_buffers(&self.flight, x, y, alpha, beta)?;
                }
            }

            self.flight.record_end()?;
            self.flight.synchronize()?;
            let wall_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let gpu_ms = self.flight.elapsed_ms().unwrap_or(0.0);
            receipt_from_hip_ms(gpu_ms, wall_us)
        };

        let flops = (iterations as u64).saturating_mul((2 * self.nnz) as u64);
        let bytes = (iterations as u64).saturating_mul(
            (self.nnz * (size_of::<u32>() + size_of::<f32>())
                + (self.n + 1) * size_of::<u32>()
                + 2 * self.n * size_of::<f32>()) as u64,
        );
        let _ = record_gpu_receipt(roofline, "hip_csr_spmv_repeat_f32", flops, bytes, &receipt);

        Ok(receipt)
    }

    /// Execute `y = alpha * A * x + beta * y` on host `f32` slices via pinned-host DMA and
    /// CSR-Adaptive `wave32` SpMV.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn spmv_slices(
        &self,
        x: &[f32],
        y: &mut [f32],
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if x.len() != self.n || y.len() != self.n {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipCsrMatrix::spmv_slices expected length {}, got x={}, y={}",
                    self.n,
                    x.len(),
                    y.len()
                ),
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let bytes = self.n * size_of::<f32>();
        let mut pin_x = self.pin_x.borrow_mut();
        let mut pin_y = self.pin_y.borrow_mut();
        let mut dev_x = self.dev_x.borrow_mut();
        let mut dev_y = self.dev_y.borrow_mut();
        pin_x.as_mut_slice::<f32>(self.n).copy_from_slice(x);
        if beta != 0.0 {
            pin_y.as_mut_slice::<f32>(self.n).copy_from_slice(y);
        }
        // SAFETY: Buffers remain borrowed and alive until `self.flight.synchronize()`.
        unsafe {
            self.flight.upload_async(&pin_x, &mut dev_x, bytes)?;
            if beta != 0.0 {
                self.flight.upload_async(&pin_y, &mut dev_y, bytes)?;
            }
            self.kernels.launch_csr_adaptive_spmv_f32(
                &self.flight,
                &self.row_ptr,
                &self.col_idx,
                &self.values,
                &self.row_blocks,
                &dev_x,
                &dev_y,
                self.num_row_blocks,
                alpha,
                beta,
            )?;
            self.flight.download_async(&dev_y, &mut pin_y, bytes)?;
        }
        self.flight.synchronize()?;
        y.copy_from_slice(pin_y.as_slice::<f32>(self.n));
        Ok(())
    }
}

impl LinOp<f32> for HipCsrMatrix {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply(
        &self,
        x: VectorView<'_, f32>,
        mut y: VectorViewMut<'_, f32>,
        accum: Accum,
        alpha: f32,
        exec: Executor<'_>,
        _: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        if x.len() != self.n || y.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (x.len(), 1),
            });
        }
        if self.n == 0 || alpha == 0.0 {
            if accum == Accum::Replace {
                y.fill(0.0);
            }
            return Ok(());
        }
        let beta = match accum {
            Accum::Replace => 0.0,
            Accum::Add => 1.0,
        };
        if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice()) {
            return self
                .spmv_slices(xs, ys, alpha, beta)
                .map_err(|e| SolveError::operator(e.to_string()));
        }
        let x_vec: Vec<f32> = x.iter().copied().collect();
        let mut y_vec: Vec<f32> = y.iter().copied().collect();
        self.spmv_slices(&x_vec, &mut y_vec, alpha, beta)
            .map_err(|e| SolveError::operator(e.to_string()))?;
        y.copy_from(VectorView::from_slice(&y_vec))?;
        Ok(())
    }
}

/// Device-resident AMD HIP AMG hierarchy with pooled pinned-host staging, CSR-Adaptive `wave32`
/// smoothing/residual, deterministic restriction, and `HipGraphExec`-captured downward/upward
/// symmetric Chebyshev V-cycle replay (with graceful direct `HipFlight` fallback).
pub struct HipAmgHierarchy {
    // Graphs are declared BEFORE captured buffers so they drop strictly before VRAM/pinned frees.
    downward_graph: Option<HipGraphExec>,
    upward_graph: Option<HipGraphExec>,
    kernels: &'static HipCoreKernels,
    flight: HipFlight,
    gpu_levels: Vec<ValidatedHipAmgLevel>,
    level_omegas: Vec<(f32, f32)>,
    fine_pin: PinnedHostBuffer,
    coarse_rhs_dev: HipBuffer,
    coarse_x_dev: HipBuffer,
    coarse_rhs_pin: PinnedHostBuffer,
    coarse_x_pin: PinnedHostBuffer,
    coarse_n: usize,
    vcycle_flops_est: u64,
    vcycle_bytes_est: u64,
    last_gpu_hardware_ns: u64,
    roofline: Option<Arc<RooflineRecorder>>,
}

impl HipAmgHierarchy {
    /// Number of AMG levels executed on the HIP GPU (excluding the CPU coarse solve).
    #[must_use]
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.gpu_levels.len()
    }

    /// Return `true` when downward and upward AMG V-cycles replay via pre-captured
    /// [`HipGraphExec`] executables instead of per-kernel `HipFlight` dispatches.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.downward_graph.is_some() && self.upward_graph.is_some()
    }

    /// Hardware GPU elapsed time in nanoseconds from the most recent V-cycle (`0` before first
    /// execution or when hardware event timestamps were unavailable).
    #[must_use]
    #[inline]
    pub fn last_gpu_hardware_ns(&self) -> u64 {
        self.last_gpu_hardware_ns
    }

    /// Attach or detach a [`RooflineRecorder`] for GPU V-cycle roofline telemetry.
    #[inline]
    pub fn set_roofline_recorder(&mut self, recorder: Option<Arc<RooflineRecorder>>) {
        self.roofline = recorder;
    }

    /// Validate and upload fine/intermediate AMG levels into HIP VRAM once at setup time,
    /// capturing the downward and upward multi-level V-cycle sequences into [`HipGraphExec`] when
    /// `ctx.supports_graphs()` is true.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if no HIP GPU is available or `CAULDRUN_DISABLE_HIP=1`,
    /// or [`HipError::InvalidArgument`] if any level fails structural validation.
    pub fn upload<'a>(levels: impl IntoIterator<Item = HipAmgLevel<'a>>) -> Result<Self, HipError> {
        let mut iter = levels.into_iter().peekable();
        if iter.peek().is_none() {
            return Err(HipError::InvalidArgument {
                message: "AMG hierarchy requires at least one level".into(),
            });
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipCoreKernels::global()?;
        let alloc_guard = hip_alloc_guard();
        let flight = ctx.create_flight()?;
        let mut gpu_levels: Vec<ValidatedHipAmgLevel> = Vec::new();
        let mut level_omegas: Vec<(f32, f32)> = Vec::new();
        let mut vcycle_flops_est = 0u64;
        let mut vcycle_bytes_est = 0u64;

        for lvl in iter {
            let n_fine = lvl.inv_diag.len();
            let n_coarse = lvl.n_coarse;
            validate_csr_u32(n_fine, lvl.row_ptr, lvl.col_idx, lvl.values.len())?;
            let nnz_lvl = lvl.values.len() as u64;
            vcycle_flops_est = vcycle_flops_est.saturating_add(10u64.saturating_mul(nnz_lvl));
            vcycle_bytes_est = vcycle_bytes_est.saturating_add(
                40u64
                    .saturating_mul(nnz_lvl)
                    .saturating_add(24u64.saturating_mul(n_fine as u64)),
            );
            if n_fine == 0
                || n_coarse == 0
                || n_coarse > n_fine
                || lvl.agg_of.len() != n_fine
                || lvl.agg_of.iter().any(|&c| c as usize >= n_coarse)
                || gpu_levels
                    .last()
                    .is_some_and(|prev| prev.n_coarse() != n_fine)
            {
                return Err(HipError::InvalidArgument {
                    message: "incompatible AMG level dimensions or aggregate indices".into(),
                });
            }
            let mut counts = vec![0u32; n_coarse];
            for &c in lvl.agg_of {
                counts[c as usize] += 1;
            }
            let mut agg_ptr = vec![0u32; n_coarse + 1];
            for c in 0..n_coarse {
                agg_ptr[c + 1] = agg_ptr[c] + counts[c];
            }
            let mut cursor = agg_ptr[..n_coarse].to_vec();
            let mut agg_members = vec![0u32; n_fine];
            for (fine_i, &c) in lvl.agg_of.iter().enumerate() {
                let pos = cursor[c as usize] as usize;
                agg_members[pos] = fine_i as u32;
                cursor[c as usize] += 1;
            }

            let lambda_max = estimate_spectral_radius_dinv_a(
                n_fine,
                lvl.row_ptr,
                lvl.col_idx,
                lvl.values,
                lvl.inv_diag,
            );
            let validated = ValidatedHipAmgLevel::upload(
                ctx,
                n_fine,
                n_coarse,
                lvl.row_ptr,
                lvl.col_idx,
                lvl.values,
                lvl.inv_diag,
                lvl.agg_of,
                &agg_ptr,
                &agg_members,
            )?;
            gpu_levels.push(validated);
            level_omegas.push(chebyshev_degree2_weights(lambda_max));
        }

        let n0 = gpu_levels[0].n_fine();
        let coarse_n = gpu_levels.last().expect("non-empty").n_coarse();
        let mut fine_pin = ctx.alloc_pinned::<f32>(n0.max(1))?;
        let mut coarse_rhs_dev = ctx.alloc_device::<f32>(coarse_n.max(1))?;
        let mut coarse_x_dev = ctx.alloc_device::<f32>(coarse_n.max(1))?;
        let mut coarse_rhs_pin = ctx.alloc_pinned::<f32>(coarse_n.max(1))?;
        let coarse_x_pin = ctx.alloc_pinned::<f32>(coarse_n.max(1))?;
        drop(alloc_guard);

        // Capture downward and upward V-cycle multi-level kernel/DMA graphs when supported.
        // All underlying VRAM (`hipMalloc`) and pinned (`hipHostMalloc`) pointers remain at fixed
        // addresses for the entire lifetime of `HipAmgHierarchy` and are dropped strictly after
        // `downward_graph` and `upward_graph`.
        let (downward_graph, upward_graph) = if ctx.supports_graphs() {
            let _cap_guard = hip_graph_capture_guard();
            let down = ctx
                .capture_graph(|cap| {
                    // SAFETY: All captured buffers are owned by `Self` and dropped after the graph.
                    unsafe {
                        kernels.encode_amg_downward_vcycle(
                            cap,
                            &mut gpu_levels,
                            &level_omegas,
                            &fine_pin,
                            &mut coarse_rhs_dev,
                            &mut coarse_rhs_pin,
                        )
                    }
                })
                .and_then(|g| g.instantiate())
                .ok();
            let up = ctx
                .capture_graph(|cap| {
                    // SAFETY: All captured buffers are owned by `Self` and dropped after the graph.
                    unsafe {
                        kernels.encode_amg_upward_vcycle(
                            cap,
                            &mut gpu_levels,
                            &level_omegas,
                            &coarse_x_pin,
                            &mut coarse_x_dev,
                            &mut fine_pin,
                        )
                    }
                })
                .and_then(|g| g.instantiate())
                .ok();
            match (down, up) {
                (Some(dg), Some(ug)) => {
                    let _ = dg.upload(&flight);
                    let _ = ug.upload(&flight);
                    let _ = flight.synchronize();
                    (Some(dg), Some(ug))
                }
                _ => (None, None),
            }
        } else {
            (None, None)
        };

        Ok(Self {
            downward_graph,
            upward_graph,
            kernels,
            flight,
            gpu_levels,
            level_omegas,
            fine_pin,
            coarse_rhs_dev,
            coarse_x_dev,
            coarse_rhs_pin,
            coarse_x_pin,
            coarse_n,
            vcycle_flops_est,
            vcycle_bytes_est,
            last_gpu_hardware_ns: 0,
            roofline: None,
        })
    }

    pub(crate) fn apply_fallible_coarse(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        solve_coarse: impl FnOnce(usize, &[f32], &mut [f32]) -> Result<(), SolveError>,
    ) -> Result<Result<(), SolveError>, HipError> {
        let num_g = self.gpu_levels.len();
        let n0 = self.gpu_levels[0].n_fine();

        if r.len() != n0 || z.len() != n0 {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipAmgHierarchy length mismatch: expected {n0}, got r={}, z={}",
                    r.len(),
                    z.len()
                ),
            });
        }

        self.fine_pin.as_mut_slice::<f32>(n0).copy_from_slice(r);
        let mut vcycle_hw_ns = 0u64;

        if let Some(ref dg) = self.downward_graph {
            let t0 = Instant::now();

            // SAFETY: All captured level & staging buffers are exclusively owned by `self` and
            // synchronized inside `launch_and_sync` before host access.
            let gpu_ms = unsafe { dg.launch_and_sync(&self.flight)? };
            let wall_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let receipt = receipt_from_hip_ms(gpu_ms, wall_us);
            vcycle_hw_ns = vcycle_hw_ns.saturating_add(record_gpu_receipt(
                self.roofline.as_deref(),
                "hip_amg_downward_vcycle",
                self.vcycle_flops_est / 2,
                self.vcycle_bytes_est / 2,
                &receipt,
            ));
        } else {
            let t0 = Instant::now();
            self.flight.record_start()?;
            self.kernels.run_amg_downward_vcycle(
                &self.flight,
                &mut self.gpu_levels,
                &self.level_omegas,
                &self.fine_pin,
                &mut self.coarse_rhs_dev,
                &mut self.coarse_rhs_pin,
            )?;
            self.flight.record_end()?;
            self.flight.synchronize()?;
            let wall_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let gpu_ms = self.flight.elapsed_ms().unwrap_or(0.0);
            let receipt = receipt_from_hip_ms(gpu_ms, wall_us);
            vcycle_hw_ns = vcycle_hw_ns.saturating_add(record_gpu_receipt(
                self.roofline.as_deref(),
                "hip_amg_downward_vcycle",
                self.vcycle_flops_est / 2,
                self.vcycle_bytes_est / 2,
                &receipt,
            ));
        }

        let coarse_rhs = self.coarse_rhs_pin.as_slice::<f32>(self.coarse_n);
        let coarse_x = self.coarse_x_pin.as_mut_slice::<f32>(self.coarse_n);
        coarse_x.fill(0.0);

        if let Err(err) = solve_coarse(num_g, coarse_rhs, coarse_x) {
            return Ok(Err(err));
        }

        if let Some(ref ug) = self.upward_graph {
            let t0 = Instant::now();

            // SAFETY: All captured level & staging buffers are exclusively owned by `self` and
            // synchronized inside `launch_and_sync` before host access.
            let gpu_ms = unsafe { ug.launch_and_sync(&self.flight)? };
            let wall_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let receipt = receipt_from_hip_ms(gpu_ms, wall_us);
            vcycle_hw_ns = vcycle_hw_ns.saturating_add(record_gpu_receipt(
                self.roofline.as_deref(),
                "hip_amg_upward_vcycle",
                self.vcycle_flops_est / 2,
                self.vcycle_bytes_est / 2,
                &receipt,
            ));
        } else {
            let t0 = Instant::now();
            self.flight.record_start()?;
            self.kernels.run_amg_upward_vcycle(
                &self.flight,
                &mut self.gpu_levels,
                &self.level_omegas,
                &self.coarse_x_pin,
                &mut self.coarse_x_dev,
                &mut self.fine_pin,
            )?;
            self.flight.record_end()?;
            self.flight.synchronize()?;
            let wall_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let gpu_ms = self.flight.elapsed_ms().unwrap_or(0.0);
            let receipt = receipt_from_hip_ms(gpu_ms, wall_us);
            vcycle_hw_ns = vcycle_hw_ns.saturating_add(record_gpu_receipt(
                self.roofline.as_deref(),
                "hip_amg_upward_vcycle",
                self.vcycle_flops_est / 2,
                self.vcycle_bytes_est / 2,
                &receipt,
            ));
        }

        self.last_gpu_hardware_ns = vcycle_hw_ns;
        z.copy_from_slice(self.fine_pin.as_slice::<f32>(n0));
        Ok(Ok(()))
    }

    /// Apply one symmetric GPU-accelerated AMG V-cycle, invoking `solve_coarse` on Zen 5 CPU for
    /// the coarse cutoff grid.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn apply(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        solve_coarse: impl FnOnce(usize, &[f32], &mut [f32]),
    ) -> Result<(), HipError> {
        let _ = self.apply_fallible_coarse(r, z, |lvl, rhs, x| {
            solve_coarse(lvl, rhs, x);
            Ok(())
        })?;
        Ok(())
    }
}

/// Hybrid AMD HIP GPU / CPU `FP32` Aggregation AMG preconditioner with transparent CPU
/// [`AmgPreconditioner`] fallback when HIP is unavailable or `CAULDRUN_DISABLE_HIP=1`.
pub struct HipAmgPreconditioner {
    cpu_amg: AmgPreconditioner,
    cpu_scratch: MemBuffer,
    gpu: Option<HipAmgHierarchy>,
    gpu_vcycles_executed: usize,
}

impl HipAmgPreconditioner {
    /// Default minimum level row count routed to HIP GPU.
    pub const DEFAULT_GPU_MIN_LEVEL_NODES: usize = 2048;

    /// Build a [`HipAmgPreconditioner`] with explicit [`AmgOptions`] and GPU cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU AMG setup fails.
    pub fn build_with_options(
        a: CompressedView<'_, f32, u32>,
        options: AmgOptions,
        min_level_nodes: usize,
    ) -> Result<Self, SolveError> {
        let cpu_amg = AmgPreconditioner::build_with_options(a, options)?;
        let cpu_scratch = MemBuffer::new(cpu_amg.cycle_scratch_req(0, Executor::Seq));
        let gpu = Self::try_build_gpu(&cpu_amg, min_level_nodes).ok();
        Ok(Self {
            cpu_amg,
            cpu_scratch,
            gpu,
            gpu_vcycles_executed: 0,
        })
    }

    /// Build a [`HipAmgPreconditioner`] with default [`AmgOptions`] and explicit `min_level_nodes`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU AMG setup fails.
    pub fn build_with_min_level_nodes(
        a: CompressedView<'_, f32, u32>,
        min_level_nodes: usize,
    ) -> Result<Self, SolveError> {
        Self::build_with_options(a, AmgOptions::default(), min_level_nodes)
    }

    /// Build a [`HipAmgPreconditioner`] with default options and [`Self::DEFAULT_GPU_MIN_LEVEL_NODES`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU AMG setup fails.
    pub fn build(a: CompressedView<'_, f32, u32>) -> Result<Self, SolveError> {
        Self::build_with_min_level_nodes(a, Self::DEFAULT_GPU_MIN_LEVEL_NODES)
    }

    /// Return `true` when fine/intermediate levels execute on AMD HIP GPU.
    #[must_use]
    #[inline]
    pub fn is_using_hip(&self) -> bool {
        self.gpu.is_some()
    }

    /// Return `true` when GPU AMG V-cycles replay via pre-captured [`HipGraphExec`] executables.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(HipAmgHierarchy::is_using_hip_graph)
    }

    /// Number of AMG levels executing on the HIP GPU (`0` on CPU fallback).
    #[must_use]
    #[inline]
    pub fn num_gpu_levels(&self) -> usize {
        self.gpu.as_ref().map_or(0, HipAmgHierarchy::num_levels)
    }

    /// Total GPU AMG V-cycles executed by this preconditioner.
    #[must_use]
    #[inline]
    pub fn gpu_vcycles_executed(&self) -> usize {
        self.gpu_vcycles_executed
    }

    /// Hardware GPU elapsed time in nanoseconds from the most recent GPU V-cycle (`0` on CPU
    /// fallback or before first execution).
    #[must_use]
    #[inline]
    pub fn last_gpu_hardware_ns(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, HipAmgHierarchy::last_gpu_hardware_ns)
    }

    /// Attach or detach a [`RooflineRecorder`] for GPU V-cycle roofline telemetry.
    #[inline]
    pub fn set_roofline_recorder(&mut self, recorder: Option<Arc<RooflineRecorder>>) {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_roofline_recorder(recorder);
        }
    }

    /// Operator dimension `n`.
    #[must_use]
    #[inline]
    pub fn dim(&self) -> usize {
        self.cpu_amg.dim()
    }

    fn try_build_gpu(
        cpu_amg: &AmgPreconditioner,
        min_level_nodes: usize,
    ) -> Result<HipAmgHierarchy, HipError> {
        let levels = cpu_amg
            .levels()
            .iter()
            .take_while(|lvl| lvl.matrix.nrows() >= min_level_nodes)
            .map(|lvl| HipAmgLevel {
                row_ptr: lvl.matrix.pattern().ptrs(),
                col_idx: lvl.matrix.pattern().indices(),
                values: lvl.matrix.values(),
                inv_diag: &lvl.inv_diag,
                agg_of: &lvl.agg_of,
                n_coarse: lvl.n_coarse,
            });
        HipAmgHierarchy::upload(levels)
    }

    /// Apply one symmetric `FP32` AMG V-cycle `z = B^{-1} r`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::Cancelled`].
    pub fn try_apply(&mut self, r: &[f32], z: &mut [f32]) -> Result<(), SolveError> {
        self.try_apply_with_executor(r, z, Executor::Seq)
    }

    fn try_apply_with_executor(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.cpu_amg.dim();
        if r.len() != n || z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (if r.len() != n { r.len() } else { z.len() }, 1),
            });
        }
        if let Some(gpu) = &mut self.gpu {
            match gpu.apply_fallible_coarse(r, z, |level, rhs, x| {
                exec.check_cancelled()?;
                self.cpu_amg
                    .solve_from_level(level, rhs, x, (exec, &mut self.cpu_scratch))?;
                exec.check_cancelled().map_err(Into::into)
            }) {
                Ok(Ok(())) => {
                    self.gpu_vcycles_executed += 1;
                    return Ok(());
                }
                Ok(Err(SolveError::Cancelled)) => return Err(SolveError::Cancelled),
                Ok(Err(_)) | Err(_) => {}
            }
        }
        exec.check_cancelled()?;
        self.cpu_amg
            .apply_slices(r, z, (exec, &mut self.cpu_scratch))
    }

    /// Wrap this preconditioner for use with `gemmstone-krylov` [`Preconditioner<f32>`].
    pub fn as_preconditioner(&mut self) -> HipAmgAdapter<'_> {
        HipAmgAdapter {
            n: self.dim(),
            amg: RefCell::new(self),
        }
    }
}

/// Adapter implementing [`Preconditioner<f32>`] around a mutable [`HipAmgPreconditioner`].
pub struct HipAmgAdapter<'a> {
    amg: RefCell<&'a mut HipAmgPreconditioner>,
    n: usize,
}

impl Preconditioner<f32> for HipAmgAdapter<'_> {
    fn dim(&self) -> usize {
        self.n
    }
    fn apply_scratch_req(&self, _: Executor<'_>) -> StackReq {
        StackReq::new::<f32>(self.n).array(2)
    }
    fn apply(
        &self,
        r: VectorView<'_, f32>,
        mut z: VectorViewMut<'_, f32>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        if r.len() != self.n || z.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (r.len(), 1),
            });
        }
        let mut amg = self
            .amg
            .try_borrow_mut()
            .map_err(|_| SolveError::UnsupportedOperation)?;
        if let (Some(rs), Some(zs)) = (r.as_slice(), z.as_mut_slice()) {
            return amg.try_apply_with_executor(rs, zs, exec);
        }
        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (input, stack) = stack.make_with::<f32>(self.n, |i| r[i]);
        let (mut output, _) = stack.make_with::<f32>(self.n, |_| 0.0);
        amg.try_apply_with_executor(&input, &mut output, exec)?;
        z.copy_from(VectorView::from_slice(&output))?;
        Ok(())
    }
}

struct HipAmgState<'a, I: SparseIndex> {
    mat: CompressedView<'a, f64, I>,
    inv_sqrt: Vec<f64>,
    amg: HipAmgPreconditioner,
    workspace: MixedPcgWorkspace,
    options: SpdSolverOptions,
}

enum HipSpdBackend<'a, I: SparseIndex> {
    Cpu(Box<SpdSolver<'a, I>>),
    HipAmg(Box<HipAmgState<'a, I>>),
}

/// Unified sparse SPD solver routing large systems (`n >= hip_min_rows`) onto AMD HIP GPU
/// [`HipAmgPreconditioner`] + Zen 5 `FP64` [`MixedPcgWorkspace`], with transparent CPU
/// [`SpdSolver`] fallback below cutoff or when `CAULDRUN_DISABLE_HIP=1`.
pub struct HipSpdSolver<'a, I: SparseIndex = usize> {
    dim: usize,
    backend: HipSpdBackend<'a, I>,
}

impl<I: SparseIndex> std::fmt::Debug for HipSpdSolver<'_, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipSpdSolver")
            .field("dim", &self.dim)
            .field("method", &self.method())
            .field("used_hip", &self.used_hip())
            .finish()
    }
}

impl<'a, I: SparseIndex> HipSpdSolver<'a, I> {
    /// Default minimum row count routed to AMD HIP GPU AMG.
    pub const DEFAULT_HIP_MIN_ROWS: usize = 32_768;

    /// Prepare a solver using [`Self::DEFAULT_HIP_MIN_ROWS`] as the HIP dispatch cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `mat` is non-square, options are invalid, or setup fails.
    pub fn prepare(
        mat: CompressedView<'a, f64, I>,
        options: SpdSolverOptions,
    ) -> Result<Self, SolveError> {
        Self::prepare_with_hip_cutoff(mat, options, Self::DEFAULT_HIP_MIN_ROWS)
    }

    /// Prepare a solver with an explicit `hip_min_rows` GPU cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `mat` is non-square, options are invalid, or setup fails.
    pub fn prepare_with_hip_cutoff(
        mat: CompressedView<'a, f64, I>,
        options: SpdSolverOptions,
        hip_min_rows: usize,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let dim = mat.nrows();
        let wants_hip = match options.method {
            SpdMethod::Auto => dim > options.direct_max_dim && dim >= hip_min_rows,
            SpdMethod::MixedPcgAmg => dim >= hip_min_rows,
            SpdMethod::Cholesky | SpdMethod::CgIc0 | SpdMethod::MixedPcgIc0 => false,
        } && dim > 0
            && !hip_disabled_by_env()
            && HipContext::is_available();

        if wants_hip {
            let (csr32, inv_sqrt) = equilibrate_spd_fp32(mat)?;
            let level_cutoff =
                HipAmgPreconditioner::DEFAULT_GPU_MIN_LEVEL_NODES.min(hip_min_rows.max(1));
            let amg = HipAmgPreconditioner::build_with_options(
                csr32.as_view(),
                options.amg,
                level_cutoff,
            )?;
            return Ok(Self {
                dim,
                backend: HipSpdBackend::HipAmg(Box::new(HipAmgState {
                    mat,
                    inv_sqrt,
                    amg,
                    workspace: MixedPcgWorkspace::default(),
                    options,
                })),
            });
        }

        Ok(Self {
            dim,
            backend: HipSpdBackend::Cpu(Box::new(SpdSolver::prepare(mat, options)?)),
        })
    }

    /// System dimension `n`.
    #[must_use]
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Concrete SPD method bound to this solver.
    #[must_use]
    #[inline]
    pub fn method(&self) -> SpdMethod {
        match &self.backend {
            HipSpdBackend::Cpu(cpu) => cpu.method(),
            HipSpdBackend::HipAmg(_) => SpdMethod::MixedPcgAmg,
        }
    }

    /// Return `true` when the active AMG hierarchy runs fine/intermediate levels on HIP GPU.
    #[must_use]
    #[inline]
    pub fn used_hip(&self) -> bool {
        matches!(&self.backend, HipSpdBackend::HipAmg(state) if state.amg.is_using_hip())
    }

    /// Return `true` when the active GPU AMG hierarchy replays via pre-captured [`HipGraphExec`].
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        matches!(&self.backend, HipSpdBackend::HipAmg(state) if state.amg.is_using_hip_graph())
    }

    /// Number of AMG levels executing on the HIP GPU (`0` for CPU fallback).
    #[must_use]
    #[inline]
    pub fn num_gpu_levels(&self) -> usize {
        match &self.backend {
            HipSpdBackend::Cpu(_) => 0,
            HipSpdBackend::HipAmg(state) => state.amg.num_gpu_levels(),
        }
    }

    /// Total GPU AMG V-cycles executed across solves on this instance.
    #[must_use]
    #[inline]
    pub fn gpu_vcycles_executed(&self) -> usize {
        match &self.backend {
            HipSpdBackend::Cpu(_) => 0,
            HipSpdBackend::HipAmg(state) => state.amg.gpu_vcycles_executed(),
        }
    }

    /// Solve `A x = rhs` in place using `exec` for Zen 5 CPU parallelism / cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on dimension mismatch, cancellation, or non-convergence.
    pub fn solve_with_executor(
        &mut self,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
    ) -> Result<SpdSolveReport, SolveError> {
        match &mut self.backend {
            HipSpdBackend::Cpu(cpu) => cpu.solve_with_executor(rhs, x, exec),
            HipSpdBackend::HipAmg(state) => {
                let HipAmgState {
                    mat,
                    inv_sqrt,
                    amg,
                    workspace,
                    options,
                } = state.as_mut();
                let mut precond_err: Option<SolveError> = None;
                let outcome = workspace.solve_with_fp32_precond_and_executor(
                    *mat,
                    inv_sqrt,
                    rhs,
                    x,
                    options.iterative,
                    exec,
                    |r32, z32| {
                        if precond_err.is_some() {
                            z32.fill(f32::NAN);
                            return;
                        }
                        if let Err(err) = amg.try_apply_with_executor(r32, z32, exec) {
                            precond_err = Some(err);
                            z32.fill(f32::NAN);
                        }
                    },
                )?;
                if let Some(err) = precond_err {
                    return Err(err);
                }
                Ok(SpdSolveReport {
                    method: SpdMethod::MixedPcgAmg,
                    outcome: Some(outcome),
                })
            }
        }
    }

    /// Solve `A x = rhs` sequentially on host slices.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on dimension mismatch or non-convergence.
    pub fn solve_slices(
        &mut self,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<SpdSolveReport, SolveError> {
        self.solve_with_executor(
            VectorView::from_slice(rhs),
            VectorViewMut::from_slice(x),
            Executor::Seq,
        )
    }

    /// Allocate `x`, solve `A x = rhs`, and return `(x, report)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on dimension mismatch or non-convergence.
    pub fn solve(&mut self, rhs: &[f64]) -> Result<(Vec<f64>, SpdSolveReport), SolveError> {
        if rhs.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (rhs.len(), 1),
            });
        }
        let mut x = vec![0.0_f64; self.dim];
        let report = self.solve_slices(rhs, &mut x)?;
        Ok((x, report))
    }
}
