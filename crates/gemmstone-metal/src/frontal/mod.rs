//! Supernodal frontal BLAS-3 GPU offload (`frontal_gemm`, `frontal_syrk_lower`,
//! `frontal_trsm_right_lower_trans`) and UMA-resident blocked dense frontal factorizations
//! (`potrf_lower_in_place`, `lu_in_place`) over Apple Silicon Unified Memory.
//!
//! Offloads large frontal Schur-complement updates (`N_front >= min_front_dim`, default `512`)
//! onto Apple Silicon Metal compute kernels:
//! - `Fp32`: hardware `simdgroup_float8x8` (`32 × 32 × 32` tiled) GEMM & lower-triangle SYRK
//!   using `simdgroup_load` / `simdgroup_multiply_accumulate` / `simdgroup_store` with padded
//!   threadgroup SRAM (`+4` stride).
//! - `DoubleSingle`: ~`48`-bit `float2(hi, lo)` `4 × 4` register-blocked (`32 × 32 × 16` output
//!   tile per `8 × 8` threadgroup) GEMM & lower-triangle SYRK with `+1` padded threadgroup SRAM.
//!
//! Blocked `potrf_lower_in_place` and `lu_in_place` keep the frontal matrix UMA-resident in a
//! single `SharedMetalBuffer` (uploading once and downloading once, with in-place strided
//! sub-window GPU updates), while keeping small fronts (`N_front < min_front_dim`), diagonal
//! panel factorizations (`nb = 64`), and `CAULDRUN_DISABLE_METAL=1` executions on a cache-friendly
//! CPU `FP64` path.
#![deny(unsafe_op_in_unsafe_fn)]

mod cpu;
mod dispatch;
mod pack;
mod shaders;
pub mod slot_pool;
mod uma;

pub use slot_pool::{MetalCblkSlotPool, MetalCblkSlotStats};

use std::sync::Arc;

#[cfg(doc)]
use cauldrun_metal::SharedMetalBuffer;
use cauldrun_metal::{MetalContext, SharedMetalArena};
use gemmstone_core::{MatrixView, MatrixViewMut, NumericError, SolveError};
#[cfg(feature = "sparse")]
use gemmstone_sparse::{CompressedView, Major, SparseIndex, SymbolicCholesky};

use crate::telemetry::{
    JobPriority, MetalQueueKind, RooflineRecorder, record_gpu_receipt, resolve_queue_kind,
};

use cpu::{
    cpu_gemm_rm, cpu_lu_blocked_from, cpu_potrf_blocked_in_place, cpu_syrk_lower_rm,
    cpu_trsm_right_lower_trans_rm,
};
use pack::{
    pack_lower_row_major, pack_view_row_major, unpack_lower_row_major_to_view,
    unpack_row_major_to_view,
};
use shaders::{FrontalGpuState, frontal_pipelines};
use uma::UmaAttempt;

/// Numeric precision selected for Metal GPU frontal BLAS-3 compute kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MetalFrontalPrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, hardware `simdgroup_float8x8`).
    Fp32,
    /// ~`48`-bit double-single (`float2(hi, lo)`), preserving `< 1e-11` accuracy on `FP64` fronts.
    #[default]
    DoubleSingle,
}

/// Configuration controlling when and how [`MetalFrontalOffload`] offloads frontal BLAS-3
/// operations to Apple Metal GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalFrontalOptions {
    /// Minimum frontal matrix dimension routed to Metal GPU (default `512`).
    ///
    /// Fronts smaller than `min_front_dim` execute transparently on CPU to remain in L1/L2 cache
    /// and avoid Metal command-buffer dispatch overhead.
    pub min_front_dim: usize,
    /// Diagonal panel width `nb` used by blocked frontal Cholesky and LU factorizations
    /// (default `64`, matching `SparseCholesky`'s `MAX_SUPERNODE_WIDTH`).
    pub panel_width: usize,
    /// GPU compute precision (`DoubleSingle` by default, or `Fp32` for maximum throughput).
    pub precision: MetalFrontalPrecision,
    /// Optional explicit Metal queue priority (`None` defers to the ambient scheduler priority).
    pub priority: Option<JobPriority>,
}

impl Default for MetalFrontalOptions {
    fn default() -> Self {
        Self {
            min_front_dim: 512,
            panel_width: 64,
            precision: MetalFrontalPrecision::DoubleSingle,
            priority: None,
        }
    }
}

impl MetalFrontalOptions {
    /// Return a copy with `min_front_dim` updated.
    #[inline]
    pub const fn with_min_front_dim(mut self, min_front_dim: usize) -> Self {
        self.min_front_dim = min_front_dim;
        self
    }

    /// Return a copy with `panel_width` updated.
    #[inline]
    pub const fn with_panel_width(mut self, panel_width: usize) -> Self {
        self.panel_width = panel_width;
        self
    }

    /// Return a copy with `precision` updated.
    #[inline]
    pub const fn with_precision(mut self, precision: MetalFrontalPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Route Metal GPU frontal dispatches onto the dedicated queue for `priority`.
    #[inline]
    pub const fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = Some(priority);
        self
    }

    /// Validate option invariants (`panel_width >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `panel_width == 0`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.panel_width == 0 {
            return Err(SolveError::InvalidOption {
                name: "panel_width",
                requirement: ">= 1",
            });
        }

        Ok(())
    }
}

/// Execution telemetry returned by [`MetalFrontalOffload`] operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalFrontalStats {
    /// Primary frontal dimension processed by the operation.
    pub front_dim: usize,
    /// Number of Metal GPU compute dispatches executed.
    pub gpu_dispatches: usize,
    /// Number of frontal operations or trailing Schur updates executed on the CPU path.
    pub cpu_fallbacks: usize,
    /// `true` if at least one Metal GPU dispatch executed (`gpu_dispatches > 0`).
    pub used_gpu: bool,
    /// Cumulative GPU execution time in microseconds reported by Metal dispatch receipts.
    pub total_gpu_us: u64,
    /// Cumulative hardware GPU execution time in nanoseconds reported by Metal command-buffer
    /// timestamps (`0` on CPU fallback or when hardware timestamps are unavailable).
    pub total_gpu_hardware_ns: u64,
}

/// Reusable Apple Silicon Metal GPU / CPU offload engine for large supernodal frontal BLAS-3
/// operations (`GEMM`, lower `SYRK`, right lower-transpose `TRSM`) and UMA-resident blocked dense
/// frontal Cholesky / LU factorizations.
///
/// Automatically offloads fronts with dimension `>= options.min_front_dim` (default `512`) onto
/// hardware `simdgroup_float8x8` (`Fp32`) or `4 × 4` register-blocked `DoubleSingle` Metal shaders
/// over Unified Memory, and falls back transparently to CPU `FP64` below the cutoff or whenever
/// Metal is unavailable / disabled (`CAULDRUN_DISABLE_METAL=1`).
pub struct MetalFrontalOffload {
    options: MetalFrontalOptions,
    gpu: Option<FrontalGpuState>,
    roofline: Option<Arc<RooflineRecorder>>,
}

impl Default for MetalFrontalOffload {
    fn default() -> Self {
        Self::new(MetalFrontalOptions::default()).expect("default MetalFrontalOptions are valid")
    }
}

impl std::fmt::Debug for MetalFrontalOffload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalFrontalOffload")
            .field("options", &self.options)
            .field("using_metal", &self.gpu.is_some())
            .field("roofline_attached", &self.roofline.is_some())
            .finish()
    }
}

impl MetalFrontalOffload {
    /// Create a [`MetalFrontalOffload`] engine with explicit [`MetalFrontalOptions`].
    ///
    /// Compiles and caches the tiled MSL frontal pipelines when Metal is available, and falls back
    /// cleanly to CPU `FP64` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if [`MetalFrontalOptions::validate`] rejects `options`.
    pub fn new(options: MetalFrontalOptions) -> Result<Self, SolveError> {
        options.validate()?;

        let gpu = MetalContext::global().and_then(|ctx| {
            frontal_pipelines(ctx).ok().map(|pipes| FrontalGpuState {
                ctx,
                pipes,
                arena: SharedMetalArena::new(ctx),
            })
        });

        Ok(Self {
            options,
            gpu,
            roofline: None,
        })
    }

    /// Active frontal offload options.
    #[inline]
    pub const fn options(&self) -> MetalFrontalOptions {
        self.options
    }

    /// Override the Metal queue priority for subsequent GPU dispatches (`None` uses the ambient
    /// scheduler priority).
    #[inline]
    pub fn set_priority(&mut self, priority: Option<JobPriority>) {
        self.options.priority = priority;
    }

    /// Effective [`MetalQueueKind`] selected for GPU dispatches on this offload engine.
    #[inline]
    pub fn queue_kind(&self) -> MetalQueueKind {
        resolve_queue_kind(self.options.priority)
    }

    /// Attach a [`RooflineRecorder`] to record hardware GPU roofline samples for completed
    /// frontal BLAS-3 dispatches.
    #[inline]
    pub fn with_roofline_recorder(mut self, recorder: Arc<RooflineRecorder>) -> Self {
        self.roofline = Some(recorder);
        self
    }

    /// Attach or detach a [`RooflineRecorder`] in place.
    #[inline]
    pub fn set_roofline_recorder(&mut self, recorder: Option<Arc<RooflineRecorder>>) {
        self.roofline = recorder;
    }

    /// Attached [`RooflineRecorder`], if any.
    #[inline]
    pub fn roofline_recorder(&self) -> Option<&Arc<RooflineRecorder>> {
        self.roofline.as_ref()
    }

    #[inline]
    pub(super) const fn elem_bytes(&self) -> u64 {
        match self.options.precision {
            MetalFrontalPrecision::Fp32 => 4,
            MetalFrontalPrecision::DoubleSingle => 8,
        }
    }

    /// Returns `true` when Apple Metal GPU frontal pipelines are active.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Compute `C <- alpha * A * B + beta * C` (`A` is `m × k`, `B` is `k × n`, `C` is `m × n`).
    ///
    /// Dispatches to the `32 × 32` hardware `simdgroup_float8x8` (`Fp32`) or `4 × 4`
    /// register-blocked `DoubleSingle` Metal kernel when `max(m, n) >= options.min_front_dim` and
    /// Metal is active, falling back transparently to CPU `FP64` below the cutoff or when Metal is
    /// disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.ncols() != b.nrows()`, `c.nrows() != a.nrows()`,
    /// or `c.ncols() != b.ncols()`, or [`SolveError::Numeric`] if `alpha`/`beta` is non-finite.
    pub fn frontal_gemm(
        &mut self,
        alpha: f64,
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        let (m, k) = a.shape();
        let (bk, n) = b.shape();

        if k != bk {
            return Err(SolveError::DimensionMismatch {
                expected: (k, n),
                actual: (bk, n),
            });
        }
        if c.shape() != (m, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (m, n),
                actual: c.shape(),
            });
        }
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }

        let front_dim = m.max(n);
        let mut stats = MetalFrontalStats {
            front_dim,
            ..Default::default()
        };

        if m == 0 || n == 0 {
            return Ok(stats);
        }

        if k == 0 {
            for r in 0..m {
                for col in 0..n {
                    let v = c.get_mut(r, col).unwrap();
                    *v = if beta == 0.0 { 0.0 } else { *v * beta };
                }
            }
            stats.cpu_fallbacks = 1;
            return Ok(stats);
        }

        let try_gpu = front_dim >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu
            && let Ok(receipt) =
                self.dispatch_gemm_views_gpu(m, n, k, alpha, a, b, beta, c.reborrow())
        {
            let flops = 2u64
                .saturating_mul(m as u64)
                .saturating_mul(n as u64)
                .saturating_mul(k as u64);
            let bytes = ((m * k + k * n + 2 * m * n) as u64).saturating_mul(self.elem_bytes());
            let core_receipt = record_gpu_receipt(
                self.roofline.as_deref(),
                "metal_frontal_gemm",
                flops,
                bytes,
                receipt,
            );
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = receipt.effective_elapsed_us();
            stats.total_gpu_hardware_ns = core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0);
            return Ok(stats);
        }

        let a_rm = pack_view_row_major(a);
        let b_rm = pack_view_row_major(b);
        let mut c_rm = pack_view_row_major(c.as_view());
        cpu_gemm_rm(m, n, k, alpha, &a_rm, &b_rm, beta, &mut c_rm);
        unpack_row_major_to_view(&c_rm, m, n, c);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Compute the lower-triangle symmetric rank-`k` update `C <- beta * C + alpha * A * A^T`
    /// (`A` is `m × k`, `C` is `m × m`, reading and writing only `row >= col`).
    ///
    /// Dispatches to the half-FLOP `32 × 32` lower-triangle Metal kernel when
    /// `m >= options.min_front_dim` and Metal is active, falling back transparently to CPU `FP64`
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `c` is not square, [`SolveError::DimensionMismatch`]
    /// if `c.nrows() != a.nrows()`, or [`SolveError::Numeric`] if `alpha`/`beta` is non-finite.
    pub fn frontal_syrk_lower(
        &mut self,
        alpha: f64,
        a: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        let (m, k) = a.shape();
        if c.nrows() != c.ncols() {
            return Err(SolveError::NonSquare);
        }
        if c.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, m),
                actual: c.shape(),
            });
        }
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }

        let mut stats = MetalFrontalStats {
            front_dim: m,
            ..Default::default()
        };

        if m == 0 {
            return Ok(stats);
        }

        if k == 0 {
            for r in 0..m {
                for col in 0..=r {
                    let v = c.get_mut(r, col).unwrap();
                    *v = if beta == 0.0 { 0.0 } else { *v * beta };
                }
            }
            stats.cpu_fallbacks = 1;
            return Ok(stats);
        }

        let try_gpu = m >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu
            && let Ok(receipt) =
                self.dispatch_syrk_lower_views_gpu(m, k, alpha, a, beta, c.reborrow())
        {
            let flops = (m as u64)
                .saturating_mul((m + 1) as u64)
                .saturating_mul(k as u64);
            let bytes = ((m * k + m * (m + 1)) as u64).saturating_mul(self.elem_bytes());
            let core_receipt = record_gpu_receipt(
                self.roofline.as_deref(),
                "metal_frontal_syrk_lower",
                flops,
                bytes,
                receipt,
            );
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = receipt.effective_elapsed_us();
            stats.total_gpu_hardware_ns = core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0);
            return Ok(stats);
        }

        let a_rm = pack_view_row_major(a);
        let mut c_rm = pack_lower_row_major(c.as_view());
        cpu_syrk_lower_rm(m, k, alpha, &a_rm, beta, &mut c_rm);
        unpack_lower_row_major_to_view(&c_rm, m, c);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Solve `X * L^T = B` in place (`B <- B * L^{-T}`) where `B` is `m × k` and `L` is `k × k`
    /// lower triangular with non-zero diagonal entries.
    ///
    /// Dispatches to the `16 × 16` tiled Metal kernel when `m >= options.min_front_dim` and Metal
    /// is active, falling back transparently to CPU `FP64` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `l` is not square, [`SolveError::DimensionMismatch`]
    /// if `b.ncols() != l.nrows()`, or [`SolveError::Numeric`] if a diagonal entry of `L` is
    /// zero or non-finite.
    pub fn frontal_trsm_right_lower_trans(
        &mut self,
        l: MatrixView<'_, f64>,
        mut b: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        let (m, k) = b.shape();
        if l.nrows() != l.ncols() {
            return Err(SolveError::NonSquare);
        }
        if l.nrows() != k {
            return Err(SolveError::DimensionMismatch {
                expected: (k, k),
                actual: l.shape(),
            });
        }

        let mut stats = MetalFrontalStats {
            front_dim: m.max(k),
            ..Default::default()
        };

        if m == 0 || k == 0 {
            return Ok(stats);
        }

        for j in 0..k {
            let d = *l.get(j, j).unwrap();
            if !d.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            if d == 0.0 {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: j }));
            }
        }

        let try_gpu = m >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu && let Ok(receipt) = self.dispatch_trsm_views_gpu(m, k, l, b.reborrow()) {
            let flops = (m as u64).saturating_mul(k as u64).saturating_mul(k as u64);
            let bytes = ((k * (k + 1) / 2 + 2 * m * k) as u64).saturating_mul(self.elem_bytes());
            let core_receipt = record_gpu_receipt(
                self.roofline.as_deref(),
                "metal_frontal_trsm",
                flops,
                bytes,
                receipt,
            );
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = receipt.effective_elapsed_us();
            stats.total_gpu_hardware_ns = core_receipt.hardware_gpu_elapsed_ns().unwrap_or(0);
            return Ok(stats);
        }

        let l_rm = pack_view_row_major(l);
        let mut b_rm = pack_view_row_major(b.as_view());
        cpu_trsm_right_lower_trans_rm(m, k, &l_rm, &mut b_rm)?;
        unpack_row_major_to_view(&b_rm, m, k, b);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Blocked lower-triangular Cholesky factorization `A = L L^T` in place on an `n × n`
    /// symmetric positive-definite frontal matrix (reading and overwriting only the lower
    /// triangle `row >= col`).
    ///
    /// When `n >= options.min_front_dim` and Metal is active, uploads the lower triangle **once**
    /// into a UMA-resident [`SharedMetalBuffer`], factors each `nb × nb` (`nb = options.panel_width`)
    /// diagonal block in `FP64` on CPU, dispatches `TRSM` + lower-triangle `SYRK` directly
    /// in-place on sub-windows of the resident buffer while `n - k >= options.min_front_dim`, and
    /// downloads the completed factor **once** (completing any small tail below `min_front_dim`
    /// transparently in `FP64` on CPU).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `front` is not square,
    /// [`SolveError::Numeric`] with [`NumericError::NotPositiveDefinite`] if a diagonal pivot is
    /// `<= 0`, or [`NumericError::NonFinite`] if a non-finite entry is encountered.
    pub fn potrf_lower_in_place(
        &mut self,
        mut front: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        if front.nrows() != front.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = front.nrows();
        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        if n == 0 {
            return Ok(stats);
        }

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        if n >= min_front && n > panel_w && self.gpu.is_some() {
            match self.potrf_lower_uma(n, front.reborrow())? {
                UmaAttempt::Completed(uma_stats) => return Ok(uma_stats),
                UmaAttempt::FallbackToCpu => {}
            }
        }

        let mut work = pack_lower_row_major(front.as_view());
        let cpu_fallbacks = cpu_potrf_blocked_in_place(&mut work, n, panel_w, 0)?;
        stats.cpu_fallbacks = cpu_fallbacks;
        unpack_lower_row_major_to_view(&work, n, front);

        Ok(stats)
    }

    /// Blocked partial-pivoted LU factorization `P A = L U` in place on an `n × n` general dense
    /// frontal matrix.
    ///
    /// Stores the unit lower-triangular factor `L` strictly below the diagonal and upper-triangular
    /// factor `U` on and above the diagonal, recording the sequence of row pivot swaps into `piv`
    /// (`piv[k]` is the row swapped with row `k` at step `k`, so applying swaps `k = 0..n` in
    /// order to `A` yields `P A = L U`).
    ///
    /// When `n >= options.min_front_dim` and Metal is active, uploads the frontal matrix **once**
    /// into a UMA-resident [`SharedMetalBuffer`], factors each `rem × nb` panel and `L_11 U_12 = A_12`
    /// in `FP64` on CPU, applies row swaps directly in UMA memory, dispatches the trailing
    /// `A_22 <- A_22 - L_21 U_12` Schur complement in-place on sub-windows of the resident buffer
    /// while `n - k >= options.min_front_dim`, and reads back **once** (completing any small tail
    /// below `min_front_dim` seamlessly in `FP64` on CPU).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `front` is not square,
    /// [`SolveError::DimensionMismatch`] if `piv.len() != front.nrows()`,
    /// [`SolveError::Numeric`] with [`NumericError::Singular`] on a zero pivot, or
    /// [`NumericError::NonFinite`] if a non-finite entry is encountered.
    pub fn lu_in_place(
        &mut self,
        mut front: MatrixViewMut<'_, f64>,
        piv: &mut [usize],
    ) -> Result<MetalFrontalStats, SolveError> {
        if front.nrows() != front.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = front.nrows();
        if piv.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (piv.len(), 1),
            });
        }

        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        if n == 0 {
            return Ok(stats);
        }

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        if n >= min_front && n > panel_w && self.gpu.is_some() {
            match self.lu_uma(n, front.reborrow(), piv)? {
                UmaAttempt::Completed(uma_stats) => return Ok(uma_stats),
                UmaAttempt::FallbackToCpu => {}
            }
        }

        let mut work = pack_view_row_major(front.as_view());
        let cpu_fallbacks = cpu_lu_blocked_from(&mut work, n, panel_w, 0, piv)?;
        stats.cpu_fallbacks = cpu_fallbacks;
        unpack_row_major_to_view(&work, n, n, front);

        Ok(stats)
    }

    /// Return `true` when `symbolic`'s peak supernodal front dimension meets or exceeds
    /// [`MetalFrontalOptions::min_front_dim`] and Metal GPU offload is active.
    #[cfg(feature = "sparse")]
    #[inline]
    pub fn should_offload_symbolic_cholesky<I: SparseIndex>(
        &self,
        symbolic: &SymbolicCholesky<I>,
    ) -> bool {
        self.is_using_metal()
            && symbolic.memory_telemetry::<f64>().max_front_dim >= self.options.min_front_dim
    }

    /// Gather the dense symmetric frontal submatrix indexed by `front_nodes` from a sparse SPD
    /// matrix `mat` into row-major `front_buf` (`front_nodes.len()²`) and factor its lower
    /// triangle in place via [`Self::potrf_lower_in_place`].
    ///
    /// Useful for offloading large supernodal separator or Schur-complement fronts extracted from
    /// sparse SPD assemblies.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::OutOfRange`] if
    /// any node index in `front_nodes` is `>= mat.nrows()` or `front_nodes.len()²` overflows,
    /// [`SolveError::DimensionMismatch`] if `front_buf.len() != front_nodes.len()²`, or
    /// propagates [`SolveError`] from [`Self::potrf_lower_in_place`].
    #[cfg(feature = "sparse")]
    pub fn assemble_and_factor_sparse_front<I: SparseIndex>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
        front_nodes: &[usize],
        front_buf: &mut [f64],
    ) -> Result<MetalFrontalStats, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n_sparse = mat.nrows();
        let m = front_nodes.len();
        let expected = m.checked_mul(m).ok_or(SolveError::OutOfRange)?;
        if front_buf.len() != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, 1),
                actual: (front_buf.len(), 1),
            });
        }

        let mut local_of = vec![usize::MAX; n_sparse];
        for (local_idx, &node) in front_nodes.iter().enumerate() {
            if node >= n_sparse {
                return Err(SolveError::OutOfRange);
            }
            local_of[node] = local_idx;
        }

        front_buf.fill(0.0);

        match mat.major() {
            Major::Row => {
                for (local_r, &global_r) in front_nodes.iter().enumerate() {
                    let (cols, vals) = mat.lane(global_r);
                    for (&global_c_i, &v) in cols.iter().zip(vals) {
                        let local_c = local_of[global_c_i.to_usize()];
                        if local_c != usize::MAX {
                            let (lo_r, lo_c) = if local_r >= local_c {
                                (local_r, local_c)
                            } else {
                                (local_c, local_r)
                            };
                            front_buf[lo_r * m + lo_c] = v;
                        }
                    }
                }
            }
            Major::Col => {
                for (local_c, &global_c) in front_nodes.iter().enumerate() {
                    let (rows, vals) = mat.lane(global_c);
                    for (&global_r_i, &v) in rows.iter().zip(vals) {
                        let local_r = local_of[global_r_i.to_usize()];
                        if local_r != usize::MAX {
                            let (lo_r, lo_c) = if local_r >= local_c {
                                (local_r, local_c)
                            } else {
                                (local_c, local_r)
                            };
                            front_buf[lo_r * m + lo_c] = v;
                        }
                    }
                }
            }
        }

        let view = MatrixViewMut::from_row_major(front_buf, m, m)?;
        self.potrf_lower_in_place(view)
    }
}
