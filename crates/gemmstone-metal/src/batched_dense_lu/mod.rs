//! Unified-Memory Metal GPU engine for lockstep SoA batched dense `n × n` partial-pivoted
//! LU factorization and multi-RHS solves (`P A = L U`) in real (`Fp32`, ~`48`-bit `DoubleSingle`)
//! and complex (`Complex32`, ~`48`-bit `DoubleSingleComplex`) precisions, paired with CPU
//! `Complex<f64>` iterative refinement polish and transparent CPU fallback when Metal is
//! unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`).
#![deny(unsafe_op_in_unsafe_fn)]

mod cpu;
mod gpu;
mod shaders;

#[cfg(doc)]
use cauldrun_metal::MetalFlight;
use cauldrun_metal::{
    MetalContext, MetalError, MetalPod, SharedMetalArena, SharedMetalBuffer, ds_to_f64, f64_to_ds,
};
use gemmstone_core::{Complex, SolveError};

use crate::batched_harness::{
    AUTO_PIPELINE_CHUNK_SIZE, AUTO_PIPELINE_MIN_BATCH, MODE_FACTOR_AND_SOLVE, MODE_FACTOR_ONLY,
    MODE_SOLVE_ONLY, check_exact_len, checked_batch_rhs_len, validate_chunk_size,
    validate_min_pivot_f64,
};

use cpu::{
    cpu_batched_dense_lu_complex32, cpu_batched_dense_lu_complex64,
    cpu_batched_dense_lu_complex64_with_berr, cpu_batched_dense_lu_f32, cpu_batched_dense_lu_f64,
    cpu_batched_dense_lu_f64_refined,
};
use gpu::UploadedDenseGpu;
use shaders::batched_dense_lu_pipelines;

/// `#[repr(C, align(8))]` single-precision complex POD matching MSL `float2` (`x = re`, `y = im`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex32Pod {
    /// Real component (`x` in MSL `float2`).
    pub re: f32,
    /// Imaginary component (`y` in MSL `float2`).
    pub im: f32,
}

const _: () = {
    assert!(std::mem::size_of::<Complex32Pod>() == 8);
    assert!(std::mem::align_of::<Complex32Pod>() == 8);
    assert!(std::mem::offset_of!(Complex32Pod, re) == 0);
    assert!(std::mem::offset_of!(Complex32Pod, im) == 4);
};

// SAFETY: `Complex32Pod` is `#[repr(C, align(8))]` containing two contiguous `f32` fields
// totaling 8 bytes with zero padding; every bit pattern is valid.
unsafe impl MetalPod for Complex32Pod {}

impl Complex32Pod {
    /// Construct a `Complex32Pod` from real and imaginary `f32` components.
    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    /// Convert from [`Complex<f32>`].
    #[inline]
    pub const fn from_complex32(z: Complex<f32>) -> Self {
        Self { re: z.re, im: z.im }
    }

    /// Convert into [`Complex<f32>`].
    #[inline]
    pub const fn to_complex32(self) -> Complex<f32> {
        Complex::new(self.re, self.im)
    }

    /// Round a [`Complex<f64>`] down to single-precision [`Complex32Pod`].
    #[inline]
    pub fn from_complex64(z: Complex<f64>) -> Self {
        Self {
            re: z.re as f32,
            im: z.im as f32,
        }
    }

    /// Widen back to [`Complex<f64>`].
    #[inline]
    pub fn to_complex64(self) -> Complex<f64> {
        Complex::new(f64::from(self.re), f64::from(self.im))
    }
}

impl From<Complex<f32>> for Complex32Pod {
    #[inline]
    fn from(z: Complex<f32>) -> Self {
        Self::from_complex32(z)
    }
}

impl From<Complex32Pod> for Complex<f32> {
    #[inline]
    fn from(z: Complex32Pod) -> Self {
        z.to_complex32()
    }
}

/// `#[repr(C, align(8))]` ~`48`-bit double-single complex POD matching MSL
/// `struct ds_complex2 { ds_float2 re; ds_float2 im; }`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DsComplex2 {
    /// High/low `[hi, lo]` double-single pair for the real component.
    pub re: [f32; 2],
    /// High/low `[hi, lo]` double-single pair for the imaginary component.
    pub im: [f32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<DsComplex2>() == 16);
    assert!(std::mem::align_of::<DsComplex2>() == 8);
    assert!(std::mem::offset_of!(DsComplex2, re) == 0);
    assert!(std::mem::offset_of!(DsComplex2, im) == 8);
};

// SAFETY: `DsComplex2` is `#[repr(C, align(8))]` composed of four contiguous `f32` words
// (`re[0..2]`, `im[0..2]`) totaling 16 bytes with zero padding; every bit pattern is valid.
unsafe impl MetalPod for DsComplex2 {}

impl DsComplex2 {
    /// Construct a `DsComplex2` from double-single `[hi, lo]` real and imaginary pairs.
    #[inline]
    pub const fn new(re: [f32; 2], im: [f32; 2]) -> Self {
        Self { re, im }
    }

    /// Split a [`Complex<f64>`] into ~`48`-bit double-single real and imaginary pairs.
    #[inline]
    pub fn from_complex64(z: Complex<f64>) -> Self {
        Self {
            re: f64_to_ds(z.re),
            im: f64_to_ds(z.im),
        }
    }

    /// Recombine the double-single real and imaginary pairs back into [`Complex<f64>`].
    #[inline]
    pub fn to_complex64(self) -> Complex<f64> {
        Complex::new(ds_to_f64(self.re), ds_to_f64(self.im))
    }
}

impl From<Complex<f64>> for DsComplex2 {
    #[inline]
    fn from(z: Complex<f64>) -> Self {
        Self::from_complex64(z)
    }
}

impl From<DsComplex2> for Complex<f64> {
    #[inline]
    fn from(z: DsComplex2) -> Self {
        z.to_complex64()
    }
}

/// Uniform dispatch descriptor for batched dense LU kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedDenseLuParams {
    n: u32,
    nrhs: u32,
    batch_size: u32,
    stride: u32,
    min_pivot_f32: f32,
    /// `0` = factor + solve, `1` = factor only, `2` = solve only.
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedDenseLuParams>() == 8 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<BatchedDenseLuParams>() == 4);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, nrhs) == 4);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, batch_size) == 8);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, stride) == 12);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, min_pivot_f32) == 16);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, mode) == 20);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, _pad0) == 24);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, _pad1) == 28);
};
// SAFETY: `BatchedDenseLuParams` is `#[repr(C)]` composed solely of `u32`/`f32` words with explicit padding.
unsafe impl MetalPod for BatchedDenseLuParams {}

#[derive(Clone, Copy)]
struct DenseDispatchConfig {
    n: usize,
    nrhs: usize,
    batch_size: usize,
    stride: usize,
    min_pivot: f32,
    mode: u32,
}

impl DenseDispatchConfig {
    #[inline]
    const fn new(
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Self {
        Self {
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        }
    }

    #[inline]
    const fn with_batch_size(self, batch_size: usize) -> Self {
        Self { batch_size, ..self }
    }

    #[inline]
    const fn to_params(self) -> BatchedDenseLuParams {
        BatchedDenseLuParams {
            n: self.n as u32,
            nrhs: self.nrhs as u32,
            batch_size: self.batch_size as u32,
            stride: self.stride as u32,
            min_pivot_f32: self.min_pivot,
            mode: self.mode,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

struct DenseFourBufs<'a> {
    a: &'a SharedMetalBuffer,
    piv: &'a SharedMetalBuffer,
    rhs: &'a SharedMetalBuffer,
    status: &'a mut SharedMetalBuffer,
}

impl<'a> DenseFourBufs<'a> {
    #[inline]
    fn new(
        a: &'a SharedMetalBuffer,
        piv: &'a SharedMetalBuffer,
        rhs: &'a SharedMetalBuffer,
        status: &'a mut SharedMetalBuffer,
    ) -> Self {
        Self {
            a,
            piv,
            rhs,
            status,
        }
    }
}

struct DenseDsBufs<'a> {
    a_hi: &'a SharedMetalBuffer,
    a_lo: &'a SharedMetalBuffer,
    piv: &'a SharedMetalBuffer,
    rhs_hi: &'a SharedMetalBuffer,
    rhs_lo: &'a SharedMetalBuffer,
    status: &'a mut SharedMetalBuffer,
}

impl<'a> DenseDsBufs<'a> {
    #[inline]
    fn new(
        a_hi: &'a SharedMetalBuffer,
        a_lo: &'a SharedMetalBuffer,
        piv: &'a SharedMetalBuffer,
        rhs_hi: &'a SharedMetalBuffer,
        rhs_lo: &'a SharedMetalBuffer,
        status: &'a mut SharedMetalBuffer,
    ) -> Self {
        Self {
            a_hi,
            a_lo,
            piv,
            rhs_hi,
            rhs_lo,
            status,
        }
    }
}

#[derive(Clone, Copy)]
struct DenseBatchShape {
    n: usize,
    nrhs: usize,
    batch_size: usize,
}

impl DenseBatchShape {
    #[inline]
    const fn new(n: usize, nrhs: usize, batch_size: usize) -> Self {
        Self {
            n,
            nrhs,
            batch_size,
        }
    }
}

struct DenseHostBatch<'a, T> {
    matrices_row_major: &'a [T],
    rhs_col_major: &'a mut [T],
    ok_lanes: &'a mut [bool],
}

impl<'a, T> DenseHostBatch<'a, T> {
    #[inline]
    fn new(
        matrices_row_major: &'a [T],
        rhs_col_major: &'a mut [T],
        ok_lanes: &'a mut [bool],
    ) -> Self {
        Self {
            matrices_row_major,
            rhs_col_major,
            ok_lanes,
        }
    }
}

#[derive(Clone, Copy)]
struct DenseRefinedOpts<P> {
    precision: P,
    min_pivot: f64,
    min_pivot_f32: f32,
}

impl<P> DenseRefinedOpts<P> {
    #[inline]
    const fn new(precision: P, min_pivot: f64, min_pivot_f32: f32) -> Self {
        Self {
            precision,
            min_pivot,
            min_pivot_f32,
        }
    }
}

/// GPU numeric precision selected for real [`MetalBatchedDenseLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedDensePrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, highest throughput).
    Fp32,
    /// Double-single (`float2(hi, lo)`, ~`48`-bit mantissa, `< 1e-12` relative accuracy vs `f64`).
    DoubleSingle,
}

/// GPU numeric precision selected for complex [`MetalBatchedDenseLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedDenseComplexPrecision {
    /// IEEE-754 single-precision complex (`float2(re, im)` with overflow-safe Smith division).
    Complex32,
    /// ~`48`-bit double-single complex (`ds_complex2 { re: ds_float2, im: ds_float2 }`).
    DoubleSingleComplex,
}

/// Execution summary returned by real [`MetalBatchedDenseLu`] batch solve methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedDenseLuReport {
    /// Number of batch lanes whose factorization and solve remained non-singular and finite.
    pub stable_lanes: usize,
    /// `true` if the batch executed on Metal GPU; `false` on CPU fallback.
    pub used_metal: bool,
    /// Precision requested for the batch.
    pub precision: BatchedDensePrecision,
}

/// Execution summary returned by complex [`MetalBatchedDenseLu`] batch solve methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedDenseComplexLuReport {
    /// Number of batch lanes whose factorization and solve remained non-singular and finite.
    pub stable_lanes: usize,
    /// Number of batch lanes polished with CPU `Complex<f64>` iterative refinement.
    pub refined_lanes: usize,
    /// Number of batch lanes solved via CPU `Complex<f64>` LU fallback (due to GPU unavailability
    /// or insufficient GPU precision for an ill-conditioned lane).
    pub fallback_lanes: usize,
    /// `true` if the batch executed its GPU pass on Metal; `false` on full CPU fallback.
    pub used_metal: bool,
    /// Complex precision requested for the batch.
    pub precision: BatchedDenseComplexPrecision,
}

/// Execution and CPU↔GPU overlap telemetry returned by pipelined [`MetalBatchedDenseLu`]
/// solves (`factor_and_solve_pipelined_f64` and `factor_and_solve_pipelined_complex64`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchedDensePipelinedReport {
    /// Total number of batch chunks executed.
    pub chunks_executed: usize,
    /// Total asynchronous [`MetalFlight`] submissions issued to the GPU (`0` on CPU fallback).
    pub gpu_flights_submitted: usize,
    /// Number of chunks whose CPU `FP64`/`Complex<f64>` iterative refinement overlapped with
    /// the next chunk's asynchronous GPU flight.
    pub overlapped_chunks: usize,
    /// Number of non-singular, finite lanes solved across the entire batch.
    pub stable_lanes: usize,
    /// Number of lanes polished with CPU `FP64`/`Complex<f64>` iterative refinement.
    pub refined_lanes: usize,
    /// Number of lanes solved via CPU fallback (GPU unavailability or ill-conditioning).
    pub fallback_lanes: usize,
    /// Maximum normwise backward error observed across all solved lanes and right-hand sides.
    pub max_backward_error: f64,
    /// Total number of singular or non-finite lanes (`ok_lanes[t] == false`).
    pub total_singular_lanes: usize,
    /// `true` if Metal GPU async flights executed; `false` on full CPU fallback.
    pub used_gpu: bool,
}

/// Reusable Unified-Memory Metal GPU / CPU engine for batched dense `n × n` partial-pivoted LU
/// factorization and multi-RHS solves (`P A = L U`).
///
/// Uses lockstep coalesced SoA kernels (`Fp32` and ~48-bit `DoubleSingle`) when Metal is
/// available, and falls back transparently to CPU partial-pivoted LU when Metal is unavailable
/// or disabled via `CAULDRUN_DISABLE_METAL=1`.
pub struct MetalBatchedDenseLu {
    gpu: Option<UploadedDenseGpu>,
}

impl Default for MetalBatchedDenseLu {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MetalBatchedDenseLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBatchedDenseLu")
            .field("using_metal", &self.gpu.is_some())
            .finish()
    }
}

fn validate_host_batch_slices(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    mat_len: usize,
    rhs_len: usize,
    ok_len: usize,
    min_pivot: f64,
) -> Result<(), SolveError> {
    validate_min_pivot_f64(min_pivot)?;

    let expected_mat = batch_size
        .checked_mul(n)
        .and_then(|v| v.checked_mul(n))
        .ok_or(SolveError::OutOfRange)?;
    check_exact_len(mat_len, expected_mat)?;

    let expected_rhs = checked_batch_rhs_len(batch_size, nrhs, n)?;
    check_exact_len(rhs_len, expected_rhs)?;
    check_exact_len(ok_len, batch_size)?;

    Ok(())
}

impl MetalBatchedDenseLu {
    /// Initialize the batched dense LU engine, compiling and caching the Metal MSL pipelines when
    /// Metal is available and otherwise enabling transparent CPU fallback.
    pub fn new() -> Self {
        let gpu = MetalContext::global().and_then(|ctx| {
            batched_dense_lu_pipelines(ctx)
                .ok()
                .map(|pipes| UploadedDenseGpu { ctx, pipes })
        });
        Self { gpu }
    }

    /// Returns `true` when Metal GPU pipelines are active.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Factor `batch_size` `n × n` SoA `f32` matrices in place directly on Unified-Memory GPU
    /// buffers, storing row pivot indices into `piv` and per-lane status (`1`/`0`) into `status`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_f32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared_bytes(4)?;

        self.dispatch_f32_raw(
            DenseFourBufs::new(a, piv, &dummy_rhs, status),
            DenseDispatchConfig::new(n, 0, batch_size, stride, min_pivot, MODE_FACTOR_ONLY),
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA `f32` systems with `nrhs` right-hand sides
    /// each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_f32(
        &self,
        lu: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_f32_raw(
            DenseFourBufs::new(lu, piv, rhs, status),
            DenseDispatchConfig::new(n, nrhs, batch_size, stride, min_pivot, MODE_SOLVE_ONLY),
        )
    }

    /// Factor `batch_size` `n × n` SoA `DoubleSingle` (`float2(hi, lo)`, ~48-bit) matrices in
    /// place directly on Unified-Memory GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_ds(
        &self,
        a_hi: &mut SharedMetalBuffer,
        a_lo: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared_bytes(4)?;

        self.dispatch_ds_raw(
            DenseDsBufs::new(a_hi, a_lo, piv, &dummy_rhs, &dummy_rhs, status),
            DenseDispatchConfig::new(n, 0, batch_size, stride, min_pivot, MODE_FACTOR_ONLY),
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA `DoubleSingle` systems with `nrhs` right-hand
    /// sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_ds(
        &self,
        lu_hi: &SharedMetalBuffer,
        lu_lo: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_ds_raw(
            DenseDsBufs::new(lu_hi, lu_lo, piv, rhs_hi, rhs_lo, status),
            DenseDispatchConfig::new(n, nrhs, batch_size, stride, min_pivot, MODE_SOLVE_ONLY),
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA `f32` systems with `nrhs` right-hand sides each
    /// directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_f32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_f32_raw(
            DenseFourBufs::new(a, piv, rhs, status),
            DenseDispatchConfig::new(
                n,
                nrhs,
                batch_size,
                stride,
                min_pivot,
                MODE_FACTOR_AND_SOLVE,
            ),
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA `DoubleSingle` (`float2(hi, lo)`, ~48-bit)
    /// systems with `nrhs` right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_ds(
        &self,
        a_hi: &mut SharedMetalBuffer,
        a_lo: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_ds_raw(
            DenseDsBufs::new(a_hi, a_lo, piv, rhs_hi, rhs_lo, status),
            DenseDispatchConfig::new(
                n,
                nrhs,
                batch_size,
                stride,
                min_pivot,
                MODE_FACTOR_AND_SOLVE,
            ),
        )
    }

    /// Factor and solve `batch_size` independent `n × n` dense `f32` linear systems with `nrhs`
    /// right-hand sides each (`matrices_row_major` laid out as `batch_size` contiguous `n × n`
    /// row-major blocks; `rhs_col_major` laid out as `batch_size` contiguous `n × nrhs`
    /// column-major blocks, overwritten in place with the solutions).
    ///
    /// Executes on Metal GPU when available and falls back transparently to CPU partial-pivoted LU.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_f32(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f32],
        rhs_col_major: &mut [f32],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot as f64,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseLuReport {
                stable_lanes: batch_size,
                used_metal: self.gpu.is_some(),
                precision: BatchedDensePrecision::Fp32,
            });
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(stable_lanes) = self.run_host_f32(
                arena,
                DenseBatchShape::new(n, nrhs, batch_size),
                DenseHostBatch::new(matrices_row_major, rhs_col_major, ok_lanes),
                min_pivot,
            )
        {
            return Ok(BatchedDenseLuReport {
                stable_lanes,
                used_metal: true,
                precision: BatchedDensePrecision::Fp32,
            });
        }

        // Transparent CPU fallback.
        let stable_lanes = cpu_batched_dense_lu_f32(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );
        Ok(BatchedDenseLuReport {
            stable_lanes,
            used_metal: false,
            precision: BatchedDensePrecision::Fp32,
        })
    }

    /// Factor and solve `batch_size` independent `n × n` dense `f64` linear systems with `nrhs`
    /// right-hand sides each in either `Fp32` or ~`48`-bit `DoubleSingle` (`ds_float2`) GPU
    /// precision, falling back transparently to CPU partial-pivoted LU when Metal is unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_f64(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f64],
        rhs_col_major: &mut [f64],
        precision: BatchedDensePrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseLuReport {
                stable_lanes: batch_size,
                used_metal: self.gpu.is_some(),
                precision,
            });
        }

        if precision == BatchedDensePrecision::Fp32 {
            let a_f32: Vec<f32> = matrices_row_major.iter().map(|&v| v as f32).collect();
            let mut b_f32: Vec<f32> = rhs_col_major.iter().map(|&v| v as f32).collect();
            let report = self.factor_and_solve_f32(
                n,
                nrhs,
                batch_size,
                &a_f32,
                &mut b_f32,
                min_pivot as f32,
                ok_lanes,
            )?;
            let nr = n * nrhs;
            for (t, &ok) in ok_lanes.iter().enumerate().take(batch_size) {
                if ok {
                    for idx in 0..nr {
                        rhs_col_major[t * nr + idx] = b_f32[t * nr + idx] as f64;
                    }
                }
            }
            return Ok(report);
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(stable_lanes) = self.run_host_ds(
                arena,
                DenseBatchShape::new(n, nrhs, batch_size),
                DenseHostBatch::new(matrices_row_major, rhs_col_major, ok_lanes),
                min_pivot as f32,
            )
        {
            return Ok(BatchedDenseLuReport {
                stable_lanes,
                used_metal: true,
                precision: BatchedDensePrecision::DoubleSingle,
            });
        }

        // Transparent CPU fallback in f64.
        let stable_lanes = cpu_batched_dense_lu_f64(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );
        Ok(BatchedDenseLuReport {
            stable_lanes,
            used_metal: false,
            precision: BatchedDensePrecision::DoubleSingle,
        })
    }

    /// Factor `batch_size` `n × n` SoA [`Complex32Pod`] (`float2`) matrices in place directly on
    /// Unified-Memory GPU buffers, storing row pivot indices into `piv` and per-lane status
    /// (`1`/`0`) into `status`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_complex32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<Complex32Pod>(1)?;

        self.dispatch_4buf_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            DenseFourBufs::new(a, piv, &dummy_rhs, status),
            DenseDispatchConfig::new(n, 0, batch_size, stride, min_pivot, MODE_FACTOR_ONLY),
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA [`Complex32Pod`] (`float2`) systems with `nrhs`
    /// right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_complex32(
        &self,
        lu: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_4buf_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            DenseFourBufs::new(lu, piv, rhs, status),
            DenseDispatchConfig::new(n, nrhs, batch_size, stride, min_pivot, MODE_SOLVE_ONLY),
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA [`Complex32Pod`] (`float2`) systems with `nrhs`
    /// right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_complex32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_4buf_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            DenseFourBufs::new(a, piv, rhs, status),
            DenseDispatchConfig::new(
                n,
                nrhs,
                batch_size,
                stride,
                min_pivot,
                MODE_FACTOR_AND_SOLVE,
            ),
        )
    }

    /// Factor `batch_size` `n × n` SoA [`DsComplex2`] (~`48`-bit double-single complex) matrices
    /// in place directly on Unified-Memory GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_dsc(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<DsComplex2>(1)?;

        self.dispatch_4buf_raw(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            DenseFourBufs::new(a, piv, &dummy_rhs, status),
            DenseDispatchConfig::new(n, 0, batch_size, stride, min_pivot, MODE_FACTOR_ONLY),
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA [`DsComplex2`] (~`48`-bit double-single
    /// complex) systems with `nrhs` right-hand sides each directly on Unified-Memory GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_dsc(
        &self,
        lu: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_4buf_raw(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            DenseFourBufs::new(lu, piv, rhs, status),
            DenseDispatchConfig::new(n, nrhs, batch_size, stride, min_pivot, MODE_SOLVE_ONLY),
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA [`DsComplex2`] (~`48`-bit double-single complex)
    /// systems with `nrhs` right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_dsc(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_4buf_raw(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            DenseFourBufs::new(a, piv, rhs, status),
            DenseDispatchConfig::new(
                n,
                nrhs,
                batch_size,
                stride,
                min_pivot,
                MODE_FACTOR_AND_SOLVE,
            ),
        )
    }

    /// Factor and solve `batch_size` independent `n × n` dense `Complex<f32>` linear systems with
    /// `nrhs` right-hand sides each (`matrices_row_major` laid out as `batch_size` contiguous
    /// `n × n` row-major blocks; `rhs_col_major` laid out as `batch_size` contiguous `n × nrhs`
    /// column-major blocks, overwritten in place with the solutions for stable lanes).
    ///
    /// Executes on Metal GPU in `Complex32` (`float2` with overflow-safe Smith division) when
    /// available, falling back transparently to CPU `Complex<f32>` partial-pivoted LU otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_complex32(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f32>],
        rhs_col_major: &mut [Complex<f32>],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            f64::from(min_pivot),
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseComplexLuReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                used_metal: self.gpu.is_some(),
                precision: BatchedDenseComplexPrecision::Complex32,
            });
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(stable_lanes) = self.run_host_complex32(
                arena,
                DenseBatchShape::new(n, nrhs, batch_size),
                DenseHostBatch::new(matrices_row_major, rhs_col_major, ok_lanes),
                min_pivot,
            )
        {
            return Ok(BatchedDenseComplexLuReport {
                stable_lanes,
                refined_lanes: 0,
                fallback_lanes: 0,
                used_metal: true,
                precision: BatchedDenseComplexPrecision::Complex32,
            });
        }

        let stable_lanes = cpu_batched_dense_lu_complex32(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );

        Ok(BatchedDenseComplexLuReport {
            stable_lanes,
            refined_lanes: 0,
            fallback_lanes: stable_lanes,
            used_metal: false,
            precision: BatchedDenseComplexPrecision::Complex32,
        })
    }

    /// Factor and solve `batch_size` independent `n × n` dense `Complex<f64>` linear systems with
    /// `nrhs` right-hand sides each using ~`48`-bit [`BatchedDenseComplexPrecision::DoubleSingleComplex`]
    /// on Metal GPU paired with CPU `Complex<f64>` iterative refinement polish and automatic
    /// per-lane CPU `Complex<f64>` LU fallback.
    ///
    /// `matrices_row_major` holds `batch_size` contiguous `n × n` row-major matrices;
    /// `rhs_col_major` holds `batch_size` contiguous `n × nrhs` column-major RHS blocks and is
    /// overwritten in place with the solutions for all stable lanes (`ok_lanes[t] == true`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, SolveError> {
        self.solve_batch_complex_with_precision(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            BatchedDenseComplexPrecision::DoubleSingleComplex,
            min_pivot,
            ok_lanes,
        )
    }

    /// Factor and solve `batch_size` independent `n × n` dense `Complex<f64>` linear systems with
    /// `nrhs` right-hand sides each in the requested GPU `precision` (`Complex32` or ~`48`-bit
    /// `DoubleSingleComplex`), paired with extended-precision CPU `Complex<f64>` residual
    /// computation, iterative refinement polish, and automatic per-lane CPU `Complex<f64>` LU
    /// fallback for any failed or ill-conditioned lane (or when Metal is unavailable/disabled).
    ///
    /// `matrices_row_major` holds `batch_size` contiguous `n × n` row-major matrices;
    /// `rhs_col_major` holds `batch_size` contiguous `n × nrhs` column-major RHS blocks and is
    /// overwritten in place with the solutions for all stable lanes (`ok_lanes[t] == true`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex_with_precision(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        precision: BatchedDenseComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseComplexLuReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                used_metal: self.gpu.is_some(),
                precision,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
        {
            let shape = DenseBatchShape::new(n, nrhs, batch_size);
            let opts = DenseRefinedOpts::new(precision, min_pivot, min_pivot_f32);

            if batch_size >= AUTO_PIPELINE_MIN_BATCH
                && let Ok(piped) = self.run_pipelined_complex64(
                    arena,
                    shape,
                    AUTO_PIPELINE_CHUNK_SIZE,
                    DenseHostBatch::new(matrices_row_major, rhs_col_major, ok_lanes),
                    opts,
                )
            {
                return Ok(BatchedDenseComplexLuReport {
                    stable_lanes: piped.stable_lanes,
                    refined_lanes: piped.refined_lanes,
                    fallback_lanes: piped.fallback_lanes,
                    used_metal: piped.used_gpu,
                    precision,
                });
            }

            if let Ok(report) = self.run_host_complex64(
                arena,
                shape,
                DenseHostBatch::new(matrices_row_major, rhs_col_major, ok_lanes),
                opts,
            ) {
                return Ok(report);
            }
        }

        let (stable_lanes, refined_lanes) = cpu_batched_dense_lu_complex64(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );

        Ok(BatchedDenseComplexLuReport {
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            used_metal: false,
            precision,
        })
    }

    /// Factor and solve `batch_size` independent `n × n` real `f64` linear systems with `nrhs`
    /// right-hand sides each using double-buffered ping-pong [`MetalFlight`] CPU↔GPU pipelining.
    ///
    /// Splits `batch_size` into chunks of up to `chunk_size` lanes across two disjoint
    /// Unified-Memory GPU slot sets (`slot 0` and `slot 1`) so asynchronous GPU factorization and
    /// triangular solve of chunk `k + 1` executes concurrently in flight while the CPU performs
    /// extended-precision `FP64` residual computation and iterative refinement polish on chunk `k`.
    /// Falls back transparently to chunked CPU `FP64` LU + iterative refinement when Metal is
    /// unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`), reporting `used_gpu == false`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `chunk_size == 0` or `min_pivot` is negative or
    /// non-finite, [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pipelined_f64(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        chunk_size: usize,
        matrices_row_major: &[f64],
        rhs_col_major: &mut [f64],
        precision: BatchedDensePrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDensePipelinedReport, SolveError> {
        validate_chunk_size(chunk_size)?;

        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDensePipelinedReport {
                chunks_executed: 0,
                gpu_flights_submitted: 0,
                overlapped_chunks: 0,
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                max_backward_error: 0.0,
                total_singular_lanes: 0,
                used_gpu: false,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_pipelined_f64(
                arena,
                DenseBatchShape::new(n, nrhs, batch_size),
                chunk_size,
                DenseHostBatch::new(matrices_row_major, rhs_col_major, ok_lanes),
                DenseRefinedOpts::new(precision, min_pivot, min_pivot_f32),
            )
        {
            return Ok(report);
        }

        let num_chunks = batch_size.div_ceil(chunk_size);
        let (stable_lanes, refined_lanes, max_backward_error) = cpu_batched_dense_lu_f64_refined(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );

        Ok(BatchedDensePipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: false,
        })
    }

    /// Factor and solve `batch_size` independent `n × n` dense `Complex<f64>` linear systems with
    /// `nrhs` right-hand sides each using double-buffered ping-pong [`MetalFlight`] CPU↔GPU
    /// pipelining.
    ///
    /// Splits `batch_size` into chunks of up to `chunk_size` lanes across two disjoint
    /// Unified-Memory GPU slot sets (`slot 0` and `slot 1`) so asynchronous GPU `Complex32` or
    /// `DoubleSingleComplex` factorization and solve of chunk `k + 1` executes concurrently in
    /// flight while the CPU performs `Complex<f64>` iterative refinement polish on chunk `k`.
    /// Falls back transparently to chunked CPU `Complex<f64>` LU + iterative refinement when Metal
    /// is unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`), reporting `used_gpu == false`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `chunk_size == 0` or `min_pivot` is negative or
    /// non-finite, [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pipelined_complex64(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        chunk_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        precision: BatchedDenseComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDensePipelinedReport, SolveError> {
        validate_chunk_size(chunk_size)?;

        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDensePipelinedReport {
                chunks_executed: 0,
                gpu_flights_submitted: 0,
                overlapped_chunks: 0,
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                max_backward_error: 0.0,
                total_singular_lanes: 0,
                used_gpu: false,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_pipelined_complex64(
                arena,
                DenseBatchShape::new(n, nrhs, batch_size),
                chunk_size,
                DenseHostBatch::new(matrices_row_major, rhs_col_major, ok_lanes),
                DenseRefinedOpts::new(precision, min_pivot, min_pivot_f32),
            )
        {
            return Ok(report);
        }

        let num_chunks = batch_size.div_ceil(chunk_size);
        let (stable_lanes, refined_lanes, max_backward_error) =
            cpu_batched_dense_lu_complex64_with_berr(
                n,
                nrhs,
                batch_size,
                matrices_row_major,
                rhs_col_major,
                min_pivot,
                ok_lanes,
            );

        Ok(BatchedDensePipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: false,
        })
    }
}
