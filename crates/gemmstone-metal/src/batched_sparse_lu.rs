//! VRAM-resident GPU-batched sparse LU (`KLU`-class) for `1,000+` simultaneous circuits on Apple
//! Silicon Metal GPU with overlapped `MetalFlight` `FP64` refinement polish.
//!
//! [`MetalBatchedSparseLu`] compiles a sparsity pattern's fill-reducing ordering (`Ordering::Amd`,
//! `Ordering::MultilevelNd`, `Ordering::Colamd`, `Ordering::Rcm`, `Ordering::Natural`, etc.),
//! Block Triangular Form (`BTF`) decomposition, and lockstep elimination/triangular-solve schedule
//! (`BatchRefactorTape`) **once** on the host and uploads the entire schedule into persistent
//! Unified-Memory `SharedMetalBuffer` storage.
//!
//! Subsequent Monte Carlo / corner / RF-AC batch sweeps reuse pre-allocated ping-pong
//! `SharedMetalBuffer` arenas (zero per-sweep GPU buffer reallocations up to `max_batch_size`),
//! scattering sparse values, factoring, permuting RHS vectors, and solving directly on GPU in
//! coalesced 32-lane Structure-of-Arrays (`SoA`) layout while overlapping chunk `k + 1`'s
//! asynchronous [`MetalFlight`] with chunk `k`'s `FP64`/`Complex<f64>` componentwise backward-error
//! verification and iterative refinement polish.
//!
//! A two-stage VRAM-resident API (`factor_vram_f64` / `solve_vram_f64` and complex counterparts)
//! retains factored `L`/`U` slots persistently in VRAM so multiple right-hand-side sweeps execute
//! directly against GPU-resident factors without re-uploading or re-factoring the matrices.
//! When Metal is unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`), every entry point falls
//! back transparently to `FP64`/`Complex<f64>` CPU execution.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalFlight, MetalPipeline, MetalPod, MtlSize, SharedMetalBuffer, ds_to_f64,
};
use gemmstone_core::{
    Complex, ConjTrans, Executor, KernelScalar, MemBuffer, SolveError, StackReq, StructureError,
    VectorViewMut,
};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedPattern, CompressedView, Major, NumericLuOptions, Ordering,
    SparseIndex, SparseLu, SymbolicLu, SymbolicLuOptions, TapeFmaOp, TapeTriOp,
};

use crate::batched_dense_lu::{Complex32Pod, DsComplex2};

const MODE_FACTOR_AND_SOLVE: u32 = 0;
const MODE_FACTOR_ONLY: u32 = 1;
const MODE_SOLVE_ONLY: u32 = 2;

const MAX_IR_ITERS: usize = 8;

/// GPU numeric precision selected for [`MetalBatchedSparseLu`] sweeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BatchedSparsePrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, peak GPU throughput).
    Fp32,
    /// ~`48`-bit double-single (`float2(hi, lo)`), matching `f64` to `~1e-13..1e-14` on GPU.
    #[default]
    DoubleSingle,
    /// IEEE-754 single-precision complex (`float2(re, im)` with overflow-safe Smith division).
    Complex32,
    /// ~`48`-bit double-single complex (`ds_complex2 { re: float2, im: float2 }`).
    DoubleSingleComplex,
}

impl BatchedSparsePrecision {
    /// Returns `true` for complex precisions (`Complex32` or `DoubleSingleComplex`).
    #[inline]
    pub const fn is_complex(self) -> bool {
        matches!(self, Self::Complex32 | Self::DoubleSingleComplex)
    }

    /// Returns `true` for real precisions (`Fp32` or `DoubleSingle`).
    #[inline]
    pub const fn is_real(self) -> bool {
        !self.is_complex()
    }

    /// Normalize precision into the real or complex domain while preserving single vs double-single.
    #[inline]
    pub const fn for_domain(self, is_complex: bool) -> Self {
        match (self, is_complex) {
            (Self::Fp32 | Self::Complex32, false) => Self::Fp32,
            (Self::DoubleSingle | Self::DoubleSingleComplex, false) => Self::DoubleSingle,
            (Self::Fp32 | Self::Complex32, true) => Self::Complex32,
            (Self::DoubleSingle | Self::DoubleSingleComplex, true) => Self::DoubleSingleComplex,
        }
    }

    #[inline]
    const fn to_ds_domain(self) -> Self {
        if self.is_complex() {
            Self::DoubleSingleComplex
        } else {
            Self::DoubleSingle
        }
    }

    #[inline]
    const fn elem_size(self) -> usize {
        match self {
            Self::Fp32 => std::mem::size_of::<f32>(),
            Self::DoubleSingle => std::mem::size_of::<DsFloat2Pod>(),
            Self::Complex32 => std::mem::size_of::<Complex32Pod>(),
            Self::DoubleSingleComplex => std::mem::size_of::<DsComplex2>(),
        }
    }
}

/// Configuration for [`MetalBatchedSparseLu`] symbolic setup, VRAM pre-allocation, and
/// overlapped CPU `FP64` refinement polish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchedSparseLuOptions {
    /// Fill-reducing ordering applied to each BTF diagonal block (default [`Ordering::Amd`]).
    ///
    /// Supports [`Ordering::Amd`], [`Ordering::MultilevelNd`], [`Ordering::Colamd`],
    /// [`Ordering::Rcm`], [`Ordering::NestedDissection`], [`Ordering::Markowitz`], and
    /// [`Ordering::Natural`].
    pub ordering: Ordering,
    /// Compute Block Triangular Form (`BTF`) decomposition prior to ordering (default `true`).
    pub use_btf: bool,
    /// GPU compute precision (default [`BatchedSparsePrecision::DoubleSingle`] for real and
    /// [`BatchedSparsePrecision::DoubleSingleComplex`] for complex).
    pub precision: BatchedSparsePrecision,
    /// Absolute pivot magnitude floor below which a lane is flagged singular/unstable
    /// (default `1e-12`).
    pub min_pivot_abs: f64,
    /// Enable overlapped `MetalFlight` CPU `FP64`/`Complex<f64>` residual verification and
    /// iterative refinement polish to `<= target_berr` (default `true`).
    pub polish_fp64: bool,
    /// Target componentwise backward error enforced by CPU `FP64`/`Complex<f64>` polish
    /// (default `1e-12`).
    pub target_berr: f64,
    /// Lanes per ping-pong chunk for double-buffered [`MetalFlight`] CPU↔GPU pipelining when
    /// `batch_size > chunk_size` (default `256`).
    pub chunk_size: usize,
    /// Pre-allocated VRAM batch capacity (default `1024`) for zero-reallocation Monte Carlo
    /// sweeps and VRAM-resident `factor_vram`/`solve_vram` calls.
    pub max_batch_size: usize,
    /// Pre-allocated right-hand-side capacity per circuit (default `1`).
    pub max_nrhs: usize,
}

impl Default for BatchedSparseLuOptions {
    fn default() -> Self {
        Self::default_real()
    }
}

impl BatchedSparseLuOptions {
    /// Default options for real `f64` batched sparse LU (`DoubleSingle`, `Ordering::Amd`, `BTF`,
    /// `polish_fp64 = true`, `chunk_size = 256`, `max_batch_size = 1024`).
    #[inline]
    pub const fn default_real() -> Self {
        Self {
            ordering: Ordering::Amd,
            use_btf: true,
            precision: BatchedSparsePrecision::DoubleSingle,
            min_pivot_abs: 1e-12,
            polish_fp64: true,
            target_berr: 1e-12,
            chunk_size: 256,
            max_batch_size: 1024,
            max_nrhs: 1,
        }
    }

    /// Default options for complex `Complex<f64>` RF/AC sweeps (`DoubleSingleComplex`).
    #[inline]
    pub const fn default_complex() -> Self {
        Self {
            precision: BatchedSparsePrecision::DoubleSingleComplex,
            ..Self::default_real()
        }
    }

    /// Select the fill-reducing ordering applied within each BTF block.
    #[inline]
    pub const fn with_ordering(mut self, ordering: Ordering) -> Self {
        self.ordering = ordering;
        self
    }

    /// Enable or disable Block Triangular Form (`BTF`) decomposition.
    #[inline]
    pub const fn with_use_btf(mut self, use_btf: bool) -> Self {
        self.use_btf = use_btf;
        self
    }

    /// Select the GPU compute precision.
    #[inline]
    pub const fn with_precision(mut self, precision: BatchedSparsePrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Set the minimum absolute pivot threshold (`>= 0.0`, finite).
    #[inline]
    pub const fn with_min_pivot_abs(mut self, min_pivot_abs: f64) -> Self {
        self.min_pivot_abs = min_pivot_abs;
        self
    }

    /// Enable or disable overlapped CPU `FP64`/`Complex<f64>` iterative refinement polish.
    #[inline]
    pub const fn with_polish_fp64(mut self, polish_fp64: bool) -> Self {
        self.polish_fp64 = polish_fp64;
        self
    }

    /// Set the target componentwise backward error (`> 0.0`, finite).
    #[inline]
    pub const fn with_target_berr(mut self, target_berr: f64) -> Self {
        self.target_berr = target_berr;
        self
    }

    /// Set the ping-pong chunk size (`>= 1`) for overlapped [`MetalFlight`] pipelining.
    #[inline]
    pub const fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    /// Set the pre-allocated VRAM batch capacity (`>= 1`).
    #[inline]
    pub const fn with_max_batch_size(mut self, max_batch_size: usize) -> Self {
        self.max_batch_size = max_batch_size;
        self
    }

    /// Set the pre-allocated right-hand-side capacity per circuit (`>= 1`).
    #[inline]
    pub const fn with_max_nrhs(mut self, max_nrhs: usize) -> Self {
        self.max_nrhs = max_nrhs;
        self
    }

    /// Validate all option invariants before symbolic analysis or VRAM allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot_abs` is negative, non-finite, or
    /// overflows `f32`, `target_berr` is non-positive or non-finite, or `chunk_size`,
    /// `max_batch_size`, or `max_nrhs` is zero.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.min_pivot_abs.is_finite()
            || self.min_pivot_abs < 0.0
            || !(self.min_pivot_abs as f32).is_finite()
        {
            return Err(SolveError::InvalidOption {
                name: "min_pivot_abs",
                requirement: "finite, nonnegative, and representable in f32",
            });
        }

        if !self.target_berr.is_finite() || self.target_berr <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "target_berr",
                requirement: "finite and strictly positive",
            });
        }

        if self.chunk_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "chunk_size",
                requirement: ">= 1",
            });
        }

        if self.max_batch_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_batch_size",
                requirement: ">= 1",
            });
        }

        if self.max_nrhs == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_nrhs",
                requirement: ">= 1",
            });
        }

        Ok(())
    }
}

/// Execution, accuracy, and CPU↔GPU pipeline telemetry returned by [`MetalBatchedSparseLu`]
/// batch factorization and solve methods.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchedSparseLuReport {
    /// Total number of sparse circuits processed in this call.
    pub batch_size: usize,
    /// Number of right-hand sides solved per circuit (`0` for factor-only calls).
    pub nrhs: usize,
    /// Matrix dimension `n` (`n × n`).
    pub dim: usize,
    /// Structural nonzero count of the shared sparsity pattern.
    pub nnz_pattern: usize,
    /// Number of Block Triangular Form (`BTF`) diagonal blocks discovered during symbolic setup.
    pub num_btf_blocks: usize,
    /// Total compacted `L + U` factor slots per circuit in the compiled schedule.
    pub num_factor_slots: usize,
    /// Number of asynchronous [`MetalFlight`] submissions issued to Metal GPU (`0` on CPU fallback).
    pub gpu_flights_submitted: usize,
    /// Number of chunks whose CPU `FP64`/`Complex<f64>` verification/polish overlapped with
    /// the next chunk's in-flight GPU execution.
    pub overlapped_chunks: usize,
    /// Number of non-singular circuits that converged cleanly.
    pub converged_lanes: usize,
    /// Number of circuits that received at least one CPU `FP64`/`Complex<f64>` iterative
    /// refinement correction step.
    pub polished_lanes: usize,
    /// Number of converged circuits solved via CPU `FP64`/`Complex<f64>` fallback (either due to
    /// Metal unavailability/disablement or per-lane pivot/conditioning rescue).
    pub fallback_lanes: usize,
    /// Sorted list of zero-based circuit indices that failed due to singularity or pivot floor.
    pub singular_lanes: Vec<usize>,
    /// Maximum componentwise backward error observed across all converged circuits and RHS columns.
    pub max_backward_error: f64,
    /// `true` if the batch executed on Apple Metal GPU; `false` on CPU fallback.
    pub used_gpu: bool,
    /// Cumulative GPU execution time in microseconds reported by Metal completion receipts.
    pub total_gpu_us: u64,
}

/// `#[repr(C, align(8))]` pair of `u32` slot indices matching MSL `uint2`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU32Pair {
    x: u32,
    y: u32,
}

/// `#[repr(C, align(4))]` pair of `u16` indices matching MSL `ushort2`.
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU16Pair {
    x: u16,
    y: u16,
}

/// `#[repr(C, align(8))]` compact 16-bit FMA slot triple matching MSL `ushort4`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PodU16Quad {
    dst_slot: u16,
    l_slot: u16,
    u_slot: u16,
    _pad: u16,
}

/// `#[repr(C, align(8))]` double-single pair matching MSL `float2(hi, lo)`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DsFloat2Pod {
    hi: f32,
    lo: f32,
}

impl DsFloat2Pod {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        let hi = v as f32;
        let lo = (v - f64::from(hi)) as f32;
        Self { hi, lo }
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        ds_to_f64([self.hi, self.lo])
    }
}

#[inline(always)]
fn dsc_from_c64_fast(z: Complex<f64>) -> DsComplex2 {
    let re_hi = z.re as f32;
    let re_lo = (z.re - f64::from(re_hi)) as f32;
    let im_hi = z.im as f32;
    let im_lo = (z.im - f64::from(im_hi)) as f32;
    DsComplex2::new([re_hi, re_lo], [im_hi, im_lo])
}

/// Uniform dispatch descriptor bound at `[[buffer(14)]]` (cooperative SRAM), `[[buffer(18)]]`
/// (mixed-precision cooperative SRAM with GPU DS IR), or `[[buffer(17)]]` (Doolittle fallback).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedSparseLuParams {
    n: u32,
    nnz: u32,
    num_slots: u32,
    batch_size: u32,
    slot_stride: u32,
    work_stride: u32,
    lane_offset: u32,
    nrhs: u32,
    min_pivot_f32: f32,
    mode: u32,
    write_slots: u32,
    has_val_pos: u32,
    target_berr_f32: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<PodU32Pair>() == 8);
    assert!(std::mem::align_of::<PodU32Pair>() == 8);
    assert!(std::mem::offset_of!(PodU32Pair, x) == 0);
    assert!(std::mem::offset_of!(PodU32Pair, y) == 4);

    assert!(std::mem::size_of::<PodU16Pair>() == 4);
    assert!(std::mem::align_of::<PodU16Pair>() == 4);
    assert!(std::mem::offset_of!(PodU16Pair, x) == 0);
    assert!(std::mem::offset_of!(PodU16Pair, y) == 2);

    assert!(std::mem::size_of::<PodU16Quad>() == 8);
    assert!(std::mem::align_of::<PodU16Quad>() == 8);
    assert!(std::mem::offset_of!(PodU16Quad, dst_slot) == 0);
    assert!(std::mem::offset_of!(PodU16Quad, l_slot) == 2);
    assert!(std::mem::offset_of!(PodU16Quad, u_slot) == 4);
    assert!(std::mem::offset_of!(PodU16Quad, _pad) == 6);

    assert!(std::mem::size_of::<DsFloat2Pod>() == 8);
    assert!(std::mem::align_of::<DsFloat2Pod>() == 8);
    assert!(std::mem::offset_of!(DsFloat2Pod, hi) == 0);
    assert!(std::mem::offset_of!(DsFloat2Pod, lo) == 4);

    assert!(std::mem::size_of::<BatchedSparseLuParams>() == 64);
    assert!(std::mem::align_of::<BatchedSparseLuParams>() == 4);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nnz) == 4);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, num_slots) == 8);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, batch_size) == 12);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, slot_stride) == 16);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, work_stride) == 20);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, lane_offset) == 24);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nrhs) == 28);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, min_pivot_f32) == 32);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, mode) == 36);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, write_slots) == 40);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, has_val_pos) == 44);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, target_berr_f32) == 48);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, _pad0) == 52);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, _pad1) == 56);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, _pad2) == 60);
};

// SAFETY: Every POD struct below is `#[repr(C)]` over initialized integer/`f32` scalars with
// zero uninitialized padding and all bit patterns valid.
unsafe impl MetalPod for PodU32Pair {}
unsafe impl MetalPod for PodU16Pair {}
unsafe impl MetalPod for PodU16Quad {}
unsafe impl MetalPod for DsFloat2Pod {}
unsafe impl MetalPod for BatchedSparseLuParams {}

const BATCHED_SPARSE_LU_MSL_F32_C32: &str = r#"
#include <metal_stdlib>

struct BatchedSparseLuParams {
    uint n;
    uint nnz;
    uint num_slots;
    uint batch_size;
    uint slot_stride;
    uint work_stride;
    uint lane_offset;
    uint nrhs;
    float min_pivot_f32;
    uint mode;
    uint write_slots;
    uint has_val_pos;
    float target_berr_f32;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static_assert(sizeof(ushort2) == 4 && alignof(ushort2) == 4, "ushort2 ABI");
static_assert(sizeof(ushort4) == 8 && alignof(ushort4) == 8, "ushort4 ABI");
static_assert(sizeof(BatchedSparseLuParams) == 64, "BatchedSparseLuParams ABI size");
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8, "uint2 ABI");
static_assert(sizeof(float2) == 8 && alignof(float2) == 8, "float2 complex ABI");

inline bool c32_is_finite(float2 z) {
    return metal::isfinite(z.x) && metal::isfinite(z.y);
}

inline float c32_abs(float2 z) {
    float ax = metal::fabs(z.x);
    float ay = metal::fabs(z.y);
    float hi = metal::fmax(ax, ay);
    float lo = metal::fmin(ax, ay);
    if (hi == 0.0f) {
        return 0.0f;
    }
    float r = lo / hi;
    float mag = hi * metal::sqrt(metal::fma(r, r, 1.0f));
    return metal::isfinite(mag) ? mag : hi;
}

inline float2 c32_mul(float2 a, float2 b) {
    float re = metal::fma(a.x, b.x, -(a.y * b.y));
    float im = metal::fma(a.x, b.y, a.y * b.x);
    return float2(re, im);
}

inline float2 c32_fnma(float2 a, float2 b, float2 c) {
    float tr = metal::fma(-a.x, b.x, c.x);
    float re = metal::fma(a.y, b.y, tr);
    float ti = metal::fma(-a.x, b.y, c.y);
    float im = metal::fma(-a.y, b.x, ti);
    return float2(re, im);
}

inline float2 c32_div(float2 a, float2 b) {
    if (!c32_is_finite(a) || !c32_is_finite(b)) {
        return float2(NAN, NAN);
    }
    float abr = metal::fabs(b.x);
    float abi = metal::fabs(b.y);
    float mb = metal::fmax(abr, abi);
    if (mb == 0.0f) {
        return float2(NAN, NAN);
    }
    float ma = metal::fmax(metal::fabs(a.x), metal::fabs(a.y));
    int shift = 0;
    if (mb > 1.0e35f || mb < 1.0e-35f || ma > 1.0e35f || (ma > 0.0f && ma < 1.0e-35f)) {
        int eb = 0;
        int ea = 0;
        (void)metal::frexp(mb, eb);
        b = float2(metal::ldexp(b.x, -eb), metal::ldexp(b.y, -eb));
        if (ma > 0.0f) {
            (void)metal::frexp(ma, ea);
            a = float2(metal::ldexp(a.x, -ea), metal::ldexp(a.y, -ea));
        }
        shift = ea - eb;
        abr = metal::fabs(b.x);
        abi = metal::fabs(b.y);
    }
    float2 q;
    if (abr >= abi) {
        float r = b.y / b.x;
        float d = metal::fma(b.y, r, b.x);
        q = float2(
            metal::fma(a.y, r, a.x) / d,
            metal::fma(-a.x, r, a.y) / d
        );
    } else {
        float r = b.x / b.y;
        float d = metal::fma(b.x, r, b.y);
        q = float2(
            metal::fma(a.x, r, a.y) / d,
            metal::fma(a.y, r, -a.x) / d
        );
    }
    if (shift != 0) {
        q = float2(metal::ldexp(q.x, shift), metal::ldexp(q.y, shift));
    }
    return q;
}

kernel void batched_sparse_lu_f32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* slot_row_ptr [[buffer(1)]],
    device const uint* slot_col_idx [[buffer(2)]],
    device const uint* diag_slots [[buffer(3)]],
    device const uint* dot_ptr [[buffer(4)]],
    device const uint2* dot_ops [[buffer(5)]],
    device const uint* fwd_ptr [[buffer(6)]],
    device const uint2* fwd_ops [[buffer(7)]],
    device const uint* back_ptr [[buffer(8)]],
    device const uint2* back_ops [[buffer(9)]],
    device const uint* row_perm [[buffer(10)]],
    device const uint* col_perm [[buffer(11)]],
    device const float* vals_in [[buffer(12)]],
    device float* slots [[buffer(13)]],
    device float* rhs_io [[buffer(14)]],
    device float* rhs_work [[buffer(15)]],
    device uint* status_out [[buffer(16)]],
    constant BatchedSparseLuParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint slot_lane = p.lane_offset + tid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[tid] == 0u) {
        return;
    }

    const uint g_tid = tid >> 5u;
    const uint sub_tid = tid & 31u;
    device const float* my_vals = vals_in + (g_tid * p.nnz * 32u) + sub_tid;
    device float* my_slots = slots + ((slot_lane >> 5u) * p.num_slots * 32u) + (slot_lane & 31u);
    device float* my_rhs_io = rhs_io + (g_tid * (p.nrhs * N) * 32u) + sub_tid;
    device float* my_rhs = rhs_work + (g_tid * N * 32u) + sub_tid;

    uint ok = 1u;

    if (p.mode != 2u) {
        // Left-looking row-by-row Doolittle factorization: each slot written ONCE.
        for (uint r = 0u; r < N; ++r) {
            uint row_start = slot_row_ptr[r];
            uint diag_s = diag_slots[r];
            uint row_end = slot_row_ptr[r + 1u];

            for (uint s = row_start; s < diag_s; ++s) {
                uint src = slot_src_idx[s];
                float acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : 0.0f;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = metal::fma(-my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                uint c = slot_col_idx[s];
                my_slots[s * 32u] = acc * my_slots[diag_slots[c] * 32u];
            }

            {
                uint src = slot_src_idx[diag_s];
                float piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : 0.0f;
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = metal::fma(-my_slots[lu.x * 32u], my_slots[lu.y * 32u], piv);
                }
                if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                    ok = 0u;
                    break;
                }
                float inv_piv = 1.0f / piv;
                if (!metal::isfinite(inv_piv)) {
                    ok = 0u;
                    break;
                }
                my_slots[diag_s * 32u] = inv_piv;
            }

            for (uint s = diag_s + 1u; s < row_end; ++s) {
                uint src = slot_src_idx[s];
                float acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : 0.0f;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = metal::fma(-my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                my_slots[s * 32u] = acc;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint io_off = col * N;
            for (uint piv_r = 0u; piv_r < N; ++piv_r) {
                float b = my_rhs_io[(io_off + row_perm[piv_r]) * 32u];
                if (!metal::isfinite(b)) {
                    ok = 0u;
                    break;
                }
                my_rhs[piv_r * 32u] = b;
            }
            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                uint fs = fwd_ptr[r];
                uint fe = fwd_ptr[r + 1u];
                if (fs == fe) {
                    continue;
                }
                float sum = my_rhs[r * 32u];
                for (uint op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    sum = metal::fma(-my_slots[fo.y * 32u], my_rhs[fo.x * 32u], sum);
                }
                my_rhs[r * 32u] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float sum = my_rhs[k * 32u];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    sum = metal::fma(-my_slots[bo.y * 32u], my_rhs[bo.x * 32u], sum);
                }
                float inv_diag = my_slots[diag_slots[k] * 32u];
                float xk = sum * inv_diag;
                if (!metal::isfinite(xk)) {
                    ok = 0u;
                    break;
                }
                my_rhs[k * 32u] = xk;
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = 0u; piv_c < N; ++piv_c) {
                my_rhs_io[(io_off + col_perm[piv_c]) * 32u] = my_rhs[piv_c * 32u];
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_sparse_lu_c32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* slot_row_ptr [[buffer(1)]],
    device const uint* slot_col_idx [[buffer(2)]],
    device const uint* diag_slots [[buffer(3)]],
    device const uint* dot_ptr [[buffer(4)]],
    device const uint2* dot_ops [[buffer(5)]],
    device const uint* fwd_ptr [[buffer(6)]],
    device const uint2* fwd_ops [[buffer(7)]],
    device const uint* back_ptr [[buffer(8)]],
    device const uint2* back_ops [[buffer(9)]],
    device const uint* row_perm [[buffer(10)]],
    device const uint* col_perm [[buffer(11)]],
    device const float2* vals_in [[buffer(12)]],
    device float2* slots [[buffer(13)]],
    device float2* rhs_io [[buffer(14)]],
    device float2* rhs_work [[buffer(15)]],
    device uint* status_out [[buffer(16)]],
    constant BatchedSparseLuParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint slot_lane = p.lane_offset + tid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[tid] == 0u) {
        return;
    }

    const uint g_tid = tid >> 5u;
    const uint sub_tid = tid & 31u;
    device const float2* my_vals = vals_in + (g_tid * p.nnz * 32u) + sub_tid;
    device float2* my_slots = slots + ((slot_lane >> 5u) * p.num_slots * 32u) + (slot_lane & 31u);
    device float2* my_rhs_io = rhs_io + (g_tid * (p.nrhs * N) * 32u) + sub_tid;
    device float2* my_rhs = rhs_work + (g_tid * N * 32u) + sub_tid;

    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint r = 0u; r < N; ++r) {
            uint row_start = slot_row_ptr[r];
            uint diag_s = diag_slots[r];
            uint row_end = slot_row_ptr[r + 1u];

            for (uint s = row_start; s < diag_s; ++s) {
                uint src = slot_src_idx[s];
                float2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = c32_fnma(my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                uint c = slot_col_idx[s];
                float2 q = c32_mul(acc, my_slots[diag_slots[c] * 32u]);
                if (!c32_is_finite(q)) {
                    ok = 0u;
                    break;
                }
                my_slots[s * 32u] = q;
            }
            if (ok == 0u) {
                break;
            }

            {
                uint src = slot_src_idx[diag_s];
                float2 piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = c32_fnma(my_slots[lu.x * 32u], my_slots[lu.y * 32u], piv);
                }
                if (!c32_is_finite(piv)) {
                    ok = 0u;
                    break;
                }
                float piv_abs = c32_abs(piv);
                if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                    ok = 0u;
                    break;
                }
                float2 inv_piv = c32_div(float2(1.0f, 0.0f), piv);
                if (!c32_is_finite(inv_piv)) {
                    ok = 0u;
                    break;
                }
                my_slots[diag_s * 32u] = inv_piv;
            }

            for (uint s = diag_s + 1u; s < row_end; ++s) {
                uint src = slot_src_idx[s];
                float2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = c32_fnma(my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                my_slots[s * 32u] = acc;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint io_off = col * N;
            for (uint piv_r = 0u; piv_r < N; ++piv_r) {
                float2 b = my_rhs_io[(io_off + row_perm[piv_r]) * 32u];
                if (!c32_is_finite(b)) {
                    ok = 0u;
                    break;
                }
                my_rhs[piv_r * 32u] = b;
            }
            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                uint fs = fwd_ptr[r];
                uint fe = fwd_ptr[r + 1u];
                if (fs == fe) {
                    continue;
                }
                float2 sum = my_rhs[r * 32u];
                for (uint op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    sum = c32_fnma(my_slots[fo.y * 32u], my_rhs[fo.x * 32u], sum);
                }
                my_rhs[r * 32u] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 sum = my_rhs[k * 32u];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    sum = c32_fnma(my_slots[bo.y * 32u], my_rhs[bo.x * 32u], sum);
                }
                float2 xk = c32_mul(sum, my_slots[diag_slots[k] * 32u]);
                if (!c32_is_finite(xk)) {
                    ok = 0u;
                    break;
                }
                my_rhs[k * 32u] = xk;
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = 0u; piv_c < N; ++piv_c) {
                my_rhs_io[(io_off + col_perm[piv_c]) * 32u] = my_rhs[piv_c * 32u];
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_sparse_lu_coop_f32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const float* vals_in [[buffer(10)]],
    device float* slots [[buffer(11)]],
    device float* rhs_io [[buffer(12)]],
    device uint* status_out [[buffer(13)]],
    constant BatchedSparseLuParams& p [[buffer(14)]],
    threadgroup float* tg_slots [[threadgroup(0)]],
    threadgroup float* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    uint ok = 1u;

    if (p.mode == 2u) {
        device const float* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        device const float* my_vals = vals_in + cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            float v = (src != 0xFFFFFFFFu) ? my_vals[src] : 0.0f;
            if (!metal::isfinite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float inv_piv = 0.0f;
                uint step_ok = 1u;
                if (lid == 0u) {
                    float piv = tg_slots[d_slot];
                    if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                        step_ok = 0u;
                    } else {
                        inv_piv = 1.0f / piv;
                        if (!metal::isfinite(inv_piv)) {
                            step_ok = 0u;
                        } else {
                            tg_slots[d_slot] = inv_piv;
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        tg_slots[l_slot] *= inv_piv;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = metal::fma(
                            -tg_slots[fop.y],
                            tg_slots[fop.z],
                            tg_slots[fop.x]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                float b = my_io[row_perm[piv_r]];
                if (!metal::isfinite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : 0.0f, 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = metal::fma(-tg_slots[lo.y], yk, tg_rhs[lo.x]);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float xk = 0.0f;
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = tg_rhs[k] * tg_slots[diag_slots[k]];
                    if (!metal::isfinite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_rhs[k] = xk;
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = metal::fma(-tg_slots[uo.y], xk, tg_rhs[uo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint piv_c = lid; piv_c < N; piv_c += 32u) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}

kernel void batched_sparse_lu_coop_c32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const float2* vals_in [[buffer(10)]],
    device float2* slots [[buffer(11)]],
    device float2* rhs_io [[buffer(12)]],
    device uint* status_out [[buffer(13)]],
    constant BatchedSparseLuParams& p [[buffer(14)]],
    threadgroup float2* tg_slots [[threadgroup(0)]],
    threadgroup float2* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    uint ok = 1u;

    if (p.mode == 2u) {
        device const float2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        device const float2* my_vals = vals_in + cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            float2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!c32_is_finite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float2 inv_piv = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    float2 piv = tg_slots[d_slot];
                    if (!c32_is_finite(piv)) {
                        step_ok = 0u;
                    } else {
                        float piv_abs = c32_abs(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            step_ok = 0u;
                        } else {
                            inv_piv = c32_div(float2(1.0f, 0.0f), piv);
                            if (!c32_is_finite(inv_piv)) {
                                step_ok = 0u;
                            } else {
                                tg_slots[d_slot] = inv_piv;
                            }
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    bool div_ok = true;
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        float2 q = c32_mul(tg_slots[l_slot], inv_piv);
                        if (!c32_is_finite(q)) {
                            div_ok = false;
                        }
                        tg_slots[l_slot] = q;
                    }
                    if (!metal::simd_all(div_ok)) {
                        ok = 0u;
                        break;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = c32_fnma(
                            tg_slots[fop.y],
                            tg_slots[fop.z],
                            tg_slots[fop.x]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                float2 b = my_io[row_perm[piv_r]];
                if (!c32_is_finite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float2 yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : float2(0.0f, 0.0f), 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = c32_fnma(tg_slots[lo.y], yk, tg_rhs[lo.x]);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 xk = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = c32_mul(tg_rhs[k], tg_slots[diag_slots[k]]);
                    if (!c32_is_finite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_rhs[k] = xk;
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = c32_fnma(tg_slots[uo.y], xk, tg_rhs[uo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint piv_c = lid; piv_c < N; piv_c += 32u) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}
"#;

const BATCHED_SPARSE_LU_MSL_DS_DSC_BODY: &str = r#"
typedef ds_complex ds_complex2;

struct BatchedSparseLuParams {
    uint n;
    uint nnz;
    uint num_slots;
    uint batch_size;
    uint slot_stride;
    uint work_stride;
    uint lane_offset;
    uint nrhs;
    float min_pivot_f32;
    uint mode;
    uint write_slots;
    uint has_val_pos;
    float target_berr_f32;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static_assert(sizeof(ushort2) == 4 && alignof(ushort2) == 4, "ushort2 ABI");
static_assert(sizeof(ushort4) == 8 && alignof(ushort4) == 8, "ushort4 ABI");
static_assert(sizeof(BatchedSparseLuParams) == 64, "BatchedSparseLuParams ABI size");
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8, "uint2 ABI");
static_assert(sizeof(float2) == 8 && alignof(float2) == 8, "ds_float2 ABI");
static_assert(sizeof(ds_complex2) == 16 && alignof(ds_complex2) == 8, "ds_complex2 ABI");

inline bool ds_is_finite(float2 v) {
    return metal::isfinite(v.x) && metal::isfinite(v.y);
}

inline bool dsc_is_finite(ds_complex2 z) {
    return metal::isfinite(z.re.x) && metal::isfinite(z.re.y)
        && metal::isfinite(z.im.x) && metal::isfinite(z.im.y);
}

inline float dsc_piv_abs(ds_complex2 z) {
    float ax = metal::fabs(z.re.x);
    float ay = metal::fabs(z.im.x);
    float hi = metal::fmax(ax, ay);
    float lo = metal::fmin(ax, ay);
    if (hi == 0.0f) {
        return 0.0f;
    }
    float r = lo / hi;
    float mag = hi * metal::sqrt(metal::fma(r, r, 1.0f));
    return metal::isfinite(mag) ? mag : hi;
}

inline float2 ds_mul_fast(float2 a, float2 b) {
    float p_hi = a.x * b.x;
    float p_lo = metal::fma(a.x, b.x, -p_hi);
    float c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p_lo));
    float r_hi = p_hi + c;
    float r_lo = c - (r_hi - p_hi);
    return float2(r_hi, r_lo);
}

inline float2 ds_sub_fast(float2 a, float2 b) {
    float s = a.x - b.x;
    float bb = s - a.x;
    float e = (a.x - (s - bb)) - (b.x + bb);
    float t = e + (a.y - b.y);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_add_fast(float2 a, float2 b) {
    float s = a.x + b.x;
    float bb = s - a.x;
    float e = (a.x - (s - bb)) + (b.x - bb);
    float t = e + (a.y + b.y);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_fma_fast(float2 dv, float2 lv, float2 uv) {
    float p_hi = lv.x * uv.x;
    float p_lo = metal::fma(lv.x, uv.x, -p_hi);
    float p_c = metal::fma(lv.x, uv.y, metal::fma(lv.y, uv.x, p_lo));
    float s = dv.x + p_hi;
    float bb = s - dv.x;
    float e = (dv.x - (s - bb)) + (p_hi - bb);
    float t = e + (dv.y + p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_fnma_fast(float2 dv, float2 lv, float2 uv) {
    float p_hi = lv.x * uv.x;
    float p_lo = metal::fma(lv.x, uv.x, -p_hi);
    float p_c = metal::fma(lv.x, uv.y, metal::fma(lv.y, uv.x, p_lo));
    float s = dv.x - p_hi;
    float bb = s - dv.x;
    float e = (dv.x - (s - bb)) - (p_hi + bb);
    float t = e + (dv.y - p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_rcp_fast(float2 b) {
    float q1 = 1.0f / b.x;
    float p1_hi = q1 * b.x;
    float p1_lo = metal::fma(q1, b.x, -p1_hi);
    float c1 = metal::fma(q1, b.y, p1_lo);
    float t1_hi = p1_hi + c1;
    float t1_lo = c1 - (t1_hi - p1_hi);
    float2 r1 = ds_sub_fast(float2(1.0f, 0.0f), float2(t1_hi, t1_lo));
    float q2 = r1.x * q1;
    float p2_hi = q2 * b.x;
    float p2_lo = metal::fma(q2, b.x, -p2_hi);
    float c2 = metal::fma(q2, b.y, p2_lo);
    float t2_hi = p2_hi + c2;
    float t2_lo = c2 - (t2_hi - p2_hi);
    float2 r2 = ds_sub_fast(r1, float2(t2_hi, t2_lo));
    float q3 = r2.x * q1;
    float s = q1 + q2;
    float e = q2 - (s - q1);
    return ds_add_fast(float2(s, e), float2(q3, 0.0f));
}

inline ds_complex2 dsc_mul_fast(ds_complex2 a, ds_complex2 b) {
    float2 re = ds_sub_fast(ds_mul_fast(a.re, b.re), ds_mul_fast(a.im, b.im));
    float2 im = ds_add_fast(ds_mul_fast(a.re, b.im), ds_mul_fast(a.im, b.re));
    return dsc_make(re, im);
}

inline ds_complex2 dsc_fnma_fast(ds_complex2 dv, ds_complex2 lv, ds_complex2 uv) {
    float2 re = ds_fma_fast(ds_fnma_fast(dv.re, lv.re, uv.re), lv.im, uv.im);
    float2 im = ds_fnma_fast(ds_fnma_fast(dv.im, lv.re, uv.im), lv.im, uv.re);
    return dsc_make(re, im);
}

inline ds_complex2 dsc_add_fast(ds_complex2 a, ds_complex2 b) {
    return dsc_make(ds_add_fast(a.re, b.re), ds_add_fast(a.im, b.im));
}

inline ds_complex2 dsc_sub_fast(ds_complex2 a, ds_complex2 b) {
    return dsc_make(ds_sub_fast(a.re, b.re), ds_sub_fast(a.im, b.im));
}

inline bool c32_is_finite_ir(float2 z) {
    return metal::isfinite(z.x) && metal::isfinite(z.y);
}

inline float c32_abs_ir(float2 z) {
    float ax = metal::fabs(z.x);
    float ay = metal::fabs(z.y);
    float hi = metal::fmax(ax, ay);
    float lo = metal::fmin(ax, ay);
    if (hi == 0.0f) {
        return 0.0f;
    }
    float r = lo / hi;
    float mag = hi * metal::sqrt(metal::fma(r, r, 1.0f));
    return metal::isfinite(mag) ? mag : hi;
}

inline float2 c32_mul_ir(float2 a, float2 b) {
    float re = metal::fma(a.x, b.x, -(a.y * b.y));
    float im = metal::fma(a.x, b.y, a.y * b.x);
    return float2(re, im);
}

inline float2 c32_fnma_ir(float2 a, float2 b, float2 c) {
    float tr = metal::fma(-a.x, b.x, c.x);
    float re = metal::fma(a.y, b.y, tr);
    float ti = metal::fma(-a.x, b.y, c.y);
    float im = metal::fma(-a.y, b.x, ti);
    return float2(re, im);
}

inline float2 c32_rcp_ir(float2 b) {
    float abr = metal::fabs(b.x);
    float abi = metal::fabs(b.y);
    float mb = metal::fmax(abr, abi);
    if (mb == 0.0f) {
        return float2(NAN, NAN);
    }
    int shift = 0;
    if (mb > 1.0e35f || mb < 1.0e-35f) {
        int eb = 0;
        (void)metal::frexp(mb, eb);
        b = float2(metal::ldexp(b.x, -eb), metal::ldexp(b.y, -eb));
        shift = -eb;
        abr = metal::fabs(b.x);
        abi = metal::fabs(b.y);
    }
    float2 q;
    if (abr >= abi) {
        float r = b.y / b.x;
        float d = metal::fma(b.y, r, b.x);
        q = float2(1.0f / d, -r / d);
    } else {
        float r = b.x / b.y;
        float d = metal::fma(b.x, r, b.y);
        q = float2(r / d, -1.0f / d);
    }
    if (shift != 0) {
        q = float2(metal::ldexp(q.x, shift), metal::ldexp(q.y, shift));
    }
    return q;
}

kernel void batched_sparse_lu_ds(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* slot_row_ptr [[buffer(1)]],
    device const uint* slot_col_idx [[buffer(2)]],
    device const uint* diag_slots [[buffer(3)]],
    device const uint* dot_ptr [[buffer(4)]],
    device const uint2* dot_ops [[buffer(5)]],
    device const uint* fwd_ptr [[buffer(6)]],
    device const uint2* fwd_ops [[buffer(7)]],
    device const uint* back_ptr [[buffer(8)]],
    device const uint2* back_ops [[buffer(9)]],
    device const uint* row_perm [[buffer(10)]],
    device const uint* col_perm [[buffer(11)]],
    device const float2* vals_in [[buffer(12)]],
    device float2* slots [[buffer(13)]],
    device float2* rhs_io [[buffer(14)]],
    device float2* rhs_work [[buffer(15)]],
    device uint* status_out [[buffer(16)]],
    constant BatchedSparseLuParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint slot_lane = p.lane_offset + tid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[tid] == 0u) {
        return;
    }

    const uint g_tid = tid >> 5u;
    const uint sub_tid = tid & 31u;
    device const float2* my_vals = vals_in + (g_tid * p.nnz * 32u) + sub_tid;
    device float2* my_slots = slots + ((slot_lane >> 5u) * p.num_slots * 32u) + (slot_lane & 31u);
    device float2* my_rhs_io = rhs_io + (g_tid * (p.nrhs * N) * 32u) + sub_tid;
    device float2* my_rhs = rhs_work + (g_tid * N * 32u) + sub_tid;

    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint r = 0u; r < N; ++r) {
            uint row_start = slot_row_ptr[r];
            uint diag_s = diag_slots[r];
            uint row_end = slot_row_ptr[r + 1u];

            for (uint s = row_start; s < diag_s; ++s) {
                uint src = slot_src_idx[s];
                float2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = ds_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                uint c = slot_col_idx[s];
                my_slots[s * 32u] = ds_mul_fast(acc, my_slots[diag_slots[c] * 32u]);
            }

            {
                uint src = slot_src_idx[diag_s];
                float2 piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = ds_fnma_fast(piv, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                if (!ds_is_finite(piv) || piv.x == 0.0f || metal::fabs(piv.x) < min_piv) {
                    ok = 0u;
                    break;
                }
                float2 inv_piv = ds_div(float2(1.0f, 0.0f), piv);
                if (!ds_is_finite(inv_piv)) {
                    ok = 0u;
                    break;
                }
                my_slots[diag_s * 32u] = inv_piv;
            }

            for (uint s = diag_s + 1u; s < row_end; ++s) {
                uint src = slot_src_idx[s];
                float2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = ds_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                my_slots[s * 32u] = acc;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint io_off = col * N;
            for (uint piv_r = 0u; piv_r < N; ++piv_r) {
                float2 b = my_rhs_io[(io_off + row_perm[piv_r]) * 32u];
                if (!ds_is_finite(b)) {
                    ok = 0u;
                    break;
                }
                my_rhs[piv_r * 32u] = b;
            }
            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                uint fs = fwd_ptr[r];
                uint fe = fwd_ptr[r + 1u];
                if (fs == fe) {
                    continue;
                }
                float2 sum = my_rhs[r * 32u];
                for (uint op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    sum = ds_fnma_fast(sum, my_slots[fo.y * 32u], my_rhs[fo.x * 32u]);
                }
                my_rhs[r * 32u] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 sum = my_rhs[k * 32u];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    sum = ds_fnma_fast(sum, my_slots[bo.y * 32u], my_rhs[bo.x * 32u]);
                }
                float2 xk = ds_mul_fast(sum, my_slots[diag_slots[k] * 32u]);
                if (!ds_is_finite(xk)) {
                    ok = 0u;
                    break;
                }
                my_rhs[k * 32u] = xk;
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = 0u; piv_c < N; ++piv_c) {
                my_rhs_io[(io_off + col_perm[piv_c]) * 32u] = my_rhs[piv_c * 32u];
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_sparse_lu_dsc(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* slot_row_ptr [[buffer(1)]],
    device const uint* slot_col_idx [[buffer(2)]],
    device const uint* diag_slots [[buffer(3)]],
    device const uint* dot_ptr [[buffer(4)]],
    device const uint2* dot_ops [[buffer(5)]],
    device const uint* fwd_ptr [[buffer(6)]],
    device const uint2* fwd_ops [[buffer(7)]],
    device const uint* back_ptr [[buffer(8)]],
    device const uint2* back_ops [[buffer(9)]],
    device const uint* row_perm [[buffer(10)]],
    device const uint* col_perm [[buffer(11)]],
    device const ds_complex2* vals_in [[buffer(12)]],
    device ds_complex2* slots [[buffer(13)]],
    device ds_complex2* rhs_io [[buffer(14)]],
    device ds_complex2* rhs_work [[buffer(15)]],
    device uint* status_out [[buffer(16)]],
    constant BatchedSparseLuParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint slot_lane = p.lane_offset + tid;
    const float min_piv = p.min_pivot_f32;
    const ds_complex2 zero_z = dsc_make(float2(0.0f, 0.0f), float2(0.0f, 0.0f));

    if (p.mode == 2u && status_out[tid] == 0u) {
        return;
    }

    const uint g_tid = tid >> 5u;
    const uint sub_tid = tid & 31u;
    device const ds_complex2* my_vals = vals_in + (g_tid * p.nnz * 32u) + sub_tid;
    device ds_complex2* my_slots = slots + ((slot_lane >> 5u) * p.num_slots * 32u) + (slot_lane & 31u);
    device ds_complex2* my_rhs_io = rhs_io + (g_tid * (p.nrhs * N) * 32u) + sub_tid;
    device ds_complex2* my_rhs = rhs_work + (g_tid * N * 32u) + sub_tid;

    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint r = 0u; r < N; ++r) {
            uint row_start = slot_row_ptr[r];
            uint diag_s = diag_slots[r];
            uint row_end = slot_row_ptr[r + 1u];

            for (uint s = row_start; s < diag_s; ++s) {
                uint src = slot_src_idx[s];
                ds_complex2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : zero_z;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = dsc_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                uint c = slot_col_idx[s];
                ds_complex2 q = dsc_mul_fast(acc, my_slots[diag_slots[c] * 32u]);
                if (!dsc_is_finite(q)) {
                    ok = 0u;
                    break;
                }
                my_slots[s * 32u] = q;
            }
            if (ok == 0u) {
                break;
            }

            {
                uint src = slot_src_idx[diag_s];
                ds_complex2 piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : zero_z;
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = dsc_fnma_fast(piv, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                if (!dsc_is_finite(piv)) {
                    ok = 0u;
                    break;
                }
                float piv_abs = dsc_piv_abs(piv);
                if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                    ok = 0u;
                    break;
                }
                ds_complex2 inv_piv = dsc_div(dsc_make(float2(1.0f, 0.0f), float2(0.0f, 0.0f)), piv);
                if (!dsc_is_finite(inv_piv)) {
                    ok = 0u;
                    break;
                }
                my_slots[diag_s * 32u] = inv_piv;
            }

            for (uint s = diag_s + 1u; s < row_end; ++s) {
                uint src = slot_src_idx[s];
                ds_complex2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : zero_z;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = dsc_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                my_slots[s * 32u] = acc;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint io_off = col * N;
            for (uint piv_r = 0u; piv_r < N; ++piv_r) {
                ds_complex2 b = my_rhs_io[(io_off + row_perm[piv_r]) * 32u];
                if (!dsc_is_finite(b)) {
                    ok = 0u;
                    break;
                }
                my_rhs[piv_r * 32u] = b;
            }
            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                uint fs = fwd_ptr[r];
                uint fe = fwd_ptr[r + 1u];
                if (fs == fe) {
                    continue;
                }
                ds_complex2 sum = my_rhs[r * 32u];
                for (uint op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    sum = dsc_fnma_fast(sum, my_slots[fo.y * 32u], my_rhs[fo.x * 32u]);
                }
                my_rhs[r * 32u] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                ds_complex2 sum = my_rhs[k * 32u];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    sum = dsc_fnma_fast(sum, my_slots[bo.y * 32u], my_rhs[bo.x * 32u]);
                }
                ds_complex2 xk = dsc_mul_fast(sum, my_slots[diag_slots[k] * 32u]);
                if (!dsc_is_finite(xk)) {
                    ok = 0u;
                    break;
                }
                my_rhs[k * 32u] = xk;
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = 0u; piv_c < N; ++piv_c) {
                my_rhs_io[(io_off + col_perm[piv_c]) * 32u] = my_rhs[piv_c * 32u];
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_sparse_lu_coop_ds(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const float2* vals_in [[buffer(10)]],
    device float2* slots [[buffer(11)]],
    device float2* rhs_io [[buffer(12)]],
    device uint* status_out [[buffer(13)]],
    constant BatchedSparseLuParams& p [[buffer(14)]],
    threadgroup float2* tg_slots [[threadgroup(0)]],
    threadgroup float2* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    uint ok = 1u;

    if (p.mode == 2u) {
        device const float2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        device const float2* my_vals = vals_in + cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            float2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!ds_is_finite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float2 inv_piv = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    float2 piv = tg_slots[d_slot];
                    if (!ds_is_finite(piv) || piv.x == 0.0f || metal::fabs(piv.x) < min_piv) {
                        step_ok = 0u;
                    } else {
                        inv_piv = ds_rcp_fast(piv);
                        if (!ds_is_finite(inv_piv)) {
                            step_ok = 0u;
                        } else {
                            tg_slots[d_slot] = inv_piv;
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        tg_slots[l_slot] = ds_mul_fast(tg_slots[l_slot], inv_piv);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = ds_fnma_fast(
                            tg_slots[fop.x],
                            tg_slots[fop.y],
                            tg_slots[fop.z]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                float2 b = my_io[row_perm[piv_r]];
                if (!ds_is_finite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float2 yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : float2(0.0f, 0.0f), 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = ds_fnma_fast(tg_rhs[lo.x], tg_slots[lo.y], yk);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 xk = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = ds_mul_fast(tg_rhs[k], tg_slots[diag_slots[k]]);
                    if (!ds_is_finite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_rhs[k] = xk;
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = ds_fnma_fast(tg_rhs[uo.x], tg_slots[uo.y], xk);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint piv_c = lid; piv_c < N; piv_c += 32u) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}

kernel void batched_sparse_lu_coop_dsc(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const ds_complex2* vals_in [[buffer(10)]],
    device ds_complex2* slots [[buffer(11)]],
    device ds_complex2* rhs_io [[buffer(12)]],
    device uint* status_out [[buffer(13)]],
    constant BatchedSparseLuParams& p [[buffer(14)]],
    threadgroup ds_complex2* tg_slots [[threadgroup(0)]],
    threadgroup ds_complex2* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;
    const ds_complex2 zero_z = dsc_make(float2(0.0f, 0.0f), float2(0.0f, 0.0f));

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    uint ok = 1u;

    if (p.mode == 2u) {
        device const ds_complex2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        device const ds_complex2* my_vals = vals_in + cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            ds_complex2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : zero_z;
            if (!dsc_is_finite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                ds_complex2 inv_piv = zero_z;
                uint step_ok = 1u;
                if (lid == 0u) {
                    ds_complex2 piv = tg_slots[d_slot];
                    if (!dsc_is_finite(piv)) {
                        step_ok = 0u;
                    } else {
                        float piv_abs = dsc_piv_abs(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            step_ok = 0u;
                        } else {
                            inv_piv = dsc_div(dsc_make(float2(1.0f, 0.0f), float2(0.0f, 0.0f)), piv);
                            if (!dsc_is_finite(inv_piv)) {
                                step_ok = 0u;
                            } else {
                                tg_slots[d_slot] = inv_piv;
                            }
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = dsc_make(
                    metal::simd_broadcast(inv_piv.re, 0u),
                    metal::simd_broadcast(inv_piv.im, 0u)
                );

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    bool div_ok = true;
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        ds_complex2 q = dsc_mul_fast(tg_slots[l_slot], inv_piv);
                        if (!dsc_is_finite(q)) {
                            div_ok = false;
                        }
                        tg_slots[l_slot] = q;
                    }
                    if (!metal::simd_all(div_ok)) {
                        ok = 0u;
                        break;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = dsc_fnma_fast(
                            tg_slots[fop.x],
                            tg_slots[fop.y],
                            tg_slots[fop.z]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device ds_complex2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                ds_complex2 b = my_io[row_perm[piv_r]];
                if (!dsc_is_finite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                ds_complex2 yk_local = (lid == 0u) ? tg_rhs[k] : zero_z;
                ds_complex2 yk = dsc_make(
                    metal::simd_broadcast(yk_local.re, 0u),
                    metal::simd_broadcast(yk_local.im, 0u)
                );
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = dsc_fnma_fast(tg_rhs[lo.x], tg_slots[lo.y], yk);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                ds_complex2 xk = zero_z;
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = dsc_mul_fast(tg_rhs[k], tg_slots[diag_slots[k]]);
                    if (!dsc_is_finite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_rhs[k] = xk;
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = dsc_make(
                        metal::simd_broadcast(xk.re, 0u),
                        metal::simd_broadcast(xk.im, 0u)
                    );
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = dsc_fnma_fast(tg_rhs[uo.x], tg_slots[uo.y], xk);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint piv_c = lid; piv_c < N; piv_c += 32u) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device ds_complex2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}

kernel void batched_sparse_lu_coop_f32_ir(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const uint* inv_row_perm [[buffer(10)]],
    device const uint* csr_row_ptr [[buffer(11)]],
    device const uint* csr_col_idx [[buffer(12)]],
    device const uint* csr_val_pos [[buffer(13)]],
    device const float2* vals_in [[buffer(14)]],
    device float* slots [[buffer(15)]],
    device float2* rhs_io [[buffer(16)]],
    device uint* status_out [[buffer(17)]],
    constant BatchedSparseLuParams& p [[buffer(18)]],
    threadgroup float* tg_slots [[threadgroup(0)]],
    threadgroup float* tg_rhs [[threadgroup(1)]],
    threadgroup float2* tg_x [[threadgroup(2)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    device const float2* my_vals = vals_in + slot_cid * p.nnz;
    uint ok = 1u;
    uint polished = 0u;

    if (p.mode == 2u) {
        device const float* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            float2 v_ds = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!ds_is_finite(v_ds)) {
                local_ok = false;
            }
            tg_slots[s] = v_ds.x;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float inv_piv = 0.0f;
                uint step_ok = 1u;
                if (lid == 0u) {
                    float piv = tg_slots[d_slot];
                    if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                        step_ok = 0u;
                    } else {
                        inv_piv = 1.0f / piv;
                        if (!metal::isfinite(inv_piv)) {
                            step_ok = 0u;
                        } else {
                            tg_slots[d_slot] = inv_piv;
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        tg_slots[l_slot] *= inv_piv;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = metal::fma(
                            -tg_slots[fop.y],
                            tg_slots[fop.z],
                            tg_slots[fop.x]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                float2 b_ds = my_io[row_perm[piv_r]];
                if (!ds_is_finite(b_ds)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b_ds.x;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : 0.0f, 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = metal::fma(-tg_slots[lo.y], yk, tg_rhs[lo.x]);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float xk = 0.0f;
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = tg_rhs[k] * tg_slots[diag_slots[k]];
                    if (!metal::isfinite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_x[col_perm[k]] = float2(xk, 0.0f);
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = metal::fma(-tg_slots[uo.y], xk, tg_rhs[uo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint ir = 0u; ir < 3u; ++ir) {
                float local_max_berr = 0.0f;
                bool ir_ok = true;
                for (uint row = lid; row < N; row += 32u) {
                    float2 bi = my_io[row];
                    float2 ax = float2(0.0f, 0.0f);
                    float m = metal::fabs(bi.x);
                    uint rs = csr_row_ptr[row];
                    uint re = csr_row_ptr[row + 1u];
                    for (uint pos = rs; pos < re; ++pos) {
                        uint c = csr_col_idx[pos];
                        uint vp = (p.has_val_pos != 0u) ? csr_val_pos[pos] : pos;
                        float2 a = my_vals[vp];
                        float2 xj = tg_x[c];
                        ax = ds_fma_fast(ax, a, xj);
                        m = metal::fma(metal::fabs(a.x), metal::fabs(xj.x), m);
                    }
                    float2 ri = ds_sub_fast(bi, ax);
                    if (!ds_is_finite(ri)) {
                        ir_ok = false;
                        tg_rhs[inv_row_perm[row]] = 0.0f;
                    } else {
                        float ra = metal::fabs(ri.x);
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                        tg_rhs[inv_row_perm[row]] = ri.x;
                    }
                }
                if (!metal::simd_all(ir_ok)) {
                    ok = 0u;
                    break;
                }
                float max_berr = metal::simd_max(local_max_berr);
                if (max_berr <= p.target_berr_f32) {
                    break;
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                for (uint k = 0u; k < N; ++k) {
                    uint ds = div_ptr[k];
                    uint de = div_ptr[k + 1u];
                    if (ds == de) {
                        continue;
                    }
                    float yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : 0.0f, 0u);
                    for (uint op = ds + lid; op < de; op += 32u) {
                        ushort2 lo = div_l_ops[op];
                        tg_rhs[lo.x] = metal::fma(-tg_slots[lo.y], yk, tg_rhs[lo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                for (uint step = 0u; step < N; ++step) {
                    uint k = N - 1u - step;
                    float dxk = 0.0f;
                    uint step_ok = 1u;
                    if (lid == 0u) {
                        dxk = tg_rhs[k] * tg_slots[diag_slots[k]];
                        if (!metal::isfinite(dxk)) {
                            step_ok = 0u;
                        } else {
                            uint oc = col_perm[k];
                            tg_x[oc] = ds_add_fast(tg_x[oc], float2(dxk, 0.0f));
                        }
                    }
                    step_ok = metal::simd_broadcast(step_ok, 0u);
                    if (step_ok == 0u) {
                        ok = 0u;
                        break;
                    }
                    uint us = u_col_ptr[step];
                    uint ue = u_col_ptr[step + 1u];
                    if (us < ue) {
                        dxk = metal::simd_broadcast(dxk, 0u);
                        for (uint op = us + lid; op < ue; op += 32u) {
                            ushort2 uo = u_col_ops[op];
                            tg_rhs[uo.x] = metal::fma(-tg_slots[uo.y], dxk, tg_rhs[uo.x]);
                        }
                        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                }
                if (ok == 0u) {
                    break;
                }
                polished = 1u;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (ir == 0u && max_berr <= 1.0e-6f && p.target_berr_f32 >= 1.0e-12f) {
                    break;
                }
            }
            if (ok == 0u) {
                break;
            }

            for (uint i = lid; i < N; i += 32u) {
                my_io[i] = tg_x[i];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = (ok == 1u) ? (1u + polished) : 0u;
    }
}

kernel void batched_sparse_lu_coop_c32_ir(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const uint* inv_row_perm [[buffer(10)]],
    device const uint* csr_row_ptr [[buffer(11)]],
    device const uint* csr_col_idx [[buffer(12)]],
    device const uint* csr_val_pos [[buffer(13)]],
    device const ds_complex2* vals_in [[buffer(14)]],
    device float2* slots [[buffer(15)]],
    device ds_complex2* rhs_io [[buffer(16)]],
    device uint* status_out [[buffer(17)]],
    constant BatchedSparseLuParams& p [[buffer(18)]],
    threadgroup float2* tg_slots [[threadgroup(0)]],
    threadgroup float2* tg_rhs [[threadgroup(1)]],
    threadgroup ds_complex2* tg_x [[threadgroup(2)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;
    const ds_complex2 zero_z = dsc_make(float2(0.0f, 0.0f), float2(0.0f, 0.0f));

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    device const ds_complex2* my_vals = vals_in + slot_cid * p.nnz;
    uint ok = 1u;
    uint polished = 0u;

    if (p.mode == 2u) {
        device const float2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            ds_complex2 v_ds = (src != 0xFFFFFFFFu) ? my_vals[src] : zero_z;
            if (!dsc_is_finite(v_ds)) {
                local_ok = false;
            }
            tg_slots[s] = float2(v_ds.re.x, v_ds.im.x);
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float2 inv_piv = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    float2 piv = tg_slots[d_slot];
                    if (!c32_is_finite_ir(piv)) {
                        step_ok = 0u;
                    } else {
                        float piv_abs = c32_abs_ir(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            step_ok = 0u;
                        } else {
                            inv_piv = c32_rcp_ir(piv);
                            if (!c32_is_finite_ir(inv_piv)) {
                                step_ok = 0u;
                            } else {
                                tg_slots[d_slot] = inv_piv;
                            }
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    bool div_ok = true;
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        float2 q = c32_mul_ir(tg_slots[l_slot], inv_piv);
                        if (!c32_is_finite_ir(q)) {
                            div_ok = false;
                        }
                        tg_slots[l_slot] = q;
                    }
                    if (!metal::simd_all(div_ok)) {
                        ok = 0u;
                        break;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = c32_fnma_ir(
                            tg_slots[fop.y],
                            tg_slots[fop.z],
                            tg_slots[fop.x]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device ds_complex2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                ds_complex2 b_ds = my_io[row_perm[piv_r]];
                if (!dsc_is_finite(b_ds)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = float2(b_ds.re.x, b_ds.im.x);
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float2 yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : float2(0.0f, 0.0f), 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = c32_fnma_ir(tg_slots[lo.y], yk, tg_rhs[lo.x]);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 xk = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = c32_mul_ir(tg_rhs[k], tg_slots[diag_slots[k]]);
                    if (!c32_is_finite_ir(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_x[col_perm[k]] = dsc_make(float2(xk.x, 0.0f), float2(xk.y, 0.0f));
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = c32_fnma_ir(tg_slots[uo.y], xk, tg_rhs[uo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint ir = 0u; ir < 3u; ++ir) {
                float local_max_berr = 0.0f;
                bool ir_ok = true;
                for (uint row = lid; row < N; row += 32u) {
                    ds_complex2 bi = my_io[row];
                    ds_complex2 ax = zero_z;
                    float m = c32_abs_ir(float2(bi.re.x, bi.im.x));
                    uint rs = csr_row_ptr[row];
                    uint re = csr_row_ptr[row + 1u];
                    for (uint pos = rs; pos < re; ++pos) {
                        uint c = csr_col_idx[pos];
                        uint vp = (p.has_val_pos != 0u) ? csr_val_pos[pos] : pos;
                        ds_complex2 a = my_vals[vp];
                        ds_complex2 xj = tg_x[c];
                        ax = dsc_add_fast(ax, dsc_mul_fast(a, xj));
                        m = metal::fma(
                            c32_abs_ir(float2(a.re.x, a.im.x)),
                            c32_abs_ir(float2(xj.re.x, xj.im.x)),
                            m
                        );
                    }
                    ds_complex2 ri = dsc_sub_fast(bi, ax);
                    if (!dsc_is_finite(ri)) {
                        ir_ok = false;
                        tg_rhs[inv_row_perm[row]] = float2(0.0f, 0.0f);
                    } else {
                        float2 r_hi = float2(ri.re.x, ri.im.x);
                        float ra = c32_abs_ir(r_hi);
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                        tg_rhs[inv_row_perm[row]] = r_hi;
                    }
                }
                if (!metal::simd_all(ir_ok)) {
                    ok = 0u;
                    break;
                }
                float max_berr = metal::simd_max(local_max_berr);
                if (max_berr <= p.target_berr_f32) {
                    break;
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                for (uint k = 0u; k < N; ++k) {
                    uint ds = div_ptr[k];
                    uint de = div_ptr[k + 1u];
                    if (ds == de) {
                        continue;
                    }
                    float2 yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : float2(0.0f, 0.0f), 0u);
                    for (uint op = ds + lid; op < de; op += 32u) {
                        ushort2 lo = div_l_ops[op];
                        tg_rhs[lo.x] = c32_fnma_ir(tg_slots[lo.y], yk, tg_rhs[lo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                for (uint step = 0u; step < N; ++step) {
                    uint k = N - 1u - step;
                    float2 dxk = float2(0.0f, 0.0f);
                    uint step_ok = 1u;
                    if (lid == 0u) {
                        dxk = c32_mul_ir(tg_rhs[k], tg_slots[diag_slots[k]]);
                        if (!c32_is_finite_ir(dxk)) {
                            step_ok = 0u;
                        } else {
                            uint oc = col_perm[k];
                            tg_x[oc] = dsc_add_fast(
                                tg_x[oc],
                                dsc_make(float2(dxk.x, 0.0f), float2(dxk.y, 0.0f))
                            );
                        }
                    }
                    step_ok = metal::simd_broadcast(step_ok, 0u);
                    if (step_ok == 0u) {
                        ok = 0u;
                        break;
                    }
                    uint us = u_col_ptr[step];
                    uint ue = u_col_ptr[step + 1u];
                    if (us < ue) {
                        dxk = metal::simd_broadcast(dxk, 0u);
                        for (uint op = us + lid; op < ue; op += 32u) {
                            ushort2 uo = u_col_ops[op];
                            tg_rhs[uo.x] = c32_fnma_ir(tg_slots[uo.y], dxk, tg_rhs[uo.x]);
                        }
                        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                }
                if (ok == 0u) {
                    break;
                }
                polished = 1u;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (ir == 0u && max_berr <= 1.0e-6f && p.target_berr_f32 >= 1.0e-12f) {
                    break;
                }
            }
            if (ok == 0u) {
                break;
            }

            for (uint i = lid; i < N; i += 32u) {
                my_io[i] = tg_x[i];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = (ok == 1u) ? (1u + polished) : 0u;
    }
}
"#;

struct BatchedSparseLuPipelines {
    f32_pipe: Arc<MetalPipeline>,
    c32_pipe: Arc<MetalPipeline>,
    ds_pipe: Arc<MetalPipeline>,
    dsc_pipe: Arc<MetalPipeline>,
    coop_f32_pipe: Arc<MetalPipeline>,
    coop_c32_pipe: Arc<MetalPipeline>,
    coop_ds_pipe: Arc<MetalPipeline>,
    coop_dsc_pipe: Arc<MetalPipeline>,
    coop_f32_ir_pipe: Arc<MetalPipeline>,
    coop_c32_ir_pipe: Arc<MetalPipeline>,
}

static BATCHED_SPARSE_LU_PIPELINES: OnceLock<Result<BatchedSparseLuPipelines, String>> =
    OnceLock::new();

fn batched_sparse_lu_pipelines(
    ctx: &MetalContext,
) -> Result<&'static BatchedSparseLuPipelines, MetalError> {
    let res = BATCHED_SPARSE_LU_PIPELINES.get_or_init(|| {
        let f32_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_sparse_lu_f32_c32_v12",
                BATCHED_SPARSE_LU_MSL_F32_C32,
                &[
                    "batched_sparse_lu_f32",
                    "batched_sparse_lu_c32",
                    "batched_sparse_lu_coop_f32",
                    "batched_sparse_lu_coop_c32",
                ],
                false,
            )
            .map_err(|e| e.to_string())?;
        let [f32_pipe, c32_pipe, coop_f32_pipe, coop_c32_pipe]: [Arc<MetalPipeline>; 4] = f32_pipes
            .try_into()
            .map_err(|_| "expected 4 f32/c32 batched sparse LU pipelines".to_string())?;

        let ds_src = format!(
            "#include <metal_stdlib>\n{DS_FLOAT2_MSL_HEADER}\n{BATCHED_SPARSE_LU_MSL_DS_DSC_BODY}"
        );
        let ds_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_sparse_lu_ds_dsc_v12",
                &ds_src,
                &[
                    "batched_sparse_lu_ds",
                    "batched_sparse_lu_dsc",
                    "batched_sparse_lu_coop_ds",
                    "batched_sparse_lu_coop_dsc",
                    "batched_sparse_lu_coop_f32_ir",
                    "batched_sparse_lu_coop_c32_ir",
                ],
                false,
            )
            .map_err(|e| e.to_string())?;
        let [
            ds_pipe,
            dsc_pipe,
            coop_ds_pipe,
            coop_dsc_pipe,
            coop_f32_ir_pipe,
            coop_c32_ir_pipe,
        ]: [Arc<MetalPipeline>; 6] = ds_pipes
            .try_into()
            .map_err(|_| "expected 6 ds/dsc/ir batched sparse LU pipelines".to_string())?;

        Ok(BatchedSparseLuPipelines {
            f32_pipe,
            c32_pipe,
            ds_pipe,
            dsc_pipe,
            coop_f32_pipe,
            coop_c32_pipe,
            coop_ds_pipe,
            coop_dsc_pipe,
            coop_f32_ir_pipe,
            coop_c32_ir_pipe,
        })
    });

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "batched_sparse_lu".into(),
        message: msg.clone(),
    })
}

enum UploadedScheduleBuffers {
    CoopSram {
        tg_mem: [(usize, usize); 2],
        slot_src_idx: SharedMetalBuffer,
        diag_slots: SharedMetalBuffer,
        div_ptr: SharedMetalBuffer,
        div_l_ops: SharedMetalBuffer,
        fma_ptr: SharedMetalBuffer,
        fma_ops: SharedMetalBuffer,
        u_col_ptr: SharedMetalBuffer,
        u_col_ops: SharedMetalBuffer,
        row_perm: SharedMetalBuffer,
        col_perm: SharedMetalBuffer,
    },
    CoopSramIr {
        tg_mem: [(usize, usize); 3],
        slot_src_idx: SharedMetalBuffer,
        diag_slots: SharedMetalBuffer,
        div_ptr: SharedMetalBuffer,
        div_l_ops: SharedMetalBuffer,
        fma_ptr: SharedMetalBuffer,
        fma_ops: SharedMetalBuffer,
        u_col_ptr: SharedMetalBuffer,
        u_col_ops: SharedMetalBuffer,
        row_perm: SharedMetalBuffer,
        col_perm: SharedMetalBuffer,
        inv_row_perm: SharedMetalBuffer,
        csr_row_ptr: SharedMetalBuffer,
        csr_col_idx: SharedMetalBuffer,
        csr_val_pos: SharedMetalBuffer,
    },
    DeviceDoolittle {
        slot_src_idx: SharedMetalBuffer,
        slot_row_ptr: SharedMetalBuffer,
        slot_col_idx: SharedMetalBuffer,
        diag_slots: SharedMetalBuffer,
        dot_ptr: SharedMetalBuffer,
        dot_ops: SharedMetalBuffer,
        fwd_ptr: SharedMetalBuffer,
        fwd_ops: SharedMetalBuffer,
        back_ptr: SharedMetalBuffer,
        back_ops: SharedMetalBuffer,
        row_perm: SharedMetalBuffer,
        col_perm: SharedMetalBuffer,
    },
}

struct UploadedSparseSchedule {
    ctx: &'static MetalContext,
    pipeline: &'static MetalPipeline,
    io_elem_size: usize,
    slot_elem_size: usize,
    coop_tg_size: usize,
    use_coop_sram: bool,
    use_gpu_ir: bool,
    bufs: UploadedScheduleBuffers,
}

#[derive(Clone, Copy)]
struct SlotBindings<'a> {
    bufs: [MetalBufferBinding<'a>; 19],
    len: usize,
}

impl UploadedSparseSchedule {
    #[inline]
    fn simd_threadgroup_width(&self) -> usize {
        let simd = self.pipeline.thread_execution_width().max(32);
        simd.min(self.pipeline.max_threads_per_threadgroup()).max(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_buffers<'a>(
        &'a self,
        vals_in: &'a SharedMetalBuffer,
        slots: &'a SharedMetalBuffer,
        rhs_io: &'a SharedMetalBuffer,
        rhs_work: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        params_buf: &'a SharedMetalBuffer,
    ) -> SlotBindings<'a> {
        let dummy = MetalBufferBinding::new(0, params_buf);

        match &self.bufs {
            UploadedScheduleBuffers::CoopSram {
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
                ..
            } => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, vals_in),
                    MetalBufferBinding::new(11, slots),
                    MetalBufferBinding::new(12, rhs_io),
                    MetalBufferBinding::new(13, status_out),
                    MetalBufferBinding::new(14, params_buf),
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                ],
                len: 15,
            },
            UploadedScheduleBuffers::CoopSramIr {
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
                inv_row_perm,
                csr_row_ptr,
                csr_col_idx,
                csr_val_pos,
                ..
            } => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, inv_row_perm),
                    MetalBufferBinding::new(11, csr_row_ptr),
                    MetalBufferBinding::new(12, csr_col_idx),
                    MetalBufferBinding::new(13, csr_val_pos),
                    MetalBufferBinding::new(14, vals_in),
                    MetalBufferBinding::new(15, slots),
                    MetalBufferBinding::new(16, rhs_io),
                    MetalBufferBinding::new(17, status_out),
                    MetalBufferBinding::new(18, params_buf),
                ],
                len: 19,
            },
            UploadedScheduleBuffers::DeviceDoolittle {
                slot_src_idx,
                slot_row_ptr,
                slot_col_idx,
                diag_slots,
                dot_ptr,
                dot_ops,
                fwd_ptr,
                fwd_ops,
                back_ptr,
                back_ops,
                row_perm,
                col_perm,
            } => SlotBindings {
                bufs: [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, slot_row_ptr),
                    MetalBufferBinding::new(2, slot_col_idx),
                    MetalBufferBinding::new(3, diag_slots),
                    MetalBufferBinding::new(4, dot_ptr),
                    MetalBufferBinding::new(5, dot_ops),
                    MetalBufferBinding::new(6, fwd_ptr),
                    MetalBufferBinding::new(7, fwd_ops),
                    MetalBufferBinding::new(8, back_ptr),
                    MetalBufferBinding::new(9, back_ops),
                    MetalBufferBinding::new(10, row_perm),
                    MetalBufferBinding::new(11, col_perm),
                    MetalBufferBinding::new(12, vals_in),
                    MetalBufferBinding::new(13, slots),
                    MetalBufferBinding::new(14, rhs_io),
                    MetalBufferBinding::new(15, rhs_work),
                    MetalBufferBinding::new(16, status_out),
                    MetalBufferBinding::new(17, params_buf),
                    dummy,
                ],
                len: 18,
            },
        }
    }

    fn dispatch_bound_async<'a>(
        &'a self,
        bindings: &'a SlotBindings<'a>,
        batch_size: usize,
        solve_only: bool,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let coop_tg = if solve_only { 32 } else { self.coop_tg_size };
        let spec = match &self.bufs {
            UploadedScheduleBuffers::CoopSram { tg_mem, .. } => MetalDispatchSpec {
                pipeline: self.pipeline,
                buffers: &bindings.bufs[..bindings.len],
                bytes: &[],
                threadgroup_mem: tg_mem,
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(batch_size),
                threadgroup: MtlSize::new_1d(coop_tg),
                memory_barrier: false,
            },
            UploadedScheduleBuffers::CoopSramIr { tg_mem, .. } => MetalDispatchSpec {
                pipeline: self.pipeline,
                buffers: &bindings.bufs[..bindings.len],
                bytes: &[],
                threadgroup_mem: tg_mem,
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(batch_size),
                threadgroup: MtlSize::new_1d(coop_tg),
                memory_barrier: false,
            },
            UploadedScheduleBuffers::DeviceDoolittle { .. } => {
                let tg = self.simd_threadgroup_width();
                MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &bindings.bufs[..bindings.len],
                    bytes: &[],
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: false,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }
            }
        };

        // SAFETY: All schedule index buffers were compiled and bounds-checked against
        // `(n, nnz, num_slots)`; threadgroup SRAM lengths cover `(num_slots, n)` elements
        // rounded to 16-byte alignment; working buffers and `params_buf` cover `batch_size`
        // circuits; and all GPU-written buffers remain exclusively owned until the returned
        // `MetalFlight` completes.
        unsafe { self.ctx.dispatch_batch_async(&[spec]) }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_timed(
        &self,
        vals_in: &SharedMetalBuffer,
        slots: &SharedMetalBuffer,
        rhs_io: &SharedMetalBuffer,
        rhs_work: &SharedMetalBuffer,
        status_out: &SharedMetalBuffer,
        params: BatchedSparseLuParams,
    ) -> Result<u64, MetalError> {
        let batch_size = params.batch_size as usize;

        match &self.bufs {
            UploadedScheduleBuffers::CoopSram {
                tg_mem,
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
            } => {
                let buffers = [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, vals_in),
                    MetalBufferBinding::new(11, slots),
                    MetalBufferBinding::new(12, rhs_io),
                    MetalBufferBinding::new(13, status_out),
                ];
                let bytes = [MetalBytesBinding::from_pod(14, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: tg_mem,
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(self.coop_tg_size),
                    memory_barrier: false,
                };

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous `execute_batch_timed`.
                let receipt = unsafe { self.ctx.execute_batch_timed(&[spec]) }?;
                Ok(receipt.effective_elapsed_us())
            }
            UploadedScheduleBuffers::CoopSramIr {
                tg_mem,
                slot_src_idx,
                diag_slots,
                div_ptr,
                div_l_ops,
                fma_ptr,
                fma_ops,
                u_col_ptr,
                u_col_ops,
                row_perm,
                col_perm,
                inv_row_perm,
                csr_row_ptr,
                csr_col_idx,
                csr_val_pos,
            } => {
                let buffers = [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, diag_slots),
                    MetalBufferBinding::new(2, div_ptr),
                    MetalBufferBinding::new(3, div_l_ops),
                    MetalBufferBinding::new(4, fma_ptr),
                    MetalBufferBinding::new(5, fma_ops),
                    MetalBufferBinding::new(6, u_col_ptr),
                    MetalBufferBinding::new(7, u_col_ops),
                    MetalBufferBinding::new(8, row_perm),
                    MetalBufferBinding::new(9, col_perm),
                    MetalBufferBinding::new(10, inv_row_perm),
                    MetalBufferBinding::new(11, csr_row_ptr),
                    MetalBufferBinding::new(12, csr_col_idx),
                    MetalBufferBinding::new(13, csr_val_pos),
                    MetalBufferBinding::new(14, vals_in),
                    MetalBufferBinding::new(15, slots),
                    MetalBufferBinding::new(16, rhs_io),
                    MetalBufferBinding::new(17, status_out),
                ];
                let bytes = [MetalBytesBinding::from_pod(18, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: tg_mem,
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(self.coop_tg_size),
                    memory_barrier: false,
                };

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous `execute_batch_timed`.
                let receipt = unsafe { self.ctx.execute_batch_timed(&[spec]) }?;
                Ok(receipt.effective_elapsed_us())
            }
            UploadedScheduleBuffers::DeviceDoolittle {
                slot_src_idx,
                slot_row_ptr,
                slot_col_idx,
                diag_slots,
                dot_ptr,
                dot_ops,
                fwd_ptr,
                fwd_ops,
                back_ptr,
                back_ops,
                row_perm,
                col_perm,
            } => {
                let tg = self.simd_threadgroup_width();
                let buffers = [
                    MetalBufferBinding::new(0, slot_src_idx),
                    MetalBufferBinding::new(1, slot_row_ptr),
                    MetalBufferBinding::new(2, slot_col_idx),
                    MetalBufferBinding::new(3, diag_slots),
                    MetalBufferBinding::new(4, dot_ptr),
                    MetalBufferBinding::new(5, dot_ops),
                    MetalBufferBinding::new(6, fwd_ptr),
                    MetalBufferBinding::new(7, fwd_ops),
                    MetalBufferBinding::new(8, back_ptr),
                    MetalBufferBinding::new(9, back_ops),
                    MetalBufferBinding::new(10, row_perm),
                    MetalBufferBinding::new(11, col_perm),
                    MetalBufferBinding::new(12, vals_in),
                    MetalBufferBinding::new(13, slots),
                    MetalBufferBinding::new(14, rhs_io),
                    MetalBufferBinding::new(15, rhs_work),
                    MetalBufferBinding::new(16, status_out),
                ];
                let bytes = [MetalBytesBinding::from_pod(17, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: self.pipeline,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: false,
                    grid: MtlSize::new_1d(batch_size),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                };

                // SAFETY: Same invariants as `dispatch_bound_async` for synchronous `execute_batch_timed`.
                let receipt = unsafe { self.ctx.execute_batch_timed(&[spec]) }?;
                Ok(receipt.effective_elapsed_us())
            }
        }
    }
}

struct MetalChunkSlot {
    vals_in: SharedMetalBuffer,
    slots: SharedMetalBuffer,
    rhs_io: SharedMetalBuffer,
    rhs_work: SharedMetalBuffer,
    status: SharedMetalBuffer,
    params: SharedMetalBuffer,
}

impl MetalChunkSlot {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        ctx: &MetalContext,
        io_elem_size: usize,
        slot_elem_size: usize,
        n: usize,
        nnz: usize,
        num_slots: usize,
        chunk_cap: usize,
        nrhs_cap: usize,
    ) -> Result<Self, MetalError> {
        let stride = chunk_cap.max(1).next_multiple_of(32);
        let vals_bytes = checked_mul3(stride, nnz.max(1), io_elem_size)?;
        let slots_bytes = checked_mul3(num_slots.max(1), stride, slot_elem_size)?;
        let rhs_io_bytes = checked_mul4(stride, nrhs_cap.max(1), n.max(1), io_elem_size)?;
        let rhs_work_bytes = checked_mul3(n.max(1), stride, slot_elem_size)?;
        let status_bytes = chunk_cap
            .max(1)
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "chunk status size overflow".into(),
            })?;

        Ok(Self {
            vals_in: ctx.alloc_shared_bytes(vals_bytes)?,
            slots: ctx.alloc_shared_bytes(slots_bytes)?,
            rhs_io: ctx.alloc_shared_bytes(rhs_io_bytes)?,
            rhs_work: ctx.alloc_shared_bytes(rhs_work_bytes)?,
            status: ctx.alloc_shared_bytes(status_bytes)?,
            params: ctx.alloc_shared_bytes(std::mem::size_of::<BatchedSparseLuParams>())?,
        })
    }

    #[inline]
    fn set_params(&mut self, p: BatchedSparseLuParams) {
        self.params.as_mut_slice::<BatchedSparseLuParams>(1)[0] = p;
    }
}

struct MetalVramFactorSlot {
    vals_in: SharedMetalBuffer,
    slots: SharedMetalBuffer,
    dummy_rhs: SharedMetalBuffer,
    status: SharedMetalBuffer,
}

impl MetalVramFactorSlot {
    fn alloc(
        ctx: &MetalContext,
        io_elem_size: usize,
        slot_elem_size: usize,
        nnz: usize,
        num_slots: usize,
        vram_cap: usize,
    ) -> Result<Self, MetalError> {
        let stride = vram_cap.max(1).next_multiple_of(32);
        let vals_bytes = checked_mul3(stride, nnz.max(1), io_elem_size)?;
        let slots_bytes = checked_mul3(num_slots.max(1), stride, slot_elem_size)?;
        let status_bytes = vram_cap
            .max(1)
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "vram status size overflow".into(),
            })?;

        Ok(Self {
            vals_in: ctx.alloc_shared_bytes(vals_bytes)?,
            slots: ctx.alloc_shared_bytes(slots_bytes)?,
            dummy_rhs: ctx.alloc_shared_bytes(io_elem_size.max(16))?,
            status: ctx.alloc_shared_bytes(status_bytes)?,
        })
    }
}

struct MetalSparseGpuState {
    schedule: UploadedSparseSchedule,
    ping_pong: [MetalChunkSlot; 2],
    ping_pong_chunk_cap: usize,
    ping_pong_nrhs_cap: usize,
    vram: MetalVramFactorSlot,
    vram_batch_cap: usize,
}

impl MetalSparseGpuState {
    fn ensure_ping_pong_capacity(
        &mut self,
        n: usize,
        nnz: usize,
        num_slots: usize,
        need_chunk: usize,
        need_nrhs: usize,
        realloc_counter: &mut usize,
    ) -> Result<(), MetalError> {
        let req_chunk = need_chunk.max(1);
        let req_nrhs = need_nrhs.max(1);

        if req_chunk <= self.ping_pong_chunk_cap && req_nrhs <= self.ping_pong_nrhs_cap {
            return Ok(());
        }

        let new_chunk = req_chunk.max(self.ping_pong_chunk_cap);
        let new_nrhs = req_nrhs.max(self.ping_pong_nrhs_cap);
        let ctx = self.schedule.ctx;
        let io_elem_size = self.schedule.io_elem_size;
        let slot_elem_size = self.schedule.slot_elem_size;

        self.ping_pong = [
            MetalChunkSlot::alloc(
                ctx,
                io_elem_size,
                slot_elem_size,
                n,
                nnz,
                num_slots,
                new_chunk,
                new_nrhs,
            )?,
            MetalChunkSlot::alloc(
                ctx,
                io_elem_size,
                slot_elem_size,
                n,
                nnz,
                num_slots,
                new_chunk,
                new_nrhs,
            )?,
        ];
        self.ping_pong_chunk_cap = new_chunk;
        self.ping_pong_nrhs_cap = new_nrhs;
        *realloc_counter += 1;

        Ok(())
    }

    fn ensure_vram_capacity(
        &mut self,
        nnz: usize,
        num_slots: usize,
        need_batch: usize,
        realloc_counter: &mut usize,
    ) -> Result<(), MetalError> {
        let req_batch = need_batch.max(1);

        if req_batch <= self.vram_batch_cap {
            return Ok(());
        }

        let ctx = self.schedule.ctx;
        let io_elem_size = self.schedule.io_elem_size;
        let slot_elem_size = self.schedule.slot_elem_size;

        self.vram = MetalVramFactorSlot::alloc(
            ctx,
            io_elem_size,
            slot_elem_size,
            nnz,
            num_slots,
            req_batch,
        )?;
        self.vram_batch_cap = req_batch;
        *realloc_counter += 1;

        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VramLaneState {
    GpuFactored,
    CpuTapeFactored,
    CpuSparseLuFactored,
    Singular,
}

struct HostPolishScratch {
    lu_re: Vec<f64>,
    lu_im: Vec<f64>,
    r_real: Vec<f64>,
    dx_real: Vec<f64>,
    x_cand_real: Vec<f64>,
    r_cand_real: Vec<f64>,
    r_cplx: Vec<Complex<f64>>,
    dx_re: Vec<f64>,
    dx_im: Vec<f64>,
    x_cand_cplx: Vec<Complex<f64>>,
    r_cand_cplx: Vec<Complex<f64>>,
    sparse_lu_scratch: MemBuffer,
}

impl HostPolishScratch {
    fn new(n: usize, num_slots: usize, is_complex: bool) -> Self {
        let cplx_n = if is_complex { n } else { 0 };
        let cplx_slots = if is_complex { num_slots } else { 0 };

        Self {
            lu_re: vec![0.0_f64; num_slots],
            lu_im: vec![0.0_f64; cplx_slots],
            r_real: vec![0.0_f64; if is_complex { 0 } else { n }],
            dx_real: vec![0.0_f64; if is_complex { 0 } else { n }],
            x_cand_real: vec![0.0_f64; if is_complex { 0 } else { n }],
            r_cand_real: vec![0.0_f64; if is_complex { 0 } else { n }],
            r_cplx: vec![Complex::<f64>::ZERO; cplx_n],
            dx_re: vec![0.0_f64; cplx_n],
            dx_im: vec![0.0_f64; cplx_n],
            x_cand_cplx: vec![Complex::<f64>::ZERO; cplx_n],
            r_cand_cplx: vec![Complex::<f64>::ZERO; cplx_n],
            sparse_lu_scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }
}

struct CsrResidualMap {
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    val_pos: Vec<usize>,
}

impl CsrResidualMap {
    fn from_pattern(pattern: &CompressedPattern<u32>) -> Self {
        let n = pattern.nrows();
        let nnz = pattern.nnz();

        match pattern.major() {
            Major::Row => Self {
                row_ptr: pattern.ptrs().iter().map(|&p| p as usize).collect(),
                col_idx: pattern.indices().iter().map(|&c| c as usize).collect(),
                val_pos: Vec::new(),
            },
            Major::Col => {
                let ptrs = pattern.ptrs();
                let indices = pattern.indices();
                let mut counts = vec![0usize; n];
                for &r in indices {
                    counts[r as usize] += 1;
                }

                let mut row_ptr = Vec::with_capacity(n + 1);
                let mut total = 0usize;
                row_ptr.push(0);
                for &c in &counts {
                    total += c;
                    row_ptr.push(total);
                }

                let mut cursor = row_ptr[..n].to_vec();
                let mut col_idx = vec![0usize; nnz];
                let mut val_pos = vec![0usize; nnz];

                for c in 0..n {
                    let start = ptrs[c] as usize;
                    let end = ptrs[c + 1] as usize;
                    for (off, &r) in indices[start..end].iter().enumerate() {
                        let dst = cursor[r as usize];
                        col_idx[dst] = c;
                        val_pos[dst] = start + off;
                        cursor[r as usize] = dst + 1;
                    }
                }

                Self {
                    row_ptr,
                    col_idx,
                    val_pos,
                }
            }
        }
    }
}

struct SparseHostState {
    symbolic: SymbolicLu<u32>,
    csr_map: CsrResidualMap,
    dim: usize,
    nnz_pattern: usize,
    num_btf_blocks: usize,
    tape: BatchRefactorTape,
    pattern_slots: Vec<u32>,
    options: BatchedSparseLuOptions,
    is_complex: bool,
    use_coop_sram: bool,
    use_gpu_ir: bool,
    scratch: HostPolishScratch,
    vram_factored_batch: usize,
    vram_factored_stride: usize,
    vram_gpu_status: Vec<u32>,
    vram_lane_state: Vec<VramLaneState>,
    vram_values_f64: Vec<f64>,
    vram_values_c64: Vec<Complex<f64>>,
    vram_cpu_slots_re: Vec<f64>,
    vram_cpu_slots_im: Vec<f64>,
    vram_cpu_lus_f64: Vec<(usize, SparseLu<f64, u32>)>,
    vram_cpu_lus_c64: Vec<(usize, SparseLu<Complex<f64>, u32>)>,
}

/// High-level, VRAM-resident, KLU-class batched sparse LU solver for `1,000+` simultaneous sparse
/// circuits sharing one sparsity pattern on Apple Silicon Metal GPU.
///
/// Compiles the BTF decomposition, fill-reducing ordering (`Ordering::Amd`,
/// `Ordering::MultilevelNd`, `Ordering::Colamd`, `Ordering::Rcm`, `Ordering::Natural`, etc.), and
/// branchless `BatchRefactorTape` once during [`Self::analyze_and_prepare`], [`Self::prepare_real`],
/// or [`Self::prepare_complex`], uploading the schedule and pre-allocating persistent ping-pong and
/// VRAM-resident factor arenas in Unified Memory.
pub struct MetalBatchedSparseLu {
    host: SparseHostState,
    gpu: Option<MetalSparseGpuState>,
    vram_reallocations: usize,
}

impl std::fmt::Debug for MetalBatchedSparseLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBatchedSparseLu")
            .field("dim", &self.host.dim)
            .field("nnz_pattern", &self.host.nnz_pattern)
            .field("num_btf_blocks", &self.host.num_btf_blocks)
            .field("num_factor_slots", &self.host.tape.num_slots())
            .field("is_complex", &self.host.is_complex)
            .field("options", &self.host.options)
            .field("using_gpu", &self.gpu.is_some())
            .field("vram_reallocations", &self.vram_reallocations)
            .finish()
    }
}

trait BatchSliceInput<T> {
    fn vals_lane(&self, lane: usize) -> &[T];
    fn rhs_lane(&self, lane: usize) -> &[T];
}

trait BatchSliceOutput<T> {
    fn lane(&self, lane: usize) -> &[T];
    fn lane_mut(&mut self, lane: usize) -> &mut [T];
}

struct ContiguousInput<'a, T> {
    nnz: usize,
    nr: usize,
    values: &'a [T],
    rhs: &'a [T],
}

impl<T> BatchSliceInput<T> for ContiguousInput<'_, T> {
    #[inline]
    fn vals_lane(&self, lane: usize) -> &[T] {
        let base = lane * self.nnz;
        &self.values[base..base + self.nnz]
    }

    #[inline]
    fn rhs_lane(&self, lane: usize) -> &[T] {
        let base = lane * self.nr;
        &self.rhs[base..base + self.nr]
    }
}

struct ContiguousOutput<'a, T> {
    nr: usize,
    out: &'a mut [T],
}

impl<T> BatchSliceOutput<T> for ContiguousOutput<'_, T> {
    #[inline]
    fn lane(&self, lane: usize) -> &[T] {
        let base = lane * self.nr;
        &self.out[base..base + self.nr]
    }

    #[inline]
    fn lane_mut(&mut self, lane: usize) -> &mut [T] {
        let base = lane * self.nr;
        &mut self.out[base..base + self.nr]
    }
}

struct PerCircuitInput<'a, T> {
    values: &'a [&'a [T]],
    rhs: &'a [&'a [T]],
}

impl<T> BatchSliceInput<T> for PerCircuitInput<'_, T> {
    #[inline]
    fn vals_lane(&self, lane: usize) -> &[T] {
        self.values[lane]
    }

    #[inline]
    fn rhs_lane(&self, lane: usize) -> &[T] {
        self.rhs[lane]
    }
}

struct PerCircuitOutput<'a, T> {
    out: &'a mut [Vec<T>],
}

impl<T> BatchSliceOutput<T> for PerCircuitOutput<'_, T> {
    #[inline]
    fn lane(&self, lane: usize) -> &[T] {
        &self.out[lane]
    }

    #[inline]
    fn lane_mut(&mut self, lane: usize) -> &mut [T] {
        &mut self.out[lane]
    }
}

impl MetalBatchedSparseLu {
    /// Analyze `sample`'s sparsity pattern once, compile its BTF + fill-reduced sparse KLU GPU
    /// schedule, upload it to persistent Metal VRAM, and pre-allocate ping-pong and VRAM-resident
    /// factor arenas.
    ///
    /// Automatically normalizes `options.precision` into the real (`Fp32` / `DoubleSingle`) or
    /// complex (`Complex32` / `DoubleSingleComplex`) domain matching `T`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.validate()` fails, [`SolveError::NonSquare`]
    /// if `sample` is not square, [`SolveError::NonFinite`] if `sample` contains NaN/Inf,
    /// [`SolveError`] if nominal symbolic/numeric factorization or tape compilation fails, or
    /// [`SolveError`] wrapping [`StructureError::IndexOverflow`] if dimensions or counts exceed
    /// `u32::MAX`.
    pub fn analyze_and_prepare<T: KernelScalar, I: SparseIndex>(
        sample: CompressedView<'_, T, I>,
        options: BatchedSparseLuOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        if sample.nrows() != sample.ncols() {
            return Err(SolveError::NonSquare);
        }

        let is_complex = !T::IS_REAL;
        let mut normalized_opts = options;
        normalized_opts.precision = options.precision.for_domain(is_complex);

        let n = sample.nrows();
        let nnz = sample.nnz();

        if n > u32::MAX as usize || nnz > u32::MAX as usize {
            return Err(StructureError::IndexOverflow.into());
        }

        let pattern_u32 = convert_pattern_to_u32(&sample.to_pattern())?;
        let sample_u32 = CompressedView::from_parts(&pattern_u32, sample.values())?;

        let sym_opts = SymbolicLuOptions {
            ordering: normalized_opts.ordering,
            use_btf: normalized_opts.use_btf,
        };
        let symbolic = SymbolicLu::with_options(&pattern_u32, sym_opts)?;
        let num_btf_blocks = symbolic.num_blocks();

        let num_opts = NumericLuOptions {
            min_pivot_abs: normalized_opts.min_pivot_abs,
            ..NumericLuOptions::default()
        };
        let mut factor_scratch = MemBuffer::new(StackReq::EMPTY);
        let nominal_lu = SparseLu::factor(
            sample_u32,
            &symbolic,
            num_opts,
            Executor::Seq,
            &mut factor_scratch,
        )?;

        let tape = BatchRefactorTape::compile_from_lu(&nominal_lu)?;
        let pattern_slots = tape.map_pattern_slots(&pattern_u32)?;
        let csr_map = CsrResidualMap::from_pattern(&pattern_u32);

        let gpu = try_init_gpu_state(&tape, &pattern_slots, &csr_map, nnz, normalized_opts).ok();
        let use_coop_sram = gpu.as_ref().is_some_and(|g| g.schedule.use_coop_sram);
        let use_gpu_ir = gpu.as_ref().is_some_and(|g| g.schedule.use_gpu_ir);

        let host = SparseHostState {
            symbolic,
            csr_map,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks,
            scratch: HostPolishScratch::new(n, tape.num_slots(), is_complex),
            tape,
            pattern_slots,
            options: normalized_opts,
            is_complex,
            use_coop_sram,
            use_gpu_ir,
            vram_factored_batch: 0,
            vram_factored_stride: 0,
            vram_gpu_status: Vec::new(),
            vram_lane_state: Vec::new(),
            vram_values_f64: Vec::new(),
            vram_values_c64: Vec::new(),
            vram_cpu_slots_re: Vec::new(),
            vram_cpu_slots_im: Vec::new(),
            vram_cpu_lus_f64: Vec::new(),
            vram_cpu_lus_c64: Vec::new(),
        };

        Ok(Self {
            host,
            gpu,
            vram_reallocations: 0,
        })
    }

    /// Analyze and prepare a real `f64` [`MetalBatchedSparseLu`] engine from a representative
    /// sparse circuit matrix `sample`.
    ///
    /// # Errors
    ///
    /// Propagates validation, symbolic/numeric factorization, or index-range errors from
    /// [`Self::analyze_and_prepare`].
    pub fn prepare_real<I: SparseIndex>(
        sample: CompressedView<'_, f64, I>,
        options: BatchedSparseLuOptions,
    ) -> Result<Self, SolveError> {
        Self::analyze_and_prepare(sample, options)
    }

    /// Analyze and prepare a complex `Complex<f64>` [`MetalBatchedSparseLu`] engine from a
    /// representative RF/AC sparse admittance matrix `sample`.
    ///
    /// # Errors
    ///
    /// Propagates validation, symbolic/numeric factorization, or index-range errors from
    /// [`Self::analyze_and_prepare`].
    pub fn prepare_complex<I: SparseIndex>(
        sample: CompressedView<'_, Complex<f64>, I>,
        options: BatchedSparseLuOptions,
    ) -> Result<Self, SolveError> {
        Self::analyze_and_prepare(sample, options)
    }

    /// Matrix order `n` (`n × n`).
    #[inline]
    pub fn dim(&self) -> usize {
        self.host.dim
    }

    /// Number of structural nonzeros in the shared sparsity pattern.
    #[inline]
    pub fn nnz_pattern(&self) -> usize {
        self.host.nnz_pattern
    }

    /// Number of Block Triangular Form (`BTF`) diagonal blocks in the compiled schedule.
    #[inline]
    pub fn num_btf_blocks(&self) -> usize {
        self.host.num_btf_blocks
    }

    /// Number of compacted `L + U` factor slots per circuit.
    #[inline]
    pub fn num_factor_slots(&self) -> usize {
        self.host.tape.num_slots()
    }

    /// Active normalized options for this prepared engine.
    #[inline]
    pub fn options(&self) -> &BatchedSparseLuOptions {
        &self.host.options
    }

    /// Returns `true` when this engine has its compiled schedule and VRAM arenas active on Metal.
    #[inline]
    pub fn is_using_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Returns `true` if prepared for `Complex<f64>` RF/AC sweeps, `false` for real `f64` sweeps.
    #[inline]
    pub fn is_complex(&self) -> bool {
        self.host.is_complex
    }

    /// Current pre-allocated VRAM batch capacity (for `factor_vram` / `solve_vram`).
    #[inline]
    pub fn vram_batch_capacity(&self) -> usize {
        self.gpu
            .as_ref()
            .map_or(self.host.options.max_batch_size, |g| g.vram_batch_cap)
    }

    /// Number of GPU VRAM buffer reallocations performed after initial preparation (`0` when all
    /// sweeps stay within `max_batch_size` and `max_nrhs`).
    #[inline]
    pub fn vram_reallocations(&self) -> usize {
        self.vram_reallocations
    }

    /// Number of circuits currently factored and resident in VRAM via `factor_vram_*`.
    #[inline]
    pub fn factored_vram_batch_size(&self) -> usize {
        self.host.vram_factored_batch
    }

    /// Borrow the underlying compiled [`BatchRefactorTape`].
    #[inline]
    pub fn tape(&self) -> &BatchRefactorTape {
        &self.host.tape
    }

    /// Pre-size the persistent VRAM ping-pong and VRAM factor arenas for up to `max_batch_size`
    /// circuits and `max_nrhs` right-hand sides per circuit.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if either argument is `0`, or
    /// [`SolveError::OutOfRange`] if Metal buffer allocation fails.
    pub fn reserve_vram(
        &mut self,
        max_batch_size: usize,
        max_nrhs: usize,
    ) -> Result<(), SolveError> {
        if max_batch_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_batch_size",
                requirement: ">= 1",
            });
        }

        if max_nrhs == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_nrhs",
                requirement: ">= 1",
            });
        }

        if let Some(gpu) = self.gpu.as_mut() {
            let need_chunk = self.host.options.chunk_size.min(max_batch_size).max(1);
            gpu.ensure_ping_pong_capacity(
                self.host.dim,
                self.host.nnz_pattern,
                self.host.tape.num_slots(),
                need_chunk,
                max_nrhs,
                &mut self.vram_reallocations,
            )
            .map_err(|_| SolveError::OutOfRange)?;
            gpu.ensure_vram_capacity(
                self.host.nnz_pattern,
                self.host.tape.num_slots(),
                max_batch_size,
                &mut self.vram_reallocations,
            )
            .map_err(|_| SolveError::OutOfRange)?;
        }

        self.host.options.max_batch_size = self.host.options.max_batch_size.max(max_batch_size);
        self.host.options.max_nrhs = self.host.options.max_nrhs.max(max_nrhs);

        Ok(())
    }

    /// Factor and solve a batch of real `f64` sparse circuits provided as per-circuit slices.
    ///
    /// Each `values_per_circuit[lane]` must have length `self.nnz_pattern()`. Each
    /// `rhs_per_circuit[lane]` must have uniform length `nrhs * self.dim()` (with `nrhs == 1` for
    /// standard single-RHS solves or column-major `n × nrhs` blocks for multi-RHS solves).
    /// `x_out` must have length `values_per_circuit.len()`; each `x_out[lane]` is resized only if
    /// its length differs from `nrhs * self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems, or
    /// [`SolveError::DimensionMismatch`] if any slice count or length is incompatible with the
    /// prepared sparsity pattern.
    pub fn factor_and_solve_batch_f64(
        &mut self,
        values_per_circuit: &[&[f64]],
        rhs_per_circuit: &[&[f64]],
        x_out: &mut [Vec<f64>],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;

        let batch_size = values_per_circuit.len();

        if rhs_per_circuit.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (rhs_per_circuit.len(), 1),
            });
        }

        if x_out.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (x_out.len(), 1),
            });
        }

        if batch_size == 0 {
            return Ok(self.empty_report(0, 1));
        }

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let first_rhs_len = rhs_per_circuit[0].len();
        let nrhs = if n == 0 {
            if first_rhs_len == 0 { 1 } else { 0 }
        } else {
            if !first_rhs_len.is_multiple_of(n) {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (first_rhs_len, 1),
                });
            }
            first_rhs_len / n
        };

        for (vals, rhs) in values_per_circuit.iter().zip(rhs_per_circuit.iter()) {
            if vals.len() != nnz {
                return Err(SolveError::DimensionMismatch {
                    expected: (nnz, 1),
                    actual: (vals.len(), 1),
                });
            }

            if rhs.len() != first_rhs_len {
                return Err(SolveError::DimensionMismatch {
                    expected: (first_rhs_len, 1),
                    actual: (rhs.len(), 1),
                });
            }
        }

        for dst in x_out.iter_mut() {
            if dst.len() != first_rhs_len {
                dst.resize(first_rhs_len, 0.0_f64);
            }
        }

        let input = PerCircuitInput {
            values: values_per_circuit,
            rhs: rhs_per_circuit,
        };
        let mut output = PerCircuitOutput { out: x_out };

        self.execute_factor_and_solve_real(batch_size, nrhs, &input, &mut output)
    }

    /// Zero-allocation contiguous-slice real `f64` batched sparse LU factorization and solve.
    ///
    /// - `values_batch` is flat `[lane][nnz]` with length `batch_size * self.nnz_pattern()`.
    /// - `rhs_batch` and `x_out` are flat `[lane][col][orig_row]` with length
    ///   `batch_size * nrhs * self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// any slice length differs from the required contiguous size.
    pub fn factor_and_solve_contiguous_f64(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        values_batch: &[f64],
        rhs_batch: &[f64],
        x_out: &mut [f64],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;
        self.validate_contiguous_args(
            batch_size,
            nrhs,
            values_batch.len(),
            rhs_batch.len(),
            x_out.len(),
        )?;

        if batch_size == 0 {
            return Ok(self.empty_report(0, nrhs));
        }

        let input = ContiguousInput {
            nnz: self.host.nnz_pattern,
            nr: self.host.dim * nrhs,
            values: values_batch,
            rhs: rhs_batch,
        };
        let mut output = ContiguousOutput {
            nr: self.host.dim * nrhs,
            out: x_out,
        };

        self.execute_factor_and_solve_real(batch_size, nrhs, &input, &mut output)
    }

    /// Factor `batch_size` real `f64` sparse circuits ONCE into persistent VRAM factor slots.
    ///
    /// Subsequent [`Self::solve_vram_f64`] calls solve any number of right-hand-side sweeps
    /// directly against the GPU-resident `L`/`U` factors without re-uploading or re-factoring the
    /// matrices.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for complex systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `values_batch.len() != batch_size * self.nnz_pattern()`.
    pub fn factor_vram_f64(
        &mut self,
        batch_size: usize,
        values_batch: &[f64],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;

        let expected_vals = batch_size
            .checked_mul(self.host.nnz_pattern)
            .ok_or(SolveError::OutOfRange)?;

        if values_batch.len() != expected_vals {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_vals, 1),
                actual: (values_batch.len(), 1),
            });
        }

        self.host.vram_factored_batch = batch_size;
        self.host.vram_cpu_lus_f64.clear();

        if batch_size == 0 || self.host.dim == 0 {
            self.host.vram_factored_stride = batch_size.next_multiple_of(32);
            self.host.vram_gpu_status.clear();
            self.host.vram_gpu_status.resize(batch_size, 1);
            self.host.vram_lane_state.clear();
            self.host
                .vram_lane_state
                .resize(batch_size, VramLaneState::GpuFactored);
            self.host.vram_values_f64.clear();
            return Ok(self.empty_report(batch_size, 0));
        }

        // Retain original FP64 values in a reusable buffer for optional solve_vram polish and
        // CPU fallback without reallocating across sweeps of the same size.
        self.host.vram_values_f64.clear();
        self.host.vram_values_f64.extend_from_slice(values_batch);

        self.host.vram_gpu_status.clear();
        self.host.vram_gpu_status.resize(batch_size, 0);
        self.host.vram_lane_state.clear();
        self.host
            .vram_lane_state
            .resize(batch_size, VramLaneState::Singular);

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();
        let stride = batch_size.next_multiple_of(32);
        self.host.vram_factored_stride = stride;

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_vram_capacity(nnz, num_slots, batch_size, &mut self.vram_reallocations)
                .is_ok()
        {
            let io_precision = if gpu.schedule.use_gpu_ir {
                self.host.options.precision.to_ds_domain()
            } else {
                self.host.options.precision
            };
            pack_vals_real_contiguous(
                io_precision,
                gpu.schedule.use_coop_sram,
                values_batch,
                batch_size,
                nnz,
                &mut gpu.vram.vals_in,
            );

            let params = BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: batch_size as u32,
                slot_stride: stride as u32,
                work_stride: 1,
                lane_offset: 0,
                nrhs: 0,
                min_pivot_f32: self.host.options.min_pivot_abs as f32,
                mode: MODE_FACTOR_ONLY,
                write_slots: 1,
                has_val_pos: u32::from(!self.host.csr_map.val_pos.is_empty()),
                target_berr_f32: self.host.options.target_berr as f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            if let Ok(gpu_us) = gpu.schedule.dispatch_timed(
                &gpu.vram.vals_in,
                &gpu.vram.slots,
                &gpu.vram.dummy_rhs,
                &gpu.vram.dummy_rhs,
                &gpu.vram.status,
                params,
            ) {
                let status = gpu.vram.status.as_slice::<u32>(batch_size);
                let mut converged = 0usize;
                let mut fallback = 0usize;
                let mut singular_lanes = Vec::new();

                for (lane, &st) in status.iter().enumerate() {
                    if st >= 1 {
                        self.host.vram_gpu_status[lane] = 1;
                        self.host.vram_lane_state[lane] = VramLaneState::GpuFactored;
                        converged += 1;
                    } else {
                        let vals_lane = &values_batch[lane * nnz..(lane + 1) * nnz];

                        match self.host.factor_cpu_fallback_lane_real(lane, vals_lane) {
                            VramLaneState::CpuTapeFactored => {
                                self.host.vram_lane_state[lane] = VramLaneState::CpuTapeFactored;
                                converged += 1;
                                fallback += 1;
                            }
                            VramLaneState::CpuSparseLuFactored => {
                                self.host.vram_lane_state[lane] =
                                    VramLaneState::CpuSparseLuFactored;
                                converged += 1;
                                fallback += 1;
                            }
                            VramLaneState::Singular | VramLaneState::GpuFactored => {
                                self.host.vram_lane_state[lane] = VramLaneState::Singular;
                                singular_lanes.push(lane);
                            }
                        }
                    }
                }

                return Ok(BatchedSparseLuReport {
                    batch_size,
                    nrhs: 0,
                    dim: n,
                    nnz_pattern: nnz,
                    num_btf_blocks: self.host.num_btf_blocks,
                    num_factor_slots: num_slots,
                    gpu_flights_submitted: 1,
                    overlapped_chunks: 0,
                    converged_lanes: converged,
                    polished_lanes: 0,
                    fallback_lanes: fallback,
                    singular_lanes,
                    max_backward_error: 0.0,
                    used_gpu: true,
                    total_gpu_us: gpu_us,
                });
            }
        }

        // Full CPU fallback for `factor_vram_f64`.
        let needed_cpu_slots = batch_size
            .checked_mul(num_slots)
            .ok_or(SolveError::OutOfRange)?;
        self.host.vram_cpu_slots_re.resize(needed_cpu_slots, 0.0);

        let mut converged = 0usize;
        let mut singular_lanes = Vec::new();

        for lane in 0..batch_size {
            let vals_lane = &values_batch[lane * nnz..(lane + 1) * nnz];
            let state = self.host.factor_cpu_fallback_lane_real(lane, vals_lane);
            self.host.vram_lane_state[lane] = state;

            if matches!(
                state,
                VramLaneState::CpuTapeFactored | VramLaneState::CpuSparseLuFactored
            ) {
                converged += 1;
            } else {
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs: 0,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: 0,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: 0.0,
            used_gpu: false,
            total_gpu_us: 0,
        })
    }

    /// Solve `nrhs` right-hand sides per circuit directly from persistent VRAM factors produced by
    /// [`Self::factor_vram_f64`] without re-uploading or re-factoring the sparse matrices.
    ///
    /// Uses double-buffered ping-pong [`MetalFlight`] pipelining against the read-only VRAM factor
    /// arena when `batch_size > options.chunk_size`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared for complex systems,
    /// [`SolveError::InvalidFactorization`] if [`Self::factor_vram_f64`] has not been called,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `rhs_batch` or `x_out` length differs from `factored_vram_batch_size * nrhs * dim`.
    pub fn solve_vram_f64(
        &mut self,
        nrhs: usize,
        rhs_batch: &[f64],
        x_out: &mut [f64],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;

        let batch_size = self.host.vram_factored_batch;

        if self.host.vram_lane_state.len() != batch_size
            || (batch_size == 0 && self.host.vram_factored_stride == 0)
        {
            return Err(SolveError::InvalidFactorization);
        }

        let expected_rhs = batch_size
            .checked_mul(nrhs)
            .and_then(|v| v.checked_mul(self.host.dim))
            .ok_or(SolveError::OutOfRange)?;

        if rhs_batch.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (rhs_batch.len(), 1),
            });
        }

        if x_out.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (x_out.len(), 1),
            });
        }

        if batch_size == 0 || self.host.dim == 0 || nrhs == 0 {
            return Ok(self.empty_report(batch_size, nrhs));
        }

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();
        let chunk_size = self.host.options.chunk_size.min(batch_size).max(1);
        let vram_stride = self.host.vram_factored_stride;

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_ping_pong_capacity(
                    n,
                    nnz,
                    num_slots,
                    chunk_size,
                    nrhs,
                    &mut self.vram_reallocations,
                )
                .is_ok()
        {
            let host = &mut self.host;
            let precision = host.options.precision;
            let schedule = &gpu.schedule;
            let vram_slots = &gpu.vram.slots;
            let vram_dummy_vals = &gpu.vram.vals_in;
            let [slot0, slot1] = &mut gpu.ping_pong;

            let num_chunks = batch_size.div_ceil(chunk_size);
            let work_stride = chunk_size.next_multiple_of(32);

            let chunk_range = |c: usize| -> (usize, usize) {
                let start = c * chunk_size;
                let len = (batch_size - start).min(chunk_size);
                (start, len)
            };

            let mut gpu_flights_submitted = 0usize;
            let mut overlapped_chunks = 0usize;
            let mut converged_lanes = 0usize;
            let mut polished_lanes = 0usize;
            let mut fallback_lanes = 0usize;
            let mut singular_lanes = Vec::new();
            let mut max_berr = 0.0_f64;
            let mut total_gpu_us = 0u64;

            let min_pivot_f32 = host.options.min_pivot_abs as f32;
            let target_berr_f32 = host.options.target_berr as f32;
            let has_val_pos = u32::from(!host.csr_map.val_pos.is_empty());
            let use_coop_sram = schedule.use_coop_sram;
            let io_precision = if schedule.use_gpu_ir {
                precision.to_ds_domain()
            } else {
                precision
            };
            let make_params = |start: usize, len: usize| BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: len as u32,
                slot_stride: vram_stride as u32,
                work_stride: work_stride as u32,
                lane_offset: start as u32,
                nrhs: nrhs as u32,
                min_pivot_f32,
                mode: MODE_SOLVE_ONLY,
                write_slots: 0,
                has_val_pos,
                target_berr_f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            let pack_chunk =
                |slot: &mut MetalChunkSlot, gpu_status: &[u32], start: usize, len: usize| {
                    pack_rhs_real_contiguous(
                        io_precision,
                        use_coop_sram,
                        rhs_batch,
                        start,
                        len,
                        n * nrhs,
                        &mut slot.rhs_io,
                    );
                    slot.status
                        .as_mut_slice::<u32>(len)
                        .copy_from_slice(&gpu_status[start..start + len]);
                };

            let mut finish_chunk = |host: &mut SparseHostState,
                                    slot: &MetalChunkSlot,
                                    start: usize,
                                    len: usize,
                                    x_dst: &mut [f64]| {
                let status = slot.status.as_slice::<u32>(len);
                let stats = host.polish_vram_chunk_real(
                    precision,
                    start,
                    len,
                    nrhs,
                    vram_stride,
                    rhs_batch,
                    x_dst,
                    status,
                    vram_slots,
                    &slot.rhs_io,
                    &mut singular_lanes,
                );
                converged_lanes += stats.converged;
                polished_lanes += stats.polished;
                fallback_lanes += stats.fallback;

                if stats.max_berr > max_berr {
                    max_berr = stats.max_berr;
                }
            };

            let (start0, len0) = chunk_range(0);
            pack_chunk(slot0, &host.vram_gpu_status, start0, len0);
            slot0.set_params(make_params(start0, len0));

            let mut b0: Option<SlotBindings<'_>> = None;
            let mut b1: Option<SlotBindings<'_>> = None;
            let b0_ref = b0.insert(schedule.bind_buffers(
                vram_dummy_vals,
                vram_slots,
                &slot0.rhs_io,
                &slot0.rhs_work,
                &slot0.status,
                &slot0.params,
            ));

            if let Ok(mut flight0) = schedule.dispatch_bound_async(b0_ref, len0, true) {
                gpu_flights_submitted += 1;
                let mut cur_chunk = 0usize;
                let mut gpu_failed = false;

                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_chunk(slot1, &host.vram_gpu_status, next_start, next_len);
                        slot1.set_params(make_params(next_start, next_len));
                        let b1_ref = b1.insert(schedule.bind_buffers(
                            vram_dummy_vals,
                            vram_slots,
                            &slot1.rhs_io,
                            &slot1.rhs_work,
                            &slot1.status,
                            &slot1.params,
                        ));

                        let Ok(flight1) = schedule.dispatch_bound_async(b1_ref, next_len, true)
                        else {
                            let _ = flight0.wait();
                            gpu_failed = true;
                            break;
                        };
                        gpu_flights_submitted += 1;

                        let Ok(r0) = flight0.wait() else {
                            let _ = flight1.wait();
                            gpu_failed = true;
                            break;
                        };
                        b0 = None;
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(host, slot0, cur_start, cur_len, x_out);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;

                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_chunk(slot0, &host.vram_gpu_status, nn_start, nn_len);
                            slot0.set_params(make_params(nn_start, nn_len));
                            let b0_ref = b0.insert(schedule.bind_buffers(
                                vram_dummy_vals,
                                vram_slots,
                                &slot0.rhs_io,
                                &slot0.rhs_work,
                                &slot0.status,
                                &slot0.params,
                            ));

                            let Ok(f0_next) = schedule.dispatch_bound_async(b0_ref, nn_len, true)
                            else {
                                let _ = flight1.wait();
                                gpu_failed = true;
                                break;
                            };
                            flight0 = f0_next;
                            gpu_flights_submitted += 1;

                            let Ok(r1) = flight1.wait() else {
                                let _ = flight0.wait();
                                gpu_failed = true;
                                break;
                            };
                            b1 = None;
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(host, slot1, next_start, next_len, x_out);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            let Ok(r1) = flight1.wait() else {
                                gpu_failed = true;
                                break;
                            };
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(host, slot1, next_start, next_len, x_out);
                            break;
                        }
                    } else {
                        let Ok(r0) = flight0.wait() else {
                            gpu_failed = true;
                            break;
                        };
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(host, slot0, cur_start, cur_len, x_out);
                        break;
                    }
                }

                if !gpu_failed {
                    return Ok(BatchedSparseLuReport {
                        batch_size,
                        nrhs,
                        dim: n,
                        nnz_pattern: nnz,
                        num_btf_blocks: host.num_btf_blocks,
                        num_factor_slots: num_slots,
                        gpu_flights_submitted,
                        overlapped_chunks,
                        converged_lanes,
                        polished_lanes,
                        fallback_lanes,
                        singular_lanes,
                        max_backward_error: max_berr,
                        used_gpu: true,
                        total_gpu_us,
                    });
                }
            }
        }

        // Full CPU solve against pre-factored host factors.
        let mut converged = 0usize;
        let mut polished = 0usize;
        let mut singular_lanes = Vec::new();
        let mut max_berr = 0.0_f64;
        let nr = n * nrhs;

        for lane in 0..batch_size {
            let rhs_lane = &rhs_batch[lane * nr..(lane + 1) * nr];
            let x_lane = &mut x_out[lane * nr..(lane + 1) * nr];

            let (ok, lane_pol, lane_berr) = self
                .host
                .solve_vram_cpu_lane_real(lane, nrhs, rhs_lane, x_lane);

            if ok {
                converged += 1;
                if lane_pol {
                    polished += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            } else {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: polished,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: max_berr,
            used_gpu: false,
            total_gpu_us: 0,
        })
    }

    /// Factor and solve a batch of complex `Complex<f64>` RF/AC sparse circuits provided as
    /// per-circuit slices.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for real systems, or
    /// [`SolveError::DimensionMismatch`] if any slice count or length is incompatible with the
    /// prepared sparsity pattern.
    pub fn factor_and_solve_batch_complex64(
        &mut self,
        values_per_circuit: &[&[Complex<f64>]],
        rhs_per_circuit: &[&[Complex<f64>]],
        x_out: &mut [Vec<Complex<f64>>],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;

        let batch_size = values_per_circuit.len();

        if rhs_per_circuit.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (rhs_per_circuit.len(), 1),
            });
        }

        if x_out.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (x_out.len(), 1),
            });
        }

        if batch_size == 0 {
            return Ok(self.empty_report(0, 1));
        }

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let first_rhs_len = rhs_per_circuit[0].len();
        let nrhs = if n == 0 {
            if first_rhs_len == 0 { 1 } else { 0 }
        } else {
            if !first_rhs_len.is_multiple_of(n) {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (first_rhs_len, 1),
                });
            }
            first_rhs_len / n
        };

        for (vals, rhs) in values_per_circuit.iter().zip(rhs_per_circuit.iter()) {
            if vals.len() != nnz {
                return Err(SolveError::DimensionMismatch {
                    expected: (nnz, 1),
                    actual: (vals.len(), 1),
                });
            }

            if rhs.len() != first_rhs_len {
                return Err(SolveError::DimensionMismatch {
                    expected: (first_rhs_len, 1),
                    actual: (rhs.len(), 1),
                });
            }
        }

        for dst in x_out.iter_mut() {
            if dst.len() != first_rhs_len {
                dst.resize(first_rhs_len, Complex::<f64>::ZERO);
            }
        }

        let input = PerCircuitInput {
            values: values_per_circuit,
            rhs: rhs_per_circuit,
        };
        let mut output = PerCircuitOutput { out: x_out };

        self.execute_factor_and_solve_complex(batch_size, nrhs, &input, &mut output)
    }

    /// Zero-allocation contiguous-slice complex `Complex<f64>` RF/AC batched sparse LU
    /// factorization and solve.
    ///
    /// - `values_batch` is flat `[lane][nnz]` with length `batch_size * self.nnz_pattern()`.
    /// - `rhs_batch` and `x_out` are flat `[lane][col][orig_row]` with length
    ///   `batch_size * nrhs * self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if this engine was prepared for real systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// any slice length differs from the required contiguous size.
    pub fn factor_and_solve_contiguous_complex64(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        values_batch: &[Complex<f64>],
        rhs_batch: &[Complex<f64>],
        x_out: &mut [Complex<f64>],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;
        self.validate_contiguous_args(
            batch_size,
            nrhs,
            values_batch.len(),
            rhs_batch.len(),
            x_out.len(),
        )?;

        if batch_size == 0 {
            return Ok(self.empty_report(0, nrhs));
        }

        let input = ContiguousInput {
            nnz: self.host.nnz_pattern,
            nr: self.host.dim * nrhs,
            values: values_batch,
            rhs: rhs_batch,
        };
        let mut output = ContiguousOutput {
            nr: self.host.dim * nrhs,
            out: x_out,
        };

        self.execute_factor_and_solve_complex(batch_size, nrhs, &input, &mut output)
    }

    /// Factor `batch_size` complex `Complex<f64>` RF/AC sparse circuits ONCE into persistent VRAM
    /// factor slots for repeated [`Self::solve_vram_complex64`] sweeps.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared for real systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `values_batch.len() != batch_size * self.nnz_pattern()`.
    pub fn factor_vram_complex64(
        &mut self,
        batch_size: usize,
        values_batch: &[Complex<f64>],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;

        let expected_vals = batch_size
            .checked_mul(self.host.nnz_pattern)
            .ok_or(SolveError::OutOfRange)?;

        if values_batch.len() != expected_vals {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_vals, 1),
                actual: (values_batch.len(), 1),
            });
        }

        self.host.vram_factored_batch = batch_size;
        self.host.vram_cpu_lus_c64.clear();

        if batch_size == 0 || self.host.dim == 0 {
            self.host.vram_factored_stride = batch_size.next_multiple_of(32);
            self.host.vram_gpu_status.clear();
            self.host.vram_gpu_status.resize(batch_size, 1);
            self.host.vram_lane_state.clear();
            self.host
                .vram_lane_state
                .resize(batch_size, VramLaneState::GpuFactored);
            self.host.vram_values_c64.clear();
            return Ok(self.empty_report(batch_size, 0));
        }

        self.host.vram_values_c64.clear();
        self.host.vram_values_c64.extend_from_slice(values_batch);

        self.host.vram_gpu_status.clear();
        self.host.vram_gpu_status.resize(batch_size, 0);
        self.host.vram_lane_state.clear();
        self.host
            .vram_lane_state
            .resize(batch_size, VramLaneState::Singular);

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();
        let stride = batch_size.next_multiple_of(32);
        self.host.vram_factored_stride = stride;

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_vram_capacity(nnz, num_slots, batch_size, &mut self.vram_reallocations)
                .is_ok()
        {
            let io_precision = if gpu.schedule.use_gpu_ir {
                self.host.options.precision.to_ds_domain()
            } else {
                self.host.options.precision
            };
            pack_vals_complex_contiguous(
                io_precision,
                gpu.schedule.use_coop_sram,
                values_batch,
                batch_size,
                nnz,
                &mut gpu.vram.vals_in,
            );

            let params = BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: batch_size as u32,
                slot_stride: stride as u32,
                work_stride: 1,
                lane_offset: 0,
                nrhs: 0,
                min_pivot_f32: self.host.options.min_pivot_abs as f32,
                mode: MODE_FACTOR_ONLY,
                write_slots: 1,
                has_val_pos: u32::from(!self.host.csr_map.val_pos.is_empty()),
                target_berr_f32: self.host.options.target_berr as f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            if let Ok(gpu_us) = gpu.schedule.dispatch_timed(
                &gpu.vram.vals_in,
                &gpu.vram.slots,
                &gpu.vram.dummy_rhs,
                &gpu.vram.dummy_rhs,
                &gpu.vram.status,
                params,
            ) {
                let status = gpu.vram.status.as_slice::<u32>(batch_size);
                let mut converged = 0usize;
                let mut fallback = 0usize;
                let mut singular_lanes = Vec::new();

                for (lane, &st) in status.iter().enumerate() {
                    if st >= 1 {
                        self.host.vram_gpu_status[lane] = 1;
                        self.host.vram_lane_state[lane] = VramLaneState::GpuFactored;
                        converged += 1;
                    } else {
                        let vals_lane = &values_batch[lane * nnz..(lane + 1) * nnz];

                        match self.host.factor_cpu_fallback_lane_complex(lane, vals_lane) {
                            VramLaneState::CpuTapeFactored => {
                                self.host.vram_lane_state[lane] = VramLaneState::CpuTapeFactored;
                                converged += 1;
                                fallback += 1;
                            }
                            VramLaneState::CpuSparseLuFactored => {
                                self.host.vram_lane_state[lane] =
                                    VramLaneState::CpuSparseLuFactored;
                                converged += 1;
                                fallback += 1;
                            }
                            VramLaneState::Singular | VramLaneState::GpuFactored => {
                                self.host.vram_lane_state[lane] = VramLaneState::Singular;
                                singular_lanes.push(lane);
                            }
                        }
                    }
                }

                return Ok(BatchedSparseLuReport {
                    batch_size,
                    nrhs: 0,
                    dim: n,
                    nnz_pattern: nnz,
                    num_btf_blocks: self.host.num_btf_blocks,
                    num_factor_slots: num_slots,
                    gpu_flights_submitted: 1,
                    overlapped_chunks: 0,
                    converged_lanes: converged,
                    polished_lanes: 0,
                    fallback_lanes: fallback,
                    singular_lanes,
                    max_backward_error: 0.0,
                    used_gpu: true,
                    total_gpu_us: gpu_us,
                });
            }
        }

        // Full CPU fallback for `factor_vram_complex64`.
        let needed_cpu_slots = batch_size
            .checked_mul(num_slots)
            .ok_or(SolveError::OutOfRange)?;
        self.host.vram_cpu_slots_re.resize(needed_cpu_slots, 0.0);
        self.host.vram_cpu_slots_im.resize(needed_cpu_slots, 0.0);

        let mut converged = 0usize;
        let mut singular_lanes = Vec::new();

        for lane in 0..batch_size {
            let vals_lane = &values_batch[lane * nnz..(lane + 1) * nnz];
            let state = self.host.factor_cpu_fallback_lane_complex(lane, vals_lane);
            self.host.vram_lane_state[lane] = state;

            if matches!(
                state,
                VramLaneState::CpuTapeFactored | VramLaneState::CpuSparseLuFactored
            ) {
                converged += 1;
            } else {
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs: 0,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: 0,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: 0.0,
            used_gpu: false,
            total_gpu_us: 0,
        })
    }

    /// Solve `nrhs` complex right-hand sides per circuit directly from persistent VRAM factors
    /// produced by [`Self::factor_vram_complex64`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared for real systems,
    /// [`SolveError::InvalidFactorization`] if [`Self::factor_vram_complex64`] has not been called,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `rhs_batch` or `x_out` length differs from `factored_vram_batch_size * nrhs * dim`.
    pub fn solve_vram_complex64(
        &mut self,
        nrhs: usize,
        rhs_batch: &[Complex<f64>],
        x_out: &mut [Complex<f64>],
    ) -> Result<BatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;

        let batch_size = self.host.vram_factored_batch;

        if self.host.vram_lane_state.len() != batch_size
            || (batch_size == 0 && self.host.vram_factored_stride == 0)
        {
            return Err(SolveError::InvalidFactorization);
        }

        let expected_rhs = batch_size
            .checked_mul(nrhs)
            .and_then(|v| v.checked_mul(self.host.dim))
            .ok_or(SolveError::OutOfRange)?;

        if rhs_batch.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (rhs_batch.len(), 1),
            });
        }

        if x_out.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (x_out.len(), 1),
            });
        }

        if batch_size == 0 || self.host.dim == 0 || nrhs == 0 {
            return Ok(self.empty_report(batch_size, nrhs));
        }

        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();
        let chunk_size = self.host.options.chunk_size.min(batch_size).max(1);
        let vram_stride = self.host.vram_factored_stride;

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_ping_pong_capacity(
                    n,
                    nnz,
                    num_slots,
                    chunk_size,
                    nrhs,
                    &mut self.vram_reallocations,
                )
                .is_ok()
        {
            let host = &mut self.host;
            let precision = host.options.precision;
            let schedule = &gpu.schedule;
            let vram_slots = &gpu.vram.slots;
            let vram_dummy_vals = &gpu.vram.vals_in;
            let [slot0, slot1] = &mut gpu.ping_pong;

            let num_chunks = batch_size.div_ceil(chunk_size);
            let work_stride = chunk_size.next_multiple_of(32);

            let chunk_range = |c: usize| -> (usize, usize) {
                let start = c * chunk_size;
                let len = (batch_size - start).min(chunk_size);
                (start, len)
            };

            let mut gpu_flights_submitted = 0usize;
            let mut overlapped_chunks = 0usize;
            let mut converged_lanes = 0usize;
            let mut polished_lanes = 0usize;
            let mut fallback_lanes = 0usize;
            let mut singular_lanes = Vec::new();
            let mut max_berr = 0.0_f64;
            let mut total_gpu_us = 0u64;

            let min_pivot_f32 = host.options.min_pivot_abs as f32;
            let target_berr_f32 = host.options.target_berr as f32;
            let has_val_pos = u32::from(!host.csr_map.val_pos.is_empty());
            let use_coop_sram = schedule.use_coop_sram;
            let io_precision = if schedule.use_gpu_ir {
                precision.to_ds_domain()
            } else {
                precision
            };
            let make_params = |start: usize, len: usize| BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: len as u32,
                slot_stride: vram_stride as u32,
                work_stride: work_stride as u32,
                lane_offset: start as u32,
                nrhs: nrhs as u32,
                min_pivot_f32,
                mode: MODE_SOLVE_ONLY,
                write_slots: 0,
                has_val_pos,
                target_berr_f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            let pack_chunk =
                |slot: &mut MetalChunkSlot, gpu_status: &[u32], start: usize, len: usize| {
                    pack_rhs_complex_contiguous(
                        io_precision,
                        use_coop_sram,
                        rhs_batch,
                        start,
                        len,
                        n * nrhs,
                        &mut slot.rhs_io,
                    );
                    slot.status
                        .as_mut_slice::<u32>(len)
                        .copy_from_slice(&gpu_status[start..start + len]);
                };

            let mut finish_chunk = |host: &mut SparseHostState,
                                    slot: &MetalChunkSlot,
                                    start: usize,
                                    len: usize,
                                    x_dst: &mut [Complex<f64>]| {
                let status = slot.status.as_slice::<u32>(len);
                let stats = host.polish_vram_chunk_complex(
                    precision,
                    start,
                    len,
                    nrhs,
                    vram_stride,
                    rhs_batch,
                    x_dst,
                    status,
                    vram_slots,
                    &slot.rhs_io,
                    &mut singular_lanes,
                );
                converged_lanes += stats.converged;
                polished_lanes += stats.polished;
                fallback_lanes += stats.fallback;

                if stats.max_berr > max_berr {
                    max_berr = stats.max_berr;
                }
            };

            let (start0, len0) = chunk_range(0);
            pack_chunk(slot0, &host.vram_gpu_status, start0, len0);
            slot0.set_params(make_params(start0, len0));

            let mut b0: Option<SlotBindings<'_>> = None;
            let mut b1: Option<SlotBindings<'_>> = None;
            let b0_ref = b0.insert(schedule.bind_buffers(
                vram_dummy_vals,
                vram_slots,
                &slot0.rhs_io,
                &slot0.rhs_work,
                &slot0.status,
                &slot0.params,
            ));

            if let Ok(mut flight0) = schedule.dispatch_bound_async(b0_ref, len0, true) {
                gpu_flights_submitted += 1;
                let mut cur_chunk = 0usize;
                let mut gpu_failed = false;

                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_chunk(slot1, &host.vram_gpu_status, next_start, next_len);
                        slot1.set_params(make_params(next_start, next_len));
                        let b1_ref = b1.insert(schedule.bind_buffers(
                            vram_dummy_vals,
                            vram_slots,
                            &slot1.rhs_io,
                            &slot1.rhs_work,
                            &slot1.status,
                            &slot1.params,
                        ));

                        let Ok(flight1) = schedule.dispatch_bound_async(b1_ref, next_len, true)
                        else {
                            let _ = flight0.wait();
                            gpu_failed = true;
                            break;
                        };
                        gpu_flights_submitted += 1;

                        let Ok(r0) = flight0.wait() else {
                            let _ = flight1.wait();
                            gpu_failed = true;
                            break;
                        };
                        b0 = None;
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(host, slot0, cur_start, cur_len, x_out);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;

                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_chunk(slot0, &host.vram_gpu_status, nn_start, nn_len);
                            slot0.set_params(make_params(nn_start, nn_len));
                            let b0_ref = b0.insert(schedule.bind_buffers(
                                vram_dummy_vals,
                                vram_slots,
                                &slot0.rhs_io,
                                &slot0.rhs_work,
                                &slot0.status,
                                &slot0.params,
                            ));

                            let Ok(f0_next) = schedule.dispatch_bound_async(b0_ref, nn_len, true)
                            else {
                                let _ = flight1.wait();
                                gpu_failed = true;
                                break;
                            };
                            flight0 = f0_next;
                            gpu_flights_submitted += 1;

                            let Ok(r1) = flight1.wait() else {
                                let _ = flight0.wait();
                                gpu_failed = true;
                                break;
                            };
                            b1 = None;
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(host, slot1, next_start, next_len, x_out);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            let Ok(r1) = flight1.wait() else {
                                gpu_failed = true;
                                break;
                            };
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(host, slot1, next_start, next_len, x_out);
                            break;
                        }
                    } else {
                        let Ok(r0) = flight0.wait() else {
                            gpu_failed = true;
                            break;
                        };
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(host, slot0, cur_start, cur_len, x_out);
                        break;
                    }
                }

                if !gpu_failed {
                    return Ok(BatchedSparseLuReport {
                        batch_size,
                        nrhs,
                        dim: n,
                        nnz_pattern: nnz,
                        num_btf_blocks: host.num_btf_blocks,
                        num_factor_slots: num_slots,
                        gpu_flights_submitted,
                        overlapped_chunks,
                        converged_lanes,
                        polished_lanes,
                        fallback_lanes,
                        singular_lanes,
                        max_backward_error: max_berr,
                        used_gpu: true,
                        total_gpu_us,
                    });
                }
            }
        }

        // Full CPU solve against pre-factored host factors.
        let mut converged = 0usize;
        let mut polished = 0usize;
        let mut singular_lanes = Vec::new();
        let mut max_berr = 0.0_f64;
        let nr = n * nrhs;

        for lane in 0..batch_size {
            let rhs_lane = &rhs_batch[lane * nr..(lane + 1) * nr];
            let x_lane = &mut x_out[lane * nr..(lane + 1) * nr];

            let (ok, lane_pol, lane_berr) = self
                .host
                .solve_vram_cpu_lane_complex(lane, nrhs, rhs_lane, x_lane);

            if ok {
                converged += 1;
                if lane_pol {
                    polished += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            } else {
                x_lane.fill(Complex::<f64>::ZERO);
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: polished,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: max_berr,
            used_gpu: false,
            total_gpu_us: 0,
        })
    }

    fn ensure_domain(&self, expect_complex: bool) -> Result<(), SolveError> {
        if self.host.is_complex != expect_complex {
            return Err(SolveError::InvalidOption {
                name: "precision",
                requirement: if expect_complex {
                    "engine prepared for Complex<f64> systems"
                } else {
                    "engine prepared for real f64 systems"
                },
            });
        }
        Ok(())
    }

    fn validate_contiguous_args(
        &self,
        batch_size: usize,
        nrhs: usize,
        vals_len: usize,
        rhs_len: usize,
        out_len: usize,
    ) -> Result<(), SolveError> {
        let expected_vals = batch_size
            .checked_mul(self.host.nnz_pattern)
            .ok_or(SolveError::OutOfRange)?;

        if vals_len != expected_vals {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_vals, 1),
                actual: (vals_len, 1),
            });
        }

        let expected_rhs = batch_size
            .checked_mul(nrhs)
            .and_then(|v| v.checked_mul(self.host.dim))
            .ok_or(SolveError::OutOfRange)?;

        if rhs_len != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (rhs_len, 1),
            });
        }

        if out_len != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (out_len, 1),
            });
        }

        Ok(())
    }

    fn empty_report(&self, batch_size: usize, nrhs: usize) -> BatchedSparseLuReport {
        BatchedSparseLuReport {
            batch_size,
            nrhs,
            dim: self.host.dim,
            nnz_pattern: self.host.nnz_pattern,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: self.host.tape.num_slots(),
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: batch_size,
            polished_lanes: 0,
            fallback_lanes: 0,
            singular_lanes: Vec::new(),
            max_backward_error: 0.0,
            used_gpu: false,
            total_gpu_us: 0,
        }
    }

    fn execute_factor_and_solve_real<I, O>(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        input: &I,
        output: &mut O,
    ) -> Result<BatchedSparseLuReport, SolveError>
    where
        I: BatchSliceInput<f64>,
        O: BatchSliceOutput<f64>,
    {
        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();

        if n == 0 {
            return Ok(self.empty_report(batch_size, nrhs));
        }

        let chunk_size = self.host.options.chunk_size.min(batch_size).max(1);
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_ping_pong_capacity(
                    n,
                    nnz,
                    num_slots,
                    chunk_size,
                    nrhs,
                    &mut self.vram_reallocations,
                )
                .is_ok()
        {
            let host = &mut self.host;
            let precision = host.options.precision;
            let schedule = &gpu.schedule;
            let [slot0, slot1] = &mut gpu.ping_pong;

            let num_chunks = batch_size.div_ceil(chunk_size);
            let chunk_stride = chunk_size.next_multiple_of(32);

            let chunk_range = |c: usize| -> (usize, usize) {
                let start = c * chunk_size;
                let len = (batch_size - start).min(chunk_size);
                (start, len)
            };

            let mut gpu_flights_submitted = 0usize;
            let mut overlapped_chunks = 0usize;
            let mut converged_lanes = 0usize;
            let mut polished_lanes = 0usize;
            let mut fallback_lanes = 0usize;
            let mut singular_lanes = Vec::new();
            let mut max_berr = 0.0_f64;
            let mut total_gpu_us = 0u64;

            let min_pivot_f32 = host.options.min_pivot_abs as f32;
            let target_berr_f32 = host.options.target_berr as f32;
            let has_val_pos = u32::from(!host.csr_map.val_pos.is_empty());
            let use_coop_sram = schedule.use_coop_sram;
            let io_precision = if schedule.use_gpu_ir {
                precision.to_ds_domain()
            } else {
                precision
            };
            let write_slots = !use_coop_sram
                || mode == MODE_FACTOR_ONLY
                || (!schedule.use_gpu_ir
                    && host.options.polish_fp64
                    && precision == BatchedSparsePrecision::Fp32);
            let make_params = |len: usize| BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: len as u32,
                slot_stride: chunk_stride as u32,
                work_stride: chunk_stride as u32,
                lane_offset: 0,
                nrhs: nrhs as u32,
                min_pivot_f32,
                mode,
                write_slots: u32::from(write_slots),
                has_val_pos,
                target_berr_f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            let pack_chunk = |slot: &mut MetalChunkSlot, start: usize, len: usize| {
                pack_chunk_real(
                    io_precision,
                    use_coop_sram,
                    input,
                    start,
                    len,
                    nnz,
                    n * nrhs,
                    slot,
                );
            };

            let mut finish_chunk =
                |slot: &MetalChunkSlot, start: usize, len: usize, out: &mut O| {
                    let stats = host.polish_stream_chunk_real(
                        precision,
                        write_slots,
                        start,
                        len,
                        nrhs,
                        chunk_stride,
                        input,
                        out,
                        slot,
                        &mut singular_lanes,
                    );
                    converged_lanes += stats.converged;
                    polished_lanes += stats.polished;
                    fallback_lanes += stats.fallback;

                    if stats.max_berr > max_berr {
                        max_berr = stats.max_berr;
                    }
                };

            let (start0, len0) = chunk_range(0);
            pack_chunk(slot0, start0, len0);
            slot0.set_params(make_params(len0));

            let mut b0: Option<SlotBindings<'_>> = None;
            let mut b1: Option<SlotBindings<'_>> = None;
            let b0_ref = b0.insert(schedule.bind_buffers(
                &slot0.vals_in,
                &slot0.slots,
                &slot0.rhs_io,
                &slot0.rhs_work,
                &slot0.status,
                &slot0.params,
            ));

            if let Ok(mut flight0) = schedule.dispatch_bound_async(b0_ref, len0, false) {
                gpu_flights_submitted += 1;
                let mut cur_chunk = 0usize;
                let mut gpu_failed = false;

                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_chunk(slot1, next_start, next_len);
                        slot1.set_params(make_params(next_len));
                        let b1_ref = b1.insert(schedule.bind_buffers(
                            &slot1.vals_in,
                            &slot1.slots,
                            &slot1.rhs_io,
                            &slot1.rhs_work,
                            &slot1.status,
                            &slot1.params,
                        ));

                        let Ok(flight1) = schedule.dispatch_bound_async(b1_ref, next_len, false)
                        else {
                            let _ = flight0.wait();
                            gpu_failed = true;
                            break;
                        };
                        gpu_flights_submitted += 1;

                        let Ok(r0) = flight0.wait() else {
                            let _ = flight1.wait();
                            gpu_failed = true;
                            break;
                        };
                        b0 = None;
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(slot0, cur_start, cur_len, output);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;

                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_chunk(slot0, nn_start, nn_len);
                            slot0.set_params(make_params(nn_len));
                            let b0_ref = b0.insert(schedule.bind_buffers(
                                &slot0.vals_in,
                                &slot0.slots,
                                &slot0.rhs_io,
                                &slot0.rhs_work,
                                &slot0.status,
                                &slot0.params,
                            ));

                            let Ok(f0_next) = schedule.dispatch_bound_async(b0_ref, nn_len, false)
                            else {
                                let _ = flight1.wait();
                                gpu_failed = true;
                                break;
                            };
                            flight0 = f0_next;
                            gpu_flights_submitted += 1;

                            let Ok(r1) = flight1.wait() else {
                                let _ = flight0.wait();
                                gpu_failed = true;
                                break;
                            };
                            b1 = None;
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(slot1, next_start, next_len, output);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            let Ok(r1) = flight1.wait() else {
                                gpu_failed = true;
                                break;
                            };
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(slot1, next_start, next_len, output);
                            break;
                        }
                    } else {
                        let Ok(r0) = flight0.wait() else {
                            gpu_failed = true;
                            break;
                        };
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(slot0, cur_start, cur_len, output);
                        break;
                    }
                }

                if !gpu_failed {
                    return Ok(BatchedSparseLuReport {
                        batch_size,
                        nrhs,
                        dim: n,
                        nnz_pattern: nnz,
                        num_btf_blocks: host.num_btf_blocks,
                        num_factor_slots: num_slots,
                        gpu_flights_submitted,
                        overlapped_chunks,
                        converged_lanes,
                        polished_lanes,
                        fallback_lanes,
                        singular_lanes,
                        max_backward_error: max_berr,
                        used_gpu: true,
                        total_gpu_us,
                    });
                }
            }
        }

        // Full CPU FP64 fallback path.
        let mut converged = 0usize;
        let mut polished = 0usize;
        let mut singular_lanes = Vec::new();
        let mut max_berr = 0.0_f64;

        for lane in 0..batch_size {
            let vals_lane = input.vals_lane(lane);
            let rhs_lane = input.rhs_lane(lane);
            let x_lane = output.lane_mut(lane);

            let (ok, lane_pol, lane_berr) = self
                .host
                .cpu_solve_lane_real(vals_lane, nrhs, rhs_lane, x_lane);

            if ok {
                converged += 1;
                if lane_pol {
                    polished += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            } else {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: polished,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: max_berr,
            used_gpu: false,
            total_gpu_us: 0,
        })
    }

    fn execute_factor_and_solve_complex<I, O>(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        input: &I,
        output: &mut O,
    ) -> Result<BatchedSparseLuReport, SolveError>
    where
        I: BatchSliceInput<Complex<f64>>,
        O: BatchSliceOutput<Complex<f64>>,
    {
        let n = self.host.dim;
        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();

        if n == 0 {
            return Ok(self.empty_report(batch_size, nrhs));
        }

        let chunk_size = self.host.options.chunk_size.min(batch_size).max(1);
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        if let Some(gpu) = self.gpu.as_mut()
            && gpu
                .ensure_ping_pong_capacity(
                    n,
                    nnz,
                    num_slots,
                    chunk_size,
                    nrhs,
                    &mut self.vram_reallocations,
                )
                .is_ok()
        {
            let host = &mut self.host;
            let precision = host.options.precision;
            let schedule = &gpu.schedule;
            let [slot0, slot1] = &mut gpu.ping_pong;

            let num_chunks = batch_size.div_ceil(chunk_size);
            let chunk_stride = chunk_size.next_multiple_of(32);

            let chunk_range = |c: usize| -> (usize, usize) {
                let start = c * chunk_size;
                let len = (batch_size - start).min(chunk_size);
                (start, len)
            };

            let mut gpu_flights_submitted = 0usize;
            let mut overlapped_chunks = 0usize;
            let mut converged_lanes = 0usize;
            let mut polished_lanes = 0usize;
            let mut fallback_lanes = 0usize;
            let mut singular_lanes = Vec::new();
            let mut max_berr = 0.0_f64;
            let mut total_gpu_us = 0u64;

            let min_pivot_f32 = host.options.min_pivot_abs as f32;
            let target_berr_f32 = host.options.target_berr as f32;
            let has_val_pos = u32::from(!host.csr_map.val_pos.is_empty());
            let use_coop_sram = schedule.use_coop_sram;
            let io_precision = if schedule.use_gpu_ir {
                precision.to_ds_domain()
            } else {
                precision
            };
            let write_slots = !use_coop_sram
                || mode == MODE_FACTOR_ONLY
                || (!schedule.use_gpu_ir
                    && host.options.polish_fp64
                    && precision == BatchedSparsePrecision::Complex32);
            let make_params = |len: usize| BatchedSparseLuParams {
                n: n as u32,
                nnz: nnz as u32,
                num_slots: num_slots as u32,
                batch_size: len as u32,
                slot_stride: chunk_stride as u32,
                work_stride: chunk_stride as u32,
                lane_offset: 0,
                nrhs: nrhs as u32,
                min_pivot_f32,
                mode,
                write_slots: u32::from(write_slots),
                has_val_pos,
                target_berr_f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            let pack_chunk = |slot: &mut MetalChunkSlot, start: usize, len: usize| {
                pack_chunk_complex(
                    io_precision,
                    use_coop_sram,
                    input,
                    start,
                    len,
                    nnz,
                    n * nrhs,
                    slot,
                );
            };

            let mut finish_chunk =
                |slot: &MetalChunkSlot, start: usize, len: usize, out: &mut O| {
                    let stats = host.polish_stream_chunk_complex(
                        precision,
                        write_slots,
                        start,
                        len,
                        nrhs,
                        chunk_stride,
                        input,
                        out,
                        slot,
                        &mut singular_lanes,
                    );
                    converged_lanes += stats.converged;
                    polished_lanes += stats.polished;
                    fallback_lanes += stats.fallback;

                    if stats.max_berr > max_berr {
                        max_berr = stats.max_berr;
                    }
                };

            let (start0, len0) = chunk_range(0);
            pack_chunk(slot0, start0, len0);
            slot0.set_params(make_params(len0));

            let mut b0: Option<SlotBindings<'_>> = None;
            let mut b1: Option<SlotBindings<'_>> = None;
            let b0_ref = b0.insert(schedule.bind_buffers(
                &slot0.vals_in,
                &slot0.slots,
                &slot0.rhs_io,
                &slot0.rhs_work,
                &slot0.status,
                &slot0.params,
            ));

            if let Ok(mut flight0) = schedule.dispatch_bound_async(b0_ref, len0, false) {
                gpu_flights_submitted += 1;
                let mut cur_chunk = 0usize;
                let mut gpu_failed = false;

                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_chunk(slot1, next_start, next_len);
                        slot1.set_params(make_params(next_len));
                        let b1_ref = b1.insert(schedule.bind_buffers(
                            &slot1.vals_in,
                            &slot1.slots,
                            &slot1.rhs_io,
                            &slot1.rhs_work,
                            &slot1.status,
                            &slot1.params,
                        ));

                        let Ok(flight1) = schedule.dispatch_bound_async(b1_ref, next_len, false)
                        else {
                            let _ = flight0.wait();
                            gpu_failed = true;
                            break;
                        };
                        gpu_flights_submitted += 1;

                        let Ok(r0) = flight0.wait() else {
                            let _ = flight1.wait();
                            gpu_failed = true;
                            break;
                        };
                        b0 = None;
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(slot0, cur_start, cur_len, output);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;

                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_chunk(slot0, nn_start, nn_len);
                            slot0.set_params(make_params(nn_len));
                            let b0_ref = b0.insert(schedule.bind_buffers(
                                &slot0.vals_in,
                                &slot0.slots,
                                &slot0.rhs_io,
                                &slot0.rhs_work,
                                &slot0.status,
                                &slot0.params,
                            ));

                            let Ok(f0_next) = schedule.dispatch_bound_async(b0_ref, nn_len, false)
                            else {
                                let _ = flight1.wait();
                                gpu_failed = true;
                                break;
                            };
                            flight0 = f0_next;
                            gpu_flights_submitted += 1;

                            let Ok(r1) = flight1.wait() else {
                                let _ = flight0.wait();
                                gpu_failed = true;
                                break;
                            };
                            b1 = None;
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(slot1, next_start, next_len, output);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            let Ok(r1) = flight1.wait() else {
                                gpu_failed = true;
                                break;
                            };
                            total_gpu_us = total_gpu_us.saturating_add(r1.effective_elapsed_us());
                            finish_chunk(slot1, next_start, next_len, output);
                            break;
                        }
                    } else {
                        let Ok(r0) = flight0.wait() else {
                            gpu_failed = true;
                            break;
                        };
                        total_gpu_us = total_gpu_us.saturating_add(r0.effective_elapsed_us());
                        finish_chunk(slot0, cur_start, cur_len, output);
                        break;
                    }
                }

                if !gpu_failed {
                    return Ok(BatchedSparseLuReport {
                        batch_size,
                        nrhs,
                        dim: n,
                        nnz_pattern: nnz,
                        num_btf_blocks: host.num_btf_blocks,
                        num_factor_slots: num_slots,
                        gpu_flights_submitted,
                        overlapped_chunks,
                        converged_lanes,
                        polished_lanes,
                        fallback_lanes,
                        singular_lanes,
                        max_backward_error: max_berr,
                        used_gpu: true,
                        total_gpu_us,
                    });
                }
            }
        }

        // Full CPU Complex<f64> fallback path.
        let mut converged = 0usize;
        let mut polished = 0usize;
        let mut singular_lanes = Vec::new();
        let mut max_berr = 0.0_f64;

        for lane in 0..batch_size {
            let vals_lane = input.vals_lane(lane);
            let rhs_lane = input.rhs_lane(lane);
            let x_lane = output.lane_mut(lane);

            let (ok, lane_pol, lane_berr) = self
                .host
                .cpu_solve_lane_complex(vals_lane, nrhs, rhs_lane, x_lane);

            if ok {
                converged += 1;
                if lane_pol {
                    polished += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            } else {
                x_lane.fill(Complex::<f64>::ZERO);
                singular_lanes.push(lane);
            }
        }

        Ok(BatchedSparseLuReport {
            batch_size,
            nrhs,
            dim: n,
            nnz_pattern: nnz,
            num_btf_blocks: self.host.num_btf_blocks,
            num_factor_slots: num_slots,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            converged_lanes: converged,
            polished_lanes: polished,
            fallback_lanes: converged,
            singular_lanes,
            max_backward_error: max_berr,
            used_gpu: false,
            total_gpu_us: 0,
        })
    }
}

struct ChunkPolishStats {
    converged: usize,
    polished: usize,
    fallback: usize,
    max_berr: f64,
}

impl SparseHostState {
    #[allow(clippy::too_many_arguments)]
    fn polish_stream_chunk_real<I, O>(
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

                read_rhs_io_real(
                    io_precision,
                    use_coop_sram,
                    &slot.rhs_io,
                    local,
                    slot_stride,
                    nr,
                    x_lane,
                );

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
    fn polish_vram_chunk_real(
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
    ) -> ChunkPolishStats {
        let n = self.dim;
        let nnz = self.nnz_pattern;
        let nr = n * nrhs;

        let mut stats = ChunkPolishStats {
            converged: 0,
            polished: 0,
            fallback: 0,
            max_berr: 0.0,
        };

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = chunk_start + local;
            let rhs_lane = &rhs_batch[lane * nr..(lane + 1) * nr];
            let x_lane = &mut x_out[lane * nr..(lane + 1) * nr];

            if self.vram_lane_state[lane] == VramLaneState::Singular {
                x_lane.fill(0.0);
                singular_lanes.push(lane);
                continue;
            }

            if self.vram_lane_state[lane] == VramLaneState::GpuFactored && st >= 1 {
                let io_precision = if self.use_gpu_ir {
                    precision.to_ds_domain()
                } else {
                    precision
                };
                read_rhs_io_real(
                    io_precision,
                    self.use_coop_sram,
                    rhs_io,
                    local,
                    chunk_len.next_multiple_of(32),
                    nr,
                    x_lane,
                );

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

                for iter in 0..MAX_IR_ITERS {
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

                for iter in 0..MAX_IR_ITERS {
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

    fn cpu_solve_lane_real(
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
                    for iter in 0..MAX_IR_ITERS {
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

    fn factor_cpu_fallback_lane_real(&mut self, lane: usize, vals_lane: &[f64]) -> VramLaneState {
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

    fn solve_vram_cpu_lane_real(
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
                        for iter in 0..MAX_IR_ITERS {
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

    #[allow(clippy::too_many_arguments)]
    fn polish_stream_chunk_complex<I, O>(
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
    ) -> ChunkPolishStats
    where
        I: BatchSliceInput<Complex<f64>>,
        O: BatchSliceOutput<Complex<f64>>,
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

        let mut stats = ChunkPolishStats {
            converged: 0,
            polished: 0,
            fallback: 0,
            max_berr: 0.0,
        };

        let mut local = 0usize;

        while local < chunk_len {
            if nrhs == 1
                && local + 4 <= chunk_len
                && status[local] >= 1
                && status[local + 1] >= 1
                && status[local + 2] >= 1
                && status[local + 3] >= 1
            {
                let l0 = chunk_start + local;
                for k in 0..4 {
                    read_rhs_io_complex(
                        io_precision,
                        use_coop_sram,
                        &slot.rhs_io,
                        local + k,
                        slot_stride,
                        n,
                        output.lane_mut(l0 + k),
                    );
                }

                let berrs = verify_4lanes_complex_cberr(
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

                    let (ok, lane_pol, lane_berr) = self.verify_and_polish_lane_complex(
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
                        self.cpu_solve_lane_complex(vals_lane, 1, rhs_lane, x_lane);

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
                        x_lane.fill(Complex::<f64>::ZERO);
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

                read_rhs_io_complex(
                    io_precision,
                    use_coop_sram,
                    &slot.rhs_io,
                    local,
                    slot_stride,
                    nr,
                    x_lane,
                );

                let (ok, lane_pol, lane_berr) = self.verify_and_polish_lane_complex(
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
                self.cpu_solve_lane_complex(vals_lane, nrhs, rhs_lane, x_lane);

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
                x_lane.fill(Complex::<f64>::ZERO);
                singular_lanes.push(lane);
            }

            local += 1;
        }

        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn polish_vram_chunk_complex(
        &mut self,
        precision: BatchedSparsePrecision,
        chunk_start: usize,
        chunk_len: usize,
        nrhs: usize,
        vram_stride: usize,
        rhs_batch: &[Complex<f64>],
        x_out: &mut [Complex<f64>],
        status: &[u32],
        vram_slots: &SharedMetalBuffer,
        rhs_io: &SharedMetalBuffer,
        singular_lanes: &mut Vec<usize>,
    ) -> ChunkPolishStats {
        let n = self.dim;
        let nnz = self.nnz_pattern;
        let nr = n * nrhs;

        let mut stats = ChunkPolishStats {
            converged: 0,
            polished: 0,
            fallback: 0,
            max_berr: 0.0,
        };

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = chunk_start + local;
            let rhs_lane = &rhs_batch[lane * nr..(lane + 1) * nr];
            let x_lane = &mut x_out[lane * nr..(lane + 1) * nr];

            if self.vram_lane_state[lane] == VramLaneState::Singular {
                x_lane.fill(Complex::<f64>::ZERO);
                singular_lanes.push(lane);
                continue;
            }

            if self.vram_lane_state[lane] == VramLaneState::GpuFactored && st >= 1 {
                let io_precision = if self.use_gpu_ir {
                    precision.to_ds_domain()
                } else {
                    precision
                };
                read_rhs_io_complex(
                    io_precision,
                    self.use_coop_sram,
                    rhs_io,
                    local,
                    chunk_len.next_multiple_of(32),
                    nr,
                    x_lane,
                );

                let vals_start = lane * nnz;
                let vals_end = vals_start + nnz;
                let (ok, lane_pol, lane_berr) = self.verify_and_polish_vram_lane_complex(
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
                    continue;
                }
            }

            let (cpu_ok, cpu_pol, cpu_berr) = if matches!(
                self.vram_lane_state[lane],
                VramLaneState::CpuTapeFactored | VramLaneState::CpuSparseLuFactored
            ) {
                self.solve_vram_cpu_lane_complex(lane, nrhs, rhs_lane, x_lane)
            } else {
                let vals_copy = self.vram_values_c64[lane * nnz..(lane + 1) * nnz].to_vec();
                self.cpu_solve_lane_complex(&vals_copy, nrhs, rhs_lane, x_lane)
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
                x_lane.fill(Complex::<f64>::ZERO);
                singular_lanes.push(lane);
            }
        }

        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_polish_vram_lane_complex(
        &mut self,
        precision: BatchedSparsePrecision,
        vals_range: std::ops::Range<usize>,
        rhs_lane: &[Complex<f64>],
        x_lane: &mut [Complex<f64>],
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

            if !x_col.iter().all(Complex::is_finite) {
                return (false, false, f64::INFINITY);
            }

            let vals_lane = &self.vram_values_c64[vals_range.clone()];
            let (mut r_inf, mut berr) = compute_complex_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_cplx,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                if !lu_loaded {
                    read_lu_lane_complex(
                        precision,
                        self.use_coop_sram,
                        slots_buf,
                        num_slots,
                        slot_stride,
                        slot_lane,
                        self.tape.diag_slots(),
                        &mut self.scratch.lu_re,
                        &mut self.scratch.lu_im,
                    );
                    lu_loaded = true;
                }

                let row_perm = self.tape.row_perm();
                let col_perm = self.tape.col_perm();

                for iter in 0..MAX_IR_ITERS {
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        let rv = self.scratch.r_cplx[orig_r as usize];
                        self.scratch.dx_re[piv_r] = rv.re;
                        self.scratch.dx_im[piv_r] = rv.im;
                    }

                    let mut ok_flag = [false; 1];
                    let ok_cnt = self
                        .tape
                        .solve_pivoted_soa_complex(
                            &self.scratch.lu_re,
                            &self.scratch.lu_im,
                            &mut self.scratch.dx_re,
                            &mut self.scratch.dx_im,
                            1,
                            1,
                            min_pivot,
                            &mut ok_flag,
                        )
                        .unwrap_or(0);

                    if ok_cnt != 1 || !ok_flag[0] {
                        break;
                    }

                    let mut finite = true;
                    for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                        let oc = orig_c as usize;
                        let v = Complex::new(
                            x_col[oc].re + self.scratch.dx_re[piv_c],
                            x_col[oc].im + self.scratch.dx_im[piv_c],
                        );
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        self.scratch.x_cand_cplx[oc] = v;
                    }

                    if !finite {
                        break;
                    }

                    let vals_lane = &self.vram_values_c64[vals_range.clone()];
                    let (r_inf_new, berr_new) = compute_complex_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        &self.scratch.x_cand_cplx,
                        &mut self.scratch.r_cand_cplx,
                    );

                    if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                        let prev_r_inf = r_inf;
                        x_col.copy_from_slice(&self.scratch.x_cand_cplx);
                        self.scratch
                            .r_cplx
                            .copy_from_slice(&self.scratch.r_cand_cplx);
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
    fn verify_and_polish_lane_complex(
        &mut self,
        precision: BatchedSparsePrecision,
        slots_available: bool,
        vals_lane: &[Complex<f64>],
        rhs_lane: &[Complex<f64>],
        x_lane: &mut [Complex<f64>],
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

            if !x_col.iter().all(Complex::is_finite) {
                return (false, false, f64::INFINITY);
            }

            let (mut r_inf, mut berr) = compute_complex_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_cplx,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                if !slots_available {
                    return (false, false, berr);
                }

                if !lu_loaded {
                    read_lu_lane_complex(
                        precision,
                        self.use_coop_sram,
                        slots_buf,
                        num_slots,
                        slot_stride,
                        slot_lane,
                        self.tape.diag_slots(),
                        &mut self.scratch.lu_re,
                        &mut self.scratch.lu_im,
                    );
                    lu_loaded = true;
                }

                let row_perm = self.tape.row_perm();
                let col_perm = self.tape.col_perm();

                for iter in 0..MAX_IR_ITERS {
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        let rv = self.scratch.r_cplx[orig_r as usize];
                        self.scratch.dx_re[piv_r] = rv.re;
                        self.scratch.dx_im[piv_r] = rv.im;
                    }

                    let mut ok_flag = [false; 1];
                    let ok_cnt = self
                        .tape
                        .solve_pivoted_soa_complex(
                            &self.scratch.lu_re,
                            &self.scratch.lu_im,
                            &mut self.scratch.dx_re,
                            &mut self.scratch.dx_im,
                            1,
                            1,
                            min_pivot,
                            &mut ok_flag,
                        )
                        .unwrap_or(0);

                    if ok_cnt != 1 || !ok_flag[0] {
                        break;
                    }

                    let mut finite = true;
                    for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                        let oc = orig_c as usize;
                        let v = Complex::new(
                            x_col[oc].re + self.scratch.dx_re[piv_c],
                            x_col[oc].im + self.scratch.dx_im[piv_c],
                        );
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        self.scratch.x_cand_cplx[oc] = v;
                    }

                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new) = compute_complex_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        &self.scratch.x_cand_cplx,
                        &mut self.scratch.r_cand_cplx,
                    );

                    if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                        let prev_r_inf = r_inf;
                        x_col.copy_from_slice(&self.scratch.x_cand_cplx);
                        self.scratch
                            .r_cplx
                            .copy_from_slice(&self.scratch.r_cand_cplx);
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

    fn cpu_solve_lane_complex(
        &mut self,
        vals_lane: &[Complex<f64>],
        nrhs: usize,
        rhs_lane: &[Complex<f64>],
        x_lane: &mut [Complex<f64>],
    ) -> (bool, bool, f64) {
        if vals_lane.iter().any(|v| !v.is_finite()) || rhs_lane.iter().any(|v| !v.is_finite()) {
            return (false, false, f64::INFINITY);
        }

        let n = self.dim;
        let min_pivot = self.options.min_pivot_abs;
        let target_berr = self.options.target_berr;
        let polish = self.options.polish_fp64;

        self.scratch.lu_re.fill(0.0);
        self.scratch.lu_im.fill(0.0);
        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            let su = slot_idx as usize;
            self.scratch.lu_re[su] = val.re;
            self.scratch.lu_im[su] = val.im;
        }

        let mut fac_ok = [false; 1];
        let fac_cnt = self
            .tape
            .factor_soa_complex(
                &mut self.scratch.lu_re,
                &mut self.scratch.lu_im,
                1,
                1,
                min_pivot,
                &mut fac_ok,
            )
            .unwrap_or(0);

        if fac_cnt == 1 && fac_ok[0] {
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
                    let bv = b_col[orig_r as usize];
                    self.scratch.dx_re[piv_r] = bv.re;
                    self.scratch.dx_im[piv_r] = bv.im;
                }

                let mut solve_ok = [false; 1];
                let solve_cnt = self
                    .tape
                    .solve_pivoted_soa_complex(
                        &self.scratch.lu_re,
                        &self.scratch.lu_im,
                        &mut self.scratch.dx_re,
                        &mut self.scratch.dx_im,
                        1,
                        1,
                        min_pivot,
                        &mut solve_ok,
                    )
                    .unwrap_or(0);

                if solve_cnt != 1 || !solve_ok[0] {
                    tape_ok = false;
                    break;
                }

                for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                    x_col[orig_c as usize] =
                        Complex::new(self.scratch.dx_re[piv_c], self.scratch.dx_im[piv_c]);
                }

                let (mut r_inf, mut berr) = compute_complex_residual_and_cberr(
                    &self.csr_map,
                    vals_lane,
                    b_col,
                    x_col,
                    &mut self.scratch.r_cplx,
                );

                if !r_inf.is_finite() || !berr.is_finite() {
                    tape_ok = false;
                    break;
                }

                if polish && berr > target_berr {
                    for iter in 0..MAX_IR_ITERS {
                        for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                            let rv = self.scratch.r_cplx[orig_r as usize];
                            self.scratch.dx_re[piv_r] = rv.re;
                            self.scratch.dx_im[piv_r] = rv.im;
                        }

                        let mut ir_ok = [false; 1];
                        let ir_cnt = self
                            .tape
                            .solve_pivoted_soa_complex(
                                &self.scratch.lu_re,
                                &self.scratch.lu_im,
                                &mut self.scratch.dx_re,
                                &mut self.scratch.dx_im,
                                1,
                                1,
                                min_pivot,
                                &mut ir_ok,
                            )
                            .unwrap_or(0);

                        if ir_cnt != 1 || !ir_ok[0] {
                            break;
                        }

                        let mut finite = true;
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            let oc = orig_c as usize;
                            let v = Complex::new(
                                x_col[oc].re + self.scratch.dx_re[piv_c],
                                x_col[oc].im + self.scratch.dx_im[piv_c],
                            );
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            self.scratch.x_cand_cplx[oc] = v;
                        }

                        if !finite {
                            break;
                        }

                        let (r_inf_new, berr_new) = compute_complex_residual_and_cberr(
                            &self.csr_map,
                            vals_lane,
                            b_col,
                            &self.scratch.x_cand_cplx,
                            &mut self.scratch.r_cand_cplx,
                        );

                        if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                            let prev_r_inf = r_inf;
                            x_col.copy_from_slice(&self.scratch.x_cand_cplx);
                            self.scratch
                                .r_cplx
                                .copy_from_slice(&self.scratch.r_cand_cplx);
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

            let (_, berr) = compute_complex_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_cplx,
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

    fn factor_cpu_fallback_lane_complex(
        &mut self,
        lane: usize,
        vals_lane: &[Complex<f64>],
    ) -> VramLaneState {
        if vals_lane.iter().any(|v| !v.is_finite()) {
            return VramLaneState::Singular;
        }

        let num_slots = self.tape.num_slots();
        let min_pivot = self.options.min_pivot_abs;

        self.scratch.lu_re.fill(0.0);
        self.scratch.lu_im.fill(0.0);
        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            let su = slot_idx as usize;
            self.scratch.lu_re[su] = val.re;
            self.scratch.lu_im[su] = val.im;
        }

        let mut fac_ok = [false; 1];
        let fac_cnt = self
            .tape
            .factor_soa_complex(
                &mut self.scratch.lu_re,
                &mut self.scratch.lu_im,
                1,
                1,
                min_pivot,
                &mut fac_ok,
            )
            .unwrap_or(0);

        if fac_cnt == 1 && fac_ok[0] {
            let need = (lane + 1) * num_slots;
            if self.vram_cpu_slots_re.len() < need {
                self.vram_cpu_slots_re.resize(need, 0.0);
            }
            if self.vram_cpu_slots_im.len() < need {
                self.vram_cpu_slots_im.resize(need, 0.0);
            }
            self.vram_cpu_slots_re[lane * num_slots..(lane + 1) * num_slots]
                .copy_from_slice(&self.scratch.lu_re);
            self.vram_cpu_slots_im[lane * num_slots..(lane + 1) * num_slots]
                .copy_from_slice(&self.scratch.lu_im);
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
            self.vram_cpu_lus_c64.push((lane, lu));
            return VramLaneState::CpuSparseLuFactored;
        }

        VramLaneState::Singular
    }

    fn solve_vram_cpu_lane_complex(
        &mut self,
        lane: usize,
        nrhs: usize,
        rhs_lane: &[Complex<f64>],
        x_lane: &mut [Complex<f64>],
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
                let lu_re = &self.vram_cpu_slots_re[lane * num_slots..(lane + 1) * num_slots];
                let lu_im = &self.vram_cpu_slots_im[lane * num_slots..(lane + 1) * num_slots];
                let vals_lane = &self.vram_values_c64[lane * nnz..(lane + 1) * nnz];
                let row_perm = self.tape.row_perm();
                let col_perm = self.tape.col_perm();
                let mut lane_polished = false;
                let mut lane_max_berr = 0.0_f64;

                for col in 0..nrhs {
                    let b_col = &rhs_lane[col * n..(col + 1) * n];
                    let x_col = &mut x_lane[col * n..(col + 1) * n];

                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        let bv = b_col[orig_r as usize];
                        self.scratch.dx_re[piv_r] = bv.re;
                        self.scratch.dx_im[piv_r] = bv.im;
                    }

                    let mut solve_ok = [false; 1];
                    let solve_cnt = self
                        .tape
                        .solve_pivoted_soa_complex(
                            lu_re,
                            lu_im,
                            &mut self.scratch.dx_re,
                            &mut self.scratch.dx_im,
                            1,
                            1,
                            min_pivot,
                            &mut solve_ok,
                        )
                        .unwrap_or(0);

                    if solve_cnt != 1 || !solve_ok[0] {
                        return (false, false, f64::INFINITY);
                    }

                    for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                        x_col[orig_c as usize] =
                            Complex::new(self.scratch.dx_re[piv_c], self.scratch.dx_im[piv_c]);
                    }

                    let (mut r_inf, mut berr) = compute_complex_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        x_col,
                        &mut self.scratch.r_cplx,
                    );

                    if !r_inf.is_finite() || !berr.is_finite() {
                        return (false, false, f64::INFINITY);
                    }

                    if polish && berr > target_berr {
                        for iter in 0..MAX_IR_ITERS {
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                let rv = self.scratch.r_cplx[orig_r as usize];
                                self.scratch.dx_re[piv_r] = rv.re;
                                self.scratch.dx_im[piv_r] = rv.im;
                            }

                            let mut ir_ok = [false; 1];
                            let ir_cnt = self
                                .tape
                                .solve_pivoted_soa_complex(
                                    lu_re,
                                    lu_im,
                                    &mut self.scratch.dx_re,
                                    &mut self.scratch.dx_im,
                                    1,
                                    1,
                                    min_pivot,
                                    &mut ir_ok,
                                )
                                .unwrap_or(0);

                            if ir_cnt != 1 || !ir_ok[0] {
                                break;
                            }

                            let mut finite = true;
                            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                                let oc = orig_c as usize;
                                let v = Complex::new(
                                    x_col[oc].re + self.scratch.dx_re[piv_c],
                                    x_col[oc].im + self.scratch.dx_im[piv_c],
                                );
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                self.scratch.x_cand_cplx[oc] = v;
                            }

                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new) = compute_complex_residual_and_cberr(
                                &self.csr_map,
                                vals_lane,
                                b_col,
                                &self.scratch.x_cand_cplx,
                                &mut self.scratch.r_cand_cplx,
                            );

                            if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                                let prev_r_inf = r_inf;
                                x_col.copy_from_slice(&self.scratch.x_cand_cplx);
                                self.scratch
                                    .r_cplx
                                    .copy_from_slice(&self.scratch.r_cand_cplx);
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
                let Some((_, lu)) = self.vram_cpu_lus_c64.iter().find(|(l, _)| *l == lane) else {
                    return (false, false, f64::INFINITY);
                };
                let vals_lane = &self.vram_values_c64[lane * nnz..(lane + 1) * nnz];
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

                    let (_, berr) = compute_complex_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        x_col,
                        &mut self.scratch.r_cplx,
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
                let vals_copy = self.vram_values_c64[lane * nnz..(lane + 1) * nnz].to_vec();
                self.cpu_solve_lane_complex(&vals_copy, nrhs, rhs_lane, x_lane)
            }
        }
    }
}

fn upload_nonempty<T: MetalPod + Default>(
    ctx: &MetalContext,
    slice: &[T],
) -> Result<SharedMetalBuffer, MetalError> {
    if slice.is_empty() {
        ctx.upload_shared(&[T::default()])
    } else {
        ctx.upload_shared(slice)
    }
}

fn try_init_gpu_state(
    tape: &BatchRefactorTape,
    pattern_slots: &[u32],
    csr_map: &CsrResidualMap,
    nnz: usize,
    options: BatchedSparseLuOptions,
) -> Result<MetalSparseGpuState, MetalError> {
    let Some(ctx) = MetalContext::global() else {
        return Err(MetalError::Unavailable);
    };

    let pipes = batched_sparse_lu_pipelines(ctx)?;
    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let slot_elem_size = options.precision.elem_size();
    let ds_elem_size = options.precision.to_ds_domain().elem_size();

    let single_slots_bytes = checked_mul2(num_slots.max(1), slot_elem_size)?;
    let single_rhs_bytes = checked_mul2(n.max(1), slot_elem_size)?;
    let tg_slots_bytes = single_slots_bytes.next_multiple_of(16);
    let tg_rhs_bytes = single_rhs_bytes.next_multiple_of(16);
    let tg_x_bytes = checked_mul2(n.max(1), ds_elem_size)?.next_multiple_of(16);

    let want_gpu_ir = options.polish_fp64
        && matches!(
            options.precision,
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::Complex32
        );

    let coop_ir_pipe: &'static MetalPipeline = match options.precision {
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            &pipes.coop_f32_ir_pipe
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            &pipes.coop_c32_ir_pipe
        }
    };
    let coop_pipe: &'static MetalPipeline = match options.precision {
        BatchedSparsePrecision::Fp32 => &pipes.coop_f32_pipe,
        BatchedSparsePrecision::DoubleSingle => &pipes.coop_ds_pipe,
        BatchedSparsePrecision::Complex32 => &pipes.coop_c32_pipe,
        BatchedSparsePrecision::DoubleSingleComplex => &pipes.coop_dsc_pipe,
    };

    let fits_u16 = n <= u16::MAX as usize && num_slots <= u16::MAX as usize;
    let use_gpu_ir = want_gpu_ir
        && n > 0
        && fits_u16
        && coop_ir_pipe.thread_execution_width() == 32
        && coop_ir_pipe.max_threads_per_threadgroup() >= 32
        && tg_slots_bytes
            .saturating_add(tg_rhs_bytes)
            .saturating_add(tg_x_bytes)
            <= 28 * 1024;
    let use_coop_sram = use_gpu_ir
        || (n > 0
            && fits_u16
            && coop_pipe.thread_execution_width() == 32
            && coop_pipe.max_threads_per_threadgroup() >= 32
            && tg_slots_bytes.saturating_add(tg_rhs_bytes) <= 28 * 1024);

    let io_elem_size = if use_gpu_ir {
        ds_elem_size
    } else {
        slot_elem_size
    };

    let (pipeline, bufs) = if use_gpu_ir {
        let slot_src_idx = build_slot_src_idx(num_slots, pattern_slots);
        let div_l_ops = build_coop_div_l_ops_u16(tape);
        let (u_col_ptr, u_col_ops) =
            build_coop_u_col_ops_u16(tape).map_err(|_| MetalError::InvalidArgument {
                message: "cooperative U column op count overflow".into(),
            })?;
        let fma_pod: Vec<PodU16Quad> = tape
            .fma_ops()
            .iter()
            .map(|op| PodU16Quad {
                dst_slot: op.dst_slot as u16,
                l_slot: op.l_slot as u16,
                u_slot: op.u_slot as u16,
                _pad: 0,
            })
            .collect();

        let mut inv_row_perm = vec![0u32; n];
        for (piv_r, &orig_r) in tape.row_perm().iter().enumerate() {
            inv_row_perm[orig_r as usize] = piv_r as u32;
        }
        let csr_row_ptr_u32: Vec<u32> = csr_map.row_ptr.iter().map(|&v| v as u32).collect();
        let csr_col_idx_u32: Vec<u32> = csr_map.col_idx.iter().map(|&v| v as u32).collect();
        let csr_val_pos_u32: Vec<u32> = csr_map.val_pos.iter().map(|&v| v as u32).collect();

        let bufs = UploadedScheduleBuffers::CoopSramIr {
            tg_mem: [
                (0usize, tg_slots_bytes),
                (1usize, tg_rhs_bytes),
                (2usize, tg_x_bytes),
            ],
            slot_src_idx: upload_nonempty(ctx, &slot_src_idx)?,
            diag_slots: upload_nonempty(ctx, tape.diag_slots())?,
            div_ptr: upload_nonempty(ctx, tape.div_ptr())?,
            div_l_ops: upload_nonempty(ctx, &div_l_ops)?,
            fma_ptr: upload_nonempty(ctx, tape.fma_ptr())?,
            fma_ops: upload_nonempty(ctx, &fma_pod)?,
            u_col_ptr: upload_nonempty(ctx, &u_col_ptr)?,
            u_col_ops: upload_nonempty(ctx, &u_col_ops)?,
            row_perm: upload_nonempty(ctx, tape.row_perm())?,
            col_perm: upload_nonempty(ctx, tape.col_perm())?,
            inv_row_perm: upload_nonempty(ctx, &inv_row_perm)?,
            csr_row_ptr: upload_nonempty(ctx, &csr_row_ptr_u32)?,
            csr_col_idx: upload_nonempty(ctx, &csr_col_idx_u32)?,
            csr_val_pos: upload_nonempty(ctx, &csr_val_pos_u32)?,
        };

        (coop_ir_pipe, bufs)
    } else if use_coop_sram {
        let slot_src_idx = build_slot_src_idx(num_slots, pattern_slots);
        let div_l_ops = build_coop_div_l_ops_u16(tape);
        let (u_col_ptr, u_col_ops) =
            build_coop_u_col_ops_u16(tape).map_err(|_| MetalError::InvalidArgument {
                message: "cooperative U column op count overflow".into(),
            })?;
        let fma_pod: Vec<PodU16Quad> = tape
            .fma_ops()
            .iter()
            .map(|op| PodU16Quad {
                dst_slot: op.dst_slot as u16,
                l_slot: op.l_slot as u16,
                u_slot: op.u_slot as u16,
                _pad: 0,
            })
            .collect();

        let bufs = UploadedScheduleBuffers::CoopSram {
            tg_mem: [(0usize, tg_slots_bytes), (1usize, tg_rhs_bytes)],
            slot_src_idx: upload_nonempty(ctx, &slot_src_idx)?,
            diag_slots: upload_nonempty(ctx, tape.diag_slots())?,
            div_ptr: upload_nonempty(ctx, tape.div_ptr())?,
            div_l_ops: upload_nonempty(ctx, &div_l_ops)?,
            fma_ptr: upload_nonempty(ctx, tape.fma_ptr())?,
            fma_ops: upload_nonempty(ctx, &fma_pod)?,
            u_col_ptr: upload_nonempty(ctx, &u_col_ptr)?,
            u_col_ops: upload_nonempty(ctx, &u_col_ops)?,
            row_perm: upload_nonempty(ctx, tape.row_perm())?,
            col_perm: upload_nonempty(ctx, tape.col_perm())?,
        };

        (coop_pipe, bufs)
    } else {
        let pipe: &'static MetalPipeline = match options.precision {
            BatchedSparsePrecision::Fp32 => &pipes.f32_pipe,
            BatchedSparsePrecision::DoubleSingle => &pipes.ds_pipe,
            BatchedSparsePrecision::Complex32 => &pipes.c32_pipe,
            BatchedSparsePrecision::DoubleSingleComplex => &pipes.dsc_pipe,
        };
        let slot_src_idx = build_slot_src_idx(num_slots, pattern_slots);
        let fwd_ptr =
            build_fwd_ptr(n, tape.fwd_ops()).map_err(|_| MetalError::InvalidArgument {
                message: "Doolittle fwd_ptr overflow".into(),
            })?;
        let (dot_ptr, dot_ops) = build_doolittle_dots(num_slots, tape.fma_ops()).map_err(|_| {
            MetalError::InvalidArgument {
                message: "Doolittle dot_ops overflow".into(),
            }
        })?;
        let fwd_pairs: Vec<PodU32Pair> = tape
            .fwd_ops()
            .iter()
            .map(|op| PodU32Pair {
                x: op.src_row,
                y: op.slot,
            })
            .collect();
        let back_pairs: Vec<PodU32Pair> = tape
            .back_ops()
            .iter()
            .map(|op| PodU32Pair {
                x: op.src_row,
                y: op.slot,
            })
            .collect();

        let bufs = UploadedScheduleBuffers::DeviceDoolittle {
            slot_src_idx: upload_nonempty(ctx, &slot_src_idx)?,
            slot_row_ptr: upload_nonempty(ctx, tape.slot_row_ptr())?,
            slot_col_idx: upload_nonempty(ctx, tape.slot_col_idx())?,
            diag_slots: upload_nonempty(ctx, tape.diag_slots())?,
            dot_ptr: upload_nonempty(ctx, &dot_ptr)?,
            dot_ops: upload_nonempty(ctx, &dot_ops)?,
            fwd_ptr: upload_nonempty(ctx, &fwd_ptr)?,
            fwd_ops: upload_nonempty(ctx, &fwd_pairs)?,
            back_ptr: upload_nonempty(ctx, tape.back_ptr())?,
            back_ops: upload_nonempty(ctx, &back_pairs)?,
            row_perm: upload_nonempty(ctx, tape.row_perm())?,
            col_perm: upload_nonempty(ctx, tape.col_perm())?,
        };

        (pipe, bufs)
    };

    let coop_tg_size = 32usize;

    let schedule = UploadedSparseSchedule {
        ctx,
        pipeline,
        io_elem_size,
        slot_elem_size,
        coop_tg_size,
        use_coop_sram,
        use_gpu_ir,
        bufs,
    };

    let ping_pong_chunk_cap = options.chunk_size.min(options.max_batch_size).max(1);
    let ping_pong_nrhs_cap = options.max_nrhs.max(1);
    let vram_batch_cap = options.max_batch_size.max(1);

    let ping_pong = [
        MetalChunkSlot::alloc(
            ctx,
            io_elem_size,
            slot_elem_size,
            n,
            nnz,
            num_slots,
            ping_pong_chunk_cap,
            ping_pong_nrhs_cap,
        )?,
        MetalChunkSlot::alloc(
            ctx,
            io_elem_size,
            slot_elem_size,
            n,
            nnz,
            num_slots,
            ping_pong_chunk_cap,
            ping_pong_nrhs_cap,
        )?,
    ];
    let vram = MetalVramFactorSlot::alloc(
        ctx,
        io_elem_size,
        slot_elem_size,
        nnz,
        num_slots,
        vram_batch_cap,
    )?;

    Ok(MetalSparseGpuState {
        schedule,
        ping_pong,
        ping_pong_chunk_cap,
        ping_pong_nrhs_cap,
        vram,
        vram_batch_cap,
    })
}

fn build_coop_div_l_ops_u16(tape: &BatchRefactorTape) -> Vec<PodU16Pair> {
    let mut slot_row = vec![0u16; tape.num_slots()];
    let row_ptr = tape.slot_row_ptr();

    for r in 0..tape.nrows() {
        let rs = row_ptr[r] as usize;
        let re = row_ptr[r + 1] as usize;
        slot_row[rs..re].fill(r as u16);
    }

    tape.div_ops()
        .iter()
        .map(|op| PodU16Pair {
            x: slot_row[op.dst_slot as usize],
            y: op.dst_slot as u16,
        })
        .collect()
}

fn build_coop_u_col_ops_u16(
    tape: &BatchRefactorTape,
) -> Result<(Vec<u32>, Vec<PodU16Pair>), SolveError> {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag_slots = tape.diag_slots();

    let mut counts = vec![0u32; n];
    for r in 0..n {
        let u_start = diag_slots[r] as usize + 1;
        let u_end = row_ptr[r + 1] as usize;
        for &c in &col_idx[u_start..u_end] {
            let step = n - 1 - c as usize;
            counts[step] = counts[step]
                .checked_add(1)
                .ok_or(StructureError::IndexOverflow)?;
        }
    }

    let mut u_col_ptr = Vec::with_capacity(n + 1);
    let mut total = 0u32;
    u_col_ptr.push(0u32);
    for &cnt in &counts {
        total = total
            .checked_add(cnt)
            .ok_or(StructureError::IndexOverflow)?;
        u_col_ptr.push(total);
    }

    let mut cursor = u_col_ptr[..n].to_vec();
    let mut u_col_ops = vec![PodU16Pair::default(); total as usize];
    for r in 0..n {
        let u_start = diag_slots[r] as usize + 1;
        let u_end = row_ptr[r + 1] as usize;
        for (off, &c) in col_idx[u_start..u_end].iter().enumerate() {
            let step = n - 1 - c as usize;
            let pos = cursor[step] as usize;
            u_col_ops[pos] = PodU16Pair {
                x: r as u16,
                y: (u_start + off) as u16,
            };
            cursor[step] += 1;
        }
    }

    Ok((u_col_ptr, u_col_ops))
}

fn build_slot_src_idx(num_slots: usize, pattern_slots: &[u32]) -> Vec<u32> {
    let mut slot_src_idx = vec![u32::MAX; num_slots];
    for (j, &slot) in pattern_slots.iter().enumerate() {
        slot_src_idx[slot as usize] = j as u32;
    }
    slot_src_idx
}

fn build_doolittle_dots(
    num_slots: usize,
    fma_ops: &[TapeFmaOp],
) -> Result<(Vec<u32>, Vec<PodU32Pair>), SolveError> {
    let mut counts = vec![0u32; num_slots];
    for op in fma_ops {
        counts[op.dst_slot as usize] = counts[op.dst_slot as usize]
            .checked_add(1)
            .ok_or(StructureError::IndexOverflow)?;
    }

    let mut dot_ptr = Vec::with_capacity(num_slots + 1);
    let mut total = 0u32;
    dot_ptr.push(0u32);
    for &c in &counts {
        total = total.checked_add(c).ok_or(StructureError::IndexOverflow)?;
        dot_ptr.push(total);
    }

    let mut cursor = dot_ptr[..num_slots].to_vec();
    let mut dot_ops = vec![PodU32Pair::default(); fma_ops.len()];
    for op in fma_ops {
        let dst = op.dst_slot as usize;
        let pos = cursor[dst] as usize;
        dot_ops[pos] = PodU32Pair {
            x: op.l_slot,
            y: op.u_slot,
        };
        cursor[dst] += 1;
    }

    Ok((dot_ptr, dot_ops))
}

fn convert_pattern_to_u32<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<CompressedPattern<u32>, SolveError> {
    let mut ptrs = Vec::with_capacity(pattern.ptrs().len());
    for &p in pattern.ptrs() {
        let pu = p.try_to_usize().ok_or(StructureError::IndexOverflow)?;
        let p32 = u32::try_from(pu).map_err(|_| StructureError::IndexOverflow)?;
        ptrs.push(p32);
    }

    let mut indices = Vec::with_capacity(pattern.indices().len());
    for &idx in pattern.indices() {
        let iu = idx.try_to_usize().ok_or(StructureError::IndexOverflow)?;
        let i32_val = u32::try_from(iu).map_err(|_| StructureError::IndexOverflow)?;
        indices.push(i32_val);
    }

    Ok(CompressedPattern::new(
        pattern.major(),
        pattern.nrows(),
        pattern.ncols(),
        ptrs,
        indices,
    )?)
}

fn build_fwd_ptr(n: usize, fwd_ops: &[TapeTriOp]) -> Result<Vec<u32>, SolveError> {
    let mut ptr = vec![0u32; n + 1];
    let mut cursor = 0usize;

    for (r, slot) in ptr.iter_mut().enumerate().take(n) {
        *slot = u32::try_from(cursor).map_err(|_| StructureError::IndexOverflow)?;
        while cursor < fwd_ops.len() && fwd_ops[cursor].dst_row as usize == r {
            cursor += 1;
        }
    }

    ptr[n] = u32::try_from(fwd_ops.len()).map_err(|_| StructureError::IndexOverflow)?;
    debug_assert_eq!(cursor, fwd_ops.len());
    Ok(ptr)
}

fn checked_mul2(a: usize, b: usize) -> Result<usize, MetalError> {
    a.checked_mul(b).ok_or_else(|| MetalError::InvalidArgument {
        message: "VRAM buffer byte length overflow".into(),
    })
}

fn checked_mul3(a: usize, b: usize, c: usize) -> Result<usize, MetalError> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "VRAM buffer byte length overflow".into(),
        })
}

fn checked_mul4(a: usize, b: usize, c: usize, d: usize) -> Result<usize, MetalError> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .and_then(|abc| abc.checked_mul(d))
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "VRAM buffer byte length overflow".into(),
        })
}

#[allow(clippy::too_many_arguments)]
fn pack_chunk_real<I: BatchSliceInput<f64>>(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nnz: usize,
    nr: usize,
    slot: &mut MetalChunkSlot,
) {
    if use_coop_sram {
        let total_vals = chunk_len * nnz;
        let total_rhs = chunk_len * nr;

        match precision {
            BatchedSparsePrecision::Fp32 => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<f32>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = v as f32;
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<f32>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = v as f32;
                        }
                    }
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<DsFloat2Pod>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = DsFloat2Pod::from_f64(v);
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<DsFloat2Pod>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = DsFloat2Pod::from_f64(v);
                        }
                    }
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total_vals = stride * nnz;
    let total_rhs = stride * nr;
    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<f32>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                input.vals_lane(chunk_start + g_start + sub)[j] as f32;
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<f32>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                input.rhs_lane(chunk_start + g_start + sub)[i] as f32;
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<DsFloat2Pod>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = DsFloat2Pod::from_f64(
                                input.vals_lane(chunk_start + g_start + sub)[j],
                            );
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<DsFloat2Pod>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = DsFloat2Pod::from_f64(
                                input.rhs_lane(chunk_start + g_start + sub)[i],
                            );
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

fn pack_vals_real_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    values_batch: &[f64],
    batch_size: usize,
    nnz: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = batch_size * nnz;
        if total == 0 {
            return;
        }

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let dst = dst_buf.as_mut_slice::<f32>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = v as f32;
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = DsFloat2Pod::from_f64(v);
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let stride = batch_size.next_multiple_of(32);
    let total = stride * nnz;
    if total == 0 {
        return;
    }

    let num_groups = batch_size.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let dst = dst_buf.as_mut_slice::<f32>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] = values_batch[(g_start + sub) * nnz + j] as f32;
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            DsFloat2Pod::from_f64(values_batch[(g_start + sub) * nnz + j]);
                    }
                }
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_rhs_real_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_batch: &[f64],
    chunk_start: usize,
    chunk_len: usize,
    nr: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = chunk_len * nr;
        if total == 0 {
            return;
        }
        let src = &rhs_batch[chunk_start * nr..(chunk_start + chunk_len) * nr];

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let dst = dst_buf.as_mut_slice::<f32>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v as f32;
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = DsFloat2Pod::from_f64(v);
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total = stride * nr;
    if total == 0 {
        return;
    }

    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let dst = dst_buf.as_mut_slice::<f32>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            rhs_batch[(chunk_start + g_start + sub) * nr + i] as f32;
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] = DsFloat2Pod::from_f64(
                            rhs_batch[(chunk_start + g_start + sub) * nr + i],
                        );
                    }
                }
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_rhs_io_real(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_io: &SharedMetalBuffer,
    local: usize,
    stride: usize,
    nr: usize,
    dst: &mut [f64],
) {
    if nr == 0 {
        return;
    }

    if use_coop_sram {
        let total = (local + 1) * nr;
        let base = local * nr;

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let src = &rhs_io.as_slice::<f32>(total)[base..base + nr];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(v);
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let src = &rhs_io.as_slice::<DsFloat2Pod>(total)[base..base + nr];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_f64();
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let total = stride * nr;
    let base = (local >> 5) * nr * 32 + (local & 31);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let src = rhs_io.as_slice::<f32>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = f64::from(src[base + i * 32]);
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            let src = rhs_io.as_slice::<DsFloat2Pod>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = src[base + i * 32].to_f64();
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_lu_lane_real(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    slots_buf: &SharedMetalBuffer,
    num_slots: usize,
    stride: usize,
    lane: usize,
    diag_slots: &[u32],
    dst: &mut [f64],
) {
    if use_coop_sram {
        let total = (lane + 1) * num_slots;
        let base = lane * num_slots;

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let src = &slots_buf.as_slice::<f32>(total)[base..base + num_slots];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(v);
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let src = &slots_buf.as_slice::<DsFloat2Pod>(total)[base..base + num_slots];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_f64();
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
    } else {
        let total = num_slots * stride;
        let base = (lane >> 5) * num_slots * 32 + (lane & 31);

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let src = slots_buf.as_slice::<f32>(total);
                for (s, d) in dst.iter_mut().enumerate().take(num_slots) {
                    *d = f64::from(src[base + s * 32]);
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let src = slots_buf.as_slice::<DsFloat2Pod>(total);
                for (s, d) in dst.iter_mut().enumerate().take(num_slots) {
                    *d = src[base + s * 32].to_f64();
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
    }

    // GPU stores reciprocal pivots `1 / U[k, k]` at `diag_slots[k]` for division-free solves;
    // restore `U[k, k]` for CPU `BatchRefactorTape::solve_pivoted_single` iterative refinement.
    for &d in diag_slots {
        let di = d as usize;
        dst[di] = 1.0 / dst[di];
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_chunk_complex<I: BatchSliceInput<Complex<f64>>>(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nnz: usize,
    nr: usize,
    slot: &mut MetalChunkSlot,
) {
    if use_coop_sram {
        let total_vals = chunk_len * nnz;
        let total_rhs = chunk_len * nr;

        match precision {
            BatchedSparsePrecision::Complex32 => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<Complex32Pod>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = Complex32Pod::from_complex64(v);
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<Complex32Pod>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = Complex32Pod::from_complex64(v);
                        }
                    }
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<DsComplex2>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = dsc_from_c64_fast(v);
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<DsComplex2>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = dsc_from_c64_fast(v);
                        }
                    }
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total_vals = stride * nnz;
    let total_rhs = stride * nr;
    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<Complex32Pod>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = Complex32Pod::from_complex64(
                                input.vals_lane(chunk_start + g_start + sub)[j],
                            );
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<Complex32Pod>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = Complex32Pod::from_complex64(
                                input.rhs_lane(chunk_start + g_start + sub)[i],
                            );
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<DsComplex2>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                dsc_from_c64_fast(input.vals_lane(chunk_start + g_start + sub)[j]);
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<DsComplex2>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                dsc_from_c64_fast(input.rhs_lane(chunk_start + g_start + sub)[i]);
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

fn pack_vals_complex_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    values_batch: &[Complex<f64>],
    batch_size: usize,
    nnz: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = batch_size * nnz;
        if total == 0 {
            return;
        }

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = Complex32Pod::from_complex64(v);
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = dsc_from_c64_fast(v);
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let stride = batch_size.next_multiple_of(32);
    let total = stride * nnz;
    if total == 0 {
        return;
    }

    let num_groups = batch_size.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            Complex32Pod::from_complex64(values_batch[(g_start + sub) * nnz + j]);
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            dsc_from_c64_fast(values_batch[(g_start + sub) * nnz + j]);
                    }
                }
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_rhs_complex_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_batch: &[Complex<f64>],
    chunk_start: usize,
    chunk_len: usize,
    nr: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = chunk_len * nr;
        if total == 0 {
            return;
        }
        let src = &rhs_batch[chunk_start * nr..(chunk_start + chunk_len) * nr];

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = Complex32Pod::from_complex64(v);
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = dsc_from_c64_fast(v);
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total = stride * nr;
    if total == 0 {
        return;
    }

    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] = Complex32Pod::from_complex64(
                            rhs_batch[(chunk_start + g_start + sub) * nr + i],
                        );
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            dsc_from_c64_fast(rhs_batch[(chunk_start + g_start + sub) * nr + i]);
                    }
                }
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_rhs_io_complex(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_io: &SharedMetalBuffer,
    local: usize,
    stride: usize,
    nr: usize,
    dst: &mut [Complex<f64>],
) {
    if nr == 0 {
        return;
    }

    if use_coop_sram {
        let total = (local + 1) * nr;
        let base = local * nr;

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let src = &rhs_io.as_slice::<Complex32Pod>(total)[base..base + nr];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_complex64();
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let src = &rhs_io.as_slice::<DsComplex2>(total)[base..base + nr];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_complex64();
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let total = stride * nr;
    let base = (local >> 5) * nr * 32 + (local & 31);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let src = rhs_io.as_slice::<Complex32Pod>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = src[base + i * 32].to_complex64();
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let src = rhs_io.as_slice::<DsComplex2>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = src[base + i * 32].to_complex64();
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_lu_lane_complex(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    slots_buf: &SharedMetalBuffer,
    num_slots: usize,
    stride: usize,
    lane: usize,
    diag_slots: &[u32],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    if use_coop_sram {
        let total = (lane + 1) * num_slots;
        let base = lane * num_slots;

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let src = &slots_buf.as_slice::<Complex32Pod>(total)[base..base + num_slots];
                for (s, &v) in src.iter().enumerate() {
                    let c = v.to_complex64();
                    dst_re[s] = c.re;
                    dst_im[s] = c.im;
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let src = &slots_buf.as_slice::<DsComplex2>(total)[base..base + num_slots];
                for (s, &v) in src.iter().enumerate() {
                    let c = v.to_complex64();
                    dst_re[s] = c.re;
                    dst_im[s] = c.im;
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
    } else {
        let total = num_slots * stride;
        let base = (lane >> 5) * num_slots * 32 + (lane & 31);

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let src = slots_buf.as_slice::<Complex32Pod>(total);
                for s in 0..num_slots {
                    let v = src[base + s * 32].to_complex64();
                    dst_re[s] = v.re;
                    dst_im[s] = v.im;
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let src = slots_buf.as_slice::<DsComplex2>(total);
                for s in 0..num_slots {
                    let v = src[base + s * 32].to_complex64();
                    dst_re[s] = v.re;
                    dst_im[s] = v.im;
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
    }

    for &d in diag_slots {
        let di = d as usize;
        let inv = Complex::new(dst_re[di], dst_im[di]);
        let diag = Complex::<f64>::ONE / inv;
        dst_re[di] = diag.re;
        dst_im[di] = diag.im;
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

fn verify_4lanes_complex_cberr(
    csr: &CsrResidualMap,
    vals: [&[Complex<f64>]; 4],
    b: [&[Complex<f64>]; 4],
    x: [&[Complex<f64>]; 4],
) -> [f64; 4] {
    let n = b[0].len();
    let row_ptr = &csr.row_ptr;
    let col_idx = &csr.col_idx;
    let val_pos = &csr.val_pos;

    let [v0, v1, v2, v3] = vals;
    let [b0, b1, b2, b3] = b;
    let [x0, x1, x2, x3] = x;

    let mut cberr = [0.0_f64; 4];

    for r in 0..n {
        let bi = [b0[r], b1[r], b2[r], b3[r]];
        let mut ax_re = [0.0_f64; 4];
        let mut ax_im = [0.0_f64; 4];
        let mut m = [bi[0].norm(), bi[1].norm(), bi[2].norm(), bi[3].norm()];

        if val_pos.is_empty() {
            for pos in row_ptr[r]..row_ptr[r + 1] {
                let c = col_idx[pos];
                let av = [v0[pos], v1[pos], v2[pos], v3[pos]];
                let xv = [x0[c], x1[c], x2[c], x3[c]];
                for k in 0..4 {
                    let a = av[k];
                    let xj = xv[k];
                    ax_re[k] = a.re.mul_add(xj.re, ax_re[k]) - a.im * xj.im;
                    ax_im[k] = a.re.mul_add(xj.im, ax_im[k]) + a.im * xj.re;
                    m[k] = a.norm().mul_add(xj.norm(), m[k]);
                }
            }
        } else {
            for pos in row_ptr[r]..row_ptr[r + 1] {
                let c = col_idx[pos];
                let vp = val_pos[pos];
                let av = [v0[vp], v1[vp], v2[vp], v3[vp]];
                let xv = [x0[c], x1[c], x2[c], x3[c]];
                for k in 0..4 {
                    let a = av[k];
                    let xj = xv[k];
                    ax_re[k] = a.re.mul_add(xj.re, ax_re[k]) - a.im * xj.im;
                    ax_im[k] = a.re.mul_add(xj.im, ax_im[k]) + a.im * xj.re;
                    m[k] = a.norm().mul_add(xj.norm(), m[k]);
                }
            }
        }

        for k in 0..4 {
            let ri = Complex::new(bi[k].re - ax_re[k], bi[k].im - ax_im[k]);
            let ra = ri.norm();
            let ratio = if !ra.is_finite() {
                f64::INFINITY
            } else if ra == 0.0 {
                0.0
            } else if m[k] > 0.0 && m[k].is_finite() {
                ra / m[k]
            } else {
                f64::INFINITY
            };
            if ratio > cberr[k] {
                cberr[k] = ratio;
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

fn compute_complex_residual_and_cberr(
    csr: &CsrResidualMap,
    vals: &[Complex<f64>],
    b: &[Complex<f64>],
    x: &[Complex<f64>],
    r_out: &mut [Complex<f64>],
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
            let mut ax_re = 0.0_f64;
            let mut ax_im = 0.0_f64;
            let mut m = bi.norm();

            for pos in row_ptr[r]..row_ptr[r + 1] {
                let a = vals[pos];
                let xj = x[col_idx[pos]];
                ax_re = a.re.mul_add(xj.re, ax_re) - a.im * xj.im;
                ax_im = a.re.mul_add(xj.im, ax_im) + a.im * xj.re;
                m = a.norm().mul_add(xj.norm(), m);
            }

            let ri = Complex::new(bi.re - ax_re, bi.im - ax_im);
            r_out[r] = ri;

            let ra = ri.norm();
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
            let mut ax_re = 0.0_f64;
            let mut ax_im = 0.0_f64;
            let mut m = bi.norm();

            for pos in row_ptr[r]..row_ptr[r + 1] {
                let a = vals[val_pos[pos]];
                let xj = x[col_idx[pos]];
                ax_re = a.re.mul_add(xj.re, ax_re) - a.im * xj.im;
                ax_im = a.re.mul_add(xj.im, ax_im) + a.im * xj.re;
                m = a.norm().mul_add(xj.norm(), m);
            }

            let ri = Complex::new(bi.re - ax_re, bi.im - ax_im);
            r_out[r] = ri;

            let ra = ri.norm();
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
