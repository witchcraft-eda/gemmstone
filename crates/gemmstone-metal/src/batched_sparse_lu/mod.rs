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

mod gpu_dispatch;
mod gpu_dispatch_complex;
mod pack;
mod polish;
mod polish_complex;
mod schedule;
mod shaders;
mod shaders_ds;

use std::sync::Arc;

#[cfg(doc)]
use cauldrun_metal::MetalFlight;
use cauldrun_metal::SharedMetalBuffer;
use gemmstone_core::{
    Complex, Executor, KernelScalar, MemBuffer, SolveError, StackReq, StructureError,
};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedView, NumericLuOptions, Ordering, SparseIndex, SparseLu,
    SymbolicLu, SymbolicLuOptions,
};

use crate::batched_dense_lu::{Complex32Pod, DsComplex2};
use crate::batched_harness::{check_exact_len, checked_batch_rhs_len, validate_chunk_size};
use crate::telemetry::{JobPriority, MetalQueueKind, RooflineRecorder, resolve_queue_kind};

use pack::{LuLaneLayout, PackLayout};
use schedule::{
    CsrResidualMap, DsFloat2Pod, MetalChunkSlot, MetalSparseGpuState, convert_pattern_to_u32,
    try_init_gpu_state,
};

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
    /// Optional explicit Metal queue priority (`None` defers to the ambient scheduler priority).
    pub priority: Option<JobPriority>,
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
            priority: None,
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

    /// Route Metal GPU flights onto the dedicated queue for `priority` (`Interactive` vs `Batch`).
    #[inline]
    pub const fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = Some(priority);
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

        validate_chunk_size(self.chunk_size)?;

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
    /// Cumulative hardware GPU execution time in nanoseconds reported by Metal command-buffer
    /// timestamps (`0` when running on CPU fallback or when hardware timestamps are unavailable).
    pub total_gpu_hardware_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VramLaneState {
    GpuFactored,
    CpuTapeFactored,
    CpuSparseLuFactored,
    Singular,
}

#[derive(Clone, Copy)]
struct StreamChunkDesc {
    precision: BatchedSparsePrecision,
    slots_available: bool,
    start: usize,
    len: usize,
    nrhs: usize,
    slot_stride: usize,
}

#[derive(Clone, Copy)]
struct VramChunkDesc {
    precision: BatchedSparsePrecision,
    start: usize,
    len: usize,
    nrhs: usize,
    vram_stride: usize,
}

#[derive(Clone, Copy)]
struct VramChunkBuffers<'a> {
    vram_slots: &'a SharedMetalBuffer,
    slot: &'a MetalChunkSlot,
}

#[derive(Clone, Copy)]
struct GpuLuLane<'a> {
    precision: BatchedSparsePrecision,
    slots_buf: Option<&'a SharedMetalBuffer>,
    stride: usize,
    lane: usize,
}

impl GpuLuLane<'_> {
    #[inline]
    fn lane_layout(self, use_coop_sram: bool, num_slots: usize) -> LuLaneLayout {
        LuLaneLayout {
            pack: PackLayout {
                precision: self.precision,
                use_coop_sram,
            },
            num_slots,
            stride: self.stride,
            lane: self.lane,
        }
    }
}

#[derive(Clone, Copy)]
enum LaneValues<'a, T> {
    Slice(&'a [T]),
    VramRange { start: usize, end: usize },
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

impl SparseHostState {
    pub(super) fn estimate_batch_flops_bytes(
        &self,
        lanes: usize,
        nrhs: usize,
        include_factor: bool,
    ) -> (u64, u64) {
        let domain_mult = if self.is_complex { 4u64 } else { 1u64 };
        let factor_per_lane = if include_factor {
            (self.tape.div_ops().len() + 2 * self.tape.fma_ops().len()) as u64
        } else {
            0
        };
        let solve_per_lane = (nrhs as u64).saturating_mul(
            (2 * (self.tape.fwd_ops().len() + self.tape.back_ops().len()) + self.dim) as u64,
        );
        let flops = (lanes as u64)
            .saturating_mul(factor_per_lane.saturating_add(solve_per_lane))
            .saturating_mul(domain_mult);

        let elem_bytes = self.options.precision.elem_size() as u64;
        let elems_per_lane = if include_factor {
            (self.nnz_pattern + self.tape.num_slots() + 2 * nrhs * self.dim) as u64
        } else {
            (self.tape.num_slots() + 2 * nrhs * self.dim) as u64
        };
        let bytes = (lanes as u64)
            .saturating_mul(elems_per_lane)
            .saturating_mul(elem_bytes);

        (flops, bytes)
    }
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
    roofline: Option<Arc<RooflineRecorder>>,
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
            .field("roofline_attached", &self.roofline.is_some())
            .finish()
    }
}

trait BatchSliceInput<T>: Sync {
    fn vals_lane(&self, lane: usize) -> &[T];
    fn rhs_lane(&self, lane: usize) -> &[T];
}

enum OutputChunkMut<'a, T> {
    Contiguous { slice: &'a mut [T], nr: usize },
    PerCircuit(&'a mut [Vec<T>]),
}

trait BatchSliceOutput<T> {
    fn lane(&self, lane: usize) -> &[T];
    fn lane_mut(&mut self, lane: usize) -> &mut [T];
    fn chunk_mut(&mut self, start: usize, len: usize) -> OutputChunkMut<'_, T>;
}

struct ContiguousInput<'a, T> {
    nnz: usize,
    nr: usize,
    values: &'a [T],
    rhs: &'a [T],
}

impl<T: Sync> BatchSliceInput<T> for ContiguousInput<'_, T> {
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

    #[inline]
    fn chunk_mut(&mut self, start: usize, len: usize) -> OutputChunkMut<'_, T> {
        let base = start * self.nr;
        let end = (start + len) * self.nr;
        OutputChunkMut::Contiguous {
            slice: &mut self.out[base..end],
            nr: self.nr,
        }
    }
}

struct PerCircuitInput<'a, T> {
    values: &'a [&'a [T]],
    rhs: &'a [&'a [T]],
}

impl<T: Sync> BatchSliceInput<T> for PerCircuitInput<'_, T> {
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

    #[inline]
    fn chunk_mut(&mut self, start: usize, len: usize) -> OutputChunkMut<'_, T> {
        OutputChunkMut::PerCircuit(&mut self.out[start..start + len])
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
            roofline: None,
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

    /// Override the Metal queue priority for subsequent GPU flights (`None` defers to the ambient
    /// scheduler priority).
    #[inline]
    pub fn set_priority(&mut self, priority: Option<JobPriority>) {
        self.host.options.priority = priority;

        if let Some(gpu) = self.gpu.as_mut() {
            gpu.schedule.priority = priority;
        }
    }

    /// Effective [`MetalQueueKind`] selected for GPU dispatches on this engine.
    #[inline]
    pub fn queue_kind(&self) -> MetalQueueKind {
        resolve_queue_kind(self.host.options.priority)
    }

    /// Attach a [`RooflineRecorder`] to record hardware GPU roofline samples for completed
    /// factorization and solve flights.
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
        check_exact_len(vals_len, expected_vals)?;

        let expected_rhs = checked_batch_rhs_len(batch_size, nrhs, self.host.dim)?;
        check_exact_len(rhs_len, expected_rhs)?;
        check_exact_len(out_len, expected_rhs)?;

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
            total_gpu_hardware_ns: 0,
        }
    }
}
