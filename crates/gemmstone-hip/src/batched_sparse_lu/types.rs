//! Public precision, option, report, and slice-adapter types for [`super::HipBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{HipContext, HipFp64Preference};
use gemmstone_core::SolveError;
use gemmstone_sparse::Ordering;

/// GPU numeric precision selected for [`super::HipBatchedSparseLu`] sweeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HipBatchedSparsePrecision {
    /// Automatically choose ~48-bit `DoubleSingle` (`DoubleSingleComplex` for complex) on AMD
    /// RDNA GPUs and native IEEE-754 `Fp64` (`Complex64` for complex) on AMD CDNA (`gfx9*`) GPUs
    /// and CPU fallback.
    #[default]
    Auto,
    /// Single-precision real `FP32` (~24-bit mantissa, peak throughput; paired with `FP64` polish).
    Fp32,
    /// ~48-bit real double-single (`float2(hi, lo)`) via `DS_FLOAT2_HIP_HEADER`.
    DoubleSingle,
    /// Native hardware IEEE-754 real `FP64` (`double`).
    Fp64,
    /// Single-precision complex `Complex32` (`float2(re, im)` with Smith division).
    Complex32,
    /// ~48-bit complex double-single (`float4(re_hi, re_lo, im_hi, im_lo)`).
    DoubleSingleComplex,
    /// Native hardware IEEE-754 complex `Complex64` (`double2(re, im)`).
    Complex64,
}

impl HipBatchedSparsePrecision {
    /// Returns `true` for explicit complex precisions (`Complex32`, `DoubleSingleComplex`,
    /// `Complex64`).
    #[must_use]
    #[inline]
    pub const fn is_complex(self) -> bool {
        matches!(
            self,
            Self::Complex32 | Self::DoubleSingleComplex | Self::Complex64
        )
    }

    /// Returns `true` for explicit real precisions (`Fp32`, `DoubleSingle`, `Fp64`).
    #[must_use]
    #[inline]
    pub const fn is_real(self) -> bool {
        matches!(self, Self::Fp32 | Self::DoubleSingle | Self::Fp64)
    }

    /// Resolve [`Self::Auto`] against `ctx`'s detected RDNA/CDNA `FP64` preference and normalize
    /// into the requested real (`is_complex = false`) or complex (`is_complex = true`) domain.
    #[must_use]
    #[inline]
    pub fn resolve(self, ctx: Option<&HipContext>, is_complex: bool) -> Self {
        match self {
            Self::Auto => match ctx.map(HipContext::fp64_preference) {
                Some(HipFp64Preference::DoubleSingle) => {
                    if is_complex {
                        Self::DoubleSingleComplex
                    } else {
                        Self::DoubleSingle
                    }
                }
                Some(HipFp64Preference::NativeFp64) | None => {
                    if is_complex {
                        Self::Complex64
                    } else {
                        Self::Fp64
                    }
                }
            },
            Self::Fp32 | Self::Complex32 => {
                if is_complex {
                    Self::Complex32
                } else {
                    Self::Fp32
                }
            }
            Self::DoubleSingle | Self::DoubleSingleComplex => {
                if is_complex {
                    Self::DoubleSingleComplex
                } else {
                    Self::DoubleSingle
                }
            }
            Self::Fp64 | Self::Complex64 => {
                if is_complex {
                    Self::Complex64
                } else {
                    Self::Fp64
                }
            }
        }
    }

    /// Element byte size in GPU SoA storage for a resolved (non-`Auto`) precision.
    #[must_use]
    #[inline]
    pub(super) const fn elem_bytes(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::DoubleSingle | Self::Fp64 | Self::Complex32 => 8,
            Self::DoubleSingleComplex | Self::Complex64 | Self::Auto => 16,
        }
    }
}

/// Configuration for [`super::HipBatchedSparseLu`] symbolic analysis, VRAM arena pre-allocation,
/// `HipGraphExec` caching, and overlapped host `FP64`/`Complex64` iterative refinement polish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipBatchedSparseLuOptions {
    /// Fill-reducing ordering applied to each BTF diagonal block (default [`Ordering::Amd`]).
    ///
    /// Supports [`Ordering::Amd`], [`Ordering::MultilevelNd`], [`Ordering::Colamd`],
    /// [`Ordering::Rcm`], [`Ordering::NestedDissection`], [`Ordering::Markowitz`], and
    /// [`Ordering::Natural`].
    pub ordering: Ordering,
    /// Compute Block Triangular Form (`BTF`) decomposition prior to ordering (default `true`).
    pub use_btf: bool,
    /// GPU compute precision (default [`HipBatchedSparsePrecision::Auto`]).
    pub precision: HipBatchedSparsePrecision,
    /// Absolute pivot magnitude floor below which a lane is flagged unstable/singular
    /// (default `1e-12`).
    pub min_pivot_abs: f64,
    /// Enable overlapped host `FP64`/`Complex64` componentwise backward-error verification and
    /// iterative refinement polish to `<= target_berr` (default `true`).
    pub polish_fp64: bool,
    /// Target componentwise backward error enforced by host polish (default `1e-12`).
    pub target_berr: f64,
    /// Lanes per triple-buffered chunk for 3-stream `HipFlight` pipelining (default `256`).
    pub chunk_size: usize,
    /// Pre-allocated VRAM batch capacity (default `1024`) for zero-reallocation steady-state
    /// sweeps (`vram_reallocs == 0`).
    pub max_batch_size: usize,
    /// Pre-allocated right-hand-side column capacity per circuit (default `1`).
    pub max_nrhs: usize,
    /// Capture and replay [`cauldrun_hip::HipGraphExec`] for repeated steady-state launches
    /// when supported by the HIP runtime (default `true`).
    pub use_hip_graph: bool,
}

impl Default for HipBatchedSparseLuOptions {
    fn default() -> Self {
        Self::default_real()
    }
}

impl HipBatchedSparseLuOptions {
    /// Default options for real `f64` batched sparse LU (`Auto`, `Ordering::Amd`, `BTF`,
    /// `polish_fp64 = true`, `chunk_size = 256`, `max_batch_size = 1024`, `use_hip_graph = true`).
    #[must_use]
    #[inline]
    pub const fn default_real() -> Self {
        Self {
            ordering: Ordering::Amd,
            use_btf: true,
            precision: HipBatchedSparsePrecision::Auto,
            min_pivot_abs: 1e-12,
            polish_fp64: true,
            target_berr: 1e-12,
            chunk_size: 256,
            max_batch_size: 1024,
            max_nrhs: 1,
            use_hip_graph: true,
        }
    }

    /// Default options for complex `Complex64` RF/AC sweeps (`Auto` resolves to
    /// `DoubleSingleComplex` on RDNA and `Complex64` on CDNA).
    #[must_use]
    #[inline]
    pub const fn default_complex() -> Self {
        Self::default_real()
    }

    /// Select the fill-reducing ordering applied within each BTF diagonal block.
    #[must_use]
    #[inline]
    pub const fn with_ordering(mut self, ordering: Ordering) -> Self {
        self.ordering = ordering;
        self
    }

    /// Enable or disable Block Triangular Form (`BTF`) decomposition.
    #[must_use]
    #[inline]
    pub const fn with_use_btf(mut self, use_btf: bool) -> Self {
        self.use_btf = use_btf;
        self
    }

    /// Select the GPU numeric precision.
    #[must_use]
    #[inline]
    pub const fn with_precision(mut self, precision: HipBatchedSparsePrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Set the minimum absolute pivot floor (`>= 0.0`, finite, representable in `f32`).
    #[must_use]
    #[inline]
    pub const fn with_min_pivot_abs(mut self, min_pivot_abs: f64) -> Self {
        self.min_pivot_abs = min_pivot_abs;
        self
    }

    /// Enable or disable overlapped host `FP64`/`Complex64` iterative refinement polish.
    #[must_use]
    #[inline]
    pub const fn with_polish_fp64(mut self, polish_fp64: bool) -> Self {
        self.polish_fp64 = polish_fp64;
        self
    }

    /// Set the target componentwise backward error (`> 0.0`, finite).
    #[must_use]
    #[inline]
    pub const fn with_target_berr(mut self, target_berr: f64) -> Self {
        self.target_berr = target_berr;
        self
    }

    /// Set the chunk size (`>= 1`) for 3-stream triple-buffered `HipFlight` pipelining.
    #[must_use]
    #[inline]
    pub const fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    /// Set the pre-allocated VRAM batch capacity (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_max_batch_size(mut self, max_batch_size: usize) -> Self {
        self.max_batch_size = max_batch_size;
        self
    }

    /// Set the pre-allocated right-hand-side column capacity per circuit (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_max_nrhs(mut self, max_nrhs: usize) -> Self {
        self.max_nrhs = max_nrhs;
        self
    }

    /// Enable or disable [`cauldrun_hip::HipGraphExec`] capture/replay caching.
    #[must_use]
    #[inline]
    pub const fn with_use_hip_graph(mut self, use_hip_graph: bool) -> Self {
        self.use_hip_graph = use_hip_graph;
        self
    }

    /// Validate all option invariants before symbolic analysis or VRAM arena allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot_abs` is negative, non-finite, or
    /// overflows `f32`, `target_berr` is non-positive or non-finite, or any of `chunk_size`,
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

/// Execution, accuracy, VRAM reallocation, and HIP Graph replay telemetry returned by
/// [`super::HipBatchedSparseLu`] factorization and solve calls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipBatchedSparseLuReport {
    /// Total number of circuits processed in this call.
    pub batch_size: usize,
    /// Number of right-hand-side columns solved per circuit (`0` for `factor_vram_*`).
    pub nrhs: usize,
    /// Number of chunks executed in this call (`0` when `batch_size == 0`).
    pub chunks: usize,
    /// Number of circuits whose factorization/solve succeeded on the AMD HIP GPU.
    pub gpu_lanes: usize,
    /// Number of non-singular circuits solved via host CPU fallback or `SparseLu` rescue.
    pub cpu_fallback_lanes: usize,
    /// Number of circuits detected as singular or containing non-finite inputs.
    pub singular_lanes: usize,
    /// Number of converged circuits that received at least one host `FP64`/`Complex64` polish step.
    pub polished_lanes: usize,
    /// Maximum componentwise backward error across all non-singular circuits and RHS columns.
    pub max_berr: f64,
    /// Number of VRAM arena buffer reallocations performed during this call (`0` in steady state).
    pub vram_reallocs: usize,
    /// Number of cached [`cauldrun_hip::HipGraphExec`] replays executed during this call.
    pub graph_replays: usize,
    /// `true` if the batch executed on AMD HIP GPU; `false` on CPU fallback.
    pub used_gpu: bool,
    /// Resolved numeric precision executed (`Fp64`/`Complex64` on CPU fallback).
    pub used_precision: HipBatchedSparsePrecision,
    /// Cumulative hardware GPU execution time in nanoseconds reported by HIP event timestamps
    /// (`0` on CPU fallback or when hardware event timing is unavailable).
    pub total_gpu_hardware_ns: u64,
}

pub(super) trait BatchSliceInput<T> {
    fn vals_lane(&self, lane: usize) -> &[T];
    fn rhs_lane(&self, lane: usize) -> &[T];
}

pub(super) trait BatchSliceOutput<T> {
    fn lane_mut(&mut self, lane: usize) -> &mut [T];
}

pub(super) struct ContiguousInput<'a, T> {
    pub(super) nnz: usize,
    pub(super) nr: usize,
    pub(super) values: &'a [T],
    pub(super) rhs: &'a [T],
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

pub(super) struct ContiguousOutput<'a, T> {
    pub(super) nr: usize,
    pub(super) out: &'a mut [T],
}

impl<T> BatchSliceOutput<T> for ContiguousOutput<'_, T> {
    #[inline]
    fn lane_mut(&mut self, lane: usize) -> &mut [T] {
        let base = lane * self.nr;
        &mut self.out[base..base + self.nr]
    }
}

pub(super) struct PerCircuitInput<'a, T> {
    pub(super) values: &'a [&'a [T]],
    pub(super) rhs: &'a [&'a [T]],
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

pub(super) struct PerCircuitOutput<'a, T> {
    pub(super) out: &'a mut [Vec<T>],
}

impl<T> BatchSliceOutput<T> for PerCircuitOutput<'_, T> {
    #[inline]
    fn lane_mut(&mut self, lane: usize) -> &mut [T] {
        &mut self.out[lane]
    }
}
