//! High-level VRAM-resident GPU-batched sparse LU (`KLU`-class) for `1,000+` simultaneous
//! circuits on AMD HIP/ROCm GPUs with `HipArena` zero-reallocation pooling, 3-stream
//! triple-buffered `HipFlight` pipelining, `HipGraphExec` caching, and overlapped host
//! `FP64`/`Complex64` iterative-refinement polish.
//!
//! [`HipBatchedSparseLu`] compiles a sparsity pattern's fill-reducing ordering (`Ordering::Amd`,
//! `Ordering::MultilevelNd`, `Ordering::Colamd`, `Ordering::Rcm`, `Ordering::NestedDissection`,
//! `Ordering::Markowitz`, or `Ordering::Natural`), Block Triangular Form (`BTF`) decomposition,
//! `BatchRefactorTape`, and `CsrResidualMap` **once** on the host and uploads the entire fixed
//! Doolittle factorization and triangular-solve schedule into persistent VRAM.
//!
//! Subsequent Monte Carlo / corner / RF-AC batch sweeps reuse pre-allocated `HipArena` leases
//! (`vram_reallocs == 0` in steady state), scattering sparse entries, factoring, permuting RHS
//! vectors, solving, and unpermuting directly on AMD GPU in coalesced `wave32`-friendly SoA
//! layout across `Fp32`, ~48-bit `DoubleSingle` (`DS_FLOAT2_HIP_HEADER`), `Fp64`, `Complex32`,
//! `DoubleSingleComplex`, and `Complex64`, while overlapping chunk transfers/compute with host
//! `FP64`/`Complex64` componentwise backward-error verification (`< 1e-12`), iterative refinement
//! polish, and per-lane `SparseLu` rescue / singular isolation.
//!
//! When no HIP device is active or `CAULDRUN_DISABLE_HIP=1`, every entry point falls back
//! transparently to host `FP64`/`Complex64` execution with identical API and accuracy guarantees.
#![deny(unsafe_op_in_unsafe_fn)]

mod gpu;
mod pack;
mod polish;
mod polish_complex;
mod schedule;
mod shaders;
mod types;

use std::sync::Arc;

use cauldrun_hip::HipContext;
use gemmstone_core::{
    Complex64, Executor, KernelScalar, MemBuffer, SolveError, StackReq, StructureError,
};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedPattern, CompressedView, NumericLuOptions, SparseIndex, SparseLu,
    SymbolicLu, SymbolicLuOptions,
};

use crate::telemetry::RooflineRecorder;

use gpu::{execute_gpu_batch, execute_gpu_factor_vram, execute_gpu_solve_vram};
use polish::{CsrResidualMap, HostPolishScratch, SparseHostState, VramFactorDomain, VramLaneState};
use schedule::{
    ChunkCapacitySpec, HipSparseGpuState, aligned_stride, build_synthetic_nominal_values,
    convert_pattern_to_u32,
};
use types::{ContiguousInput, ContiguousOutput, PerCircuitInput, PerCircuitOutput};

pub use types::{HipBatchedSparseLuOptions, HipBatchedSparseLuReport, HipBatchedSparsePrecision};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreparedDomain {
    Real,
    Complex,
    Any,
}

/// High-level, VRAM-resident, KLU-class batched sparse LU solver for `1,000+` simultaneous sparse
/// circuits sharing one CSC or CSR sparsity pattern on AMD HIP/ROCm GPUs.
///
/// Compiles BTF decomposition, fill-reducing ordering, [`BatchRefactorTape`], and residual map
/// once at preparation time, uploads the fixed Doolittle schedule to persistent VRAM, and
/// pre-allocates `HipArena` buffers for zero-reallocation steady-state sweeps and two-stage
/// VRAM-resident `factor_vram_*` / `solve_vram_*` workflows.
pub struct HipBatchedSparseLu {
    host: SparseHostState,
    domain: PreparedDomain,
    gpu: Option<HipSparseGpuState>,
    vram_realloc_count: usize,
    roofline: Option<Arc<RooflineRecorder>>,
}

impl std::fmt::Debug for HipBatchedSparseLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedSparseLu")
            .field("dim", &self.host.dim)
            .field("nnz_pattern", &self.host.nnz_pattern)
            .field("num_btf_blocks", &self.host.num_btf_blocks)
            .field("num_slots", &self.host.tape.num_slots())
            .field("domain", &self.domain)
            .field("gpu_active", &self.gpu.is_some())
            .field("vram_batch_size", &self.host.vram_factored_batch)
            .field("vram_realloc_count", &self.vram_realloc_count)
            .field("roofline_attached", &self.roofline.is_some())
            .finish()
    }
}

struct PreparedSparsePlan {
    symbolic: SymbolicLu<u32>,
    csr_map: CsrResidualMap,
    dim: usize,
    nnz_pattern: usize,
    num_btf_blocks: usize,
    tape: BatchRefactorTape,
    pattern_slots: Vec<u32>,
}

impl HipBatchedSparseLu {
    fn prepare_from_sample_inner<T: KernelScalar, I: SparseIndex>(
        sample: CompressedView<'_, T, I>,
        options: HipBatchedSparseLuOptions,
        domain: PreparedDomain,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        if sample.nrows() != sample.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = sample.nrows();
        let nnz = sample.nnz();

        if n > u32::MAX as usize || nnz > u32::MAX as usize {
            return Err(StructureError::IndexOverflow.into());
        }

        let pattern_u32 = convert_pattern_to_u32(&sample.to_pattern())?;
        let sample_u32 = CompressedView::from_parts(&pattern_u32, sample.values())?;

        let sym_opts = SymbolicLuOptions {
            ordering: options.ordering,
            use_btf: options.use_btf,
        };
        let symbolic = SymbolicLu::with_options(&pattern_u32, sym_opts)?;
        let num_btf_blocks = symbolic.num_blocks();

        let num_opts = NumericLuOptions {
            min_pivot_abs: options.min_pivot_abs,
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

        Self::finish_prepare(
            PreparedSparsePlan {
                symbolic,
                csr_map,
                dim: n,
                nnz_pattern: nnz,
                num_btf_blocks,
                tape,
                pattern_slots,
            },
            options,
            domain,
        )
    }

    fn finish_prepare(
        plan: PreparedSparsePlan,
        options: HipBatchedSparseLuOptions,
        domain: PreparedDomain,
    ) -> Result<Self, SolveError> {
        let PreparedSparsePlan {
            symbolic,
            csr_map,
            dim,
            nnz_pattern,
            num_btf_blocks,
            tape,
            pattern_slots,
        } = plan;
        let ctx_opt = HipContext::global();
        let initial_elem_bytes = match domain {
            PreparedDomain::Real => options.precision.resolve(ctx_opt, false).elem_bytes(),
            PreparedDomain::Complex => options.precision.resolve(ctx_opt, true).elem_bytes(),
            PreparedDomain::Any => options
                .precision
                .resolve(ctx_opt, false)
                .elem_bytes()
                .max(options.precision.resolve(ctx_opt, true).elem_bytes()),
        };

        let gpu = HipSparseGpuState::try_init(
            &tape,
            &pattern_slots,
            nnz_pattern,
            options,
            initial_elem_bytes,
        )
        .ok();
        let scratch = HostPolishScratch::new(dim, tape.num_slots());

        let max_b = options.max_batch_size;
        let num_slots = tape.num_slots();
        let cpu_only = gpu.is_none();
        let want_real = matches!(domain, PreparedDomain::Real | PreparedDomain::Any);
        let want_cplx = matches!(domain, PreparedDomain::Complex | PreparedDomain::Any);

        let host = SparseHostState {
            symbolic,
            csr_map,
            dim,
            nnz_pattern,
            num_btf_blocks,
            tape,
            pattern_slots,
            options,
            scratch,
            vram_domain: VramFactorDomain::None,
            vram_factored_batch: 0,
            vram_factored_stride: 0,
            vram_precision: HipBatchedSparsePrecision::Auto,
            vram_gpu_status: Vec::with_capacity(max_b),
            vram_lane_state: Vec::with_capacity(max_b),
            vram_values_f64: Vec::with_capacity(if want_real {
                max_b.saturating_mul(nnz_pattern)
            } else {
                0
            }),
            vram_values_c64: Vec::with_capacity(if want_cplx {
                max_b.saturating_mul(nnz_pattern)
            } else {
                0
            }),
            vram_cpu_slots_re: Vec::with_capacity(if cpu_only {
                max_b.saturating_mul(num_slots)
            } else {
                0
            }),
            vram_cpu_slots_im: Vec::with_capacity(if cpu_only && want_cplx {
                max_b.saturating_mul(num_slots)
            } else {
                0
            }),
            vram_cpu_lus_f64: Vec::new(),
            vram_cpu_lus_c64: Vec::new(),
            last_singular_lanes: Vec::with_capacity(max_b.min(64)),
        };

        Ok(Self {
            host,
            domain,
            gpu,
            vram_realloc_count: 0,
            roofline: None,
        })
    }

    /// Analyze a representative real `f64` sparse circuit `sample` (CSC or CSR), compile its
    /// BTF + fill-reduced [`BatchRefactorTape`], upload the schedule into VRAM when HIP is active,
    /// and pre-allocate `HipArena` buffers for up to `options.max_batch_size` circuits.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.validate()` fails,
    /// [`SolveError::NonSquare`] if `sample` is not square, [`SolveError::NonFinite`] if `sample`
    /// contains non-finite values, [`SolveError`] if symbolic/numeric factorization or tape
    /// compilation fails, or [`SolveError`] wrapping [`StructureError::IndexOverflow`] if
    /// dimensions exceed `u32::MAX`.
    pub fn prepare_from_sample_f64<I: SparseIndex>(
        sample: CompressedView<'_, f64, I>,
        options: HipBatchedSparseLuOptions,
    ) -> Result<Self, SolveError> {
        Self::prepare_from_sample_inner(sample, options, PreparedDomain::Real)
    }

    /// Analyze a representative complex `Complex64` sparse RF/AC matrix `sample` (CSC or CSR),
    /// compile its BTF + fill-reduced [`BatchRefactorTape`], upload the schedule into VRAM when
    /// HIP is active, and pre-allocate `HipArena` buffers for up to `options.max_batch_size`
    /// circuits.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.validate()` fails,
    /// [`SolveError::NonSquare`] if `sample` is not square, [`SolveError::NonFinite`] if `sample`
    /// contains non-finite values, [`SolveError`] if symbolic/numeric factorization or tape
    /// compilation fails, or [`SolveError`] wrapping [`StructureError::IndexOverflow`] if
    /// dimensions exceed `u32::MAX`.
    pub fn prepare_from_sample_complex64<I: SparseIndex>(
        sample: CompressedView<'_, Complex64, I>,
        options: HipBatchedSparseLuOptions,
    ) -> Result<Self, SolveError> {
        Self::prepare_from_sample_inner(sample, options, PreparedDomain::Complex)
    }

    /// Analyze a sparse CSC or CSR [`CompressedPattern`] directly without numerical sample values,
    /// compiling its BTF + fill-reduced [`BatchRefactorTape`] and pre-allocating VRAM arenas.
    ///
    /// When `options.precision` is [`HipBatchedSparsePrecision::Auto`], the resulting engine can
    /// execute both real `f64` and complex `Complex64` batches with zero VRAM reallocations. When
    /// an explicit real or complex precision is selected, the engine binds to that domain.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.validate()` fails,
    /// [`SolveError::NonSquare`] if `pattern` is not square, [`SolveError`] if the pattern is
    /// structurally singular or fails symbolic analysis, or [`SolveError`] wrapping
    /// [`StructureError::IndexOverflow`] if dimensions exceed `u32::MAX`.
    pub fn prepare_from_pattern<I: SparseIndex>(
        pattern: CompressedPattern<I>,
        options: HipBatchedSparseLuOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = pattern.nrows();
        let nnz = pattern.nnz();

        if n > u32::MAX as usize || nnz > u32::MAX as usize {
            return Err(StructureError::IndexOverflow.into());
        }

        let pattern_u32 = convert_pattern_to_u32(&pattern)?;
        let sym_opts = SymbolicLuOptions {
            ordering: options.ordering,
            use_btf: options.use_btf,
        };
        let symbolic = SymbolicLu::with_options(&pattern_u32, sym_opts)?;
        let num_btf_blocks = symbolic.num_blocks();

        let synthetic_vals = build_synthetic_nominal_values(&pattern_u32, &symbolic);
        let sample_view = CompressedView::from_parts(&pattern_u32, &synthetic_vals)?;
        let num_opts = NumericLuOptions {
            min_pivot_abs: options.min_pivot_abs,
            ..NumericLuOptions::default()
        };
        let mut factor_scratch = MemBuffer::new(StackReq::EMPTY);
        let nominal_lu = SparseLu::factor(
            sample_view,
            &symbolic,
            num_opts,
            Executor::Seq,
            &mut factor_scratch,
        )?;

        let tape = BatchRefactorTape::compile_from_lu(&nominal_lu)?;
        let pattern_slots = tape.map_pattern_slots(&pattern_u32)?;
        let csr_map = CsrResidualMap::from_pattern(&pattern_u32);

        let domain = if options.precision.is_complex() {
            PreparedDomain::Complex
        } else if options.precision.is_real() {
            PreparedDomain::Real
        } else {
            PreparedDomain::Any
        };

        Self::finish_prepare(
            PreparedSparsePlan {
                symbolic,
                csr_map,
                dim: n,
                nnz_pattern: nnz,
                num_btf_blocks,
                tape,
                pattern_slots,
            },
            options,
            domain,
        )
    }

    /// Matrix dimension `n` (`n × n`).
    #[must_use]
    #[inline]
    pub fn dim(&self) -> usize {
        self.host.dim
    }

    /// Structural nonzero count of the prepared sparsity pattern.
    #[must_use]
    #[inline]
    pub fn nnz_pattern(&self) -> usize {
        self.host.nnz_pattern
    }

    /// Number of compacted `L + U` factor slots per circuit in the compiled schedule.
    #[must_use]
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.host.tape.num_slots()
    }

    /// Number of Block Triangular Form (`BTF`) diagonal blocks discovered during symbolic setup.
    #[must_use]
    #[inline]
    pub fn num_btf_blocks(&self) -> usize {
        self.host.num_btf_blocks
    }

    /// Returns `true` when the compiled schedule and VRAM arenas are active on an AMD HIP GPU.
    #[must_use]
    #[inline]
    pub fn is_gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// Number of circuits currently factored and resident via [`Self::factor_vram_f64`] or
    /// [`Self::factor_vram_complex64`].
    #[must_use]
    #[inline]
    pub fn vram_batch_size(&self) -> usize {
        self.host.vram_factored_batch
    }

    /// Cumulative number of VRAM buffer reallocations performed after initial preparation
    /// (`0` when all sweeps stay within `max_batch_size` and `max_nrhs`).
    #[must_use]
    #[inline]
    pub fn vram_realloc_count(&self) -> usize {
        self.vram_realloc_count
    }

    /// Active options for this prepared solver.
    #[must_use]
    #[inline]
    pub fn options(&self) -> &HipBatchedSparseLuOptions {
        &self.host.options
    }

    /// Attach a [`RooflineRecorder`] to capture hardware GPU timing samples from HIP flights.
    #[must_use]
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
    #[must_use]
    #[inline]
    pub fn roofline_recorder(&self) -> Option<&Arc<RooflineRecorder>> {
        self.roofline.as_ref()
    }

    /// Borrow the underlying compiled [`BatchRefactorTape`].
    #[must_use]
    #[inline]
    pub fn tape(&self) -> &BatchRefactorTape {
        &self.host.tape
    }

    /// Zero-based indices of lanes detected as singular in the most recent batch call.
    #[must_use]
    #[inline]
    pub fn last_singular_lanes(&self) -> &[usize] {
        &self.host.last_singular_lanes
    }

    /// Pre-size the persistent VRAM chunk and factor arenas for up to `max_batch_size` circuits
    /// and `max_nrhs` right-hand sides per circuit.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if either argument is `0`, or
    /// [`SolveError::OutOfRange`] if GPU allocation fails.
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
            let elem_bytes = match self.domain {
                PreparedDomain::Real => self
                    .host
                    .options
                    .precision
                    .resolve(Some(gpu.schedule.ctx), false)
                    .elem_bytes(),
                PreparedDomain::Complex => self
                    .host
                    .options
                    .precision
                    .resolve(Some(gpu.schedule.ctx), true)
                    .elem_bytes(),
                PreparedDomain::Any => 16,
            };
            let need_chunk = self.host.options.chunk_size.min(max_batch_size).max(1);
            gpu.ensure_chunk_capacity(
                ChunkCapacitySpec {
                    n: self.host.dim,
                    nnz: self.host.nnz_pattern,
                    num_slots: self.host.tape.num_slots(),
                    need_chunk,
                    need_nrhs: max_nrhs,
                    need_elem_bytes: elem_bytes,
                },
                &mut self.vram_realloc_count,
            )
            .map_err(|_| SolveError::OutOfRange)?;
            gpu.ensure_vram_capacity(
                self.host.nnz_pattern,
                self.host.tape.num_slots(),
                max_batch_size,
                elem_bytes,
                &mut self.vram_realloc_count,
            )
            .map_err(|_| SolveError::OutOfRange)?;
        }

        let nnz = self.host.nnz_pattern;
        let num_slots = self.host.tape.num_slots();
        let cpu_only = self.gpu.is_none();
        let want_real = matches!(self.domain, PreparedDomain::Real | PreparedDomain::Any);
        let want_cplx = matches!(self.domain, PreparedDomain::Complex | PreparedDomain::Any);
        if self.host.vram_gpu_status.capacity() < max_batch_size {
            self.host
                .vram_gpu_status
                .reserve(max_batch_size - self.host.vram_gpu_status.len());
        }
        if self.host.vram_lane_state.capacity() < max_batch_size {
            self.host
                .vram_lane_state
                .reserve(max_batch_size - self.host.vram_lane_state.len());
        }
        if want_real {
            let need = max_batch_size.saturating_mul(nnz);
            if self.host.vram_values_f64.capacity() < need {
                self.host
                    .vram_values_f64
                    .reserve(need - self.host.vram_values_f64.len());
            }
        }
        if want_cplx {
            let need = max_batch_size.saturating_mul(nnz);
            if self.host.vram_values_c64.capacity() < need {
                self.host
                    .vram_values_c64
                    .reserve(need - self.host.vram_values_c64.len());
            }
        }
        if cpu_only {
            let need_s = max_batch_size.saturating_mul(num_slots);
            if self.host.vram_cpu_slots_re.capacity() < need_s {
                self.host
                    .vram_cpu_slots_re
                    .reserve(need_s - self.host.vram_cpu_slots_re.len());
            }
            if want_cplx && self.host.vram_cpu_slots_im.capacity() < need_s {
                self.host
                    .vram_cpu_slots_im
                    .reserve(need_s - self.host.vram_cpu_slots_im.len());
            }
        }

        self.host.options.max_batch_size = self.host.options.max_batch_size.max(max_batch_size);
        self.host.options.max_nrhs = self.host.options.max_nrhs.max(max_nrhs);

        Ok(())
    }

    fn ensure_domain(&self, expect_complex: bool) -> Result<(), SolveError> {
        match (self.domain, expect_complex) {
            (PreparedDomain::Real, true) => Err(SolveError::InvalidOption {
                name: "precision",
                requirement: "engine prepared for real f64 systems",
            }),
            (PreparedDomain::Complex, false) => Err(SolveError::InvalidOption {
                name: "precision",
                requirement: "engine prepared for Complex64 systems",
            }),
            _ => Ok(()),
        }
    }

    fn validate_contiguous_args(
        &self,
        batch_size: usize,
        nrhs: usize,
        vals_len: usize,
        rhs_len: usize,
        x_len: usize,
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

        if x_len != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (x_len, 1),
            });
        }

        Ok(())
    }

    fn validate_and_resize_slices<T: Copy>(
        &self,
        batch_values: &[&[T]],
        batch_rhs: &[&[T]],
        batch_x: &mut [Vec<T>],
        nrhs: usize,
        zero: T,
    ) -> Result<(), SolveError> {
        let batch_size = batch_values.len();

        if batch_rhs.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (batch_rhs.len(), 1),
            });
        }

        if batch_x.len() != batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (batch_x.len(), 1),
            });
        }

        let nnz = self.host.nnz_pattern;
        let expected_rhs = self
            .host
            .dim
            .checked_mul(nrhs)
            .ok_or(SolveError::OutOfRange)?;

        for (vals, rhs) in batch_values.iter().zip(batch_rhs.iter()) {
            if vals.len() != nnz {
                return Err(SolveError::DimensionMismatch {
                    expected: (nnz, 1),
                    actual: (vals.len(), 1),
                });
            }

            if rhs.len() != expected_rhs {
                return Err(SolveError::DimensionMismatch {
                    expected: (expected_rhs, 1),
                    actual: (rhs.len(), 1),
                });
            }
        }

        for dst in batch_x.iter_mut() {
            if dst.len() != expected_rhs {
                dst.resize(expected_rhs, zero);
            }
        }

        Ok(())
    }

    fn empty_report(
        &self,
        batch_size: usize,
        nrhs: usize,
        is_complex: bool,
    ) -> HipBatchedSparseLuReport {
        HipBatchedSparseLuReport {
            batch_size,
            nrhs,
            chunks: 0,
            gpu_lanes: 0,
            cpu_fallback_lanes: batch_size,
            singular_lanes: 0,
            polished_lanes: 0,
            max_berr: 0.0,
            vram_reallocs: 0,
            graph_replays: 0,
            used_gpu: false,
            used_precision: if is_complex {
                HipBatchedSparsePrecision::Complex64
            } else {
                HipBatchedSparsePrecision::Fp64
            },
            total_gpu_hardware_ns: 0,
        }
    }

    /// Factor and solve `batch_size` real `f64` sparse circuits from contiguous flat arrays.
    ///
    /// - `batch_values` has layout `[lane][nnz]` with length `batch_size * self.nnz_pattern()`.
    /// - `batch_rhs` and `batch_x` have layout `[lane][col][orig_row]` with length
    ///   `batch_size * nrhs * self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for complex systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// any slice length does not match `(batch_size, nrhs, dim, nnz_pattern)`.
    pub fn solve_batch_f64(
        &mut self,
        batch_values: &[f64],
        batch_rhs: &[f64],
        batch_x: &mut [f64],
        batch_size: usize,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;
        self.validate_contiguous_args(
            batch_size,
            nrhs,
            batch_values.len(),
            batch_rhs.len(),
            batch_x.len(),
        )?;

        if batch_size == 0 || self.host.dim == 0 {
            self.host.last_singular_lanes.clear();
            return Ok(self.empty_report(batch_size, nrhs, false));
        }

        let input = ContiguousInput {
            nnz: self.host.nnz_pattern,
            nr: self.host.dim * nrhs,
            values: batch_values,
            rhs: batch_rhs,
        };
        let mut output = ContiguousOutput {
            nr: self.host.dim * nrhs,
            out: batch_x,
        };

        if let Some(gpu) = self.gpu.as_mut()
            && let Ok(rep) = execute_gpu_batch(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                (batch_size, nrhs),
                &input,
                &mut output,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_batch_real(batch_size, nrhs, &input, &mut output, exec))
    }

    /// Factor and solve real `f64` sparse circuits supplied as per-circuit slices (`&[&[f64]]`),
    /// resizing each output vector in `batch_x` only when its length differs from `nrhs * dim`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for complex systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// slice counts or per-circuit lengths are incompatible.
    pub fn solve_batch_slices_f64(
        &mut self,
        batch_values: &[&[f64]],
        batch_rhs: &[&[f64]],
        batch_x: &mut [Vec<f64>],
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;
        self.validate_and_resize_slices(batch_values, batch_rhs, batch_x, nrhs, 0.0)?;
        let batch_size = batch_values.len();

        if batch_size == 0 || self.host.dim == 0 {
            self.host.last_singular_lanes.clear();
            return Ok(self.empty_report(batch_size, nrhs, false));
        }

        let input = PerCircuitInput {
            values: batch_values,
            rhs: batch_rhs,
        };
        let mut output = PerCircuitOutput { out: batch_x };

        if let Some(gpu) = self.gpu.as_mut()
            && let Ok(rep) = execute_gpu_batch(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                (batch_size, nrhs),
                &input,
                &mut output,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_batch_real(batch_size, nrhs, &input, &mut output, exec))
    }

    /// Factor and solve `batch_size` complex `Complex64` sparse circuits from contiguous arrays.
    ///
    /// - `batch_values` has layout `[lane][nnz]` with length `batch_size * self.nnz_pattern()`.
    /// - `batch_rhs` and `batch_x` have layout `[lane][col][orig_row]` with length
    ///   `batch_size * nrhs * self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for real systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// any slice length does not match `(batch_size, nrhs, dim, nnz_pattern)`.
    pub fn solve_batch_complex64(
        &mut self,
        batch_values: &[Complex64],
        batch_rhs: &[Complex64],
        batch_x: &mut [Complex64],
        batch_size: usize,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;
        self.validate_contiguous_args(
            batch_size,
            nrhs,
            batch_values.len(),
            batch_rhs.len(),
            batch_x.len(),
        )?;

        if batch_size == 0 || self.host.dim == 0 {
            self.host.last_singular_lanes.clear();
            return Ok(self.empty_report(batch_size, nrhs, true));
        }

        let input = ContiguousInput {
            nnz: self.host.nnz_pattern,
            nr: self.host.dim * nrhs,
            values: batch_values,
            rhs: batch_rhs,
        };
        let mut output = ContiguousOutput {
            nr: self.host.dim * nrhs,
            out: batch_x,
        };

        if let Some(gpu) = self.gpu.as_mut()
            && let Ok(rep) = execute_gpu_batch(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                (batch_size, nrhs),
                &input,
                &mut output,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_batch_complex(batch_size, nrhs, &input, &mut output, exec))
    }

    /// Factor and solve complex `Complex64` sparse circuits supplied as per-circuit slices
    /// (`&[&[Complex64]]`), resizing each output vector in `batch_x` only when needed.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for real systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// slice counts or per-circuit lengths are incompatible.
    pub fn solve_batch_slices_complex64(
        &mut self,
        batch_values: &[&[Complex64]],
        batch_rhs: &[&[Complex64]],
        batch_x: &mut [Vec<Complex64>],
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;
        self.validate_and_resize_slices(batch_values, batch_rhs, batch_x, nrhs, Complex64::ZERO)?;
        let batch_size = batch_values.len();

        if batch_size == 0 || self.host.dim == 0 {
            self.host.last_singular_lanes.clear();
            return Ok(self.empty_report(batch_size, nrhs, true));
        }

        let input = PerCircuitInput {
            values: batch_values,
            rhs: batch_rhs,
        };
        let mut output = PerCircuitOutput { out: batch_x };

        if let Some(gpu) = self.gpu.as_mut()
            && let Ok(rep) = execute_gpu_batch(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                (batch_size, nrhs),
                &input,
                &mut output,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_batch_complex(batch_size, nrhs, &input, &mut output, exec))
    }

    /// Factor `batch_size` real `f64` sparse circuits ONCE into persistent VRAM factor slots.
    ///
    /// Subsequent [`Self::solve_vram_f64`] calls solve any number of single- or multi-RHS batches
    /// directly against the GPU-resident `L`/`U` factors with zero re-factorization and zero VRAM
    /// reallocations (for `batch_size <= max_batch_size`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for complex systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `batch_values.len() != batch_size * self.nnz_pattern()`.
    pub fn factor_vram_f64(
        &mut self,
        batch_values: &[f64],
        batch_size: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;

        let expected_vals = batch_size
            .checked_mul(self.host.nnz_pattern)
            .ok_or(SolveError::OutOfRange)?;

        if batch_values.len() != expected_vals {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_vals, 1),
                actual: (batch_values.len(), 1),
            });
        }

        self.host.vram_domain = VramFactorDomain::Real;
        self.host.vram_factored_batch = batch_size;
        self.host.vram_factored_stride = aligned_stride(batch_size);
        self.host.vram_cpu_lus_f64.clear();

        if batch_size == 0 || self.host.dim == 0 {
            self.host.vram_gpu_status.clear();
            self.host.vram_gpu_status.resize(batch_size, 1);
            self.host.vram_lane_state.clear();
            self.host
                .vram_lane_state
                .resize(batch_size, VramLaneState::GpuFactored);
            self.host.vram_values_f64.clear();
            self.host.last_singular_lanes.clear();
            return Ok(self.empty_report(batch_size, 0, false));
        }

        self.host.vram_values_f64.clear();
        self.host.vram_values_f64.extend_from_slice(batch_values);
        self.host.vram_gpu_status.clear();
        self.host.vram_gpu_status.resize(batch_size, 0);
        self.host.vram_lane_state.clear();
        self.host
            .vram_lane_state
            .resize(batch_size, VramLaneState::Singular);

        if let Some(gpu) = self.gpu.as_mut()
            && let Ok(rep) = execute_gpu_factor_vram(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                batch_values,
                batch_size,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_factor_vram_real(batch_values, batch_size, exec))
    }

    /// Solve `nrhs` real `f64` right-hand sides per circuit directly against the VRAM-resident
    /// factors prepared by [`Self::factor_vram_f64`] without re-factoring.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for complex systems,
    /// [`SolveError::InvalidFactorization`] if [`Self::factor_vram_f64`] has not been called,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `batch_rhs` or `batch_x` length differs from `self.vram_batch_size() * nrhs * self.dim()`.
    pub fn solve_vram_f64(
        &mut self,
        batch_rhs: &[f64],
        batch_x: &mut [f64],
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(false)?;

        if self.host.vram_domain != VramFactorDomain::Real {
            return Err(SolveError::InvalidFactorization);
        }

        let batch_size = self.host.vram_factored_batch;
        let expected_rhs = batch_size
            .checked_mul(nrhs)
            .and_then(|v| v.checked_mul(self.host.dim))
            .ok_or(SolveError::OutOfRange)?;

        if batch_rhs.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (batch_rhs.len(), 1),
            });
        }

        if batch_x.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (batch_x.len(), 1),
            });
        }

        if batch_size == 0 || self.host.dim == 0 || nrhs == 0 {
            return Ok(self.empty_report(batch_size, nrhs, false));
        }

        if let Some(gpu) = self.gpu.as_mut()
            && self.host.vram_precision.is_real()
            && let Ok(rep) = execute_gpu_solve_vram(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                batch_rhs,
                batch_x,
                nrhs,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_solve_vram_real(batch_rhs, batch_x, nrhs, exec))
    }

    /// Factor `batch_size` complex `Complex64` sparse circuits ONCE into persistent VRAM factor
    /// slots for repeated [`Self::solve_vram_complex64`] sweeps.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for real systems,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `batch_values.len() != batch_size * self.nnz_pattern()`.
    pub fn factor_vram_complex64(
        &mut self,
        batch_values: &[Complex64],
        batch_size: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;

        let expected_vals = batch_size
            .checked_mul(self.host.nnz_pattern)
            .ok_or(SolveError::OutOfRange)?;

        if batch_values.len() != expected_vals {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_vals, 1),
                actual: (batch_values.len(), 1),
            });
        }

        self.host.vram_domain = VramFactorDomain::Complex;
        self.host.vram_factored_batch = batch_size;
        self.host.vram_factored_stride = aligned_stride(batch_size);
        self.host.vram_cpu_lus_c64.clear();

        if batch_size == 0 || self.host.dim == 0 {
            self.host.vram_gpu_status.clear();
            self.host.vram_gpu_status.resize(batch_size, 1);
            self.host.vram_lane_state.clear();
            self.host
                .vram_lane_state
                .resize(batch_size, VramLaneState::GpuFactored);
            self.host.vram_values_c64.clear();
            self.host.last_singular_lanes.clear();
            return Ok(self.empty_report(batch_size, 0, true));
        }

        self.host.vram_values_c64.clear();
        self.host.vram_values_c64.extend_from_slice(batch_values);
        self.host.vram_gpu_status.clear();
        self.host.vram_gpu_status.resize(batch_size, 0);
        self.host.vram_lane_state.clear();
        self.host
            .vram_lane_state
            .resize(batch_size, VramLaneState::Singular);

        if let Some(gpu) = self.gpu.as_mut()
            && let Ok(rep) = execute_gpu_factor_vram(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                batch_values,
                batch_size,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_factor_vram_complex(batch_values, batch_size, exec))
    }

    /// Solve `nrhs` complex `Complex64` right-hand sides per circuit directly against the
    /// VRAM-resident factors prepared by [`Self::factor_vram_complex64`] without re-factoring.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if prepared exclusively for real systems,
    /// [`SolveError::InvalidFactorization`] if [`Self::factor_vram_complex64`] has not been called,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `batch_rhs` or `batch_x` length differs from `self.vram_batch_size() * nrhs * self.dim()`.
    pub fn solve_vram_complex64(
        &mut self,
        batch_rhs: &[Complex64],
        batch_x: &mut [Complex64],
        nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<HipBatchedSparseLuReport, SolveError> {
        self.ensure_domain(true)?;

        if self.host.vram_domain != VramFactorDomain::Complex {
            return Err(SolveError::InvalidFactorization);
        }

        let batch_size = self.host.vram_factored_batch;
        let expected_rhs = batch_size
            .checked_mul(nrhs)
            .and_then(|v| v.checked_mul(self.host.dim))
            .ok_or(SolveError::OutOfRange)?;

        if batch_rhs.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (batch_rhs.len(), 1),
            });
        }

        if batch_x.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (batch_x.len(), 1),
            });
        }

        if batch_size == 0 || self.host.dim == 0 || nrhs == 0 {
            return Ok(self.empty_report(batch_size, nrhs, true));
        }

        if let Some(gpu) = self.gpu.as_mut()
            && self.host.vram_precision.is_complex()
            && let Ok(rep) = execute_gpu_solve_vram(
                &mut self.host,
                gpu,
                &mut self.vram_realloc_count,
                batch_rhs,
                batch_x,
                nrhs,
                exec,
                self.roofline.as_deref(),
            )
        {
            return Ok(rep);
        }

        Ok(self
            .host
            .execute_cpu_solve_vram_complex(batch_rhs, batch_x, nrhs, exec))
    }
}
