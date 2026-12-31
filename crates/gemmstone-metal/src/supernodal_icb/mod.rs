//! Caracal-style Static GPU Supernodal ICB Executor ([`MetalStaticSupernodalExecutor`]) compiling
//! a [`StaticSupernodalSchedule`] once into a reusable Apple Metal [`MetalComputeGraph`]
//! (`MTLIndirectCommandBuffer`) with explicit wave barriers and zero warm-loop host or GPU
//! allocations (SC '25 `10.1145/3712285.3759792`).
#![deny(unsafe_op_in_unsafe_fn)]

mod cpu;

use self::cpu::{factor_schedule_cpu_f64, solve_vec_with_panels_f64_impl};
use crate::frontal::MetalFrontalPrecision;
use crate::telemetry::{record_gpu_receipt, resolve_queue_kind};
use cauldrun_core::{ComputeDispatchReceipt, JobPriority};
use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalComputeGraph, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MetalPod, MetalQueueKind, MtlSize, SharedMetalBuffer, ds_to_f64,
    f64_to_ds,
};
use cauldrun_scheduler::RooflineRecorder;
use gemmstone_core::SolveError;
use gemmstone_sparse::{
    SparseIndex, StaticSupernodalSchedule, SupernodalTaskKind, SymbolicCholesky,
};
use std::sync::{Arc, OnceLock};

const SUPERNODAL_ICB_MSL: &str = include_str!("../../shaders/supernodal_icb.metal");

/// Constant-buffer offset stride in bytes (`256` satisfies Metal's strictest constant-buffer
/// alignment across all Apple GPUs and `MTL_DEBUG_LAYER=1`).
const PARAM_SLOT_STRIDE: usize = 256;

const ZERO_TG_THREADS: usize = 64;
const SCATTER_TG_THREADS: usize = 64;
const POTRF_TG_THREADS: usize = 64;
const TRSM_TG_THREADS: usize = 64;
const SYRK_TG_DIM: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IcbScatterEntryPod {
    flat_panel_offset: u32,
    src_offset: u32,
    mirror_offset: u32,
    is_diag: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IcbZeroParams {
    total_panel_elems: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IcbScatterParams {
    num_entries: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IcbPotrfParams {
    panel_offset: u32,
    width: u32,
    ld: u32,
    col_start: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IcbTrsmParams {
    panel_offset: u32,
    width: u32,
    ld: u32,
    row_start: u32,
    row_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IcbSyrkGemmParams {
    src_panel_offset: u32,
    src_m: u32,
    src_w: u32,
    src_p_start: u32,
    src_p_end: u32,
    dst_panel_offset: u32,
    dst_m: u32,
    dst_w: u32,
    rel_map_offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<IcbScatterEntryPod>() == 16);
    assert!(std::mem::size_of::<IcbZeroParams>() == 16);
    assert!(std::mem::size_of::<IcbScatterParams>() == 16);
    assert!(std::mem::size_of::<IcbPotrfParams>() == 16);
    assert!(std::mem::size_of::<IcbTrsmParams>() == 32);
    assert!(std::mem::size_of::<IcbSyrkGemmParams>() == 48);
    assert!(std::mem::size_of::<IcbSyrkGemmParams>() <= PARAM_SLOT_STRIDE);
};

// SAFETY: Every ABI parameter struct is `#[repr(C)]` composed solely of `u32` fields with
// explicit padding and compile-time size assertions matching `supernodal_icb.metal`.
unsafe impl MetalPod for IcbScatterEntryPod {}
unsafe impl MetalPod for IcbZeroParams {}
unsafe impl MetalPod for IcbScatterParams {}
unsafe impl MetalPod for IcbPotrfParams {}
unsafe impl MetalPod for IcbTrsmParams {}
unsafe impl MetalPod for IcbSyrkGemmParams {}

struct SupernodalIcbPipelines {
    zero_f32: Arc<MetalPipeline>,
    scatter_f32: Arc<MetalPipeline>,
    potrf_f32: Arc<MetalPipeline>,
    trsm_f32: Arc<MetalPipeline>,
    syrk_f32: Arc<MetalPipeline>,
    zero_ds: Arc<MetalPipeline>,
    scatter_ds: Arc<MetalPipeline>,
    potrf_ds: Arc<MetalPipeline>,
    trsm_ds: Arc<MetalPipeline>,
    syrk_ds: Arc<MetalPipeline>,
}

static SUPERNODAL_ICB_PIPELINES: OnceLock<Result<SupernodalIcbPipelines, String>> = OnceLock::new();

fn icb_pipelines(ctx: &MetalContext) -> Result<&'static SupernodalIcbPipelines, MetalError> {
    let res = SUPERNODAL_ICB_PIPELINES.get_or_init(|| {
        let src = format!("#include <metal_stdlib>\n{DS_FLOAT2_MSL_HEADER}\n{SUPERNODAL_ICB_MSL}");
        let names = [
            "icb_zero_panels_f32",
            "icb_scatter_lower_f32",
            "icb_potrf_diag_f32",
            "icb_trsm_subblock_f32",
            "icb_syrk_gemm_update_f32",
            "icb_zero_panels_ds",
            "icb_scatter_lower_ds",
            "icb_potrf_diag_ds",
            "icb_trsm_subblock_ds",
            "icb_syrk_gemm_update_ds",
        ];

        // Compile with `fast_math = false` so IEEE-754 rounding in DS error-free transforms holds.
        let pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_supernodal_icb_msl_v1",
                &src,
                &names,
                false,
            )
            .map_err(|e| e.to_string())?;
        let [
            zero_f32,
            scatter_f32,
            potrf_f32,
            trsm_f32,
            syrk_f32,
            zero_ds,
            scatter_ds,
            potrf_ds,
            trsm_ds,
            syrk_ds,
        ]: [Arc<MetalPipeline>; 10] = pipes
            .try_into()
            .map_err(|_| "expected 10 supernodal ICB Metal pipelines".to_string())?;

        Ok(SupernodalIcbPipelines {
            zero_f32,
            scatter_f32,
            potrf_f32,
            trsm_f32,
            syrk_f32,
            zero_ds,
            scatter_ds,
            potrf_ds,
            trsm_ds,
            syrk_ds,
        })
    });

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "supernodal_icb".into(),
        message: msg.clone(),
    })
}

/// Execution telemetry returned by [`MetalStaticSupernodalExecutor::factor_into_f64`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalStaticSupernodalReport {
    /// Matrix dimension `n`.
    pub dim: usize,
    /// Number of supernodes factored.
    pub num_supernodes: usize,
    /// Total compute passes replayed (zero + scatter + `POTRF`/`TRSM`/`SYRK+GEMM` tasks).
    pub pass_count: usize,
    /// Number of explicit barrier-separated schedule waves.
    pub num_waves: usize,
    /// `true` when executed on Apple Metal GPU.
    pub used_gpu: bool,
    /// `true` when replayed through a pre-encoded hardware `MTLIndirectCommandBuffer`.
    pub used_icb: bool,
    /// Effective GPU execution time in microseconds (`0` on CPU fallback).
    pub gpu_us: u64,
    /// Hardware GPU execution time in nanoseconds reported by Metal timestamp counters
    /// (`ComputeDispatchReceipt::hardware_gpu_elapsed_ns()`), or `None` on CPU fallback or when
    /// hardware timestamps were unavailable.
    pub gpu_hardware_ns: Option<u64>,
}

/// Heap-pinned UMA buffers referenced by the compiled [`MetalComputeGraph`].
struct StaticSupernodalBuffers {
    input_vals_buf: SharedMetalBuffer,
    panels_buf: SharedMetalBuffer,
    scatter_buf: SharedMetalBuffer,
    rel_map_buf: SharedMetalBuffer,
    params_buf: SharedMetalBuffer,
    status_buf: SharedMetalBuffer,
}

/// Self-contained compiled ICB state.
///
/// Field declaration order is safety-critical: Rust drops fields top-to-bottom, so `graph`
/// (which borrows `pass_bindings` and `buffers`) is guaranteed to drop BEFORE `pass_bindings`,
/// which drops BEFORE `buffers`.
struct GpuIcbState {
    graph: MetalComputeGraph<'static>,
    _pass_bindings: Box<[Box<[MetalBufferBinding<'static>]>]>,
    _buffers: Box<StaticSupernodalBuffers>,
    /// Raw pointer to OS-allocated `[MTLBuffer contents]` of `input_vals_buf`.
    input_vals_ptr: *mut u8,
    /// Raw pointer to OS-allocated `[MTLBuffer contents]` of `panels_buf`.
    panels_ptr: *const u8,
    /// Raw pointer to OS-allocated `[MTLBuffer contents]` of `status_buf`.
    status_ptr: *const u32,
}

// SAFETY: `GpuIcbState` owns all referenced UMA buffers exclusively, synchronizes every GPU
// replay synchronously under `&mut self`, and never exposes raw pointers across threads.
unsafe impl Send for GpuIcbState {}

/// Reusable Caracal-style static GPU supernodal Cholesky executor compiling a
/// [`StaticSupernodalSchedule`] once into a pre-encoded Apple Metal [`MetalComputeGraph`]
/// (`MTLIndirectCommandBuffer`) with zero warm-loop heap or GPU buffer allocations.
///
/// Supports both [`MetalFrontalPrecision::DoubleSingle`] (~`48`-bit, `< 1e-11` residual parity)
/// and [`MetalFrontalPrecision::Fp32`] (`< 1e-5` residual parity), falling back transparently to
/// CPU `FP64` schedule execution when Metal is unavailable or `CAULDRUN_DISABLE_METAL=1`.
pub struct MetalStaticSupernodalExecutor {
    schedule: StaticSupernodalSchedule,
    precision: MetalFrontalPrecision,
    expected_nnz: usize,
    priority: Option<JobPriority>,
    roofline: Option<Arc<RooflineRecorder>>,
    estimated_flops: u64,
    estimated_bytes: u64,
    gpu: Option<GpuIcbState>,
}

impl std::fmt::Debug for MetalStaticSupernodalExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalStaticSupernodalExecutor")
            .field("dim", &self.schedule.dim())
            .field("num_supernodes", &self.schedule.num_supernodes())
            .field("num_tasks", &self.schedule.tasks().len())
            .field("num_waves", &self.schedule.waves().len())
            .field("precision", &self.precision)
            .field("using_metal", &self.gpu.is_some())
            .field("uses_icb", &self.uses_indirect_command_buffer())
            .finish()
    }
}

impl MetalStaticSupernodalExecutor {
    /// Compile a [`StaticSupernodalSchedule`] (built from `symbolic`) into a reusable Metal
    /// `MTLIndirectCommandBuffer` compute graph.
    ///
    /// Pre-allocates every UMA buffer once and encodes all zero, lower-scatter, `POTRF`,
    /// sub-block `TRSM`, and trailing `SYRK+GEMM` passes with explicit hardware wave barriers.
    /// Falls back transparently to CPU `FP64` execution when Metal is unavailable or
    /// `CAULDRUN_DISABLE_METAL=1`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SymbolicMismatch`] if `schedule.dim() != symbolic.nrows()`, or
    /// [`SolveError::OutOfRange`] if buffer indices or counts overflow `u32`.
    pub fn compile<I: SparseIndex>(
        symbolic: &SymbolicCholesky<I>,
        schedule: StaticSupernodalSchedule,
        precision: MetalFrontalPrecision,
    ) -> Result<Self, SolveError> {
        if schedule.dim() != symbolic.nrows() {
            return Err(SolveError::SymbolicMismatch);
        }

        let expected_nnz = symbolic.nnz();
        let (estimated_flops, estimated_bytes) =
            estimate_schedule_workload(&schedule, expected_nnz, precision);
        let gpu = if schedule.total_panel_elems() > 0 && !schedule.tasks().is_empty() {
            MetalContext::global()
                .and_then(|ctx| compile_icb_state(ctx, &schedule, expected_nnz, precision).ok())
        } else {
            None
        };

        Ok(Self {
            schedule,
            precision,
            expected_nnz,
            priority: None,
            roofline: None,
            estimated_flops,
            estimated_bytes,
            gpu,
        })
    }

    /// Pin this executor's GPU graph submissions onto the dedicated Metal command queue matching
    /// `priority` (`JobPriority::Interactive` vs `JobPriority::Batch`).
    #[must_use]
    #[inline]
    pub const fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = Some(priority);
        self
    }

    /// Update or clear the explicit [`JobPriority`] queue override (`None` follows ambient
    /// scheduler priority).
    #[inline]
    pub fn set_priority(&mut self, priority: Option<JobPriority>) {
        self.priority = priority;
    }

    /// Explicitly configured [`JobPriority`] override, if any.
    #[inline]
    pub const fn priority(&self) -> Option<JobPriority> {
        self.priority
    }

    /// Effective [`MetalQueueKind`] targeted by this executor.
    #[inline]
    pub fn queue_kind(&self) -> MetalQueueKind {
        resolve_queue_kind(self.priority)
    }

    /// Attach a [`RooflineRecorder`] to record zero-allocation hardware GPU execution telemetry
    /// on every factorization replay.
    #[must_use]
    #[inline]
    pub fn with_roofline_recorder(mut self, recorder: Arc<RooflineRecorder>) -> Self {
        self.roofline = Some(recorder);
        self
    }

    /// Update or clear the attached [`RooflineRecorder`].
    #[inline]
    pub fn set_roofline_recorder(&mut self, recorder: Option<Arc<RooflineRecorder>>) {
        self.roofline = recorder;
    }

    /// Matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.schedule.dim()
    }

    /// Expected length of the sparse value array `mat.values()` (`symbolic.nnz()`).
    #[inline]
    pub fn expected_nnz(&self) -> usize {
        self.expected_nnz
    }

    /// Required length of caller-provided `panels_out` in [`Self::factor_into_f64`].
    #[inline]
    pub fn total_panel_elems(&self) -> usize {
        self.schedule.total_panel_elems()
    }

    /// Active numeric precision (`Fp32` or `DoubleSingle`).
    #[inline]
    pub const fn precision(&self) -> MetalFrontalPrecision {
        self.precision
    }

    /// Underlying static supernodal schedule.
    #[inline]
    pub fn schedule(&self) -> &StaticSupernodalSchedule {
        &self.schedule
    }

    /// Return `true` when Apple Metal execution is active.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Return `true` when this executor replays through a pre-encoded hardware
    /// `MTLIndirectCommandBuffer`.
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(|g| g.graph.uses_indirect_command_buffer())
    }

    /// Number of Metal compute passes encoded in the compiled graph (`0` on CPU fallback).
    #[inline]
    pub fn pass_count(&self) -> usize {
        self.gpu.as_ref().map_or(0, |g| g.graph.pass_count())
    }

    /// Replay the compiled static supernodal schedule for numeric input `values` (`mat.values()`)
    /// and write the completed supernodal lower-triangular panels into `panels_out` with **zero
    /// warm-loop Rust heap or GPU buffer allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `values.len() != self.expected_nnz()` or
    /// `panels_out.len() != self.total_panel_elems()`, [`SolveError::NonFinite`] if `values`
    /// contains non-finite entries, [`SolveError::Numeric`] if the matrix is not positive
    /// definite, or [`SolveError::Operator`] if Metal execution fails.
    pub fn factor_into_f64(
        &mut self,
        values: &[f64],
        panels_out: &mut [f64],
    ) -> Result<MetalStaticSupernodalReport, SolveError> {
        let (report, _) = self.factor_repeat_into_f64(values, 1, panels_out)?;
        Ok(report)
    }

    /// Replay the compiled static supernodal `MTLIndirectCommandBuffer` schedule `iterations`
    /// consecutive times inside a **single** `MTLCommandBuffer` and **single** compute encoder
    /// via [`MetalComputeGraph::execute_repeat`] (or
    /// [`MetalComputeGraph::execute_repeat_with_priority`] when an explicit priority is configured),
    /// recording hardware GPU timing into any attached [`RooflineRecorder`] and writing the
    /// final factored panels into `panels_out` with **zero warm-loop Rust heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `values.len() != self.expected_nnz()` or
    /// `panels_out.len() != self.total_panel_elems()`, [`SolveError::NonFinite`] if `values`
    /// contains non-finite entries, [`SolveError::Numeric`] if the matrix is not positive
    /// definite, or [`SolveError::Operator`] if Metal execution fails.
    pub fn factor_repeat_into_f64(
        &mut self,
        values: &[f64],
        iterations: usize,
        panels_out: &mut [f64],
    ) -> Result<(MetalStaticSupernodalReport, ComputeDispatchReceipt), SolveError> {
        let total_elems = self.schedule.total_panel_elems();

        if values.len() != self.expected_nnz {
            return Err(SolveError::DimensionMismatch {
                expected: (self.expected_nnz, 1),
                actual: (values.len(), 1),
            });
        }

        if panels_out.len() != total_elems {
            return Err(SolveError::DimensionMismatch {
                expected: (total_elems, 1),
                actual: (panels_out.len(), 1),
            });
        }

        if total_elems == 0 || iterations == 0 {
            return Ok((
                MetalStaticSupernodalReport {
                    dim: self.schedule.dim(),
                    num_supernodes: self.schedule.num_supernodes(),
                    pass_count: 0,
                    num_waves: self.schedule.waves().len(),
                    used_gpu: false,
                    used_icb: false,
                    gpu_us: 0,
                    gpu_hardware_ns: None,
                },
                ComputeDispatchReceipt::default(),
            ));
        }

        if let Some(ref mut gpu) = self.gpu {
            // 1. Copy input values directly into pre-allocated UMA `input_vals_buf` (0 allocs).
            match self.precision {
                MetalFrontalPrecision::Fp32 => {
                    // SAFETY: `&mut self` guarantees GPU is idle; `input_vals_ptr` points to a
                    // live UMA allocation of at least `values.len().max(1)` `f32`s.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            gpu.input_vals_ptr.cast::<f32>(),
                            values.len(),
                        )
                    };

                    for (slot, &v) in dst.iter_mut().zip(values.iter()) {
                        let f = v as f32;

                        if !v.is_finite() || !f.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        *slot = f;
                    }
                }
                MetalFrontalPrecision::DoubleSingle => {
                    // SAFETY: `&mut self` guarantees GPU is idle; `input_vals_ptr` points to a
                    // live UMA allocation of at least `values.len().max(1)` `[f32; 2]` pairs.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            gpu.input_vals_ptr.cast::<[f32; 2]>(),
                            values.len(),
                        )
                    };

                    for (slot, &v) in dst.iter_mut().zip(values.iter()) {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let ds = f64_to_ds(v);

                        if !ds[0].is_finite() || !ds[1].is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        *slot = ds;
                    }
                }
            }

            // 2. Replay the pre-encoded `MTLIndirectCommandBuffer` in ONE command buffer (0 allocs).
            let raw_receipt = match (iterations, self.priority) {
                (1, None) => gpu.graph.launch_timed(),
                (_, Some(prio)) => gpu.graph.execute_repeat_with_priority(iterations, prio),
                (_, None) => gpu.graph.execute_repeat(iterations),
            }
            .map_err(|err| {
                SolveError::operator(format!("Metal static supernodal ICB launch failed: {err}"))
            })?;

            let kernel_name = if iterations == 1 {
                "metal_supernodal_icb_factor"
            } else {
                "metal_supernodal_icb_repeat"
            };
            let core_receipt = record_gpu_receipt(
                self.roofline.as_deref(),
                kernel_name,
                self.estimated_flops.saturating_mul(iterations as u64),
                self.estimated_bytes.saturating_mul(iterations as u64),
                raw_receipt,
            );

            // 3. Inspect atomic status word written by `icb_potrf_diag` (0 allocs).
            // SAFETY: GPU command buffer completed synchronously above; `status_ptr` is valid.
            let fail_col = unsafe { *gpu.status_ptr };

            if fail_col != u32::MAX {
                let perm = self.schedule.perm();
                let pivot = perm
                    .get(fail_col as usize)
                    .copied()
                    .unwrap_or(fail_col as usize);
                return Err(SolveError::not_positive_definite(pivot));
            }

            // 4. Read completed factor panels directly from UMA memory into `panels_out` (0 allocs).
            match self.precision {
                MetalFrontalPrecision::Fp32 => {
                    // SAFETY: GPU is idle; `panels_ptr` holds `total_elems` `f32` values.
                    let src = unsafe {
                        std::slice::from_raw_parts(gpu.panels_ptr.cast::<f32>(), total_elems)
                    };

                    for (dst, &s) in panels_out.iter_mut().zip(src.iter()) {
                        *dst = f64::from(s);
                    }
                }
                MetalFrontalPrecision::DoubleSingle => {
                    // SAFETY: GPU is idle; `panels_ptr` holds `total_elems` `[f32; 2]` pairs.
                    let src = unsafe {
                        std::slice::from_raw_parts(gpu.panels_ptr.cast::<[f32; 2]>(), total_elems)
                    };

                    for (dst, &s) in panels_out.iter_mut().zip(src.iter()) {
                        *dst = ds_to_f64(s);
                    }
                }
            }

            return Ok((
                MetalStaticSupernodalReport {
                    dim: self.schedule.dim(),
                    num_supernodes: self.schedule.num_supernodes(),
                    pass_count: gpu.graph.pass_count().saturating_mul(iterations),
                    num_waves: self.schedule.waves().len(),
                    used_gpu: true,
                    used_icb: gpu.graph.uses_indirect_command_buffer(),
                    gpu_us: core_receipt.effective_elapsed_us(),
                    gpu_hardware_ns: core_receipt.hardware_gpu_elapsed_ns(),
                },
                core_receipt,
            ));
        }

        // Transparent CPU `FP64` schedule replay fallback (`0` allocations).
        for _ in 0..iterations {
            factor_schedule_cpu_f64(&self.schedule, values, panels_out)?;
        }

        Ok((
            MetalStaticSupernodalReport {
                dim: self.schedule.dim(),
                num_supernodes: self.schedule.num_supernodes(),
                pass_count: (self.schedule.tasks().len() + 2).saturating_mul(iterations),
                num_waves: self.schedule.waves().len(),
                used_gpu: false,
                used_icb: false,
                gpu_us: 0,
                gpu_hardware_ns: None,
            },
            ComputeDispatchReceipt::default(),
        ))
    }

    /// Solve `A x = rhs` in place using factored panels produced by [`Self::factor_into_f64`] and
    /// caller-supplied scratch `work` (`work.len() >= self.dim()`) with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `panels.len() != self.total_panel_elems()`,
    /// `rhs.len() != self.dim()`, or `work.len() < self.dim()`, or [`SolveError::NonFinite`] if
    /// `rhs` contains non-finite values.
    pub fn solve_vec_with_panels_f64(
        &self,
        panels: &[f64],
        rhs: &mut [f64],
        work: &mut [f64],
    ) -> Result<(), SolveError> {
        solve_vec_with_panels_f64_impl(&self.schedule, panels, rhs, work)
    }
}

fn estimate_schedule_workload(
    schedule: &StaticSupernodalSchedule,
    expected_nnz: usize,
    precision: MetalFrontalPrecision,
) -> (u64, u64) {
    let elem_bytes: u64 = match precision {
        MetalFrontalPrecision::Fp32 => 4,
        MetalFrontalPrecision::DoubleSingle => 8,
    };
    let mut flops = 0u64;

    for task in schedule.tasks() {
        match task.kind {
            SupernodalTaskKind::Potrf { width, .. } => {
                let w = width as u64;
                flops = flops.saturating_add(w.saturating_mul(w).saturating_mul(w) / 3);
            }
            SupernodalTaskKind::Trsm { row_len, width, .. } => {
                let m = row_len as u64;
                let w = width as u64;
                flops = flops.saturating_add(m.saturating_mul(w).saturating_mul(w));
            }
            SupernodalTaskKind::SyrkGemmUpdate {
                src_p_start,
                src_p_end,
                src_w,
                dst_m,
                ..
            } => {
                let rows = src_p_end.saturating_sub(src_p_start) as u64;
                let cols = (dst_m as u64).min(rows);
                let k = src_w as u64;
                flops = flops.saturating_add(
                    rows.saturating_mul(cols)
                        .saturating_mul(k)
                        .saturating_mul(2),
                );
            }
        }
    }

    let panel_bytes = (schedule.total_panel_elems() as u64).saturating_mul(elem_bytes);
    let input_bytes = (expected_nnz as u64).saturating_mul(elem_bytes);
    let bytes = panel_bytes.saturating_mul(4).saturating_add(input_bytes);

    (flops, bytes)
}

fn write_param_pod<P: MetalPod>(params_bytes: &mut [u8], pass_idx: usize, pod: &P) {
    let off = pass_idx * PARAM_SLOT_STRIDE;
    let size = std::mem::size_of::<P>();
    // SAFETY: `P: MetalPod` is `#[repr(C)]` plain old data with no uninitialized padding.
    let src = unsafe { std::slice::from_raw_parts((pod as *const P).cast::<u8>(), size) };
    params_bytes[off..off + size].copy_from_slice(src);
}

fn compile_icb_state(
    ctx: &'static MetalContext,
    schedule: &StaticSupernodalSchedule,
    expected_nnz: usize,
    precision: MetalFrontalPrecision,
) -> Result<GpuIcbState, MetalError> {
    let pipes = icb_pipelines(ctx)?;
    let (p_zero, p_scatter, p_potrf, p_trsm, p_syrk) = match precision {
        MetalFrontalPrecision::Fp32 => (
            &pipes.zero_f32,
            &pipes.scatter_f32,
            &pipes.potrf_f32,
            &pipes.trsm_f32,
            &pipes.syrk_f32,
        ),
        MetalFrontalPrecision::DoubleSingle => (
            &pipes.zero_ds,
            &pipes.scatter_ds,
            &pipes.potrf_ds,
            &pipes.trsm_ds,
            &pipes.syrk_ds,
        ),
    };

    let total_elems = schedule.total_panel_elems();
    let total_elems_u32 = u32::try_from(total_elems).map_err(|_| MetalError::InvalidArgument {
        message: "supernodal panel count overflows u32".into(),
    })?;
    let scatter_entries = schedule.scatter_entries();
    let num_scatter_u32 =
        u32::try_from(scatter_entries.len()).map_err(|_| MetalError::InvalidArgument {
            message: "scatter entry count overflows u32".into(),
        })?;

    let num_passes =
        2usize
            .checked_add(schedule.tasks().len())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "pass count overflow".into(),
            })?;
    let params_bytes_len =
        num_passes
            .checked_mul(PARAM_SLOT_STRIDE)
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "params buffer byte length overflow".into(),
            })?;

    let input_vals_buf = match precision {
        MetalFrontalPrecision::Fp32 => ctx.alloc_shared::<f32>(expected_nnz.max(1))?,
        MetalFrontalPrecision::DoubleSingle => ctx.alloc_shared::<[f32; 2]>(expected_nnz.max(1))?,
    };
    let panels_buf = match precision {
        MetalFrontalPrecision::Fp32 => ctx.alloc_shared::<f32>(total_elems.max(1))?,
        MetalFrontalPrecision::DoubleSingle => ctx.alloc_shared::<[f32; 2]>(total_elems.max(1))?,
    };
    let mut scatter_buf = ctx.alloc_shared::<IcbScatterEntryPod>(scatter_entries.len().max(1))?;
    let mut rel_map_buf = ctx.alloc_shared::<u32>(schedule.rel_map().len().max(1))?;
    let mut params_buf = ctx.alloc_shared_bytes(params_bytes_len)?;
    let mut status_buf = ctx.alloc_shared::<u32>(1)?;

    // Upload immutable scatter descriptors and row-map indices once.
    {
        let dst = scatter_buf.as_mut_slice::<IcbScatterEntryPod>(scatter_entries.len().max(1));

        for (i, e) in scatter_entries.iter().enumerate() {
            let flat_panel_offset =
                u32::try_from(e.flat_panel_offset).map_err(|_| MetalError::InvalidArgument {
                    message: "flat_panel_offset overflows u32".into(),
                })?;
            let src_offset =
                u32::try_from(e.src_offset).map_err(|_| MetalError::InvalidArgument {
                    message: "src_offset overflows u32".into(),
                })?;
            let mirror_offset = if e.mirror_offset == usize::MAX {
                u32::MAX
            } else {
                u32::try_from(e.mirror_offset).map_err(|_| MetalError::InvalidArgument {
                    message: "mirror_offset overflows u32".into(),
                })?
            };
            dst[i] = IcbScatterEntryPod {
                flat_panel_offset,
                src_offset,
                mirror_offset,
                is_diag: u32::from(e.is_diag),
            };
        }
    }

    if !schedule.rel_map().is_empty() {
        rel_map_buf
            .as_mut_slice::<u32>(schedule.rel_map().len())
            .copy_from_slice(schedule.rel_map());
    }

    status_buf.as_mut_slice::<u32>(1)[0] = u32::MAX;

    // Pack every pass's 256-byte-aligned parameter struct into `params_buf`.
    {
        let p_bytes = params_buf.as_mut_slice::<u8>(params_bytes_len);
        p_bytes.fill(0);

        write_param_pod(
            p_bytes,
            0,
            &IcbZeroParams {
                total_panel_elems: total_elems_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        write_param_pod(
            p_bytes,
            1,
            &IcbScatterParams {
                num_entries: num_scatter_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );

        let supernodes = schedule.supernodes();

        for (t_idx, task) in schedule.tasks().iter().enumerate() {
            let pass_idx = 2 + t_idx;

            match task.kind {
                SupernodalTaskKind::Potrf {
                    cblk,
                    width,
                    ld,
                    panel_offset,
                } => {
                    write_param_pod(
                        p_bytes,
                        pass_idx,
                        &IcbPotrfParams {
                            panel_offset: to_u32(panel_offset)?,
                            width: to_u32(width)?,
                            ld: to_u32(ld)?,
                            col_start: to_u32(supernodes[cblk].col_start)?,
                        },
                    );
                }
                SupernodalTaskKind::Trsm {
                    row_start,
                    row_len,
                    width,
                    ld,
                    panel_offset,
                    ..
                } => {
                    write_param_pod(
                        p_bytes,
                        pass_idx,
                        &IcbTrsmParams {
                            panel_offset: to_u32(panel_offset)?,
                            width: to_u32(width)?,
                            ld: to_u32(ld)?,
                            row_start: to_u32(row_start)?,
                            row_len: to_u32(row_len)?,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                    );
                }
                SupernodalTaskKind::SyrkGemmUpdate {
                    src_p_start,
                    src_p_end,
                    src_m,
                    src_w,
                    src_panel_offset,
                    dst_m,
                    dst_w,
                    dst_panel_offset,
                    rel_map_offset,
                    ..
                } => {
                    write_param_pod(
                        p_bytes,
                        pass_idx,
                        &IcbSyrkGemmParams {
                            src_panel_offset: to_u32(src_panel_offset)?,
                            src_m: to_u32(src_m)?,
                            src_w: to_u32(src_w)?,
                            src_p_start: to_u32(src_p_start)?,
                            src_p_end: to_u32(src_p_end)?,
                            dst_panel_offset: to_u32(dst_panel_offset)?,
                            dst_m: to_u32(dst_m)?,
                            dst_w: to_u32(dst_w)?,
                            rel_map_offset: to_u32(rel_map_offset)?,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                    );
                }
            }
        }
    }

    let mut buffers = Box::new(StaticSupernodalBuffers {
        input_vals_buf,
        panels_buf,
        scatter_buf,
        rel_map_buf,
        params_buf,
        status_buf,
    });

    // Capture raw UMA contents pointers BEFORE creating shared `&SharedMetalBuffer` bindings so
    // CPU copies on warm replays never alias Rust `&SharedMetalBuffer` references.
    let input_vals_ptr = buffers.input_vals_buf.as_mut_ptr();
    let panels_ptr = buffers.panels_buf.as_ptr();
    let status_ptr = buffers.status_buf.as_ptr().cast::<u32>();

    // SAFETY: `buffers` is heap-pinned inside `Box` and stored in `GpuIcbState` AFTER `graph`
    // and `_pass_bindings`, so these references remain valid for the entire lifetime of `graph`.
    let bufs_ref: &'static StaticSupernodalBuffers =
        unsafe { &*(&*buffers as *const StaticSupernodalBuffers) };

    let mut pass_bindings_vec: Vec<Box<[MetalBufferBinding<'static>]>> =
        Vec::with_capacity(num_passes);

    // Pass 0 bindings: zero panels + reset status.
    pass_bindings_vec.push(
        vec![
            MetalBufferBinding::new(0, &bufs_ref.panels_buf),
            MetalBufferBinding::new(1, &bufs_ref.status_buf),
            MetalBufferBinding::with_offset(2, &bufs_ref.params_buf, 0),
        ]
        .into_boxed_slice(),
    );

    // Pass 1 bindings: scatter lower entries.
    pass_bindings_vec.push(
        vec![
            MetalBufferBinding::new(0, &bufs_ref.input_vals_buf),
            MetalBufferBinding::new(1, &bufs_ref.scatter_buf),
            MetalBufferBinding::new(2, &bufs_ref.panels_buf),
            MetalBufferBinding::with_offset(3, &bufs_ref.params_buf, PARAM_SLOT_STRIDE),
        ]
        .into_boxed_slice(),
    );

    // Task pass bindings (2..num_passes).
    for (t_idx, task) in schedule.tasks().iter().enumerate() {
        let param_off = (2 + t_idx) * PARAM_SLOT_STRIDE;

        match task.kind {
            SupernodalTaskKind::Potrf { .. } => {
                pass_bindings_vec.push(
                    vec![
                        MetalBufferBinding::new(0, &bufs_ref.panels_buf),
                        MetalBufferBinding::new(1, &bufs_ref.status_buf),
                        MetalBufferBinding::with_offset(2, &bufs_ref.params_buf, param_off),
                    ]
                    .into_boxed_slice(),
                );
            }
            SupernodalTaskKind::Trsm { .. } => {
                pass_bindings_vec.push(
                    vec![
                        MetalBufferBinding::new(0, &bufs_ref.panels_buf),
                        MetalBufferBinding::new(1, &bufs_ref.status_buf),
                        MetalBufferBinding::with_offset(2, &bufs_ref.params_buf, param_off),
                    ]
                    .into_boxed_slice(),
                );
            }
            SupernodalTaskKind::SyrkGemmUpdate { .. } => {
                pass_bindings_vec.push(
                    vec![
                        MetalBufferBinding::new(0, &bufs_ref.panels_buf),
                        MetalBufferBinding::new(1, &bufs_ref.rel_map_buf),
                        MetalBufferBinding::new(2, &bufs_ref.status_buf),
                        MetalBufferBinding::with_offset(3, &bufs_ref.params_buf, param_off),
                    ]
                    .into_boxed_slice(),
                );
            }
        }
    }

    let pass_bindings: Box<[Box<[MetalBufferBinding<'static>]>]> =
        pass_bindings_vec.into_boxed_slice();

    // SAFETY: `pass_bindings` is heap-pinned inside `Box<[Box<[_]>]>` and stored AFTER `graph` in
    // `GpuIcbState`, so all inner slices outlive `graph`.
    let bindings_ref: &'static [Box<[MetalBufferBinding<'static>]>] =
        unsafe { std::slice::from_raw_parts(pass_bindings.as_ptr(), pass_bindings.len()) };

    let mut passes: Vec<MetalDispatchSpec<'static>> = Vec::with_capacity(num_passes);

    // Pass 0: zero panels and initialize status.
    passes.push(MetalDispatchSpec {
        pipeline: p_zero,
        buffers: &bindings_ref[0],
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: true,
        grid: MtlSize::new_1d(total_elems.div_ceil(ZERO_TG_THREADS).max(1)),
        threadgroup: MtlSize::new_1d(ZERO_TG_THREADS),
        memory_barrier: false,
    });

    // Pass 1: scatter lower entries (barrier after zero).
    passes.push(MetalDispatchSpec {
        pipeline: p_scatter,
        buffers: &bindings_ref[1],
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: true,
        grid: MtlSize::new_1d(scatter_entries.len().div_ceil(SCATTER_TG_THREADS).max(1)),
        threadgroup: MtlSize::new_1d(SCATTER_TG_THREADS),
        memory_barrier: true,
    });

    // Passes 2..: supernodal schedule tasks across waves with explicit barrier on wave start.
    for (t_idx, task) in schedule.tasks().iter().enumerate() {
        let pass_idx = 2 + t_idx;
        // First task after scatter ALWAYS needs a barrier so scatter writes are visible.
        let need_barrier = t_idx == 0 || task.barrier_before;

        match task.kind {
            SupernodalTaskKind::Potrf { .. } => {
                passes.push(MetalDispatchSpec {
                    pipeline: p_potrf,
                    buffers: &bindings_ref[pass_idx],
                    bytes: &[],
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(1),
                    threadgroup: MtlSize::new_1d(POTRF_TG_THREADS),
                    memory_barrier: need_barrier,
                });
            }
            SupernodalTaskKind::Trsm { row_len, .. } => {
                passes.push(MetalDispatchSpec {
                    pipeline: p_trsm,
                    buffers: &bindings_ref[pass_idx],
                    bytes: &[],
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(row_len.div_ceil(TRSM_TG_THREADS).max(1)),
                    threadgroup: MtlSize::new_1d(TRSM_TG_THREADS),
                    memory_barrier: need_barrier,
                });
            }
            SupernodalTaskKind::SyrkGemmUpdate {
                src_p_start,
                src_p_end,
                src_m,
                ..
            } => {
                let r_top = src_p_end - src_p_start;
                let r_tot = src_m - src_p_start;
                passes.push(MetalDispatchSpec {
                    pipeline: p_syrk,
                    buffers: &bindings_ref[pass_idx],
                    bytes: &[],
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_2d(
                        r_tot.div_ceil(SYRK_TG_DIM).max(1),
                        r_top.div_ceil(SYRK_TG_DIM).max(1),
                    ),
                    threadgroup: MtlSize::new_2d(SYRK_TG_DIM, SYRK_TG_DIM),
                    memory_barrier: need_barrier,
                });
            }
        }
    }

    // SAFETY: Every pass uses empty `bytes` (enabling hardware `MTLIndirectCommandBuffer`),
    // validated 256-byte-aligned constant offsets, race-free wave-separated outputs, and buffers
    // owned by `GpuIcbState` that strictly outlive `graph`.
    let graph = unsafe { MetalComputeGraph::new(ctx, &passes)? };

    Ok(GpuIcbState {
        graph,
        _pass_bindings: pass_bindings,
        _buffers: buffers,
        input_vals_ptr,
        panels_ptr,
        status_ptr,
    })
}

#[inline]
fn to_u32(val: usize) -> Result<u32, MetalError> {
    u32::try_from(val).map_err(|_| MetalError::InvalidArgument {
        message: format!("schedule parameter {val} overflows u32"),
    })
}
