//! AMD HIP GPU lockstep SoA execution engine for [`BatchRefactorTape`] supporting real (`f64`)
//! and complex (`Complex64`) batched sparse LU refactorization and triangular solves in `Fp32`,
//! ~48-bit `DoubleSingle` (`ds_float2`), or native `Fp64` (`Auto` picks `DoubleSingle` on RDNA
//! and `Fp64` on CDNA), using [`cauldrun_hip::HipArena`] zero-allocation pooling, 3-stream
//! triple-buffered [`cauldrun_hip::HipFlight`] pipelining overlapped with Zen 5 `FP64`
//! iterative-refinement polish, reusable VRAM-resident [`HipBatchedTapedWorkspace`] (with
//! `HipGraphExec` caching for repeated Monte Carlo / Newton solves), and transparent CPU fallback
//! when `CAULDRUN_DISABLE_HIP=1`.
#![deny(unsafe_op_in_unsafe_fn)]

mod gpu;
mod pack;
mod polish;
mod polish_complex;
mod schedule;
mod shaders;
mod workspace;

#[cfg(test)]
mod tests;

use std::sync::Mutex;

use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight, HipKernelArgs};
use gemmstone_core::{Complex64, SolveError};
use gemmstone_sparse::BatchRefactorTape;

use crate::kernels::{HipGpuPrecision, hip_alloc_guard, hip_graph_capture_guard};

use gpu::TapedRunConfig;
use pack::validate_taped_slices;
use polish_complex::{CpuComplexScratch, CpuTapedBatch, cpu_taped_complex_with_scratch};
use schedule::{
    TapedDeviceBuffers, TapedHostScratch, UploadedHipTape, build_doolittle_dots, build_fwd_grouped,
    upload_or_dummy,
};
use shaders::{BatchedTapedParams, taped_elem_bytes, taped_lu_pipelines};

pub use workspace::{HipBatchedTapedReport, HipBatchedTapedWorkspace};

/// Reusable AMD HIP GPU / Zen 5 CPU executor for [`BatchRefactorTape`] (real & complex).
///
/// Uploads the compiled left-looking elimination & triangular-solve bytecode once into GPU VRAM
/// when HIP is available, supports `Fp32`, ~48-bit `DoubleSingle`, and native `Fp64` (`Auto`
/// chooses `DoubleSingle` on RDNA and `Fp64` on CDNA), pools staging buffers via
/// [`cauldrun_hip::HipArena`], overlaps H2D / GPU compute / D2H / cache-line-tiled Zen 5 `FP64`
/// polish across 3-stream triple-buffered [`cauldrun_hip::HipFlight`] chunks with `0` warm heap
/// allocations, provides VRAM-resident [`HipBatchedTapedWorkspace`] execution (with per-mode
/// `HipGraphExec` caching for repeated Monte Carlo and Newton solves), and falls back
/// transparently to CPU when HIP is unavailable or `CAULDRUN_DISABLE_HIP=1`.
pub struct HipBatchedTapedLu {
    tape: BatchRefactorTape,
    gpu: Option<UploadedHipTape>,
    scratch: Mutex<TapedHostScratch>,
}

impl std::fmt::Debug for HipBatchedTapedLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedTapedLu")
            .field("nrows", &self.tape.nrows())
            .field("num_slots", &self.tape.num_slots())
            .field("using_hip", &self.gpu.is_some())
            .finish()
    }
}

impl HipBatchedTapedLu {
    /// Upload `tape` bytecode to AMD HIP GPU when available, retaining `tape` for CPU fallback
    /// and Zen 5 `FP64` iterative-refinement polish.
    #[must_use]
    pub fn new(tape: BatchRefactorTape) -> Self {
        let n = tape.nrows();
        let gpu = Self::try_upload(&tape).ok();
        Self {
            tape,
            gpu,
            scratch: Mutex::new(TapedHostScratch::new(n)),
        }
    }

    fn try_upload(tape: &BatchRefactorTape) -> Result<UploadedHipTape, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = taped_lu_pipelines(ctx)?;
        let (dot_ptr_host, dot_ops_host) = build_doolittle_dots(tape.num_slots(), tape.fma_ops())?;
        let (fwd_ptr_host, fwd_ops_host) = build_fwd_grouped(tape.nrows(), tape.fwd_ops())?;
        let _alloc_guard = hip_alloc_guard();
        let back_words: Vec<[u32; 2]> = tape
            .back_ops()
            .iter()
            .map(|o| [o.src_row, o.slot])
            .collect();

        Ok(UploadedHipTape {
            ctx,
            pipes,
            slot_row_ptr: upload_or_dummy(ctx, tape.slot_row_ptr())?,
            slot_col_idx: upload_or_dummy(ctx, tape.slot_col_idx())?,
            diag_slots: upload_or_dummy(ctx, tape.diag_slots())?,
            dot_ptr: upload_or_dummy(ctx, &dot_ptr_host)?,
            dot_ops: upload_or_dummy(ctx, &dot_ops_host)?,
            fwd_ptr: upload_or_dummy(ctx, &fwd_ptr_host)?,
            fwd_ops: upload_or_dummy(ctx, &fwd_ops_host)?,
            back_ptr: upload_or_dummy(ctx, tape.back_ptr())?,
            back_ops: upload_or_dummy(ctx, &back_words)?,
        })
    }

    /// Borrow the underlying [`BatchRefactorTape`].
    #[must_use]
    #[inline]
    pub fn tape(&self) -> &BatchRefactorTape {
        &self.tape
    }

    /// Return `true` when bytecode is resident on AMD HIP GPU.
    #[must_use]
    #[inline]
    pub fn is_using_hip(&self) -> bool {
        self.gpu.is_some()
    }

    /// Allocate a reusable VRAM-resident real SoA workspace for up to `max_batch` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is disabled/missing, or allocation errors.
    pub fn create_real_workspace(
        &self,
        max_batch: usize,
        precision: HipGpuPrecision,
    ) -> Result<HipBatchedTapedWorkspace, HipError> {
        self.create_workspace_inner(max_batch, precision, false)
    }

    /// Allocate a reusable VRAM-resident complex SoA workspace for up to `max_batch` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is disabled/missing, or allocation errors.
    pub fn create_complex_workspace(
        &self,
        max_batch: usize,
        precision: HipGpuPrecision,
    ) -> Result<HipBatchedTapedWorkspace, HipError> {
        self.create_workspace_inner(max_batch, precision, true)
    }

    fn create_workspace_inner(
        &self,
        max_batch: usize,
        precision: HipGpuPrecision,
        is_complex: bool,
    ) -> Result<HipBatchedTapedWorkspace, HipError> {
        let gpu = self.gpu.as_ref().ok_or(HipError::Unavailable)?;
        let _alloc_guard = hip_alloc_guard();
        let prec = precision.resolve(gpu.ctx);
        let elem = taped_elem_bytes(prec, is_complex);
        let stride = max_batch.max(1).next_multiple_of(32);
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let slots_bytes = num_slots
            .max(1)
            .checked_mul(stride)
            .and_then(|v| v.checked_mul(elem))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "batched taped workspace slots byte overflow".into(),
            })?;
        let rhs_bytes = n
            .max(1)
            .checked_mul(stride)
            .and_then(|v| v.checked_mul(elem))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "batched taped workspace rhs byte overflow".into(),
            })?;
        Ok(HipBatchedTapedWorkspace {
            cached_graphs: [None, None, None],
            kernel_args: HipKernelArgs::with_capacity(24),
            flight: gpu.ctx.create_flight()?,
            n,
            num_slots,
            capacity_lanes: max_batch,
            stride,
            precision: prec,
            is_complex,
            slots_dev: gpu.ctx.alloc_device_bytes(slots_bytes)?,
            rhs_dev: gpu.ctx.alloc_device_bytes(rhs_bytes)?,
            status_dev: gpu.ctx.alloc_device::<u32>(max_batch.max(1))?,
            slots_pin: gpu.ctx.alloc_pinned_bytes(slots_bytes)?,
            rhs_pin: gpu.ctx.alloc_pinned_bytes(rhs_bytes)?,
            status_pin: gpu.ctx.alloc_pinned::<u32>(max_batch.max(1))?,
        })
    }

    /// Enqueue batched taped LU (`mode`: `0` = factor & solve, `1` = factor only, `2` = triangular
    /// solve reusing factored `slots`) onto `flight` operating directly on caller-owned VRAM-resident
    /// SoA buffers (`slots`, `rhs`, `status`) — suitable for `HipGraph` capture in `ginger-spice`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// `self` and all three device buffers must remain alive and free of data races until `flight`
    /// completes, and `slots`/`rhs`/`status` must hold SoA storage matching
    /// `(num_slots, nrows, batch_size, stride, precision, is_complex)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_device_buffers(
        &self,
        flight: &HipFlight,
        slots: &HipBuffer,
        rhs: &HipBuffer,
        status: &HipBuffer,
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        is_complex: bool,
        mode: u32,
        min_pivot: f64,
    ) -> Result<(), HipError> {
        let gpu = self.gpu.as_ref().ok_or(HipError::Unavailable)?;
        if batch_size == 0 || self.tape.nrows() == 0 {
            return Ok(());
        }
        if stride < batch_size || mode > 2 {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedLu::enqueue_device_buffers invalid stride or mode".into(),
            });
        }
        let prec = precision.resolve(gpu.ctx);
        let params = BatchedTapedParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot as f32,
            mode,
            lds_slots: 0,
            min_pivot_f64: min_pivot,
        };
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());

        // SAFETY: Tape bytecode validated at upload; caller guarantees buffer sizes and lifetimes.
        unsafe {
            gpu.enqueue_kernel(
                flight,
                prec,
                is_complex,
                TapedDeviceBuffers { slots, rhs, status },
                params,
                &mut scratch.kernel_args,
            )
        }
    }

    fn run_device_resident_mode(
        &self,
        ws: &mut HipBatchedTapedWorkspace,
        batch_size: usize,
        mode: u32,
        min_pivot: f64,
    ) -> Result<HipBatchedTapedReport, HipError> {
        let gpu = self.gpu.as_ref().ok_or(HipError::Unavailable)?;
        if batch_size > ws.capacity_lanes
            || ws.n != self.tape.nrows()
            || ws.num_slots != self.tape.num_slots()
            || mode > 2
        {
            return Err(HipError::InvalidArgument {
                message:
                    "HipBatchedTapedLu device-resident workspace mismatch or capacity exceeded"
                        .into(),
            });
        }
        if batch_size == 0 || ws.n == 0 {
            return Ok(HipBatchedTapedReport {
                stable_lanes: batch_size,
                used_hip: true,
                precision: ws.precision,
                max_backward_error: None,
                gpu_ms: Some(0.0),
            });
        }

        let slot_idx = mode as usize;
        let min_piv_bits = min_pivot.to_bits();
        let params = BatchedTapedParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: ws.stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot as f32,
            mode,
            lds_slots: 0,
            min_pivot_f64: min_pivot,
        };

        let needs_capture = gpu.ctx.supports_graphs()
            && !matches!(
                ws.cached_graphs[slot_idx],
                Some((b, pb, _)) if b == batch_size && pb == min_piv_bits
            );
        if needs_capture {
            ws.cached_graphs[slot_idx] = None;
            let _cap_guard = hip_graph_capture_guard();
            let slots_dev = &ws.slots_dev;
            let rhs_dev = &ws.rhs_dev;
            let status_dev = &ws.status_dev;
            let prec = ws.precision;
            let is_complex = ws.is_complex;
            let kernel_args = &mut ws.kernel_args;
            if let Ok(exec) = gpu
                .ctx
                .capture_graph(|cap| {
                    // SAFETY: `self` tape buffers and `ws` device buffers remain alive through replay.
                    unsafe {
                        gpu.enqueue_kernel(
                            cap,
                            prec,
                            is_complex,
                            TapedDeviceBuffers {
                                slots: slots_dev,
                                rhs: rhs_dev,
                                status: status_dev,
                            },
                            params,
                            kernel_args,
                        )
                    }
                })
                .and_then(|g| g.instantiate())
            {
                let _ = exec.upload(&ws.flight);
                let _ = ws.flight.synchronize();
                ws.cached_graphs[slot_idx] = Some((batch_size, min_piv_bits, exec));
            }
        }

        let gpu_ms = if let Some((_, _, ref exec)) = ws.cached_graphs[slot_idx] {
            // SAFETY: Captured buffers stay live through `launch_and_sync`.
            unsafe { exec.launch_and_sync(&ws.flight).ok() }
        } else {
            ws.flight.record_start()?;
            // SAFETY: Buffers stay live through `ws.flight.synchronize()`.
            unsafe {
                gpu.enqueue_kernel(
                    &ws.flight,
                    ws.precision,
                    ws.is_complex,
                    TapedDeviceBuffers {
                        slots: &ws.slots_dev,
                        rhs: &ws.rhs_dev,
                        status: &ws.status_dev,
                    },
                    params,
                    &mut ws.kernel_args,
                )?;
            }
            ws.flight.record_end()?;
            ws.flight.synchronize()?;
            ws.flight.elapsed_ms().ok()
        };

        Ok(HipBatchedTapedReport {
            stable_lanes: batch_size,
            used_hip: true,
            precision: ws.precision,
            max_backward_error: None,
            gpu_ms,
        })
    }

    /// Factor `slots_dev` and solve `rhs_dev` in place entirely in GPU VRAM (`mode = 0`), with
    /// zero per-call `hipMalloc`, zero PCIe transfers, and cached
    /// [`HipGraphExec`](cauldrun_hip::HipGraphExec) replay.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    pub fn factor_and_solve_device_resident(
        &self,
        ws: &mut HipBatchedTapedWorkspace,
        batch_size: usize,
        min_pivot: f64,
    ) -> Result<HipBatchedTapedReport, HipError> {
        self.run_device_resident_mode(ws, batch_size, 0, min_pivot)
    }

    /// Factor `slots_dev` in place in GPU VRAM without solving (`mode = 1`), leaving factored `L/U`
    /// resident for subsequent [`Self::solve_device_resident`] calls.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    pub fn factor_device_resident(
        &self,
        ws: &mut HipBatchedTapedWorkspace,
        batch_size: usize,
        min_pivot: f64,
    ) -> Result<HipBatchedTapedReport, HipError> {
        self.run_device_resident_mode(ws, batch_size, 1, min_pivot)
    }

    /// Execute triangular solve (`mode = 2`) in GPU VRAM reusing already-factored `slots_dev`
    /// in `ws` against newly stamped or uploaded `rhs_dev` with zero re-factorization.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    pub fn solve_device_resident(
        &self,
        ws: &mut HipBatchedTapedWorkspace,
        batch_size: usize,
        min_pivot: f64,
    ) -> Result<HipBatchedTapedReport, HipError> {
        self.run_device_resident_mode(ws, batch_size, 2, min_pivot)
    }

    /// Factor and solve `batch_size` real systems in SoA `f64` layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`) with optional
    /// overlapped Zen 5 `FP64` iterative-refinement polish (`polish_steps > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`], [`SolveError::DimensionMismatch`], or
    /// [`SolveError::OutOfRange`] on invalid inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_f64(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, SolveError> {
        validate_taped_slices(
            &self.tape,
            slots.len(),
            rhs_piv.len(),
            batch_size,
            stride,
            min_pivot,
            ok_lanes.len(),
        )?;
        let n = self.tape.nrows();
        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(HipBatchedTapedReport {
                stable_lanes: batch_size,
                used_hip: false,
                precision: HipGpuPrecision::Fp64,
                max_backward_error: Some(0.0),
                gpu_ms: None,
            });
        }

        if let Some(gpu) = &self.gpu
            && let Ok(rep) = self.run_real_hip(
                gpu,
                slots,
                rhs_piv,
                TapedRunConfig {
                    batch_size,
                    stride,
                    precision,
                    min_pivot,
                    polish_steps,
                },
                ok_lanes,
            )
        {
            return Ok(rep);
        }

        let stable_lanes = self.tape.factor_and_solve_pivoted_soa(
            slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
        )?;
        Ok(HipBatchedTapedReport {
            stable_lanes,
            used_hip: false,
            precision: HipGpuPrecision::Fp64,
            max_backward_error: None,
            gpu_ms: None,
        })
    }

    /// Factor and solve `batch_size` complex (`Complex64`) systems in SoA layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`) with optional
    /// overlapped Zen 5 `Complex64` iterative-refinement polish (`polish_steps > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`], [`SolveError::DimensionMismatch`], or
    /// [`SolveError::OutOfRange`] on invalid inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_c64(
        &self,
        slots: &mut [Complex64],
        rhs_piv: &mut [Complex64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, SolveError> {
        validate_taped_slices(
            &self.tape,
            slots.len(),
            rhs_piv.len(),
            batch_size,
            stride,
            min_pivot,
            ok_lanes.len(),
        )?;
        let n = self.tape.nrows();
        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(HipBatchedTapedReport {
                stable_lanes: batch_size,
                used_hip: false,
                precision: HipGpuPrecision::Fp64,
                max_backward_error: Some(0.0),
                gpu_ms: None,
            });
        }

        if let Some(gpu) = &self.gpu
            && let Ok(rep) = self.run_complex_hip(
                gpu,
                slots,
                rhs_piv,
                TapedRunConfig {
                    batch_size,
                    stride,
                    precision,
                    min_pivot,
                    polish_steps,
                },
                ok_lanes,
            )
        {
            return Ok(rep);
        }

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let TapedHostScratch {
            inv_diag_c64,
            use_inv_diag_c64,
            ..
        } = &mut *scratch;
        let stable = cpu_taped_complex_with_scratch(
            &self.tape,
            slots,
            rhs_piv,
            CpuTapedBatch {
                batch_size,
                stride,
                min_pivot,
            },
            ok_lanes,
            CpuComplexScratch {
                inv_diag: inv_diag_c64,
                use_inv_diag: use_inv_diag_c64,
            },
        );
        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: false,
            precision: HipGpuPrecision::Fp64,
            max_backward_error: None,
            gpu_ms: None,
        })
    }
}
