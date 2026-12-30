//! Coalesced AMD HIP/ROCm `wave32` `SELL-C-σ` sparse matrix-vector multiplication
//! ([`HipSellCSigmaMatrix`]) implementing [`DeviceLinOp<f32, HipVectorSpace>`].
//!
//! Compiles cleanly on all platforms (including macOS without ROCm hardware), returning
//! [`HipError::Unavailable`] when no HIP device is present or `CAULDRUN_DISABLE_HIP=1`.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight, HipKernelArgs,
    HipPipeline, HipPod,
};
use gemmstone_core::{Accum, DeviceLinOp, SolveError};
use gemmstone_sparse::{SellCSigmaMat, SparseIndex};

use crate::device_algebra::{HipDeviceVec, HipVectorScratch, HipVectorSpace};
use crate::kernels::hip_alloc_guard;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipSellCSigmaParams {
    nrows: u32,
    slice_height: u32,
    alpha: f32,
    beta: f32,
}

// SAFETY: `#[repr(C)]` struct composed solely of `u32` and `f32` fields with no padding gaps.
unsafe impl HipPod for HipSellCSigmaParams {}

const HIP_SELL_C_SIGMA_SRC: &str = r#"
struct HipSellCSigmaParams {
    unsigned int nrows;
    unsigned int slice_height;
    float alpha;
    float beta;
};

extern "C" __global__ __launch_bounds__(256) void hip_sell_c_sigma_spmv_f32(
    const unsigned int* slice_ptrs,
    const unsigned int* slice_widths,
    const unsigned int* col_idx,
    const float* values,
    const unsigned int* perm,
    const float* x,
    float* y,
    HipSellCSigmaParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.nrows) { return; }
    unsigned int s = gid / p.slice_height;
    unsigned int lane = gid - s * p.slice_height;
    unsigned int base = slice_ptrs[s] + lane;
    unsigned int width = slice_widths[s];
    float acc = 0.0f;
    for (unsigned int k = 0u; k < width; ++k) {
        unsigned int pos = base + k * p.slice_height;
        acc = fmaf(values[pos], x[col_idx[pos]], acc);
    }
    unsigned int dst = perm[gid];
    if (p.beta == 0.0f) {
        y[dst] = p.alpha * acc;
    } else if (p.beta == 1.0f) {
        y[dst] = fmaf(p.alpha, acc, y[dst]);
    } else {
        y[dst] = fmaf(p.alpha, acc, p.beta * y[dst]);
    }
}
"#;

struct HipSellKernels {
    spmv_f32: Arc<HipPipeline>,
}

impl HipSellKernels {
    fn global() -> Result<&'static Self, HipError> {
        static KERNELS: OnceLock<Result<HipSellKernels, HipError>> = OnceLock::new();
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

        let res = KERNELS.get_or_init(|| {
            let names = ["hip_sell_c_sigma_spmv_f32"];
            let mut it = ctx
                .compile_module_kernels(
                    "gemmstone_hip_sell_c_sigma_v1",
                    HIP_SELL_C_SIGMA_SRC,
                    &names,
                    &HipCompileOptions::fast_math(),
                )?
                .into_iter();
            let spmv_f32 = it.next().ok_or_else(|| HipError::CompileFailed {
                kernel: "hip_sell_c_sigma_spmv_f32".into(),
                message: "missing hip_sell_c_sigma_spmv_f32 pipeline".into(),
            })?;
            Ok(Self { spmv_f32 })
        });

        res.as_ref().map_err(Clone::clone)
    }
}

/// Device-resident AMD HIP GPU `FP32` `SELL-C-σ` sparse matrix (`C = 32` recommended for RDNA 4
/// `wave32` coalescing) implementing [`DeviceLinOp<f32, HipVectorSpace>`].
pub struct HipSellCSigmaMatrix {
    kernels: &'static HipSellKernels,
    nrows: usize,
    ncols: usize,
    slice_height: usize,
    slice_ptrs: HipBuffer,
    slice_widths: HipBuffer,
    col_idx: HipBuffer,
    values: HipBuffer,
    perm: HipBuffer,
}

impl HipSellCSigmaMatrix {
    /// Upload a host [`SellCSigmaMat<f32, I>`] into AMD HIP VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if no HIP GPU is available or `CAULDRUN_DISABLE_HIP=1`,
    /// [`HipError::InvalidArgument`] if dimensions exceed `u32::MAX`, or [`HipError`] on upload
    /// failure.
    pub fn from_sell_c_sigma<I: SparseIndex>(
        mat: &SellCSigmaMat<f32, I>,
    ) -> Result<Self, HipError> {
        let nrows = mat.nrows();
        let ncols = mat.ncols();
        let padded = mat.padded_entries();

        if nrows >= u32::MAX as usize || ncols >= u32::MAX as usize || padded >= u32::MAX as usize {
            return Err(HipError::InvalidArgument {
                message: "SellCSigmaMat dimensions or padded entries exceed u32::MAX".into(),
            });
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipSellKernels::global()?;
        let _alloc_guard = hip_alloc_guard();

        let sp_host: Vec<u32> = mat.slice_ptrs().iter().map(|&v| v as u32).collect();
        let sw_host: Vec<u32> = mat.slice_widths().iter().map(|&v| v as u32).collect();
        let ci_host: Vec<u32> = mat.col_idx().iter().map(|&v| v.to_usize() as u32).collect();
        let pm_host: Vec<u32> = mat.perm().iter().map(|&v| v as u32).collect();

        let slice_ptrs = ctx.upload_device(&sp_host)?;
        let slice_widths = if sw_host.is_empty() {
            ctx.alloc_device::<u32>(1)?
        } else {
            ctx.upload_device(&sw_host)?
        };
        let col_idx = if ci_host.is_empty() {
            ctx.alloc_device::<u32>(1)?
        } else {
            ctx.upload_device(&ci_host)?
        };
        let values = if mat.values().is_empty() {
            ctx.alloc_device::<f32>(1)?
        } else {
            ctx.upload_device(mat.values())?
        };
        let perm = if pm_host.is_empty() {
            ctx.alloc_device::<u32>(1)?
        } else {
            ctx.upload_device(&pm_host)?
        };

        Ok(Self {
            kernels,
            nrows,
            ncols,
            slice_height: mat.slice_height(),
            slice_ptrs,
            slice_widths,
            col_idx,
            values,
            perm,
        })
    }

    /// Logical row count.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Logical column count.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Slice height `C`.
    #[inline]
    pub const fn slice_height(&self) -> usize {
        self.slice_height
    }

    /// Enqueue `y = alpha * A * x + beta * y` asynchronously onto `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    ///
    /// `self`, `x`, and `y` must remain alive and free of data races until `flight` completes.
    pub unsafe fn enqueue_spmv_buffers(
        &self,
        flight: &HipFlight,
        x: &HipBuffer,
        y: &mut HipBuffer,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if self.nrows == 0 {
            return Ok(());
        }

        if x.logical_bytes() < self.ncols * size_of::<f32>()
            || y.logical_bytes() < self.nrows * size_of::<f32>()
        {
            return Err(HipError::InvalidArgument {
                message: "HipSellCSigmaMatrix buffer too small".into(),
            });
        }

        let params = HipSellCSigmaParams {
            nrows: self.nrows as u32,
            slice_height: self.slice_height as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(8);
        args.push_buffer(&self.slice_ptrs)
            .push_buffer(&self.slice_widths)
            .push_buffer(&self.col_idx)
            .push_buffer(&self.values)
            .push_buffer(&self.perm)
            .push_buffer(x)
            .push_buffer(y)
            .push_pod(&params);

        // SAFETY: SELL-C-sigma buffers were validated on upload; caller guarantees lifetime through sync.
        unsafe {
            flight.launch(
                &self.kernels.spmv_f32,
                Dim3::new_1d(self.nrows.div_ceil(256) as u32),
                Dim3::new_1d(256),
                0,
                &args,
            )
        }
    }
}

impl DeviceLinOp<f32, HipVectorSpace> for HipSellCSigmaMatrix {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    fn apply_device(
        &self,
        _space: &HipVectorSpace,
        x: &HipDeviceVec,
        y: &mut HipDeviceVec,
        accum: Accum,
        alpha: f32,
        scratch: &mut HipVectorScratch,
    ) -> Result<(), SolveError> {
        if x.len() != self.ncols || y.len() != self.nrows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: (y.len(), x.len()),
            });
        }

        let beta = match accum {
            Accum::Replace => 0.0,
            Accum::Add => 1.0,
        };
        let map_err = |e: HipError| match e {
            HipError::Unavailable => SolveError::UnsupportedOperation,
            other => SolveError::operator(other.to_string()),
        };

        // SAFETY: `self`, `x`, and `y` remain live through `scratch.flight().synchronize()`.
        unsafe {
            self.enqueue_spmv_buffers(scratch.flight(), x.buffer(), y.buffer_mut(), alpha, beta)
                .map_err(map_err)?;
        }

        scratch.flight().synchronize().map_err(map_err)
    }
}
