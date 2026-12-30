//! Coalesced Metal GPU `SELL-C-σ` (`SellCSigmaMat`) sparse matrix-vector multiplication in native
//! `FP32` ([`MetalSellCSigmaMatrix`]) and ~48-bit double-single ([`MetalDsSellCSigmaMatrix`]).
//!
//! Uses 1 thread per row with column-interleaved slice layout (`base + k * C + lane`), yielding
//! 100% coalesced 128-byte SIMD-group memory transactions across Apple Silicon `simdgroup-32`
//! lanes (`C = 32` recommended for Metal GPUs; also supports `C ∈ {4, 8, 16, 32}`).
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalError,
    MetalPipeline, MetalPod, SharedMetalBuffer, ds_to_f64, f64_to_ds,
};
use gemmstone_core::{Accum, DeviceLinOp, SolveError};
use gemmstone_sparse::{SellCSigmaMat, SparseIndex};

use crate::device_algebra::{
    MetalDeviceVec, MetalDsDeviceVec, MetalDsVectorScratch, MetalDsVectorSpace, MetalVectorScratch,
    MetalVectorSpace,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SellCSigmaF32Params {
    nrows: u32,
    slice_height: u32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SellCSigmaDsParams {
    nrows: u32,
    slice_height: u32,
    alpha_hi: f32,
    alpha_lo: f32,
    beta_hi: f32,
    beta_lo: f32,
    _pad0: u32,
    _pad1: u32,
}

// SAFETY: Both structs are `#[repr(C)]` of `u32`/`f32` fields with explicit padding.
const _: () = {
    assert!(size_of::<SellCSigmaF32Params>() == 16);
    assert!(size_of::<SellCSigmaDsParams>() == 32);
};
unsafe impl MetalPod for SellCSigmaF32Params {}
unsafe impl MetalPod for SellCSigmaDsParams {}

const SELL_C_SIGMA_MSL_BODY: &str = r#"
struct SellCSigmaF32Params {
    uint nrows;
    uint slice_height;
    float alpha;
    float beta;
};

struct SellCSigmaDsParams {
    uint nrows;
    uint slice_height;
    float alpha_hi;
    float alpha_lo;
    float beta_hi;
    float beta_lo;
    uint _pad0;
    uint _pad1;
};

kernel void sell_c_sigma_spmv_f32(
    device const uint* slice_ptrs [[buffer(0)]],
    device const uint* slice_widths [[buffer(1)]],
    device const uint* col_idx [[buffer(2)]],
    device const float* values [[buffer(3)]],
    device const uint* perm [[buffer(4)]],
    device const float* x [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant SellCSigmaF32Params& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.nrows) {
        return;
    }
    uint s = gid / p.slice_height;
    uint lane = gid - s * p.slice_height;
    uint base = slice_ptrs[s] + lane;
    uint width = slice_widths[s];
    float acc = 0.0f;
    for (uint k = 0u; k < width; ++k) {
        uint pos = base + k * p.slice_height;
        acc = metal::fma(values[pos], x[col_idx[pos]], acc);
    }
    uint dst = perm[gid];
    if (p.beta == 0.0f) {
        y[dst] = p.alpha * acc;
    } else if (p.beta == 1.0f) {
        y[dst] = metal::fma(p.alpha, acc, y[dst]);
    } else {
        y[dst] = metal::fma(p.alpha, acc, p.beta * y[dst]);
    }
}

kernel void sell_c_sigma_spmv_ds(
    device const uint* slice_ptrs [[buffer(0)]],
    device const uint* slice_widths [[buffer(1)]],
    device const uint* col_idx [[buffer(2)]],
    device const float2* values [[buffer(3)]],
    device const uint* perm [[buffer(4)]],
    device const float2* x [[buffer(5)]],
    device float2* y [[buffer(6)]],
    constant SellCSigmaDsParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.nrows) {
        return;
    }
    uint s = gid / p.slice_height;
    uint lane = gid - s * p.slice_height;
    uint base = slice_ptrs[s] + lane;
    uint width = slice_widths[s];
    float2 acc = float2(0.0f, 0.0f);
    for (uint k = 0u; k < width; ++k) {
        uint pos = base + k * p.slice_height;
        acc = ds_add(acc, ds_mul(values[pos], x[col_idx[pos]]));
    }
    uint dst = perm[gid];
    float2 prod = (p.alpha_hi == 1.0f && p.alpha_lo == 0.0f)
        ? acc
        : ds_mul(float2(p.alpha_hi, p.alpha_lo), acc);
    if (p.beta_hi == 0.0f && p.beta_lo == 0.0f) {
        y[dst] = prod;
    } else if (p.beta_hi == 1.0f && p.beta_lo == 0.0f) {
        y[dst] = ds_add(prod, y[dst]);
    } else {
        y[dst] = ds_add(prod, ds_mul(float2(p.beta_hi, p.beta_lo), y[dst]));
    }
}
"#;

struct MetalSellKernels {
    spmv_f32: Arc<MetalPipeline>,
    spmv_ds: Arc<MetalPipeline>,
}

impl MetalSellKernels {
    fn global() -> Result<&'static Self, MetalError> {
        static KERNELS: OnceLock<Result<MetalSellKernels, MetalError>> = OnceLock::new();
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        let res = KERNELS.get_or_init(|| {
            let mut src = String::with_capacity(
                DS_FLOAT2_MSL_HEADER.len() + SELL_C_SIGMA_MSL_BODY.len() + 64,
            );
            src.push_str("#include <metal_stdlib>\n");
            src.push_str(DS_FLOAT2_MSL_HEADER);
            src.push_str(SELL_C_SIGMA_MSL_BODY);
            let names = ["sell_c_sigma_spmv_f32", "sell_c_sigma_spmv_ds"];
            let mut pipes = ctx.compile_library_kernels_with_options(
                "gemmstone_sell_c_sigma_msl",
                &src,
                &names,
                false,
            )?;
            let spmv_ds = pipes.pop().ok_or_else(|| MetalError::CompileFailed {
                kernel: "sell_c_sigma_spmv_ds".into(),
                message: "missing sell_c_sigma_spmv_ds pipeline".into(),
            })?;
            let spmv_f32 = pipes.pop().ok_or_else(|| MetalError::CompileFailed {
                kernel: "sell_c_sigma_spmv_f32".into(),
                message: "missing sell_c_sigma_spmv_f32 pipeline".into(),
            })?;
            Ok(Self { spmv_f32, spmv_ds })
        });

        match res {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }
}

fn map_metal_err(err: MetalError) -> SolveError {
    match err {
        MetalError::Unavailable => SolveError::UnsupportedOperation,
        other => SolveError::operator(other.to_string()),
    }
}

fn upload_sell_metadata<T, I: SparseIndex>(
    ctx: &MetalContext,
    mat: &SellCSigmaMat<T, I>,
) -> Result<
    (
        SharedMetalBuffer,
        SharedMetalBuffer,
        SharedMetalBuffer,
        SharedMetalBuffer,
    ),
    MetalError,
> {
    let nrows = mat.nrows();
    let ncols = mat.ncols();
    let padded = mat.padded_entries();

    if nrows >= u32::MAX as usize || ncols >= u32::MAX as usize || padded >= u32::MAX as usize {
        return Err(MetalError::InvalidArgument {
            message: "SellCSigmaMat dimensions or padded entries exceed u32::MAX".into(),
        });
    }

    let mut slice_ptrs = ctx.alloc_shared::<u32>(mat.slice_ptrs().len().max(1))?;

    for (dst, &src) in slice_ptrs
        .as_mut_slice::<u32>(mat.slice_ptrs().len())
        .iter_mut()
        .zip(mat.slice_ptrs().iter())
    {
        *dst = src as u32;
    }

    let mut slice_widths = ctx.alloc_shared::<u32>(mat.slice_widths().len().max(1))?;

    if !mat.slice_widths().is_empty() {
        for (dst, &src) in slice_widths
            .as_mut_slice::<u32>(mat.slice_widths().len())
            .iter_mut()
            .zip(mat.slice_widths().iter())
        {
            *dst = src as u32;
        }
    }

    let mut col_idx = ctx.alloc_shared::<u32>(padded.max(1))?;

    if padded > 0 {
        for (dst, &src) in col_idx
            .as_mut_slice::<u32>(padded)
            .iter_mut()
            .zip(mat.col_idx().iter())
        {
            *dst = src.to_usize() as u32;
        }
    }

    let mut perm = ctx.alloc_shared::<u32>(nrows.max(1))?;

    if nrows > 0 {
        for (dst, &src) in perm
            .as_mut_slice::<u32>(nrows)
            .iter_mut()
            .zip(mat.perm().iter())
        {
            *dst = src as u32;
        }
    }

    Ok((slice_ptrs, slice_widths, col_idx, perm))
}

/// Unified-Memory Metal GPU `FP32` `SELL-C-σ` sparse matrix for coalesced GPU SpMV and
/// [`DeviceLinOp<f32, MetalVectorSpace>`].
pub struct MetalSellCSigmaMatrix {
    ctx: &'static MetalContext,
    kernels: &'static MetalSellKernels,
    nrows: usize,
    ncols: usize,
    slice_height: usize,
    slice_ptrs: SharedMetalBuffer,
    slice_widths: SharedMetalBuffer,
    col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
    perm: SharedMetalBuffer,
}

impl MetalSellCSigmaMatrix {
    /// Upload a host [`SellCSigmaMat<f32, I>`] into Unified-Memory Metal GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable,
    /// [`MetalError::InvalidArgument`] if dimensions exceed `u32::MAX`, or [`MetalError`] on
    /// compilation or allocation failure.
    pub fn from_sell_c_sigma<I: SparseIndex>(
        mat: &SellCSigmaMat<f32, I>,
    ) -> Result<Self, MetalError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalSellKernels::global()?;
        let (slice_ptrs, slice_widths, col_idx, perm) = upload_sell_metadata(ctx, mat)?;
        let padded = mat.padded_entries();
        let mut values = ctx.alloc_shared::<f32>(padded.max(1))?;

        if padded > 0 {
            values
                .as_mut_slice::<f32>(padded)
                .copy_from_slice(mat.values());
        }

        Ok(Self {
            ctx,
            kernels,
            nrows: mat.nrows(),
            ncols: mat.ncols(),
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

    /// Execute `y = alpha * A * x + beta * y` directly on Unified-Memory GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `x` or `y` is too small, or [`MetalError`] on
    /// command execution failure.
    pub fn spmv_buffers(
        &self,
        x: &SharedMetalBuffer,
        y: &mut SharedMetalBuffer,
        alpha: f32,
        beta: f32,
    ) -> Result<(), MetalError> {
        if self.nrows == 0 {
            return Ok(());
        }

        if x.logical_bytes() < self.ncols * size_of::<f32>()
            || y.logical_bytes() < self.nrows * size_of::<f32>()
        {
            return Err(MetalError::InvalidArgument {
                message: "MetalSellCSigmaMatrix buffer smaller than matrix dimension".into(),
            });
        }

        let params = SellCSigmaF32Params {
            nrows: self.nrows as u32,
            slice_height: self.slice_height as u32,
            alpha,
            beta,
        };

        // SAFETY: All SELL-C-sigma index/perm buffers were validated at upload and are immutable;
        // `x` and `y` cover `ncols`/`nrows` elements and `y` is exclusively borrowed.
        unsafe {
            self.ctx.dispatch_1d(
                &self.kernels.spmv_f32,
                &[
                    MetalBufferBinding::new(0, &self.slice_ptrs),
                    MetalBufferBinding::new(1, &self.slice_widths),
                    MetalBufferBinding::new(2, &self.col_idx),
                    MetalBufferBinding::new(3, &self.values),
                    MetalBufferBinding::new(4, &self.perm),
                    MetalBufferBinding::new(5, x),
                    MetalBufferBinding::new(6, y),
                ],
                &[MetalBytesBinding::from_pod(7, &params)],
                self.nrows,
                0,
            )
        }
    }
}

impl DeviceLinOp<f32, MetalVectorSpace> for MetalSellCSigmaMatrix {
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
        _space: &MetalVectorSpace,
        x: &MetalDeviceVec,
        y: &mut MetalDeviceVec,
        accum: Accum,
        alpha: f32,
        _scratch: &mut MetalVectorScratch,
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

        self.spmv_buffers(x.buffer(), y.buffer_mut(), alpha, beta)
            .map_err(map_metal_err)
    }
}

/// Unified-Memory Metal GPU ~48-bit double-single (`ds_float2`) `SELL-C-σ` matrix for `f64`
/// GPU-resident SpMV and [`DeviceLinOp<f64, MetalDsVectorSpace>`].
pub struct MetalDsSellCSigmaMatrix {
    ctx: &'static MetalContext,
    kernels: &'static MetalSellKernels,
    nrows: usize,
    ncols: usize,
    slice_height: usize,
    slice_ptrs: SharedMetalBuffer,
    slice_widths: SharedMetalBuffer,
    col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
    perm: SharedMetalBuffer,
}

impl MetalDsSellCSigmaMatrix {
    /// Upload a host [`SellCSigmaMat<f64, I>`] into Unified-Memory `ds_float2` GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal or Unified Memory is unavailable,
    /// [`MetalError::InvalidArgument`] if dimensions exceed `u32::MAX`, or [`MetalError`] on
    /// compilation or allocation failure.
    pub fn from_sell_c_sigma<I: SparseIndex>(
        mat: &SellCSigmaMat<f64, I>,
    ) -> Result<Self, MetalError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalSellKernels::global()?;
        let (slice_ptrs, slice_widths, col_idx, perm) = upload_sell_metadata(ctx, mat)?;
        let padded = mat.padded_entries();
        let mut values = ctx.alloc_shared::<[f32; 2]>(padded.max(1))?;

        if padded > 0 {
            let dst = values.as_mut_slice::<[f32; 2]>(padded);

            for (d, &v) in dst.iter_mut().zip(mat.values().iter()) {
                *d = f64_to_ds(v);
            }
        }

        Ok(Self {
            ctx,
            kernels,
            nrows: mat.nrows(),
            ncols: mat.ncols(),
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

    /// Execute `y = alpha * A * x + beta * y` directly on `ds_float2` GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `x` or `y` is too small, or [`MetalError`] on
    /// command execution failure.
    pub fn spmv_buffers(
        &self,
        x: &SharedMetalBuffer,
        y: &mut SharedMetalBuffer,
        alpha: f64,
        beta: f64,
    ) -> Result<(), MetalError> {
        if self.nrows == 0 {
            return Ok(());
        }

        if x.logical_bytes() < self.ncols * size_of::<[f32; 2]>()
            || y.logical_bytes() < self.nrows * size_of::<[f32; 2]>()
        {
            return Err(MetalError::InvalidArgument {
                message: "MetalDsSellCSigmaMatrix buffer smaller than matrix dimension".into(),
            });
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let [beta_hi, beta_lo] = f64_to_ds(beta);
        let params = SellCSigmaDsParams {
            nrows: self.nrows as u32,
            slice_height: self.slice_height as u32,
            alpha_hi,
            alpha_lo,
            beta_hi,
            beta_lo,
            _pad0: 0,
            _pad1: 0,
        };

        // SAFETY: All SELL-C-sigma buffers were validated at upload and `y` is exclusively borrowed.
        unsafe {
            self.ctx.dispatch_1d(
                &self.kernels.spmv_ds,
                &[
                    MetalBufferBinding::new(0, &self.slice_ptrs),
                    MetalBufferBinding::new(1, &self.slice_widths),
                    MetalBufferBinding::new(2, &self.col_idx),
                    MetalBufferBinding::new(3, &self.values),
                    MetalBufferBinding::new(4, &self.perm),
                    MetalBufferBinding::new(5, x),
                    MetalBufferBinding::new(6, y),
                ],
                &[MetalBytesBinding::from_pod(7, &params)],
                self.nrows,
                0,
            )
        }
    }

    /// Convenience host-slice `f64` SpMV (`y = alpha * A * x + beta * y`) on Metal GPU.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if slice lengths mismatch or GPU dispatch fails.
    pub fn spmv_slices(
        &self,
        x: &[f64],
        y: &mut [f64],
        alpha: f64,
        beta: f64,
    ) -> Result<(), MetalError> {
        if x.len() != self.ncols || y.len() != self.nrows {
            return Err(MetalError::InvalidArgument {
                message: "MetalDsSellCSigmaMatrix slice length mismatch".into(),
            });
        }

        let mut x_buf = self.ctx.alloc_shared::<[f32; 2]>(self.ncols.max(1))?;
        let mut y_buf = self.ctx.alloc_shared::<[f32; 2]>(self.nrows.max(1))?;

        for (d, &s) in x_buf
            .as_mut_slice::<[f32; 2]>(self.ncols)
            .iter_mut()
            .zip(x.iter())
        {
            *d = f64_to_ds(s);
        }

        if beta != 0.0 {
            for (d, &s) in y_buf
                .as_mut_slice::<[f32; 2]>(self.nrows)
                .iter_mut()
                .zip(y.iter())
            {
                *d = f64_to_ds(s);
            }
        }

        self.spmv_buffers(&x_buf, &mut y_buf, alpha, beta)?;

        for (d, &s) in y
            .iter_mut()
            .zip(y_buf.as_slice::<[f32; 2]>(self.nrows).iter())
        {
            *d = ds_to_f64(s);
        }

        Ok(())
    }
}

impl DeviceLinOp<f64, MetalDsVectorSpace> for MetalDsSellCSigmaMatrix {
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
        _space: &MetalDsVectorSpace,
        x: &MetalDsDeviceVec,
        y: &mut MetalDsDeviceVec,
        accum: Accum,
        alpha: f64,
        _scratch: &mut MetalDsVectorScratch,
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

        self.spmv_buffers(x.buffer(), y.buffer_mut(), alpha, beta)
            .map_err(map_metal_err)
    }
}
