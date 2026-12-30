//! AMD HIP/ROCm GPU-resident vector-space, operator, and preconditioner algebra implementing
//! [`DeviceVectorSpace`], [`DeviceLinOp`], and [`DevicePreconditioner`] over [`HipBuffer`] VRAM
//! with `wave32` DPP reductions, fused CG/basis kernels, and [`HipGraphExec`] capture support.
//!
//! Compiles cleanly on all platforms (including macOS without ROCm/HIP hardware), returning
//! [`HipError::Unavailable`] when no HIP device is present or `CAULDRUN_DISABLE_HIP=1` is set.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight,
    HipGraphExec, HipKernelArgs, HipPipeline, HipPod, PinnedHostBuffer, ds_to_f64, f64_to_ds,
};
use gemmstone_core::{
    Accum, ConjTrans, DeviceLinOp, DevicePreconditioner, DeviceVectorSpace, SolveError,
};

#[cfg(feature = "sparse")]
use crate::amg::HipCsrMatrix;
use crate::kernels::{hip_alloc_guard, hip_graph_capture_guard};

/// Maximum number of 4-vector `dot_many` slots queued per reduction synchronization.
const MAX_HIP_DOT4_SLOTS: usize = 16;

/// Map [`HipError`] into [`SolveError`].
#[inline]
fn map_hip_err(err: HipError) -> SolveError {
    match err {
        HipError::Unavailable => SolveError::UnsupportedOperation,
        other => SolveError::operator(other.to_string()),
    }
}

/// Pop a compiled HIP pipeline without panicking.
fn pop_hip_pipe(
    iter: &mut std::vec::IntoIter<Arc<HipPipeline>>,
    name: &str,
) -> Result<Arc<HipPipeline>, HipError> {
    iter.next().ok_or_else(|| HipError::CompileFailed {
        kernel: name.into(),
        message: format!("compiled HIP device-algebra module missing kernel `{name}`"),
    })
}

/// Validate a general rectangular `nrows x ncols` `u32` CSR structure.
fn validate_rect_csr_u32(
    nrows: usize,
    ncols: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    values_len: usize,
) -> Result<(), HipError> {
    if nrows >= u32::MAX as usize
        || ncols >= u32::MAX as usize
        || row_ptr.len() != nrows + 1
        || row_ptr[0] != 0
        || row_ptr[nrows] as usize != col_idx.len()
        || col_idx.len() != values_len
        || !row_ptr.is_sorted()
        || col_idx.iter().any(|&c| c as usize >= ncols)
    {
        return Err(HipError::InvalidArgument {
            message: "invalid rectangular u32 CSR pattern for HIP device algebra".into(),
        });
    }

    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipVecScaleF32Params {
    n: u32,
    alpha: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipVecAxpbyF32Params {
    n: u32,
    alpha: f32,
    beta: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipVecAxpbypczF32Params {
    n: u32,
    alpha: f32,
    beta: f32,
    gamma: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipDotManyParams {
    n: u32,
    count: u32,
    num_groups: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipGemvBasis4F32Params {
    n: u32,
    count: u32,
    beta: f32,
    _pad: u32,
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipVecScaleDsParams {
    n: u32,
    _pad: u32,
    alpha_hi: f32,
    alpha_lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipVecAxpbyDsParams {
    n: u32,
    _pad: u32,
    alpha_hi: f32,
    alpha_lo: f32,
    beta_hi: f32,
    beta_lo: f32,
    _pad2: u32,
    _pad3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipVecAxpbypczDsParams {
    n: u32,
    _pad: u32,
    alpha_hi: f32,
    alpha_lo: f32,
    beta_hi: f32,
    beta_lo: f32,
    gamma_hi: f32,
    gamma_lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipGemvBasis4DsParams {
    n: u32,
    count: u32,
    beta_hi: f32,
    beta_lo: f32,
    c0_hi: f32,
    c0_lo: f32,
    c1_hi: f32,
    c1_lo: f32,
    c2_hi: f32,
    c2_lo: f32,
    c3_hi: f32,
    c3_lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipCsrSpmvDsParams {
    n: u32,
    _pad: u32,
    alpha_hi: f32,
    alpha_lo: f32,
    beta_hi: f32,
    beta_lo: f32,
    _pad2: u32,
    _pad3: u32,
}

// SAFETY: All parameter structs are `#[repr(C)]` of `u32`/`f32` fields with explicit padding.
unsafe impl HipPod for HipVecScaleF32Params {}
unsafe impl HipPod for HipVecAxpbyF32Params {}
unsafe impl HipPod for HipVecAxpbypczF32Params {}
unsafe impl HipPod for HipDotManyParams {}
unsafe impl HipPod for HipGemvBasis4F32Params {}
unsafe impl HipPod for HipVecScaleDsParams {}
unsafe impl HipPod for HipVecAxpbyDsParams {}
unsafe impl HipPod for HipVecAxpbypczDsParams {}
unsafe impl HipPod for HipGemvBasis4DsParams {}
unsafe impl HipPod for HipCsrSpmvDsParams {}

const HIP_DEVICE_ALGEBRA_F32_SRC: &str = r#"
struct HipVecScaleF32Params {
    unsigned int n;
    float alpha;
    unsigned int _pad0;
    unsigned int _pad1;
};

struct HipVecAxpbyF32Params {
    unsigned int n;
    float alpha;
    float beta;
    unsigned int _pad;
};

struct HipVecAxpbypczF32Params {
    unsigned int n;
    float alpha;
    float beta;
    float gamma;
};

struct HipDotManyParams {
    unsigned int n;
    unsigned int count;
    unsigned int num_groups;
    unsigned int _pad;
};

struct HipGemvBasis4F32Params {
    unsigned int n;
    unsigned int count;
    float beta;
    unsigned int _pad;
    float c0;
    float c1;
    float c2;
    float c3;
};

__device__ __forceinline__ float hip_wave32_reduce_sum(float v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx11__)
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x0b1, 0xf, 0xf, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x04e, 0xf, 0xf, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x104, 0xf, 0xf, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x108, 0xf, 0xf, true));
    unsigned int u = __float_as_uint(v);
    unsigned int hi = 0u;
    asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(hi) : "v"(u));
    v += __uint_as_float(hi);
    return v;
#else
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
#endif
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_scale_f32(
    float* y,
    HipVecScaleF32Params p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < p.n) {
        y[gid] = p.alpha * y[gid];
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_axpby_f32(
    const float* x,
    float* y,
    HipVecAxpbyF32Params p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * x[gid];
    } else if (p.beta == 1.0f) {
        y[gid] = fmaf(p.alpha, x[gid], y[gid]);
    } else {
        y[gid] = fmaf(p.alpha, x[gid], p.beta * y[gid]);
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_axpbypcz_f32(
    const float* x,
    const float* y,
    float* z,
    HipVecAxpbypczF32Params p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    float acc = (p.gamma == 0.0f) ? 0.0f : (p.gamma * z[gid]);
    acc = fmaf(p.beta, y[gid], acc);
    acc = fmaf(p.alpha, x[gid], acc);
    z[gid] = acc;
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_dot_reduce_f32(
    const float* a,
    const float* b,
    float* partials,
    unsigned int n)
{
    __shared__ float wave_sums[8];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    float v = (gid < n) ? (a[gid] * b[gid]) : 0.0f;
    v = hip_wave32_reduce_sum(v);
    if (lane == 0u) {
        wave_sums[wid] = v;
    }
    __syncthreads();
    if (tid == 0u) {
        float sum = 0.0f;
        for (unsigned int w = 0u; w < 8u; ++w) {
            sum += wave_sums[w];
        }
        partials[blockIdx.x] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_norm2_reduce_f32(
    const float* a,
    float* partials,
    unsigned int n)
{
    __shared__ float wave_sums[8];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    float x = (gid < n) ? a[gid] : 0.0f;
    float v = hip_wave32_reduce_sum(x * x);
    if (lane == 0u) {
        wave_sums[wid] = v;
    }
    __syncthreads();
    if (tid == 0u) {
        float sum = 0.0f;
        for (unsigned int w = 0u; w < 8u; ++w) {
            sum += wave_sums[w];
        }
        partials[blockIdx.x] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_dot_many4_reduce_f32(
    const float* v0,
    const float* v1,
    const float* v2,
    const float* v3,
    const float* y,
    float* partials,
    HipDotManyParams p)
{
    __shared__ float wave_sums[4][8];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    float yv = (gid < p.n) ? y[gid] : 0.0f;
    float s0 = hip_wave32_reduce_sum((gid < p.n && p.count > 0u) ? (v0[gid] * yv) : 0.0f);
    float s1 = hip_wave32_reduce_sum((gid < p.n && p.count > 1u) ? (v1[gid] * yv) : 0.0f);
    float s2 = hip_wave32_reduce_sum((gid < p.n && p.count > 2u) ? (v2[gid] * yv) : 0.0f);
    float s3 = hip_wave32_reduce_sum((gid < p.n && p.count > 3u) ? (v3[gid] * yv) : 0.0f);
    if (lane == 0u) {
        wave_sums[0][wid] = s0;
        wave_sums[1][wid] = s1;
        wave_sums[2][wid] = s2;
        wave_sums[3][wid] = s3;
    }
    __syncthreads();
    if (tid < 4u && tid < p.count) {
        float sum = 0.0f;
        for (unsigned int w = 0u; w < 8u; ++w) {
            sum += wave_sums[tid][w];
        }
        partials[tid * p.num_groups + blockIdx.x] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_gemv_basis4_f32(
    const float* v0,
    const float* v1,
    const float* v2,
    const float* v3,
    float* y,
    HipGemvBasis4F32Params p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    float acc = (p.beta == 0.0f) ? 0.0f : (p.beta * y[gid]);
    if (p.count > 0u) { acc = fmaf(p.c0, v0[gid], acc); }
    if (p.count > 1u) { acc = fmaf(p.c1, v1[gid], acc); }
    if (p.count > 2u) { acc = fmaf(p.c2, v2[gid], acc); }
    if (p.count > 3u) { acc = fmaf(p.c3, v3[gid], acc); }
    y[gid] = acc;
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_cg_update_norm2_f32(
    const float* p_vec,
    const float* ap_vec,
    float* x_vec,
    float* r_vec,
    float* partials,
    HipVecScaleF32Params p)
{
    __shared__ float wave_sums[8];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    float r_sq = 0.0f;
    if (gid < p.n) {
        x_vec[gid] = fmaf(p.alpha, p_vec[gid], x_vec[gid]);
        float rv = fmaf(-p.alpha, ap_vec[gid], r_vec[gid]);
        r_vec[gid] = rv;
        r_sq = rv * rv;
    }
    float v = hip_wave32_reduce_sum(r_sq);
    if (lane == 0u) {
        wave_sums[wid] = v;
    }
    __syncthreads();
    if (tid == 0u) {
        float sum = 0.0f;
        for (unsigned int w = 0u; w < 8u; ++w) {
            sum += wave_sums[w];
        }
        partials[blockIdx.x] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_diag_precond_f32(
    const float* inv_diag,
    const float* r,
    float* z,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        z[gid] = inv_diag[gid] * r[gid];
    }
}
"#;

const HIP_DEVICE_ALGEBRA_DS_BODY: &str = r#"
struct HipDotManyParams {
    unsigned int n;
    unsigned int count;
    unsigned int num_groups;
    unsigned int _pad;
};

struct HipVecScaleDsParams {
    unsigned int n;
    unsigned int _pad;
    float alpha_hi;
    float alpha_lo;
};

struct HipVecAxpbyDsParams {
    unsigned int n;
    unsigned int _pad;
    float alpha_hi;
    float alpha_lo;
    float beta_hi;
    float beta_lo;
    unsigned int _pad2;
    unsigned int _pad3;
};

struct HipVecAxpbypczDsParams {
    unsigned int n;
    unsigned int _pad;
    float alpha_hi;
    float alpha_lo;
    float beta_hi;
    float beta_lo;
    float gamma_hi;
    float gamma_lo;
};

struct HipGemvBasis4DsParams {
    unsigned int n;
    unsigned int count;
    float beta_hi;
    float beta_lo;
    float c0_hi;
    float c0_lo;
    float c1_hi;
    float c1_lo;
    float c2_hi;
    float c2_lo;
    float c3_hi;
    float c3_lo;
};

struct HipCsrSpmvDsParams {
    unsigned int n;
    unsigned int _pad;
    float alpha_hi;
    float alpha_lo;
    float beta_hi;
    float beta_lo;
    unsigned int _pad2;
    unsigned int _pad3;
};

extern "C" __global__ __launch_bounds__(256) void hip_vec_scale_ds(
    float2* y,
    HipVecScaleDsParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < p.n) {
        y[gid] = ds_mul(make_float2(p.alpha_hi, p.alpha_lo), y[gid]);
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_axpby_ds(
    const float2* x,
    float2* y,
    HipVecAxpbyDsParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    float2 ax = ds_mul(make_float2(p.alpha_hi, p.alpha_lo), x[gid]);
    if (p.beta_hi == 0.0f && p.beta_lo == 0.0f) {
        y[gid] = ax;
    } else if (p.beta_hi == 1.0f && p.beta_lo == 0.0f) {
        y[gid] = ds_add(ax, y[gid]);
    } else {
        y[gid] = ds_add(ax, ds_mul(make_float2(p.beta_hi, p.beta_lo), y[gid]));
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_axpbypcz_ds(
    const float2* x,
    const float2* y,
    float2* z,
    HipVecAxpbypczDsParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    float2 acc = (p.gamma_hi == 0.0f && p.gamma_lo == 0.0f)
        ? make_float2(0.0f, 0.0f)
        : ds_mul(make_float2(p.gamma_hi, p.gamma_lo), z[gid]);
    acc = ds_add(acc, ds_mul(make_float2(p.beta_hi, p.beta_lo), y[gid]));
    acc = ds_add(acc, ds_mul(make_float2(p.alpha_hi, p.alpha_lo), x[gid]));
    z[gid] = acc;
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_dot_reduce_ds(
    const float2* a,
    const float2* b,
    float2* partials,
    unsigned int n)
{
    __shared__ float2 smem[256];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lid = threadIdx.x;
    smem[lid] = (gid < n) ? ds_mul(a[gid], b[gid]) : make_float2(0.0f, 0.0f);
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            smem[lid] = ds_add(smem[lid], smem[lid + s]);
        }
        __syncthreads();
    }
    if (lid == 0u) {
        partials[blockIdx.x] = smem[0];
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_norm2_reduce_ds(
    const float2* a,
    float2* partials,
    unsigned int n)
{
    __shared__ float2 smem[256];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lid = threadIdx.x;
    float2 v = (gid < n) ? a[gid] : make_float2(0.0f, 0.0f);
    smem[lid] = ds_mul(v, v);
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            smem[lid] = ds_add(smem[lid], smem[lid + s]);
        }
        __syncthreads();
    }
    if (lid == 0u) {
        partials[blockIdx.x] = smem[0];
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_dot_many4_reduce_ds(
    const float2* v0,
    const float2* v1,
    const float2* v2,
    const float2* v3,
    const float2* y,
    float2* partials,
    HipDotManyParams p)
{
    __shared__ float2 smem[4][256];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lid = threadIdx.x;
    float2 yv = (gid < p.n) ? y[gid] : make_float2(0.0f, 0.0f);
    smem[0][lid] = (gid < p.n && p.count > 0u) ? ds_mul(v0[gid], yv) : make_float2(0.0f, 0.0f);
    smem[1][lid] = (gid < p.n && p.count > 1u) ? ds_mul(v1[gid], yv) : make_float2(0.0f, 0.0f);
    smem[2][lid] = (gid < p.n && p.count > 2u) ? ds_mul(v2[gid], yv) : make_float2(0.0f, 0.0f);
    smem[3][lid] = (gid < p.n && p.count > 3u) ? ds_mul(v3[gid], yv) : make_float2(0.0f, 0.0f);
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            smem[0][lid] = ds_add(smem[0][lid], smem[0][lid + s]);
            if (p.count > 1u) { smem[1][lid] = ds_add(smem[1][lid], smem[1][lid + s]); }
            if (p.count > 2u) { smem[2][lid] = ds_add(smem[2][lid], smem[2][lid + s]); }
            if (p.count > 3u) { smem[3][lid] = ds_add(smem[3][lid], smem[3][lid + s]); }
        }
        __syncthreads();
    }
    if (lid < 4u && lid < p.count) {
        partials[lid * p.num_groups + blockIdx.x] = smem[lid][0];
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_gemv_basis4_ds(
    const float2* v0,
    const float2* v1,
    const float2* v2,
    const float2* v3,
    float2* y,
    HipGemvBasis4DsParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    float2 acc = (p.beta_hi == 0.0f && p.beta_lo == 0.0f)
        ? make_float2(0.0f, 0.0f)
        : ((p.beta_hi == 1.0f && p.beta_lo == 0.0f)
            ? y[gid]
            : ds_mul(make_float2(p.beta_hi, p.beta_lo), y[gid]));
    if (p.count > 0u) { acc = ds_add(acc, ds_mul(make_float2(p.c0_hi, p.c0_lo), v0[gid])); }
    if (p.count > 1u) { acc = ds_add(acc, ds_mul(make_float2(p.c1_hi, p.c1_lo), v1[gid])); }
    if (p.count > 2u) { acc = ds_add(acc, ds_mul(make_float2(p.c2_hi, p.c2_lo), v2[gid])); }
    if (p.count > 3u) { acc = ds_add(acc, ds_mul(make_float2(p.c3_hi, p.c3_lo), v3[gid])); }
    y[gid] = acc;
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_cg_update_norm2_ds(
    const float2* p_vec,
    const float2* ap_vec,
    float2* x_vec,
    float2* r_vec,
    float2* partials,
    HipVecScaleDsParams p)
{
    __shared__ float2 smem[256];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lid = threadIdx.x;
    float2 r_sq = make_float2(0.0f, 0.0f);
    if (gid < p.n) {
        float2 a = make_float2(p.alpha_hi, p.alpha_lo);
        x_vec[gid] = ds_add(x_vec[gid], ds_mul(a, p_vec[gid]));
        float2 rv = ds_sub(r_vec[gid], ds_mul(a, ap_vec[gid]));
        r_vec[gid] = rv;
        r_sq = ds_mul(rv, rv);
    }
    smem[lid] = r_sq;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            smem[lid] = ds_add(smem[lid], smem[lid + s]);
        }
        __syncthreads();
    }
    if (lid == 0u) {
        partials[blockIdx.x] = smem[0];
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_csr_spmv_ds(
    const unsigned int* row_ptr,
    const unsigned int* col_idx,
    const float2* values,
    const float2* x,
    float2* y,
    HipCsrSpmvDsParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    unsigned int s = row_ptr[gid];
    unsigned int e = row_ptr[gid + 1u];
    float2 acc = make_float2(0.0f, 0.0f);
    for (unsigned int k = s; k < e; ++k) {
        acc = ds_add(acc, ds_mul(values[k], x[col_idx[k]]));
    }
    float2 prod = (p.alpha_hi == 1.0f && p.alpha_lo == 0.0f)
        ? acc
        : ds_mul(make_float2(p.alpha_hi, p.alpha_lo), acc);
    if (p.beta_hi == 0.0f && p.beta_lo == 0.0f) {
        y[gid] = prod;
    } else if (p.beta_hi == 1.0f && p.beta_lo == 0.0f) {
        y[gid] = ds_add(prod, y[gid]);
    } else {
        y[gid] = ds_add(prod, ds_mul(make_float2(p.beta_hi, p.beta_lo), y[gid]));
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_vec_diag_precond_ds(
    const float2* inv_diag,
    const float2* r,
    float2* z,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        z[gid] = ds_mul(inv_diag[gid], r[gid]);
    }
}
"#;

/// `OnceLock`-cached compiled HIP pipelines for [`HipVectorSpace`] (`f32`) and
/// [`HipDsVectorSpace`] (`ds_float2` / `f64`).
pub struct HipVectorKernels {
    vec_scale_f32: Arc<HipPipeline>,
    vec_axpby_f32: Arc<HipPipeline>,
    vec_axpbypcz_f32: Arc<HipPipeline>,
    vec_dot_reduce_f32: Arc<HipPipeline>,
    vec_norm2_reduce_f32: Arc<HipPipeline>,
    vec_dot_many4_reduce_f32: Arc<HipPipeline>,
    vec_gemv_basis4_f32: Arc<HipPipeline>,
    vec_cg_update_norm2_f32: Arc<HipPipeline>,
    vec_diag_precond_f32: Arc<HipPipeline>,
    vec_scale_ds: Arc<HipPipeline>,
    vec_axpby_ds: Arc<HipPipeline>,
    vec_axpbypcz_ds: Arc<HipPipeline>,
    vec_dot_reduce_ds: Arc<HipPipeline>,
    vec_norm2_reduce_ds: Arc<HipPipeline>,
    vec_dot_many4_reduce_ds: Arc<HipPipeline>,
    vec_gemv_basis4_ds: Arc<HipPipeline>,
    vec_cg_update_norm2_ds: Arc<HipPipeline>,
    csr_spmv_ds: Arc<HipPipeline>,
    vec_diag_precond_ds: Arc<HipPipeline>,
}

impl HipVectorKernels {
    /// Return the globally compiled `OnceLock`-cached HIP device-algebra kernels.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if no HIP GPU is available or `CAULDRUN_DISABLE_HIP=1`,
    /// or [`HipError::CompileFailed`] if `hiprtc` compilation fails.
    pub fn global() -> Result<&'static Self, HipError> {
        static KERNELS: OnceLock<Result<HipVectorKernels, HipError>> = OnceLock::new();
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

        let res = KERNELS.get_or_init(|| Self::compile(ctx));
        res.as_ref().map_err(Clone::clone)
    }

    fn compile(ctx: &HipContext) -> Result<Self, HipError> {
        let f32_names = [
            "hip_vec_scale_f32",
            "hip_vec_axpby_f32",
            "hip_vec_axpbypcz_f32",
            "hip_vec_dot_reduce_f32",
            "hip_vec_norm2_reduce_f32",
            "hip_vec_dot_many4_reduce_f32",
            "hip_vec_gemv_basis4_f32",
            "hip_vec_cg_update_norm2_f32",
            "hip_vec_diag_precond_f32",
        ];

        let mut f32_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_dev_alg_f32_v1",
                HIP_DEVICE_ALGEBRA_F32_SRC,
                &f32_names,
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();

        let vec_scale_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_scale_f32")?;
        let vec_axpby_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_axpby_f32")?;
        let vec_axpbypcz_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_axpbypcz_f32")?;
        let vec_dot_reduce_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_dot_reduce_f32")?;
        let vec_norm2_reduce_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_norm2_reduce_f32")?;
        let vec_dot_many4_reduce_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_dot_many4_reduce_f32")?;
        let vec_gemv_basis4_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_gemv_basis4_f32")?;
        let vec_cg_update_norm2_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_cg_update_norm2_f32")?;
        let vec_diag_precond_f32 = pop_hip_pipe(&mut f32_it, "hip_vec_diag_precond_f32")?;

        let ds_src = format!("{DS_FLOAT2_HIP_HEADER}\n{HIP_DEVICE_ALGEBRA_DS_BODY}");
        let ds_names = [
            "hip_vec_scale_ds",
            "hip_vec_axpby_ds",
            "hip_vec_axpbypcz_ds",
            "hip_vec_dot_reduce_ds",
            "hip_vec_norm2_reduce_ds",
            "hip_vec_dot_many4_reduce_ds",
            "hip_vec_gemv_basis4_ds",
            "hip_vec_cg_update_norm2_ds",
            "hip_csr_spmv_ds",
            "hip_vec_diag_precond_ds",
        ];

        // Strict IEEE-754 rounding (`-ffp-contract=off`) for exact Knuth TwoSum / Dekker TwoProd.
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_dev_alg_ds_v1",
                &ds_src,
                &ds_names,
                &HipCompileOptions::strict_ieee(),
            )?
            .into_iter();

        let vec_scale_ds = pop_hip_pipe(&mut ds_it, "hip_vec_scale_ds")?;
        let vec_axpby_ds = pop_hip_pipe(&mut ds_it, "hip_vec_axpby_ds")?;
        let vec_axpbypcz_ds = pop_hip_pipe(&mut ds_it, "hip_vec_axpbypcz_ds")?;
        let vec_dot_reduce_ds = pop_hip_pipe(&mut ds_it, "hip_vec_dot_reduce_ds")?;
        let vec_norm2_reduce_ds = pop_hip_pipe(&mut ds_it, "hip_vec_norm2_reduce_ds")?;
        let vec_dot_many4_reduce_ds = pop_hip_pipe(&mut ds_it, "hip_vec_dot_many4_reduce_ds")?;
        let vec_gemv_basis4_ds = pop_hip_pipe(&mut ds_it, "hip_vec_gemv_basis4_ds")?;
        let vec_cg_update_norm2_ds = pop_hip_pipe(&mut ds_it, "hip_vec_cg_update_norm2_ds")?;
        let csr_spmv_ds = pop_hip_pipe(&mut ds_it, "hip_csr_spmv_ds")?;
        let vec_diag_precond_ds = pop_hip_pipe(&mut ds_it, "hip_vec_diag_precond_ds")?;

        Ok(Self {
            vec_scale_f32,
            vec_axpby_f32,
            vec_axpbypcz_f32,
            vec_dot_reduce_f32,
            vec_norm2_reduce_f32,
            vec_dot_many4_reduce_f32,
            vec_gemv_basis4_f32,
            vec_cg_update_norm2_f32,
            vec_diag_precond_f32,
            vec_scale_ds,
            vec_axpby_ds,
            vec_axpbypcz_ds,
            vec_dot_reduce_ds,
            vec_norm2_reduce_ds,
            vec_dot_many4_reduce_ds,
            vec_gemv_basis4_ds,
            vec_cg_update_norm2_ds,
            csr_spmv_ds,
            vec_diag_precond_ds,
        })
    }
}

// ================================================================================================
// 1. Native FP32 HIP Device Vector Space (`HipVectorSpace`)
// ================================================================================================

/// Device-resident AMD HIP VRAM `FP32` vector managed by [`HipVectorSpace`].
pub struct HipDeviceVec {
    len: usize,
    buf: HipBuffer,
}

impl HipDeviceVec {
    /// Logical vector length `n`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when the vector is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the underlying [`HipBuffer`].
    #[inline]
    pub const fn buffer(&self) -> &HipBuffer {
        &self.buf
    }

    /// Mutably borrow the underlying [`HipBuffer`].
    #[inline]
    pub fn buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.buf
    }
}

/// Reusable HIP stream, reduction partials, pinned staging, and optional [`HipGraphExec`] slot for
/// [`HipVectorSpace`].
pub struct HipVectorScratch {
    // Drop any captured `HipGraphExec` strictly before the buffers it references.
    cached_graph: Option<HipGraphExec>,
    flight: HipFlight,
    dev_partials: HipBuffer,
    pin_partials: PinnedHostBuffer,
    args: HipKernelArgs,
    num_groups: usize,
    stride_elems: usize,
}

impl HipVectorScratch {
    /// Borrow the underlying asynchronous [`HipFlight`] stream for custom graph capture.
    #[inline]
    pub const fn flight(&self) -> &HipFlight {
        &self.flight
    }

    /// Capture a sequence of HIP kernel launches on `self.flight` into a replayable
    /// [`HipGraphExec`] stored inside this scratch.
    ///
    /// # Errors
    ///
    /// Returns [`HipError`] if stream graph capture or instantiation fails.
    pub fn capture_graph<F>(&mut self, f: F) -> Result<(), HipError>
    where
        F: FnOnce(&HipFlight) -> Result<(), HipError>,
    {
        self.cached_graph = None;
        let _guard = hip_graph_capture_guard();
        let graph = self.flight.capture_graph(f)?;
        let exec = graph.instantiate()?;
        self.cached_graph = Some(exec);
        Ok(())
    }

    /// Replay the previously captured [`HipGraphExec`] on `self.flight` and synchronize,
    /// returning elapsed GPU time in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if no graph has been captured, or [`HipError`] if
    /// replay or synchronization fails.
    ///
    /// # Safety
    ///
    /// Every device/pinned buffer captured during [`Self::capture_graph`] must remain alive and
    /// unaliased until this method returns.
    pub unsafe fn replay_captured_graph_sync(&self) -> Result<f32, HipError> {
        let Some(exec) = self.cached_graph.as_ref() else {
            return Err(HipError::InvalidArgument {
                message: "no HipGraphExec captured in HipVectorScratch".into(),
            });
        };

        // SAFETY: Caller guarantees all captured buffers remain live and unaliased through sync.
        unsafe { exec.launch_and_sync(&self.flight) }
    }
}

/// AMD HIP/ROCm GPU-resident `FP32` implementation of [`DeviceVectorSpace<f32>`].
pub struct HipVectorSpace {
    ctx: &'static HipContext,
    kernels: &'static HipVectorKernels,
    dim: usize,
    flight: HipFlight,
}

impl std::fmt::Debug for HipVectorSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipVectorSpace")
            .field("dim", &self.dim)
            .finish()
    }
}

impl HipVectorSpace {
    /// Construct a [`HipVectorSpace`] of logical dimension `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if no HIP GPU is available or `CAULDRUN_DISABLE_HIP=1`,
    /// [`HipError::InvalidArgument`] if `dim >= u32::MAX`, or [`HipError`] if kernel compilation
    /// or stream creation fails.
    pub fn new(dim: usize) -> Result<Self, HipError> {
        if dim >= u32::MAX as usize {
            return Err(HipError::InvalidArgument {
                message: format!("HipVectorSpace dimension {dim} exceeds u32::MAX"),
            });
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipVectorKernels::global()?;
        let _alloc_guard = hip_alloc_guard();
        let flight = ctx.create_flight()?;

        Ok(Self {
            ctx,
            kernels,
            dim,
            flight,
        })
    }

    #[inline]
    fn check_vec(&self, v: &HipDeviceVec) -> Result<(), SolveError> {
        if v.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (v.len, 1),
            });
        }

        Ok(())
    }

    fn ensure_scratch(&self, scratch: &mut HipVectorScratch) -> Result<(), SolveError> {
        let need_groups = self.dim.max(1).div_ceil(256);
        let need_stride = (4 * need_groups).next_multiple_of(64);
        let need_elems = (MAX_HIP_DOT4_SLOTS * need_stride).max(need_groups).max(64);

        if scratch.num_groups < need_groups
            || scratch.dev_partials.logical_bytes() < need_elems * size_of::<f32>()
        {
            scratch.cached_graph = None;
            let _alloc_guard = hip_alloc_guard();
            scratch.dev_partials = self
                .ctx
                .alloc_device::<f32>(need_elems)
                .map_err(map_hip_err)?;
            scratch.pin_partials = self
                .ctx
                .alloc_pinned::<f32>(need_elems)
                .map_err(map_hip_err)?;
            scratch.num_groups = need_groups;
            scratch.stride_elems = need_stride;
        }

        Ok(())
    }
}

impl DeviceVectorSpace<f32> for HipVectorSpace {
    type Vec = HipDeviceVec;
    type Scratch = HipVectorScratch;

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn alloc_zero(&self) -> Result<Self::Vec, SolveError> {
        let _alloc_guard = hip_alloc_guard();
        let mut buf = self
            .ctx
            .alloc_device::<f32>(self.dim.max(1))
            .map_err(map_hip_err)?;

        if self.dim > 0 {
            let bytes = self.dim * size_of::<f32>();

            // SAFETY: `buf` is freshly allocated with at least `bytes` and lives through sync.
            unsafe {
                self.flight
                    .zero_async(&mut buf, bytes)
                    .map_err(map_hip_err)?;
            }

            self.flight.synchronize().map_err(map_hip_err)?;
        }

        Ok(HipDeviceVec { len: self.dim, buf })
    }

    fn alloc_scratch(&self) -> Result<Self::Scratch, SolveError> {
        let _alloc_guard = hip_alloc_guard();
        let flight = self.ctx.create_flight().map_err(map_hip_err)?;
        let num_groups = self.dim.max(1).div_ceil(256);
        let stride_elems = (4 * num_groups).next_multiple_of(64);
        let total_elems = (MAX_HIP_DOT4_SLOTS * stride_elems).max(num_groups).max(64);
        let dev_partials = self
            .ctx
            .alloc_device::<f32>(total_elems)
            .map_err(map_hip_err)?;
        let pin_partials = self
            .ctx
            .alloc_pinned::<f32>(total_elems)
            .map_err(map_hip_err)?;

        Ok(HipVectorScratch {
            cached_graph: None,
            flight,
            dev_partials,
            pin_partials,
            args: HipKernelArgs::with_capacity(8),
            num_groups,
            stride_elems,
        })
    }

    fn upload(&self, src: &[f32], dst: &mut Self::Vec) -> Result<(), SolveError> {
        if src.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (src.len(), 1),
            });
        }

        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let _alloc_guard = hip_alloc_guard();
        let mut pin = self
            .ctx
            .alloc_pinned::<f32>(self.dim)
            .map_err(map_hip_err)?;
        pin.as_mut_slice::<f32>(self.dim).copy_from_slice(src);
        let bytes = self.dim * size_of::<f32>();

        // SAFETY: `pin` and `dst.buf` hold `bytes` and live through `self.flight.synchronize()`.
        unsafe {
            self.flight
                .upload_async(&pin, &mut dst.buf, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn download(&self, src: &Self::Vec, dst: &mut [f32]) -> Result<(), SolveError> {
        self.check_vec(src)?;

        if dst.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (dst.len(), 1),
            });
        }

        if self.dim == 0 {
            return Ok(());
        }

        let _alloc_guard = hip_alloc_guard();
        let mut pin = self
            .ctx
            .alloc_pinned::<f32>(self.dim)
            .map_err(map_hip_err)?;
        let bytes = self.dim * size_of::<f32>();

        // SAFETY: `src.buf` and `pin` hold `bytes` and live through `self.flight.synchronize()`.
        unsafe {
            self.flight
                .download_async(&src.buf, &mut pin, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)?;
        dst.copy_from_slice(pin.as_slice::<f32>(self.dim));
        Ok(())
    }

    fn zero(&self, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let bytes = self.dim * size_of::<f32>();

        // SAFETY: `dst.buf` holds `bytes` and is exclusively borrowed through sync.
        unsafe {
            self.flight
                .zero_async(&mut dst.buf, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn copy(&self, src: &Self::Vec, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(src)?;
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let bytes = self.dim * size_of::<f32>();

        // SAFETY: `src.buf` and `dst.buf` hold `bytes` and stay live through sync.
        unsafe {
            self.flight
                .copy_device_async(&src.buf, &mut dst.buf, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn scale(&self, alpha: f32, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(y)?;

        if self.dim == 0 || alpha == 1.0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.zero(y);
        }

        let params = HipVecScaleF32Params {
            n: self.dim as u32,
            alpha,
            _pad0: 0,
            _pad1: 0,
        };
        let mut args = HipKernelArgs::with_capacity(2);
        args.push_buffer(&y.buf).push_pod(&params);
        let grid = Dim3::new_1d(self.dim.div_ceil(256) as u32);

        // SAFETY: `y.buf` holds `self.dim` floats and is exclusively borrowed through sync.
        unsafe {
            self.flight
                .launch(
                    &self.kernels.vec_scale_f32,
                    grid,
                    Dim3::new_1d(256),
                    0,
                    &args,
                )
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn axpy(&self, alpha: f32, x: &Self::Vec, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.axpby(alpha, x, 1.0, y)
    }

    fn axpby(
        &self,
        alpha: f32,
        x: &Self::Vec,
        beta: f32,
        y: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.scale(beta, y);
        }

        let params = HipVecAxpbyF32Params {
            n: self.dim as u32,
            alpha,
            beta,
            _pad: 0,
        };
        let mut args = HipKernelArgs::with_capacity(3);
        args.push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_pod(&params);
        let grid = Dim3::new_1d(self.dim.div_ceil(256) as u32);

        // SAFETY: `x.buf` and `y.buf` hold `self.dim` floats; `y` is exclusive through sync.
        unsafe {
            self.flight
                .launch(
                    &self.kernels.vec_axpby_f32,
                    grid,
                    Dim3::new_1d(256),
                    0,
                    &args,
                )
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn axpbypcz(
        &self,
        alpha: f32,
        x: &Self::Vec,
        beta: f32,
        y: &Self::Vec,
        gamma: f32,
        z: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;
        self.check_vec(z)?;

        if self.dim == 0 {
            return Ok(());
        }

        let params = HipVecAxpbypczF32Params {
            n: self.dim as u32,
            alpha,
            beta,
            gamma,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_buffer(&z.buf)
            .push_pod(&params);
        let grid = Dim3::new_1d(self.dim.div_ceil(256) as u32);

        // SAFETY: `x`, `y`, `z` hold `self.dim` floats and `z` is exclusive through sync.
        unsafe {
            self.flight
                .launch(
                    &self.kernels.vec_axpbypcz_f32,
                    grid,
                    Dim3::new_1d(256),
                    0,
                    &args,
                )
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn dot(
        &self,
        x: &Self::Vec,
        y: &Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f32, SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let n_u32 = self.dim as u32;
        scratch.args.clear();
        scratch
            .args
            .push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&n_u32);

        let bytes = num_groups * size_of::<f32>();

        // SAFETY: `x`/`y` hold `self.dim` floats; `dev_partials`/`pin_partials` hold `>= num_groups`.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_dot_reduce_f32,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        let mut acc = 0.0_f64;

        for &val in scratch.pin_partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc as f32)
    }

    fn dot_many(
        &self,
        basis: &[&Self::Vec],
        y: &Self::Vec,
        out: &mut [f32],
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if out.len() != basis.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (out.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if basis.is_empty() {
            return Ok(());
        }

        if self.dim == 0 {
            out.fill(0.0);
            return Ok(());
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let stride_elems = scratch.stride_elems;
        let mut offset = 0usize;

        while offset < basis.len() {
            let batch_vecs = (basis.len() - offset).min(MAX_HIP_DOT4_SLOTS * 4);
            let num_passes = batch_vecs.div_ceil(4);

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let v0 = basis[base];
                let v1 = if cnt > 1 { basis[base + 1] } else { v0 };
                let v2 = if cnt > 2 { basis[base + 2] } else { v0 };
                let v3 = if cnt > 3 { basis[base + 3] } else { v0 };
                let byte_offset = p * stride_elems * size_of::<f32>();
                let params = HipDotManyParams {
                    n: self.dim as u32,
                    count: cnt as u32,
                    num_groups: num_groups as u32,
                    _pad: 0,
                };

                scratch.args.clear();
                scratch
                    .args
                    .push_buffer(&v0.buf)
                    .push_buffer(&v1.buf)
                    .push_buffer(&v2.buf)
                    .push_buffer(&v3.buf)
                    .push_buffer(&y.buf)
                    .push_buffer_offset(&scratch.dev_partials, byte_offset)
                    .map_err(map_hip_err)?
                    .push_pod(&params);

                // SAFETY: All inputs hold `self.dim` floats; pass `p` writes to a disjoint region.
                unsafe {
                    scratch
                        .flight
                        .launch(
                            &self.kernels.vec_dot_many4_reduce_f32,
                            Dim3::new_1d(num_groups as u32),
                            Dim3::new_1d(256),
                            0,
                            &scratch.args,
                        )
                        .map_err(map_hip_err)?;
                }
            }

            let total_elems = num_passes * stride_elems;
            let bytes = total_elems * size_of::<f32>();

            // SAFETY: Buffers hold `>= total_elems` floats and live through sync.
            unsafe {
                scratch
                    .flight
                    .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                    .map_err(map_hip_err)?;
            }

            scratch.flight.synchronize().map_err(map_hip_err)?;
            let partials = scratch.pin_partials.as_slice::<f32>(total_elems);

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let region = &partials[p * stride_elems..];

                for slot in 0..cnt {
                    let mut acc = 0.0_f64;

                    for &val in &region[slot * num_groups..(slot + 1) * num_groups] {
                        acc += f64::from(val);
                    }

                    out[base + slot] = acc as f32;
                }
            }

            offset += batch_vecs;
        }

        Ok(())
    }

    fn norm2(&self, x: &Self::Vec, scratch: &mut Self::Scratch) -> Result<f32, SolveError> {
        self.check_vec(x)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let n_u32 = self.dim as u32;
        scratch.args.clear();
        scratch
            .args
            .push_buffer(&x.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&n_u32);
        let bytes = num_groups * size_of::<f32>();

        // SAFETY: `x` holds `self.dim` floats; partial buffers hold `>= num_groups` floats.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_norm2_reduce_f32,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        let mut acc = 0.0_f64;

        for &val in scratch.pin_partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc.max(0.0).sqrt() as f32)
    }

    fn gemv_basis(
        &self,
        basis: &[&Self::Vec],
        coeffs: &[f32],
        beta: f32,
        y: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if basis.len() != coeffs.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (coeffs.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if self.dim == 0 {
            return Ok(());
        }

        if basis.is_empty() {
            return self.scale(beta, y);
        }

        let grid = Dim3::new_1d(self.dim.div_ceil(256) as u32);
        let mut offset = 0usize;

        while offset < basis.len() {
            let cnt = (basis.len() - offset).min(4);
            let v0 = basis[offset];
            let v1 = if cnt > 1 { basis[offset + 1] } else { v0 };
            let v2 = if cnt > 2 { basis[offset + 2] } else { v0 };
            let v3 = if cnt > 3 { basis[offset + 3] } else { v0 };
            let params = HipGemvBasis4F32Params {
                n: self.dim as u32,
                count: cnt as u32,
                beta: if offset == 0 { beta } else { 1.0 },
                _pad: 0,
                c0: coeffs[offset],
                c1: if cnt > 1 { coeffs[offset + 1] } else { 0.0 },
                c2: if cnt > 2 { coeffs[offset + 2] } else { 0.0 },
                c3: if cnt > 3 { coeffs[offset + 3] } else { 0.0 },
            };

            scratch.args.clear();
            scratch
                .args
                .push_buffer(&v0.buf)
                .push_buffer(&v1.buf)
                .push_buffer(&v2.buf)
                .push_buffer(&v3.buf)
                .push_buffer(&y.buf)
                .push_pod(&params);

            // SAFETY: All basis vectors and `y` hold `self.dim` floats; queued in-order on `flight`.
            unsafe {
                scratch
                    .flight
                    .launch(
                        &self.kernels.vec_gemv_basis4_f32,
                        grid,
                        Dim3::new_1d(256),
                        0,
                        &scratch.args,
                    )
                    .map_err(map_hip_err)?;
            }

            offset += cnt;
        }

        scratch.flight.synchronize().map_err(map_hip_err)
    }

    fn fused_cg_update_and_norm2(
        &self,
        alpha: f32,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f32, SolveError> {
        self.check_vec(p)?;
        self.check_vec(ap)?;
        self.check_vec(x)?;
        self.check_vec(r)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let params = HipVecScaleF32Params {
            n: self.dim as u32,
            alpha,
            _pad0: 0,
            _pad1: 0,
        };
        scratch.args.clear();
        scratch
            .args
            .push_buffer(&p.buf)
            .push_buffer(&ap.buf)
            .push_buffer(&x.buf)
            .push_buffer(&r.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&params);
        let bytes = num_groups * size_of::<f32>();

        // SAFETY: All vectors hold `self.dim` floats and partials hold `>= num_groups`.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_cg_update_norm2_f32,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        let mut acc = 0.0_f64;

        for &val in scratch.pin_partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc.max(0.0).sqrt() as f32)
    }
}

/// GPU-resident `FP32` diagonal Jacobi preconditioner for [`HipVectorSpace`].
pub struct HipJacobiPreconditioner {
    kernels: &'static HipVectorKernels,
    dim: usize,
    inv_diag: HipBuffer,
}

impl HipJacobiPreconditioner {
    /// Upload reciprocal diagonal weights `inv_diag` into HIP VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is unavailable, or [`HipError`] on upload error.
    pub fn from_inv_diag(inv_diag: &[f32]) -> Result<Self, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipVectorKernels::global()?;
        let _alloc_guard = hip_alloc_guard();
        let dim = inv_diag.len();
        let buf = if dim == 0 {
            ctx.alloc_device::<f32>(1)?
        } else {
            ctx.upload_device(inv_diag)?
        };

        Ok(Self {
            kernels,
            dim,
            inv_diag: buf,
        })
    }
}

impl DevicePreconditioner<f32, HipVectorSpace> for HipJacobiPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_device(
        &self,
        space: &HipVectorSpace,
        r: &HipDeviceVec,
        z: &mut HipDeviceVec,
        scratch: &mut HipVectorScratch,
    ) -> Result<(), SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;
        scratch.args.clear();
        scratch
            .args
            .push_buffer(&self.inv_diag)
            .push_buffer(&r.buf)
            .push_buffer(&z.buf)
            .push_pod(&n_u32);

        // SAFETY: `inv_diag`, `r`, `z` hold `self.dim` floats and stay live through sync.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_diag_precond_f32,
                    Dim3::new_1d(self.dim.div_ceil(256) as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)
    }

    fn apply_and_dot_device(
        &self,
        space: &HipVectorSpace,
        r: &HipDeviceVec,
        z: &mut HipDeviceVec,
        scratch: &mut HipVectorScratch,
    ) -> Result<f32, SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(0.0);
        }

        space.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let n_u32 = self.dim as u32;
        let bytes = num_groups * size_of::<f32>();

        scratch.args.clear();
        scratch
            .args
            .push_buffer(&self.inv_diag)
            .push_buffer(&r.buf)
            .push_buffer(&z.buf)
            .push_pod(&n_u32);

        // SAFETY: Single in-order HIP stream executes diagonal scaling, dot reduction, and D2H copy.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_diag_precond_f32,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
        }

        scratch.args.clear();
        scratch
            .args
            .push_buffer(&r.buf)
            .push_buffer(&z.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&n_u32);

        // SAFETY: All buffers stay live through `scratch.flight.synchronize()`.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_dot_reduce_f32,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        let mut acc = 0.0_f64;

        for &val in scratch.pin_partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc as f32)
    }
}

#[cfg(feature = "sparse")]
impl DeviceLinOp<f32, HipVectorSpace> for HipCsrMatrix {
    #[inline]
    fn nrows(&self) -> usize {
        self.n
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.n
    }

    fn apply_device(
        &self,
        space: &HipVectorSpace,
        x: &HipDeviceVec,
        y: &mut HipDeviceVec,
        accum: Accum,
        alpha: f32,
        scratch: &mut HipVectorScratch,
    ) -> Result<(), SolveError> {
        if space.dim != self.n || x.len != self.n || y.len != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (x.len, 1),
            });
        }

        if self.n == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            if accum == Accum::Replace {
                space.zero(y)?;
            }

            return Ok(());
        }

        let beta = match accum {
            Accum::Replace => 0.0,
            Accum::Add => 1.0,
        };

        // SAFETY: `self`, `x`, and `y` remain live through `scratch.flight.synchronize()`.
        unsafe {
            self.enqueue_spmv_buffers(&scratch.flight, &x.buf, &mut y.buf, alpha, beta)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)
    }

    fn apply_and_dot_device(
        &self,
        space: &HipVectorSpace,
        x: &HipDeviceVec,
        y: &mut HipDeviceVec,
        scratch: &mut HipVectorScratch,
    ) -> Result<f32, SolveError> {
        if space.dim != self.n || x.len != self.n || y.len != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (x.len, 1),
            });
        }

        if self.n == 0 {
            return Ok(0.0);
        }

        space.ensure_scratch(scratch)?;
        let num_groups = self.n.div_ceil(256);
        let n_u32 = self.n as u32;
        let bytes = num_groups * size_of::<f32>();

        // SAFETY: Single in-order stream enqueues CSR-Adaptive SpMV + wave32 dot reduction + D2H.
        unsafe {
            self.enqueue_spmv_buffers(&scratch.flight, &x.buf, &mut y.buf, 1.0, 0.0)
                .map_err(map_hip_err)?;
        }

        scratch.args.clear();
        scratch
            .args
            .push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&n_u32);

        // SAFETY: All buffers remain alive through `scratch.flight.synchronize()`.
        unsafe {
            scratch
                .flight
                .launch(
                    &space.kernels.vec_dot_reduce_f32,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        let mut acc = 0.0_f64;

        for &val in scratch.pin_partials.as_slice::<f32>(num_groups) {
            acc += f64::from(val);
        }

        Ok(acc as f32)
    }
}

// ================================================================================================
// 2. Extended-Precision Double-Single (`ds_float2`, ~48-bit) HIP Device Vector Space
// ================================================================================================

/// Device-resident ~48-bit double-single (`float2(hi, lo)`) HIP VRAM vector for
/// [`HipDsVectorSpace`].
pub struct HipDsDeviceVec {
    len: usize,
    buf: HipBuffer,
}

impl HipDsDeviceVec {
    /// Logical vector length `n`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when the vector is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the underlying [`HipBuffer`].
    #[inline]
    pub const fn buffer(&self) -> &HipBuffer {
        &self.buf
    }

    /// Mutably borrow the underlying [`HipBuffer`].
    #[inline]
    pub fn buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.buf
    }
}

/// Reusable HIP stream, `ds_float2` reduction partials, and optional [`HipGraphExec`] cache for
/// [`HipDsVectorSpace`].
pub struct HipDsVectorScratch {
    cached_graph: Option<HipGraphExec>,
    flight: HipFlight,
    dev_partials: HipBuffer,
    pin_partials: PinnedHostBuffer,
    args: HipKernelArgs,
    num_groups: usize,
    stride_elems: usize,
}

/// AMD HIP/ROCm GPU-resident ~48-bit double-single (`ds_float2`) implementation of
/// [`DeviceVectorSpace<f64>`] for RDNA 3/4 and CDNA GPUs.
pub struct HipDsVectorSpace {
    ctx: &'static HipContext,
    kernels: &'static HipVectorKernels,
    dim: usize,
    flight: HipFlight,
}

impl std::fmt::Debug for HipDsVectorSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipDsVectorSpace")
            .field("dim", &self.dim)
            .finish()
    }
}

impl HipDsVectorSpace {
    /// Construct a [`HipDsVectorSpace`] of logical dimension `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is unavailable, [`HipError::InvalidArgument`] if
    /// `dim >= u32::MAX`, or [`HipError`] on compilation or stream creation failure.
    pub fn new(dim: usize) -> Result<Self, HipError> {
        if dim >= u32::MAX as usize {
            return Err(HipError::InvalidArgument {
                message: format!("HipDsVectorSpace dimension {dim} exceeds u32::MAX"),
            });
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipVectorKernels::global()?;
        let _alloc_guard = hip_alloc_guard();
        let flight = ctx.create_flight()?;

        Ok(Self {
            ctx,
            kernels,
            dim,
            flight,
        })
    }

    #[inline]
    fn check_vec(&self, v: &HipDsDeviceVec) -> Result<(), SolveError> {
        if v.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (v.len, 1),
            });
        }

        Ok(())
    }

    fn ensure_scratch(&self, scratch: &mut HipDsVectorScratch) -> Result<(), SolveError> {
        let need_groups = self.dim.max(1).div_ceil(256);
        let need_stride = (4 * need_groups).next_multiple_of(32);
        let need_elems = (MAX_HIP_DOT4_SLOTS * need_stride).max(need_groups).max(32);

        if scratch.num_groups < need_groups
            || scratch.dev_partials.logical_bytes() < need_elems * size_of::<[f32; 2]>()
        {
            scratch.cached_graph = None;
            let _alloc_guard = hip_alloc_guard();
            scratch.dev_partials = self
                .ctx
                .alloc_device::<[f32; 2]>(need_elems)
                .map_err(map_hip_err)?;
            scratch.pin_partials = self
                .ctx
                .alloc_pinned::<[f32; 2]>(need_elems)
                .map_err(map_hip_err)?;
            scratch.num_groups = need_groups;
            scratch.stride_elems = need_stride;
        }

        Ok(())
    }

    fn sum_ds_partials(partials: &[[f32; 2]]) -> f64 {
        let mut acc = 0.0_f64;

        for &pair in partials {
            acc += ds_to_f64(pair);
        }

        acc
    }
}

impl DeviceVectorSpace<f64> for HipDsVectorSpace {
    type Vec = HipDsDeviceVec;
    type Scratch = HipDsVectorScratch;

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn alloc_zero(&self) -> Result<Self::Vec, SolveError> {
        let _alloc_guard = hip_alloc_guard();
        let mut buf = self
            .ctx
            .alloc_device::<[f32; 2]>(self.dim.max(1))
            .map_err(map_hip_err)?;

        if self.dim > 0 {
            let bytes = self.dim * size_of::<[f32; 2]>();

            // SAFETY: `buf` holds `bytes` and stays live through sync.
            unsafe {
                self.flight
                    .zero_async(&mut buf, bytes)
                    .map_err(map_hip_err)?;
            }

            self.flight.synchronize().map_err(map_hip_err)?;
        }

        Ok(HipDsDeviceVec { len: self.dim, buf })
    }

    fn alloc_scratch(&self) -> Result<Self::Scratch, SolveError> {
        let _alloc_guard = hip_alloc_guard();
        let flight = self.ctx.create_flight().map_err(map_hip_err)?;
        let num_groups = self.dim.max(1).div_ceil(256);
        let stride_elems = (4 * num_groups).next_multiple_of(32);
        let total_elems = (MAX_HIP_DOT4_SLOTS * stride_elems).max(num_groups).max(32);
        let dev_partials = self
            .ctx
            .alloc_device::<[f32; 2]>(total_elems)
            .map_err(map_hip_err)?;
        let pin_partials = self
            .ctx
            .alloc_pinned::<[f32; 2]>(total_elems)
            .map_err(map_hip_err)?;

        Ok(HipDsVectorScratch {
            cached_graph: None,
            flight,
            dev_partials,
            pin_partials,
            args: HipKernelArgs::with_capacity(8),
            num_groups,
            stride_elems,
        })
    }

    fn upload(&self, src: &[f64], dst: &mut Self::Vec) -> Result<(), SolveError> {
        if src.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (src.len(), 1),
            });
        }

        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let _alloc_guard = hip_alloc_guard();
        let mut pin = self
            .ctx
            .alloc_pinned::<[f32; 2]>(self.dim)
            .map_err(map_hip_err)?;
        let dst_pin = pin.as_mut_slice::<[f32; 2]>(self.dim);

        for (d, &s) in dst_pin.iter_mut().zip(src.iter()) {
            *d = f64_to_ds(s);
        }

        let bytes = self.dim * size_of::<[f32; 2]>();

        // SAFETY: `pin` and `dst.buf` hold `bytes` and stay live through sync.
        unsafe {
            self.flight
                .upload_async(&pin, &mut dst.buf, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn download(&self, src: &Self::Vec, dst: &mut [f64]) -> Result<(), SolveError> {
        self.check_vec(src)?;

        if dst.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (dst.len(), 1),
            });
        }

        if self.dim == 0 {
            return Ok(());
        }

        let _alloc_guard = hip_alloc_guard();
        let mut pin = self
            .ctx
            .alloc_pinned::<[f32; 2]>(self.dim)
            .map_err(map_hip_err)?;
        let bytes = self.dim * size_of::<[f32; 2]>();

        // SAFETY: `src.buf` and `pin` hold `bytes` and stay live through sync.
        unsafe {
            self.flight
                .download_async(&src.buf, &mut pin, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)?;

        for (d, &pair) in dst
            .iter_mut()
            .zip(pin.as_slice::<[f32; 2]>(self.dim).iter())
        {
            *d = ds_to_f64(pair);
        }

        Ok(())
    }

    fn zero(&self, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let bytes = self.dim * size_of::<[f32; 2]>();

        // SAFETY: `dst.buf` holds `bytes` and stays live through sync.
        unsafe {
            self.flight
                .zero_async(&mut dst.buf, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn copy(&self, src: &Self::Vec, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(src)?;
        self.check_vec(dst)?;

        if self.dim == 0 {
            return Ok(());
        }

        let bytes = self.dim * size_of::<[f32; 2]>();

        // SAFETY: `src.buf` and `dst.buf` hold `bytes` and stay live through sync.
        unsafe {
            self.flight
                .copy_device_async(&src.buf, &mut dst.buf, bytes)
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn scale(&self, alpha: f64, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_vec(y)?;

        if self.dim == 0 || alpha == 1.0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.zero(y);
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let params = HipVecScaleDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
        };
        let mut args = HipKernelArgs::with_capacity(2);
        args.push_buffer(&y.buf).push_pod(&params);

        // SAFETY: `y.buf` holds `self.dim` `float2` pairs and stays live through sync.
        unsafe {
            self.flight
                .launch(
                    &self.kernels.vec_scale_ds,
                    Dim3::new_1d(self.dim.div_ceil(256) as u32),
                    Dim3::new_1d(256),
                    0,
                    &args,
                )
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn axpy(&self, alpha: f64, x: &Self::Vec, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.axpby(alpha, x, 1.0, y)
    }

    fn axpby(
        &self,
        alpha: f64,
        x: &Self::Vec,
        beta: f64,
        y: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            return self.scale(beta, y);
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let [beta_hi, beta_lo] = f64_to_ds(beta);
        let params = HipVecAxpbyDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
            beta_hi,
            beta_lo,
            _pad2: 0,
            _pad3: 0,
        };
        let mut args = HipKernelArgs::with_capacity(3);
        args.push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_pod(&params);

        // SAFETY: `x` and `y` hold `self.dim` `float2` pairs and stay live through sync.
        unsafe {
            self.flight
                .launch(
                    &self.kernels.vec_axpby_ds,
                    Dim3::new_1d(self.dim.div_ceil(256) as u32),
                    Dim3::new_1d(256),
                    0,
                    &args,
                )
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn axpbypcz(
        &self,
        alpha: f64,
        x: &Self::Vec,
        beta: f64,
        y: &Self::Vec,
        gamma: f64,
        z: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;
        self.check_vec(z)?;

        if self.dim == 0 {
            return Ok(());
        }

        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let [beta_hi, beta_lo] = f64_to_ds(beta);
        let [gamma_hi, gamma_lo] = f64_to_ds(gamma);
        let params = HipVecAxpbypczDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
            beta_hi,
            beta_lo,
            gamma_hi,
            gamma_lo,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_buffer(&z.buf)
            .push_pod(&params);

        // SAFETY: `x`, `y`, `z` hold `self.dim` `float2` pairs and stay live through sync.
        unsafe {
            self.flight
                .launch(
                    &self.kernels.vec_axpbypcz_ds,
                    Dim3::new_1d(self.dim.div_ceil(256) as u32),
                    Dim3::new_1d(256),
                    0,
                    &args,
                )
                .map_err(map_hip_err)?;
        }

        self.flight.synchronize().map_err(map_hip_err)
    }

    fn dot(
        &self,
        x: &Self::Vec,
        y: &Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f64, SolveError> {
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let n_u32 = self.dim as u32;
        let bytes = num_groups * size_of::<[f32; 2]>();

        scratch.args.clear();
        scratch
            .args
            .push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&n_u32);

        // SAFETY: `x`/`y` hold `self.dim` `float2` pairs; partials hold `>= num_groups`.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_dot_reduce_ds,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        Ok(Self::sum_ds_partials(
            scratch.pin_partials.as_slice::<[f32; 2]>(num_groups),
        ))
    }

    fn dot_many(
        &self,
        basis: &[&Self::Vec],
        y: &Self::Vec,
        out: &mut [f64],
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if out.len() != basis.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (out.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if basis.is_empty() {
            return Ok(());
        }

        if self.dim == 0 {
            out.fill(0.0);
            return Ok(());
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let stride_elems = scratch.stride_elems;
        let mut offset = 0usize;

        while offset < basis.len() {
            let batch_vecs = (basis.len() - offset).min(MAX_HIP_DOT4_SLOTS * 4);
            let num_passes = batch_vecs.div_ceil(4);

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let v0 = basis[base];
                let v1 = if cnt > 1 { basis[base + 1] } else { v0 };
                let v2 = if cnt > 2 { basis[base + 2] } else { v0 };
                let v3 = if cnt > 3 { basis[base + 3] } else { v0 };
                let byte_offset = p * stride_elems * size_of::<[f32; 2]>();
                let params = HipDotManyParams {
                    n: self.dim as u32,
                    count: cnt as u32,
                    num_groups: num_groups as u32,
                    _pad: 0,
                };

                scratch.args.clear();
                scratch
                    .args
                    .push_buffer(&v0.buf)
                    .push_buffer(&v1.buf)
                    .push_buffer(&v2.buf)
                    .push_buffer(&v3.buf)
                    .push_buffer(&y.buf)
                    .push_buffer_offset(&scratch.dev_partials, byte_offset)
                    .map_err(map_hip_err)?
                    .push_pod(&params);

                // SAFETY: All inputs hold `self.dim` `float2` pairs; pass `p` writes a disjoint slice.
                unsafe {
                    scratch
                        .flight
                        .launch(
                            &self.kernels.vec_dot_many4_reduce_ds,
                            Dim3::new_1d(num_groups as u32),
                            Dim3::new_1d(256),
                            0,
                            &scratch.args,
                        )
                        .map_err(map_hip_err)?;
                }
            }

            let total_elems = num_passes * stride_elems;
            let bytes = total_elems * size_of::<[f32; 2]>();

            // SAFETY: Buffers hold `>= total_elems` pairs and stay live through sync.
            unsafe {
                scratch
                    .flight
                    .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                    .map_err(map_hip_err)?;
            }

            scratch.flight.synchronize().map_err(map_hip_err)?;
            let partials = scratch.pin_partials.as_slice::<[f32; 2]>(total_elems);

            for p in 0..num_passes {
                let base = offset + p * 4;
                let cnt = (basis.len() - base).min(4);
                let region = &partials[p * stride_elems..];

                for slot in 0..cnt {
                    out[base + slot] =
                        Self::sum_ds_partials(&region[slot * num_groups..(slot + 1) * num_groups]);
                }
            }

            offset += batch_vecs;
        }

        Ok(())
    }

    fn norm2(&self, x: &Self::Vec, scratch: &mut Self::Scratch) -> Result<f64, SolveError> {
        self.check_vec(x)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let n_u32 = self.dim as u32;
        let bytes = num_groups * size_of::<[f32; 2]>();

        scratch.args.clear();
        scratch
            .args
            .push_buffer(&x.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&n_u32);

        // SAFETY: `x` holds `self.dim` `float2` pairs; partials hold `>= num_groups`.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_norm2_reduce_ds,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        let sum = Self::sum_ds_partials(scratch.pin_partials.as_slice::<[f32; 2]>(num_groups));
        Ok(sum.max(0.0).sqrt())
    }

    fn gemv_basis(
        &self,
        basis: &[&Self::Vec],
        coeffs: &[f64],
        beta: f64,
        y: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if basis.len() != coeffs.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (coeffs.len(), 1),
            });
        }

        self.check_vec(y)?;

        for &v in basis {
            self.check_vec(v)?;
        }

        if self.dim == 0 {
            return Ok(());
        }

        if basis.is_empty() {
            return self.scale(beta, y);
        }

        let grid = Dim3::new_1d(self.dim.div_ceil(256) as u32);
        let mut offset = 0usize;

        while offset < basis.len() {
            let cnt = (basis.len() - offset).min(4);
            let v0 = basis[offset];
            let v1 = if cnt > 1 { basis[offset + 1] } else { v0 };
            let v2 = if cnt > 2 { basis[offset + 2] } else { v0 };
            let v3 = if cnt > 3 { basis[offset + 3] } else { v0 };
            let [beta_hi, beta_lo] = if offset == 0 {
                f64_to_ds(beta)
            } else {
                [1.0, 0.0]
            };
            let [c0_hi, c0_lo] = f64_to_ds(coeffs[offset]);
            let [c1_hi, c1_lo] = if cnt > 1 {
                f64_to_ds(coeffs[offset + 1])
            } else {
                [0.0, 0.0]
            };
            let [c2_hi, c2_lo] = if cnt > 2 {
                f64_to_ds(coeffs[offset + 2])
            } else {
                [0.0, 0.0]
            };
            let [c3_hi, c3_lo] = if cnt > 3 {
                f64_to_ds(coeffs[offset + 3])
            } else {
                [0.0, 0.0]
            };

            let params = HipGemvBasis4DsParams {
                n: self.dim as u32,
                count: cnt as u32,
                beta_hi,
                beta_lo,
                c0_hi,
                c0_lo,
                c1_hi,
                c1_lo,
                c2_hi,
                c2_lo,
                c3_hi,
                c3_lo,
            };

            scratch.args.clear();
            scratch
                .args
                .push_buffer(&v0.buf)
                .push_buffer(&v1.buf)
                .push_buffer(&v2.buf)
                .push_buffer(&v3.buf)
                .push_buffer(&y.buf)
                .push_pod(&params);

            // SAFETY: All basis vectors and `y` hold `self.dim` `float2` pairs; in-order stream.
            unsafe {
                scratch
                    .flight
                    .launch(
                        &self.kernels.vec_gemv_basis4_ds,
                        grid,
                        Dim3::new_1d(256),
                        0,
                        &scratch.args,
                    )
                    .map_err(map_hip_err)?;
            }

            offset += cnt;
        }

        scratch.flight.synchronize().map_err(map_hip_err)
    }

    fn fused_cg_update_and_norm2(
        &self,
        alpha: f64,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<f64, SolveError> {
        self.check_vec(p)?;
        self.check_vec(ap)?;
        self.check_vec(x)?;
        self.check_vec(r)?;

        if self.dim == 0 {
            return Ok(0.0);
        }

        self.ensure_scratch(scratch)?;
        let num_groups = self.dim.div_ceil(256);
        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let params = HipVecScaleDsParams {
            n: self.dim as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
        };
        let bytes = num_groups * size_of::<[f32; 2]>();

        scratch.args.clear();
        scratch
            .args
            .push_buffer(&p.buf)
            .push_buffer(&ap.buf)
            .push_buffer(&x.buf)
            .push_buffer(&r.buf)
            .push_buffer(&scratch.dev_partials)
            .push_pod(&params);

        // SAFETY: All vectors hold `self.dim` `float2` pairs and partials hold `>= num_groups`.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_cg_update_norm2_ds,
                    Dim3::new_1d(num_groups as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
            scratch
                .flight
                .download_async(&scratch.dev_partials, &mut scratch.pin_partials, bytes)
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)?;
        let sum = Self::sum_ds_partials(scratch.pin_partials.as_slice::<[f32; 2]>(num_groups));
        Ok(sum.max(0.0).sqrt())
    }
}

/// GPU-resident ~48-bit double-single (`ds_float2`) HIP CSR matrix for [`HipDsVectorSpace`].
pub struct HipDsCsrMatrix {
    kernels: &'static HipVectorKernels,
    nrows: usize,
    ncols: usize,
    row_ptr: HipBuffer,
    col_idx: HipBuffer,
    values: HipBuffer,
}

impl HipDsCsrMatrix {
    /// Validate and upload an `nrows x ncols` `f64` CSR matrix into HIP VRAM as `ds_float2`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if the CSR structure is malformed,
    /// [`HipError::Unavailable`] if HIP is unavailable, or [`HipError`] on upload failure.
    pub fn from_raw_csr(
        nrows: usize,
        ncols: usize,
        row_ptr_src: &[u32],
        col_idx_src: &[u32],
        values_src: &[f64],
    ) -> Result<Self, HipError> {
        validate_rect_csr_u32(nrows, ncols, row_ptr_src, col_idx_src, values_src.len())?;

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipVectorKernels::global()?;
        let _alloc_guard = hip_alloc_guard();

        let row_ptr = ctx.upload_device(row_ptr_src)?;
        let col_idx = if col_idx_src.is_empty() {
            ctx.alloc_device::<u32>(1)?
        } else {
            ctx.upload_device(col_idx_src)?
        };
        let ds_vals: Vec<[f32; 2]> = values_src.iter().map(|&v| f64_to_ds(v)).collect();
        let values = if ds_vals.is_empty() {
            ctx.alloc_device::<[f32; 2]>(1)?
        } else {
            ctx.upload_device(&ds_vals)?
        };

        Ok(Self {
            kernels,
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }
}

impl DeviceLinOp<f64, HipDsVectorSpace> for HipDsCsrMatrix {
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
        space: &HipDsVectorSpace,
        x: &HipDsDeviceVec,
        y: &mut HipDsDeviceVec,
        accum: Accum,
        alpha: f64,
        scratch: &mut HipDsVectorScratch,
    ) -> Result<(), SolveError> {
        if x.len != self.ncols || y.len != self.nrows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: (y.len, x.len),
            });
        }

        if self.nrows == 0 {
            return Ok(());
        }

        if alpha == 0.0 {
            if accum == Accum::Replace && space.dim == self.nrows {
                space.zero(y)?;
            }

            return Ok(());
        }

        let beta = match accum {
            Accum::Replace => 0.0,
            Accum::Add => 1.0,
        };
        let [alpha_hi, alpha_lo] = f64_to_ds(alpha);
        let [beta_hi, beta_lo] = f64_to_ds(beta);
        let params = HipCsrSpmvDsParams {
            n: self.nrows as u32,
            _pad: 0,
            alpha_hi,
            alpha_lo,
            beta_hi,
            beta_lo,
            _pad2: 0,
            _pad3: 0,
        };

        scratch.args.clear();
        scratch
            .args
            .push_buffer(&self.row_ptr)
            .push_buffer(&self.col_idx)
            .push_buffer(&self.values)
            .push_buffer(&x.buf)
            .push_buffer(&y.buf)
            .push_pod(&params);

        // SAFETY: CSR indices were validated on upload; `x` and `y` live through sync.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.csr_spmv_ds,
                    Dim3::new_1d(self.nrows.div_ceil(256) as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)
    }

    fn apply_trans_device(
        &self,
        space: &HipDsVectorSpace,
        trans: ConjTrans,
        x: &HipDsDeviceVec,
        y: &mut HipDsDeviceVec,
        accum: Accum,
        alpha: f64,
        scratch: &mut HipDsVectorScratch,
    ) -> Result<(), SolveError> {
        match trans {
            ConjTrans::NoTrans => self.apply_device(space, x, y, accum, alpha, scratch),
            ConjTrans::Trans | ConjTrans::ConjTrans => Err(SolveError::UnsupportedOperation),
        }
    }
}

/// GPU-resident ~48-bit double-single (`ds_float2`) diagonal Jacobi preconditioner for
/// [`HipDsVectorSpace`].
pub struct HipDsJacobiPreconditioner {
    kernels: &'static HipVectorKernels,
    dim: usize,
    inv_diag: HipBuffer,
}

impl HipDsJacobiPreconditioner {
    /// Upload reciprocal diagonal weights `inv_diag` into HIP VRAM as `ds_float2`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is unavailable, or [`HipError`] on upload failure.
    pub fn from_inv_diag(inv_diag: &[f64]) -> Result<Self, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipVectorKernels::global()?;
        let _alloc_guard = hip_alloc_guard();
        let dim = inv_diag.len();
        let ds_vals: Vec<[f32; 2]> = inv_diag.iter().map(|&v| f64_to_ds(v)).collect();
        let buf = if dim == 0 {
            ctx.alloc_device::<[f32; 2]>(1)?
        } else {
            ctx.upload_device(&ds_vals)?
        };

        Ok(Self {
            kernels,
            dim,
            inv_diag: buf,
        })
    }
}

impl DevicePreconditioner<f64, HipDsVectorSpace> for HipDsJacobiPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_device(
        &self,
        space: &HipDsVectorSpace,
        r: &HipDsDeviceVec,
        z: &mut HipDsDeviceVec,
        scratch: &mut HipDsVectorScratch,
    ) -> Result<(), SolveError> {
        if space.dim != self.dim || r.len != self.dim || z.len != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (r.len, 1),
            });
        }

        if self.dim == 0 {
            return Ok(());
        }

        let n_u32 = self.dim as u32;
        scratch.args.clear();
        scratch
            .args
            .push_buffer(&self.inv_diag)
            .push_buffer(&r.buf)
            .push_buffer(&z.buf)
            .push_pod(&n_u32);

        // SAFETY: `inv_diag`, `r`, `z` hold `self.dim` `float2` pairs and stay live through sync.
        unsafe {
            scratch
                .flight
                .launch(
                    &self.kernels.vec_diag_precond_ds,
                    Dim3::new_1d(self.dim.div_ceil(256) as u32),
                    Dim3::new_1d(256),
                    0,
                    &scratch.args,
                )
                .map_err(map_hip_err)?;
        }

        scratch.flight.synchronize().map_err(map_hip_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_device_algebra_handles_missing_gpu_cleanly() {
        if HipContext::global().is_some() {
            return;
        }

        assert!(matches!(
            HipVectorSpace::new(64),
            Err(HipError::Unavailable)
        ));
        assert!(matches!(
            HipDsVectorSpace::new(64),
            Err(HipError::Unavailable)
        ));
        assert!(matches!(
            HipJacobiPreconditioner::from_inv_diag(&[1.0_f32; 4]),
            Err(HipError::Unavailable)
        ));
        assert!(matches!(
            HipDsCsrMatrix::from_raw_csr(2, 2, &[0, 1, 2], &[0, 1], &[1.0, 2.0]),
            Err(HipError::Unavailable)
        ));
    }
}
