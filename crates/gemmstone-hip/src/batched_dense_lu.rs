//! Batched dense partial-pivoted LU factorization and solve ([`HipBatchedDenseLu`]) for real
//! (`f64`) and complex (`Complex64`) systems on AMD HIP GPUs (`Fp32`, ~48-bit `DoubleSingle`,
//! or native `Fp64`), overlapped with Zen 5 `FP64` iterative-refinement polish via double-buffered
//! [`cauldrun_hip::HipFlight`] pinned-host pipelining and transparent CPU fallback when HIP is
//! unavailable or `CAULDRUN_DISABLE_HIP=1`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipCompileOptions, HipContext, HipError, HipKernelArgs,
    HipPipeline, HipPod, c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds, hip_disabled_by_env,
};
use gemmstone_core::{Complex64, SolveError};

use crate::kernels::HipGpuPrecision;

/// Chunk size for double-buffered `HipFlight` GPU/CPU overlap (keeps each dispatch `< 50 ms`).
const DEFAULT_CHUNK_SIZE: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedDenseLuParams {
    n: u32,
    batch_size: u32,
    min_pivot_f32: f32,
    _pad: u32,
    min_pivot_f64: f64,
}

// SAFETY: `BatchedDenseLuParams` is `#[repr(C)]` of `u32`/`f32`/`f64` with explicit alignment.
unsafe impl HipPod for BatchedDenseLuParams {}

const DENSE_LU_PARAMS_HIP: &str = r#"
struct BatchedDenseLuParams {
    unsigned int n;
    unsigned int batch_size;
    float min_pivot_f32;
    unsigned int _pad;
    double min_pivot_f64;
};
"#;

const DENSE_LU_FAST_HIP: &str = r#"
// Row-major `A[b * n * n + r * n + c]` and `rhs[b * n + r]`, partial pivoting in place.
extern "C" __global__ void batched_dense_lu_real_f32(
    float* mat,
    float* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    float* a = mat + (unsigned long long)b * n * n;
    float* x = rhs + (unsigned long long)b * n;
    unsigned int* piv = piv_out + (unsigned long long)b * n;

    for (unsigned int i = 0u; i < n; ++i) { piv[i] = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = fabsf(a[k * n + k]);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = fabsf(a[r * n + k]);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) {
            status_out[b] = 0u;
            return;
        }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float tmp = a[k * n + c];
                a[k * n + c] = a[p_row * n + c];
                a[p_row * n + c] = tmp;
            }
            float tx = x[k]; x[k] = x[p_row]; x[p_row] = tx;
            unsigned int tp = piv[k]; piv[k] = piv[p_row]; piv[p_row] = tp;
        }
        float inv_p = 1.0f / a[k * n + k];
        for (unsigned int r = k + 1u; r < n; ++r) {
            float mult = a[r * n + k] * inv_p;
            a[r * n + k] = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                a[r * n + c] = fmaf(-mult, a[k * n + c], a[r * n + c]);
            }
            x[r] = fmaf(-mult, x[k], x[r]);
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float sum = x[ku];
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = fmaf(-a[ku * n + c], x[c], sum);
        }
        float d = a[ku * n + ku];
        if (!isfinite(d) || fabsf(d) <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        x[ku] = sum / d;
    }
    status_out[b] = 1u;
}

extern "C" __global__ void batched_dense_lu_real_f64(
    double* mat,
    double* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    double* a = mat + (unsigned long long)b * n * n;
    double* x = rhs + (unsigned long long)b * n;
    unsigned int* piv = piv_out + (unsigned long long)b * n;

    for (unsigned int i = 0u; i < n; ++i) { piv[i] = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        double max_v = fabs(a[k * n + k]);
        for (unsigned int r = k + 1u; r < n; ++r) {
            double v = fabs(a[r * n + k]);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f64) {
            status_out[b] = 0u;
            return;
        }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                double tmp = a[k * n + c];
                a[k * n + c] = a[p_row * n + c];
                a[p_row * n + c] = tmp;
            }
            double tx = x[k]; x[k] = x[p_row]; x[p_row] = tx;
            unsigned int tp = piv[k]; piv[k] = piv[p_row]; piv[p_row] = tp;
        }
        double inv_p = 1.0 / a[k * n + k];
        for (unsigned int r = k + 1u; r < n; ++r) {
            double mult = a[r * n + k] * inv_p;
            a[r * n + k] = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                a[r * n + c] = fma(-mult, a[k * n + c], a[r * n + c]);
            }
            x[r] = fma(-mult, x[k], x[r]);
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        double sum = x[ku];
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = fma(-a[ku * n + c], x[c], sum);
        }
        double d = a[ku * n + ku];
        if (!isfinite(d) || fabs(d) <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        x[ku] = sum / d;
    }
    status_out[b] = 1u;
}

__device__ __forceinline__ float2 c32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 c32_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ float2 c32_div(float2 a, float2 b) {
    float ab = fabsf(b.x);
    float bb = fabsf(b.y);
    if (ab >= bb) {
        float r = b.y / b.x;
        float den = fmaf(b.y, r, b.x);
        return make_float2(fmaf(a.y, r, a.x) / den, fmaf(-a.x, r, a.y) / den);
    } else {
        float r = b.x / b.y;
        float den = fmaf(b.x, r, b.y);
        return make_float2(fmaf(a.x, r, a.y) / den, fmaf(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void batched_dense_lu_cplx_f32(
    float2* mat,
    float2* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    float2* a = mat + (unsigned long long)b * n * n;
    float2* x = rhs + (unsigned long long)b * n;
    unsigned int* piv = piv_out + (unsigned long long)b * n;
    for (unsigned int i = 0u; i < n; ++i) { piv[i] = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = hypotf(a[k * n + k].x, a[k * n + k].y);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = hypotf(a[r * n + k].x, a[r * n + k].y);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float2 tmp = a[k * n + c];
                a[k * n + c] = a[p_row * n + c];
                a[p_row * n + c] = tmp;
            }
            float2 tx = x[k]; x[k] = x[p_row]; x[p_row] = tx;
            unsigned int tp = piv[k]; piv[k] = piv[p_row]; piv[p_row] = tp;
        }
        float2 pv = a[k * n + k];
        for (unsigned int r = k + 1u; r < n; ++r) {
            float2 mult = c32_div(a[r * n + k], pv);
            a[r * n + k] = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                a[r * n + c] = c32_sub(a[r * n + c], c32_mul(mult, a[k * n + c]));
            }
            x[r] = c32_sub(x[r], c32_mul(mult, x[k]));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float2 sum = x[ku];
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = c32_sub(sum, c32_mul(a[ku * n + c], x[c]));
        }
        float2 d = a[ku * n + ku];
        float dm = hypotf(d.x, d.y);
        if (!isfinite(dm) || dm <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        x[ku] = c32_div(sum, d);
    }
    status_out[b] = 1u;
}

__device__ __forceinline__ double2 c64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 c64_sub(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ double2 c64_div(double2 a, double2 b) {
    double ab = fabs(b.x);
    double bb = fabs(b.y);
    if (ab >= bb) {
        double r = b.y / b.x;
        double den = fma(b.y, r, b.x);
        return make_double2(fma(a.y, r, a.x) / den, fma(-a.x, r, a.y) / den);
    } else {
        double r = b.x / b.y;
        double den = fma(b.x, r, b.y);
        return make_double2(fma(a.x, r, a.y) / den, fma(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void batched_dense_lu_cplx_f64(
    double2* mat,
    double2* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    double2* a = mat + (unsigned long long)b * n * n;
    double2* x = rhs + (unsigned long long)b * n;
    unsigned int* piv = piv_out + (unsigned long long)b * n;
    for (unsigned int i = 0u; i < n; ++i) { piv[i] = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        double max_v = hypot(a[k * n + k].x, a[k * n + k].y);
        for (unsigned int r = k + 1u; r < n; ++r) {
            double v = hypot(a[r * n + k].x, a[r * n + k].y);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                double2 tmp = a[k * n + c];
                a[k * n + c] = a[p_row * n + c];
                a[p_row * n + c] = tmp;
            }
            double2 tx = x[k]; x[k] = x[p_row]; x[p_row] = tx;
            unsigned int tp = piv[k]; piv[k] = piv[p_row]; piv[p_row] = tp;
        }
        double2 pv = a[k * n + k];
        for (unsigned int r = k + 1u; r < n; ++r) {
            double2 mult = c64_div(a[r * n + k], pv);
            a[r * n + k] = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                a[r * n + c] = c64_sub(a[r * n + c], c64_mul(mult, a[k * n + c]));
            }
            x[r] = c64_sub(x[r], c64_mul(mult, x[k]));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        double2 sum = x[ku];
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = c64_sub(sum, c64_mul(a[ku * n + c], x[c]));
        }
        double2 d = a[ku * n + ku];
        double dm = hypot(d.x, d.y);
        if (!isfinite(dm) || dm <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        x[ku] = c64_div(sum, d);
    }
    status_out[b] = 1u;
}
"#;

const DENSE_LU_DS_BODY_HIP: &str = r#"
extern "C" __global__ void batched_dense_lu_real_ds(
    float2* mat,
    float2* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    float2* a = mat + (unsigned long long)b * n * n;
    float2* x = rhs + (unsigned long long)b * n;
    unsigned int* piv = piv_out + (unsigned long long)b * n;
    for (unsigned int i = 0u; i < n; ++i) { piv[i] = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = fabsf(a[k * n + k].x);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = fabsf(a[r * n + k].x);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float2 tmp = a[k * n + c];
                a[k * n + c] = a[p_row * n + c];
                a[p_row * n + c] = tmp;
            }
            float2 tx = x[k]; x[k] = x[p_row]; x[p_row] = tx;
            unsigned int tp = piv[k]; piv[k] = piv[p_row]; piv[p_row] = tp;
        }
        float2 inv_p = ds_div(ds_make(1.0f, 0.0f), a[k * n + k]);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float2 mult = ds_mul(a[r * n + k], inv_p);
            a[r * n + k] = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                a[r * n + c] = ds_sub(a[r * n + c], ds_mul(mult, a[k * n + c]));
            }
            x[r] = ds_sub(x[r], ds_mul(mult, x[k]));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float2 sum = x[ku];
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = ds_sub(sum, ds_mul(a[ku * n + c], x[c]));
        }
        float2 d = a[ku * n + ku];
        if (!isfinite(d.x) || fabsf(d.x) <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        x[ku] = ds_div(sum, d);
    }
    status_out[b] = 1u;
}

__device__ __forceinline__ ds_complex f4_to_dsc(float4 v) {
    return dsc_make(ds_make(v.x, v.y), ds_make(v.z, v.w));
}
__device__ __forceinline__ float4 dsc_to_f4(ds_complex z) {
    return make_float4(z.re.x, z.re.y, z.im.x, z.im.y);
}

extern "C" __global__ void batched_dense_lu_cplx_ds(
    float4* mat,
    float4* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    float4* a = mat + (unsigned long long)b * n * n;
    float4* x = rhs + (unsigned long long)b * n;
    unsigned int* piv = piv_out + (unsigned long long)b * n;
    for (unsigned int i = 0u; i < n; ++i) { piv[i] = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = hypotf(a[k * n + k].x, a[k * n + k].z);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = hypotf(a[r * n + k].x, a[r * n + k].z);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float4 tmp = a[k * n + c];
                a[k * n + c] = a[p_row * n + c];
                a[p_row * n + c] = tmp;
            }
            float4 tx = x[k]; x[k] = x[p_row]; x[p_row] = tx;
            unsigned int tp = piv[k]; piv[k] = piv[p_row]; piv[p_row] = tp;
        }
        ds_complex pv = f4_to_dsc(a[k * n + k]);
        for (unsigned int r = k + 1u; r < n; ++r) {
            ds_complex mult = dsc_div(f4_to_dsc(a[r * n + k]), pv);
            a[r * n + k] = dsc_to_f4(mult);
            for (unsigned int c = k + 1u; c < n; ++c) {
                ds_complex cur = f4_to_dsc(a[r * n + c]);
                ds_complex upd = dsc_sub(cur, dsc_mul(mult, f4_to_dsc(a[k * n + c])));
                a[r * n + c] = dsc_to_f4(upd);
            }
            ds_complex xr = dsc_sub(f4_to_dsc(x[r]), dsc_mul(mult, f4_to_dsc(x[k])));
            x[r] = dsc_to_f4(xr);
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        ds_complex sum = f4_to_dsc(x[ku]);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = dsc_sub(sum, dsc_mul(f4_to_dsc(a[ku * n + c]), f4_to_dsc(x[c])));
        }
        ds_complex d = f4_to_dsc(a[ku * n + ku]);
        float dm = hypotf(d.re.x, d.im.x);
        if (!isfinite(dm) || dm <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        x[ku] = dsc_to_f4(dsc_div(sum, d));
    }
    status_out[b] = 1u;
}
"#;

struct DenseLuPipelines {
    real_f32: Arc<HipPipeline>,
    real_f64: Arc<HipPipeline>,
    cplx_f32: Arc<HipPipeline>,
    cplx_f64: Arc<HipPipeline>,
    real_ds: Arc<HipPipeline>,
    cplx_ds: Arc<HipPipeline>,
}

static DENSE_LU_PIPES: OnceLock<Result<DenseLuPipelines, HipError>> = OnceLock::new();

fn dense_lu_pipelines(ctx: &HipContext) -> Result<&'static DenseLuPipelines, HipError> {
    let res = DENSE_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{DENSE_LU_PARAMS_HIP}\n{DENSE_LU_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_dense_lu_fast_v1",
                &fast_src,
                &[
                    "batched_dense_lu_real_f32",
                    "batched_dense_lu_real_f64",
                    "batched_dense_lu_cplx_f32",
                    "batched_dense_lu_cplx_f64",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        let ds_src =
            format!("{DS_FLOAT2_HIP_HEADER}\n{DENSE_LU_PARAMS_HIP}\n{DENSE_LU_DS_BODY_HIP}");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_dense_lu_ds_v1",
                &ds_src,
                &["batched_dense_lu_real_ds", "batched_dense_lu_cplx_ds"],
                &HipCompileOptions::strict_ieee(),
            )?
            .into_iter();
        Ok(DenseLuPipelines {
            real_f32: fast_it.next().expect("real_f32"),
            real_f64: fast_it.next().expect("real_f64"),
            cplx_f32: fast_it.next().expect("cplx_f32"),
            cplx_f64: fast_it.next().expect("cplx_f64"),
            real_ds: ds_it.next().expect("real_ds"),
            cplx_ds: ds_it.next().expect("cplx_ds"),
        })
    });
    res.as_ref().map_err(Clone::clone)
}

/// Summary report returned by [`HipBatchedDenseLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipBatchedDenseLuReport {
    /// Number of systems solved successfully (`ok_lanes[i] == true`).
    pub solved: usize,
    /// Number of systems that ran Zen 5 `FP64` iterative-refinement polish.
    pub polished: usize,
    /// Maximum componentwise backward error across all solved systems.
    pub max_backward_error: f64,
    /// `true` if GPU factorization ran on AMD HIP; `false` on CPU fallback.
    pub used_hip: bool,
    /// Resolved numeric precision executed on the GPU (or `Fp64` on CPU fallback).
    pub precision: HipGpuPrecision,
    /// Cumulative GPU elapsed milliseconds across flights, if measured.
    pub gpu_ms: Option<f32>,
}

/// Batched dense partial-pivoted LU solver (`A_i x_i = b_i`, row-major `n x n`) executing on
/// AMD HIP GPU (`Fp32`, `DoubleSingle`, or `Fp64`) overlapped with Zen 5 `FP64` iterative-refinement
/// polish across double-buffered [`cauldrun_hip::HipFlight`] chunks.
pub struct HipBatchedDenseLu {
    precision: HipGpuPrecision,
    chunk_size: usize,
    polish_steps: usize,
    min_pivot: f64,
}

impl Default for HipBatchedDenseLu {
    fn default() -> Self {
        Self::new(HipGpuPrecision::Auto)
    }
}

impl std::fmt::Debug for HipBatchedDenseLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedDenseLu")
            .field("precision", &self.precision)
            .field("chunk_size", &self.chunk_size)
            .field("polish_steps", &self.polish_steps)
            .finish()
    }
}

impl HipBatchedDenseLu {
    /// Create a batched dense LU solver with the given GPU [`HipGpuPrecision`], chunk size `64`,
    /// and `3` Zen 5 `FP64` iterative-refinement polish steps.
    #[must_use]
    pub const fn new(precision: HipGpuPrecision) -> Self {
        Self {
            precision,
            chunk_size: DEFAULT_CHUNK_SIZE,
            polish_steps: 3,
            min_pivot: 1e-18,
        }
    }

    /// Set the double-buffered overlap chunk size (`>= 1`).
    #[must_use]
    pub const fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = if chunk_size == 0 { 1 } else { chunk_size };
        self
    }

    /// Set the maximum Zen 5 `FP64` iterative-refinement polish steps (`0` disables polish).
    #[must_use]
    pub const fn with_polish_steps(mut self, steps: usize) -> Self {
        self.polish_steps = steps;
        self
    }

    /// Set minimum pivot magnitude threshold.
    #[must_use]
    pub const fn with_min_pivot(mut self, min_pivot: f64) -> Self {
        self.min_pivot = min_pivot;
        self
    }

    /// Return `true` when an AMD HIP GPU is active and not disabled via `CAULDRUN_DISABLE_HIP=1`.
    #[must_use]
    pub fn is_hip_available() -> bool {
        !hip_disabled_by_env() && HipContext::is_available()
    }

    /// Solve `batch` dense real `n x n` linear systems `A_b x_b = rhs_b` (each `A_b` row-major
    /// `n * n` contiguous inside `matrices`, each `rhs_b` length `n` inside `rhs_out`, overwritten
    /// in place with `x_b`).
    ///
    /// Uses double-buffered `HipFlight` pipelining so Zen 5 `FP64` iterative-refinement polish on
    /// chunk `c` overlaps with AMD HIP GPU LU factorization + solve of chunk `c + 1`. Falls back
    /// transparently to CPU `FP64` partial-pivoted LU when HIP is unavailable or disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::OutOfRange`] on invalid sizes.
    pub fn solve_real_batch(
        &self,
        n: usize,
        matrices: &[f64],
        rhs_out: &mut [f64],
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedDenseLuReport, SolveError> {
        let batch = ok_lanes.len();
        let nn = n.checked_mul(n).ok_or(SolveError::OutOfRange)?;
        let expected_mat = batch.checked_mul(nn).ok_or(SolveError::OutOfRange)?;
        let expected_rhs = batch.checked_mul(n).ok_or(SolveError::OutOfRange)?;
        if matrices.len() != expected_mat {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_mat, 1),
                actual: (matrices.len(), 1),
            });
        }
        if rhs_out.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (rhs_out.len(), 1),
            });
        }
        if batch == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(HipBatchedDenseLuReport {
                solved: batch,
                polished: 0,
                max_backward_error: 0.0,
                used_hip: false,
                precision: HipGpuPrecision::Fp64,
                gpu_ms: None,
            });
        }

        if let Some(ctx) = HipContext::global()
            && let Ok(pipes) = dense_lu_pipelines(ctx)
            && let Ok(rep) = self.solve_real_batch_hip(ctx, pipes, n, matrices, rhs_out, ok_lanes)
        {
            return Ok(rep);
        }

        Ok(self.solve_real_batch_cpu(n, matrices, rhs_out, ok_lanes))
    }

    /// Solve `batch` dense complex `n x n` linear systems `A_b x_b = rhs_b` (each `A_b` row-major
    /// `n * n` contiguous inside `matrices`, each `rhs_b` length `n` inside `rhs_out`).
    ///
    /// Uses double-buffered `HipFlight` pipelining overlapped with Zen 5 `Complex64` iterative
    /// refinement polish, with transparent CPU fallback when HIP is unavailable or disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::OutOfRange`] on invalid sizes.
    pub fn solve_complex_batch(
        &self,
        n: usize,
        matrices: &[Complex64],
        rhs_out: &mut [Complex64],
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedDenseLuReport, SolveError> {
        let batch = ok_lanes.len();
        let nn = n.checked_mul(n).ok_or(SolveError::OutOfRange)?;
        let expected_mat = batch.checked_mul(nn).ok_or(SolveError::OutOfRange)?;
        let expected_rhs = batch.checked_mul(n).ok_or(SolveError::OutOfRange)?;
        if matrices.len() != expected_mat {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_mat, 1),
                actual: (matrices.len(), 1),
            });
        }
        if rhs_out.len() != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (rhs_out.len(), 1),
            });
        }
        if batch == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(HipBatchedDenseLuReport {
                solved: batch,
                polished: 0,
                max_backward_error: 0.0,
                used_hip: false,
                precision: HipGpuPrecision::Fp64,
                gpu_ms: None,
            });
        }

        if let Some(ctx) = HipContext::global()
            && let Ok(pipes) = dense_lu_pipelines(ctx)
            && let Ok(rep) =
                self.solve_complex_batch_hip(ctx, pipes, n, matrices, rhs_out, ok_lanes)
        {
            return Ok(rep);
        }

        Ok(self.solve_complex_batch_cpu(n, matrices, rhs_out, ok_lanes))
    }

    fn solve_real_batch_hip(
        &self,
        ctx: &'static HipContext,
        pipes: &'static DenseLuPipelines,
        n: usize,
        matrices: &[f64],
        rhs_out: &mut [f64],
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedDenseLuReport, HipError> {
        let batch = ok_lanes.len();
        let prec = self.precision.resolve(ctx);
        let scalar_bytes = match prec {
            HipGpuPrecision::Fp32 => 4usize,
            HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64 => 8usize,
            HipGpuPrecision::Auto => unreachable!(),
        };
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &pipes.real_f32,
            HipGpuPrecision::DoubleSingle => &pipes.real_ds,
            HipGpuPrecision::Fp64 => &pipes.real_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };

        let nn = n * n;
        let max_chunk = self.chunk_size.min(batch);
        let num_slots = if batch > max_chunk { 2usize } else { 1usize };

        // Allocate 1 or 2 double-buffered flight slots (pinned host + VRAM) for CPU/GPU overlap.
        let mut flights = Vec::with_capacity(num_slots);
        let mut pin_mat = Vec::with_capacity(num_slots);
        let mut pin_rhs = Vec::with_capacity(num_slots);
        let mut pin_piv = Vec::with_capacity(num_slots);
        let mut pin_st = Vec::with_capacity(num_slots);
        let mut dev_mat = Vec::with_capacity(num_slots);
        let mut dev_rhs = Vec::with_capacity(num_slots);
        let mut dev_piv = Vec::with_capacity(num_slots);
        let mut dev_st = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            flights.push(ctx.create_flight()?);
            pin_mat.push(ctx.alloc_pinned_bytes(max_chunk * nn * scalar_bytes)?);
            pin_rhs.push(ctx.alloc_pinned_bytes(max_chunk * n * scalar_bytes)?);
            pin_piv.push(ctx.alloc_pinned::<u32>(max_chunk * n)?);
            pin_st.push(ctx.alloc_pinned::<u32>(max_chunk)?);
            dev_mat.push(ctx.alloc_device_bytes(max_chunk * nn * scalar_bytes)?);
            dev_rhs.push(ctx.alloc_device_bytes(max_chunk * n * scalar_bytes)?);
            dev_piv.push(ctx.alloc_device::<u32>(max_chunk * n)?);
            dev_st.push(ctx.alloc_device::<u32>(max_chunk)?);
        }

        let chunks: Vec<(usize, usize)> = (0..batch)
            .step_by(max_chunk)
            .map(|start| (start, (start + max_chunk).min(batch)))
            .collect();

        // Keep original RHS copies for FP64 iterative-refinement polish on Zen 5.
        let orig_rhs = rhs_out.to_vec();
        let mut lu_host_buf = vec![0.0_f64; nn];
        let mut solved = 0usize;
        let mut polished = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_gpu_ms = 0.0_f32;
        let mut any_ms = false;

        let launch_chunk = |slot: usize,
                            start: usize,
                            end: usize,
                            flights: &[cauldrun_hip::HipFlight],
                            pin_mat: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_rhs: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_piv: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_st: &mut [cauldrun_hip::PinnedHostBuffer],
                            dev_mat: &mut [cauldrun_hip::HipBuffer],
                            dev_rhs: &mut [cauldrun_hip::HipBuffer],
                            dev_piv: &mut [cauldrun_hip::HipBuffer],
                            dev_st: &mut [cauldrun_hip::HipBuffer]|
         -> Result<(), HipError> {
            let count = end - start;
            let mat_src = &matrices[start * nn..end * nn];
            let rhs_src = &orig_rhs[start * n..end * n];
            match prec {
                HipGpuPrecision::Fp32 => {
                    let dst_m = pin_mat[slot].as_mut_slice::<f32>(count * nn);
                    for (d, &s) in dst_m.iter_mut().zip(mat_src) {
                        *d = s as f32;
                    }
                    let dst_r = pin_rhs[slot].as_mut_slice::<f32>(count * n);
                    for (d, &s) in dst_r.iter_mut().zip(rhs_src) {
                        *d = s as f32;
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let dst_m = pin_mat[slot].as_mut_slice::<[f32; 2]>(count * nn);
                    for (d, &s) in dst_m.iter_mut().zip(mat_src) {
                        *d = f64_to_ds(s);
                    }
                    let dst_r = pin_rhs[slot].as_mut_slice::<[f32; 2]>(count * n);
                    for (d, &s) in dst_r.iter_mut().zip(rhs_src) {
                        *d = f64_to_ds(s);
                    }
                }
                HipGpuPrecision::Fp64 => {
                    pin_mat[slot]
                        .as_mut_slice::<f64>(count * nn)
                        .copy_from_slice(mat_src);
                    pin_rhs[slot]
                        .as_mut_slice::<f64>(count * n)
                        .copy_from_slice(rhs_src);
                }
                HipGpuPrecision::Auto => unreachable!(),
            }

            let mat_bytes = count * nn * scalar_bytes;
            let rhs_bytes = count * n * scalar_bytes;
            let piv_bytes = count * n * size_of::<u32>();
            let st_bytes = count * size_of::<u32>();
            let params = BatchedDenseLuParams {
                n: n as u32,
                batch_size: count as u32,
                min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                _pad: 0,
                min_pivot_f64: self.min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(5);
            args.push_buffer(&dev_mat[slot])
                .push_buffer(&dev_rhs[slot])
                .push_buffer(&dev_piv[slot])
                .push_buffer(&dev_st[slot])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            flights[slot].record_start()?;
            // SAFETY: Double-buffered slot `slot` is exclusively idle before launch and
            // synchronized before host reads below.
            unsafe {
                flights[slot].upload_async(&pin_mat[slot], &mut dev_mat[slot], mat_bytes)?;
                flights[slot].upload_async(&pin_rhs[slot], &mut dev_rhs[slot], rhs_bytes)?;
                flights[slot].launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                flights[slot].download_async(&dev_mat[slot], &mut pin_mat[slot], mat_bytes)?;
                flights[slot].download_async(&dev_rhs[slot], &mut pin_rhs[slot], rhs_bytes)?;
                flights[slot].download_async(&dev_piv[slot], &mut pin_piv[slot], piv_bytes)?;
                flights[slot].download_async(&dev_st[slot], &mut pin_st[slot], st_bytes)?;
            }
            flights[slot].record_end()?;
            Ok(())
        };

        // Prime chunk 0 on slot 0.
        launch_chunk(
            0,
            chunks[0].0,
            chunks[0].1,
            &flights,
            &mut pin_mat,
            &mut pin_rhs,
            &mut pin_piv,
            &mut pin_st,
            &mut dev_mat,
            &mut dev_rhs,
            &mut dev_piv,
            &mut dev_st,
        )?;

        for ci in 0..chunks.len() {
            let cur_slot = ci % num_slots;
            let (start, end) = chunks[ci];
            let count = end - start;

            // Synchronize current chunk BEFORE launching next chunk only when single-buffered;
            // when double-buffered, launch next chunk asynchronously BEFORE polishing current chunk!
            flights[cur_slot].synchronize()?;
            if let Ok(ms) = flights[cur_slot].elapsed_ms() {
                total_gpu_ms += ms;
                any_ms = true;
            }
            if ci + 1 < chunks.len() {
                let next_slot = (ci + 1) % num_slots;
                launch_chunk(
                    next_slot,
                    chunks[ci + 1].0,
                    chunks[ci + 1].1,
                    &flights,
                    &mut pin_mat,
                    &mut pin_rhs,
                    &mut pin_piv,
                    &mut pin_st,
                    &mut dev_mat,
                    &mut dev_rhs,
                    &mut dev_piv,
                    &mut dev_st,
                )?;
            }

            // Zen 5 CPU FP64 unpack + iterative-refinement polish runs OVERLAPPED with GPU chunk `ci + 1`!
            let status_slice = pin_st[cur_slot].as_slice::<u32>(count);
            let piv_slice = pin_piv[cur_slot].as_slice::<u32>(count * n);
            for local in 0..count {
                let idx = start + local;
                let ok = status_slice[local] == 1;
                ok_lanes[idx] = ok;
                if !ok {
                    continue;
                }
                let x = &mut rhs_out[idx * n..(idx + 1) * n];
                match prec {
                    HipGpuPrecision::Fp32 => {
                        let r = &pin_rhs[cur_slot].as_slice::<f32>(count * n)
                            [local * n..(local + 1) * n];
                        for (dst, &v) in x.iter_mut().zip(r) {
                            *dst = f64::from(v);
                        }
                        let m = &pin_mat[cur_slot].as_slice::<f32>(count * nn)
                            [local * nn..(local + 1) * nn];
                        for (dst, &v) in lu_host_buf.iter_mut().zip(m) {
                            *dst = f64::from(v);
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let r = &pin_rhs[cur_slot].as_slice::<[f32; 2]>(count * n)
                            [local * n..(local + 1) * n];
                        for (dst, &v) in x.iter_mut().zip(r) {
                            *dst = ds_to_f64(v);
                        }
                        let m = &pin_mat[cur_slot].as_slice::<[f32; 2]>(count * nn)
                            [local * nn..(local + 1) * nn];
                        for (dst, &v) in lu_host_buf.iter_mut().zip(m) {
                            *dst = ds_to_f64(v);
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let r = &pin_rhs[cur_slot].as_slice::<f64>(count * n)
                            [local * n..(local + 1) * n];
                        x.copy_from_slice(r);
                        let m = &pin_mat[cur_slot].as_slice::<f64>(count * nn)
                            [local * nn..(local + 1) * nn];
                        lu_host_buf.copy_from_slice(m);
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }

                let a_orig = &matrices[idx * nn..(idx + 1) * nn];
                let b_orig = &orig_rhs[idx * n..(idx + 1) * n];
                let piv = &piv_slice[local * n..(local + 1) * n];
                let berr =
                    polish_real_f64(n, a_orig, b_orig, &lu_host_buf, piv, x, self.polish_steps);
                if self.polish_steps > 0 {
                    polished += 1;
                }
                max_berr = max_berr.max(berr);
                solved += 1;
            }
        }

        Ok(HipBatchedDenseLuReport {
            solved,
            polished,
            max_backward_error: max_berr,
            used_hip: true,
            precision: prec,
            gpu_ms: any_ms.then_some(total_gpu_ms),
        })
    }

    fn solve_complex_batch_hip(
        &self,
        ctx: &'static HipContext,
        pipes: &'static DenseLuPipelines,
        n: usize,
        matrices: &[Complex64],
        rhs_out: &mut [Complex64],
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedDenseLuReport, HipError> {
        let batch = ok_lanes.len();
        let prec = self.precision.resolve(ctx);
        let elem_bytes = match prec {
            HipGpuPrecision::Fp32 => 8usize,
            HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64 => 16usize,
            HipGpuPrecision::Auto => unreachable!(),
        };
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &pipes.cplx_f32,
            HipGpuPrecision::DoubleSingle => &pipes.cplx_ds,
            HipGpuPrecision::Fp64 => &pipes.cplx_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };

        let nn = n * n;
        let max_chunk = self.chunk_size.min(batch);
        let num_slots = if batch > max_chunk { 2usize } else { 1usize };

        let mut flights = Vec::with_capacity(num_slots);
        let mut pin_mat = Vec::with_capacity(num_slots);
        let mut pin_rhs = Vec::with_capacity(num_slots);
        let mut pin_piv = Vec::with_capacity(num_slots);
        let mut pin_st = Vec::with_capacity(num_slots);
        let mut dev_mat = Vec::with_capacity(num_slots);
        let mut dev_rhs = Vec::with_capacity(num_slots);
        let mut dev_piv = Vec::with_capacity(num_slots);
        let mut dev_st = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            flights.push(ctx.create_flight()?);
            pin_mat.push(ctx.alloc_pinned_bytes(max_chunk * nn * elem_bytes)?);
            pin_rhs.push(ctx.alloc_pinned_bytes(max_chunk * n * elem_bytes)?);
            pin_piv.push(ctx.alloc_pinned::<u32>(max_chunk * n)?);
            pin_st.push(ctx.alloc_pinned::<u32>(max_chunk)?);
            dev_mat.push(ctx.alloc_device_bytes(max_chunk * nn * elem_bytes)?);
            dev_rhs.push(ctx.alloc_device_bytes(max_chunk * n * elem_bytes)?);
            dev_piv.push(ctx.alloc_device::<u32>(max_chunk * n)?);
            dev_st.push(ctx.alloc_device::<u32>(max_chunk)?);
        }

        let chunks: Vec<(usize, usize)> = (0..batch)
            .step_by(max_chunk)
            .map(|start| (start, (start + max_chunk).min(batch)))
            .collect();
        let orig_rhs = rhs_out.to_vec();
        let mut lu_host_buf = vec![Complex64::new(0.0, 0.0); nn];
        let mut solved = 0usize;
        let mut polished = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_gpu_ms = 0.0_f32;
        let mut any_ms = false;

        let launch_chunk = |slot: usize,
                            start: usize,
                            end: usize,
                            flights: &[cauldrun_hip::HipFlight],
                            pin_mat: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_rhs: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_piv: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_st: &mut [cauldrun_hip::PinnedHostBuffer],
                            dev_mat: &mut [cauldrun_hip::HipBuffer],
                            dev_rhs: &mut [cauldrun_hip::HipBuffer],
                            dev_piv: &mut [cauldrun_hip::HipBuffer],
                            dev_st: &mut [cauldrun_hip::HipBuffer]|
         -> Result<(), HipError> {
            let count = end - start;
            let mat_src = &matrices[start * nn..end * nn];
            let rhs_src = &orig_rhs[start * n..end * n];
            match prec {
                HipGpuPrecision::Fp32 => {
                    let dst_m = pin_mat[slot].as_mut_slice::<[f32; 2]>(count * nn);
                    for (d, s) in dst_m.iter_mut().zip(mat_src) {
                        *d = [s.re as f32, s.im as f32];
                    }
                    let dst_r = pin_rhs[slot].as_mut_slice::<[f32; 2]>(count * n);
                    for (d, s) in dst_r.iter_mut().zip(rhs_src) {
                        *d = [s.re as f32, s.im as f32];
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let dst_m = pin_mat[slot].as_mut_slice::<[f32; 4]>(count * nn);
                    for (d, s) in dst_m.iter_mut().zip(mat_src) {
                        *d = c64_to_dsc(s.re, s.im);
                    }
                    let dst_r = pin_rhs[slot].as_mut_slice::<[f32; 4]>(count * n);
                    for (d, s) in dst_r.iter_mut().zip(rhs_src) {
                        *d = c64_to_dsc(s.re, s.im);
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let dst_m = pin_mat[slot].as_mut_slice::<[f64; 2]>(count * nn);
                    for (d, s) in dst_m.iter_mut().zip(mat_src) {
                        *d = [s.re, s.im];
                    }
                    let dst_r = pin_rhs[slot].as_mut_slice::<[f64; 2]>(count * n);
                    for (d, s) in dst_r.iter_mut().zip(rhs_src) {
                        *d = [s.re, s.im];
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }
            let mat_bytes = count * nn * elem_bytes;
            let rhs_bytes = count * n * elem_bytes;
            let piv_bytes = count * n * size_of::<u32>();
            let st_bytes = count * size_of::<u32>();
            let params = BatchedDenseLuParams {
                n: n as u32,
                batch_size: count as u32,
                min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                _pad: 0,
                min_pivot_f64: self.min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(5);
            args.push_buffer(&dev_mat[slot])
                .push_buffer(&dev_rhs[slot])
                .push_buffer(&dev_piv[slot])
                .push_buffer(&dev_st[slot])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            flights[slot].record_start()?;
            // SAFETY: Slot `slot` is idle before enqueue and synchronized prior to host reads.
            unsafe {
                flights[slot].upload_async(&pin_mat[slot], &mut dev_mat[slot], mat_bytes)?;
                flights[slot].upload_async(&pin_rhs[slot], &mut dev_rhs[slot], rhs_bytes)?;
                flights[slot].launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                flights[slot].download_async(&dev_mat[slot], &mut pin_mat[slot], mat_bytes)?;
                flights[slot].download_async(&dev_rhs[slot], &mut pin_rhs[slot], rhs_bytes)?;
                flights[slot].download_async(&dev_piv[slot], &mut pin_piv[slot], piv_bytes)?;
                flights[slot].download_async(&dev_st[slot], &mut pin_st[slot], st_bytes)?;
            }
            flights[slot].record_end()?;
            Ok(())
        };

        launch_chunk(
            0,
            chunks[0].0,
            chunks[0].1,
            &flights,
            &mut pin_mat,
            &mut pin_rhs,
            &mut pin_piv,
            &mut pin_st,
            &mut dev_mat,
            &mut dev_rhs,
            &mut dev_piv,
            &mut dev_st,
        )?;

        for ci in 0..chunks.len() {
            let cur_slot = ci % num_slots;
            let (start, end) = chunks[ci];
            let count = end - start;
            flights[cur_slot].synchronize()?;
            if let Ok(ms) = flights[cur_slot].elapsed_ms() {
                total_gpu_ms += ms;
                any_ms = true;
            }
            if ci + 1 < chunks.len() {
                let next_slot = (ci + 1) % num_slots;
                launch_chunk(
                    next_slot,
                    chunks[ci + 1].0,
                    chunks[ci + 1].1,
                    &flights,
                    &mut pin_mat,
                    &mut pin_rhs,
                    &mut pin_piv,
                    &mut pin_st,
                    &mut dev_mat,
                    &mut dev_rhs,
                    &mut dev_piv,
                    &mut dev_st,
                )?;
            }

            let status_slice = pin_st[cur_slot].as_slice::<u32>(count);
            let piv_slice = pin_piv[cur_slot].as_slice::<u32>(count * n);
            for local in 0..count {
                let idx = start + local;
                let ok = status_slice[local] == 1;
                ok_lanes[idx] = ok;
                if !ok {
                    continue;
                }
                let x = &mut rhs_out[idx * n..(idx + 1) * n];
                match prec {
                    HipGpuPrecision::Fp32 => {
                        let r = &pin_rhs[cur_slot].as_slice::<[f32; 2]>(count * n)
                            [local * n..(local + 1) * n];
                        for (dst, &v) in x.iter_mut().zip(r) {
                            *dst = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                        let m = &pin_mat[cur_slot].as_slice::<[f32; 2]>(count * nn)
                            [local * nn..(local + 1) * nn];
                        for (dst, &v) in lu_host_buf.iter_mut().zip(m) {
                            *dst = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let r = &pin_rhs[cur_slot].as_slice::<[f32; 4]>(count * n)
                            [local * n..(local + 1) * n];
                        for (dst, &v) in x.iter_mut().zip(r) {
                            let (re, im) = dsc_to_c64(v);
                            *dst = Complex64::new(re, im);
                        }
                        let m = &pin_mat[cur_slot].as_slice::<[f32; 4]>(count * nn)
                            [local * nn..(local + 1) * nn];
                        for (dst, &v) in lu_host_buf.iter_mut().zip(m) {
                            let (re, im) = dsc_to_c64(v);
                            *dst = Complex64::new(re, im);
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let r = &pin_rhs[cur_slot].as_slice::<[f64; 2]>(count * n)
                            [local * n..(local + 1) * n];
                        for (dst, &v) in x.iter_mut().zip(r) {
                            *dst = Complex64::new(v[0], v[1]);
                        }
                        let m = &pin_mat[cur_slot].as_slice::<[f64; 2]>(count * nn)
                            [local * nn..(local + 1) * nn];
                        for (dst, &v) in lu_host_buf.iter_mut().zip(m) {
                            *dst = Complex64::new(v[0], v[1]);
                        }
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }

                let a_orig = &matrices[idx * nn..(idx + 1) * nn];
                let b_orig = &orig_rhs[idx * n..(idx + 1) * n];
                let piv = &piv_slice[local * n..(local + 1) * n];
                let berr =
                    polish_complex_f64(n, a_orig, b_orig, &lu_host_buf, piv, x, self.polish_steps);
                if self.polish_steps > 0 {
                    polished += 1;
                }
                max_berr = max_berr.max(berr);
                solved += 1;
            }
        }

        Ok(HipBatchedDenseLuReport {
            solved,
            polished,
            max_backward_error: max_berr,
            used_hip: true,
            precision: prec,
            gpu_ms: any_ms.then_some(total_gpu_ms),
        })
    }

    fn solve_real_batch_cpu(
        &self,
        n: usize,
        matrices: &[f64],
        rhs_out: &mut [f64],
        ok_lanes: &mut [bool],
    ) -> HipBatchedDenseLuReport {
        let nn = n * n;
        let mut work = vec![0.0_f64; nn];
        let mut piv = vec![0u32; n];
        let mut solved = 0usize;
        let mut max_berr = 0.0_f64;
        for b in 0..ok_lanes.len() {
            let a_orig = &matrices[b * nn..(b + 1) * nn];
            work.copy_from_slice(a_orig);
            let x = &mut rhs_out[b * n..(b + 1) * n];
            let b_orig = x.to_vec();
            let ok = cpu_lu_solve_real(n, &mut work, x, &mut piv, self.min_pivot);
            ok_lanes[b] = ok;
            if ok {
                let berr = real_backward_error(n, a_orig, &b_orig, x);
                max_berr = max_berr.max(berr);
                solved += 1;
            }
        }
        HipBatchedDenseLuReport {
            solved,
            polished: 0,
            max_backward_error: max_berr,
            used_hip: false,
            precision: HipGpuPrecision::Fp64,
            gpu_ms: None,
        }
    }

    fn solve_complex_batch_cpu(
        &self,
        n: usize,
        matrices: &[Complex64],
        rhs_out: &mut [Complex64],
        ok_lanes: &mut [bool],
    ) -> HipBatchedDenseLuReport {
        let nn = n * n;
        let mut work = vec![Complex64::new(0.0, 0.0); nn];
        let mut piv = vec![0u32; n];
        let mut solved = 0usize;
        let mut max_berr = 0.0_f64;
        for b in 0..ok_lanes.len() {
            let a_orig = &matrices[b * nn..(b + 1) * nn];
            work.copy_from_slice(a_orig);
            let x = &mut rhs_out[b * n..(b + 1) * n];
            let b_orig = x.to_vec();
            let ok = cpu_lu_solve_complex(n, &mut work, x, &mut piv, self.min_pivot);
            ok_lanes[b] = ok;
            if ok {
                let berr = complex_backward_error(n, a_orig, &b_orig, x);
                max_berr = max_berr.max(berr);
                solved += 1;
            }
        }
        HipBatchedDenseLuReport {
            solved,
            polished: 0,
            max_backward_error: max_berr,
            used_hip: false,
            precision: HipGpuPrecision::Fp64,
            gpu_ms: None,
        }
    }
}

fn real_backward_error(n: usize, a: &[f64], b: &[f64], x: &[f64]) -> f64 {
    let mut max_rel = 0.0_f64;
    for r in 0..n {
        let mut ax = 0.0_f64;
        let mut abs_ax = b[r].abs();
        let row = &a[r * n..(r + 1) * n];
        for c in 0..n {
            ax = row[c].mul_add(x[c], ax);
            abs_ax += row[c].abs() * x[c].abs();
        }
        let res = (b[r] - ax).abs();
        if abs_ax > 0.0 {
            max_rel = max_rel.max(res / abs_ax);
        }
    }
    max_rel
}

fn polish_real_f64(
    n: usize,
    a: &[f64],
    b: &[f64],
    lu: &[f64],
    piv: &[u32],
    x: &mut [f64],
    steps: usize,
) -> f64 {
    let mut berr = real_backward_error(n, a, b, x);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    if steps == 0 || berr <= target {
        return berr;
    }
    let mut r_vec = vec![0.0_f64; n];
    let mut dx = vec![0.0_f64; n];
    for _ in 0..steps {
        for r in 0..n {
            let mut ax = 0.0_f64;
            let row = &a[r * n..(r + 1) * n];
            for c in 0..n {
                ax = row[c].mul_add(x[c], ax);
            }
            r_vec[r] = b[r] - ax;
        }
        // Apply row permutation P * r_vec -> dx
        for i in 0..n {
            dx[i] = r_vec[piv[i] as usize];
        }
        // Forward solve L y = P r (unit diagonal)
        for r in 1..n {
            let mut s = dx[r];
            for c in 0..r {
                s = (-lu[r * n + c]).mul_add(dx[c], s);
            }
            dx[r] = s;
        }
        // Back solve U dx = y
        for k in (0..n).rev() {
            let mut s = dx[k];
            for c in (k + 1)..n {
                s = (-lu[k * n + c]).mul_add(dx[c], s);
            }
            let d = lu[k * n + k];
            if !d.is_finite() || d == 0.0 {
                break;
            }
            dx[k] = s / d;
        }
        let mut x_cand = x.to_vec();
        for i in 0..n {
            x_cand[i] += dx[i];
        }
        let new_berr = real_backward_error(n, a, b, &x_cand);
        if new_berr < berr {
            x.copy_from_slice(&x_cand);
            berr = new_berr;
            if berr <= target {
                break;
            }
        } else {
            break;
        }
    }
    berr
}

fn complex_backward_error(n: usize, a: &[Complex64], b: &[Complex64], x: &[Complex64]) -> f64 {
    let mut max_rel = 0.0_f64;
    for r in 0..n {
        let mut ax = Complex64::new(0.0, 0.0);
        let mut abs_ax = b[r].re.hypot(b[r].im);
        let row = &a[r * n..(r + 1) * n];
        for c in 0..n {
            ax += row[c] * x[c];
            abs_ax += row[c].re.hypot(row[c].im) * x[c].re.hypot(x[c].im);
        }
        let d = b[r] - ax;
        let res = d.re.hypot(d.im);
        if abs_ax > 0.0 {
            max_rel = max_rel.max(res / abs_ax);
        }
    }
    max_rel
}

fn polish_complex_f64(
    n: usize,
    a: &[Complex64],
    b: &[Complex64],
    lu: &[Complex64],
    piv: &[u32],
    x: &mut [Complex64],
    steps: usize,
) -> f64 {
    let mut berr = complex_backward_error(n, a, b, x);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    if steps == 0 || berr <= target {
        return berr;
    }
    let mut r_vec = vec![Complex64::new(0.0, 0.0); n];
    let mut dx = vec![Complex64::new(0.0, 0.0); n];
    for _ in 0..steps {
        for r in 0..n {
            let mut ax = Complex64::new(0.0, 0.0);
            let row = &a[r * n..(r + 1) * n];
            for c in 0..n {
                ax += row[c] * x[c];
            }
            r_vec[r] = b[r] - ax;
        }
        for i in 0..n {
            dx[i] = r_vec[piv[i] as usize];
        }
        for r in 1..n {
            let mut s = dx[r];
            for c in 0..r {
                s -= lu[r * n + c] * dx[c];
            }
            dx[r] = s;
        }
        for k in (0..n).rev() {
            let mut s = dx[k];
            for c in (k + 1)..n {
                s -= lu[k * n + c] * dx[c];
            }
            let d = lu[k * n + k];
            if !d.re.is_finite() || !d.im.is_finite() || d.re.hypot(d.im) == 0.0 {
                break;
            }
            dx[k] = s / d;
        }
        let mut x_cand = x.to_vec();
        for i in 0..n {
            x_cand[i] += dx[i];
        }
        let new_berr = complex_backward_error(n, a, b, &x_cand);
        if new_berr < berr {
            x.copy_from_slice(&x_cand);
            berr = new_berr;
            if berr <= target {
                break;
            }
        } else {
            break;
        }
    }
    berr
}

fn cpu_lu_solve_real(
    n: usize,
    a: &mut [f64],
    x: &mut [f64],
    piv: &mut [u32],
    min_pivot: f64,
) -> bool {
    for (i, p) in piv.iter_mut().enumerate() {
        *p = i as u32;
    }
    for k in 0..n {
        let mut p_row = k;
        let mut max_v = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > max_v {
                max_v = v;
                p_row = r;
            }
        }
        if !max_v.is_finite() || max_v <= min_pivot {
            return false;
        }
        if p_row != k {
            for c in 0..n {
                a.swap(k * n + c, p_row * n + c);
            }
            x.swap(k, p_row);
            piv.swap(k, p_row);
        }
        let inv_p = 1.0 / a[k * n + k];
        for r in (k + 1)..n {
            let mult = a[r * n + k] * inv_p;
            a[r * n + k] = mult;
            for c in (k + 1)..n {
                let ukc = a[k * n + c];
                a[r * n + c] = (-mult).mul_add(ukc, a[r * n + c]);
            }
            x[r] = (-mult).mul_add(x[k], x[r]);
        }
    }
    for k in (0..n).rev() {
        let mut s = x[k];
        for c in (k + 1)..n {
            s = (-a[k * n + c]).mul_add(x[c], s);
        }
        let d = a[k * n + k];
        if !d.is_finite() || d.abs() <= min_pivot {
            return false;
        }
        x[k] = s / d;
    }
    true
}

fn cpu_lu_solve_complex(
    n: usize,
    a: &mut [Complex64],
    x: &mut [Complex64],
    piv: &mut [u32],
    min_pivot: f64,
) -> bool {
    for (i, p) in piv.iter_mut().enumerate() {
        *p = i as u32;
    }
    for k in 0..n {
        let mut p_row = k;
        let mut max_v = a[k * n + k].re.hypot(a[k * n + k].im);
        for r in (k + 1)..n {
            let v = a[r * n + k].re.hypot(a[r * n + k].im);
            if v > max_v {
                max_v = v;
                p_row = r;
            }
        }
        if !max_v.is_finite() || max_v <= min_pivot {
            return false;
        }
        if p_row != k {
            for c in 0..n {
                a.swap(k * n + c, p_row * n + c);
            }
            x.swap(k, p_row);
            piv.swap(k, p_row);
        }
        let pv = a[k * n + k];
        for r in (k + 1)..n {
            let mult = a[r * n + k] / pv;
            a[r * n + k] = mult;
            for c in (k + 1)..n {
                let ukc = a[k * n + c];
                a[r * n + c] -= mult * ukc;
            }
            let xk = x[k];
            x[r] -= mult * xk;
        }
    }
    for k in (0..n).rev() {
        let mut s = x[k];
        for c in (k + 1)..n {
            s -= a[k * n + c] * x[c];
        }
        let d = a[k * n + k];
        let dm = d.re.hypot(d.im);
        if !dm.is_finite() || dm <= min_pivot {
            return false;
        }
        x[k] = s / d;
    }
    true
}
