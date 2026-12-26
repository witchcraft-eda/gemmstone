//! Batched dense partial-pivoted LU factorization and solve ([`HipBatchedDenseLu`]) for real
//! (`f64`) and complex (`Complex64`) systems on AMD HIP GPUs (`Fp32`, ~48-bit `DoubleSingle`,
//! or native `Fp64`), using 100% coalesced `wave32` SoA layout, [`cauldrun_hip::HipArena`]
//! zero-allocation pooling, 3-stream triple-buffered `HipFlight` pipelining overlapped with
//! Zen 5 `FP64` iterative-refinement polish, reusable VRAM-resident [`HipBatchedDenseWorkspace`],
//! and transparent CPU fallback when HIP is unavailable or `CAULDRUN_DISABLE_HIP=1`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight,
    HipGraphExec, HipKernelArgs, HipPipeline, HipPod, PinnedHostBuffer, c64_to_dsc, ds_to_f64,
    dsc_to_c64, f64_to_ds, hip_disabled_by_env,
};
use gemmstone_core::{Complex64, SolveError};

use crate::kernels::{
    HipGpuPrecision, PooledFlight, PooledTripleStreams, hip_alloc_guard, hip_graph_capture_guard,
    lease_arena_device_bytes, lease_arena_pinned_bytes,
};

/// Default chunk size for 3-stream triple-buffered GPU/CPU overlap (fills 16 wave32s while
/// keeping every GPU dispatch `< 5 ms`).
const DEFAULT_CHUNK_SIZE: usize = 512;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedDenseLuParams {
    n: u32,
    batch_size: u32,
    stride: u32,
    min_pivot_f32: f32,
    min_pivot_f64: f64,
}

// SAFETY: `BatchedDenseLuParams` is `#[repr(C)]` of `u32`/`f32`/`f64` with natural 8-byte alignment
// (16 bytes of 32-bit fields followed by 8-byte `f64`, zero padding gaps).
unsafe impl HipPod for BatchedDenseLuParams {}

const DENSE_LU_PARAMS_HIP: &str = r#"
struct BatchedDenseLuParams {
    unsigned int n;
    unsigned int batch_size;
    unsigned int stride;
    float min_pivot_f32;
    double min_pivot_f64;
};
"#;

const DENSE_LU_FAST_HIP: &str = r#"
// 100% coalesced SoA layout:
//   mat[(r * n + c) * stride + b], rhs[r * stride + b], piv_out[r * stride + b], status_out[b].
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
    unsigned long long S = p.stride;
    #define A_R32(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_R32(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_R32(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_R32(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = fabsf(A_R32(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = fabsf(A_R32(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) {
            status_out[b] = 0u;
            return;
        }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float tmp = A_R32(k, c);
                A_R32(k, c) = A_R32(p_row, c);
                A_R32(p_row, c) = tmp;
            }
            float tx = X_R32(k); X_R32(k) = X_R32(p_row); X_R32(p_row) = tx;
            unsigned int tp = P_R32(k); P_R32(k) = P_R32(p_row); P_R32(p_row) = tp;
        }
        float inv_p = 1.0f / A_R32(k, k);
        float xk = X_R32(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float mult = A_R32(r, k) * inv_p;
            A_R32(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_R32(r, c) = fmaf(-mult, A_R32(k, c), A_R32(r, c));
            }
            X_R32(r) = fmaf(-mult, xk, X_R32(r));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float sum = X_R32(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = fmaf(-A_R32(ku, c), X_R32(c), sum);
        }
        float d = A_R32(ku, ku);
        if (!isfinite(d) || fabsf(d) <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_R32(ku) = sum / d;
    }
    status_out[b] = 1u;
    #undef A_R32
    #undef X_R32
    #undef P_R32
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
    unsigned long long S = p.stride;
    #define A_R64(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_R64(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_R64(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_R64(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        double max_v = fabs(A_R64(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            double v = fabs(A_R64(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f64) {
            status_out[b] = 0u;
            return;
        }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                double tmp = A_R64(k, c);
                A_R64(k, c) = A_R64(p_row, c);
                A_R64(p_row, c) = tmp;
            }
            double tx = X_R64(k); X_R64(k) = X_R64(p_row); X_R64(p_row) = tx;
            unsigned int tp = P_R64(k); P_R64(k) = P_R64(p_row); P_R64(p_row) = tp;
        }
        double inv_p = 1.0 / A_R64(k, k);
        double xk = X_R64(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            double mult = A_R64(r, k) * inv_p;
            A_R64(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_R64(r, c) = fma(-mult, A_R64(k, c), A_R64(r, c));
            }
            X_R64(r) = fma(-mult, xk, X_R64(r));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        double sum = X_R64(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = fma(-A_R64(ku, c), X_R64(c), sum);
        }
        double d = A_R64(ku, ku);
        if (!isfinite(d) || fabs(d) <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        X_R64(ku) = sum / d;
    }
    status_out[b] = 1u;
    #undef A_R64
    #undef X_R64
    #undef P_R64
}

__device__ __forceinline__ float2 c32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 c32_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ float c32_abs1(float2 a) {
    return fabsf(a.x) + fabsf(a.y);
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
    unsigned long long S = p.stride;
    #define A_C32(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_C32(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_C32(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_C32(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = c32_abs1(A_C32(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = c32_abs1(A_C32(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float2 tmp = A_C32(k, c);
                A_C32(k, c) = A_C32(p_row, c);
                A_C32(p_row, c) = tmp;
            }
            float2 tx = X_C32(k); X_C32(k) = X_C32(p_row); X_C32(p_row) = tx;
            unsigned int tp = P_C32(k); P_C32(k) = P_C32(p_row); P_C32(p_row) = tp;
        }
        float2 pv = A_C32(k, k);
        float2 inv_pv = c32_div(make_float2(1.0f, 0.0f), pv);
        bool use_inv = isfinite(inv_pv.x) && isfinite(inv_pv.y);
        float2 xk = X_C32(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float2 mult = use_inv ? c32_mul(A_C32(r, k), inv_pv) : c32_div(A_C32(r, k), pv);
            A_C32(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_C32(r, c) = c32_sub(A_C32(r, c), c32_mul(mult, A_C32(k, c)));
            }
            X_C32(r) = c32_sub(X_C32(r), c32_mul(mult, xk));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float2 sum = X_C32(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = c32_sub(sum, c32_mul(A_C32(ku, c), X_C32(c)));
        }
        float2 d = A_C32(ku, ku);
        float dm = c32_abs1(d);
        if (!isfinite(dm) || dm <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_C32(ku) = c32_div(sum, d);
    }
    status_out[b] = 1u;
    #undef A_C32
    #undef X_C32
    #undef P_C32
}

__device__ __forceinline__ double2 c64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 c64_sub(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ double c64_abs1(double2 a) {
    return fabs(a.x) + fabs(a.y);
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
    unsigned long long S = p.stride;
    #define A_C64(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_C64(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_C64(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_C64(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        double max_v = c64_abs1(A_C64(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            double v = c64_abs1(A_C64(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                double2 tmp = A_C64(k, c);
                A_C64(k, c) = A_C64(p_row, c);
                A_C64(p_row, c) = tmp;
            }
            double2 tx = X_C64(k); X_C64(k) = X_C64(p_row); X_C64(p_row) = tx;
            unsigned int tp = P_C64(k); P_C64(k) = P_C64(p_row); P_C64(p_row) = tp;
        }
        double2 pv = A_C64(k, k);
        double2 inv_pv = c64_div(make_double2(1.0, 0.0), pv);
        bool use_inv = isfinite(inv_pv.x) && isfinite(inv_pv.y);
        double2 xk = X_C64(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            double2 mult = use_inv ? c64_mul(A_C64(r, k), inv_pv) : c64_div(A_C64(r, k), pv);
            A_C64(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_C64(r, c) = c64_sub(A_C64(r, c), c64_mul(mult, A_C64(k, c)));
            }
            X_C64(r) = c64_sub(X_C64(r), c64_mul(mult, xk));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        double2 sum = X_C64(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = c64_sub(sum, c64_mul(A_C64(ku, c), X_C64(c)));
        }
        double2 d = A_C64(ku, ku);
        double dm = c64_abs1(d);
        if (!isfinite(dm) || dm <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        X_C64(ku) = c64_div(sum, d);
    }
    status_out[b] = 1u;
    #undef A_C64
    #undef X_C64
    #undef P_C64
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
    unsigned long long S = p.stride;
    #define A_DS(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_DS(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_DS(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_DS(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = fabsf(A_DS(k, k).x);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = fabsf(A_DS(r, k).x);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float2 tmp = A_DS(k, c);
                A_DS(k, c) = A_DS(p_row, c);
                A_DS(p_row, c) = tmp;
            }
            float2 tx = X_DS(k); X_DS(k) = X_DS(p_row); X_DS(p_row) = tx;
            unsigned int tp = P_DS(k); P_DS(k) = P_DS(p_row); P_DS(p_row) = tp;
        }
        float2 inv_p = ds_div(ds_make(1.0f, 0.0f), A_DS(k, k));
        float2 xk = X_DS(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float2 mult = ds_mul(A_DS(r, k), inv_p);
            A_DS(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_DS(r, c) = ds_sub(A_DS(r, c), ds_mul(mult, A_DS(k, c)));
            }
            X_DS(r) = ds_sub(X_DS(r), ds_mul(mult, xk));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float2 sum = X_DS(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = ds_sub(sum, ds_mul(A_DS(ku, c), X_DS(c)));
        }
        float2 d = A_DS(ku, ku);
        if (!isfinite(d.x) || fabsf(d.x) <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_DS(ku) = ds_div(sum, d);
    }
    status_out[b] = 1u;
    #undef A_DS
    #undef X_DS
    #undef P_DS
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
    unsigned long long S = p.stride;
    #define A_CDS(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_CDS(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_CDS(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_CDS(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float4 akk = A_CDS(k, k);
        float max_v = fabsf(akk.x) + fabsf(akk.z);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float4 ark = A_CDS(r, k);
            float v = fabsf(ark.x) + fabsf(ark.z);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float4 tmp = A_CDS(k, c);
                A_CDS(k, c) = A_CDS(p_row, c);
                A_CDS(p_row, c) = tmp;
            }
            float4 tx = X_CDS(k); X_CDS(k) = X_CDS(p_row); X_CDS(p_row) = tx;
            unsigned int tp = P_CDS(k); P_CDS(k) = P_CDS(p_row); P_CDS(p_row) = tp;
        }
        ds_complex pv = f4_to_dsc(A_CDS(k, k));
        ds_complex inv_pv = dsc_div(dsc_from_f32(1.0f, 0.0f), pv);
        bool use_inv = isfinite(inv_pv.re.x) && isfinite(inv_pv.im.x);
        ds_complex xk = f4_to_dsc(X_CDS(k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            ds_complex ark = f4_to_dsc(A_CDS(r, k));
            ds_complex mult = use_inv ? dsc_mul(ark, inv_pv) : dsc_div(ark, pv);
            A_CDS(r, k) = dsc_to_f4(mult);
            for (unsigned int c = k + 1u; c < n; ++c) {
                ds_complex cur = f4_to_dsc(A_CDS(r, c));
                ds_complex upd = dsc_sub(cur, dsc_mul(mult, f4_to_dsc(A_CDS(k, c))));
                A_CDS(r, c) = dsc_to_f4(upd);
            }
            ds_complex xr = dsc_sub(f4_to_dsc(X_CDS(r)), dsc_mul(mult, xk));
            X_CDS(r) = dsc_to_f4(xr);
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        ds_complex sum = f4_to_dsc(X_CDS(ku));
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = dsc_sub(sum, dsc_mul(f4_to_dsc(A_CDS(ku, c)), f4_to_dsc(X_CDS(c))));
        }
        ds_complex d = f4_to_dsc(A_CDS(ku, ku));
        float dm = fabsf(d.re.x) + fabsf(d.im.x);
        if (!isfinite(dm) || dm <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_CDS(ku) = dsc_to_f4(dsc_div(sum, d));
    }
    status_out[b] = 1u;
    #undef A_CDS
    #undef X_CDS
    #undef P_CDS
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
                "gemmstone_hip_batched_dense_lu_fast_v2",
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
                "gemmstone_hip_batched_dense_lu_ds_v2",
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

#[inline]
fn dense_elem_bytes(prec: HipGpuPrecision, is_complex: bool) -> usize {
    match (prec, is_complex) {
        (HipGpuPrecision::Fp32, false) => 4,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, false)
        | (HipGpuPrecision::Fp32, true) => 8,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, true) => 16,
        (HipGpuPrecision::Auto, _) => unreachable!(),
    }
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

/// Reusable VRAM-resident workspace for [`HipBatchedDenseLu`] keeping SoA matrices, RHS/solution
/// vectors, pivots, and status flags resident in GPU VRAM across repeated batched solves with
/// zero per-call `hipMalloc` and optional [`HipGraphExec`] caching.
pub struct HipBatchedDenseWorkspace {
    // Cached graph drops BEFORE captured device buffers.
    cached_graph: Option<(usize, u64, HipGraphExec)>,
    ctx: &'static HipContext,
    pipes: &'static DenseLuPipelines,
    flight: HipFlight,
    n: usize,
    capacity_lanes: usize,
    stride: usize,
    precision: HipGpuPrecision,
    is_complex: bool,
    mat_dev: HipBuffer,
    rhs_dev: HipBuffer,
    piv_dev: HipBuffer,
    status_dev: HipBuffer,
    mat_pin: PinnedHostBuffer,
    rhs_pin: PinnedHostBuffer,
    status_pin: PinnedHostBuffer,
}

impl std::fmt::Debug for HipBatchedDenseWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedDenseWorkspace")
            .field("n", &self.n)
            .field("capacity_lanes", &self.capacity_lanes)
            .field("stride", &self.stride)
            .field("precision", &self.precision)
            .field("is_complex", &self.is_complex)
            .field("cached_graph", &self.cached_graph.is_some())
            .finish()
    }
}

impl HipBatchedDenseWorkspace {
    /// Matrix order `n`.
    #[must_use]
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Maximum batch size allocated in this workspace.
    #[must_use]
    #[inline]
    pub fn capacity_lanes(&self) -> usize {
        self.capacity_lanes
    }

    /// SoA lane stride (`>= capacity_lanes`, rounded to a multiple of `32` for coalesced wave32 access).
    #[must_use]
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Resolved GPU precision stored in this workspace.
    #[must_use]
    #[inline]
    pub fn precision(&self) -> HipGpuPrecision {
        self.precision
    }

    /// Return `true` when this workspace holds complex matrices/RHS.
    #[must_use]
    #[inline]
    pub fn is_complex(&self) -> bool {
        self.is_complex
    }

    /// Return `true` when a replayable [`HipGraphExec`] is currently cached for this workspace.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.cached_graph.is_some()
    }

    /// Borrow the VRAM-resident SoA matrix buffer (`mat[(r * n + c) * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn mat_buffer(&self) -> &HipBuffer {
        &self.mat_dev
    }

    /// Mutably borrow the VRAM-resident SoA matrix buffer.
    #[inline]
    pub fn mat_buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.mat_dev
    }

    /// Borrow the VRAM-resident SoA RHS/solution buffer (`rhs[r * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn rhs_buffer(&self) -> &HipBuffer {
        &self.rhs_dev
    }

    /// Mutably borrow the VRAM-resident SoA RHS/solution buffer.
    #[inline]
    pub fn rhs_buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.rhs_dev
    }

    /// Borrow the VRAM-resident SoA pivot buffer (`piv[r * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn piv_buffer(&self) -> &HipBuffer {
        &self.piv_dev
    }

    /// Borrow the VRAM-resident per-lane status buffer (`1` = solved, `0` = singular).
    #[must_use]
    #[inline]
    pub fn status_buffer(&self) -> &HipBuffer {
        &self.status_dev
    }

    /// Borrow the dedicated [`HipFlight`] stream for this workspace.
    #[must_use]
    #[inline]
    pub fn flight(&self) -> &HipFlight {
        &self.flight
    }

    /// Pack and upload `batch_size` AoS real row-major `n x n` matrices and `n`-element RHS
    /// vectors from host `f64` slices into VRAM-resident SoA layout.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on complex/size mismatch or [`HipError::ExecutionFailed`].
    pub fn upload_real_aos(
        &mut self,
        matrices: &[f64],
        rhs: &[f64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if self.is_complex || batch_size > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_real_aos type or capacity mismatch"
                    .into(),
            });
        }
        let nn = self.n * self.n;
        if matrices.len() < batch_size * nn || rhs.len() < batch_size * self.n {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_real_aos slice too small".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, false);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dm = self.mat_pin.as_mut_slice::<f32>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, &v) in src.iter().enumerate() {
                        dm[e * s + b] = v as f32;
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<f32>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, &v) in src.iter().enumerate() {
                        dr[r * s + b] = v as f32;
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dm = self.mat_pin.as_mut_slice::<[f32; 2]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, &v) in src.iter().enumerate() {
                        dm[e * s + b] = f64_to_ds(v);
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, &v) in src.iter().enumerate() {
                        dr[r * s + b] = f64_to_ds(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dm = self.mat_pin.as_mut_slice::<f64>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, &v) in src.iter().enumerate() {
                        dm[e * s + b] = v;
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<f64>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, &v) in src.iter().enumerate() {
                        dr[r * s + b] = v;
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Pinned and device buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.mat_pin, &mut self.mat_dev, nn * s * elem)?;
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download `batch_size` real solution vectors from VRAM-resident SoA `rhs_dev` into host AoS
    /// `f64` slice `rhs_out`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_real_rhs_aos(
        &mut self,
        rhs_out: &mut [f64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || rhs_out.len() < batch_size * self.n
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::download_real_rhs_aos invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, false);
        // SAFETY: Buffers are owned by `self` and synchronized before reading `self.rhs_pin`.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let sr = self.rhs_pin.as_slice::<f32>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        *d = f64::from(sr[r * s + b]);
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let sr = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        *d = ds_to_f64(sr[r * s + b]);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let sr = self.rhs_pin.as_slice::<f64>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        *d = sr[r * s + b];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Pack and upload `batch_size` AoS complex row-major `n x n` matrices and RHS vectors into
    /// VRAM-resident SoA layout.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_complex_aos(
        &mut self,
        matrices: &[Complex64],
        rhs: &[Complex64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex || batch_size > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_complex_aos type or capacity mismatch"
                    .into(),
            });
        }
        let nn = self.n * self.n;
        if matrices.len() < batch_size * nn || rhs.len() < batch_size * self.n {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_complex_aos slice too small".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, true);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dm = self.mat_pin.as_mut_slice::<[f32; 2]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, v) in src.iter().enumerate() {
                        dm[e * s + b] = [v.re as f32, v.im as f32];
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, v) in src.iter().enumerate() {
                        dr[r * s + b] = [v.re as f32, v.im as f32];
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dm = self.mat_pin.as_mut_slice::<[f32; 4]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, v) in src.iter().enumerate() {
                        dm[e * s + b] = c64_to_dsc(v.re, v.im);
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f32; 4]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, v) in src.iter().enumerate() {
                        dr[r * s + b] = c64_to_dsc(v.re, v.im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dm = self.mat_pin.as_mut_slice::<[f64; 2]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, v) in src.iter().enumerate() {
                        dm[e * s + b] = [v.re, v.im];
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f64; 2]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, v) in src.iter().enumerate() {
                        dr[r * s + b] = [v.re, v.im];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Pinned and device buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.mat_pin, &mut self.mat_dev, nn * s * elem)?;
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download `batch_size` complex solution vectors from VRAM-resident SoA `rhs_dev` into host
    /// AoS `Complex64` slice `rhs_out`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_complex_rhs_aos(
        &mut self,
        rhs_out: &mut [Complex64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || rhs_out.len() < batch_size * self.n
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::download_complex_rhs_aos invalid arguments"
                    .into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, true);
        // SAFETY: Buffers are owned by `self` and synchronized before reading `self.rhs_pin`.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let sr = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        let v = sr[r * s + b];
                        *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let sr = self.rhs_pin.as_slice::<[f32; 4]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        let (re, im) = dsc_to_c64(sr[r * s + b]);
                        *d = Complex64::new(re, im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let sr = self.rhs_pin.as_slice::<[f64; 2]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        let v = sr[r * s + b];
                        *d = Complex64::new(v[0], v[1]);
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Download per-lane solve status flags into `ok_lanes` and return the number of solved lanes.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_status(&mut self, ok_lanes: &mut [bool]) -> Result<usize, HipError> {
        let count = ok_lanes.len();
        if count > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::download_status exceeds workspace capacity"
                    .into(),
            });
        }
        if count == 0 {
            return Ok(0);
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .download_async(&self.status_dev, &mut self.status_pin, count * 4)?;
        }
        self.flight.synchronize()?;
        let mut solved = 0usize;
        for (dst, &st) in ok_lanes
            .iter_mut()
            .zip(self.status_pin.as_slice::<u32>(count))
        {
            let ok = st == 1;
            *dst = ok;
            solved += usize::from(ok);
        }
        Ok(solved)
    }
}

/// Batched dense partial-pivoted LU solver (`A_i x_i = b_i`, row-major `n x n`) executing on
/// AMD HIP GPU (`Fp32`, `DoubleSingle`, or `Fp64`) in coalesced `wave32` SoA layout, overlapped
/// with Zen 5 `FP64` iterative-refinement polish across 3-stream triple-buffered
/// [`cauldrun_hip::HipFlight`] chunks and [`cauldrun_hip::HipArena`] zero-allocation pooling.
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
    /// Create a batched dense LU solver with the given GPU [`HipGpuPrecision`], chunk size `512`,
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

    /// Set the triple-buffered overlap chunk size (`>= 1`).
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

    /// Allocate a reusable VRAM-resident real SoA workspace for up to `max_batch` `n x n` systems.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is disabled/missing, or allocation errors.
    pub fn create_real_workspace(
        &self,
        n: usize,
        max_batch: usize,
    ) -> Result<HipBatchedDenseWorkspace, HipError> {
        self.create_workspace_inner(n, max_batch, false)
    }

    /// Allocate a reusable VRAM-resident complex SoA workspace for up to `max_batch` `n x n` systems.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is disabled/missing, or allocation errors.
    pub fn create_complex_workspace(
        &self,
        n: usize,
        max_batch: usize,
    ) -> Result<HipBatchedDenseWorkspace, HipError> {
        self.create_workspace_inner(n, max_batch, true)
    }

    fn create_workspace_inner(
        &self,
        n: usize,
        max_batch: usize,
        is_complex: bool,
    ) -> Result<HipBatchedDenseWorkspace, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = dense_lu_pipelines(ctx)?;
        let _alloc_guard = hip_alloc_guard();
        let precision = self.precision.resolve(ctx);
        let elem = dense_elem_bytes(precision, is_complex);
        let stride = max_batch.max(1).next_multiple_of(32);
        let nn = n.checked_mul(n).ok_or_else(|| HipError::InvalidArgument {
            message: "batched dense workspace n*n overflow".into(),
        })?;
        let mat_bytes = nn
            .max(1)
            .checked_mul(stride)
            .and_then(|v| v.checked_mul(elem))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "batched dense workspace mat byte overflow".into(),
            })?;
        let rhs_bytes = n
            .max(1)
            .checked_mul(stride)
            .and_then(|v| v.checked_mul(elem))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "batched dense workspace rhs byte overflow".into(),
            })?;
        Ok(HipBatchedDenseWorkspace {
            cached_graph: None,
            ctx,
            pipes,
            flight: ctx.create_flight()?,
            n,
            capacity_lanes: max_batch,
            stride,
            precision,
            is_complex,
            mat_dev: ctx.alloc_device_bytes(mat_bytes)?,
            rhs_dev: ctx.alloc_device_bytes(rhs_bytes)?,
            piv_dev: ctx.alloc_device::<u32>(n.max(1) * stride)?,
            status_dev: ctx.alloc_device::<u32>(max_batch.max(1))?,
            mat_pin: ctx.alloc_pinned_bytes(mat_bytes)?,
            rhs_pin: ctx.alloc_pinned_bytes(rhs_bytes)?,
            status_pin: ctx.alloc_pinned::<u32>(max_batch.max(1))?,
        })
    }

    /// Enqueue batched dense partial-pivoted LU factorization and solve onto `flight` for
    /// caller-owned VRAM-resident SoA [`HipBuffer`]s (`mat`, `rhs`, `piv_out`, `status_out`).
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// All four device buffers must hold SoA storage sized for `(n, batch_size, stride, precision,
    /// is_complex)` and remain alive and race-free until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_device_buffers(
        &self,
        flight: &HipFlight,
        mat: &HipBuffer,
        rhs: &HipBuffer,
        piv_out: &HipBuffer,
        status_out: &HipBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        is_complex: bool,
    ) -> Result<(), HipError> {
        if batch_size == 0 || n == 0 {
            return Ok(());
        }
        if stride < batch_size {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseLu::enqueue_device_buffers stride < batch_size".into(),
            });
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = dense_lu_pipelines(ctx)?;
        let prec = precision.resolve(ctx);
        let pipe = match (prec, is_complex) {
            (HipGpuPrecision::Fp32, false) => &pipes.real_f32,
            (HipGpuPrecision::DoubleSingle, false) => &pipes.real_ds,
            (HipGpuPrecision::Fp64, false) => &pipes.real_f64,
            (HipGpuPrecision::Fp32, true) => &pipes.cplx_f32,
            (HipGpuPrecision::DoubleSingle, true) => &pipes.cplx_ds,
            (HipGpuPrecision::Fp64, true) => &pipes.cplx_f64,
            (HipGpuPrecision::Auto, _) => unreachable!(),
        };
        let params = BatchedDenseLuParams {
            n: n as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: (self.min_pivot as f32).max(1e-30),
            min_pivot_f64: self.min_pivot,
        };
        let mut args = HipKernelArgs::with_capacity(5);
        args.push_buffer(mat)
            .push_buffer(rhs)
            .push_buffer(piv_out)
            .push_buffer(status_out)
            .push_pod(&params);
        let blk = pipe.recommended_1d_block_size(batch_size);
        // SAFETY: Caller guarantees SoA buffer sizing and lifetimes through `flight` completion.
        unsafe {
            flight.launch(
                pipe,
                Dim3::grid_1d_for(batch_size as u32, blk),
                Dim3::new_1d(blk),
                0,
                &args,
            )
        }
    }

    /// Factor and solve `batch_size` systems entirely in VRAM on `ws` with **zero per-call
    /// `hipMalloc` and zero PCIe transfers**, caching a [`HipGraphExec`] when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn solve_device_resident(
        &self,
        ws: &mut HipBatchedDenseWorkspace,
        batch_size: usize,
    ) -> Result<HipBatchedDenseLuReport, HipError> {
        if batch_size > ws.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseLu::solve_device_resident batch_size exceeds capacity"
                    .into(),
            });
        }
        if batch_size == 0 || ws.n == 0 {
            return Ok(HipBatchedDenseLuReport {
                solved: batch_size,
                polished: 0,
                max_backward_error: 0.0,
                used_hip: true,
                precision: ws.precision,
                gpu_ms: Some(0.0),
            });
        }

        let pipe = match (ws.precision, ws.is_complex) {
            (HipGpuPrecision::Fp32, false) => &ws.pipes.real_f32,
            (HipGpuPrecision::DoubleSingle, false) => &ws.pipes.real_ds,
            (HipGpuPrecision::Fp64, false) => &ws.pipes.real_f64,
            (HipGpuPrecision::Fp32, true) => &ws.pipes.cplx_f32,
            (HipGpuPrecision::DoubleSingle, true) => &ws.pipes.cplx_ds,
            (HipGpuPrecision::Fp64, true) => &ws.pipes.cplx_f64,
            (HipGpuPrecision::Auto, _) => unreachable!(),
        };
        let min_piv_bits = self.min_pivot.to_bits();
        let params = BatchedDenseLuParams {
            n: ws.n as u32,
            batch_size: batch_size as u32,
            stride: ws.stride as u32,
            min_pivot_f32: (self.min_pivot as f32).max(1e-30),
            min_pivot_f64: self.min_pivot,
        };
        let blk = pipe.recommended_1d_block_size(batch_size);

        let needs_capture = ws.ctx.supports_graphs()
            && !matches!(
                ws.cached_graph,
                Some((b, piv_b, _)) if b == batch_size && piv_b == min_piv_bits
            );
        if needs_capture {
            ws.cached_graph = None;
            let _cap_guard = hip_graph_capture_guard();
            let mut args = HipKernelArgs::with_capacity(5);
            args.push_buffer(&ws.mat_dev)
                .push_buffer(&ws.rhs_dev)
                .push_buffer(&ws.piv_dev)
                .push_buffer(&ws.status_dev)
                .push_pod(&params);
            if let Ok(exec) = ws
                .ctx
                .capture_graph(|cap| {
                    // SAFETY: All captured buffers live in `ws` and drop strictly after `cached_graph`.
                    unsafe {
                        cap.launch(
                            pipe,
                            Dim3::grid_1d_for(batch_size as u32, blk),
                            Dim3::new_1d(blk),
                            0,
                            &args,
                        )
                    }
                })
                .and_then(|g| g.instantiate())
            {
                let _ = exec.upload(&ws.flight);
                let _ = ws.flight.synchronize();
                ws.cached_graph = Some((batch_size, min_piv_bits, exec));
            }
        }

        let gpu_ms = if let Some((_, _, ref exec)) = ws.cached_graph {
            // SAFETY: `ws` owns all captured buffers and `launch_and_sync` completes before return.
            unsafe { exec.launch_and_sync(&ws.flight).ok() }
        } else {
            let mut args = HipKernelArgs::with_capacity(5);
            args.push_buffer(&ws.mat_dev)
                .push_buffer(&ws.rhs_dev)
                .push_buffer(&ws.piv_dev)
                .push_buffer(&ws.status_dev)
                .push_pod(&params);
            ws.flight.record_start()?;
            // SAFETY: Buffers live in `ws` through `ws.flight.synchronize()`.
            unsafe {
                ws.flight.launch(
                    pipe,
                    Dim3::grid_1d_for(batch_size as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
            }
            ws.flight.record_end()?;
            ws.flight.synchronize()?;
            ws.flight.elapsed_ms().ok()
        };

        Ok(HipBatchedDenseLuReport {
            solved: batch_size,
            polished: 0,
            max_backward_error: 0.0,
            used_hip: true,
            precision: ws.precision,
            gpu_ms,
        })
    }

    /// Solve `batch` dense real `n x n` linear systems `A_b x_b = rhs_b` (each `A_b` row-major
    /// `n * n` contiguous inside `matrices`, each `rhs_b` length `n` inside `rhs_out`, overwritten
    /// in place with `x_b`).
    ///
    /// Uses 3-stream triple-buffered `HipFlight` pipelining + [`cauldrun_hip::HipArena`] pooling
    /// so H2D DMA, coalesced SoA GPU LU factorization + solve, D2H DMA, and Zen 5 `FP64`
    /// iterative-refinement polish overlap concurrently. Falls back transparently to CPU `FP64`
    /// partial-pivoted LU when HIP is unavailable or `CAULDRUN_DISABLE_HIP=1`.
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
    /// Uses 3-stream triple-buffered `HipFlight` pipelining + [`cauldrun_hip::HipArena`] pooling
    /// overlapped with Zen 5 `Complex64` iterative-refinement polish, with transparent CPU fallback
    /// when HIP is unavailable or `CAULDRUN_DISABLE_HIP=1`.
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
        let scalar_bytes = dense_elem_bytes(prec, false);
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &pipes.real_f32,
            HipGpuPrecision::DoubleSingle => &pipes.real_ds,
            HipGpuPrecision::Fp64 => &pipes.real_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };

        let nn = n * n;
        let max_chunk = self.chunk_size.min(batch).max(1);
        let chunks: Vec<(usize, usize)> = (0..batch)
            .step_by(max_chunk)
            .map(|start| (start, (start + max_chunk).min(batch)))
            .collect();
        let num_slots = chunks.len().min(3);
        let need_factors = self.polish_steps > 0;

        // Lease pinned & VRAM buffers from `HipArena::global()` (28 ns slab reuse, zero hipMalloc!).
        // Declared BEFORE `streams`/`flight` so streams synchronize and drop BEFORE leases return!
        let mut pin_mat = Vec::with_capacity(num_slots);
        let mut pin_rhs = Vec::with_capacity(num_slots);
        let mut pin_piv = Vec::with_capacity(num_slots);
        let mut pin_st = Vec::with_capacity(num_slots);
        let mut dev_mat = Vec::with_capacity(num_slots);
        let mut dev_rhs = Vec::with_capacity(num_slots);
        let mut dev_piv = Vec::with_capacity(num_slots);
        let mut dev_st = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            pin_mat.push(lease_arena_pinned_bytes(
                ctx,
                max_chunk * nn * scalar_bytes,
            )?);
            pin_rhs.push(lease_arena_pinned_bytes(ctx, max_chunk * n * scalar_bytes)?);
            pin_piv.push(lease_arena_pinned_bytes(ctx, max_chunk * n * 4)?);
            pin_st.push(lease_arena_pinned_bytes(ctx, max_chunk * 4)?);
            dev_mat.push(lease_arena_device_bytes(
                ctx,
                max_chunk * nn * scalar_bytes,
            )?);
            dev_rhs.push(lease_arena_device_bytes(ctx, max_chunk * n * scalar_bytes)?);
            dev_piv.push(lease_arena_device_bytes(ctx, max_chunk * n * 4)?);
            dev_st.push(lease_arena_device_bytes(ctx, max_chunk * 4)?);
        }

        let orig_rhs = rhs_out.to_vec();
        let mut lu_host_buf = vec![0.0_f64; nn];
        let mut piv_lane = vec![0u32; n];
        let mut r_scratch = vec![0.0_f64; n];
        let mut dx_scratch = vec![0.0_f64; n];
        let mut x_cand_scratch = vec![0.0_f64; n];
        let mut solved = 0usize;
        let mut polished = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_gpu_ms = 0.0_f32;
        let mut any_ms = false;

        let pack_real_soa =
            |start: usize, end: usize, pm: &mut PinnedHostBuffer, pr: &mut PinnedHostBuffer| {
                let count = end - start;
                match prec {
                    HipGpuPrecision::Fp32 => {
                        let dst_m = pm.as_mut_slice::<f32>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, &v) in src.iter().enumerate() {
                                dst_m[e * count + local] = v as f32;
                            }
                        }
                        let dst_r = pr.as_mut_slice::<f32>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, &v) in src.iter().enumerate() {
                                dst_r[r * count + local] = v as f32;
                            }
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let dst_m = pm.as_mut_slice::<[f32; 2]>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, &v) in src.iter().enumerate() {
                                dst_m[e * count + local] = f64_to_ds(v);
                            }
                        }
                        let dst_r = pr.as_mut_slice::<[f32; 2]>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, &v) in src.iter().enumerate() {
                                dst_r[r * count + local] = f64_to_ds(v);
                            }
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let dst_m = pm.as_mut_slice::<f64>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, &v) in src.iter().enumerate() {
                                dst_m[e * count + local] = v;
                            }
                        }
                        let dst_r = pr.as_mut_slice::<f64>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, &v) in src.iter().enumerate() {
                                dst_r[r * count + local] = v;
                            }
                        }
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }
            };

        let mut consume_real_chunk = |start: usize,
                                      end: usize,
                                      pm: &PinnedHostBuffer,
                                      pr: &PinnedHostBuffer,
                                      pp: &PinnedHostBuffer,
                                      ps: &PinnedHostBuffer| {
            let count = end - start;
            let status_slice = ps.as_slice::<u32>(count);
            let piv_soa = if need_factors {
                Some(pp.as_slice::<u32>(n * count))
            } else {
                None
            };
            let target = 8.0 * (n as f64) * f64::EPSILON;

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
                        let r_soa = pr.as_slice::<f32>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            *dst = f64::from(r_soa[r * count + local]);
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let r_soa = pr.as_slice::<[f32; 2]>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            *dst = ds_to_f64(r_soa[r * count + local]);
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let r_soa = pr.as_slice::<f64>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            *dst = r_soa[r * count + local];
                        }
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }

                let a_orig = &matrices[idx * nn..(idx + 1) * nn];
                let b_orig = &orig_rhs[idx * n..(idx + 1) * n];
                let mut berr = real_backward_error(n, a_orig, b_orig, x);
                if need_factors {
                    polished += 1;
                    if berr > target {
                        // Unpack factored SoA LU + pivots ONLY when refinement step is actually needed.
                        match prec {
                            HipGpuPrecision::Fp32 => {
                                let m_soa = pm.as_slice::<f32>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    *dst = f64::from(m_soa[e * count + local]);
                                }
                            }
                            HipGpuPrecision::DoubleSingle => {
                                let m_soa = pm.as_slice::<[f32; 2]>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    *dst = ds_to_f64(m_soa[e * count + local]);
                                }
                            }
                            HipGpuPrecision::Fp64 => {
                                let m_soa = pm.as_slice::<f64>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    *dst = m_soa[e * count + local];
                                }
                            }
                            HipGpuPrecision::Auto => unreachable!(),
                        }
                        if let Some(p_soa) = piv_soa {
                            for (r, dst) in piv_lane.iter_mut().enumerate() {
                                *dst = p_soa[r * count + local];
                            }
                        }
                        berr = polish_real_f64_scratch(
                            n,
                            a_orig,
                            b_orig,
                            &lu_host_buf,
                            &piv_lane,
                            x,
                            self.polish_steps,
                            berr,
                            target,
                            &mut r_scratch,
                            &mut dx_scratch,
                            &mut x_cand_scratch,
                        );
                    }
                }
                max_berr = max_berr.max(berr);
                solved += 1;
            }
        };

        if chunks.len() == 1 {
            let (start, end) = chunks[0];
            let count = end - start;
            let mut pf = PooledFlight::checkout(ctx)?;
            pack_real_soa(start, end, &mut pin_mat[0], &mut pin_rhs[0]);

            let mat_bytes = count * nn * scalar_bytes;
            let rhs_bytes = count * n * scalar_bytes;
            let piv_bytes = count * n * 4;
            let st_bytes = count * 4;
            let params = BatchedDenseLuParams {
                n: n as u32,
                batch_size: count as u32,
                stride: count as u32,
                min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                min_pivot_f64: self.min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(5);
            args.push_buffer(&dev_mat[0])
                .push_buffer(&dev_rhs[0])
                .push_buffer(&dev_piv[0])
                .push_buffer(&dev_st[0])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            let fl = pf.flight();
            // SAFETY: Arena leases outlive `pf` and synchronize before host readback.
            unsafe {
                fl.upload_async(&pin_mat[0], &mut dev_mat[0], mat_bytes)?;
                fl.upload_async(&pin_rhs[0], &mut dev_rhs[0], rhs_bytes)?;
                fl.record_start()?;
                fl.launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                fl.record_end()?;
                if need_factors {
                    fl.download_async(&dev_mat[0], &mut pin_mat[0], mat_bytes)?;
                    fl.download_async(&dev_piv[0], &mut pin_piv[0], piv_bytes)?;
                }
                fl.download_async(&dev_rhs[0], &mut pin_rhs[0], rhs_bytes)?;
                fl.download_async(&dev_st[0], &mut pin_st[0], st_bytes)?;
            }
            fl.synchronize()?;
            if let Ok(ms) = fl.elapsed_ms()
                && ms.is_finite()
                && ms >= 0.0
            {
                total_gpu_ms += ms;
                any_ms = true;
            }
            pf.mark_clean();
            consume_real_chunk(
                start,
                end,
                &pin_mat[0],
                &pin_rhs[0],
                &pin_piv[0],
                &pin_st[0],
            );
        } else {
            // 3-stream triple-buffered pipeline overlapping H2D / Compute / D2H / Zen 5 FP64 polish!
            let mut streams = PooledTripleStreams::checkout(ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for (ci, &(start, end)) in chunks.iter().enumerate() {
                let slot = ci % num_slots;
                if let Some((p_start, p_end)) = in_flight[slot].take() {
                    let ring = streams.ring();
                    ring.d2h_done[slot].synchronize()?;
                    if let Ok(ms) =
                        ring.compute_done[slot].elapsed_ms_since(&ring.compute_start[slot])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_gpu_ms += ms;
                        any_ms = true;
                    }
                    consume_real_chunk(
                        p_start,
                        p_end,
                        &pin_mat[slot],
                        &pin_rhs[slot],
                        &pin_piv[slot],
                        &pin_st[slot],
                    );
                }

                pack_real_soa(start, end, &mut pin_mat[slot], &mut pin_rhs[slot]);
                let count = end - start;
                let mat_bytes = count * nn * scalar_bytes;
                let rhs_bytes = count * n * scalar_bytes;
                let piv_bytes = count * n * 4;
                let st_bytes = count * 4;
                let params = BatchedDenseLuParams {
                    n: n as u32,
                    batch_size: count as u32,
                    stride: count as u32,
                    min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                    min_pivot_f64: self.min_pivot,
                };
                let mut args = HipKernelArgs::with_capacity(5);
                args.push_buffer(&dev_mat[slot])
                    .push_buffer(&dev_rhs[slot])
                    .push_buffer(&dev_piv[slot])
                    .push_buffer(&dev_st[slot])
                    .push_pod(&params);
                let blk = pipe.recommended_1d_block_size(count);
                let ring = streams.ring();

                // SAFETY: Slot `slot` is exclusively idle (drained above), cross-stream events
                // enforce H2D -> Compute -> D2H ordering, and `streams` synchronizes on drop.
                unsafe {
                    ring.h2d
                        .upload_async(&pin_mat[slot], &mut dev_mat[slot], mat_bytes)?;
                    ring.h2d
                        .upload_async(&pin_rhs[slot], &mut dev_rhs[slot], rhs_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[slot])?;

                    ring.compute.wait_event(&ring.h2d_done[slot])?;
                    ring.compute.record_event(&ring.compute_start[slot])?;
                    ring.compute.launch(
                        pipe,
                        Dim3::grid_1d_for(count as u32, blk),
                        Dim3::new_1d(blk),
                        0,
                        &args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[slot])?;

                    ring.d2h.wait_event(&ring.compute_done[slot])?;
                    if need_factors {
                        ring.d2h
                            .download_async(&dev_mat[slot], &mut pin_mat[slot], mat_bytes)?;
                        ring.d2h
                            .download_async(&dev_piv[slot], &mut pin_piv[slot], piv_bytes)?;
                    }
                    ring.d2h
                        .download_async(&dev_rhs[slot], &mut pin_rhs[slot], rhs_bytes)?;
                    ring.d2h
                        .download_async(&dev_st[slot], &mut pin_st[slot], st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[slot])?;
                }
                in_flight[slot] = Some((start, end));
            }

            let first_tail = chunks.len().saturating_sub(num_slots);
            for tail_ci in first_tail..chunks.len() {
                let slot = tail_ci % num_slots;
                if let Some((p_start, p_end)) = in_flight[slot].take() {
                    let ring = streams.ring();
                    ring.d2h_done[slot].synchronize()?;
                    if let Ok(ms) =
                        ring.compute_done[slot].elapsed_ms_since(&ring.compute_start[slot])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_gpu_ms += ms;
                        any_ms = true;
                    }
                    consume_real_chunk(
                        p_start,
                        p_end,
                        &pin_mat[slot],
                        &pin_rhs[slot],
                        &pin_piv[slot],
                        &pin_st[slot],
                    );
                }
            }
            streams.mark_clean();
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
        let elem_bytes = dense_elem_bytes(prec, true);
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &pipes.cplx_f32,
            HipGpuPrecision::DoubleSingle => &pipes.cplx_ds,
            HipGpuPrecision::Fp64 => &pipes.cplx_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };

        let nn = n * n;
        let max_chunk = self.chunk_size.min(batch).max(1);
        let chunks: Vec<(usize, usize)> = (0..batch)
            .step_by(max_chunk)
            .map(|start| (start, (start + max_chunk).min(batch)))
            .collect();
        let num_slots = chunks.len().min(3);
        let need_factors = self.polish_steps > 0;

        let mut pin_mat = Vec::with_capacity(num_slots);
        let mut pin_rhs = Vec::with_capacity(num_slots);
        let mut pin_piv = Vec::with_capacity(num_slots);
        let mut pin_st = Vec::with_capacity(num_slots);
        let mut dev_mat = Vec::with_capacity(num_slots);
        let mut dev_rhs = Vec::with_capacity(num_slots);
        let mut dev_piv = Vec::with_capacity(num_slots);
        let mut dev_st = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            pin_mat.push(lease_arena_pinned_bytes(ctx, max_chunk * nn * elem_bytes)?);
            pin_rhs.push(lease_arena_pinned_bytes(ctx, max_chunk * n * elem_bytes)?);
            pin_piv.push(lease_arena_pinned_bytes(ctx, max_chunk * n * 4)?);
            pin_st.push(lease_arena_pinned_bytes(ctx, max_chunk * 4)?);
            dev_mat.push(lease_arena_device_bytes(ctx, max_chunk * nn * elem_bytes)?);
            dev_rhs.push(lease_arena_device_bytes(ctx, max_chunk * n * elem_bytes)?);
            dev_piv.push(lease_arena_device_bytes(ctx, max_chunk * n * 4)?);
            dev_st.push(lease_arena_device_bytes(ctx, max_chunk * 4)?);
        }

        let orig_rhs = rhs_out.to_vec();
        let mut lu_host_buf = vec![Complex64::new(0.0, 0.0); nn];
        let mut piv_lane = vec![0u32; n];
        let mut r_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut dx_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut x_cand_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut x_abs_scratch = vec![0.0_f64; n];
        let mut solved = 0usize;
        let mut polished = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_gpu_ms = 0.0_f32;
        let mut any_ms = false;

        let pack_cplx_soa =
            |start: usize, end: usize, pm: &mut PinnedHostBuffer, pr: &mut PinnedHostBuffer| {
                let count = end - start;
                match prec {
                    HipGpuPrecision::Fp32 => {
                        let dst_m = pm.as_mut_slice::<[f32; 2]>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, s) in src.iter().enumerate() {
                                dst_m[e * count + local] = [s.re as f32, s.im as f32];
                            }
                        }
                        let dst_r = pr.as_mut_slice::<[f32; 2]>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, s) in src.iter().enumerate() {
                                dst_r[r * count + local] = [s.re as f32, s.im as f32];
                            }
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let dst_m = pm.as_mut_slice::<[f32; 4]>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, s) in src.iter().enumerate() {
                                dst_m[e * count + local] = c64_to_dsc(s.re, s.im);
                            }
                        }
                        let dst_r = pr.as_mut_slice::<[f32; 4]>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, s) in src.iter().enumerate() {
                                dst_r[r * count + local] = c64_to_dsc(s.re, s.im);
                            }
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let dst_m = pm.as_mut_slice::<[f64; 2]>(nn * count);
                        for local in 0..count {
                            let src = &matrices[(start + local) * nn..(start + local + 1) * nn];
                            for (e, s) in src.iter().enumerate() {
                                dst_m[e * count + local] = [s.re, s.im];
                            }
                        }
                        let dst_r = pr.as_mut_slice::<[f64; 2]>(n * count);
                        for local in 0..count {
                            let src = &orig_rhs[(start + local) * n..(start + local + 1) * n];
                            for (r, s) in src.iter().enumerate() {
                                dst_r[r * count + local] = [s.re, s.im];
                            }
                        }
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }
            };

        let mut consume_cplx_chunk = |start: usize,
                                      end: usize,
                                      pm: &PinnedHostBuffer,
                                      pr: &PinnedHostBuffer,
                                      pp: &PinnedHostBuffer,
                                      ps: &PinnedHostBuffer| {
            let count = end - start;
            let status_slice = ps.as_slice::<u32>(count);
            let piv_soa = if need_factors {
                Some(pp.as_slice::<u32>(n * count))
            } else {
                None
            };
            let target = 8.0 * (n as f64) * f64::EPSILON;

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
                        let r_soa = pr.as_slice::<[f32; 2]>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            let v = r_soa[r * count + local];
                            *dst = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                    }
                    HipGpuPrecision::DoubleSingle => {
                        let r_soa = pr.as_slice::<[f32; 4]>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            let (re, im) = dsc_to_c64(r_soa[r * count + local]);
                            *dst = Complex64::new(re, im);
                        }
                    }
                    HipGpuPrecision::Fp64 => {
                        let r_soa = pr.as_slice::<[f64; 2]>(n * count);
                        for (r, dst) in x.iter_mut().enumerate() {
                            let v = r_soa[r * count + local];
                            *dst = Complex64::new(v[0], v[1]);
                        }
                    }
                    HipGpuPrecision::Auto => unreachable!(),
                }

                let a_orig = &matrices[idx * nn..(idx + 1) * nn];
                let b_orig = &orig_rhs[idx * n..(idx + 1) * n];
                let mut berr =
                    complex_backward_error_fast(n, a_orig, b_orig, x, &mut x_abs_scratch);
                if need_factors {
                    polished += 1;
                    if berr > target {
                        match prec {
                            HipGpuPrecision::Fp32 => {
                                let m_soa = pm.as_slice::<[f32; 2]>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    let v = m_soa[e * count + local];
                                    *dst = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                                }
                            }
                            HipGpuPrecision::DoubleSingle => {
                                let m_soa = pm.as_slice::<[f32; 4]>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    let (re, im) = dsc_to_c64(m_soa[e * count + local]);
                                    *dst = Complex64::new(re, im);
                                }
                            }
                            HipGpuPrecision::Fp64 => {
                                let m_soa = pm.as_slice::<[f64; 2]>(nn * count);
                                for (e, dst) in lu_host_buf.iter_mut().enumerate() {
                                    let v = m_soa[e * count + local];
                                    *dst = Complex64::new(v[0], v[1]);
                                }
                            }
                            HipGpuPrecision::Auto => unreachable!(),
                        }
                        if let Some(p_soa) = piv_soa {
                            for (r, dst) in piv_lane.iter_mut().enumerate() {
                                *dst = p_soa[r * count + local];
                            }
                        }
                        berr = polish_complex_f64_scratch(
                            n,
                            a_orig,
                            b_orig,
                            &lu_host_buf,
                            &piv_lane,
                            x,
                            self.polish_steps,
                            berr,
                            target,
                            &mut r_scratch,
                            &mut dx_scratch,
                            &mut x_cand_scratch,
                            &mut x_abs_scratch,
                        );
                    }
                }
                max_berr = max_berr.max(berr);
                solved += 1;
            }
        };

        if chunks.len() == 1 {
            let (start, end) = chunks[0];
            let count = end - start;
            let mut pf = PooledFlight::checkout(ctx)?;
            pack_cplx_soa(start, end, &mut pin_mat[0], &mut pin_rhs[0]);

            let mat_bytes = count * nn * elem_bytes;
            let rhs_bytes = count * n * elem_bytes;
            let piv_bytes = count * n * 4;
            let st_bytes = count * 4;
            let params = BatchedDenseLuParams {
                n: n as u32,
                batch_size: count as u32,
                stride: count as u32,
                min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                min_pivot_f64: self.min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(5);
            args.push_buffer(&dev_mat[0])
                .push_buffer(&dev_rhs[0])
                .push_buffer(&dev_piv[0])
                .push_buffer(&dev_st[0])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            let fl = pf.flight();
            // SAFETY: Arena leases outlive `pf` and synchronize before host readback.
            unsafe {
                fl.upload_async(&pin_mat[0], &mut dev_mat[0], mat_bytes)?;
                fl.upload_async(&pin_rhs[0], &mut dev_rhs[0], rhs_bytes)?;
                fl.record_start()?;
                fl.launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                fl.record_end()?;
                if need_factors {
                    fl.download_async(&dev_mat[0], &mut pin_mat[0], mat_bytes)?;
                    fl.download_async(&dev_piv[0], &mut pin_piv[0], piv_bytes)?;
                }
                fl.download_async(&dev_rhs[0], &mut pin_rhs[0], rhs_bytes)?;
                fl.download_async(&dev_st[0], &mut pin_st[0], st_bytes)?;
            }
            fl.synchronize()?;
            if let Ok(ms) = fl.elapsed_ms()
                && ms.is_finite()
                && ms >= 0.0
            {
                total_gpu_ms += ms;
                any_ms = true;
            }
            pf.mark_clean();
            consume_cplx_chunk(
                start,
                end,
                &pin_mat[0],
                &pin_rhs[0],
                &pin_piv[0],
                &pin_st[0],
            );
        } else {
            let mut streams = PooledTripleStreams::checkout(ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for (ci, &(start, end)) in chunks.iter().enumerate() {
                let slot = ci % num_slots;
                if let Some((p_start, p_end)) = in_flight[slot].take() {
                    let ring = streams.ring();
                    ring.d2h_done[slot].synchronize()?;
                    if let Ok(ms) =
                        ring.compute_done[slot].elapsed_ms_since(&ring.compute_start[slot])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_gpu_ms += ms;
                        any_ms = true;
                    }
                    consume_cplx_chunk(
                        p_start,
                        p_end,
                        &pin_mat[slot],
                        &pin_rhs[slot],
                        &pin_piv[slot],
                        &pin_st[slot],
                    );
                }

                pack_cplx_soa(start, end, &mut pin_mat[slot], &mut pin_rhs[slot]);
                let count = end - start;
                let mat_bytes = count * nn * elem_bytes;
                let rhs_bytes = count * n * elem_bytes;
                let piv_bytes = count * n * 4;
                let st_bytes = count * 4;
                let params = BatchedDenseLuParams {
                    n: n as u32,
                    batch_size: count as u32,
                    stride: count as u32,
                    min_pivot_f32: (self.min_pivot as f32).max(1e-30),
                    min_pivot_f64: self.min_pivot,
                };
                let mut args = HipKernelArgs::with_capacity(5);
                args.push_buffer(&dev_mat[slot])
                    .push_buffer(&dev_rhs[slot])
                    .push_buffer(&dev_piv[slot])
                    .push_buffer(&dev_st[slot])
                    .push_pod(&params);
                let blk = pipe.recommended_1d_block_size(count);
                let ring = streams.ring();

                // SAFETY: Slot `slot` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d
                        .upload_async(&pin_mat[slot], &mut dev_mat[slot], mat_bytes)?;
                    ring.h2d
                        .upload_async(&pin_rhs[slot], &mut dev_rhs[slot], rhs_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[slot])?;

                    ring.compute.wait_event(&ring.h2d_done[slot])?;
                    ring.compute.record_event(&ring.compute_start[slot])?;
                    ring.compute.launch(
                        pipe,
                        Dim3::grid_1d_for(count as u32, blk),
                        Dim3::new_1d(blk),
                        0,
                        &args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[slot])?;

                    ring.d2h.wait_event(&ring.compute_done[slot])?;
                    if need_factors {
                        ring.d2h
                            .download_async(&dev_mat[slot], &mut pin_mat[slot], mat_bytes)?;
                        ring.d2h
                            .download_async(&dev_piv[slot], &mut pin_piv[slot], piv_bytes)?;
                    }
                    ring.d2h
                        .download_async(&dev_rhs[slot], &mut pin_rhs[slot], rhs_bytes)?;
                    ring.d2h
                        .download_async(&dev_st[slot], &mut pin_st[slot], st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[slot])?;
                }
                in_flight[slot] = Some((start, end));
            }

            let first_tail = chunks.len().saturating_sub(num_slots);
            for tail_ci in first_tail..chunks.len() {
                let slot = tail_ci % num_slots;
                if let Some((p_start, p_end)) = in_flight[slot].take() {
                    let ring = streams.ring();
                    ring.d2h_done[slot].synchronize()?;
                    if let Ok(ms) =
                        ring.compute_done[slot].elapsed_ms_since(&ring.compute_start[slot])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_gpu_ms += ms;
                        any_ms = true;
                    }
                    consume_cplx_chunk(
                        p_start,
                        p_end,
                        &pin_mat[slot],
                        &pin_rhs[slot],
                        &pin_piv[slot],
                        &pin_st[slot],
                    );
                }
            }
            streams.mark_clean();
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
        let mut b_orig = vec![0.0_f64; n];
        let mut solved = 0usize;
        let mut max_berr = 0.0_f64;
        for (b, ok_slot) in ok_lanes.iter_mut().enumerate() {
            let a_orig = &matrices[b * nn..(b + 1) * nn];
            work.copy_from_slice(a_orig);
            let x = &mut rhs_out[b * n..(b + 1) * n];
            b_orig.copy_from_slice(x);
            let ok = cpu_lu_solve_real(n, &mut work, x, &mut piv, self.min_pivot);
            *ok_slot = ok;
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
        let mut b_orig = vec![Complex64::new(0.0, 0.0); n];
        let mut x_abs = vec![0.0_f64; n];
        let mut solved = 0usize;
        let mut max_berr = 0.0_f64;
        for (b, ok_slot) in ok_lanes.iter_mut().enumerate() {
            let a_orig = &matrices[b * nn..(b + 1) * nn];
            work.copy_from_slice(a_orig);
            let x = &mut rhs_out[b * n..(b + 1) * n];
            b_orig.copy_from_slice(x);
            let ok = cpu_lu_solve_complex(n, &mut work, x, &mut piv, self.min_pivot);
            *ok_slot = ok;
            if ok {
                let berr = complex_backward_error_fast(n, a_orig, &b_orig, x, &mut x_abs);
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

#[inline]
fn cabs_fast(z: Complex64) -> f64 {
    let ax = z.re.abs();
    let ay = z.im.abs();
    let m = ax.max(ay);
    if (1e-150..1e150).contains(&m) {
        (z.re * z.re + z.im * z.im).sqrt()
    } else {
        z.re.hypot(z.im)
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
            abs_ax = row[c].abs().mul_add(x[c].abs(), abs_ax);
        }
        let res = (b[r] - ax).abs();
        if abs_ax > 0.0 {
            max_rel = max_rel.max(res / abs_ax);
        }
    }
    max_rel
}

#[allow(clippy::too_many_arguments)]
fn polish_real_f64_scratch(
    n: usize,
    a: &[f64],
    b: &[f64],
    lu: &[f64],
    piv: &[u32],
    x: &mut [f64],
    steps: usize,
    mut berr: f64,
    target: f64,
    r_vec: &mut [f64],
    dx: &mut [f64],
    x_cand: &mut [f64],
) -> f64 {
    for _ in 0..steps {
        if berr <= target {
            break;
        }
        for r in 0..n {
            let mut ax = 0.0_f64;
            let row = &a[r * n..(r + 1) * n];
            for c in 0..n {
                ax = row[c].mul_add(x[c], ax);
            }
            r_vec[r] = b[r] - ax;
        }
        for i in 0..n {
            dx[i] = r_vec[piv[i] as usize];
        }
        for r in 1..n {
            let mut s = dx[r];
            let row = &lu[r * n..(r + 1) * n];
            for c in 0..r {
                s = (-row[c]).mul_add(dx[c], s);
            }
            dx[r] = s;
        }
        for k in (0..n).rev() {
            let mut s = dx[k];
            let row = &lu[k * n..(k + 1) * n];
            for c in (k + 1)..n {
                s = (-row[c]).mul_add(dx[c], s);
            }
            let d = row[k];
            if !d.is_finite() || d == 0.0 {
                break;
            }
            dx[k] = s / d;
        }
        for i in 0..n {
            x_cand[i] = x[i] + dx[i];
        }
        let new_berr = real_backward_error(n, a, b, x_cand);
        if new_berr < berr {
            x.copy_from_slice(x_cand);
            berr = new_berr;
        } else {
            break;
        }
    }
    berr
}

fn complex_backward_error_fast(
    n: usize,
    a: &[Complex64],
    b: &[Complex64],
    x: &[Complex64],
    x_abs: &mut [f64],
) -> f64 {
    for c in 0..n {
        x_abs[c] = cabs_fast(x[c]);
    }
    let mut max_rel = 0.0_f64;
    for r in 0..n {
        let mut ax_re = 0.0_f64;
        let mut ax_im = 0.0_f64;
        let mut abs_ax = cabs_fast(b[r]);
        let row = &a[r * n..(r + 1) * n];
        for c in 0..n {
            let ac = row[c];
            let xc = x[c];
            ax_re = ac.re.mul_add(xc.re, ax_re) - ac.im * xc.im;
            ax_im = ac.re.mul_add(xc.im, ax_im) + ac.im * xc.re;
            abs_ax = cabs_fast(ac).mul_add(x_abs[c], abs_ax);
        }
        let res = cabs_fast(Complex64::new(b[r].re - ax_re, b[r].im - ax_im));
        if abs_ax > 0.0 {
            max_rel = max_rel.max(res / abs_ax);
        }
    }
    max_rel
}

#[allow(clippy::too_many_arguments)]
fn polish_complex_f64_scratch(
    n: usize,
    a: &[Complex64],
    b: &[Complex64],
    lu: &[Complex64],
    piv: &[u32],
    x: &mut [Complex64],
    steps: usize,
    mut berr: f64,
    target: f64,
    r_vec: &mut [Complex64],
    dx: &mut [Complex64],
    x_cand: &mut [Complex64],
    x_abs: &mut [f64],
) -> f64 {
    for _ in 0..steps {
        if berr <= target {
            break;
        }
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
            let row = &lu[r * n..(r + 1) * n];
            for c in 0..r {
                s -= row[c] * dx[c];
            }
            dx[r] = s;
        }
        for k in (0..n).rev() {
            let mut s = dx[k];
            let row = &lu[k * n..(k + 1) * n];
            for c in (k + 1)..n {
                s -= row[c] * dx[c];
            }
            let d = row[k];
            if !d.re.is_finite() || !d.im.is_finite() || (d.re.abs() + d.im.abs()) == 0.0 {
                break;
            }
            dx[k] = s / d;
        }
        for i in 0..n {
            x_cand[i] = x[i] + dx[i];
        }
        let new_berr = complex_backward_error_fast(n, a, b, x_cand, x_abs);
        if new_berr < berr {
            x.copy_from_slice(x_cand);
            berr = new_berr;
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
        let mut max_v = a[k * n + k].re.abs() + a[k * n + k].im.abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].re.abs() + a[r * n + k].im.abs();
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
        let dm = d.re.abs() + d.im.abs();
        if !dm.is_finite() || dm <= min_pivot {
            return false;
        }
        x[k] = s / d;
    }
    true
}
