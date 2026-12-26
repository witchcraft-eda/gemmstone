//! AMD HIP GPU lockstep SoA execution engine for [`BatchRefactorTape`] supporting real (`f64`)
//! and complex (`Complex64`) batched sparse LU refactorization and triangular solves in `Fp32`,
//! ~48-bit `DoubleSingle` (`ds_float2`), or native `Fp64` (`Auto` picks `DoubleSingle` on RDNA
//! and `Fp64` on CDNA), using [`cauldrun_hip::HipArena`] zero-allocation pooling, 3-stream
//! triple-buffered [`cauldrun_hip::HipFlight`] pipelining overlapped with Zen 5 `FP64`
//! iterative-refinement polish, reusable VRAM-resident [`HipBatchedTapedWorkspace`] (with
//! `HipGraphExec` caching for repeated Monte Carlo / Newton solves), and transparent CPU fallback
//! when `CAULDRUN_DISABLE_HIP=1`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight,
    HipGraphExec, HipKernelArgs, HipPipeline, HipPod, PinnedHostBuffer, c64_to_dsc, ds_to_f64,
    dsc_to_c64, f64_to_ds,
};
use gemmstone_core::{Complex64, SolveError};
use gemmstone_sparse::BatchRefactorTape;

use crate::kernels::{
    HipGpuPrecision, PooledFlight, PooledTripleStreams, hip_alloc_guard, hip_graph_capture_guard,
    lease_arena_device_bytes, lease_arena_pinned_bytes,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedTapedParams {
    n: u32,
    num_slots: u32,
    batch_size: u32,
    stride: u32,
    num_fwd_ops: u32,
    min_pivot_f32: f32,
    mode: u32,
    _pad: u32,
    min_pivot_f64: f64,
}

// SAFETY: `BatchedTapedParams` is `#[repr(C)]` of `u32`/`f32`/`f64` with explicit padding.
unsafe impl HipPod for BatchedTapedParams {}

const TAPED_COMMON_HIP: &str = r#"
struct TapeDivOp {
    unsigned int dst_slot;
    unsigned int piv_slot;
};

struct TapeFmaOp {
    unsigned int dst_slot;
    unsigned int l_slot;
    unsigned int u_slot;
};

struct TapeTriOp {
    unsigned int dst_row;
    unsigned int src_row;
    unsigned int slot;
};

struct BatchedTapedParams {
    unsigned int n;
    unsigned int num_slots;
    unsigned int batch_size;
    unsigned int stride;
    unsigned int num_fwd_ops;
    float min_pivot_f32;
    unsigned int mode;
    unsigned int _pad;
    double min_pivot_f64;
};
"#;

const TAPED_FAST_HIP: &str = r#"
extern "C" __global__ void taped_lu_real_f32(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float* slots,
    float* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            float piv = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) { ok = 0u; break; }
            float inv_piv = 1.0f / piv;
            if (!isfinite(inv_piv)) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                slots[(unsigned long long)div_ops[op].dst_slot * S + tid] *= inv_piv;
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                float lv = slots[(unsigned long long)fma_ops[op].l_slot * S + tid];
                float uv = slots[(unsigned long long)fma_ops[op].u_slot * S + tid];
                unsigned long long dst = (unsigned long long)fma_ops[op].dst_slot * S + tid;
                slots[dst] = fmaf(-lv, uv, slots[dst]);
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned long long dst = (unsigned long long)fwd_ops[op].dst_row * S + tid;
            unsigned long long src = (unsigned long long)fwd_ops[op].src_row * S + tid;
            float lv = slots[(unsigned long long)fwd_ops[op].slot * S + tid];
            rhs[dst] = fmaf(-lv, rhs[src], rhs[dst]);
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                float uv = slots[(unsigned long long)back_ops[op].slot * S + tid];
                float xv = rhs[(unsigned long long)back_ops[op].src_row * S + tid];
                sum = fmaf(-uv, xv, sum);
            }
            float diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(diag) || diag == 0.0f || fabsf(diag) < min_piv) { ok = 0u; break; }
            float xk = sum / diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

extern "C" __global__ void taped_lu_real_f64(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    double* slots,
    double* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            double piv = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(piv) || piv == 0.0 || fabs(piv) < min_piv) { ok = 0u; break; }
            double inv_piv = 1.0 / piv;
            if (!isfinite(inv_piv)) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                slots[(unsigned long long)div_ops[op].dst_slot * S + tid] *= inv_piv;
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                double lv = slots[(unsigned long long)fma_ops[op].l_slot * S + tid];
                double uv = slots[(unsigned long long)fma_ops[op].u_slot * S + tid];
                unsigned long long dst = (unsigned long long)fma_ops[op].dst_slot * S + tid;
                slots[dst] = fma(-lv, uv, slots[dst]);
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned long long dst = (unsigned long long)fwd_ops[op].dst_row * S + tid;
            unsigned long long src = (unsigned long long)fwd_ops[op].src_row * S + tid;
            double lv = slots[(unsigned long long)fwd_ops[op].slot * S + tid];
            rhs[dst] = fma(-lv, rhs[src], rhs[dst]);
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                double uv = slots[(unsigned long long)back_ops[op].slot * S + tid];
                double xv = rhs[(unsigned long long)back_ops[op].src_row * S + tid];
                sum = fma(-uv, xv, sum);
            }
            double diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(diag) || diag == 0.0 || fabs(diag) < min_piv) { ok = 0u; break; }
            double xk = sum / diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ float2 tc32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 tc32_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ float tc32_abs1(float2 a) {
    return fabsf(a.x) + fabsf(a.y);
}
__device__ __forceinline__ float2 tc32_div(float2 a, float2 b) {
    if (fabsf(b.x) >= fabsf(b.y)) {
        float r = b.y / b.x;
        float den = fmaf(b.y, r, b.x);
        return make_float2(fmaf(a.y, r, a.x) / den, fmaf(-a.x, r, a.y) / den);
    } else {
        float r = b.x / b.y;
        float den = fmaf(b.x, r, b.y);
        return make_float2(fmaf(a.x, r, a.y) / den, fmaf(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void taped_lu_cplx_f32(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            float2 piv = slots[(unsigned long long)diag_slots[k] * S + tid];
            float pm = tc32_abs1(piv);
            if (!isfinite(pm) || pm < min_piv || pm == 0.0f) { ok = 0u; break; }
            float2 inv_piv = tc32_div(make_float2(1.0f, 0.0f), piv);
            bool use_inv = isfinite(inv_piv.x) && isfinite(inv_piv.y);
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned long long d = (unsigned long long)div_ops[op].dst_slot * S + tid;
                slots[d] = use_inv ? tc32_mul(slots[d], inv_piv) : tc32_div(slots[d], piv);
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                float2 lv = slots[(unsigned long long)fma_ops[op].l_slot * S + tid];
                float2 uv = slots[(unsigned long long)fma_ops[op].u_slot * S + tid];
                unsigned long long dst = (unsigned long long)fma_ops[op].dst_slot * S + tid;
                slots[dst] = tc32_sub(slots[dst], tc32_mul(lv, uv));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned long long dst = (unsigned long long)fwd_ops[op].dst_row * S + tid;
            unsigned long long src = (unsigned long long)fwd_ops[op].src_row * S + tid;
            float2 lv = slots[(unsigned long long)fwd_ops[op].slot * S + tid];
            rhs[dst] = tc32_sub(rhs[dst], tc32_mul(lv, rhs[src]));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float2 sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                float2 uv = slots[(unsigned long long)back_ops[op].slot * S + tid];
                float2 xv = rhs[(unsigned long long)back_ops[op].src_row * S + tid];
                sum = tc32_sub(sum, tc32_mul(uv, xv));
            }
            float2 diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            float dm = tc32_abs1(diag);
            if (!isfinite(dm) || dm < min_piv || dm == 0.0f) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = tc32_div(sum, diag);
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ double2 tc64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 tc64_sub(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ double tc64_abs1(double2 a) {
    return fabs(a.x) + fabs(a.y);
}
__device__ __forceinline__ double2 tc64_div(double2 a, double2 b) {
    if (fabs(b.x) >= fabs(b.y)) {
        double r = b.y / b.x;
        double den = fma(b.y, r, b.x);
        return make_double2(fma(a.y, r, a.x) / den, fma(-a.x, r, a.y) / den);
    } else {
        double r = b.x / b.y;
        double den = fma(b.x, r, b.y);
        return make_double2(fma(a.x, r, a.y) / den, fma(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void taped_lu_cplx_f64(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    double2* slots,
    double2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            double2 piv = slots[(unsigned long long)diag_slots[k] * S + tid];
            double pm = tc64_abs1(piv);
            if (!isfinite(pm) || pm < min_piv || pm == 0.0) { ok = 0u; break; }
            double2 inv_piv = tc64_div(make_double2(1.0, 0.0), piv);
            bool use_inv = isfinite(inv_piv.x) && isfinite(inv_piv.y);
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned long long d = (unsigned long long)div_ops[op].dst_slot * S + tid;
                slots[d] = use_inv ? tc64_mul(slots[d], inv_piv) : tc64_div(slots[d], piv);
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                double2 lv = slots[(unsigned long long)fma_ops[op].l_slot * S + tid];
                double2 uv = slots[(unsigned long long)fma_ops[op].u_slot * S + tid];
                unsigned long long dst = (unsigned long long)fma_ops[op].dst_slot * S + tid;
                slots[dst] = tc64_sub(slots[dst], tc64_mul(lv, uv));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned long long dst = (unsigned long long)fwd_ops[op].dst_row * S + tid;
            unsigned long long src = (unsigned long long)fwd_ops[op].src_row * S + tid;
            double2 lv = slots[(unsigned long long)fwd_ops[op].slot * S + tid];
            rhs[dst] = tc64_sub(rhs[dst], tc64_mul(lv, rhs[src]));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double2 sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                double2 uv = slots[(unsigned long long)back_ops[op].slot * S + tid];
                double2 xv = rhs[(unsigned long long)back_ops[op].src_row * S + tid];
                sum = tc64_sub(sum, tc64_mul(uv, xv));
            }
            double2 diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            double dm = tc64_abs1(diag);
            if (!isfinite(dm) || dm < min_piv || dm == 0.0) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = tc64_div(sum, diag);
        }
    }
    status_out[tid] = ok;
}
"#;

const TAPED_DS_BODY_HIP: &str = r#"
extern "C" __global__ void taped_lu_real_ds(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            float2 piv = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(piv.x) || !isfinite(piv.y) || piv.x == 0.0f || fabsf(piv.x) < min_piv) {
                ok = 0u; break;
            }
            float2 inv_piv = ds_div(ds_make(1.0f, 0.0f), piv);
            if (!isfinite(inv_piv.x) || !isfinite(inv_piv.y)) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned long long d = (unsigned long long)div_ops[op].dst_slot * S + tid;
                slots[d] = ds_mul(slots[d], inv_piv);
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                float2 lv = slots[(unsigned long long)fma_ops[op].l_slot * S + tid];
                float2 uv = slots[(unsigned long long)fma_ops[op].u_slot * S + tid];
                unsigned long long dst = (unsigned long long)fma_ops[op].dst_slot * S + tid;
                slots[dst] = ds_sub(slots[dst], ds_mul(lv, uv));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned long long dst = (unsigned long long)fwd_ops[op].dst_row * S + tid;
            unsigned long long src = (unsigned long long)fwd_ops[op].src_row * S + tid;
            float2 lv = slots[(unsigned long long)fwd_ops[op].slot * S + tid];
            rhs[dst] = ds_sub(rhs[dst], ds_mul(lv, rhs[src]));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float2 sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                float2 uv = slots[(unsigned long long)back_ops[op].slot * S + tid];
                float2 xv = rhs[(unsigned long long)back_ops[op].src_row * S + tid];
                sum = ds_sub(sum, ds_mul(uv, xv));
            }
            float2 diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(diag.x) || !isfinite(diag.y) || diag.x == 0.0f || fabsf(diag.x) < min_piv) {
                ok = 0u; break;
            }
            float2 xk = ds_div(sum, diag);
            if (!isfinite(xk.x) || !isfinite(xk.y)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ ds_complex tf4_to_dsc(float4 v) {
    return dsc_make(ds_make(v.x, v.y), ds_make(v.z, v.w));
}
__device__ __forceinline__ float4 tdsc_to_f4(ds_complex z) {
    return make_float4(z.re.x, z.re.y, z.im.x, z.im.y);
}

extern "C" __global__ void taped_lu_cplx_ds(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float4* slots,
    float4* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            ds_complex piv = tf4_to_dsc(slots[(unsigned long long)diag_slots[k] * S + tid]);
            float pm = fabsf(piv.re.x) + fabsf(piv.im.x);
            if (!isfinite(pm) || pm < min_piv || pm == 0.0f) { ok = 0u; break; }
            ds_complex inv_piv = dsc_div(dsc_from_f32(1.0f, 0.0f), piv);
            bool use_inv = isfinite(inv_piv.re.x) && isfinite(inv_piv.im.x);
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned long long d = (unsigned long long)div_ops[op].dst_slot * S + tid;
                ds_complex cur = tf4_to_dsc(slots[d]);
                slots[d] = tdsc_to_f4(use_inv ? dsc_mul(cur, inv_piv) : dsc_div(cur, piv));
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                ds_complex lv = tf4_to_dsc(slots[(unsigned long long)fma_ops[op].l_slot * S + tid]);
                ds_complex uv = tf4_to_dsc(slots[(unsigned long long)fma_ops[op].u_slot * S + tid]);
                unsigned long long dst = (unsigned long long)fma_ops[op].dst_slot * S + tid;
                slots[dst] = tdsc_to_f4(dsc_sub(tf4_to_dsc(slots[dst]), dsc_mul(lv, uv)));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned long long dst = (unsigned long long)fwd_ops[op].dst_row * S + tid;
            unsigned long long src = (unsigned long long)fwd_ops[op].src_row * S + tid;
            ds_complex lv = tf4_to_dsc(slots[(unsigned long long)fwd_ops[op].slot * S + tid]);
            rhs[dst] = tdsc_to_f4(dsc_sub(tf4_to_dsc(rhs[dst]), dsc_mul(lv, tf4_to_dsc(rhs[src]))));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            ds_complex sum = tf4_to_dsc(rhs[(unsigned long long)k * S + tid]);
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                ds_complex uv = tf4_to_dsc(slots[(unsigned long long)back_ops[op].slot * S + tid]);
                ds_complex xv = tf4_to_dsc(rhs[(unsigned long long)back_ops[op].src_row * S + tid]);
                sum = dsc_sub(sum, dsc_mul(uv, xv));
            }
            ds_complex diag = tf4_to_dsc(slots[(unsigned long long)diag_slots[k] * S + tid]);
            float dm = fabsf(diag.re.x) + fabsf(diag.im.x);
            if (!isfinite(dm) || dm < min_piv || dm == 0.0f) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = tdsc_to_f4(dsc_div(sum, diag));
        }
    }
    status_out[tid] = ok;
}
"#;

struct TapedLuPipelines {
    real_f32: Arc<HipPipeline>,
    real_f64: Arc<HipPipeline>,
    cplx_f32: Arc<HipPipeline>,
    cplx_f64: Arc<HipPipeline>,
    real_ds: Arc<HipPipeline>,
    cplx_ds: Arc<HipPipeline>,
}

static TAPED_LU_PIPES: OnceLock<Result<TapedLuPipelines, HipError>> = OnceLock::new();

fn taped_lu_pipelines(ctx: &HipContext) -> Result<&'static TapedLuPipelines, HipError> {
    let res = TAPED_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{TAPED_COMMON_HIP}\n{TAPED_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_fast_v2",
                &fast_src,
                &[
                    "taped_lu_real_f32",
                    "taped_lu_real_f64",
                    "taped_lu_cplx_f32",
                    "taped_lu_cplx_f64",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        let ds_src = format!("{DS_FLOAT2_HIP_HEADER}\n{TAPED_COMMON_HIP}\n{TAPED_DS_BODY_HIP}");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_ds_v2",
                &ds_src,
                &["taped_lu_real_ds", "taped_lu_cplx_ds"],
                &HipCompileOptions::strict_ieee(),
            )?
            .into_iter();
        Ok(TapedLuPipelines {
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
fn taped_elem_bytes(prec: HipGpuPrecision, is_complex: bool) -> usize {
    match (prec, is_complex) {
        (HipGpuPrecision::Fp32, false) => 4,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, false)
        | (HipGpuPrecision::Fp32, true) => 8,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, true) => 16,
        (HipGpuPrecision::Auto, _) => unreachable!(),
    }
}

/// Execution summary returned by [`HipBatchedTapedLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipBatchedTapedReport {
    /// Number of batch lanes whose pivots remained stable (`ok_lanes[t] == true`).
    pub stable_lanes: usize,
    /// `true` if the batch ran on AMD HIP GPU; `false` on CPU fallback.
    pub used_hip: bool,
    /// Resolved precision executed on the GPU (or `Fp64` on CPU fallback).
    pub precision: HipGpuPrecision,
    /// Maximum componentwise backward error when Zen 5 `FP64` polish was requested.
    pub max_backward_error: Option<f64>,
    /// Cumulative GPU elapsed milliseconds across flights, if measured.
    pub gpu_ms: Option<f32>,
}

/// Reusable VRAM-resident workspace for [`HipBatchedTapedLu`], keeping SoA factor `slots`, `rhs`,
/// and `status` buffers permanently resident in GPU VRAM across repeated Newton / Monte Carlo /
/// transient / AC iterations with zero per-call `hipMalloc` and automatic [`HipGraphExec`] caching.
pub struct HipBatchedTapedWorkspace {
    // Cached graph drops strictly BEFORE captured VRAM buffers.
    cached_graph: Option<(usize, u32, u64, HipGraphExec)>,
    flight: HipFlight,
    n: usize,
    num_slots: usize,
    capacity_lanes: usize,
    stride: usize,
    precision: HipGpuPrecision,
    is_complex: bool,
    slots_dev: HipBuffer,
    rhs_dev: HipBuffer,
    status_dev: HipBuffer,
    slots_pin: PinnedHostBuffer,
    rhs_pin: PinnedHostBuffer,
    status_pin: PinnedHostBuffer,
}

impl std::fmt::Debug for HipBatchedTapedWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedTapedWorkspace")
            .field("n", &self.n)
            .field("num_slots", &self.num_slots)
            .field("capacity_lanes", &self.capacity_lanes)
            .field("stride", &self.stride)
            .field("precision", &self.precision)
            .field("is_complex", &self.is_complex)
            .field("cached_graph", &self.cached_graph.is_some())
            .finish()
    }
}

impl HipBatchedTapedWorkspace {
    /// System dimension `n`.
    #[must_use]
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Number of sparse factor slots per lane.
    #[must_use]
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Maximum batch lanes allocated in this workspace.
    #[must_use]
    #[inline]
    pub fn capacity_lanes(&self) -> usize {
        self.capacity_lanes
    }

    /// SoA lane stride (`>= capacity_lanes`, aligned to `32` for coalesced `wave32` access).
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

    /// Return `true` when this workspace holds complex slots and RHS vectors.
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

    /// Borrow the VRAM-resident SoA factor-slot buffer (`slots[slot * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn slots_buffer(&self) -> &HipBuffer {
        &self.slots_dev
    }

    /// Mutably borrow the VRAM-resident SoA factor-slot buffer (e.g. for GPU MNA stamping kernels).
    #[inline]
    pub fn slots_buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.slots_dev
    }

    /// Borrow the VRAM-resident SoA RHS/solution buffer (`rhs[row * stride + lane]`).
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

    /// Borrow the VRAM-resident per-lane stability status buffer (`1` = stable, `0` = singular).
    #[must_use]
    #[inline]
    pub fn status_buffer(&self) -> &HipBuffer {
        &self.status_dev
    }

    /// Borrow the dedicated [`HipFlight`] owned by this workspace.
    #[must_use]
    #[inline]
    pub fn flight(&self) -> &HipFlight {
        &self.flight
    }

    /// Upload real SoA factor slots (`slots[slot * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_slots_f64(
        &mut self,
        slots: &[f64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || slots.len() < self.num_slots * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_slots_f64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.num_slots == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, false);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.slots_pin.as_mut_slice::<f32>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = v as f32;
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.slots_pin.as_mut_slice::<[f32; 2]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = f64_to_ds(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.slots_pin.as_mut_slice::<f64>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    dst[slot_i * s..slot_i * s + batch_size].copy_from_slice(
                        &slots[slot_i * host_stride..slot_i * host_stride + batch_size],
                    );
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight.upload_async(
                &self.slots_pin,
                &mut self.slots_dev,
                self.num_slots * s * elem,
            )?;
        }
        self.flight.synchronize()
    }

    /// Upload real SoA RHS vectors (`rhs[row * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_rhs_f64(
        &mut self,
        rhs: &[f64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_rhs_f64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, false);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.rhs_pin.as_mut_slice::<f32>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = v as f32;
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = f64_to_ds(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.rhs_pin.as_mut_slice::<f64>(self.n * s);
                for r in 0..self.n {
                    dst[r * s..r * s + batch_size]
                        .copy_from_slice(&rhs[r * host_stride..r * host_stride + batch_size]);
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download real SoA solution vectors from VRAM into `rhs_out[row * host_stride + lane]`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_rhs_f64(
        &mut self,
        rhs_out: &mut [f64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs_out.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::download_rhs_f64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, false);
        // SAFETY: Buffers are owned by `self` and synchronized below before host reads.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let src = self.rhs_pin.as_slice::<f32>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = f64::from(v);
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let src = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = ds_to_f64(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let src = self.rhs_pin.as_slice::<f64>(self.n * s);
                for r in 0..self.n {
                    rhs_out[r * host_stride..r * host_stride + batch_size]
                        .copy_from_slice(&src[r * s..r * s + batch_size]);
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Upload complex SoA factor slots (`slots[slot * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_slots_c64(
        &mut self,
        slots: &[Complex64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || slots.len() < self.num_slots * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_slots_c64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.num_slots == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, true);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.slots_pin.as_mut_slice::<[f32; 2]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re as f32, v.im as f32];
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.slots_pin.as_mut_slice::<[f32; 4]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = c64_to_dsc(v.re, v.im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.slots_pin.as_mut_slice::<[f64; 2]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re, v.im];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight.upload_async(
                &self.slots_pin,
                &mut self.slots_dev,
                self.num_slots * s * elem,
            )?;
        }
        self.flight.synchronize()
    }

    /// Upload complex SoA RHS vectors (`rhs[row * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_rhs_c64(
        &mut self,
        rhs: &[Complex64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_rhs_c64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, true);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re as f32, v.im as f32];
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.rhs_pin.as_mut_slice::<[f32; 4]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = c64_to_dsc(v.re, v.im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.rhs_pin.as_mut_slice::<[f64; 2]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re, v.im];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download complex SoA solution vectors from VRAM into `rhs_out[row * host_stride + lane]`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_rhs_c64(
        &mut self,
        rhs_out: &mut [Complex64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs_out.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::download_rhs_c64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, true);
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let src = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let src = self.rhs_pin.as_slice::<[f32; 4]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        let (re, im) = dsc_to_c64(v);
                        *d = Complex64::new(re, im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let src = self.rhs_pin.as_slice::<[f64; 2]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = Complex64::new(v[0], v[1]);
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Download per-lane pivot-stability flags into `ok_lanes` and return the count of stable lanes.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_status(&mut self, ok_lanes: &mut [bool]) -> Result<usize, HipError> {
        let count = ok_lanes.len();
        if count > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::download_status exceeds capacity".into(),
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
        let mut stable = 0usize;
        for (dst, &st) in ok_lanes
            .iter_mut()
            .zip(self.status_pin.as_slice::<u32>(count))
        {
            let ok = st == 1;
            *dst = ok;
            stable += usize::from(ok);
        }
        Ok(stable)
    }
}

struct UploadedHipTape {
    ctx: &'static HipContext,
    pipes: &'static TapedLuPipelines,
    diag_slots: HipBuffer,
    div_ptr: HipBuffer,
    div_ops: HipBuffer,
    fma_ptr: HipBuffer,
    fma_ops: HipBuffer,
    fwd_ops: HipBuffer,
    back_ptr: HipBuffer,
    back_ops: HipBuffer,
}

/// Reusable AMD HIP GPU / Zen 5 CPU executor for [`BatchRefactorTape`] (real & complex).
///
/// Uploads the compiled elimination & triangular-solve bytecode once into GPU VRAM when HIP is
/// available, supports `Fp32`, ~48-bit `DoubleSingle`, and native `Fp64` (`Auto` chooses
/// `DoubleSingle` on RDNA and `Fp64` on CDNA), pools staging buffers via
/// [`cauldrun_hip::HipArena`], overlaps H2D / GPU compute / D2H / Zen 5 `FP64` polish across
/// 3-stream triple-buffered [`cauldrun_hip::HipFlight`] chunks, provides VRAM-resident
/// [`HipBatchedTapedWorkspace`] execution (with `HipGraphExec` caching for repeated Monte Carlo
/// and Newton solves), and falls back transparently to CPU when HIP is unavailable or
/// `CAULDRUN_DISABLE_HIP=1`.
pub struct HipBatchedTapedLu {
    tape: BatchRefactorTape,
    gpu: Option<UploadedHipTape>,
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

fn upload_or_dummy<T: HipPod>(ctx: &HipContext, data: &[T]) -> Result<HipBuffer, HipError> {
    if data.is_empty() {
        ctx.alloc_device::<T>(1)
    } else {
        ctx.upload_device(data)
    }
}

impl HipBatchedTapedLu {
    /// Upload `tape` bytecode to AMD HIP GPU when available, retaining `tape` for CPU fallback
    /// and Zen 5 `FP64` iterative-refinement polish.
    #[must_use]
    pub fn new(tape: BatchRefactorTape) -> Self {
        let gpu = Self::try_upload(&tape).ok();
        Self { tape, gpu }
    }

    fn try_upload(tape: &BatchRefactorTape) -> Result<UploadedHipTape, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = taped_lu_pipelines(ctx)?;
        let _alloc_guard = hip_alloc_guard();
        let div_words: Vec<[u32; 2]> = tape
            .div_ops()
            .iter()
            .map(|o| [o.dst_slot, o.piv_slot])
            .collect();
        let fma_words: Vec<[u32; 3]> = tape
            .fma_ops()
            .iter()
            .map(|o| [o.dst_slot, o.l_slot, o.u_slot])
            .collect();
        let fwd_words: Vec<[u32; 3]> = tape
            .fwd_ops()
            .iter()
            .map(|o| [o.dst_row, o.src_row, o.slot])
            .collect();
        let back_words: Vec<[u32; 3]> = tape
            .back_ops()
            .iter()
            .map(|o| [o.dst_row, o.src_row, o.slot])
            .collect();
        Ok(UploadedHipTape {
            ctx,
            pipes,
            diag_slots: upload_or_dummy(ctx, tape.diag_slots())?,
            div_ptr: upload_or_dummy(ctx, tape.div_ptr())?,
            div_ops: upload_or_dummy(ctx, &div_words)?,
            fma_ptr: upload_or_dummy(ctx, tape.fma_ptr())?,
            fma_ops: upload_or_dummy(ctx, &fma_words)?,
            fwd_ops: upload_or_dummy(ctx, &fwd_words)?,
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
            cached_graph: None,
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
        let pipe = match (prec, is_complex) {
            (HipGpuPrecision::Fp32, false) => &gpu.pipes.real_f32,
            (HipGpuPrecision::DoubleSingle, false) => &gpu.pipes.real_ds,
            (HipGpuPrecision::Fp64, false) => &gpu.pipes.real_f64,
            (HipGpuPrecision::Fp32, true) => &gpu.pipes.cplx_f32,
            (HipGpuPrecision::DoubleSingle, true) => &gpu.pipes.cplx_ds,
            (HipGpuPrecision::Fp64, true) => &gpu.pipes.cplx_f64,
            (HipGpuPrecision::Auto, _) => unreachable!(),
        };
        let params = BatchedTapedParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot as f32,
            mode,
            _pad: 0,
            min_pivot_f64: min_pivot,
        };
        let mut args = HipKernelArgs::with_capacity(12);
        args.push_buffer(&gpu.diag_slots)
            .push_buffer(&gpu.div_ptr)
            .push_buffer(&gpu.div_ops)
            .push_buffer(&gpu.fma_ptr)
            .push_buffer(&gpu.fma_ops)
            .push_buffer(&gpu.fwd_ops)
            .push_buffer(&gpu.back_ptr)
            .push_buffer(&gpu.back_ops)
            .push_buffer(slots)
            .push_buffer(rhs)
            .push_buffer(status)
            .push_pod(&params);
        let blk = pipe.recommended_1d_block_size(batch_size);
        // SAFETY: Tape bytecode validated at upload; caller guarantees buffer sizes and lifetimes.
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

        let min_piv_bits = min_pivot.to_bits();
        let needs_capture = gpu.ctx.supports_graphs()
            && !matches!(
                ws.cached_graph,
                Some((b, m, pb, _)) if b == batch_size && m == mode && pb == min_piv_bits
            );
        if needs_capture {
            ws.cached_graph = None;
            let _cap_guard = hip_graph_capture_guard();
            if let Ok(exec) = gpu
                .ctx
                .capture_graph(|cap| {
                    // SAFETY: `self` tape buffers and `ws` device buffers remain alive through replay.
                    unsafe {
                        self.enqueue_device_buffers(
                            cap,
                            &ws.slots_dev,
                            &ws.rhs_dev,
                            &ws.status_dev,
                            batch_size,
                            ws.stride,
                            ws.precision,
                            ws.is_complex,
                            mode,
                            min_pivot,
                        )
                    }
                })
                .and_then(|g| g.instantiate())
            {
                let _ = exec.upload(&ws.flight);
                let _ = ws.flight.synchronize();
                ws.cached_graph = Some((batch_size, mode, min_piv_bits, exec));
            }
        }

        let gpu_ms = if let Some((_, _, _, ref exec)) = ws.cached_graph {
            // SAFETY: Captured buffers stay live through `launch_and_sync`.
            unsafe { exec.launch_and_sync(&ws.flight).ok() }
        } else {
            ws.flight.record_start()?;
            // SAFETY: Buffers stay live through `ws.flight.synchronize()`.
            unsafe {
                self.enqueue_device_buffers(
                    &ws.flight,
                    &ws.slots_dev,
                    &ws.rhs_dev,
                    &ws.status_dev,
                    batch_size,
                    ws.stride,
                    ws.precision,
                    ws.is_complex,
                    mode,
                    min_pivot,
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
    /// zero per-call `hipMalloc`, zero PCIe transfers, and cached [`HipGraphExec`] replay.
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
                batch_size,
                stride,
                precision,
                min_pivot,
                polish_steps,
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
                batch_size,
                stride,
                precision,
                min_pivot,
                polish_steps,
                ok_lanes,
            )
        {
            return Ok(rep);
        }

        let stable = cpu_taped_complex(
            &self.tape, slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
        );
        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: false,
            precision: HipGpuPrecision::Fp64,
            max_backward_error: None,
            gpu_ms: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_real_hip(
        &self,
        gpu: &UploadedHipTape,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, HipError> {
        let prec = precision.resolve(gpu.ctx);
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &gpu.pipes.real_f32,
            HipGpuPrecision::DoubleSingle => &gpu.pipes.real_ds,
            HipGpuPrecision::Fp64 => &gpu.pipes.real_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };
        let scalar_bytes = taped_elem_bytes(prec, false);
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();

        // Choose chunking to fill RX 9070 XT wave32s while overlapping H2D/Compute/D2H/CPU polish.
        let chunk_lanes = if polish_steps == 0 && batch_size <= 4096 {
            batch_size
        } else if batch_size > 256 {
            batch_size.div_ceil(3).next_multiple_of(64).clamp(128, 1024)
        } else {
            batch_size
        };
        let chunks: Vec<(usize, usize)> = (0..batch_size)
            .step_by(chunk_lanes)
            .map(|s| (s, (s + chunk_lanes).min(batch_size)))
            .collect();
        let num_bufs = chunks.len().min(3);

        // Lease pinned & VRAM buffers from `HipArena::global()` (declared BEFORE streams so
        // streams synchronize on drop before any arena lease is returned!).
        let mut pin_s = Vec::with_capacity(num_bufs);
        let mut pin_r = Vec::with_capacity(num_bufs);
        let mut pin_st = Vec::with_capacity(num_bufs);
        let mut dev_s = Vec::with_capacity(num_bufs);
        let mut dev_r = Vec::with_capacity(num_bufs);
        let mut dev_st = Vec::with_capacity(num_bufs);
        for _ in 0..num_bufs {
            pin_s.push(lease_arena_pinned_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * scalar_bytes,
            )?);
            pin_r.push(lease_arena_pinned_bytes(
                gpu.ctx,
                n * chunk_lanes * scalar_bytes,
            )?);
            pin_st.push(lease_arena_pinned_bytes(gpu.ctx, chunk_lanes * 4)?);
            dev_s.push(lease_arena_device_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * scalar_bytes,
            )?);
            dev_r.push(lease_arena_device_bytes(
                gpu.ctx,
                n * chunk_lanes * scalar_bytes,
            )?);
            dev_st.push(lease_arena_device_bytes(gpu.ctx, chunk_lanes * 4)?);
        }

        let orig_slots = if polish_steps > 0 {
            Some(slots[..num_slots * stride].to_vec())
        } else {
            None
        };
        let orig_rhs = if polish_steps > 0 {
            Some(rhs_piv[..n * stride].to_vec())
        } else {
            None
        };
        let mut x_scratch = vec![0.0_f64; n];
        let mut dx_scratch = vec![0.0_f64; n];
        let mut x_cand_scratch = vec![0.0_f64; n];
        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        let pack_real = |start: usize,
                         end: usize,
                         slots_in: &[f64],
                         rhs_in: &[f64],
                         ps: &mut PinnedHostBuffer,
                         pr: &mut PinnedHostBuffer| {
            let count = end - start;
            match prec {
                HipGpuPrecision::Fp32 => {
                    let ds = ps.as_mut_slice::<f32>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }
                    let dr = pr.as_mut_slice::<f32>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let ds = ps.as_mut_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64_to_ds(v);
                        }
                    }
                    let dr = pr.as_mut_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64_to_ds(v);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let ds = ps.as_mut_slice::<f64>(num_slots * count);
                    for s_idx in 0..num_slots {
                        ds[s_idx * count..(s_idx + 1) * count].copy_from_slice(
                            &slots_in[s_idx * stride + start..s_idx * stride + end],
                        );
                    }
                    let dr = pr.as_mut_slice::<f64>(n * count);
                    for r_idx in 0..n {
                        dr[r_idx * count..(r_idx + 1) * count]
                            .copy_from_slice(&rhs_in[r_idx * stride + start..r_idx * stride + end]);
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }
        };

        let mut consume_real = |start: usize,
                                end: usize,
                                ps: &PinnedHostBuffer,
                                pr: &PinnedHostBuffer,
                                pst: &PinnedHostBuffer,
                                slots_out: &mut [f64],
                                rhs_out: &mut [f64]| {
            let count = end - start;
            match prec {
                HipGpuPrecision::Fp32 => {
                    let s_out = ps.as_slice::<f32>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots_out[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64::from(v);
                        }
                    }
                    let r_out = pr.as_slice::<f32>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_out[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64::from(v);
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let s_out = ps.as_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots_out[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = ds_to_f64(v);
                        }
                    }
                    let r_out = pr.as_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_out[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = ds_to_f64(v);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let s_out = ps.as_slice::<f64>(num_slots * count);
                    for s_idx in 0..num_slots {
                        slots_out[s_idx * stride + start..s_idx * stride + end]
                            .copy_from_slice(&s_out[s_idx * count..(s_idx + 1) * count]);
                    }
                    let r_out = pr.as_slice::<f64>(n * count);
                    for r_idx in 0..n {
                        rhs_out[r_idx * stride + start..r_idx * stride + end]
                            .copy_from_slice(&r_out[r_idx * count..(r_idx + 1) * count]);
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }

            let st = pst.as_slice::<u32>(count);
            for (local, &st_val) in st.iter().enumerate() {
                let lane = start + local;
                let ok = st_val == 1;
                ok_lanes[lane] = ok;
                if ok {
                    stable += 1;
                    if let (Some(os), Some(orhs)) = (&orig_slots, &orig_rhs) {
                        let berr = polish_taped_real_lane_scratch(
                            &self.tape,
                            os,
                            orhs,
                            slots_out,
                            rhs_out,
                            lane,
                            stride,
                            polish_steps,
                            &mut x_scratch,
                            &mut dx_scratch,
                            &mut x_cand_scratch,
                        );
                        max_berr = max_berr.max(berr);
                    }
                }
            }
        };

        if chunks.len() == 1 {
            let (start, end) = chunks[0];
            let count = end - start;
            let mut pf = PooledFlight::checkout(gpu.ctx)?;
            pack_real(start, end, slots, rhs_piv, &mut pin_s[0], &mut pin_r[0]);

            let s_bytes = num_slots * count * scalar_bytes;
            let r_bytes = n * count * scalar_bytes;
            let st_bytes = count * 4;
            let params = BatchedTapedParams {
                n: n as u32,
                num_slots: num_slots as u32,
                batch_size: count as u32,
                stride: count as u32,
                num_fwd_ops: self.tape.fwd_ops().len() as u32,
                min_pivot_f32: min_pivot as f32,
                mode: 0,
                _pad: 0,
                min_pivot_f64: min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(12);
            args.push_buffer(&gpu.diag_slots)
                .push_buffer(&gpu.div_ptr)
                .push_buffer(&gpu.div_ops)
                .push_buffer(&gpu.fma_ptr)
                .push_buffer(&gpu.fma_ops)
                .push_buffer(&gpu.fwd_ops)
                .push_buffer(&gpu.back_ptr)
                .push_buffer(&gpu.back_ops)
                .push_buffer(&dev_s[0])
                .push_buffer(&dev_r[0])
                .push_buffer(&dev_st[0])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            let fl = pf.flight();
            // SAFETY: Validated bytecode & arena leases live through `synchronize()`.
            unsafe {
                fl.upload_async(&pin_s[0], &mut dev_s[0], s_bytes)?;
                fl.upload_async(&pin_r[0], &mut dev_r[0], r_bytes)?;
                fl.record_start()?;
                fl.launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                fl.record_end()?;
                fl.download_async(&dev_s[0], &mut pin_s[0], s_bytes)?;
                fl.download_async(&dev_r[0], &mut pin_r[0], r_bytes)?;
                fl.download_async(&dev_st[0], &mut pin_st[0], st_bytes)?;
            }
            fl.synchronize()?;
            if let Ok(ms) = fl.elapsed_ms()
                && ms.is_finite()
                && ms >= 0.0
            {
                total_ms += ms;
                any_ms = true;
            }
            pf.mark_clean();
            consume_real(start, end, &pin_s[0], &pin_r[0], &pin_st[0], slots, rhs_piv);
        } else {
            let mut streams = PooledTripleStreams::checkout(gpu.ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for (ci, &(start, end)) in chunks.iter().enumerate() {
                let bi = ci % num_bufs;
                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    consume_real(
                        p_start,
                        p_end,
                        &pin_s[bi],
                        &pin_r[bi],
                        &pin_st[bi],
                        slots,
                        rhs_piv,
                    );
                }

                pack_real(start, end, slots, rhs_piv, &mut pin_s[bi], &mut pin_r[bi]);
                let count = end - start;
                let s_bytes = num_slots * count * scalar_bytes;
                let r_bytes = n * count * scalar_bytes;
                let st_bytes = count * 4;
                let params = BatchedTapedParams {
                    n: n as u32,
                    num_slots: num_slots as u32,
                    batch_size: count as u32,
                    stride: count as u32,
                    num_fwd_ops: self.tape.fwd_ops().len() as u32,
                    min_pivot_f32: min_pivot as f32,
                    mode: 0,
                    _pad: 0,
                    min_pivot_f64: min_pivot,
                };
                let mut args = HipKernelArgs::with_capacity(12);
                args.push_buffer(&gpu.diag_slots)
                    .push_buffer(&gpu.div_ptr)
                    .push_buffer(&gpu.div_ops)
                    .push_buffer(&gpu.fma_ptr)
                    .push_buffer(&gpu.fma_ops)
                    .push_buffer(&gpu.fwd_ops)
                    .push_buffer(&gpu.back_ptr)
                    .push_buffer(&gpu.back_ops)
                    .push_buffer(&dev_s[bi])
                    .push_buffer(&dev_r[bi])
                    .push_buffer(&dev_st[bi])
                    .push_pod(&params);
                let blk = pipe.recommended_1d_block_size(count);
                let ring = streams.ring();

                // SAFETY: Slot `bi` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d.upload_async(&pin_s[bi], &mut dev_s[bi], s_bytes)?;
                    ring.h2d.upload_async(&pin_r[bi], &mut dev_r[bi], r_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[bi])?;

                    ring.compute.wait_event(&ring.h2d_done[bi])?;
                    ring.compute.record_event(&ring.compute_start[bi])?;
                    ring.compute.launch(
                        pipe,
                        Dim3::grid_1d_for(count as u32, blk),
                        Dim3::new_1d(blk),
                        0,
                        &args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[bi])?;

                    ring.d2h.wait_event(&ring.compute_done[bi])?;
                    ring.d2h
                        .download_async(&dev_s[bi], &mut pin_s[bi], s_bytes)?;
                    ring.d2h
                        .download_async(&dev_r[bi], &mut pin_r[bi], r_bytes)?;
                    ring.d2h
                        .download_async(&dev_st[bi], &mut pin_st[bi], st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[bi])?;
                }
                in_flight[bi] = Some((start, end));
            }

            let first_tail = chunks.len().saturating_sub(num_bufs);
            for tail_ci in first_tail..chunks.len() {
                let bi = tail_ci % num_bufs;
                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    consume_real(
                        p_start,
                        p_end,
                        &pin_s[bi],
                        &pin_r[bi],
                        &pin_st[bi],
                        slots,
                        rhs_piv,
                    );
                }
            }
            streams.mark_clean();
        }

        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: true,
            precision: prec,
            max_backward_error: (polish_steps > 0).then_some(max_berr),
            gpu_ms: any_ms.then_some(total_ms),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_complex_hip(
        &self,
        gpu: &UploadedHipTape,
        slots: &mut [Complex64],
        rhs_piv: &mut [Complex64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, HipError> {
        let prec = precision.resolve(gpu.ctx);
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &gpu.pipes.cplx_f32,
            HipGpuPrecision::DoubleSingle => &gpu.pipes.cplx_ds,
            HipGpuPrecision::Fp64 => &gpu.pipes.cplx_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };
        let elem_bytes = taped_elem_bytes(prec, true);
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();

        let chunk_lanes = if polish_steps == 0 && batch_size <= 4096 {
            batch_size
        } else if batch_size > 256 {
            batch_size.div_ceil(3).next_multiple_of(64).clamp(128, 1024)
        } else {
            batch_size
        };
        let chunks: Vec<(usize, usize)> = (0..batch_size)
            .step_by(chunk_lanes)
            .map(|s| (s, (s + chunk_lanes).min(batch_size)))
            .collect();
        let num_bufs = chunks.len().min(3);

        let mut pin_s = Vec::with_capacity(num_bufs);
        let mut pin_r = Vec::with_capacity(num_bufs);
        let mut pin_st = Vec::with_capacity(num_bufs);
        let mut dev_s = Vec::with_capacity(num_bufs);
        let mut dev_r = Vec::with_capacity(num_bufs);
        let mut dev_st = Vec::with_capacity(num_bufs);
        for _ in 0..num_bufs {
            pin_s.push(lease_arena_pinned_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * elem_bytes,
            )?);
            pin_r.push(lease_arena_pinned_bytes(
                gpu.ctx,
                n * chunk_lanes * elem_bytes,
            )?);
            pin_st.push(lease_arena_pinned_bytes(gpu.ctx, chunk_lanes * 4)?);
            dev_s.push(lease_arena_device_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * elem_bytes,
            )?);
            dev_r.push(lease_arena_device_bytes(
                gpu.ctx,
                n * chunk_lanes * elem_bytes,
            )?);
            dev_st.push(lease_arena_device_bytes(gpu.ctx, chunk_lanes * 4)?);
        }

        let orig_slots = if polish_steps > 0 {
            Some(slots[..num_slots * stride].to_vec())
        } else {
            None
        };
        let orig_rhs = if polish_steps > 0 {
            Some(rhs_piv[..n * stride].to_vec())
        } else {
            None
        };
        let mut x_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut dx_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut x_cand_scratch = vec![Complex64::new(0.0, 0.0); n];
        let mut x_abs_scratch = vec![0.0_f64; n];
        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        let pack_cplx = |start: usize,
                         end: usize,
                         slots_in: &[Complex64],
                         rhs_in: &[Complex64],
                         ps: &mut PinnedHostBuffer,
                         pr: &mut PinnedHostBuffer| {
            let count = end - start;
            match prec {
                HipGpuPrecision::Fp32 => {
                    let ds = ps.as_mut_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re as f32, v.im as f32];
                        }
                    }
                    let dr = pr.as_mut_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re as f32, v.im as f32];
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let ds = ps.as_mut_slice::<[f32; 4]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = c64_to_dsc(v.re, v.im);
                        }
                    }
                    let dr = pr.as_mut_slice::<[f32; 4]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = c64_to_dsc(v.re, v.im);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let ds = ps.as_mut_slice::<[f64; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re, v.im];
                        }
                    }
                    let dr = pr.as_mut_slice::<[f64; 2]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re, v.im];
                        }
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }
        };

        let mut consume_cplx = |start: usize,
                                end: usize,
                                ps: &PinnedHostBuffer,
                                pr: &PinnedHostBuffer,
                                pst: &PinnedHostBuffer,
                                slots_out: &mut [Complex64],
                                rhs_out: &mut [Complex64]| {
            let count = end - start;
            match prec {
                HipGpuPrecision::Fp32 => {
                    let s_out = ps.as_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots_out[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                    }
                    let r_out = pr.as_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_out[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let s_out = ps.as_slice::<[f32; 4]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots_out[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            let (re, im) = dsc_to_c64(v);
                            *d = Complex64::new(re, im);
                        }
                    }
                    let r_out = pr.as_slice::<[f32; 4]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_out[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            let (re, im) = dsc_to_c64(v);
                            *d = Complex64::new(re, im);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let s_out = ps.as_slice::<[f64; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots_out[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(v[0], v[1]);
                        }
                    }
                    let r_out = pr.as_slice::<[f64; 2]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_out[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(v[0], v[1]);
                        }
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }

            let st = pst.as_slice::<u32>(count);
            for (local, &st_val) in st.iter().enumerate() {
                let lane = start + local;
                let ok = st_val == 1;
                ok_lanes[lane] = ok;
                if ok {
                    stable += 1;
                    if let (Some(os), Some(orhs)) = (&orig_slots, &orig_rhs) {
                        let berr = polish_taped_complex_lane_scratch(
                            &self.tape,
                            os,
                            orhs,
                            slots_out,
                            rhs_out,
                            lane,
                            stride,
                            polish_steps,
                            &mut x_scratch,
                            &mut dx_scratch,
                            &mut x_cand_scratch,
                            &mut x_abs_scratch,
                        );
                        max_berr = max_berr.max(berr);
                    }
                }
            }
        };

        if chunks.len() == 1 {
            let (start, end) = chunks[0];
            let count = end - start;
            let mut pf = PooledFlight::checkout(gpu.ctx)?;
            pack_cplx(start, end, slots, rhs_piv, &mut pin_s[0], &mut pin_r[0]);

            let s_bytes = num_slots * count * elem_bytes;
            let r_bytes = n * count * elem_bytes;
            let st_bytes = count * 4;
            let params = BatchedTapedParams {
                n: n as u32,
                num_slots: num_slots as u32,
                batch_size: count as u32,
                stride: count as u32,
                num_fwd_ops: self.tape.fwd_ops().len() as u32,
                min_pivot_f32: min_pivot as f32,
                mode: 0,
                _pad: 0,
                min_pivot_f64: min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(12);
            args.push_buffer(&gpu.diag_slots)
                .push_buffer(&gpu.div_ptr)
                .push_buffer(&gpu.div_ops)
                .push_buffer(&gpu.fma_ptr)
                .push_buffer(&gpu.fma_ops)
                .push_buffer(&gpu.fwd_ops)
                .push_buffer(&gpu.back_ptr)
                .push_buffer(&gpu.back_ops)
                .push_buffer(&dev_s[0])
                .push_buffer(&dev_r[0])
                .push_buffer(&dev_st[0])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            let fl = pf.flight();
            // SAFETY: Validated tape bytecode and arena leases live through `synchronize()`.
            unsafe {
                fl.upload_async(&pin_s[0], &mut dev_s[0], s_bytes)?;
                fl.upload_async(&pin_r[0], &mut dev_r[0], r_bytes)?;
                fl.record_start()?;
                fl.launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                fl.record_end()?;
                fl.download_async(&dev_s[0], &mut pin_s[0], s_bytes)?;
                fl.download_async(&dev_r[0], &mut pin_r[0], r_bytes)?;
                fl.download_async(&dev_st[0], &mut pin_st[0], st_bytes)?;
            }
            fl.synchronize()?;
            if let Ok(ms) = fl.elapsed_ms()
                && ms.is_finite()
                && ms >= 0.0
            {
                total_ms += ms;
                any_ms = true;
            }
            pf.mark_clean();
            consume_cplx(start, end, &pin_s[0], &pin_r[0], &pin_st[0], slots, rhs_piv);
        } else {
            let mut streams = PooledTripleStreams::checkout(gpu.ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for (ci, &(start, end)) in chunks.iter().enumerate() {
                let bi = ci % num_bufs;
                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    consume_cplx(
                        p_start,
                        p_end,
                        &pin_s[bi],
                        &pin_r[bi],
                        &pin_st[bi],
                        slots,
                        rhs_piv,
                    );
                }

                pack_cplx(start, end, slots, rhs_piv, &mut pin_s[bi], &mut pin_r[bi]);
                let count = end - start;
                let s_bytes = num_slots * count * elem_bytes;
                let r_bytes = n * count * elem_bytes;
                let st_bytes = count * 4;
                let params = BatchedTapedParams {
                    n: n as u32,
                    num_slots: num_slots as u32,
                    batch_size: count as u32,
                    stride: count as u32,
                    num_fwd_ops: self.tape.fwd_ops().len() as u32,
                    min_pivot_f32: min_pivot as f32,
                    mode: 0,
                    _pad: 0,
                    min_pivot_f64: min_pivot,
                };
                let mut args = HipKernelArgs::with_capacity(12);
                args.push_buffer(&gpu.diag_slots)
                    .push_buffer(&gpu.div_ptr)
                    .push_buffer(&gpu.div_ops)
                    .push_buffer(&gpu.fma_ptr)
                    .push_buffer(&gpu.fma_ops)
                    .push_buffer(&gpu.fwd_ops)
                    .push_buffer(&gpu.back_ptr)
                    .push_buffer(&gpu.back_ops)
                    .push_buffer(&dev_s[bi])
                    .push_buffer(&dev_r[bi])
                    .push_buffer(&dev_st[bi])
                    .push_pod(&params);
                let blk = pipe.recommended_1d_block_size(count);
                let ring = streams.ring();

                // SAFETY: Slot `bi` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d.upload_async(&pin_s[bi], &mut dev_s[bi], s_bytes)?;
                    ring.h2d.upload_async(&pin_r[bi], &mut dev_r[bi], r_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[bi])?;

                    ring.compute.wait_event(&ring.h2d_done[bi])?;
                    ring.compute.record_event(&ring.compute_start[bi])?;
                    ring.compute.launch(
                        pipe,
                        Dim3::grid_1d_for(count as u32, blk),
                        Dim3::new_1d(blk),
                        0,
                        &args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[bi])?;

                    ring.d2h.wait_event(&ring.compute_done[bi])?;
                    ring.d2h
                        .download_async(&dev_s[bi], &mut pin_s[bi], s_bytes)?;
                    ring.d2h
                        .download_async(&dev_r[bi], &mut pin_r[bi], r_bytes)?;
                    ring.d2h
                        .download_async(&dev_st[bi], &mut pin_st[bi], st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[bi])?;
                }
                in_flight[bi] = Some((start, end));
            }

            let first_tail = chunks.len().saturating_sub(num_bufs);
            for tail_ci in first_tail..chunks.len() {
                let bi = tail_ci % num_bufs;
                if let Some((p_start, p_end)) = in_flight[bi].take() {
                    let ring = streams.ring();
                    ring.d2h_done[bi].synchronize()?;
                    if let Ok(ms) = ring.compute_done[bi].elapsed_ms_since(&ring.compute_start[bi])
                        && ms.is_finite()
                        && ms >= 0.0
                    {
                        total_ms += ms;
                        any_ms = true;
                    }
                    consume_cplx(
                        p_start,
                        p_end,
                        &pin_s[bi],
                        &pin_r[bi],
                        &pin_st[bi],
                        slots,
                        rhs_piv,
                    );
                }
            }
            streams.mark_clean();
        }

        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: true,
            precision: prec,
            max_backward_error: (polish_steps > 0).then_some(max_berr),
            gpu_ms: any_ms.then_some(total_ms),
        })
    }
}

fn validate_taped_slices(
    tape: &BatchRefactorTape,
    slots_len: usize,
    rhs_len: usize,
    batch_size: usize,
    stride: usize,
    min_pivot: f64,
    ok_len: usize,
) -> Result<(), SolveError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(SolveError::InvalidOption {
            name: "min_pivot",
            requirement: "finite and nonnegative",
        });
    }
    if stride < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (stride, 1),
        });
    }
    if ok_len < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (ok_len, 1),
        });
    }
    let total_slots = tape
        .num_slots()
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;
    let total_rhs = tape
        .nrows()
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;
    if slots_len < total_slots {
        return Err(SolveError::DimensionMismatch {
            expected: (total_slots, 1),
            actual: (slots_len, 1),
        });
    }
    if rhs_len < total_rhs {
        return Err(SolveError::DimensionMismatch {
            expected: (total_rhs, 1),
            actual: (rhs_len, 1),
        });
    }
    Ok(())
}

#[inline]
fn cabs_fast(z: Complex64) -> f64 {
    let m = z.re.abs().max(z.im.abs());
    if (1e-150..1e150).contains(&m) {
        (z.re * z.re + z.im * z.im).sqrt()
    } else {
        z.re.hypot(z.im)
    }
}

#[allow(clippy::too_many_arguments)]
fn polish_taped_real_lane_scratch(
    tape: &BatchRefactorTape,
    orig_slots: &[f64],
    orig_rhs: &[f64],
    lu_slots: &[f64],
    rhs_piv: &mut [f64],
    lane: usize,
    stride: usize,
    steps: usize,
    x: &mut [f64],
    dx: &mut [f64],
    x_cand: &mut [f64],
) -> f64 {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for r in 0..n {
        x[r] = rhs_piv[r * stride + lane];
    }
    let eval_berr = |x_cur: &[f64]| -> f64 {
        let mut max_rel = 0.0_f64;
        for r in 0..n {
            let b = orig_rhs[r * stride + lane];
            let mut ax = 0.0_f64;
            let mut abs_ax = b.abs();
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * stride + lane];
                let c = col_idx[s] as usize;
                ax = a.mul_add(x_cur[c], ax);
                abs_ax = a.abs().mul_add(x_cur[c].abs(), abs_ax);
            }
            if abs_ax > 0.0 {
                max_rel = max_rel.max((b - ax).abs() / abs_ax);
            }
        }
        max_rel
    };

    let mut berr = eval_berr(x);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut updated = false;
    for _ in 0..steps {
        if berr <= target {
            break;
        }
        for r in 0..n {
            let mut ax = 0.0_f64;
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                ax = orig_slots[s * stride + lane].mul_add(x[col_idx[s] as usize], ax);
            }
            dx[r] = orig_rhs[r * stride + lane] - ax;
        }
        for op in fwd {
            let lv = lu_slots[op.slot as usize * stride + lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] = (-lv).mul_add(sv, dx[op.dst_row as usize]);
        }
        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];
            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * stride + lane];
                sum = (-uv).mul_add(dx[op.src_row as usize], sum);
            }
            let d = lu_slots[diag[k] as usize * stride + lane];
            if !d.is_finite() || d == 0.0 {
                break;
            }
            dx[k] = sum / d;
        }
        for i in 0..n {
            x_cand[i] = x[i] + dx[i];
        }
        let next_berr = eval_berr(x_cand);
        if next_berr < berr {
            x.copy_from_slice(x_cand);
            berr = next_berr;
            updated = true;
        } else {
            break;
        }
    }
    if updated {
        for (r, &v) in x.iter().enumerate() {
            rhs_piv[r * stride + lane] = v;
        }
    }
    berr
}

#[allow(clippy::too_many_arguments)]
fn polish_taped_complex_lane_scratch(
    tape: &BatchRefactorTape,
    orig_slots: &[Complex64],
    orig_rhs: &[Complex64],
    lu_slots: &[Complex64],
    rhs_piv: &mut [Complex64],
    lane: usize,
    stride: usize,
    steps: usize,
    x: &mut [Complex64],
    dx: &mut [Complex64],
    x_cand: &mut [Complex64],
    x_abs: &mut [f64],
) -> f64 {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for r in 0..n {
        x[r] = rhs_piv[r * stride + lane];
    }
    let eval_berr = |x_cur: &[Complex64], x_abs_buf: &mut [f64]| -> f64 {
        for i in 0..n {
            x_abs_buf[i] = cabs_fast(x_cur[i]);
        }
        let mut max_rel = 0.0_f64;
        for r in 0..n {
            let b = orig_rhs[r * stride + lane];
            let mut ax = Complex64::new(0.0, 0.0);
            let mut abs_ax = cabs_fast(b);
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * stride + lane];
                let c = col_idx[s] as usize;
                ax += a * x_cur[c];
                abs_ax = cabs_fast(a).mul_add(x_abs_buf[c], abs_ax);
            }
            let diff = b - ax;
            if abs_ax > 0.0 {
                max_rel = max_rel.max(cabs_fast(diff) / abs_ax);
            }
        }
        max_rel
    };

    let mut berr = eval_berr(x, x_abs);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut updated = false;
    for _ in 0..steps {
        if berr <= target {
            break;
        }
        for r in 0..n {
            let mut ax = Complex64::new(0.0, 0.0);
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                ax += orig_slots[s * stride + lane] * x[col_idx[s] as usize];
            }
            dx[r] = orig_rhs[r * stride + lane] - ax;
        }
        for op in fwd {
            let lv = lu_slots[op.slot as usize * stride + lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] -= lv * sv;
        }
        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];
            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * stride + lane];
                sum -= uv * dx[op.src_row as usize];
            }
            let d = lu_slots[diag[k] as usize * stride + lane];
            if !d.re.is_finite() || !d.im.is_finite() || (d.re.abs() + d.im.abs()) == 0.0 {
                break;
            }
            dx[k] = sum / d;
        }
        for i in 0..n {
            x_cand[i] = x[i] + dx[i];
        }
        let next_berr = eval_berr(x_cand, x_abs);
        if next_berr < berr {
            x.copy_from_slice(x_cand);
            berr = next_berr;
            updated = true;
        } else {
            break;
        }
    }
    if updated {
        for (r, &v) in x.iter().enumerate() {
            rhs_piv[r * stride + lane] = v;
        }
    }
    berr
}

fn cpu_taped_complex(
    tape: &BatchRefactorTape,
    slots: &mut [Complex64],
    rhs_piv: &mut [Complex64],
    batch_size: usize,
    stride: usize,
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> usize {
    let n = tape.nrows();
    let diag = tape.diag_slots();
    let div_ptr = tape.div_ptr();
    let div_ops = tape.div_ops();
    let fma_ptr = tape.fma_ptr();
    let fma_ops = tape.fma_ops();
    let fwd_ops = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();
    let mut stable = 0usize;

    for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let mut ok = true;
        for k in 0..n {
            let piv = slots[diag[k] as usize * stride + lane];
            let pm = piv.re.abs() + piv.im.abs();
            if !pm.is_finite() || pm < min_pivot || pm == 0.0 {
                ok = false;
                break;
            }
            for op in &div_ops[div_ptr[k] as usize..div_ptr[k + 1] as usize] {
                let d = op.dst_slot as usize * stride + lane;
                slots[d] /= piv;
            }
            for op in &fma_ops[fma_ptr[k] as usize..fma_ptr[k + 1] as usize] {
                let lv = slots[op.l_slot as usize * stride + lane];
                let uv = slots[op.u_slot as usize * stride + lane];
                let dst = op.dst_slot as usize * stride + lane;
                slots[dst] -= lv * uv;
            }
        }
        if ok {
            for op in fwd_ops {
                let lv = slots[op.slot as usize * stride + lane];
                let sv = rhs_piv[op.src_row as usize * stride + lane];
                rhs_piv[op.dst_row as usize * stride + lane] -= lv * sv;
            }
            for step in 0..n {
                let k = n - 1 - step;
                let mut sum = rhs_piv[k * stride + lane];
                for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                    let uv = slots[op.slot as usize * stride + lane];
                    let xv = rhs_piv[op.src_row as usize * stride + lane];
                    sum -= uv * xv;
                }
                let d = slots[diag[k] as usize * stride + lane];
                let dm = d.re.abs() + d.im.abs();
                if !dm.is_finite() || dm < min_pivot || dm == 0.0 {
                    ok = false;
                    break;
                }
                rhs_piv[k * stride + lane] = sum / d;
            }
        }
        *ok_slot = ok;
        stable += usize::from(ok);
    }
    stable
}
