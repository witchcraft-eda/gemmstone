//! AMD HIP GPU lockstep SoA execution engine for [`BatchRefactorTape`] supporting real (`f64`)
//! and complex (`Complex64`) batched sparse LU refactorization and triangular solves in `Fp32`,
//! ~48-bit `DoubleSingle` (`ds_float2`), or native `Fp64` (`Auto` picks `DoubleSingle` on RDNA
//! and `Fp64` on CDNA), using [`cauldrun_hip::HipArena`] zero-allocation pooling, 3-stream
//! triple-buffered [`cauldrun_hip::HipFlight`] pipelining overlapped with Zen 5 `FP64`
//! iterative-refinement polish, reusable VRAM-resident [`HipBatchedTapedWorkspace`] (with
//! `HipGraphExec` caching for repeated Monte Carlo / Newton solves), and transparent CPU fallback
//! when `CAULDRUN_DISABLE_HIP=1`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, Mutex, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipBuffer, HipBufferLease, HipCompileOptions, HipContext, HipError,
    HipFlight, HipGraphExec, HipKernelArgs, HipPipeline, HipPod, PinnedBufferLease,
    PinnedHostBuffer, c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds,
};
use gemmstone_core::{Complex64, SolveError};
use gemmstone_sparse::{BatchRefactorTape, TapeFmaOp, TapeTriOp};

use crate::kernels::{
    HipGpuPrecision, PooledFlight, PooledTripleStreams, hip_alloc_guard, hip_graph_capture_guard,
    lease_arena_device_bytes, lease_arena_pinned_bytes,
};

/// Maximum `64 KiB` dynamic LDS budget per `wave32` workgroup on RDNA 4 (`gfx1201`).
const TAPED_LDS_BUDGET_BYTES: usize = 65_536;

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
    lds_slots: u32,
    min_pivot_f64: f64,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedTapedParams>() == 40);
    assert!(std::mem::align_of::<BatchedTapedParams>() == 8);
};

// SAFETY: `BatchedTapedParams` is `#[repr(C)]` of `u32`/`f32`/`f64` with explicit padding.
unsafe impl HipPod for BatchedTapedParams {}

const TAPED_COMMON_HIP: &str = r#"
struct BatchedTapedParams {
    unsigned int n;
    unsigned int num_slots;
    unsigned int batch_size;
    unsigned int stride;
    unsigned int num_fwd_ops;
    float min_pivot_f32;
    unsigned int mode;
    unsigned int lds_slots;
    double min_pivot_f64;
};

static_assert(sizeof(uint2) == 8, "uint2 ABI size");
static_assert(sizeof(BatchedTapedParams) == 40, "BatchedTapedParams ABI size");

// Bank-conflict-free XOR swizzle for 32-lane wave32 split-planar LDS rows:
// `(row << 5) + (lane ^ (row & 31u))` maps lanes 0..31 bijectively across all 32 LDS banks.
__device__ __forceinline__ unsigned int lds_swiz32(unsigned int row, unsigned int lane) {
    return (row << 5) + (lane ^ (row & 31u));
}
"#;

const TAPED_FAST_HIP: &str = r#"
// Full-VRAM Left-Looking Doolittle FP32 kernel with division-free `inv_piv` and row-grouped
// forward/backward triangular solves (writes each factor slot and RHS entry ONCE per phase).
extern "C" __global__ __launch_bounds__(128) void taped_lu_real_f32(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float* slots,
    float* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                float acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S + tid];
                    float uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fmaf(-lv, uv, acc);
                }
                float inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                float l_val = acc * inv_d;
                if (!isfinite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                float piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S + tid];
                    float uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) {
                    slots[d_idx] = 0.0f;
                    ok = 0u;
                    break;
                }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv) || inv_piv == 0.0f) {
                    slots[d_idx] = 0.0f;
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                float acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S + tid];
                    float uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = acc;
            }
            if (ok == 0u) { break; }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 1u; r < N; ++r) {
            unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
            if (fs == fe) { continue; }
            float sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                float lv = slots[(unsigned long long)fo.y * S + tid];
                float sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = fmaf(-lv, sv, sum);
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                float uv = slots[(unsigned long long)bo.y * S + tid];
                float xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = fmaf(-uv, xv, sum);
            }
            float inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(inv_diag) || inv_diag == 0.0f) { ok = 0u; break; }
            float xk = sum * inv_diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

// Full-VRAM Left-Looking Doolittle FP64 kernel with division-free `inv_piv` and row-grouped solves.
extern "C" __global__ __launch_bounds__(64) void taped_lu_real_f64(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    double* slots,
    double* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                double acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S + tid];
                    double uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fma(-lv, uv, acc);
                }
                double inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                double l_val = acc * inv_d;
                if (!isfinite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0;
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                double piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S + tid];
                    double uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = fma(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0 || fabs(piv) < min_piv) {
                    slots[d_idx] = 0.0;
                    ok = 0u;
                    break;
                }
                double inv_piv = 1.0 / piv;
                if (!isfinite(inv_piv) || inv_piv == 0.0) {
                    slots[d_idx] = 0.0;
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                double acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S + tid];
                    double uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fma(-lv, uv, acc);
                }
                if (!isfinite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0;
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = acc;
            }
            if (ok == 0u) { break; }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 1u; r < N; ++r) {
            unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
            if (fs == fe) { continue; }
            double sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                double lv = slots[(unsigned long long)fo.y * S + tid];
                double sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = fma(-lv, sv, sum);
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                double uv = slots[(unsigned long long)bo.y * S + tid];
                double xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = fma(-uv, xv, sum);
            }
            double inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(inv_diag) || inv_diag == 0.0) { ok = 0u; break; }
            double xk = sum * inv_diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ bool tc32_is_finite(float2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ float2 tc32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 tc32_fnma(float2 a, float2 b, float2 c) {
    float tr = fmaf(-a.x, b.x, c.x);
    float re = fmaf(a.y, b.y, tr);
    float ti = fmaf(-a.x, b.y, c.y);
    float im = fmaf(-a.y, b.x, ti);
    return make_float2(re, im);
}
__device__ __forceinline__ float tc32_abs1(float2 a) {
    return fabsf(a.x) + fabsf(a.y);
}
__device__ __forceinline__ float2 tc32_inv(float2 b) {
    if (fabsf(b.x) >= fabsf(b.y)) {
        float r = b.y / b.x;
        float den = fmaf(b.y, r, b.x);
        return make_float2(1.0f / den, -r / den);
    } else {
        float r = b.x / b.y;
        float den = fmaf(b.x, r, b.y);
        return make_float2(r / den, -1.0f / den);
    }
}

// Full-VRAM Left-Looking Doolittle Complex32 kernel with division-free `inv_piv`.
extern "C" __global__ __launch_bounds__(128) void taped_lu_cplx_f32(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                float2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S + tid];
                    float2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = tc32_fnma(lv, uv, acc);
                }
                float2 inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                float2 l_val = tc32_mul(acc, inv_d);
                if (!tc32_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                float2 piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S + tid];
                    float2 uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = tc32_fnma(lv, uv, piv);
                }
                float pm = tc32_abs1(piv);
                if (!tc32_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0f) {
                    slots[d_idx] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float2 inv_piv = tc32_inv(piv);
                if (!tc32_is_finite(inv_piv) || tc32_abs1(inv_piv) == 0.0f) {
                    slots[d_idx] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                float2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S + tid];
                    float2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = tc32_fnma(lv, uv, acc);
                }
                if (!tc32_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = acc;
            }
            if (ok == 0u) { break; }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 1u; r < N; ++r) {
            unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
            if (fs == fe) { continue; }
            float2 sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                float2 lv = slots[(unsigned long long)fo.y * S + tid];
                float2 sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = tc32_fnma(lv, sv, sum);
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float2 sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                float2 uv = slots[(unsigned long long)bo.y * S + tid];
                float2 xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = tc32_fnma(uv, xv, sum);
            }
            float2 inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!tc32_is_finite(inv_diag) || tc32_abs1(inv_diag) == 0.0f) { ok = 0u; break; }
            float2 xk = tc32_mul(sum, inv_diag);
            if (!tc32_is_finite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ bool tc64_is_finite(double2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ double2 tc64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 tc64_fnma(double2 a, double2 b, double2 c) {
    double tr = fma(-a.x, b.x, c.x);
    double re = fma(a.y, b.y, tr);
    double ti = fma(-a.x, b.y, c.y);
    double im = fma(-a.y, b.x, ti);
    return make_double2(re, im);
}
__device__ __forceinline__ double tc64_abs1(double2 a) {
    return fabs(a.x) + fabs(a.y);
}
__device__ __forceinline__ double2 tc64_inv(double2 b) {
    if (fabs(b.x) >= fabs(b.y)) {
        double r = b.y / b.x;
        double den = fma(b.y, r, b.x);
        return make_double2(1.0 / den, -r / den);
    } else {
        double r = b.x / b.y;
        double den = fma(b.x, r, b.y);
        return make_double2(r / den, -1.0 / den);
    }
}

// Full-VRAM Left-Looking Doolittle Complex64 kernel with division-free `inv_piv`.
extern "C" __global__ __launch_bounds__(64) void taped_lu_cplx_f64(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    double2* slots,
    double2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                double2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S + tid];
                    double2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = tc64_fnma(lv, uv, acc);
                }
                double2 inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                double2 l_val = tc64_mul(acc, inv_d);
                if (!tc64_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_double2(0.0, 0.0);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                double2 piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S + tid];
                    double2 uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = tc64_fnma(lv, uv, piv);
                }
                double pm = tc64_abs1(piv);
                if (!tc64_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0) {
                    slots[d_idx] = make_double2(0.0, 0.0);
                    ok = 0u;
                    break;
                }
                double2 inv_piv = tc64_inv(piv);
                if (!tc64_is_finite(inv_piv) || tc64_abs1(inv_piv) == 0.0) {
                    slots[d_idx] = make_double2(0.0, 0.0);
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                double2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S + tid];
                    double2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = tc64_fnma(lv, uv, acc);
                }
                if (!tc64_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_double2(0.0, 0.0);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = acc;
            }
            if (ok == 0u) { break; }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 1u; r < N; ++r) {
            unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
            if (fs == fe) { continue; }
            double2 sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                double2 lv = slots[(unsigned long long)fo.y * S + tid];
                double2 sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = tc64_fnma(lv, sv, sum);
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double2 sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                double2 uv = slots[(unsigned long long)bo.y * S + tid];
                double2 xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = tc64_fnma(uv, xv, sum);
            }
            double2 inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!tc64_is_finite(inv_diag) || tc64_abs1(inv_diag) == 0.0) { ok = 0u; break; }
            double2 xk = tc64_mul(sum, inv_diag);
            if (!tc64_is_finite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

// Cooperative wave32 Left-Looking Doolittle FP32 LDS kernel (num_slots [+ n] <= 512 -> <= 64 KiB).
// Stages `slots` and `rhs` in XOR-swizzled bank-conflict-free LDS, writes each slot ONCE during
// elimination, stores `inv_piv` in `diag_slots`, and uses row-grouped forward/backward solves.
extern "C" __global__ __launch_bounds__(32) void taped_lu_real_f32_lds(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float* slots,
    float* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    unsigned int NS = p.num_slots;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    float* lds_slots = smem;
    float* lds_rhs = smem + (NS << 5);

    for (unsigned int s = 0u; s < NS; ++s) {
        lds_slots[lds_swiz32(s, lane)] = slots[(unsigned long long)s * S + tid];
    }

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float acc = lds_slots[si];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                float inv_d = lds_slots[lds_swiz32(diag_slots[slot_col_idx[s]], lane)];
                float l_val = acc * inv_d;
                if (!isfinite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                lds_slots[si] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned int di = lds_swiz32(diag_s, lane);
                float piv = lds_slots[di];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv) || inv_piv == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                lds_slots[di] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float acc = lds_slots[si];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                lds_slots[si] = acc;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u) {
            for (unsigned int s = 0u; s < NS; ++s) {
                slots[(unsigned long long)s * S + tid] = lds_slots[lds_swiz32(s, lane)];
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 0u; r < N; ++r) {
            float b = rhs[(unsigned long long)r * S + tid];
            if (!isfinite(b)) { ok = 0u; break; }
            lds_rhs[lds_swiz32(r, lane)] = b;
        }
        if (ok == 1u) {
            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                float sum = lds_rhs[ri];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float lv = lds_slots[lds_swiz32(fo.y, lane)];
                    float sv = lds_rhs[lds_swiz32(fo.x, lane)];
                    sum = fmaf(-lv, sv, sum);
                }
                lds_rhs[ri] = sum;
            }
            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                float sum = lds_rhs[ki];
                unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float uv = lds_slots[lds_swiz32(bo.y, lane)];
                    float xv = lds_rhs[lds_swiz32(bo.x, lane)];
                    sum = fmaf(-uv, xv, sum);
                }
                float inv_diag = lds_slots[lds_swiz32(diag_slots[k], lane)];
                if (!isfinite(inv_diag) || inv_diag == 0.0f) { ok = 0u; break; }
                float xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                lds_rhs[ki] = xk;
            }
        }
        if (ok == 1u) {
            for (unsigned int r = 0u; r < N; ++r) {
                rhs[(unsigned long long)r * S + tid] = lds_rhs[lds_swiz32(r, lane)];
            }
        }
    }

    status_out[tid] = ok;
}

// Cooperative wave32 Left-Looking Doolittle Complex32 LDS kernel (num_slots [+ n] <= 256 -> <= 64 KiB).
// Split-planar XOR-swizzled LDS (`s_re`, `s_im`, `r_re`, `r_im`) guarantees 0 LDS bank conflicts.
extern "C" __global__ __launch_bounds__(32) void taped_lu_complex_c32_lds(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    unsigned int NS = p.num_slots;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    unsigned int s_words = NS << 5;
    unsigned int r_words = N << 5;
    float* s_re = smem;
    float* s_im = s_re + s_words;
    float* r_re = s_im + s_words;
    float* r_im = r_re + r_words;

    for (unsigned int s = 0u; s < NS; ++s) {
        float2 v = slots[(unsigned long long)s * S + tid];
        unsigned int idx = lds_swiz32(s, lane);
        s_re[idx] = v.x;
        s_im[idx] = v.y;
    }

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float2 acc = make_float2(s_re[si], s_im[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                unsigned int di = lds_swiz32(diag_slots[slot_col_idx[s]], lane);
                float2 l_val = tc32_mul(acc, make_float2(s_re[di], s_im[di]));
                if (!tc32_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_re[si] = l_val.x;
                s_im[si] = l_val.y;
            }
            if (ok == 0u) { break; }

            {
                unsigned int di = lds_swiz32(diag_s, lane);
                float2 piv = make_float2(s_re[di], s_im[di]);
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    piv = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), piv);
                }
                float pm = tc32_abs1(piv);
                if (!tc32_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float2 inv_piv = tc32_inv(piv);
                if (!tc32_is_finite(inv_piv) || tc32_abs1(inv_piv) == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_re[di] = inv_piv.x;
                s_im[di] = inv_piv.y;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float2 acc = make_float2(s_re[si], s_im[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                if (!tc32_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_re[si] = acc.x;
                s_im[si] = acc.y;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S + tid] = make_float2(s_re[idx], s_im[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 0u; r < N; ++r) {
            float2 b = rhs[(unsigned long long)r * S + tid];
            if (!tc32_is_finite(b)) { ok = 0u; break; }
            unsigned int idx = lds_swiz32(r, lane);
            r_re[idx] = b.x;
            r_im[idx] = b.y;
        }
        if (ok == 1u) {
            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                float2 sum = make_float2(r_re[ri], r_im[ri]);
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    unsigned int li = lds_swiz32(fo.y, lane);
                    unsigned int si = lds_swiz32(fo.x, lane);
                    sum = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(r_re[si], r_im[si]), sum);
                }
                r_re[ri] = sum.x;
                r_im[ri] = sum.y;
            }
            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                float2 sum = make_float2(r_re[ki], r_im[ki]);
                unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    sum = tc32_fnma(make_float2(s_re[ui], s_im[ui]),
                                    make_float2(r_re[xi], r_im[xi]), sum);
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                float2 inv_diag = make_float2(s_re[di], s_im[di]);
                if (!tc32_is_finite(inv_diag) || tc32_abs1(inv_diag) == 0.0f) { ok = 0u; break; }
                float2 xk = tc32_mul(sum, inv_diag);
                if (!tc32_is_finite(xk)) { ok = 0u; break; }
                r_re[ki] = xk.x;
                r_im[ki] = xk.y;
            }
        }
        if (ok == 1u) {
            for (unsigned int r = 0u; r < N; ++r) {
                unsigned int idx = lds_swiz32(r, lane);
                rhs[(unsigned long long)r * S + tid] = make_float2(r_re[idx], r_im[idx]);
            }
        }
    }

    status_out[tid] = ok;
}
"#;

const TAPED_DS_BODY_HIP: &str = r#"
__device__ __forceinline__ bool tds_is_finite(float2 v) {
    return isfinite(v.x) && isfinite(v.y);
}
__device__ __forceinline__ ds_complex sf4_to_dsc_taped(float rh, float rl, float ih, float il) {
    return dsc_make(ds_make(rh, rl), ds_make(ih, il));
}
__device__ __forceinline__ ds_complex tf4_to_dsc(float4 v) {
    return dsc_make(ds_make(v.x, v.y), ds_make(v.z, v.w));
}
__device__ __forceinline__ float4 tdsc_to_f4(ds_complex z) {
    return make_float4(z.re.x, z.re.y, z.im.x, z.im.y);
}
__device__ __forceinline__ bool tdsc_is_finite(ds_complex z) {
    return tds_is_finite(z.re) && tds_is_finite(z.im);
}

// Interleaved 2x-ILP exact IEEE-754 double-single FMA-subtract (`acc -= lv * uv`) for two
// independent circuits, exposing dual-issue VOPD on RDNA 4 (`gfx12`) with zero contraction.
__device__ __forceinline__ void taped_ds_fnma_vopd2x(
    float2& acc0, float2 lv0, float2 uv0,
    float2& acc1, float2 lv1, float2 uv1)
{
    float p0 = __fmul_rn(lv0.x, uv0.x);
    float p1 = __fmul_rn(lv1.x, uv1.x);
    float e0 = __fmaf_rn(lv0.x, uv0.x, -p0);
    float e1 = __fmaf_rn(lv1.x, uv1.x, -p1);
    float q0 = __fmaf_rn(lv0.x, uv0.y, __fmaf_rn(lv0.y, uv0.x, e0));
    float q1 = __fmaf_rn(lv1.x, uv1.y, __fmaf_rn(lv1.y, uv1.x, e1));
    float2 m0 = isfinite(p0) ? ds_quick_two_sum(p0, q0) : ds_make(p0, 0.0f);
    float2 m1 = isfinite(p1) ? ds_quick_two_sum(p1, q1) : ds_make(p1, 0.0f);

    float bx0 = -m0.x, by0 = -m0.y;
    float bx1 = -m1.x, by1 = -m1.y;
    float s0x = __fadd_rn(acc0.x, bx0);
    float s1x = __fadd_rn(acc1.x, bx1);
    float bb0 = __fadd_rn(s0x, -acc0.x);
    float bb1 = __fadd_rn(s1x, -acc1.x);
    float s0y = __fadd_rn(__fadd_rn(acc0.x, -__fadd_rn(s0x, -bb0)), __fadd_rn(bx0, -bb0));
    float s1y = __fadd_rn(__fadd_rn(acc1.x, -__fadd_rn(s1x, -bb1)), __fadd_rn(bx1, -bb1));

    float t0x = __fadd_rn(acc0.y, by0);
    float t1x = __fadd_rn(acc1.y, by1);
    float bt0 = __fadd_rn(t0x, -acc0.y);
    float bt1 = __fadd_rn(t1x, -acc1.y);
    float t0y = __fadd_rn(__fadd_rn(acc0.y, -__fadd_rn(t0x, -bt0)), __fadd_rn(by0, -bt0));
    float t1y = __fadd_rn(__fadd_rn(acc1.y, -__fadd_rn(t1x, -bt1)), __fadd_rn(by1, -bt1));

    float c0 = __fadd_rn(s0y, t0x);
    float c1 = __fadd_rn(s1y, t1x);
    float2 v0 = ds_quick_two_sum(s0x, c0);
    float2 v1 = ds_quick_two_sum(s1x, c1);
    float w0 = __fadd_rn(t0y, v0.y);
    float w1 = __fadd_rn(t1y, v1.y);
    float2 r0 = ds_quick_two_sum(v0.x, w0);
    float2 r1 = ds_quick_two_sum(v1.x, w1);
    acc0 = isfinite(r0.x) ? r0 : ds_make(r0.x, 0.0f);
    acc1 = isfinite(r1.x) ? r1 : ds_make(r1.x, 0.0f);
}

// Full-VRAM Left-Looking Doolittle DoubleSingle kernel with division-free `inv_piv`.
extern "C" __global__ __launch_bounds__(64) void taped_lu_real_ds(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                float2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S + tid];
                    float2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = ds_sub(acc, ds_mul(lv, uv));
                }
                float2 inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                float2 l_val = ds_mul(acc, inv_d);
                if (!tds_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                float2 piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S + tid];
                    float2 uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = ds_sub(piv, ds_mul(lv, uv));
                }
                if (!tds_is_finite(piv) || piv.x == 0.0f || fabsf(piv.x) < min_piv) {
                    slots[d_idx] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float2 inv_piv = ds_div(ds_make(1.0f, 0.0f), piv);
                if (!tds_is_finite(inv_piv) || inv_piv.x == 0.0f) {
                    slots[d_idx] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                float2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S + tid];
                    float2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = ds_sub(acc, ds_mul(lv, uv));
                }
                if (!tds_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = acc;
            }
            if (ok == 0u) { break; }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 1u; r < N; ++r) {
            unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
            if (fs == fe) { continue; }
            float2 sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                float2 lv = slots[(unsigned long long)fo.y * S + tid];
                float2 sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = ds_sub(sum, ds_mul(lv, sv));
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float2 sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                float2 uv = slots[(unsigned long long)bo.y * S + tid];
                float2 xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = ds_sub(sum, ds_mul(uv, xv));
            }
            float2 inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!tds_is_finite(inv_diag) || inv_diag.x == 0.0f) { ok = 0u; break; }
            float2 xk = ds_mul(sum, inv_diag);
            if (!tds_is_finite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

// 2x-ILP Dual-Issue VOPD wave32 Left-Looking Doolittle DoubleSingle kernel (`<= 48` VGPRs,
// 0 spills): each 32-lane wave processes 64 coalesced circuits (`tid0`, `tid1 = tid0 + 32`),
// keeping full WGP wave occupancy (`>= 32` workgroups at `B = 2048`) while saturating dual-issue VALU.
extern "C" __global__ __launch_bounds__(32) void taped_lu_real_ds_vopd2x(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int g_tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int wave_id = g_tid >> 5;
    unsigned int lane = g_tid & 31u;
    unsigned int tid0 = (wave_id << 6) + lane;
    if (tid0 >= p.batch_size) { return; }
    unsigned int tid1_raw = tid0 + 32u;
    bool has1 = (tid1_raw < p.batch_size);
    unsigned int tid1 = has1 ? tid1_raw : tid0;

    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok0 = 1u;
    unsigned int ok1 = has1 ? 1u : 0u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];
            unsigned long long d_off_row = (unsigned long long)diag_s * S;

            for (unsigned int s = row_start; s < diag_s; ++s) {
                unsigned long long soff = (unsigned long long)s * S;
                float2 acc0 = slots[soff + tid0];
                float2 acc1 = slots[soff + tid1];
                unsigned int ds_i = dot_ptr[s], de_i = dot_ptr[s + 1u];
                for (unsigned int op = ds_i; op < de_i; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned long long loff = (unsigned long long)lu.x * S;
                    unsigned long long uoff = (unsigned long long)lu.y * S;
                    taped_ds_fnma_vopd2x(
                        acc0, slots[loff + tid0], slots[uoff + tid0],
                        acc1, slots[loff + tid1], slots[uoff + tid1]);
                }
                unsigned long long inv_off = (unsigned long long)diag_slots[slot_col_idx[s]] * S;
                float2 l0 = ds_mul(acc0, slots[inv_off + tid0]);
                float2 l1 = ds_mul(acc1, slots[inv_off + tid1]);
                if (ok0 != 0u) {
                    if (tds_is_finite(l0)) {
                        slots[soff + tid0] = l0;
                    } else {
                        slots[d_off_row + tid0] = ds_make(0.0f, 0.0f);
                        ok0 = 0u;
                    }
                }
                if (ok1 != 0u) {
                    if (tds_is_finite(l1)) {
                        slots[soff + tid1] = l1;
                    } else {
                        slots[d_off_row + tid1] = ds_make(0.0f, 0.0f);
                        ok1 = 0u;
                    }
                }
            }
            if (ok0 == 0u && ok1 == 0u) { break; }

            {
                float2 piv0 = slots[d_off_row + tid0];
                float2 piv1 = slots[d_off_row + tid1];
                unsigned int ds_i = dot_ptr[diag_s], de_i = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds_i; op < de_i; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned long long loff = (unsigned long long)lu.x * S;
                    unsigned long long uoff = (unsigned long long)lu.y * S;
                    taped_ds_fnma_vopd2x(
                        piv0, slots[loff + tid0], slots[uoff + tid0],
                        piv1, slots[loff + tid1], slots[uoff + tid1]);
                }
                if (ok0 != 0u) {
                    if (!tds_is_finite(piv0) || piv0.x == 0.0f || fabsf(piv0.x) < min_piv) {
                        slots[d_off_row + tid0] = ds_make(0.0f, 0.0f);
                        ok0 = 0u;
                    }
                }
                if (ok1 != 0u) {
                    if (!tds_is_finite(piv1) || piv1.x == 0.0f || fabsf(piv1.x) < min_piv) {
                        slots[d_off_row + tid1] = ds_make(0.0f, 0.0f);
                        ok1 = 0u;
                    }
                }
                float2 inv0 = (ok0 != 0u) ? ds_div(ds_make(1.0f, 0.0f), piv0) : ds_make(0.0f, 0.0f);
                float2 inv1 = (ok1 != 0u) ? ds_div(ds_make(1.0f, 0.0f), piv1) : ds_make(0.0f, 0.0f);
                if (ok0 != 0u) {
                    if (tds_is_finite(inv0) && inv0.x != 0.0f) {
                        slots[d_off_row + tid0] = inv0;
                    } else {
                        slots[d_off_row + tid0] = ds_make(0.0f, 0.0f);
                        ok0 = 0u;
                    }
                }
                if (ok1 != 0u) {
                    if (tds_is_finite(inv1) && inv1.x != 0.0f) {
                        slots[d_off_row + tid1] = inv1;
                    } else {
                        slots[d_off_row + tid1] = ds_make(0.0f, 0.0f);
                        ok1 = 0u;
                    }
                }
            }
            if (ok0 == 0u && ok1 == 0u) { break; }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                unsigned long long soff = (unsigned long long)s * S;
                float2 acc0 = slots[soff + tid0];
                float2 acc1 = slots[soff + tid1];
                unsigned int ds_i = dot_ptr[s], de_i = dot_ptr[s + 1u];
                for (unsigned int op = ds_i; op < de_i; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned long long loff = (unsigned long long)lu.x * S;
                    unsigned long long uoff = (unsigned long long)lu.y * S;
                    taped_ds_fnma_vopd2x(
                        acc0, slots[loff + tid0], slots[uoff + tid0],
                        acc1, slots[loff + tid1], slots[uoff + tid1]);
                }
                if (ok0 != 0u) {
                    if (tds_is_finite(acc0)) {
                        slots[soff + tid0] = acc0;
                    } else {
                        slots[d_off_row + tid0] = ds_make(0.0f, 0.0f);
                        ok0 = 0u;
                    }
                }
                if (ok1 != 0u) {
                    if (tds_is_finite(acc1)) {
                        slots[soff + tid1] = acc1;
                    } else {
                        slots[d_off_row + tid1] = ds_make(0.0f, 0.0f);
                        ok1 = 0u;
                    }
                }
            }
            if (ok0 == 0u && ok1 == 0u) { break; }
        }
    }

    if ((ok0 != 0u || ok1 != 0u) && p.mode != 1u) {
        for (unsigned int r = 1u; r < N; ++r) {
            unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
            if (fs == fe) { continue; }
            unsigned long long r_off = (unsigned long long)r * S;
            float2 sum0 = rhs[r_off + tid0];
            float2 sum1 = rhs[r_off + tid1];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                unsigned long long loff = (unsigned long long)fo.y * S;
                unsigned long long soff = (unsigned long long)fo.x * S;
                taped_ds_fnma_vopd2x(
                    sum0, slots[loff + tid0], rhs[soff + tid0],
                    sum1, slots[loff + tid1], rhs[soff + tid1]);
            }
            if (ok0 != 0u) { rhs[r_off + tid0] = sum0; }
            if (ok1 != 0u) { rhs[r_off + tid1] = sum1; }
        }

        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            unsigned long long k_off = (unsigned long long)k * S;
            float2 sum0 = rhs[k_off + tid0];
            float2 sum1 = rhs[k_off + tid1];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                unsigned long long uoff = (unsigned long long)bo.y * S;
                unsigned long long xoff = (unsigned long long)bo.x * S;
                taped_ds_fnma_vopd2x(
                    sum0, slots[uoff + tid0], rhs[xoff + tid0],
                    sum1, slots[uoff + tid1], rhs[xoff + tid1]);
            }
            unsigned long long doff = (unsigned long long)diag_slots[k] * S;
            float2 inv0 = slots[doff + tid0];
            float2 inv1 = slots[doff + tid1];
            if (ok0 != 0u && (!tds_is_finite(inv0) || inv0.x == 0.0f)) { ok0 = 0u; }
            if (ok1 != 0u && (!tds_is_finite(inv1) || inv1.x == 0.0f)) { ok1 = 0u; }
            float2 x0 = ds_mul(sum0, inv0);
            float2 x1 = ds_mul(sum1, inv1);
            if (ok0 != 0u) {
                if (tds_is_finite(x0)) { rhs[k_off + tid0] = x0; } else { ok0 = 0u; }
            }
            if (ok1 != 0u) {
                if (tds_is_finite(x1)) { rhs[k_off + tid1] = x1; } else { ok1 = 0u; }
            }
            if (ok0 == 0u && ok1 == 0u) { break; }
        }
    }

    status_out[tid0] = ok0;
    if (has1) { status_out[tid1] = ok1; }
}

// Full-VRAM Left-Looking Doolittle DoubleSingleComplex kernel with division-free `inv_piv`.
extern "C" __global__ __launch_bounds__(64) void taped_lu_cplx_ds(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float4* slots,
    float4* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                ds_complex acc = tf4_to_dsc(slots[(unsigned long long)s * S + tid]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    ds_complex lv = tf4_to_dsc(slots[(unsigned long long)lu.x * S + tid]);
                    ds_complex uv = tf4_to_dsc(slots[(unsigned long long)lu.y * S + tid]);
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                ds_complex inv_d = tf4_to_dsc(slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid]);
                ds_complex l_val = dsc_mul(acc, inv_d);
                if (!tdsc_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = tdsc_to_f4(l_val);
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                ds_complex piv = tf4_to_dsc(slots[d_idx]);
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    ds_complex lv = tf4_to_dsc(slots[(unsigned long long)lu.x * S + tid]);
                    ds_complex uv = tf4_to_dsc(slots[(unsigned long long)lu.y * S + tid]);
                    piv = dsc_sub(piv, dsc_mul(lv, uv));
                }
                float pm = fabsf(piv.re.x) + fabsf(piv.im.x);
                if (!tdsc_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0f) {
                    slots[d_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                ds_complex inv_piv = dsc_div(dsc_from_f32(1.0f, 0.0f), piv);
                float ipm = fabsf(inv_piv.re.x) + fabsf(inv_piv.im.x);
                if (!tdsc_is_finite(inv_piv) || ipm == 0.0f) {
                    slots[d_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[d_idx] = tdsc_to_f4(inv_piv);
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                ds_complex acc = tf4_to_dsc(slots[(unsigned long long)s * S + tid]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    ds_complex lv = tf4_to_dsc(slots[(unsigned long long)lu.x * S + tid]);
                    ds_complex uv = tf4_to_dsc(slots[(unsigned long long)lu.y * S + tid]);
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                if (!tdsc_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = tdsc_to_f4(acc);
            }
            if (ok == 0u) { break; }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 1u; r < N; ++r) {
            unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
            if (fs == fe) { continue; }
            ds_complex sum = tf4_to_dsc(rhs[(unsigned long long)r * S + tid]);
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                ds_complex lv = tf4_to_dsc(slots[(unsigned long long)fo.y * S + tid]);
                ds_complex sv = tf4_to_dsc(rhs[(unsigned long long)fo.x * S + tid]);
                sum = dsc_sub(sum, dsc_mul(lv, sv));
            }
            rhs[(unsigned long long)r * S + tid] = tdsc_to_f4(sum);
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            ds_complex sum = tf4_to_dsc(rhs[(unsigned long long)k * S + tid]);
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                ds_complex uv = tf4_to_dsc(slots[(unsigned long long)bo.y * S + tid]);
                ds_complex xv = tf4_to_dsc(rhs[(unsigned long long)bo.x * S + tid]);
                sum = dsc_sub(sum, dsc_mul(uv, xv));
            }
            ds_complex inv_diag = tf4_to_dsc(slots[(unsigned long long)diag_slots[k] * S + tid]);
            float idm = fabsf(inv_diag.re.x) + fabsf(inv_diag.im.x);
            if (!tdsc_is_finite(inv_diag) || idm == 0.0f) { ok = 0u; break; }
            ds_complex xk = dsc_mul(sum, inv_diag);
            if (!tdsc_is_finite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = tdsc_to_f4(xk);
        }
    }
    status_out[tid] = ok;
}

// Cooperative wave32 Left-Looking Doolittle DoubleSingle LDS kernel (num_slots [+ n] <= 256 -> <= 64 KiB).
// Split-planar XOR-swizzled LDS (`s_hi`, `s_lo`, `r_hi`, `r_lo`) guarantees 0 LDS bank conflicts.
extern "C" __global__ __launch_bounds__(32) void taped_lu_real_ds_lds(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    unsigned int NS = p.num_slots;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    unsigned int s_words = NS << 5;
    unsigned int r_words = N << 5;
    float* s_hi = smem;
    float* s_lo = s_hi + s_words;
    float* r_hi = s_lo + s_words;
    float* r_lo = r_hi + r_words;

    for (unsigned int s = 0u; s < NS; ++s) {
        float2 v = slots[(unsigned long long)s * S + tid];
        unsigned int idx = lds_swiz32(s, lane);
        s_hi[idx] = v.x;
        s_lo[idx] = v.y;
    }

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float2 acc = make_float2(s_hi[si], s_lo[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = ds_sub(acc, ds_mul(make_float2(s_hi[li], s_lo[li]),
                                             make_float2(s_hi[ui], s_lo[ui])));
                }
                unsigned int di = lds_swiz32(diag_slots[slot_col_idx[s]], lane);
                float2 l_val = ds_mul(acc, make_float2(s_hi[di], s_lo[di]));
                if (!tds_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_hi[si] = l_val.x;
                s_lo[si] = l_val.y;
            }
            if (ok == 0u) { break; }

            {
                unsigned int di = lds_swiz32(diag_s, lane);
                float2 piv = make_float2(s_hi[di], s_lo[di]);
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    piv = ds_sub(piv, ds_mul(make_float2(s_hi[li], s_lo[li]),
                                             make_float2(s_hi[ui], s_lo[ui])));
                }
                if (!tds_is_finite(piv) || piv.x == 0.0f || fabsf(piv.x) < min_piv) {
                    slots[(unsigned long long)diag_s * S + tid] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float2 inv_piv = ds_div(ds_make(1.0f, 0.0f), piv);
                if (!tds_is_finite(inv_piv) || inv_piv.x == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_hi[di] = inv_piv.x;
                s_lo[di] = inv_piv.y;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float2 acc = make_float2(s_hi[si], s_lo[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = ds_sub(acc, ds_mul(make_float2(s_hi[li], s_lo[li]),
                                             make_float2(s_hi[ui], s_lo[ui])));
                }
                if (!tds_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = ds_make(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_hi[si] = acc.x;
                s_lo[si] = acc.y;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S + tid] = make_float2(s_hi[idx], s_lo[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 0u; r < N; ++r) {
            float2 b = rhs[(unsigned long long)r * S + tid];
            if (!tds_is_finite(b)) { ok = 0u; break; }
            unsigned int idx = lds_swiz32(r, lane);
            r_hi[idx] = b.x;
            r_lo[idx] = b.y;
        }
        if (ok == 1u) {
            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                float2 sum = make_float2(r_hi[ri], r_lo[ri]);
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    unsigned int li = lds_swiz32(fo.y, lane);
                    unsigned int si = lds_swiz32(fo.x, lane);
                    sum = ds_sub(sum, ds_mul(make_float2(s_hi[li], s_lo[li]),
                                             make_float2(r_hi[si], r_lo[si])));
                }
                r_hi[ri] = sum.x;
                r_lo[ri] = sum.y;
            }
            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                float2 sum = make_float2(r_hi[ki], r_lo[ki]);
                unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    sum = ds_sub(sum, ds_mul(make_float2(s_hi[ui], s_lo[ui]),
                                             make_float2(r_hi[xi], r_lo[xi])));
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                float2 inv_diag = make_float2(s_hi[di], s_lo[di]);
                if (!tds_is_finite(inv_diag) || inv_diag.x == 0.0f) { ok = 0u; break; }
                float2 xk = ds_mul(sum, inv_diag);
                if (!tds_is_finite(xk)) { ok = 0u; break; }
                r_hi[ki] = xk.x;
                r_lo[ki] = xk.y;
            }
        }
        if (ok == 1u) {
            for (unsigned int r = 0u; r < N; ++r) {
                unsigned int idx = lds_swiz32(r, lane);
                rhs[(unsigned long long)r * S + tid] = make_float2(r_hi[idx], r_lo[idx]);
            }
        }
    }

    status_out[tid] = ok;
}

// Cooperative wave32 Left-Looking Doolittle DoubleSingleComplex LDS kernel
// (num_slots [+ n] <= 128 -> <= 64 KiB, split-planar XOR-swizzled 0-bank-conflict LDS).
extern "C" __global__ __launch_bounds__(32) void taped_lu_complex_dsc_lds(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float4* slots,
    float4* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    unsigned int NS = p.num_slots;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    unsigned int s_words = NS << 5;
    unsigned int r_words = N << 5;
    float* s_rh = smem;
    float* s_rl = s_rh + s_words;
    float* s_ih = s_rl + s_words;
    float* s_il = s_ih + s_words;
    float* r_rh = s_il + s_words;
    float* r_rl = r_rh + r_words;
    float* r_ih = r_rl + r_words;
    float* r_il = r_ih + r_words;

    for (unsigned int s = 0u; s < NS; ++s) {
        float4 v = slots[(unsigned long long)s * S + tid];
        unsigned int idx = lds_swiz32(s, lane);
        s_rh[idx] = v.x;
        s_rl[idx] = v.y;
        s_ih[idx] = v.z;
        s_il[idx] = v.w;
    }

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                ds_complex acc = sf4_to_dsc_taped(s_rh[si], s_rl[si], s_ih[si], s_il[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    ds_complex lv = sf4_to_dsc_taped(s_rh[li], s_rl[li], s_ih[li], s_il[li]);
                    ds_complex uv = sf4_to_dsc_taped(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]);
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                unsigned int di = lds_swiz32(diag_slots[slot_col_idx[s]], lane);
                ds_complex inv_d = sf4_to_dsc_taped(s_rh[di], s_rl[di], s_ih[di], s_il[di]);
                ds_complex l_val = dsc_mul(acc, inv_d);
                if (!tdsc_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float4 fv = tdsc_to_f4(l_val);
                s_rh[si] = fv.x; s_rl[si] = fv.y; s_ih[si] = fv.z; s_il[si] = fv.w;
            }
            if (ok == 0u) { break; }

            {
                unsigned int di = lds_swiz32(diag_s, lane);
                ds_complex piv = sf4_to_dsc_taped(s_rh[di], s_rl[di], s_ih[di], s_il[di]);
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    ds_complex lv = sf4_to_dsc_taped(s_rh[li], s_rl[li], s_ih[li], s_il[li]);
                    ds_complex uv = sf4_to_dsc_taped(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]);
                    piv = dsc_sub(piv, dsc_mul(lv, uv));
                }
                float pm = fabsf(piv.re.x) + fabsf(piv.im.x);
                if (!tdsc_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                ds_complex inv_piv = dsc_div(dsc_from_f32(1.0f, 0.0f), piv);
                float ipm = fabsf(inv_piv.re.x) + fabsf(inv_piv.im.x);
                if (!tdsc_is_finite(inv_piv) || ipm == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float4 fv = tdsc_to_f4(inv_piv);
                s_rh[di] = fv.x; s_rl[di] = fv.y; s_ih[di] = fv.z; s_il[di] = fv.w;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                ds_complex acc = sf4_to_dsc_taped(s_rh[si], s_rl[si], s_ih[si], s_il[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    ds_complex lv = sf4_to_dsc_taped(s_rh[li], s_rl[li], s_ih[li], s_il[li]);
                    ds_complex uv = sf4_to_dsc_taped(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]);
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                if (!tdsc_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float4 fv = tdsc_to_f4(acc);
                s_rh[si] = fv.x; s_rl[si] = fv.y; s_ih[si] = fv.z; s_il[si] = fv.w;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S + tid] =
                    make_float4(s_rh[idx], s_rl[idx], s_ih[idx], s_il[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 0u; r < N; ++r) {
            float4 b4 = rhs[(unsigned long long)r * S + tid];
            ds_complex b = tf4_to_dsc(b4);
            if (!tdsc_is_finite(b)) { ok = 0u; break; }
            unsigned int idx = lds_swiz32(r, lane);
            r_rh[idx] = b4.x; r_rl[idx] = b4.y; r_ih[idx] = b4.z; r_il[idx] = b4.w;
        }
        if (ok == 1u) {
            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                ds_complex sum = sf4_to_dsc_taped(r_rh[ri], r_rl[ri], r_ih[ri], r_il[ri]);
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    unsigned int li = lds_swiz32(fo.y, lane);
                    unsigned int si = lds_swiz32(fo.x, lane);
                    ds_complex lv = sf4_to_dsc_taped(s_rh[li], s_rl[li], s_ih[li], s_il[li]);
                    ds_complex sv = sf4_to_dsc_taped(r_rh[si], r_rl[si], r_ih[si], r_il[si]);
                    sum = dsc_sub(sum, dsc_mul(lv, sv));
                }
                float4 fv = tdsc_to_f4(sum);
                r_rh[ri] = fv.x; r_rl[ri] = fv.y; r_ih[ri] = fv.z; r_il[ri] = fv.w;
            }
            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                ds_complex sum = sf4_to_dsc_taped(r_rh[ki], r_rl[ki], r_ih[ki], r_il[ki]);
                unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    ds_complex uv = sf4_to_dsc_taped(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]);
                    ds_complex xv = sf4_to_dsc_taped(r_rh[xi], r_rl[xi], r_ih[xi], r_il[xi]);
                    sum = dsc_sub(sum, dsc_mul(uv, xv));
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                ds_complex inv_d = sf4_to_dsc_taped(s_rh[di], s_rl[di], s_ih[di], s_il[di]);
                float idm = fabsf(inv_d.re.x) + fabsf(inv_d.im.x);
                if (!tdsc_is_finite(inv_d) || idm == 0.0f) { ok = 0u; break; }
                ds_complex xk = dsc_mul(sum, inv_d);
                if (!tdsc_is_finite(xk)) { ok = 0u; break; }
                float4 fv = tdsc_to_f4(xk);
                r_rh[ki] = fv.x; r_rl[ki] = fv.y; r_ih[ki] = fv.z; r_il[ki] = fv.w;
            }
        }
        if (ok == 1u) {
            for (unsigned int r = 0u; r < N; ++r) {
                unsigned int idx = lds_swiz32(r, lane);
                rhs[(unsigned long long)r * S + tid] =
                    make_float4(r_rh[idx], r_rl[idx], r_ih[idx], r_il[idx]);
            }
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
    real_f32_lds: Arc<HipPipeline>,
    cplx_f32_lds: Arc<HipPipeline>,
    real_ds: Arc<HipPipeline>,
    real_ds_vopd2x: Arc<HipPipeline>,
    cplx_ds: Arc<HipPipeline>,
    real_ds_lds: Arc<HipPipeline>,
    cplx_ds_lds: Arc<HipPipeline>,
}

static TAPED_LU_PIPES: OnceLock<Result<TapedLuPipelines, HipError>> = OnceLock::new();

fn taped_lu_pipelines(ctx: &HipContext) -> Result<&'static TapedLuPipelines, HipError> {
    let res = TAPED_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{TAPED_COMMON_HIP}\n{TAPED_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_fast_v6",
                &fast_src,
                &[
                    "taped_lu_real_f32",
                    "taped_lu_real_f64",
                    "taped_lu_cplx_f32",
                    "taped_lu_cplx_f64",
                    "taped_lu_real_f32_lds",
                    "taped_lu_complex_c32_lds",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        let ds_src = format!("{DS_FLOAT2_HIP_HEADER}\n{TAPED_COMMON_HIP}\n{TAPED_DS_BODY_HIP}");
        let ds_opts = HipCompileOptions::strict_ieee()
            .with_flag("-mllvm")
            .with_flag("-amdgpu-enable-vopd=true");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_ds_v7",
                &ds_src,
                &[
                    "taped_lu_real_ds",
                    "taped_lu_real_ds_vopd2x",
                    "taped_lu_cplx_ds",
                    "taped_lu_real_ds_lds",
                    "taped_lu_complex_dsc_lds",
                ],
                &ds_opts,
            )?
            .into_iter();
        Ok(TapedLuPipelines {
            real_f32: fast_it.next().expect("taped_lu_real_f32"),
            real_f64: fast_it.next().expect("taped_lu_real_f64"),
            cplx_f32: fast_it.next().expect("taped_lu_cplx_f32"),
            cplx_f64: fast_it.next().expect("taped_lu_cplx_f64"),
            real_f32_lds: fast_it.next().expect("taped_lu_real_f32_lds"),
            cplx_f32_lds: fast_it.next().expect("taped_lu_complex_c32_lds"),
            real_ds: ds_it.next().expect("taped_lu_real_ds"),
            real_ds_vopd2x: ds_it.next().expect("taped_lu_real_ds_vopd2x"),
            cplx_ds: ds_it.next().expect("taped_lu_cplx_ds"),
            real_ds_lds: ds_it.next().expect("taped_lu_real_ds_lds"),
            cplx_ds_lds: ds_it.next().expect("taped_lu_complex_dsc_lds"),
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

/// Compute dynamic LDS byte size for the `wave32` cooperative left-looking taped kernel, returning
/// `Some(bytes)` when the circuit fits cleanly within RDNA 4's `64 KiB` LDS budget and `None` when
/// the full-VRAM kernel should be dispatched instead.
#[inline]
fn taped_lds_bytes_if_eligible(
    prec: HipGpuPrecision,
    is_complex: bool,
    num_slots: usize,
    n: usize,
    mode: u32,
) -> Option<u32> {
    if !matches!(prec, HipGpuPrecision::Fp32 | HipGpuPrecision::DoubleSingle) || mode == 2 {
        return None;
    }

    let elem = taped_elem_bytes(prec, is_complex);
    let lds_elems = if mode == 1 {
        num_slots
    } else {
        num_slots.saturating_add(n)
    };
    let bytes = lds_elems.saturating_mul(32).saturating_mul(elem);

    (bytes > 0 && bytes <= TAPED_LDS_BUDGET_BYTES).then_some(bytes as u32)
}

/// Group right-looking [`BatchRefactorTape`] FMA updates by destination slot into a left-looking
/// Doolittle CSR dot-product schedule `(dot_ptr, dot_ops)` where each slot is written once.
fn build_doolittle_dots(
    num_slots: usize,
    fma_ops: &[TapeFmaOp],
) -> Result<(Vec<u32>, Vec<[u32; 2]>), HipError> {
    let mut counts = vec![0u32; num_slots];

    for op in fma_ops {
        let dst = op.dst_slot as usize;

        if dst >= num_slots {
            return Err(HipError::InvalidArgument {
                message: "BatchRefactorTape FMA destination slot out of bounds".into(),
            });
        }

        counts[dst] = counts[dst]
            .checked_add(1)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "Doolittle dot count overflow".into(),
            })?;
    }

    let mut dot_ptr = Vec::with_capacity(num_slots + 1);
    let mut total = 0u32;
    dot_ptr.push(0u32);

    for &cnt in &counts {
        total = total
            .checked_add(cnt)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "Doolittle dot offset overflow".into(),
            })?;
        dot_ptr.push(total);
    }

    let mut cursor = dot_ptr[..num_slots].to_vec();
    let mut dot_ops = vec![[0u32; 2]; fma_ops.len()];

    for op in fma_ops {
        let dst = op.dst_slot as usize;
        let pos = cursor[dst] as usize;
        dot_ops[pos] = [op.l_slot, op.u_slot];
        cursor[dst] += 1;
    }

    Ok((dot_ptr, dot_ops))
}

/// Group forward-substitution triangular updates by destination row `r` into a compact CSR
/// schedule `(fwd_ptr, fwd_ops)` storing `[src_row, slot]` pairs so each GPU thread accumulates
/// row `r` in a single register before writing `rhs[r]` once.
fn build_fwd_grouped(
    n: usize,
    fwd_ops: &[TapeTriOp],
) -> Result<(Vec<u32>, Vec<[u32; 2]>), HipError> {
    let mut counts = vec![0u32; n];

    for op in fwd_ops {
        let dst = op.dst_row as usize;

        if dst >= n {
            return Err(HipError::InvalidArgument {
                message: "BatchRefactorTape forward op destination row out of bounds".into(),
            });
        }

        counts[dst] = counts[dst]
            .checked_add(1)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "forward triangular op count overflow".into(),
            })?;
    }

    let mut fwd_ptr = Vec::with_capacity(n + 1);
    let mut total = 0u32;
    fwd_ptr.push(0u32);

    for &cnt in &counts {
        total = total
            .checked_add(cnt)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "forward triangular op offset overflow".into(),
            })?;
        fwd_ptr.push(total);
    }

    let mut cursor = fwd_ptr[..n].to_vec();
    let mut grouped = vec![[0u32; 2]; fwd_ops.len()];

    for op in fwd_ops {
        let dst = op.dst_row as usize;
        let pos = cursor[dst] as usize;
        grouped[pos] = [op.src_row, op.slot];
        cursor[dst] += 1;
    }

    Ok((fwd_ptr, grouped))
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
/// transient / AC iterations with zero per-call `hipMalloc` and automatic per-mode
/// [`HipGraphExec`] caching (`mode = 0` factor+solve, `mode = 1` factor-only, `mode = 2`
/// solve-only).
pub struct HipBatchedTapedWorkspace {
    // Cached graphs indexed by `mode` (0, 1, 2); MUST drop strictly BEFORE captured VRAM buffers.
    cached_graphs: [Option<(usize, u64, HipGraphExec)>; 3],
    kernel_args: HipKernelArgs,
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
            .field("cached_graph", &self.is_using_hip_graph())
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

    /// Return `true` when at least one replayable [`HipGraphExec`] is cached for this workspace.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.cached_graphs.iter().any(Option::is_some)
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
    slot_row_ptr: HipBuffer,
    slot_col_idx: HipBuffer,
    diag_slots: HipBuffer,
    dot_ptr: HipBuffer,
    dot_ops: HipBuffer,
    fwd_ptr: HipBuffer,
    fwd_ops: HipBuffer,
    back_ptr: HipBuffer,
    back_ops: HipBuffer,
}

impl UploadedHipTape {
    /// Launch the optimal left-looking Doolittle kernel onto `flight` using preallocated
    /// `args` (`0` heap allocations):
    /// 1. `wave32` cooperative 64 KiB XOR-swizzled LDS kernel when the circuit fits in LDS;
    /// 2. 2×-ILP dual-issue VOPD `wave32` `DoubleSingle` kernel (`taped_lu_real_ds_vopd2x`) for
    ///    real `DoubleSingle` batches with `batch_size >= 64` that exceed LDS;
    /// 3. Full-VRAM left-looking Doolittle `inv_piv` kernel otherwise.
    ///
    /// # Safety
    /// Caller guarantees `self` and all three device buffers remain alive and free of data races
    /// until `flight` completes, and buffer sizes match `(num_slots, n, batch_size, stride)`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_kernel(
        &self,
        flight: &HipFlight,
        prec: HipGpuPrecision,
        is_complex: bool,
        slots: &HipBuffer,
        rhs: &HipBuffer,
        status: &HipBuffer,
        params: BatchedTapedParams,
        args: &mut HipKernelArgs,
    ) -> Result<(), HipError> {
        let batch_size = params.batch_size as usize;

        args.clear();
        args.push_buffer(&self.slot_row_ptr)
            .push_buffer(&self.slot_col_idx)
            .push_buffer(&self.diag_slots)
            .push_buffer(&self.dot_ptr)
            .push_buffer(&self.dot_ops)
            .push_buffer(&self.fwd_ptr)
            .push_buffer(&self.fwd_ops)
            .push_buffer(&self.back_ptr)
            .push_buffer(&self.back_ops)
            .push_buffer(slots)
            .push_buffer(rhs)
            .push_buffer(status)
            .push_pod(&params);

        // Occupancy-aware cooperative wave32 Full-LDS dispatch:
        // On RDNA 4 (64 KiB LDS / CU), `<= 32 KiB` LDS sustains >= 2 waves/CU across all batch
        // sizes, whereas `> 32 KiB` LDS caps occupancy at 1 wave/CU (2048 concurrent lanes on
        // 64 CUs), so for `batch_size > 2048` and `> 32 KiB` LDS the 0-LDS L2/Infinity-Cache
        // left-looking kernel achieves higher multi-wave throughput.
        if let Some(dyn_lds_bytes) = taped_lds_bytes_if_eligible(
            prec,
            is_complex,
            params.num_slots as usize,
            params.n as usize,
            params.mode,
        ) && (dyn_lds_bytes <= 32_768 || batch_size <= 2048)
        {
            let pipe = match (prec, is_complex) {
                (HipGpuPrecision::Fp32, false) => &self.pipes.real_f32_lds,
                (HipGpuPrecision::DoubleSingle, false) => &self.pipes.real_ds_lds,
                (HipGpuPrecision::Fp32, true) => &self.pipes.cplx_f32_lds,
                (HipGpuPrecision::DoubleSingle, true) => &self.pipes.cplx_ds_lds,
                (HipGpuPrecision::Fp64 | HipGpuPrecision::Auto, _) => unreachable!(),
            };

            // SAFETY: Validated left-looking schedule and caller-owned device buffers stay live
            // through `flight` completion; `dyn_lds_bytes <= TAPED_LDS_BUDGET_BYTES`.
            return unsafe {
                flight.launch(
                    pipe,
                    Dim3::grid_1d_for(params.batch_size, 32),
                    Dim3::new_1d(32),
                    dyn_lds_bytes,
                    args,
                )
            };
        }

        // Dispatch 2x-ILP dual-issue VOPD wave32 kernel (64 lanes / 32-thread workgroup) for
        // very large full-VRAM real DoubleSingle batches (`batch_size >= 8192`) where 2x schedule
        // load amortization outweighs higher VGPR count (`39` vs `22`).
        if prec == HipGpuPrecision::DoubleSingle && !is_complex && batch_size >= 8192 {
            // SAFETY: Each 32-thread wave32 workgroup processes 64 lanes (2 circuits/thread).
            return unsafe {
                flight.launch(
                    &self.pipes.real_ds_vopd2x,
                    Dim3::grid_1d_for(params.batch_size, 64),
                    Dim3::new_1d(32),
                    0,
                    args,
                )
            };
        }

        let (pipe, blk) = match (prec, is_complex) {
            (HipGpuPrecision::Fp32, false) => (&self.pipes.real_f32, 64u32),
            (HipGpuPrecision::DoubleSingle, false) => (&self.pipes.real_ds, 64u32),
            (HipGpuPrecision::Fp64, false) => (&self.pipes.real_f64, 64u32),
            (HipGpuPrecision::Fp32, true) => (&self.pipes.cplx_f32, 64u32),
            (HipGpuPrecision::DoubleSingle, true) => (&self.pipes.cplx_ds, 64u32),
            (HipGpuPrecision::Fp64, true) => (&self.pipes.cplx_f64, 64u32),
            (HipGpuPrecision::Auto, _) => unreachable!(),
        };

        // SAFETY: Validated left-looking schedule and caller-owned device buffers stay live
        // through `flight`; `blk` strictly obeys each kernel's `__launch_bounds__`.
        unsafe {
            flight.launch(
                pipe,
                Dim3::grid_1d_for(params.batch_size, blk),
                Dim3::new_1d(blk),
                0,
                args,
            )
        }
    }
}

/// Persistent host scratch buffers owned by [`HipBatchedTapedLu`] so warm streaming GPU solves,
/// overlapped cache-line-tiled Zen 5 `FP64` polish, and CPU complex fallbacks allocate `0` bytes.
struct TapedHostScratch {
    kernel_args: HipKernelArgs,
    chunk_lu_f64: Vec<f64>,
    chunk_x_f64: Vec<f64>,
    chunk_lu_c64: Vec<Complex64>,
    chunk_x_c64: Vec<Complex64>,
    x_tile_f64: Vec<[f64; 8]>,
    res_tile_f64: Vec<[f64; 8]>,
    res_cand_tile_f64: Vec<[f64; 8]>,
    dx_tile_f64: Vec<[f64; 8]>,
    xc_tile_f64: Vec<[f64; 8]>,
    x_s_f64: Vec<f64>,
    dx_s_f64: Vec<f64>,
    xc_s_f64: Vec<f64>,
    x_tile_c64: Vec<[Complex64; 4]>,
    res_tile_c64: Vec<[Complex64; 4]>,
    res_cand_tile_c64: Vec<[Complex64; 4]>,
    dx_tile_c64: Vec<[Complex64; 4]>,
    xc_tile_c64: Vec<[Complex64; 4]>,
    x_abs_tile_c64: Vec<[f64; 4]>,
    x_s_c64: Vec<Complex64>,
    dx_s_c64: Vec<Complex64>,
    xc_s_c64: Vec<Complex64>,
    x_abs_s_c64: Vec<f64>,
    inv_diag_c64: Vec<Complex64>,
    use_inv_diag_c64: Vec<bool>,
}

/// Non-power-of-two padded SoA stride avoiding Zen 5 L1D/L2 4 KiB / 64 KiB cache-set aliasing.
#[inline]
fn padded_chunk_stride(count: usize, elem_bytes: usize) -> usize {
    let min_align = 64usize / elem_bytes; // 8 for f64, 4 for Complex64
    let aligned = count.next_multiple_of(min_align);
    let row_bytes = aligned * elem_bytes;
    if row_bytes >= 4096 && row_bytes.is_multiple_of(4096) {
        aligned + min_align
    } else {
        aligned
    }
}

impl TapedHostScratch {
    fn new(n: usize) -> Self {
        Self {
            kernel_args: HipKernelArgs::with_capacity(24),
            chunk_lu_f64: Vec::new(),
            chunk_x_f64: Vec::new(),
            chunk_lu_c64: Vec::new(),
            chunk_x_c64: Vec::new(),
            x_tile_f64: Vec::new(),
            res_tile_f64: Vec::new(),
            res_cand_tile_f64: Vec::new(),
            dx_tile_f64: Vec::new(),
            xc_tile_f64: Vec::new(),
            x_s_f64: Vec::new(),
            dx_s_f64: Vec::new(),
            xc_s_f64: Vec::new(),
            x_tile_c64: Vec::new(),
            res_tile_c64: Vec::new(),
            res_cand_tile_c64: Vec::new(),
            dx_tile_c64: Vec::new(),
            xc_tile_c64: Vec::new(),
            x_abs_tile_c64: Vec::new(),
            x_s_c64: Vec::new(),
            dx_s_c64: Vec::new(),
            xc_s_c64: Vec::new(),
            x_abs_s_c64: Vec::new(),
            inv_diag_c64: vec![Complex64::ZERO; n],
            use_inv_diag_c64: vec![false; n],
        }
    }

    fn ensure_real_polish(&mut self, num_slots: usize, n: usize, chunk_lanes: usize) {
        let lu_stride = padded_chunk_stride(chunk_lanes, 8);
        let lu_need = num_slots * lu_stride;
        let x_need = n * lu_stride;
        if self.chunk_lu_f64.len() < lu_need {
            self.chunk_lu_f64.resize(lu_need, 0.0);
        }
        if self.chunk_x_f64.len() < x_need {
            self.chunk_x_f64.resize(x_need, 0.0);
        }
        if self.x_tile_f64.len() < n {
            self.x_tile_f64.resize(n, [0.0; 8]);
            self.res_tile_f64.resize(n, [0.0; 8]);
            self.res_cand_tile_f64.resize(n, [0.0; 8]);
            self.dx_tile_f64.resize(n, [0.0; 8]);
            self.xc_tile_f64.resize(n, [0.0; 8]);
            self.x_s_f64.resize(n, 0.0);
            self.dx_s_f64.resize(n, 0.0);
            self.xc_s_f64.resize(n, 0.0);
        }
    }

    fn ensure_complex_polish(&mut self, num_slots: usize, n: usize, chunk_lanes: usize) {
        let lu_stride = padded_chunk_stride(chunk_lanes, 16);
        let lu_need = num_slots * lu_stride;
        let x_need = n * lu_stride;
        if self.chunk_lu_c64.len() < lu_need {
            self.chunk_lu_c64.resize(lu_need, Complex64::ZERO);
        }
        if self.chunk_x_c64.len() < x_need {
            self.chunk_x_c64.resize(x_need, Complex64::ZERO);
        }
        if self.x_tile_c64.len() < n {
            self.x_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.res_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.res_cand_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.dx_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.xc_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.x_abs_tile_c64.resize(n, [0.0; 4]);
            self.x_s_c64.resize(n, Complex64::ZERO);
            self.dx_s_c64.resize(n, Complex64::ZERO);
            self.xc_s_c64.resize(n, Complex64::ZERO);
            self.x_abs_s_c64.resize(n, 0.0);
        }
    }
}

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
                slots,
                rhs,
                status,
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
                            slots_dev,
                            rhs_dev,
                            status_dev,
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
                    &ws.slots_dev,
                    &ws.rhs_dev,
                    &ws.status_dev,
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
            batch_size,
            stride,
            min_pivot,
            ok_lanes,
            inv_diag_c64,
            use_inv_diag_c64,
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
        let num_chunks = batch_size.div_ceil(chunk_lanes);
        let num_bufs = num_chunks.min(3);

        // Lease pinned & VRAM buffers from `HipArena::global()` into fixed stack arrays (0 allocs;
        // declared BEFORE streams so streams synchronize on drop before any arena lease is freed!).
        let mut pin_s: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_r: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_st: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_s: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_r: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_st: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        for bi in 0..num_bufs {
            pin_s[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * scalar_bytes,
            )?);
            pin_r[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                n * chunk_lanes * scalar_bytes,
            )?);
            pin_st[bi] = Some(lease_arena_pinned_bytes(gpu.ctx, chunk_lanes * 4)?);
            dev_s[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * scalar_bytes,
            )?);
            dev_r[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                n * chunk_lanes * scalar_bytes,
            )?);
            dev_st[bi] = Some(lease_arena_device_bytes(gpu.ctx, chunk_lanes * 4)?);
        }

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if polish_steps > 0 {
            scratch.ensure_real_polish(num_slots, n, chunk_lanes);
        }

        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        if num_chunks == 1 {
            let start = 0usize;
            let end = batch_size;
            let count = end - start;
            let mut pf = PooledFlight::checkout(gpu.ctx)?;
            pack_real_chunk(
                prec,
                num_slots,
                n,
                stride,
                start,
                end,
                slots,
                rhs_piv,
                pin_s[0].as_mut().expect("pin_s[0]"),
                pin_r[0].as_mut().expect("pin_r[0]"),
            );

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
                lds_slots: 0,
                min_pivot_f64: min_pivot,
            };
            let fl = pf.flight();
            let ps0 = pin_s[0].as_mut().expect("pin_s[0]");
            let pr0 = pin_r[0].as_mut().expect("pin_r[0]");
            let pst0 = pin_st[0].as_mut().expect("pin_st[0]");
            let ds0 = dev_s[0].as_mut().expect("dev_s[0]");
            let dr0 = dev_r[0].as_mut().expect("dev_r[0]");
            let dst0 = dev_st[0].as_mut().expect("dev_st[0]");

            // SAFETY: Validated bytecode & arena leases live through `synchronize()`.
            unsafe {
                fl.upload_async(ps0, ds0, s_bytes)?;
                fl.upload_async(pr0, dr0, r_bytes)?;
                fl.record_start()?;
                gpu.enqueue_kernel(
                    fl,
                    prec,
                    false,
                    ds0,
                    dr0,
                    dst0,
                    params,
                    &mut scratch.kernel_args,
                )?;
                fl.record_end()?;
                fl.download_async(ds0, ps0, s_bytes)?;
                fl.download_async(dr0, pr0, r_bytes)?;
                fl.download_async(dst0, pst0, st_bytes)?;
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
            let (st_ok, chunk_berr) = consume_real_chunk(
                &self.tape,
                prec,
                stride,
                start,
                end,
                polish_steps,
                pin_s[0].as_ref().expect("pin_s[0]"),
                pin_r[0].as_ref().expect("pin_r[0]"),
                pin_st[0].as_ref().expect("pin_st[0]"),
                slots,
                rhs_piv,
                ok_lanes,
                &mut scratch,
            );
            stable += st_ok;
            max_berr = max_berr.max(chunk_berr);
        } else {
            let mut streams = PooledTripleStreams::checkout(gpu.ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for ci in 0..num_chunks {
                let start = ci * chunk_lanes;
                let end = (start + chunk_lanes).min(batch_size);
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
                    let (st_ok, chunk_berr) = consume_real_chunk(
                        &self.tape,
                        prec,
                        stride,
                        p_start,
                        p_end,
                        polish_steps,
                        pin_s[bi].as_ref().expect("pin_s[bi]"),
                        pin_r[bi].as_ref().expect("pin_r[bi]"),
                        pin_st[bi].as_ref().expect("pin_st[bi]"),
                        slots,
                        rhs_piv,
                        ok_lanes,
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
                }

                pack_real_chunk(
                    prec,
                    num_slots,
                    n,
                    stride,
                    start,
                    end,
                    slots,
                    rhs_piv,
                    pin_s[bi].as_mut().expect("pin_s[bi]"),
                    pin_r[bi].as_mut().expect("pin_r[bi]"),
                );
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
                    lds_slots: 0,
                    min_pivot_f64: min_pivot,
                };
                let ring = streams.ring();
                let psb = pin_s[bi].as_mut().expect("pin_s[bi]");
                let prb = pin_r[bi].as_mut().expect("pin_r[bi]");
                let pstb = pin_st[bi].as_mut().expect("pin_st[bi]");
                let dsb = dev_s[bi].as_mut().expect("dev_s[bi]");
                let drb = dev_r[bi].as_mut().expect("dev_r[bi]");
                let dstb = dev_st[bi].as_mut().expect("dev_st[bi]");

                // SAFETY: Slot `bi` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d.upload_async(psb, dsb, s_bytes)?;
                    ring.h2d.upload_async(prb, drb, r_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[bi])?;

                    ring.compute.wait_event(&ring.h2d_done[bi])?;
                    ring.compute.record_event(&ring.compute_start[bi])?;
                    gpu.enqueue_kernel(
                        &ring.compute,
                        prec,
                        false,
                        dsb,
                        drb,
                        dstb,
                        params,
                        &mut scratch.kernel_args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[bi])?;

                    ring.d2h.wait_event(&ring.compute_done[bi])?;
                    ring.d2h.download_async(dsb, psb, s_bytes)?;
                    ring.d2h.download_async(drb, prb, r_bytes)?;
                    ring.d2h.download_async(dstb, pstb, st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[bi])?;
                }
                in_flight[bi] = Some((start, end));
            }

            let first_tail = num_chunks.saturating_sub(num_bufs);
            for tail_ci in first_tail..num_chunks {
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
                    let (st_ok, chunk_berr) = consume_real_chunk(
                        &self.tape,
                        prec,
                        stride,
                        p_start,
                        p_end,
                        polish_steps,
                        pin_s[bi].as_ref().expect("pin_s[bi]"),
                        pin_r[bi].as_ref().expect("pin_r[bi]"),
                        pin_st[bi].as_ref().expect("pin_st[bi]"),
                        slots,
                        rhs_piv,
                        ok_lanes,
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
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
        let num_chunks = batch_size.div_ceil(chunk_lanes);
        let num_bufs = num_chunks.min(3);

        let mut pin_s: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_r: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut pin_st: [Option<PinnedBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_s: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_r: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        let mut dev_st: [Option<HipBufferLease<'static>>; 3] = [None, None, None];
        for bi in 0..num_bufs {
            pin_s[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * elem_bytes,
            )?);
            pin_r[bi] = Some(lease_arena_pinned_bytes(
                gpu.ctx,
                n * chunk_lanes * elem_bytes,
            )?);
            pin_st[bi] = Some(lease_arena_pinned_bytes(gpu.ctx, chunk_lanes * 4)?);
            dev_s[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                num_slots * chunk_lanes * elem_bytes,
            )?);
            dev_r[bi] = Some(lease_arena_device_bytes(
                gpu.ctx,
                n * chunk_lanes * elem_bytes,
            )?);
            dev_st[bi] = Some(lease_arena_device_bytes(gpu.ctx, chunk_lanes * 4)?);
        }

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if polish_steps > 0 {
            scratch.ensure_complex_polish(num_slots, n, chunk_lanes);
        }

        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        if num_chunks == 1 {
            let start = 0usize;
            let end = batch_size;
            let count = end - start;
            let mut pf = PooledFlight::checkout(gpu.ctx)?;
            pack_complex_chunk(
                prec,
                num_slots,
                n,
                stride,
                start,
                end,
                slots,
                rhs_piv,
                pin_s[0].as_mut().expect("pin_s[0]"),
                pin_r[0].as_mut().expect("pin_r[0]"),
            );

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
                lds_slots: 0,
                min_pivot_f64: min_pivot,
            };
            let fl = pf.flight();
            let ps0 = pin_s[0].as_mut().expect("pin_s[0]");
            let pr0 = pin_r[0].as_mut().expect("pin_r[0]");
            let pst0 = pin_st[0].as_mut().expect("pin_st[0]");
            let ds0 = dev_s[0].as_mut().expect("dev_s[0]");
            let dr0 = dev_r[0].as_mut().expect("dev_r[0]");
            let dst0 = dev_st[0].as_mut().expect("dev_st[0]");

            // SAFETY: Validated tape bytecode and arena leases live through `synchronize()`.
            unsafe {
                fl.upload_async(ps0, ds0, s_bytes)?;
                fl.upload_async(pr0, dr0, r_bytes)?;
                fl.record_start()?;
                gpu.enqueue_kernel(
                    fl,
                    prec,
                    true,
                    ds0,
                    dr0,
                    dst0,
                    params,
                    &mut scratch.kernel_args,
                )?;
                fl.record_end()?;
                fl.download_async(ds0, ps0, s_bytes)?;
                fl.download_async(dr0, pr0, r_bytes)?;
                fl.download_async(dst0, pst0, st_bytes)?;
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
            let (st_ok, chunk_berr) = consume_complex_chunk(
                &self.tape,
                prec,
                stride,
                start,
                end,
                polish_steps,
                pin_s[0].as_ref().expect("pin_s[0]"),
                pin_r[0].as_ref().expect("pin_r[0]"),
                pin_st[0].as_ref().expect("pin_st[0]"),
                slots,
                rhs_piv,
                ok_lanes,
                &mut scratch,
            );
            stable += st_ok;
            max_berr = max_berr.max(chunk_berr);
        } else {
            let mut streams = PooledTripleStreams::checkout(gpu.ctx)?;
            let mut in_flight: [Option<(usize, usize)>; 3] = [None, None, None];

            for ci in 0..num_chunks {
                let start = ci * chunk_lanes;
                let end = (start + chunk_lanes).min(batch_size);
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
                    let (st_ok, chunk_berr) = consume_complex_chunk(
                        &self.tape,
                        prec,
                        stride,
                        p_start,
                        p_end,
                        polish_steps,
                        pin_s[bi].as_ref().expect("pin_s[bi]"),
                        pin_r[bi].as_ref().expect("pin_r[bi]"),
                        pin_st[bi].as_ref().expect("pin_st[bi]"),
                        slots,
                        rhs_piv,
                        ok_lanes,
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
                }

                pack_complex_chunk(
                    prec,
                    num_slots,
                    n,
                    stride,
                    start,
                    end,
                    slots,
                    rhs_piv,
                    pin_s[bi].as_mut().expect("pin_s[bi]"),
                    pin_r[bi].as_mut().expect("pin_r[bi]"),
                );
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
                    lds_slots: 0,
                    min_pivot_f64: min_pivot,
                };
                let ring = streams.ring();
                let psb = pin_s[bi].as_mut().expect("pin_s[bi]");
                let prb = pin_r[bi].as_mut().expect("pin_r[bi]");
                let pstb = pin_st[bi].as_mut().expect("pin_st[bi]");
                let dsb = dev_s[bi].as_mut().expect("dev_s[bi]");
                let drb = dev_r[bi].as_mut().expect("dev_r[bi]");
                let dstb = dev_st[bi].as_mut().expect("dev_st[bi]");

                // SAFETY: Slot `bi` is idle, events order H2D -> Compute -> D2H, and `streams`
                // synchronizes on drop before any arena lease is released.
                unsafe {
                    ring.h2d.upload_async(psb, dsb, s_bytes)?;
                    ring.h2d.upload_async(prb, drb, r_bytes)?;
                    ring.h2d.record_event(&ring.h2d_done[bi])?;

                    ring.compute.wait_event(&ring.h2d_done[bi])?;
                    ring.compute.record_event(&ring.compute_start[bi])?;
                    gpu.enqueue_kernel(
                        &ring.compute,
                        prec,
                        true,
                        dsb,
                        drb,
                        dstb,
                        params,
                        &mut scratch.kernel_args,
                    )?;
                    ring.compute.record_event(&ring.compute_done[bi])?;

                    ring.d2h.wait_event(&ring.compute_done[bi])?;
                    ring.d2h.download_async(dsb, psb, s_bytes)?;
                    ring.d2h.download_async(drb, prb, r_bytes)?;
                    ring.d2h.download_async(dstb, pstb, st_bytes)?;
                    ring.d2h.record_event(&ring.d2h_done[bi])?;
                }
                in_flight[bi] = Some((start, end));
            }

            let first_tail = num_chunks.saturating_sub(num_bufs);
            for tail_ci in first_tail..num_chunks {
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
                    let (st_ok, chunk_berr) = consume_complex_chunk(
                        &self.tape,
                        prec,
                        stride,
                        p_start,
                        p_end,
                        polish_steps,
                        pin_s[bi].as_ref().expect("pin_s[bi]"),
                        pin_r[bi].as_ref().expect("pin_r[bi]"),
                        pin_st[bi].as_ref().expect("pin_st[bi]"),
                        slots,
                        rhs_piv,
                        ok_lanes,
                        &mut scratch,
                    );
                    stable += st_ok;
                    max_berr = max_berr.max(chunk_berr);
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

#[allow(clippy::too_many_arguments)]
fn pack_real_chunk(
    prec: HipGpuPrecision,
    num_slots: usize,
    n: usize,
    stride: usize,
    start: usize,
    end: usize,
    slots_in: &[f64],
    rhs_in: &[f64],
    ps: &mut PinnedHostBuffer,
    pr: &mut PinnedHostBuffer,
) {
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
                ds[s_idx * count..(s_idx + 1) * count]
                    .copy_from_slice(&slots_in[s_idx * stride + start..s_idx * stride + end]);
            }
            let dr = pr.as_mut_slice::<f64>(n * count);
            for r_idx in 0..n {
                dr[r_idx * count..(r_idx + 1) * count]
                    .copy_from_slice(&rhs_in[r_idx * stride + start..r_idx * stride + end]);
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_real_slots_into(
    prec: HipGpuPrecision,
    num_slots: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    ps: &PinnedHostBuffer,
    slots_out: &mut [f64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let s_out = ps.as_slice::<f32>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = f64::from(v);
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let s_out = ps.as_slice::<[f32; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = ds_to_f64(v);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let s_out = ps.as_slice::<f64>(num_slots * count);
            for s_idx in 0..num_slots {
                slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end]
                    .copy_from_slice(&s_out[s_idx * count..(s_idx + 1) * count]);
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_real_rhs_into(
    prec: HipGpuPrecision,
    n: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    pr: &PinnedHostBuffer,
    rhs_out: &mut [f64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let r_out = pr.as_slice::<f32>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = f64::from(v);
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let r_out = pr.as_slice::<[f32; 2]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = ds_to_f64(v);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let r_out = pr.as_slice::<f64>(n * count);
            for r_idx in 0..n {
                rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end]
                    .copy_from_slice(&r_out[r_idx * count..(r_idx + 1) * count]);
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn consume_real_chunk(
    tape: &BatchRefactorTape,
    prec: HipGpuPrecision,
    stride: usize,
    start: usize,
    end: usize,
    polish_steps: usize,
    ps: &PinnedHostBuffer,
    pr: &PinnedHostBuffer,
    pst: &PinnedHostBuffer,
    slots_out: &mut [f64],
    rhs_out: &mut [f64],
    ok_lanes: &mut [bool],
    scratch: &mut TapedHostScratch,
) -> (usize, f64) {
    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let count = end - start;
    let st = pst.as_slice::<u32>(count);
    let mut stable = 0usize;

    for (local, &st_val) in st.iter().enumerate() {
        let ok = st_val == 1;
        ok_lanes[start + local] = ok;
        stable += usize::from(ok);
    }

    if polish_steps == 0 {
        unpack_real_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        unpack_real_rhs_into(prec, n, count, stride, start, pr, rhs_out);
        restore_real_diag_pivots_chunk(tape, slots_out, stride, start, st);
        return (stable, 0.0);
    }

    // Zero-copy lazy chunk polish: unpack only tiny `rhs` (`n * count`) first and check
    // componentwise backward error against caller's untouched original `slots_out`/`rhs_out`.
    // Only unpack the much larger `slots` (`num_slots * count`) into `chunk_lu_f64` if at least
    // one lane actually needs an iterative-refinement solve (`berr > target`). For `DoubleSingle`
    // where GPU accuracy already meets `target`, this avoids `2x` full `chunk_lu` traffic!
    let TapedHostScratch {
        chunk_lu_f64,
        chunk_x_f64,
        x_tile_f64,
        res_tile_f64,
        res_cand_tile_f64,
        dx_tile_f64,
        xc_tile_f64,
        x_s_f64,
        dx_s_f64,
        xc_s_f64,
        ..
    } = scratch;

    let lu_stride = padded_chunk_stride(count, 8);
    unpack_real_rhs_into(prec, n, count, lu_stride, 0, pr, chunk_x_f64);
    let mut lu_unpacked = false;

    let mut max_berr = 0.0_f64;
    let mut local = 0usize;

    while local + 8 <= count {
        if st[local..local + 8].iter().all(|&v| v == 1) {
            let tile_berr = polish_taped_real_tile8(
                tape,
                slots_out,
                rhs_out,
                stride,
                start + local,
                chunk_lu_f64,
                &mut lu_unpacked,
                prec,
                ps,
                count,
                chunk_x_f64,
                lu_stride,
                local,
                polish_steps,
                &mut x_tile_f64[..n],
                &mut res_tile_f64[..n],
                &mut res_cand_tile_f64[..n],
                &mut dx_tile_f64[..n],
                &mut xc_tile_f64[..n],
            );
            max_berr = max_berr.max(tile_berr);
        } else {
            if !lu_unpacked {
                unpack_real_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_f64);
                lu_unpacked = true;
            }
            for j in 0..8 {
                let loc = local + j;
                if st[loc] == 1 {
                    let berr = polish_taped_real_lane_strided(
                        tape,
                        slots_out,
                        rhs_out,
                        stride,
                        start + loc,
                        chunk_lu_f64,
                        chunk_x_f64,
                        lu_stride,
                        loc,
                        polish_steps,
                        &mut x_s_f64[..n],
                        &mut dx_s_f64[..n],
                        &mut xc_s_f64[..n],
                    );
                    max_berr = max_berr.max(berr);
                }
            }
        }
        local += 8;
    }

    if local < count {
        if !lu_unpacked {
            unpack_real_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_f64);
            lu_unpacked = true;
        }
        for (loc, &st_val) in st.iter().enumerate().take(count).skip(local) {
            if st_val == 1 {
                let berr = polish_taped_real_lane_strided(
                    tape,
                    slots_out,
                    rhs_out,
                    stride,
                    start + loc,
                    chunk_lu_f64,
                    chunk_x_f64,
                    lu_stride,
                    loc,
                    polish_steps,
                    &mut x_s_f64[..n],
                    &mut dx_s_f64[..n],
                    &mut xc_s_f64[..n],
                );
                max_berr = max_berr.max(berr);
            }
        }
    }

    for r_idx in 0..n {
        rhs_out[r_idx * stride + start..r_idx * stride + end]
            .copy_from_slice(&chunk_x_f64[r_idx * lu_stride..r_idx * lu_stride + count]);
    }

    if lu_unpacked {
        restore_real_diag_pivots_chunk(tape, chunk_lu_f64, lu_stride, 0, st);
        for s_idx in 0..num_slots {
            slots_out[s_idx * stride + start..s_idx * stride + end]
                .copy_from_slice(&chunk_lu_f64[s_idx * lu_stride..s_idx * lu_stride + count]);
        }
    } else {
        unpack_real_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        restore_real_diag_pivots_chunk(tape, slots_out, stride, start, st);
    }

    (stable, max_berr)
}

#[allow(clippy::too_many_arguments)]
fn pack_complex_chunk(
    prec: HipGpuPrecision,
    num_slots: usize,
    n: usize,
    stride: usize,
    start: usize,
    end: usize,
    slots_in: &[Complex64],
    rhs_in: &[Complex64],
    ps: &mut PinnedHostBuffer,
    pr: &mut PinnedHostBuffer,
) {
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
}

#[allow(clippy::too_many_arguments)]
fn unpack_complex_slots_into(
    prec: HipGpuPrecision,
    num_slots: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    ps: &PinnedHostBuffer,
    slots_out: &mut [Complex64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let s_out = ps.as_slice::<[f32; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let s_out = ps.as_slice::<[f32; 4]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    let (re, im) = dsc_to_c64(v);
                    *d = Complex64::new(re, im);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let s_out = ps.as_slice::<[f64; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(v[0], v[1]);
                }
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_complex_rhs_into(
    prec: HipGpuPrecision,
    n: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    pr: &PinnedHostBuffer,
    rhs_out: &mut [Complex64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let r_out = pr.as_slice::<[f32; 2]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let r_out = pr.as_slice::<[f32; 4]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    let (re, im) = dsc_to_c64(v);
                    *d = Complex64::new(re, im);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let r_out = pr.as_slice::<[f64; 2]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(v[0], v[1]);
                }
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn consume_complex_chunk(
    tape: &BatchRefactorTape,
    prec: HipGpuPrecision,
    stride: usize,
    start: usize,
    end: usize,
    polish_steps: usize,
    ps: &PinnedHostBuffer,
    pr: &PinnedHostBuffer,
    pst: &PinnedHostBuffer,
    slots_out: &mut [Complex64],
    rhs_out: &mut [Complex64],
    ok_lanes: &mut [bool],
    scratch: &mut TapedHostScratch,
) -> (usize, f64) {
    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let count = end - start;
    let st = pst.as_slice::<u32>(count);
    let mut stable = 0usize;

    for (local, &st_val) in st.iter().enumerate() {
        let ok = st_val == 1;
        ok_lanes[start + local] = ok;
        stable += usize::from(ok);
    }

    if polish_steps == 0 {
        unpack_complex_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        unpack_complex_rhs_into(prec, n, count, stride, start, pr, rhs_out);
        restore_complex_diag_pivots_chunk(tape, slots_out, stride, start, st);
        return (stable, 0.0);
    }

    let TapedHostScratch {
        chunk_lu_c64,
        chunk_x_c64,
        x_tile_c64,
        res_tile_c64,
        res_cand_tile_c64,
        dx_tile_c64,
        xc_tile_c64,
        x_abs_tile_c64,
        x_s_c64,
        dx_s_c64,
        xc_s_c64,
        x_abs_s_c64,
        ..
    } = scratch;

    let lu_stride = padded_chunk_stride(count, 16);
    unpack_complex_rhs_into(prec, n, count, lu_stride, 0, pr, chunk_x_c64);
    let mut lu_unpacked = false;

    let mut max_berr = 0.0_f64;
    let mut local = 0usize;

    while local + 4 <= count {
        if st[local..local + 4].iter().all(|&v| v == 1) {
            let tile_berr = polish_taped_complex_tile4(
                tape,
                slots_out,
                rhs_out,
                stride,
                start + local,
                chunk_lu_c64,
                &mut lu_unpacked,
                prec,
                ps,
                count,
                chunk_x_c64,
                lu_stride,
                local,
                polish_steps,
                &mut x_tile_c64[..n],
                &mut res_tile_c64[..n],
                &mut res_cand_tile_c64[..n],
                &mut dx_tile_c64[..n],
                &mut xc_tile_c64[..n],
                &mut x_abs_tile_c64[..n],
            );
            max_berr = max_berr.max(tile_berr);
        } else {
            if !lu_unpacked {
                unpack_complex_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_c64);
                lu_unpacked = true;
            }
            for j in 0..4 {
                let loc = local + j;
                if st[loc] == 1 {
                    let berr = polish_taped_complex_lane_strided(
                        tape,
                        slots_out,
                        rhs_out,
                        stride,
                        start + loc,
                        chunk_lu_c64,
                        chunk_x_c64,
                        lu_stride,
                        loc,
                        polish_steps,
                        &mut x_s_c64[..n],
                        &mut dx_s_c64[..n],
                        &mut xc_s_c64[..n],
                        &mut x_abs_s_c64[..n],
                    );
                    max_berr = max_berr.max(berr);
                }
            }
        }
        local += 4;
    }

    if local < count {
        if !lu_unpacked {
            unpack_complex_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_c64);
            lu_unpacked = true;
        }
        for (loc, &st_val) in st.iter().enumerate().take(count).skip(local) {
            if st_val == 1 {
                let berr = polish_taped_complex_lane_strided(
                    tape,
                    slots_out,
                    rhs_out,
                    stride,
                    start + loc,
                    chunk_lu_c64,
                    chunk_x_c64,
                    lu_stride,
                    loc,
                    polish_steps,
                    &mut x_s_c64[..n],
                    &mut dx_s_c64[..n],
                    &mut xc_s_c64[..n],
                    &mut x_abs_s_c64[..n],
                );
                max_berr = max_berr.max(berr);
            }
        }
    }

    for r_idx in 0..n {
        rhs_out[r_idx * stride + start..r_idx * stride + end]
            .copy_from_slice(&chunk_x_c64[r_idx * lu_stride..r_idx * lu_stride + count]);
    }

    if lu_unpacked {
        restore_complex_diag_pivots_chunk(tape, chunk_lu_c64, lu_stride, 0, st);
        for s_idx in 0..num_slots {
            slots_out[s_idx * stride + start..s_idx * stride + end]
                .copy_from_slice(&chunk_lu_c64[s_idx * lu_stride..s_idx * lu_stride + count]);
        }
    } else {
        unpack_complex_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        restore_complex_diag_pivots_chunk(tape, slots_out, stride, start, st);
    }

    (stable, max_berr)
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

/// Sequential row-major restoration of `U[k, k] = 1 / inv_piv` for all stable real lanes in a chunk.
#[inline]
fn restore_real_diag_pivots_chunk(
    tape: &BatchRefactorTape,
    slots_out: &mut [f64],
    stride: usize,
    start: usize,
    st: &[u32],
) {
    let end = start + st.len();
    for &d in tape.diag_slots() {
        let row = &mut slots_out[d as usize * stride + start..d as usize * stride + end];
        for (val, &st_val) in row.iter_mut().zip(st) {
            if st_val == 1 {
                let inv_d = *val;
                if inv_d.is_finite() && inv_d != 0.0 {
                    *val = 1.0 / inv_d;
                }
            }
        }
    }
}

/// Sequential row-major restoration of `U[k, k] = 1 / inv_piv` for all stable complex lanes in a chunk.
#[inline]
fn restore_complex_diag_pivots_chunk(
    tape: &BatchRefactorTape,
    slots_out: &mut [Complex64],
    stride: usize,
    start: usize,
    st: &[u32],
) {
    let end = start + st.len();
    for &d in tape.diag_slots() {
        let row = &mut slots_out[d as usize * stride + start..d as usize * stride + end];
        for (val, &st_val) in row.iter_mut().zip(st) {
            if st_val == 1 {
                let inv_d = *val;
                if inv_d.re.is_finite()
                    && inv_d.im.is_finite()
                    && (inv_d.re.abs() + inv_d.im.abs()) > 0.0
                {
                    *val = Complex64::ONE / inv_d;
                }
            }
        }
    }
}

/// Restore `U[k, k] = 1 / inv_piv` in `slots_out` for a single stable real lane after GPU
/// factorization + division-free host polish so caller-visible `slots_out` matches CPU
/// [`BatchRefactorTape::factor_and_solve_pivoted_soa`] layout.
#[cfg(test)]
#[inline]
fn restore_real_diag_pivots_lane(
    tape: &BatchRefactorTape,
    slots_out: &mut [f64],
    lane: usize,
    stride: usize,
) {
    for &d in tape.diag_slots() {
        let idx = d as usize * stride + lane;
        let inv_d = slots_out[idx];

        if inv_d.is_finite() && inv_d != 0.0 {
            slots_out[idx] = 1.0 / inv_d;
        }
    }
}

/// Restore `U[k, k] = 1 / inv_piv` in `slots_out` for a single stable complex lane after GPU
/// factorization + division-free host polish.
#[cfg(test)]
#[inline]
fn restore_complex_diag_pivots_lane(
    tape: &BatchRefactorTape,
    slots_out: &mut [Complex64],
    lane: usize,
    stride: usize,
) {
    for &d in tape.diag_slots() {
        let idx = d as usize * stride + lane;
        let inv_d = slots_out[idx];

        if inv_d.re.is_finite() && inv_d.im.is_finite() && (inv_d.re.abs() + inv_d.im.abs()) > 0.0 {
            slots_out[idx] = Complex64::ONE / inv_d;
        }
    }
}

/// Cache-line-tiled 8-lane Zen 5 `FP64` iterative-refinement polish for contiguous real SoA lanes.
///
/// Fuses residual computation (`r = b - A*x`) and componentwise backward-error evaluation into a
/// single `SpMV` pass per step (cutting `SpMV` count in half), with full 64-byte cache-line
/// utilization and exact per-lane rollback guarantees.
#[allow(clippy::too_many_arguments)]
fn polish_taped_real_tile8(
    tape: &BatchRefactorTape,
    orig_slots: &[f64],
    orig_rhs: &[f64],
    orig_stride: usize,
    orig_base: usize,
    lu_slots: &mut [f64],
    lu_unpacked: &mut bool,
    prec: HipGpuPrecision,
    ps: &PinnedHostBuffer,
    chunk_count: usize,
    x_slots: &mut [f64],
    lu_stride: usize,
    lu_base: usize,
    steps: usize,
    x: &mut [[f64; 8]],
    res: &mut [[f64; 8]],
    res_cand: &mut [[f64; 8]],
    dx: &mut [[f64; 8]],
    x_cand: &mut [[f64; 8]],
) -> f64 {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for r in 0..n {
        let src = &x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 8];
        x[r].copy_from_slice(src);
    }

    let eval_res_and_berr = |x_cur: &[[f64; 8]], r_out: &mut [[f64; 8]]| -> [f64; 8] {
        let mut max_rel = [0.0_f64; 8];

        for r in 0..n {
            let b = &orig_rhs[r * orig_stride + orig_base..r * orig_stride + orig_base + 8];
            let mut ax = [0.0_f64; 8];
            let mut abs_ax = [
                b[0].abs(),
                b[1].abs(),
                b[2].abs(),
                b[3].abs(),
                b[4].abs(),
                b[5].abs(),
                b[6].abs(),
                b[7].abs(),
            ];

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = &orig_slots[s * orig_stride + orig_base..s * orig_stride + orig_base + 8];
                let xc = &x_cur[col_idx[s] as usize];
                for j in 0..8 {
                    let av = a[j];
                    ax[j] = av.mul_add(xc[j], ax[j]);
                    abs_ax[j] = av.abs().mul_add(xc[j].abs(), abs_ax[j]);
                }
            }

            let rr = &mut r_out[r];
            for j in 0..8 {
                let diff = b[j] - ax[j];
                rr[j] = diff;
                if abs_ax[j] > 0.0 {
                    max_rel[j] = max_rel[j].max(diff.abs() / abs_ax[j]);
                }
            }
        }

        max_rel
    };

    let mut berr = eval_res_and_berr(x, res);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut active = [false; 8];
    for j in 0..8 {
        active[j] = berr[j] > target;
    }
    let mut updated = [false; 8];

    for _ in 0..steps {
        if !active.iter().any(|&a| a) {
            break;
        }
        if !*lu_unpacked {
            unpack_real_slots_into(
                prec,
                tape.num_slots(),
                chunk_count,
                lu_stride,
                0,
                ps,
                lu_slots,
            );
            *lu_unpacked = true;
        }

        dx.copy_from_slice(res);

        for op in fwd {
            let lv = &lu_slots[op.slot as usize * lu_stride + lu_base
                ..op.slot as usize * lu_stride + lu_base + 8];
            let sv = dx[op.src_row as usize];
            let dst = &mut dx[op.dst_row as usize];
            for j in 0..8 {
                dst[j] = (-lv[j]).mul_add(sv[j], dst[j]);
            }
        }

        let mut solve_ok = active;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = &lu_slots[op.slot as usize * lu_stride + lu_base
                    ..op.slot as usize * lu_stride + lu_base + 8];
                let xv = &dx[op.src_row as usize];
                for j in 0..8 {
                    sum[j] = (-uv[j]).mul_add(xv[j], sum[j]);
                }
            }

            let inv_d = &lu_slots[diag[k] as usize * lu_stride + lu_base
                ..diag[k] as usize * lu_stride + lu_base + 8];
            let dk = &mut dx[k];
            for j in 0..8 {
                let id = inv_d[j];
                let xk = sum[j] * id;
                if !id.is_finite() || id == 0.0 || !xk.is_finite() {
                    solve_ok[j] = false;
                    dk[j] = 0.0;
                } else {
                    dk[j] = xk;
                }
            }
        }

        if !solve_ok.iter().any(|&ok| ok) {
            break;
        }

        for r in 0..n {
            for j in 0..8 {
                x_cand[r][j] = x[r][j] + dx[r][j];
            }
        }

        let next_berr = eval_res_and_berr(x_cand, res_cand);
        let mut accept = [false; 8];
        let mut any_accept = false;

        for j in 0..8 {
            if active[j] {
                if solve_ok[j] && next_berr[j] < berr[j] {
                    berr[j] = next_berr[j];
                    updated[j] = true;
                    accept[j] = true;
                    any_accept = true;
                    if berr[j] <= target {
                        active[j] = false;
                    }
                } else {
                    active[j] = false;
                }
            }
        }

        if any_accept {
            for r in 0..n {
                for j in 0..8 {
                    if accept[j] {
                        x[r][j] = x_cand[r][j];
                        res[r][j] = res_cand[r][j];
                    }
                }
            }
        } else {
            break;
        }
    }

    if updated.iter().any(|&u| u) {
        for (r, xr) in x.iter().enumerate() {
            let dst = &mut x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 8];
            for j in 0..8 {
                if updated[j] {
                    dst[j] = xr[j];
                }
            }
        }
    }

    berr.into_iter().fold(0.0_f64, f64::max)
}

/// Overlapped host `FP64` iterative-refinement polish for a single real lane supporting distinct
/// `(orig_stride, orig_lane)` and `(lu_stride, lu_lane)` addressing.
#[allow(clippy::too_many_arguments)]
fn polish_taped_real_lane_strided(
    tape: &BatchRefactorTape,
    orig_slots: &[f64],
    orig_rhs: &[f64],
    orig_stride: usize,
    orig_lane: usize,
    lu_slots: &[f64],
    x_slots: &mut [f64],
    lu_stride: usize,
    lu_lane: usize,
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
        x[r] = x_slots[r * lu_stride + lu_lane];
    }

    let eval_berr = |x_cur: &[f64]| -> f64 {
        let mut max_rel = 0.0_f64;

        for r in 0..n {
            let b = orig_rhs[r * orig_stride + orig_lane];
            let mut ax = 0.0_f64;
            let mut abs_ax = b.abs();

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * orig_stride + orig_lane];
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
                ax = orig_slots[s * orig_stride + orig_lane].mul_add(x[col_idx[s] as usize], ax);
            }

            dx[r] = orig_rhs[r * orig_stride + orig_lane] - ax;
        }

        for op in fwd {
            let lv = lu_slots[op.slot as usize * lu_stride + lu_lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] = (-lv).mul_add(sv, dx[op.dst_row as usize]);
        }

        let mut solve_ok = true;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * lu_stride + lu_lane];
                sum = (-uv).mul_add(dx[op.src_row as usize], sum);
            }

            let inv_d = lu_slots[diag[k] as usize * lu_stride + lu_lane];

            if !inv_d.is_finite() || inv_d == 0.0 {
                solve_ok = false;
                break;
            }

            let xk = sum * inv_d;

            if !xk.is_finite() {
                solve_ok = false;
                break;
            }

            dx[k] = xk;
        }

        if !solve_ok {
            break;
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
            x_slots[r * lu_stride + lu_lane] = v;
        }
    }

    berr
}

/// Cache-line-tiled 4-lane Zen 5 `Complex64` iterative-refinement polish for contiguous complex
/// SoA lanes (4 × 16 B = 64 B full L1 cache line per slot).
///
/// Fuses residual computation (`r = b - A*x`) and componentwise backward-error evaluation into a
/// single branchless vectorized `SpMV` pass per step (with exact `hypot` fallback on extreme
/// exponents), cutting complex `SpMV` work in half.
#[allow(clippy::too_many_arguments)]
fn polish_taped_complex_tile4(
    tape: &BatchRefactorTape,
    orig_slots: &[Complex64],
    orig_rhs: &[Complex64],
    orig_stride: usize,
    orig_base: usize,
    lu_slots: &mut [Complex64],
    lu_unpacked: &mut bool,
    prec: HipGpuPrecision,
    ps: &PinnedHostBuffer,
    chunk_count: usize,
    x_slots: &mut [Complex64],
    lu_stride: usize,
    lu_base: usize,
    steps: usize,
    x: &mut [[Complex64; 4]],
    res: &mut [[Complex64; 4]],
    res_cand: &mut [[Complex64; 4]],
    dx: &mut [[Complex64; 4]],
    x_cand: &mut [[Complex64; 4]],
    x_abs: &mut [[f64; 4]],
) -> f64 {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for r in 0..n {
        let src = &x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 4];
        x[r].copy_from_slice(src);
    }

    let eval_res_and_berr = |x_cur: &[[Complex64; 4]],
                             r_out: &mut [[Complex64; 4]],
                             x_abs_buf: &mut [[f64; 4]]|
     -> [f64; 4] {
        // Branchless `|x|_inf + |x|_1`? Use exact branchless Euclidean norm `(re^2 + im^2).sqrt()`
        // (vectorizes to a single `vsqrtpd` per 4 lanes!) with exact `hypot` fallback if any lane
        // hits overflow or underflow (`!is_finite()` or `0.0` from extreme exponents).
        for i in 0..n {
            for j in 0..4 {
                let z = x_cur[i][j];
                x_abs_buf[i][j] = (z.re * z.re + z.im * z.im).sqrt();
            }
        }

        let mut max_rel = [0.0_f64; 4];

        for r in 0..n {
            let b = &orig_rhs[r * orig_stride + orig_base..r * orig_stride + orig_base + 4];
            let mut ax_re = [0.0_f64; 4];
            let mut ax_im = [0.0_f64; 4];
            let mut abs_ax = [
                (b[0].re * b[0].re + b[0].im * b[0].im).sqrt(),
                (b[1].re * b[1].re + b[1].im * b[1].im).sqrt(),
                (b[2].re * b[2].re + b[2].im * b[2].im).sqrt(),
                (b[3].re * b[3].re + b[3].im * b[3].im).sqrt(),
            ];

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = &orig_slots[s * orig_stride + orig_base..s * orig_stride + orig_base + 4];
                let c = col_idx[s] as usize;
                let xc = &x_cur[c];
                let xac = &x_abs_buf[c];
                for j in 0..4 {
                    let ar = a[j].re;
                    let ai = a[j].im;
                    let xr = xc[j].re;
                    let xi = xc[j].im;
                    ax_re[j] = ar.mul_add(xr, (-ai).mul_add(xi, ax_re[j]));
                    ax_im[j] = ar.mul_add(xi, ai.mul_add(xr, ax_im[j]));
                    let a_mag = (ar * ar + ai * ai).sqrt();
                    abs_ax[j] = a_mag.mul_add(xac[j], abs_ax[j]);
                }
            }

            let rr = &mut r_out[r];
            for j in 0..4 {
                let dr = b[j].re - ax_re[j];
                let di = b[j].im - ax_im[j];
                rr[j] = Complex64::new(dr, di);
                let den = abs_ax[j];
                let num = (dr * dr + di * di).sqrt();
                if den.is_finite() && den > 0.0 && num.is_finite() {
                    max_rel[j] = max_rel[j].max(num / den);
                } else {
                    // Exact `hypot` fallback for extreme (>1e150 or <1e-150) exponents.
                    let mut exact_den = cabs_fast(b[j]);
                    for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                        let av = orig_slots[s * orig_stride + orig_base + j];
                        let c = col_idx[s] as usize;
                        exact_den = cabs_fast(av).mul_add(cabs_fast(x_cur[c][j]), exact_den);
                    }
                    if exact_den > 0.0 {
                        max_rel[j] = max_rel[j].max(cabs_fast(rr[j]) / exact_den);
                    }
                }
            }
        }

        max_rel
    };

    let mut berr = eval_res_and_berr(x, res, x_abs);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut active = [false; 4];
    for j in 0..4 {
        active[j] = berr[j] > target;
    }
    let mut updated = [false; 4];

    for _ in 0..steps {
        if !active.iter().any(|&a| a) {
            break;
        }
        if !*lu_unpacked {
            unpack_complex_slots_into(
                prec,
                tape.num_slots(),
                chunk_count,
                lu_stride,
                0,
                ps,
                lu_slots,
            );
            *lu_unpacked = true;
        }

        dx.copy_from_slice(res);

        for op in fwd {
            let lv = &lu_slots[op.slot as usize * lu_stride + lu_base
                ..op.slot as usize * lu_stride + lu_base + 4];
            let sv = dx[op.src_row as usize];
            let dst = &mut dx[op.dst_row as usize];
            for j in 0..4 {
                let lr = lv[j].re;
                let li = lv[j].im;
                let sr = sv[j].re;
                let si = sv[j].im;
                dst[j].re = (-lr).mul_add(sr, li.mul_add(si, dst[j].re));
                dst[j].im = (-lr).mul_add(si, (-li).mul_add(sr, dst[j].im));
            }
        }

        let mut solve_ok = active;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = &lu_slots[op.slot as usize * lu_stride + lu_base
                    ..op.slot as usize * lu_stride + lu_base + 4];
                let xv = &dx[op.src_row as usize];
                for j in 0..4 {
                    let ur = uv[j].re;
                    let ui = uv[j].im;
                    let xr = xv[j].re;
                    let xi = xv[j].im;
                    sum[j].re = (-ur).mul_add(xr, ui.mul_add(xi, sum[j].re));
                    sum[j].im = (-ur).mul_add(xi, (-ui).mul_add(xr, sum[j].im));
                }
            }

            let inv_d = &lu_slots[diag[k] as usize * lu_stride + lu_base
                ..diag[k] as usize * lu_stride + lu_base + 4];
            let dk = &mut dx[k];
            for j in 0..4 {
                let id = inv_d[j];
                let xk = Complex64::new(
                    sum[j].re.mul_add(id.re, -(sum[j].im * id.im)),
                    sum[j].re.mul_add(id.im, sum[j].im * id.re),
                );
                if !id.re.is_finite()
                    || !id.im.is_finite()
                    || (id.re.abs() + id.im.abs()) == 0.0
                    || !xk.re.is_finite()
                    || !xk.im.is_finite()
                {
                    solve_ok[j] = false;
                    dk[j] = Complex64::ZERO;
                } else {
                    dk[j] = xk;
                }
            }
        }

        if !solve_ok.iter().any(|&ok| ok) {
            break;
        }

        for r in 0..n {
            for j in 0..4 {
                x_cand[r][j] = x[r][j] + dx[r][j];
            }
        }

        let next_berr = eval_res_and_berr(x_cand, res_cand, x_abs);
        let mut accept = [false; 4];
        let mut any_accept = false;

        for j in 0..4 {
            if active[j] {
                if solve_ok[j] && next_berr[j] < berr[j] {
                    berr[j] = next_berr[j];
                    updated[j] = true;
                    accept[j] = true;
                    any_accept = true;
                    if berr[j] <= target {
                        active[j] = false;
                    }
                } else {
                    active[j] = false;
                }
            }
        }

        if any_accept {
            for r in 0..n {
                for j in 0..4 {
                    if accept[j] {
                        x[r][j] = x_cand[r][j];
                        res[r][j] = res_cand[r][j];
                    }
                }
            }
        } else {
            break;
        }
    }

    if updated.iter().any(|&u| u) {
        for (r, xr) in x.iter().enumerate() {
            let dst = &mut x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 4];
            for j in 0..4 {
                if updated[j] {
                    dst[j] = xr[j];
                }
            }
        }
    }

    berr.into_iter().fold(0.0_f64, f64::max)
}

/// Overlapped host `Complex64` iterative-refinement polish for a single complex lane supporting
/// distinct `(orig_stride, orig_lane)` and `(lu_stride, lu_lane)` addressing.
#[allow(clippy::too_many_arguments)]
fn polish_taped_complex_lane_strided(
    tape: &BatchRefactorTape,
    orig_slots: &[Complex64],
    orig_rhs: &[Complex64],
    orig_stride: usize,
    orig_lane: usize,
    lu_slots: &[Complex64],
    x_slots: &mut [Complex64],
    lu_stride: usize,
    lu_lane: usize,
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
        x[r] = x_slots[r * lu_stride + lu_lane];
    }

    let eval_berr = |x_cur: &[Complex64], x_abs_buf: &mut [f64]| -> f64 {
        for i in 0..n {
            x_abs_buf[i] = cabs_fast(x_cur[i]);
        }

        let mut max_rel = 0.0_f64;

        for r in 0..n {
            let b = orig_rhs[r * orig_stride + orig_lane];
            let mut ax = Complex64::new(0.0, 0.0);
            let mut abs_ax = cabs_fast(b);

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * orig_stride + orig_lane];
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
                ax += orig_slots[s * orig_stride + orig_lane] * x[col_idx[s] as usize];
            }

            dx[r] = orig_rhs[r * orig_stride + orig_lane] - ax;
        }

        for op in fwd {
            let lv = lu_slots[op.slot as usize * lu_stride + lu_lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] -= lv * sv;
        }

        let mut solve_ok = true;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * lu_stride + lu_lane];
                sum -= uv * dx[op.src_row as usize];
            }

            let inv_d = lu_slots[diag[k] as usize * lu_stride + lu_lane];

            if !inv_d.re.is_finite()
                || !inv_d.im.is_finite()
                || (inv_d.re.abs() + inv_d.im.abs()) == 0.0
            {
                solve_ok = false;
                break;
            }

            let xk = sum * inv_d;

            if !xk.re.is_finite() || !xk.im.is_finite() {
                solve_ok = false;
                break;
            }

            dx[k] = xk;
        }

        if !solve_ok {
            break;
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
            x_slots[r * lu_stride + lu_lane] = v;
        }
    }

    berr
}

#[allow(clippy::too_many_arguments)]
fn cpu_taped_complex_with_scratch(
    tape: &BatchRefactorTape,
    slots: &mut [Complex64],
    rhs_piv: &mut [Complex64],
    batch_size: usize,
    stride: usize,
    min_pivot: f64,
    ok_lanes: &mut [bool],
    inv_diag: &mut [Complex64],
    use_inv_diag: &mut [bool],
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

            if !piv.re.is_finite()
                || !piv.im.is_finite()
                || !pm.is_finite()
                || pm < min_pivot
                || pm == 0.0
            {
                ok = false;
                break;
            }

            let inv_piv = Complex64::ONE / piv;
            let inv_ok = inv_piv.re.is_finite()
                && inv_piv.im.is_finite()
                && (inv_piv.re.abs() + inv_piv.im.abs()) > 0.0;
            inv_diag[k] = inv_piv;
            use_inv_diag[k] = inv_ok;

            for op in &div_ops[div_ptr[k] as usize..div_ptr[k + 1] as usize] {
                let d = op.dst_slot as usize * stride + lane;

                if inv_ok {
                    slots[d] *= inv_piv;
                } else {
                    slots[d] /= piv;
                }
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

                let xk = if use_inv_diag[k] {
                    sum * inv_diag[k]
                } else {
                    let d = slots[diag[k] as usize * stride + lane];
                    let dm = d.re.abs() + d.im.abs();

                    if !dm.is_finite() || dm < min_pivot || dm == 0.0 {
                        ok = false;
                        break;
                    }

                    sum / d
                };

                if !xk.re.is_finite() || !xk.im.is_finite() {
                    ok = false;
                    break;
                }

                rhs_piv[k * stride + lane] = xk;
            }
        }

        *ok_slot = ok;
        stable += usize::from(ok);
    }

    stable
}

#[cfg(test)]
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
    let mut inv_diag = vec![Complex64::ZERO; n];
    let mut use_inv_diag = vec![false; n];
    cpu_taped_complex_with_scratch(
        tape,
        slots,
        rhs_piv,
        batch_size,
        stride,
        min_pivot,
        ok_lanes,
        &mut inv_diag,
        &mut use_inv_diag,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_sparse::{CompressedMat, Coo};

    fn build_poisson(nx: usize, ny: usize) -> CompressedMat<f64, u32> {
        let n = nx * ny;
        let mut coo = Coo::<f64, u32>::new(n, n);

        for iy in 0..ny {
            for ix in 0..nx {
                let row = iy * nx + ix;
                coo.push(row, row, 4.0);

                if ix > 0 {
                    coo.push(row, row - 1, -1.0);
                }

                if ix + 1 < nx {
                    coo.push(row, row + 1, -1.0);
                }

                if iy > 0 {
                    coo.push(row, row - nx, -1.0);
                }

                if iy + 1 < ny {
                    coo.push(row, row + nx, -1.0);
                }
            }
        }

        coo.compile_csr().expect("poisson csr").0
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }

    /// CPU mirror of the left-looking Doolittle `taped_lu_real_*_lds` kernel storing `inv_piv`
    /// in `diag_slots` and executing division-free backward substitution.
    fn cpu_left_looking_inv_piv_real(
        tape: &BatchRefactorTape,
        dot_ptr: &[u32],
        dot_ops: &[[u32; 2]],
        slots: &mut [f64],
        rhs: &mut [f64],
        min_pivot: f64,
    ) -> bool {
        let n = tape.nrows();
        let row_ptr = tape.slot_row_ptr();
        let col_idx = tape.slot_col_idx();
        let diag = tape.diag_slots();

        for r in 0..n {
            let row_start = row_ptr[r] as usize;
            let diag_s = diag[r] as usize;
            let row_end = row_ptr[r + 1] as usize;

            for s in row_start..diag_s {
                let mut acc = slots[s];

                for op in &dot_ops[dot_ptr[s] as usize..dot_ptr[s + 1] as usize] {
                    acc = (-slots[op[0] as usize]).mul_add(slots[op[1] as usize], acc);
                }

                let inv_d = slots[diag[col_idx[s] as usize] as usize];
                slots[s] = acc * inv_d;
            }

            let mut piv = slots[diag_s];

            for op in &dot_ops[dot_ptr[diag_s] as usize..dot_ptr[diag_s + 1] as usize] {
                piv = (-slots[op[0] as usize]).mul_add(slots[op[1] as usize], piv);
            }

            if !piv.is_finite() || piv == 0.0 || piv.abs() < min_pivot {
                slots[diag_s] = 0.0;
                return false;
            }

            let inv_piv = 1.0 / piv;

            if !inv_piv.is_finite() || inv_piv == 0.0 {
                slots[diag_s] = 0.0;
                return false;
            }

            slots[diag_s] = inv_piv;

            for s in (diag_s + 1)..row_end {
                let mut acc = slots[s];

                for op in &dot_ops[dot_ptr[s] as usize..dot_ptr[s + 1] as usize] {
                    acc = (-slots[op[0] as usize]).mul_add(slots[op[1] as usize], acc);
                }

                slots[s] = acc;
            }
        }

        for op in tape.fwd_ops() {
            let lv = slots[op.slot as usize];
            rhs[op.dst_row as usize] =
                (-lv).mul_add(rhs[op.src_row as usize], rhs[op.dst_row as usize]);
        }

        let back_ptr = tape.back_ptr();
        let back_ops = tape.back_ops();

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = rhs[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                sum = (-slots[op.slot as usize]).mul_add(rhs[op.src_row as usize], sum);
            }

            let inv_d = slots[diag[k] as usize];

            if !inv_d.is_finite() || inv_d == 0.0 {
                return false;
            }

            rhs[k] = sum * inv_d;
        }

        true
    }

    #[test]
    fn left_looking_doolittle_inv_piv_solve_polish_and_diag_restore_parity() {
        let csr = build_poisson(5, 5);
        let tape = BatchRefactorTape::compile_from_sparse(csr.as_view()).expect("compile tape");
        let n = tape.nrows();
        let num_slots = tape.num_slots();
        let (dot_ptr, dot_ops) = build_doolittle_dots(num_slots, tape.fma_ops()).expect("dots");
        let mut seed = 0x1020_3040_5060_7080_u64;

        let row_ptr = tape.slot_row_ptr();
        let col_idx = tape.slot_col_idx();
        let mut orig_slots = vec![0.0_f64; num_slots];
        let mut orig_rhs = vec![0.0_f64; n];

        for r in 0..n {
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let c = col_idx[s] as usize;
                orig_slots[s] = if r == c { 5.5 } else { -0.4 } + 0.05 * lcg(&mut seed);
            }

            orig_rhs[r] = lcg(&mut seed);
        }

        // Reference via CPU BatchRefactorTape.
        let mut ref_slots = orig_slots.clone();
        let mut ref_rhs = orig_rhs.clone();
        assert!(
            tape.factor_and_solve_pivoted_single(&mut ref_slots, &mut ref_rhs, 1e-18)
                .expect("ref solve")
        );

        // Left-looking Doolittle with `inv_piv` stored in `diag_slots` + division-free back-sub.
        let mut lds_slots = orig_slots.clone();
        let mut lds_rhs = orig_rhs.clone();
        assert!(cpu_left_looking_inv_piv_real(
            &tape,
            &dot_ptr,
            &dot_ops,
            &mut lds_slots,
            &mut lds_rhs,
            1e-18
        ));

        let max_diff = lds_rhs
            .iter()
            .zip(&ref_rhs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-13,
            "left-looking inv_piv solve mismatch: max_diff={max_diff:.3e}"
        );

        // Perturb `lds_rhs` and `lds_slots` to simulate FP32 GPU output (keeping `inv_piv` on
        // diagonals) and verify division-free `polish_taped_real_lane_strided` reaches FP64!
        let fp32_slots: Vec<f64> = lds_slots.iter().map(|&v| f64::from(v as f32)).collect();
        let mut fp32_rhs: Vec<f64> = lds_rhs.iter().map(|&v| f64::from(v as f32)).collect();
        let mut x_s = vec![0.0_f64; n];
        let mut dx_s = vec![0.0_f64; n];
        let mut xc_s = vec![0.0_f64; n];

        let berr = polish_taped_real_lane_strided(
            &tape,
            &orig_slots,
            &orig_rhs,
            1,
            0,
            &fp32_slots,
            &mut fp32_rhs,
            1,
            0,
            4,
            &mut x_s,
            &mut dx_s,
            &mut xc_s,
        );
        assert!(berr < 1e-14, "real inv_piv polish berr={berr:.3e}");

        // Verify `build_fwd_grouped` matches ungrouped forward substitution exactly.
        let (fwd_ptr, fwd_ops_grp) = build_fwd_grouped(n, tape.fwd_ops()).expect("fwd_grouped");
        let mut y_ref: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let mut y_grp = y_ref.clone();
        for op in tape.fwd_ops() {
            let lv = lds_slots[op.slot as usize];
            y_ref[op.dst_row as usize] =
                (-lv).mul_add(y_ref[op.src_row as usize], y_ref[op.dst_row as usize]);
        }
        for r in 1..n {
            let mut sum = y_grp[r];
            for op in &fwd_ops_grp[fwd_ptr[r] as usize..fwd_ptr[r + 1] as usize] {
                sum = (-lds_slots[op[1] as usize]).mul_add(y_grp[op[0] as usize], sum);
            }
            y_grp[r] = sum;
        }
        let fwd_diff = y_ref
            .iter()
            .zip(&y_grp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(fwd_diff < 1e-13, "fwd_grouped diff={fwd_diff:.3e}");

        // Restore `U[k, k]` in `lds_slots` and verify `BatchRefactorTape::solve_pivoted_single`
        // works directly on a second RHS!
        restore_real_diag_pivots_lane(&tape, &mut lds_slots, 0, 1);
        let mut rhs2: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let mut rhs2_ref = rhs2.clone();
        assert!(
            tape.solve_pivoted_single(&lds_slots, &mut rhs2, 1e-18)
                .expect("restored solve")
        );
        assert!(
            tape.solve_pivoted_single(&ref_slots, &mut rhs2_ref, 1e-18)
                .expect("ref solve 2")
        );
        let diff2 = rhs2
            .iter()
            .zip(&rhs2_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff2 < 1e-13, "restored diag solve diff={diff2:.3e}");

        // Complex `inv_piv` polish + diag restore parity.
        let orig_c_slots: Vec<Complex64> = orig_slots
            .iter()
            .map(|&v| Complex64::new(v, 0.1 * lcg(&mut seed)))
            .collect();
        let orig_c_rhs: Vec<Complex64> = orig_rhs
            .iter()
            .map(|&v| Complex64::new(v, lcg(&mut seed)))
            .collect();
        let mut c_slots = orig_c_slots.clone();
        let mut c_rhs = orig_c_rhs.clone();
        let mut ok_c = [false];
        assert_eq!(
            cpu_taped_complex(&tape, &mut c_slots, &mut c_rhs, 1, 1, 1e-18, &mut ok_c),
            1
        );

        // Invert diagonal slots & quantize to Complex32 to mirror GPU D2H state.
        let mut c32_slots: Vec<Complex64> = c_slots
            .iter()
            .map(|z| Complex64::new(f64::from(z.re as f32), f64::from(z.im as f32)))
            .collect();

        for &d in tape.diag_slots() {
            let z = c32_slots[d as usize];
            c32_slots[d as usize] = Complex64::ONE / z;
        }

        let mut c32_rhs: Vec<Complex64> = c_rhs
            .iter()
            .map(|z| Complex64::new(f64::from(z.re as f32), f64::from(z.im as f32)))
            .collect();
        let mut cx_s = vec![Complex64::ZERO; n];
        let mut cdx_s = vec![Complex64::ZERO; n];
        let mut cxc_s = vec![Complex64::ZERO; n];
        let mut cabs_s = vec![0.0_f64; n];

        let c_berr = polish_taped_complex_lane_strided(
            &tape,
            &orig_c_slots,
            &orig_c_rhs,
            1,
            0,
            &c32_slots,
            &mut c32_rhs,
            1,
            0,
            4,
            &mut cx_s,
            &mut cdx_s,
            &mut cxc_s,
            &mut cabs_s,
        );
        assert!(c_berr < 1e-14, "complex inv_piv polish berr={c_berr:.3e}");

        restore_complex_diag_pivots_lane(&tape, &mut c32_slots, 0, 1);

        for &d in tape.diag_slots() {
            let restored = c32_slots[d as usize];
            let orig_u = c_slots[d as usize];
            let rel = cabs_fast(restored - orig_u) / cabs_fast(orig_u).max(1.0);
            assert!(rel < 1e-6, "restored complex diag rel err={rel:.3e}");
        }
    }

    #[test]
    fn cooperative_lds_budget_selection_respects_64kib_limit() {
        // Real FP32 (`elem = 4`, 128 B/slot): num_slots + n <= 512 fits in 64 KiB.
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 400, 112, 0),
            Some(65_536)
        );
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 401, 112, 0),
            None
        );
        // Mode 1 (factor-only) does not stage `rhs`, so 512 slots fits exactly!
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 512, 64, 1),
            Some(65_536)
        );
        // Mode 2 (single-RHS solve-only) uses full-VRAM streaming kernel.
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 100, 20, 2),
            None
        );

        // Real DoubleSingle & Complex32 (`elem = 8`, 256 B/slot): num_slots + n <= 256 fits.
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, false, 200, 56, 0),
            Some(65_536)
        );
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, false, 201, 56, 0),
            None
        );
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, true, 200, 56, 0),
            Some(65_536)
        );

        // Complex DoubleSingle (`elem = 16`, 512 B/slot): num_slots + n <= 128 fits.
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, true, 100, 28, 0),
            Some(65_536)
        );
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, true, 101, 28, 0),
            None
        );

        // Native FP64 always selects full-VRAM kernel.
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::Fp64, false, 64, 16, 0),
            None
        );
        assert_eq!(
            taped_lds_bytes_if_eligible(HipGpuPrecision::Fp64, true, 64, 16, 0),
            None
        );
    }
}
