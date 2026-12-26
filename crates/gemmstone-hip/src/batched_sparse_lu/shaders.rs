//! Runtime-compiled (`hiprtc`) `wave32`-friendly AMD HIP C++ kernels and `OnceLock`-cached
//! pipelines for [`super::HipBatchedSparseLu`] across `Fp32`, `DoubleSingle` (via
//! [`cauldrun_hip::DS_FLOAT2_HIP_HEADER`]), `Fp64`, `Complex32`, `DoubleSingleComplex`, and
//! `Complex64`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, HipCompileOptions, HipContext, HipError, HipPipeline, HipPod,
};

use super::HipBatchedSparsePrecision;

/// Uniform parameter block passed by value to every batched sparse LU HIP kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct BatchedSparseLuParams {
    pub(super) n: u32,
    pub(super) nnz: u32,
    pub(super) num_slots: u32,
    pub(super) batch_size: u32,
    pub(super) slot_stride: u32,
    pub(super) work_stride: u32,
    pub(super) lane_offset: u32,
    pub(super) nrhs: u32,
    pub(super) mode: u32,
    pub(super) min_pivot_f32: f32,
    pub(super) min_pivot_f64: f64,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedSparseLuParams>() == 48);
    assert!(std::mem::align_of::<BatchedSparseLuParams>() == 8);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nnz) == 4);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, num_slots) == 8);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, batch_size) == 12);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, slot_stride) == 16);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, work_stride) == 20);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, lane_offset) == 24);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nrhs) == 28);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, mode) == 32);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, min_pivot_f32) == 36);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, min_pivot_f64) == 40);
};

// SAFETY: `BatchedSparseLuParams` is `#[repr(C)]` composed solely of initialized `u32`, `f32`,
// and `f64` fields with zero implicit padding bytes and every bit pattern valid.
unsafe impl HipPod for BatchedSparseLuParams {}

/// Kernel execution mode: fused scatter + Doolittle LU factorization + multi-RHS triangular solve.
pub(super) const MODE_FACTOR_AND_SOLVE: u32 = 0;

/// Kernel execution mode: fused scatter + Doolittle LU factorization into persistent VRAM slots.
pub(super) const MODE_FACTOR_ONLY: u32 = 1;

/// Kernel execution mode: multi-RHS row-permute + triangular solve + col-unpermute from VRAM slots.
pub(super) const MODE_SOLVE_ONLY: u32 = 2;

/// Kernel execution mode: fused scatter + LU + solve without writing factored slots back to VRAM.
pub(super) const MODE_FACTOR_AND_SOLVE_NO_STORE: u32 = 3;

/// Maximum `64 KiB` LDS budget per `wave32` workgroup on RDNA 4 (`gfx1201`).
pub(super) const LDS_BUDGET_BYTES: usize = 65_536;

const SPARSE_COMMON_HIP: &str = r#"
struct BatchedSparseLuParams {
    unsigned int n;
    unsigned int nnz;
    unsigned int num_slots;
    unsigned int batch_size;
    unsigned int slot_stride;
    unsigned int work_stride;
    unsigned int lane_offset;
    unsigned int nrhs;
    unsigned int mode;
    float min_pivot_f32;
    double min_pivot_f64;
};

static_assert(sizeof(BatchedSparseLuParams) == 48, "BatchedSparseLuParams ABI size");
static_assert(sizeof(uint2) == 8, "uint2 ABI size");

// Bank-conflict-free XOR swizzle for 32-lane wave32 split-planar LDS rows:
// `(row << 5) + (lane ^ (row & 31u))` maps lanes 0..31 bijectively across all 32 LDS banks.
__device__ __forceinline__ unsigned int lds_swiz32(unsigned int row, unsigned int lane) {
    return (row << 5) + (lane ^ (row & 31u));
}
"#;

const SPARSE_FAST_HIP: &str = r#"
extern "C" __global__ void batched_sparse_lu_f32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float* vals_in,
    float* slots,
    float* rhs_io,
    float* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fmaf(-lv, uv, acc);
                }
                float l_val = acc * slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                if (!isfinite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) { ok = 0u; break; }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!isfinite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                float sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    float sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = fmaf(-lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                float sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    float xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = fmaf(-uv, xv, sum);
                }
                float inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                float xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}

extern "C" __global__ void batched_sparse_lu_f64(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const double* vals_in,
    double* slots,
    double* rhs_io,
    double* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                double acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fma(-lv, uv, acc);
                }
                double l_val = acc * slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                if (!isfinite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                double piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0;
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = fma(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0 || fabs(piv) < min_piv) { ok = 0u; break; }
                double inv_piv = 1.0 / piv;
                if (!isfinite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                double acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fma(-lv, uv, acc);
                }
                if (!isfinite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                double b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!isfinite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                double sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    double lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    double sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = fma(-lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                double sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    double uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    double xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = fma(-uv, xv, sum);
                }
                double inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                double xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}

__device__ __forceinline__ bool sc32_is_finite(float2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ float sc32_abs(float2 z) {
    float ax = fabsf(z.x);
    float ay = fabsf(z.y);
    float hi = fmaxf(ax, ay);
    float lo = fminf(ax, ay);
    if (hi == 0.0f) { return 0.0f; }
    float r = lo / hi;
    float mag = hi * sqrtf(fmaf(r, r, 1.0f));
    return isfinite(mag) ? mag : hi;
}
__device__ __forceinline__ float2 sc32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 sc32_fnma(float2 a, float2 b, float2 c) {
    float tr = fmaf(-a.x, b.x, c.x);
    float re = fmaf(a.y, b.y, tr);
    float ti = fmaf(-a.x, b.y, c.y);
    float im = fmaf(-a.y, b.x, ti);
    return make_float2(re, im);
}
__device__ __forceinline__ float2 sc32_inv(float2 b) {
    float abr = fabsf(b.x);
    float abi = fabsf(b.y);
    if (abr >= abi) {
        float r = b.y / b.x;
        float d = fmaf(b.y, r, b.x);
        return make_float2(1.0f / d, -r / d);
    } else {
        float r = b.x / b.y;
        float d = fmaf(b.x, r, b.y);
        return make_float2(r / d, -1.0f / d);
    }
}

extern "C" __global__ void batched_sparse_lu_c32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float2* vals_in,
    float2* slots,
    float2* rhs_io,
    float2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc32_fnma(lv, uv, acc);
                }
                float2 inv_d = slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                float2 l_val = sc32_mul(acc, inv_d);
                if (!sc32_is_finite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = sc32_fnma(lv, uv, piv);
                }
                float pm = sc32_abs(piv);
                if (!sc32_is_finite(piv) || !isfinite(pm) || pm == 0.0f || pm < min_piv) {
                    ok = 0u; break;
                }
                float2 inv_piv = sc32_inv(piv);
                if (!sc32_is_finite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc32_fnma(lv, uv, acc);
                }
                if (!sc32_is_finite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!sc32_is_finite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                float2 sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float2 lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    float2 sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = sc32_fnma(lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                float2 sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float2 uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    float2 xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = sc32_fnma(uv, xv, sum);
                }
                float2 inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                float2 xk = sc32_mul(sum, inv_diag);
                if (!sc32_is_finite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}

__device__ __forceinline__ bool sc64_is_finite(double2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ double sc64_abs(double2 z) {
    double ax = fabs(z.x);
    double ay = fabs(z.y);
    double hi = fmax(ax, ay);
    double lo = fmin(ax, ay);
    if (hi == 0.0) { return 0.0; }
    double r = lo / hi;
    double mag = hi * sqrt(fma(r, r, 1.0));
    return isfinite(mag) ? mag : hi;
}
__device__ __forceinline__ double2 sc64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 sc64_fnma(double2 a, double2 b, double2 c) {
    double tr = fma(-a.x, b.x, c.x);
    double re = fma(a.y, b.y, tr);
    double ti = fma(-a.x, b.y, c.y);
    double im = fma(-a.y, b.x, ti);
    return make_double2(re, im);
}
__device__ __forceinline__ double2 sc64_inv(double2 b) {
    double abr = fabs(b.x);
    double abi = fabs(b.y);
    if (abr >= abi) {
        double r = b.y / b.x;
        double d = fma(b.y, r, b.x);
        return make_double2(1.0 / d, -r / d);
    } else {
        double r = b.x / b.y;
        double d = fma(b.x, r, b.y);
        return make_double2(r / d, -1.0 / d);
    }
}

extern "C" __global__ void batched_sparse_lu_c64(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const double2* vals_in,
    double2* slots,
    double2* rhs_io,
    double2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                double2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_double2(0.0, 0.0);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc64_fnma(lv, uv, acc);
                }
                double2 inv_d = slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                double2 l_val = sc64_mul(acc, inv_d);
                if (!sc64_is_finite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                double2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_double2(0.0, 0.0);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = sc64_fnma(lv, uv, piv);
                }
                double pm = sc64_abs(piv);
                if (!sc64_is_finite(piv) || !isfinite(pm) || pm == 0.0 || pm < min_piv) {
                    ok = 0u; break;
                }
                double2 inv_piv = sc64_inv(piv);
                if (!sc64_is_finite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                double2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_double2(0.0, 0.0);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc64_fnma(lv, uv, acc);
                }
                if (!sc64_is_finite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                double2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!sc64_is_finite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                double2 sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    double2 lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    double2 sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = sc64_fnma(lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                double2 sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    double2 uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    double2 xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = sc64_fnma(uv, xv, sum);
                }
                double2 inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                double2 xk = sc64_mul(sum, inv_diag);
                if (!sc64_is_finite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}
// Tier-1 Full-LDS resident wave32 FP32 Doolittle LU + solve (num_slots + n <= 512 -> <= 64 KiB).
extern "C" __global__ __launch_bounds__(32) void batched_sparse_lu_lds_f32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float* vals_in,
    float* slots,
    float* rhs_io,
    float* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    (void)rhs_work;
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    unsigned int NS = p.num_slots;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    float* lds_slots = smem;
    float* lds_rhs = smem + (NS << 5);

    if (p.mode == 2u) {
        for (unsigned int s = 0u; s < NS; ++s) {
            lds_slots[lds_swiz32(s, lane)] = slots[(unsigned long long)s * S_slot + slot_lane];
        }
    } else {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                float l_val = acc * lds_slots[lds_swiz32(diag_slots[meta.y], lane)];
                if (!isfinite(l_val)) { ok = 0u; break; }
                lds_slots[lds_swiz32(s, lane)] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) { ok = 0u; break; }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv)) { ok = 0u; break; }
                lds_slots[lds_swiz32(diag_s, lane)] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) { ok = 0u; break; }
                lds_slots[lds_swiz32(s, lane)] = acc;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u && (p.mode == 0u || p.mode == 1u)) {
            for (unsigned int s = 0u; s < NS; ++s) {
                slots[(unsigned long long)s * S_slot + slot_lane] =
                    lds_slots[lds_swiz32(s, lane)];
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!isfinite(b)) { ok = 0u; break; }
                lds_rhs[lds_swiz32(piv_r, lane)] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int r_idx = lds_swiz32(r, lane);
                float sum = lds_rhs[r_idx];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float lv = lds_slots[lds_swiz32(fo.y, lane)];
                    float sv = lds_rhs[lds_swiz32(fo.x, lane)];
                    sum = fmaf(-lv, sv, sum);
                }
                lds_rhs[r_idx] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int k_idx = lds_swiz32(k, lane);
                float sum = lds_rhs[k_idx];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float uv = lds_slots[lds_swiz32(bo.y, lane)];
                    float xv = lds_rhs[lds_swiz32(bo.x, lane)];
                    sum = fmaf(-uv, xv, sum);
                }
                float inv_diag = lds_slots[lds_swiz32(diag_slots[k], lane)];
                float xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                lds_rhs[k_idx] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] = lds_rhs[lds_swiz32(piv_c, lane)];
            }
        }
    }

    status_out[tid] = ok;
}

// Tier-1 Full-LDS resident wave32 Complex32 Doolittle LU + solve (num_slots + n <= 256 -> <= 64 KiB).
extern "C" __global__ __launch_bounds__(32) void batched_sparse_lu_lds_c32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float2* vals_in,
    float2* slots,
    float2* rhs_io,
    float2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    (void)rhs_work;
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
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

    if (p.mode == 2u) {
        for (unsigned int s = 0u; s < NS; ++s) {
            float2 v = slots[(unsigned long long)s * S_slot + slot_lane];
            unsigned int idx = lds_swiz32(s, lane);
            s_re[idx] = v.x;
            s_im[idx] = v.y;
        }
    } else {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                unsigned int di = lds_swiz32(diag_slots[meta.y], lane);
                float2 l_val = sc32_mul(acc, make_float2(s_re[di], s_im[di]));
                if (!sc32_is_finite(l_val)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                s_re[si] = l_val.x;
                s_im[si] = l_val.y;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    piv = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), piv);
                }
                float pm = sc32_abs(piv);
                if (!sc32_is_finite(piv) || !isfinite(pm) || pm == 0.0f || pm < min_piv) {
                    ok = 0u; break;
                }
                float2 inv_piv = sc32_inv(piv);
                if (!sc32_is_finite(inv_piv)) { ok = 0u; break; }
                unsigned int di = lds_swiz32(diag_s, lane);
                s_re[di] = inv_piv.x;
                s_im[di] = inv_piv.y;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                if (!sc32_is_finite(acc)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                s_re[si] = acc.x;
                s_im[si] = acc.y;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u && (p.mode == 0u || p.mode == 1u)) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S_slot + slot_lane] =
                    make_float2(s_re[idx], s_im[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!sc32_is_finite(b)) { ok = 0u; break; }
                unsigned int idx = lds_swiz32(piv_r, lane);
                r_re[idx] = b.x;
                r_im[idx] = b.y;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                float2 sum = make_float2(r_re[ri], r_im[ri]);
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    unsigned int li = lds_swiz32(fo.y, lane);
                    unsigned int si = lds_swiz32(fo.x, lane);
                    sum = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(r_re[si], r_im[si]), sum);
                }
                r_re[ri] = sum.x;
                r_im[ri] = sum.y;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                float2 sum = make_float2(r_re[ki], r_im[ki]);
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    sum = sc32_fnma(make_float2(s_re[ui], s_im[ui]),
                                    make_float2(r_re[xi], r_im[xi]), sum);
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                float2 xk = sc32_mul(sum, make_float2(s_re[di], s_im[di]));
                if (!sc32_is_finite(xk)) { ok = 0u; break; }
                r_re[ki] = xk.x;
                r_im[ki] = xk.y;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                unsigned int ci = lds_swiz32(piv_c, lane);
                rhs_io[(io_base + orig_c) * S_work + tid] = make_float2(r_re[ci], r_im[ci]);
            }
        }
    }

    status_out[tid] = ok;
}
"#;

const SPARSE_DS_BODY_HIP: &str = r#"
__device__ __forceinline__ bool ds_is_finite(float2 v) {
    return isfinite(v.x) && isfinite(v.y);
}
__device__ __forceinline__ ds_complex sf4_to_dsc(float4 v) {
    return dsc_make(ds_make(v.x, v.y), ds_make(v.z, v.w));
}
__device__ __forceinline__ float4 sdsc_to_f4(ds_complex z) {
    return make_float4(z.re.x, z.re.y, z.im.x, z.im.y);
}
__device__ __forceinline__ bool dsc_is_finite(ds_complex z) {
    return ds_is_finite(z.re) && ds_is_finite(z.im);
}

extern "C" __global__ void batched_sparse_lu_ds(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float2* vals_in,
    float2* slots,
    float2* rhs_io,
    float2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : ds_make(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = ds_sub(acc, ds_mul(lv, uv));
                }
                float2 inv_d = slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                float2 l_val = ds_mul(acc, inv_d);
                if (!ds_is_finite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : ds_make(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = ds_sub(piv, ds_mul(lv, uv));
                }
                if (!ds_is_finite(piv) || piv.x == 0.0f || fabsf(piv.x) < min_piv) {
                    ok = 0u; break;
                }
                float2 inv_piv = ds_div(ds_make(1.0f, 0.0f), piv);
                if (!ds_is_finite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : ds_make(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = ds_sub(acc, ds_mul(lv, uv));
                }
                if (!ds_is_finite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!ds_is_finite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                float2 sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float2 lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    float2 sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = ds_sub(sum, ds_mul(lv, sv));
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                float2 sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float2 uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    float2 xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = ds_sub(sum, ds_mul(uv, xv));
                }
                float2 inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                float2 xk = ds_mul(sum, inv_diag);
                if (!ds_is_finite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}

extern "C" __global__ void batched_sparse_lu_dsc(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float4* vals_in,
    float4* slots,
    float4* rhs_io,
    float4* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                ds_complex acc = (meta.x != 0xFFFFFFFFu)
                    ? sf4_to_dsc(vals_in[(unsigned long long)meta.x * S_work + tid])
                    : dsc_from_f32(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    ds_complex lv = sf4_to_dsc(slots[(unsigned long long)lu.x * S_slot + slot_lane]);
                    ds_complex uv = sf4_to_dsc(slots[(unsigned long long)lu.y * S_slot + slot_lane]);
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                ds_complex inv_d =
                    sf4_to_dsc(slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane]);
                ds_complex l_val = dsc_mul(acc, inv_d);
                if (!dsc_is_finite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = sdsc_to_f4(l_val);
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                ds_complex piv = (meta.x != 0xFFFFFFFFu)
                    ? sf4_to_dsc(vals_in[(unsigned long long)meta.x * S_work + tid])
                    : dsc_from_f32(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    ds_complex lv = sf4_to_dsc(slots[(unsigned long long)lu.x * S_slot + slot_lane]);
                    ds_complex uv = sf4_to_dsc(slots[(unsigned long long)lu.y * S_slot + slot_lane]);
                    piv = dsc_sub(piv, dsc_mul(lv, uv));
                }
                float pm = dsc_abs(piv).x;
                if (!dsc_is_finite(piv) || !isfinite(pm) || pm == 0.0f || pm < min_piv) {
                    ok = 0u; break;
                }
                ds_complex inv_piv = dsc_div(dsc_from_f32(1.0f, 0.0f), piv);
                if (!dsc_is_finite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = sdsc_to_f4(inv_piv);
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                ds_complex acc = (meta.x != 0xFFFFFFFFu)
                    ? sf4_to_dsc(vals_in[(unsigned long long)meta.x * S_work + tid])
                    : dsc_from_f32(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    ds_complex lv = sf4_to_dsc(slots[(unsigned long long)lu.x * S_slot + slot_lane]);
                    ds_complex uv = sf4_to_dsc(slots[(unsigned long long)lu.y * S_slot + slot_lane]);
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                if (!dsc_is_finite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = sdsc_to_f4(acc);
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                ds_complex b = sf4_to_dsc(rhs_io[(io_base + orig_r) * S_work + tid]);
                if (!dsc_is_finite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = sdsc_to_f4(b);
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                ds_complex sum = sf4_to_dsc(rhs_work[(unsigned long long)r * S_work + tid]);
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    ds_complex lv =
                        sf4_to_dsc(slots[(unsigned long long)fo.y * S_slot + slot_lane]);
                    ds_complex sv =
                        sf4_to_dsc(rhs_work[(unsigned long long)fo.x * S_work + tid]);
                    sum = dsc_sub(sum, dsc_mul(lv, sv));
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sdsc_to_f4(sum);
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                ds_complex sum = sf4_to_dsc(rhs_work[(unsigned long long)k * S_work + tid]);
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    ds_complex uv =
                        sf4_to_dsc(slots[(unsigned long long)bo.y * S_slot + slot_lane]);
                    ds_complex xv =
                        sf4_to_dsc(rhs_work[(unsigned long long)bo.x * S_work + tid]);
                    sum = dsc_sub(sum, dsc_mul(uv, xv));
                }
                ds_complex inv_diag =
                    sf4_to_dsc(slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane]);
                ds_complex xk = dsc_mul(sum, inv_diag);
                if (!dsc_is_finite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = sdsc_to_f4(xk);
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}
// Tier-1 Full-LDS resident wave32 DS_FLOAT2 Doolittle LU + solve (num_slots + n <= 256 -> <= 64 KiB).
// Split-planar XOR-swizzled LDS (`s_hi`, `s_lo`, `r_hi`, `r_lo`) guarantees 0 LDS bank conflicts.
extern "C" __global__ __launch_bounds__(32) void batched_sparse_lu_lds_ds(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float2* vals_in,
    float2* slots,
    float2* rhs_io,
    float2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    (void)rhs_work;
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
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

    if (p.mode == 2u) {
        for (unsigned int s = 0u; s < NS; ++s) {
            float2 v = slots[(unsigned long long)s * S_slot + slot_lane];
            unsigned int idx = lds_swiz32(s, lane);
            s_hi[idx] = v.x;
            s_lo[idx] = v.y;
        }
    } else {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : ds_make(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    float2 lv = make_float2(s_hi[li], s_lo[li]);
                    float2 uv = make_float2(s_hi[ui], s_lo[ui]);
                    acc = ds_sub(acc, ds_mul(lv, uv));
                }
                unsigned int di = lds_swiz32(diag_slots[meta.y], lane);
                float2 l_val = ds_mul(acc, make_float2(s_hi[di], s_lo[di]));
                if (!ds_is_finite(l_val)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                s_hi[si] = l_val.x;
                s_lo[si] = l_val.y;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : ds_make(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    float2 lv = make_float2(s_hi[li], s_lo[li]);
                    float2 uv = make_float2(s_hi[ui], s_lo[ui]);
                    piv = ds_sub(piv, ds_mul(lv, uv));
                }
                if (!ds_is_finite(piv) || piv.x == 0.0f || fabsf(piv.x) < min_piv) {
                    ok = 0u; break;
                }
                float2 inv_piv = ds_div(ds_make(1.0f, 0.0f), piv);
                if (!ds_is_finite(inv_piv)) { ok = 0u; break; }
                unsigned int di = lds_swiz32(diag_s, lane);
                s_hi[di] = inv_piv.x;
                s_lo[di] = inv_piv.y;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : ds_make(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    float2 lv = make_float2(s_hi[li], s_lo[li]);
                    float2 uv = make_float2(s_hi[ui], s_lo[ui]);
                    acc = ds_sub(acc, ds_mul(lv, uv));
                }
                if (!ds_is_finite(acc)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                s_hi[si] = acc.x;
                s_lo[si] = acc.y;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u && (p.mode == 0u || p.mode == 1u)) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S_slot + slot_lane] =
                    make_float2(s_hi[idx], s_lo[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!ds_is_finite(b)) { ok = 0u; break; }
                unsigned int idx = lds_swiz32(piv_r, lane);
                r_hi[idx] = b.x;
                r_lo[idx] = b.y;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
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
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    sum = ds_sub(sum, ds_mul(make_float2(s_hi[ui], s_lo[ui]),
                                             make_float2(r_hi[xi], r_lo[xi])));
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                float2 xk = ds_mul(sum, make_float2(s_hi[di], s_lo[di]));
                if (!ds_is_finite(xk)) { ok = 0u; break; }
                r_hi[ki] = xk.x;
                r_lo[ki] = xk.y;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                unsigned int ci = lds_swiz32(piv_c, lane);
                rhs_io[(io_base + orig_c) * S_work + tid] = make_float2(r_hi[ci], r_lo[ci]);
            }
        }
    }

    status_out[tid] = ok;
}

// Tier-1 Full-LDS resident wave32 DS_COMPLEX Doolittle LU + solve (num_slots + n <= 128 -> <= 64 KiB).
extern "C" __global__ __launch_bounds__(32) void batched_sparse_lu_lds_dsc(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float4* vals_in,
    float4* slots,
    float4* rhs_io,
    float4* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    (void)rhs_work;
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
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

    if (p.mode == 2u) {
        for (unsigned int s = 0u; s < NS; ++s) {
            float4 v = slots[(unsigned long long)s * S_slot + slot_lane];
            unsigned int idx = lds_swiz32(s, lane);
            s_rh[idx] = v.x; s_rl[idx] = v.y; s_ih[idx] = v.z; s_il[idx] = v.w;
        }
    } else {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                ds_complex acc = (meta.x != 0xFFFFFFFFu)
                    ? sf4_to_dsc(vals_in[(unsigned long long)meta.x * S_work + tid])
                    : dsc_from_f32(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    ds_complex lv = sf4_to_dsc(make_float4(s_rh[li], s_rl[li], s_ih[li], s_il[li]));
                    ds_complex uv = sf4_to_dsc(make_float4(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]));
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                unsigned int di = lds_swiz32(diag_slots[meta.y], lane);
                ds_complex inv_d = sf4_to_dsc(make_float4(s_rh[di], s_rl[di], s_ih[di], s_il[di]));
                ds_complex l_val = dsc_mul(acc, inv_d);
                if (!dsc_is_finite(l_val)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                float4 fv = sdsc_to_f4(l_val);
                s_rh[si] = fv.x; s_rl[si] = fv.y; s_ih[si] = fv.z; s_il[si] = fv.w;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                ds_complex piv = (meta.x != 0xFFFFFFFFu)
                    ? sf4_to_dsc(vals_in[(unsigned long long)meta.x * S_work + tid])
                    : dsc_from_f32(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    ds_complex lv = sf4_to_dsc(make_float4(s_rh[li], s_rl[li], s_ih[li], s_il[li]));
                    ds_complex uv = sf4_to_dsc(make_float4(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]));
                    piv = dsc_sub(piv, dsc_mul(lv, uv));
                }
                float pm = dsc_abs(piv).x;
                if (!dsc_is_finite(piv) || !isfinite(pm) || pm == 0.0f || pm < min_piv) {
                    ok = 0u; break;
                }
                ds_complex inv_piv = dsc_div(dsc_from_f32(1.0f, 0.0f), piv);
                if (!dsc_is_finite(inv_piv)) { ok = 0u; break; }
                unsigned int di = lds_swiz32(diag_s, lane);
                float4 fv = sdsc_to_f4(inv_piv);
                s_rh[di] = fv.x; s_rl[di] = fv.y; s_ih[di] = fv.z; s_il[di] = fv.w;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                ds_complex acc = (meta.x != 0xFFFFFFFFu)
                    ? sf4_to_dsc(vals_in[(unsigned long long)meta.x * S_work + tid])
                    : dsc_from_f32(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    ds_complex lv = sf4_to_dsc(make_float4(s_rh[li], s_rl[li], s_ih[li], s_il[li]));
                    ds_complex uv = sf4_to_dsc(make_float4(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]));
                    acc = dsc_sub(acc, dsc_mul(lv, uv));
                }
                if (!dsc_is_finite(acc)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                float4 fv = sdsc_to_f4(acc);
                s_rh[si] = fv.x; s_rl[si] = fv.y; s_ih[si] = fv.z; s_il[si] = fv.w;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u && (p.mode == 0u || p.mode == 1u)) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S_slot + slot_lane] =
                    make_float4(s_rh[idx], s_rl[idx], s_ih[idx], s_il[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float4 b4 = rhs_io[(io_base + orig_r) * S_work + tid];
                ds_complex b = sf4_to_dsc(b4);
                if (!dsc_is_finite(b)) { ok = 0u; break; }
                unsigned int idx = lds_swiz32(piv_r, lane);
                r_rh[idx] = b4.x; r_rl[idx] = b4.y; r_ih[idx] = b4.z; r_il[idx] = b4.w;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                ds_complex sum = sf4_to_dsc(make_float4(r_rh[ri], r_rl[ri], r_ih[ri], r_il[ri]));
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    unsigned int li = lds_swiz32(fo.y, lane);
                    unsigned int si = lds_swiz32(fo.x, lane);
                    ds_complex lv = sf4_to_dsc(make_float4(s_rh[li], s_rl[li], s_ih[li], s_il[li]));
                    ds_complex sv = sf4_to_dsc(make_float4(r_rh[si], r_rl[si], r_ih[si], r_il[si]));
                    sum = dsc_sub(sum, dsc_mul(lv, sv));
                }
                float4 fv = sdsc_to_f4(sum);
                r_rh[ri] = fv.x; r_rl[ri] = fv.y; r_ih[ri] = fv.z; r_il[ri] = fv.w;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                ds_complex sum = sf4_to_dsc(make_float4(r_rh[ki], r_rl[ki], r_ih[ki], r_il[ki]));
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    ds_complex uv = sf4_to_dsc(make_float4(s_rh[ui], s_rl[ui], s_ih[ui], s_il[ui]));
                    ds_complex xv = sf4_to_dsc(make_float4(r_rh[xi], r_rl[xi], r_ih[xi], r_il[xi]));
                    sum = dsc_sub(sum, dsc_mul(uv, xv));
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                ds_complex inv_d = sf4_to_dsc(make_float4(s_rh[di], s_rl[di], s_ih[di], s_il[di]));
                ds_complex xk = dsc_mul(sum, inv_d);
                if (!dsc_is_finite(xk)) { ok = 0u; break; }
                float4 fv = sdsc_to_f4(xk);
                r_rh[ki] = fv.x; r_rl[ki] = fv.y; r_ih[ki] = fv.z; r_il[ki] = fv.w;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                unsigned int ci = lds_swiz32(piv_c, lane);
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    make_float4(r_rh[ci], r_rl[ci], r_ih[ci], r_il[ci]);
            }
        }
    }

    status_out[tid] = ok;
}
"#;

pub(super) struct SparseLuPipelines {
    pub(super) real_f32: Arc<HipPipeline>,
    pub(super) real_ds: Arc<HipPipeline>,
    pub(super) real_f64: Arc<HipPipeline>,
    pub(super) cplx_f32: Arc<HipPipeline>,
    pub(super) cplx_ds: Arc<HipPipeline>,
    pub(super) cplx_f64: Arc<HipPipeline>,
    pub(super) lds_f32: Arc<HipPipeline>,
    pub(super) lds_c32: Arc<HipPipeline>,
    pub(super) lds_ds: Arc<HipPipeline>,
    pub(super) lds_dsc: Arc<HipPipeline>,
}

static SPARSE_LU_PIPES: OnceLock<Result<SparseLuPipelines, HipError>> = OnceLock::new();

pub(super) fn sparse_lu_pipelines(
    ctx: &HipContext,
) -> Result<&'static SparseLuPipelines, HipError> {
    let res = SPARSE_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{SPARSE_COMMON_HIP}\n{SPARSE_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_sparse_lu_fast_v2",
                &fast_src,
                &[
                    "batched_sparse_lu_f32",
                    "batched_sparse_lu_f64",
                    "batched_sparse_lu_c32",
                    "batched_sparse_lu_c64",
                    "batched_sparse_lu_lds_f32",
                    "batched_sparse_lu_lds_c32",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();

        let ds_src = format!("{DS_FLOAT2_HIP_HEADER}\n{SPARSE_COMMON_HIP}\n{SPARSE_DS_BODY_HIP}");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_sparse_lu_ds_v2",
                &ds_src,
                &[
                    "batched_sparse_lu_ds",
                    "batched_sparse_lu_dsc",
                    "batched_sparse_lu_lds_ds",
                    "batched_sparse_lu_lds_dsc",
                ],
                &HipCompileOptions::strict_ieee(),
            )?
            .into_iter();

        Ok(SparseLuPipelines {
            real_f32: fast_it.next().expect("batched_sparse_lu_f32"),
            real_f64: fast_it.next().expect("batched_sparse_lu_f64"),
            cplx_f32: fast_it.next().expect("batched_sparse_lu_c32"),
            cplx_f64: fast_it.next().expect("batched_sparse_lu_c64"),
            lds_f32: fast_it.next().expect("batched_sparse_lu_lds_f32"),
            lds_c32: fast_it.next().expect("batched_sparse_lu_lds_c32"),
            real_ds: ds_it.next().expect("batched_sparse_lu_ds"),
            cplx_ds: ds_it.next().expect("batched_sparse_lu_dsc"),
            lds_ds: ds_it.next().expect("batched_sparse_lu_lds_ds"),
            lds_dsc: ds_it.next().expect("batched_sparse_lu_lds_dsc"),
        })
    });

    res.as_ref().map_err(Clone::clone)
}

impl SparseLuPipelines {
    #[inline]
    pub(super) fn select(&self, precision: HipBatchedSparsePrecision) -> &Arc<HipPipeline> {
        match precision {
            HipBatchedSparsePrecision::Fp32 => &self.real_f32,
            HipBatchedSparsePrecision::DoubleSingle => &self.real_ds,
            HipBatchedSparsePrecision::Fp64 => &self.real_f64,
            HipBatchedSparsePrecision::Complex32 => &self.cplx_f32,
            HipBatchedSparsePrecision::DoubleSingleComplex => &self.cplx_ds,
            HipBatchedSparsePrecision::Complex64 => &self.cplx_f64,
            HipBatchedSparsePrecision::Auto => unreachable!("precision must be resolved first"),
        }
    }

    /// Choose Tier-1 `64 KiB` XOR-swizzled Full-LDS `wave32` kernel when `(num_slots + n)` fits
    /// in `64 KiB` LDS (and either factoring or solving multi-RHS), else fall back to Tier-2.
    /// Returns `(pipeline, block_size, dynamic_lds_bytes)`.
    #[inline]
    pub(super) fn select_with_lds(
        &self,
        precision: HipBatchedSparsePrecision,
        num_slots: usize,
        n: usize,
        batch_size: usize,
        mode: u32,
        nrhs: usize,
    ) -> (&Arc<HipPipeline>, u32, u32) {
        let elem = precision.elem_bytes();
        let lds_bytes = num_slots
            .saturating_add(n)
            .saturating_mul(32)
            .saturating_mul(elem);
        let prefer_lds = mode != MODE_SOLVE_ONLY || nrhs > 1;

        if prefer_lds && lds_bytes > 0 && lds_bytes <= LDS_BUDGET_BYTES {
            let lds_pipe = match precision {
                HipBatchedSparsePrecision::Fp32 => Some(&self.lds_f32),
                HipBatchedSparsePrecision::DoubleSingle => Some(&self.lds_ds),
                HipBatchedSparsePrecision::Complex32 => Some(&self.lds_c32),
                HipBatchedSparsePrecision::DoubleSingleComplex => Some(&self.lds_dsc),
                HipBatchedSparsePrecision::Fp64
                | HipBatchedSparsePrecision::Complex64
                | HipBatchedSparsePrecision::Auto => None,
            };

            if let Some(pipe) = lds_pipe {
                return (pipe, 32u32, lds_bytes as u32);
            }
        }

        let pipe = self.select(precision);
        let blk = wave32_block_size(pipe, batch_size, precision);
        (pipe, blk, 0u32)
    }
}

/// Select a `wave32`-friendly (`64` or `128`) block size for `pipe`, respecting register pressure
/// on double-single kernels and hardware block limits.
#[inline]
pub(super) fn wave32_block_size(
    pipe: &HipPipeline,
    batch_size: usize,
    precision: HipBatchedSparsePrecision,
) -> u32 {
    let max_blk = pipe.max_threads_per_block().max(1);
    let preferred = match precision {
        HipBatchedSparsePrecision::DoubleSingle
        | HipBatchedSparsePrecision::DoubleSingleComplex => 64usize,
        _ if batch_size <= 128 => 64usize,
        _ => 128usize,
    };

    preferred.min(max_blk).max(1) as u32
}
