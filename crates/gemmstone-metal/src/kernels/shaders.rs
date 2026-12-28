//! MSL source and parameter structs for core Metal GPU kernels.
#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

pub(super) const CORE_KERNELS_MSL_BODY: &str = r#"
struct CsrSpmvParams {
    uint n;
    float alpha;
    float beta;
    uint _pad;
};

struct AxpbyParams {
    uint n;
    float alpha;
    float beta;
    uint _pad;
};

struct SmoothParams {
    uint n;
    float omega;
    uint _pad0;
    uint _pad1;
};

kernel void csr_spmv_f32(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant CsrSpmvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    uint s = row_ptr[gid];
    uint e = row_ptr[gid + 1];
    float acc = 0.0f;
    for (uint k = s; k < e; ++k) {
        acc = metal::fma(values[k], x[col_idx[k]], acc);
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * acc;
    } else {
        y[gid] = metal::fma(p.alpha, acc, p.beta * y[gid]);
    }
}

kernel void csr_residual_f32(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device float* r_out [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    uint s = row_ptr[gid];
    uint e = row_ptr[gid + 1];
    float acc = 0.0f;
    for (uint k = s; k < e; ++k) {
        acc = metal::fma(values[k], x[col_idx[k]], acc);
    }
    r_out[gid] = b[gid] - acc;
}

kernel void vec_axpby_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant AxpbyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * x[gid];
    } else {
        y[gid] = metal::fma(p.alpha, x[gid], p.beta * y[gid]);
    }
}

kernel void dot_reduce_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float v = (gid < n) ? (a[gid] * b[gid]) : 0.0f;
    smem[lid] = v;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1) {
        uint half_active = active >> 1;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] += smem[lid + half_active + odd];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0) {
        partials[tg_id] = smem[0];
    }
}

kernel void amg_first_smooth_f32(
    device const float* inv_diag [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant SmoothParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    x_out[gid] = p.omega * inv_diag[gid] * b[gid];
}

kernel void jacobi_chebyshev_smooth_f32(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* inv_diag [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const float* x_in [[buffer(5)]],
    device float* x_out [[buffer(6)]],
    constant SmoothParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    uint s = row_ptr[gid];
    uint e = row_ptr[gid + 1];
    float ax = 0.0f;
    for (uint k = s; k < e; ++k) {
        ax = metal::fma(values[k], x_in[col_idx[k]], ax);
    }
    float res = b[gid] - ax;
    x_out[gid] = metal::fma(p.omega * inv_diag[gid], res, x_in[gid]);
}

kernel void amg_restrict_f32(
    device const uint* agg_ptr [[buffer(0)]],
    device const uint* agg_members [[buffer(1)]],
    device const float* r_fine [[buffer(2)]],
    device float* r_coarse [[buffer(3)]],
    constant uint& n_coarse [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_coarse) {
        return;
    }
    uint s = agg_ptr[gid];
    uint e = agg_ptr[gid + 1];
    float sum = 0.0f;
    for (uint k = s; k < e; ++k) {
        sum += r_fine[agg_members[k]];
    }
    r_coarse[gid] = sum;
}

kernel void amg_prolong_add_f32(
    device const uint* agg_of [[buffer(0)]],
    device const float* x_coarse [[buffer(1)]],
    device float* x_fine [[buffer(2)]],
    constant uint& n_fine [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_fine) {
        return;
    }
    x_fine[gid] += x_coarse[agg_of[gid]];
}

// Verification kernel exercising all ds_float2 primitives:
//   op 0: add, 1: sub, 2: mul, 3: div, 4: sqrt(a), 5: exp(a), 6: log(a)
kernel void ds_float2_eval_test(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count) {
        return;
    }
    float2 va = a[gid];
    float2 vb = b[gid];
    float2 res;
    if (op == 0) {
        res = ds_add(va, vb);
    } else if (op == 1) {
        res = ds_sub(va, vb);
    } else if (op == 2) {
        res = ds_mul(va, vb);
    } else if (op == 3) {
        res = ds_div(va, vb);
    } else if (op == 4) {
        res = ds_sqrt(va);
    } else if (op == 5) {
        res = ds_exp(va);
    } else {
        res = ds_log(va);
    }
    out[gid] = res;
}
"#;

/// Uniform parameters for the CSR matrix-vector product.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsrSpmvParams {
    /// Number of output entries.
    pub n: u32,
    /// Coefficient of the new product.
    pub alpha: f32,
    /// Coefficient of the previous output. Zero skips the read.
    pub beta: f32,
    /// Reserved for Metal layout compatibility. Set to zero.
    pub _pad: u32,
}

/// Uniform parameters for the update `y = alpha * x + beta * y`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxpbyParams {
    /// Number of output entries.
    pub n: u32,
    /// Coefficient of the new product.
    pub alpha: f32,
    /// Coefficient of the previous output. Zero skips the read.
    pub beta: f32,
    /// Reserved for Metal layout compatibility. Set to zero.
    pub _pad: u32,
}

/// Uniform parameters for one multigrid smoothing pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmoothParams {
    /// Number of output entries.
    pub n: u32,
    /// Relaxation weight for the diagonal correction.
    pub omega: f32,
    /// First reserved word. Set to zero.
    pub _pad0: u32,
    /// Second reserved word. Set to zero.
    pub _pad1: u32,
}

// SAFETY: Each repr(C) layout consists of exactly four initialized 32-bit
// integers or floats, with explicit padding fields and no implicit padding.
const _: () = {
    assert!(size_of::<CsrSpmvParams>() == 16);
    assert!(size_of::<AxpbyParams>() == 16);
    assert!(size_of::<SmoothParams>() == 16);
};
unsafe impl MetalPod for CsrSpmvParams {}
unsafe impl MetalPod for AxpbyParams {}
unsafe impl MetalPod for SmoothParams {}
