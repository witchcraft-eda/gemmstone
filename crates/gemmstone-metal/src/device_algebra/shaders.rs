//! Embedded MSL compute kernels and `MetalPod` parameter structs for device-resident `FP32` and
//! ~48-bit double-single (`ds_float2`) vector-space algebra (`MetalVectorSpace` /
//! `MetalDsVectorSpace`), batched inner products (`dot_many`), basis linear combinations
//! (`gemv_basis`), fused CG updates (`cg_update_norm2`), and `ds_float2` CSR SpMV.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::MetalPod;

/// Embedded MSL kernel body appended after `#include <metal_stdlib>` and `DS_FLOAT2_MSL_HEADER`.
pub(super) const DEVICE_ALGEBRA_MSL_BODY: &str = r#"
struct VecScaleF32Params {
    uint n;
    float alpha;
    uint _pad0;
    uint _pad1;
};

struct VecAxpbyF32Params {
    uint n;
    float alpha;
    float beta;
    uint _pad;
};

struct VecAxpbypczF32Params {
    uint n;
    float alpha;
    float beta;
    float gamma;
};

struct DotManyParams {
    uint n;
    uint count;
    uint num_groups;
    uint _pad;
};

struct GemvBasis4F32Params {
    uint n;
    uint count;
    float beta;
    uint _pad;
    float c0;
    float c1;
    float c2;
    float c3;
};

struct VecScaleDsParams {
    uint n;
    uint _pad;
    float alpha_hi;
    float alpha_lo;
};

struct VecAxpbyDsParams {
    uint n;
    uint _pad;
    float alpha_hi;
    float alpha_lo;
    float beta_hi;
    float beta_lo;
    uint _pad2;
    uint _pad3;
};

struct VecAxpbypczDsParams {
    uint n;
    uint _pad;
    float alpha_hi;
    float alpha_lo;
    float beta_hi;
    float beta_lo;
    float gamma_hi;
    float gamma_lo;
};

struct GemvBasis4DsParams {
    uint n;
    uint count;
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

struct CsrSpmvDsParams {
    uint n;
    uint _pad;
    float alpha_hi;
    float alpha_lo;
    float beta_hi;
    float beta_lo;
    uint _pad2;
    uint _pad3;
};

// =====================================================================
// Native FP32 device-resident vector-space kernels
// =====================================================================

kernel void vec_zero_f32(
    device float* dst [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        dst[gid] = 0.0f;
    }
}

kernel void vec_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        dst[gid] = src[gid];
    }
}

kernel void vec_scale_f32(
    device float* y [[buffer(0)]],
    constant VecScaleF32Params& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        y[gid] = p.alpha * y[gid];
    }
}

kernel void vec_axpby_dev_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant VecAxpbyF32Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * x[gid];
    } else if (p.beta == 1.0f) {
        y[gid] = metal::fma(p.alpha, x[gid], y[gid]);
    } else {
        y[gid] = metal::fma(p.alpha, x[gid], p.beta * y[gid]);
    }
}

kernel void vec_axpbypcz_f32(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* z [[buffer(2)]],
    constant VecAxpbypczF32Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    float acc = (p.gamma == 0.0f) ? 0.0f : (p.gamma * z[gid]);
    acc = metal::fma(p.beta, y[gid], acc);
    acc = metal::fma(p.alpha, x[gid], acc);
    z[gid] = acc;
}

kernel void vec_dot_reduce_f32(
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
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] += smem[lid + half_active + odd];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        partials[tg_id] = smem[0];
    }
}

kernel void vec_norm2_reduce_f32(
    device const float* a [[buffer(0)]],
    device float* partials [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float x = (gid < n) ? a[gid] : 0.0f;
    smem[lid] = x * x;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] += smem[lid + half_active + odd];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        partials[tg_id] = smem[0];
    }
}

kernel void vec_dot_many4_reduce_f32(
    device const float* v0 [[buffer(0)]],
    device const float* v1 [[buffer(1)]],
    device const float* v2 [[buffer(2)]],
    device const float* v3 [[buffer(3)]],
    device const float* y [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant DotManyParams& p [[buffer(6)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float yv = (gid < p.n) ? y[gid] : 0.0f;
    smem[0u * tg_size + lid] = (gid < p.n && p.count > 0u) ? (v0[gid] * yv) : 0.0f;
    smem[1u * tg_size + lid] = (gid < p.n && p.count > 1u) ? (v1[gid] * yv) : 0.0f;
    smem[2u * tg_size + lid] = (gid < p.n && p.count > 2u) ? (v2[gid] * yv) : 0.0f;
    smem[3u * tg_size + lid] = (gid < p.n && p.count > 3u) ? (v3[gid] * yv) : 0.0f;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            uint mate = lid + half_active + odd;
            smem[0u * tg_size + lid] += smem[0u * tg_size + mate];
            if (p.count > 1u) { smem[1u * tg_size + lid] += smem[1u * tg_size + mate]; }
            if (p.count > 2u) { smem[2u * tg_size + lid] += smem[2u * tg_size + mate]; }
            if (p.count > 3u) { smem[3u * tg_size + lid] += smem[3u * tg_size + mate]; }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        if (p.count > 0u) { partials[0u * p.num_groups + tg_id] = smem[0u * tg_size]; }
        if (p.count > 1u) { partials[1u * p.num_groups + tg_id] = smem[1u * tg_size]; }
        if (p.count > 2u) { partials[2u * p.num_groups + tg_id] = smem[2u * tg_size]; }
        if (p.count > 3u) { partials[3u * p.num_groups + tg_id] = smem[3u * tg_size]; }
    }
}

kernel void vec_gemv_basis4_f32(
    device const float* v0 [[buffer(0)]],
    device const float* v1 [[buffer(1)]],
    device const float* v2 [[buffer(2)]],
    device const float* v3 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GemvBasis4F32Params& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    float acc = (p.beta == 0.0f) ? 0.0f : (p.beta * y[gid]);
    if (p.count > 0u) { acc = metal::fma(p.c0, v0[gid], acc); }
    if (p.count > 1u) { acc = metal::fma(p.c1, v1[gid], acc); }
    if (p.count > 2u) { acc = metal::fma(p.c2, v2[gid], acc); }
    if (p.count > 3u) { acc = metal::fma(p.c3, v3[gid], acc); }
    y[gid] = acc;
}

kernel void vec_cg_update_norm2_f32(
    device const float* p_vec [[buffer(0)]],
    device const float* ap_vec [[buffer(1)]],
    device float* x_vec [[buffer(2)]],
    device float* r_vec [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant VecScaleF32Params& p [[buffer(5)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float r_sq = 0.0f;
    if (gid < p.n) {
        x_vec[gid] = metal::fma(p.alpha, p_vec[gid], x_vec[gid]);
        float rv = metal::fma(-p.alpha, ap_vec[gid], r_vec[gid]);
        r_vec[gid] = rv;
        r_sq = rv * rv;
    }
    smem[lid] = r_sq;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] += smem[lid + half_active + odd];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        partials[tg_id] = smem[0];
    }
}

kernel void vec_diag_precond_f32(
    device const float* inv_diag [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device float* z [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        z[gid] = inv_diag[gid] * r[gid];
    }
}

// =====================================================================
// Double-Single (~48-bit float2) device-resident f64 algebra kernels
// =====================================================================

kernel void vec_zero_ds(
    device float2* dst [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        dst[gid] = float2(0.0f, 0.0f);
    }
}

kernel void vec_copy_ds(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        dst[gid] = src[gid];
    }
}

kernel void vec_scale_ds(
    device float2* y [[buffer(0)]],
    constant VecScaleDsParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float2 a = float2(p.alpha_hi, p.alpha_lo);
        y[gid] = ds_mul(a, y[gid]);
    }
}

kernel void vec_axpby_ds(
    device const float2* x [[buffer(0)]],
    device float2* y [[buffer(1)]],
    constant VecAxpbyDsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    float2 a = float2(p.alpha_hi, p.alpha_lo);
    float2 b = float2(p.beta_hi, p.beta_lo);
    float2 ax = ds_mul(a, x[gid]);
    if (p.beta_hi == 0.0f && p.beta_lo == 0.0f) {
        y[gid] = ax;
    } else if (p.beta_hi == 1.0f && p.beta_lo == 0.0f) {
        y[gid] = ds_add(ax, y[gid]);
    } else {
        y[gid] = ds_add(ax, ds_mul(b, y[gid]));
    }
}

kernel void vec_axpbypcz_ds(
    device const float2* x [[buffer(0)]],
    device const float2* y [[buffer(1)]],
    device float2* z [[buffer(2)]],
    constant VecAxpbypczDsParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    float2 a = float2(p.alpha_hi, p.alpha_lo);
    float2 b = float2(p.beta_hi, p.beta_lo);
    float2 g = float2(p.gamma_hi, p.gamma_lo);
    float2 acc = (p.gamma_hi == 0.0f && p.gamma_lo == 0.0f)
        ? float2(0.0f, 0.0f)
        : ds_mul(g, z[gid]);
    acc = ds_add(acc, ds_mul(b, y[gid]));
    acc = ds_add(acc, ds_mul(a, x[gid]));
    z[gid] = acc;
}

kernel void vec_dot_reduce_ds(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* partials [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    threadgroup float2* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float2 v = (gid < n) ? ds_mul(a[gid], b[gid]) : float2(0.0f, 0.0f);
    smem[lid] = v;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] = ds_add(smem[lid], smem[lid + half_active + odd]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        partials[tg_id] = smem[0];
    }
}

kernel void vec_norm2_reduce_ds(
    device const float2* a [[buffer(0)]],
    device float2* partials [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    threadgroup float2* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float2 v = (gid < n) ? a[gid] : float2(0.0f, 0.0f);
    smem[lid] = ds_mul(v, v);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] = ds_add(smem[lid], smem[lid + half_active + odd]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        partials[tg_id] = smem[0];
    }
}

kernel void vec_dot_many4_reduce_ds(
    device const float2* v0 [[buffer(0)]],
    device const float2* v1 [[buffer(1)]],
    device const float2* v2 [[buffer(2)]],
    device const float2* v3 [[buffer(3)]],
    device const float2* y [[buffer(4)]],
    device float2* partials [[buffer(5)]],
    constant DotManyParams& p [[buffer(6)]],
    threadgroup float2* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float2 yv = (gid < p.n) ? y[gid] : float2(0.0f, 0.0f);
    smem[0u * tg_size + lid] = (gid < p.n && p.count > 0u) ? ds_mul(v0[gid], yv) : float2(0.0f, 0.0f);
    smem[1u * tg_size + lid] = (gid < p.n && p.count > 1u) ? ds_mul(v1[gid], yv) : float2(0.0f, 0.0f);
    smem[2u * tg_size + lid] = (gid < p.n && p.count > 2u) ? ds_mul(v2[gid], yv) : float2(0.0f, 0.0f);
    smem[3u * tg_size + lid] = (gid < p.n && p.count > 3u) ? ds_mul(v3[gid], yv) : float2(0.0f, 0.0f);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            uint mate = lid + half_active + odd;
            smem[0u * tg_size + lid] = ds_add(smem[0u * tg_size + lid], smem[0u * tg_size + mate]);
            if (p.count > 1u) {
                smem[1u * tg_size + lid] = ds_add(smem[1u * tg_size + lid], smem[1u * tg_size + mate]);
            }
            if (p.count > 2u) {
                smem[2u * tg_size + lid] = ds_add(smem[2u * tg_size + lid], smem[2u * tg_size + mate]);
            }
            if (p.count > 3u) {
                smem[3u * tg_size + lid] = ds_add(smem[3u * tg_size + lid], smem[3u * tg_size + mate]);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        if (p.count > 0u) { partials[0u * p.num_groups + tg_id] = smem[0u * tg_size]; }
        if (p.count > 1u) { partials[1u * p.num_groups + tg_id] = smem[1u * tg_size]; }
        if (p.count > 2u) { partials[2u * p.num_groups + tg_id] = smem[2u * tg_size]; }
        if (p.count > 3u) { partials[3u * p.num_groups + tg_id] = smem[3u * tg_size]; }
    }
}

kernel void vec_gemv_basis4_ds(
    device const float2* v0 [[buffer(0)]],
    device const float2* v1 [[buffer(1)]],
    device const float2* v2 [[buffer(2)]],
    device const float2* v3 [[buffer(3)]],
    device float2* y [[buffer(4)]],
    constant GemvBasis4DsParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    float2 acc = (p.beta_hi == 0.0f && p.beta_lo == 0.0f)
        ? float2(0.0f, 0.0f)
        : ((p.beta_hi == 1.0f && p.beta_lo == 0.0f)
            ? y[gid]
            : ds_mul(float2(p.beta_hi, p.beta_lo), y[gid]));
    if (p.count > 0u) { acc = ds_add(acc, ds_mul(float2(p.c0_hi, p.c0_lo), v0[gid])); }
    if (p.count > 1u) { acc = ds_add(acc, ds_mul(float2(p.c1_hi, p.c1_lo), v1[gid])); }
    if (p.count > 2u) { acc = ds_add(acc, ds_mul(float2(p.c2_hi, p.c2_lo), v2[gid])); }
    if (p.count > 3u) { acc = ds_add(acc, ds_mul(float2(p.c3_hi, p.c3_lo), v3[gid])); }
    y[gid] = acc;
}

kernel void vec_cg_update_norm2_ds(
    device const float2* p_vec [[buffer(0)]],
    device const float2* ap_vec [[buffer(1)]],
    device float2* x_vec [[buffer(2)]],
    device float2* r_vec [[buffer(3)]],
    device float2* partials [[buffer(4)]],
    constant VecScaleDsParams& p [[buffer(5)]],
    threadgroup float2* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float2 r_sq = float2(0.0f, 0.0f);
    if (gid < p.n) {
        float2 a = float2(p.alpha_hi, p.alpha_lo);
        x_vec[gid] = ds_add(x_vec[gid], ds_mul(a, p_vec[gid]));
        float2 rv = ds_sub(r_vec[gid], ds_mul(a, ap_vec[gid]));
        r_vec[gid] = rv;
        r_sq = ds_mul(rv, rv);
    }
    smem[lid] = r_sq;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1u) {
        uint half_active = active >> 1u;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] = ds_add(smem[lid], smem[lid + half_active + odd]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0u) {
        partials[tg_id] = smem[0];
    }
}

kernel void csr_spmv_ds(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float2* values [[buffer(2)]],
    device const float2* x [[buffer(3)]],
    device float2* y [[buffer(4)]],
    constant CsrSpmvDsParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    uint s = row_ptr[gid];
    uint e = row_ptr[gid + 1u];
    float2 acc = float2(0.0f, 0.0f);
    for (uint k = s; k < e; ++k) {
        acc = ds_add(acc, ds_mul(values[k], x[col_idx[k]]));
    }
    float2 alpha = float2(p.alpha_hi, p.alpha_lo);
    float2 prod = (p.alpha_hi == 1.0f && p.alpha_lo == 0.0f) ? acc : ds_mul(alpha, acc);
    if (p.beta_hi == 0.0f && p.beta_lo == 0.0f) {
        y[gid] = prod;
    } else if (p.beta_hi == 1.0f && p.beta_lo == 0.0f) {
        y[gid] = ds_add(prod, y[gid]);
    } else {
        y[gid] = ds_add(prod, ds_mul(float2(p.beta_hi, p.beta_lo), y[gid]));
    }
}

kernel void vec_diag_precond_ds(
    device const float2* inv_diag [[buffer(0)]],
    device const float2* r [[buffer(1)]],
    device float2* z [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        z[gid] = ds_mul(inv_diag[gid], r[gid]);
    }
}

kernel void vec_ds_to_f32(
    device const float2* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        dst[gid] = src[gid].x + src[gid].y;
    }
}

kernel void vec_f32_to_ds(
    device const float* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        dst[gid] = float2(src[gid], 0.0f);
    }
}

kernel void vec_ds_equil_to_f32(
    device const float2* r_ds [[buffer(0)]],
    device const float2* inv_sqrt_ds [[buffer(1)]],
    device float* dst_f32 [[buffer(2)]],
    constant VecScaleF32Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float2 prod = ds_mul(r_ds[gid], inv_sqrt_ds[gid]);
        dst_f32[gid] = (prod.x + prod.y) * p.alpha;
    }
}

kernel void vec_f32_unequil_to_ds(
    device const float* z_f32 [[buffer(0)]],
    device const float2* inv_sqrt_ds [[buffer(1)]],
    device float2* dst_ds [[buffer(2)]],
    constant VecScaleDsParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float2 scaled = ds_mul(float2(z_f32[gid], 0.0f), float2(p.alpha_hi, p.alpha_lo));
        dst_ds[gid] = ds_mul(scaled, inv_sqrt_ds[gid]);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct VecScaleF32Params {
    pub n: u32,
    pub alpha: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct VecAxpbyF32Params {
    pub n: u32,
    pub alpha: f32,
    pub beta: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct VecAxpbypczF32Params {
    pub n: u32,
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct DotManyParams {
    pub n: u32,
    pub count: u32,
    pub num_groups: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct GemvBasis4F32Params {
    pub n: u32,
    pub count: u32,
    pub beta: f32,
    pub _pad: u32,
    pub c0: f32,
    pub c1: f32,
    pub c2: f32,
    pub c3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct VecScaleDsParams {
    pub n: u32,
    pub _pad: u32,
    pub alpha_hi: f32,
    pub alpha_lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct VecAxpbyDsParams {
    pub n: u32,
    pub _pad: u32,
    pub alpha_hi: f32,
    pub alpha_lo: f32,
    pub beta_hi: f32,
    pub beta_lo: f32,
    pub _pad2: u32,
    pub _pad3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct VecAxpbypczDsParams {
    pub n: u32,
    pub _pad: u32,
    pub alpha_hi: f32,
    pub alpha_lo: f32,
    pub beta_hi: f32,
    pub beta_lo: f32,
    pub gamma_hi: f32,
    pub gamma_lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct GemvBasis4DsParams {
    pub n: u32,
    pub count: u32,
    pub beta_hi: f32,
    pub beta_lo: f32,
    pub c0_hi: f32,
    pub c0_lo: f32,
    pub c1_hi: f32,
    pub c1_lo: f32,
    pub c2_hi: f32,
    pub c2_lo: f32,
    pub c3_hi: f32,
    pub c3_lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct CsrSpmvDsParams {
    pub n: u32,
    pub _pad: u32,
    pub alpha_hi: f32,
    pub alpha_lo: f32,
    pub beta_hi: f32,
    pub beta_lo: f32,
    pub _pad2: u32,
    pub _pad3: u32,
}

// SAFETY: Every parameter struct is `#[repr(C)]` composed solely of initialized 32-bit `u32`/`f32`
// fields with explicit padding and no implicit padding bytes.
const _: () = {
    assert!(size_of::<VecScaleF32Params>() == 16);
    assert!(size_of::<VecAxpbyF32Params>() == 16);
    assert!(size_of::<VecAxpbypczF32Params>() == 16);
    assert!(size_of::<DotManyParams>() == 16);
    assert!(size_of::<GemvBasis4F32Params>() == 32);
    assert!(size_of::<VecScaleDsParams>() == 16);
    assert!(size_of::<VecAxpbyDsParams>() == 32);
    assert!(size_of::<VecAxpbypczDsParams>() == 32);
    assert!(size_of::<GemvBasis4DsParams>() == 48);
    assert!(size_of::<CsrSpmvDsParams>() == 32);
};
unsafe impl MetalPod for VecScaleF32Params {}
unsafe impl MetalPod for VecAxpbyF32Params {}
unsafe impl MetalPod for VecAxpbypczF32Params {}
unsafe impl MetalPod for DotManyParams {}
unsafe impl MetalPod for GemvBasis4F32Params {}
unsafe impl MetalPod for VecScaleDsParams {}
unsafe impl MetalPod for VecAxpbyDsParams {}
unsafe impl MetalPod for VecAxpbypczDsParams {}
unsafe impl MetalPod for GemvBasis4DsParams {}
unsafe impl MetalPod for CsrSpmvDsParams {}
