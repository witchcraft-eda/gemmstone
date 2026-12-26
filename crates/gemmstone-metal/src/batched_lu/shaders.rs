//! Metal Shading Language kernels and cached compute pipelines for [`super::BatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{MetalContext, MetalError, MetalPipeline};

use crate::batched_harness::{
    compile_ds_pipelines, compile_exact_pipelines, get_or_compile_pipelines,
};

const BATCHED_LU_MSL_FP32_C32: &str = r#"
#include <metal_stdlib>

struct TapeDivOp {
    uint dst_slot;
    uint piv_slot;
};

struct TapeFmaOp {
    uint dst_slot;
    uint l_slot;
    uint u_slot;
};

struct TapeTriOp {
    uint dst_row;
    uint src_row;
    uint slot;
};

struct BatchedLuParams {
    uint n;
    uint num_slots;
    uint batch_size;
    uint stride;
    uint num_fwd_ops;
    float min_pivot_f32;
    uint mode;
    uint nrhs;
};

static_assert(sizeof(TapeDivOp) == 8, "TapeDivOp ABI size");
static_assert(sizeof(TapeFmaOp) == 12, "TapeFmaOp ABI size");
static_assert(sizeof(TapeTriOp) == 12, "TapeTriOp ABI size");
static_assert(sizeof(BatchedLuParams) == 32, "BatchedLuParams ABI size");
static_assert(sizeof(float2) == 8 && alignof(float2) == 8, "float2 complex ABI");

inline bool c32_is_finite(float2 z) {
    return metal::isfinite(z.x) && metal::isfinite(z.y);
}

inline float c32_abs(float2 z) {
    float ax = metal::fabs(z.x);
    float ay = metal::fabs(z.y);
    float hi = metal::fmax(ax, ay);
    float lo = metal::fmin(ax, ay);
    if (hi == 0.0f) {
        return 0.0f;
    }
    float r = lo / hi;
    float mag = hi * metal::sqrt(metal::fma(r, r, 1.0f));
    return metal::isfinite(mag) ? mag : hi;
}

inline float2 c32_mul(float2 a, float2 b) {
    float re = metal::fma(a.x, b.x, -(a.y * b.y));
    float im = metal::fma(a.x, b.y, a.y * b.x);
    return float2(re, im);
}

inline float2 c32_fnma(float2 a, float2 b, float2 c) {
    float tr = metal::fma(-a.x, b.x, c.x);
    float re = metal::fma(a.y, b.y, tr);
    float ti = metal::fma(-a.x, b.y, c.y);
    float im = metal::fma(-a.y, b.x, ti);
    return float2(re, im);
}

// Overflow-safe Smith's complex division with extreme-exponent power-of-two scaling.
inline float2 c32_div(float2 a, float2 b) {
    if (!c32_is_finite(a) || !c32_is_finite(b)) {
        return float2(NAN, NAN);
    }
    float abr = metal::fabs(b.x);
    float abi = metal::fabs(b.y);
    float mb = metal::fmax(abr, abi);
    if (mb == 0.0f) {
        return float2(NAN, NAN);
    }
    float ma = metal::fmax(metal::fabs(a.x), metal::fabs(a.y));
    int shift = 0;
    if (mb > 1.0e35f || mb < 1.0e-35f || ma > 1.0e35f || (ma > 0.0f && ma < 1.0e-35f)) {
        int eb = 0;
        int ea = 0;
        (void)metal::frexp(mb, eb);
        b = float2(metal::ldexp(b.x, -eb), metal::ldexp(b.y, -eb));
        if (ma > 0.0f) {
            (void)metal::frexp(ma, ea);
            a = float2(metal::ldexp(a.x, -ea), metal::ldexp(a.y, -ea));
        }
        shift = ea - eb;
        abr = metal::fabs(b.x);
        abi = metal::fabs(b.y);
    }
    float2 q;
    if (abr >= abi) {
        float r = b.y / b.x;
        float d = metal::fma(b.y, r, b.x);
        q = float2(
            metal::fma(a.y, r, a.x) / d,
            metal::fma(-a.x, r, a.y) / d
        );
    } else {
        float r = b.x / b.y;
        float d = metal::fma(b.x, r, b.y);
        q = float2(
            metal::fma(a.x, r, a.y) / d,
            metal::fma(a.y, r, -a.x) / d
        );
    }
    if (shift != 0) {
        q = float2(metal::ldexp(q.x, shift), metal::ldexp(q.y, shift));
    }
    return q;
}

kernel void batched_taped_lu_f32(
    device const uint* diag_slots [[buffer(0)]],
    device const uint* div_ptr [[buffer(1)]],
    device const TapeDivOp* div_ops [[buffer(2)]],
    device const uint* fma_ptr [[buffer(3)]],
    device const TapeFmaOp* fma_ops [[buffer(4)]],
    device const TapeTriOp* fwd_ops [[buffer(5)]],
    device const uint* back_ptr [[buffer(6)]],
    device const TapeTriOp* back_ops [[buffer(7)]],
    device float* slots [[buffer(8)]],
    device float* rhs [[buffer(9)]],
    device uint* status_out [[buffer(10)]],
    constant BatchedLuParams& p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint S = p.stride;
    const uint N = p.n;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            float piv = slots[diag_slots[k] * S + tid];
            if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                ok = 0u;
                break;
            }
            float inv_piv = 1.0f / piv;
            if (!metal::isfinite(inv_piv)) {
                ok = 0u;
                break;
            }
            uint ds = div_ptr[k];
            uint de = div_ptr[k + 1u];
            for (uint op = ds; op < de; ++op) {
                slots[div_ops[op].dst_slot * S + tid] *= inv_piv;
            }
            uint fs = fma_ptr[k];
            uint fe = fma_ptr[k + 1u];
            for (uint op = fs; op < fe; ++op) {
                float lv = slots[fma_ops[op].l_slot * S + tid];
                float uv = slots[fma_ops[op].u_slot * S + tid];
                uint dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = metal::fma(-lv, uv, slots[dst]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;
            for (uint op = 0u; op < p.num_fwd_ops; ++op) {
                uint dst = (base + fwd_ops[op].dst_row) * S + tid;
                uint src = (base + fwd_ops[op].src_row) * S + tid;
                float lv = slots[fwd_ops[op].slot * S + tid];
                rhs[dst] = metal::fma(-lv, rhs[src], rhs[dst]);
            }
            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float sum = rhs[(base + k) * S + tid];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    float uv = slots[back_ops[op].slot * S + tid];
                    float xv = rhs[(base + back_ops[op].src_row) * S + tid];
                    sum = metal::fma(-uv, xv, sum);
                }
                float diag = slots[diag_slots[k] * S + tid];
                if (!metal::isfinite(diag) || diag == 0.0f || metal::fabs(diag) < min_piv) {
                    ok = 0u;
                    break;
                }
                float xk = sum / diag;
                if (!metal::isfinite(xk)) {
                    ok = 0u;
                    break;
                }
                rhs[(base + k) * S + tid] = xk;
            }
            if (ok == 0u) {
                break;
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_taped_lu_c32(
    device const uint* diag_slots [[buffer(0)]],
    device const uint* div_ptr [[buffer(1)]],
    device const TapeDivOp* div_ops [[buffer(2)]],
    device const uint* fma_ptr [[buffer(3)]],
    device const TapeFmaOp* fma_ops [[buffer(4)]],
    device const TapeTriOp* fwd_ops [[buffer(5)]],
    device const uint* back_ptr [[buffer(6)]],
    device const TapeTriOp* back_ops [[buffer(7)]],
    device float2* slots [[buffer(8)]],
    device float2* rhs [[buffer(9)]],
    device uint* status_out [[buffer(10)]],
    constant BatchedLuParams& p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint S = p.stride;
    const uint N = p.n;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            float2 piv = slots[diag_slots[k] * S + tid];
            if (!c32_is_finite(piv)) {
                ok = 0u;
                break;
            }
            float piv_abs = c32_abs(piv);
            if (piv_abs == 0.0f || piv_abs < min_piv) {
                ok = 0u;
                break;
            }
            float2 inv_piv = c32_div(float2(1.0f, 0.0f), piv);
            bool use_inv = (piv_abs > 1.0e-35f && piv_abs < 1.0e35f && c32_is_finite(inv_piv));

            uint ds = div_ptr[k];
            uint de = div_ptr[k + 1u];
            for (uint op = ds; op < de; ++op) {
                uint d_idx = div_ops[op].dst_slot * S + tid;
                float2 q = use_inv ? c32_mul(slots[d_idx], inv_piv) : c32_div(slots[d_idx], piv);
                if (!c32_is_finite(q)) {
                    ok = 0u;
                    break;
                }
                slots[d_idx] = q;
            }
            if (ok == 0u) {
                break;
            }

            uint fs = fma_ptr[k];
            uint fe = fma_ptr[k + 1u];
            for (uint op = fs; op < fe; ++op) {
                float2 lv = slots[fma_ops[op].l_slot * S + tid];
                float2 uv = slots[fma_ops[op].u_slot * S + tid];
                uint dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = c32_fnma(lv, uv, slots[dst]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;
            for (uint op = 0u; op < p.num_fwd_ops; ++op) {
                uint dst = (base + fwd_ops[op].dst_row) * S + tid;
                uint src = (base + fwd_ops[op].src_row) * S + tid;
                float2 lv = slots[fwd_ops[op].slot * S + tid];
                rhs[dst] = c32_fnma(lv, rhs[src], rhs[dst]);
            }
            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 sum = rhs[(base + k) * S + tid];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    float2 uv = slots[back_ops[op].slot * S + tid];
                    float2 xv = rhs[(base + back_ops[op].src_row) * S + tid];
                    sum = c32_fnma(uv, xv, sum);
                }
                float2 diag = slots[diag_slots[k] * S + tid];
                if (!c32_is_finite(diag)) {
                    ok = 0u;
                    break;
                }
                float diag_abs = c32_abs(diag);
                if (diag_abs == 0.0f || diag_abs < min_piv) {
                    ok = 0u;
                    break;
                }
                float2 xk = c32_div(sum, diag);
                if (!c32_is_finite(xk)) {
                    ok = 0u;
                    break;
                }
                rhs[(base + k) * S + tid] = xk;
            }
            if (ok == 0u) {
                break;
            }
        }
    }

    status_out[tid] = ok;
}
"#;

const BATCHED_LU_MSL_DS_DSC_BODY: &str = r#"
typedef float2 ds_float2;
typedef ds_complex ds_complex2;

struct TapeDivOp {
    uint dst_slot;
    uint piv_slot;
};

struct TapeFmaOp {
    uint dst_slot;
    uint l_slot;
    uint u_slot;
};

struct TapeTriOp {
    uint dst_row;
    uint src_row;
    uint slot;
};

struct BatchedLuParams {
    uint n;
    uint num_slots;
    uint batch_size;
    uint stride;
    uint num_fwd_ops;
    float min_pivot_f32;
    uint mode;
    uint nrhs;
};

static_assert(sizeof(TapeDivOp) == 8, "TapeDivOp ABI size");
static_assert(sizeof(TapeFmaOp) == 12, "TapeFmaOp ABI size");
static_assert(sizeof(TapeTriOp) == 12, "TapeTriOp ABI size");
static_assert(sizeof(BatchedLuParams) == 32, "BatchedLuParams ABI size");
static_assert(sizeof(ds_complex2) == 16 && alignof(ds_complex2) == 8, "ds_complex2 ABI");

inline bool dsc_is_finite(ds_complex2 z) {
    return metal::isfinite(z.re.x) && metal::isfinite(z.re.y)
        && metal::isfinite(z.im.x) && metal::isfinite(z.im.y);
}

inline float dsc_piv_abs(ds_complex2 z) {
    float ax = metal::fabs(z.re.x);
    float ay = metal::fabs(z.im.x);
    float hi = metal::fmax(ax, ay);
    float lo = metal::fmin(ax, ay);
    if (hi == 0.0f) {
        return 0.0f;
    }
    float r = lo / hi;
    float mag = hi * metal::sqrt(metal::fma(r, r, 1.0f));
    return metal::isfinite(mag) ? mag : hi;
}

kernel void batched_taped_lu_ds(
    device const uint* diag_slots [[buffer(0)]],
    device const uint* div_ptr [[buffer(1)]],
    device const TapeDivOp* div_ops [[buffer(2)]],
    device const uint* fma_ptr [[buffer(3)]],
    device const TapeFmaOp* fma_ops [[buffer(4)]],
    device const TapeTriOp* fwd_ops [[buffer(5)]],
    device const uint* back_ptr [[buffer(6)]],
    device const TapeTriOp* back_ops [[buffer(7)]],
    device float* slots_hi [[buffer(8)]],
    device float* slots_lo [[buffer(9)]],
    device float* rhs_hi [[buffer(10)]],
    device float* rhs_lo [[buffer(11)]],
    device uint* status_out [[buffer(12)]],
    constant BatchedLuParams& p [[buffer(13)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint S = p.stride;
    const uint N = p.n;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            uint p_idx = diag_slots[k] * S + tid;
            float2 piv = float2(slots_hi[p_idx], slots_lo[p_idx]);
            if (!metal::isfinite(piv.x) || !metal::isfinite(piv.y)
                || piv.x == 0.0f || metal::fabs(piv.x) < min_piv)
            {
                ok = 0u;
                break;
            }
            float2 inv_piv = ds_div(float2(1.0f, 0.0f), piv);
            if (!metal::isfinite(inv_piv.x) || !metal::isfinite(inv_piv.y)) {
                ok = 0u;
                break;
            }
            uint ds = div_ptr[k];
            uint de = div_ptr[k + 1u];
            for (uint op = ds; op < de; ++op) {
                uint d_idx = div_ops[op].dst_slot * S + tid;
                float2 v = float2(slots_hi[d_idx], slots_lo[d_idx]);
                float2 q = ds_mul(v, inv_piv);
                slots_hi[d_idx] = q.x;
                slots_lo[d_idx] = q.y;
            }
            uint fs = fma_ptr[k];
            uint fe = fma_ptr[k + 1u];
            for (uint op = fs; op < fe; ++op) {
                uint l_idx = fma_ops[op].l_slot * S + tid;
                uint u_idx = fma_ops[op].u_slot * S + tid;
                uint d_idx = fma_ops[op].dst_slot * S + tid;
                float2 lv = float2(slots_hi[l_idx], slots_lo[l_idx]);
                float2 uv = float2(slots_hi[u_idx], slots_lo[u_idx]);
                float2 dv = float2(slots_hi[d_idx], slots_lo[d_idx]);
                float2 res = ds_sub(dv, ds_mul(lv, uv));
                slots_hi[d_idx] = res.x;
                slots_lo[d_idx] = res.y;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;
            for (uint op = 0u; op < p.num_fwd_ops; ++op) {
                uint dst_idx = (base + fwd_ops[op].dst_row) * S + tid;
                uint src_idx = (base + fwd_ops[op].src_row) * S + tid;
                uint s_idx = fwd_ops[op].slot * S + tid;
                float2 lv = float2(slots_hi[s_idx], slots_lo[s_idx]);
                float2 sv = float2(rhs_hi[src_idx], rhs_lo[src_idx]);
                float2 dv = float2(rhs_hi[dst_idx], rhs_lo[dst_idx]);
                float2 res = ds_sub(dv, ds_mul(lv, sv));
                rhs_hi[dst_idx] = res.x;
                rhs_lo[dst_idx] = res.y;
            }
            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                uint k_idx = (base + k) * S + tid;
                float2 sum = float2(rhs_hi[k_idx], rhs_lo[k_idx]);
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint s_idx = back_ops[op].slot * S + tid;
                    uint src_idx = (base + back_ops[op].src_row) * S + tid;
                    float2 uv = float2(slots_hi[s_idx], slots_lo[s_idx]);
                    float2 xv = float2(rhs_hi[src_idx], rhs_lo[src_idx]);
                    sum = ds_sub(sum, ds_mul(uv, xv));
                }
                uint d_idx = diag_slots[k] * S + tid;
                float2 diag = float2(slots_hi[d_idx], slots_lo[d_idx]);
                if (!metal::isfinite(diag.x) || !metal::isfinite(diag.y)
                    || diag.x == 0.0f || metal::fabs(diag.x) < min_piv)
                {
                    ok = 0u;
                    break;
                }
                float2 xk = ds_div(sum, diag);
                if (!metal::isfinite(xk.x) || !metal::isfinite(xk.y)) {
                    ok = 0u;
                    break;
                }
                rhs_hi[k_idx] = xk.x;
                rhs_lo[k_idx] = xk.y;
            }
            if (ok == 0u) {
                break;
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_taped_lu_dsc(
    device const uint* diag_slots [[buffer(0)]],
    device const uint* div_ptr [[buffer(1)]],
    device const TapeDivOp* div_ops [[buffer(2)]],
    device const uint* fma_ptr [[buffer(3)]],
    device const TapeFmaOp* fma_ops [[buffer(4)]],
    device const TapeTriOp* fwd_ops [[buffer(5)]],
    device const uint* back_ptr [[buffer(6)]],
    device const TapeTriOp* back_ops [[buffer(7)]],
    device ds_complex2* slots [[buffer(8)]],
    device ds_complex2* rhs [[buffer(9)]],
    device uint* status_out [[buffer(10)]],
    constant BatchedLuParams& p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint S = p.stride;
    const uint N = p.n;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            ds_complex2 piv = slots[diag_slots[k] * S + tid];
            if (!dsc_is_finite(piv)) {
                ok = 0u;
                break;
            }
            float piv_abs = dsc_piv_abs(piv);
            if (piv_abs == 0.0f || piv_abs < min_piv) {
                ok = 0u;
                break;
            }
            ds_complex2 inv_piv = dsc_div(dsc_make(float2(1.0f, 0.0f), float2(0.0f, 0.0f)), piv);
            bool use_inv = (piv_abs > 1.0e-35f && piv_abs < 1.0e35f && dsc_is_finite(inv_piv));

            uint ds = div_ptr[k];
            uint de = div_ptr[k + 1u];
            for (uint op = ds; op < de; ++op) {
                uint d_idx = div_ops[op].dst_slot * S + tid;
                ds_complex2 q = use_inv ? dsc_mul(slots[d_idx], inv_piv) : dsc_div(slots[d_idx], piv);
                if (!dsc_is_finite(q)) {
                    ok = 0u;
                    break;
                }
                slots[d_idx] = q;
            }
            if (ok == 0u) {
                break;
            }

            uint fs = fma_ptr[k];
            uint fe = fma_ptr[k + 1u];
            for (uint op = fs; op < fe; ++op) {
                ds_complex2 lv = slots[fma_ops[op].l_slot * S + tid];
                ds_complex2 uv = slots[fma_ops[op].u_slot * S + tid];
                uint dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = dsc_sub(slots[dst], dsc_mul(lv, uv));
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;
            for (uint op = 0u; op < p.num_fwd_ops; ++op) {
                uint dst = (base + fwd_ops[op].dst_row) * S + tid;
                uint src = (base + fwd_ops[op].src_row) * S + tid;
                ds_complex2 lv = slots[fwd_ops[op].slot * S + tid];
                rhs[dst] = dsc_sub(rhs[dst], dsc_mul(lv, rhs[src]));
            }
            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                ds_complex2 sum = rhs[(base + k) * S + tid];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    ds_complex2 uv = slots[back_ops[op].slot * S + tid];
                    ds_complex2 xv = rhs[(base + back_ops[op].src_row) * S + tid];
                    sum = dsc_sub(sum, dsc_mul(uv, xv));
                }
                ds_complex2 diag = slots[diag_slots[k] * S + tid];
                if (!dsc_is_finite(diag)) {
                    ok = 0u;
                    break;
                }
                float diag_abs = dsc_piv_abs(diag);
                if (diag_abs == 0.0f || diag_abs < min_piv) {
                    ok = 0u;
                    break;
                }
                ds_complex2 xk = dsc_div(sum, diag);
                if (!dsc_is_finite(xk)) {
                    ok = 0u;
                    break;
                }
                rhs[(base + k) * S + tid] = xk;
            }
            if (ok == 0u) {
                break;
            }
        }
    }

    status_out[tid] = ok;
}
"#;

pub(super) struct BatchedLuPipelines {
    pub(super) f32_pipe: Arc<MetalPipeline>,
    pub(super) c32_pipe: Arc<MetalPipeline>,
    pub(super) ds_pipe: Arc<MetalPipeline>,
    pub(super) dsc_pipe: Arc<MetalPipeline>,
}

static BATCHED_LU_PIPELINES: OnceLock<Result<BatchedLuPipelines, String>> = OnceLock::new();

pub(super) fn batched_lu_pipelines(
    ctx: &MetalContext,
) -> Result<&'static BatchedLuPipelines, MetalError> {
    get_or_compile_pipelines(&BATCHED_LU_PIPELINES, "batched_taped_lu", || {
        let [f32_pipe, c32_pipe] = compile_exact_pipelines(
            ctx,
            "gemmstone_batched_taped_lu_f32_c32_v2",
            BATCHED_LU_MSL_FP32_C32,
            &["batched_taped_lu_f32", "batched_taped_lu_c32"],
        )?;

        let [ds_pipe, dsc_pipe] = compile_ds_pipelines(
            ctx,
            "gemmstone_batched_taped_lu_ds_dsc_v2",
            BATCHED_LU_MSL_DS_DSC_BODY,
            &["batched_taped_lu_ds", "batched_taped_lu_dsc"],
        )?;

        Ok(BatchedLuPipelines {
            f32_pipe,
            c32_pipe,
            ds_pipe,
            dsc_pipe,
        })
    })
}
