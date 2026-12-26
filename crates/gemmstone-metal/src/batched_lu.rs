//! Unified-Memory Metal GPU execution engine for [`BatchRefactorTape`] supporting real (`Fp32`,
//! ~`48`-bit `DoubleSingle`) and complex (`Complex32`, ~`48`-bit `DoubleSingleComplex`) lockstep
//! SoA batched sparse LU refactorization and single-/multi-RHS triangular solves, paired with CPU
//! `f64`/`Complex<f64>` iterative refinement polish and transparent CPU fallback when Metal is
//! unavailable or disabled.
#![deny(unsafe_op_in_unsafe_fn)]
use std::sync::{Arc, OnceLock};

use gemmstone_core::{Complex, ProductAccumulator, SolveError};
use gemmstone_sparse::{BatchRefactorTape, TapeDivOp, TapeFmaOp, TapeTriOp};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalFlight, MetalPipeline, MetalPod, MtlSize, SharedBufferLease, SharedMetalArena,
    SharedMetalBuffer, ds_to_f64, f64_to_ds,
};

use crate::batched_dense_lu::{Complex32Pod, DsComplex2};

// Local transparent newtypes satisfy the orphan rule for `cauldrun_metal::MetalPod` while
// preserving the exact `#[repr(C)]` MSL ABI layout of `gemmstone_sparse` tape ops.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct PodTapeDivOp(#[allow(dead_code)] TapeDivOp);

#[repr(transparent)]
#[derive(Clone, Copy)]
struct PodTapeFmaOp(#[allow(dead_code)] TapeFmaOp);

#[repr(transparent)]
#[derive(Clone, Copy)]
struct PodTapeTriOp(#[allow(dead_code)] TapeTriOp);

// SAFETY: `TapeDivOp`, `TapeFmaOp`, and `TapeTriOp` are `#[repr(C)]` structs containing only `u32`
// fields with no padding and all bit patterns valid. Verify exact sizes and offsets against MSL.
const _: () = {
    assert!(std::mem::size_of::<PodTapeDivOp>() == 2 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<PodTapeDivOp>() == 4);
    assert!(std::mem::offset_of!(TapeDivOp, dst_slot) == 0);
    assert!(std::mem::offset_of!(TapeDivOp, piv_slot) == 4);

    assert!(std::mem::size_of::<PodTapeFmaOp>() == 3 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<PodTapeFmaOp>() == 4);
    assert!(std::mem::offset_of!(TapeFmaOp, dst_slot) == 0);
    assert!(std::mem::offset_of!(TapeFmaOp, l_slot) == 4);
    assert!(std::mem::offset_of!(TapeFmaOp, u_slot) == 8);

    assert!(std::mem::size_of::<PodTapeTriOp>() == 3 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<PodTapeTriOp>() == 4);
    assert!(std::mem::offset_of!(TapeTriOp, dst_row) == 0);
    assert!(std::mem::offset_of!(TapeTriOp, src_row) == 4);
    assert!(std::mem::offset_of!(TapeTriOp, slot) == 8);
};
unsafe impl MetalPod for PodTapeDivOp {}
unsafe impl MetalPod for PodTapeFmaOp {}
unsafe impl MetalPod for PodTapeTriOp {}

#[inline]
fn pod_div_ops(ops: &[TapeDivOp]) -> &[PodTapeDivOp] {
    // SAFETY: `PodTapeDivOp` is `#[repr(transparent)]` over `TapeDivOp`.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<PodTapeDivOp>(), ops.len()) }
}

#[inline]
fn pod_fma_ops(ops: &[TapeFmaOp]) -> &[PodTapeFmaOp] {
    // SAFETY: `PodTapeFmaOp` is `#[repr(transparent)]` over `TapeFmaOp`.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<PodTapeFmaOp>(), ops.len()) }
}

#[inline]
fn pod_tri_ops(ops: &[TapeTriOp]) -> &[PodTapeTriOp] {
    // SAFETY: `PodTapeTriOp` is `#[repr(transparent)]` over `TapeTriOp`.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<PodTapeTriOp>(), ops.len()) }
}

/// Uniform dispatch descriptor bound at `[[buffer(11)]]` (`fp32`/`c32`/`dsc`) or `[[buffer(13)]]`
/// (`ds`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedLuParams {
    n: u32,
    num_slots: u32,
    batch_size: u32,
    stride: u32,
    num_fwd_ops: u32,
    min_pivot_f32: f32,
    /// `0` = factor + solve, `1` = factor only, `2` = solve only.
    mode: u32,
    nrhs: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedLuParams>() == 8 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<BatchedLuParams>() == 4);
    assert!(std::mem::offset_of!(BatchedLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedLuParams, num_slots) == 4);
    assert!(std::mem::offset_of!(BatchedLuParams, batch_size) == 8);
    assert!(std::mem::offset_of!(BatchedLuParams, stride) == 12);
    assert!(std::mem::offset_of!(BatchedLuParams, num_fwd_ops) == 16);
    assert!(std::mem::offset_of!(BatchedLuParams, min_pivot_f32) == 20);
    assert!(std::mem::offset_of!(BatchedLuParams, mode) == 24);
    assert!(std::mem::offset_of!(BatchedLuParams, nrhs) == 28);
};
// SAFETY: `BatchedLuParams` is `#[repr(C)]` of `u32`/`f32` words with zero padding.
unsafe impl MetalPod for BatchedLuParams {}

const MODE_FACTOR_AND_SOLVE: u32 = 0;
const MODE_FACTOR_ONLY: u32 = 1;
const MODE_SOLVE_ONLY: u32 = 2;

const TAPED_IR_MAX_ITERS: usize = 8;
const TAPED_IR_TARGET_BERR: f64 = 1e-14;
const TAPED_IR_TARGET_REL: f64 = 1e-13;
const TAPED_FALLBACK_BERR_TOL: f64 = 1e-12;

const TAPED_AUTO_PIPELINE_MIN_BATCH: usize = 64;
const TAPED_AUTO_PIPELINE_CHUNK_SIZE: usize = 32;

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

struct BatchedLuPipelines {
    f32_pipe: Arc<MetalPipeline>,
    c32_pipe: Arc<MetalPipeline>,
    ds_pipe: Arc<MetalPipeline>,
    dsc_pipe: Arc<MetalPipeline>,
}

static BATCHED_LU_PIPELINES: OnceLock<Result<BatchedLuPipelines, String>> = OnceLock::new();

fn batched_lu_pipelines(ctx: &MetalContext) -> Result<&'static BatchedLuPipelines, MetalError> {
    let res = BATCHED_LU_PIPELINES.get_or_init(|| {
        let f32_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_taped_lu_f32_c32_v2",
                BATCHED_LU_MSL_FP32_C32,
                &["batched_taped_lu_f32", "batched_taped_lu_c32"],
                false,
            )
            .map_err(|e| e.to_string())?;
        let [f32_pipe, c32_pipe]: [Arc<MetalPipeline>; 2] = f32_pipes
            .try_into()
            .map_err(|_| "expected 2 f32/c32 taped LU pipelines".to_string())?;

        let ds_src = format!(
            "#include <metal_stdlib>\n{DS_FLOAT2_MSL_HEADER}\n{BATCHED_LU_MSL_DS_DSC_BODY}"
        );
        let ds_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_taped_lu_ds_dsc_v2",
                &ds_src,
                &["batched_taped_lu_ds", "batched_taped_lu_dsc"],
                false,
            )
            .map_err(|e| e.to_string())?;
        let [ds_pipe, dsc_pipe]: [Arc<MetalPipeline>; 2] = ds_pipes
            .try_into()
            .map_err(|_| "expected 2 ds/dsc taped LU pipelines".to_string())?;

        Ok(BatchedLuPipelines {
            f32_pipe,
            c32_pipe,
            ds_pipe,
            dsc_pipe,
        })
    });
    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "batched_taped_lu".into(),
        message: msg.clone(),
    })
}

/// GPU numeric precision selected for real [`BatchedTapedLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedTapedPrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, highest throughput).
    Fp32,
    /// Double-single (`float2(hi, lo)`, ~`48`-bit mantissa, `< 1e-13` relative accuracy vs `f64`).
    DoubleSingle,
}

/// GPU numeric precision selected for complex [`BatchedTapedLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedTapedComplexPrecision {
    /// IEEE-754 single-precision complex (`float2(re, im)` with overflow-safe Smith division).
    Complex32,
    /// ~`48`-bit double-single complex (`ds_complex2 { re: ds_float2, im: ds_float2 }`).
    DoubleSingleComplex,
}

/// Execution summary returned by [`BatchedTapedLu::factor_and_solve_pivoted_f64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedTapedReport {
    /// Number of batch lanes whose pivots stayed stable (`ok_lanes[t] == true`).
    pub stable_lanes: usize,
    /// `true` if the batch executed on Metal GPU; `false` on CPU fallback.
    pub used_metal: bool,
    /// Precision requested for the batch.
    pub precision: BatchedTapedPrecision,
}

/// Execution summary returned by [`BatchedTapedLu::solve_batch_multi_rhs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedTapedMultiRhsReport {
    /// Number of batch lanes whose factorization and multi-RHS solves remained stable and finite.
    pub stable_lanes: usize,
    /// Number of batch lanes polished with CPU `f64` iterative refinement.
    pub refined_lanes: usize,
    /// Number of batch lanes solved via CPU `f64` fallback.
    pub fallback_lanes: usize,
    /// Number of right-hand sides solved per matrix in the batch.
    pub nrhs: usize,
    /// `true` if the batch executed its GPU pass on Metal; `false` on full CPU fallback.
    pub used_metal: bool,
    /// Precision requested for the batch.
    pub precision: BatchedTapedPrecision,
}

/// Execution summary returned by complex [`BatchedTapedLu`] batch solve methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedTapedComplexReport {
    /// Number of batch lanes whose factorization and solves remained stable and finite.
    pub stable_lanes: usize,
    /// Number of batch lanes polished with CPU `Complex<f64>` iterative refinement.
    pub refined_lanes: usize,
    /// Number of batch lanes solved via CPU `Complex<f64>` fallback.
    pub fallback_lanes: usize,
    /// Number of right-hand sides solved per matrix in the batch.
    pub nrhs: usize,
    /// `true` if the batch executed its GPU pass on Metal; `false` on full CPU fallback.
    pub used_metal: bool,
    /// Complex precision requested for the batch.
    pub precision: BatchedTapedComplexPrecision,
}

/// Execution and CPU↔GPU overlap telemetry returned by pipelined [`BatchedTapedLu`] solves
/// (`factor_and_solve_pipelined_f64` and `factor_and_solve_pipelined_complex64`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchedTapedPipelinedReport {
    /// Total number of batch chunks executed.
    pub chunks_executed: usize,
    /// Total asynchronous [`MetalFlight`] submissions issued to the GPU (`0` on CPU fallback).
    pub gpu_flights_submitted: usize,
    /// Number of chunks whose CPU `FP64`/`Complex<f64>` iterative refinement overlapped with
    /// the next chunk's asynchronous GPU flight.
    pub overlapped_chunks: usize,
    /// Number of non-singular, finite lanes solved across the entire batch.
    pub stable_lanes: usize,
    /// Number of lanes polished with CPU `FP64`/`Complex<f64>` iterative refinement.
    pub refined_lanes: usize,
    /// Number of lanes solved via CPU fallback (GPU unavailability or ill-conditioning).
    pub fallback_lanes: usize,
    /// Number of right-hand sides solved per system.
    pub nrhs: usize,
    /// Maximum normwise backward error observed across all solved lanes and right-hand sides.
    pub max_backward_error: f64,
    /// Total number of singular or non-finite lanes (`ok_lanes[lane] == false`).
    pub total_singular_lanes: usize,
    /// `true` when Metal GPU async flights executed; `false` on full CPU fallback.
    pub used_gpu: bool,
}

struct TapedF32Slot<'a> {
    slots: SharedBufferLease<'a>,
    rhs: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

struct TapedDsSlot<'a> {
    slots_hi: SharedBufferLease<'a>,
    slots_lo: SharedBufferLease<'a>,
    rhs_hi: SharedBufferLease<'a>,
    rhs_lo: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

struct TapedComplexSlot<'a> {
    slots: SharedBufferLease<'a>,
    rhs: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

struct UploadedMetalTape {
    ctx: &'static MetalContext,
    pipes: &'static BatchedLuPipelines,
    diag_slots: SharedMetalBuffer,
    div_ptr: SharedMetalBuffer,
    div_ops: SharedMetalBuffer,
    fma_ptr: SharedMetalBuffer,
    fma_ops: SharedMetalBuffer,
    fwd_ops: SharedMetalBuffer,
    back_ptr: SharedMetalBuffer,
    back_ops: SharedMetalBuffer,
}

/// Reusable Unified-Memory Metal GPU / CPU executor for [`BatchRefactorTape`].
///
/// Uploads the compiled elimination and triangular-solve bytecode once into `SharedMetalBuffer`s
/// when Metal is available, and falls back transparently to CPU SoA SIMD execution on
/// non-Apple platforms, headless VMs, or when `CAULDRUN_DISABLE_METAL=1` is set.
pub struct BatchedTapedLu {
    tape: BatchRefactorTape,
    piv_row_ptr: Vec<usize>,
    piv_col_idx: Vec<u32>,
    piv_slot_idx: Vec<u32>,
    gpu: Option<UploadedMetalTape>,
}

fn build_pivoted_csr(tape: &BatchRefactorTape) -> (Vec<usize>, Vec<u32>, Vec<u32>) {
    let n = tape.nrows();
    if n == 0 {
        return (vec![0], Vec::new(), Vec::new());
    }

    let mut counts = vec![1usize; n];
    for op in tape.fwd_ops() {
        counts[op.dst_row as usize] += 1;
    }
    for op in tape.back_ops() {
        counts[op.dst_row as usize] += 1;
    }

    let mut row_ptr = Vec::with_capacity(n + 1);
    row_ptr.push(0usize);
    for &c in &counts {
        row_ptr.push(row_ptr.last().copied().unwrap_or(0) + c);
    }

    let total = *row_ptr.last().unwrap_or(&0);
    let mut col_idx = vec![0u32; total];
    let mut slot_idx = vec![0u32; total];
    let mut cursor = row_ptr[..n].to_vec();

    for op in tape.fwd_ops() {
        let r = op.dst_row as usize;
        let pos = cursor[r];
        col_idx[pos] = op.src_row;
        slot_idx[pos] = op.slot;
        cursor[r] += 1;
    }

    for (k, &diag_slot) in tape.diag_slots().iter().enumerate() {
        let pos = cursor[k];
        col_idx[pos] = k as u32;
        slot_idx[pos] = diag_slot;
        cursor[k] += 1;
    }

    for op in tape.back_ops() {
        let r = op.dst_row as usize;
        let pos = cursor[r];
        col_idx[pos] = op.src_row;
        slot_idx[pos] = op.slot;
        cursor[r] += 1;
    }

    (row_ptr, col_idx, slot_idx)
}

impl std::fmt::Debug for BatchedTapedLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedTapedLu")
            .field("nrows", &self.tape.nrows())
            .field("num_slots", &self.tape.num_slots())
            .field("using_metal", &self.gpu.is_some())
            .finish()
    }
}

impl BatchedTapedLu {
    /// Upload `tape` to Unified-Memory Metal when available, retaining `tape` for CPU fallback.
    pub fn new(tape: BatchRefactorTape) -> Self {
        let (piv_row_ptr, piv_col_idx, piv_slot_idx) = build_pivoted_csr(&tape);
        let gpu = Self::try_upload(&tape).ok();
        Self {
            tape,
            piv_row_ptr,
            piv_col_idx,
            piv_slot_idx,
            gpu,
        }
    }

    fn try_upload(tape: &BatchRefactorTape) -> Result<UploadedMetalTape, MetalError> {
        let Some(ctx) = MetalContext::global() else {
            return Err(MetalError::Unavailable);
        };
        let pipes = batched_lu_pipelines(ctx)?;
        let diag_slots = ctx.upload_shared(tape.diag_slots())?;
        let div_ptr = ctx.upload_shared(tape.div_ptr())?;
        let div_ops = ctx.upload_shared(pod_div_ops(tape.div_ops()))?;
        let fma_ptr = ctx.upload_shared(tape.fma_ptr())?;
        let fma_ops = ctx.upload_shared(pod_fma_ops(tape.fma_ops()))?;
        let fwd_ops = ctx.upload_shared(pod_tri_ops(tape.fwd_ops()))?;
        let back_ptr = ctx.upload_shared(tape.back_ptr())?;
        let back_ops = ctx.upload_shared(pod_tri_ops(tape.back_ops()))?;
        Ok(UploadedMetalTape {
            ctx,
            pipes,
            diag_slots,
            div_ptr,
            div_ops,
            fma_ptr,
            fma_ops,
            fwd_ops,
            back_ptr,
            back_ops,
        })
    }

    /// Borrow the underlying [`BatchRefactorTape`].
    #[inline]
    pub fn tape(&self) -> &BatchRefactorTape {
        &self.tape
    }

    /// Returns `true` when this instance has uploaded bytecode ready on Metal GPU.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Dispatch `fp32` taped LU directly on caller-owned Unified-Memory buffers (`mode`:
    /// `0` = factor + solve, `1` = factor only, `2` = solve only).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_f32(
        &self,
        slots_hi: &SharedMetalBuffer,
        rhs_hi: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        if batch_size == 0 || self.tape.nrows() == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
            0
        } else {
            self.tape
                .nrows()
                .checked_mul(nrhs)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| MetalError::InvalidArgument {
                    message: "rhs buffer size overflow".into(),
                })?
        };
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if slots_hi.logical_bytes() < need_slots_bytes
            || rhs_hi.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required SoA batch dimensions".into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            nrhs: nrhs as u32,
        };
        let tg = gpu.pipes.f32_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots_hi),
            MetalBufferBinding::new(9, rhs_hi),
            MetalBufferBinding::new(10, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(11, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: &gpu.pipes.f32_pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };

        // SAFETY: `BatchRefactorTape` guarantees all slot indices `< num_slots`, row indices `< n`,
        // and step pointers within their op-array lengths. We validated `batch_size <= stride` and
        // exact byte capacities of every bound working buffer, and callers hold exclusive `&mut`
        // borrows to every GPU-written buffer for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    /// Dispatch `ds_float2` (~48-bit) taped LU directly on caller-owned Unified-Memory buffers.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_ds(
        &self,
        slots_hi: &SharedMetalBuffer,
        slots_lo: &SharedMetalBuffer,
        rhs_hi: &SharedMetalBuffer,
        rhs_lo: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        if batch_size == 0 || self.tape.nrows() == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
            0
        } else {
            self.tape
                .nrows()
                .checked_mul(nrhs)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| MetalError::InvalidArgument {
                    message: "rhs buffer size overflow".into(),
                })?
        };
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if slots_hi.logical_bytes() < need_slots_bytes
            || slots_lo.logical_bytes() < need_slots_bytes
            || rhs_hi.logical_bytes() < need_rhs_bytes
            || rhs_lo.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required SoA batch dimensions".into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            nrhs: nrhs as u32,
        };
        let tg = gpu.pipes.ds_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots_hi),
            MetalBufferBinding::new(9, slots_lo),
            MetalBufferBinding::new(10, rhs_hi),
            MetalBufferBinding::new(11, rhs_lo),
            MetalBufferBinding::new(12, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(13, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: &gpu.pipes.ds_pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };

        // SAFETY: `BatchRefactorTape` guarantees all slot indices `< num_slots`, row indices `< n`,
        // and step pointers within their op-array lengths. We validated `batch_size <= stride` and
        // exact byte capacities of every bound working buffer, and callers hold exclusive `&mut`
        // borrows to every GPU-written buffer for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    /// Dispatch complex (`Complex32Pod` or `DsComplex2`) taped LU directly on Unified-Memory
    /// buffers.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_complex(
        &self,
        pipe: &MetalPipeline,
        elem_size: usize,
        slots: &SharedMetalBuffer,
        rhs: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        if batch_size == 0 || self.tape.nrows() == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(elem_size))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "complex slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
            0
        } else {
            self.tape
                .nrows()
                .checked_mul(nrhs)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_mul(elem_size))
                .ok_or_else(|| MetalError::InvalidArgument {
                    message: "complex rhs buffer size overflow".into(),
                })?
        };
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if slots.logical_bytes() < need_slots_bytes
            || rhs.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required complex SoA batch dimensions"
                    .into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            nrhs: nrhs as u32,
        };
        let tg = pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots),
            MetalBufferBinding::new(9, rhs),
            MetalBufferBinding::new(10, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(11, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };

        // SAFETY: `BatchRefactorTape` guarantees all slot indices `< num_slots`, row indices `< n`,
        // and step pointers within their op-array lengths. We validated `batch_size <= stride` and
        // exact byte capacities of every bound working buffer, and callers hold exclusive `&mut`
        // borrows to every GPU-written buffer for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    /// Factor and solve `batch_size` systems directly in caller-owned `FP32` Unified-Memory SoA
    /// buffers (`slots_hi[slot * stride + lane]`, `rhs_hi[piv_row * stride + lane]`,
    /// `status_out[lane] ∈ {0, 1}`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    pub fn factor_and_solve_buffers_f32(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_hi,
            status_out,
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor `batch_size` systems ONCE and solve `nrhs` right-hand sides per system in a single
    /// `FP32` Unified-Memory dispatch (`rhs_hi[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_f32_multi_rhs(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };
        self.dispatch_buffers_f32(
            slots_hi, rhs_hi, status_out, nrhs, batch_size, stride, min_pivot, mode,
        )
    }

    /// Factor `batch_size` systems in place inside caller-owned `FP32` Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    pub fn factor_buffers_f32(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_scratch: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_scratch,
            status_out,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` systems using already-factored `FP32` Unified-Memory `slots_hi`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    pub fn solve_buffers_f32(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_hi,
            status_out,
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Solve `batch_size` systems across `nrhs` right-hand sides using already-factored `FP32`
    /// Unified-Memory `slots_hi`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_f32_multi_rhs(
        &self,
        slots_hi: &SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_f32(
            slots_hi,
            rhs_hi,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor and solve `batch_size` systems directly in caller-owned double-single (`ds_float2`)
    /// Unified-Memory SoA buffers (`(slots_hi, slots_lo)` and `(rhs_hi, rhs_lo)`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_ds(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_ds(
            slots_hi,
            slots_lo,
            rhs_hi,
            rhs_lo,
            status_out,
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor `batch_size` systems ONCE and solve `nrhs` right-hand sides per system in a single
    /// double-single (`ds_float2`) Unified-Memory dispatch
    /// (`rhs_*[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_ds_multi_rhs(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };
        self.dispatch_buffers_ds(
            slots_hi, slots_lo, rhs_hi, rhs_lo, status_out, nrhs, batch_size, stride, min_pivot,
            mode,
        )
    }

    /// Factor `batch_size` systems in place inside caller-owned double-single Unified-Memory
    /// buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_ds(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi_scratch: &mut SharedMetalBuffer,
        rhs_lo_scratch: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_ds(
            slots_hi,
            slots_lo,
            rhs_hi_scratch,
            rhs_lo_scratch,
            status_out,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` systems using already-factored double-single Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_ds(
        &self,
        slots_hi: &mut SharedMetalBuffer,
        slots_lo: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_ds(
            slots_hi,
            slots_lo,
            rhs_hi,
            rhs_lo,
            status_out,
            1,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Solve `batch_size` systems across `nrhs` right-hand sides using already-factored
    /// double-single Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_ds_multi_rhs(
        &self,
        slots_hi: &SharedMetalBuffer,
        slots_lo: &SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_buffers_ds(
            slots_hi,
            slots_lo,
            rhs_hi,
            rhs_lo,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor `batch_size` sparse systems in place inside caller-owned [`Complex32Pod`] (`float2`)
    /// Unified-Memory SoA buffers (`slots[slot * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if buffer allocation or GPU command execution fails.
    pub fn factor_buffers_complex32(
        &self,
        slots: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<Complex32Pod>(1)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            slots,
            &dummy_rhs,
            status_out,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored [`Complex32Pod`] (`float2`) systems across `nrhs`
    /// right-hand sides (`rhs[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_complex32(
        &self,
        slots: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor `batch_size` [`Complex32Pod`] (`float2`) systems ONCE and solve `nrhs` right-hand
    /// sides per system in a single Unified-Memory GPU dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_complex32(
        &self,
        slots: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        self.dispatch_buffers_complex(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    /// Factor `batch_size` sparse systems in place inside caller-owned [`DsComplex2`] (~`48`-bit
    /// double-single complex) Unified-Memory SoA buffers (`slots[slot * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or [`MetalError`]
    /// if buffer allocation or GPU command execution fails.
    pub fn factor_buffers_dsc(
        &self,
        slots: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<DsComplex2>(1)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            slots,
            &dummy_rhs,
            status_out,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored [`DsComplex2`] (~`48`-bit double-single complex) systems
    /// across `nrhs` right-hand sides (`rhs[(col * n + piv_row) * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_dsc(
        &self,
        slots: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_buffers_complex(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor `batch_size` [`DsComplex2`] (~`48`-bit double-single complex) systems ONCE and solve
    /// `nrhs` right-hand sides per system in a single Unified-Memory GPU dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if `nrhs`, `batch_size`, `stride`, `min_pivot`, or buffer capacities are invalid, or
    /// [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_dsc(
        &self,
        slots: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        self.dispatch_buffers_complex(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            slots,
            rhs,
            status_out,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    /// Factor and solve `batch_size` systems in SoA `f64` host slices
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`), running on Metal GPU
    /// in the requested `precision` (`Fp32` or `DoubleSingle`) when available, and falling back
    /// seamlessly to CPU `BatchRefactorTape::factor_and_solve_pivoted_soa` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on size overflow, or [`SolveError::DimensionMismatch`] if
    /// `stride < batch_size`, `ok_lanes.len() < batch_size`, `slots` is shorter than
    /// `tape.num_slots() * stride`, or `rhs_piv` is shorter than `tape.nrows() * stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_f64(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedReport, SolveError> {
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
        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let total_slots = num_slots
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;
        let total_rhs = n.checked_mul(stride).ok_or(SolveError::OutOfRange)?;
        if slots.len() < total_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (total_slots, 1),
                actual: (slots.len(), 1),
            });
        }
        if rhs_piv.len() < total_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (total_rhs, 1),
                actual: (rhs_piv.len(), 1),
            });
        }

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedReport {
                stable_lanes: batch_size,
                used_metal: false,
                precision,
            });
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
        {
            let gpu_res = match precision {
                BatchedTapedPrecision::Fp32 => self.run_host_f32(
                    arena,
                    slots,
                    rhs_piv,
                    batch_size,
                    stride,
                    min_pivot as f32,
                    ok_lanes,
                ),
                BatchedTapedPrecision::DoubleSingle => self.run_host_ds(
                    arena,
                    slots,
                    rhs_piv,
                    batch_size,
                    stride,
                    min_pivot as f32,
                    ok_lanes,
                ),
            };
            if let Ok(stable_lanes) = gpu_res {
                return Ok(BatchedTapedReport {
                    stable_lanes,
                    used_metal: true,
                    precision,
                });
            }
        }

        let stable_lanes = self.tape.factor_and_solve_pivoted_soa(
            slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
        )?;
        Ok(BatchedTapedReport {
            stable_lanes,
            used_metal: false,
            precision,
        })
    }

    /// Factor `batch_size` real sparse systems ONCE from SoA `slots` (`slots[slot * stride + lane]`)
    /// and solve `nrhs` right-hand sides per system in original (unpermuted) coordinates via a
    /// single Metal GPU dispatch, followed by extended-precision CPU `f64` iterative refinement
    /// polish and automatic per-lane CPU `f64` fallback.
    ///
    /// `rhs_batch` is laid out contiguously as `[lane][rhs][orig_row]` (total length
    /// `batch_size * nrhs * tape.nrows()`, i.e. `batch_size` column-major `n × nrhs` blocks) and
    /// is overwritten in place with the unpermuted `f64` solutions for every stable lane
    /// (`ok_lanes[lane] == true`). Failed lanes leave `rhs_batch` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `ok_lanes.len() < batch_size`,
    /// `slots.len() < tape.num_slots() * stride`, or
    /// `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_multi_rhs(
        &self,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedMultiRhsReport, SolveError> {
        self.validate_multi_rhs_host_args(
            slots.len(),
            rhs_batch.len(),
            batch_size,
            stride,
            nrhs,
            min_pivot,
            ok_lanes.len(),
        )?;

        let n = self.tape.nrows();

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedMultiRhsReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs,
                used_metal: false,
                precision,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
        {
            if batch_size >= TAPED_AUTO_PIPELINE_MIN_BATCH
                && let Ok(piped) = self.run_pipelined_real64(
                    arena,
                    slots,
                    rhs_batch,
                    batch_size,
                    stride,
                    nrhs,
                    TAPED_AUTO_PIPELINE_CHUNK_SIZE,
                    precision,
                    min_pivot,
                    min_pivot_f32,
                    ok_lanes,
                )
            {
                return Ok(BatchedTapedMultiRhsReport {
                    stable_lanes: piped.stable_lanes,
                    refined_lanes: piped.refined_lanes,
                    fallback_lanes: piped.fallback_lanes,
                    nrhs,
                    used_metal: piped.used_gpu,
                    precision,
                });
            }

            if let Ok(report) = self.run_host_multi_rhs_real(
                arena,
                slots,
                rhs_batch,
                batch_size,
                stride,
                nrhs,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            ) {
                return Ok(report);
            }
        }

        let (stable_lanes, refined_lanes, _) = self.cpu_solve_batch_multi_rhs_real(
            slots, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
        );

        Ok(BatchedTapedMultiRhsReport {
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            nrhs,
            used_metal: false,
            precision,
        })
    }

    /// Factor and solve `batch_size` real sparse systems with `nrhs` right-hand sides per system
    /// using double-buffered ping-pong [`MetalFlight`] CPU↔GPU pipelining.
    ///
    /// Splits `batch_size` into chunks of up to `chunk_size` lanes across two disjoint
    /// Unified-Memory GPU slot sets (`slot 0` and `slot 1`) so asynchronous GPU `Fp32` or
    /// `DoubleSingle` refactorization and triangular solve of chunk `k + 1` executes concurrently
    /// in flight while the CPU performs extended-precision `FP64` residual computation and
    /// iterative refinement polish on chunk `k`. Falls back seamlessly to CPU `FP64` execution
    /// when Metal is unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`), reporting
    /// `used_gpu == false`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `chunk_size == 0` or `min_pivot` is negative or
    /// non-finite, [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `ok_lanes.len() < batch_size`,
    /// `slots.len() < tape.num_slots() * stride`, or
    /// `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pipelined_f64(
        &self,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, SolveError> {
        if chunk_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "chunk_size",
                requirement: ">= 1",
            });
        }

        self.validate_multi_rhs_host_args(
            slots.len(),
            rhs_batch.len(),
            batch_size,
            stride,
            nrhs,
            min_pivot,
            ok_lanes.len(),
        )?;

        let n = self.tape.nrows();

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedPipelinedReport {
                chunks_executed: 0,
                gpu_flights_submitted: 0,
                overlapped_chunks: 0,
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs,
                max_backward_error: 0.0,
                total_singular_lanes: 0,
                used_gpu: false,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_pipelined_real64(
                arena,
                slots,
                rhs_batch,
                batch_size,
                stride,
                nrhs,
                chunk_size,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            )
        {
            return Ok(report);
        }

        let num_chunks = batch_size.div_ceil(chunk_size);
        let (stable_lanes, refined_lanes, max_backward_error) = self
            .cpu_solve_batch_multi_rhs_real(
                slots, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
            );

        Ok(BatchedTapedPipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            nrhs,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: false,
        })
    }

    /// Factor and solve `batch_size` complex sparse systems with a single right-hand side per
    /// system from planar-SoA `(slots_re, slots_im)` (populated via
    /// [`BatchRefactorTape::scatter_compressed_batch_complex`]) in original coordinates.
    ///
    /// `rhs_batch` has length `batch_size * tape.nrows()` laid out contiguously as
    /// `[lane][orig_row]` and is overwritten in place with the unpermuted `Complex<f64>` solutions
    /// for all stable lanes (`ok_lanes[lane] == true`).
    ///
    /// Executes in `Complex32` (`float2`) or ~`48`-bit `DoubleSingleComplex` (`ds_complex2`) on
    /// Metal GPU paired with CPU `Complex<f64>` iterative refinement polish and automatic CPU
    /// fallback when Metal is unavailable or disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// any slice length or stride is incompatible with `(batch_size, tape.nrows(), tape.num_slots())`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, SolveError> {
        self.solve_batch_complex_multi_rhs(
            slots_re, slots_im, rhs_batch, batch_size, stride, 1, precision, min_pivot, ok_lanes,
        )
    }

    /// Factor `batch_size` complex sparse systems ONCE from planar-SoA `(slots_re, slots_im)` and
    /// solve `nrhs` right-hand sides per system in original (unpermuted) coordinates via a single
    /// Metal GPU dispatch (`Complex32` or ~`48`-bit `DoubleSingleComplex`), followed by
    /// extended-precision CPU `Complex<f64>` iterative refinement polish and automatic CPU
    /// `Complex<f64>` fallback.
    ///
    /// `rhs_batch` is laid out contiguously as `[lane][rhs][orig_row]` (length
    /// `batch_size * nrhs * tape.nrows()`, i.e. `batch_size` column-major `n × nrhs` blocks) and
    /// is overwritten in place with the unpermuted `Complex<f64>` solutions for every stable lane
    /// (`ok_lanes[lane] == true`). Failed lanes leave `rhs_batch` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension overflow, or [`SolveError::DimensionMismatch`] if
    /// `stride < batch_size`, `ok_lanes.len() < batch_size`, `slots_re`/`slots_im` is shorter than
    /// `tape.num_slots() * stride`, or `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex_multi_rhs(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, SolveError> {
        self.validate_multi_rhs_host_args(
            slots_re.len().min(slots_im.len()),
            rhs_batch.len(),
            batch_size,
            stride,
            nrhs,
            min_pivot,
            ok_lanes.len(),
        )?;

        let n = self.tape.nrows();

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedComplexReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs,
                used_metal: false,
                precision,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
        {
            if batch_size >= TAPED_AUTO_PIPELINE_MIN_BATCH
                && let Ok(piped) = self.run_pipelined_complex64(
                    arena,
                    slots_re,
                    slots_im,
                    rhs_batch,
                    batch_size,
                    stride,
                    nrhs,
                    TAPED_AUTO_PIPELINE_CHUNK_SIZE,
                    precision,
                    min_pivot,
                    min_pivot_f32,
                    ok_lanes,
                )
            {
                return Ok(BatchedTapedComplexReport {
                    stable_lanes: piped.stable_lanes,
                    refined_lanes: piped.refined_lanes,
                    fallback_lanes: piped.fallback_lanes,
                    nrhs,
                    used_metal: piped.used_gpu,
                    precision,
                });
            }

            if let Ok(report) = self.run_host_multi_rhs_complex(
                arena,
                slots_re,
                slots_im,
                rhs_batch,
                batch_size,
                stride,
                nrhs,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            ) {
                return Ok(report);
            }
        }

        let (stable_lanes, refined_lanes, _) = self.cpu_solve_batch_multi_rhs_complex(
            slots_re, slots_im, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
        );

        Ok(BatchedTapedComplexReport {
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            nrhs,
            used_metal: false,
            precision,
        })
    }

    /// Factor and solve `batch_size` complex sparse systems with `nrhs` right-hand sides per
    /// system using double-buffered ping-pong [`MetalFlight`] CPU↔GPU pipelining.
    ///
    /// Splits `batch_size` into chunks of up to `chunk_size` lanes across two disjoint
    /// Unified-Memory GPU slot sets (`slot 0` and `slot 1`) so asynchronous GPU `Complex32` or
    /// `DoubleSingleComplex` refactorization and triangular solve of chunk `k + 1` executes
    /// concurrently in flight while the CPU performs extended-precision `Complex<f64>` residual
    /// computation and iterative refinement polish on chunk `k`. Falls back seamlessly to CPU
    /// `Complex<f64>` execution when Metal is unavailable or disabled
    /// (`CAULDRUN_DISABLE_METAL=1`), reporting `used_gpu == false`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `chunk_size == 0` or `min_pivot` is negative or
    /// non-finite, [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `ok_lanes.len() < batch_size`,
    /// `slots_re`/`slots_im` is shorter than `tape.num_slots() * stride`, or
    /// `rhs_batch.len() != batch_size * nrhs * tape.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pipelined_complex64(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, SolveError> {
        if chunk_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "chunk_size",
                requirement: ">= 1",
            });
        }

        self.validate_multi_rhs_host_args(
            slots_re.len().min(slots_im.len()),
            rhs_batch.len(),
            batch_size,
            stride,
            nrhs,
            min_pivot,
            ok_lanes.len(),
        )?;

        let n = self.tape.nrows();

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedPipelinedReport {
                chunks_executed: 0,
                gpu_flights_submitted: 0,
                overlapped_chunks: 0,
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs,
                max_backward_error: 0.0,
                total_singular_lanes: 0,
                used_gpu: false,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_pipelined_complex64(
                arena,
                slots_re,
                slots_im,
                rhs_batch,
                batch_size,
                stride,
                nrhs,
                chunk_size,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            )
        {
            return Ok(report);
        }

        let num_chunks = batch_size.div_ceil(chunk_size);
        let (stable_lanes, refined_lanes, max_backward_error) = self
            .cpu_solve_batch_multi_rhs_complex(
                slots_re, slots_im, rhs_batch, batch_size, stride, nrhs, min_pivot, ok_lanes,
            );

        Ok(BatchedTapedPipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted: 0,
            overlapped_chunks: 0,
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            nrhs,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: false,
        })
    }

    /// Factor and solve `batch_size` complex sparse systems in pivoted planar-SoA `f64` host
    /// slices (`slots_re/im[slot * stride + lane]`, `rhs_re/im[piv_row * stride + lane]`), running
    /// on Metal GPU in `Complex32` or ~`48`-bit `DoubleSingleComplex` with CPU `Complex<f64>`
    /// iterative refinement polish and transparent CPU fallback.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on size overflow, or [`SolveError::DimensionMismatch`] if
    /// `stride < batch_size`, `ok_lanes.len() < batch_size`, `slots_re`/`slots_im` is shorter than
    /// `tape.num_slots() * stride`, or `rhs_re`/`rhs_im` is shorter than `tape.nrows() * stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_complex_f64(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, SolveError> {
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
        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }

        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let total_slots = num_slots
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;
        let total_rhs = n.checked_mul(stride).ok_or(SolveError::OutOfRange)?;

        if slots_re.len() < total_slots || slots_im.len() < total_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (total_slots, 1),
                actual: (slots_re.len().min(slots_im.len()), 1),
            });
        }
        if rhs_re.len() < total_rhs || rhs_im.len() < total_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (total_rhs, 1),
                actual: (rhs_re.len().min(rhs_im.len()), 1),
            });
        }

        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(BatchedTapedComplexReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                nrhs: 1,
                used_metal: false,
                precision,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_host_pivoted_complex(
                arena,
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                batch_size,
                stride,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            )
        {
            return Ok(report);
        }

        let stable_lanes = self.tape.factor_and_solve_pivoted_soa_complex(
            slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
        )?;

        Ok(BatchedTapedComplexReport {
            stable_lanes,
            refined_lanes: 0,
            fallback_lanes: stable_lanes,
            nrhs: 1,
            used_metal: false,
            precision,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_multi_rhs_host_args(
        &self,
        slots_len: usize,
        rhs_len: usize,
        batch_size: usize,
        stride: usize,
        nrhs: usize,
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

        let total_slots = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;
        if slots_len < total_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (total_slots, 1),
                actual: (slots_len, 1),
            });
        }

        let expected_rhs = batch_size
            .checked_mul(nrhs)
            .and_then(|v| v.checked_mul(self.tape.nrows()))
            .ok_or(SolveError::OutOfRange)?;
        if rhs_len != expected_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (expected_rhs, 1),
                actual: (rhs_len, 1),
            });
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_multi_rhs_real(
        &self,
        arena: &SharedMetalArena,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedMultiRhsReport, MetalError> {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let gpu_stride = batch_size.next_multiple_of(32);
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedTapedPrecision::Fp32 => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_buf = arena.lease::<f32>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<f32>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row = &slots[s * stride..s * stride + batch_size];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + batch_size];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }
                }

                if nr > 0 {
                    let dst = r_buf.as_mut_slice::<f32>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                dst[(col * n + piv_r) * gpu_stride + lane] =
                                    col_b[orig_r as usize] as f32;
                            }
                        }
                    }
                }

                self.dispatch_buffers_f32(
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    nrhs,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<f32>(total_slots);
                let r_soa = if nr > 0 {
                    r_buf.as_slice::<f32>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(r_soa[(col * n + r) * gpu_stride + lane]);
                            }
                        },
                        |lane, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(s_soa[s * gpu_stride + lane]);
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedMultiRhsReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs,
                    used_metal: true,
                    precision,
                })
            }
            BatchedTapedPrecision::DoubleSingle => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_hi = arena.lease::<f32>(total_slots.max(1))?;
                let mut s_lo = arena.lease::<f32>(total_slots.max(1))?;
                let mut r_hi = arena.lease::<f32>(total_rhs.max(1))?;
                let mut r_lo = arena.lease::<f32>(total_rhs.max(1))?;

                {
                    let d_hi = s_hi.as_mut_slice::<f32>(total_slots);
                    let d_lo = s_lo.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row = &slots[s * stride..s * stride + batch_size];
                        let hi_row = &mut d_hi[s * gpu_stride..s * gpu_stride + batch_size];
                        let lo_row = &mut d_lo[s * gpu_stride..s * gpu_stride + batch_size];
                        for lane in 0..batch_size {
                            let [h, l] = f64_to_ds(src_row[lane]);
                            hi_row[lane] = h;
                            lo_row[lane] = l;
                        }
                    }
                }

                if nr > 0 {
                    let d_hi = r_hi.as_mut_slice::<f32>(total_rhs);
                    let d_lo = r_lo.as_mut_slice::<f32>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                let idx = (col * n + piv_r) * gpu_stride + lane;
                                let [h, l] = f64_to_ds(col_b[orig_r as usize]);
                                d_hi[idx] = h;
                                d_lo[idx] = l;
                            }
                        }
                    }
                }

                self.dispatch_buffers_ds(
                    &s_hi,
                    &s_lo,
                    &r_hi,
                    &r_lo,
                    &mut status_buf,
                    nrhs,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_hi_s = s_hi.as_slice::<f32>(total_slots);
                let s_lo_s = s_lo.as_slice::<f32>(total_slots);
                let r_hi_s = if nr > 0 {
                    r_hi.as_slice::<f32>(total_rhs)
                } else {
                    &[]
                };
                let r_lo_s = if nr > 0 {
                    r_lo.as_slice::<f32>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                let idx = (col * n + r) * gpu_stride + lane;
                                *d = ds_to_f64([r_hi_s[idx], r_lo_s[idx]]);
                            }
                        },
                        |lane, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                let idx = s * gpu_stride + lane;
                                *d = ds_to_f64([s_hi_s[idx], s_lo_s[idx]]);
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedMultiRhsReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs,
                    used_metal: true,
                    precision,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_f32_async<'a>(
        &'a self,
        slots_hi: &'a SharedMetalBuffer,
        rhs_hi: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
            0
        } else {
            self.tape
                .nrows()
                .checked_mul(nrhs)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| MetalError::InvalidArgument {
                    message: "rhs buffer size overflow".into(),
                })?
        };
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if slots_hi.logical_bytes() < need_slots_bytes
            || rhs_hi.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required SoA batch dimensions".into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            nrhs: nrhs as u32,
        };
        let tg = gpu.pipes.f32_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots_hi),
            MetalBufferBinding::new(9, rhs_hi),
            MetalBufferBinding::new(10, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(11, &params)];

        // SAFETY: Uploaded tape bytecode buffers are read-only and verified in-bounds by
        // `BatchRefactorTape`. Working buffers were capacity-validated above, and the caller
        // owns this ping-pong slot exclusively and waits for the returned `MetalFlight<'a>` before
        // reading or reusing the slot.
        unsafe {
            gpu.ctx
                .dispatch_1d_async(&gpu.pipes.f32_pipe, &buffers, &bytes, batch_size, tg)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_ds_async<'a>(
        &'a self,
        slots_hi: &'a SharedMetalBuffer,
        slots_lo: &'a SharedMetalBuffer,
        rhs_hi: &'a SharedMetalBuffer,
        rhs_lo: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
            0
        } else {
            self.tape
                .nrows()
                .checked_mul(nrhs)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| MetalError::InvalidArgument {
                    message: "rhs buffer size overflow".into(),
                })?
        };
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if slots_hi.logical_bytes() < need_slots_bytes
            || slots_lo.logical_bytes() < need_slots_bytes
            || rhs_hi.logical_bytes() < need_rhs_bytes
            || rhs_lo.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required SoA batch dimensions".into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            nrhs: nrhs as u32,
        };
        let tg = gpu.pipes.ds_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots_hi),
            MetalBufferBinding::new(9, slots_lo),
            MetalBufferBinding::new(10, rhs_hi),
            MetalBufferBinding::new(11, rhs_lo),
            MetalBufferBinding::new(12, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(13, &params)];

        // SAFETY: Uploaded tape bytecode buffers are read-only and verified in-bounds by
        // `BatchRefactorTape`. Working buffers were capacity-validated above, and the caller
        // owns this ping-pong slot exclusively and waits for the returned `MetalFlight<'a>` before
        // reading or reusing the slot.
        unsafe {
            gpu.ctx
                .dispatch_1d_async(&gpu.pipes.ds_pipe, &buffers, &bytes, batch_size, tg)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_buffers_complex_async<'a>(
        &'a self,
        pipe: &'static MetalPipeline,
        elem_size: usize,
        slots: &'a SharedMetalBuffer,
        rhs: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_gpu_batch_args(&self.tape, nrhs, batch_size, stride, min_pivot)?;

        let need_slots_bytes = self
            .tape
            .num_slots()
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(elem_size))
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "complex slots buffer size overflow".into(),
            })?;
        let need_rhs_bytes = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
            0
        } else {
            self.tape
                .nrows()
                .checked_mul(nrhs)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_mul(elem_size))
                .ok_or_else(|| MetalError::InvalidArgument {
                    message: "complex rhs buffer size overflow".into(),
                })?
        };
        let need_status_bytes = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if slots.logical_bytes() < need_slots_bytes
            || rhs.logical_bytes() < need_rhs_bytes
            || status_out.logical_bytes() < need_status_bytes
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required complex SoA batch dimensions"
                    .into(),
            });
        }

        let params = BatchedLuParams {
            n: self.tape.nrows() as u32,
            num_slots: self.tape.num_slots() as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            num_fwd_ops: self.tape.fwd_ops().len() as u32,
            min_pivot_f32: min_pivot,
            mode,
            nrhs: nrhs as u32,
        };
        let tg = pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, &gpu.diag_slots),
            MetalBufferBinding::new(1, &gpu.div_ptr),
            MetalBufferBinding::new(2, &gpu.div_ops),
            MetalBufferBinding::new(3, &gpu.fma_ptr),
            MetalBufferBinding::new(4, &gpu.fma_ops),
            MetalBufferBinding::new(5, &gpu.fwd_ops),
            MetalBufferBinding::new(6, &gpu.back_ptr),
            MetalBufferBinding::new(7, &gpu.back_ops),
            MetalBufferBinding::new(8, slots),
            MetalBufferBinding::new(9, rhs),
            MetalBufferBinding::new(10, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(11, &params)];

        // SAFETY: Uploaded tape bytecode buffers are read-only and verified in-bounds by
        // `BatchRefactorTape`. Working buffers were capacity-validated above, and the caller
        // owns this ping-pong slot exclusively and waits for the returned `MetalFlight<'a>` before
        // reading or reusing the slot.
        unsafe {
            gpu.ctx
                .dispatch_1d_async(pipe, &buffers, &bytes, batch_size, tg)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pipelined_real64(
        &self,
        arena: &SharedMetalArena,
        slots: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, MetalError> {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let num_chunks = batch_size.div_ceil(chunk_size);
        let max_chunk = chunk_size.min(batch_size);
        let gpu_stride = max_chunk.next_multiple_of(32);
        let nr = n * nrhs;
        let total_slots = num_slots * gpu_stride;
        let total_rhs = nr * gpu_stride;
        let row_perm = self.tape.row_perm();
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        let chunk_range = |c: usize| -> (usize, usize) {
            let start = c * chunk_size;
            let len = (batch_size - start).min(chunk_size);
            (start, len)
        };

        let mut gpu_flights_submitted = 0usize;
        let mut overlapped_chunks = 0usize;
        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_backward_error = 0.0_f64;

        match precision {
            BatchedTapedPrecision::Fp32 => {
                let alloc_slot = || -> Result<TapedF32Slot<'_>, MetalError> {
                    Ok(TapedF32Slot {
                        slots: arena.lease::<f32>(total_slots.max(1))?,
                        rhs: arena.lease::<f32>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_f32 = |slot: &mut TapedF32Slot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[f64]| {
                    let dst = slot.slots.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row =
                            &slots[s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + chunk_len];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }

                    if nr > 0 {
                        let dst = slot.rhs.as_mut_slice::<f32>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    dst[(col * n + piv_r) * gpu_stride + local] =
                                        col_b[orig_r as usize] as f32;
                                }
                            }
                        }
                    }
                };

                let mut refine_f32 = |slot: &TapedF32Slot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [f64],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_soa = slot.slots.as_slice::<f32>(total_slots);
                    let r_soa = if nr > 0 {
                        slot.rhs.as_slice::<f32>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(r_soa[(col * n + r) * gpu_stride + local]);
                            }
                        },
                        |local, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(s_soa[s * gpu_stride + local]);
                            }
                        },
                        ok_mut,
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_f32(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_f32_async(
                    &slot0.slots,
                    &slot0.rhs,
                    &slot0.status,
                    nrhs,
                    len0,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_f32(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_f32_async(
                            &slot1.slots,
                            &slot1.rhs,
                            &slot1.status,
                            nrhs,
                            next_len,
                            gpu_stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_f32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_f32(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_f32_async(
                                &slot0.slots,
                                &slot0.rhs,
                                &slot0.status,
                                nrhs,
                                nn_len,
                                gpu_stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_f32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_f32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_f32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        break;
                    }
                }
            }
            BatchedTapedPrecision::DoubleSingle => {
                let alloc_slot = || -> Result<TapedDsSlot<'_>, MetalError> {
                    Ok(TapedDsSlot {
                        slots_hi: arena.lease::<f32>(total_slots.max(1))?,
                        slots_lo: arena.lease::<f32>(total_slots.max(1))?,
                        rhs_hi: arena.lease::<f32>(total_rhs.max(1))?,
                        rhs_lo: arena.lease::<f32>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_ds = |slot: &mut TapedDsSlot<'_>,
                               chunk_start: usize,
                               chunk_len: usize,
                               rhs_cur: &[f64]| {
                    let d_hi = slot.slots_hi.as_mut_slice::<f32>(total_slots);
                    let d_lo = slot.slots_lo.as_mut_slice::<f32>(total_slots);
                    for s in 0..num_slots {
                        let src_row =
                            &slots[s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let hi_row = &mut d_hi[s * gpu_stride..s * gpu_stride + chunk_len];
                        let lo_row = &mut d_lo[s * gpu_stride..s * gpu_stride + chunk_len];
                        for local in 0..chunk_len {
                            let [h, l] = f64_to_ds(src_row[local]);
                            hi_row[local] = h;
                            lo_row[local] = l;
                        }
                    }

                    if nr > 0 {
                        let d_hi = slot.rhs_hi.as_mut_slice::<f32>(total_rhs);
                        let d_lo = slot.rhs_lo.as_mut_slice::<f32>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    let idx = (col * n + piv_r) * gpu_stride + local;
                                    let [h, l] = f64_to_ds(col_b[orig_r as usize]);
                                    d_hi[idx] = h;
                                    d_lo[idx] = l;
                                }
                            }
                        }
                    }
                };

                let mut refine_ds = |slot: &TapedDsSlot<'_>,
                                     chunk_start: usize,
                                     chunk_len: usize,
                                     rhs_mut: &mut [f64],
                                     ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_hi_s = slot.slots_hi.as_slice::<f32>(total_slots);
                    let s_lo_s = slot.slots_lo.as_slice::<f32>(total_slots);
                    let r_hi_s = if nr > 0 {
                        slot.rhs_hi.as_slice::<f32>(total_rhs)
                    } else {
                        &[]
                    };
                    let r_lo_s = if nr > 0 {
                        slot.rhs_lo.as_slice::<f32>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_real_range(
                        slots,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                let idx = (col * n + r) * gpu_stride + local;
                                *d = ds_to_f64([r_hi_s[idx], r_lo_s[idx]]);
                            }
                        },
                        |local, dst| {
                            for (s, d) in dst.iter_mut().enumerate() {
                                let idx = s * gpu_stride + local;
                                *d = ds_to_f64([s_hi_s[idx], s_lo_s[idx]]);
                            }
                        },
                        ok_mut,
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_ds(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_ds_async(
                    &slot0.slots_hi,
                    &slot0.slots_lo,
                    &slot0.rhs_hi,
                    &slot0.rhs_lo,
                    &slot0.status,
                    nrhs,
                    len0,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_ds(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_ds_async(
                            &slot1.slots_hi,
                            &slot1.slots_lo,
                            &slot1.rhs_hi,
                            &slot1.rhs_lo,
                            &slot1.status,
                            nrhs,
                            next_len,
                            gpu_stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_ds(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_ds(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_ds_async(
                                &slot0.slots_hi,
                                &slot0.slots_lo,
                                &slot0.rhs_hi,
                                &slot0.rhs_lo,
                                &slot0.status,
                                nrhs,
                                nn_len,
                                gpu_stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_ds(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_ds(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_ds(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        break;
                    }
                }
            }
        }

        Ok(BatchedTapedPipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted,
            overlapped_chunks,
            stable_lanes,
            refined_lanes,
            fallback_lanes,
            nrhs,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pipelined_complex64(
        &self,
        arena: &SharedMetalArena,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        chunk_size: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedPipelinedReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let num_chunks = batch_size.div_ceil(chunk_size);
        let max_chunk = chunk_size.min(batch_size);
        let gpu_stride = max_chunk.next_multiple_of(32);
        let nr = n * nrhs;
        let total_slots = num_slots * gpu_stride;
        let total_rhs = nr * gpu_stride;
        let row_perm = self.tape.row_perm();
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        let chunk_range = |c: usize| -> (usize, usize) {
            let start = c * chunk_size;
            let len = (batch_size - start).min(chunk_size);
            (start, len)
        };

        let mut gpu_flights_submitted = 0usize;
        let mut overlapped_chunks = 0usize;
        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_backward_error = 0.0_f64;

        match precision {
            BatchedTapedComplexPrecision::Complex32 => {
                let pipe: &'static MetalPipeline = &gpu.pipes.c32_pipe;
                let elem_size = std::mem::size_of::<Complex32Pod>();

                let alloc_slot = || -> Result<TapedComplexSlot<'_>, MetalError> {
                    Ok(TapedComplexSlot {
                        slots: arena.lease::<Complex32Pod>(total_slots.max(1))?,
                        rhs: arena.lease::<Complex32Pod>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_c32 = |slot: &mut TapedComplexSlot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[Complex<f64>]| {
                    let dst = slot.slots.as_mut_slice::<Complex32Pod>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let im_row = &slots_im
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + chunk_len];
                        for local in 0..chunk_len {
                            dst_row[local] =
                                Complex32Pod::new(re_row[local] as f32, im_row[local] as f32);
                        }
                    }

                    if nr > 0 {
                        let dst = slot.rhs.as_mut_slice::<Complex32Pod>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    dst[(col * n + piv_r) * gpu_stride + local] =
                                        Complex32Pod::from_complex64(col_b[orig_r as usize]);
                                }
                            }
                        }
                    }
                };

                let mut refine_c32 = |slot: &TapedComplexSlot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [Complex<f64>],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_soa = slot.slots.as_slice::<Complex32Pod>(total_slots);
                    let r_soa = if nr > 0 {
                        slot.rhs.as_slice::<Complex32Pod>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + local].to_complex64();
                            }
                        },
                        |local, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + local].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_mut,
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_c32(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_complex_async(
                    pipe,
                    elem_size,
                    &slot0.slots,
                    &slot0.rhs,
                    &slot0.status,
                    nrhs,
                    len0,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_c32(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_complex_async(
                            pipe,
                            elem_size,
                            &slot1.slots,
                            &slot1.rhs,
                            &slot1.status,
                            nrhs,
                            next_len,
                            gpu_stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_c32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_c32(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_complex_async(
                                pipe,
                                elem_size,
                                &slot0.slots,
                                &slot0.rhs,
                                &slot0.status,
                                nrhs,
                                nn_len,
                                gpu_stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_c32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_c32(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_c32(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        break;
                    }
                }
            }
            BatchedTapedComplexPrecision::DoubleSingleComplex => {
                let pipe: &'static MetalPipeline = &gpu.pipes.dsc_pipe;
                let elem_size = std::mem::size_of::<DsComplex2>();

                let alloc_slot = || -> Result<TapedComplexSlot<'_>, MetalError> {
                    Ok(TapedComplexSlot {
                        slots: arena.lease::<DsComplex2>(total_slots.max(1))?,
                        rhs: arena.lease::<DsComplex2>(total_rhs.max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_dsc = |slot: &mut TapedComplexSlot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[Complex<f64>]| {
                    let dst = slot.slots.as_mut_slice::<DsComplex2>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let im_row = &slots_im
                            [s * stride + chunk_start..s * stride + chunk_start + chunk_len];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + chunk_len];
                        for local in 0..chunk_len {
                            dst_row[local] =
                                DsComplex2::new(f64_to_ds(re_row[local]), f64_to_ds(im_row[local]));
                        }
                    }

                    if nr > 0 {
                        let dst = slot.rhs.as_mut_slice::<DsComplex2>(total_rhs);
                        for local in 0..chunk_len {
                            let lane = chunk_start + local;
                            let lane_b = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for col in 0..nrhs {
                                let col_b = &lane_b[col * n..(col + 1) * n];
                                for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                    dst[(col * n + piv_r) * gpu_stride + local] =
                                        DsComplex2::from_complex64(col_b[orig_r as usize]);
                                }
                            }
                        }
                    }
                };

                let mut refine_dsc = |slot: &TapedComplexSlot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [Complex<f64>],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let s_soa = slot.slots.as_slice::<DsComplex2>(total_slots);
                    let r_soa = if nr > 0 {
                        slot.rhs.as_slice::<DsComplex2>(total_rhs)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = self.polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_mut,
                        chunk_start,
                        chunk_len,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |local, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + local].to_complex64();
                            }
                        },
                        |local, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + local].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_mut,
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_dsc(&mut slot0, start0, len0, rhs_batch);
                let mut flight0 = self.dispatch_buffers_complex_async(
                    pipe,
                    elem_size,
                    &slot0.slots,
                    &slot0.rhs,
                    &slot0.status,
                    nrhs,
                    len0,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_dsc(&mut slot1, next_start, next_len, rhs_batch);
                        let flight1 = self.dispatch_buffers_complex_async(
                            pipe,
                            elem_size,
                            &slot1.slots,
                            &slot1.rhs,
                            &slot1.status,
                            nrhs,
                            next_len,
                            gpu_stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_dsc(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_dsc(&mut slot0, nn_start, nn_len, rhs_batch);
                            flight0 = self.dispatch_buffers_complex_async(
                                pipe,
                                elem_size,
                                &slot0.slots,
                                &slot0.rhs,
                                &slot0.status,
                                nrhs,
                                nn_len,
                                gpu_stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_dsc(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_dsc(&slot1, next_start, next_len, rhs_batch, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_dsc(&slot0, cur_start, cur_len, rhs_batch, ok_lanes);
                        break;
                    }
                }
            }
        }

        Ok(BatchedTapedPipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted,
            overlapped_chunks,
            stable_lanes,
            refined_lanes,
            fallback_lanes,
            nrhs,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn polish_and_finalize_multi_rhs_real_range(
        &self,
        slots_orig: &[f64],
        rhs_batch: &mut [f64],
        lane_offset: usize,
        chunk_len: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        status: &[u32],
        read_rhs: impl Fn(usize, usize, &mut [f64]),
        read_lu: impl Fn(usize, &mut [f64]),
        ok_lanes: &mut [bool],
    ) -> (usize, usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        let mut lu_lane = vec![0.0_f64; num_slots];
        let mut z_lane = vec![0.0_f64; nr];
        let mut b_piv = vec![0.0_f64; n];
        let mut r_vec = vec![0.0_f64; n];
        let mut dx_vec = vec![0.0_f64; n];
        let mut z_cand = vec![0.0_f64; n];
        let mut r_cand = vec![0.0_f64; n];

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = lane_offset + local;
            let ok_slot = &mut ok_lanes[lane];

            if st == 1 {
                if nrhs == 0 {
                    *ok_slot = true;
                    stable_lanes += 1;
                    continue;
                }

                let m_inf = self.taped_real_norm_inf(slots_orig, stride, lane);
                let mut lu_loaded = false;
                let mut lane_refined = false;
                let mut lane_ok = true;
                let mut lane_berr = 0.0_f64;

                for col in 0..nrhs {
                    let col_b = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        b_piv[piv_r] = col_b[orig_r as usize];
                    }

                    let z = &mut z_lane[col * n..(col + 1) * n];
                    read_rhs(local, col, z);

                    if !z.iter().all(|v| v.is_finite()) {
                        lane_ok = false;
                        break;
                    }

                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_real_residual(
                        slots_orig, stride, lane, m_inf, &b_piv, z, &mut r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                        break;
                    }

                    if berr > TAPED_IR_TARGET_BERR || rel_res > TAPED_IR_TARGET_REL {
                        if !lu_loaded {
                            read_lu(local, &mut lu_lane);
                            lu_loaded = true;
                        }

                        for iter in 0..TAPED_IR_MAX_ITERS {
                            dx_vec.copy_from_slice(&r_vec);
                            if !self
                                .tape
                                .solve_pivoted_single(&lu_lane, &mut dx_vec, min_pivot)
                                .unwrap_or(false)
                            {
                                break;
                            }

                            let mut finite = true;
                            for i in 0..n {
                                let v = z[i] + dx_vec[i];
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                z_cand[i] = v;
                            }
                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new, rel_res_new) = self
                                .compute_taped_real_residual(
                                    slots_orig,
                                    stride,
                                    lane,
                                    m_inf,
                                    &b_piv,
                                    &z_cand,
                                    &mut r_cand,
                                );
                            if r_inf_new < r_inf && berr_new.is_finite() {
                                let prev_r_inf = r_inf;
                                z.copy_from_slice(&z_cand);
                                r_vec.copy_from_slice(&r_cand);
                                r_inf = r_inf_new;
                                berr = berr_new;
                                rel_res = rel_res_new;
                                lane_refined = true;

                                if berr <= TAPED_IR_TARGET_BERR && rel_res <= TAPED_IR_TARGET_REL {
                                    break;
                                }
                                if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }

                    if berr > TAPED_FALLBACK_BERR_TOL {
                        lane_ok = false;
                        break;
                    }

                    if berr > lane_berr {
                        lane_berr = berr;
                    }
                }

                if lane_ok {
                    *ok_slot = true;
                    stable_lanes += 1;
                    if lane_refined {
                        refined_lanes += 1;
                    }
                    if lane_berr > max_berr {
                        max_berr = lane_berr;
                    }
                    let dst_lane = &mut rhs_batch[lane * nr..(lane + 1) * nr];
                    for col in 0..nrhs {
                        let z = &z_lane[col * n..(col + 1) * n];
                        let dst_col = &mut dst_lane[col * n..(col + 1) * n];
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            dst_col[orig_c as usize] = z[piv_c];
                        }
                    }
                    continue;
                }
            }

            let (cpu_ok, cpu_refined, cpu_berr) = self.cpu_solve_lane_multi_rhs_real(
                slots_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_lane,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_vec,
                &mut z_cand,
                &mut r_cand,
            );

            *ok_slot = cpu_ok;
            if cpu_ok {
                stable_lanes += 1;
                fallback_lanes += 1;
                if cpu_refined {
                    refined_lanes += 1;
                }
                if cpu_berr > max_berr {
                    max_berr = cpu_berr;
                }
            }
        }

        (stable_lanes, refined_lanes, fallback_lanes, max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_solve_lane_multi_rhs_real(
        &self,
        slots_orig: &[f64],
        stride: usize,
        lane: usize,
        nrhs: usize,
        lane_rhs: &mut [f64],
        min_pivot: f64,
        lu_lane: &mut [f64],
        z_lane: &mut [f64],
        b_piv: &mut [f64],
        r_vec: &mut [f64],
        dx_vec: &mut [f64],
        z_cand: &mut [f64],
        r_cand: &mut [f64],
    ) -> (bool, bool, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        for (s, dst) in lu_lane.iter_mut().enumerate().take(num_slots) {
            *dst = slots_orig[s * stride + lane];
        }

        if !self.tape.factor_single(lu_lane, min_pivot).unwrap_or(false) {
            return (false, false, 0.0);
        }

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        let m_inf = self.taped_real_norm_inf(slots_orig, stride, lane);
        let mut refined = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let col_b = &lane_rhs[col * n..(col + 1) * n];
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                b_piv[piv_r] = col_b[orig_r as usize];
            }

            let z = &mut z_lane[col * n..(col + 1) * n];
            z.copy_from_slice(b_piv);

            if !self
                .tape
                .solve_pivoted_single(lu_lane, z, min_pivot)
                .unwrap_or(false)
            {
                return (false, false, 0.0);
            }

            let (mut r_inf, mut berr, mut rel_res) =
                self.compute_taped_real_residual(slots_orig, stride, lane, m_inf, b_piv, z, r_vec);
            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, 0.0);
            }

            if berr > TAPED_IR_TARGET_BERR || rel_res > TAPED_IR_TARGET_REL {
                for iter in 0..TAPED_IR_MAX_ITERS {
                    dx_vec.copy_from_slice(r_vec);
                    if !self
                        .tape
                        .solve_pivoted_single(lu_lane, dx_vec, min_pivot)
                        .unwrap_or(false)
                    {
                        break;
                    }

                    let mut finite = true;
                    for i in 0..n {
                        let v = z[i] + dx_vec[i];
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        z_cand[i] = v;
                    }
                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new, rel_res_new) = self.compute_taped_real_residual(
                        slots_orig, stride, lane, m_inf, b_piv, z_cand, r_cand,
                    );
                    if r_inf_new < r_inf && berr_new.is_finite() {
                        let prev_r_inf = r_inf;
                        z.copy_from_slice(z_cand);
                        r_vec.copy_from_slice(r_cand);
                        r_inf = r_inf_new;
                        berr = berr_new;
                        rel_res = rel_res_new;
                        refined = true;

                        if berr <= TAPED_IR_TARGET_BERR && rel_res <= TAPED_IR_TARGET_REL {
                            break;
                        }
                        if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            if berr > lane_max_berr {
                lane_max_berr = berr;
            }
        }

        for col in 0..nrhs {
            let z = &z_lane[col * n..(col + 1) * n];
            let dst_col = &mut lane_rhs[col * n..(col + 1) * n];
            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                dst_col[orig_c as usize] = z[piv_c];
            }
        }

        (true, refined, lane_max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_solve_batch_multi_rhs_real(
        &self,
        slots_orig: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> (usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;

        let mut lu_lane = vec![0.0_f64; num_slots];
        let mut z_lane = vec![0.0_f64; nr];
        let mut b_piv = vec![0.0_f64; n];
        let mut r_vec = vec![0.0_f64; n];
        let mut dx_vec = vec![0.0_f64; n];
        let mut z_cand = vec![0.0_f64; n];
        let mut r_cand = vec![0.0_f64; n];

        let mut stable = 0usize;
        let mut refined = 0usize;
        let mut max_berr = 0.0_f64;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let (ok, lane_refined, lane_berr) = self.cpu_solve_lane_multi_rhs_real(
                slots_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_lane,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_vec,
                &mut z_cand,
                &mut r_cand,
            );

            *ok_slot = ok;
            if ok {
                stable += 1;
                if lane_refined {
                    refined += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            }
        }

        (stable, refined, max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_multi_rhs_complex(
        &self,
        arena: &SharedMetalArena,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let gpu_stride = batch_size.next_multiple_of(32);
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedTapedComplexPrecision::Complex32 => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_buf = arena.lease::<Complex32Pod>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<Complex32Pod>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<Complex32Pod>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re[s * stride..s * stride + batch_size];
                        let im_row = &slots_im[s * stride..s * stride + batch_size];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + batch_size];
                        for lane in 0..batch_size {
                            dst_row[lane] =
                                Complex32Pod::new(re_row[lane] as f32, im_row[lane] as f32);
                        }
                    }
                }

                if nr > 0 {
                    let dst = r_buf.as_mut_slice::<Complex32Pod>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                dst[(col * n + piv_r) * gpu_stride + lane] =
                                    Complex32Pod::from_complex64(col_b[orig_r as usize]);
                            }
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.c32_pipe,
                    std::mem::size_of::<Complex32Pod>(),
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    nrhs,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<Complex32Pod>(total_slots);
                let r_soa = if nr > 0 {
                    r_buf.as_slice::<Complex32Pod>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs,
                    used_metal: true,
                    precision,
                })
            }
            BatchedTapedComplexPrecision::DoubleSingleComplex => {
                let total_slots = num_slots * gpu_stride;
                let total_rhs = nr * gpu_stride;
                let mut s_buf = arena.lease::<DsComplex2>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<DsComplex2>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<DsComplex2>(total_slots);
                    for s in 0..num_slots {
                        let re_row = &slots_re[s * stride..s * stride + batch_size];
                        let im_row = &slots_im[s * stride..s * stride + batch_size];
                        let dst_row = &mut dst[s * gpu_stride..s * gpu_stride + batch_size];
                        for lane in 0..batch_size {
                            dst_row[lane] =
                                DsComplex2::new(f64_to_ds(re_row[lane]), f64_to_ds(im_row[lane]));
                        }
                    }
                }

                if nr > 0 {
                    let dst = r_buf.as_mut_slice::<DsComplex2>(total_rhs);
                    for lane in 0..batch_size {
                        let lane_b = &rhs_batch[lane * nr..(lane + 1) * nr];
                        for col in 0..nrhs {
                            let col_b = &lane_b[col * n..(col + 1) * n];
                            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                                dst[(col * n + piv_r) * gpu_stride + lane] =
                                    DsComplex2::from_complex64(col_b[orig_r as usize]);
                            }
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.dsc_pipe,
                    std::mem::size_of::<DsComplex2>(),
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    nrhs,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<DsComplex2>(total_slots);
                let r_soa = if nr > 0 {
                    r_buf.as_slice::<DsComplex2>(total_rhs)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) = self
                    .polish_and_finalize_multi_rhs_complex_range(
                        slots_re,
                        slots_im,
                        rhs_batch,
                        0,
                        batch_size,
                        stride,
                        nrhs,
                        min_pivot,
                        status,
                        |lane, col, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[(col * n + r) * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs,
                    used_metal: true,
                    precision,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn polish_and_finalize_multi_rhs_complex_range(
        &self,
        slots_re_orig: &[f64],
        slots_im_orig: &[f64],
        rhs_batch: &mut [Complex<f64>],
        lane_offset: usize,
        chunk_len: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        status: &[u32],
        read_rhs: impl Fn(usize, usize, &mut [Complex<f64>]),
        read_lu: impl Fn(usize, &mut [f64], &mut [f64]),
        ok_lanes: &mut [bool],
    ) -> (usize, usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        let mut lu_re = vec![0.0_f64; num_slots];
        let mut lu_im = vec![0.0_f64; num_slots];
        let mut z_lane = vec![Complex::<f64>::ZERO; nr];
        let mut b_piv = vec![Complex::<f64>::ZERO; n];
        let mut r_vec = vec![Complex::<f64>::ZERO; n];
        let mut dx_re = vec![0.0_f64; n];
        let mut dx_im = vec![0.0_f64; n];
        let mut z_cand = vec![Complex::<f64>::ZERO; n];
        let mut r_cand = vec![Complex::<f64>::ZERO; n];

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = lane_offset + local;
            let ok_slot = &mut ok_lanes[lane];

            if st == 1 {
                if nrhs == 0 {
                    *ok_slot = true;
                    stable_lanes += 1;
                    continue;
                }

                let m_inf = self.taped_complex_norm_inf(slots_re_orig, slots_im_orig, stride, lane);
                let mut lu_loaded = false;
                let mut lane_refined = false;
                let mut lane_ok = true;
                let mut lane_berr = 0.0_f64;

                for col in 0..nrhs {
                    let col_b = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        b_piv[piv_r] = col_b[orig_r as usize];
                    }

                    let z = &mut z_lane[col * n..(col + 1) * n];
                    read_rhs(local, col, z);

                    if !z.iter().all(Complex::is_finite) {
                        lane_ok = false;
                        break;
                    }

                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                        slots_re_orig,
                        slots_im_orig,
                        stride,
                        lane,
                        m_inf,
                        &b_piv,
                        z,
                        &mut r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                        break;
                    }

                    if berr > TAPED_IR_TARGET_BERR || rel_res > TAPED_IR_TARGET_REL {
                        if !lu_loaded {
                            read_lu(local, &mut lu_re, &mut lu_im);
                            lu_loaded = true;
                        }

                        for iter in 0..TAPED_IR_MAX_ITERS {
                            for i in 0..n {
                                dx_re[i] = r_vec[i].re;
                                dx_im[i] = r_vec[i].im;
                            }
                            let mut solve_ok = [false; 1];
                            let ok_cnt = self
                                .tape
                                .solve_pivoted_soa_complex(
                                    &lu_re,
                                    &lu_im,
                                    &mut dx_re,
                                    &mut dx_im,
                                    1,
                                    1,
                                    min_pivot,
                                    &mut solve_ok,
                                )
                                .unwrap_or(0);
                            if ok_cnt != 1 || !solve_ok[0] {
                                break;
                            }

                            let mut finite = true;
                            for i in 0..n {
                                let v = Complex::new(z[i].re + dx_re[i], z[i].im + dx_im[i]);
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                z_cand[i] = v;
                            }
                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new, rel_res_new) = self
                                .compute_taped_complex_residual(
                                    slots_re_orig,
                                    slots_im_orig,
                                    stride,
                                    lane,
                                    m_inf,
                                    &b_piv,
                                    &z_cand,
                                    &mut r_cand,
                                );
                            if r_inf_new < r_inf && berr_new.is_finite() {
                                let prev_r_inf = r_inf;
                                z.copy_from_slice(&z_cand);
                                r_vec.copy_from_slice(&r_cand);
                                r_inf = r_inf_new;
                                berr = berr_new;
                                rel_res = rel_res_new;
                                lane_refined = true;

                                if berr <= TAPED_IR_TARGET_BERR && rel_res <= TAPED_IR_TARGET_REL {
                                    break;
                                }
                                if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }

                    if berr > TAPED_FALLBACK_BERR_TOL {
                        lane_ok = false;
                        break;
                    }

                    if berr > lane_berr {
                        lane_berr = berr;
                    }
                }

                if lane_ok {
                    *ok_slot = true;
                    stable_lanes += 1;
                    if lane_refined {
                        refined_lanes += 1;
                    }
                    if lane_berr > max_berr {
                        max_berr = lane_berr;
                    }
                    let dst_lane = &mut rhs_batch[lane * nr..(lane + 1) * nr];
                    for col in 0..nrhs {
                        let z = &z_lane[col * n..(col + 1) * n];
                        let dst_col = &mut dst_lane[col * n..(col + 1) * n];
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            dst_col[orig_c as usize] = z[piv_c];
                        }
                    }
                    continue;
                }
            }

            let (cpu_ok, cpu_refined, cpu_berr) = self.cpu_solve_lane_multi_rhs_complex(
                slots_re_orig,
                slots_im_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_re,
                &mut lu_im,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_re,
                &mut dx_im,
                &mut z_cand,
                &mut r_cand,
            );

            *ok_slot = cpu_ok;
            if cpu_ok {
                stable_lanes += 1;
                fallback_lanes += 1;
                if cpu_refined {
                    refined_lanes += 1;
                }
                if cpu_berr > max_berr {
                    max_berr = cpu_berr;
                }
            }
        }

        (stable_lanes, refined_lanes, fallback_lanes, max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_solve_lane_multi_rhs_complex(
        &self,
        slots_re_orig: &[f64],
        slots_im_orig: &[f64],
        stride: usize,
        lane: usize,
        nrhs: usize,
        lane_rhs: &mut [Complex<f64>],
        min_pivot: f64,
        lu_re: &mut [f64],
        lu_im: &mut [f64],
        z_lane: &mut [Complex<f64>],
        b_piv: &mut [Complex<f64>],
        r_vec: &mut [Complex<f64>],
        dx_re: &mut [f64],
        dx_im: &mut [f64],
        z_cand: &mut [Complex<f64>],
        r_cand: &mut [Complex<f64>],
    ) -> (bool, bool, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        for s in 0..num_slots {
            lu_re[s] = slots_re_orig[s * stride + lane];
            lu_im[s] = slots_im_orig[s * stride + lane];
        }

        let mut fac_ok = [false; 1];
        let fac_cnt = self
            .tape
            .factor_soa_complex(lu_re, lu_im, 1, 1, min_pivot, &mut fac_ok)
            .unwrap_or(0);
        if fac_cnt != 1 || !fac_ok[0] {
            return (false, false, 0.0);
        }

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        let m_inf = self.taped_complex_norm_inf(slots_re_orig, slots_im_orig, stride, lane);
        let mut refined = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let col_b = &lane_rhs[col * n..(col + 1) * n];
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                let v = col_b[orig_r as usize];
                b_piv[piv_r] = v;
                dx_re[piv_r] = v.re;
                dx_im[piv_r] = v.im;
            }

            let mut solve_ok = [false; 1];
            let solve_cnt = self
                .tape
                .solve_pivoted_soa_complex(
                    lu_re,
                    lu_im,
                    dx_re,
                    dx_im,
                    1,
                    1,
                    min_pivot,
                    &mut solve_ok,
                )
                .unwrap_or(0);
            if solve_cnt != 1 || !solve_ok[0] {
                return (false, false, 0.0);
            }

            let z = &mut z_lane[col * n..(col + 1) * n];
            for i in 0..n {
                z[i] = Complex::new(dx_re[i], dx_im[i]);
            }

            let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                slots_re_orig,
                slots_im_orig,
                stride,
                lane,
                m_inf,
                b_piv,
                z,
                r_vec,
            );
            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, 0.0);
            }

            if berr > TAPED_IR_TARGET_BERR || rel_res > TAPED_IR_TARGET_REL {
                for iter in 0..TAPED_IR_MAX_ITERS {
                    for i in 0..n {
                        dx_re[i] = r_vec[i].re;
                        dx_im[i] = r_vec[i].im;
                    }
                    let mut ir_ok = [false; 1];
                    let ir_cnt = self
                        .tape
                        .solve_pivoted_soa_complex(
                            lu_re, lu_im, dx_re, dx_im, 1, 1, min_pivot, &mut ir_ok,
                        )
                        .unwrap_or(0);
                    if ir_cnt != 1 || !ir_ok[0] {
                        break;
                    }

                    let mut finite = true;
                    for i in 0..n {
                        let v = Complex::new(z[i].re + dx_re[i], z[i].im + dx_im[i]);
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        z_cand[i] = v;
                    }
                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new, rel_res_new) = self.compute_taped_complex_residual(
                        slots_re_orig,
                        slots_im_orig,
                        stride,
                        lane,
                        m_inf,
                        b_piv,
                        z_cand,
                        r_cand,
                    );
                    if r_inf_new < r_inf && berr_new.is_finite() {
                        let prev_r_inf = r_inf;
                        z.copy_from_slice(z_cand);
                        r_vec.copy_from_slice(r_cand);
                        r_inf = r_inf_new;
                        berr = berr_new;
                        rel_res = rel_res_new;
                        refined = true;

                        if berr <= TAPED_IR_TARGET_BERR && rel_res <= TAPED_IR_TARGET_REL {
                            break;
                        }
                        if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            if berr > lane_max_berr {
                lane_max_berr = berr;
            }
        }

        for col in 0..nrhs {
            let z = &z_lane[col * n..(col + 1) * n];
            let dst_col = &mut lane_rhs[col * n..(col + 1) * n];
            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                dst_col[orig_c as usize] = z[piv_c];
            }
        }

        (true, refined, lane_max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_solve_batch_multi_rhs_complex(
        &self,
        slots_re_orig: &[f64],
        slots_im_orig: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> (usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;

        let mut lu_re = vec![0.0_f64; num_slots];
        let mut lu_im = vec![0.0_f64; num_slots];
        let mut z_lane = vec![Complex::<f64>::ZERO; nr];
        let mut b_piv = vec![Complex::<f64>::ZERO; n];
        let mut r_vec = vec![Complex::<f64>::ZERO; n];
        let mut dx_re = vec![0.0_f64; n];
        let mut dx_im = vec![0.0_f64; n];
        let mut z_cand = vec![Complex::<f64>::ZERO; n];
        let mut r_cand = vec![Complex::<f64>::ZERO; n];

        let mut stable = 0usize;
        let mut refined = 0usize;
        let mut max_berr = 0.0_f64;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let (ok, lane_refined, lane_berr) = self.cpu_solve_lane_multi_rhs_complex(
                slots_re_orig,
                slots_im_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_re,
                &mut lu_im,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_re,
                &mut dx_im,
                &mut z_cand,
                &mut r_cand,
            );

            *ok_slot = ok;
            if ok {
                stable += 1;
                if lane_refined {
                    refined += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            }
        }

        (stable, refined, max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_pivoted_complex(
        &self,
        arena: &SharedMetalArena,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: BatchedTapedComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedTapedComplexReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let gpu_stride = batch_size.next_multiple_of(32);
        let total_slots = num_slots * gpu_stride;
        let total_rhs = n * gpu_stride;

        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedTapedComplexPrecision::Complex32 => {
                let mut s_buf = arena.lease::<Complex32Pod>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<Complex32Pod>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<Complex32Pod>(total_slots);
                    for s in 0..num_slots {
                        for lane in 0..batch_size {
                            let src_idx = s * stride + lane;
                            dst[s * gpu_stride + lane] = Complex32Pod::new(
                                slots_re[src_idx] as f32,
                                slots_im[src_idx] as f32,
                            );
                        }
                    }
                }
                {
                    let dst = r_buf.as_mut_slice::<Complex32Pod>(total_rhs);
                    for r in 0..n {
                        for lane in 0..batch_size {
                            let src_idx = r * stride + lane;
                            dst[r * gpu_stride + lane] =
                                Complex32Pod::new(rhs_re[src_idx] as f32, rhs_im[src_idx] as f32);
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.c32_pipe,
                    std::mem::size_of::<Complex32Pod>(),
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    1,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    MODE_FACTOR_AND_SOLVE,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<Complex32Pod>(total_slots);
                let r_soa = r_buf.as_slice::<Complex32Pod>(total_rhs);

                let (stable_lanes, refined_lanes, fallback_lanes) = self
                    .polish_and_finalize_pivoted_complex(
                        slots_re,
                        slots_im,
                        rhs_re,
                        rhs_im,
                        batch_size,
                        stride,
                        min_pivot,
                        status,
                        |lane, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[r * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs: 1,
                    used_metal: true,
                    precision,
                })
            }
            BatchedTapedComplexPrecision::DoubleSingleComplex => {
                let mut s_buf = arena.lease::<DsComplex2>(total_slots.max(1))?;
                let mut r_buf = arena.lease::<DsComplex2>(total_rhs.max(1))?;

                {
                    let dst = s_buf.as_mut_slice::<DsComplex2>(total_slots);
                    for s in 0..num_slots {
                        for lane in 0..batch_size {
                            let src_idx = s * stride + lane;
                            dst[s * gpu_stride + lane] = DsComplex2::new(
                                f64_to_ds(slots_re[src_idx]),
                                f64_to_ds(slots_im[src_idx]),
                            );
                        }
                    }
                }
                {
                    let dst = r_buf.as_mut_slice::<DsComplex2>(total_rhs);
                    for r in 0..n {
                        for lane in 0..batch_size {
                            let src_idx = r * stride + lane;
                            dst[r * gpu_stride + lane] = DsComplex2::new(
                                f64_to_ds(rhs_re[src_idx]),
                                f64_to_ds(rhs_im[src_idx]),
                            );
                        }
                    }
                }

                self.dispatch_buffers_complex(
                    &gpu.pipes.dsc_pipe,
                    std::mem::size_of::<DsComplex2>(),
                    &s_buf,
                    &r_buf,
                    &mut status_buf,
                    1,
                    batch_size,
                    gpu_stride,
                    min_pivot_f32,
                    MODE_FACTOR_AND_SOLVE,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let s_soa = s_buf.as_slice::<DsComplex2>(total_slots);
                let r_soa = r_buf.as_slice::<DsComplex2>(total_rhs);

                let (stable_lanes, refined_lanes, fallback_lanes) = self
                    .polish_and_finalize_pivoted_complex(
                        slots_re,
                        slots_im,
                        rhs_re,
                        rhs_im,
                        batch_size,
                        stride,
                        min_pivot,
                        status,
                        |lane, dst| {
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = r_soa[r * gpu_stride + lane].to_complex64();
                            }
                        },
                        |lane, dst_re, dst_im| {
                            for s in 0..num_slots {
                                let v = s_soa[s * gpu_stride + lane].to_complex64();
                                dst_re[s] = v.re;
                                dst_im[s] = v.im;
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedTapedComplexReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    nrhs: 1,
                    used_metal: true,
                    precision,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn polish_and_finalize_pivoted_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        status: &[u32],
        read_rhs: impl Fn(usize, &mut [Complex<f64>]),
        read_lu: impl Fn(usize, &mut [f64], &mut [f64]),
        ok_lanes: &mut [bool],
    ) -> (usize, usize, usize) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();

        let mut lu_re = vec![0.0_f64; num_slots];
        let mut lu_im = vec![0.0_f64; num_slots];
        let mut z = vec![Complex::<f64>::ZERO; n];
        let mut b_piv = vec![Complex::<f64>::ZERO; n];
        let mut r_vec = vec![Complex::<f64>::ZERO; n];
        let mut dx_re = vec![0.0_f64; n];
        let mut dx_im = vec![0.0_f64; n];
        let mut z_cand = vec![Complex::<f64>::ZERO; n];
        let mut r_cand = vec![Complex::<f64>::ZERO; n];

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            for (r, b_entry) in b_piv.iter_mut().enumerate().take(n) {
                let idx = r * stride + lane;
                *b_entry = Complex::new(rhs_re[idx], rhs_im[idx]);
            }

            if status[lane] == 1 {
                read_rhs(lane, &mut z);
                read_lu(lane, &mut lu_re, &mut lu_im);

                let m_inf = self.taped_complex_norm_inf(slots_re, slots_im, stride, lane);
                let mut lane_refined = false;
                let mut lane_ok = z.iter().all(Complex::is_finite);

                if lane_ok {
                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                        slots_re, slots_im, stride, lane, m_inf, &b_piv, &z, &mut r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                    } else {
                        if berr > TAPED_IR_TARGET_BERR || rel_res > TAPED_IR_TARGET_REL {
                            for iter in 0..TAPED_IR_MAX_ITERS {
                                for i in 0..n {
                                    dx_re[i] = r_vec[i].re;
                                    dx_im[i] = r_vec[i].im;
                                }
                                let mut solve_ok = [false; 1];
                                let cnt = self
                                    .tape
                                    .solve_pivoted_soa_complex(
                                        &lu_re,
                                        &lu_im,
                                        &mut dx_re,
                                        &mut dx_im,
                                        1,
                                        1,
                                        min_pivot,
                                        &mut solve_ok,
                                    )
                                    .unwrap_or(0);
                                if cnt != 1 || !solve_ok[0] {
                                    break;
                                }

                                let mut finite = true;
                                for i in 0..n {
                                    let v = Complex::new(z[i].re + dx_re[i], z[i].im + dx_im[i]);
                                    if !v.is_finite() {
                                        finite = false;
                                        break;
                                    }
                                    z_cand[i] = v;
                                }
                                if !finite {
                                    break;
                                }

                                let (r_inf_new, berr_new, rel_res_new) = self
                                    .compute_taped_complex_residual(
                                        slots_re,
                                        slots_im,
                                        stride,
                                        lane,
                                        m_inf,
                                        &b_piv,
                                        &z_cand,
                                        &mut r_cand,
                                    );
                                if r_inf_new < r_inf && berr_new.is_finite() {
                                    let prev_r_inf = r_inf;
                                    z.copy_from_slice(&z_cand);
                                    r_vec.copy_from_slice(&r_cand);
                                    r_inf = r_inf_new;
                                    berr = berr_new;
                                    rel_res = rel_res_new;
                                    lane_refined = true;

                                    if berr <= TAPED_IR_TARGET_BERR
                                        && rel_res <= TAPED_IR_TARGET_REL
                                    {
                                        break;
                                    }
                                    if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                        }

                        if berr > TAPED_FALLBACK_BERR_TOL {
                            lane_ok = false;
                        }
                    }
                }

                if lane_ok {
                    for s in 0..num_slots {
                        let idx = s * stride + lane;
                        slots_re[idx] = lu_re[s];
                        slots_im[idx] = lu_im[s];
                    }
                    for (r, &zr) in z.iter().enumerate().take(n) {
                        let idx = r * stride + lane;
                        rhs_re[idx] = zr.re;
                        rhs_im[idx] = zr.im;
                    }
                    *ok_slot = true;
                    stable_lanes += 1;
                    if lane_refined {
                        refined_lanes += 1;
                    }
                    continue;
                }
            }

            // CPU Complex<f64> fallback for failed or ill-conditioned lane.
            for s in 0..num_slots {
                let idx = s * stride + lane;
                lu_re[s] = slots_re[idx];
                lu_im[s] = slots_im[idx];
            }
            for r in 0..n {
                dx_re[r] = b_piv[r].re;
                dx_im[r] = b_piv[r].im;
            }
            let mut cpu_ok = [false; 1];
            let cnt = self
                .tape
                .factor_and_solve_pivoted_soa_complex(
                    &mut lu_re,
                    &mut lu_im,
                    &mut dx_re,
                    &mut dx_im,
                    1,
                    1,
                    min_pivot,
                    &mut cpu_ok,
                )
                .unwrap_or(0);

            let ok = cnt == 1 && cpu_ok[0];
            *ok_slot = ok;
            if ok {
                for s in 0..num_slots {
                    let idx = s * stride + lane;
                    slots_re[idx] = lu_re[s];
                    slots_im[idx] = lu_im[s];
                }
                for r in 0..n {
                    let idx = r * stride + lane;
                    rhs_re[idx] = dx_re[r];
                    rhs_im[idx] = dx_im[r];
                }
                stable_lanes += 1;
                fallback_lanes += 1;
            }
        }

        (stable_lanes, refined_lanes, fallback_lanes)
    }

    fn taped_real_norm_inf(&self, slots: &[f64], stride: usize, lane: usize) -> f64 {
        let n = self.tape.nrows();
        let mut norm = 0.0_f64;

        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for &slot in &self.piv_slot_idx[self.piv_row_ptr[r]..self.piv_row_ptr[r + 1]] {
                let s = slot as usize;
                row_sum += slots[s * stride + lane].abs();
            }
            if row_sum > norm {
                norm = row_sum;
            }
        }

        norm
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_taped_real_residual(
        &self,
        slots: &[f64],
        stride: usize,
        lane: usize,
        m_inf: f64,
        b_piv: &[f64],
        z: &[f64],
        r_out: &mut [f64],
    ) -> (f64, f64, f64) {
        let n = self.tape.nrows();
        let mut r_inf = 0.0_f64;
        let mut b_inf = 0.0_f64;
        let mut z_inf = 0.0_f64;

        for &zv in z {
            let m = zv.abs();
            if m > z_inf {
                z_inf = m;
            }
        }

        for r in 0..n {
            let bi = b_piv[r];
            let bm = bi.abs();
            if bm > b_inf {
                b_inf = bm;
            }

            let mut acc = ProductAccumulator::<f64>::new();
            acc.add_term(bi);

            for pos in self.piv_row_ptr[r]..self.piv_row_ptr[r + 1] {
                let c = self.piv_col_idx[pos] as usize;
                let s = self.piv_slot_idx[pos] as usize;
                acc.sub_product(slots[s * stride + lane], z[c]);
            }

            let ri = acc.rounded();
            r_out[r] = ri;

            let rm = ri.abs();
            if !rm.is_finite() {
                return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            }
            if rm > r_inf {
                r_inf = rm;
            }
        }

        if r_inf == 0.0 {
            return (0.0, 0.0, 0.0);
        }

        let denom = m_inf.mul_add(z_inf, b_inf);
        let berr = if denom > 0.0 && denom.is_finite() {
            r_inf / denom
        } else {
            f64::INFINITY
        };
        let rel_res = if b_inf > 0.0 { r_inf / b_inf } else { r_inf };

        (r_inf, berr, rel_res)
    }

    fn taped_complex_norm_inf(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        stride: usize,
        lane: usize,
    ) -> f64 {
        let n = self.tape.nrows();
        let mut norm = 0.0_f64;

        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for &slot in &self.piv_slot_idx[self.piv_row_ptr[r]..self.piv_row_ptr[r + 1]] {
                let s = slot as usize;
                let idx = s * stride + lane;
                row_sum += slots_re[idx].hypot(slots_im[idx]);
            }
            if row_sum > norm {
                norm = row_sum;
            }
        }

        norm
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_taped_complex_residual(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        stride: usize,
        lane: usize,
        m_inf: f64,
        b_piv: &[Complex<f64>],
        z: &[Complex<f64>],
        r_out: &mut [Complex<f64>],
    ) -> (f64, f64, f64) {
        let n = self.tape.nrows();
        let mut r_inf = 0.0_f64;
        let mut b_inf = 0.0_f64;
        let mut z_inf = 0.0_f64;

        for &zv in z {
            let m = zv.norm();
            if m > z_inf {
                z_inf = m;
            }
        }

        for r in 0..n {
            let bi = b_piv[r];
            let bm = bi.norm();
            if bm > b_inf {
                b_inf = bm;
            }

            let mut acc = ProductAccumulator::<Complex<f64>>::new();
            acc.add_term(bi);

            for pos in self.piv_row_ptr[r]..self.piv_row_ptr[r + 1] {
                let c = self.piv_col_idx[pos] as usize;
                let s = self.piv_slot_idx[pos] as usize;
                let idx = s * stride + lane;
                acc.sub_product(Complex::new(slots_re[idx], slots_im[idx]), z[c]);
            }

            let ri = acc.rounded();
            r_out[r] = ri;

            let rm = ri.norm();
            if !rm.is_finite() {
                return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            }
            if rm > r_inf {
                r_inf = rm;
            }
        }

        if r_inf == 0.0 {
            return (0.0, 0.0, 0.0);
        }

        let denom = m_inf.mul_add(z_inf, b_inf);
        let berr = if denom > 0.0 && denom.is_finite() {
            r_inf / denom
        } else {
            f64::INFINITY
        };
        let rel_res = if b_inf > 0.0 { r_inf / b_inf } else { r_inf };

        (r_inf, berr, rel_res)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_f32(
        &self,
        arena: &SharedMetalArena,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let total_slots = self.tape.num_slots() * stride;
        let total_rhs = self.tape.nrows() * stride;
        let mut s_buf = arena.lease::<f32>(total_slots.max(1))?;
        let mut r_buf = arena.lease::<f32>(total_rhs.max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let dst = s_buf.as_mut_slice::<f32>(total_slots);
            for (d, &src) in dst.iter_mut().zip(&slots[..total_slots]) {
                *d = src as f32;
            }
        }
        {
            let dst = r_buf.as_mut_slice::<f32>(total_rhs);
            for (d, &src) in dst.iter_mut().zip(&rhs_piv[..total_rhs]) {
                *d = src as f32;
            }
        }

        self.factor_and_solve_buffers_f32(
            &mut s_buf,
            &mut r_buf,
            &mut status_buf,
            batch_size,
            stride,
            min_pivot,
        )?;

        let s_out = s_buf.as_slice::<f32>(total_slots);
        for (dst, &src) in slots[..total_slots].iter_mut().zip(s_out) {
            *dst = f64::from(src);
        }
        let r_out = r_buf.as_slice::<f32>(total_rhs);
        for (dst, &src) in rhs_piv[..total_rhs].iter_mut().zip(r_out) {
            *dst = f64::from(src);
        }
        let status = status_buf.as_slice::<u32>(batch_size);
        let mut stable = 0usize;
        for (dst_ok, &st) in ok_lanes[..batch_size].iter_mut().zip(status) {
            let ok = st == 1;
            *dst_ok = ok;
            stable += usize::from(ok);
        }
        Ok(stable)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_ds(
        &self,
        arena: &SharedMetalArena,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let total_slots = self.tape.num_slots() * stride;
        let total_rhs = self.tape.nrows() * stride;
        let mut s_hi = arena.lease::<f32>(total_slots.max(1))?;
        let mut s_lo = arena.lease::<f32>(total_slots.max(1))?;
        let mut r_hi = arena.lease::<f32>(total_rhs.max(1))?;
        let mut r_lo = arena.lease::<f32>(total_rhs.max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let hi = s_hi.as_mut_slice::<f32>(total_slots);
            let lo = s_lo.as_mut_slice::<f32>(total_slots);
            for i in 0..total_slots {
                let [h, l] = f64_to_ds(slots[i]);
                hi[i] = h;
                lo[i] = l;
            }
        }
        {
            let hi = r_hi.as_mut_slice::<f32>(total_rhs);
            let lo = r_lo.as_mut_slice::<f32>(total_rhs);
            for i in 0..total_rhs {
                let [h, l] = f64_to_ds(rhs_piv[i]);
                hi[i] = h;
                lo[i] = l;
            }
        }

        self.factor_and_solve_buffers_ds(
            &mut s_hi,
            &mut s_lo,
            &mut r_hi,
            &mut r_lo,
            &mut status_buf,
            batch_size,
            stride,
            min_pivot,
        )?;

        let s_hi_s = s_hi.as_slice::<f32>(total_slots);
        let s_lo_s = s_lo.as_slice::<f32>(total_slots);
        for i in 0..total_slots {
            slots[i] = ds_to_f64([s_hi_s[i], s_lo_s[i]]);
        }
        let r_hi_s = r_hi.as_slice::<f32>(total_rhs);
        let r_lo_s = r_lo.as_slice::<f32>(total_rhs);
        for i in 0..total_rhs {
            rhs_piv[i] = ds_to_f64([r_hi_s[i], r_lo_s[i]]);
        }
        let status = status_buf.as_slice::<u32>(batch_size);
        let mut stable = 0usize;
        for (dst_ok, &st) in ok_lanes[..batch_size].iter_mut().zip(status) {
            let ok = st == 1;
            *dst_ok = ok;
            stable += usize::from(ok);
        }
        Ok(stable)
    }
}

fn validate_gpu_batch_args(
    tape: &BatchRefactorTape,
    nrhs: usize,
    batch_size: usize,
    stride: usize,
    min_pivot: f32,
) -> Result<(), MetalError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(MetalError::InvalidArgument {
            message: "min_pivot must be finite and nonnegative".into(),
        });
    }
    if stride < batch_size {
        return Err(MetalError::InvalidArgument {
            message: format!("stride ({stride}) must be >= batch_size ({batch_size})"),
        });
    }
    if tape.nrows() > u32::MAX as usize
        || tape.num_slots() > u32::MAX as usize
        || nrhs > u32::MAX as usize
        || batch_size > u32::MAX as usize
        || stride > u32::MAX as usize
        || tape.fwd_ops().len() > u32::MAX as usize
    {
        return Err(MetalError::InvalidArgument {
            message: "batched LU parameter exceeds u32 GPU index range".into(),
        });
    }
    Ok(())
}
