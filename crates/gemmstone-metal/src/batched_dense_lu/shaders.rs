//! Metal Shading Language kernels and cached compute pipelines for [`MetalBatchedDenseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{MetalContext, MetalError, MetalPipeline};

use crate::batched_harness::{
    compile_ds_pipelines, compile_exact_pipelines, get_or_compile_pipelines,
};

const BATCHED_DENSE_LU_MSL_FP32_C32: &str = r#"
#include <metal_stdlib>

struct BatchedDenseLuParams {
    uint n;
    uint nrhs;
    uint batch_size;
    uint stride;
    float min_pivot_f32;
    uint mode;
    uint _pad0;
    uint _pad1;
};

static_assert(sizeof(BatchedDenseLuParams) == 32, "BatchedDenseLuParams ABI size");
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

kernel void batched_dense_lu_f32(
    device float* a [[buffer(0)]],
    device uint* piv [[buffer(1)]],
    device float* rhs [[buffer(2)]],
    device uint* status_out [[buffer(3)]],
    constant BatchedDenseLuParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint S = p.stride;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            uint piv_row = k;
            float max_abs = metal::fabs(a[(k * N + k) * S + tid]);
            if (!metal::isfinite(max_abs)) {
                ok = 0u;
                break;
            }
            for (uint r = k + 1u; r < N; ++r) {
                float cand = metal::fabs(a[(r * N + k) * S + tid]);
                if (!metal::isfinite(cand)) {
                    ok = 0u;
                    break;
                }
                if (cand > max_abs) {
                    max_abs = cand;
                    piv_row = r;
                }
            }
            if (ok == 0u || max_abs == 0.0f || max_abs < min_piv) {
                ok = 0u;
                break;
            }

            piv[k * S + tid] = piv_row;

            if (piv_row != k) {
                for (uint c = 0u; c < N; ++c) {
                    uint i0 = (k * N + c) * S + tid;
                    uint i1 = (piv_row * N + c) * S + tid;
                    float tmp = a[i0];
                    a[i0] = a[i1];
                    a[i1] = tmp;
                }
            }

            float diag = a[(k * N + k) * S + tid];
            float inv_diag = 1.0f / diag;
            if (!metal::isfinite(inv_diag)) {
                ok = 0u;
                break;
            }

            for (uint r = k + 1u; r < N; ++r) {
                uint rk = (r * N + k) * S + tid;
                float l_rk = a[rk] * inv_diag;
                if (!metal::isfinite(l_rk)) {
                    ok = 0u;
                    break;
                }
                a[rk] = l_rk;
                for (uint c = k + 1u; c < N; ++c) {
                    uint rc = (r * N + c) * S + tid;
                    float u_kc = a[(k * N + c) * S + tid];
                    a[rc] = metal::fma(-l_rk, u_kc, a[rc]);
                }
            }
            if (ok == 0u) {
                break;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;

            // 1. Apply row permutations P * b.
            for (uint k = 0u; k < N; ++k) {
                uint pr = piv[k * S + tid];
                if (pr != k) {
                    uint i0 = (base + k) * S + tid;
                    uint i1 = (base + pr) * S + tid;
                    float tmp = rhs[i0];
                    rhs[i0] = rhs[i1];
                    rhs[i1] = tmp;
                }
            }

            // 2. Unit-lower forward solve L * z = P * b.
            for (uint r = 1u; r < N; ++r) {
                float sum = rhs[(base + r) * S + tid];
                for (uint c = 0u; c < r; ++c) {
                    float l_rc = a[(r * N + c) * S + tid];
                    float z_c = rhs[(base + c) * S + tid];
                    sum = metal::fma(-l_rc, z_c, sum);
                }
                rhs[(base + r) * S + tid] = sum;
            }

            // 3. Upper-triangular backward solve U * x = z.
            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float sum = rhs[(base + k) * S + tid];
                for (uint c = k + 1u; c < N; ++c) {
                    float u_kc = a[(k * N + c) * S + tid];
                    float x_c = rhs[(base + c) * S + tid];
                    sum = metal::fma(-u_kc, x_c, sum);
                }
                float diag = a[(k * N + k) * S + tid];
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

kernel void batched_dense_lu_c32(
    device float2* a [[buffer(0)]],
    device uint* piv [[buffer(1)]],
    device float2* rhs [[buffer(2)]],
    device uint* status_out [[buffer(3)]],
    constant BatchedDenseLuParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint S = p.stride;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            uint piv_row = k;
            float2 v0 = a[(k * N + k) * S + tid];
            if (!c32_is_finite(v0)) {
                ok = 0u;
                break;
            }
            float max_abs = c32_abs(v0);

            for (uint r = k + 1u; r < N; ++r) {
                float2 vc = a[(r * N + k) * S + tid];
                if (!c32_is_finite(vc)) {
                    ok = 0u;
                    break;
                }
                float cand = c32_abs(vc);
                if (cand > max_abs) {
                    max_abs = cand;
                    piv_row = r;
                }
            }

            if (ok == 0u || max_abs == 0.0f || max_abs < min_piv) {
                ok = 0u;
                break;
            }

            piv[k * S + tid] = piv_row;

            if (piv_row != k) {
                for (uint c = 0u; c < N; ++c) {
                    uint i0 = (k * N + c) * S + tid;
                    uint i1 = (piv_row * N + c) * S + tid;
                    float2 tmp = a[i0];
                    a[i0] = a[i1];
                    a[i1] = tmp;
                }
            }

            float2 diag = a[(k * N + k) * S + tid];
            for (uint r = k + 1u; r < N; ++r) {
                uint rk = (r * N + k) * S + tid;
                float2 l_rk = c32_div(a[rk], diag);
                if (!c32_is_finite(l_rk)) {
                    ok = 0u;
                    break;
                }
                a[rk] = l_rk;

                for (uint c = k + 1u; c < N; ++c) {
                    uint rc = (r * N + c) * S + tid;
                    float2 u_kc = a[(k * N + c) * S + tid];
                    a[rc] = c32_fnma(l_rk, u_kc, a[rc]);
                }
            }

            if (ok == 0u) {
                break;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;

            for (uint k = 0u; k < N; ++k) {
                uint pr = piv[k * S + tid];
                if (pr >= N) {
                    ok = 0u;
                    break;
                }
                if (pr != k) {
                    uint i0 = (base + k) * S + tid;
                    uint i1 = (base + pr) * S + tid;
                    float2 tmp = rhs[i0];
                    rhs[i0] = rhs[i1];
                    rhs[i1] = tmp;
                }
            }

            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                float2 sum = rhs[(base + r) * S + tid];
                for (uint c = 0u; c < r; ++c) {
                    float2 l_rc = a[(r * N + c) * S + tid];
                    float2 z_c = rhs[(base + c) * S + tid];
                    sum = c32_fnma(l_rc, z_c, sum);
                }
                rhs[(base + r) * S + tid] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 sum = rhs[(base + k) * S + tid];
                for (uint c = k + 1u; c < N; ++c) {
                    float2 u_kc = a[(k * N + c) * S + tid];
                    float2 x_c = rhs[(base + c) * S + tid];
                    sum = c32_fnma(u_kc, x_c, sum);
                }
                float2 diag = a[(k * N + k) * S + tid];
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

const BATCHED_DENSE_LU_MSL_DS_DSC_BODY: &str = r#"
typedef float2 ds_float2;
typedef ds_complex ds_complex2;

struct BatchedDenseLuParams {
    uint n;
    uint nrhs;
    uint batch_size;
    uint stride;
    float min_pivot_f32;
    uint mode;
    uint _pad0;
    uint _pad1;
};

static_assert(sizeof(BatchedDenseLuParams) == 32, "BatchedDenseLuParams ABI size");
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

kernel void batched_dense_lu_ds(
    device float* a_hi [[buffer(0)]],
    device float* a_lo [[buffer(1)]],
    device uint* piv [[buffer(2)]],
    device float* rhs_hi [[buffer(3)]],
    device float* rhs_lo [[buffer(4)]],
    device uint* status_out [[buffer(5)]],
    constant BatchedDenseLuParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint S = p.stride;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            uint piv_row = k;
            uint kk = (k * N + k) * S + tid;
            float max_abs = metal::fabs(a_hi[kk]);
            if (!metal::isfinite(a_hi[kk]) || !metal::isfinite(a_lo[kk])) {
                ok = 0u;
                break;
            }
            for (uint r = k + 1u; r < N; ++r) {
                uint rk = (r * N + k) * S + tid;
                if (!metal::isfinite(a_hi[rk]) || !metal::isfinite(a_lo[rk])) {
                    ok = 0u;
                    break;
                }
                float cand = metal::fabs(a_hi[rk]);
                if (cand > max_abs) {
                    max_abs = cand;
                    piv_row = r;
                }
            }
            if (ok == 0u || max_abs == 0.0f || max_abs < min_piv) {
                ok = 0u;
                break;
            }

            piv[k * S + tid] = piv_row;

            if (piv_row != k) {
                for (uint c = 0u; c < N; ++c) {
                    uint i0 = (k * N + c) * S + tid;
                    uint i1 = (piv_row * N + c) * S + tid;
                    float th = a_hi[i0];
                    float tl = a_lo[i0];
                    a_hi[i0] = a_hi[i1];
                    a_lo[i0] = a_lo[i1];
                    a_hi[i1] = th;
                    a_lo[i1] = tl;
                }
            }

            float2 diag = float2(a_hi[kk], a_lo[kk]);
            float2 inv_diag = ds_div(float2(1.0f, 0.0f), diag);
            if (!metal::isfinite(inv_diag.x) || !metal::isfinite(inv_diag.y)) {
                ok = 0u;
                break;
            }

            for (uint r = k + 1u; r < N; ++r) {
                uint rk = (r * N + k) * S + tid;
                float2 l_rk = ds_mul(float2(a_hi[rk], a_lo[rk]), inv_diag);
                if (!metal::isfinite(l_rk.x) || !metal::isfinite(l_rk.y)) {
                    ok = 0u;
                    break;
                }
                a_hi[rk] = l_rk.x;
                a_lo[rk] = l_rk.y;

                for (uint c = k + 1u; c < N; ++c) {
                    uint rc = (r * N + c) * S + tid;
                    uint kc = (k * N + c) * S + tid;
                    float2 u_kc = float2(a_hi[kc], a_lo[kc]);
                    float2 cur = float2(a_hi[rc], a_lo[rc]);
                    float2 upd = ds_sub(cur, ds_mul(l_rk, u_kc));
                    a_hi[rc] = upd.x;
                    a_lo[rc] = upd.y;
                }
            }
            if (ok == 0u) {
                break;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;

            for (uint k = 0u; k < N; ++k) {
                uint pr = piv[k * S + tid];
                if (pr != k) {
                    uint i0 = (base + k) * S + tid;
                    uint i1 = (base + pr) * S + tid;
                    float th = rhs_hi[i0];
                    float tl = rhs_lo[i0];
                    rhs_hi[i0] = rhs_hi[i1];
                    rhs_lo[i0] = rhs_lo[i1];
                    rhs_hi[i1] = th;
                    rhs_lo[i1] = tl;
                }
            }

            for (uint r = 1u; r < N; ++r) {
                uint br = (base + r) * S + tid;
                float2 sum = float2(rhs_hi[br], rhs_lo[br]);
                for (uint c = 0u; c < r; ++c) {
                    uint rc = (r * N + c) * S + tid;
                    uint bc = (base + c) * S + tid;
                    float2 l_rc = float2(a_hi[rc], a_lo[rc]);
                    float2 z_c = float2(rhs_hi[bc], rhs_lo[bc]);
                    sum = ds_sub(sum, ds_mul(l_rc, z_c));
                }
                rhs_hi[br] = sum.x;
                rhs_lo[br] = sum.y;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                uint bk = (base + k) * S + tid;
                float2 sum = float2(rhs_hi[bk], rhs_lo[bk]);
                for (uint c = k + 1u; c < N; ++c) {
                    uint kc = (k * N + c) * S + tid;
                    uint bc = (base + c) * S + tid;
                    float2 u_kc = float2(a_hi[kc], a_lo[kc]);
                    float2 x_c = float2(rhs_hi[bc], rhs_lo[bc]);
                    sum = ds_sub(sum, ds_mul(u_kc, x_c));
                }
                uint kk = (k * N + k) * S + tid;
                float2 diag = float2(a_hi[kk], a_lo[kk]);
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
                rhs_hi[bk] = xk.x;
                rhs_lo[bk] = xk.y;
            }
            if (ok == 0u) {
                break;
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_dense_lu_dsc(
    device ds_complex2* a [[buffer(0)]],
    device uint* piv [[buffer(1)]],
    device ds_complex2* rhs [[buffer(2)]],
    device uint* status_out [[buffer(3)]],
    constant BatchedDenseLuParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint S = p.stride;
    const float min_piv = p.min_pivot_f32;
    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint k = 0u; k < N; ++k) {
            uint piv_row = k;
            ds_complex2 v0 = a[(k * N + k) * S + tid];
            if (!dsc_is_finite(v0)) {
                ok = 0u;
                break;
            }
            float max_abs = dsc_piv_abs(v0);

            for (uint r = k + 1u; r < N; ++r) {
                ds_complex2 vc = a[(r * N + k) * S + tid];
                if (!dsc_is_finite(vc)) {
                    ok = 0u;
                    break;
                }
                float cand = dsc_piv_abs(vc);
                if (cand > max_abs) {
                    max_abs = cand;
                    piv_row = r;
                }
            }

            if (ok == 0u || max_abs == 0.0f || max_abs < min_piv) {
                ok = 0u;
                break;
            }

            piv[k * S + tid] = piv_row;

            if (piv_row != k) {
                for (uint c = 0u; c < N; ++c) {
                    uint i0 = (k * N + c) * S + tid;
                    uint i1 = (piv_row * N + c) * S + tid;
                    ds_complex2 tmp = a[i0];
                    a[i0] = a[i1];
                    a[i1] = tmp;
                }
            }

            ds_complex2 diag = a[(k * N + k) * S + tid];
            for (uint r = k + 1u; r < N; ++r) {
                uint rk = (r * N + k) * S + tid;
                ds_complex2 l_rk = dsc_div(a[rk], diag);
                if (!dsc_is_finite(l_rk)) {
                    ok = 0u;
                    break;
                }
                a[rk] = l_rk;

                for (uint c = k + 1u; c < N; ++c) {
                    uint rc = (r * N + c) * S + tid;
                    ds_complex2 u_kc = a[(k * N + c) * S + tid];
                    a[rc] = dsc_sub(a[rc], dsc_mul(l_rk, u_kc));
                }
            }

            if (ok == 0u) {
                break;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint base = col * N;

            for (uint k = 0u; k < N; ++k) {
                uint pr = piv[k * S + tid];
                if (pr >= N) {
                    ok = 0u;
                    break;
                }
                if (pr != k) {
                    uint i0 = (base + k) * S + tid;
                    uint i1 = (base + pr) * S + tid;
                    ds_complex2 tmp = rhs[i0];
                    rhs[i0] = rhs[i1];
                    rhs[i1] = tmp;
                }
            }

            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                ds_complex2 sum = rhs[(base + r) * S + tid];
                for (uint c = 0u; c < r; ++c) {
                    ds_complex2 l_rc = a[(r * N + c) * S + tid];
                    ds_complex2 z_c = rhs[(base + c) * S + tid];
                    sum = dsc_sub(sum, dsc_mul(l_rc, z_c));
                }
                rhs[(base + r) * S + tid] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                ds_complex2 sum = rhs[(base + k) * S + tid];
                for (uint c = k + 1u; c < N; ++c) {
                    ds_complex2 u_kc = a[(k * N + c) * S + tid];
                    ds_complex2 x_c = rhs[(base + c) * S + tid];
                    sum = dsc_sub(sum, dsc_mul(u_kc, x_c));
                }
                ds_complex2 diag = a[(k * N + k) * S + tid];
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

pub(super) struct BatchedDenseLuPipelines {
    pub(super) f32_pipe: Arc<MetalPipeline>,
    pub(super) c32_pipe: Arc<MetalPipeline>,
    pub(super) ds_pipe: Arc<MetalPipeline>,
    pub(super) dsc_pipe: Arc<MetalPipeline>,
}

static BATCHED_DENSE_LU_PIPELINES: OnceLock<Result<BatchedDenseLuPipelines, String>> =
    OnceLock::new();

pub(super) fn batched_dense_lu_pipelines(
    ctx: &MetalContext,
) -> Result<&'static BatchedDenseLuPipelines, MetalError> {
    get_or_compile_pipelines(&BATCHED_DENSE_LU_PIPELINES, "batched_dense_lu", || {
        let [f32_pipe, c32_pipe] = compile_exact_pipelines(
            ctx,
            "gemmstone_batched_dense_lu_f32_c32_v2",
            BATCHED_DENSE_LU_MSL_FP32_C32,
            &["batched_dense_lu_f32", "batched_dense_lu_c32"],
        )?;

        let [ds_pipe, dsc_pipe] = compile_ds_pipelines(
            ctx,
            "gemmstone_batched_dense_lu_ds_dsc_v2",
            BATCHED_DENSE_LU_MSL_DS_DSC_BODY,
            &["batched_dense_lu_ds", "batched_dense_lu_dsc"],
        )?;

        Ok(BatchedDenseLuPipelines {
            f32_pipe,
            c32_pipe,
            ds_pipe,
            dsc_pipe,
        })
    })
}
