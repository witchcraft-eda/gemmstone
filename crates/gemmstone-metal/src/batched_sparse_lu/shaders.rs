//! Single-precision (`f32` / `Complex32`) MSL kernels and cached compute pipelines for
//! [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{MetalContext, MetalError, MetalPipeline};

use crate::batched_harness::{
    compile_ds_pipelines, compile_exact_pipelines, get_or_compile_pipelines,
};

use super::shaders_ds::BATCHED_SPARSE_LU_MSL_DS_DSC_BODY;

const BATCHED_SPARSE_LU_MSL_F32_C32: &str = r#"
#include <metal_stdlib>

struct BatchedSparseLuParams {
    uint n;
    uint nnz;
    uint num_slots;
    uint batch_size;
    uint slot_stride;
    uint work_stride;
    uint lane_offset;
    uint nrhs;
    float min_pivot_f32;
    uint mode;
    uint write_slots;
    uint has_val_pos;
    float target_berr_f32;
    uint num_elim_levels;
    uint num_fwd_levels;
    uint num_back_levels;
};

static_assert(sizeof(ushort2) == 4 && alignof(ushort2) == 4, "ushort2 ABI");
static_assert(sizeof(ushort4) == 8 && alignof(ushort4) == 8, "ushort4 ABI");
static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "uint4 ABI");
static_assert(sizeof(BatchedSparseLuParams) == 64, "BatchedSparseLuParams ABI size");
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8, "uint2 ABI");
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

inline float2 c32_rcp(float2 b) {
    if (!c32_is_finite(b)) {
        return float2(NAN, NAN);
    }
    float abr = metal::fabs(b.x);
    float abi = metal::fabs(b.y);
    float mb = metal::fmax(abr, abi);
    if (mb == 0.0f) {
        return float2(NAN, NAN);
    }
    int shift = 0;
    if (mb > 1.0e35f || mb < 1.0e-35f) {
        int eb = 0;
        (void)metal::frexp(mb, eb);
        b = float2(metal::ldexp(b.x, -eb), metal::ldexp(b.y, -eb));
        shift = -eb;
        abr = metal::fabs(b.x);
        abi = metal::fabs(b.y);
    }
    float2 q;
    if (abr >= abi) {
        float r = b.y / b.x;
        float d = metal::fma(b.y, r, b.x);
        q = float2(1.0f / d, -r / d);
    } else {
        float r = b.x / b.y;
        float d = metal::fma(b.x, r, b.y);
        q = float2(r / d, -1.0f / d);
    }
    if (shift != 0) {
        q = float2(metal::ldexp(q.x, shift), metal::ldexp(q.y, shift));
    }
    return q;
}

kernel void batched_sparse_lu_f32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* slot_row_ptr [[buffer(1)]],
    device const uint* slot_col_idx [[buffer(2)]],
    device const uint* diag_slots [[buffer(3)]],
    device const uint* dot_ptr [[buffer(4)]],
    device const uint2* dot_ops [[buffer(5)]],
    device const uint* fwd_ptr [[buffer(6)]],
    device const uint2* fwd_ops [[buffer(7)]],
    device const uint* back_ptr [[buffer(8)]],
    device const uint2* back_ops [[buffer(9)]],
    device const uint* row_perm [[buffer(10)]],
    device const uint* col_perm [[buffer(11)]],
    device const float* vals_in [[buffer(12)]],
    device float* slots [[buffer(13)]],
    device float* rhs_io [[buffer(14)]],
    device float* rhs_work [[buffer(15)]],
    device uint* status_out [[buffer(16)]],
    constant BatchedSparseLuParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint slot_lane = p.lane_offset + tid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[tid] == 0u) {
        return;
    }

    const uint g_tid = tid >> 5u;
    const uint sub_tid = tid & 31u;
    device const float* my_vals = vals_in + (g_tid * p.nnz * 32u) + sub_tid;
    device float* my_slots = slots + ((slot_lane >> 5u) * p.num_slots * 32u) + (slot_lane & 31u);
    device float* my_rhs_io = rhs_io + (g_tid * (p.nrhs * N) * 32u) + sub_tid;
    device float* my_rhs = rhs_work + (g_tid * N * 32u) + sub_tid;

    uint ok = 1u;

    if (p.mode != 2u) {
        // Left-looking row-by-row Doolittle factorization: each slot written ONCE.
        for (uint r = 0u; r < N; ++r) {
            uint row_start = slot_row_ptr[r];
            uint diag_s = diag_slots[r];
            uint row_end = slot_row_ptr[r + 1u];

            for (uint s = row_start; s < diag_s; ++s) {
                uint src = slot_src_idx[s];
                float acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : 0.0f;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = metal::fma(-my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                uint c = slot_col_idx[s];
                my_slots[s * 32u] = acc * my_slots[diag_slots[c] * 32u];
            }

            {
                uint src = slot_src_idx[diag_s];
                float piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : 0.0f;
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = metal::fma(-my_slots[lu.x * 32u], my_slots[lu.y * 32u], piv);
                }
                if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                    ok = 0u;
                    break;
                }
                float inv_piv = 1.0f / piv;
                if (!metal::isfinite(inv_piv)) {
                    ok = 0u;
                    break;
                }
                my_slots[diag_s * 32u] = inv_piv;
            }

            for (uint s = diag_s + 1u; s < row_end; ++s) {
                uint src = slot_src_idx[s];
                float acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : 0.0f;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = metal::fma(-my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                my_slots[s * 32u] = acc;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint io_off = col * N;
            for (uint piv_r = 0u; piv_r < N; ++piv_r) {
                float b = my_rhs_io[(io_off + row_perm[piv_r]) * 32u];
                if (!metal::isfinite(b)) {
                    ok = 0u;
                    break;
                }
                my_rhs[piv_r * 32u] = b;
            }
            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                uint fs = fwd_ptr[r];
                uint fe = fwd_ptr[r + 1u];
                if (fs == fe) {
                    continue;
                }
                float sum = my_rhs[r * 32u];
                for (uint op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    sum = metal::fma(-my_slots[fo.y * 32u], my_rhs[fo.x * 32u], sum);
                }
                my_rhs[r * 32u] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float sum = my_rhs[k * 32u];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    sum = metal::fma(-my_slots[bo.y * 32u], my_rhs[bo.x * 32u], sum);
                }
                float inv_diag = my_slots[diag_slots[k] * 32u];
                float xk = sum * inv_diag;
                if (!metal::isfinite(xk)) {
                    ok = 0u;
                    break;
                }
                my_rhs[k * 32u] = xk;
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = 0u; piv_c < N; ++piv_c) {
                my_rhs_io[(io_off + col_perm[piv_c]) * 32u] = my_rhs[piv_c * 32u];
            }
        }
    }

    status_out[tid] = ok;
}

kernel void batched_sparse_lu_c32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* slot_row_ptr [[buffer(1)]],
    device const uint* slot_col_idx [[buffer(2)]],
    device const uint* diag_slots [[buffer(3)]],
    device const uint* dot_ptr [[buffer(4)]],
    device const uint2* dot_ops [[buffer(5)]],
    device const uint* fwd_ptr [[buffer(6)]],
    device const uint2* fwd_ops [[buffer(7)]],
    device const uint* back_ptr [[buffer(8)]],
    device const uint2* back_ops [[buffer(9)]],
    device const uint* row_perm [[buffer(10)]],
    device const uint* col_perm [[buffer(11)]],
    device const float2* vals_in [[buffer(12)]],
    device float2* slots [[buffer(13)]],
    device float2* rhs_io [[buffer(14)]],
    device float2* rhs_work [[buffer(15)]],
    device uint* status_out [[buffer(16)]],
    constant BatchedSparseLuParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint slot_lane = p.lane_offset + tid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[tid] == 0u) {
        return;
    }

    const uint g_tid = tid >> 5u;
    const uint sub_tid = tid & 31u;
    device const float2* my_vals = vals_in + (g_tid * p.nnz * 32u) + sub_tid;
    device float2* my_slots = slots + ((slot_lane >> 5u) * p.num_slots * 32u) + (slot_lane & 31u);
    device float2* my_rhs_io = rhs_io + (g_tid * (p.nrhs * N) * 32u) + sub_tid;
    device float2* my_rhs = rhs_work + (g_tid * N * 32u) + sub_tid;

    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint r = 0u; r < N; ++r) {
            uint row_start = slot_row_ptr[r];
            uint diag_s = diag_slots[r];
            uint row_end = slot_row_ptr[r + 1u];

            for (uint s = row_start; s < diag_s; ++s) {
                uint src = slot_src_idx[s];
                float2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = c32_fnma(my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                uint c = slot_col_idx[s];
                float2 q = c32_mul(acc, my_slots[diag_slots[c] * 32u]);
                if (!c32_is_finite(q)) {
                    ok = 0u;
                    break;
                }
                my_slots[s * 32u] = q;
            }
            if (ok == 0u) {
                break;
            }

            {
                uint src = slot_src_idx[diag_s];
                float2 piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = c32_fnma(my_slots[lu.x * 32u], my_slots[lu.y * 32u], piv);
                }
                if (!c32_is_finite(piv)) {
                    ok = 0u;
                    break;
                }
                float piv_abs = c32_abs(piv);
                if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                    ok = 0u;
                    break;
                }
                float2 inv_piv = c32_rcp(piv);
                if (!c32_is_finite(inv_piv)) {
                    ok = 0u;
                    break;
                }
                my_slots[diag_s * 32u] = inv_piv;
            }

            for (uint s = diag_s + 1u; s < row_end; ++s) {
                uint src = slot_src_idx[s];
                float2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = c32_fnma(my_slots[lu.x * 32u], my_slots[lu.y * 32u], acc);
                }
                my_slots[s * 32u] = acc;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint io_off = col * N;
            for (uint piv_r = 0u; piv_r < N; ++piv_r) {
                float2 b = my_rhs_io[(io_off + row_perm[piv_r]) * 32u];
                if (!c32_is_finite(b)) {
                    ok = 0u;
                    break;
                }
                my_rhs[piv_r * 32u] = b;
            }
            if (ok == 0u) {
                break;
            }

            for (uint r = 1u; r < N; ++r) {
                uint fs = fwd_ptr[r];
                uint fe = fwd_ptr[r + 1u];
                if (fs == fe) {
                    continue;
                }
                float2 sum = my_rhs[r * 32u];
                for (uint op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    sum = c32_fnma(my_slots[fo.y * 32u], my_rhs[fo.x * 32u], sum);
                }
                my_rhs[r * 32u] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 sum = my_rhs[k * 32u];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    sum = c32_fnma(my_slots[bo.y * 32u], my_rhs[bo.x * 32u], sum);
                }
                float2 xk = c32_mul(sum, my_slots[diag_slots[k] * 32u]);
                if (!c32_is_finite(xk)) {
                    ok = 0u;
                    break;
                }
                my_rhs[k * 32u] = xk;
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = 0u; piv_c < N; ++piv_c) {
                my_rhs_io[(io_off + col_perm[piv_c]) * 32u] = my_rhs[piv_c * 32u];
            }
        }
    }

    status_out[tid] = ok;
}

inline void coop_barrier() {
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
}

inline bool coop_all_barrier(bool local_ok) {
    bool sg = metal::simd_all(local_ok);
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    return sg;
}

kernel void batched_sparse_lu_coop_f32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint4* elim_lvl_meta [[buffer(2)]],
    device const ushort* piv_lvl_slots [[buffer(3)]],
    device const ushort2* div_lvl_ops [[buffer(4)]],
    device const uint* fma_wave_ptr [[buffer(5)]],
    device const ushort4* fma_wave_ops [[buffer(6)]],
    device const uint* fwd_wave_ptr [[buffer(7)]],
    device const ushort4* fwd_wave_ops [[buffer(8)]],
    device const uint2* back_wave_meta [[buffer(9)]],
    device const ushort* back_scale_rows [[buffer(10)]],
    device const ushort4* back_wave_ops [[buffer(11)]],
    device const uint* row_perm [[buffer(12)]],
    device const uint* col_perm [[buffer(13)]],
    device const uint* inv_col_perm [[buffer(14)]],
    device const uint* csr_row_ptr [[buffer(15)]],
    device const uint* csr_col_idx [[buffer(16)]],
    device const uint* csr_val_pos [[buffer(17)]],
    device const float* vals_in [[buffer(18)]],
    device float* slots [[buffer(19)]],
    device float* rhs_io [[buffer(20)]],
    device uint* status_out [[buffer(21)]],
    device float* berr_out [[buffer(22)]],
    constant BatchedSparseLuParams& p [[buffer(23)]],
    threadgroup float* tg_slots [[threadgroup(0)]],
    threadgroup float* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint tg_size = 32u;
    (void)inv_col_perm;
    (void)csr_row_ptr;
    (void)csr_col_idx;
    (void)csr_val_pos;
    (void)berr_out;

    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    uint ok = 1u;

    if (p.mode == 2u) {
        device const float* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            tg_slots[s] = src_slots[s];
        }
        coop_barrier();
    } else {
        device const float* my_vals = vals_in + slot_cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += tg_size) {
            uint src = slot_src_idx[s];
            float v = (src != 0xFFFFFFFFu) ? my_vals[src] : 0.0f;
            if (!metal::isfinite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = coop_all_barrier(local_ok) ? 1u : 0u;

        if (ok == 1u) {
            for (uint lvl = 0u; lvl < p.num_elim_levels; ++lvl) {
                uint4 cur = elim_lvl_meta[lvl];
                uint4 nxt = elim_lvl_meta[lvl + 1u];

                bool piv_ok = true;
                for (uint i = cur.x + lid; i < nxt.x; i += tg_size) {
                    uint d_slot = piv_lvl_slots[i];
                    float piv = tg_slots[d_slot];
                    if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                        piv_ok = false;
                    } else {
                        float inv_piv = 1.0f / piv;
                        if (!metal::isfinite(inv_piv)) {
                            piv_ok = false;
                        } else {
                            tg_slots[d_slot] = inv_piv;
                        }
                    }
                }
                if (!coop_all_barrier(piv_ok)) {
                    ok = 0u;
                    break;
                }

                if (cur.y < nxt.y) {
                    for (uint op = cur.y + lid; op < nxt.y; op += tg_size) {
                        ushort2 dop = div_lvl_ops[op];
                        tg_slots[dop.y] *= tg_slots[dop.x];
                    }
                    coop_barrier();
                }

                for (uint w = cur.z; w < nxt.z; ++w) {
                    uint os = fma_wave_ptr[w];
                    uint oe = fma_wave_ptr[w + 1u];
                    for (uint op = os + lid; op < oe; op += tg_size) {
                        ushort4 fop = fma_wave_ops[op];
                        tg_slots[fop.x] = metal::fma(-tg_slots[fop.y], tg_slots[fop.z], tg_slots[fop.x]);
                    }
                    coop_barrier();
                }
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += tg_size) {
                float b = my_io[row_perm[piv_r]];
                if (!metal::isfinite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!coop_all_barrier(local_ok)) {
                ok = 0u;
                break;
            }

            for (uint w = 0u; w < p.num_fwd_levels; ++w) {
                uint os = fwd_wave_ptr[w];
                uint oe = fwd_wave_ptr[w + 1u];
                for (uint op = os + lid; op < oe; op += tg_size) {
                    ushort4 fop = fwd_wave_ops[op];
                    tg_rhs[fop.x] = metal::fma(-tg_slots[fop.z], tg_rhs[fop.y], tg_rhs[fop.x]);
                }
                coop_barrier();
            }

            for (uint w = 0u; w < p.num_back_levels; ++w) {
                uint2 cur = back_wave_meta[w];
                uint2 nxt = back_wave_meta[w + 1u];
                if (cur.x < nxt.x) {
                    bool scale_ok = true;
                    for (uint i = cur.x + lid; i < nxt.x; i += tg_size) {
                        uint r = back_scale_rows[i];
                        float xk = tg_rhs[r] * tg_slots[diag_slots[r]];
                        if (!metal::isfinite(xk)) {
                            scale_ok = false;
                        } else {
                            tg_rhs[r] = xk;
                        }
                    }
                    if (!coop_all_barrier(scale_ok)) {
                        ok = 0u;
                        break;
                    }
                }
                if (cur.y < nxt.y) {
                    for (uint op = cur.y + lid; op < nxt.y; op += tg_size) {
                        ushort4 bop = back_wave_ops[op];
                        tg_rhs[bop.x] = metal::fma(-tg_slots[bop.z], tg_rhs[bop.y], tg_rhs[bop.x]);
                    }
                    coop_barrier();
                }
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = lid; piv_c < N; piv_c += tg_size) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}

kernel void batched_sparse_lu_coop_c32(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint4* elim_lvl_meta [[buffer(2)]],
    device const ushort* piv_lvl_slots [[buffer(3)]],
    device const ushort2* div_lvl_ops [[buffer(4)]],
    device const uint* fma_wave_ptr [[buffer(5)]],
    device const ushort4* fma_wave_ops [[buffer(6)]],
    device const uint* fwd_wave_ptr [[buffer(7)]],
    device const ushort4* fwd_wave_ops [[buffer(8)]],
    device const uint2* back_wave_meta [[buffer(9)]],
    device const ushort* back_scale_rows [[buffer(10)]],
    device const ushort4* back_wave_ops [[buffer(11)]],
    device const uint* row_perm [[buffer(12)]],
    device const uint* col_perm [[buffer(13)]],
    device const uint* inv_col_perm [[buffer(14)]],
    device const uint* csr_row_ptr [[buffer(15)]],
    device const uint* csr_col_idx [[buffer(16)]],
    device const uint* csr_val_pos [[buffer(17)]],
    device const float2* vals_in [[buffer(18)]],
    device float2* slots [[buffer(19)]],
    device float2* rhs_io [[buffer(20)]],
    device uint* status_out [[buffer(21)]],
    device float* berr_out [[buffer(22)]],
    constant BatchedSparseLuParams& p [[buffer(23)]],
    threadgroup float2* tg_slots [[threadgroup(0)]],
    threadgroup float2* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint tg_size = 32u;
    (void)inv_col_perm;
    (void)csr_row_ptr;
    (void)csr_col_idx;
    (void)csr_val_pos;
    (void)berr_out;

    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    uint ok = 1u;

    if (p.mode == 2u) {
        device const float2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            tg_slots[s] = src_slots[s];
        }
        coop_barrier();
    } else {
        device const float2* my_vals = vals_in + slot_cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += tg_size) {
            uint src = slot_src_idx[s];
            float2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!c32_is_finite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = coop_all_barrier(local_ok) ? 1u : 0u;

        if (ok == 1u) {
            for (uint lvl = 0u; lvl < p.num_elim_levels; ++lvl) {
                uint4 cur = elim_lvl_meta[lvl];
                uint4 nxt = elim_lvl_meta[lvl + 1u];

                bool piv_ok = true;
                for (uint i = cur.x + lid; i < nxt.x; i += tg_size) {
                    uint d_slot = piv_lvl_slots[i];
                    float2 piv = tg_slots[d_slot];
                    if (!c32_is_finite(piv)) {
                        piv_ok = false;
                    } else {
                        float piv_abs = c32_abs(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            piv_ok = false;
                        } else {
                            float2 inv_piv = c32_rcp(piv);
                            if (!c32_is_finite(inv_piv)) {
                                piv_ok = false;
                            } else {
                                tg_slots[d_slot] = inv_piv;
                            }
                        }
                    }
                }
                if (!coop_all_barrier(piv_ok)) {
                    ok = 0u;
                    break;
                }

                if (cur.y < nxt.y) {
                    bool div_ok = true;
                    for (uint op = cur.y + lid; op < nxt.y; op += tg_size) {
                        ushort2 dop = div_lvl_ops[op];
                        float2 q = c32_mul(tg_slots[dop.y], tg_slots[dop.x]);
                        if (!c32_is_finite(q)) {
                            div_ok = false;
                        }
                        tg_slots[dop.y] = q;
                    }
                    if (!coop_all_barrier(div_ok)) {
                        ok = 0u;
                        break;
                    }
                }

                for (uint w = cur.z; w < nxt.z; ++w) {
                    uint os = fma_wave_ptr[w];
                    uint oe = fma_wave_ptr[w + 1u];
                    for (uint op = os + lid; op < oe; op += tg_size) {
                        ushort4 fop = fma_wave_ops[op];
                        tg_slots[fop.x] = c32_fnma(tg_slots[fop.y], tg_slots[fop.z], tg_slots[fop.x]);
                    }
                    coop_barrier();
                }
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += tg_size) {
                float2 b = my_io[row_perm[piv_r]];
                if (!c32_is_finite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!coop_all_barrier(local_ok)) {
                ok = 0u;
                break;
            }

            for (uint w = 0u; w < p.num_fwd_levels; ++w) {
                uint os = fwd_wave_ptr[w];
                uint oe = fwd_wave_ptr[w + 1u];
                for (uint op = os + lid; op < oe; op += tg_size) {
                    ushort4 fop = fwd_wave_ops[op];
                    tg_rhs[fop.x] = c32_fnma(tg_slots[fop.z], tg_rhs[fop.y], tg_rhs[fop.x]);
                }
                coop_barrier();
            }

            for (uint w = 0u; w < p.num_back_levels; ++w) {
                uint2 cur = back_wave_meta[w];
                uint2 nxt = back_wave_meta[w + 1u];
                if (cur.x < nxt.x) {
                    bool scale_ok = true;
                    for (uint i = cur.x + lid; i < nxt.x; i += tg_size) {
                        uint r = back_scale_rows[i];
                        float2 xk = c32_mul(tg_rhs[r], tg_slots[diag_slots[r]]);
                        if (!c32_is_finite(xk)) {
                            scale_ok = false;
                        } else {
                            tg_rhs[r] = xk;
                        }
                    }
                    if (!coop_all_barrier(scale_ok)) {
                        ok = 0u;
                        break;
                    }
                }
                if (cur.y < nxt.y) {
                    for (uint op = cur.y + lid; op < nxt.y; op += tg_size) {
                        ushort4 bop = back_wave_ops[op];
                        tg_rhs[bop.x] = c32_fnma(tg_slots[bop.z], tg_rhs[bop.y], tg_rhs[bop.x]);
                    }
                    coop_barrier();
                }
            }
            if (ok == 0u) {
                break;
            }

            for (uint piv_c = lid; piv_c < N; piv_c += tg_size) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}
"#;

pub(super) struct BatchedSparseLuPipelines {
    pub(super) f32_pipe: Arc<MetalPipeline>,
    pub(super) c32_pipe: Arc<MetalPipeline>,
    pub(super) ds_pipe: Arc<MetalPipeline>,
    pub(super) dsc_pipe: Arc<MetalPipeline>,
    pub(super) coop_f32_pipe: Arc<MetalPipeline>,
    pub(super) coop_c32_pipe: Arc<MetalPipeline>,
    pub(super) coop_ds_pipe: Arc<MetalPipeline>,
    pub(super) coop_dsc_pipe: Arc<MetalPipeline>,
    pub(super) coop_f32_ir_pipe: Arc<MetalPipeline>,
    pub(super) coop_c32_ir_pipe: Arc<MetalPipeline>,
}

static BATCHED_SPARSE_LU_PIPELINES: OnceLock<Result<BatchedSparseLuPipelines, String>> =
    OnceLock::new();

pub(super) fn batched_sparse_lu_pipelines(
    ctx: &MetalContext,
) -> Result<&'static BatchedSparseLuPipelines, MetalError> {
    get_or_compile_pipelines(&BATCHED_SPARSE_LU_PIPELINES, "batched_sparse_lu", || {
        let [f32_pipe, c32_pipe, coop_f32_pipe, coop_c32_pipe] = compile_exact_pipelines(
            ctx,
            "gemmstone_batched_sparse_lu_f32_c32_v19",
            BATCHED_SPARSE_LU_MSL_F32_C32,
            &[
                "batched_sparse_lu_f32",
                "batched_sparse_lu_c32",
                "batched_sparse_lu_coop_f32",
                "batched_sparse_lu_coop_c32",
            ],
        )?;

        let [
            ds_pipe,
            dsc_pipe,
            coop_ds_pipe,
            coop_dsc_pipe,
            coop_f32_ir_pipe,
            coop_c32_ir_pipe,
        ] = compile_ds_pipelines(
            ctx,
            "gemmstone_batched_sparse_lu_ds_dsc_v26",
            BATCHED_SPARSE_LU_MSL_DS_DSC_BODY,
            &[
                "batched_sparse_lu_ds",
                "batched_sparse_lu_dsc",
                "batched_sparse_lu_coop_ds",
                "batched_sparse_lu_coop_dsc",
                "batched_sparse_lu_coop_f32_ir",
                "batched_sparse_lu_coop_c32_ir",
            ],
        )?;

        Ok(BatchedSparseLuPipelines {
            f32_pipe,
            c32_pipe,
            ds_pipe,
            dsc_pipe,
            coop_f32_pipe,
            coop_c32_pipe,
            coop_ds_pipe,
            coop_dsc_pipe,
            coop_f32_ir_pipe,
            coop_c32_ir_pipe,
        })
    })
}
