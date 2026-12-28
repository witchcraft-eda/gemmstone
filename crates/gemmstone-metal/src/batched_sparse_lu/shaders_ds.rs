//! Double-single (`float2` / `ds_complex2`) and mixed-precision GPU iterative-refinement MSL
//! kernels for [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

pub(super) const BATCHED_SPARSE_LU_MSL_DS_DSC_BODY: &str = r#"
typedef ds_complex ds_complex2;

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
static_assert(sizeof(float2) == 8 && alignof(float2) == 8, "ds_float2 ABI");
static_assert(sizeof(ds_complex2) == 16 && alignof(ds_complex2) == 8, "ds_complex2 ABI");

inline bool ds_is_finite(float2 v) {
    return metal::isfinite(v.x) && metal::isfinite(v.y);
}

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

inline float2 ds_mul_fast(float2 a, float2 b) {
    float p_hi = a.x * b.x;
    float p_lo = metal::fma(a.x, b.x, -p_hi);
    float c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p_lo));
    float r_hi = p_hi + c;
    float r_lo = c - (r_hi - p_hi);
    return float2(r_hi, r_lo);
}

inline float2 ds_sub_fast(float2 a, float2 b) {
    float s = a.x - b.x;
    float bb = s - a.x;
    float e = (a.x - (s - bb)) - (b.x + bb);
    float t = e + (a.y - b.y);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_add_fast(float2 a, float2 b) {
    float s = a.x + b.x;
    float bb = s - a.x;
    float e = (a.x - (s - bb)) + (b.x - bb);
    float t = e + (a.y + b.y);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_fma_fast(float2 dv, float2 lv, float2 uv) {
    float p_hi = lv.x * uv.x;
    float p_lo = metal::fma(lv.x, uv.x, -p_hi);
    float p_c = metal::fma(lv.x, uv.y, metal::fma(lv.y, uv.x, p_lo));
    float s = dv.x + p_hi;
    float bb = s - dv.x;
    float e = (dv.x - (s - bb)) + (p_hi - bb);
    float t = e + (dv.y + p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_fnma_fast(float2 dv, float2 lv, float2 uv) {
    float p_hi = lv.x * uv.x;
    float p_lo = metal::fma(lv.x, uv.x, -p_hi);
    float p_c = metal::fma(lv.x, uv.y, metal::fma(lv.y, uv.x, p_lo));
    float s = dv.x - p_hi;
    float bb = s - dv.x;
    float e = (dv.x - (s - bb)) - (p_hi + bb);
    float t = e + (dv.y - p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 ds_rcp_fast(float2 b) {
    float q1 = 1.0f / b.x;
    float p1_hi = q1 * b.x;
    float p1_lo = metal::fma(q1, b.x, -p1_hi);
    float c1 = metal::fma(q1, b.y, p1_lo);
    // `|1 - p1_hi| <= 2^-23`, so `(1 - p1_hi)` is exact by Sterbenz's lemma and one Newton
    // correction reaches full ~47-48 bit double-single mantissa precision.
    float r1 = (1.0f - p1_hi) - c1;
    float q2 = r1 * q1;
    float r_hi = q1 + q2;
    float r_lo = q2 - (r_hi - q1);
    return float2(r_hi, r_lo);
}

inline ds_complex2 dsc_mul_fast(ds_complex2 a, ds_complex2 b) {
    float2 re = ds_sub_fast(ds_mul_fast(a.re, b.re), ds_mul_fast(a.im, b.im));
    float2 im = ds_add_fast(ds_mul_fast(a.re, b.im), ds_mul_fast(a.im, b.re));
    return dsc_make(re, im);
}

inline ds_complex2 dsc_fnma_fast(ds_complex2 dv, ds_complex2 lv, ds_complex2 uv) {
    float2 re = ds_fma_fast(ds_fnma_fast(dv.re, lv.re, uv.re), lv.im, uv.im);
    float2 im = ds_fnma_fast(ds_fnma_fast(dv.im, lv.re, uv.im), lv.im, uv.re);
    return dsc_make(re, im);
}

inline ds_complex2 dsc_add_fast(ds_complex2 a, ds_complex2 b) {
    return dsc_make(ds_add_fast(a.re, b.re), ds_add_fast(a.im, b.im));
}

inline ds_complex2 dsc_sub_fast(ds_complex2 a, ds_complex2 b) {
    return dsc_make(ds_sub_fast(a.re, b.re), ds_sub_fast(a.im, b.im));
}

inline bool c32_is_finite_ir(float2 z) {
    return metal::isfinite(z.x) && metal::isfinite(z.y);
}

inline float c32_abs_ir(float2 z) {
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

inline float2 c32_mul_ir(float2 a, float2 b) {
    float re = metal::fma(a.x, b.x, -(a.y * b.y));
    float im = metal::fma(a.x, b.y, a.y * b.x);
    return float2(re, im);
}

inline float2 c32_fnma_ir(float2 a, float2 b, float2 c) {
    float tr = metal::fma(-a.x, b.x, c.x);
    float re = metal::fma(a.y, b.y, tr);
    float ti = metal::fma(-a.x, b.y, c.y);
    float im = metal::fma(-a.y, b.x, ti);
    return float2(re, im);
}

inline float2 c32_rcp_ir(float2 b) {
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

kernel void batched_sparse_lu_ds(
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
                    acc = ds_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                uint c = slot_col_idx[s];
                my_slots[s * 32u] = ds_mul_fast(acc, my_slots[diag_slots[c] * 32u]);
            }

            {
                uint src = slot_src_idx[diag_s];
                float2 piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : float2(0.0f, 0.0f);
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = ds_fnma_fast(piv, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                if (!ds_is_finite(piv) || piv.x == 0.0f || metal::fabs(piv.x) < min_piv) {
                    ok = 0u;
                    break;
                }
                float2 inv_piv = ds_rcp_fast(piv);
                if (!ds_is_finite(inv_piv)) {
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
                    acc = ds_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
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
                if (!ds_is_finite(b)) {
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
                    sum = ds_fnma_fast(sum, my_slots[fo.y * 32u], my_rhs[fo.x * 32u]);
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
                    sum = ds_fnma_fast(sum, my_slots[bo.y * 32u], my_rhs[bo.x * 32u]);
                }
                float2 xk = ds_mul_fast(sum, my_slots[diag_slots[k] * 32u]);
                if (!ds_is_finite(xk)) {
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

kernel void batched_sparse_lu_dsc(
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
    device const ds_complex2* vals_in [[buffer(12)]],
    device ds_complex2* slots [[buffer(13)]],
    device ds_complex2* rhs_io [[buffer(14)]],
    device ds_complex2* rhs_work [[buffer(15)]],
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
    const ds_complex2 zero_z = dsc_make(float2(0.0f, 0.0f), float2(0.0f, 0.0f));

    if (p.mode == 2u && status_out[tid] == 0u) {
        return;
    }

    const uint g_tid = tid >> 5u;
    const uint sub_tid = tid & 31u;
    device const ds_complex2* my_vals = vals_in + (g_tid * p.nnz * 32u) + sub_tid;
    device ds_complex2* my_slots = slots + ((slot_lane >> 5u) * p.num_slots * 32u) + (slot_lane & 31u);
    device ds_complex2* my_rhs_io = rhs_io + (g_tid * (p.nrhs * N) * 32u) + sub_tid;
    device ds_complex2* my_rhs = rhs_work + (g_tid * N * 32u) + sub_tid;

    uint ok = 1u;

    if (p.mode != 2u) {
        for (uint r = 0u; r < N; ++r) {
            uint row_start = slot_row_ptr[r];
            uint diag_s = diag_slots[r];
            uint row_end = slot_row_ptr[r + 1u];

            for (uint s = row_start; s < diag_s; ++s) {
                uint src = slot_src_idx[s];
                ds_complex2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : zero_z;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = dsc_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                uint c = slot_col_idx[s];
                ds_complex2 q = dsc_mul_fast(acc, my_slots[diag_slots[c] * 32u]);
                if (!dsc_is_finite(q)) {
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
                ds_complex2 piv = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : zero_z;
                uint ds = dot_ptr[diag_s];
                uint de = dot_ptr[diag_s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    piv = dsc_fnma_fast(piv, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                if (!dsc_is_finite(piv)) {
                    ok = 0u;
                    break;
                }
                float piv_abs = dsc_piv_abs(piv);
                if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                    ok = 0u;
                    break;
                }
                ds_complex2 inv_piv = dsc_div(dsc_make(float2(1.0f, 0.0f), float2(0.0f, 0.0f)), piv);
                if (!dsc_is_finite(inv_piv)) {
                    ok = 0u;
                    break;
                }
                my_slots[diag_s * 32u] = inv_piv;
            }

            for (uint s = diag_s + 1u; s < row_end; ++s) {
                uint src = slot_src_idx[s];
                ds_complex2 acc = (src != 0xFFFFFFFFu) ? my_vals[src * 32u] : zero_z;
                uint ds = dot_ptr[s];
                uint de = dot_ptr[s + 1u];
                for (uint op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    acc = dsc_fnma_fast(acc, my_slots[lu.x * 32u], my_slots[lu.y * 32u]);
                }
                my_slots[s * 32u] = acc;
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            uint io_off = col * N;
            for (uint piv_r = 0u; piv_r < N; ++piv_r) {
                ds_complex2 b = my_rhs_io[(io_off + row_perm[piv_r]) * 32u];
                if (!dsc_is_finite(b)) {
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
                ds_complex2 sum = my_rhs[r * 32u];
                for (uint op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    sum = dsc_fnma_fast(sum, my_slots[fo.y * 32u], my_rhs[fo.x * 32u]);
                }
                my_rhs[r * 32u] = sum;
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                ds_complex2 sum = my_rhs[k * 32u];
                uint bs = back_ptr[step];
                uint be = back_ptr[step + 1u];
                for (uint op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    sum = dsc_fnma_fast(sum, my_slots[bo.y * 32u], my_rhs[bo.x * 32u]);
                }
                ds_complex2 xk = dsc_mul_fast(sum, my_slots[diag_slots[k] * 32u]);
                if (!dsc_is_finite(xk)) {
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

inline float coop_max_barrier(float local_v) {
    float sg = metal::simd_max(local_v);
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    return sg;
}

kernel void batched_sparse_lu_coop_ds(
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

    device const float2* my_vals = vals_in + slot_cid * p.nnz;
    uint ok = 1u;
    uint verified = 0u;
    float final_berr = 1.0f;

    if (p.mode == 2u) {
        device const float2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            tg_slots[s] = src_slots[s];
        }
        coop_barrier();
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += tg_size) {
            uint src = slot_src_idx[s];
            float2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!ds_is_finite(v)) {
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
                    if (!ds_is_finite(piv) || piv.x == 0.0f || metal::fabs(piv.x) < min_piv) {
                        piv_ok = false;
                    } else {
                        float2 inv_piv = ds_rcp_fast(piv);
                        if (!ds_is_finite(inv_piv)) {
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
                        tg_slots[dop.y] = ds_mul_fast(tg_slots[dop.y], tg_slots[dop.x]);
                    }
                    coop_barrier();
                }

                for (uint w = cur.z; w < nxt.z; ++w) {
                    uint os = fma_wave_ptr[w];
                    uint oe = fma_wave_ptr[w + 1u];
                    for (uint op = os + lid; op < oe; op += tg_size) {
                        ushort4 fop = fma_wave_ops[op];
                        tg_slots[fop.x] = ds_fnma_fast(tg_slots[fop.x], tg_slots[fop.y], tg_slots[fop.z]);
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
                if (!ds_is_finite(b)) {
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
                    tg_rhs[fop.x] = ds_fnma_fast(tg_rhs[fop.x], tg_slots[fop.z], tg_rhs[fop.y]);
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
                        float2 xk = ds_mul_fast(tg_rhs[r], tg_slots[diag_slots[r]]);
                        if (!ds_is_finite(xk)) {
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
                        tg_rhs[bop.x] = ds_fnma_fast(tg_rhs[bop.x], tg_slots[bop.z], tg_rhs[bop.y]);
                    }
                    coop_barrier();
                }
            }
            if (ok == 0u) {
                break;
            }

            if (p.nrhs == 1u && p.target_berr_f32 >= 1.0e-13f) {
                float local_max_berr = 0.0f;
                for (uint row = lid; row < N; row += tg_size) {
                    float2 bi = my_io[row];
                    float2 ax = float2(0.0f, 0.0f);
                    float m = metal::fabs(bi.x);
                    uint rs = csr_row_ptr[row];
                    uint re = csr_row_ptr[row + 1u];
                    for (uint pos = rs; pos < re; ++pos) {
                        uint c = csr_col_idx[pos];
                        uint vp = (p.has_val_pos != 0u) ? csr_val_pos[pos] : pos;
                        float2 a = my_vals[vp];
                        float2 xj = tg_rhs[c];
                        ax = ds_fma_fast(ax, a, xj);
                        m = metal::fma(metal::fabs(a.x), metal::fabs(xj.x), m);
                    }
                    float2 ri = ds_sub_fast(bi, ax);
                    if (!ds_is_finite(ri)) {
                        local_max_berr = INFINITY;
                    } else {
                        float ra = metal::fabs(ri.x);
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                    }
                }
                float max_berr = coop_max_barrier(local_max_berr);
                if (metal::isfinite(max_berr) && max_berr <= 0.5f * p.target_berr_f32) {
                    verified = 1u;
                    final_berr = max_berr;
                }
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
        if (ok == 1u) {
            berr_out[cid] = final_berr;
            status_out[cid] = (verified != 0u) ? 3u : 1u;
        } else {
            status_out[cid] = 0u;
        }
    }
}

kernel void batched_sparse_lu_coop_dsc(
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
    device const ds_complex2* vals_in [[buffer(18)]],
    device ds_complex2* slots [[buffer(19)]],
    device ds_complex2* rhs_io [[buffer(20)]],
    device uint* status_out [[buffer(21)]],
    device float* berr_out [[buffer(22)]],
    constant BatchedSparseLuParams& p [[buffer(23)]],
    threadgroup ds_complex2* tg_slots [[threadgroup(0)]],
    threadgroup ds_complex2* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint tg_size = 32u;
    (void)inv_col_perm;

    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;
    const ds_complex2 zero_z = dsc_make(float2(0.0f, 0.0f), float2(0.0f, 0.0f));

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    device const ds_complex2* my_vals = vals_in + slot_cid * p.nnz;
    uint ok = 1u;
    uint verified = 0u;
    float final_berr = 1.0f;

    if (p.mode == 2u) {
        device const ds_complex2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            tg_slots[s] = src_slots[s];
        }
        coop_barrier();
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += tg_size) {
            uint src = slot_src_idx[s];
            ds_complex2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : zero_z;
            if (!dsc_is_finite(v)) {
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
                    ds_complex2 piv = tg_slots[d_slot];
                    if (!dsc_is_finite(piv)) {
                        piv_ok = false;
                    } else {
                        float piv_abs = dsc_piv_abs(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            piv_ok = false;
                        } else {
                            ds_complex2 inv_piv = dsc_div(dsc_make(float2(1.0f, 0.0f), float2(0.0f, 0.0f)), piv);
                            if (!dsc_is_finite(inv_piv)) {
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
                        ds_complex2 q = dsc_mul_fast(tg_slots[dop.y], tg_slots[dop.x]);
                        if (!dsc_is_finite(q)) {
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
                        tg_slots[fop.x] = dsc_fnma_fast(tg_slots[fop.x], tg_slots[fop.y], tg_slots[fop.z]);
                    }
                    coop_barrier();
                }
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device ds_complex2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += tg_size) {
                ds_complex2 b = my_io[row_perm[piv_r]];
                if (!dsc_is_finite(b)) {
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
                    tg_rhs[fop.x] = dsc_fnma_fast(tg_rhs[fop.x], tg_slots[fop.z], tg_rhs[fop.y]);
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
                        ds_complex2 xk = dsc_mul_fast(tg_rhs[r], tg_slots[diag_slots[r]]);
                        if (!dsc_is_finite(xk)) {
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
                        tg_rhs[bop.x] = dsc_fnma_fast(tg_rhs[bop.x], tg_slots[bop.z], tg_rhs[bop.y]);
                    }
                    coop_barrier();
                }
            }
            if (ok == 0u) {
                break;
            }

            if (p.nrhs == 1u && p.target_berr_f32 >= 1.0e-13f) {
                float local_max_berr = 0.0f;
                for (uint row = lid; row < N; row += tg_size) {
                    ds_complex2 bi = my_io[row];
                    ds_complex2 ax = zero_z;
                    float m = c32_abs_ir(float2(bi.re.x, bi.im.x));
                    uint rs = csr_row_ptr[row];
                    uint re = csr_row_ptr[row + 1u];
                    for (uint pos = rs; pos < re; ++pos) {
                        uint c = csr_col_idx[pos];
                        uint vp = (p.has_val_pos != 0u) ? csr_val_pos[pos] : pos;
                        ds_complex2 a = my_vals[vp];
                        ds_complex2 xj = tg_rhs[c];
                        ax = dsc_add_fast(ax, dsc_mul_fast(a, xj));
                        m = metal::fma(
                            c32_abs_ir(float2(a.re.x, a.im.x)),
                            c32_abs_ir(float2(xj.re.x, xj.im.x)),
                            m
                        );
                    }
                    ds_complex2 ri = dsc_sub_fast(bi, ax);
                    if (!dsc_is_finite(ri)) {
                        local_max_berr = INFINITY;
                    } else {
                        float ra = c32_abs_ir(float2(ri.re.x, ri.im.x));
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                    }
                }
                float max_berr = coop_max_barrier(local_max_berr);
                if (metal::isfinite(max_berr) && max_berr <= 0.5f * p.target_berr_f32) {
                    verified = 1u;
                    final_berr = max_berr;
                }
            }

            for (uint piv_c = lid; piv_c < N; piv_c += tg_size) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device ds_complex2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        if (ok == 1u) {
            berr_out[cid] = final_berr;
            status_out[cid] = (verified != 0u) ? 3u : 1u;
        } else {
            status_out[cid] = 0u;
        }
    }
}

kernel void batched_sparse_lu_coop_f32_ir(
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
    device const uint* inv_row_perm [[buffer(14)]],
    device const uint* csr_row_ptr [[buffer(15)]],
    device const uint* csr_col_idx [[buffer(16)]],
    device const uint* csr_val_pos [[buffer(17)]],
    device const float2* vals_in [[buffer(18)]],
    device float* slots [[buffer(19)]],
    device float2* rhs_io [[buffer(20)]],
    device uint* status_out [[buffer(21)]],
    device float* berr_out [[buffer(22)]],
    constant BatchedSparseLuParams& p [[buffer(23)]],
    threadgroup float* tg_slots [[threadgroup(0)]],
    threadgroup float* tg_rhs [[threadgroup(1)]],
    threadgroup float2* tg_x [[threadgroup(2)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint tg_size = 32u;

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

    device const float2* my_vals = vals_in + slot_cid * p.nnz;
    uint ok = 1u;
    uint polished = 0u;
    uint verified = 0u;
    float final_berr = 1.0f;

    if (p.mode == 2u) {
        device const float* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            tg_slots[s] = src_slots[s];
        }
        coop_barrier();
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += tg_size) {
            uint src = slot_src_idx[s];
            float2 v_ds = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!ds_is_finite(v_ds)) {
                local_ok = false;
            }
            tg_slots[s] = v_ds.x;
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
        const float stop_tol = (p.target_berr_f32 >= 1.0e-13f) ? (0.5f * p.target_berr_f32) : p.target_berr_f32;
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += tg_size) {
                float2 b_ds = my_io[row_perm[piv_r]];
                if (!ds_is_finite(b_ds)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b_ds.x;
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

            for (uint k = lid; k < N; k += tg_size) {
                tg_x[col_perm[k]] = float2(tg_rhs[k], 0.0f);
            }
            coop_barrier();

            const uint MAX_IR_ITERS = 8u;
            float prev_berr = INFINITY;

            for (uint ir = 0u; ir < MAX_IR_ITERS; ++ir) {
                float local_max_berr = 0.0f;
                for (uint row = lid; row < N; row += tg_size) {
                    float2 bi = my_io[row];
                    float2 ax = float2(0.0f, 0.0f);
                    float m = metal::fabs(bi.x);
                    uint rs = csr_row_ptr[row];
                    uint re = csr_row_ptr[row + 1u];
                    for (uint pos = rs; pos < re; ++pos) {
                        uint c = csr_col_idx[pos];
                        uint vp = (p.has_val_pos != 0u) ? csr_val_pos[pos] : pos;
                        float2 a = my_vals[vp];
                        float2 xj = tg_x[c];
                        ax = ds_fma_fast(ax, a, xj);
                        m = metal::fma(metal::fabs(a.x), metal::fabs(xj.x), m);
                    }
                    float2 ri = ds_sub_fast(bi, ax);
                    if (!ds_is_finite(ri)) {
                        local_max_berr = INFINITY;
                        tg_rhs[inv_row_perm[row]] = 0.0f;
                    } else {
                        float ra = metal::fabs(ri.x);
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                        tg_rhs[inv_row_perm[row]] = ri.x;
                    }
                }
                float max_berr = coop_max_barrier(local_max_berr);
                if (!metal::isfinite(max_berr)) {
                    ok = 0u;
                    break;
                }
                final_berr = max_berr;
                if (max_berr <= stop_tol) {
                    if (p.nrhs == 1u && p.target_berr_f32 >= 1.0e-13f) {
                        verified = 1u;
                    }
                    break;
                }
                if (ir >= 1u && max_berr >= prev_berr * 0.95f) {
                    break;
                }
                prev_berr = max_berr;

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
                            float dxk = tg_rhs[r] * tg_slots[diag_slots[r]];
                            if (!metal::isfinite(dxk)) {
                                scale_ok = false;
                            } else {
                                tg_rhs[r] = dxk;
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

                for (uint k = lid; k < N; k += tg_size) {
                    uint oc = col_perm[k];
                    tg_x[oc] = ds_add_fast(tg_x[oc], float2(tg_rhs[k], 0.0f));
                }
                polished = 1u;
                coop_barrier();
            }
            if (ok == 0u) {
                break;
            }

            for (uint i = lid; i < N; i += tg_size) {
                my_io[i] = tg_x[i];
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
        if (ok == 1u) {
            berr_out[cid] = final_berr;
            status_out[cid] = (verified != 0u) ? (3u + polished) : (1u + polished);
        } else {
            status_out[cid] = 0u;
        }
    }
}

kernel void batched_sparse_lu_coop_c32_ir(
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
    device const uint* inv_row_perm [[buffer(14)]],
    device const uint* csr_row_ptr [[buffer(15)]],
    device const uint* csr_col_idx [[buffer(16)]],
    device const uint* csr_val_pos [[buffer(17)]],
    device const ds_complex2* vals_in [[buffer(18)]],
    device float2* slots [[buffer(19)]],
    device ds_complex2* rhs_io [[buffer(20)]],
    device uint* status_out [[buffer(21)]],
    device float* berr_out [[buffer(22)]],
    constant BatchedSparseLuParams& p [[buffer(23)]],
    threadgroup float2* tg_slots [[threadgroup(0)]],
    threadgroup float2* tg_rhs [[threadgroup(1)]],
    threadgroup ds_complex2* tg_x [[threadgroup(2)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint tg_size = 32u;

    if (cid >= p.batch_size) {
        return;
    }

    const uint N = p.n;
    const uint num_slots = p.num_slots;
    const uint slot_cid = p.lane_offset + cid;
    const float min_piv = p.min_pivot_f32;
    const ds_complex2 zero_z = dsc_make(float2(0.0f, 0.0f), float2(0.0f, 0.0f));

    if (p.mode == 2u && status_out[cid] == 0u) {
        return;
    }

    device const ds_complex2* my_vals = vals_in + slot_cid * p.nnz;
    uint ok = 1u;
    uint polished = 0u;
    uint verified = 0u;
    float final_berr = 1.0f;

    if (p.mode == 2u) {
        device const float2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += tg_size) {
            tg_slots[s] = src_slots[s];
        }
        coop_barrier();
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += tg_size) {
            uint src = slot_src_idx[s];
            ds_complex2 v_ds = (src != 0xFFFFFFFFu) ? my_vals[src] : zero_z;
            if (!dsc_is_finite(v_ds)) {
                local_ok = false;
            }
            tg_slots[s] = float2(v_ds.re.x, v_ds.im.x);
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
                    if (!c32_is_finite_ir(piv)) {
                        piv_ok = false;
                    } else {
                        float piv_abs = c32_abs_ir(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            piv_ok = false;
                        } else {
                            float2 inv_piv = c32_rcp_ir(piv);
                            if (!c32_is_finite_ir(inv_piv)) {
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
                        float2 q = c32_mul_ir(tg_slots[dop.y], tg_slots[dop.x]);
                        if (!c32_is_finite_ir(q)) {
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
                        tg_slots[fop.x] = c32_fnma_ir(tg_slots[fop.y], tg_slots[fop.z], tg_slots[fop.x]);
                    }
                    coop_barrier();
                }
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        const float stop_tol = (p.target_berr_f32 >= 1.0e-13f) ? (0.5f * p.target_berr_f32) : p.target_berr_f32;
        for (uint col = 0u; col < p.nrhs; ++col) {
            device ds_complex2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += tg_size) {
                ds_complex2 b_ds = my_io[row_perm[piv_r]];
                if (!dsc_is_finite(b_ds)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = float2(b_ds.re.x, b_ds.im.x);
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
                    tg_rhs[fop.x] = c32_fnma_ir(tg_slots[fop.z], tg_rhs[fop.y], tg_rhs[fop.x]);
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
                        float2 xk = c32_mul_ir(tg_rhs[r], tg_slots[diag_slots[r]]);
                        if (!c32_is_finite_ir(xk)) {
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
                        tg_rhs[bop.x] = c32_fnma_ir(tg_slots[bop.z], tg_rhs[bop.y], tg_rhs[bop.x]);
                    }
                    coop_barrier();
                }
            }
            if (ok == 0u) {
                break;
            }

            for (uint k = lid; k < N; k += tg_size) {
                float2 xk = tg_rhs[k];
                tg_x[col_perm[k]] = dsc_make(float2(xk.x, 0.0f), float2(xk.y, 0.0f));
            }
            coop_barrier();

            const uint MAX_IR_ITERS = 8u;
            float prev_berr = INFINITY;

            for (uint ir = 0u; ir < MAX_IR_ITERS; ++ir) {
                float local_max_berr = 0.0f;
                for (uint row = lid; row < N; row += tg_size) {
                    ds_complex2 bi = my_io[row];
                    ds_complex2 ax = zero_z;
                    float m = c32_abs_ir(float2(bi.re.x, bi.im.x));
                    uint rs = csr_row_ptr[row];
                    uint re = csr_row_ptr[row + 1u];
                    for (uint pos = rs; pos < re; ++pos) {
                        uint c = csr_col_idx[pos];
                        uint vp = (p.has_val_pos != 0u) ? csr_val_pos[pos] : pos;
                        ds_complex2 a = my_vals[vp];
                        ds_complex2 xj = tg_x[c];
                        ax = dsc_add_fast(ax, dsc_mul_fast(a, xj));
                        m = metal::fma(
                            c32_abs_ir(float2(a.re.x, a.im.x)),
                            c32_abs_ir(float2(xj.re.x, xj.im.x)),
                            m
                        );
                    }
                    ds_complex2 ri = dsc_sub_fast(bi, ax);
                    if (!dsc_is_finite(ri)) {
                        local_max_berr = INFINITY;
                        tg_rhs[inv_row_perm[row]] = float2(0.0f, 0.0f);
                    } else {
                        float2 r_hi = float2(ri.re.x, ri.im.x);
                        float ra = c32_abs_ir(r_hi);
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                        tg_rhs[inv_row_perm[row]] = r_hi;
                    }
                }
                float max_berr = coop_max_barrier(local_max_berr);
                if (!metal::isfinite(max_berr)) {
                    ok = 0u;
                    break;
                }
                final_berr = max_berr;
                if (max_berr <= stop_tol) {
                    if (p.nrhs == 1u && p.target_berr_f32 >= 1.0e-13f) {
                        verified = 1u;
                    }
                    break;
                }
                if (ir >= 1u && max_berr >= prev_berr * 0.95f) {
                    break;
                }
                prev_berr = max_berr;

                for (uint w = 0u; w < p.num_fwd_levels; ++w) {
                    uint os = fwd_wave_ptr[w];
                    uint oe = fwd_wave_ptr[w + 1u];
                    for (uint op = os + lid; op < oe; op += tg_size) {
                        ushort4 fop = fwd_wave_ops[op];
                        tg_rhs[fop.x] = c32_fnma_ir(tg_slots[fop.z], tg_rhs[fop.y], tg_rhs[fop.x]);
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
                            float2 dxk = c32_mul_ir(tg_rhs[r], tg_slots[diag_slots[r]]);
                            if (!c32_is_finite_ir(dxk)) {
                                scale_ok = false;
                            } else {
                                tg_rhs[r] = dxk;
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
                            tg_rhs[bop.x] = c32_fnma_ir(tg_slots[bop.z], tg_rhs[bop.y], tg_rhs[bop.x]);
                        }
                        coop_barrier();
                    }
                }
                if (ok == 0u) {
                    break;
                }

                for (uint k = lid; k < N; k += tg_size) {
                    uint oc = col_perm[k];
                    float2 dxk = tg_rhs[k];
                    tg_x[oc] = dsc_add_fast(
                        tg_x[oc],
                        dsc_make(float2(dxk.x, 0.0f), float2(dxk.y, 0.0f))
                    );
                }
                polished = 1u;
                coop_barrier();
            }
            if (ok == 0u) {
                break;
            }

            for (uint i = lid; i < N; i += tg_size) {
                my_io[i] = tg_x[i];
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
        if (ok == 1u) {
            berr_out[cid] = final_berr;
            status_out[cid] = (verified != 0u) ? (3u + polished) : (1u + polished);
        } else {
            status_out[cid] = 0u;
        }
    }
}
"#;
