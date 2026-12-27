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
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static_assert(sizeof(ushort2) == 4 && alignof(ushort2) == 4, "ushort2 ABI");
static_assert(sizeof(ushort4) == 8 && alignof(ushort4) == 8, "ushort4 ABI");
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
    float t1_hi = p1_hi + c1;
    float t1_lo = c1 - (t1_hi - p1_hi);
    float2 r1 = ds_sub_fast(float2(1.0f, 0.0f), float2(t1_hi, t1_lo));
    float q2 = r1.x * q1;
    float p2_hi = q2 * b.x;
    float p2_lo = metal::fma(q2, b.x, -p2_hi);
    float c2 = metal::fma(q2, b.y, p2_lo);
    float t2_hi = p2_hi + c2;
    float t2_lo = c2 - (t2_hi - p2_hi);
    float2 r2 = ds_sub_fast(r1, float2(t2_hi, t2_lo));
    float q3 = r2.x * q1;
    float s = q1 + q2;
    float e = q2 - (s - q1);
    return ds_add_fast(float2(s, e), float2(q3, 0.0f));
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

kernel void batched_sparse_lu_coop_ds(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const float2* vals_in [[buffer(10)]],
    device float2* slots [[buffer(11)]],
    device float2* rhs_io [[buffer(12)]],
    device uint* status_out [[buffer(13)]],
    constant BatchedSparseLuParams& p [[buffer(14)]],
    threadgroup float2* tg_slots [[threadgroup(0)]],
    threadgroup float2* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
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
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        device const float2* my_vals = vals_in + cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            float2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!ds_is_finite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float2 inv_piv = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    float2 piv = tg_slots[d_slot];
                    if (!ds_is_finite(piv) || piv.x == 0.0f || metal::fabs(piv.x) < min_piv) {
                        step_ok = 0u;
                    } else {
                        inv_piv = ds_rcp_fast(piv);
                        if (!ds_is_finite(inv_piv)) {
                            step_ok = 0u;
                        } else {
                            tg_slots[d_slot] = inv_piv;
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        tg_slots[l_slot] = ds_mul_fast(tg_slots[l_slot], inv_piv);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = ds_fnma_fast(
                            tg_slots[fop.x],
                            tg_slots[fop.y],
                            tg_slots[fop.z]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                float2 b = my_io[row_perm[piv_r]];
                if (!ds_is_finite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float2 yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : float2(0.0f, 0.0f), 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = ds_fnma_fast(tg_rhs[lo.x], tg_slots[lo.y], yk);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 xk = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = ds_mul_fast(tg_rhs[k], tg_slots[diag_slots[k]]);
                    if (!ds_is_finite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_rhs[k] = xk;
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = ds_fnma_fast(tg_rhs[uo.x], tg_slots[uo.y], xk);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint piv_c = lid; piv_c < N; piv_c += 32u) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}

kernel void batched_sparse_lu_coop_dsc(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const ds_complex2* vals_in [[buffer(10)]],
    device ds_complex2* slots [[buffer(11)]],
    device ds_complex2* rhs_io [[buffer(12)]],
    device uint* status_out [[buffer(13)]],
    constant BatchedSparseLuParams& p [[buffer(14)]],
    threadgroup ds_complex2* tg_slots [[threadgroup(0)]],
    threadgroup ds_complex2* tg_rhs [[threadgroup(1)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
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

    uint ok = 1u;

    if (p.mode == 2u) {
        device const ds_complex2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        device const ds_complex2* my_vals = vals_in + cid * p.nnz;
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            ds_complex2 v = (src != 0xFFFFFFFFu) ? my_vals[src] : zero_z;
            if (!dsc_is_finite(v)) {
                local_ok = false;
            }
            tg_slots[s] = v;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                ds_complex2 inv_piv = zero_z;
                uint step_ok = 1u;
                if (lid == 0u) {
                    ds_complex2 piv = tg_slots[d_slot];
                    if (!dsc_is_finite(piv)) {
                        step_ok = 0u;
                    } else {
                        float piv_abs = dsc_piv_abs(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            step_ok = 0u;
                        } else {
                            inv_piv = dsc_div(dsc_make(float2(1.0f, 0.0f), float2(0.0f, 0.0f)), piv);
                            if (!dsc_is_finite(inv_piv)) {
                                step_ok = 0u;
                            } else {
                                tg_slots[d_slot] = inv_piv;
                            }
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = dsc_make(
                    metal::simd_broadcast(inv_piv.re, 0u),
                    metal::simd_broadcast(inv_piv.im, 0u)
                );

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    bool div_ok = true;
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        ds_complex2 q = dsc_mul_fast(tg_slots[l_slot], inv_piv);
                        if (!dsc_is_finite(q)) {
                            div_ok = false;
                        }
                        tg_slots[l_slot] = q;
                    }
                    if (!metal::simd_all(div_ok)) {
                        ok = 0u;
                        break;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = dsc_fnma_fast(
                            tg_slots[fop.x],
                            tg_slots[fop.y],
                            tg_slots[fop.z]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device ds_complex2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                ds_complex2 b = my_io[row_perm[piv_r]];
                if (!dsc_is_finite(b)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                ds_complex2 yk_local = (lid == 0u) ? tg_rhs[k] : zero_z;
                ds_complex2 yk = dsc_make(
                    metal::simd_broadcast(yk_local.re, 0u),
                    metal::simd_broadcast(yk_local.im, 0u)
                );
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = dsc_fnma_fast(tg_rhs[lo.x], tg_slots[lo.y], yk);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                ds_complex2 xk = zero_z;
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = dsc_mul_fast(tg_rhs[k], tg_slots[diag_slots[k]]);
                    if (!dsc_is_finite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_rhs[k] = xk;
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = dsc_make(
                        metal::simd_broadcast(xk.re, 0u),
                        metal::simd_broadcast(xk.im, 0u)
                    );
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = dsc_fnma_fast(tg_rhs[uo.x], tg_slots[uo.y], xk);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint piv_c = lid; piv_c < N; piv_c += 32u) {
                my_io[col_perm[piv_c]] = tg_rhs[piv_c];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device ds_complex2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = ok;
    }
}

kernel void batched_sparse_lu_coop_f32_ir(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const uint* inv_row_perm [[buffer(10)]],
    device const uint* csr_row_ptr [[buffer(11)]],
    device const uint* csr_col_idx [[buffer(12)]],
    device const uint* csr_val_pos [[buffer(13)]],
    device const float2* vals_in [[buffer(14)]],
    device float* slots [[buffer(15)]],
    device float2* rhs_io [[buffer(16)]],
    device uint* status_out [[buffer(17)]],
    constant BatchedSparseLuParams& p [[buffer(18)]],
    threadgroup float* tg_slots [[threadgroup(0)]],
    threadgroup float* tg_rhs [[threadgroup(1)]],
    threadgroup float2* tg_x [[threadgroup(2)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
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

    if (p.mode == 2u) {
        device const float* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            float2 v_ds = (src != 0xFFFFFFFFu) ? my_vals[src] : float2(0.0f, 0.0f);
            if (!ds_is_finite(v_ds)) {
                local_ok = false;
            }
            tg_slots[s] = v_ds.x;
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float inv_piv = 0.0f;
                uint step_ok = 1u;
                if (lid == 0u) {
                    float piv = tg_slots[d_slot];
                    if (!metal::isfinite(piv) || piv == 0.0f || metal::fabs(piv) < min_piv) {
                        step_ok = 0u;
                    } else {
                        inv_piv = 1.0f / piv;
                        if (!metal::isfinite(inv_piv)) {
                            step_ok = 0u;
                        } else {
                            tg_slots[d_slot] = inv_piv;
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        tg_slots[l_slot] *= inv_piv;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = metal::fma(
                            -tg_slots[fop.y],
                            tg_slots[fop.z],
                            tg_slots[fop.x]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device float2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                float2 b_ds = my_io[row_perm[piv_r]];
                if (!ds_is_finite(b_ds)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = b_ds.x;
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : 0.0f, 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = metal::fma(-tg_slots[lo.y], yk, tg_rhs[lo.x]);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float xk = 0.0f;
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = tg_rhs[k] * tg_slots[diag_slots[k]];
                    if (!metal::isfinite(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_x[col_perm[k]] = float2(xk, 0.0f);
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = metal::fma(-tg_slots[uo.y], xk, tg_rhs[uo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint MAX_IR_ITERS = 8u;
            float prev_berr = INFINITY;

            for (uint ir = 0u; ir < MAX_IR_ITERS; ++ir) {
                float local_max_berr = 0.0f;
                bool ir_ok = true;
                for (uint row = lid; row < N; row += 32u) {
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
                        ir_ok = false;
                        tg_rhs[inv_row_perm[row]] = 0.0f;
                    } else {
                        float ra = metal::fabs(ri.x);
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                        tg_rhs[inv_row_perm[row]] = ri.x;
                    }
                }
                if (!metal::simd_all(ir_ok)) {
                    ok = 0u;
                    break;
                }
                float max_berr = metal::simd_max(local_max_berr);
                if (max_berr <= p.target_berr_f32) {
                    break;
                }
                if (ir >= 1u && max_berr >= prev_berr * 0.95f) {
                    break;
                }
                prev_berr = max_berr;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                for (uint k = 0u; k < N; ++k) {
                    uint ds = div_ptr[k];
                    uint de = div_ptr[k + 1u];
                    if (ds == de) {
                        continue;
                    }
                    float yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : 0.0f, 0u);
                    for (uint op = ds + lid; op < de; op += 32u) {
                        ushort2 lo = div_l_ops[op];
                        tg_rhs[lo.x] = metal::fma(-tg_slots[lo.y], yk, tg_rhs[lo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                for (uint step = 0u; step < N; ++step) {
                    uint k = N - 1u - step;
                    float dxk = 0.0f;
                    uint step_ok = 1u;
                    if (lid == 0u) {
                        dxk = tg_rhs[k] * tg_slots[diag_slots[k]];
                        if (!metal::isfinite(dxk)) {
                            step_ok = 0u;
                        } else {
                            uint oc = col_perm[k];
                            tg_x[oc] = ds_add_fast(tg_x[oc], float2(dxk, 0.0f));
                        }
                    }
                    step_ok = metal::simd_broadcast(step_ok, 0u);
                    if (step_ok == 0u) {
                        ok = 0u;
                        break;
                    }
                    uint us = u_col_ptr[step];
                    uint ue = u_col_ptr[step + 1u];
                    if (us < ue) {
                        dxk = metal::simd_broadcast(dxk, 0u);
                        for (uint op = us + lid; op < ue; op += 32u) {
                            ushort2 uo = u_col_ops[op];
                            tg_rhs[uo.x] = metal::fma(-tg_slots[uo.y], dxk, tg_rhs[uo.x]);
                        }
                        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                }
                if (ok == 0u) {
                    break;
                }
                polished = 1u;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            if (ok == 0u) {
                break;
            }

            for (uint i = lid; i < N; i += 32u) {
                my_io[i] = tg_x[i];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = (ok == 1u) ? (1u + polished) : 0u;
    }
}

kernel void batched_sparse_lu_coop_c32_ir(
    device const uint* slot_src_idx [[buffer(0)]],
    device const uint* diag_slots [[buffer(1)]],
    device const uint* div_ptr [[buffer(2)]],
    device const ushort2* div_l_ops [[buffer(3)]],
    device const uint* fma_ptr [[buffer(4)]],
    device const ushort4* fma_ops [[buffer(5)]],
    device const uint* u_col_ptr [[buffer(6)]],
    device const ushort2* u_col_ops [[buffer(7)]],
    device const uint* row_perm [[buffer(8)]],
    device const uint* col_perm [[buffer(9)]],
    device const uint* inv_row_perm [[buffer(10)]],
    device const uint* csr_row_ptr [[buffer(11)]],
    device const uint* csr_col_idx [[buffer(12)]],
    device const uint* csr_val_pos [[buffer(13)]],
    device const ds_complex2* vals_in [[buffer(14)]],
    device float2* slots [[buffer(15)]],
    device ds_complex2* rhs_io [[buffer(16)]],
    device uint* status_out [[buffer(17)]],
    constant BatchedSparseLuParams& p [[buffer(18)]],
    threadgroup float2* tg_slots [[threadgroup(0)]],
    threadgroup float2* tg_rhs [[threadgroup(1)]],
    threadgroup ds_complex2* tg_x [[threadgroup(2)]],
    uint cid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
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

    if (p.mode == 2u) {
        device const float2* src_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            tg_slots[s] = src_slots[s];
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    } else {
        bool local_ok = true;
        for (uint s = lid; s < num_slots; s += 32u) {
            uint src = slot_src_idx[s];
            ds_complex2 v_ds = (src != 0xFFFFFFFFu) ? my_vals[src] : zero_z;
            if (!dsc_is_finite(v_ds)) {
                local_ok = false;
            }
            tg_slots[s] = float2(v_ds.re.x, v_ds.im.x);
        }
        ok = metal::simd_all(local_ok) ? 1u : 0u;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (ok == 1u) {
            for (uint k = 0u; k < N; ++k) {
                uint d_slot = diag_slots[k];
                float2 inv_piv = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    float2 piv = tg_slots[d_slot];
                    if (!c32_is_finite_ir(piv)) {
                        step_ok = 0u;
                    } else {
                        float piv_abs = c32_abs_ir(piv);
                        if (piv_abs == 0.0f || piv_abs < min_piv || piv_abs < 1.0e-35f || piv_abs > 1.0e35f) {
                            step_ok = 0u;
                        } else {
                            inv_piv = c32_rcp_ir(piv);
                            if (!c32_is_finite_ir(inv_piv)) {
                                step_ok = 0u;
                            } else {
                                tg_slots[d_slot] = inv_piv;
                            }
                        }
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                inv_piv = metal::simd_broadcast(inv_piv, 0u);

                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds < de) {
                    bool div_ok = true;
                    for (uint op = ds + lid; op < de; op += 32u) {
                        uint l_slot = div_l_ops[op].y;
                        float2 q = c32_mul_ir(tg_slots[l_slot], inv_piv);
                        if (!c32_is_finite_ir(q)) {
                            div_ok = false;
                        }
                        tg_slots[l_slot] = q;
                    }
                    if (!metal::simd_all(div_ok)) {
                        ok = 0u;
                        break;
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint fs = fma_ptr[k];
                uint fe = fma_ptr[k + 1u];
                if (fs < fe) {
                    for (uint op = fs + lid; op < fe; op += 32u) {
                        ushort4 fop = fma_ops[op];
                        tg_slots[fop.x] = c32_fnma_ir(
                            tg_slots[fop.y],
                            tg_slots[fop.z],
                            tg_slots[fop.x]
                        );
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (uint col = 0u; col < p.nrhs; ++col) {
            device ds_complex2* my_io = rhs_io + (cid * p.nrhs + col) * N;
            bool local_ok = true;
            for (uint piv_r = lid; piv_r < N; piv_r += 32u) {
                ds_complex2 b_ds = my_io[row_perm[piv_r]];
                if (!dsc_is_finite(b_ds)) {
                    local_ok = false;
                }
                tg_rhs[piv_r] = float2(b_ds.re.x, b_ds.im.x);
            }
            if (!metal::simd_all(local_ok)) {
                ok = 0u;
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint k = 0u; k < N; ++k) {
                uint ds = div_ptr[k];
                uint de = div_ptr[k + 1u];
                if (ds == de) {
                    continue;
                }
                float2 yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : float2(0.0f, 0.0f), 0u);
                for (uint op = ds + lid; op < de; op += 32u) {
                    ushort2 lo = div_l_ops[op];
                    tg_rhs[lo.x] = c32_fnma_ir(tg_slots[lo.y], yk, tg_rhs[lo.x]);
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint step = 0u; step < N; ++step) {
                uint k = N - 1u - step;
                float2 xk = float2(0.0f, 0.0f);
                uint step_ok = 1u;
                if (lid == 0u) {
                    xk = c32_mul_ir(tg_rhs[k], tg_slots[diag_slots[k]]);
                    if (!c32_is_finite_ir(xk)) {
                        step_ok = 0u;
                    } else {
                        tg_x[col_perm[k]] = dsc_make(float2(xk.x, 0.0f), float2(xk.y, 0.0f));
                    }
                }
                step_ok = metal::simd_broadcast(step_ok, 0u);
                if (step_ok == 0u) {
                    ok = 0u;
                    break;
                }
                uint us = u_col_ptr[step];
                uint ue = u_col_ptr[step + 1u];
                if (us < ue) {
                    xk = metal::simd_broadcast(xk, 0u);
                    for (uint op = us + lid; op < ue; op += 32u) {
                        ushort2 uo = u_col_ops[op];
                        tg_rhs[uo.x] = c32_fnma_ir(tg_slots[uo.y], xk, tg_rhs[uo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (ok == 0u) {
                break;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint MAX_IR_ITERS = 8u;
            float prev_berr = INFINITY;

            for (uint ir = 0u; ir < MAX_IR_ITERS; ++ir) {
                float local_max_berr = 0.0f;
                bool ir_ok = true;
                for (uint row = lid; row < N; row += 32u) {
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
                        ir_ok = false;
                        tg_rhs[inv_row_perm[row]] = float2(0.0f, 0.0f);
                    } else {
                        float2 r_hi = float2(ri.re.x, ri.im.x);
                        float ra = c32_abs_ir(r_hi);
                        float berr = (ra == 0.0f) ? 0.0f : ((m > 0.0f && metal::isfinite(m)) ? (ra / m) : 1.0f);
                        local_max_berr = metal::fmax(local_max_berr, berr);
                        tg_rhs[inv_row_perm[row]] = r_hi;
                    }
                }
                if (!metal::simd_all(ir_ok)) {
                    ok = 0u;
                    break;
                }
                float max_berr = metal::simd_max(local_max_berr);
                if (max_berr <= p.target_berr_f32) {
                    break;
                }
                if (ir >= 1u && max_berr >= prev_berr * 0.95f) {
                    break;
                }
                prev_berr = max_berr;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                for (uint k = 0u; k < N; ++k) {
                    uint ds = div_ptr[k];
                    uint de = div_ptr[k + 1u];
                    if (ds == de) {
                        continue;
                    }
                    float2 yk = metal::simd_broadcast(lid == 0u ? tg_rhs[k] : float2(0.0f, 0.0f), 0u);
                    for (uint op = ds + lid; op < de; op += 32u) {
                        ushort2 lo = div_l_ops[op];
                        tg_rhs[lo.x] = c32_fnma_ir(tg_slots[lo.y], yk, tg_rhs[lo.x]);
                    }
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                for (uint step = 0u; step < N; ++step) {
                    uint k = N - 1u - step;
                    float2 dxk = float2(0.0f, 0.0f);
                    uint step_ok = 1u;
                    if (lid == 0u) {
                        dxk = c32_mul_ir(tg_rhs[k], tg_slots[diag_slots[k]]);
                        if (!c32_is_finite_ir(dxk)) {
                            step_ok = 0u;
                        } else {
                            uint oc = col_perm[k];
                            tg_x[oc] = dsc_add_fast(
                                tg_x[oc],
                                dsc_make(float2(dxk.x, 0.0f), float2(dxk.y, 0.0f))
                            );
                        }
                    }
                    step_ok = metal::simd_broadcast(step_ok, 0u);
                    if (step_ok == 0u) {
                        ok = 0u;
                        break;
                    }
                    uint us = u_col_ptr[step];
                    uint ue = u_col_ptr[step + 1u];
                    if (us < ue) {
                        dxk = metal::simd_broadcast(dxk, 0u);
                        for (uint op = us + lid; op < ue; op += 32u) {
                            ushort2 uo = u_col_ops[op];
                            tg_rhs[uo.x] = c32_fnma_ir(tg_slots[uo.y], dxk, tg_rhs[uo.x]);
                        }
                        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                }
                if (ok == 0u) {
                    break;
                }
                polished = 1u;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            if (ok == 0u) {
                break;
            }

            for (uint i = lid; i < N; i += 32u) {
                my_io[i] = tg_x[i];
            }
        }
    }

    if (ok == 1u && p.mode != 2u && (p.mode == 1u || p.write_slots != 0u)) {
        device float2* dst_slots = slots + slot_cid * num_slots;
        for (uint s = lid; s < num_slots; s += 32u) {
            dst_slots[s] = tg_slots[s];
        }
    }

    if (lid == 0u) {
        status_out[cid] = (ok == 1u) ? (1u + polished) : 0u;
    }
}
"#;
