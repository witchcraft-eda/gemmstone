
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
