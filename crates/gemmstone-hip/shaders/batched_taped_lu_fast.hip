
// Full-VRAM Left-Looking Doolittle FP32 kernel with division-free `inv_piv` and row-grouped
// forward/backward triangular solves (writes each factor slot and RHS entry ONCE per phase).
extern "C" __global__ __launch_bounds__(128) void taped_lu_real_f32(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float* slots,
    float* rhs,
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
                float acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S + tid];
                    float uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fmaf(-lv, uv, acc);
                }
                float inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                float l_val = acc * inv_d;
                if (!isfinite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                float piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S + tid];
                    float uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) {
                    slots[d_idx] = 0.0f;
                    ok = 0u;
                    break;
                }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv) || inv_piv == 0.0f) {
                    slots[d_idx] = 0.0f;
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                float acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S + tid];
                    float uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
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
            float sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                float lv = slots[(unsigned long long)fo.y * S + tid];
                float sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = fmaf(-lv, sv, sum);
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                float uv = slots[(unsigned long long)bo.y * S + tid];
                float xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = fmaf(-uv, xv, sum);
            }
            float inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(inv_diag) || inv_diag == 0.0f) { ok = 0u; break; }
            float xk = sum * inv_diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

// Full-VRAM Left-Looking Doolittle FP64 kernel with division-free `inv_piv` and row-grouped solves.
extern "C" __global__ __launch_bounds__(64) void taped_lu_real_f64(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    double* slots,
    double* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                double acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S + tid];
                    double uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fma(-lv, uv, acc);
                }
                double inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                double l_val = acc * inv_d;
                if (!isfinite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0;
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                double piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S + tid];
                    double uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = fma(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0 || fabs(piv) < min_piv) {
                    slots[d_idx] = 0.0;
                    ok = 0u;
                    break;
                }
                double inv_piv = 1.0 / piv;
                if (!isfinite(inv_piv) || inv_piv == 0.0) {
                    slots[d_idx] = 0.0;
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                double acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S + tid];
                    double uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = fma(-lv, uv, acc);
                }
                if (!isfinite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0;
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
            double sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                double lv = slots[(unsigned long long)fo.y * S + tid];
                double sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = fma(-lv, sv, sum);
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                double uv = slots[(unsigned long long)bo.y * S + tid];
                double xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = fma(-uv, xv, sum);
            }
            double inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!isfinite(inv_diag) || inv_diag == 0.0) { ok = 0u; break; }
            double xk = sum * inv_diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ bool tc32_is_finite(float2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ float2 tc32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 tc32_fnma(float2 a, float2 b, float2 c) {
    float tr = fmaf(-a.x, b.x, c.x);
    float re = fmaf(a.y, b.y, tr);
    float ti = fmaf(-a.x, b.y, c.y);
    float im = fmaf(-a.y, b.x, ti);
    return make_float2(re, im);
}
__device__ __forceinline__ float tc32_abs1(float2 a) {
    return fabsf(a.x) + fabsf(a.y);
}
__device__ __forceinline__ float2 tc32_inv(float2 b) {
    if (fabsf(b.x) >= fabsf(b.y)) {
        float r = b.y / b.x;
        float den = fmaf(b.y, r, b.x);
        return make_float2(1.0f / den, -r / den);
    } else {
        float r = b.x / b.y;
        float den = fmaf(b.x, r, b.y);
        return make_float2(r / den, -1.0f / den);
    }
}

// Full-VRAM Left-Looking Doolittle Complex32 kernel with division-free `inv_piv`.
extern "C" __global__ __launch_bounds__(128) void taped_lu_cplx_f32(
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
                    acc = tc32_fnma(lv, uv, acc);
                }
                float2 inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                float2 l_val = tc32_mul(acc, inv_d);
                if (!tc32_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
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
                    piv = tc32_fnma(lv, uv, piv);
                }
                float pm = tc32_abs1(piv);
                if (!tc32_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0f) {
                    slots[d_idx] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float2 inv_piv = tc32_inv(piv);
                if (!tc32_is_finite(inv_piv) || tc32_abs1(inv_piv) == 0.0f) {
                    slots[d_idx] = make_float2(0.0f, 0.0f);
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
                    acc = tc32_fnma(lv, uv, acc);
                }
                if (!tc32_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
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
                sum = tc32_fnma(lv, sv, sum);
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
                sum = tc32_fnma(uv, xv, sum);
            }
            float2 inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!tc32_is_finite(inv_diag) || tc32_abs1(inv_diag) == 0.0f) { ok = 0u; break; }
            float2 xk = tc32_mul(sum, inv_diag);
            if (!tc32_is_finite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ bool tc64_is_finite(double2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ double2 tc64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 tc64_fnma(double2 a, double2 b, double2 c) {
    double tr = fma(-a.x, b.x, c.x);
    double re = fma(a.y, b.y, tr);
    double ti = fma(-a.x, b.y, c.y);
    double im = fma(-a.y, b.x, ti);
    return make_double2(re, im);
}
__device__ __forceinline__ double tc64_abs1(double2 a) {
    return fabs(a.x) + fabs(a.y);
}
__device__ __forceinline__ double2 tc64_inv(double2 b) {
    if (fabs(b.x) >= fabs(b.y)) {
        double r = b.y / b.x;
        double den = fma(b.y, r, b.x);
        return make_double2(1.0 / den, -r / den);
    } else {
        double r = b.x / b.y;
        double den = fma(b.x, r, b.y);
        return make_double2(r / den, -1.0 / den);
    }
}

// Full-VRAM Left-Looking Doolittle Complex64 kernel with division-free `inv_piv`.
extern "C" __global__ __launch_bounds__(64) void taped_lu_cplx_f64(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    double2* slots,
    double2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned long long S = (unsigned long long)p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                double2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S + tid];
                    double2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = tc64_fnma(lv, uv, acc);
                }
                double2 inv_d = slots[(unsigned long long)diag_slots[slot_col_idx[s]] * S + tid];
                double2 l_val = tc64_mul(acc, inv_d);
                if (!tc64_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_double2(0.0, 0.0);
                    ok = 0u;
                    break;
                }
                slots[(unsigned long long)s * S + tid] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned long long d_idx = (unsigned long long)diag_s * S + tid;
                double2 piv = slots[d_idx];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S + tid];
                    double2 uv = slots[(unsigned long long)lu.y * S + tid];
                    piv = tc64_fnma(lv, uv, piv);
                }
                double pm = tc64_abs1(piv);
                if (!tc64_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0) {
                    slots[d_idx] = make_double2(0.0, 0.0);
                    ok = 0u;
                    break;
                }
                double2 inv_piv = tc64_inv(piv);
                if (!tc64_is_finite(inv_piv) || tc64_abs1(inv_piv) == 0.0) {
                    slots[d_idx] = make_double2(0.0, 0.0);
                    ok = 0u;
                    break;
                }
                slots[d_idx] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                double2 acc = slots[(unsigned long long)s * S + tid];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S + tid];
                    double2 uv = slots[(unsigned long long)lu.y * S + tid];
                    acc = tc64_fnma(lv, uv, acc);
                }
                if (!tc64_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_double2(0.0, 0.0);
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
            double2 sum = rhs[(unsigned long long)r * S + tid];
            for (unsigned int op = fs; op < fe; ++op) {
                uint2 fo = fwd_ops[op];
                double2 lv = slots[(unsigned long long)fo.y * S + tid];
                double2 sv = rhs[(unsigned long long)fo.x * S + tid];
                sum = tc64_fnma(lv, sv, sum);
            }
            rhs[(unsigned long long)r * S + tid] = sum;
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double2 sum = rhs[(unsigned long long)k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                uint2 bo = back_ops[op];
                double2 uv = slots[(unsigned long long)bo.y * S + tid];
                double2 xv = rhs[(unsigned long long)bo.x * S + tid];
                sum = tc64_fnma(uv, xv, sum);
            }
            double2 inv_diag = slots[(unsigned long long)diag_slots[k] * S + tid];
            if (!tc64_is_finite(inv_diag) || tc64_abs1(inv_diag) == 0.0) { ok = 0u; break; }
            double2 xk = tc64_mul(sum, inv_diag);
            if (!tc64_is_finite(xk)) { ok = 0u; break; }
            rhs[(unsigned long long)k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

// Cooperative wave32 Left-Looking Doolittle FP32 LDS kernel (num_slots [+ n] <= 512 -> <= 64 KiB).
// Stages `slots` and `rhs` in XOR-swizzled bank-conflict-free LDS, writes each slot ONCE during
// elimination, stores `inv_piv` in `diag_slots`, and uses row-grouped forward/backward solves.
extern "C" __global__ __launch_bounds__(32) void taped_lu_real_f32_lds(
    const unsigned int* slot_row_ptr,
    const unsigned int* slot_col_idx,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    float* slots,
    float* rhs,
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

    float* lds_slots = smem;
    float* lds_rhs = smem + (NS << 5);

    for (unsigned int s = 0u; s < NS; ++s) {
        lds_slots[lds_swiz32(s, lane)] = slots[(unsigned long long)s * S + tid];
    }

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float acc = lds_slots[si];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                float inv_d = lds_slots[lds_swiz32(diag_slots[slot_col_idx[s]], lane)];
                float l_val = acc * inv_d;
                if (!isfinite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                lds_slots[si] = l_val;
            }
            if (ok == 0u) { break; }

            {
                unsigned int di = lds_swiz32(diag_s, lane);
                float piv = lds_slots[di];
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv) || inv_piv == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                lds_slots[di] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float acc = lds_slots[si];
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = 0.0f;
                    ok = 0u;
                    break;
                }
                lds_slots[si] = acc;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u) {
            for (unsigned int s = 0u; s < NS; ++s) {
                slots[(unsigned long long)s * S + tid] = lds_slots[lds_swiz32(s, lane)];
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 0u; r < N; ++r) {
            float b = rhs[(unsigned long long)r * S + tid];
            if (!isfinite(b)) { ok = 0u; break; }
            lds_rhs[lds_swiz32(r, lane)] = b;
        }
        if (ok == 1u) {
            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                float sum = lds_rhs[ri];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float lv = lds_slots[lds_swiz32(fo.y, lane)];
                    float sv = lds_rhs[lds_swiz32(fo.x, lane)];
                    sum = fmaf(-lv, sv, sum);
                }
                lds_rhs[ri] = sum;
            }
            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                float sum = lds_rhs[ki];
                unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float uv = lds_slots[lds_swiz32(bo.y, lane)];
                    float xv = lds_rhs[lds_swiz32(bo.x, lane)];
                    sum = fmaf(-uv, xv, sum);
                }
                float inv_diag = lds_slots[lds_swiz32(diag_slots[k], lane)];
                if (!isfinite(inv_diag) || inv_diag == 0.0f) { ok = 0u; break; }
                float xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                lds_rhs[ki] = xk;
            }
        }
        if (ok == 1u) {
            for (unsigned int r = 0u; r < N; ++r) {
                rhs[(unsigned long long)r * S + tid] = lds_rhs[lds_swiz32(r, lane)];
            }
        }
    }

    status_out[tid] = ok;
}

// Cooperative wave32 Left-Looking Doolittle Complex32 LDS kernel (num_slots [+ n] <= 256 -> <= 64 KiB).
// Split-planar XOR-swizzled LDS (`s_re`, `s_im`, `r_re`, `r_im`) guarantees 0 LDS bank conflicts.
extern "C" __global__ __launch_bounds__(32) void taped_lu_complex_c32_lds(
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
    float* s_re = smem;
    float* s_im = s_re + s_words;
    float* r_re = s_im + s_words;
    float* r_im = r_re + r_words;

    for (unsigned int s = 0u; s < NS; ++s) {
        float2 v = slots[(unsigned long long)s * S + tid];
        unsigned int idx = lds_swiz32(s, lane);
        s_re[idx] = v.x;
        s_im[idx] = v.y;
    }

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float2 acc = make_float2(s_re[si], s_im[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                unsigned int di = lds_swiz32(diag_slots[slot_col_idx[s]], lane);
                float2 l_val = tc32_mul(acc, make_float2(s_re[di], s_im[di]));
                if (!tc32_is_finite(l_val)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_re[si] = l_val.x;
                s_im[si] = l_val.y;
            }
            if (ok == 0u) { break; }

            {
                unsigned int di = lds_swiz32(diag_s, lane);
                float2 piv = make_float2(s_re[di], s_im[di]);
                unsigned int ds = dot_ptr[diag_s], de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    piv = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), piv);
                }
                float pm = tc32_abs1(piv);
                if (!tc32_is_finite(piv) || !isfinite(pm) || pm < min_piv || pm == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                float2 inv_piv = tc32_inv(piv);
                if (!tc32_is_finite(inv_piv) || tc32_abs1(inv_piv) == 0.0f) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_re[di] = inv_piv.x;
                s_im[di] = inv_piv.y;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                unsigned int si = lds_swiz32(s, lane);
                float2 acc = make_float2(s_re[si], s_im[si]);
                unsigned int ds = dot_ptr[s], de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                if (!tc32_is_finite(acc)) {
                    slots[(unsigned long long)diag_s * S + tid] = make_float2(0.0f, 0.0f);
                    ok = 0u;
                    break;
                }
                s_re[si] = acc.x;
                s_im[si] = acc.y;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S + tid] = make_float2(s_re[idx], s_im[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int r = 0u; r < N; ++r) {
            float2 b = rhs[(unsigned long long)r * S + tid];
            if (!tc32_is_finite(b)) { ok = 0u; break; }
            unsigned int idx = lds_swiz32(r, lane);
            r_re[idx] = b.x;
            r_im[idx] = b.y;
        }
        if (ok == 1u) {
            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r], fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                float2 sum = make_float2(r_re[ri], r_im[ri]);
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    unsigned int li = lds_swiz32(fo.y, lane);
                    unsigned int si = lds_swiz32(fo.x, lane);
                    sum = tc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(r_re[si], r_im[si]), sum);
                }
                r_re[ri] = sum.x;
                r_im[ri] = sum.y;
            }
            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                float2 sum = make_float2(r_re[ki], r_im[ki]);
                unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    sum = tc32_fnma(make_float2(s_re[ui], s_im[ui]),
                                    make_float2(r_re[xi], r_im[xi]), sum);
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                float2 inv_diag = make_float2(s_re[di], s_im[di]);
                if (!tc32_is_finite(inv_diag) || tc32_abs1(inv_diag) == 0.0f) { ok = 0u; break; }
                float2 xk = tc32_mul(sum, inv_diag);
                if (!tc32_is_finite(xk)) { ok = 0u; break; }
                r_re[ki] = xk.x;
                r_im[ki] = xk.y;
            }
        }
        if (ok == 1u) {
            for (unsigned int r = 0u; r < N; ++r) {
                unsigned int idx = lds_swiz32(r, lane);
                rhs[(unsigned long long)r * S + tid] = make_float2(r_re[idx], r_im[idx]);
            }
        }
    }

    status_out[tid] = ok;
}
