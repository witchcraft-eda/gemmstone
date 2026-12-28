//! Fast FP32/FP64 AMD HIP batched sparse LU shaders.

pub(super) const SPARSE_FAST_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(128) void batched_sparse_lu_f32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float* vals_in,
    float* slots,
    float* rhs_io,
    float* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fmaf(-lv, uv, acc);
                }
                float l_val = acc * slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                if (!isfinite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) { ok = 0u; break; }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!isfinite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                float sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    float sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = fmaf(-lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                float sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    float xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = fmaf(-uv, xv, sum);
                }
                float inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                float xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}

extern "C" __global__ __launch_bounds__(64) void batched_sparse_lu_f64(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const double* vals_in,
    double* slots,
    double* rhs_io,
    double* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                double acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fma(-lv, uv, acc);
                }
                double l_val = acc * slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                if (!isfinite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                double piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0;
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = fma(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0 || fabs(piv) < min_piv) { ok = 0u; break; }
                double inv_piv = 1.0 / piv;
                if (!isfinite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                double acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = fma(-lv, uv, acc);
                }
                if (!isfinite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                double b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!isfinite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                double sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    double lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    double sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = fma(-lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                double sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    double uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    double xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = fma(-uv, xv, sum);
                }
                double inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                double xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}

__device__ __forceinline__ bool sc32_is_finite(float2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ float sc32_abs(float2 z) {
    float ax = fabsf(z.x);
    float ay = fabsf(z.y);
    float hi = fmaxf(ax, ay);
    float lo = fminf(ax, ay);
    if (hi == 0.0f) { return 0.0f; }
    float r = lo / hi;
    float mag = hi * sqrtf(fmaf(r, r, 1.0f));
    return isfinite(mag) ? mag : hi;
}
__device__ __forceinline__ float2 sc32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 sc32_fnma(float2 a, float2 b, float2 c) {
    float tr = fmaf(-a.x, b.x, c.x);
    float re = fmaf(a.y, b.y, tr);
    float ti = fmaf(-a.x, b.y, c.y);
    float im = fmaf(-a.y, b.x, ti);
    return make_float2(re, im);
}
__device__ __forceinline__ float2 sc32_inv(float2 b) {
    float abr = fabsf(b.x);
    float abi = fabsf(b.y);
    if (abr >= abi) {
        float r = b.y / b.x;
        float d = fmaf(b.y, r, b.x);
        return make_float2(1.0f / d, -r / d);
    } else {
        float r = b.x / b.y;
        float d = fmaf(b.x, r, b.y);
        return make_float2(r / d, -1.0f / d);
    }
}

extern "C" __global__ __launch_bounds__(128) void batched_sparse_lu_c32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float2* vals_in,
    float2* slots,
    float2* rhs_io,
    float2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc32_fnma(lv, uv, acc);
                }
                float2 inv_d = slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                float2 l_val = sc32_mul(acc, inv_d);
                if (!sc32_is_finite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = sc32_fnma(lv, uv, piv);
                }
                float pm = sc32_abs(piv);
                if (!sc32_is_finite(piv) || !isfinite(pm) || pm == 0.0f || pm < min_piv) {
                    ok = 0u; break;
                }
                float2 inv_piv = sc32_inv(piv);
                if (!sc32_is_finite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    float2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc32_fnma(lv, uv, acc);
                }
                if (!sc32_is_finite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!sc32_is_finite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                float2 sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float2 lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    float2 sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = sc32_fnma(lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                float2 sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float2 uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    float2 xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = sc32_fnma(uv, xv, sum);
                }
                float2 inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                float2 xk = sc32_mul(sum, inv_diag);
                if (!sc32_is_finite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}

__device__ __forceinline__ bool sc64_is_finite(double2 z) {
    return isfinite(z.x) && isfinite(z.y);
}
__device__ __forceinline__ double sc64_abs(double2 z) {
    double ax = fabs(z.x);
    double ay = fabs(z.y);
    double hi = fmax(ax, ay);
    double lo = fmin(ax, ay);
    if (hi == 0.0) { return 0.0; }
    double r = lo / hi;
    double mag = hi * sqrt(fma(r, r, 1.0));
    return isfinite(mag) ? mag : hi;
}
__device__ __forceinline__ double2 sc64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 sc64_fnma(double2 a, double2 b, double2 c) {
    double tr = fma(-a.x, b.x, c.x);
    double re = fma(a.y, b.y, tr);
    double ti = fma(-a.x, b.y, c.y);
    double im = fma(-a.y, b.x, ti);
    return make_double2(re, im);
}
__device__ __forceinline__ double2 sc64_inv(double2 b) {
    double abr = fabs(b.x);
    double abi = fabs(b.y);
    if (abr >= abi) {
        double r = b.y / b.x;
        double d = fma(b.y, r, b.x);
        return make_double2(1.0 / d, -r / d);
    } else {
        double r = b.x / b.y;
        double d = fma(b.x, r, b.y);
        return make_double2(r / d, -1.0 / d);
    }
}

extern "C" __global__ __launch_bounds__(64) void batched_sparse_lu_c64(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const double2* vals_in,
    double2* slots,
    double2* rhs_io,
    double2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                double2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_double2(0.0, 0.0);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc64_fnma(lv, uv, acc);
                }
                double2 inv_d = slots[(unsigned long long)diag_slots[meta.y] * S_slot + slot_lane];
                double2 l_val = sc64_mul(acc, inv_d);
                if (!sc64_is_finite(l_val)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                double2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_double2(0.0, 0.0);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    piv = sc64_fnma(lv, uv, piv);
                }
                double pm = sc64_abs(piv);
                if (!sc64_is_finite(piv) || !isfinite(pm) || pm == 0.0 || pm < min_piv) {
                    ok = 0u; break;
                }
                double2 inv_piv = sc64_inv(piv);
                if (!sc64_is_finite(inv_piv)) { ok = 0u; break; }
                slots[(unsigned long long)diag_s * S_slot + slot_lane] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                double2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_double2(0.0, 0.0);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    double2 lv = slots[(unsigned long long)lu.x * S_slot + slot_lane];
                    double2 uv = slots[(unsigned long long)lu.y * S_slot + slot_lane];
                    acc = sc64_fnma(lv, uv, acc);
                }
                if (!sc64_is_finite(acc)) { ok = 0u; break; }
                slots[(unsigned long long)s * S_slot + slot_lane] = acc;
            }
            if (ok == 0u) { break; }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                double2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!sc64_is_finite(b)) { ok = 0u; break; }
                rhs_work[(unsigned long long)piv_r * S_work + tid] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                double2 sum = rhs_work[(unsigned long long)r * S_work + tid];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    double2 lv = slots[(unsigned long long)fo.y * S_slot + slot_lane];
                    double2 sv = rhs_work[(unsigned long long)fo.x * S_work + tid];
                    sum = sc64_fnma(lv, sv, sum);
                }
                rhs_work[(unsigned long long)r * S_work + tid] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                double2 sum = rhs_work[(unsigned long long)k * S_work + tid];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    double2 uv = slots[(unsigned long long)bo.y * S_slot + slot_lane];
                    double2 xv = rhs_work[(unsigned long long)bo.x * S_work + tid];
                    sum = sc64_fnma(uv, xv, sum);
                }
                double2 inv_diag = slots[(unsigned long long)diag_slots[k] * S_slot + slot_lane];
                double2 xk = sc64_mul(sum, inv_diag);
                if (!sc64_is_finite(xk)) { ok = 0u; break; }
                rhs_work[(unsigned long long)k * S_work + tid] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] =
                    rhs_work[(unsigned long long)piv_c * S_work + tid];
            }
        }
    }

    status_out[tid] = ok;
}
// Tier-1 Full-LDS resident wave32 FP32 Doolittle LU + solve (num_slots + n <= 512 -> <= 64 KiB).
extern "C" __global__ __launch_bounds__(32) void batched_sparse_lu_lds_f32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float* vals_in,
    float* slots,
    float* rhs_io,
    float* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    (void)rhs_work;
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
    unsigned int N = p.n;
    unsigned int NS = p.num_slots;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    float* lds_slots = smem;
    float* lds_rhs = smem + (NS << 5);

    if (p.mode == 2u) {
        for (unsigned int s = 0u; s < NS; ++s) {
            lds_slots[lds_swiz32(s, lane)] = slots[(unsigned long long)s * S_slot + slot_lane];
        }
    } else {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                float l_val = acc * lds_slots[lds_swiz32(diag_slots[meta.y], lane)];
                if (!isfinite(l_val)) { ok = 0u; break; }
                lds_slots[lds_swiz32(s, lane)] = l_val;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    piv = fmaf(-lv, uv, piv);
                }
                if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) { ok = 0u; break; }
                float inv_piv = 1.0f / piv;
                if (!isfinite(inv_piv)) { ok = 0u; break; }
                lds_slots[lds_swiz32(diag_s, lane)] = inv_piv;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : 0.0f;
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    float lv = lds_slots[lds_swiz32(lu.x, lane)];
                    float uv = lds_slots[lds_swiz32(lu.y, lane)];
                    acc = fmaf(-lv, uv, acc);
                }
                if (!isfinite(acc)) { ok = 0u; break; }
                lds_slots[lds_swiz32(s, lane)] = acc;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u && (p.mode == 0u || p.mode == 1u)) {
            for (unsigned int s = 0u; s < NS; ++s) {
                slots[(unsigned long long)s * S_slot + slot_lane] =
                    lds_slots[lds_swiz32(s, lane)];
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!isfinite(b)) { ok = 0u; break; }
                lds_rhs[lds_swiz32(piv_r, lane)] = b;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int r_idx = lds_swiz32(r, lane);
                float sum = lds_rhs[r_idx];
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    float lv = lds_slots[lds_swiz32(fo.y, lane)];
                    float sv = lds_rhs[lds_swiz32(fo.x, lane)];
                    sum = fmaf(-lv, sv, sum);
                }
                lds_rhs[r_idx] = sum;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int k_idx = lds_swiz32(k, lane);
                float sum = lds_rhs[k_idx];
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    float uv = lds_slots[lds_swiz32(bo.y, lane)];
                    float xv = lds_rhs[lds_swiz32(bo.x, lane)];
                    sum = fmaf(-uv, xv, sum);
                }
                float inv_diag = lds_slots[lds_swiz32(diag_slots[k], lane)];
                float xk = sum * inv_diag;
                if (!isfinite(xk)) { ok = 0u; break; }
                lds_rhs[k_idx] = xk;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                rhs_io[(io_base + orig_c) * S_work + tid] = lds_rhs[lds_swiz32(piv_c, lane)];
            }
        }
    }

    status_out[tid] = ok;
}

// Tier-1 Full-LDS resident wave32 Complex32 Doolittle LU + solve (num_slots + n <= 256 -> <= 64 KiB).
extern "C" __global__ __launch_bounds__(32) void batched_sparse_lu_lds_c32(
    const uint2* slot_meta,
    const unsigned int* slot_row_ptr,
    const unsigned int* diag_slots,
    const unsigned int* dot_ptr,
    const uint2* dot_ops,
    const unsigned int* fwd_ptr,
    const uint2* fwd_ops,
    const unsigned int* back_ptr,
    const uint2* back_ops,
    const uint2* perm_pair,
    const float2* vals_in,
    float2* slots,
    float2* rhs_io,
    float2* rhs_work,
    unsigned int* status_out,
    BatchedSparseLuParams p)
{
    (void)rhs_work;
    extern __shared__ float smem[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = (blockIdx.x << 5) + lane;
    if (tid >= p.batch_size) { return; }

    if (p.mode == 2u && status_out[tid] == 0u) { return; }

    unsigned long long S_slot = (unsigned long long)p.slot_stride;
    unsigned long long S_work = (unsigned long long)p.work_stride;
    unsigned long long slot_lane = (unsigned long long)(p.lane_offset + tid);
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

    if (p.mode == 2u) {
        for (unsigned int s = 0u; s < NS; ++s) {
            float2 v = slots[(unsigned long long)s * S_slot + slot_lane];
            unsigned int idx = lds_swiz32(s, lane);
            s_re[idx] = v.x;
            s_im[idx] = v.y;
        }
    } else {
        for (unsigned int r = 0u; r < N; ++r) {
            unsigned int row_start = slot_row_ptr[r];
            unsigned int diag_s = diag_slots[r];
            unsigned int row_end = slot_row_ptr[r + 1u];

            for (unsigned int s = row_start; s < diag_s; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                unsigned int di = lds_swiz32(diag_slots[meta.y], lane);
                float2 l_val = sc32_mul(acc, make_float2(s_re[di], s_im[di]));
                if (!sc32_is_finite(l_val)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                s_re[si] = l_val.x;
                s_im[si] = l_val.y;
            }
            if (ok == 0u) { break; }

            {
                uint2 meta = slot_meta[diag_s];
                float2 piv = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[diag_s];
                unsigned int de = dot_ptr[diag_s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    piv = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), piv);
                }
                float pm = sc32_abs(piv);
                if (!sc32_is_finite(piv) || !isfinite(pm) || pm == 0.0f || pm < min_piv) {
                    ok = 0u; break;
                }
                float2 inv_piv = sc32_inv(piv);
                if (!sc32_is_finite(inv_piv)) { ok = 0u; break; }
                unsigned int di = lds_swiz32(diag_s, lane);
                s_re[di] = inv_piv.x;
                s_im[di] = inv_piv.y;
            }

            for (unsigned int s = diag_s + 1u; s < row_end; ++s) {
                uint2 meta = slot_meta[s];
                float2 acc = (meta.x != 0xFFFFFFFFu)
                    ? vals_in[(unsigned long long)meta.x * S_work + tid]
                    : make_float2(0.0f, 0.0f);
                unsigned int ds = dot_ptr[s];
                unsigned int de = dot_ptr[s + 1u];
                for (unsigned int op = ds; op < de; ++op) {
                    uint2 lu = dot_ops[op];
                    unsigned int li = lds_swiz32(lu.x, lane);
                    unsigned int ui = lds_swiz32(lu.y, lane);
                    acc = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(s_re[ui], s_im[ui]), acc);
                }
                if (!sc32_is_finite(acc)) { ok = 0u; break; }
                unsigned int si = lds_swiz32(s, lane);
                s_re[si] = acc.x;
                s_im[si] = acc.y;
            }
            if (ok == 0u) { break; }
        }

        if (ok == 1u && (p.mode == 0u || p.mode == 1u)) {
            for (unsigned int s = 0u; s < NS; ++s) {
                unsigned int idx = lds_swiz32(s, lane);
                slots[(unsigned long long)s * S_slot + slot_lane] =
                    make_float2(s_re[idx], s_im[idx]);
            }
        }
    }

    if (ok == 1u && p.mode != 1u) {
        for (unsigned int col = 0u; col < p.nrhs; ++col) {
            unsigned long long io_base = (unsigned long long)(col * N);

            for (unsigned int piv_r = 0u; piv_r < N; ++piv_r) {
                unsigned int orig_r = perm_pair[piv_r].x;
                float2 b = rhs_io[(io_base + orig_r) * S_work + tid];
                if (!sc32_is_finite(b)) { ok = 0u; break; }
                unsigned int idx = lds_swiz32(piv_r, lane);
                r_re[idx] = b.x;
                r_im[idx] = b.y;
            }
            if (ok == 0u) { break; }

            for (unsigned int r = 1u; r < N; ++r) {
                unsigned int fs = fwd_ptr[r];
                unsigned int fe = fwd_ptr[r + 1u];
                if (fs == fe) { continue; }
                unsigned int ri = lds_swiz32(r, lane);
                float2 sum = make_float2(r_re[ri], r_im[ri]);
                for (unsigned int op = fs; op < fe; ++op) {
                    uint2 fo = fwd_ops[op];
                    unsigned int li = lds_swiz32(fo.y, lane);
                    unsigned int si = lds_swiz32(fo.x, lane);
                    sum = sc32_fnma(make_float2(s_re[li], s_im[li]),
                                    make_float2(r_re[si], r_im[si]), sum);
                }
                r_re[ri] = sum.x;
                r_im[ri] = sum.y;
            }

            for (unsigned int step = 0u; step < N; ++step) {
                unsigned int k = N - 1u - step;
                unsigned int ki = lds_swiz32(k, lane);
                float2 sum = make_float2(r_re[ki], r_im[ki]);
                unsigned int bs = back_ptr[step];
                unsigned int be = back_ptr[step + 1u];
                for (unsigned int op = bs; op < be; ++op) {
                    uint2 bo = back_ops[op];
                    unsigned int ui = lds_swiz32(bo.y, lane);
                    unsigned int xi = lds_swiz32(bo.x, lane);
                    sum = sc32_fnma(make_float2(s_re[ui], s_im[ui]),
                                    make_float2(r_re[xi], r_im[xi]), sum);
                }
                unsigned int di = lds_swiz32(diag_slots[k], lane);
                float2 xk = sc32_mul(sum, make_float2(s_re[di], s_im[di]));
                if (!sc32_is_finite(xk)) { ok = 0u; break; }
                r_re[ki] = xk.x;
                r_im[ki] = xk.y;
            }
            if (ok == 0u) { break; }

            for (unsigned int piv_c = 0u; piv_c < N; ++piv_c) {
                unsigned int orig_c = perm_pair[piv_c].y;
                unsigned int ci = lds_swiz32(piv_c, lane);
                rhs_io[(io_base + orig_c) * S_work + tid] = make_float2(r_re[ci], r_im[ci]);
            }
        }
    }

    status_out[tid] = ok;
}
"#;
