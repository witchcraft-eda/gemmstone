//! HIP kernel sources and compiled pipeline cache for batched dense LU.
#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct BatchedDenseLuParams {
    pub(super) n: u32,
    pub(super) batch_size: u32,
    pub(super) stride: u32,
    pub(super) min_pivot_f32: f32,
    pub(super) min_pivot_f64: f64,
}

// SAFETY: `BatchedDenseLuParams` is `#[repr(C)]` of `u32`/`f32`/`f64` with natural 8-byte alignment
// (16 bytes of 32-bit fields followed by 8-byte `f64`, zero padding gaps).
unsafe impl HipPod for BatchedDenseLuParams {}

const DENSE_LU_PARAMS_HIP: &str = r#"
struct BatchedDenseLuParams {
    unsigned int n;
    unsigned int batch_size;
    unsigned int stride;
    float min_pivot_f32;
    double min_pivot_f64;
};
"#;

const DENSE_LU_FAST_HIP: &str = r#"
// 100% coalesced SoA layout:
//   mat[(r * n + c) * stride + b], rhs[r * stride + b], piv_out[r * stride + b], status_out[b].
extern "C" __global__ void batched_dense_lu_real_f32(
    float* mat,
    float* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    unsigned long long S = p.stride;
    #define A_R32(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_R32(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_R32(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_R32(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = fabsf(A_R32(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = fabsf(A_R32(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) {
            status_out[b] = 0u;
            return;
        }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float tmp = A_R32(k, c);
                A_R32(k, c) = A_R32(p_row, c);
                A_R32(p_row, c) = tmp;
            }
            float tx = X_R32(k); X_R32(k) = X_R32(p_row); X_R32(p_row) = tx;
            unsigned int tp = P_R32(k); P_R32(k) = P_R32(p_row); P_R32(p_row) = tp;
        }
        float inv_p = 1.0f / A_R32(k, k);
        float xk = X_R32(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float mult = A_R32(r, k) * inv_p;
            A_R32(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_R32(r, c) = fmaf(-mult, A_R32(k, c), A_R32(r, c));
            }
            X_R32(r) = fmaf(-mult, xk, X_R32(r));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float sum = X_R32(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = fmaf(-A_R32(ku, c), X_R32(c), sum);
        }
        float d = A_R32(ku, ku);
        if (!isfinite(d) || fabsf(d) <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_R32(ku) = sum / d;
    }
    status_out[b] = 1u;
    #undef A_R32
    #undef X_R32
    #undef P_R32
}

extern "C" __global__ void batched_dense_lu_real_f64(
    double* mat,
    double* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    unsigned long long S = p.stride;
    #define A_R64(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_R64(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_R64(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_R64(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        double max_v = fabs(A_R64(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            double v = fabs(A_R64(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f64) {
            status_out[b] = 0u;
            return;
        }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                double tmp = A_R64(k, c);
                A_R64(k, c) = A_R64(p_row, c);
                A_R64(p_row, c) = tmp;
            }
            double tx = X_R64(k); X_R64(k) = X_R64(p_row); X_R64(p_row) = tx;
            unsigned int tp = P_R64(k); P_R64(k) = P_R64(p_row); P_R64(p_row) = tp;
        }
        double inv_p = 1.0 / A_R64(k, k);
        double xk = X_R64(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            double mult = A_R64(r, k) * inv_p;
            A_R64(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_R64(r, c) = fma(-mult, A_R64(k, c), A_R64(r, c));
            }
            X_R64(r) = fma(-mult, xk, X_R64(r));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        double sum = X_R64(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = fma(-A_R64(ku, c), X_R64(c), sum);
        }
        double d = A_R64(ku, ku);
        if (!isfinite(d) || fabs(d) <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        X_R64(ku) = sum / d;
    }
    status_out[b] = 1u;
    #undef A_R64
    #undef X_R64
    #undef P_R64
}

__device__ __forceinline__ float2 c32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 c32_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ float c32_abs1(float2 a) {
    return fabsf(a.x) + fabsf(a.y);
}
__device__ __forceinline__ float2 c32_div(float2 a, float2 b) {
    float ab = fabsf(b.x);
    float bb = fabsf(b.y);
    if (ab >= bb) {
        float r = b.y / b.x;
        float den = fmaf(b.y, r, b.x);
        return make_float2(fmaf(a.y, r, a.x) / den, fmaf(-a.x, r, a.y) / den);
    } else {
        float r = b.x / b.y;
        float den = fmaf(b.x, r, b.y);
        return make_float2(fmaf(a.x, r, a.y) / den, fmaf(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void batched_dense_lu_cplx_f32(
    float2* mat,
    float2* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    unsigned long long S = p.stride;
    #define A_C32(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_C32(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_C32(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_C32(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = c32_abs1(A_C32(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = c32_abs1(A_C32(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float2 tmp = A_C32(k, c);
                A_C32(k, c) = A_C32(p_row, c);
                A_C32(p_row, c) = tmp;
            }
            float2 tx = X_C32(k); X_C32(k) = X_C32(p_row); X_C32(p_row) = tx;
            unsigned int tp = P_C32(k); P_C32(k) = P_C32(p_row); P_C32(p_row) = tp;
        }
        float2 pv = A_C32(k, k);
        float2 inv_pv = c32_div(make_float2(1.0f, 0.0f), pv);
        bool use_inv = isfinite(inv_pv.x) && isfinite(inv_pv.y);
        float2 xk = X_C32(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float2 mult = use_inv ? c32_mul(A_C32(r, k), inv_pv) : c32_div(A_C32(r, k), pv);
            A_C32(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_C32(r, c) = c32_sub(A_C32(r, c), c32_mul(mult, A_C32(k, c)));
            }
            X_C32(r) = c32_sub(X_C32(r), c32_mul(mult, xk));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float2 sum = X_C32(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = c32_sub(sum, c32_mul(A_C32(ku, c), X_C32(c)));
        }
        float2 d = A_C32(ku, ku);
        float dm = c32_abs1(d);
        if (!isfinite(dm) || dm <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_C32(ku) = c32_div(sum, d);
    }
    status_out[b] = 1u;
    #undef A_C32
    #undef X_C32
    #undef P_C32
}

__device__ __forceinline__ double2 c64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 c64_sub(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ double c64_abs1(double2 a) {
    return fabs(a.x) + fabs(a.y);
}
__device__ __forceinline__ double2 c64_div(double2 a, double2 b) {
    double ab = fabs(b.x);
    double bb = fabs(b.y);
    if (ab >= bb) {
        double r = b.y / b.x;
        double den = fma(b.y, r, b.x);
        return make_double2(fma(a.y, r, a.x) / den, fma(-a.x, r, a.y) / den);
    } else {
        double r = b.x / b.y;
        double den = fma(b.x, r, b.y);
        return make_double2(fma(a.x, r, a.y) / den, fma(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void batched_dense_lu_cplx_f64(
    double2* mat,
    double2* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    unsigned long long S = p.stride;
    #define A_C64(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_C64(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_C64(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_C64(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        double max_v = c64_abs1(A_C64(k, k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            double v = c64_abs1(A_C64(r, k));
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                double2 tmp = A_C64(k, c);
                A_C64(k, c) = A_C64(p_row, c);
                A_C64(p_row, c) = tmp;
            }
            double2 tx = X_C64(k); X_C64(k) = X_C64(p_row); X_C64(p_row) = tx;
            unsigned int tp = P_C64(k); P_C64(k) = P_C64(p_row); P_C64(p_row) = tp;
        }
        double2 pv = A_C64(k, k);
        double2 inv_pv = c64_div(make_double2(1.0, 0.0), pv);
        bool use_inv = isfinite(inv_pv.x) && isfinite(inv_pv.y);
        double2 xk = X_C64(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            double2 mult = use_inv ? c64_mul(A_C64(r, k), inv_pv) : c64_div(A_C64(r, k), pv);
            A_C64(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_C64(r, c) = c64_sub(A_C64(r, c), c64_mul(mult, A_C64(k, c)));
            }
            X_C64(r) = c64_sub(X_C64(r), c64_mul(mult, xk));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        double2 sum = X_C64(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = c64_sub(sum, c64_mul(A_C64(ku, c), X_C64(c)));
        }
        double2 d = A_C64(ku, ku);
        double dm = c64_abs1(d);
        if (!isfinite(dm) || dm <= p.min_pivot_f64) { status_out[b] = 0u; return; }
        X_C64(ku) = c64_div(sum, d);
    }
    status_out[b] = 1u;
    #undef A_C64
    #undef X_C64
    #undef P_C64
}
"#;

const DENSE_LU_DS_BODY_HIP: &str = r#"
extern "C" __global__ void batched_dense_lu_real_ds(
    float2* mat,
    float2* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    unsigned long long S = p.stride;
    #define A_DS(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_DS(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_DS(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_DS(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float max_v = fabsf(A_DS(k, k).x);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float v = fabsf(A_DS(r, k).x);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float2 tmp = A_DS(k, c);
                A_DS(k, c) = A_DS(p_row, c);
                A_DS(p_row, c) = tmp;
            }
            float2 tx = X_DS(k); X_DS(k) = X_DS(p_row); X_DS(p_row) = tx;
            unsigned int tp = P_DS(k); P_DS(k) = P_DS(p_row); P_DS(p_row) = tp;
        }
        float2 inv_p = ds_div(ds_make(1.0f, 0.0f), A_DS(k, k));
        float2 xk = X_DS(k);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float2 mult = ds_mul(A_DS(r, k), inv_p);
            A_DS(r, k) = mult;
            for (unsigned int c = k + 1u; c < n; ++c) {
                A_DS(r, c) = ds_sub(A_DS(r, c), ds_mul(mult, A_DS(k, c)));
            }
            X_DS(r) = ds_sub(X_DS(r), ds_mul(mult, xk));
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        float2 sum = X_DS(ku);
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = ds_sub(sum, ds_mul(A_DS(ku, c), X_DS(c)));
        }
        float2 d = A_DS(ku, ku);
        if (!isfinite(d.x) || fabsf(d.x) <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_DS(ku) = ds_div(sum, d);
    }
    status_out[b] = 1u;
    #undef A_DS
    #undef X_DS
    #undef P_DS
}

__device__ __forceinline__ ds_complex f4_to_dsc(float4 v) {
    return dsc_make(ds_make(v.x, v.y), ds_make(v.z, v.w));
}
__device__ __forceinline__ float4 dsc_to_f4(ds_complex z) {
    return make_float4(z.re.x, z.re.y, z.im.x, z.im.y);
}

extern "C" __global__ void batched_dense_lu_cplx_ds(
    float4* mat,
    float4* rhs,
    unsigned int* piv_out,
    unsigned int* status_out,
    BatchedDenseLuParams p)
{
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.batch_size) { return; }
    unsigned int n = p.n;
    unsigned long long S = p.stride;
    #define A_CDS(r, c) mat[((unsigned long long)((r) * n + (c))) * S + b]
    #define X_CDS(r)    rhs[(unsigned long long)(r) * S + b]
    #define P_CDS(r)    piv_out[(unsigned long long)(r) * S + b]

    for (unsigned int i = 0u; i < n; ++i) { P_CDS(i) = i; }

    for (unsigned int k = 0u; k < n; ++k) {
        unsigned int p_row = k;
        float4 akk = A_CDS(k, k);
        float max_v = fabsf(akk.x) + fabsf(akk.z);
        for (unsigned int r = k + 1u; r < n; ++r) {
            float4 ark = A_CDS(r, k);
            float v = fabsf(ark.x) + fabsf(ark.z);
            if (v > max_v) { max_v = v; p_row = r; }
        }
        if (!isfinite(max_v) || max_v <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        if (p_row != k) {
            for (unsigned int c = 0u; c < n; ++c) {
                float4 tmp = A_CDS(k, c);
                A_CDS(k, c) = A_CDS(p_row, c);
                A_CDS(p_row, c) = tmp;
            }
            float4 tx = X_CDS(k); X_CDS(k) = X_CDS(p_row); X_CDS(p_row) = tx;
            unsigned int tp = P_CDS(k); P_CDS(k) = P_CDS(p_row); P_CDS(p_row) = tp;
        }
        ds_complex pv = f4_to_dsc(A_CDS(k, k));
        ds_complex inv_pv = dsc_div(dsc_from_f32(1.0f, 0.0f), pv);
        bool use_inv = isfinite(inv_pv.re.x) && isfinite(inv_pv.im.x);
        ds_complex xk = f4_to_dsc(X_CDS(k));
        for (unsigned int r = k + 1u; r < n; ++r) {
            ds_complex ark = f4_to_dsc(A_CDS(r, k));
            ds_complex mult = use_inv ? dsc_mul(ark, inv_pv) : dsc_div(ark, pv);
            A_CDS(r, k) = dsc_to_f4(mult);
            for (unsigned int c = k + 1u; c < n; ++c) {
                ds_complex cur = f4_to_dsc(A_CDS(r, c));
                ds_complex upd = dsc_sub(cur, dsc_mul(mult, f4_to_dsc(A_CDS(k, c))));
                A_CDS(r, c) = dsc_to_f4(upd);
            }
            ds_complex xr = dsc_sub(f4_to_dsc(X_CDS(r)), dsc_mul(mult, xk));
            X_CDS(r) = dsc_to_f4(xr);
        }
    }
    for (int k = (int)n - 1; k >= 0; --k) {
        unsigned int ku = (unsigned int)k;
        ds_complex sum = f4_to_dsc(X_CDS(ku));
        for (unsigned int c = ku + 1u; c < n; ++c) {
            sum = dsc_sub(sum, dsc_mul(f4_to_dsc(A_CDS(ku, c)), f4_to_dsc(X_CDS(c))));
        }
        ds_complex d = f4_to_dsc(A_CDS(ku, ku));
        float dm = fabsf(d.re.x) + fabsf(d.im.x);
        if (!isfinite(dm) || dm <= p.min_pivot_f32) { status_out[b] = 0u; return; }
        X_CDS(ku) = dsc_to_f4(dsc_div(sum, d));
    }
    status_out[b] = 1u;
    #undef A_CDS
    #undef X_CDS
    #undef P_CDS
}
"#;

pub(super) struct DenseLuPipelines {
    pub(super) real_f32: Arc<HipPipeline>,
    pub(super) real_f64: Arc<HipPipeline>,
    pub(super) cplx_f32: Arc<HipPipeline>,
    pub(super) cplx_f64: Arc<HipPipeline>,
    pub(super) real_ds: Arc<HipPipeline>,
    pub(super) cplx_ds: Arc<HipPipeline>,
}

static DENSE_LU_PIPES: OnceLock<Result<DenseLuPipelines, HipError>> = OnceLock::new();

pub(super) fn dense_lu_pipelines(ctx: &HipContext) -> Result<&'static DenseLuPipelines, HipError> {
    let res = DENSE_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{DENSE_LU_PARAMS_HIP}\n{DENSE_LU_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_dense_lu_fast_v2",
                &fast_src,
                &[
                    "batched_dense_lu_real_f32",
                    "batched_dense_lu_real_f64",
                    "batched_dense_lu_cplx_f32",
                    "batched_dense_lu_cplx_f64",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        let ds_src =
            format!("{DS_FLOAT2_HIP_HEADER}\n{DENSE_LU_PARAMS_HIP}\n{DENSE_LU_DS_BODY_HIP}");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_dense_lu_ds_v2",
                &ds_src,
                &["batched_dense_lu_real_ds", "batched_dense_lu_cplx_ds"],
                &HipCompileOptions::strict_ieee(),
            )?
            .into_iter();
        Ok(DenseLuPipelines {
            real_f32: fast_it.next().expect("real_f32"),
            real_f64: fast_it.next().expect("real_f64"),
            cplx_f32: fast_it.next().expect("cplx_f32"),
            cplx_f64: fast_it.next().expect("cplx_f64"),
            real_ds: ds_it.next().expect("real_ds"),
            cplx_ds: ds_it.next().expect("cplx_ds"),
        })
    });
    res.as_ref().map_err(Clone::clone)
}

#[inline]
pub(super) fn dense_elem_bytes(prec: HipGpuPrecision, is_complex: bool) -> usize {
    match (prec, is_complex) {
        (HipGpuPrecision::Fp32, false) => 4,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, false)
        | (HipGpuPrecision::Fp32, true) => 8,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, true) => 16,
        (HipGpuPrecision::Auto, _) => unreachable!(),
    }
}
