//! AMD HIP GPU lockstep SoA execution engine for [`BatchRefactorTape`] supporting real (`f64`)
//! and complex (`Complex64`) batched sparse LU refactorization and triangular solves in `Fp32`,
//! ~48-bit `DoubleSingle` (`ds_float2`), or native `Fp64` (`Auto` picks `DoubleSingle` on RDNA
//! and `Fp64` on CDNA), overlapped with Zen 5 `FP64` iterative-refinement polish via double-buffered
//! [`cauldrun_hip::HipFlight`] pipelining and transparent CPU fallback when `CAULDRUN_DISABLE_HIP=1`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipKernelArgs,
    HipPipeline, HipPod, c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds,
};
use gemmstone_core::{Complex64, SolveError};
use gemmstone_sparse::BatchRefactorTape;

use crate::kernels::HipGpuPrecision;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedTapedParams {
    n: u32,
    num_slots: u32,
    batch_size: u32,
    stride: u32,
    num_fwd_ops: u32,
    min_pivot_f32: f32,
    mode: u32,
    _pad: u32,
    min_pivot_f64: f64,
}

// SAFETY: `BatchedTapedParams` is `#[repr(C)]` of `u32`/`f32`/`f64` with explicit padding.
unsafe impl HipPod for BatchedTapedParams {}

const TAPED_COMMON_HIP: &str = r#"
struct TapeDivOp {
    unsigned int dst_slot;
    unsigned int piv_slot;
};

struct TapeFmaOp {
    unsigned int dst_slot;
    unsigned int l_slot;
    unsigned int u_slot;
};

struct TapeTriOp {
    unsigned int dst_row;
    unsigned int src_row;
    unsigned int slot;
};

struct BatchedTapedParams {
    unsigned int n;
    unsigned int num_slots;
    unsigned int batch_size;
    unsigned int stride;
    unsigned int num_fwd_ops;
    float min_pivot_f32;
    unsigned int mode;
    unsigned int _pad;
    double min_pivot_f64;
};
"#;

const TAPED_FAST_HIP: &str = r#"
extern "C" __global__ void taped_lu_real_f32(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float* slots,
    float* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned int S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            float piv = slots[diag_slots[k] * S + tid];
            if (!isfinite(piv) || piv == 0.0f || fabsf(piv) < min_piv) { ok = 0u; break; }
            float inv_piv = 1.0f / piv;
            if (!isfinite(inv_piv)) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                slots[div_ops[op].dst_slot * S + tid] *= inv_piv;
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                float lv = slots[fma_ops[op].l_slot * S + tid];
                float uv = slots[fma_ops[op].u_slot * S + tid];
                unsigned int dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = fmaf(-lv, uv, slots[dst]);
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned int dst = fwd_ops[op].dst_row * S + tid;
            unsigned int src = fwd_ops[op].src_row * S + tid;
            float lv = slots[fwd_ops[op].slot * S + tid];
            rhs[dst] = fmaf(-lv, rhs[src], rhs[dst]);
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float sum = rhs[k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                float uv = slots[back_ops[op].slot * S + tid];
                float xv = rhs[back_ops[op].src_row * S + tid];
                sum = fmaf(-uv, xv, sum);
            }
            float diag = slots[diag_slots[k] * S + tid];
            if (!isfinite(diag) || diag == 0.0f || fabsf(diag) < min_piv) { ok = 0u; break; }
            float xk = sum / diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

extern "C" __global__ void taped_lu_real_f64(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    double* slots,
    double* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned int S = p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            double piv = slots[diag_slots[k] * S + tid];
            if (!isfinite(piv) || piv == 0.0 || fabs(piv) < min_piv) { ok = 0u; break; }
            double inv_piv = 1.0 / piv;
            if (!isfinite(inv_piv)) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                slots[div_ops[op].dst_slot * S + tid] *= inv_piv;
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                double lv = slots[fma_ops[op].l_slot * S + tid];
                double uv = slots[fma_ops[op].u_slot * S + tid];
                unsigned int dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = fma(-lv, uv, slots[dst]);
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned int dst = fwd_ops[op].dst_row * S + tid;
            unsigned int src = fwd_ops[op].src_row * S + tid;
            double lv = slots[fwd_ops[op].slot * S + tid];
            rhs[dst] = fma(-lv, rhs[src], rhs[dst]);
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double sum = rhs[k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                double uv = slots[back_ops[op].slot * S + tid];
                double xv = rhs[back_ops[op].src_row * S + tid];
                sum = fma(-uv, xv, sum);
            }
            double diag = slots[diag_slots[k] * S + tid];
            if (!isfinite(diag) || diag == 0.0 || fabs(diag) < min_piv) { ok = 0u; break; }
            double xk = sum / diag;
            if (!isfinite(xk)) { ok = 0u; break; }
            rhs[k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ float2 tc32_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 tc32_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ float2 tc32_div(float2 a, float2 b) {
    if (fabsf(b.x) >= fabsf(b.y)) {
        float r = b.y / b.x;
        float den = fmaf(b.y, r, b.x);
        return make_float2(fmaf(a.y, r, a.x) / den, fmaf(-a.x, r, a.y) / den);
    } else {
        float r = b.x / b.y;
        float den = fmaf(b.x, r, b.y);
        return make_float2(fmaf(a.x, r, a.y) / den, fmaf(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void taped_lu_cplx_f32(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned int S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            float2 piv = slots[diag_slots[k] * S + tid];
            float pm = hypotf(piv.x, piv.y);
            if (!isfinite(pm) || pm < min_piv || pm == 0.0f) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned int d = div_ops[op].dst_slot * S + tid;
                slots[d] = tc32_div(slots[d], piv);
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                float2 lv = slots[fma_ops[op].l_slot * S + tid];
                float2 uv = slots[fma_ops[op].u_slot * S + tid];
                unsigned int dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = tc32_sub(slots[dst], tc32_mul(lv, uv));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned int dst = fwd_ops[op].dst_row * S + tid;
            unsigned int src = fwd_ops[op].src_row * S + tid;
            float2 lv = slots[fwd_ops[op].slot * S + tid];
            rhs[dst] = tc32_sub(rhs[dst], tc32_mul(lv, rhs[src]));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float2 sum = rhs[k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                float2 uv = slots[back_ops[op].slot * S + tid];
                float2 xv = rhs[back_ops[op].src_row * S + tid];
                sum = tc32_sub(sum, tc32_mul(uv, xv));
            }
            float2 diag = slots[diag_slots[k] * S + tid];
            float dm = hypotf(diag.x, diag.y);
            if (!isfinite(dm) || dm < min_piv || dm == 0.0f) { ok = 0u; break; }
            rhs[k * S + tid] = tc32_div(sum, diag);
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ double2 tc64_mul(double2 a, double2 b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ double2 tc64_sub(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ double2 tc64_div(double2 a, double2 b) {
    if (fabs(b.x) >= fabs(b.y)) {
        double r = b.y / b.x;
        double den = fma(b.y, r, b.x);
        return make_double2(fma(a.y, r, a.x) / den, fma(-a.x, r, a.y) / den);
    } else {
        double r = b.x / b.y;
        double den = fma(b.x, r, b.y);
        return make_double2(fma(a.x, r, a.y) / den, fma(a.y, r, -a.x) / den);
    }
}

extern "C" __global__ void taped_lu_cplx_f64(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    double2* slots,
    double2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned int S = p.stride;
    unsigned int N = p.n;
    double min_piv = p.min_pivot_f64;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            double2 piv = slots[diag_slots[k] * S + tid];
            double pm = hypot(piv.x, piv.y);
            if (!isfinite(pm) || pm < min_piv || pm == 0.0) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned int d = div_ops[op].dst_slot * S + tid;
                slots[d] = tc64_div(slots[d], piv);
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                double2 lv = slots[fma_ops[op].l_slot * S + tid];
                double2 uv = slots[fma_ops[op].u_slot * S + tid];
                unsigned int dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = tc64_sub(slots[dst], tc64_mul(lv, uv));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned int dst = fwd_ops[op].dst_row * S + tid;
            unsigned int src = fwd_ops[op].src_row * S + tid;
            double2 lv = slots[fwd_ops[op].slot * S + tid];
            rhs[dst] = tc64_sub(rhs[dst], tc64_mul(lv, rhs[src]));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            double2 sum = rhs[k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                double2 uv = slots[back_ops[op].slot * S + tid];
                double2 xv = rhs[back_ops[op].src_row * S + tid];
                sum = tc64_sub(sum, tc64_mul(uv, xv));
            }
            double2 diag = slots[diag_slots[k] * S + tid];
            double dm = hypot(diag.x, diag.y);
            if (!isfinite(dm) || dm < min_piv || dm == 0.0) { ok = 0u; break; }
            rhs[k * S + tid] = tc64_div(sum, diag);
        }
    }
    status_out[tid] = ok;
}
"#;

const TAPED_DS_BODY_HIP: &str = r#"
extern "C" __global__ void taped_lu_real_ds(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float2* slots,
    float2* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned int S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            float2 piv = slots[diag_slots[k] * S + tid];
            if (!isfinite(piv.x) || !isfinite(piv.y) || piv.x == 0.0f || fabsf(piv.x) < min_piv) {
                ok = 0u; break;
            }
            float2 inv_piv = ds_div(ds_make(1.0f, 0.0f), piv);
            if (!isfinite(inv_piv.x) || !isfinite(inv_piv.y)) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned int d = div_ops[op].dst_slot * S + tid;
                slots[d] = ds_mul(slots[d], inv_piv);
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                float2 lv = slots[fma_ops[op].l_slot * S + tid];
                float2 uv = slots[fma_ops[op].u_slot * S + tid];
                unsigned int dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = ds_sub(slots[dst], ds_mul(lv, uv));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned int dst = fwd_ops[op].dst_row * S + tid;
            unsigned int src = fwd_ops[op].src_row * S + tid;
            float2 lv = slots[fwd_ops[op].slot * S + tid];
            rhs[dst] = ds_sub(rhs[dst], ds_mul(lv, rhs[src]));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            float2 sum = rhs[k * S + tid];
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                float2 uv = slots[back_ops[op].slot * S + tid];
                float2 xv = rhs[back_ops[op].src_row * S + tid];
                sum = ds_sub(sum, ds_mul(uv, xv));
            }
            float2 diag = slots[diag_slots[k] * S + tid];
            if (!isfinite(diag.x) || !isfinite(diag.y) || diag.x == 0.0f || fabsf(diag.x) < min_piv) {
                ok = 0u; break;
            }
            float2 xk = ds_div(sum, diag);
            if (!isfinite(xk.x) || !isfinite(xk.y)) { ok = 0u; break; }
            rhs[k * S + tid] = xk;
        }
    }
    status_out[tid] = ok;
}

__device__ __forceinline__ ds_complex tf4_to_dsc(float4 v) {
    return dsc_make(ds_make(v.x, v.y), ds_make(v.z, v.w));
}
__device__ __forceinline__ float4 tdsc_to_f4(ds_complex z) {
    return make_float4(z.re.x, z.re.y, z.im.x, z.im.y);
}

extern "C" __global__ void taped_lu_cplx_ds(
    const unsigned int* diag_slots,
    const unsigned int* div_ptr,
    const TapeDivOp* div_ops,
    const unsigned int* fma_ptr,
    const TapeFmaOp* fma_ops,
    const TapeTriOp* fwd_ops,
    const unsigned int* back_ptr,
    const TapeTriOp* back_ops,
    float4* slots,
    float4* rhs,
    unsigned int* status_out,
    BatchedTapedParams p)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.batch_size) { return; }
    unsigned int S = p.stride;
    unsigned int N = p.n;
    float min_piv = p.min_pivot_f32;
    unsigned int ok = 1u;

    if (p.mode != 2u) {
        for (unsigned int k = 0u; k < N; ++k) {
            ds_complex piv = tf4_to_dsc(slots[diag_slots[k] * S + tid]);
            float pm = hypotf(piv.re.x, piv.im.x);
            if (!isfinite(pm) || pm < min_piv || pm == 0.0f) { ok = 0u; break; }
            unsigned int ds = div_ptr[k], de = div_ptr[k + 1u];
            for (unsigned int op = ds; op < de; ++op) {
                unsigned int d = div_ops[op].dst_slot * S + tid;
                slots[d] = tdsc_to_f4(dsc_div(tf4_to_dsc(slots[d]), piv));
            }
            unsigned int fs = fma_ptr[k], fe = fma_ptr[k + 1u];
            for (unsigned int op = fs; op < fe; ++op) {
                ds_complex lv = tf4_to_dsc(slots[fma_ops[op].l_slot * S + tid]);
                ds_complex uv = tf4_to_dsc(slots[fma_ops[op].u_slot * S + tid]);
                unsigned int dst = fma_ops[op].dst_slot * S + tid;
                slots[dst] = tdsc_to_f4(dsc_sub(tf4_to_dsc(slots[dst]), dsc_mul(lv, uv)));
            }
        }
    }
    if (ok == 1u && p.mode != 1u) {
        for (unsigned int op = 0u; op < p.num_fwd_ops; ++op) {
            unsigned int dst = fwd_ops[op].dst_row * S + tid;
            unsigned int src = fwd_ops[op].src_row * S + tid;
            ds_complex lv = tf4_to_dsc(slots[fwd_ops[op].slot * S + tid]);
            rhs[dst] = tdsc_to_f4(dsc_sub(tf4_to_dsc(rhs[dst]), dsc_mul(lv, tf4_to_dsc(rhs[src]))));
        }
        for (unsigned int step = 0u; step < N; ++step) {
            unsigned int k = N - 1u - step;
            ds_complex sum = tf4_to_dsc(rhs[k * S + tid]);
            unsigned int bs = back_ptr[step], be = back_ptr[step + 1u];
            for (unsigned int op = bs; op < be; ++op) {
                ds_complex uv = tf4_to_dsc(slots[back_ops[op].slot * S + tid]);
                ds_complex xv = tf4_to_dsc(rhs[back_ops[op].src_row * S + tid]);
                sum = dsc_sub(sum, dsc_mul(uv, xv));
            }
            ds_complex diag = tf4_to_dsc(slots[diag_slots[k] * S + tid]);
            float dm = hypotf(diag.re.x, diag.im.x);
            if (!isfinite(dm) || dm < min_piv || dm == 0.0f) { ok = 0u; break; }
            rhs[k * S + tid] = tdsc_to_f4(dsc_div(sum, diag));
        }
    }
    status_out[tid] = ok;
}
"#;

struct TapedLuPipelines {
    real_f32: Arc<HipPipeline>,
    real_f64: Arc<HipPipeline>,
    cplx_f32: Arc<HipPipeline>,
    cplx_f64: Arc<HipPipeline>,
    real_ds: Arc<HipPipeline>,
    cplx_ds: Arc<HipPipeline>,
}

static TAPED_LU_PIPES: OnceLock<Result<TapedLuPipelines, HipError>> = OnceLock::new();

fn taped_lu_pipelines(ctx: &HipContext) -> Result<&'static TapedLuPipelines, HipError> {
    let res = TAPED_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{TAPED_COMMON_HIP}\n{TAPED_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_fast_v1",
                &fast_src,
                &[
                    "taped_lu_real_f32",
                    "taped_lu_real_f64",
                    "taped_lu_cplx_f32",
                    "taped_lu_cplx_f64",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        let ds_src = format!("{DS_FLOAT2_HIP_HEADER}\n{TAPED_COMMON_HIP}\n{TAPED_DS_BODY_HIP}");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_ds_v1",
                &ds_src,
                &["taped_lu_real_ds", "taped_lu_cplx_ds"],
                &HipCompileOptions::strict_ieee(),
            )?
            .into_iter();
        Ok(TapedLuPipelines {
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

/// Execution summary returned by [`HipBatchedTapedLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipBatchedTapedReport {
    /// Number of batch lanes whose pivots remained stable (`ok_lanes[t] == true`).
    pub stable_lanes: usize,
    /// `true` if the batch ran on AMD HIP GPU; `false` on CPU fallback.
    pub used_hip: bool,
    /// Resolved precision executed on the GPU (or `Fp64` on CPU fallback).
    pub precision: HipGpuPrecision,
    /// Maximum componentwise backward error when Zen 5 `FP64` polish was requested.
    pub max_backward_error: Option<f64>,
    /// Cumulative GPU elapsed milliseconds across flights, if measured.
    pub gpu_ms: Option<f32>,
}

struct UploadedHipTape {
    ctx: &'static HipContext,
    pipes: &'static TapedLuPipelines,
    diag_slots: HipBuffer,
    div_ptr: HipBuffer,
    div_ops: HipBuffer,
    fma_ptr: HipBuffer,
    fma_ops: HipBuffer,
    fwd_ops: HipBuffer,
    back_ptr: HipBuffer,
    back_ops: HipBuffer,
}

/// Reusable AMD HIP GPU / Zen 5 CPU executor for [`BatchRefactorTape`] (real & complex).
///
/// Uploads the compiled elimination & triangular-solve bytecode once into GPU VRAM when HIP is
/// available, supports `Fp32`, ~48-bit `DoubleSingle`, and native `Fp64` (`Auto` chooses
/// `DoubleSingle` on RDNA and `Fp64` on CDNA), overlaps GPU execution with Zen 5 `FP64` polish
/// via double-buffered [`cauldrun_hip::HipFlight`] chunks, and falls back transparently to CPU
/// when HIP is unavailable or `CAULDRUN_DISABLE_HIP=1`.
pub struct HipBatchedTapedLu {
    tape: BatchRefactorTape,
    gpu: Option<UploadedHipTape>,
}

impl std::fmt::Debug for HipBatchedTapedLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedTapedLu")
            .field("nrows", &self.tape.nrows())
            .field("num_slots", &self.tape.num_slots())
            .field("using_hip", &self.gpu.is_some())
            .finish()
    }
}

fn upload_or_dummy<T: HipPod>(ctx: &HipContext, data: &[T]) -> Result<HipBuffer, HipError> {
    if data.is_empty() {
        ctx.alloc_device::<T>(1)
    } else {
        ctx.upload_device(data)
    }
}

impl HipBatchedTapedLu {
    /// Upload `tape` bytecode to AMD HIP GPU when available, retaining `tape` for CPU fallback
    /// and Zen 5 `FP64` iterative-refinement polish.
    #[must_use]
    pub fn new(tape: BatchRefactorTape) -> Self {
        let gpu = Self::try_upload(&tape).ok();
        Self { tape, gpu }
    }

    fn try_upload(tape: &BatchRefactorTape) -> Result<UploadedHipTape, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = taped_lu_pipelines(ctx)?;
        let div_words: Vec<[u32; 2]> = tape
            .div_ops()
            .iter()
            .map(|o| [o.dst_slot, o.piv_slot])
            .collect();
        let fma_words: Vec<[u32; 3]> = tape
            .fma_ops()
            .iter()
            .map(|o| [o.dst_slot, o.l_slot, o.u_slot])
            .collect();
        let fwd_words: Vec<[u32; 3]> = tape
            .fwd_ops()
            .iter()
            .map(|o| [o.dst_row, o.src_row, o.slot])
            .collect();
        let back_words: Vec<[u32; 3]> = tape
            .back_ops()
            .iter()
            .map(|o| [o.dst_row, o.src_row, o.slot])
            .collect();
        Ok(UploadedHipTape {
            ctx,
            pipes,
            diag_slots: upload_or_dummy(ctx, tape.diag_slots())?,
            div_ptr: upload_or_dummy(ctx, tape.div_ptr())?,
            div_ops: upload_or_dummy(ctx, &div_words)?,
            fma_ptr: upload_or_dummy(ctx, tape.fma_ptr())?,
            fma_ops: upload_or_dummy(ctx, &fma_words)?,
            fwd_ops: upload_or_dummy(ctx, &fwd_words)?,
            back_ptr: upload_or_dummy(ctx, tape.back_ptr())?,
            back_ops: upload_or_dummy(ctx, &back_words)?,
        })
    }

    /// Borrow the underlying [`BatchRefactorTape`].
    #[must_use]
    #[inline]
    pub fn tape(&self) -> &BatchRefactorTape {
        &self.tape
    }

    /// Return `true` when bytecode is resident on AMD HIP GPU.
    #[must_use]
    #[inline]
    pub fn is_using_hip(&self) -> bool {
        self.gpu.is_some()
    }

    /// Factor and solve `batch_size` real systems in SoA `f64` layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`) with optional
    /// overlapped Zen 5 `FP64` iterative-refinement polish (`polish_steps > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`], [`SolveError::DimensionMismatch`], or
    /// [`SolveError::OutOfRange`] on invalid inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_f64(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, SolveError> {
        validate_taped_slices(
            &self.tape,
            slots.len(),
            rhs_piv.len(),
            batch_size,
            stride,
            min_pivot,
            ok_lanes.len(),
        )?;
        let n = self.tape.nrows();
        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(HipBatchedTapedReport {
                stable_lanes: batch_size,
                used_hip: false,
                precision: HipGpuPrecision::Fp64,
                max_backward_error: Some(0.0),
                gpu_ms: None,
            });
        }

        if let Some(gpu) = &self.gpu
            && let Ok(rep) = self.run_real_hip(
                gpu,
                slots,
                rhs_piv,
                batch_size,
                stride,
                precision,
                min_pivot,
                polish_steps,
                ok_lanes,
            )
        {
            return Ok(rep);
        }

        let stable_lanes = self.tape.factor_and_solve_pivoted_soa(
            slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
        )?;
        Ok(HipBatchedTapedReport {
            stable_lanes,
            used_hip: false,
            precision: HipGpuPrecision::Fp64,
            max_backward_error: None,
            gpu_ms: None,
        })
    }

    /// Factor and solve `batch_size` complex (`Complex64`) systems in SoA layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`) with optional
    /// overlapped Zen 5 `Complex64` iterative-refinement polish (`polish_steps > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`], [`SolveError::DimensionMismatch`], or
    /// [`SolveError::OutOfRange`] on invalid inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_c64(
        &self,
        slots: &mut [Complex64],
        rhs_piv: &mut [Complex64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, SolveError> {
        validate_taped_slices(
            &self.tape,
            slots.len(),
            rhs_piv.len(),
            batch_size,
            stride,
            min_pivot,
            ok_lanes.len(),
        )?;
        let n = self.tape.nrows();
        if batch_size == 0 || n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(HipBatchedTapedReport {
                stable_lanes: batch_size,
                used_hip: false,
                precision: HipGpuPrecision::Fp64,
                max_backward_error: Some(0.0),
                gpu_ms: None,
            });
        }

        if let Some(gpu) = &self.gpu
            && let Ok(rep) = self.run_complex_hip(
                gpu,
                slots,
                rhs_piv,
                batch_size,
                stride,
                precision,
                min_pivot,
                polish_steps,
                ok_lanes,
            )
        {
            return Ok(rep);
        }

        let stable = cpu_taped_complex(
            &self.tape, slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
        );
        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: false,
            precision: HipGpuPrecision::Fp64,
            max_backward_error: None,
            gpu_ms: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_real_hip(
        &self,
        gpu: &UploadedHipTape,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, HipError> {
        let prec = precision.resolve(gpu.ctx);
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &gpu.pipes.real_f32,
            HipGpuPrecision::DoubleSingle => &gpu.pipes.real_ds,
            HipGpuPrecision::Fp64 => &gpu.pipes.real_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };
        let scalar_bytes = match prec {
            HipGpuPrecision::Fp32 => 4usize,
            HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64 => 8usize,
            HipGpuPrecision::Auto => unreachable!(),
        };

        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let chunk_lanes = 256usize.min(batch_size).max(1);
        let num_bufs = if batch_size > chunk_lanes {
            2usize
        } else {
            1usize
        };

        let mut flights = Vec::with_capacity(num_bufs);
        let mut pin_s = Vec::with_capacity(num_bufs);
        let mut pin_r = Vec::with_capacity(num_bufs);
        let mut pin_st = Vec::with_capacity(num_bufs);
        let mut dev_s = Vec::with_capacity(num_bufs);
        let mut dev_r = Vec::with_capacity(num_bufs);
        let mut dev_st = Vec::with_capacity(num_bufs);
        for _ in 0..num_bufs {
            flights.push(gpu.ctx.create_flight()?);
            pin_s.push(
                gpu.ctx
                    .alloc_pinned_bytes(num_slots * chunk_lanes * scalar_bytes)?,
            );
            pin_r.push(gpu.ctx.alloc_pinned_bytes(n * chunk_lanes * scalar_bytes)?);
            pin_st.push(gpu.ctx.alloc_pinned::<u32>(chunk_lanes)?);
            dev_s.push(
                gpu.ctx
                    .alloc_device_bytes(num_slots * chunk_lanes * scalar_bytes)?,
            );
            dev_r.push(gpu.ctx.alloc_device_bytes(n * chunk_lanes * scalar_bytes)?);
            dev_st.push(gpu.ctx.alloc_device::<u32>(chunk_lanes)?);
        }

        let orig_slots = if polish_steps > 0 {
            Some(slots[..num_slots * stride].to_vec())
        } else {
            None
        };
        let orig_rhs = if polish_steps > 0 {
            Some(rhs_piv[..n * stride].to_vec())
        } else {
            None
        };

        let chunks: Vec<(usize, usize)> = (0..batch_size)
            .step_by(chunk_lanes)
            .map(|s| (s, (s + chunk_lanes).min(batch_size)))
            .collect();

        let launch_chunk = |bi: usize,
                            start: usize,
                            end: usize,
                            slots_in: &[f64],
                            rhs_in: &[f64],
                            flights: &[cauldrun_hip::HipFlight],
                            pin_s: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_r: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_st: &mut [cauldrun_hip::PinnedHostBuffer],
                            dev_s: &mut [HipBuffer],
                            dev_r: &mut [HipBuffer],
                            dev_st: &mut [HipBuffer]|
         -> Result<(), HipError> {
            let count = end - start;
            match prec {
                HipGpuPrecision::Fp32 => {
                    let ds = pin_s[bi].as_mut_slice::<f32>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }
                    let dr = pin_r[bi].as_mut_slice::<f32>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = v as f32;
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let ds = pin_s[bi].as_mut_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64_to_ds(v);
                        }
                    }
                    let dr = pin_r[bi].as_mut_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64_to_ds(v);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let ds = pin_s[bi].as_mut_slice::<f64>(num_slots * count);
                    for s_idx in 0..num_slots {
                        ds[s_idx * count..(s_idx + 1) * count].copy_from_slice(
                            &slots_in[s_idx * stride + start..s_idx * stride + end],
                        );
                    }
                    let dr = pin_r[bi].as_mut_slice::<f64>(n * count);
                    for r_idx in 0..n {
                        dr[r_idx * count..(r_idx + 1) * count]
                            .copy_from_slice(&rhs_in[r_idx * stride + start..r_idx * stride + end]);
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }
            let s_bytes = num_slots * count * scalar_bytes;
            let r_bytes = n * count * scalar_bytes;
            let st_bytes = count * size_of::<u32>();
            let params = BatchedTapedParams {
                n: n as u32,
                num_slots: num_slots as u32,
                batch_size: count as u32,
                stride: count as u32,
                num_fwd_ops: self.tape.fwd_ops().len() as u32,
                min_pivot_f32: min_pivot as f32,
                mode: 0,
                _pad: 0,
                min_pivot_f64: min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(12);
            args.push_buffer(&gpu.diag_slots)
                .push_buffer(&gpu.div_ptr)
                .push_buffer(&gpu.div_ops)
                .push_buffer(&gpu.fma_ptr)
                .push_buffer(&gpu.fma_ops)
                .push_buffer(&gpu.fwd_ops)
                .push_buffer(&gpu.back_ptr)
                .push_buffer(&gpu.back_ops)
                .push_buffer(&dev_s[bi])
                .push_buffer(&dev_r[bi])
                .push_buffer(&dev_st[bi])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            flights[bi].record_start()?;
            // SAFETY: Bytecode validated by `BatchRefactorTape`; slot `bi` is idle and synchronized.
            unsafe {
                flights[bi].upload_async(&pin_s[bi], &mut dev_s[bi], s_bytes)?;
                flights[bi].upload_async(&pin_r[bi], &mut dev_r[bi], r_bytes)?;
                flights[bi].launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                flights[bi].download_async(&dev_s[bi], &mut pin_s[bi], s_bytes)?;
                flights[bi].download_async(&dev_r[bi], &mut pin_r[bi], r_bytes)?;
                flights[bi].download_async(&dev_st[bi], &mut pin_st[bi], st_bytes)?;
            }
            flights[bi].record_end()?;
            Ok(())
        };

        launch_chunk(
            0,
            chunks[0].0,
            chunks[0].1,
            slots,
            rhs_piv,
            &flights,
            &mut pin_s,
            &mut pin_r,
            &mut pin_st,
            &mut dev_s,
            &mut dev_r,
            &mut dev_st,
        )?;

        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        for ci in 0..chunks.len() {
            let bi = ci % num_bufs;
            let (start, end) = chunks[ci];
            let count = end - start;
            flights[bi].synchronize()?;
            if let Ok(ms) = flights[bi].elapsed_ms() {
                total_ms += ms;
                any_ms = true;
            }
            if ci + 1 < chunks.len() {
                let next_bi = (ci + 1) % num_bufs;
                launch_chunk(
                    next_bi,
                    chunks[ci + 1].0,
                    chunks[ci + 1].1,
                    slots,
                    rhs_piv,
                    &flights,
                    &mut pin_s,
                    &mut pin_r,
                    &mut pin_st,
                    &mut dev_s,
                    &mut dev_r,
                    &mut dev_st,
                )?;
            }

            // Unpack factored slots & solutions + overlapped Zen 5 FP64 polish while chunk `ci+1` runs!
            match prec {
                HipGpuPrecision::Fp32 => {
                    let s_out = pin_s[bi].as_slice::<f32>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64::from(v);
                        }
                    }
                    let r_out = pin_r[bi].as_slice::<f32>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_piv[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = f64::from(v);
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let s_out = pin_s[bi].as_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = ds_to_f64(v);
                        }
                    }
                    let r_out = pin_r[bi].as_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_piv[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = ds_to_f64(v);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let s_out = pin_s[bi].as_slice::<f64>(num_slots * count);
                    for s_idx in 0..num_slots {
                        slots[s_idx * stride + start..s_idx * stride + end]
                            .copy_from_slice(&s_out[s_idx * count..(s_idx + 1) * count]);
                    }
                    let r_out = pin_r[bi].as_slice::<f64>(n * count);
                    for r_idx in 0..n {
                        rhs_piv[r_idx * stride + start..r_idx * stride + end]
                            .copy_from_slice(&r_out[r_idx * count..(r_idx + 1) * count]);
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }

            let st = pin_st[bi].as_slice::<u32>(count);
            for (local, &st_val) in st.iter().enumerate() {
                let lane = start + local;
                let ok = st_val == 1;
                ok_lanes[lane] = ok;
                if ok {
                    stable += 1;
                    if let (Some(os), Some(orhs)) = (&orig_slots, &orig_rhs) {
                        let berr = polish_taped_real_lane(
                            &self.tape,
                            os,
                            orhs,
                            slots,
                            rhs_piv,
                            lane,
                            stride,
                            polish_steps,
                        );
                        max_berr = max_berr.max(berr);
                    }
                }
            }
        }

        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: true,
            precision: prec,
            max_backward_error: (polish_steps > 0).then_some(max_berr),
            gpu_ms: any_ms.then_some(total_ms),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_complex_hip(
        &self,
        gpu: &UploadedHipTape,
        slots: &mut [Complex64],
        rhs_piv: &mut [Complex64],
        batch_size: usize,
        stride: usize,
        precision: HipGpuPrecision,
        min_pivot: f64,
        polish_steps: usize,
        ok_lanes: &mut [bool],
    ) -> Result<HipBatchedTapedReport, HipError> {
        let prec = precision.resolve(gpu.ctx);
        let pipe = match prec {
            HipGpuPrecision::Fp32 => &gpu.pipes.cplx_f32,
            HipGpuPrecision::DoubleSingle => &gpu.pipes.cplx_ds,
            HipGpuPrecision::Fp64 => &gpu.pipes.cplx_f64,
            HipGpuPrecision::Auto => unreachable!(),
        };
        let elem_bytes = match prec {
            HipGpuPrecision::Fp32 => 8usize,
            HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64 => 16usize,
            HipGpuPrecision::Auto => unreachable!(),
        };

        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let chunk_lanes = 256usize.min(batch_size).max(1);
        let num_bufs = if batch_size > chunk_lanes {
            2usize
        } else {
            1usize
        };

        let mut flights = Vec::with_capacity(num_bufs);
        let mut pin_s = Vec::with_capacity(num_bufs);
        let mut pin_r = Vec::with_capacity(num_bufs);
        let mut pin_st = Vec::with_capacity(num_bufs);
        let mut dev_s = Vec::with_capacity(num_bufs);
        let mut dev_r = Vec::with_capacity(num_bufs);
        let mut dev_st = Vec::with_capacity(num_bufs);
        for _ in 0..num_bufs {
            flights.push(gpu.ctx.create_flight()?);
            pin_s.push(
                gpu.ctx
                    .alloc_pinned_bytes(num_slots * chunk_lanes * elem_bytes)?,
            );
            pin_r.push(gpu.ctx.alloc_pinned_bytes(n * chunk_lanes * elem_bytes)?);
            pin_st.push(gpu.ctx.alloc_pinned::<u32>(chunk_lanes)?);
            dev_s.push(
                gpu.ctx
                    .alloc_device_bytes(num_slots * chunk_lanes * elem_bytes)?,
            );
            dev_r.push(gpu.ctx.alloc_device_bytes(n * chunk_lanes * elem_bytes)?);
            dev_st.push(gpu.ctx.alloc_device::<u32>(chunk_lanes)?);
        }

        let orig_slots = if polish_steps > 0 {
            Some(slots[..num_slots * stride].to_vec())
        } else {
            None
        };
        let orig_rhs = if polish_steps > 0 {
            Some(rhs_piv[..n * stride].to_vec())
        } else {
            None
        };
        let chunks: Vec<(usize, usize)> = (0..batch_size)
            .step_by(chunk_lanes)
            .map(|s| (s, (s + chunk_lanes).min(batch_size)))
            .collect();

        let launch_chunk = |bi: usize,
                            start: usize,
                            end: usize,
                            slots_in: &[Complex64],
                            rhs_in: &[Complex64],
                            flights: &[cauldrun_hip::HipFlight],
                            pin_s: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_r: &mut [cauldrun_hip::PinnedHostBuffer],
                            pin_st: &mut [cauldrun_hip::PinnedHostBuffer],
                            dev_s: &mut [HipBuffer],
                            dev_r: &mut [HipBuffer],
                            dev_st: &mut [HipBuffer]|
         -> Result<(), HipError> {
            let count = end - start;
            match prec {
                HipGpuPrecision::Fp32 => {
                    let ds = pin_s[bi].as_mut_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re as f32, v.im as f32];
                        }
                    }
                    let dr = pin_r[bi].as_mut_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re as f32, v.im as f32];
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let ds = pin_s[bi].as_mut_slice::<[f32; 4]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = c64_to_dsc(v.re, v.im);
                        }
                    }
                    let dr = pin_r[bi].as_mut_slice::<[f32; 4]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = c64_to_dsc(v.re, v.im);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let ds = pin_s[bi].as_mut_slice::<[f64; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                        let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re, v.im];
                        }
                    }
                    let dr = pin_r[bi].as_mut_slice::<[f64; 2]>(n * count);
                    for r_idx in 0..n {
                        let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                        let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                        for (d, v) in dst_row.iter_mut().zip(src_row) {
                            *d = [v.re, v.im];
                        }
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }
            let s_bytes = num_slots * count * elem_bytes;
            let r_bytes = n * count * elem_bytes;
            let st_bytes = count * size_of::<u32>();
            let params = BatchedTapedParams {
                n: n as u32,
                num_slots: num_slots as u32,
                batch_size: count as u32,
                stride: count as u32,
                num_fwd_ops: self.tape.fwd_ops().len() as u32,
                min_pivot_f32: min_pivot as f32,
                mode: 0,
                _pad: 0,
                min_pivot_f64: min_pivot,
            };
            let mut args = HipKernelArgs::with_capacity(12);
            args.push_buffer(&gpu.diag_slots)
                .push_buffer(&gpu.div_ptr)
                .push_buffer(&gpu.div_ops)
                .push_buffer(&gpu.fma_ptr)
                .push_buffer(&gpu.fma_ops)
                .push_buffer(&gpu.fwd_ops)
                .push_buffer(&gpu.back_ptr)
                .push_buffer(&gpu.back_ops)
                .push_buffer(&dev_s[bi])
                .push_buffer(&dev_r[bi])
                .push_buffer(&dev_st[bi])
                .push_pod(&params);
            let blk = pipe.recommended_1d_block_size(count);
            flights[bi].record_start()?;
            // SAFETY: Validated tape bytecode and disjoint double-buffered slot `bi`.
            unsafe {
                flights[bi].upload_async(&pin_s[bi], &mut dev_s[bi], s_bytes)?;
                flights[bi].upload_async(&pin_r[bi], &mut dev_r[bi], r_bytes)?;
                flights[bi].launch(
                    pipe,
                    Dim3::grid_1d_for(count as u32, blk),
                    Dim3::new_1d(blk),
                    0,
                    &args,
                )?;
                flights[bi].download_async(&dev_s[bi], &mut pin_s[bi], s_bytes)?;
                flights[bi].download_async(&dev_r[bi], &mut pin_r[bi], r_bytes)?;
                flights[bi].download_async(&dev_st[bi], &mut pin_st[bi], st_bytes)?;
            }
            flights[bi].record_end()?;
            Ok(())
        };

        launch_chunk(
            0,
            chunks[0].0,
            chunks[0].1,
            slots,
            rhs_piv,
            &flights,
            &mut pin_s,
            &mut pin_r,
            &mut pin_st,
            &mut dev_s,
            &mut dev_r,
            &mut dev_st,
        )?;

        let mut stable = 0usize;
        let mut max_berr = 0.0_f64;
        let mut total_ms = 0.0_f32;
        let mut any_ms = false;

        for ci in 0..chunks.len() {
            let bi = ci % num_bufs;
            let (start, end) = chunks[ci];
            let count = end - start;
            flights[bi].synchronize()?;
            if let Ok(ms) = flights[bi].elapsed_ms() {
                total_ms += ms;
                any_ms = true;
            }
            if ci + 1 < chunks.len() {
                let next_bi = (ci + 1) % num_bufs;
                launch_chunk(
                    next_bi,
                    chunks[ci + 1].0,
                    chunks[ci + 1].1,
                    slots,
                    rhs_piv,
                    &flights,
                    &mut pin_s,
                    &mut pin_r,
                    &mut pin_st,
                    &mut dev_s,
                    &mut dev_r,
                    &mut dev_st,
                )?;
            }

            match prec {
                HipGpuPrecision::Fp32 => {
                    let s_out = pin_s[bi].as_slice::<[f32; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                    }
                    let r_out = pin_r[bi].as_slice::<[f32; 2]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_piv[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                        }
                    }
                }
                HipGpuPrecision::DoubleSingle => {
                    let s_out = pin_s[bi].as_slice::<[f32; 4]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            let (re, im) = dsc_to_c64(v);
                            *d = Complex64::new(re, im);
                        }
                    }
                    let r_out = pin_r[bi].as_slice::<[f32; 4]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_piv[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            let (re, im) = dsc_to_c64(v);
                            *d = Complex64::new(re, im);
                        }
                    }
                }
                HipGpuPrecision::Fp64 => {
                    let s_out = pin_s[bi].as_slice::<[f64; 2]>(num_slots * count);
                    for s_idx in 0..num_slots {
                        let dst_row = &mut slots[s_idx * stride + start..s_idx * stride + end];
                        let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(v[0], v[1]);
                        }
                    }
                    let r_out = pin_r[bi].as_slice::<[f64; 2]>(n * count);
                    for r_idx in 0..n {
                        let dst_row = &mut rhs_piv[r_idx * stride + start..r_idx * stride + end];
                        let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                        for (d, &v) in dst_row.iter_mut().zip(src_row) {
                            *d = Complex64::new(v[0], v[1]);
                        }
                    }
                }
                HipGpuPrecision::Auto => unreachable!(),
            }

            let st = pin_st[bi].as_slice::<u32>(count);
            for (local, &st_val) in st.iter().enumerate() {
                let lane = start + local;
                let ok = st_val == 1;
                ok_lanes[lane] = ok;
                if ok {
                    stable += 1;
                    if let (Some(os), Some(orhs)) = (&orig_slots, &orig_rhs) {
                        let berr = polish_taped_complex_lane(
                            &self.tape,
                            os,
                            orhs,
                            slots,
                            rhs_piv,
                            lane,
                            stride,
                            polish_steps,
                        );
                        max_berr = max_berr.max(berr);
                    }
                }
            }
        }

        Ok(HipBatchedTapedReport {
            stable_lanes: stable,
            used_hip: true,
            precision: prec,
            max_backward_error: (polish_steps > 0).then_some(max_berr),
            gpu_ms: any_ms.then_some(total_ms),
        })
    }
}

fn validate_taped_slices(
    tape: &BatchRefactorTape,
    slots_len: usize,
    rhs_len: usize,
    batch_size: usize,
    stride: usize,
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
    let total_slots = tape
        .num_slots()
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;
    let total_rhs = tape
        .nrows()
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;
    if slots_len < total_slots {
        return Err(SolveError::DimensionMismatch {
            expected: (total_slots, 1),
            actual: (slots_len, 1),
        });
    }
    if rhs_len < total_rhs {
        return Err(SolveError::DimensionMismatch {
            expected: (total_rhs, 1),
            actual: (rhs_len, 1),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn polish_taped_real_lane(
    tape: &BatchRefactorTape,
    orig_slots: &[f64],
    orig_rhs: &[f64],
    lu_slots: &[f64],
    rhs_piv: &mut [f64],
    lane: usize,
    stride: usize,
    steps: usize,
) -> f64 {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    let mut x: Vec<f64> = (0..n).map(|r| rhs_piv[r * stride + lane]).collect();
    let eval_berr = |x_cur: &[f64]| -> f64 {
        let mut max_rel = 0.0_f64;
        for r in 0..n {
            let b = orig_rhs[r * stride + lane];
            let mut ax = 0.0_f64;
            let mut abs_ax = b.abs();
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * stride + lane];
                let c = col_idx[s] as usize;
                ax = a.mul_add(x_cur[c], ax);
                abs_ax += a.abs() * x_cur[c].abs();
            }
            if abs_ax > 0.0 {
                max_rel = max_rel.max((b - ax).abs() / abs_ax);
            }
        }
        max_rel
    };

    let mut berr = eval_berr(&x);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut dx = vec![0.0_f64; n];
    for _ in 0..steps {
        if berr <= target {
            break;
        }
        for r in 0..n {
            let mut ax = 0.0_f64;
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                ax = orig_slots[s * stride + lane].mul_add(x[col_idx[s] as usize], ax);
            }
            dx[r] = orig_rhs[r * stride + lane] - ax;
        }
        for op in fwd {
            let lv = lu_slots[op.slot as usize * stride + lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] = (-lv).mul_add(sv, dx[op.dst_row as usize]);
        }
        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];
            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * stride + lane];
                sum = (-uv).mul_add(dx[op.src_row as usize], sum);
            }
            let d = lu_slots[diag[k] as usize * stride + lane];
            if !d.is_finite() || d == 0.0 {
                break;
            }
            dx[k] = sum / d;
        }
        let mut x_cand = x.clone();
        for i in 0..n {
            x_cand[i] += dx[i];
        }
        let next_berr = eval_berr(&x_cand);
        if next_berr < berr {
            x = x_cand;
            berr = next_berr;
        } else {
            break;
        }
    }
    for (r, &v) in x.iter().enumerate() {
        rhs_piv[r * stride + lane] = v;
    }
    berr
}

#[allow(clippy::too_many_arguments)]
fn polish_taped_complex_lane(
    tape: &BatchRefactorTape,
    orig_slots: &[Complex64],
    orig_rhs: &[Complex64],
    lu_slots: &[Complex64],
    rhs_piv: &mut [Complex64],
    lane: usize,
    stride: usize,
    steps: usize,
) -> f64 {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    let mut x: Vec<Complex64> = (0..n).map(|r| rhs_piv[r * stride + lane]).collect();
    let eval_berr = |x_cur: &[Complex64]| -> f64 {
        let mut max_rel = 0.0_f64;
        for r in 0..n {
            let b = orig_rhs[r * stride + lane];
            let mut ax = Complex64::new(0.0, 0.0);
            let mut abs_ax = b.re.hypot(b.im);
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * stride + lane];
                let c = col_idx[s] as usize;
                ax += a * x_cur[c];
                abs_ax += a.re.hypot(a.im) * x_cur[c].re.hypot(x_cur[c].im);
            }
            let diff = b - ax;
            if abs_ax > 0.0 {
                max_rel = max_rel.max(diff.re.hypot(diff.im) / abs_ax);
            }
        }
        max_rel
    };

    let mut berr = eval_berr(&x);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut dx = vec![Complex64::new(0.0, 0.0); n];
    for _ in 0..steps {
        if berr <= target {
            break;
        }
        for r in 0..n {
            let mut ax = Complex64::new(0.0, 0.0);
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                ax += orig_slots[s * stride + lane] * x[col_idx[s] as usize];
            }
            dx[r] = orig_rhs[r * stride + lane] - ax;
        }
        for op in fwd {
            let lv = lu_slots[op.slot as usize * stride + lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] -= lv * sv;
        }
        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];
            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * stride + lane];
                sum -= uv * dx[op.src_row as usize];
            }
            let d = lu_slots[diag[k] as usize * stride + lane];
            if !d.re.is_finite() || !d.im.is_finite() || d.re.hypot(d.im) == 0.0 {
                break;
            }
            dx[k] = sum / d;
        }
        let mut x_cand = x.clone();
        for i in 0..n {
            x_cand[i] += dx[i];
        }
        let next_berr = eval_berr(&x_cand);
        if next_berr < berr {
            x = x_cand;
            berr = next_berr;
        } else {
            break;
        }
    }
    for (r, &v) in x.iter().enumerate() {
        rhs_piv[r * stride + lane] = v;
    }
    berr
}

fn cpu_taped_complex(
    tape: &BatchRefactorTape,
    slots: &mut [Complex64],
    rhs_piv: &mut [Complex64],
    batch_size: usize,
    stride: usize,
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> usize {
    let n = tape.nrows();
    let diag = tape.diag_slots();
    let div_ptr = tape.div_ptr();
    let div_ops = tape.div_ops();
    let fma_ptr = tape.fma_ptr();
    let fma_ops = tape.fma_ops();
    let fwd_ops = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();
    let mut stable = 0usize;

    for lane in 0..batch_size {
        let mut ok = true;
        for k in 0..n {
            let piv = slots[diag[k] as usize * stride + lane];
            let pm = piv.re.hypot(piv.im);
            if !pm.is_finite() || pm < min_pivot || pm == 0.0 {
                ok = false;
                break;
            }
            for op in &div_ops[div_ptr[k] as usize..div_ptr[k + 1] as usize] {
                let d = op.dst_slot as usize * stride + lane;
                slots[d] /= piv;
            }
            for op in &fma_ops[fma_ptr[k] as usize..fma_ptr[k + 1] as usize] {
                let lv = slots[op.l_slot as usize * stride + lane];
                let uv = slots[op.u_slot as usize * stride + lane];
                let dst = op.dst_slot as usize * stride + lane;
                slots[dst] -= lv * uv;
            }
        }
        if ok {
            for op in fwd_ops {
                let lv = slots[op.slot as usize * stride + lane];
                let sv = rhs_piv[op.src_row as usize * stride + lane];
                rhs_piv[op.dst_row as usize * stride + lane] -= lv * sv;
            }
            for step in 0..n {
                let k = n - 1 - step;
                let mut sum = rhs_piv[k * stride + lane];
                for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                    let uv = slots[op.slot as usize * stride + lane];
                    let xv = rhs_piv[op.src_row as usize * stride + lane];
                    sum -= uv * xv;
                }
                let d = slots[diag[k] as usize * stride + lane];
                let dm = d.re.hypot(d.im);
                if !dm.is_finite() || dm < min_pivot || dm == 0.0 {
                    ok = false;
                    break;
                }
                rhs_piv[k * stride + lane] = sum / d;
            }
        }
        ok_lanes[lane] = ok;
        stable += usize::from(ok);
    }
    stable
}
