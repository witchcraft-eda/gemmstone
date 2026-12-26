//! Unified-Memory Metal GPU engine for lockstep SoA batched dense `n × n` partial-pivoted
//! LU factorization and multi-RHS solves (`P A = L U`) in real (`Fp32`, ~`48`-bit `DoubleSingle`)
//! and complex (`Complex32`, ~`48`-bit `DoubleSingleComplex`) precisions, paired with CPU
//! `Complex<f64>` iterative refinement polish and transparent CPU fallback when Metal is
//! unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`).
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use gemmstone_core::{Complex, ProductAccumulator, SolveError};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MetalPod, MtlSize, SharedMetalArena, SharedMetalBuffer, ds_to_f64,
    f64_to_ds,
};

/// `#[repr(C, align(8))]` single-precision complex POD matching MSL `float2` (`x = re`, `y = im`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex32Pod {
    /// Real component (`x` in MSL `float2`).
    pub re: f32,
    /// Imaginary component (`y` in MSL `float2`).
    pub im: f32,
}

const _: () = {
    assert!(std::mem::size_of::<Complex32Pod>() == 8);
    assert!(std::mem::align_of::<Complex32Pod>() == 8);
    assert!(std::mem::offset_of!(Complex32Pod, re) == 0);
    assert!(std::mem::offset_of!(Complex32Pod, im) == 4);
};

// SAFETY: `Complex32Pod` is `#[repr(C, align(8))]` containing two contiguous `f32` fields
// totaling 8 bytes with zero padding; every bit pattern is valid.
unsafe impl MetalPod for Complex32Pod {}

impl Complex32Pod {
    /// Construct a `Complex32Pod` from real and imaginary `f32` components.
    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    /// Convert from [`Complex<f32>`].
    #[inline]
    pub const fn from_complex32(z: Complex<f32>) -> Self {
        Self { re: z.re, im: z.im }
    }

    /// Convert into [`Complex<f32>`].
    #[inline]
    pub const fn to_complex32(self) -> Complex<f32> {
        Complex::new(self.re, self.im)
    }

    /// Round a [`Complex<f64>`] down to single-precision [`Complex32Pod`].
    #[inline]
    pub fn from_complex64(z: Complex<f64>) -> Self {
        Self {
            re: z.re as f32,
            im: z.im as f32,
        }
    }

    /// Widen back to [`Complex<f64>`].
    #[inline]
    pub fn to_complex64(self) -> Complex<f64> {
        Complex::new(f64::from(self.re), f64::from(self.im))
    }
}

impl From<Complex<f32>> for Complex32Pod {
    #[inline]
    fn from(z: Complex<f32>) -> Self {
        Self::from_complex32(z)
    }
}

impl From<Complex32Pod> for Complex<f32> {
    #[inline]
    fn from(z: Complex32Pod) -> Self {
        z.to_complex32()
    }
}

/// `#[repr(C, align(8))]` ~`48`-bit double-single complex POD matching MSL
/// `struct ds_complex2 { ds_float2 re; ds_float2 im; }`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DsComplex2 {
    /// High/low `[hi, lo]` double-single pair for the real component.
    pub re: [f32; 2],
    /// High/low `[hi, lo]` double-single pair for the imaginary component.
    pub im: [f32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<DsComplex2>() == 16);
    assert!(std::mem::align_of::<DsComplex2>() == 8);
    assert!(std::mem::offset_of!(DsComplex2, re) == 0);
    assert!(std::mem::offset_of!(DsComplex2, im) == 8);
};

// SAFETY: `DsComplex2` is `#[repr(C, align(8))]` composed of four contiguous `f32` words
// (`re[0..2]`, `im[0..2]`) totaling 16 bytes with zero padding; every bit pattern is valid.
unsafe impl MetalPod for DsComplex2 {}

impl DsComplex2 {
    /// Construct a `DsComplex2` from double-single `[hi, lo]` real and imaginary pairs.
    #[inline]
    pub const fn new(re: [f32; 2], im: [f32; 2]) -> Self {
        Self { re, im }
    }

    /// Split a [`Complex<f64>`] into ~`48`-bit double-single real and imaginary pairs.
    #[inline]
    pub fn from_complex64(z: Complex<f64>) -> Self {
        Self {
            re: f64_to_ds(z.re),
            im: f64_to_ds(z.im),
        }
    }

    /// Recombine the double-single real and imaginary pairs back into [`Complex<f64>`].
    #[inline]
    pub fn to_complex64(self) -> Complex<f64> {
        Complex::new(ds_to_f64(self.re), ds_to_f64(self.im))
    }
}

impl From<Complex<f64>> for DsComplex2 {
    #[inline]
    fn from(z: Complex<f64>) -> Self {
        Self::from_complex64(z)
    }
}

impl From<DsComplex2> for Complex<f64> {
    #[inline]
    fn from(z: DsComplex2) -> Self {
        z.to_complex64()
    }
}

/// Uniform dispatch descriptor for batched dense LU kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedDenseLuParams {
    n: u32,
    nrhs: u32,
    batch_size: u32,
    stride: u32,
    min_pivot_f32: f32,
    /// `0` = factor + solve, `1` = factor only, `2` = solve only.
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedDenseLuParams>() == 8 * std::mem::size_of::<u32>());
    assert!(std::mem::align_of::<BatchedDenseLuParams>() == 4);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, nrhs) == 4);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, batch_size) == 8);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, stride) == 12);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, min_pivot_f32) == 16);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, mode) == 20);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, _pad0) == 24);
    assert!(std::mem::offset_of!(BatchedDenseLuParams, _pad1) == 28);
};
// SAFETY: `BatchedDenseLuParams` is `#[repr(C)]` composed solely of `u32`/`f32` words with explicit padding.
unsafe impl MetalPod for BatchedDenseLuParams {}

const MODE_FACTOR_AND_SOLVE: u32 = 0;
const MODE_FACTOR_ONLY: u32 = 1;
const MODE_SOLVE_ONLY: u32 = 2;

const COMPLEX_IR_MAX_ITERS: usize = 8;
const COMPLEX_IR_TARGET_BERR: f64 = 1e-14;
const COMPLEX_IR_TARGET_REL: f64 = 1e-13;
const COMPLEX_FALLBACK_BERR_TOL: f64 = 1e-12;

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

struct BatchedDenseLuPipelines {
    f32_pipe: Arc<MetalPipeline>,
    c32_pipe: Arc<MetalPipeline>,
    ds_pipe: Arc<MetalPipeline>,
    dsc_pipe: Arc<MetalPipeline>,
}

static BATCHED_DENSE_LU_PIPELINES: OnceLock<Result<BatchedDenseLuPipelines, String>> =
    OnceLock::new();

fn batched_dense_lu_pipelines(
    ctx: &MetalContext,
) -> Result<&'static BatchedDenseLuPipelines, MetalError> {
    let res = BATCHED_DENSE_LU_PIPELINES.get_or_init(|| {
        let f32_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_dense_lu_f32_c32_v2",
                BATCHED_DENSE_LU_MSL_FP32_C32,
                &["batched_dense_lu_f32", "batched_dense_lu_c32"],
                false,
            )
            .map_err(|e| e.to_string())?;
        let [f32_pipe, c32_pipe]: [Arc<MetalPipeline>; 2] = f32_pipes
            .try_into()
            .map_err(|_| "expected 2 f32/c32 dense LU pipelines".to_string())?;

        let ds_src = format!(
            "#include <metal_stdlib>\n{DS_FLOAT2_MSL_HEADER}\n{BATCHED_DENSE_LU_MSL_DS_DSC_BODY}"
        );
        let ds_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_dense_lu_ds_dsc_v2",
                &ds_src,
                &["batched_dense_lu_ds", "batched_dense_lu_dsc"],
                false,
            )
            .map_err(|e| e.to_string())?;
        let [ds_pipe, dsc_pipe]: [Arc<MetalPipeline>; 2] = ds_pipes
            .try_into()
            .map_err(|_| "expected 2 ds/dsc dense LU pipelines".to_string())?;

        Ok(BatchedDenseLuPipelines {
            f32_pipe,
            c32_pipe,
            ds_pipe,
            dsc_pipe,
        })
    });

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "batched_dense_lu".into(),
        message: msg.clone(),
    })
}

/// GPU numeric precision selected for real [`MetalBatchedDenseLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedDensePrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, highest throughput).
    Fp32,
    /// Double-single (`float2(hi, lo)`, ~`48`-bit mantissa, `< 1e-12` relative accuracy vs `f64`).
    DoubleSingle,
}

/// GPU numeric precision selected for complex [`MetalBatchedDenseLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedDenseComplexPrecision {
    /// IEEE-754 single-precision complex (`float2(re, im)` with overflow-safe Smith division).
    Complex32,
    /// ~`48`-bit double-single complex (`ds_complex2 { re: ds_float2, im: ds_float2 }`).
    DoubleSingleComplex,
}

/// Execution summary returned by real [`MetalBatchedDenseLu`] batch solve methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedDenseLuReport {
    /// Number of batch lanes whose factorization and solve remained non-singular and finite.
    pub stable_lanes: usize,
    /// `true` if the batch executed on Metal GPU; `false` on CPU fallback.
    pub used_metal: bool,
    /// Precision requested for the batch.
    pub precision: BatchedDensePrecision,
}

/// Execution summary returned by complex [`MetalBatchedDenseLu`] batch solve methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedDenseComplexLuReport {
    /// Number of batch lanes whose factorization and solve remained non-singular and finite.
    pub stable_lanes: usize,
    /// Number of batch lanes polished with CPU `Complex<f64>` iterative refinement.
    pub refined_lanes: usize,
    /// Number of batch lanes solved via CPU `Complex<f64>` LU fallback (due to GPU unavailability
    /// or insufficient GPU precision for an ill-conditioned lane).
    pub fallback_lanes: usize,
    /// `true` if the batch executed its GPU pass on Metal; `false` on full CPU fallback.
    pub used_metal: bool,
    /// Complex precision requested for the batch.
    pub precision: BatchedDenseComplexPrecision,
}

struct UploadedDenseGpu {
    ctx: &'static MetalContext,
    pipes: &'static BatchedDenseLuPipelines,
}

/// Reusable Unified-Memory Metal GPU / CPU engine for batched dense `n × n` partial-pivoted LU
/// factorization and multi-RHS solves (`P A = L U`).
///
/// Uses lockstep coalesced SoA kernels (`Fp32` and ~48-bit `DoubleSingle`) when Metal is
/// available, and falls back transparently to CPU partial-pivoted LU when Metal is unavailable
/// or disabled via `CAULDRUN_DISABLE_METAL=1`.
pub struct MetalBatchedDenseLu {
    gpu: Option<UploadedDenseGpu>,
}

impl Default for MetalBatchedDenseLu {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MetalBatchedDenseLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBatchedDenseLu")
            .field("using_metal", &self.gpu.is_some())
            .finish()
    }
}

fn validate_dense_gpu_args(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    stride: usize,
    min_pivot: f32,
    mode: u32,
) -> Result<(), MetalError> {
    if batch_size > stride {
        return Err(MetalError::InvalidArgument {
            message: format!("batch_size ({batch_size}) exceeds stride ({stride})"),
        });
    }
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(MetalError::InvalidArgument {
            message: "min_pivot must be finite and nonnegative".into(),
        });
    }
    if u32::try_from(n).is_err()
        || u32::try_from(nrhs).is_err()
        || u32::try_from(batch_size).is_err()
        || u32::try_from(stride).is_err()
    {
        return Err(MetalError::InvalidArgument {
            message: "batched dense LU dimensions exceed u32 GPU kernel limits".into(),
        });
    }
    if mode != MODE_FACTOR_ONLY && nrhs == 0 && batch_size > 0 && n > 0 {
        return Ok(());
    }
    Ok(())
}

fn checked_soa_bytes(count: usize, stride: usize, elem_size: usize) -> Result<usize, MetalError> {
    count
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(elem_size))
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "SoA buffer byte count overflow".into(),
        })
}

impl MetalBatchedDenseLu {
    /// Initialize the batched dense LU engine, compiling and caching the Metal MSL pipelines when
    /// Metal is available and otherwise enabling transparent CPU fallback.
    pub fn new() -> Self {
        let gpu = MetalContext::global().and_then(|ctx| {
            batched_dense_lu_pipelines(ctx)
                .ok()
                .map(|pipes| UploadedDenseGpu { ctx, pipes })
        });
        Self { gpu }
    }

    /// Returns `true` when Metal GPU pipelines are active.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_f32_raw(
        &self,
        a: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_dense_gpu_args(n, nrhs, batch_size, stride, min_pivot, mode)?;
        if batch_size == 0 || n == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let nn = n
            .checked_mul(n)
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "n * n overflow".into(),
            })?;
        let need_a = checked_soa_bytes(nn, stride, std::mem::size_of::<f32>())?;
        let need_piv = checked_soa_bytes(n, stride, std::mem::size_of::<u32>())?;
        let need_rhs = if mode == MODE_FACTOR_ONLY {
            0
        } else {
            checked_soa_bytes(
                n.checked_mul(nrhs)
                    .ok_or_else(|| MetalError::InvalidArgument {
                        message: "n * nrhs overflow".into(),
                    })?,
                stride,
                std::mem::size_of::<f32>(),
            )?
        };
        let need_status = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if a.logical_bytes() < need_a
            || piv.logical_bytes() < need_piv
            || rhs.logical_bytes() < need_rhs
            || status_out.logical_bytes() < need_status
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required dense LU SoA dimensions".into(),
            });
        }

        let params = BatchedDenseLuParams {
            n: n as u32,
            nrhs: nrhs as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = gpu.pipes.f32_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, a),
            MetalBufferBinding::new(1, piv),
            MetalBufferBinding::new(2, rhs),
            MetalBufferBinding::new(3, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(4, &params)];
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

        // SAFETY: Every SoA buffer's byte length was validated against `(n, nrhs, batch_size, stride)`,
        // and we hold exclusive `&mut` borrows over all GPU-written buffers for the synchronous batch.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_ds_raw(
        &self,
        a_hi: &SharedMetalBuffer,
        a_lo: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs_hi: &SharedMetalBuffer,
        rhs_lo: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_dense_gpu_args(n, nrhs, batch_size, stride, min_pivot, mode)?;
        if batch_size == 0 || n == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let nn = n
            .checked_mul(n)
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "n * n overflow".into(),
            })?;
        let need_a = checked_soa_bytes(nn, stride, std::mem::size_of::<f32>())?;
        let need_piv = checked_soa_bytes(n, stride, std::mem::size_of::<u32>())?;
        let need_rhs = if mode == MODE_FACTOR_ONLY {
            0
        } else {
            checked_soa_bytes(
                n.checked_mul(nrhs)
                    .ok_or_else(|| MetalError::InvalidArgument {
                        message: "n * nrhs overflow".into(),
                    })?,
                stride,
                std::mem::size_of::<f32>(),
            )?
        };
        let need_status = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if a_hi.logical_bytes() < need_a
            || a_lo.logical_bytes() < need_a
            || piv.logical_bytes() < need_piv
            || rhs_hi.logical_bytes() < need_rhs
            || rhs_lo.logical_bytes() < need_rhs
            || status_out.logical_bytes() < need_status
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required dense LU DS SoA dimensions"
                    .into(),
            });
        }

        let params = BatchedDenseLuParams {
            n: n as u32,
            nrhs: nrhs as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = gpu.pipes.ds_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, a_hi),
            MetalBufferBinding::new(1, a_lo),
            MetalBufferBinding::new(2, piv),
            MetalBufferBinding::new(3, rhs_hi),
            MetalBufferBinding::new(4, rhs_lo),
            MetalBufferBinding::new(5, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(6, &params)];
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

        // SAFETY: Every SoA buffer's byte length was validated against `(n, nrhs, batch_size, stride)`,
        // and we hold exclusive `&mut` borrows over all GPU-written buffers for the synchronous batch.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    /// Factor `batch_size` `n × n` SoA `f32` matrices in place directly on Unified-Memory GPU
    /// buffers, storing row pivot indices into `piv` and per-lane status (`1`/`0`) into `status`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_f32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared_bytes(4)?;
        self.dispatch_f32_raw(
            a,
            piv,
            &dummy_rhs,
            status,
            n,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA `f32` systems with `nrhs` right-hand sides
    /// each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_f32(
        &self,
        lu: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_f32_raw(
            lu,
            piv,
            rhs,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor `batch_size` `n × n` SoA `DoubleSingle` (`float2(hi, lo)`, ~48-bit) matrices in
    /// place directly on Unified-Memory GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_ds(
        &self,
        a_hi: &mut SharedMetalBuffer,
        a_lo: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared_bytes(4)?;
        self.dispatch_ds_raw(
            a_hi,
            a_lo,
            piv,
            &dummy_rhs,
            &dummy_rhs,
            status,
            n,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA `DoubleSingle` systems with `nrhs` right-hand
    /// sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_ds(
        &self,
        lu_hi: &SharedMetalBuffer,
        lu_lo: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_ds_raw(
            lu_hi,
            lu_lo,
            piv,
            rhs_hi,
            rhs_lo,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA `f32` systems with `nrhs` right-hand sides each
    /// directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_f32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_f32_raw(
            a,
            piv,
            rhs,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA `DoubleSingle` (`float2(hi, lo)`, ~48-bit)
    /// systems with `nrhs` right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_ds(
        &self,
        a_hi: &mut SharedMetalBuffer,
        a_lo: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs_hi: &mut SharedMetalBuffer,
        rhs_lo: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        self.dispatch_ds_raw(
            a_hi,
            a_lo,
            piv,
            rhs_hi,
            rhs_lo,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor and solve `batch_size` independent `n × n` dense `f32` linear systems with `nrhs`
    /// right-hand sides each (`matrices_row_major` laid out as `batch_size` contiguous `n × n`
    /// row-major blocks; `rhs_col_major` laid out as `batch_size` contiguous `n × nrhs`
    /// column-major blocks, overwritten in place with the solutions).
    ///
    /// Executes on Metal GPU when available and falls back transparently to CPU partial-pivoted LU.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_f32(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f32],
        rhs_col_major: &mut [f32],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot as f64,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseLuReport {
                stable_lanes: batch_size,
                used_metal: self.gpu.is_some(),
                precision: BatchedDensePrecision::Fp32,
            });
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(stable_lanes) = self.run_host_f32(
                arena,
                n,
                nrhs,
                batch_size,
                matrices_row_major,
                rhs_col_major,
                min_pivot,
                ok_lanes,
            )
        {
            return Ok(BatchedDenseLuReport {
                stable_lanes,
                used_metal: true,
                precision: BatchedDensePrecision::Fp32,
            });
        }

        // Transparent CPU fallback.
        let stable_lanes = cpu_batched_dense_lu_f32(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );
        Ok(BatchedDenseLuReport {
            stable_lanes,
            used_metal: false,
            precision: BatchedDensePrecision::Fp32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_f32(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f32],
        rhs_col_major: &mut [f32],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;

        let mut a_buf = arena.lease::<f32>(nn * stride)?;
        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut rhs_buf = arena.lease::<f32>((nr * stride).max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let a_soa = a_buf.as_mut_slice::<f32>(nn * stride);
            for t in 0..batch_size {
                let src = &matrices_row_major[t * nn..(t + 1) * nn];
                for (idx, &v) in src.iter().enumerate() {
                    a_soa[idx * stride + t] = v;
                }
            }
        }
        if nr > 0 {
            let rhs_soa = rhs_buf.as_mut_slice::<f32>(nr * stride);
            for t in 0..batch_size {
                let src = &rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, &v) in src.iter().enumerate() {
                    rhs_soa[idx * stride + t] = v;
                }
            }
        }

        self.dispatch_f32_raw(
            &a_buf,
            &piv_buf,
            &rhs_buf,
            &mut status_buf,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )?;

        let status = status_buf.as_slice::<u32>(batch_size);
        let rhs_soa = rhs_buf.as_slice::<f32>(nr * stride);
        let mut stable_lanes = 0usize;

        for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let ok = status[t] == 1;
            *ok_slot = ok;
            if ok {
                stable_lanes += 1;
                let dst = &mut rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, slot) in dst.iter_mut().enumerate() {
                    *slot = rhs_soa[idx * stride + t];
                }
            }
        }

        Ok(stable_lanes)
    }

    /// Factor and solve `batch_size` independent `n × n` dense `f64` linear systems with `nrhs`
    /// right-hand sides each in either `Fp32` or ~`48`-bit `DoubleSingle` (`ds_float2`) GPU
    /// precision, falling back transparently to CPU partial-pivoted LU when Metal is unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_f64(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f64],
        rhs_col_major: &mut [f64],
        precision: BatchedDensePrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseLuReport {
                stable_lanes: batch_size,
                used_metal: self.gpu.is_some(),
                precision,
            });
        }

        if precision == BatchedDensePrecision::Fp32 {
            let a_f32: Vec<f32> = matrices_row_major.iter().map(|&v| v as f32).collect();
            let mut b_f32: Vec<f32> = rhs_col_major.iter().map(|&v| v as f32).collect();
            let report = self.factor_and_solve_f32(
                n,
                nrhs,
                batch_size,
                &a_f32,
                &mut b_f32,
                min_pivot as f32,
                ok_lanes,
            )?;
            let nr = n * nrhs;
            for (t, &ok) in ok_lanes.iter().enumerate().take(batch_size) {
                if ok {
                    for idx in 0..nr {
                        rhs_col_major[t * nr + idx] = b_f32[t * nr + idx] as f64;
                    }
                }
            }
            return Ok(report);
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(stable_lanes) = self.run_host_ds(
                arena,
                n,
                nrhs,
                batch_size,
                matrices_row_major,
                rhs_col_major,
                min_pivot as f32,
                ok_lanes,
            )
        {
            return Ok(BatchedDenseLuReport {
                stable_lanes,
                used_metal: true,
                precision: BatchedDensePrecision::DoubleSingle,
            });
        }

        // Transparent CPU fallback in f64.
        let stable_lanes = cpu_batched_dense_lu_f64(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );
        Ok(BatchedDenseLuReport {
            stable_lanes,
            used_metal: false,
            precision: BatchedDensePrecision::DoubleSingle,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_ds(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f64],
        rhs_col_major: &mut [f64],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;

        let mut a_hi_buf = arena.lease::<f32>(nn * stride)?;
        let mut a_lo_buf = arena.lease::<f32>(nn * stride)?;
        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut rhs_hi_buf = arena.lease::<f32>((nr * stride).max(1))?;
        let mut rhs_lo_buf = arena.lease::<f32>((nr * stride).max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let ahi = a_hi_buf.as_mut_slice::<f32>(nn * stride);
            let alo = a_lo_buf.as_mut_slice::<f32>(nn * stride);
            for t in 0..batch_size {
                let src = &matrices_row_major[t * nn..(t + 1) * nn];
                for (idx, &v) in src.iter().enumerate() {
                    let [hi, lo] = f64_to_ds(v);
                    ahi[idx * stride + t] = hi;
                    alo[idx * stride + t] = lo;
                }
            }
        }
        if nr > 0 {
            let rhi = rhs_hi_buf.as_mut_slice::<f32>(nr * stride);
            let rlo = rhs_lo_buf.as_mut_slice::<f32>(nr * stride);
            for t in 0..batch_size {
                let src = &rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, &v) in src.iter().enumerate() {
                    let [hi, lo] = f64_to_ds(v);
                    rhi[idx * stride + t] = hi;
                    rlo[idx * stride + t] = lo;
                }
            }
        }

        self.dispatch_ds_raw(
            &a_hi_buf,
            &a_lo_buf,
            &piv_buf,
            &rhs_hi_buf,
            &rhs_lo_buf,
            &mut status_buf,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )?;

        let status = status_buf.as_slice::<u32>(batch_size);
        let rhi = rhs_hi_buf.as_slice::<f32>(nr * stride);
        let rlo = rhs_lo_buf.as_slice::<f32>(nr * stride);
        let mut stable_lanes = 0usize;

        for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let ok = status[t] == 1;
            *ok_slot = ok;
            if ok {
                stable_lanes += 1;
                let dst = &mut rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, slot) in dst.iter_mut().enumerate() {
                    *slot = ds_to_f64([rhi[idx * stride + t], rlo[idx * stride + t]]);
                }
            }
        }

        Ok(stable_lanes)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_complex_raw(
        &self,
        pipe: &MetalPipeline,
        elem_size: usize,
        a: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_dense_gpu_args(n, nrhs, batch_size, stride, min_pivot, mode)?;

        if batch_size == 0 || n == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let nn = n
            .checked_mul(n)
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "n * n overflow".into(),
            })?;
        let need_a = checked_soa_bytes(nn, stride, elem_size)?;
        let need_piv = checked_soa_bytes(n, stride, std::mem::size_of::<u32>())?;
        let need_rhs = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
            0
        } else {
            checked_soa_bytes(
                n.checked_mul(nrhs)
                    .ok_or_else(|| MetalError::InvalidArgument {
                        message: "n * nrhs overflow".into(),
                    })?,
                stride,
                elem_size,
            )?
        };
        let need_status = batch_size
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "status buffer size overflow".into(),
            })?;

        if a.logical_bytes() < need_a
            || piv.logical_bytes() < need_piv
            || rhs.logical_bytes() < need_rhs
            || status_out.logical_bytes() < need_status
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer smaller than required complex dense LU SoA dimensions"
                    .into(),
            });
        }

        let params = BatchedDenseLuParams {
            n: n as u32,
            nrhs: nrhs as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, a),
            MetalBufferBinding::new(1, piv),
            MetalBufferBinding::new(2, rhs),
            MetalBufferBinding::new(3, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(4, &params)];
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

        // SAFETY: Every SoA buffer's logical byte capacity was validated against
        // `(n, nrhs, batch_size, stride, elem_size)`, and the caller holds exclusive `&mut`
        // borrows over all GPU-written buffers for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    /// Factor `batch_size` `n × n` SoA [`Complex32Pod`] (`float2`) matrices in place directly on
    /// Unified-Memory GPU buffers, storing row pivot indices into `piv` and per-lane status
    /// (`1`/`0`) into `status`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_complex32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<Complex32Pod>(1)?;

        self.dispatch_complex_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            a,
            piv,
            &dummy_rhs,
            status,
            n,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA [`Complex32Pod`] (`float2`) systems with `nrhs`
    /// right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_complex32(
        &self,
        lu: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_complex_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            lu,
            piv,
            rhs,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA [`Complex32Pod`] (`float2`) systems with `nrhs`
    /// right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_complex32(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_complex_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            a,
            piv,
            rhs,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor `batch_size` `n × n` SoA [`DsComplex2`] (~`48`-bit double-single complex) matrices
    /// in place directly on Unified-Memory GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if
    /// buffer allocation or GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_buffers_dsc(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let dummy_rhs = gpu.ctx.alloc_shared::<DsComplex2>(1)?;

        self.dispatch_complex_raw(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            a,
            piv,
            &dummy_rhs,
            status,
            n,
            0,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_ONLY,
        )
    }

    /// Solve `batch_size` pre-factored `n × n` SoA [`DsComplex2`] (~`48`-bit double-single
    /// complex) systems with `nrhs` right-hand sides each directly on Unified-Memory GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_buffers_dsc(
        &self,
        lu: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_complex_raw(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            lu,
            piv,
            rhs,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_SOLVE_ONLY,
        )
    }

    /// Factor and solve `batch_size` `n × n` SoA [`DsComplex2`] (~`48`-bit double-single complex)
    /// systems with `nrhs` right-hand sides each directly on caller-owned Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// if dimensions, `stride`, `min_pivot`, or buffer sizes are invalid, or [`MetalError`] if GPU
    /// command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_buffers_dsc(
        &self,
        a: &mut SharedMetalBuffer,
        piv: &mut SharedMetalBuffer,
        rhs: &mut SharedMetalBuffer,
        status: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_complex_raw(
            &gpu.pipes.dsc_pipe,
            std::mem::size_of::<DsComplex2>(),
            a,
            piv,
            rhs,
            status,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )
    }

    /// Factor and solve `batch_size` independent `n × n` dense `Complex<f32>` linear systems with
    /// `nrhs` right-hand sides each (`matrices_row_major` laid out as `batch_size` contiguous
    /// `n × n` row-major blocks; `rhs_col_major` laid out as `batch_size` contiguous `n × nrhs`
    /// column-major blocks, overwritten in place with the solutions for stable lanes).
    ///
    /// Executes on Metal GPU in `Complex32` (`float2` with overflow-safe Smith division) when
    /// available, falling back transparently to CPU `Complex<f32>` partial-pivoted LU otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_complex32(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f32>],
        rhs_col_major: &mut [Complex<f32>],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            f64::from(min_pivot),
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseComplexLuReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                used_metal: self.gpu.is_some(),
                precision: BatchedDenseComplexPrecision::Complex32,
            });
        }

        if self.gpu.is_some()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(stable_lanes) = self.run_host_complex32(
                arena,
                n,
                nrhs,
                batch_size,
                matrices_row_major,
                rhs_col_major,
                min_pivot,
                ok_lanes,
            )
        {
            return Ok(BatchedDenseComplexLuReport {
                stable_lanes,
                refined_lanes: 0,
                fallback_lanes: 0,
                used_metal: true,
                precision: BatchedDenseComplexPrecision::Complex32,
            });
        }

        let stable_lanes = cpu_batched_dense_lu_complex32(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );

        Ok(BatchedDenseComplexLuReport {
            stable_lanes,
            refined_lanes: 0,
            fallback_lanes: stable_lanes,
            used_metal: false,
            precision: BatchedDenseComplexPrecision::Complex32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_complex32(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f32>],
        rhs_col_major: &mut [Complex<f32>],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;

        let mut a_buf = arena.lease::<Complex32Pod>(nn * stride)?;
        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut rhs_buf = arena.lease::<Complex32Pod>((nr * stride).max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let a_soa = a_buf.as_mut_slice::<Complex32Pod>(nn * stride);
            for t in 0..batch_size {
                let src = &matrices_row_major[t * nn..(t + 1) * nn];
                for (idx, &v) in src.iter().enumerate() {
                    a_soa[idx * stride + t] = Complex32Pod::from_complex32(v);
                }
            }
        }

        if nr > 0 {
            let rhs_soa = rhs_buf.as_mut_slice::<Complex32Pod>(nr * stride);
            for t in 0..batch_size {
                let src = &rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, &v) in src.iter().enumerate() {
                    rhs_soa[idx * stride + t] = Complex32Pod::from_complex32(v);
                }
            }
        }

        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        self.dispatch_complex_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            &a_buf,
            &piv_buf,
            &rhs_buf,
            &mut status_buf,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )?;

        let status = status_buf.as_slice::<u32>(batch_size);
        let rhs_soa = if nr > 0 {
            rhs_buf.as_slice::<Complex32Pod>(nr * stride)
        } else {
            &[]
        };
        let mut stable_lanes = 0usize;

        for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let ok = status[t] == 1;
            *ok_slot = ok;
            if ok {
                stable_lanes += 1;
                if nr > 0 {
                    let dst = &mut rhs_col_major[t * nr..(t + 1) * nr];
                    for (idx, slot) in dst.iter_mut().enumerate() {
                        *slot = rhs_soa[idx * stride + t].to_complex32();
                    }
                }
            }
        }

        Ok(stable_lanes)
    }

    /// Factor and solve `batch_size` independent `n × n` dense `Complex<f64>` linear systems with
    /// `nrhs` right-hand sides each using ~`48`-bit [`BatchedDenseComplexPrecision::DoubleSingleComplex`]
    /// on Metal GPU paired with CPU `Complex<f64>` iterative refinement polish and automatic
    /// per-lane CPU `Complex<f64>` LU fallback.
    ///
    /// `matrices_row_major` holds `batch_size` contiguous `n × n` row-major matrices;
    /// `rhs_col_major` holds `batch_size` contiguous `n × nrhs` column-major RHS blocks and is
    /// overwritten in place with the solutions for all stable lanes (`ok_lanes[t] == true`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, SolveError> {
        self.solve_batch_complex_with_precision(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            BatchedDenseComplexPrecision::DoubleSingleComplex,
            min_pivot,
            ok_lanes,
        )
    }

    /// Factor and solve `batch_size` independent `n × n` dense `Complex<f64>` linear systems with
    /// `nrhs` right-hand sides each in the requested GPU `precision` (`Complex32` or ~`48`-bit
    /// `DoubleSingleComplex`), paired with extended-precision CPU `Complex<f64>` residual
    /// computation, iterative refinement polish, and automatic per-lane CPU `Complex<f64>` LU
    /// fallback for any failed or ill-conditioned lane (or when Metal is unavailable/disabled).
    ///
    /// `matrices_row_major` holds `batch_size` contiguous `n × n` row-major matrices;
    /// `rhs_col_major` holds `batch_size` contiguous `n × nrhs` column-major RHS blocks and is
    /// overwritten in place with the solutions for all stable lanes (`ok_lanes[t] == true`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::OutOfRange`] on dimension multiplication overflow, or
    /// [`SolveError::DimensionMismatch`] if `matrices_row_major`, `rhs_col_major`, or `ok_lanes`
    /// length does not match `(n, nrhs, batch_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_complex_with_precision(
        &self,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        precision: BatchedDenseComplexPrecision,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, SolveError> {
        validate_host_batch_slices(
            n,
            nrhs,
            batch_size,
            matrices_row_major.len(),
            rhs_col_major.len(),
            ok_lanes.len(),
            min_pivot,
        )?;

        if batch_size == 0 || n == 0 {
            ok_lanes.fill(true);
            return Ok(BatchedDenseComplexLuReport {
                stable_lanes: batch_size,
                refined_lanes: 0,
                fallback_lanes: 0,
                used_metal: self.gpu.is_some(),
                precision,
            });
        }

        let min_pivot_f32 = min_pivot as f32;

        if self.gpu.is_some()
            && min_pivot_f32.is_finite()
            && let Some(arena) = SharedMetalArena::global()
            && let Ok(report) = self.run_host_complex64(
                arena,
                n,
                nrhs,
                batch_size,
                matrices_row_major,
                rhs_col_major,
                precision,
                min_pivot,
                min_pivot_f32,
                ok_lanes,
            )
        {
            return Ok(report);
        }

        let (stable_lanes, refined_lanes) = cpu_batched_dense_lu_complex64(
            n,
            nrhs,
            batch_size,
            matrices_row_major,
            rhs_col_major,
            min_pivot,
            ok_lanes,
        );

        Ok(BatchedDenseComplexLuReport {
            stable_lanes,
            refined_lanes,
            fallback_lanes: stable_lanes,
            used_metal: false,
            precision,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_complex64(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        precision: BatchedDenseComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;
        let mode = if nrhs == 0 {
            MODE_FACTOR_ONLY
        } else {
            MODE_FACTOR_AND_SOLVE
        };

        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedDenseComplexPrecision::Complex32 => {
                let mut a_buf = arena.lease::<Complex32Pod>(nn * stride)?;
                let mut rhs_buf = arena.lease::<Complex32Pod>((nr * stride).max(1))?;

                {
                    let a_soa = a_buf.as_mut_slice::<Complex32Pod>(nn * stride);
                    for t in 0..batch_size {
                        let src = &matrices_row_major[t * nn..(t + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            a_soa[idx * stride + t] = Complex32Pod::from_complex64(v);
                        }
                    }
                }

                if nr > 0 {
                    let rhs_soa = rhs_buf.as_mut_slice::<Complex32Pod>(nr * stride);
                    for t in 0..batch_size {
                        let src = &rhs_col_major[t * nr..(t + 1) * nr];
                        for (idx, &v) in src.iter().enumerate() {
                            rhs_soa[idx * stride + t] = Complex32Pod::from_complex64(v);
                        }
                    }
                }

                self.dispatch_complex_raw(
                    &gpu.pipes.c32_pipe,
                    std::mem::size_of::<Complex32Pod>(),
                    &a_buf,
                    &piv_buf,
                    &rhs_buf,
                    &mut status_buf,
                    n,
                    nrhs,
                    batch_size,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let piv_soa = piv_buf.as_slice::<u32>(n * stride);
                let a_soa = a_buf.as_slice::<Complex32Pod>(nn * stride);
                let rhs_soa = if nr > 0 {
                    rhs_buf.as_slice::<Complex32Pod>(nr * stride)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes) =
                    polish_and_finalize_complex64_batch(
                        n,
                        nrhs,
                        batch_size,
                        stride,
                        matrices_row_major,
                        rhs_col_major,
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, slot) in dst.iter_mut().enumerate() {
                                *slot = rhs_soa[(base + r) * stride + t].to_complex64();
                            }
                        },
                        |t, dst| {
                            for (idx, slot) in dst.iter_mut().enumerate() {
                                *slot = a_soa[idx * stride + t].to_complex64();
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedDenseComplexLuReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    used_metal: true,
                    precision,
                })
            }
            BatchedDenseComplexPrecision::DoubleSingleComplex => {
                let mut a_buf = arena.lease::<DsComplex2>(nn * stride)?;
                let mut rhs_buf = arena.lease::<DsComplex2>((nr * stride).max(1))?;

                {
                    let a_soa = a_buf.as_mut_slice::<DsComplex2>(nn * stride);
                    for t in 0..batch_size {
                        let src = &matrices_row_major[t * nn..(t + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            a_soa[idx * stride + t] = DsComplex2::from_complex64(v);
                        }
                    }
                }

                if nr > 0 {
                    let rhs_soa = rhs_buf.as_mut_slice::<DsComplex2>(nr * stride);
                    for t in 0..batch_size {
                        let src = &rhs_col_major[t * nr..(t + 1) * nr];
                        for (idx, &v) in src.iter().enumerate() {
                            rhs_soa[idx * stride + t] = DsComplex2::from_complex64(v);
                        }
                    }
                }

                self.dispatch_complex_raw(
                    &gpu.pipes.dsc_pipe,
                    std::mem::size_of::<DsComplex2>(),
                    &a_buf,
                    &piv_buf,
                    &rhs_buf,
                    &mut status_buf,
                    n,
                    nrhs,
                    batch_size,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let piv_soa = piv_buf.as_slice::<u32>(n * stride);
                let a_soa = a_buf.as_slice::<DsComplex2>(nn * stride);
                let rhs_soa = if nr > 0 {
                    rhs_buf.as_slice::<DsComplex2>(nr * stride)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes) =
                    polish_and_finalize_complex64_batch(
                        n,
                        nrhs,
                        batch_size,
                        stride,
                        matrices_row_major,
                        rhs_col_major,
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, slot) in dst.iter_mut().enumerate() {
                                *slot = rhs_soa[(base + r) * stride + t].to_complex64();
                            }
                        },
                        |t, dst| {
                            for (idx, slot) in dst.iter_mut().enumerate() {
                                *slot = a_soa[idx * stride + t].to_complex64();
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedDenseComplexLuReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    used_metal: true,
                    precision,
                })
            }
        }
    }
}

fn validate_host_batch_slices(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    mat_len: usize,
    rhs_len: usize,
    ok_len: usize,
    min_pivot: f64,
) -> Result<(), SolveError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(SolveError::InvalidOption {
            name: "min_pivot",
            requirement: "finite and nonnegative",
        });
    }

    let expected_mat = batch_size
        .checked_mul(n)
        .and_then(|v| v.checked_mul(n))
        .ok_or(SolveError::OutOfRange)?;
    if mat_len != expected_mat {
        return Err(SolveError::DimensionMismatch {
            expected: (expected_mat, 1),
            actual: (mat_len, 1),
        });
    }

    let expected_rhs = batch_size
        .checked_mul(n)
        .and_then(|v| v.checked_mul(nrhs))
        .ok_or(SolveError::OutOfRange)?;
    if rhs_len != expected_rhs {
        return Err(SolveError::DimensionMismatch {
            expected: (expected_rhs, 1),
            actual: (rhs_len, 1),
        });
    }

    if ok_len != batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (ok_len, 1),
        });
    }

    Ok(())
}

fn cpu_batched_dense_lu_f32(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[f32],
    rhs: &mut [f32],
    min_pivot: f32,
    ok_lanes: &mut [bool],
) -> usize {
    let nn = n * n;
    let nr = n * nrhs;
    let mut work = vec![0.0_f32; nn];
    let mut piv = vec![0usize; n];
    let mut b_work = vec![0.0_f32; nr];
    let mut stable = 0usize;

    for t in 0..batch_size {
        work.copy_from_slice(&matrices[t * nn..(t + 1) * nn]);
        b_work.copy_from_slice(&rhs[t * nr..(t + 1) * nr]);

        let mut ok = true;
        for k in 0..n {
            let mut pr = k;
            let mut max_abs = work[k * n + k].abs();
            if !max_abs.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let c = work[r * n + k].abs();
                if !c.is_finite() {
                    ok = false;
                    break;
                }
                if c > max_abs {
                    max_abs = c;
                    pr = r;
                }
            }
            if !ok || max_abs == 0.0 || max_abs < min_pivot {
                ok = false;
                break;
            }
            piv[k] = pr;
            if pr != k {
                for c in 0..n {
                    work.swap(k * n + c, pr * n + c);
                }
            }
            let inv = 1.0_f32 / work[k * n + k];
            if !inv.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let l_rk = work[r * n + k] * inv;
                if !l_rk.is_finite() {
                    ok = false;
                    break;
                }
                work[r * n + k] = l_rk;
                for c in (k + 1)..n {
                    work[r * n + c] = (-l_rk).mul_add(work[k * n + c], work[r * n + c]);
                }
            }
            if !ok {
                break;
            }
        }

        if ok {
            for col in 0..nrhs {
                let base = col * n;
                for (k, &pr) in piv.iter().enumerate() {
                    if pr != k {
                        b_work.swap(base + k, base + pr);
                    }
                }
                for r in 1..n {
                    let mut sum = b_work[base + r];
                    for c in 0..r {
                        sum = (-work[r * n + c]).mul_add(b_work[base + c], sum);
                    }
                    b_work[base + r] = sum;
                }
                for k in (0..n).rev() {
                    let mut sum = b_work[base + k];
                    for c in (k + 1)..n {
                        sum = (-work[k * n + c]).mul_add(b_work[base + c], sum);
                    }
                    let d = work[k * n + k];
                    let xk = sum / d;
                    if !d.is_finite() || d == 0.0 || d.abs() < min_pivot || !xk.is_finite() {
                        ok = false;
                        break;
                    }
                    b_work[base + k] = xk;
                }
                if !ok {
                    break;
                }
            }
        }

        ok_lanes[t] = ok;
        if ok {
            stable += 1;
            rhs[t * nr..(t + 1) * nr].copy_from_slice(&b_work);
        }
    }

    stable
}

fn cpu_batched_dense_lu_f64(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[f64],
    rhs: &mut [f64],
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> usize {
    let nn = n * n;
    let nr = n * nrhs;
    let mut work = vec![0.0_f64; nn];
    let mut piv = vec![0usize; n];
    let mut b_work = vec![0.0_f64; nr];
    let mut stable = 0usize;

    for t in 0..batch_size {
        work.copy_from_slice(&matrices[t * nn..(t + 1) * nn]);
        b_work.copy_from_slice(&rhs[t * nr..(t + 1) * nr]);

        let mut ok = true;
        for k in 0..n {
            let mut pr = k;
            let mut max_abs = work[k * n + k].abs();
            if !max_abs.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let c = work[r * n + k].abs();
                if !c.is_finite() {
                    ok = false;
                    break;
                }
                if c > max_abs {
                    max_abs = c;
                    pr = r;
                }
            }
            if !ok || max_abs == 0.0 || max_abs < min_pivot {
                ok = false;
                break;
            }
            piv[k] = pr;
            if pr != k {
                for c in 0..n {
                    work.swap(k * n + c, pr * n + c);
                }
            }
            let inv = 1.0_f64 / work[k * n + k];
            if !inv.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let l_rk = work[r * n + k] * inv;
                if !l_rk.is_finite() {
                    ok = false;
                    break;
                }
                work[r * n + k] = l_rk;
                for c in (k + 1)..n {
                    work[r * n + c] = (-l_rk).mul_add(work[k * n + c], work[r * n + c]);
                }
            }
            if !ok {
                break;
            }
        }

        if ok {
            for col in 0..nrhs {
                let base = col * n;
                for (k, &pr) in piv.iter().enumerate() {
                    if pr != k {
                        b_work.swap(base + k, base + pr);
                    }
                }
                for r in 1..n {
                    let mut sum = b_work[base + r];
                    for c in 0..r {
                        sum = (-work[r * n + c]).mul_add(b_work[base + c], sum);
                    }
                    b_work[base + r] = sum;
                }
                for k in (0..n).rev() {
                    let mut sum = b_work[base + k];
                    for c in (k + 1)..n {
                        sum = (-work[k * n + c]).mul_add(b_work[base + c], sum);
                    }
                    let d = work[k * n + k];
                    let xk = sum / d;
                    if !d.is_finite() || d == 0.0 || d.abs() < min_pivot || !xk.is_finite() {
                        ok = false;
                        break;
                    }
                    b_work[base + k] = xk;
                }
                if !ok {
                    break;
                }
            }
        }

        ok_lanes[t] = ok;
        if ok {
            stable += 1;
            rhs[t * nr..(t + 1) * nr].copy_from_slice(&b_work);
        }
    }

    stable
}

fn dense_complex_norm_inf(n: usize, a_row_major: &[Complex<f64>]) -> f64 {
    let mut norm = 0.0_f64;

    for r in 0..n {
        let row = &a_row_major[r * n..(r + 1) * n];
        let mut row_sum = 0.0_f64;
        for &v in row {
            row_sum += v.norm();
        }
        if row_sum > norm {
            norm = row_sum;
        }
    }

    norm
}

fn compute_dense_complex_residual(
    n: usize,
    a_row_major: &[Complex<f64>],
    a_inf: f64,
    b: &[Complex<f64>],
    x: &[Complex<f64>],
    r_out: &mut [Complex<f64>],
) -> (f64, f64, f64) {
    let mut r_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;
    let mut x_inf = 0.0_f64;

    for &xj in x {
        let m = xj.norm();
        if m > x_inf {
            x_inf = m;
        }
    }

    for &bi in b {
        let bm = bi.norm();
        if bm > b_inf {
            b_inf = bm;
        }
    }

    let safe_fast = a_inf.is_finite()
        && x_inf.is_finite()
        && b_inf.is_finite()
        && a_inf <= 1e100
        && x_inf <= 1e100
        && b_inf <= 1e200
        && (a_inf == 0.0 || a_inf >= 1e-100)
        && (x_inf == 0.0 || x_inf >= 1e-100);

    for i in 0..n {
        let bi = b[i];
        let row = &a_row_major[i * n..(i + 1) * n];

        let ri = if safe_fast {
            let mut re = bi.re;
            let mut im = bi.im;
            for (aij, &xj) in row.iter().zip(x.iter()) {
                re = (-aij.re).mul_add(xj.re, aij.im.mul_add(xj.im, re));
                im = (-aij.re).mul_add(xj.im, (-aij.im).mul_add(xj.re, im));
            }
            Complex::new(re, im)
        } else {
            let mut acc = ProductAccumulator::<Complex<f64>>::new();
            acc.add_term(bi);
            for (aij, &xj) in row.iter().zip(x.iter()) {
                acc.sub_product(*aij, xj);
            }
            acc.rounded()
        };

        r_out[i] = ri;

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

    let denom = a_inf.mul_add(x_inf, b_inf);
    let berr = if denom > 0.0 && denom.is_finite() {
        r_inf / denom
    } else {
        f64::INFINITY
    };
    let rel_res = if b_inf > 0.0 { r_inf / b_inf } else { r_inf };

    (r_inf, berr, rel_res)
}

fn solve_dense_complex_from_lu(
    n: usize,
    lu: &[Complex<f64>],
    piv: &[usize],
    rhs: &mut [Complex<f64>],
    min_pivot: f64,
) -> bool {
    for (k, &pr) in piv.iter().enumerate().take(n) {
        if pr >= n {
            return false;
        }
        if pr != k {
            rhs.swap(k, pr);
        }
    }

    for r in 1..n {
        let mut sum = rhs[r];
        for c in 0..r {
            sum -= lu[r * n + c] * rhs[c];
        }
        rhs[r] = sum;
    }

    for k in (0..n).rev() {
        let mut sum = rhs[k];
        for c in (k + 1)..n {
            sum -= lu[k * n + c] * rhs[c];
        }
        let diag = lu[k * n + k];
        let diag_abs = diag.norm();
        if !diag.is_finite() || !diag_abs.is_finite() || diag_abs == 0.0 || diag_abs < min_pivot {
            return false;
        }
        let xk = sum / diag;
        if !xk.is_finite() {
            return false;
        }
        rhs[k] = xk;
    }

    true
}

fn cpu_dense_lu_factor_complex64(
    n: usize,
    a_orig: &[Complex<f64>],
    lu_out: &mut [Complex<f64>],
    piv_out: &mut [usize],
    min_pivot: f64,
) -> bool {
    lu_out.copy_from_slice(a_orig);

    for k in 0..n {
        let mut pr = k;
        let v0 = lu_out[k * n + k];
        if !v0.is_finite() {
            return false;
        }
        let mut max_abs = v0.norm();
        if !max_abs.is_finite() {
            return false;
        }

        for r in (k + 1)..n {
            let vc = lu_out[r * n + k];
            if !vc.is_finite() {
                return false;
            }
            let cand = vc.norm();
            if !cand.is_finite() {
                return false;
            }
            if cand > max_abs {
                max_abs = cand;
                pr = r;
            }
        }

        if max_abs == 0.0 || max_abs < min_pivot {
            return false;
        }

        piv_out[k] = pr;

        if pr != k {
            for c in 0..n {
                lu_out.swap(k * n + c, pr * n + c);
            }
        }

        let diag = lu_out[k * n + k];

        for r in (k + 1)..n {
            let l_rk = lu_out[r * n + k] / diag;
            if !l_rk.is_finite() {
                return false;
            }
            lu_out[r * n + k] = l_rk;

            for c in (k + 1)..n {
                lu_out[r * n + c] -= l_rk * lu_out[k * n + c];
            }
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn cpu_dense_lu_lane_complex64(
    n: usize,
    nrhs: usize,
    a_orig: &[Complex<f64>],
    b_orig: &[Complex<f64>],
    min_pivot: f64,
    lu_work: &mut [Complex<f64>],
    piv_work: &mut [usize],
    x_work: &mut [Complex<f64>],
    r_vec: &mut [Complex<f64>],
    dx_vec: &mut [Complex<f64>],
    x_cand: &mut [Complex<f64>],
    r_cand: &mut [Complex<f64>],
) -> (bool, bool) {
    if !cpu_dense_lu_factor_complex64(n, a_orig, lu_work, piv_work, min_pivot) {
        return (false, false);
    }

    if nrhs == 0 {
        return (true, false);
    }

    let a_inf = dense_complex_norm_inf(n, a_orig);
    let mut refined = false;

    for col in 0..nrhs {
        let b = &b_orig[col * n..(col + 1) * n];
        let x = &mut x_work[col * n..(col + 1) * n];
        x.copy_from_slice(b);

        if !solve_dense_complex_from_lu(n, lu_work, piv_work, x, min_pivot) {
            return (false, false);
        }

        let (mut r_inf, mut berr, mut rel_res) =
            compute_dense_complex_residual(n, a_orig, a_inf, b, x, r_vec);
        if !r_inf.is_finite() || !berr.is_finite() {
            return (false, false);
        }

        if berr > COMPLEX_IR_TARGET_BERR || rel_res > COMPLEX_IR_TARGET_REL {
            for iter in 0..COMPLEX_IR_MAX_ITERS {
                dx_vec.copy_from_slice(r_vec);
                if !solve_dense_complex_from_lu(n, lu_work, piv_work, dx_vec, min_pivot) {
                    break;
                }

                let mut finite = true;
                for i in 0..n {
                    let v = x[i] + dx_vec[i];
                    if !v.is_finite() {
                        finite = false;
                        break;
                    }
                    x_cand[i] = v;
                }
                if !finite {
                    break;
                }

                let (r_inf_new, berr_new, rel_res_new) =
                    compute_dense_complex_residual(n, a_orig, a_inf, b, x_cand, r_cand);
                if r_inf_new < r_inf && berr_new.is_finite() {
                    let prev_r_inf = r_inf;
                    x.copy_from_slice(x_cand);
                    r_vec.copy_from_slice(r_cand);
                    r_inf = r_inf_new;
                    berr = berr_new;
                    rel_res = rel_res_new;
                    refined = true;

                    if berr <= COMPLEX_IR_TARGET_BERR && rel_res <= COMPLEX_IR_TARGET_REL {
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
    }

    (true, refined)
}

#[allow(clippy::too_many_arguments)]
fn polish_and_finalize_complex64_batch(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    stride: usize,
    matrices_row_major: &[Complex<f64>],
    rhs_col_major: &mut [Complex<f64>],
    min_pivot: f64,
    status: &[u32],
    piv_soa: &[u32],
    read_rhs: impl Fn(usize, usize, &mut [Complex<f64>]),
    read_lu: impl Fn(usize, &mut [Complex<f64>]),
    ok_lanes: &mut [bool],
) -> (usize, usize, usize) {
    let nn = n * n;
    let nr = n * nrhs;

    let mut lu_lane = vec![Complex::<f64>::ZERO; nn];
    let mut piv_lane = vec![0usize; n];
    let mut x_lane = vec![Complex::<f64>::ZERO; nr];
    let mut r_vec = vec![Complex::<f64>::ZERO; n];
    let mut dx_vec = vec![Complex::<f64>::ZERO; n];
    let mut x_cand = vec![Complex::<f64>::ZERO; n];
    let mut r_cand = vec![Complex::<f64>::ZERO; n];

    let mut stable_lanes = 0usize;
    let mut refined_lanes = 0usize;
    let mut fallback_lanes = 0usize;

    for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let a_orig = &matrices_row_major[t * nn..(t + 1) * nn];
        let b_orig = &rhs_col_major[t * nr..(t + 1) * nr];

        if status[t] == 1 {
            if nrhs == 0 {
                *ok_slot = true;
                stable_lanes += 1;
                continue;
            }

            let a_inf = dense_complex_norm_inf(n, a_orig);
            let mut lu_loaded = false;
            let mut lane_refined = false;
            let mut lane_ok = true;

            for col in 0..nrhs {
                let b = &b_orig[col * n..(col + 1) * n];
                let x = &mut x_lane[col * n..(col + 1) * n];
                read_rhs(t, col, x);

                if !x.iter().all(Complex::is_finite) {
                    lane_ok = false;
                    break;
                }

                let (mut r_inf, mut berr, mut rel_res) =
                    compute_dense_complex_residual(n, a_orig, a_inf, b, x, &mut r_vec);
                if !r_inf.is_finite() || !berr.is_finite() {
                    lane_ok = false;
                    break;
                }

                if berr > COMPLEX_IR_TARGET_BERR || rel_res > COMPLEX_IR_TARGET_REL {
                    if !lu_loaded {
                        read_lu(t, &mut lu_lane);
                        for (k, slot) in piv_lane.iter_mut().enumerate() {
                            *slot = piv_soa[k * stride + t] as usize;
                        }
                        lu_loaded = true;
                    }

                    for iter in 0..COMPLEX_IR_MAX_ITERS {
                        dx_vec.copy_from_slice(&r_vec);
                        if !solve_dense_complex_from_lu(
                            n,
                            &lu_lane,
                            &piv_lane,
                            &mut dx_vec,
                            min_pivot,
                        ) {
                            break;
                        }

                        let mut finite = true;
                        for i in 0..n {
                            let v = x[i] + dx_vec[i];
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            x_cand[i] = v;
                        }
                        if !finite {
                            break;
                        }

                        let (r_inf_new, berr_new, rel_res_new) = compute_dense_complex_residual(
                            n,
                            a_orig,
                            a_inf,
                            b,
                            &x_cand,
                            &mut r_cand,
                        );
                        if r_inf_new < r_inf && berr_new.is_finite() {
                            let prev_r_inf = r_inf;
                            x.copy_from_slice(&x_cand);
                            r_vec.copy_from_slice(&r_cand);
                            r_inf = r_inf_new;
                            berr = berr_new;
                            rel_res = rel_res_new;
                            lane_refined = true;

                            if berr <= COMPLEX_IR_TARGET_BERR && rel_res <= COMPLEX_IR_TARGET_REL {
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

                if berr > COMPLEX_FALLBACK_BERR_TOL || rel_res > COMPLEX_FALLBACK_BERR_TOL {
                    lane_ok = false;
                    break;
                }
            }

            if lane_ok {
                *ok_slot = true;
                stable_lanes += 1;
                if lane_refined {
                    refined_lanes += 1;
                }
                rhs_col_major[t * nr..(t + 1) * nr].copy_from_slice(&x_lane);
                continue;
            }
        }

        let (cpu_ok, cpu_refined) = cpu_dense_lu_lane_complex64(
            n,
            nrhs,
            a_orig,
            b_orig,
            min_pivot,
            &mut lu_lane,
            &mut piv_lane,
            &mut x_lane,
            &mut r_vec,
            &mut dx_vec,
            &mut x_cand,
            &mut r_cand,
        );

        *ok_slot = cpu_ok;
        if cpu_ok {
            stable_lanes += 1;
            fallback_lanes += 1;
            if cpu_refined {
                refined_lanes += 1;
            }
            if nr > 0 {
                rhs_col_major[t * nr..(t + 1) * nr].copy_from_slice(&x_lane);
            }
        }
    }

    (stable_lanes, refined_lanes, fallback_lanes)
}

fn cpu_batched_dense_lu_complex32(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[Complex<f32>],
    rhs: &mut [Complex<f32>],
    min_pivot: f32,
    ok_lanes: &mut [bool],
) -> usize {
    let nn = n * n;
    let nr = n * nrhs;
    let mut work = vec![Complex::<f32>::ZERO; nn];
    let mut piv = vec![0usize; n];
    let mut b_work = vec![Complex::<f32>::ZERO; nr];
    let mut stable = 0usize;

    for t in 0..batch_size {
        work.copy_from_slice(&matrices[t * nn..(t + 1) * nn]);
        b_work.copy_from_slice(&rhs[t * nr..(t + 1) * nr]);

        let mut ok = true;

        for k in 0..n {
            let mut pr = k;
            let v0 = work[k * n + k];
            if !v0.is_finite() {
                ok = false;
                break;
            }
            let mut max_abs = v0.norm();
            if !max_abs.is_finite() {
                ok = false;
                break;
            }

            for r in (k + 1)..n {
                let vc = work[r * n + k];
                if !vc.is_finite() {
                    ok = false;
                    break;
                }
                let cand = vc.norm();
                if !cand.is_finite() {
                    ok = false;
                    break;
                }
                if cand > max_abs {
                    max_abs = cand;
                    pr = r;
                }
            }

            if !ok || max_abs == 0.0 || max_abs < min_pivot {
                ok = false;
                break;
            }

            piv[k] = pr;

            if pr != k {
                for c in 0..n {
                    work.swap(k * n + c, pr * n + c);
                }
            }

            let diag = work[k * n + k];

            for r in (k + 1)..n {
                let l_rk = work[r * n + k] / diag;
                if !l_rk.is_finite() {
                    ok = false;
                    break;
                }
                work[r * n + k] = l_rk;

                for c in (k + 1)..n {
                    let u_kc = work[k * n + c];
                    work[r * n + c] -= l_rk * u_kc;
                }
            }

            if !ok {
                break;
            }
        }

        if ok {
            for col in 0..nrhs {
                let base = col * n;

                for (k, &pr) in piv.iter().enumerate() {
                    if pr != k {
                        b_work.swap(base + k, base + pr);
                    }
                }

                for r in 1..n {
                    let mut sum = b_work[base + r];
                    for c in 0..r {
                        sum -= work[r * n + c] * b_work[base + c];
                    }
                    b_work[base + r] = sum;
                }

                for k in (0..n).rev() {
                    let mut sum = b_work[base + k];
                    for c in (k + 1)..n {
                        sum -= work[k * n + c] * b_work[base + c];
                    }
                    let d = work[k * n + k];
                    let d_abs = d.norm();
                    let xk = sum / d;
                    if !d.is_finite()
                        || !d_abs.is_finite()
                        || d_abs == 0.0
                        || d_abs < min_pivot
                        || !xk.is_finite()
                    {
                        ok = false;
                        break;
                    }
                    b_work[base + k] = xk;
                }

                if !ok {
                    break;
                }
            }
        }

        ok_lanes[t] = ok;
        if ok {
            stable += 1;
            rhs[t * nr..(t + 1) * nr].copy_from_slice(&b_work);
        }
    }

    stable
}

fn cpu_batched_dense_lu_complex64(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[Complex<f64>],
    rhs: &mut [Complex<f64>],
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> (usize, usize) {
    let nn = n * n;
    let nr = n * nrhs;

    let mut lu_work = vec![Complex::<f64>::ZERO; nn];
    let mut piv_work = vec![0usize; n];
    let mut x_work = vec![Complex::<f64>::ZERO; nr];
    let mut r_vec = vec![Complex::<f64>::ZERO; n];
    let mut dx_vec = vec![Complex::<f64>::ZERO; n];
    let mut x_cand = vec![Complex::<f64>::ZERO; n];
    let mut r_cand = vec![Complex::<f64>::ZERO; n];

    let mut stable = 0usize;
    let mut refined = 0usize;

    for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let a_orig = &matrices[t * nn..(t + 1) * nn];
        let b_orig = &rhs[t * nr..(t + 1) * nr];

        let (ok, lane_refined) = cpu_dense_lu_lane_complex64(
            n,
            nrhs,
            a_orig,
            b_orig,
            min_pivot,
            &mut lu_work,
            &mut piv_work,
            &mut x_work,
            &mut r_vec,
            &mut dx_vec,
            &mut x_cand,
            &mut r_cand,
        );

        *ok_slot = ok;
        if ok {
            stable += 1;
            if lane_refined {
                refined += 1;
            }
            if nr > 0 {
                rhs[t * nr..(t + 1) * nr].copy_from_slice(&x_work);
            }
        }
    }

    (stable, refined)
}
