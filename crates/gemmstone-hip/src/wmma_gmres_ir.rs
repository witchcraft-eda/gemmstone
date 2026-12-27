//! RDNA 4 (`gfx12`) hardware `FP16`/`BF16`/`FP8` (`E4M3FN`) WMMA (`16x16x16`) MALL-swizzled
//! LDS-double-buffered register-blocked matrix multiplication ([`HipWmmaGemm`]) and GPU-resident
//! 4-precision GMRES-IR ([`HipWmmaGmresIr`]: `FP8 -> FP16 -> FP32 -> FP64` cascade with WMMA
//! blocked LU trailing Schur updates in VRAM paired with `FP32` panel pivots and Zen 5 `FP64`
//! Ruiz equilibration & right-preconditioned GMRES-IR), certifying `O(n * eps_64)` componentwise
//! backward error with transparent CPU `FP64` fallback.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    Dim3, HipBuffer, HipBufferLease, HipCompileOptions, HipContext, HipError, HipFlight,
    HipGraphExec, HipKernelArgs, HipPipeline, HipPod, PinnedBufferLease,
};
use gemmstone_core::{
    Accum, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, SolveError, StackReq,
    VectorView, VectorViewMut,
};
use gemmstone_dense::{ConjTrans, Lu, LuOptions, LuWorkspace, componentwise_backward_error};
use gemmstone_kernels::panel::{dot_conj_contiguous, gemv as panel_gemv, gemv_row_streaming};

use crate::kernels::{
    PooledFlight, hip_graph_capture_guard, lease_arena_device_bytes, lease_arena_pinned_bytes,
};

/// IEEE-754 binary16 finite maximum (`65504.0`).
const FP16_MAX: f64 = 65_504.0;

/// Higham–Pranesh–Zounon (2019) safe global scaling factor `theta = 0.1` for `FP16` LU.
const FP16_THETA: f64 = 0.1;

/// Upper threshold `theta * FP16_MAX = 6550.4` above which `FP16` inputs are scaled down.
const FP16_THETA_MAX: f64 = FP16_THETA * FP16_MAX;

/// Lower threshold below which `FP16` inputs are scaled up to avoid binary16 subnormal underflow.
const FP16_UNDERFLOW_THRESH: f64 = 1.0e-3;

/// OCP `FP8` `E4M3FN` finite maximum (`448.0`).
const FP8_MAX: f64 = 448.0;

/// Higham–Pranesh–Zounon safe global scaling threshold `0.1 * FP8_MAX = 44.8` for `FP8` LU.
const FP8_THETA_MAX: f64 = 0.1 * FP8_MAX;

/// Lower threshold below which `FP8` inputs are scaled up to avoid `E4M3FN` subnormal underflow.
const FP8_UNDERFLOW_THRESH: f64 = 0.25;

/// Daniel–Gragg–Kaufman–Stewart (DGKS) reorthogonalization threshold `1 / sqrt(2)`.
const DGKS_ETA: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Low-precision tensor-core input format used for RDNA 4 WMMA Schur-complement GEMM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HipWmmaPrecision {
    /// IEEE-754 binary16 (`FP16`, 10-bit mantissa, 5-bit exponent).
    #[default]
    Fp16,
    /// Brain floating-point 16 (`BF16`, 7-bit mantissa, 8-bit exponent matching `FP32` dynamic range).
    Bf16,
    /// OCP 8-bit floating-point `E4M3FN` (`FP8`, 1 sign bit, 4 exponent bits with bias 7,
    /// 3 mantissa bits, max finite `448.0`, canonical NaN `0x7F`/`0xFF`, no infinities).
    Fp8E4m3,
}

/// Convenience alias for [`HipWmmaPrecision`].
pub type WmmaPrecision = HipWmmaPrecision;

/// Convert an `f32` value to its exact OCP `FP8` `E4M3FN` (`1`-`4`-`3`, bias `7`, max finite
/// `448.0`, canonical NaN `0x7F`/`0xFF`, no infinities) bit pattern using round-to-nearest-even.
///
/// Finite values with `|x| >= 448.0` saturate to `±448.0` (`0x7E`/`0xFE`), subnormals round to
/// nearest even at `2^-9` granularity, signed zero is preserved, and `NaN`/`±Inf` map to
/// signed canonical `E4M3FN` NaN (`0x7F`/`0xFF`), matching RDNA 4 `v_cvt_pk_fp8_f32` semantics.
#[must_use]
#[inline]
pub const fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits >= 0x7F80_0000 {
        return sign | 0x7F;
    }
    if abs_bits >= 0x43E0_0000 {
        return sign | 0x7E;
    }

    let exp = ((abs_bits >> 23) & 0xFF) as i32;
    let mant = abs_bits & 0x007F_FFFF;
    let unbiased = exp - 127;

    if unbiased >= -6 {
        let e4 = (unbiased + 7) as u32;
        let m3 = mant >> 20;
        let rem = mant & 0x000F_FFFF;
        let round_bias = 0x0007_FFFF + (m3 & 1);
        let rounded = ((e4 << 3) | m3) + ((rem + round_bias) >> 20);
        return sign | (rounded as u8);
    }

    if unbiased < -10 {
        return sign;
    }

    let sig = 0x0080_0000 | mant;
    let shift = (14 - unbiased) as u32;
    let m_hi = sig >> shift;
    let rem = sig & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let carry = (rem > half || (rem == half && (m_hi & 1) != 0)) as u32;
    sign | ((m_hi + carry) as u8)
}

/// Decode an OCP `FP8` `E4M3FN` byte to its exact IEEE-754 `f32` value.
///
/// Preserves signed zeros, subnormals (`±mant * 2^-9`), all finite normals up to `±448.0`,
/// and decodes `0x7F`/`0xFF` to signed quiet `f32::NAN`.
#[must_use]
#[inline]
pub const fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = ((bits & 0x80) as u32) << 24;
    let exp = ((bits >> 3) & 0x0F) as u32;
    let mant = (bits & 0x07) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let lz = mant.leading_zeros() - 29;
        let f32_exp = 120 - lz;
        let f32_mant = ((mant << (lz + 1)) & 0x07) << 20;
        return f32::from_bits(sign | (f32_exp << 23) | f32_mant);
    }

    if exp == 0x0F && mant == 0x07 {
        return f32::from_bits(sign | 0x7FC0_0000);
    }

    let f32_exp = exp + 120;
    let f32_mant = mant << 20;
    f32::from_bits(sign | (f32_exp << 23) | f32_mant)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct WmmaGemmParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LuPanelParams {
    n: u32,
    k0: u32,
    kb: u32,
    rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LuPanelCfg {
    tiny_piv: f32,
    tiny_pert: f32,
    allow_pivot_perturbation: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PackPanelParams {
    rows: u32,
    cols: u32,
    src_ld: u32,
    dst_ld: u32,
}

const _: () = {
    assert!(std::mem::size_of::<WmmaGemmParams>() == 32);
    assert!(std::mem::size_of::<LuPanelParams>() == 16);
    assert!(std::mem::size_of::<LuPanelCfg>() == 16);
    assert!(std::mem::size_of::<PackPanelParams>() == 16);
};

// SAFETY: All four structs are `#[repr(C)]` of 32-bit `u32`/`f32` words with zero padding gaps.
unsafe impl HipPod for WmmaGemmParams {}
unsafe impl HipPod for LuPanelParams {}
unsafe impl HipPod for LuPanelCfg {}
unsafe impl HipPod for PackPanelParams {}

const WMMA_GEMM_HIP: &str = r#"
struct WmmaGemmParams {
    unsigned int m;
    unsigned int n;
    unsigned int k;
    unsigned int lda;
    unsigned int ldb;
    unsigned int ldc;
    float alpha;
    float beta;
};

struct LuPanelParams {
    unsigned int n;
    unsigned int k0;
    unsigned int kb;
    unsigned int rows;
};

struct LuPanelCfg {
    float tiny_piv;
    float tiny_pert;
    unsigned int allow_pivot_perturbation;
    unsigned int _pad;
};

struct PackPanelParams {
    unsigned int rows;
    unsigned int cols;
    unsigned int src_ld;
    unsigned int dst_ld;
};

static_assert(sizeof(WmmaGemmParams) == 32, "WmmaGemmParams ABI size");
static_assert(sizeof(LuPanelParams) == 16, "LuPanelParams ABI size");
static_assert(sizeof(LuPanelCfg) == 16, "LuPanelCfg ABI size");
static_assert(sizeof(PackPanelParams) == 16, "PackPanelParams ABI size");

__device__ __forceinline__ short f32_to_bf16_rne(float x) {
    unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (short)((bits >> 16) | 0x0040u);
    }
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (short)(bits >> 16);
}

__device__ __forceinline__ float bf16_to_f32(short h) {
    unsigned int bits = ((unsigned int)(unsigned short)h) << 16;
    return __uint_as_float(bits);
}

// Pure zero-SDK bitwise OCP FP8 E4M3FN conversion (1-4-3, bias 7, max 448.0, NaN 0x7F/0xFF).
__device__ __forceinline__ unsigned char f32_to_fp8_e4m3_rne(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80u);
    unsigned int abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) { return (unsigned char)(sign | 0x7fu); }
    if (abs_bits >= 0x43e00000u) { return (unsigned char)(sign | 0x7eu); }
    int exp = (int)((abs_bits >> 23) & 0xffu);
    unsigned int mant = abs_bits & 0x007fffffu;
    int unbiased = exp - 127;
    if (unbiased >= -6) {
        unsigned int e4 = (unsigned int)(unbiased + 7);
        unsigned int m3 = mant >> 20;
        unsigned int rem = mant & 0x000fffffu;
        unsigned int round_bias = 0x0007ffffu + (m3 & 1u);
        unsigned int rounded = ((e4 << 3) | m3) + ((rem + round_bias) >> 20);
        return (unsigned char)(sign | (unsigned char)rounded);
    }
    if (unbiased < -10) { return sign; }
    unsigned int sig = 0x00800000u | mant;
    unsigned int shift = (unsigned int)(14 - unbiased);
    unsigned int m_hi = sig >> shift;
    unsigned int rem = sig & ((1u << shift) - 1u);
    unsigned int half = 1u << (shift - 1u);
    unsigned int carry = (rem > half || (rem == half && (m_hi & 1u) != 0u)) ? 1u : 0u;
    return (unsigned char)(sign | (unsigned char)(m_hi + carry));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(unsigned char bits) {
    unsigned int sign = ((unsigned int)(bits & 0x80u)) << 24;
    unsigned int exp = (unsigned int)((bits >> 3) & 0x0fu);
    unsigned int mant = (unsigned int)(bits & 0x07u);
    if (exp == 0u) {
        if (mant == 0u) { return __uint_as_float(sign); }
        unsigned int lz = (mant >= 4u) ? 0u : ((mant >= 2u) ? 1u : 2u);
        unsigned int f32_exp = 120u - lz;
        unsigned int f32_mant = ((mant << (lz + 1u)) & 0x07u) << 20;
        return __uint_as_float(sign | (f32_exp << 23) | f32_mant);
    }
    if (exp == 0x0fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7fc00000u);
    }
    unsigned int f32_exp = exp + 120u;
    unsigned int f32_mant = mant << 20;
    return __uint_as_float(sign | (f32_exp << 23) | f32_mant);
}

// 8-wide MALL/L2 column-swizzled workgroup rasterization for RDNA 4 64 MiB Infinity Cache reuse.
__device__ __forceinline__ void wmma_swizzle_wg(
    unsigned int grid_x,
    unsigned int grid_y,
    unsigned int& tile_m,
    unsigned int& tile_n)
{
    const unsigned int GROUP_M = 8u;
    unsigned int lin = blockIdx.y * grid_x + blockIdx.x;
    unsigned int wgs_per_group = GROUP_M * grid_x;
    unsigned int group_id = lin / wgs_per_group;
    unsigned int first_m = group_id * GROUP_M;
    unsigned int rem_m = grid_y - first_m;
    unsigned int group_m = (rem_m < GROUP_M) ? rem_m : GROUP_M;
    unsigned int in_group = lin - group_id * wgs_per_group;
    tile_m = first_m + (in_group % group_m);
    tile_n = in_group / group_m;
}

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
typedef _Float16 wmma_half4 __attribute__((ext_vector_type(4)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef short wmma_short4 __attribute__((ext_vector_type(4)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef int wmma_int2 __attribute__((ext_vector_type(2)));
typedef float float8 __attribute__((ext_vector_type(8)));

// 128x128x32 workgroup tile (8 wave32s = 256 threads, 4x2 waves, 2x4 WMMA tiles/wave):
// Zero-padding LDS stride = 32 halves (64 bytes = 16 banks) with XOR chunk swizzling:
//   - Total double-buffered LDS = 2 * (128 + 128) * 32 * 2 = 32 KiB (exact half of gfx1201 64 KiB
//     LDS -> 2 workgroups / CU = 16 wave32s / CU = 2x occupancy with __launch_bounds__(256, 2)!).
//   - XORing the 8-half (16-byte = 4-bank) chunk index with `((row >> 1) ^ (row >> 3)) & 3` gives
//     0 bank conflicts across all 32 LDS banks for every `ds_read_b128` & `ds_write_b128`.
#define WMMA_BM 128u
#define WMMA_BN 128u
#define WMMA_BK 32u
#define WMMA_LDS_STRIDE 32u

// FP8 E4M3FN 128x128x64 workgroup tile (4 wave32s = 128 threads, 2x2 waves, 4x4 WMMA tiles/wave):
// Total double-buffered LDS = 2 * (128 + 128) * 64 * 1 = 32 KiB (2 WGs / CU, 0 spills!).
#define WMMA_FP8_BK 64u
#define WMMA_FP8_LDS_STRIDE 64u

__device__ __forceinline__ unsigned int wmma_swiz(unsigned int row, unsigned int k_off) {
    return k_off ^ ((((row >> 1) ^ (row >> 3)) & 3u) << 3);
}

__device__ __forceinline__ unsigned int wmma_swiz_fp8(unsigned int row, unsigned int k_off) {
    return k_off ^ ((((row >> 1) ^ (row >> 3)) & 3u) << 4);
}

// Hardware-accelerated saturating 4x `f32 -> OCP FP8 E4M3FN` packer using RDNA 4 `v_cvt_pk_fp8_f32`.
__device__ __forceinline__ unsigned int f32x4_to_fp8_u32_gfx12(
    float v0, float v1, float v2, float v3)
{
    float c0 = isfinite(v0) ? fminf(fmaxf(v0, -448.0f), 448.0f) : v0;
    float c1 = isfinite(v1) ? fminf(fmaxf(v1, -448.0f), 448.0f) : v1;
    float c2 = isfinite(v2) ? fminf(fmaxf(v2, -448.0f), 448.0f) : v2;
    float c3 = isfinite(v3) ? fminf(fmaxf(v3, -448.0f), 448.0f) : v3;
    unsigned int w = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, w, true);
}

__device__ __forceinline__ uint4 load_u8x16_safe(
    const unsigned char* mat,
    unsigned int row,
    unsigned int col,
    unsigned int max_row,
    unsigned int max_col,
    unsigned int ld,
    bool aligned_row)
{
    if (row < max_row && aligned_row && (col + 16u <= max_col)) {
        return *reinterpret_cast<const uint4*>(mat + (unsigned long long)row * ld + col);
    }
    unsigned char tmp[16];
    #pragma unroll
    for (unsigned int i = 0u; i < 16u; ++i) {
        tmp[i] = (row < max_row && (col + i) < max_col)
            ? mat[(unsigned long long)row * ld + col + i]
            : 0u;
    }
    return *reinterpret_cast<const uint4*>(tmp);
}

__device__ __forceinline__ unsigned int load_f32x4_as_fp8_safe(
    const float* mat,
    unsigned int row,
    unsigned int col,
    unsigned int max_row,
    unsigned int max_col,
    unsigned int ld,
    bool aligned_row)
{
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (row < max_row) {
        const float* ptr = mat + (unsigned long long)row * ld + col;
        if (aligned_row && (col + 4u <= max_col)) {
            float4 fv = *reinterpret_cast<const float4*>(ptr);
            v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
        } else {
            if (col < max_col)      { v0 = ptr[0]; }
            if (col + 1u < max_col) { v1 = ptr[1]; }
            if (col + 2u < max_col) { v2 = ptr[2]; }
            if (col + 3u < max_col) { v3 = ptr[3]; }
        }
    }
    return f32x4_to_fp8_u32_gfx12(v0, v1, v2, v3);
}

__device__ __forceinline__ void store_fp8_b_4x4(
    unsigned char lds_b[WMMA_BN][WMMA_FP8_LDS_STRIDE],
    unsigned int col_base,
    unsigned int lk0,
    unsigned int r0,
    unsigned int r1,
    unsigned int r2,
    unsigned int r3)
{
    unsigned int t0 = __byte_perm(r0, r1, 0x5140u);
    unsigned int t1 = __byte_perm(r2, r3, 0x5140u);
    unsigned int t2 = __byte_perm(r0, r1, 0x7362u);
    unsigned int t3 = __byte_perm(r2, r3, 0x7362u);
    *reinterpret_cast<unsigned int*>(&lds_b[col_base + 0u][wmma_swiz_fp8(col_base + 0u, lk0)]) =
        __byte_perm(t0, t1, 0x5410u);
    *reinterpret_cast<unsigned int*>(&lds_b[col_base + 1u][wmma_swiz_fp8(col_base + 1u, lk0)]) =
        __byte_perm(t0, t1, 0x7632u);
    *reinterpret_cast<unsigned int*>(&lds_b[col_base + 2u][wmma_swiz_fp8(col_base + 2u, lk0)]) =
        __byte_perm(t2, t3, 0x5410u);
    *reinterpret_cast<unsigned int*>(&lds_b[col_base + 3u][wmma_swiz_fp8(col_base + 3u, lk0)]) =
        __byte_perm(t2, t3, 0x7632u);
}

__device__ __forceinline__ void load_a_f32_to_f16(
    const float* a_mat,
    _Float16 lds_a[WMMA_BM][WMMA_LDS_STRIDE],
    unsigned int block_row,
    unsigned int kk,
    unsigned int tid,
    WmmaGemmParams p,
    bool aligned_a)
{
    // 256 threads = 32 rows x 8 float4-columns along K=32 (4 iterations cover BM=128 rows).
    unsigned int r_base = tid >> 3;
    unsigned int k_off = (tid & 7u) << 2;
    unsigned int k_glob = kk + k_off;
    bool full_k = (k_glob + 4u <= p.k);

    #pragma unroll
    for (unsigned int s = 0u; s < 4u; ++s) {
        unsigned int lr = r_base + s * 32u;
        unsigned int gr = block_row + lr;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (gr < p.m) {
            const float* row_ptr = a_mat + (unsigned long long)gr * p.lda + k_glob;
            if (aligned_a && full_k) {
                float4 fv = *reinterpret_cast<const float4*>(row_ptr);
                v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
            } else {
                if (k_glob < p.k)      { v0 = row_ptr[0]; }
                if (k_glob + 1u < p.k) { v1 = row_ptr[1]; }
                if (k_glob + 2u < p.k) { v2 = row_ptr[2]; }
                if (k_glob + 3u < p.k) { v3 = row_ptr[3]; }
            }
        }
        wmma_half4 h4 = {(_Float16)v0, (_Float16)v1, (_Float16)v2, (_Float16)v3};
        *reinterpret_cast<wmma_half4*>(&lds_a[lr][wmma_swiz(lr, k_off)]) = h4;
    }
}

__device__ __forceinline__ unsigned int pack_f16_pair(_Float16 lo, _Float16 hi) {
    unsigned short a = *reinterpret_cast<const unsigned short*>(&lo);
    unsigned short b = *reinterpret_cast<const unsigned short*>(&hi);
    return (unsigned int)a | ((unsigned int)b << 16);
}

__device__ __forceinline__ unsigned int pack_s16_pair(short lo, short hi) {
    return (unsigned int)(unsigned short)lo | ((unsigned int)(unsigned short)hi << 16);
}

__device__ __forceinline__ void load_b_f32_to_f16(
    const float* b_mat,
    _Float16 lds_b[WMMA_BN][WMMA_LDS_STRIDE],
    unsigned int block_col,
    unsigned int kk,
    unsigned int tid,
    WmmaGemmParams p,
    bool aligned_b)
{
    // 256 threads = 8 K-pairs x 32 float4-columns along BN=128 (2 iterations cover BK=32 K-rows).
    // Packing adjacent K-rows (lk0, lk0+1) cuts LDS writes in half (8 ds_write_b32 vs 16 b16).
    unsigned int k_base = tid >> 5;
    unsigned int c_off = (tid & 31u) << 2;
    unsigned int gc = block_col + c_off;
    bool full_c = (gc + 4u <= p.n);

    #pragma unroll
    for (unsigned int s = 0u; s < 2u; ++s) {
        unsigned int lk0 = (k_base << 1) + (s << 4);
        unsigned int gk0 = kk + lk0;
        unsigned int gk1 = gk0 + 1u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (gk0 < p.k) {
            const float* row0 = b_mat + (unsigned long long)gk0 * p.ldb + gc;
            if (aligned_b && full_c) {
                float4 fv = *reinterpret_cast<const float4*>(row0);
                a0 = fv.x; a1 = fv.y; a2 = fv.z; a3 = fv.w;
            } else {
                if (gc < p.n)      { a0 = row0[0]; }
                if (gc + 1u < p.n) { a1 = row0[1]; }
                if (gc + 2u < p.n) { a2 = row0[2]; }
                if (gc + 3u < p.n) { a3 = row0[3]; }
            }
        }
        if (gk1 < p.k) {
            const float* row1 = b_mat + (unsigned long long)gk1 * p.ldb + gc;
            if (aligned_b && full_c) {
                float4 fv = *reinterpret_cast<const float4*>(row1);
                b0 = fv.x; b1 = fv.y; b2 = fv.z; b3 = fv.w;
            } else {
                if (gc < p.n)      { b0 = row1[0]; }
                if (gc + 1u < p.n) { b1 = row1[1]; }
                if (gc + 2u < p.n) { b2 = row1[2]; }
                if (gc + 3u < p.n) { b3 = row1[3]; }
            }
        }
        *reinterpret_cast<unsigned int*>(&lds_b[c_off][wmma_swiz(c_off, lk0)]) =
            pack_f16_pair((_Float16)a0, (_Float16)b0);
        *reinterpret_cast<unsigned int*>(&lds_b[c_off + 1u][wmma_swiz(c_off + 1u, lk0)]) =
            pack_f16_pair((_Float16)a1, (_Float16)b1);
        *reinterpret_cast<unsigned int*>(&lds_b[c_off + 2u][wmma_swiz(c_off + 2u, lk0)]) =
            pack_f16_pair((_Float16)a2, (_Float16)b2);
        *reinterpret_cast<unsigned int*>(&lds_b[c_off + 3u][wmma_swiz(c_off + 3u, lk0)]) =
            pack_f16_pair((_Float16)a3, (_Float16)b3);
    }
}

__device__ __forceinline__ void load_a_f32_to_bf16(
    const float* a_mat,
    short lds_a[WMMA_BM][WMMA_LDS_STRIDE],
    unsigned int block_row,
    unsigned int kk,
    unsigned int tid,
    WmmaGemmParams p,
    bool aligned_a)
{
    unsigned int r_base = tid >> 3;
    unsigned int k_off = (tid & 7u) << 2;
    unsigned int k_glob = kk + k_off;
    bool full_k = (k_glob + 4u <= p.k);

    #pragma unroll
    for (unsigned int s = 0u; s < 4u; ++s) {
        unsigned int lr = r_base + s * 32u;
        unsigned int gr = block_row + lr;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (gr < p.m) {
            const float* row_ptr = a_mat + (unsigned long long)gr * p.lda + k_glob;
            if (aligned_a && full_k) {
                float4 fv = *reinterpret_cast<const float4*>(row_ptr);
                v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
            } else {
                if (k_glob < p.k)      { v0 = row_ptr[0]; }
                if (k_glob + 1u < p.k) { v1 = row_ptr[1]; }
                if (k_glob + 2u < p.k) { v2 = row_ptr[2]; }
                if (k_glob + 3u < p.k) { v3 = row_ptr[3]; }
            }
        }
        wmma_short4 s4 = {
            f32_to_bf16_rne(v0),
            f32_to_bf16_rne(v1),
            f32_to_bf16_rne(v2),
            f32_to_bf16_rne(v3)
        };
        *reinterpret_cast<wmma_short4*>(&lds_a[lr][wmma_swiz(lr, k_off)]) = s4;
    }
}

__device__ __forceinline__ void load_b_f32_to_bf16(
    const float* b_mat,
    short lds_b[WMMA_BN][WMMA_LDS_STRIDE],
    unsigned int block_col,
    unsigned int kk,
    unsigned int tid,
    WmmaGemmParams p,
    bool aligned_b)
{
    unsigned int k_base = tid >> 5;
    unsigned int c_off = (tid & 31u) << 2;
    unsigned int gc = block_col + c_off;
    bool full_c = (gc + 4u <= p.n);

    #pragma unroll
    for (unsigned int s = 0u; s < 2u; ++s) {
        unsigned int lk0 = (k_base << 1) + (s << 4);
        unsigned int gk0 = kk + lk0;
        unsigned int gk1 = gk0 + 1u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (gk0 < p.k) {
            const float* row0 = b_mat + (unsigned long long)gk0 * p.ldb + gc;
            if (aligned_b && full_c) {
                float4 fv = *reinterpret_cast<const float4*>(row0);
                a0 = fv.x; a1 = fv.y; a2 = fv.z; a3 = fv.w;
            } else {
                if (gc < p.n)      { a0 = row0[0]; }
                if (gc + 1u < p.n) { a1 = row0[1]; }
                if (gc + 2u < p.n) { a2 = row0[2]; }
                if (gc + 3u < p.n) { a3 = row0[3]; }
            }
        }
        if (gk1 < p.k) {
            const float* row1 = b_mat + (unsigned long long)gk1 * p.ldb + gc;
            if (aligned_b && full_c) {
                float4 fv = *reinterpret_cast<const float4*>(row1);
                b0 = fv.x; b1 = fv.y; b2 = fv.z; b3 = fv.w;
            } else {
                if (gc < p.n)      { b0 = row1[0]; }
                if (gc + 1u < p.n) { b1 = row1[1]; }
                if (gc + 2u < p.n) { b2 = row1[2]; }
                if (gc + 3u < p.n) { b3 = row1[3]; }
            }
        }
        *reinterpret_cast<unsigned int*>(&lds_b[c_off][wmma_swiz(c_off, lk0)]) =
            pack_s16_pair(f32_to_bf16_rne(a0), f32_to_bf16_rne(b0));
        *reinterpret_cast<unsigned int*>(&lds_b[c_off + 1u][wmma_swiz(c_off + 1u, lk0)]) =
            pack_s16_pair(f32_to_bf16_rne(a1), f32_to_bf16_rne(b1));
        *reinterpret_cast<unsigned int*>(&lds_b[c_off + 2u][wmma_swiz(c_off + 2u, lk0)]) =
            pack_s16_pair(f32_to_bf16_rne(a2), f32_to_bf16_rne(b2));
        *reinterpret_cast<unsigned int*>(&lds_b[c_off + 3u][wmma_swiz(c_off + 3u, lk0)]) =
            pack_s16_pair(f32_to_bf16_rne(a3), f32_to_bf16_rne(b3));
    }
}

// Software-pipelined native packed 16-bit loaders:
// Split `prefetch_*_u16` (global_load_b128 into VGPRs) from `store_*_u16_lds` (ds_write_b128 /
// paired-K ds_write_b32) so global memory latency overlaps all 16 WMMA instructions per K-tile!
__device__ __forceinline__ uint4 load_u16x8_safe(
    const unsigned short* mat,
    unsigned int row,
    unsigned int col,
    unsigned int max_row,
    unsigned int max_col,
    unsigned int ld,
    bool aligned_row)
{
    if (row < max_row && aligned_row && (col + 8u <= max_col)) {
        return *reinterpret_cast<const uint4*>(mat + (unsigned long long)row * ld + col);
    }
    unsigned short tmp[8];
    #pragma unroll
    for (unsigned int i = 0u; i < 8u; ++i) {
        tmp[i] = (row < max_row && (col + i) < max_col)
            ? mat[(unsigned long long)row * ld + col + i]
            : 0u;
    }
    return *reinterpret_cast<const uint4*>(tmp);
}

__device__ __forceinline__ void prefetch_a_u16(
    const unsigned short* a_mat,
    unsigned int block_row,
    unsigned int kk,
    unsigned int tid,
    WmmaGemmParams p,
    bool aligned_a,
    uint4& ra0,
    uint4& ra1)
{
    unsigned int r_base = tid >> 2;
    unsigned int k_glob = kk + ((tid & 3u) << 3);
    ra0 = load_u16x8_safe(a_mat, block_row + r_base,       k_glob, p.m, p.k, p.lda, aligned_a);
    ra1 = load_u16x8_safe(a_mat, block_row + r_base + 64u, k_glob, p.m, p.k, p.lda, aligned_a);
}

__device__ __forceinline__ void store_a_u16_lds(
    unsigned short lds_a[WMMA_BM][WMMA_LDS_STRIDE],
    unsigned int tid,
    uint4 ra0,
    uint4 ra1)
{
    unsigned int r_base = tid >> 2;
    unsigned int k_off = (tid & 3u) << 3;
    *reinterpret_cast<uint4*>(&lds_a[r_base][wmma_swiz(r_base, k_off)]) = ra0;
    *reinterpret_cast<uint4*>(&lds_a[r_base + 64u][wmma_swiz(r_base + 64u, k_off)]) = ra1;
}

__device__ __forceinline__ void prefetch_b_u16(
    const unsigned short* b_mat,
    unsigned int block_col,
    unsigned int kk,
    unsigned int tid,
    WmmaGemmParams p,
    bool aligned_b,
    uint4& rb0,
    uint4& rb1)
{
    unsigned int lk0 = (tid >> 4) << 1;
    unsigned int gc = block_col + ((tid & 15u) << 3);
    rb0 = load_u16x8_safe(b_mat, kk + lk0,      gc, p.k, p.n, p.ldb, aligned_b);
    rb1 = load_u16x8_safe(b_mat, kk + lk0 + 1u, gc, p.k, p.n, p.ldb, aligned_b);
}

__device__ __forceinline__ void store_b_u16_lds(
    unsigned short lds_b[WMMA_BN][WMMA_LDS_STRIDE],
    unsigned int tid,
    uint4 rb0,
    uint4 rb1)
{
    unsigned int lk0 = (tid >> 4) << 1;
    unsigned int c_off = (tid & 15u) << 3;
    *reinterpret_cast<unsigned int*>(&lds_b[c_off][wmma_swiz(c_off, lk0)]) =
        __byte_perm(rb0.x, rb1.x, 0x5410u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 1u][wmma_swiz(c_off + 1u, lk0)]) =
        __byte_perm(rb0.x, rb1.x, 0x7632u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 2u][wmma_swiz(c_off + 2u, lk0)]) =
        __byte_perm(rb0.y, rb1.y, 0x5410u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 3u][wmma_swiz(c_off + 3u, lk0)]) =
        __byte_perm(rb0.y, rb1.y, 0x7632u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 4u][wmma_swiz(c_off + 4u, lk0)]) =
        __byte_perm(rb0.z, rb1.z, 0x5410u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 5u][wmma_swiz(c_off + 5u, lk0)]) =
        __byte_perm(rb0.z, rb1.z, 0x7632u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 6u][wmma_swiz(c_off + 6u, lk0)]) =
        __byte_perm(rb0.w, rb1.w, 0x5410u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 7u][wmma_swiz(c_off + 7u, lk0)]) =
        __byte_perm(rb0.w, rb1.w, 0x7632u);
}
#endif

// High-throughput RDNA 4 (`gfx12`) MALL-swizzled, XOR-swizzled 32 KiB double-buffered
// 128x128x32 FP16 WMMA GEMM: 8 wave32s (256 threads, 4x2 waves, 2x4 WMMA/wave, 2 WGs/CU).
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_f16_f32(
    const float* __restrict__ a_mat,
    const float* __restrict__ b_mat,
    float* __restrict__ c_mat,
    WmmaGemmParams p)
{
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    __shared__ _Float16 lds_a[2][WMMA_BM][WMMA_LDS_STRIDE];
    __shared__ _Float16 lds_b[2][WMMA_BN][WMMA_LDS_STRIDE];

    unsigned int tid = threadIdx.x; // 0..255
    unsigned int wid = tid >> 5;    // 0..7
    unsigned int lane = tid & 31u;
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4;
    unsigned int k_sub = half_wave * 8u;

    unsigned int wave_m = wid >> 1; // 0..3 -> 32 rows/wave
    unsigned int wave_n = wid & 1u; // 0..1 -> 64 cols/wave
    unsigned int tile_m, tile_n;
    wmma_swizzle_wg(gridDim.x, gridDim.y, tile_m, tile_n);
    unsigned int block_row = tile_m * WMMA_BM;
    unsigned int block_col = tile_n * WMMA_BN;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 3u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 3u) == 0u);
    bool fast_tile = aligned_a && aligned_b
        && (block_row + WMMA_BM <= p.m) && (block_col + WMMA_BN <= p.n)
        && ((p.k & (WMMA_BK - 1u)) == 0u);

    float8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

    if (fast_tile) {
        unsigned int a_r = tid >> 3;
        unsigned int a_k = (tid & 7u) << 2;
        unsigned int b_k = (tid >> 5) << 1;
        unsigned int b_c = (tid & 31u) << 2;

        auto load_ab_fast = [&](unsigned int st, unsigned int kk) {
            #pragma unroll
            for (unsigned int s = 0u; s < 4u; ++s) {
                unsigned int lr = a_r + s * 32u;
                float4 fv = *reinterpret_cast<const float4*>(
                    a_mat + (unsigned long long)(block_row + lr) * p.lda + kk + a_k);
                wmma_half4 h4 = {(_Float16)fv.x, (_Float16)fv.y, (_Float16)fv.z, (_Float16)fv.w};
                *reinterpret_cast<wmma_half4*>(&lds_a[st][lr][wmma_swiz(lr, a_k)]) = h4;
            }
            #pragma unroll
            for (unsigned int s = 0u; s < 2u; ++s) {
                unsigned int lk0 = b_k + (s << 4);
                float4 f0 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0) * p.ldb + block_col + b_c);
                float4 f1 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0 + 1u) * p.ldb + block_col + b_c);
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 0u][wmma_swiz(b_c + 0u, lk0)]) =
                    pack_f16_pair((_Float16)f0.x, (_Float16)f1.x);
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 1u][wmma_swiz(b_c + 1u, lk0)]) =
                    pack_f16_pair((_Float16)f0.y, (_Float16)f1.y);
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 2u][wmma_swiz(b_c + 2u, lk0)]) =
                    pack_f16_pair((_Float16)f0.z, (_Float16)f1.z);
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 3u][wmma_swiz(b_c + 3u, lk0)]) =
                    pack_f16_pair((_Float16)f0.w, (_Float16)f1.w);
            }
        };

        load_ab_fast(0u, 0u);
        __syncthreads();
        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                load_ab_fast(next_stage, next_kk);
            }
            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                half8 fa0 = *reinterpret_cast<const half8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                half8 fa1 = *reinterpret_cast<const half8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    half8 fb = *reinterpret_cast<const half8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }
            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        load_a_f32_to_f16(a_mat, lds_a[0], block_row, 0u, tid, p, aligned_a);
        load_b_f32_to_f16(b_mat, lds_b[0], block_col, 0u, tid, p, aligned_b);
        __syncthreads();

        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                load_a_f32_to_f16(a_mat, lds_a[next_stage], block_row, next_kk, tid, p, aligned_a);
                load_b_f32_to_f16(b_mat, lds_b[next_stage], block_col, next_kk, tid, p, aligned_b);
            }

            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                half8 fa0 = *reinterpret_cast<const half8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                half8 fa1 = *reinterpret_cast<const half8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    half8 fb = *reinterpret_cast<const half8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }

            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    #pragma unroll
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + half_wave * 8u;
        #pragma unroll
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + lane_mod;
            if (out_col < p.n) {
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int out_row = out_row_base + i;
                    if (out_row < p.m) {
                        unsigned long long idx = (unsigned long long)out_row * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc[wm][wn][i], prev);
                    }
                }
            }
        }
    }
#else
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int block_col = blockIdx.x * 128u;
    unsigned int block_row = blockIdx.y * 128u;
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + (lane >> 4) * 8u;
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + (lane & 15u);
            if (out_col < p.n) {
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int r = out_row_base + i;
                    if (r < p.m) {
                        float acc_s = 0.0f;
                        for (unsigned int kk = 0u; kk < p.k; ++kk) {
                            float va = (float)((_Float16)a_mat[(unsigned long long)r * p.lda + kk]);
                            float vb = (float)((_Float16)b_mat[(unsigned long long)kk * p.ldb + out_col]);
                            acc_s = fmaf(va, vb, acc_s);
                        }
                        unsigned long long idx = (unsigned long long)r * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc_s, prev);
                    }
                }
            }
        }
    }
#endif
}

// High-throughput RDNA 4 (`gfx12`) MALL-swizzled LDS-double-buffered 128x128x32 BF16 WMMA GEMM.
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_bf16_f32(
    const float* __restrict__ a_mat,
    const float* __restrict__ b_mat,
    float* __restrict__ c_mat,
    WmmaGemmParams p)
{
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    __shared__ short lds_a[2][WMMA_BM][WMMA_LDS_STRIDE];
    __shared__ short lds_b[2][WMMA_BN][WMMA_LDS_STRIDE];

    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4;
    unsigned int k_sub = half_wave * 8u;

    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int tile_m, tile_n;
    wmma_swizzle_wg(gridDim.x, gridDim.y, tile_m, tile_n);
    unsigned int block_row = tile_m * WMMA_BM;
    unsigned int block_col = tile_n * WMMA_BN;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 3u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 3u) == 0u);
    bool fast_tile = aligned_a && aligned_b
        && (block_row + WMMA_BM <= p.m) && (block_col + WMMA_BN <= p.n)
        && ((p.k & (WMMA_BK - 1u)) == 0u);

    float8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

    if (fast_tile) {
        unsigned int a_r = tid >> 3;
        unsigned int a_k = (tid & 7u) << 2;
        unsigned int b_k = (tid >> 5) << 1;
        unsigned int b_c = (tid & 31u) << 2;

        auto load_ab_fast = [&](unsigned int st, unsigned int kk) {
            #pragma unroll
            for (unsigned int s = 0u; s < 4u; ++s) {
                unsigned int lr = a_r + s * 32u;
                float4 fv = *reinterpret_cast<const float4*>(
                    a_mat + (unsigned long long)(block_row + lr) * p.lda + kk + a_k);
                wmma_short4 s4 = {
                    f32_to_bf16_rne(fv.x), f32_to_bf16_rne(fv.y),
                    f32_to_bf16_rne(fv.z), f32_to_bf16_rne(fv.w)
                };
                *reinterpret_cast<wmma_short4*>(&lds_a[st][lr][wmma_swiz(lr, a_k)]) = s4;
            }
            #pragma unroll
            for (unsigned int s = 0u; s < 2u; ++s) {
                unsigned int lk0 = b_k + (s << 4);
                float4 f0 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0) * p.ldb + block_col + b_c);
                float4 f1 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0 + 1u) * p.ldb + block_col + b_c);
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 0u][wmma_swiz(b_c + 0u, lk0)]) =
                    pack_s16_pair(f32_to_bf16_rne(f0.x), f32_to_bf16_rne(f1.x));
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 1u][wmma_swiz(b_c + 1u, lk0)]) =
                    pack_s16_pair(f32_to_bf16_rne(f0.y), f32_to_bf16_rne(f1.y));
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 2u][wmma_swiz(b_c + 2u, lk0)]) =
                    pack_s16_pair(f32_to_bf16_rne(f0.z), f32_to_bf16_rne(f1.z));
                *reinterpret_cast<unsigned int*>(&lds_b[st][b_c + 3u][wmma_swiz(b_c + 3u, lk0)]) =
                    pack_s16_pair(f32_to_bf16_rne(f0.w), f32_to_bf16_rne(f1.w));
            }
        };

        load_ab_fast(0u, 0u);
        __syncthreads();
        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                load_ab_fast(next_stage, next_kk);
            }
            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                short8 fa0 = *reinterpret_cast<const short8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                short8 fa1 = *reinterpret_cast<const short8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    short8 fb = *reinterpret_cast<const short8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }
            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        load_a_f32_to_bf16(a_mat, lds_a[0], block_row, 0u, tid, p, aligned_a);
        load_b_f32_to_bf16(b_mat, lds_b[0], block_col, 0u, tid, p, aligned_b);
        __syncthreads();

        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                load_a_f32_to_bf16(a_mat, lds_a[next_stage], block_row, next_kk, tid, p, aligned_a);
                load_b_f32_to_bf16(b_mat, lds_b[next_stage], block_col, next_kk, tid, p, aligned_b);
            }

            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                short8 fa0 = *reinterpret_cast<const short8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                short8 fa1 = *reinterpret_cast<const short8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    short8 fb = *reinterpret_cast<const short8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }

            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    #pragma unroll
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + half_wave * 8u;
        #pragma unroll
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + lane_mod;
            if (out_col < p.n) {
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int out_row = out_row_base + i;
                    if (out_row < p.m) {
                        unsigned long long idx = (unsigned long long)out_row * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc[wm][wn][i], prev);
                    }
                }
            }
        }
    }
#else
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int block_col = blockIdx.x * 128u;
    unsigned int block_row = blockIdx.y * 128u;
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + (lane >> 4) * 8u;
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + (lane & 15u);
            if (out_col < p.n) {
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int r = out_row_base + i;
                    if (r < p.m) {
                        float acc_s = 0.0f;
                        for (unsigned int kk = 0u; kk < p.k; ++kk) {
                            float va = bf16_to_f32(f32_to_bf16_rne(a_mat[(unsigned long long)r * p.lda + kk]));
                            float vb = bf16_to_f32(f32_to_bf16_rne(b_mat[(unsigned long long)kk * p.ldb + out_col]));
                            acc_s = fmaf(va, vb, acc_s);
                        }
                        unsigned long long idx = (unsigned long long)r * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc_s, prev);
                    }
                }
            }
        }
    }
#endif
}

// Native packed 16-bit FP16 WMMA GEMM (`u16` IEEE binary16 inputs -> `f32` accumulate)
// with 8-wide MALL tile swizzling, `__byte_perm` B-transpose, and lean streamed `frag_b`.
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_f16_u16_f32(
    const unsigned short* __restrict__ a_mat,
    const unsigned short* __restrict__ b_mat,
    float* __restrict__ c_mat,
    WmmaGemmParams p)
{
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    __shared__ unsigned short lds_a[2][WMMA_BM][WMMA_LDS_STRIDE];
    __shared__ unsigned short lds_b[2][WMMA_BN][WMMA_LDS_STRIDE];

    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4;
    unsigned int k_sub = half_wave * 8u;

    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int tile_m, tile_n;
    wmma_swizzle_wg(gridDim.x, gridDim.y, tile_m, tile_n);
    unsigned int block_row = tile_m * WMMA_BM;
    unsigned int block_col = tile_n * WMMA_BN;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 7u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 7u) == 0u);
    bool fast_tile = aligned_a && aligned_b
        && (block_row + WMMA_BM <= p.m) && (block_col + WMMA_BN <= p.n)
        && ((p.k & (WMMA_BK - 1u)) == 0u);

    float8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

    uint4 ra0, ra1, rb0, rb1;
    if (fast_tile) {
        unsigned int a_r = tid >> 2;
        unsigned int a_k = (tid & 3u) << 3;
        unsigned int b_k = (tid >> 4) << 1;
        unsigned int b_c = (tid & 15u) << 3;
        const unsigned short* a0_base = a_mat + (unsigned long long)(block_row + a_r) * p.lda + a_k;
        const unsigned short* a1_base = a_mat + (unsigned long long)(block_row + a_r + 64u) * p.lda + a_k;
        const unsigned short* b0_base = b_mat + (unsigned long long)b_k * p.ldb + block_col + b_c;
        const unsigned short* b1_base = b_mat + (unsigned long long)(b_k + 1u) * p.ldb + block_col + b_c;

        ra0 = *reinterpret_cast<const uint4*>(a0_base);
        ra1 = *reinterpret_cast<const uint4*>(a1_base);
        rb0 = *reinterpret_cast<const uint4*>(b0_base);
        rb1 = *reinterpret_cast<const uint4*>(b1_base);
        store_a_u16_lds(lds_a[0], tid, ra0, ra1);
        store_b_u16_lds(lds_b[0], tid, rb0, rb1);
        __syncthreads();

        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                ra0 = *reinterpret_cast<const uint4*>(a0_base + next_kk);
                ra1 = *reinterpret_cast<const uint4*>(a1_base + next_kk);
                unsigned long long b_step = (unsigned long long)next_kk * p.ldb;
                rb0 = *reinterpret_cast<const uint4*>(b0_base + b_step);
                rb1 = *reinterpret_cast<const uint4*>(b1_base + b_step);
            }

            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                half8 fa0 = *reinterpret_cast<const half8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                half8 fa1 = *reinterpret_cast<const half8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    half8 fb = *reinterpret_cast<const half8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }

            if (next_kk < p.k) {
                store_a_u16_lds(lds_a[next_stage], tid, ra0, ra1);
                store_b_u16_lds(lds_b[next_stage], tid, rb0, rb1);
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        prefetch_a_u16(a_mat, block_row, 0u, tid, p, aligned_a, ra0, ra1);
        prefetch_b_u16(b_mat, block_col, 0u, tid, p, aligned_b, rb0, rb1);
        store_a_u16_lds(lds_a[0], tid, ra0, ra1);
        store_b_u16_lds(lds_b[0], tid, rb0, rb1);
        __syncthreads();

        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                prefetch_a_u16(a_mat, block_row, next_kk, tid, p, aligned_a, ra0, ra1);
                prefetch_b_u16(b_mat, block_col, next_kk, tid, p, aligned_b, rb0, rb1);
            }

            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                half8 fa0 = *reinterpret_cast<const half8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                half8 fa1 = *reinterpret_cast<const half8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    half8 fb = *reinterpret_cast<const half8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }

            if (next_kk < p.k) {
                store_a_u16_lds(lds_a[next_stage], tid, ra0, ra1);
                store_b_u16_lds(lds_b[next_stage], tid, rb0, rb1);
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    #pragma unroll
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + half_wave * 8u;
        #pragma unroll
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + lane_mod;
            if (out_col < p.n) {
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int out_row = out_row_base + i;
                    if (out_row < p.m) {
                        unsigned long long idx = (unsigned long long)out_row * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc[wm][wn][i], prev);
                    }
                }
            }
        }
    }
#else
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int block_col = blockIdx.x * 128u;
    unsigned int block_row = blockIdx.y * 128u;
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + (lane >> 4) * 8u;
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + (lane & 15u);
            if (out_col < p.n) {
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int r = out_row_base + i;
                    if (r < p.m) {
                        float acc_s = 0.0f;
                        for (unsigned int kk = 0u; kk < p.k; ++kk) {
                            unsigned short ha = a_mat[(unsigned long long)r * p.lda + kk];
                            unsigned short hb = b_mat[(unsigned long long)kk * p.ldb + out_col];
                            float va = (float)(*reinterpret_cast<const _Float16*>(&ha));
                            float vb = (float)(*reinterpret_cast<const _Float16*>(&hb));
                            acc_s = fmaf(va, vb, acc_s);
                        }
                        unsigned long long idx = (unsigned long long)r * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc_s, prev);
                    }
                }
            }
        }
    }
#endif
}

// Native packed 16-bit BF16 WMMA GEMM (`u16` BF16 inputs -> `f32` accumulate)
// with 8-wide MALL tile swizzling, `__byte_perm` B-transpose, and lean streamed `frag_b`.
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_bf16_u16_f32(
    const unsigned short* __restrict__ a_mat,
    const unsigned short* __restrict__ b_mat,
    float* __restrict__ c_mat,
    WmmaGemmParams p)
{
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    __shared__ unsigned short lds_a[2][WMMA_BM][WMMA_LDS_STRIDE];
    __shared__ unsigned short lds_b[2][WMMA_BN][WMMA_LDS_STRIDE];

    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4;
    unsigned int k_sub = half_wave * 8u;

    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int tile_m, tile_n;
    wmma_swizzle_wg(gridDim.x, gridDim.y, tile_m, tile_n);
    unsigned int block_row = tile_m * WMMA_BM;
    unsigned int block_col = tile_n * WMMA_BN;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 7u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 7u) == 0u);
    bool fast_tile = aligned_a && aligned_b
        && (block_row + WMMA_BM <= p.m) && (block_col + WMMA_BN <= p.n)
        && ((p.k & (WMMA_BK - 1u)) == 0u);

    float8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

    uint4 ra0, ra1, rb0, rb1;
    if (fast_tile) {
        unsigned int a_r = tid >> 2;
        unsigned int a_k = (tid & 3u) << 3;
        unsigned int b_k = (tid >> 4) << 1;
        unsigned int b_c = (tid & 15u) << 3;
        const unsigned short* a0_base = a_mat + (unsigned long long)(block_row + a_r) * p.lda + a_k;
        const unsigned short* a1_base = a_mat + (unsigned long long)(block_row + a_r + 64u) * p.lda + a_k;
        const unsigned short* b0_base = b_mat + (unsigned long long)b_k * p.ldb + block_col + b_c;
        const unsigned short* b1_base = b_mat + (unsigned long long)(b_k + 1u) * p.ldb + block_col + b_c;

        ra0 = *reinterpret_cast<const uint4*>(a0_base);
        ra1 = *reinterpret_cast<const uint4*>(a1_base);
        rb0 = *reinterpret_cast<const uint4*>(b0_base);
        rb1 = *reinterpret_cast<const uint4*>(b1_base);
        store_a_u16_lds(lds_a[0], tid, ra0, ra1);
        store_b_u16_lds(lds_b[0], tid, rb0, rb1);
        __syncthreads();

        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                ra0 = *reinterpret_cast<const uint4*>(a0_base + next_kk);
                ra1 = *reinterpret_cast<const uint4*>(a1_base + next_kk);
                unsigned long long b_step = (unsigned long long)next_kk * p.ldb;
                rb0 = *reinterpret_cast<const uint4*>(b0_base + b_step);
                rb1 = *reinterpret_cast<const uint4*>(b1_base + b_step);
            }

            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                short8 fa0 = *reinterpret_cast<const short8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                short8 fa1 = *reinterpret_cast<const short8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    short8 fb = *reinterpret_cast<const short8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }

            if (next_kk < p.k) {
                store_a_u16_lds(lds_a[next_stage], tid, ra0, ra1);
                store_b_u16_lds(lds_b[next_stage], tid, rb0, rb1);
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        prefetch_a_u16(a_mat, block_row, 0u, tid, p, aligned_a, ra0, ra1);
        prefetch_b_u16(b_mat, block_col, 0u, tid, p, aligned_b, rb0, rb1);
        store_a_u16_lds(lds_a[0], tid, ra0, ra1);
        store_b_u16_lds(lds_b[0], tid, rb0, rb1);
        __syncthreads();

        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_BK;
            if (next_kk < p.k) {
                prefetch_a_u16(a_mat, block_row, next_kk, tid, p, aligned_a, ra0, ra1);
                prefetch_b_u16(b_mat, block_col, next_kk, tid, p, aligned_b, rb0, rb1);
            }

            #pragma unroll
            for (unsigned int ks = 0u; ks < WMMA_BK; ks += 16u) {
                unsigned int k_lds = ks + k_sub;
                unsigned int ar0 = wave_m * 32u + lane_mod;
                unsigned int ar1 = ar0 + 16u;
                short8 fa0 = *reinterpret_cast<const short8*>(&lds_a[stage][ar0][wmma_swiz(ar0, k_lds)]);
                short8 fa1 = *reinterpret_cast<const short8*>(&lds_a[stage][ar1][wmma_swiz(ar1, k_lds)]);
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                    short8 fb = *reinterpret_cast<const short8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
                    acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa0, fb, acc[0][wn]);
                    acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa1, fb, acc[1][wn]);
                }
            }

            if (next_kk < p.k) {
                store_a_u16_lds(lds_a[next_stage], tid, ra0, ra1);
                store_b_u16_lds(lds_b[next_stage], tid, rb0, rb1);
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    #pragma unroll
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + half_wave * 8u;
        #pragma unroll
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + lane_mod;
            if (out_col < p.n) {
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int out_row = out_row_base + i;
                    if (out_row < p.m) {
                        unsigned long long idx = (unsigned long long)out_row * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc[wm][wn][i], prev);
                    }
                }
            }
        }
    }
#else
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int block_col = blockIdx.x * 128u;
    unsigned int block_row = blockIdx.y * 128u;
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + (lane >> 4) * 8u;
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + (lane & 15u);
            if (out_col < p.n) {
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int r = out_row_base + i;
                    if (r < p.m) {
                        float acc_s = 0.0f;
                        for (unsigned int kk = 0u; kk < p.k; ++kk) {
                            float va = bf16_to_f32((short)a_mat[(unsigned long long)r * p.lda + kk]);
                            float vb = bf16_to_f32((short)b_mat[(unsigned long long)kk * p.ldb + out_col]);
                            acc_s = fmaf(va, vb, acc_s);
                        }
                        unsigned long long idx = (unsigned long long)r * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc_s, prev);
                    }
                }
            }
        }
    }
#endif
}

// Native RDNA 4 (`gfx12`) OCP FP8 (E4M3FN) 128x128x64 WMMA GEMM (`u8` inputs -> `f32` acc):
// 4 wave32s (128 threads, 2x2 waves, 4x4 WMMA tiles/wave), 32 KiB double-buffered XOR-swizzled
// LDS (2 WGs/CU), 8-wide MALL tile swizzle, 128-bit coalesced A/B loads + `__byte_perm` transpose.
extern "C" __global__ __launch_bounds__(128, 2) void wmma_gemm_fp8_u8_f32(
    const unsigned char* __restrict__ a_mat,
    const unsigned char* __restrict__ b_mat,
    float* __restrict__ c_mat,
    WmmaGemmParams p)
{
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    __shared__ unsigned char lds_a[2][WMMA_BM][WMMA_FP8_LDS_STRIDE];
    __shared__ unsigned char lds_b[2][WMMA_BN][WMMA_FP8_LDS_STRIDE];

    unsigned int tid = threadIdx.x; // 0..127
    unsigned int wid = tid >> 5;    // 0..3
    unsigned int lane = tid & 31u;
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4;
    unsigned int k_sub = half_wave * 8u;

    unsigned int wave_m = wid >> 1; // 0..1 -> 64 rows/wave
    unsigned int wave_n = wid & 1u; // 0..1 -> 64 cols/wave
    unsigned int tile_m, tile_n;
    wmma_swizzle_wg(gridDim.x, gridDim.y, tile_m, tile_n);
    unsigned int block_row = tile_m * WMMA_BM;
    unsigned int block_col = tile_n * WMMA_BN;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 15u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 15u) == 0u);
    bool fast_tile = aligned_a && aligned_b
        && (block_row + WMMA_BM <= p.m) && (block_col + WMMA_BN <= p.n)
        && ((p.k & (WMMA_FP8_BK - 1u)) == 0u);

    unsigned int a_r = tid >> 2;        // 0..31 (4 iters cover BM=128)
    unsigned int a_k = (tid & 3u) << 4; // 0, 16, 32, 48
    unsigned int b_k = (tid >> 3) << 2; // 0, 4, ..., 60 (16 K-quads)
    unsigned int b_c = (tid & 7u) << 4; // 0, 16, ..., 112 (8 N-16s)

    float8 acc[4][4];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

    auto wmma_fp8_tile = [&](unsigned int st) {
        #pragma unroll
        for (unsigned int ks = 0u; ks < WMMA_FP8_BK; ks += 16u) {
            unsigned int k_lds = ks + k_sub;
            wmma_int2 fa[4];
            #pragma unroll
            for (unsigned int wm = 0u; wm < 4u; ++wm) {
                unsigned int ar = wave_m * 64u + wm * 16u + lane_mod;
                fa[wm] = *reinterpret_cast<const wmma_int2*>(&lds_a[st][ar][wmma_swiz_fp8(ar, k_lds)]);
            }
            #pragma unroll
            for (unsigned int wn = 0u; wn < 4u; ++wn) {
                unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                wmma_int2 fb = *reinterpret_cast<const wmma_int2*>(&lds_b[st][bc][wmma_swiz_fp8(bc, k_lds)]);
                #pragma unroll
                for (unsigned int wm = 0u; wm < 4u; ++wm) {
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        fa[wm], fb, acc[wm][wn]);
                }
            }
        }
    };

    if (fast_tile) {
        auto load_ab_fast = [&](unsigned int st, unsigned int kk) {
            #pragma unroll
            for (unsigned int s = 0u; s < 4u; ++s) {
                unsigned int lr = a_r + s * 32u;
                *reinterpret_cast<uint4*>(&lds_a[st][lr][wmma_swiz_fp8(lr, a_k)]) =
                    *reinterpret_cast<const uint4*>(
                        a_mat + (unsigned long long)(block_row + lr) * p.lda + kk + a_k);
            }
            uint4 b0 = *reinterpret_cast<const uint4*>(
                b_mat + (unsigned long long)(kk + b_k + 0u) * p.ldb + block_col + b_c);
            uint4 b1 = *reinterpret_cast<const uint4*>(
                b_mat + (unsigned long long)(kk + b_k + 1u) * p.ldb + block_col + b_c);
            uint4 b2 = *reinterpret_cast<const uint4*>(
                b_mat + (unsigned long long)(kk + b_k + 2u) * p.ldb + block_col + b_c);
            uint4 b3 = *reinterpret_cast<const uint4*>(
                b_mat + (unsigned long long)(kk + b_k + 3u) * p.ldb + block_col + b_c);
            store_fp8_b_4x4(lds_b[st], b_c + 0u,  b_k, b0.x, b1.x, b2.x, b3.x);
            store_fp8_b_4x4(lds_b[st], b_c + 4u,  b_k, b0.y, b1.y, b2.y, b3.y);
            store_fp8_b_4x4(lds_b[st], b_c + 8u,  b_k, b0.z, b1.z, b2.z, b3.z);
            store_fp8_b_4x4(lds_b[st], b_c + 12u, b_k, b0.w, b1.w, b2.w, b3.w);
        };

        load_ab_fast(0u, 0u);
        __syncthreads();
        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_FP8_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_FP8_BK;
            if (next_kk < p.k) {
                load_ab_fast(next_stage, next_kk);
            }
            wmma_fp8_tile(stage);
            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        auto load_ab = [&](unsigned int st, unsigned int kk) {
            #pragma unroll
            for (unsigned int s = 0u; s < 4u; ++s) {
                unsigned int lr = a_r + s * 32u;
                *reinterpret_cast<uint4*>(&lds_a[st][lr][wmma_swiz_fp8(lr, a_k)]) =
                    load_u8x16_safe(a_mat, block_row + lr, kk + a_k, p.m, p.k, p.lda, aligned_a);
            }
            uint4 b0 = load_u8x16_safe(b_mat, kk + b_k + 0u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
            uint4 b1 = load_u8x16_safe(b_mat, kk + b_k + 1u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
            uint4 b2 = load_u8x16_safe(b_mat, kk + b_k + 2u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
            uint4 b3 = load_u8x16_safe(b_mat, kk + b_k + 3u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
            store_fp8_b_4x4(lds_b[st], b_c + 0u,  b_k, b0.x, b1.x, b2.x, b3.x);
            store_fp8_b_4x4(lds_b[st], b_c + 4u,  b_k, b0.y, b1.y, b2.y, b3.y);
            store_fp8_b_4x4(lds_b[st], b_c + 8u,  b_k, b0.z, b1.z, b2.z, b3.z);
            store_fp8_b_4x4(lds_b[st], b_c + 12u, b_k, b0.w, b1.w, b2.w, b3.w);
        };

        load_ab(0u, 0u);
        __syncthreads();
        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_FP8_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_FP8_BK;
            if (next_kk < p.k) {
                load_ab(next_stage, next_kk);
            }
            wmma_fp8_tile(stage);
            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    #pragma unroll
    for (unsigned int wm = 0u; wm < 4u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 64u + wm * 16u + half_wave * 8u;
        #pragma unroll
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + lane_mod;
            if (out_col < p.n) {
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int out_row = out_row_base + i;
                    if (out_row < p.m) {
                        unsigned long long idx = (unsigned long long)out_row * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc[wm][wn][i], prev);
                    }
                }
            }
        }
    }
#else
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int block_col = blockIdx.x * 128u;
    unsigned int block_row = blockIdx.y * 128u;
    for (unsigned int wm = 0u; wm < 4u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 64u + wm * 16u + (lane >> 4) * 8u;
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + (lane & 15u);
            if (out_col < p.n) {
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int r = out_row_base + i;
                    if (r < p.m) {
                        float acc_s = 0.0f;
                        for (unsigned int kk = 0u; kk < p.k; ++kk) {
                            float va = fp8_e4m3_to_f32(a_mat[(unsigned long long)r * p.lda + kk]);
                            float vb = fp8_e4m3_to_f32(b_mat[(unsigned long long)kk * p.ldb + out_col]);
                            acc_s = fmaf(va, vb, acc_s);
                        }
                        unsigned long long idx = (unsigned long long)r * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc_s, prev);
                    }
                }
            }
        }
    }
#endif
}

// High-throughput RDNA 4 (`gfx12`) OCP FP8 (E4M3FN) 128x128x64 WMMA GEMM (`f32` inputs -> `f32` acc):
// 8 wave32s (256 threads, 4x2 waves, 2x4 WMMA/wave = 64 acc VGPRs -> 0 VGPR spills, 2 WGs/CU),
// quantizing `f32 -> E4M3FN` on the fly via hardware `v_cvt_pk_fp8_f32` (saturating finite
// overflow to `±448.0`) inside the 32 KiB double-buffered XOR-swizzled LDS pipeline.
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_fp8_f32(
    const float* __restrict__ a_mat,
    const float* __restrict__ b_mat,
    float* __restrict__ c_mat,
    WmmaGemmParams p)
{
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    __shared__ unsigned char lds_a[2][WMMA_BM][WMMA_FP8_LDS_STRIDE];
    __shared__ unsigned char lds_b[2][WMMA_BN][WMMA_FP8_LDS_STRIDE];

    unsigned int tid = threadIdx.x; // 0..255
    unsigned int wid = tid >> 5;    // 0..7
    unsigned int lane = tid & 31u;
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4;
    unsigned int k_sub = half_wave * 8u;

    unsigned int wave_m = wid >> 1; // 0..3 -> 32 rows/wave
    unsigned int wave_n = wid & 1u; // 0..1 -> 64 cols/wave
    unsigned int tile_m, tile_n;
    wmma_swizzle_wg(gridDim.x, gridDim.y, tile_m, tile_n);
    unsigned int block_row = tile_m * WMMA_BM;
    unsigned int block_col = tile_n * WMMA_BN;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 3u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 3u) == 0u);
    bool fast_tile = aligned_a && aligned_b
        && (block_row + WMMA_BM <= p.m) && (block_col + WMMA_BN <= p.n)
        && ((p.k & (WMMA_FP8_BK - 1u)) == 0u);

    // A: 128 rows x 16 float4-cols = 2048 float4s -> 256 threads x 8 iters (16 rows/iter)
    unsigned int a_r = tid >> 4;        // 0..15
    unsigned int a_k = (tid & 15u) << 2;// 0, 4, ..., 60
    // B: 16 K-quads x 32 float4-cols = 512 K-quad-float4s -> 256 threads x 2 iters (8 K-quads/iter)
    unsigned int b_k = (tid >> 5) << 2; // 0, 4, ..., 28
    unsigned int b_c = (tid & 31u) << 2;// 0, 4, ..., 124

    float8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

    auto wmma_fp8_tile = [&](unsigned int st) {
        #pragma unroll
        for (unsigned int ks = 0u; ks < WMMA_FP8_BK; ks += 16u) {
            unsigned int k_lds = ks + k_sub;
            unsigned int ar0 = wave_m * 32u + lane_mod;
            unsigned int ar1 = ar0 + 16u;
            wmma_int2 fa0 = *reinterpret_cast<const wmma_int2*>(&lds_a[st][ar0][wmma_swiz_fp8(ar0, k_lds)]);
            wmma_int2 fa1 = *reinterpret_cast<const wmma_int2*>(&lds_a[st][ar1][wmma_swiz_fp8(ar1, k_lds)]);
            #pragma unroll
            for (unsigned int wn = 0u; wn < 4u; ++wn) {
                unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                wmma_int2 fb = *reinterpret_cast<const wmma_int2*>(&lds_b[st][bc][wmma_swiz_fp8(bc, k_lds)]);
                acc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb, acc[0][wn]);
                acc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb, acc[1][wn]);
            }
        }
    };

    if (fast_tile) {
        auto load_ab_fast = [&](unsigned int st, unsigned int kk) {
            #pragma unroll
            for (unsigned int s = 0u; s < 8u; ++s) {
                unsigned int lr = a_r + s * 16u;
                float4 fv = *reinterpret_cast<const float4*>(
                    a_mat + (unsigned long long)(block_row + lr) * p.lda + kk + a_k);
                *reinterpret_cast<unsigned int*>(&lds_a[st][lr][wmma_swiz_fp8(lr, a_k)]) =
                    f32x4_to_fp8_u32_gfx12(fv.x, fv.y, fv.z, fv.w);
            }
            #pragma unroll
            for (unsigned int s = 0u; s < 2u; ++s) {
                unsigned int lk0 = b_k + s * 32u;
                float4 f0 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0 + 0u) * p.ldb + block_col + b_c);
                float4 f1 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0 + 1u) * p.ldb + block_col + b_c);
                float4 f2 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0 + 2u) * p.ldb + block_col + b_c);
                float4 f3 = *reinterpret_cast<const float4*>(
                    b_mat + (unsigned long long)(kk + lk0 + 3u) * p.ldb + block_col + b_c);
                unsigned int r0 = f32x4_to_fp8_u32_gfx12(f0.x, f0.y, f0.z, f0.w);
                unsigned int r1 = f32x4_to_fp8_u32_gfx12(f1.x, f1.y, f1.z, f1.w);
                unsigned int r2 = f32x4_to_fp8_u32_gfx12(f2.x, f2.y, f2.z, f2.w);
                unsigned int r3 = f32x4_to_fp8_u32_gfx12(f3.x, f3.y, f3.z, f3.w);
                store_fp8_b_4x4(lds_b[st], b_c, lk0, r0, r1, r2, r3);
            }
        };

        load_ab_fast(0u, 0u);
        __syncthreads();
        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_FP8_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_FP8_BK;
            if (next_kk < p.k) {
                load_ab_fast(next_stage, next_kk);
            }
            wmma_fp8_tile(stage);
            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        auto load_ab = [&](unsigned int st, unsigned int kk) {
            #pragma unroll
            for (unsigned int s = 0u; s < 8u; ++s) {
                unsigned int lr = a_r + s * 16u;
                unsigned int packed = load_f32x4_as_fp8_safe(
                    a_mat, block_row + lr, kk + a_k, p.m, p.k, p.lda, aligned_a);
                *reinterpret_cast<unsigned int*>(&lds_a[st][lr][wmma_swiz_fp8(lr, a_k)]) = packed;
            }
            #pragma unroll
            for (unsigned int s = 0u; s < 2u; ++s) {
                unsigned int lk0 = b_k + s * 32u;
                unsigned int r0 = load_f32x4_as_fp8_safe(b_mat, kk + lk0 + 0u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
                unsigned int r1 = load_f32x4_as_fp8_safe(b_mat, kk + lk0 + 1u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
                unsigned int r2 = load_f32x4_as_fp8_safe(b_mat, kk + lk0 + 2u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
                unsigned int r3 = load_f32x4_as_fp8_safe(b_mat, kk + lk0 + 3u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
                store_fp8_b_4x4(lds_b[st], b_c, lk0, r0, r1, r2, r3);
            }
        };

        load_ab(0u, 0u);
        __syncthreads();
        unsigned int stage = 0u;
        for (unsigned int kk = 0u; kk < p.k; kk += WMMA_FP8_BK) {
            unsigned int next_stage = stage ^ 1u;
            unsigned int next_kk = kk + WMMA_FP8_BK;
            if (next_kk < p.k) {
                load_ab(next_stage, next_kk);
            }
            wmma_fp8_tile(stage);
            if (next_kk < p.k) {
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    #pragma unroll
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + half_wave * 8u;
        #pragma unroll
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + lane_mod;
            if (out_col < p.n) {
                #pragma unroll
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int out_row = out_row_base + i;
                    if (out_row < p.m) {
                        unsigned long long idx = (unsigned long long)out_row * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc[wm][wn][i], prev);
                    }
                }
            }
        }
    }
#else
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wave_m = wid >> 1;
    unsigned int wave_n = wid & 1u;
    unsigned int block_col = blockIdx.x * 128u;
    unsigned int block_row = blockIdx.y * 128u;
    for (unsigned int wm = 0u; wm < 2u; ++wm) {
        unsigned int out_row_base = block_row + wave_m * 32u + wm * 16u + (lane >> 4) * 8u;
        for (unsigned int wn = 0u; wn < 4u; ++wn) {
            unsigned int out_col = block_col + wave_n * 64u + wn * 16u + (lane & 15u);
            if (out_col < p.n) {
                for (unsigned int i = 0u; i < 8u; ++i) {
                    unsigned int r = out_row_base + i;
                    if (r < p.m) {
                        float acc_s = 0.0f;
                        for (unsigned int kk = 0u; kk < p.k; ++kk) {
                            float va = fp8_e4m3_to_f32(f32_to_fp8_e4m3_rne(a_mat[(unsigned long long)r * p.lda + kk]));
                            float vb = fp8_e4m3_to_f32(f32_to_fp8_e4m3_rne(b_mat[(unsigned long long)kk * p.ldb + out_col]));
                            acc_s = fmaf(va, vb, acc_s);
                        }
                        unsigned long long idx = (unsigned long long)r * p.ldc + out_col;
                        float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                        c_mat[idx] = fmaf(p.alpha, acc_s, prev);
                    }
                }
            }
        }
    }
#endif
}

// Fast GPU conversion kernel `f32 -> u16` (FP16 / BF16) and `f32 -> u8` (OCP FP8 E4M3FN).
extern "C" __global__ __launch_bounds__(256) void pack_f32_to_f16_u16(
    const float* src,
    unsigned short* dst,
    unsigned int len)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= len) { return; }
    _Float16 h = (_Float16)src[gid];
    dst[gid] = *reinterpret_cast<const unsigned short*>(&h);
}

extern "C" __global__ __launch_bounds__(256) void pack_f32_to_bf16_u16(
    const float* src,
    unsigned short* dst,
    unsigned int len)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= len) { return; }
    dst[gid] = (unsigned short)f32_to_bf16_rne(src[gid]);
}

extern "C" __global__ __launch_bounds__(256) void pack_f32_to_fp8_u8(
    const float* src,
    unsigned char* dst,
    unsigned int len)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= len) { return; }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    float v = src[gid];
    float c = isfinite(v) ? fminf(fmaxf(v, -448.0f), 448.0f) : v;
    unsigned int pk = __builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0u, false);
    dst[gid] = (unsigned char)(pk & 0xffu);
#else
    dst[gid] = f32_to_fp8_e4m3_rne(src[gid]);
#endif
}

// 2D strided panel conversion kernels `f32 -> packed u16/u8` (FP16 / BF16 / FP8 E4M3FN) with
// 16-byte aligned `dst_ld` so `L21` and `U12` are converted ONCE per panel and consumed via
// `uint4` loads in `wmma_gemm_{f16_u16,bf16_u16,fp8_u8}_f32` across every trailing Schur tile.
extern "C" __global__ __launch_bounds__(256) void pack_panel_f32_to_f16_u16(
    const float* src,
    unsigned short* dst,
    const unsigned int* ok_flag,
    PackPanelParams p)
{
    if (ok_flag[0] == 0u) { return; }
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.rows * p.dst_ld;
    if (gid >= total) { return; }

    unsigned int r = gid / p.dst_ld;
    unsigned int c = gid - r * p.dst_ld;
    unsigned short bits = 0u;
    if (c < p.cols) {
        _Float16 h = (_Float16)src[(unsigned long long)r * p.src_ld + c];
        bits = *reinterpret_cast<const unsigned short*>(&h);
    }
    dst[(unsigned long long)r * p.dst_ld + c] = bits;
}

extern "C" __global__ __launch_bounds__(256) void pack_panel_f32_to_bf16_u16(
    const float* src,
    unsigned short* dst,
    const unsigned int* ok_flag,
    PackPanelParams p)
{
    if (ok_flag[0] == 0u) { return; }
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.rows * p.dst_ld;
    if (gid >= total) { return; }

    unsigned int r = gid / p.dst_ld;
    unsigned int c = gid - r * p.dst_ld;
    unsigned short bits = 0u;
    if (c < p.cols) {
        bits = (unsigned short)f32_to_bf16_rne(src[(unsigned long long)r * p.src_ld + c]);
    }
    dst[(unsigned long long)r * p.dst_ld + c] = bits;
}

extern "C" __global__ __launch_bounds__(256) void pack_panel_f32_to_fp8_u8(
    const float* src,
    unsigned char* dst,
    const unsigned int* ok_flag,
    PackPanelParams p)
{
    if (ok_flag[0] == 0u) { return; }
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.rows * p.dst_ld;
    if (gid >= total) { return; }

    unsigned int r = gid / p.dst_ld;
    unsigned int c = gid - r * p.dst_ld;
    unsigned char bits = 0u;
    if (c < p.cols) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        float v = src[(unsigned long long)r * p.src_ld + c];
        float cl = isfinite(v) ? fminf(fmaxf(v, -448.0f), 448.0f) : v;
        unsigned int pk = __builtin_amdgcn_cvt_pk_fp8_f32(cl, 0.0f, 0u, false);
        bits = (unsigned char)(pk & 0xffu);
#else
        bits = f32_to_fp8_e4m3_rne(src[(unsigned long long)r * p.src_ld + c]);
#endif
    }
    dst[(unsigned long long)r * p.dst_ld + c] = bits;
}

// Initialize pivot array `piv[i] = i` and `ok_flag[0] = 1` on GPU.
extern "C" __global__ void lu_init_piv_f32(
    unsigned int* piv_global,
    unsigned int* ok_flag,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) { piv_global[gid] = gid; }
    if (gid == 0u) { ok_flag[0] = 1u; }
}

// 1-workgroup (256-thread = 8 wave32s) on-GPU skinny panel LU factorization with wave32
// warp-shuffle partial pivoting, optional safe diagonal perturbation read from device `cfg`
// (so `HipGraphExec` plans stay invariant across matrix scales), and coalesced 2D trailing updates.
extern "C" __global__ __launch_bounds__(256) void lu_factor_panel_f32(
    float* a_mat,
    unsigned int* swaps_out,
    unsigned int* piv_global,
    unsigned int* ok_flag,
    const LuPanelCfg* cfg_ptr,
    LuPanelParams p)
{
    __shared__ float s_max[8];
    __shared__ unsigned int s_idx[8];
    __shared__ float s_piv_row[128];
    __shared__ unsigned int s_piv_r;
    __shared__ float s_inv_piv;
    __shared__ unsigned int s_fail;

    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    if (tid == 0u) { s_fail = (ok_flag[0] == 0u) ? 1u : 0u; }
    __syncthreads();
    if (s_fail != 0u) { return; }

    LuPanelCfg cfg = cfg_ptr[0];
    unsigned int n = p.n;
    unsigned int k0 = p.k0;
    unsigned int kb = p.kb;

    for (unsigned int j = 0u; j < kb; ++j) {
        unsigned int col = k0 + j;
        float best_v = -1.0f;
        unsigned int best_r = col;
        for (unsigned int r = col + tid; r < n; r += 256u) {
            float v = fabsf(a_mat[(unsigned long long)r * n + col]);
            if (!isfinite(v)) {
                best_v = v;
                best_r = r;
                break;
            }
            if (v > best_v) {
                best_v = v;
                best_r = r;
            }
        }

        // Wave32 register-only max-index reduction (0 LDS, 0 barriers within each 32-lane group).
        #pragma unroll
        for (unsigned int off = 16u; off > 0u; off >>= 1) {
            float other_v = __shfl_down(best_v, off, 32);
            unsigned int other_r = __shfl_down(best_r, off, 32);
            if (!isfinite(best_v)) {
                // Keep non-finite error sentinel.
            } else if (!isfinite(other_v)
                || other_v > best_v
                || (other_v == best_v && other_r < best_r)) {
                best_v = other_v;
                best_r = other_r;
            }
        }
        if (lane == 0u) {
            s_max[wid] = best_v;
            s_idx[wid] = best_r;
        }
        __syncthreads();

        if (tid == 0u) {
            float mv = s_max[0];
            unsigned int pr = s_idx[0];
            #pragma unroll
            for (unsigned int w = 1u; w < 8u; ++w) {
                float ov = s_max[w];
                unsigned int orow = s_idx[w];
                if (!isfinite(mv)) {
                    // Keep non-finite error sentinel.
                } else if (!isfinite(ov)
                    || ov > mv
                    || (ov == mv && orow < pr)) {
                    mv = ov;
                    pr = orow;
                }
            }
            if (!isfinite(mv) || mv == 0.0f) {
                // Truly singular zero column or non-finite entry.
                ok_flag[0] = 0u;
                s_fail = 1u;
            } else {
                float piv_val = a_mat[(unsigned long long)pr * n + col];
                if (mv < cfg.tiny_piv) {
                    if (cfg.allow_pivot_perturbation != 0u && cfg.tiny_pert > 0.0f) {
                        piv_val = copysignf(cfg.tiny_pert, piv_val);
                        a_mat[(unsigned long long)pr * n + col] = piv_val;
                    } else {
                        ok_flag[0] = 0u;
                        s_fail = 1u;
                    }
                }
                if (s_fail == 0u) {
                    float inv_p = 1.0f / piv_val;
                    if (!isfinite(inv_p) || inv_p == 0.0f) {
                        ok_flag[0] = 0u;
                        s_fail = 1u;
                    } else {
                        s_piv_r = pr;
                        swaps_out[j] = pr;
                        if (pr != col) {
                            unsigned int tp = piv_global[col];
                            piv_global[col] = piv_global[pr];
                            piv_global[pr] = tp;
                        }
                        s_inv_piv = inv_p;
                    }
                }
            }
        }
        __syncthreads();
        if (s_fail != 0u) { return; }

        unsigned int pr = s_piv_r;
        if (pr != col) {
            for (unsigned int c = tid; c < kb; c += 256u) {
                unsigned long long ia = (unsigned long long)col * n + (k0 + c);
                unsigned long long ib = (unsigned long long)pr * n + (k0 + c);
                float va = a_mat[ia];
                float vb = a_mat[ib];
                a_mat[ia] = vb;
                a_mat[ib] = va;
                s_piv_row[c] = vb;
            }
        } else {
            for (unsigned int c = tid; c < kb; c += 256u) {
                s_piv_row[c] = a_mat[(unsigned long long)col * n + (k0 + c)];
            }
        }
        __syncthreads();

        float inv_p = s_inv_piv;
        unsigned int rem_cols = kb - (j + 1u);
        if (rem_cols > 16u) {
            // 1 wave32 per row (8 rows concurrently): 100% coalesced 32-lane row transactions.
            for (unsigned int r = col + 1u + wid; r < n; r += 8u) {
                unsigned long long row_off = (unsigned long long)r * n + k0;
                float mult = 0.0f;
                if (lane == 0u) {
                    mult = a_mat[row_off + j] * inv_p;
                    a_mat[row_off + j] = mult;
                }
                mult = __shfl(mult, 0, 32);
                for (unsigned int c = j + 1u + lane; c < kb; c += 32u) {
                    a_mat[row_off + c] = fmaf(-mult, s_piv_row[c], a_mat[row_off + c]);
                }
            }
        } else if (rem_cols > 0u) {
            // 16 lanes per row (16 rows concurrently): uniform-EXEC wave shuffle + coalesced stores.
            unsigned int half_id = tid >> 4;
            unsigned int sub_lane = tid & 15u;
            int src_lane = (int)(lane & 16u);
            for (unsigned int r_base = col + 1u; r_base < n; r_base += 16u) {
                unsigned int r = r_base + half_id;
                unsigned long long row_off = (unsigned long long)r * n + k0;
                float mult = 0.0f;
                if (r < n && sub_lane == 0u) {
                    mult = a_mat[row_off + j] * inv_p;
                    a_mat[row_off + j] = mult;
                }
                mult = __shfl(mult, src_lane, 32);
                unsigned int c = j + 1u + sub_lane;
                if (r < n && c < kb) {
                    a_mat[row_off + c] = fmaf(-mult, s_piv_row[c], a_mat[row_off + c]);
                }
            }
        } else {
            for (unsigned int r = col + 1u + tid; r < n; r += 256u) {
                unsigned long long idx = (unsigned long long)r * n + col;
                a_mat[idx] *= inv_p;
            }
        }
        __syncthreads();
    }
}

// GPU-resident blocked LU helpers: eliminate per-panel O(N^2) host/GPU A22 transfers!
extern "C" __global__ void lu_apply_swaps_f32(
    float* a_mat,
    const unsigned int* swaps,
    const unsigned int* ok_flag,
    LuPanelParams p)
{
    if (ok_flag[0] == 0u) { return; }
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.n) { return; }
    unsigned int k1 = p.k0 + p.kb;
    if (c >= p.k0 && c < k1) { return; }
    for (unsigned int j = 0u; j < p.kb; ++j) {
        unsigned int cur = p.k0 + j;
        unsigned int piv = swaps[j];
        if (piv != cur) {
            unsigned long long idx_a = (unsigned long long)cur * p.n + c;
            unsigned long long idx_b = (unsigned long long)piv * p.n + c;
            float tmp = a_mat[idx_a];
            a_mat[idx_a] = a_mat[idx_b];
            a_mat[idx_b] = tmp;
        }
    }
}

// Unit-lower triangular panel solve `L11 * U12 = U12` with BOTH packed strictly-lower `L11`
// (`kb * (kb - 1) / 2` floats, hardware wave32 broadcast) AND the workgroup's `U12` tile
// (`kb * blockDim.x` floats, 0 bank conflicts across lanes 0..31) staged in dynamic LDS,
// cutting global `U12` reads by 32x-64x for all `kb <= 128` with 0 VGPR spills.
extern "C" __global__ void lu_trsm_u12_f32(
    float* a_mat,
    const unsigned int* ok_flag,
    LuPanelParams p)
{
    extern __shared__ float smem[];
    if (ok_flag[0] == 0u || p.kb <= 1u) { return; }

    unsigned int kb = p.kb;
    unsigned int k1 = p.k0 + kb;
    unsigned int col = k1 + blockIdx.x * blockDim.x + threadIdx.x;

    if (kb <= 128u) {
        unsigned int l11_len = (kb * (kb - 1u)) >> 1;
        float* s_l11 = smem;
        float* s_u12 = smem + l11_len;
        unsigned int total = kb * kb;
        for (unsigned int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            unsigned int r = idx / kb;
            unsigned int j = idx - r * kb;
            if (j < r) {
                unsigned int row_off = (r * (r - 1u)) >> 1;
                s_l11[row_off + j] = a_mat[(unsigned long long)(p.k0 + r) * p.n + (p.k0 + j)];
            }
        }
        __syncthreads();
        if (col >= p.n) { return; }
        unsigned int tx = threadIdx.x;
        unsigned int bdim = blockDim.x;
        s_u12[tx] = a_mat[(unsigned long long)p.k0 * p.n + col];
        for (unsigned int r = 1u; r < kb; ++r) {
            unsigned int row_off = (r * (r - 1u)) >> 1;
            unsigned long long dst_idx = (unsigned long long)(p.k0 + r) * p.n + col;
            float s = a_mat[dst_idx];
            for (unsigned int j = 0u; j < r; ++j) {
                s = fmaf(-s_l11[row_off + j], s_u12[j * bdim + tx], s);
            }
            s_u12[r * bdim + tx] = s;
            a_mat[dst_idx] = s;
        }
        return;
    }

    if (col >= p.n) { return; }
    for (unsigned int r = 1u; r < kb; ++r) {
        unsigned long long dst_idx = (unsigned long long)(p.k0 + r) * p.n + col;
        float s = a_mat[dst_idx];
        unsigned long long l_row = (unsigned long long)(p.k0 + r) * p.n + p.k0;
        for (unsigned int j = 0u; j < r; ++j) {
            s = fmaf(-a_mat[l_row + j], a_mat[(unsigned long long)(p.k0 + j) * p.n + col], s);
        }
        a_mat[dst_idx] = s;
    }
}
"#;

struct WmmaPipelines {
    gemm_f16: Arc<HipPipeline>,
    gemm_bf16: Arc<HipPipeline>,
    gemm_fp8: Arc<HipPipeline>,
    gemm_f16_u16: Arc<HipPipeline>,
    gemm_bf16_u16: Arc<HipPipeline>,
    gemm_fp8_u8: Arc<HipPipeline>,
    pack_f16: Arc<HipPipeline>,
    pack_bf16: Arc<HipPipeline>,
    pack_fp8: Arc<HipPipeline>,
    pack_panel_f16: Arc<HipPipeline>,
    pack_panel_bf16: Arc<HipPipeline>,
    pack_panel_fp8: Arc<HipPipeline>,
    lu_init_piv: Arc<HipPipeline>,
    lu_factor_panel: Arc<HipPipeline>,
    lu_apply_swaps: Arc<HipPipeline>,
    lu_trsm_u12: Arc<HipPipeline>,
}

static WMMA_PIPES: OnceLock<Result<WmmaPipelines, HipError>> = OnceLock::new();

fn wmma_pipelines(ctx: &HipContext) -> Result<&'static WmmaPipelines, HipError> {
    let res = WMMA_PIPES.get_or_init(|| {
        let mut it = ctx
            .compile_module_kernels(
                "gemmstone_hip_wmma_gemm_v10",
                WMMA_GEMM_HIP,
                &[
                    "wmma_gemm_f16_f32",
                    "wmma_gemm_bf16_f32",
                    "wmma_gemm_fp8_f32",
                    "wmma_gemm_f16_u16_f32",
                    "wmma_gemm_bf16_u16_f32",
                    "wmma_gemm_fp8_u8_f32",
                    "pack_f32_to_f16_u16",
                    "pack_f32_to_bf16_u16",
                    "pack_f32_to_fp8_u8",
                    "pack_panel_f32_to_f16_u16",
                    "pack_panel_f32_to_bf16_u16",
                    "pack_panel_f32_to_fp8_u8",
                    "lu_init_piv_f32",
                    "lu_factor_panel_f32",
                    "lu_apply_swaps_f32",
                    "lu_trsm_u12_f32",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        Ok(WmmaPipelines {
            gemm_f16: it.next().expect("wmma_gemm_f16_f32"),
            gemm_bf16: it.next().expect("wmma_gemm_bf16_f32"),
            gemm_fp8: it.next().expect("wmma_gemm_fp8_f32"),
            gemm_f16_u16: it.next().expect("wmma_gemm_f16_u16_f32"),
            gemm_bf16_u16: it.next().expect("wmma_gemm_bf16_u16_f32"),
            gemm_fp8_u8: it.next().expect("wmma_gemm_fp8_u8_f32"),
            pack_f16: it.next().expect("pack_f32_to_f16_u16"),
            pack_bf16: it.next().expect("pack_f32_to_bf16_u16"),
            pack_fp8: it.next().expect("pack_f32_to_fp8_u8"),
            pack_panel_f16: it.next().expect("pack_panel_f32_to_f16_u16"),
            pack_panel_bf16: it.next().expect("pack_panel_f32_to_bf16_u16"),
            pack_panel_fp8: it.next().expect("pack_panel_f32_to_fp8_u8"),
            lu_init_piv: it.next().expect("lu_init_piv_f32"),
            lu_factor_panel: it.next().expect("lu_factor_panel_f32"),
            lu_apply_swaps: it.next().expect("lu_apply_swaps_f32"),
            lu_trsm_u12: it.next().expect("lu_trsm_u12_f32"),
        })
    });
    res.as_ref().map_err(Clone::clone)
}

/// Direct RDNA 4 (`gfx12`) `FP16`/`BF16`/`FP8` (`E4M3FN`) MALL-swizzled LDS-double-buffered
/// register-blocked WMMA `C = alpha * A * B + beta * C` (`FP32` accumulate) helper for row-major matrices.
pub struct HipWmmaGemm;

impl HipWmmaGemm {
    /// Convert a device-resident `f32` buffer (`len` elements) into a packed 16-bit `FP16` or
    /// `BF16` (`u16`) device buffer on `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`] (including if called with
    /// [`HipWmmaPrecision::Fp8E4m3`]; use [`Self::pack_f32_to_fp8_buffer`] instead), or
    /// [`HipError::ExecutionFailed`].
    pub fn pack_f32_buffer(
        flight: &HipFlight,
        src_f32: &HipBuffer,
        dst_u16: &mut HipBuffer,
        len: usize,
        precision: HipWmmaPrecision,
    ) -> Result<(), HipError> {
        if len == 0 {
            return Ok(());
        }
        if src_f32.logical_bytes() < len * 4 || dst_u16.logical_bytes() < len * 2 {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::pack_f32_buffer buffer too small".into(),
            });
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let pipe = match precision {
            HipWmmaPrecision::Fp16 => &pipes.pack_f16,
            HipWmmaPrecision::Bf16 => &pipes.pack_bf16,
            HipWmmaPrecision::Fp8E4m3 => {
                return Err(HipError::InvalidArgument {
                    message: "use HipWmmaGemm::pack_f32_to_fp8_buffer for Fp8E4m3".into(),
                });
            }
        };
        let len_u32 = u32::try_from(len).map_err(|_| HipError::InvalidArgument {
            message: "pack_f32_buffer length exceeds u32".into(),
        })?;
        let mut args = HipKernelArgs::with_capacity(3);
        args.push_buffer(src_f32)
            .push_buffer(dst_u16)
            .push_pod(&len_u32);
        let blk = pipe.recommended_1d_block_size(len);
        // SAFETY: Bounds validated above; synchronized below.
        unsafe {
            flight.launch(
                pipe,
                Dim3::grid_1d_for(len_u32, blk),
                Dim3::new_1d(blk),
                0,
                &args,
            )?;
        }
        flight.synchronize()
    }

    /// Convert a device-resident `f32` buffer (`len` elements) into a packed 8-bit OCP `FP8`
    /// `E4M3FN` (`u8`) device buffer on `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    pub fn pack_f32_to_fp8_buffer(
        flight: &HipFlight,
        src_f32: &HipBuffer,
        dst_u8: &mut HipBuffer,
        len: usize,
    ) -> Result<(), HipError> {
        if len == 0 {
            return Ok(());
        }
        if src_f32.logical_bytes() < len * 4 || dst_u8.logical_bytes() < len {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::pack_f32_to_fp8_buffer buffer too small".into(),
            });
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let len_u32 = u32::try_from(len).map_err(|_| HipError::InvalidArgument {
            message: "pack_f32_to_fp8_buffer length exceeds u32".into(),
        })?;
        let mut args = HipKernelArgs::with_capacity(3);
        args.push_buffer(src_f32)
            .push_buffer(dst_u8)
            .push_pod(&len_u32);
        let blk = pipes.pack_fp8.recommended_1d_block_size(len);
        // SAFETY: Bounds validated above; synchronized below.
        unsafe {
            flight.launch(
                &pipes.pack_fp8,
                Dim3::grid_1d_for(len_u32, blk),
                Dim3::new_1d(blk),
                0,
                &args,
            )?;
        }
        flight.synchronize()
    }

    /// Enqueue row-major `C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]` onto `flight`
    /// for VRAM-resident `f32` [`HipBuffer`]s with explicit leading dimensions (`lda`, `ldb`, `ldc`).
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `a`, `b`, and `c` cover the `(m, n, k, lda, ldb, ldc)` row-major layouts
    /// and remain alive and free of data races until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_gemm_buffers(
        flight: &HipFlight,
        m: usize,
        n: usize,
        k: usize,
        a: &HipBuffer,
        lda: usize,
        b: &HipBuffer,
        ldb: usize,
        c: &mut HipBuffer,
        ldc: usize,
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<(), HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let (pipe, block_threads) = match precision {
            HipWmmaPrecision::Fp16 => (&pipes.gemm_f16, 256u32),
            HipWmmaPrecision::Bf16 => (&pipes.gemm_bf16, 256u32),
            HipWmmaPrecision::Fp8E4m3 => (&pipes.gemm_fp8, 256u32),
        };
        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: ldc as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a)
            .push_buffer(b)
            .push_buffer(c)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);
        // SAFETY: Caller upholds buffer sizing and lifetimes through `flight` completion.
        unsafe {
            flight.launch(
                pipe,
                Dim3::new_2d(gx, gy),
                Dim3::new_1d(block_threads),
                0,
                &args,
            )
        }
    }

    /// Enqueue native packed 16-bit (`FP16`/`BF16` `u16` inputs -> `FP32` output) WMMA GEMM onto
    /// `flight` for peak RDNA 4 tensor-core throughput with zero `f32 -> f16/bf16` conversion ALU.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`] (including if called with
    /// [`HipWmmaPrecision::Fp8E4m3`]; use [`Self::enqueue_gemm_packed_u8_buffers`] instead), or
    /// [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `a_u16` (`m * lda * 2` bytes), `b_u16` (`k * ldb * 2` bytes), and `c_f32`
    /// (`m * ldc * 4` bytes) remain alive and free of data races until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_gemm_packed_buffers(
        flight: &HipFlight,
        m: usize,
        n: usize,
        k: usize,
        a_u16: &HipBuffer,
        lda: usize,
        b_u16: &HipBuffer,
        ldb: usize,
        c_f32: &mut HipBuffer,
        ldc: usize,
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<(), HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let pipe = match precision {
            HipWmmaPrecision::Fp16 => &pipes.gemm_f16_u16,
            HipWmmaPrecision::Bf16 => &pipes.gemm_bf16_u16,
            HipWmmaPrecision::Fp8E4m3 => {
                return Err(HipError::InvalidArgument {
                    message: "use HipWmmaGemm::enqueue_gemm_packed_u8_buffers for Fp8E4m3".into(),
                });
            }
        };
        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: ldc as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a_u16)
            .push_buffer(b_u16)
            .push_buffer(c_f32)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);
        // SAFETY: Caller upholds buffer sizing and lifetimes through `flight` completion.
        unsafe { flight.launch(pipe, Dim3::new_2d(gx, gy), Dim3::new_1d(256), 0, &args) }
    }

    /// Enqueue native packed 8-bit OCP `FP8` `E4M3FN` (`u8` inputs -> `FP32` output) `128x128x64`
    /// 4-wave `4x4` WMMA GEMM onto `flight` for peak RDNA 4 FP8 tensor-core throughput.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `a_u8` (`m * lda` bytes), `b_u8` (`k * ldb` bytes), and `c_f32`
    /// (`m * ldc * 4` bytes) remain alive and free of data races until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_gemm_packed_u8_buffers(
        flight: &HipFlight,
        m: usize,
        n: usize,
        k: usize,
        a_u8: &HipBuffer,
        lda: usize,
        b_u8: &HipBuffer,
        ldb: usize,
        c_f32: &mut HipBuffer,
        ldc: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: ldc as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a_u8)
            .push_buffer(b_u8)
            .push_buffer(c_f32)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);
        // SAFETY: Caller upholds buffer sizing and lifetimes through `flight` completion.
        unsafe {
            flight.launch(
                &pipes.gemm_fp8_u8,
                Dim3::new_2d(gx, gy),
                Dim3::new_1d(128),
                0,
                &args,
            )
        }
    }

    /// Execute native packed 8-bit OCP `FP8` `E4M3FN` (`u8` inputs -> `FP32` output) WMMA GEMM
    /// directly on VRAM-resident [`HipBuffer`]s, returning pure kernel GPU milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_packed_u8_buffers(
        m: usize,
        n: usize,
        k: usize,
        a_u8: &HipBuffer,
        b_u8: &HipBuffer,
        c_f32: &mut HipBuffer,
        alpha: f32,
        beta: f32,
    ) -> Result<Option<f32>, HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(Some(0.0));
        }
        let need_a = m.checked_mul(k).ok_or_else(|| HipError::InvalidArgument {
            message: "HipWmmaGemm::gemm_packed_u8_buffers A size overflow".into(),
        })?;
        let need_b = k.checked_mul(n).ok_or_else(|| HipError::InvalidArgument {
            message: "HipWmmaGemm::gemm_packed_u8_buffers B size overflow".into(),
        })?;
        let need_c = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_packed_u8_buffers C size overflow".into(),
            })?;
        if a_u8.logical_bytes() < need_a
            || b_u8.logical_bytes() < need_b
            || c_f32.logical_bytes() < need_c
        {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_packed_u8_buffers buffer too small for (m, n, k)"
                    .into(),
            });
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let mut pf = PooledFlight::checkout(ctx)?;
        let fl = pf.flight();
        fl.record_start()?;
        // SAFETY: Buffer sizes validated above and synchronized before return.
        unsafe {
            Self::enqueue_gemm_packed_u8_buffers(
                fl, m, n, k, a_u8, k, b_u8, n, c_f32, n, alpha, beta,
            )?;
        }
        fl.record_end()?;
        fl.synchronize()?;
        let ms = fl.elapsed_ms().ok().filter(|v| v.is_finite() && *v >= 0.0);
        pf.mark_clean();
        Ok(ms)
    }

    /// Execute row-major `C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]` directly on
    /// VRAM-resident `f32` [`HipBuffer`]s with zero PCIe transfer and zero allocation.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_buffers(
        m: usize,
        n: usize,
        k: usize,
        a: &HipBuffer,
        b: &HipBuffer,
        c: &mut HipBuffer,
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<Option<f32>, HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(Some(0.0));
        }
        let need_a = m
            .checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers A size overflow".into(),
            })?;
        let need_b = k
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers B size overflow".into(),
            })?;
        let need_c = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers C size overflow".into(),
            })?;
        if a.logical_bytes() < need_a || b.logical_bytes() < need_b || c.logical_bytes() < need_c {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers buffer too small for (m, n, k)".into(),
            });
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let mut pf = PooledFlight::checkout(ctx)?;
        let fl = pf.flight();
        fl.record_start()?;
        // SAFETY: Buffer sizes validated above and synchronized before return.
        unsafe {
            Self::enqueue_gemm_buffers(fl, m, n, k, a, k, b, n, c, n, alpha, beta, precision)?;
        }
        fl.record_end()?;
        fl.synchronize()?;
        let ms = fl.elapsed_ms().ok().filter(|v| v.is_finite() && *v >= 0.0);
        pf.mark_clean();
        Ok(ms)
    }

    /// Execute row-major `C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]` on host
    /// slices using [`cauldrun_hip::HipArena`] zero-allocation staging and AMD RDNA 4 hardware
    /// WMMA (`FP16` or `BF16` inputs, `FP32` accumulator), returning pure kernel GPU milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] when HIP is disabled/missing, or
    /// [`HipError::InvalidArgument`] on mismatched matrix lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major(
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<Option<f32>, HipError> {
        if a.len() != m * k || b.len() != k * n || c.len() != m * n {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm slice dimensions mismatch (m, n, k)".into(),
            });
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(Some(0.0));
        }
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let (pipe, block_threads) = match precision {
            HipWmmaPrecision::Fp16 => (&pipes.gemm_f16, 256u32),
            HipWmmaPrecision::Bf16 => (&pipes.gemm_bf16, 256u32),
            HipWmmaPrecision::Fp8E4m3 => (&pipes.gemm_fp8, 256u32),
        };

        let a_bytes = std::mem::size_of_val(a);
        let b_bytes = std::mem::size_of_val(b);
        let c_bytes = std::mem::size_of_val(c);

        let mut pin_a = lease_arena_pinned_bytes(ctx, a_bytes)?;
        let mut pin_b = lease_arena_pinned_bytes(ctx, b_bytes)?;
        let mut pin_c = lease_arena_pinned_bytes(ctx, c_bytes)?;
        let mut dev_a = lease_arena_device_bytes(ctx, a_bytes)?;
        let mut dev_b = lease_arena_device_bytes(ctx, b_bytes)?;
        let mut dev_c = lease_arena_device_bytes(ctx, c_bytes)?;
        let mut pf = PooledFlight::checkout(ctx)?;

        pin_a.as_mut_slice::<f32>(a.len()).copy_from_slice(a);
        pin_b.as_mut_slice::<f32>(b.len()).copy_from_slice(b);
        if beta != 0.0 {
            pin_c.as_mut_slice::<f32>(c.len()).copy_from_slice(c);
        }

        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: k as u32,
            ldb: n as u32,
            ldc: n as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(&dev_a)
            .push_buffer(&dev_b)
            .push_buffer(&dev_c)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);
        let fl = pf.flight();

        // SAFETY: All arena leases outlive `pf` and synchronize before host readback.
        unsafe {
            fl.upload_async(&pin_a, &mut dev_a, a_bytes)?;
            fl.upload_async(&pin_b, &mut dev_b, b_bytes)?;
            if beta != 0.0 {
                fl.upload_async(&pin_c, &mut dev_c, c_bytes)?;
            }
            fl.record_start()?;
            fl.launch(
                pipe,
                Dim3::new_2d(gx, gy),
                Dim3::new_1d(block_threads),
                0,
                &args,
            )?;
            fl.record_end()?;
            fl.download_async(&dev_c, &mut pin_c, c_bytes)?;
        }
        fl.synchronize()?;
        let ms = fl.elapsed_ms().ok().filter(|v| v.is_finite() && *v >= 0.0);
        pf.mark_clean();
        c.copy_from_slice(pin_c.as_slice::<f32>(c.len()));
        Ok(ms)
    }
}

/// Which numerical path completed a [`HipWmmaGmresIr`] solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipWmmaGmresMode {
    /// RDNA 4 `FP16`/`BF16` WMMA blocked LU + `FP64` classical IR reached `O(n * eps_64)`.
    WmmaIterativeRefinement,
    /// RDNA 4 `FP16`/`BF16` WMMA blocked LU + `FP64` right-preconditioned GMRES-IR reached `O(n * eps_64)`.
    WmmaGmresIr,
    /// Matrix exceeded `FP16`/`BF16` GMRES-IR conditioning envelope or HIP was disabled;
    /// solved via exact Zen 5 `FP64` [`Lu`].
    CpuFp64Fallback,
}

/// Configuration options for [`HipWmmaGmresIr`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipWmmaGmresIrOptions {
    /// Hardware WMMA input format (`Fp16` or `Bf16`).
    pub wmma_precision: HipWmmaPrecision,
    /// Panel block size for blocked LU (multiple of `16`, default `64`).
    pub block_size: usize,
    /// Ruiz equilibration sweeps in `FP64` prior to low-precision factorization.
    pub ruiz_sweeps: usize,
    /// Maximum classical `FP64` iterative refinement steps before escalating to GMRES-IR.
    pub max_ir_steps: usize,
    /// Maximum right-preconditioned GMRES-IR outer restarts.
    pub max_gmres_restarts: usize,
    /// Maximum Arnoldi subspace dimension per GMRES-IR cycle.
    pub gmres_subspace: usize,
    /// Certified componentwise backward-error tolerance (defaults to `64 * n * f64::EPSILON`).
    pub backward_tol: Option<f64>,
}

impl Default for HipWmmaGmresIrOptions {
    fn default() -> Self {
        Self {
            wmma_precision: HipWmmaPrecision::Bf16,
            block_size: 64,
            ruiz_sweeps: 5,
            max_ir_steps: 4,
            max_gmres_restarts: 4,
            gmres_subspace: 20,
            backward_tol: None,
        }
    }
}

/// Certified accuracy and performance summary for [`HipWmmaGmresIr::solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipWmmaGmresIrReport {
    /// Path that produced the certified solution.
    pub mode: HipWmmaGmresMode,
    /// WMMA input format used for GPU Schur updates.
    pub wmma_precision: HipWmmaPrecision,
    /// `true` when GPU WMMA trailing Schur updates executed on AMD HIP.
    pub used_hip_wmma: bool,
    /// Classical IR iterations executed.
    pub ir_iterations: usize,
    /// Total GMRES-IR Arnoldi iterations executed.
    pub gmres_iterations: usize,
    /// Certified `FP64` componentwise backward error `max_i |r_i| / (|A||x| + |b|)_i`.
    pub backward_error: f64,
    /// `true` iff `backward_error <= target_tol`.
    pub converged: bool,
}

/// RDNA 4 (`gfx12`) `FP16`/`BF16` WMMA 3-precision GMRES-IR dense linear solver (`A x = b`).
///
/// Implements the 3-precision Carson–Higham GMRES-IR algorithm with VRAM-resident blocked LU:
/// 1. Multi-pass Ruiz equilibration `A_hat = D_r^{-1} A D_c^{-1}` in `FP64` on Zen 5.
/// 2. GPU-resident blocked partial-pivoted LU factorization keeping `dev_a` resident in VRAM
///    across all panel steps: on-GPU `FP32` panel pivots with safe diagonal perturbation +
///    LDS-staged `L11` TRSM + single-pass `f32 -> u16` panel packing (`L21`/`U12`) + in-place
///    AMD RDNA 4 hardware `FP16`/`BF16` pre-packed `u16` LDS-double-buffered `128x128x32` WMMA
///    trailing Schur updates $A_{22} \leftarrow A_{22} - L_{21} U_{12}$.
/// 3. Working-precision (`FP64`) residuals + preallocated `V`/`Z` two-pass DGKS right-preconditioned
///    GMRES-IR (`M^{-1} = U^{-1} L^{-1} P`) with `x_hat = 0` overshoot reset, certifying
///    componentwise backward error $\le O(n \varepsilon_{64})$ (`<= 64 * n * f64::EPSILON`), with
///    transparent fallback to Zen 5 `FP64` [`Lu`] if HIP is disabled (`CAULDRUN_DISABLE_HIP=1`)
///    or $\kappa(A)$ exceeds the low-precision GMRES-IR envelope.
///
/// For repeated solves with zero warm-loop heap allocations (`alloc_count == 0`) and cached
/// [`HipGraphExec`] blocked-LU replay, reuse a [`HipWmmaGmresIrWorkspace`] via [`Self::solve_into`].
pub struct HipWmmaGmresIr;

#[inline]
fn wmma_prec_slot(precision: HipWmmaPrecision) -> usize {
    match precision {
        HipWmmaPrecision::Fp16 => 0,
        HipWmmaPrecision::Bf16 => 1,
        HipWmmaPrecision::Fp8E4m3 => 2,
    }
}

struct WmmaGpuWorkspace {
    // Cached graphs MUST drop strictly BEFORE `flight` and all captured arena leases!
    graphs: [Option<(usize, usize, HipGraphExec)>; 3],
    flight: PooledFlight,
    kernel_args: HipKernelArgs,
    ctx: &'static HipContext,
    cap_n: usize,
    cap_nb: usize,
    pin_a: PinnedBufferLease<'static>,
    pin_piv: PinnedBufferLease<'static>,
    pin_ok: PinnedBufferLease<'static>,
    pin_cfg: PinnedBufferLease<'static>,
    dev_a: HipBufferLease<'static>,
    dev_piv: HipBufferLease<'static>,
    dev_swaps: HipBufferLease<'static>,
    dev_ok: HipBufferLease<'static>,
    dev_cfg: HipBufferLease<'static>,
    dev_l21_packed: HipBufferLease<'static>,
    dev_u12_packed: HipBufferLease<'static>,
}

impl WmmaGpuWorkspace {
    fn create(ctx: &'static HipContext, n: usize, nb: usize) -> Result<Self, HipError> {
        let cap_n = n.max(16);
        let cap_nb = nb.clamp(16, 128).next_multiple_of(16);
        let mat_bytes = cap_n * cap_n * 4;
        let piv_bytes = cap_n * 4;
        let swaps_bytes = cap_nb * 4;
        let cfg_bytes = std::mem::size_of::<LuPanelCfg>();
        let l21_packed_bytes = cap_n * cap_nb.next_multiple_of(16) * 2;
        let u12_packed_bytes = cap_nb * cap_n.next_multiple_of(16) * 2;

        Ok(Self {
            graphs: [None, None, None],
            flight: PooledFlight::checkout(ctx)?,
            kernel_args: HipKernelArgs::with_capacity(16),
            ctx,
            cap_n,
            cap_nb,
            pin_a: lease_arena_pinned_bytes(ctx, mat_bytes)?,
            pin_piv: lease_arena_pinned_bytes(ctx, piv_bytes)?,
            pin_ok: lease_arena_pinned_bytes(ctx, 4)?,
            pin_cfg: lease_arena_pinned_bytes(ctx, cfg_bytes)?,
            dev_a: lease_arena_device_bytes(ctx, mat_bytes)?,
            dev_piv: lease_arena_device_bytes(ctx, piv_bytes)?,
            dev_swaps: lease_arena_device_bytes(ctx, swaps_bytes)?,
            dev_ok: lease_arena_device_bytes(ctx, 4)?,
            dev_cfg: lease_arena_device_bytes(ctx, cfg_bytes)?,
            dev_l21_packed: lease_arena_device_bytes(ctx, l21_packed_bytes)?,
            dev_u12_packed: lease_arena_device_bytes(ctx, u12_packed_bytes)?,
        })
    }

    fn ensure_capacity(&mut self, n: usize, nb: usize) -> Result<(), HipError> {
        if n <= self.cap_n && nb <= self.cap_nb {
            return Ok(());
        }
        let new_n = n.max(self.cap_n);
        let new_nb = nb.max(self.cap_nb).clamp(16, 128).next_multiple_of(16);
        let mat_bytes = new_n * new_n * 4;
        let piv_bytes = new_n * 4;
        let swaps_bytes = new_nb * 4;
        let l21_packed_bytes = new_n * new_nb.next_multiple_of(16) * 2;
        let u12_packed_bytes = new_nb * new_n.next_multiple_of(16) * 2;

        // Drop all cached graphs referencing old buffer addresses BEFORE replacing leases.
        self.graphs = [None, None, None];
        self.pin_a = lease_arena_pinned_bytes(self.ctx, mat_bytes)?;
        self.pin_piv = lease_arena_pinned_bytes(self.ctx, piv_bytes)?;
        self.dev_a = lease_arena_device_bytes(self.ctx, mat_bytes)?;
        self.dev_piv = lease_arena_device_bytes(self.ctx, piv_bytes)?;
        self.dev_swaps = lease_arena_device_bytes(self.ctx, swaps_bytes)?;
        self.dev_l21_packed = lease_arena_device_bytes(self.ctx, l21_packed_bytes)?;
        self.dev_u12_packed = lease_arena_device_bytes(self.ctx, u12_packed_bytes)?;
        self.cap_n = new_n;
        self.cap_nb = new_nb;
        Ok(())
    }

    fn has_cached_graph(&self) -> bool {
        self.graphs.iter().any(Option::is_some)
    }
}

/// Persistent host and GPU workspace for zero-allocation repeated [`HipWmmaGmresIr::solve_into`]
/// calls.
///
/// Preallocates all Ruiz equilibration vectors, widened `FP64` LU buffers, preallocated Arnoldi
/// `V`/`Z` Krylov bases, Hessenberg/Givens scratch, CPU `FP64` fallback [`LuWorkspace`] +
/// [`MemBuffer`], and (when AMD HIP is active) `HipArena`-pooled blocked-LU VRAM/pinned buffers
/// plus per-precision cached [`HipGraphExec`] plans so warm solves allocate `0` heap bytes
/// (`alloc_count == 0`) on both live `gfx1201` GPUs and `CAULDRUN_DISABLE_HIP=1` CPU fallbacks.
pub struct HipWmmaGmresIrWorkspace {
    cap_n: usize,
    cap_subspace: usize,
    enable_graph_cache: bool,
    a_hat_rm: Vec<f64>,
    abs_a_hat_rm: Vec<f64>,
    row_max: Vec<f64>,
    col_max: Vec<f64>,
    row_scales: Vec<f64>,
    col_scales: Vec<f64>,
    inv_dr: Vec<f64>,
    inv_dc: Vec<f64>,
    b_hat: Vec<f64>,
    abs_b_hat: Vec<f64>,
    lu64: Vec<f64>,
    piv: Vec<usize>,
    inv_diag: Vec<f64>,
    ax_buf: Vec<f64>,
    abs_x_buf: Vec<f64>,
    abs_ax_buf: Vec<f64>,
    x_hat: Vec<f64>,
    r_hat: Vec<f64>,
    dx_hat: Vec<f64>,
    x_cand: Vec<f64>,
    cand_ax_buf: Vec<f64>,
    v_buf: Vec<f64>,
    z_buf: Vec<f64>,
    h: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    g: Vec<f64>,
    y: Vec<f64>,
    dgks_corr: Vec<f64>,
    cpu_lu_ws: LuWorkspace<f64>,
    cpu_mem: MemBuffer,
    hip_runtime: Option<Option<(&'static HipContext, &'static WmmaPipelines)>>,
    gpu: Option<WmmaGpuWorkspace>,
}

impl std::fmt::Debug for HipWmmaGmresIrWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipWmmaGmresIrWorkspace")
            .field("cap_n", &self.cap_n)
            .field("cap_subspace", &self.cap_subspace)
            .field("using_hip", &self.gpu.is_some())
            .field("using_hip_graph", &self.is_using_hip_graph())
            .finish()
    }
}

impl Default for HipWmmaGmresIrWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl HipWmmaGmresIrWorkspace {
    /// Create an empty workspace that grows lazily on first use and reuses all host and GPU
    /// buffers on subsequent warm solves.
    #[must_use]
    pub fn new() -> Self {
        Self::new_inner(true)
    }

    fn new_stateless() -> Self {
        Self::new_inner(false)
    }

    fn new_inner(enable_graph_cache: bool) -> Self {
        Self {
            cap_n: 0,
            cap_subspace: 0,
            enable_graph_cache,
            a_hat_rm: Vec::new(),
            abs_a_hat_rm: Vec::new(),
            row_max: Vec::new(),
            col_max: Vec::new(),
            row_scales: Vec::new(),
            col_scales: Vec::new(),
            inv_dr: Vec::new(),
            inv_dc: Vec::new(),
            b_hat: Vec::new(),
            abs_b_hat: Vec::new(),
            lu64: Vec::new(),
            piv: Vec::new(),
            inv_diag: Vec::new(),
            ax_buf: Vec::new(),
            abs_x_buf: Vec::new(),
            abs_ax_buf: Vec::new(),
            x_hat: Vec::new(),
            r_hat: Vec::new(),
            dx_hat: Vec::new(),
            x_cand: Vec::new(),
            cand_ax_buf: Vec::new(),
            v_buf: Vec::new(),
            z_buf: Vec::new(),
            h: Vec::new(),
            cs: Vec::new(),
            sn: Vec::new(),
            g: Vec::new(),
            y: Vec::new(),
            dgks_corr: Vec::new(),
            cpu_lu_ws: LuWorkspace::new(),
            cpu_mem: MemBuffer::new(StackReq::EMPTY),
            hip_runtime: None,
            gpu: None,
        }
    }

    #[inline]
    fn resolve_hip_runtime(&mut self) -> Option<(&'static HipContext, &'static WmmaPipelines)> {
        if let Some(cached) = self.hip_runtime {
            return cached;
        }
        let resolved =
            HipContext::global().and_then(|ctx| wmma_pipelines(ctx).ok().map(|pipes| (ctx, pipes)));
        self.hip_runtime = Some(resolved);
        resolved
    }

    /// Preallocate host (and, when HIP is active, GPU) buffers for systems up to dimension
    /// `max_n` with GMRES-IR subspace size up to `max_gmres_subspace`.
    #[must_use]
    pub fn with_capacity(max_n: usize, max_gmres_subspace: usize) -> Self {
        let mut ws = Self::new();
        if max_n > 0 {
            let m_sub = max_gmres_subspace.clamp(1, max_n);
            ws.ensure_host_capacity(max_n, m_sub);
            ws.ensure_cpu_lu_scratch(max_n);
            if max_n >= 16
                && let Some((ctx, _)) = ws.resolve_hip_runtime()
                && let Ok(gpu) = WmmaGpuWorkspace::create(ctx, max_n, 64)
            {
                ws.gpu = Some(gpu);
            }
        }
        ws
    }

    /// Maximum matrix dimension `n` currently preallocated in this workspace.
    #[must_use]
    #[inline]
    pub fn capacity_dim(&self) -> usize {
        self.cap_n
    }

    /// Return `true` when at least one blocked-LU [`HipGraphExec`] is cached in this workspace.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(WmmaGpuWorkspace::has_cached_graph)
    }

    /// Solve dense `n x n` real system `a * x = b`, writing the certified `FP64` solution into
    /// `x_out` while reusing all preallocated host and GPU buffers in `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is non-square, `b`/`x_out` lengths mismatch, or `a` is singular.
    pub fn solve_into(
        &mut self,
        a: MatrixView<'_, f64>,
        b: &[f64],
        x_out: &mut [f64],
        options: HipWmmaGmresIrOptions,
    ) -> Result<HipWmmaGmresIrReport, SolveError> {
        HipWmmaGmresIr::solve_into(a, b, x_out, options, self)
    }

    fn ensure_host_capacity(&mut self, n: usize, m_sub: usize) {
        let nn = n * n;
        let m_need = m_sub.max(1);
        if n > self.cap_n {
            if self.a_hat_rm.len() < nn {
                self.a_hat_rm.resize(nn, 0.0);
            }
            if self.abs_a_hat_rm.len() < nn {
                self.abs_a_hat_rm.resize(nn, 0.0);
            }
            if self.lu64.len() < nn {
                self.lu64.resize(nn, 0.0);
            }
            if self.row_max.len() < n {
                self.row_max.resize(n, 0.0);
            }
            if self.col_max.len() < n {
                self.col_max.resize(n, 0.0);
            }
            if self.row_scales.len() < n {
                self.row_scales.resize(n, 1.0);
            }
            if self.col_scales.len() < n {
                self.col_scales.resize(n, 1.0);
            }
            if self.inv_dr.len() < n {
                self.inv_dr.resize(n, 1.0);
            }
            if self.inv_dc.len() < n {
                self.inv_dc.resize(n, 1.0);
            }
            if self.b_hat.len() < n {
                self.b_hat.resize(n, 0.0);
            }
            if self.abs_b_hat.len() < n {
                self.abs_b_hat.resize(n, 0.0);
            }
            if self.piv.len() < n {
                self.piv.resize(n, 0);
            }
            if self.inv_diag.len() < n {
                self.inv_diag.resize(n, 0.0);
            }
            if self.ax_buf.len() < n {
                self.ax_buf.resize(n, 0.0);
            }
            if self.abs_x_buf.len() < n {
                self.abs_x_buf.resize(n, 0.0);
            }
            if self.abs_ax_buf.len() < n {
                self.abs_ax_buf.resize(n, 0.0);
            }
            if self.x_hat.len() < n {
                self.x_hat.resize(n, 0.0);
            }
            if self.r_hat.len() < n {
                self.r_hat.resize(n, 0.0);
            }
            if self.dx_hat.len() < n {
                self.dx_hat.resize(n, 0.0);
            }
            if self.x_cand.len() < n {
                self.x_cand.resize(n, 0.0);
            }
            if self.cand_ax_buf.len() < n {
                self.cand_ax_buf.resize(n, 0.0);
            }
            self.cap_n = n;
        }
        let v_need = self.cap_n * (m_need.max(self.cap_subspace) + 1);
        let z_need = self.cap_n * m_need.max(self.cap_subspace);
        let m_cap = m_need.max(self.cap_subspace);
        if self.v_buf.len() < v_need {
            self.v_buf.resize(v_need, 0.0);
        }
        if self.z_buf.len() < z_need {
            self.z_buf.resize(z_need, 0.0);
        }
        if self.h.len() < (m_cap + 1) * m_cap {
            self.h.resize((m_cap + 1) * m_cap, 0.0);
        }
        if self.cs.len() < m_cap {
            self.cs.resize(m_cap, 0.0);
        }
        if self.sn.len() < m_cap {
            self.sn.resize(m_cap, 0.0);
        }
        if self.g.len() < m_cap + 1 {
            self.g.resize(m_cap + 1, 0.0);
        }
        if self.y.len() < m_cap {
            self.y.resize(m_cap, 0.0);
        }
        if self.dgks_corr.len() < m_cap + 1 {
            self.dgks_corr.resize(m_cap + 1, 0.0);
        }
        self.cap_subspace = m_cap;
    }

    fn ensure_cpu_lu_scratch(&mut self, n: usize) {
        let req = Lu::<f64>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(n, 1, Executor::Seq));
        if !MemStack::new(&mut self.cpu_mem).can_hold(req) {
            self.cpu_mem = MemBuffer::new(req);
        }
    }

    fn ensure_gpu_workspace(
        &mut self,
        ctx: &'static HipContext,
        n: usize,
        nb: usize,
    ) -> Result<&mut WmmaGpuWorkspace, HipError> {
        if self.gpu.is_none() {
            self.gpu = Some(WmmaGpuWorkspace::create(ctx, n, nb)?);
        }
        let gpu = self.gpu.as_mut().expect("gpu workspace initialized");
        gpu.ensure_capacity(n, nb)?;
        Ok(gpu)
    }
}

/// Branchless IEEE-754 finiteness sentinel: returns `0.0` for any finite `v` and `NaN` for
/// `±Inf` or `NaN`, allowing LLVM to auto-vectorize loops without per-element branches.
#[inline(always)]
#[allow(clippy::eq_op)]
fn finite_zero_f64(v: f64) -> f64 {
    v - v
}

/// Branchless IEEE-754 finiteness sentinel (`f32`).
#[inline(always)]
#[allow(clippy::eq_op)]
fn finite_zero_f32(v: f32) -> f32 {
    v - v
}

/// Exact power-of-two square-root scale `2^{floor(log2(v)/2)}` for rounding-free Ruiz equilibration.
#[inline]
fn pow2_sqrt_f64(v: f64) -> f64 {
    if !v.is_finite() || v <= 0.0 {
        return 1.0;
    }
    let exp = ((v.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let half = exp >> 1;
    let biased = (half + 1023).clamp(1, 2046) as u64;
    f64::from_bits(biased << 52)
}

/// Zero-allocation cache-friendly row-major `FP64` Ruiz equilibration (`A_hat = D_r^{-1} A D_c^{-1}`),
/// updating `ws.a_hat_rm[..n*n]`, `ws.row_scales[..n]`, and `ws.col_scales[..n]` in place using
/// exact power-of-two row/column scales (zero mantissa rounding).
fn ruiz_equilibrate_row_major_f64_into(
    a: MatrixView<'_, f64>,
    sweeps: usize,
    ws: &mut HipWmmaGmresIrWorkspace,
) -> bool {
    let n = a.nrows();
    let a_rm = &mut ws.a_hat_rm[..n * n];

    if let Some(data) = a.as_row_major_slice() {
        a_rm.copy_from_slice(data);
    } else if let Some(data) = a.as_col_major_slice() {
        // Blocked 32x32 transpose from column-major `a` into row-major `a_rm` for L1 locality.
        let bs = 32usize;
        let mut c0 = 0usize;

        while c0 < n {
            let c1 = (c0 + bs).min(n);
            let mut r0 = 0usize;

            while r0 < n {
                let r1 = (r0 + bs).min(n);

                for c in c0..c1 {
                    let col = &data[c * n..];

                    for r in r0..r1 {
                        a_rm[r * n + c] = col[r];
                    }
                }

                r0 = r1;
            }

            c0 = c1;
        }
    } else {
        for r in 0..n {
            for c in 0..n {
                a_rm[r * n + c] = a[(r, c)];
            }
        }
    }

    let row_max = &mut ws.row_max[..n];
    let col_max = &mut ws.col_max[..n];
    row_max.fill(0.0);
    col_max.fill(0.0);

    for r in 0..n {
        let row = &a_rm[r * n..(r + 1) * n];
        let mut rm = 0.0_f64;
        let mut fin_chk = 0.0_f64;

        for (c, &v) in row.iter().enumerate() {
            fin_chk += finite_zero_f64(v);
            let av = v.abs();
            rm = rm.max(av);
            col_max[c] = col_max[c].max(av);
        }

        if fin_chk != 0.0 || rm == 0.0 {
            return false;
        }

        row_max[r] = rm;
    }

    if col_max.contains(&0.0) {
        return false;
    }

    let row_scales = &mut ws.row_scales[..n];
    let col_scales = &mut ws.col_scales[..n];
    let inv_dr = &mut ws.inv_dr[..n];
    let inv_dc = &mut ws.inv_dc[..n];
    row_scales.fill(1.0);
    col_scales.fill(1.0);

    for _ in 0..sweeps {
        let mut changed = false;

        for r in 0..n {
            let dr = pow2_sqrt_f64(row_max[r]);

            if dr != 1.0 {
                changed = true;
                let ns = row_scales[r] * dr;

                if !ns.is_finite() || ns == 0.0 {
                    return false;
                }

                row_scales[r] = ns;
            }

            inv_dr[r] = 1.0 / dr;
        }

        for c in 0..n {
            let dc = pow2_sqrt_f64(col_max[c]);

            if dc != 1.0 {
                changed = true;
                let ns = col_scales[c] * dc;

                if !ns.is_finite() || ns == 0.0 {
                    return false;
                }

                col_scales[c] = ns;
            }

            inv_dc[c] = 1.0 / dc;
        }

        if !changed {
            break;
        }

        row_max.fill(0.0);
        col_max.fill(0.0);

        for r in 0..n {
            let sr = inv_dr[r];
            let row = &mut a_rm[r * n..(r + 1) * n];
            let mut rm = 0.0_f64;
            let mut fin_chk = 0.0_f64;

            for c in 0..n {
                let v = row[c] * (sr * inv_dc[c]);
                fin_chk += finite_zero_f64(v);
                row[c] = v;
                let av = v.abs();
                rm = rm.max(av);
                col_max[c] = col_max[c].max(av);
            }

            if fin_chk != 0.0 {
                return false;
            }

            row_max[r] = rm;
        }
    }

    true
}

/// Compute Higham–Pranesh–Zounon (2019) global safe scaling `(scale, max_abs)` from `vals`
/// (either precomputed per-row maxima `ws.row_max[..n]` or the full matrix) prior to
/// low-precision factorization (`theta = 0.1` for `Fp16`, protecting against both binary16
/// overflow above `0.1 * 65504.0` and subnormal underflow below `1e-3`).
fn compute_higham_scale(precision: HipWmmaPrecision, vals: &[f64]) -> Option<(f64, f64)> {
    let mut max_abs = 0.0_f64;
    let mut fin_chk = 0.0_f64;

    for &v in vals {
        fin_chk += finite_zero_f64(v);
        max_abs = max_abs.max(v.abs());
    }

    if fin_chk != 0.0 || max_abs == 0.0 {
        return None;
    }

    let scale = match precision {
        HipWmmaPrecision::Fp16 => {
            if max_abs > FP16_THETA_MAX || max_abs < FP16_UNDERFLOW_THRESH {
                FP16_THETA_MAX / max_abs
            } else {
                1.0
            }
        }
        HipWmmaPrecision::Bf16 => {
            if max_abs > 1.0e30 || max_abs < 1.0e-30 {
                1.0 / max_abs
            } else {
                1.0
            }
        }
        HipWmmaPrecision::Fp8E4m3 => {
            if max_abs > FP8_THETA_MAX || max_abs < FP8_UNDERFLOW_THRESH {
                FP8_THETA_MAX / max_abs
            } else {
                1.0
            }
        }
    };

    let inv_scale = 1.0 / scale;

    if !scale.is_finite() || scale <= 0.0 || !inv_scale.is_finite() || inv_scale <= 0.0 {
        return None;
    }

    Some((scale, max_abs))
}

/// Compute safe low-precision panel pivot perturbation thresholds `(tiny_piv, tiny_pert)` scaled
/// to `max_abs_scaled = max_abs * factor_scale`.
#[inline]
fn pivot_perturbation_thresholds(max_abs_scaled: f64) -> (f32, f32) {
    let norm = if max_abs_scaled.is_finite() && max_abs_scaled > 0.0 {
        max_abs_scaled
    } else {
        1.0
    };
    let tiny_piv = (1.0e-10 * norm).clamp(1.0e-12, 1.0e-4) as f32;
    let tiny_pert = (1.0e-7 * norm)
        .clamp(1.0e-7, 1.0e-1)
        .max(f64::from(tiny_piv)) as f32;

    (tiny_piv, tiny_pert)
}

/// Zero-allocation widen of row-major `FP32` LU factors into `lu64` and `inv_diag`, unscaling
/// upper-triangular `U` by `1 / factor_scale` so `L * U ≈ P * A_hat` while leaving unit `L` exact.
fn unscale_and_widen_lu32_into(
    lu32: &[f32],
    n: usize,
    factor_scale: f64,
    lu64: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let inv_scale = 1.0 / factor_scale;

    if !inv_scale.is_finite() || inv_scale <= 0.0 {
        return false;
    }

    for r in 0..n {
        let row_off = r * n;
        let src_row = &lu32[row_off..row_off + n];
        let dst_row = &mut lu64[row_off..row_off + n];
        let mut fin_chk = 0.0_f64;

        for c in 0..r {
            let v = f64::from(src_row[c]);
            fin_chk += finite_zero_f64(v);
            dst_row[c] = v;
        }

        if factor_scale == 1.0 {
            for c in r..n {
                let v = f64::from(src_row[c]);
                fin_chk += finite_zero_f64(v);
                dst_row[c] = v;
            }
        } else {
            for c in r..n {
                let v = f64::from(src_row[c]) * inv_scale;
                fin_chk += finite_zero_f64(v);
                dst_row[c] = v;
            }
        }

        if fin_chk != 0.0 {
            return false;
        }

        let d = dst_row[r];

        if !d.is_finite() || d == 0.0 {
            return false;
        }

        let inv = 1.0 / d;

        if !inv.is_finite() {
            return false;
        }

        inv_diag[r] = inv;
    }

    true
}

/// Overflow-safe Euclidean norm `||v||_2` using SIMD `dot_conj_contiguous` on normal scales.
#[inline]
fn vec_norm2_f64(v: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;

    for &x in v {
        if !x.is_finite() {
            return f64::INFINITY;
        }

        let ax = x.abs();

        if ax > max_abs {
            max_abs = ax;
        }
    }

    if max_abs == 0.0 {
        return 0.0;
    }

    if (1.0e-150..=1.0e150).contains(&max_abs) {
        dot_conj_contiguous(v, v).sqrt()
    } else {
        let inv = 1.0 / max_abs;
        let mut s = 0.0_f64;

        for &x in v {
            let t = x * inv;
            s = t.mul_add(t, s);
        }

        max_abs * s.sqrt()
    }
}

/// Overflow-safe residual 2-norm `||b_hat - ax_hat||_2` using SIMD `vec_norm2_f64` via `r_tmp`.
#[inline]
fn residual_norm_f64_into(b_hat: &[f64], ax_hat: &[f64], r_tmp: &mut [f64]) -> f64 {
    for ((dst, &bi), &axi) in r_tmp.iter_mut().zip(b_hat).zip(ax_hat) {
        *dst = bi - axi;
    }
    vec_norm2_f64(r_tmp)
}

/// AVX-512F 4-row streaming (`8` ZMM accumulators) / NEON SIMD row-major `FP64` GEMV `out = a_rm * x`.
#[inline]
fn gemv_row_major_f64(a_rm: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    let _ = gemv_row_streaming(a_rm, n, n, x, out, false, Accum::Replace, 1.0);
}

/// SIMD BLAS-2 `FP64` triangular preconditioner apply `out = U^{-1} L^{-1} P rhs` on row-major
/// widened `lu64`, executing every lower- and upper-triangular row reduction through contiguous
/// AVX-512F / AVX2 / NEON `gemmstone_kernels::panel::dot_conj_contiguous` with zero scalar
/// sub-view fallback and division-free `inv_diag` back-substitution.
fn apply_precond_blocked_f64(
    lu64: &[f64],
    piv: &[usize],
    inv_diag: &[f64],
    n: usize,
    rhs: &[f64],
    out: &mut [f64],
) -> bool {
    for (dst, &p) in out.iter_mut().zip(piv) {
        *dst = rhs[p];
    }

    // 1. Unit lower-triangular forward solve `L y = P rhs` via contiguous SIMD row dots.
    for r in 1..n {
        let row = &lu64[r * n..r * n + r];
        out[r] -= dot_conj_contiguous(row, &out[..r]);
    }

    // 2. Non-unit upper-triangular backward solve `U x = y` via contiguous SIMD row dots + `inv_diag`.
    for k in (0..n).rev() {
        let mut s = out[k];

        if k + 1 < n {
            let row = &lu64[k * n + (k + 1)..k * n + n];
            s -= dot_conj_contiguous(row, &out[k + 1..n]);
        }

        out[k] = s * inv_diag[k];
    }

    out.iter().all(|v| v.is_finite())
}

/// Two-pass Daniel–Gragg–Kaufman–Stewart (DGKS) orthogonalization of `w` (`len == n`) against
/// the `count = j + 1` contiguous column-major orthonormal vectors stored in `v_prev`, using
/// BLAS-2 `gemmstone_kernels::panel::gemv` with zero heap allocations.
///
/// Writes projections into `h[i * m_sub + j]` for `i in 0..count` and `h_next` into
/// `h[count * m_sub + j]`, normalizing `w` in place into `v_{j + 1}` when `h_next > 0`.
#[allow(clippy::too_many_arguments)]
fn dgks_orthogonalize_column(
    v_prev: &[f64],
    n: usize,
    j: usize,
    m_sub: usize,
    w: &mut [f64],
    h: &mut [f64],
    dgks_corr: &mut [f64],
) -> Option<f64> {
    let count = j + 1;
    let w_norm0 = vec_norm2_f64(w);

    if !w_norm0.is_finite() {
        return None;
    }

    let v_cols = MatrixView::from_col_major(v_prev, n, count).expect("valid Arnoldi V basis");
    let corr = &mut dgks_corr[..count];

    // Pass 1: Classical Gram–Schmidt via BLAS-2 GEMV (`c = V^T w`, `w -= V c`).
    let _ = panel_gemv(
        v_cols,
        ConjTrans::Trans,
        VectorView::from_slice(w),
        VectorViewMut::from_slice(corr),
        Accum::Replace,
        1.0,
    );

    if corr.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let _ = panel_gemv(
        v_cols,
        ConjTrans::NoTrans,
        VectorView::from_slice(corr),
        VectorViewMut::from_slice(w),
        Accum::Add,
        -1.0,
    );

    for (i, &ci) in corr.iter().enumerate() {
        h[i * m_sub + j] = ci;
    }

    let mut h_next = vec_norm2_f64(w);

    if !h_next.is_finite() {
        return None;
    }

    // Pass 2 (DGKS reorthogonalization): whenever cancellation exceeds `1 / sqrt(2)`,
    // re-project `w` against `V` to restore machine-precision Krylov orthogonality.
    if w_norm0 > 0.0 && h_next < DGKS_ETA * w_norm0 {
        let _ = panel_gemv(
            v_cols,
            ConjTrans::Trans,
            VectorView::from_slice(w),
            VectorViewMut::from_slice(corr),
            Accum::Replace,
            1.0,
        );

        if corr.iter().any(|v| !v.is_finite()) {
            return None;
        }

        let _ = panel_gemv(
            v_cols,
            ConjTrans::NoTrans,
            VectorView::from_slice(corr),
            VectorViewMut::from_slice(w),
            Accum::Add,
            -1.0,
        );

        for (i, &ci) in corr.iter().enumerate() {
            h[i * m_sub + j] += ci;
        }

        h_next = vec_norm2_f64(w);

        if !h_next.is_finite() {
            return None;
        }
    }

    h[count * m_sub + j] = h_next;

    if h_next > 0.0 {
        let inv = 1.0 / h_next;

        if inv.is_finite() && inv > 0.0 {
            for wi in w.iter_mut() {
                *wi *= inv;
            }
        } else {
            for wi in w.iter_mut() {
                *wi /= h_next;
            }
        }
    } else {
        w.fill(0.0);
    }

    Some(h_next)
}

/// Fast `AVX-512F` componentwise backward error using the exact power-of-two Ruiz scaling
/// identity `|b_i - (A x)_i| / (|A| |x| + |b|)_i == |b_hat_i - (A_hat x_hat)_i| / (|A_hat| |x_hat| + |b_hat|)_i`,
/// also outputting `ax_hat = A_hat * x_hat` for immediate residual reuse (`r_hat = b_hat - ax_hat`).
#[allow(clippy::too_many_arguments)]
fn fast_scaled_berr_f64(
    a_orig: MatrixView<'_, f64>,
    b_orig: &[f64],
    col_scales: &[f64],
    a_hat_rm: &[f64],
    abs_a_hat_rm: &[f64],
    b_hat: &[f64],
    abs_b_hat: &[f64],
    x_hat: &[f64],
    x_out: &mut [f64],
    ax_hat: &mut [f64],
    abs_x_hat: &mut [f64],
    abs_ax_hat: &mut [f64],
) -> f64 {
    let n = b_hat.len();

    for i in 0..n {
        let xh = x_hat[i];
        let xo = xh / col_scales[i];

        if !xh.is_finite() || !xo.is_finite() || !b_orig[i].is_finite() {
            return f64::INFINITY;
        }

        x_out[i] = xo;
        abs_x_hat[i] = xh.abs();
    }

    gemv_row_major_f64(a_hat_rm, n, x_hat, ax_hat);
    gemv_row_major_f64(abs_a_hat_rm, n, abs_x_hat, abs_ax_hat);

    let mut worst = 0.0_f64;
    let mut needs_exact = false;

    for r in 0..n {
        let den = abs_ax_hat[r] + abs_b_hat[r];
        let num = (b_hat[r] - ax_hat[r]).abs();

        if !den.is_finite() || !num.is_finite() || den > 1e250 || (den > 0.0 && den < 1e-250) {
            needs_exact = true;
            break;
        }

        if den > 0.0 {
            worst = worst.max(num / den);
        } else if num > 0.0 {
            return f64::INFINITY;
        }
    }

    if needs_exact {
        return componentwise_backward_error(
            a_orig,
            VectorView::from_slice(b_orig),
            VectorView::from_slice(x_out),
        )
        .unwrap_or(f64::INFINITY);
    }

    worst
}

/// Fast cache-friendly `FP64` componentwise backward error `max_i |b_i - (Ax)_i| / (|A||x| + |b|)_i`,
/// falling back to exact adaptive [`componentwise_backward_error`] only when overflow/underflow
/// or zero denominator could compromise IEEE-754 `f64` evaluation.
fn fast_componentwise_berr_f64(
    a: MatrixView<'_, f64>,
    b: &[f64],
    x: &[f64],
    ax_buf: &mut [f64],
    abs_ax_buf: &mut [f64],
) -> f64 {
    let n = b.len();

    for i in 0..n {
        if !x[i].is_finite() || !b[i].is_finite() {
            return f64::INFINITY;
        }
    }

    ax_buf.fill(0.0);

    for (dst, &bi) in abs_ax_buf.iter_mut().zip(b) {
        *dst = bi.abs();
    }

    if let Some(data) = a.as_col_major_slice() {
        for (c, &xc) in x.iter().enumerate().take(n) {
            let axc = xc.abs();

            if axc == 0.0 {
                continue;
            }

            let col = &data[c * n..(c + 1) * n];

            for r in 0..n {
                let arc = col[r];
                ax_buf[r] = arc.mul_add(xc, ax_buf[r]);
                abs_ax_buf[r] = arc.abs().mul_add(axc, abs_ax_buf[r]);
            }
        }
    } else if let Some(data) = a.as_row_major_slice() {
        for r in 0..n {
            let row = &data[r * n..(r + 1) * n];
            let mut ax = 0.0_f64;
            let mut abs_ax = b[r].abs();

            for c in 0..n {
                let arc = row[c];
                ax = arc.mul_add(x[c], ax);
                abs_ax = arc.abs().mul_add(x[c].abs(), abs_ax);
            }

            ax_buf[r] = ax;
            abs_ax_buf[r] = abs_ax;
        }
    } else {
        for (c, &xc) in x.iter().enumerate().take(n) {
            let axc = xc.abs();

            if axc == 0.0 {
                continue;
            }

            for r in 0..n {
                let arc = a[(r, c)];
                ax_buf[r] = arc.mul_add(xc, ax_buf[r]);
                abs_ax_buf[r] = arc.abs().mul_add(axc, abs_ax_buf[r]);
            }
        }
    }

    let mut worst = 0.0_f64;
    let mut needs_exact = false;

    for r in 0..n {
        let den = abs_ax_buf[r];
        let num = (b[r] - ax_buf[r]).abs();

        if !den.is_finite() || !num.is_finite() || den > 1e250 || (den > 0.0 && den < 1e-250) {
            needs_exact = true;
            break;
        }

        if den > 0.0 {
            worst = worst.max(num / den);
        } else if num > 0.0 {
            return f64::INFINITY;
        }
    }

    if needs_exact {
        return componentwise_backward_error(
            a,
            VectorView::from_slice(b),
            VectorView::from_slice(x),
        )
        .unwrap_or(f64::INFINITY);
    }

    worst
}

/// Zero-allocation equilibrated `FP64` iterative refinement + preallocated `V`/`Z` two-pass DGKS
/// right-preconditioned GMRES-IR with `x_hat = 0` overshoot reset, writing the certified solution
/// directly into `x_out` and reusing all workspace slices in `ws`.
#[allow(clippy::too_many_arguments)]
fn refine_equilibrated_gmres_ir_into(
    a: MatrixView<'_, f64>,
    b: &[f64],
    x_out: &mut [f64],
    ws: &mut HipWmmaGmresIrWorkspace,
    options: HipWmmaGmresIrOptions,
    target_tol: f64,
    used_wmma: bool,
) -> Option<HipWmmaGmresIrReport> {
    let n = b.len();
    let m_sub = options.gmres_subspace.clamp(1, n);
    let a_hat_rm = &ws.a_hat_rm[..n * n];
    let abs_a_hat_rm = &mut ws.abs_a_hat_rm[..n * n];
    for (dst, &src) in abs_a_hat_rm.iter_mut().zip(a_hat_rm) {
        *dst = src.abs();
    }
    let abs_a_hat_rm: &[f64] = abs_a_hat_rm;
    let b_hat = &ws.b_hat[..n];
    let abs_b_hat = &mut ws.abs_b_hat[..n];
    for (dst, &src) in abs_b_hat.iter_mut().zip(b_hat) {
        *dst = src.abs();
    }
    let abs_b_hat: &[f64] = abs_b_hat;
    let col_scales = &ws.col_scales[..n];
    let lu64 = &ws.lu64[..n * n];
    let piv = &ws.piv[..n];
    let inv_diag = &ws.inv_diag[..n];

    let ax_buf = &mut ws.ax_buf[..n];
    let abs_x_buf = &mut ws.abs_x_buf[..n];
    let abs_ax_buf = &mut ws.abs_ax_buf[..n];
    let x_hat = &mut ws.x_hat[..n];
    let r_hat = &mut ws.r_hat[..n];
    let dx_hat = &mut ws.dx_hat[..n];
    let x_cand = &mut ws.x_cand[..n];
    let cand_ax_buf = &mut ws.cand_ax_buf[..n];

    // Tighten internal stop slightly (0.5 * target_tol) so exact Shewchuk verification is
    // strictly guaranteed `<= target_tol` even after FP64 residual rounding.
    let internal_tol = 0.5 * target_tol;
    let b_hat_norm = vec_norm2_f64(b_hat);

    if !b_hat_norm.is_finite() {
        return None;
    }

    let mut reset_to_zero = false;
    let mut berr: f64;
    let mut r_best_norm: f64;

    if apply_precond_blocked_f64(lu64, piv, inv_diag, n, b_hat, x_hat) {
        berr = fast_scaled_berr_f64(
            a,
            b,
            col_scales,
            a_hat_rm,
            abs_a_hat_rm,
            b_hat,
            abs_b_hat,
            x_hat,
            x_out,
            ax_buf,
            abs_x_buf,
            abs_ax_buf,
        );
        r_best_norm = residual_norm_f64_into(b_hat, ax_buf, r_hat);

        // First-step overshoot guard: if initial low-precision solve blows up or exceeds
        // `2 * ||b_hat||_2` (worse than `x_hat = 0`), reset `x_hat = 0` before GMRES-IR.
        if !berr.is_finite()
            || !r_best_norm.is_finite()
            || berr > 1.0
            || r_best_norm > 2.0 * b_hat_norm
        {
            x_hat.fill(0.0);
            ax_buf.fill(0.0);
            r_best_norm = b_hat_norm;
            berr = if b_hat_norm > 0.0 { 1.0 } else { 0.0 };
            reset_to_zero = true;
        }
    } else {
        x_hat.fill(0.0);
        ax_buf.fill(0.0);
        r_best_norm = b_hat_norm;
        berr = if b_hat_norm > 0.0 { 1.0 } else { 0.0 };
        reset_to_zero = true;
    }

    if berr <= internal_tol {
        if reset_to_zero {
            x_out.fill(0.0);
        }

        return Some(HipWmmaGmresIrReport {
            mode: HipWmmaGmresMode::WmmaIterativeRefinement,
            wmma_precision: options.wmma_precision,
            used_hip_wmma: used_wmma,
            ir_iterations: 0,
            gmres_iterations: 0,
            backward_error: berr,
            converged: true,
        });
    }

    // 3a. Classical FP64 iterative refinement (reuses `ax_buf` computed by `fast_scaled_berr_f64`).
    let mut ir_iters = 0usize;

    if !reset_to_zero {
        for step in 0..options.max_ir_steps {
            for i in 0..n {
                r_hat[i] = b_hat[i] - ax_buf[i];
            }

            if !apply_precond_blocked_f64(lu64, piv, inv_diag, n, r_hat, dx_hat) {
                break;
            }

            for i in 0..n {
                x_cand[i] = x_hat[i] + dx_hat[i];
            }

            let cand_berr = fast_scaled_berr_f64(
                a,
                b,
                col_scales,
                a_hat_rm,
                abs_a_hat_rm,
                b_hat,
                abs_b_hat,
                x_cand,
                x_out,
                cand_ax_buf,
                abs_x_buf,
                abs_ax_buf,
            );
            let cand_r_norm = residual_norm_f64_into(b_hat, cand_ax_buf, r_hat);
            ir_iters = step + 1;

            // Overshoot guard: reject non-finite candidates or residual blowup `> 2 * ||r_best||`.
            if !cand_berr.is_finite() || !cand_r_norm.is_finite() || cand_r_norm > 2.0 * r_best_norm
            {
                break;
            }

            if cand_berr < berr {
                x_hat.copy_from_slice(x_cand);
                ax_buf.copy_from_slice(cand_ax_buf);
                berr = cand_berr;
                r_best_norm = cand_r_norm;

                if berr <= internal_tol {
                    return Some(HipWmmaGmresIrReport {
                        mode: HipWmmaGmresMode::WmmaIterativeRefinement,
                        wmma_precision: options.wmma_precision,
                        used_hip_wmma: used_wmma,
                        ir_iterations: ir_iters,
                        gmres_iterations: 0,
                        backward_error: berr,
                        converged: true,
                    });
                }
            } else {
                break;
            }
        }
    }

    // 3b. Escalate to Carson–Higham right-preconditioned GMRES-IR (`A_hat * M^{-1} y = r_hat`)
    //     with contiguous preallocated `V`/`Z`, BLAS-2 `gemv`, and two-pass DGKS orthogonalization.
    let v_buf = &mut ws.v_buf[..n * (m_sub + 1)];
    let z_buf = &mut ws.z_buf[..n * m_sub];
    let h = &mut ws.h[..(m_sub + 1) * m_sub];
    let cs = &mut ws.cs[..m_sub];
    let sn = &mut ws.sn[..m_sub];
    let g = &mut ws.g[..m_sub + 1];
    let y = &mut ws.y[..m_sub];
    let dgks_corr = &mut ws.dgks_corr[..m_sub + 1];
    let mut total_gmres = 0usize;
    let mut stagnant_restarts = 0usize;
    let mut tried_zero_reset = reset_to_zero;

    for _restart in 0..options.max_gmres_restarts {
        for i in 0..n {
            r_hat[i] = b_hat[i] - ax_buf[i];
        }

        let beta = vec_norm2_f64(r_hat);

        if beta == 0.0 || !beta.is_finite() {
            break;
        }

        // Write `v_0 = r_hat / beta` into column 0 of preallocated `v_buf`.
        let inv_beta = 1.0 / beta;

        if inv_beta.is_finite() && inv_beta > 0.0 {
            for (dst, &rv) in v_buf[..n].iter_mut().zip(r_hat.iter()) {
                *dst = rv * inv_beta;
            }
        } else {
            for (dst, &rv) in v_buf[..n].iter_mut().zip(r_hat.iter()) {
                *dst = rv / beta;
            }
        }

        h.fill(0.0);
        cs.fill(0.0);
        sn.fill(0.0);
        g.fill(0.0);
        g[0] = beta;

        let mut k_done = 0usize;
        let mut arnoldi_failed = false;

        for j in 0..m_sub {
            let (v_prev, v_rest) = v_buf.split_at_mut((j + 1) * n);
            let vj = &v_prev[j * n..(j + 1) * n];
            let zj = &mut z_buf[j * n..(j + 1) * n];
            let w = &mut v_rest[..n];

            if !apply_precond_blocked_f64(lu64, piv, inv_diag, n, vj, zj) {
                arnoldi_failed = true;
                break;
            }

            gemv_row_major_f64(a_hat_rm, n, zj, w);

            let Some(h_next) = dgks_orthogonalize_column(v_prev, n, j, m_sub, w, h, dgks_corr)
            else {
                arnoldi_failed = true;
                break;
            };

            for i in 0..j {
                let t1 = cs[i] * h[i * m_sub + j] + sn[i] * h[(i + 1) * m_sub + j];
                let t2 = -sn[i] * h[i * m_sub + j] + cs[i] * h[(i + 1) * m_sub + j];
                h[i * m_sub + j] = t1;
                h[(i + 1) * m_sub + j] = t2;
            }

            let a_g = h[j * m_sub + j];
            let b_g = h[(j + 1) * m_sub + j];
            let r_g = a_g.hypot(b_g);

            if r_g > 0.0 {
                cs[j] = a_g / r_g;
                sn[j] = b_g / r_g;
                h[j * m_sub + j] = r_g;
                h[(j + 1) * m_sub + j] = 0.0;
                let g1 = cs[j] * g[j] + sn[j] * g[j + 1];
                let g2 = -sn[j] * g[j] + cs[j] * g[j + 1];
                g[j] = g1;
                g[j + 1] = g2;
            }

            k_done = j + 1;
            total_gmres += 1;

            if g[j + 1].abs() <= 1e-14 * beta || h_next == 0.0 {
                break;
            }
        }

        if arnoldi_failed || k_done == 0 {
            break;
        }

        let mut solve_ok = true;

        for i in (0..k_done).rev() {
            let mut s = g[i];

            for col in (i + 1)..k_done {
                s -= h[i * m_sub + col] * y[col];
            }

            let d = h[i * m_sub + i];

            if !d.is_finite() || d == 0.0 {
                solve_ok = false;
                break;
            }

            let yi = s / d;

            if !yi.is_finite() {
                solve_ok = false;
                break;
            }

            y[i] = yi;
        }

        if !solve_ok {
            break;
        }

        x_cand.copy_from_slice(x_hat);
        let z_cols = MatrixView::from_col_major(&z_buf[..k_done * n], n, k_done)
            .expect("valid Arnoldi Z basis");
        let _ = panel_gemv(
            z_cols,
            ConjTrans::NoTrans,
            VectorView::from_slice(&y[..k_done]),
            VectorViewMut::from_slice(x_cand),
            Accum::Add,
            1.0,
        );

        let cand_berr = fast_scaled_berr_f64(
            a,
            b,
            col_scales,
            a_hat_rm,
            abs_a_hat_rm,
            b_hat,
            abs_b_hat,
            x_cand,
            x_out,
            cand_ax_buf,
            abs_x_buf,
            abs_ax_buf,
        );
        let cand_r_norm = residual_norm_f64_into(b_hat, cand_ax_buf, r_hat);

        // Overshoot guard: reject `x_cand` if non-finite or `||r_cand|| > 2.0 * ||r_best||`.
        if !cand_berr.is_finite() || !cand_r_norm.is_finite() || cand_r_norm > 2.0 * r_best_norm {
            if !tried_zero_reset && berr > 1.0 {
                x_hat.fill(0.0);
                ax_buf.fill(0.0);
                r_best_norm = b_hat_norm;
                berr = if b_hat_norm > 0.0 { 1.0 } else { 0.0 };
                tried_zero_reset = true;
                continue;
            }

            break;
        }

        if cand_berr < berr || (cand_berr == berr && cand_r_norm < 0.5 * r_best_norm) {
            let prev_berr = berr;
            let prev_r = r_best_norm;
            x_hat.copy_from_slice(x_cand);
            ax_buf.copy_from_slice(cand_ax_buf);
            berr = cand_berr;
            r_best_norm = cand_r_norm;

            if berr <= internal_tol {
                return Some(HipWmmaGmresIrReport {
                    mode: HipWmmaGmresMode::WmmaGmresIr,
                    wmma_precision: options.wmma_precision,
                    used_hip_wmma: used_wmma,
                    ir_iterations: ir_iters,
                    gmres_iterations: total_gmres,
                    backward_error: berr,
                    converged: true,
                });
            }

            // Early escalation on slow FP8 residual decay (< 1.5x reduction per GMRES cycle)
            // so ill-conditioned systems transition rapidly to FP16 -> FP64!
            if options.wmma_precision == HipWmmaPrecision::Fp8E4m3 && berr > prev_berr * 0.67 {
                break;
            }

            if berr > 0.9 * prev_berr && r_best_norm > 0.9 * prev_r {
                stagnant_restarts += 1;

                if stagnant_restarts >= 2 {
                    break;
                }
            } else {
                stagnant_restarts = 0;
            }
        } else {
            break;
        }
    }

    if berr <= target_tol {
        for i in 0..n {
            x_out[i] = x_hat[i] / col_scales[i];
        }

        return Some(HipWmmaGmresIrReport {
            mode: if total_gmres > 0 {
                HipWmmaGmresMode::WmmaGmresIr
            } else {
                HipWmmaGmresMode::WmmaIterativeRefinement
            },
            wmma_precision: options.wmma_precision,
            used_hip_wmma: used_wmma,
            ir_iterations: ir_iters,
            gmres_iterations: total_gmres,
            backward_error: berr,
            converged: true,
        });
    }

    // Did not reach O(n * eps_64) in low-precision WMMA GMRES-IR -> escalate to FP64 direct LU.
    None
}

impl HipWmmaGmresIr {
    /// Solve dense `n x n` real system `a * x = b` to certified `O(n * eps_64)` backward error.
    ///
    /// For zero-allocation repeated solves reusing host and GPU workspaces plus cached
    /// [`HipGraphExec`] plans, prefer [`Self::solve_into`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is non-square, `b` length mismatches, or `a` is singular.
    pub fn solve(
        a: MatrixView<'_, f64>,
        b: &[f64],
        options: HipWmmaGmresIrOptions,
    ) -> Result<(Vec<f64>, HipWmmaGmresIrReport), SolveError> {
        let n = a.nrows();
        let mut x = vec![0.0_f64; n];
        let mut ws = HipWmmaGmresIrWorkspace::new_stateless();
        let report = Self::solve_into(a, b, &mut x, options, &mut ws)?;
        Ok((x, report))
    }

    /// Solve dense `n x n` real system `a * x = b` into caller-owned `x_out` using reusable
    /// [`HipWmmaGmresIrWorkspace`], allocating `0` heap bytes on warm repeated calls on both
    /// live `gfx1201` GPUs and `CAULDRUN_DISABLE_HIP=1` CPU fallbacks.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is non-square, `b`/`x_out` lengths mismatch, or `a` is singular.
    pub fn solve_into(
        a: MatrixView<'_, f64>,
        b: &[f64],
        x_out: &mut [f64],
        options: HipWmmaGmresIrOptions,
        ws: &mut HipWmmaGmresIrWorkspace,
    ) -> Result<HipWmmaGmresIrReport, SolveError> {
        let n = a.nrows();

        if a.ncols() != n {
            return Err(SolveError::NonSquare);
        }

        if b.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (b.len(), 1),
            });
        }

        if x_out.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x_out.len(), 1),
            });
        }

        if n == 0 {
            return Ok(HipWmmaGmresIrReport {
                mode: HipWmmaGmresMode::CpuFp64Fallback,
                wmma_precision: options.wmma_precision,
                used_hip_wmma: false,
                ir_iterations: 0,
                gmres_iterations: 0,
                backward_error: 0.0,
                converged: true,
            });
        }

        let m_sub = options.gmres_subspace.clamp(1, n);
        ws.ensure_host_capacity(n, m_sub);

        let target_tol = options
            .backward_tol
            .unwrap_or(64.0 * (n as f64) * f64::EPSILON);

        // Try RDNA 4 WMMA 4-precision (`FP8 -> FP16 -> FP32 -> FP64`) / 3-precision GMRES-IR
        // when HIP is available and n >= 16.
        if n >= 16
            && let Some((ctx, pipes)) = ws.resolve_hip_runtime()
        {
            if let Ok(Some(report)) =
                Self::try_wmma_gmres_ir_into(ctx, pipes, a, b, x_out, ws, options, target_tol)
            {
                return Ok(report);
            }
            // 4-precision cascade: if FP8 E4M3FN fails or shows slow residual decay on higher-kappa
            // matrices, escalate automatically to FP16 WMMA GMRES-IR before falling back to FP64.
            if options.wmma_precision == HipWmmaPrecision::Fp8E4m3 {
                let fp16_opts = HipWmmaGmresIrOptions {
                    wmma_precision: HipWmmaPrecision::Fp16,
                    ..options
                };
                if let Ok(Some(report)) =
                    Self::try_wmma_gmres_ir_into(ctx, pipes, a, b, x_out, ws, fp16_opts, target_tol)
                {
                    return Ok(report);
                }
            }
        }

        // Transparent zero-alloc Zen 5 FP64 direct LU fallback.
        ws.ensure_cpu_lu_scratch(n);
        let lu =
            ws.cpu_lu_ws
                .factor_with(a, LuOptions::default(), (Executor::Seq, &mut ws.cpu_mem))?;
        x_out.copy_from_slice(b);
        let x_view =
            MatrixViewMut::from_col_major(x_out, n, 1).map_err(|_| SolveError::OutOfRange)?;
        lu.solve_in_place(
            x_view,
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut ws.cpu_mem),
        )?;
        let berr =
            fast_componentwise_berr_f64(a, b, x_out, &mut ws.ax_buf[..n], &mut ws.abs_ax_buf[..n]);

        Ok(HipWmmaGmresIrReport {
            mode: HipWmmaGmresMode::CpuFp64Fallback,
            wmma_precision: options.wmma_precision,
            used_hip_wmma: false,
            ir_iterations: 0,
            gmres_iterations: 0,
            backward_error: berr,
            converged: berr <= target_tol,
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_blocked_lu_kernels(
        fl: &HipFlight,
        pipes: &'static WmmaPipelines,
        dev_a: &HipBuffer,
        dev_piv: &HipBuffer,
        dev_swaps: &HipBuffer,
        dev_ok: &HipBuffer,
        dev_cfg: &HipBuffer,
        dev_l21_packed: &HipBuffer,
        dev_u12_packed: &HipBuffer,
        args: &mut HipKernelArgs,
        n: usize,
        nb: usize,
        precision: HipWmmaPrecision,
    ) -> Result<bool, HipError> {
        let (pack_panel_pipe, gemm_packed_pipe, wmma_block_threads, ld_align) = match precision {
            HipWmmaPrecision::Fp16 => (&pipes.pack_panel_f16, &pipes.gemm_f16_u16, 256u32, 8usize),
            HipWmmaPrecision::Bf16 => {
                (&pipes.pack_panel_bf16, &pipes.gemm_bf16_u16, 256u32, 8usize)
            }
            HipWmmaPrecision::Fp8E4m3 => {
                (&pipes.pack_panel_fp8, &pipes.gemm_fp8_u8, 128u32, 16usize)
            }
        };

        let n_u32 = n as u32;
        let blk_init = pipes.lu_init_piv.recommended_1d_block_size(n);
        let blk_swap = pipes.lu_apply_swaps.recommended_1d_block_size(n);
        let max_trsm_blk = pipes.lu_trsm_u12.max_threads_per_block().max(32) as u32;
        let mut used_wmma = false;

        args.clear();
        args.push_buffer(dev_piv)
            .push_buffer(dev_ok)
            .push_pod(&n_u32);
        // SAFETY: Caller guarantees device buffers remain live through `fl` or graph completion.
        unsafe {
            fl.launch(
                &pipes.lu_init_piv,
                Dim3::grid_1d_for(n_u32, blk_init),
                Dim3::new_1d(blk_init),
                0,
                args,
            )?;
        }

        let mut k0 = 0usize;

        while k0 < n {
            let kb = nb.min(n - k0);
            let k1 = k0 + kb;
            let rows = n - k0;

            let panel_param = LuPanelParams {
                n: n_u32,
                k0: k0 as u32,
                kb: kb as u32,
                rows: rows as u32,
            };

            args.clear();
            args.push_buffer(dev_a)
                .push_buffer(dev_swaps)
                .push_buffer(dev_piv)
                .push_buffer(dev_ok)
                .push_buffer(dev_cfg)
                .push_pod(&panel_param);
            // SAFETY: Device buffers validated and kept live through flight/graph completion.
            unsafe {
                fl.launch(
                    &pipes.lu_factor_panel,
                    Dim3::new_1d(1),
                    Dim3::new_1d(256),
                    0,
                    args,
                )?;
            }

            args.clear();
            args.push_buffer(dev_a)
                .push_buffer(dev_swaps)
                .push_buffer(dev_ok)
                .push_pod(&panel_param);
            // SAFETY: Device buffers validated and kept live through flight/graph completion.
            unsafe {
                fl.launch(
                    &pipes.lu_apply_swaps,
                    Dim3::grid_1d_for(n_u32, blk_swap),
                    Dim3::new_1d(blk_swap),
                    0,
                    args,
                )?;
            }

            if k1 < n {
                let rem = n - k1;

                if kb > 1 {
                    let blk_trsm = if kb <= 64 {
                        64u32.min(max_trsm_blk)
                    } else {
                        32u32.min(max_trsm_blk)
                    };
                    let lds_trsm = if kb <= 128 {
                        (((kb * (kb - 1)) / 2 + kb * (blk_trsm as usize)) * 4) as u32
                    } else {
                        0u32
                    };
                    args.clear();
                    args.push_buffer(dev_a)
                        .push_buffer(dev_ok)
                        .push_pod(&panel_param);
                    // SAFETY: Dynamic LDS <= 48.9 KiB <= 64 KiB; buffers stay live.
                    unsafe {
                        fl.launch(
                            &pipes.lu_trsm_u12,
                            Dim3::grid_1d_for(rem as u32, blk_trsm),
                            Dim3::new_1d(blk_trsm),
                            lds_trsm,
                            args,
                        )?;
                    }
                }

                let off_l21 = (k1 * n + k0) * 4;
                let off_u12 = (k0 * n + k1) * 4;
                let off_a22 = (k1 * n + k1) * 4;
                let l21_ld = kb.next_multiple_of(ld_align);
                let u12_ld = rem.next_multiple_of(ld_align);

                // Pre-pack skinny `L21` (rem x kb) and `U12` (kb x rem) ONCE into 16-byte
                // aligned `u16`/`u8` panels so `gemm_{f16_u16,bf16_u16,fp8_u8}` skips per-tile
                // conversion ALU across every trailing Schur tile.
                let l21_pack = PackPanelParams {
                    rows: rem as u32,
                    cols: kb as u32,
                    src_ld: n_u32,
                    dst_ld: l21_ld as u32,
                };
                let l21_total = rem * l21_ld;
                let blk_l21 = pack_panel_pipe.recommended_1d_block_size(l21_total);
                args.clear();
                args.push_buffer_offset(dev_a, off_l21)?
                    .push_buffer(dev_l21_packed)
                    .push_buffer(dev_ok)
                    .push_pod(&l21_pack);
                // SAFETY: Sub-offsets and packed panel sizes validated in workspace setup.
                unsafe {
                    fl.launch(
                        pack_panel_pipe,
                        Dim3::grid_1d_for(l21_total as u32, blk_l21),
                        Dim3::new_1d(blk_l21),
                        0,
                        args,
                    )?;
                }

                let u12_pack = PackPanelParams {
                    rows: kb as u32,
                    cols: rem as u32,
                    src_ld: n_u32,
                    dst_ld: u12_ld as u32,
                };
                let u12_total = kb * u12_ld;
                let blk_u12 = pack_panel_pipe.recommended_1d_block_size(u12_total);
                args.clear();
                args.push_buffer_offset(dev_a, off_u12)?
                    .push_buffer(dev_u12_packed)
                    .push_buffer(dev_ok)
                    .push_pod(&u12_pack);
                // SAFETY: Sub-offsets and packed panel sizes validated in workspace setup.
                unsafe {
                    fl.launch(
                        pack_panel_pipe,
                        Dim3::grid_1d_for(u12_total as u32, blk_u12),
                        Dim3::new_1d(blk_u12),
                        0,
                        args,
                    )?;
                }

                let wmma_params = WmmaGemmParams {
                    m: rem as u32,
                    n: rem as u32,
                    k: kb as u32,
                    lda: l21_ld as u32,
                    ldb: u12_ld as u32,
                    ldc: n_u32,
                    alpha: -1.0,
                    beta: 1.0,
                };
                args.clear();
                args.push_buffer(dev_l21_packed)
                    .push_buffer(dev_u12_packed)
                    .push_buffer_offset(dev_a, off_a22)?
                    .push_pod(&wmma_params);
                let gx = (rem as u32).div_ceil(128);
                let gy = (rem as u32).div_ceil(128);
                // SAFETY: Packed panels and trailing A22 sub-offset stay live through completion.
                unsafe {
                    fl.launch(
                        gemm_packed_pipe,
                        Dim3::new_2d(gx, gy),
                        Dim3::new_1d(wmma_block_threads),
                        0,
                        args,
                    )?;
                }
                used_wmma = true;
            }

            k0 = k1;
        }

        Ok(used_wmma)
    }

    #[allow(clippy::too_many_arguments)]
    fn factor_gpu_f32_wmma_into(
        ctx: &'static HipContext,
        pipes: &'static WmmaPipelines,
        ws: &mut HipWmmaGmresIrWorkspace,
        n: usize,
        nb: usize,
        precision: HipWmmaPrecision,
        factor_scale: f64,
        max_abs_scaled: f64,
    ) -> Result<Option<bool>, HipError> {
        let enable_graph_cache = ws.enable_graph_cache;
        let _ = ws.ensure_gpu_workspace(ctx, n, nb)?;
        let gpu = ws.gpu.as_mut().expect("gpu workspace initialized");
        let mat_bytes = n * n * 4;
        let piv_bytes = n * 4;
        let cfg_bytes = std::mem::size_of::<LuPanelCfg>();
        let used_wmma = nb < n;

        {
            let a_rm = gpu.pin_a.as_mut_slice::<f32>(n * n);
            let a_hat_rm = &ws.a_hat_rm[..n * n];
            let mut fin_chk = 0.0_f32;

            if factor_scale == 1.0 {
                for (dst, &src) in a_rm.iter_mut().zip(a_hat_rm) {
                    let v = src as f32;
                    fin_chk += finite_zero_f32(v);
                    *dst = v;
                }
            } else {
                for (dst, &src) in a_rm.iter_mut().zip(a_hat_rm) {
                    let v = (src * factor_scale) as f32;
                    fin_chk += finite_zero_f32(v);
                    *dst = v;
                }
            }

            if fin_chk != 0.0 {
                return Ok(None);
            }
        }

        let (tiny_piv, tiny_pert) = pivot_perturbation_thresholds(max_abs_scaled);
        gpu.pin_cfg.as_mut_slice::<LuPanelCfg>(1)[0] = LuPanelCfg {
            tiny_piv,
            tiny_pert,
            allow_pivot_perturbation: 1,
            _pad: 0,
        };

        let slot = wmma_prec_slot(precision);
        if enable_graph_cache && ctx.supports_graphs() {
            let hit = matches!(
                gpu.graphs[slot],
                Some((cn, cnb, _)) if cn == n && cnb == nb
            );
            if !hit {
                gpu.graphs[slot] = None;
                let _cap_guard = hip_graph_capture_guard();
                let captured = ctx
                    .capture_graph(|cap| {
                        // SAFETY: Captured buffers belong to `gpu` and outlive `gpu.graphs[slot]`.
                        unsafe {
                            Self::enqueue_blocked_lu_kernels(
                                cap,
                                pipes,
                                &gpu.dev_a,
                                &gpu.dev_piv,
                                &gpu.dev_swaps,
                                &gpu.dev_ok,
                                &gpu.dev_cfg,
                                &gpu.dev_l21_packed,
                                &gpu.dev_u12_packed,
                                &mut gpu.kernel_args,
                                n,
                                nb,
                                precision,
                            )
                            .map(|_| ())
                        }
                    })
                    .and_then(|g| g.instantiate());
                if let Ok(exec) = captured {
                    let _ = exec.upload(gpu.flight.flight());
                    let _ = gpu.flight.flight().synchronize();
                    gpu.graphs[slot] = Some((n, nb, exec));
                }
            }
        }

        // Single-flight 100% GPU-resident blocked LU: ZERO intermediate PCIe transfers or syncs!
        let fl = gpu.flight.flight();
        // SAFETY: All arena leases live inside `gpu` and synchronize below before host reads.
        unsafe {
            fl.upload_async(&gpu.pin_a, &mut gpu.dev_a, mat_bytes)?;
            fl.upload_async(&gpu.pin_cfg, &mut gpu.dev_cfg, cfg_bytes)?;

            if let Some((cn, cnb, ref exec)) = gpu.graphs[slot]
                && cn == n
                && cnb == nb
            {
                exec.launch(fl)?;
            } else {
                Self::enqueue_blocked_lu_kernels(
                    fl,
                    pipes,
                    &gpu.dev_a,
                    &gpu.dev_piv,
                    &gpu.dev_swaps,
                    &gpu.dev_ok,
                    &gpu.dev_cfg,
                    &gpu.dev_l21_packed,
                    &gpu.dev_u12_packed,
                    &mut gpu.kernel_args,
                    n,
                    nb,
                    precision,
                )?;
            }

            fl.download_async(&gpu.dev_a, &mut gpu.pin_a, mat_bytes)?;
            fl.download_async(&gpu.dev_piv, &mut gpu.pin_piv, piv_bytes)?;
            fl.download_async(&gpu.dev_ok, &mut gpu.pin_ok, 4)?;
        }

        fl.synchronize()?;
        gpu.flight.mark_clean();

        if gpu.pin_ok.as_slice::<u32>(1)[0] == 0 {
            return Ok(None);
        }

        for (dst, &p) in ws.piv[..n].iter_mut().zip(gpu.pin_piv.as_slice::<u32>(n)) {
            *dst = p as usize;
        }
        let lu32 = gpu.pin_a.as_slice::<f32>(n * n);
        if !unscale_and_widen_lu32_into(
            lu32,
            n,
            factor_scale,
            &mut ws.lu64[..n * n],
            &mut ws.inv_diag[..n],
        ) {
            return Ok(None);
        }

        Ok(Some(used_wmma))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_wmma_gmres_ir_into(
        ctx: &'static HipContext,
        pipes: &'static WmmaPipelines,
        a: MatrixView<'_, f64>,
        b: &[f64],
        x_out: &mut [f64],
        ws: &mut HipWmmaGmresIrWorkspace,
        options: HipWmmaGmresIrOptions,
        target_tol: f64,
    ) -> Result<Option<HipWmmaGmresIrReport>, HipError> {
        let n = a.nrows();

        // 1. Fast cache-friendly power-of-two FP64 Ruiz equilibration: A_hat = D_r^{-1} A D_c^{-1}.
        if !ruiz_equilibrate_row_major_f64_into(a, options.ruiz_sweeps, ws) {
            return Ok(None);
        }

        for i in 0..n {
            ws.b_hat[i] = b[i] / ws.row_scales[i];
        }

        let Some((primary_scale, max_abs)) =
            compute_higham_scale(options.wmma_precision, &ws.row_max[..n])
        else {
            return Ok(None);
        };

        let nb = options.block_size.max(16).next_multiple_of(16).min(128);

        // 2. GPU-resident blocked LU with Higham `theta` FP16 scaling (+ conservative backoff if
        //    element growth overflows FP16 on the first attempt).
        let mut factored = Self::factor_gpu_f32_wmma_into(
            ctx,
            pipes,
            ws,
            n,
            nb,
            options.wmma_precision,
            primary_scale,
            max_abs * primary_scale,
        )?;

        if factored.is_none()
            && matches!(
                options.wmma_precision,
                HipWmmaPrecision::Fp16 | HipWmmaPrecision::Fp8E4m3
            )
        {
            let backoff_scale = 1.0 / max_abs;

            if backoff_scale.is_finite()
                && backoff_scale > 0.0
                && (backoff_scale - primary_scale).abs() > 1e-12 * primary_scale.abs().max(1.0)
            {
                factored = Self::factor_gpu_f32_wmma_into(
                    ctx,
                    pipes,
                    ws,
                    n,
                    nb,
                    options.wmma_precision,
                    backoff_scale,
                    1.0,
                )?;
            }
        }

        let Some(used_wmma) = factored else {
            return Ok(None);
        };

        // 3. Certified FP64 IR + preallocated V/Z two-pass DGKS right-preconditioned GMRES-IR.
        Ok(refine_equilibrated_gmres_ir_into(
            a, b, x_out, ws, options, target_tol, used_wmma,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_matrix::Mat;

    fn ruiz_equilibrate_row_major_f64(
        a: MatrixView<'_, f64>,
        sweeps: usize,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let n = a.nrows();
        let mut ws = HipWmmaGmresIrWorkspace::new_stateless();
        ws.ensure_host_capacity(n, 1);
        if !ruiz_equilibrate_row_major_f64_into(a, sweeps, &mut ws) {
            return None;
        }
        Some((
            ws.a_hat_rm[..n * n].to_vec(),
            ws.row_scales[..n].to_vec(),
            ws.col_scales[..n].to_vec(),
        ))
    }

    fn unscale_and_widen_lu32(
        lu32: &[f32],
        n: usize,
        factor_scale: f64,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut lu64 = vec![0.0_f64; n * n];
        let mut inv_diag = vec![0.0_f64; n];
        if !unscale_and_widen_lu32_into(lu32, n, factor_scale, &mut lu64, &mut inv_diag) {
            return None;
        }
        Some((lu64, inv_diag))
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_equilibrated_gmres_ir(
        a: MatrixView<'_, f64>,
        b: &[f64],
        a_hat_rm: &[f64],
        col_scales: &[f64],
        b_hat: &[f64],
        lu64: &[f64],
        piv: &[usize],
        inv_diag: &[f64],
        options: HipWmmaGmresIrOptions,
        target_tol: f64,
        used_wmma: bool,
    ) -> Option<(Vec<f64>, HipWmmaGmresIrReport)> {
        let n = b.len();
        let m_sub = options.gmres_subspace.clamp(1, n);
        let mut ws = HipWmmaGmresIrWorkspace::new_stateless();
        ws.ensure_host_capacity(n, m_sub);
        ws.a_hat_rm[..n * n].copy_from_slice(a_hat_rm);
        ws.col_scales[..n].copy_from_slice(col_scales);
        ws.b_hat[..n].copy_from_slice(b_hat);
        ws.lu64[..n * n].copy_from_slice(lu64);
        ws.piv[..n].copy_from_slice(piv);
        ws.inv_diag[..n].copy_from_slice(inv_diag);
        let mut x = vec![0.0_f64; n];
        let rep = refine_equilibrated_gmres_ir_into(
            a, b, &mut x, &mut ws, options, target_tol, used_wmma,
        )?;
        Some((x, rep))
    }

    /// Quantize an `f32` value to IEEE-754 binary16 range & 10-bit mantissa (returns `f32::INFINITY`
    /// on FP16 overflow and flushes tiny subnormals just like hardware FP16 WMMA inputs).
    fn quantize_f16_sim(x: f32) -> f32 {
        let bits = gemmstone_kernels::f32_to_f16_bits(x);
        gemmstone_kernels::f16_bits_to_f32(bits)
    }

    /// Quantize an `f32` value to BF16 (7-bit mantissa, full FP32 exponent).
    fn quantize_bf16_sim(x: f32) -> f32 {
        let bits = gemmstone_kernels::f32_to_bf16_bits(x);
        gemmstone_kernels::bf16_bits_to_f32(bits)
    }

    /// CPU low-precision blocked LU simulator mirroring `lu_factor_panel_f32` (including safe
    /// diagonal perturbation) and `FP16`/`BF16`/`FP8` quantized Schur complement updates.
    fn factor_lowprec_cpu_sim(
        a_scaled: &[f32],
        n: usize,
        precision: HipWmmaPrecision,
        max_abs_scaled: f64,
        allow_pivot_perturbation: bool,
    ) -> Option<(Vec<f32>, Vec<usize>, usize)> {
        let mut a = a_scaled.to_vec();
        let mut piv: Vec<usize> = (0..n).collect();
        let (tiny_piv, tiny_pert) = pivot_perturbation_thresholds(max_abs_scaled);
        let mut perturbed_pivots = 0usize;
        let q = |v: f32| match precision {
            HipWmmaPrecision::Fp16 => quantize_f16_sim(v),
            HipWmmaPrecision::Bf16 => quantize_bf16_sim(v),
            HipWmmaPrecision::Fp8E4m3 => fp8_e4m3_to_f32(f32_to_fp8_e4m3(v)),
        };

        for k in 0..n {
            let mut best_v = -1.0_f32;
            let mut best_r = k;

            for r in k..n {
                let v = a[r * n + k].abs();

                if !v.is_finite() {
                    return None;
                }

                if v > best_v {
                    best_v = v;
                    best_r = r;
                }
            }

            if !best_v.is_finite() || best_v == 0.0 {
                return None;
            }

            let mut piv_val = a[best_r * n + k];

            if best_v < tiny_piv {
                if allow_pivot_perturbation && tiny_pert > 0.0 {
                    piv_val = tiny_pert.copysign(piv_val);
                    a[best_r * n + k] = piv_val;
                    perturbed_pivots += 1;
                } else {
                    return None;
                }
            }

            let inv_p = 1.0_f32 / piv_val;

            if !inv_p.is_finite() || inv_p == 0.0 {
                return None;
            }

            if best_r != k {
                piv.swap(k, best_r);

                for c in 0..n {
                    a.swap(k * n + c, best_r * n + c);
                }
            }

            for r in (k + 1)..n {
                let mult = q(a[r * n + k] * inv_p);

                if !mult.is_finite() {
                    return None;
                }

                a[r * n + k] = mult;

                for c in (k + 1)..n {
                    let ukc = q(a[k * n + c]);
                    let updated = (-mult).mul_add(ukc, a[r * n + c]);

                    if !updated.is_finite() {
                        return None;
                    }

                    a[r * n + c] = updated;
                }
            }
        }

        Some((a, piv, perturbed_pivots))
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }

    #[test]
    fn higham_theta_fp16_scaling_prevents_overflow_and_underflow() {
        let n = 32usize;
        let target_tol = 64.0 * (n as f64) * f64::EPSILON;
        let mut seed = 0x1122_3344_5566_7788_u64;

        // Test both overflow-prone (`1e6`, well above FP16_MAX = 65504) and underflow-prone
        // (`1e-6`, deep in FP16 subnormal range) un-equilibrated matrices!
        for &global_scale in &[1.0e6_f64, 1.0e-6_f64] {
            let mut a = Mat::<f64>::zeros(n, n);

            for r in 0..n {
                for c in 0..n {
                    a[(r, c)] = lcg(&mut seed) * 0.1 * global_scale;
                }

                a[(r, r)] += 4.0 * global_scale;
            }

            let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed) * global_scale).collect();
            let (a_hat_rm, row_scales, col_scales) =
                ruiz_equilibrate_row_major_f64(a.view(), 0).expect("no-ruiz copy");
            let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();

            let (scale_f16, max_abs) =
                compute_higham_scale(HipWmmaPrecision::Fp16, &a_hat_rm).expect("higham scale");
            assert!(
                (max_abs * scale_f16 - FP16_THETA_MAX).abs() <= 1e-6 * FP16_THETA_MAX,
                "expected Higham theta=0.1 scaling to map max_abs to {FP16_THETA_MAX}, got {}",
                max_abs * scale_f16
            );

            let a_scaled: Vec<f32> = a_hat_rm.iter().map(|&v| (v * scale_f16) as f32).collect();
            let (lu32, piv, _) = factor_lowprec_cpu_sim(
                &a_scaled,
                n,
                HipWmmaPrecision::Fp16,
                max_abs * scale_f16,
                true,
            )
            .expect("FP16 scaled LU must succeed without overflow or underflow");
            let (lu64, inv_diag) = unscale_and_widen_lu32(&lu32, n, scale_f16).expect("unscale LU");

            let opts = HipWmmaGmresIrOptions {
                wmma_precision: HipWmmaPrecision::Fp16,
                ruiz_sweeps: 0,
                ..Default::default()
            };
            let (x, rep) = refine_equilibrated_gmres_ir(
                a.view(),
                &b,
                &a_hat_rm,
                &col_scales,
                &b_hat,
                &lu64,
                &piv,
                &inv_diag,
                opts,
                target_tol,
                false,
            )
            .expect("GMRES-IR must converge after Higham FP16 scaling");

            assert!(rep.converged && rep.backward_error <= target_tol);
            let verified = componentwise_backward_error(
                a.view(),
                VectorView::from_slice(&b),
                VectorView::from_slice(&x),
            )
            .expect("verified berr");
            assert!(
                verified <= target_tol,
                "global_scale={global_scale:.1e}: verified berr={verified:.3e} > {target_tol:.3e}"
            );
        }
    }

    #[test]
    fn safe_diagonal_perturbation_recovers_near_zero_pivot_but_rejects_singular_zero_column() {
        let n = 16usize;
        let target_tol = 64.0 * (n as f64) * f64::EPSILON;
        let mut seed = 0xAABB_CCDD_EEFF_0011_u64;

        // 1. Truly singular matrix with an exact zero column MUST be rejected even when
        //    `allow_pivot_perturbation = true`.
        let mut singular = vec![0.0_f32; n * n];

        for r in 0..n {
            if r != 5 {
                singular[r * n + r] = 2.0;
            }
        }

        assert!(
            factor_lowprec_cpu_sim(&singular, n, HipWmmaPrecision::Bf16, 2.0, true).is_none(),
            "truly singular zero column must still be rejected"
        );

        // 2. Non-singular matrix with one tiny 1e-12 diagonal entry (< tiny_piv = 1e-10):
        //    rejected when perturbation disabled, recovered via GMRES-IR when enabled!
        let mut a = Mat::<f64>::zeros(n, n);

        for r in 0..n {
            for c in 0..n {
                a[(r, c)] = lcg(&mut seed) * 0.02;
            }

            a[(r, r)] = if r == 7 { 1.0e-12 } else { 3.0 };
        }

        // Zero out off-diagonals in column 7 so partial pivoting picks the 1e-12 diagonal pivot.
        for r in 0..n {
            if r != 7 {
                a[(r, 7)] = 0.0;
            }
        }

        let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let (a_hat_rm, row_scales, col_scales) =
            ruiz_equilibrate_row_major_f64(a.view(), 0).expect("copy");
        let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();
        let a32: Vec<f32> = a_hat_rm.iter().map(|&v| v as f32).collect();

        assert!(
            factor_lowprec_cpu_sim(&a32, n, HipWmmaPrecision::Bf16, 3.0, false).is_none(),
            "tiny 1e-12 pivot should fail without safe diagonal perturbation"
        );

        let (lu32, piv, perturbed) =
            factor_lowprec_cpu_sim(&a32, n, HipWmmaPrecision::Bf16, 3.0, true)
                .expect("safe diagonal perturbation should rescue tiny pivot");
        assert!(perturbed >= 1, "expected at least one perturbed pivot");

        let (lu64, inv_diag) = unscale_and_widen_lu32(&lu32, n, 1.0).expect("widen");
        let opts = HipWmmaGmresIrOptions {
            wmma_precision: HipWmmaPrecision::Bf16,
            ruiz_sweeps: 0,
            max_gmres_restarts: 4,
            gmres_subspace: 16,
            ..Default::default()
        };
        let (x, rep) = refine_equilibrated_gmres_ir(
            a.view(),
            &b,
            &a_hat_rm,
            &col_scales,
            &b_hat,
            &lu64,
            &piv,
            &inv_diag,
            opts,
            target_tol,
            false,
        )
        .expect("GMRES-IR must recover full FP64 accuracy from perturbed low-prec preconditioner");

        assert!(rep.converged && rep.backward_error <= target_tol);
        let verified = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .expect("verified berr");
        assert!(verified <= target_tol, "verified={verified:.3e}");
    }

    #[test]
    fn overshoot_reset_to_zero_recovers_when_initial_preconditioner_blows_up() {
        let n = 24usize;
        let target_tol = 64.0 * (n as f64) * f64::EPSILON;
        let mut seed = 0x5566_7788_99AA_BBCC_u64;

        let mut a = Mat::<f64>::zeros(n, n);

        for r in 0..n {
            for c in 0..n {
                a[(r, c)] = lcg(&mut seed) * 0.1;
            }

            a[(r, r)] += 5.0;
        }

        let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let (a_hat_rm, row_scales, col_scales) =
            ruiz_equilibrate_row_major_f64(a.view(), 3).expect("ruiz");
        let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();

        // Build a grossly mis-scaled diagonal preconditioner (`inv_diag = 1000 * diag^-1`)
        // whose first solve `x_hat = M^{-1} b_hat` massively overshoots `||r|| > 2 * ||b_hat||`!
        let mut lu64 = vec![0.0_f64; n * n];
        let mut inv_diag = vec![0.0_f64; n];
        let piv: Vec<usize> = (0..n).collect();

        for i in 0..n {
            let d = a_hat_rm[i * n + i] * 1.0e-3;
            lu64[i * n + i] = d;
            inv_diag[i] = 1.0 / d;
        }

        let opts = HipWmmaGmresIrOptions {
            wmma_precision: HipWmmaPrecision::Fp16,
            max_ir_steps: 4,
            max_gmres_restarts: 4,
            gmres_subspace: n,
            ..Default::default()
        };
        let (x, rep) = refine_equilibrated_gmres_ir(
            a.view(),
            &b,
            &a_hat_rm,
            &col_scales,
            &b_hat,
            &lu64,
            &piv,
            &inv_diag,
            opts,
            target_tol,
            false,
        )
        .expect("x_hat = 0 overshoot reset + GMRES-IR must recover full FP64 accuracy");

        assert_eq!(rep.mode, HipWmmaGmresMode::WmmaGmresIr);
        assert_eq!(
            rep.ir_iterations, 0,
            "first-step blowup should reset x_hat=0 and go directly to GMRES-IR"
        );
        assert!(rep.gmres_iterations > 0);
        assert!(rep.converged && rep.backward_error <= target_tol);

        let verified = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .expect("verified berr");
        assert!(verified <= target_tol, "verified={verified:.3e}");
    }

    #[test]
    fn dgks_two_pass_preserves_machine_orthogonality_on_near_collinear_vectors() {
        let n = 64usize;
        let m_sub = 16usize;
        let mut v_buf = vec![0.0_f64; n * (m_sub + 1)];
        let mut h = vec![0.0_f64; (m_sub + 1) * m_sub];
        let mut dgks_corr = vec![0.0_f64; m_sub + 1];

        // Start with normalized `v_0` and feed nearly collinear vectors (`v_0 + 1e-7 * e_k`)
        // that cause severe single-pass CGS orthogonality loss without DGKS pass 2.
        v_buf[..n].fill(1.0 / (n as f64).sqrt());

        for j in 0..m_sub {
            let (v_prev, v_rest) = v_buf.split_at_mut((j + 1) * n);
            let w = &mut v_rest[..n];
            w.copy_from_slice(&v_prev[..n]);
            w[j + 1] += 1.0e-7;
            let h_next = dgks_orthogonalize_column(v_prev, n, j, m_sub, w, &mut h, &mut dgks_corr)
                .expect("dgks");
            assert!(h_next > 0.0);
        }

        let mut max_orth_err = 0.0_f64;

        for i in 0..=m_sub {
            let vi = &v_buf[i * n..(i + 1) * n];

            for k in 0..=m_sub {
                let vk = &v_buf[k * n..(k + 1) * n];
                let dot = dot_conj_contiguous(vi, vk);
                let expected = if i == k { 1.0 } else { 0.0 };
                max_orth_err = max_orth_err.max((dot - expected).abs());
            }
        }

        assert!(
            max_orth_err < 1.0e-13,
            "DGKS orthogonality loss too large: ||V^T V - I||_inf = {max_orth_err:.3e}"
        );
    }

    #[test]
    fn ill_conditioned_kappa_1e8_converges_via_dgks_gmres_ir() {
        let n = 48usize;
        let target_tol = 64.0 * (n as f64) * f64::EPSILON;
        let mut seed = 0xFEED_FACE_CAFE_1234_u64;

        // Build graded ill-conditioned matrix with kappa ~ 1e8.
        let mut a = Mat::<f64>::zeros(n, n);

        for r in 0..n {
            let s = 10.0_f64.powf(-8.0 * (r as f64) / ((n - 1) as f64));

            for c in 0..n {
                a[(r, c)] = lcg(&mut seed) * 0.05 * s;
            }

            a[(r, r)] += 2.0 * s;
        }

        // Mix rows/columns with a well-conditioned orthogonal-like shear so Ruiz alone cannot
        // completely remove the 1e8 conditioning gap.
        let mut a_mixed = Mat::<f64>::zeros(n, n);

        for r in 0..n {
            for c in 0..n {
                let mut acc = a[(r, c)];

                if r + 1 < n {
                    acc += 0.35 * a[(r + 1, c)];
                }

                if c > 0 {
                    acc += 0.25 * a[(r, c - 1)];
                }

                a_mixed[(r, c)] = acc;
            }
        }

        let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let (a_hat_rm, row_scales, col_scales) =
            ruiz_equilibrate_row_major_f64(a_mixed.view(), 5).expect("ruiz");
        let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();
        let (scale_f16, max_abs) =
            compute_higham_scale(HipWmmaPrecision::Fp16, &a_hat_rm).expect("scale");
        let a_scaled: Vec<f32> = a_hat_rm.iter().map(|&v| (v * scale_f16) as f32).collect();

        let (lu32, piv, _) = factor_lowprec_cpu_sim(
            &a_scaled,
            n,
            HipWmmaPrecision::Fp16,
            max_abs * scale_f16,
            true,
        )
        .expect("lowprec LU");
        let (lu64, inv_diag) = unscale_and_widen_lu32(&lu32, n, scale_f16).expect("widen");
        let opts = HipWmmaGmresIrOptions {
            wmma_precision: HipWmmaPrecision::Fp16,
            max_ir_steps: 4,
            max_gmres_restarts: 4,
            gmres_subspace: 24,
            ..Default::default()
        };

        let (x, rep) = refine_equilibrated_gmres_ir(
            a_mixed.view(),
            &b,
            &a_hat_rm,
            &col_scales,
            &b_hat,
            &lu64,
            &piv,
            &inv_diag,
            opts,
            target_tol,
            false,
        )
        .expect("DGKS GMRES-IR should converge on kappa ~ 1e8 system");

        assert!(rep.converged && rep.backward_error <= target_tol);
        let verified = componentwise_backward_error(
            a_mixed.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .expect("verified berr");
        assert!(verified <= target_tol, "verified={verified:.3e}");
    }
}
