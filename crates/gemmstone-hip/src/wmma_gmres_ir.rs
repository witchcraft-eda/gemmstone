//! RDNA 4 (`gfx12`) hardware `FP16`/`BF16` WMMA (`16x16x16`) LDS-double-buffered `128x128x32`
//! register-blocked matrix multiplication ([`HipWmmaGemm`]) and GPU-resident 3-precision GMRES-IR
//! ([`HipWmmaGmresIr`]: `FP16`/`BF16` WMMA blocked LU trailing Schur updates in VRAM paired with
//! `FP32` panel pivots and Zen 5 `FP64` Ruiz equilibration & right-preconditioned GMRES-IR),
//! certifying `O(n * eps_64)` componentwise backward error with transparent CPU `FP64` fallback.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight, HipKernelArgs,
    HipPipeline, HipPod, hip_disabled_by_env,
};
use gemmstone_core::{
    Accum, Executor, MatrixView, MemBuffer, MemStack, SolveError, VectorView, VectorViewMut,
};
use gemmstone_dense::{ConjTrans, Lu, LuOptions, LuWorkspace, componentwise_backward_error};
use gemmstone_kernels::panel::gemv as panel_gemv;
use gemmstone_matrix::Mat;

use crate::kernels::{PooledFlight, lease_arena_device_bytes, lease_arena_pinned_bytes};

/// Low-precision tensor-core input format used for RDNA 4 WMMA Schur-complement GEMM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HipWmmaPrecision {
    /// IEEE-754 binary16 (`FP16`, 10-bit mantissa, 5-bit exponent).
    #[default]
    Fp16,
    /// Brain floating-point 16 (`BF16`, 7-bit mantissa, 8-bit exponent matching `FP32` dynamic range).
    Bf16,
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

// SAFETY: Both structs are `#[repr(C)]` of 32-bit `u32`/`f32` words with zero padding gaps.
unsafe impl HipPod for WmmaGemmParams {}
unsafe impl HipPod for LuPanelParams {}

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

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
typedef _Float16 wmma_half4 __attribute__((ext_vector_type(4)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef short wmma_short4 __attribute__((ext_vector_type(4)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

// 128x128x32 workgroup tile (8 wave32s = 256 threads, 4x2 waves, 2x4 WMMA tiles/wave):
// Zero-padding LDS stride = 32 halves (64 bytes = 16 banks) with XOR chunk swizzling:
//   - Total double-buffered LDS = 2 * (128 + 128) * 32 * 2 = 32 KiB (exact half of gfx1201 64 KiB
//     LDS -> 2 workgroups / CU = 16 wave32s / CU = 2x occupancy with __launch_bounds__(256, 2)!).
//   - XORing the 8-half (16-byte = 4-bank) chunk index with `(row >> 1) & 3` gives 0 bank
//     conflicts across all 32 LDS banks for every 8-lane phase of `ds_read_b128` & `ds_write_b128`.
#define WMMA_BM 128u
#define WMMA_BN 128u
#define WMMA_BK 32u
#define WMMA_LDS_STRIDE 32u

__device__ __forceinline__ unsigned int wmma_swiz(unsigned int row, unsigned int k_off) {
    return k_off ^ ((((row >> 1) ^ (row >> 3)) & 3u) << 3);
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
        (rb0.x & 0xffffu) | ((rb1.x & 0xffffu) << 16);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 1u][wmma_swiz(c_off + 1u, lk0)]) =
        (rb0.x >> 16) | (rb1.x & 0xffff0000u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 2u][wmma_swiz(c_off + 2u, lk0)]) =
        (rb0.y & 0xffffu) | ((rb1.y & 0xffffu) << 16);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 3u][wmma_swiz(c_off + 3u, lk0)]) =
        (rb0.y >> 16) | (rb1.y & 0xffff0000u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 4u][wmma_swiz(c_off + 4u, lk0)]) =
        (rb0.z & 0xffffu) | ((rb1.z & 0xffffu) << 16);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 5u][wmma_swiz(c_off + 5u, lk0)]) =
        (rb0.z >> 16) | (rb1.z & 0xffff0000u);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 6u][wmma_swiz(c_off + 6u, lk0)]) =
        (rb0.w & 0xffffu) | ((rb1.w & 0xffffu) << 16);
    *reinterpret_cast<unsigned int*>(&lds_b[c_off + 7u][wmma_swiz(c_off + 7u, lk0)]) =
        (rb0.w >> 16) | (rb1.w & 0xffff0000u);
}
#endif

// High-throughput RDNA 4 (`gfx12`) XOR-swizzled 32 KiB double-buffered 128x128x32 FP16 WMMA GEMM:
//   8 wave32s (256 threads, 4x2 wave grid), 2x4 WMMA tiles/wave, 2 WGs/CU (16 waves/CU)!
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_f16_f32(
    const float* a_mat,
    const float* b_mat,
    float* c_mat,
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
    unsigned int block_col = blockIdx.x * WMMA_BN;
    unsigned int block_row = blockIdx.y * WMMA_BM;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 3u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 3u) == 0u);

    float8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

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
            half8 frag_a[2];
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                unsigned int ar = wave_m * 32u + wm * 16u + lane_mod;
                frag_a[wm] = *reinterpret_cast<const half8*>(&lds_a[stage][ar][wmma_swiz(ar, k_lds)]);
            }
            half8 frag_b[4];
            #pragma unroll
            for (unsigned int wn = 0u; wn < 4u; ++wn) {
                unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                frag_b[wn] = *reinterpret_cast<const half8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
            }
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        frag_a[wm], frag_b[wn], acc[wm][wn]);
                }
            }
        }

        if (next_kk < p.k) {
            __syncthreads();
            stage = next_stage;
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

// High-throughput RDNA 4 (`gfx12`) LDS-double-buffered 128x128x32 BF16 WMMA GEMM (FP32 inputs).
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_bf16_f32(
    const float* a_mat,
    const float* b_mat,
    float* c_mat,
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
    unsigned int block_col = blockIdx.x * WMMA_BN;
    unsigned int block_row = blockIdx.y * WMMA_BM;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 3u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 3u) == 0u);

    float8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (p.k == 0u) { return; }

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
            short8 frag_a[2];
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                unsigned int ar = wave_m * 32u + wm * 16u + lane_mod;
                frag_a[wm] = *reinterpret_cast<const short8*>(&lds_a[stage][ar][wmma_swiz(ar, k_lds)]);
            }
            short8 frag_b[4];
            #pragma unroll
            for (unsigned int wn = 0u; wn < 4u; ++wn) {
                unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                frag_b[wn] = *reinterpret_cast<const short8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
            }
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        frag_a[wm], frag_b[wn], acc[wm][wn]);
                }
            }
        }

        if (next_kk < p.k) {
            __syncthreads();
            stage = next_stage;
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

// Native packed 16-bit FP16 WMMA GEMM (`u16` IEEE binary16 inputs -> `f32` accumulate).
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_f16_u16_f32(
    const unsigned short* a_mat,
    const unsigned short* b_mat,
    float* c_mat,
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
    unsigned int block_col = blockIdx.x * WMMA_BN;
    unsigned int block_row = blockIdx.y * WMMA_BM;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 7u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 7u) == 0u);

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
            half8 frag_a[2];
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                unsigned int ar = wave_m * 32u + wm * 16u + lane_mod;
                frag_a[wm] = *reinterpret_cast<const half8*>(&lds_a[stage][ar][wmma_swiz(ar, k_lds)]);
            }
            half8 frag_b[4];
            #pragma unroll
            for (unsigned int wn = 0u; wn < 4u; ++wn) {
                unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                frag_b[wn] = *reinterpret_cast<const half8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
            }
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        frag_a[wm], frag_b[wn], acc[wm][wn]);
                }
            }
        }

        if (next_kk < p.k) {
            store_a_u16_lds(lds_a[next_stage], tid, ra0, ra1);
            store_b_u16_lds(lds_b[next_stage], tid, rb0, rb1);
            __syncthreads();
            stage = next_stage;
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

// Native packed 16-bit BF16 WMMA GEMM (`u16` BF16 inputs -> `f32` accumulate).
extern "C" __global__ __launch_bounds__(256, 2) void wmma_gemm_bf16_u16_f32(
    const unsigned short* a_mat,
    const unsigned short* b_mat,
    float* c_mat,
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
    unsigned int block_col = blockIdx.x * WMMA_BN;
    unsigned int block_row = blockIdx.y * WMMA_BM;

    bool aligned_a = (((unsigned long long)a_mat & 15ull) == 0ull) && ((p.lda & 7u) == 0u);
    bool aligned_b = (((unsigned long long)b_mat & 15ull) == 0ull) && ((p.ldb & 7u) == 0u);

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
            short8 frag_a[2];
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                unsigned int ar = wave_m * 32u + wm * 16u + lane_mod;
                frag_a[wm] = *reinterpret_cast<const short8*>(&lds_a[stage][ar][wmma_swiz(ar, k_lds)]);
            }
            short8 frag_b[4];
            #pragma unroll
            for (unsigned int wn = 0u; wn < 4u; ++wn) {
                unsigned int bc = wave_n * 64u + wn * 16u + lane_mod;
                frag_b[wn] = *reinterpret_cast<const short8*>(&lds_b[stage][bc][wmma_swiz(bc, k_lds)]);
            }
            #pragma unroll
            for (unsigned int wm = 0u; wm < 2u; ++wm) {
                #pragma unroll
                for (unsigned int wn = 0u; wn < 4u; ++wn) {
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        frag_a[wm], frag_b[wn], acc[wm][wn]);
                }
            }
        }

        if (next_kk < p.k) {
            store_a_u16_lds(lds_a[next_stage], tid, ra0, ra1);
            store_b_u16_lds(lds_b[next_stage], tid, rb0, rb1);
            __syncthreads();
            stage = next_stage;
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

// Fast GPU conversion kernel `f32 -> u16` (FP16 / BF16) for packing device matrices.
extern "C" __global__ void pack_f32_to_f16_u16(
    const float* src,
    unsigned short* dst,
    unsigned int len)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= len) { return; }
    _Float16 h = (_Float16)src[gid];
    dst[gid] = *reinterpret_cast<const unsigned short*>(&h);
}

extern "C" __global__ void pack_f32_to_bf16_u16(
    const float* src,
    unsigned short* dst,
    unsigned int len)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= len) { return; }
    dst[gid] = (unsigned short)f32_to_bf16_rne(src[gid]);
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

// 1-workgroup (256-thread) on-GPU skinny panel LU factorization with parallel partial pivoting.
// Eliminates ALL host/GPU panel transfers and intermediate stream synchronizations!
extern "C" __global__ void lu_factor_panel_f32(
    float* a_mat,
    unsigned int* swaps_out,
    unsigned int* piv_global,
    unsigned int* ok_flag,
    LuPanelParams p)
{
    __shared__ float s_max[256];
    __shared__ unsigned int s_idx[256];
    __shared__ float s_piv_row[128];
    __shared__ unsigned int s_piv_r;
    __shared__ float s_inv_piv;
    __shared__ unsigned int s_fail;

    unsigned int tid = threadIdx.x;
    if (tid == 0u) { s_fail = (ok_flag[0] == 0u) ? 1u : 0u; }
    __syncthreads();
    if (s_fail != 0u) { return; }

    unsigned int n = p.n;
    unsigned int k0 = p.k0;
    unsigned int kb = p.kb;

    for (unsigned int j = 0u; j < kb; ++j) {
        unsigned int col = k0 + j;
        float best_v = -1.0f;
        unsigned int best_r = col;
        for (unsigned int r = col + tid; r < n; r += 256u) {
            float v = fabsf(a_mat[(unsigned long long)r * n + col]);
            if (v > best_v) {
                best_v = v;
                best_r = r;
            }
        }
        s_max[tid] = best_v;
        s_idx[tid] = best_r;
        __syncthreads();

        for (unsigned int stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride) {
                float other_v = s_max[tid + stride];
                unsigned int other_r = s_idx[tid + stride];
                if (other_v > s_max[tid] || (other_v == s_max[tid] && other_r < s_idx[tid])) {
                    s_max[tid] = other_v;
                    s_idx[tid] = other_r;
                }
            }
            __syncthreads();
        }

        if (tid == 0u) {
            float mv = s_max[0];
            unsigned int pr = s_idx[0];
            if (!isfinite(mv) || mv < 1e-12f) {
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
                s_inv_piv = 1.0f / a_mat[(unsigned long long)pr * n + col];
            }
        }
        __syncthreads();
        if (s_fail != 0u) { return; }

        unsigned int pr = s_piv_r;
        if (pr != col) {
            for (unsigned int c = tid; c < kb; c += 256u) {
                unsigned long long ia = (unsigned long long)col * n + (k0 + c);
                unsigned long long ib = (unsigned long long)pr * n + (k0 + c);
                float tmp = a_mat[ia];
                a_mat[ia] = a_mat[ib];
                a_mat[ib] = tmp;
            }
            __syncthreads();
        }
        for (unsigned int c = tid; c < kb; c += 256u) {
            s_piv_row[c] = a_mat[(unsigned long long)col * n + (k0 + c)];
        }
        __syncthreads();

        float inv_p = s_inv_piv;
        for (unsigned int r = col + 1u + tid; r < n; r += 256u) {
            unsigned long long row_off = (unsigned long long)r * n + k0;
            float mult = a_mat[row_off + j] * inv_p;
            a_mat[row_off + j] = mult;
            for (unsigned int c = j + 1u; c < kb; ++c) {
                a_mat[row_off + c] = fmaf(-mult, s_piv_row[c], a_mat[row_off + c]);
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

extern "C" __global__ void lu_trsm_u12_f32(
    float* a_mat,
    const unsigned int* ok_flag,
    LuPanelParams p)
{
    __shared__ float s_l11[64][65];
    if (ok_flag[0] == 0u) { return; }
    unsigned int kb = p.kb;
    unsigned int k1 = p.k0 + kb;
    unsigned int col = k1 + blockIdx.x * blockDim.x + threadIdx.x;

    if (kb <= 64u) {
        unsigned int total = kb * kb;
        for (unsigned int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            unsigned int r = idx / kb;
            unsigned int j = idx - r * kb;
            s_l11[r][j] = (j < r) ? a_mat[(unsigned long long)(p.k0 + r) * p.n + (p.k0 + j)] : 0.0f;
        }
        __syncthreads();
        if (col >= p.n) { return; }
        for (unsigned int r = 1u; r < kb; ++r) {
            unsigned long long dst_idx = (unsigned long long)(p.k0 + r) * p.n + col;
            float s = a_mat[dst_idx];
            for (unsigned int j = 0u; j < r; ++j) {
                s = fmaf(-s_l11[r][j], a_mat[(unsigned long long)(p.k0 + j) * p.n + col], s);
            }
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
    gemm_f16_u16: Arc<HipPipeline>,
    gemm_bf16_u16: Arc<HipPipeline>,
    pack_f16: Arc<HipPipeline>,
    pack_bf16: Arc<HipPipeline>,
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
                "gemmstone_hip_wmma_gemm_v6",
                WMMA_GEMM_HIP,
                &[
                    "wmma_gemm_f16_f32",
                    "wmma_gemm_bf16_f32",
                    "wmma_gemm_f16_u16_f32",
                    "wmma_gemm_bf16_u16_f32",
                    "pack_f32_to_f16_u16",
                    "pack_f32_to_bf16_u16",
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
            gemm_f16_u16: it.next().expect("wmma_gemm_f16_u16_f32"),
            gemm_bf16_u16: it.next().expect("wmma_gemm_bf16_u16_f32"),
            pack_f16: it.next().expect("pack_f32_to_f16_u16"),
            pack_bf16: it.next().expect("pack_f32_to_bf16_u16"),
            lu_init_piv: it.next().expect("lu_init_piv_f32"),
            lu_factor_panel: it.next().expect("lu_factor_panel_f32"),
            lu_apply_swaps: it.next().expect("lu_apply_swaps_f32"),
            lu_trsm_u12: it.next().expect("lu_trsm_u12_f32"),
        })
    });
    res.as_ref().map_err(Clone::clone)
}

/// Direct RDNA 4 (`gfx12`) `FP16`/`BF16` LDS-double-buffered `128x128x32` register-blocked WMMA
/// `C = alpha * A * B + beta * C` (`FP32` accumulate) helper for row-major matrices.
pub struct HipWmmaGemm;

impl HipWmmaGemm {
    /// Convert a device-resident `f32` buffer (`len` elements) into a packed 16-bit `FP16` or
    /// `BF16` (`u16`) device buffer on `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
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
        let pipe = match precision {
            HipWmmaPrecision::Fp16 => &pipes.gemm_f16,
            HipWmmaPrecision::Bf16 => &pipes.gemm_bf16,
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
        unsafe { flight.launch(pipe, Dim3::new_2d(gx, gy), Dim3::new_1d(256), 0, &args) }
    }

    /// Enqueue native packed 16-bit (`FP16`/`BF16` `u16` inputs -> `FP32` output) WMMA GEMM onto
    /// `flight` for peak RDNA 4 tensor-core throughput with zero `f32 -> f16/bf16` conversion ALU.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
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
        let pipe = match precision {
            HipWmmaPrecision::Fp16 => &pipes.gemm_f16,
            HipWmmaPrecision::Bf16 => &pipes.gemm_bf16,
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
            fl.launch(pipe, Dim3::new_2d(gx, gy), Dim3::new_1d(256), 0, &args)?;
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
///    across all panel steps: skinny `FP32` panel pivots on Zen 5 + GPU row-swap/TRSM + in-place
///    AMD RDNA 4 hardware `FP16`/`BF16` LDS-double-buffered `128x128x32` WMMA trailing Schur
///    updates $A_{22} \leftarrow A_{22} - L_{21} U_{12}$.
/// 3. Working-precision (`FP64`) residuals + right-preconditioned GMRES-IR (`M^{-1} = U^{-1} L^{-1} P`)
///    certifying componentwise backward error $\le O(n \varepsilon_{64})$ (`<= 64 * n * f64::EPSILON`),
///    with transparent fallback to Zen 5 `FP64` [`Lu`] if HIP is disabled (`CAULDRUN_DISABLE_HIP=1`)
///    or $\kappa(A)$ exceeds the low-precision GMRES-IR envelope.
pub struct HipWmmaGmresIr;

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

/// Cache-friendly row-major `FP64` Ruiz equilibration (`A_hat = D_r^{-1} A D_c^{-1}`),
/// updating `a_rm` in place with exact power-of-two row/column scales (zero mantissa rounding).
fn ruiz_equilibrate_row_major_f64(
    a: MatrixView<'_, f64>,
    sweeps: usize,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = a.nrows();
    let mut a_rm = vec![0.0_f64; n * n];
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

    let mut row_max = vec![0.0_f64; n];
    let mut col_max = vec![0.0_f64; n];
    for r in 0..n {
        let row = &a_rm[r * n..(r + 1) * n];
        let mut rm = 0.0_f64;
        for (c, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return None;
            }
            let av = v.abs();
            if av > rm {
                rm = av;
            }
            if av > col_max[c] {
                col_max[c] = av;
            }
        }
        if rm == 0.0 {
            return None;
        }
        row_max[r] = rm;
    }
    if col_max.contains(&0.0) {
        return None;
    }

    let mut row_scales = vec![1.0_f64; n];
    let mut col_scales = vec![1.0_f64; n];
    let mut inv_dr = vec![1.0_f64; n];
    let mut inv_dc = vec![1.0_f64; n];

    for _ in 0..sweeps.max(1) {
        let mut changed = false;
        for r in 0..n {
            let dr = pow2_sqrt_f64(row_max[r]);
            if dr != 1.0 {
                changed = true;
                let ns = row_scales[r] * dr;
                if !ns.is_finite() || ns == 0.0 {
                    return None;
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
                    return None;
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
            for c in 0..n {
                let v = row[c] * (sr * inv_dc[c]);
                if !v.is_finite() {
                    return None;
                }
                row[c] = v;
                let av = v.abs();
                if av > rm {
                    rm = av;
                }
                if av > col_max[c] {
                    col_max[c] = av;
                }
            }
            row_max[r] = rm;
        }
    }
    Some((a_rm, row_scales, col_scales))
}

/// AVX-512F / SIMD accelerated row-major `FP64` GEMV `out = a_rm * x`.
#[inline]
fn gemv_row_major_f64(a_rm: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    let a_view = MatrixView::from_row_major(a_rm, n, n).expect("valid row-major n x n");
    let _ = panel_gemv(
        a_view,
        ConjTrans::NoTrans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(out),
        Accum::Replace,
        1.0,
    );
}

/// Blocked `AVX-512F` `FP64` triangular preconditioner apply `out = U^{-1} L^{-1} P rhs` on
/// row-major widened `lu64`, routing 95%+ of FLOPs through `gemmstone_kernels::panel::gemv`.
fn apply_precond_blocked_f64(
    lu64: &[f64],
    piv: &[usize],
    inv_diag: &[f64],
    n: usize,
    rhs: &[f64],
    out: &mut [f64],
) -> bool {
    const BLK: usize = 64;
    for (dst, &p) in out.iter_mut().zip(piv) {
        *dst = rhs[p];
    }
    let lu_view = MatrixView::from_row_major(lu64, n, n).expect("valid lu64 view");

    // 1. Unit lower-triangular forward solve `L y = P rhs`.
    for b0 in (0..n).step_by(BLK) {
        let b1 = (b0 + BLK).min(n);
        if b0 > 0 {
            let l_panel = lu_view.slice(b0..b1, 0..b0).expect("L off-diag panel");
            let (head, tail) = out.split_at_mut(b0);
            let _ = panel_gemv(
                l_panel,
                ConjTrans::NoTrans,
                VectorView::from_slice(head),
                VectorViewMut::from_slice(&mut tail[..(b1 - b0)]),
                Accum::Add,
                -1.0,
            );
        }
        for r in b0..b1 {
            let mut s = out[r];
            let row = &lu64[r * n + b0..r * n + r];
            for (off, &lc) in row.iter().enumerate() {
                s -= lc * out[b0 + off];
            }
            out[r] = s;
        }
    }

    // 2. Non-unit upper-triangular backward solve `U x = y`.
    let mut b1 = n;
    while b1 > 0 {
        let b0 = b1.saturating_sub(BLK);
        if b1 < n {
            let u_panel = lu_view.slice(b0..b1, b1..n).expect("U off-diag panel");
            let (head, tail) = out.split_at_mut(b1);
            let _ = panel_gemv(
                u_panel,
                ConjTrans::NoTrans,
                VectorView::from_slice(tail),
                VectorViewMut::from_slice(&mut head[b0..b1]),
                Accum::Add,
                -1.0,
            );
        }
        for k in (b0..b1).rev() {
            let mut s = out[k];
            let row = &lu64[k * n + (k + 1)..k * n + b1];
            for (off, &uc) in row.iter().enumerate() {
                s -= uc * out[k + 1 + off];
            }
            out[k] = s * inv_diag[k];
        }
        b1 = b0;
    }

    out.iter().all(|v| v.is_finite())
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

impl HipWmmaGmresIr {
    /// Solve dense `n x n` real system `a * x = b` to certified `O(n * eps_64)` backward error.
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
        if a.ncols() != n {
            return Err(SolveError::NonSquare);
        }
        if b.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (b.len(), 1),
            });
        }
        if n == 0 {
            return Ok((
                Vec::new(),
                HipWmmaGmresIrReport {
                    mode: HipWmmaGmresMode::CpuFp64Fallback,
                    wmma_precision: options.wmma_precision,
                    used_hip_wmma: false,
                    ir_iterations: 0,
                    gmres_iterations: 0,
                    backward_error: 0.0,
                    converged: true,
                },
            ));
        }
        let target_tol = options
            .backward_tol
            .unwrap_or(64.0 * (n as f64) * f64::EPSILON);

        // Try RDNA 4 WMMA 3-precision GMRES-IR when HIP is available and n >= 16.
        if !hip_disabled_by_env()
            && n >= 16
            && let Some(ctx) = HipContext::global()
            && let Ok(pipes) = wmma_pipelines(ctx)
            && let Ok(Some((x, report))) =
                Self::try_wmma_gmres_ir(ctx, pipes, a, b, options, target_tol)
        {
            return Ok((x, report));
        }

        // Transparent Zen 5 FP64 direct LU fallback.
        let mut lu_ws = LuWorkspace::new();
        let req = Lu::<f64>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(n, 1, Executor::Seq));
        let mut mem = MemBuffer::new(req);
        let lu = lu_ws.factor_with(a, LuOptions::default(), (Executor::Seq, &mut mem))?;
        let mut x_mat = Mat::from_fn(n, 1, |i, _| b[i]);
        lu.solve_in_place(
            x_mat.view_mut(),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut mem),
        )?;
        let x: Vec<f64> = (0..n).map(|i| x_mat[(i, 0)]).collect();
        let mut ax_tmp = vec![0.0_f64; n];
        let mut abs_tmp = vec![0.0_f64; n];
        let berr = fast_componentwise_berr_f64(a, b, &x, &mut ax_tmp, &mut abs_tmp);
        Ok((
            x,
            HipWmmaGmresIrReport {
                mode: HipWmmaGmresMode::CpuFp64Fallback,
                wmma_precision: options.wmma_precision,
                used_hip_wmma: false,
                ir_iterations: 0,
                gmres_iterations: 0,
                backward_error: berr,
                converged: berr <= target_tol,
            },
        ))
    }

    fn try_wmma_gmres_ir(
        ctx: &'static HipContext,
        pipes: &'static WmmaPipelines,
        a: MatrixView<'_, f64>,
        b: &[f64],
        options: HipWmmaGmresIrOptions,
        target_tol: f64,
    ) -> Result<Option<(Vec<f64>, HipWmmaGmresIrReport)>, HipError> {
        let n = a.nrows();
        // 1. Fast cache-friendly power-of-two FP64 Ruiz equilibration: A_hat = D_r^{-1} A D_c^{-1}.
        let Some((a_hat_rm, row_scales, col_scales)) =
            ruiz_equilibrate_row_major_f64(a, options.ruiz_sweeps)
        else {
            return Ok(None);
        };
        let mut b_hat = b.to_vec();
        for (i, bi) in b_hat.iter_mut().enumerate() {
            *bi /= row_scales[i];
        }

        let nb = options.block_size.max(16).next_multiple_of(16).min(128);
        let pipe = match options.wmma_precision {
            HipWmmaPrecision::Fp16 => &pipes.gemm_f16,
            HipWmmaPrecision::Bf16 => &pipes.gemm_bf16,
        };

        let mat_bytes = n * n * 4;
        let piv_bytes = n * 4;
        let swaps_bytes = nb * 4;
        let mut pin_a = lease_arena_pinned_bytes(ctx, mat_bytes)?;
        let mut pin_piv = lease_arena_pinned_bytes(ctx, piv_bytes)?;
        let mut pin_ok = lease_arena_pinned_bytes(ctx, 4)?;
        let mut dev_a = lease_arena_device_bytes(ctx, mat_bytes)?;
        let dev_piv = lease_arena_device_bytes(ctx, piv_bytes)?;
        let dev_swaps = lease_arena_device_bytes(ctx, swaps_bytes)?;
        let dev_ok = lease_arena_device_bytes(ctx, 4)?;
        let mut pf = PooledFlight::checkout(ctx)?;

        {
            let a_rm = pin_a.as_mut_slice::<f32>(n * n);
            for (dst, &src) in a_rm.iter_mut().zip(&a_hat_rm) {
                *dst = src as f32;
            }
        }

        // 2. Single-flight 100% GPU-resident blocked LU: ZERO intermediate PCIe transfers or syncs!
        let fl = pf.flight();
        let n_u32 = n as u32;
        let mut init_args = HipKernelArgs::with_capacity(3);
        init_args
            .push_buffer(&dev_piv)
            .push_buffer(&dev_ok)
            .push_pod(&n_u32);
        let blk_init = pipes.lu_init_piv.recommended_1d_block_size(n);
        let blk_swap = pipes.lu_apply_swaps.recommended_1d_block_size(n);
        let mut used_wmma = false;

        // SAFETY: All arena leases outlive `pf` and synchronize once after the entire LU finishes.
        unsafe {
            fl.upload_async(&pin_a, &mut dev_a, mat_bytes)?;
            fl.launch(
                &pipes.lu_init_piv,
                Dim3::grid_1d_for(n_u32, blk_init),
                Dim3::new_1d(blk_init),
                0,
                &init_args,
            )?;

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

                let mut fac_args = HipKernelArgs::with_capacity(5);
                fac_args
                    .push_buffer(&dev_a)
                    .push_buffer(&dev_swaps)
                    .push_buffer(&dev_piv)
                    .push_buffer(&dev_ok)
                    .push_pod(&panel_param);
                fl.launch(
                    &pipes.lu_factor_panel,
                    Dim3::new_1d(1),
                    Dim3::new_1d(256),
                    0,
                    &fac_args,
                )?;

                let mut swap_args = HipKernelArgs::with_capacity(4);
                swap_args
                    .push_buffer(&dev_a)
                    .push_buffer(&dev_swaps)
                    .push_buffer(&dev_ok)
                    .push_pod(&panel_param);
                fl.launch(
                    &pipes.lu_apply_swaps,
                    Dim3::grid_1d_for(n_u32, blk_swap),
                    Dim3::new_1d(blk_swap),
                    0,
                    &swap_args,
                )?;

                if k1 < n {
                    let rem = n - k1;
                    let mut trsm_args = HipKernelArgs::with_capacity(3);
                    trsm_args
                        .push_buffer(&dev_a)
                        .push_buffer(&dev_ok)
                        .push_pod(&panel_param);
                    let blk_trsm = pipes.lu_trsm_u12.recommended_1d_block_size(rem);
                    fl.launch(
                        &pipes.lu_trsm_u12,
                        Dim3::grid_1d_for(rem as u32, blk_trsm),
                        Dim3::new_1d(blk_trsm),
                        0,
                        &trsm_args,
                    )?;

                    let off_l21 = (k1 * n + k0) * 4;
                    let off_u12 = (k0 * n + k1) * 4;
                    let off_a22 = (k1 * n + k1) * 4;
                    let wmma_params = WmmaGemmParams {
                        m: rem as u32,
                        n: rem as u32,
                        k: kb as u32,
                        lda: n_u32,
                        ldb: n_u32,
                        ldc: n_u32,
                        alpha: -1.0,
                        beta: 1.0,
                    };
                    let mut wmma_args = HipKernelArgs::with_capacity(4);
                    wmma_args
                        .push_buffer_offset(&dev_a, off_l21)?
                        .push_buffer_offset(&dev_a, off_u12)?
                        .push_buffer_offset(&dev_a, off_a22)?
                        .push_pod(&wmma_params);
                    let gx = (rem as u32).div_ceil(128);
                    let gy = (rem as u32).div_ceil(128);
                    fl.launch(pipe, Dim3::new_2d(gx, gy), Dim3::new_1d(256), 0, &wmma_args)?;
                    used_wmma = true;
                }
                k0 = k1;
            }

            fl.download_async(&dev_a, &mut pin_a, mat_bytes)?;
            fl.download_async(&dev_piv, &mut pin_piv, piv_bytes)?;
            fl.download_async(&dev_ok, &mut pin_ok, 4)?;
        }
        fl.synchronize()?;
        pf.mark_clean();

        if pin_ok.as_slice::<u32>(1)[0] == 0 {
            return Ok(None);
        }
        let piv: Vec<usize> = pin_piv
            .as_slice::<u32>(n)
            .iter()
            .map(|&p| p as usize)
            .collect();
        let lu32 = pin_a.as_slice::<f32>(n * n);
        let lu64: Vec<f64> = lu32.iter().map(|&v| f64::from(v)).collect();
        let mut inv_diag = vec![0.0_f64; n];
        for k in 0..n {
            let d = lu64[k * n + k];
            if !d.is_finite() || d == 0.0 {
                return Ok(None);
            }
            let inv = 1.0 / d;
            if !inv.is_finite() {
                return Ok(None);
            }
            inv_diag[k] = inv;
        }

        let abs_a_hat_rm: Vec<f64> = a_hat_rm.iter().map(|v| v.abs()).collect();
        let abs_b_hat: Vec<f64> = b_hat.iter().map(|v| v.abs()).collect();
        let mut ax_buf = vec![0.0_f64; n];
        let mut abs_x_buf = vec![0.0_f64; n];
        let mut abs_ax_buf = vec![0.0_f64; n];

        // Tighten internal stop slightly (0.5 * target_tol) so exact Shewchuk verification is
        // strictly guaranteed `<= target_tol` even after FP64 residual rounding.
        let internal_tol = 0.5 * target_tol;

        let mut x_hat = vec![0.0_f64; n];
        if !apply_precond_blocked_f64(&lu64, &piv, &inv_diag, n, &b_hat, &mut x_hat) {
            return Ok(None);
        }
        let mut x_unscaled = vec![0.0_f64; n];
        let mut berr = fast_scaled_berr_f64(
            a,
            b,
            &col_scales,
            &a_hat_rm,
            &abs_a_hat_rm,
            &b_hat,
            &abs_b_hat,
            &x_hat,
            &mut x_unscaled,
            &mut ax_buf,
            &mut abs_x_buf,
            &mut abs_ax_buf,
        );
        if berr <= internal_tol {
            return Ok(Some((
                x_unscaled,
                HipWmmaGmresIrReport {
                    mode: HipWmmaGmresMode::WmmaIterativeRefinement,
                    wmma_precision: options.wmma_precision,
                    used_hip_wmma: used_wmma,
                    ir_iterations: 0,
                    gmres_iterations: 0,
                    backward_error: berr,
                    converged: true,
                },
            )));
        }

        // 3a. Classical FP64 iterative refinement (reuses `ax_buf` computed by `fast_scaled_berr_f64`).
        let mut r_hat = vec![0.0_f64; n];
        let mut dx_hat = vec![0.0_f64; n];
        let mut x_cand = vec![0.0_f64; n];
        let mut cand_ax_buf = vec![0.0_f64; n];
        let mut ir_iters = 0usize;
        for step in 0..options.max_ir_steps {
            for i in 0..n {
                r_hat[i] = b_hat[i] - ax_buf[i];
            }
            if !apply_precond_blocked_f64(&lu64, &piv, &inv_diag, n, &r_hat, &mut dx_hat) {
                break;
            }
            for i in 0..n {
                x_cand[i] = x_hat[i] + dx_hat[i];
            }
            let cand_berr = fast_scaled_berr_f64(
                a,
                b,
                &col_scales,
                &a_hat_rm,
                &abs_a_hat_rm,
                &b_hat,
                &abs_b_hat,
                &x_cand,
                &mut x_unscaled,
                &mut cand_ax_buf,
                &mut abs_x_buf,
                &mut abs_ax_buf,
            );
            ir_iters = step + 1;
            if cand_berr < berr {
                x_hat.copy_from_slice(&x_cand);
                ax_buf.copy_from_slice(&cand_ax_buf);
                berr = cand_berr;
                if berr <= internal_tol {
                    return Ok(Some((
                        x_unscaled,
                        HipWmmaGmresIrReport {
                            mode: HipWmmaGmresMode::WmmaIterativeRefinement,
                            wmma_precision: options.wmma_precision,
                            used_hip_wmma: used_wmma,
                            ir_iterations: ir_iters,
                            gmres_iterations: 0,
                            backward_error: berr,
                            converged: true,
                        },
                    )));
                }
            } else {
                break;
            }
        }

        // 3b. Escalate to Carson–Higham right-preconditioned GMRES-IR (`A_hat * M^{-1} y = r_hat`)!
        let m_sub = options.gmres_subspace.clamp(4, n);
        let mut total_gmres = 0usize;
        for _restart in 0..options.max_gmres_restarts {
            let mut r_norm2 = 0.0_f64;
            for i in 0..n {
                r_hat[i] = b_hat[i] - ax_buf[i];
                r_norm2 += r_hat[i] * r_hat[i];
            }
            let beta = r_norm2.sqrt();
            if beta == 0.0 || !beta.is_finite() {
                break;
            }

            let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(m_sub + 1);
            let mut z_basis: Vec<Vec<f64>> = Vec::with_capacity(m_sub);
            v_basis.push(r_hat.iter().map(|&v| v / beta).collect());
            let mut h = vec![0.0_f64; (m_sub + 1) * m_sub];
            let mut cs = vec![0.0_f64; m_sub];
            let mut sn = vec![0.0_f64; m_sub];
            let mut g = vec![0.0_f64; m_sub + 1];
            g[0] = beta;
            let mut k_done = 0usize;

            for j in 0..m_sub {
                let mut zj = vec![0.0_f64; n];
                if !apply_precond_blocked_f64(&lu64, &piv, &inv_diag, n, &v_basis[j], &mut zj) {
                    return Ok(None);
                }
                let mut w = vec![0.0_f64; n];
                gemv_row_major_f64(&a_hat_rm, n, &zj, &mut w);
                for _pass in 0..2 {
                    for (i, vi) in v_basis.iter().enumerate().take(j + 1) {
                        let dot: f64 = w.iter().zip(vi).map(|(&a, &b)| a * b).sum();
                        h[i * m_sub + j] += dot;
                        let _ = gemmstone_kernels::panel::axpy_contiguous(-dot, vi, &mut w);
                    }
                }
                let h_next = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
                h[(j + 1) * m_sub + j] = h_next;
                z_basis.push(zj);
                if h_next > 0.0 {
                    v_basis.push(w.into_iter().map(|x| x / h_next).collect());
                } else {
                    v_basis.push(vec![0.0_f64; n]);
                }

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

            let mut y = vec![0.0_f64; k_done];
            for i in (0..k_done).rev() {
                let mut s = g[i];
                for col in (i + 1)..k_done {
                    s -= h[i * m_sub + col] * y[col];
                }
                let d = h[i * m_sub + i];
                if !d.is_finite() || d == 0.0 {
                    return Ok(None);
                }
                y[i] = s / d;
            }
            x_cand.copy_from_slice(&x_hat);
            for j in 0..k_done {
                let _ = gemmstone_kernels::panel::axpy_contiguous(y[j], &z_basis[j], &mut x_cand);
            }
            let cand_berr = fast_scaled_berr_f64(
                a,
                b,
                &col_scales,
                &a_hat_rm,
                &abs_a_hat_rm,
                &b_hat,
                &abs_b_hat,
                &x_cand,
                &mut x_unscaled,
                &mut cand_ax_buf,
                &mut abs_x_buf,
                &mut abs_ax_buf,
            );
            if cand_berr < berr {
                x_hat.copy_from_slice(&x_cand);
                ax_buf.copy_from_slice(&cand_ax_buf);
                berr = cand_berr;
                if berr <= internal_tol {
                    return Ok(Some((
                        x_unscaled,
                        HipWmmaGmresIrReport {
                            mode: HipWmmaGmresMode::WmmaGmresIr,
                            wmma_precision: options.wmma_precision,
                            used_hip_wmma: used_wmma,
                            ir_iterations: ir_iters,
                            gmres_iterations: total_gmres,
                            backward_error: berr,
                            converged: true,
                        },
                    )));
                }
            } else {
                break;
            }
        }

        if berr <= target_tol {
            for i in 0..n {
                x_unscaled[i] = x_hat[i] / col_scales[i];
            }
            return Ok(Some((
                x_unscaled,
                HipWmmaGmresIrReport {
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
                },
            )));
        }

        // Did not reach O(n * eps_64) in low-precision WMMA GMRES-IR -> escalate to FP64 direct LU.
        Ok(None)
    }
}
