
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

struct WmmaInt8GemmParams {
    unsigned int m;
    unsigned int n;
    unsigned int k;
    unsigned int lda;
    unsigned int ldb;
    unsigned int ldc;
    unsigned int accum;
    unsigned int _pad;
};

static_assert(sizeof(WmmaGemmParams) == 32, "WmmaGemmParams ABI size");
static_assert(sizeof(LuPanelParams) == 16, "LuPanelParams ABI size");
static_assert(sizeof(LuPanelCfg) == 16, "LuPanelCfg ABI size");
static_assert(sizeof(PackPanelParams) == 16, "PackPanelParams ABI size");
static_assert(sizeof(WmmaInt8GemmParams) == 32, "WmmaInt8GemmParams ABI size");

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

// Native RDNA 4 (`gfx1200`/`gfx1201`) signed INT8 -> INT32 `128x128x64` WMMA GEMM using
// `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` (4 wave32s = 128 threads, 2x2 waves,
// 4x4 WMMA tiles/wave, 32 KiB double-buffered XOR-swizzled LDS, 8-wide MALL tile swizzle).
// Powers Ozaki-II CRT `FP64` DGEMM emulation at peak RDNA 4 INT8 matrix throughput.
extern "C" __global__ __launch_bounds__(128, 2) void wmma_gemm_i8_i32(
    const signed char* __restrict__ a_mat,
    const signed char* __restrict__ b_mat,
    int* __restrict__ c_mat,
    WmmaInt8GemmParams p)
{
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    typedef int int8_vec __attribute__((ext_vector_type(8)));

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

    const unsigned char* a_u8 = reinterpret_cast<const unsigned char*>(a_mat);
    const unsigned char* b_u8 = reinterpret_cast<const unsigned char*>(b_mat);

    bool aligned_a = (((unsigned long long)a_u8 & 15ull) == 0ull) && ((p.lda & 15u) == 0u);
    bool aligned_b = (((unsigned long long)b_u8 & 15ull) == 0ull) && ((p.ldb & 15u) == 0u);
    bool fast_tile = aligned_a && aligned_b
        && (block_row + WMMA_BM <= p.m) && (block_col + WMMA_BN <= p.n)
        && ((p.k & (WMMA_FP8_BK - 1u)) == 0u);

    unsigned int a_r = tid >> 2;
    unsigned int a_k = (tid & 3u) << 4;
    unsigned int b_k = (tid >> 3) << 2;
    unsigned int b_c = (tid & 7u) << 4;

    int8_vec acc[4][4];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    if (p.k == 0u) { return; }

    auto wmma_i8_tile = [&](unsigned int st) {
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
                    acc[wm][wn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, fa[wm], true, fb, acc[wm][wn], false);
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
                        a_u8 + (unsigned long long)(block_row + lr) * p.lda + kk + a_k);
            }
            uint4 b0 = *reinterpret_cast<const uint4*>(
                b_u8 + (unsigned long long)(kk + b_k + 0u) * p.ldb + block_col + b_c);
            uint4 b1 = *reinterpret_cast<const uint4*>(
                b_u8 + (unsigned long long)(kk + b_k + 1u) * p.ldb + block_col + b_c);
            uint4 b2 = *reinterpret_cast<const uint4*>(
                b_u8 + (unsigned long long)(kk + b_k + 2u) * p.ldb + block_col + b_c);
            uint4 b3 = *reinterpret_cast<const uint4*>(
                b_u8 + (unsigned long long)(kk + b_k + 3u) * p.ldb + block_col + b_c);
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
            wmma_i8_tile(stage);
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
                    load_u8x16_safe(a_u8, block_row + lr, kk + a_k, p.m, p.k, p.lda, aligned_a);
            }
            uint4 b0 = load_u8x16_safe(b_u8, kk + b_k + 0u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
            uint4 b1 = load_u8x16_safe(b_u8, kk + b_k + 1u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
            uint4 b2 = load_u8x16_safe(b_u8, kk + b_k + 2u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
            uint4 b3 = load_u8x16_safe(b_u8, kk + b_k + 3u, block_col + b_c, p.k, p.n, p.ldb, aligned_b);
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
            wmma_i8_tile(stage);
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
                        if (p.accum != 0u) {
                            c_mat[idx] += acc[wm][wn][i];
                        } else {
                            c_mat[idx] = acc[wm][wn][i];
                        }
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
                        int acc_s = 0;
                        for (unsigned int kk = 0u; kk < p.k; ++kk) {
                            acc_s += (int)a_mat[(unsigned long long)r * p.lda + kk]
                                * (int)b_mat[(unsigned long long)kk * p.ldb + out_col];
                        }
                        unsigned long long idx = (unsigned long long)r * p.ldc + out_col;
                        if (p.accum != 0u) {
                            c_mat[idx] += acc_s;
                        } else {
                            c_mat[idx] = acc_s;
                        }
                    }
                }
            }
        }
    }
#endif
}
