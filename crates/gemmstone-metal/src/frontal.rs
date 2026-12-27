//! Supernodal frontal BLAS-3 GPU offload (`frontal_gemm`, `frontal_syrk_lower`,
//! `frontal_trsm_right_lower_trans`) and UMA-resident blocked dense frontal factorizations
//! (`potrf_lower_in_place`, `lu_in_place`) over Apple Silicon Unified Memory.
//!
//! Offloads large frontal Schur-complement updates (`N_front >= min_front_dim`, default `512`)
//! onto Apple Silicon Metal compute kernels:
//! - `Fp32`: hardware `simdgroup_float8x8` (`32 × 32 × 32` tiled) GEMM & lower-triangle SYRK
//!   using `simdgroup_load` / `simdgroup_multiply_accumulate` / `simdgroup_store` with padded
//!   threadgroup SRAM (`+4` stride).
//! - `DoubleSingle`: ~`48`-bit `float2(hi, lo)` `4 × 4` register-blocked (`32 × 32 × 16` output
//!   tile per `8 × 8` threadgroup) GEMM & lower-triangle SYRK with `+1` padded threadgroup SRAM.
//!
//! Blocked `potrf_lower_in_place` and `lu_in_place` keep the frontal matrix UMA-resident in a
//! single `SharedMetalBuffer` (uploading once and downloading once, with in-place strided
//! sub-window GPU updates), while keeping small fronts (`N_front < min_front_dim`), diagonal
//! panel factorizations (`nb = 64`), and `CAULDRUN_DISABLE_METAL=1` executions on a cache-friendly
//! CPU `FP64` path.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use gemmstone_core::{MatrixView, MatrixViewMut, NumericError, SolveError};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MetalPod, MtlSize, SharedMetalArena, SharedMetalBuffer, ds_to_f64,
    f64_to_ds,
};

#[cfg(feature = "sparse")]
use gemmstone_sparse::{CompressedView, Major, SparseIndex, SymbolicCholesky};

const GEMM_SYRK_TILE_DIM: usize = 32;
const FP32_TG_THREADS: usize = 128;
const DS_TG_DIM: usize = 8;
const TRSM_TILE_DIM: usize = 16;

/// Numeric precision selected for Metal GPU frontal BLAS-3 compute kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MetalFrontalPrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, hardware `simdgroup_float8x8`).
    Fp32,
    /// ~`48`-bit double-single (`float2(hi, lo)`), preserving `< 1e-11` accuracy on `FP64` fronts.
    #[default]
    DoubleSingle,
}

/// Configuration controlling when and how [`MetalFrontalOffload`] offloads frontal BLAS-3
/// operations to Apple Metal GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalFrontalOptions {
    /// Minimum frontal matrix dimension routed to Metal GPU (default `512`).
    ///
    /// Fronts smaller than `min_front_dim` execute transparently on CPU to remain in L1/L2 cache
    /// and avoid Metal command-buffer dispatch overhead.
    pub min_front_dim: usize,
    /// Diagonal panel width `nb` used by blocked frontal Cholesky and LU factorizations
    /// (default `64`, matching `SparseCholesky`'s `MAX_SUPERNODE_WIDTH`).
    pub panel_width: usize,
    /// GPU compute precision (`DoubleSingle` by default, or `Fp32` for maximum throughput).
    pub precision: MetalFrontalPrecision,
}

impl Default for MetalFrontalOptions {
    fn default() -> Self {
        Self {
            min_front_dim: 512,
            panel_width: 64,
            precision: MetalFrontalPrecision::DoubleSingle,
        }
    }
}

impl MetalFrontalOptions {
    /// Return a copy with `min_front_dim` updated.
    #[inline]
    pub const fn with_min_front_dim(mut self, min_front_dim: usize) -> Self {
        self.min_front_dim = min_front_dim;
        self
    }

    /// Return a copy with `panel_width` updated.
    #[inline]
    pub const fn with_panel_width(mut self, panel_width: usize) -> Self {
        self.panel_width = panel_width;
        self
    }

    /// Return a copy with `precision` updated.
    #[inline]
    pub const fn with_precision(mut self, precision: MetalFrontalPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Validate option invariants (`panel_width >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `panel_width == 0`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.panel_width == 0 {
            return Err(SolveError::InvalidOption {
                name: "panel_width",
                requirement: ">= 1",
            });
        }

        Ok(())
    }
}

/// Execution telemetry returned by [`MetalFrontalOffload`] operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalFrontalStats {
    /// Primary frontal dimension processed by the operation.
    pub front_dim: usize,
    /// Number of Metal GPU compute dispatches executed.
    pub gpu_dispatches: usize,
    /// Number of frontal operations or trailing Schur updates executed on the CPU path.
    pub cpu_fallbacks: usize,
    /// `true` if at least one Metal GPU dispatch executed (`gpu_dispatches > 0`).
    pub used_gpu: bool,
    /// Cumulative GPU execution time in microseconds reported by Metal dispatch receipts.
    pub total_gpu_us: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FrontalGemmF32Params {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    a_row_off: u32,
    a_col_off: u32,
    b_row_off: u32,
    b_col_off: u32,
    c_row_off: u32,
    c_col_off: u32,
    alpha: f32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
struct FrontalGemmDsParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    a_row_off: u32,
    a_col_off: u32,
    b_row_off: u32,
    b_col_off: u32,
    c_row_off: u32,
    c_col_off: u32,
    alpha: [f32; 2],
    beta: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FrontalSyrkF32Params {
    m: u32,
    k: u32,
    lda: u32,
    ldc: u32,
    a_row_off: u32,
    a_col_off: u32,
    c_row_off: u32,
    c_col_off: u32,
    alpha: f32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
struct FrontalSyrkDsParams {
    m: u32,
    k: u32,
    lda: u32,
    ldc: u32,
    a_row_off: u32,
    a_col_off: u32,
    c_row_off: u32,
    c_col_off: u32,
    alpha: [f32; 2],
    beta: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FrontalTrsmParams {
    m: u32,
    k: u32,
    ldl: u32,
    ldb: u32,
    l_row_off: u32,
    l_col_off: u32,
    b_row_off: u32,
    b_col_off: u32,
}

const _: () = {
    assert!(std::mem::size_of::<FrontalGemmF32Params>() == 64);
    assert!(std::mem::size_of::<FrontalGemmDsParams>() == 64);
    assert!(std::mem::align_of::<FrontalGemmDsParams>() == 8);
    assert!(std::mem::offset_of!(FrontalGemmDsParams, alpha) == 48);
    assert!(std::mem::offset_of!(FrontalGemmDsParams, beta) == 56);

    assert!(std::mem::size_of::<FrontalSyrkF32Params>() == 48);
    assert!(std::mem::size_of::<FrontalSyrkDsParams>() == 48);
    assert!(std::mem::align_of::<FrontalSyrkDsParams>() == 8);
    assert!(std::mem::offset_of!(FrontalSyrkDsParams, alpha) == 32);
    assert!(std::mem::offset_of!(FrontalSyrkDsParams, beta) == 40);

    assert!(std::mem::size_of::<FrontalTrsmParams>() == 32);
};

// SAFETY: Every params struct above is `#[repr(C)]` composed exclusively of initialized
// `u32`/`f32`/`[f32; 2]` fields with explicit padding and compile-time size/offset assertions.
unsafe impl MetalPod for FrontalGemmF32Params {}
unsafe impl MetalPod for FrontalGemmDsParams {}
unsafe impl MetalPod for FrontalSyrkF32Params {}
unsafe impl MetalPod for FrontalSyrkDsParams {}
unsafe impl MetalPod for FrontalTrsmParams {}

const FRONTAL_MSL_BODY: &str = r#"
struct FrontalGemmF32Params {
    uint m;
    uint n;
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint b_row_off;
    uint b_col_off;
    uint c_row_off;
    uint c_col_off;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct FrontalGemmDsParams {
    uint m;
    uint n;
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint b_row_off;
    uint b_col_off;
    uint c_row_off;
    uint c_col_off;
    float2 alpha;
    float2 beta;
};

struct FrontalSyrkF32Params {
    uint m;
    uint k;
    uint lda;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint c_row_off;
    uint c_col_off;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct FrontalSyrkDsParams {
    uint m;
    uint k;
    uint lda;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint c_row_off;
    uint c_col_off;
    float2 alpha;
    float2 beta;
};

struct FrontalTrsmParams {
    uint m;
    uint k;
    uint ldl;
    uint ldb;
    uint l_row_off;
    uint l_col_off;
    uint b_row_off;
    uint b_col_off;
};

static_assert(sizeof(FrontalGemmF32Params) == 64, "FrontalGemmF32Params size");
static_assert(sizeof(FrontalGemmDsParams) == 64, "FrontalGemmDsParams size");
static_assert(sizeof(FrontalSyrkF32Params) == 48, "FrontalSyrkF32Params size");
static_assert(sizeof(FrontalSyrkDsParams) == 48, "FrontalSyrkDsParams size");
static_assert(sizeof(FrontalTrsmParams) == 32, "FrontalTrsmParams size");

inline float2 frontal_ds_fma_fast(float2 a, float2 b, float2 c) {
    float p_hi = a.x * b.x;
    float p_lo = metal::fma(a.x, b.x, -p_hi);
    float p_c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p_lo));
    float s = c.x + p_hi;
    float bb = s - c.x;
    float e = (c.x - (s - bb)) + (p_hi - bb);
    float t = e + (c.y + p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 frontal_ds_fnma_fast(float2 a, float2 b, float2 c) {
    float p_hi = a.x * b.x;
    float p_lo = metal::fma(a.x, b.x, -p_hi);
    float p_c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p_lo));
    float s = c.x - p_hi;
    float bb = s - c.x;
    float e = (c.x - (s - bb)) - (p_hi + bb);
    float t = e + (c.y - p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

// Hardware `simdgroup_float8x8` FP32 GEMM: `32 × 32` output tile, `BK = 32`, `128` threads
// (`4` simdgroups, `2 × 2` grid of `16 × 16` simdgroup tiles), padded `+4` SRAM stride.
kernel void frontal_gemm_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant FrontalGemmF32Params& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint sg_row = (sg_id >> 1u) * 16u;
    const uint sg_col = (sg_id & 1u) * 16u;

    const uint lr = tid >> 5u;
    const uint lc = tid & 31u;

    metal::simdgroup_float8x8 acc00 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc01 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc10 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc11 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint num_tiles = (p.k + 31u) / 32u;
    const uint b_col = tg_col + lc;

    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 32u;
        const uint a_col = k0 + lc;

        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][lc] = (g_row < p.m && a_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + a_col)]
                : 0.0f;

            const uint g_k = k0 + r;
            Bs[r][lc] = (g_k < p.k && b_col < p.n)
                ? b[ulong(p.b_row_off + g_k) * ulong(p.ldb) + ulong(p.b_col_off + b_col)]
                : 0.0f;
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            metal::simdgroup_float8x8 fa0;
            metal::simdgroup_float8x8 fa1;
            metal::simdgroup_float8x8 fb0;
            metal::simdgroup_float8x8 fb1;

            metal::simdgroup_load(fa0, &As[sg_row][kk], 36u);
            metal::simdgroup_load(fa1, &As[sg_row + 8u][kk], 36u);
            metal::simdgroup_load(fb0, &Bs[kk][sg_col], 36u);
            metal::simdgroup_load(fb1, &Bs[kk][sg_col + 8u], 36u);

            metal::simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
            metal::simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
            metal::simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
            metal::simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    // Reuse `As` (`32 × 36`) as staging tile for coalesced bounds-guarded global stores.
    metal::simdgroup_store(acc00, &As[sg_row][sg_col], 36u);
    metal::simdgroup_store(acc01, &As[sg_row][sg_col + 8u], 36u);
    metal::simdgroup_store(acc10, &As[sg_row + 8u][sg_col], 36u);
    metal::simdgroup_store(acc11, &As[sg_row + 8u][sg_col + 8u], 36u);

    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (b_col < p.n) {
        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            if (g_row < p.m) {
                const ulong c_idx =
                    ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off + b_col);
                const float val = As[r][lc];
                if (p.beta == 0.0f) {
                    c[c_idx] = p.alpha * val;
                } else {
                    c[c_idx] = metal::fma(p.alpha, val, p.beta * c[c_idx]);
                }
            }
        }
    }
}

// `4 × 4` register-blocked `DoubleSingle` (`float2`) GEMM: `32 × 32` output tile per `8 × 8`
// threadgroup (`64` threads), `BK = 16`, padded `+1` SRAM stride.
kernel void frontal_gemm_ds(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* c [[buffer(2)]],
    constant FrontalGemmDsParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float2 As[32][17];
    threadgroup float2 Bs[16][33];

    const uint tid = lid.y * 8u + lid.x;
    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint a_lr = tid >> 4u;
    const uint a_lc = tid & 15u;
    const uint b_lr = tid >> 5u;
    const uint b_lc = tid & 31u;
    const uint b_col = tg_col + b_lc;

    float2 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = float2(0.0f, 0.0f);
        }
    }

    const uint num_tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 16u;
        const uint a_col = k0 + a_lc;

        for (uint r = a_lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][a_lc] = (g_row < p.m && a_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + a_col)]
                : float2(0.0f, 0.0f);
        }

        for (uint r = b_lr; r < 16u; r += 2u) {
            const uint g_k = k0 + r;
            Bs[r][b_lc] = (g_k < p.k && b_col < p.n)
                ? b[ulong(p.b_row_off + g_k) * ulong(p.ldb) + ulong(p.b_col_off + b_col)]
                : float2(0.0f, 0.0f);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            float2 a_reg[4];
            float2 b_reg[4];

            a_reg[0] = As[lid.y][q];
            a_reg[1] = As[lid.y + 8u][q];
            a_reg[2] = As[lid.y + 16u][q];
            a_reg[3] = As[lid.y + 24u][q];

            b_reg[0] = Bs[q][lid.x];
            b_reg[1] = Bs[q][lid.x + 8u];
            b_reg[2] = Bs[q][lid.x + 16u];
            b_reg[3] = Bs[q][lid.x + 24u];

            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    acc[i][j] = frontal_ds_fma_fast(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const bool beta_zero = (p.beta.x == 0.0f && p.beta.y == 0.0f);
    for (uint i = 0u; i < 4u; ++i) {
        const uint g_row = tg_row + lid.y + i * 8u;
        if (g_row >= p.m) {
            continue;
        }
        const ulong row_base = ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off);
        for (uint j = 0u; j < 4u; ++j) {
            const uint g_col = tg_col + lid.x + j * 8u;
            if (g_col < p.n) {
                const ulong c_idx = row_base + ulong(g_col);
                float2 scaled = ds_mul(p.alpha, acc[i][j]);
                if (beta_zero) {
                    c[c_idx] = scaled;
                } else {
                    c[c_idx] = ds_add(scaled, ds_mul(p.beta, c[c_idx]));
                }
            }
        }
    }
}

// Hardware `simdgroup_float8x8` lower-triangle FP32 SYRK: `32 × 32` output tile, `BK = 32`,
// `128` threads (`4` simdgroups), half-FLOP uniform upper-tile exit, padded `+4` SRAM stride.
kernel void frontal_syrk_lower_f32(
    device const float* a [[buffer(0)]],
    device float* c [[buffer(1)]],
    constant FrontalSyrkF32Params& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    if (tg_id.x > tg_id.y) {
        return;
    }

    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    const bool diag_tile = (tg_id.x == tg_id.y);
    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint sg_row = (sg_id >> 1u) * 16u;
    const uint sg_col = (sg_id & 1u) * 16u;
    const bool active_sg = !(diag_tile && sg_id == 1u);

    const uint lr = tid >> 5u;
    const uint lc = tid & 31u;

    metal::simdgroup_float8x8 acc00 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc01 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc10 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc11 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint num_tiles = (p.k + 31u) / 32u;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 32u;
        const uint p_col = k0 + lc;

        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][lc] = (g_row < p.m && p_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                : 0.0f;
        }

        if (!diag_tile) {
            for (uint r = lr; r < 32u; r += 4u) {
                const uint g_col = tg_col + r;
                Bs[r][lc] = (g_col < p.m && p_col < p.k)
                    ? a[ulong(p.a_row_off + g_col) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                    : 0.0f;
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (active_sg) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                metal::simdgroup_float8x8 fa0;
                metal::simdgroup_float8x8 fa1;
                metal::simdgroup_float8x8 fb0;
                metal::simdgroup_float8x8 fb1;

                metal::simdgroup_load(fa0, &As[sg_row][kk], 36u);
                metal::simdgroup_load(fa1, &As[sg_row + 8u][kk], 36u);

                if (diag_tile) {
                    metal::simdgroup_load(fb0, &As[sg_col][kk], 36u, ulong2(0u, 0u), true);
                    metal::simdgroup_load(fb1, &As[sg_col + 8u][kk], 36u, ulong2(0u, 0u), true);
                } else {
                    metal::simdgroup_load(fb0, &Bs[sg_col][kk], 36u, ulong2(0u, 0u), true);
                    metal::simdgroup_load(fb1, &Bs[sg_col + 8u][kk], 36u, ulong2(0u, 0u), true);
                }

                metal::simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
                metal::simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
                metal::simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
                metal::simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        metal::simdgroup_store(acc00, &As[sg_row][sg_col], 36u);
        metal::simdgroup_store(acc01, &As[sg_row][sg_col + 8u], 36u);
        metal::simdgroup_store(acc10, &As[sg_row + 8u][sg_col], 36u);
        metal::simdgroup_store(acc11, &As[sg_row + 8u][sg_col + 8u], 36u);
    }

    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const uint g_col = tg_col + lc;
    if (g_col < p.m) {
        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            if (g_row < p.m && g_row >= g_col) {
                const ulong c_idx =
                    ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off + g_col);
                const float val = As[r][lc];
                if (p.beta == 0.0f) {
                    c[c_idx] = p.alpha * val;
                } else {
                    c[c_idx] = metal::fma(p.alpha, val, p.beta * c[c_idx]);
                }
            }
        }
    }
}

// `4 × 4` register-blocked `DoubleSingle` (`float2`) lower-triangle SYRK: `32 × 32` output tile
// per `8 × 8` threadgroup (`64` threads), `BK = 16`, padded `+1` SRAM stride.
kernel void frontal_syrk_lower_ds(
    device const float2* a [[buffer(0)]],
    device float2* c [[buffer(1)]],
    constant FrontalSyrkDsParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    if (tg_id.x > tg_id.y) {
        return;
    }

    threadgroup float2 As[32][17];
    threadgroup float2 Bs[32][17];

    const bool diag_tile = (tg_id.x == tg_id.y);
    const uint tid = lid.y * 8u + lid.x;
    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint a_lr = tid >> 4u;
    const uint a_lc = tid & 15u;

    float2 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = float2(0.0f, 0.0f);
        }
    }

    const uint num_tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 16u;
        const uint p_col = k0 + a_lc;

        for (uint r = a_lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][a_lc] = (g_row < p.m && p_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                : float2(0.0f, 0.0f);
        }

        if (!diag_tile) {
            for (uint r = a_lr; r < 32u; r += 4u) {
                const uint g_col = tg_col + r;
                Bs[r][a_lc] = (g_col < p.m && p_col < p.k)
                    ? a[ulong(p.a_row_off + g_col) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                    : float2(0.0f, 0.0f);
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            float2 a_reg[4];
            float2 b_reg[4];

            a_reg[0] = As[lid.y][q];
            a_reg[1] = As[lid.y + 8u][q];
            a_reg[2] = As[lid.y + 16u][q];
            a_reg[3] = As[lid.y + 24u][q];

            if (diag_tile) {
                b_reg[0] = As[lid.x][q];
                b_reg[1] = As[lid.x + 8u][q];
                b_reg[2] = As[lid.x + 16u][q];
                b_reg[3] = As[lid.x + 24u][q];
            } else {
                b_reg[0] = Bs[lid.x][q];
                b_reg[1] = Bs[lid.x + 8u][q];
                b_reg[2] = Bs[lid.x + 16u][q];
                b_reg[3] = Bs[lid.x + 24u][q];
            }

            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    acc[i][j] = frontal_ds_fma_fast(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const bool beta_zero = (p.beta.x == 0.0f && p.beta.y == 0.0f);
    for (uint i = 0u; i < 4u; ++i) {
        const uint g_row = tg_row + lid.y + i * 8u;
        if (g_row >= p.m) {
            continue;
        }
        const ulong row_base = ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off);
        for (uint j = 0u; j < 4u; ++j) {
            const uint g_col = tg_col + lid.x + j * 8u;
            if (g_col < p.m && g_row >= g_col) {
                const ulong c_idx = row_base + ulong(g_col);
                float2 scaled = ds_mul(p.alpha, acc[i][j]);
                if (beta_zero) {
                    c[c_idx] = scaled;
                } else {
                    c[c_idx] = ds_add(scaled, ds_mul(p.beta, c[c_idx]));
                }
            }
        }
    }
}

kernel void frontal_trsm_right_lower_trans_f32(
    device const float* l [[buffer(0)]],
    device float* b [[buffer(1)]],
    constant FrontalTrsmParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float Xs[16][17];
    threadgroup float Ls[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint num_ktiles = (p.k + 15u) / 16u;

    for (uint tb = 0u; tb < num_ktiles; ++tb) {
        const uint j0 = tb * 16u;
        const uint tile_cols = metal::min(16u, p.k - j0);
        const uint col_j = j0 + lid.x;

        float acc = (row < p.m && col_j < p.k)
            ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)]
            : 0.0f;

        for (uint qb = 0u; qb < tb; ++qb) {
            const uint q0 = qb * 16u;

            Xs[lid.y][lid.x] = (row < p.m && q0 + lid.x < p.k)
                ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + q0 + lid.x)]
                : 0.0f;
            Ls[lid.y][lid.x] = (j0 + lid.y < p.k && q0 + lid.x < p.k)
                ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + q0 + lid.x)]
                : 0.0f;

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 16u; ++q) {
                acc = metal::fma(-Xs[lid.y][q], Ls[lid.x][q], acc);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Read strictly lower triangle of diagonal block `L_11`.
        Ls[lid.y][lid.x] = (j0 + lid.y < p.k && lid.x <= lid.y)
            ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + j0 + lid.x)]
            : 0.0f;
        Xs[lid.y][lid.x] = acc;

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint jj = 0u; jj < tile_cols; ++jj) {
            if (lid.x == jj) {
                Xs[lid.y][jj] = Xs[lid.y][jj] / Ls[jj][jj];
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (lid.x > jj && lid.x < tile_cols) {
                Xs[lid.y][lid.x] = metal::fma(-Xs[lid.y][jj], Ls[lid.x][jj], Xs[lid.y][lid.x]);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (row < p.m && col_j < p.k) {
            b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)] = Xs[lid.y][lid.x];
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_device);
    }
}

kernel void frontal_trsm_right_lower_trans_ds(
    device const float2* l [[buffer(0)]],
    device float2* b [[buffer(1)]],
    constant FrontalTrsmParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float2 Xs[16][17];
    threadgroup float2 Ls[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint num_ktiles = (p.k + 15u) / 16u;

    for (uint tb = 0u; tb < num_ktiles; ++tb) {
        const uint j0 = tb * 16u;
        const uint tile_cols = metal::min(16u, p.k - j0);
        const uint col_j = j0 + lid.x;

        float2 acc = (row < p.m && col_j < p.k)
            ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)]
            : float2(0.0f, 0.0f);

        for (uint qb = 0u; qb < tb; ++qb) {
            const uint q0 = qb * 16u;

            Xs[lid.y][lid.x] = (row < p.m && q0 + lid.x < p.k)
                ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + q0 + lid.x)]
                : float2(0.0f, 0.0f);
            Ls[lid.y][lid.x] = (j0 + lid.y < p.k && q0 + lid.x < p.k)
                ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + q0 + lid.x)]
                : float2(0.0f, 0.0f);

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 16u; ++q) {
                acc = frontal_ds_fnma_fast(Xs[lid.y][q], Ls[lid.x][q], acc);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Read strictly lower triangle of diagonal block `L_11`.
        Ls[lid.y][lid.x] = (j0 + lid.y < p.k && lid.x <= lid.y)
            ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + j0 + lid.x)]
            : float2(0.0f, 0.0f);
        Xs[lid.y][lid.x] = acc;

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint jj = 0u; jj < tile_cols; ++jj) {
            if (lid.x == jj) {
                Xs[lid.y][jj] = ds_div(Xs[lid.y][jj], Ls[jj][jj]);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (lid.x > jj && lid.x < tile_cols) {
                Xs[lid.y][lid.x] = frontal_ds_fnma_fast(Xs[lid.y][jj], Ls[lid.x][jj], Xs[lid.y][lid.x]);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (row < p.m && col_j < p.k) {
            b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)] = Xs[lid.y][lid.x];
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_device);
    }
}
"#;

struct FrontalPipelines {
    gemm_f32: Arc<MetalPipeline>,
    gemm_ds: Arc<MetalPipeline>,
    syrk_f32: Arc<MetalPipeline>,
    syrk_ds: Arc<MetalPipeline>,
    trsm_f32: Arc<MetalPipeline>,
    trsm_ds: Arc<MetalPipeline>,
}

static FRONTAL_PIPELINES: OnceLock<Result<FrontalPipelines, String>> = OnceLock::new();

fn frontal_pipelines(ctx: &MetalContext) -> Result<&'static FrontalPipelines, MetalError> {
    let res = FRONTAL_PIPELINES.get_or_init(|| {
        let src = format!(
            "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n{DS_FLOAT2_MSL_HEADER}\n{FRONTAL_MSL_BODY}"
        );
        let names = [
            "frontal_gemm_f32",
            "frontal_gemm_ds",
            "frontal_syrk_lower_f32",
            "frontal_syrk_lower_ds",
            "frontal_trsm_right_lower_trans_f32",
            "frontal_trsm_right_lower_trans_ds",
        ];

        // Compile with `fast_math = false` so Knuth/Dekker EFTs in `ds_float2` retain exact IEEE rounding.
        let pipes = ctx
            .compile_library_kernels_with_options("gemmstone_frontal_msl_v2", &src, &names, false)
            .map_err(|e| e.to_string())?;
        let [gemm_f32, gemm_ds, syrk_f32, syrk_ds, trsm_f32, trsm_ds]: [Arc<MetalPipeline>; 6] =
            pipes
                .try_into()
                .map_err(|_| "expected 6 frontal MSL pipelines".to_string())?;

        Ok(FrontalPipelines {
            gemm_f32,
            gemm_ds,
            syrk_f32,
            syrk_ds,
            trsm_f32,
            trsm_ds,
        })
    });

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "frontal".into(),
        message: msg.clone(),
    })
}

struct FrontalGpuState {
    ctx: &'static MetalContext,
    pipes: &'static FrontalPipelines,
    arena: SharedMetalArena,
}

impl FrontalGpuState {
    #[inline]
    fn supports_fp32_simdgroup(&self, pipe: &MetalPipeline) -> bool {
        pipe.thread_execution_width() == 32 && pipe.max_threads_per_threadgroup() >= FP32_TG_THREADS
    }
}

/// Outcome of attempting UMA-resident GPU factorization.
enum UmaAttempt {
    Completed(MetalFrontalStats),
    FallbackToCpu,
}

/// Reusable Apple Silicon Metal GPU / CPU offload engine for large supernodal frontal BLAS-3
/// operations (`GEMM`, lower `SYRK`, right lower-transpose `TRSM`) and UMA-resident blocked dense
/// frontal Cholesky / LU factorizations.
///
/// Automatically offloads fronts with dimension `>= options.min_front_dim` (default `512`) onto
/// hardware `simdgroup_float8x8` (`Fp32`) or `4 × 4` register-blocked `DoubleSingle` Metal shaders
/// over Unified Memory, and falls back transparently to CPU `FP64` below the cutoff or whenever
/// Metal is unavailable / disabled (`CAULDRUN_DISABLE_METAL=1`).
pub struct MetalFrontalOffload {
    options: MetalFrontalOptions,
    gpu: Option<FrontalGpuState>,
}

impl Default for MetalFrontalOffload {
    fn default() -> Self {
        Self::new(MetalFrontalOptions::default()).expect("default MetalFrontalOptions are valid")
    }
}

impl std::fmt::Debug for MetalFrontalOffload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalFrontalOffload")
            .field("options", &self.options)
            .field("using_metal", &self.gpu.is_some())
            .finish()
    }
}

impl MetalFrontalOffload {
    /// Create a [`MetalFrontalOffload`] engine with explicit [`MetalFrontalOptions`].
    ///
    /// Compiles and caches the tiled MSL frontal pipelines when Metal is available, and falls back
    /// cleanly to CPU `FP64` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if [`MetalFrontalOptions::validate`] rejects `options`.
    pub fn new(options: MetalFrontalOptions) -> Result<Self, SolveError> {
        options.validate()?;

        let gpu = MetalContext::global().and_then(|ctx| {
            frontal_pipelines(ctx).ok().map(|pipes| FrontalGpuState {
                ctx,
                pipes,
                arena: SharedMetalArena::new(ctx),
            })
        });

        Ok(Self { options, gpu })
    }

    /// Active frontal offload options.
    #[inline]
    pub const fn options(&self) -> MetalFrontalOptions {
        self.options
    }

    /// Returns `true` when Apple Metal GPU frontal pipelines are active.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Compute `C <- alpha * A * B + beta * C` (`A` is `m × k`, `B` is `k × n`, `C` is `m × n`).
    ///
    /// Dispatches to the `32 × 32` hardware `simdgroup_float8x8` (`Fp32`) or `4 × 4`
    /// register-blocked `DoubleSingle` Metal kernel when `max(m, n) >= options.min_front_dim` and
    /// Metal is active, falling back transparently to CPU `FP64` below the cutoff or when Metal is
    /// disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.ncols() != b.nrows()`, `c.nrows() != a.nrows()`,
    /// or `c.ncols() != b.ncols()`, or [`SolveError::Numeric`] if `alpha`/`beta` is non-finite.
    pub fn frontal_gemm(
        &mut self,
        alpha: f64,
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        let (m, k) = a.shape();
        let (bk, n) = b.shape();

        if k != bk {
            return Err(SolveError::DimensionMismatch {
                expected: (k, n),
                actual: (bk, n),
            });
        }
        if c.shape() != (m, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (m, n),
                actual: c.shape(),
            });
        }
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }

        let front_dim = m.max(n);
        let mut stats = MetalFrontalStats {
            front_dim,
            ..Default::default()
        };

        if m == 0 || n == 0 {
            return Ok(stats);
        }

        if k == 0 {
            for r in 0..m {
                for col in 0..n {
                    let v = c.get_mut(r, col).unwrap();
                    *v = if beta == 0.0 { 0.0 } else { *v * beta };
                }
            }
            stats.cpu_fallbacks = 1;
            return Ok(stats);
        }

        let try_gpu = front_dim >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu
            && let Ok(gpu_us) =
                self.dispatch_gemm_views_gpu(m, n, k, alpha, a, b, beta, c.reborrow())
        {
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = gpu_us;
            return Ok(stats);
        }

        let a_rm = pack_view_row_major(a);
        let b_rm = pack_view_row_major(b);
        let mut c_rm = pack_view_row_major(c.as_view());
        cpu_gemm_rm(m, n, k, alpha, &a_rm, &b_rm, beta, &mut c_rm);
        unpack_row_major_to_view(&c_rm, m, n, c);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Compute the lower-triangle symmetric rank-`k` update `C <- beta * C + alpha * A * A^T`
    /// (`A` is `m × k`, `C` is `m × m`, reading and writing only `row >= col`).
    ///
    /// Dispatches to the half-FLOP `32 × 32` lower-triangle Metal kernel when
    /// `m >= options.min_front_dim` and Metal is active, falling back transparently to CPU `FP64`
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `c` is not square, [`SolveError::DimensionMismatch`]
    /// if `c.nrows() != a.nrows()`, or [`SolveError::Numeric`] if `alpha`/`beta` is non-finite.
    pub fn frontal_syrk_lower(
        &mut self,
        alpha: f64,
        a: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        let (m, k) = a.shape();
        if c.nrows() != c.ncols() {
            return Err(SolveError::NonSquare);
        }
        if c.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, m),
                actual: c.shape(),
            });
        }
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }

        let mut stats = MetalFrontalStats {
            front_dim: m,
            ..Default::default()
        };

        if m == 0 {
            return Ok(stats);
        }

        if k == 0 {
            for r in 0..m {
                for col in 0..=r {
                    let v = c.get_mut(r, col).unwrap();
                    *v = if beta == 0.0 { 0.0 } else { *v * beta };
                }
            }
            stats.cpu_fallbacks = 1;
            return Ok(stats);
        }

        let try_gpu = m >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu
            && let Ok(gpu_us) =
                self.dispatch_syrk_lower_views_gpu(m, k, alpha, a, beta, c.reborrow())
        {
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = gpu_us;
            return Ok(stats);
        }

        let a_rm = pack_view_row_major(a);
        let mut c_rm = pack_lower_row_major(c.as_view());
        cpu_syrk_lower_rm(m, k, alpha, &a_rm, beta, &mut c_rm);
        unpack_lower_row_major_to_view(&c_rm, m, c);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Solve `X * L^T = B` in place (`B <- B * L^{-T}`) where `B` is `m × k` and `L` is `k × k`
    /// lower triangular with non-zero diagonal entries.
    ///
    /// Dispatches to the `16 × 16` tiled Metal kernel when `m >= options.min_front_dim` and Metal
    /// is active, falling back transparently to CPU `FP64` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `l` is not square, [`SolveError::DimensionMismatch`]
    /// if `b.ncols() != l.nrows()`, or [`SolveError::Numeric`] if a diagonal entry of `L` is
    /// zero or non-finite.
    pub fn frontal_trsm_right_lower_trans(
        &mut self,
        l: MatrixView<'_, f64>,
        mut b: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        let (m, k) = b.shape();
        if l.nrows() != l.ncols() {
            return Err(SolveError::NonSquare);
        }
        if l.nrows() != k {
            return Err(SolveError::DimensionMismatch {
                expected: (k, k),
                actual: l.shape(),
            });
        }

        let mut stats = MetalFrontalStats {
            front_dim: m.max(k),
            ..Default::default()
        };

        if m == 0 || k == 0 {
            return Ok(stats);
        }

        for j in 0..k {
            let d = *l.get(j, j).unwrap();
            if !d.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            if d == 0.0 {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: j }));
            }
        }

        let try_gpu = m >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu && let Ok(gpu_us) = self.dispatch_trsm_views_gpu(m, k, l, b.reborrow()) {
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = gpu_us;
            return Ok(stats);
        }

        let l_rm = pack_view_row_major(l);
        let mut b_rm = pack_view_row_major(b.as_view());
        cpu_trsm_right_lower_trans_rm(m, k, &l_rm, &mut b_rm)?;
        unpack_row_major_to_view(&b_rm, m, k, b);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Blocked lower-triangular Cholesky factorization `A = L L^T` in place on an `n × n`
    /// symmetric positive-definite frontal matrix (reading and overwriting only the lower
    /// triangle `row >= col`).
    ///
    /// When `n >= options.min_front_dim` and Metal is active, uploads the lower triangle **once**
    /// into a UMA-resident [`SharedMetalBuffer`], factors each `nb × nb` (`nb = options.panel_width`)
    /// diagonal block in `FP64` on CPU, dispatches `TRSM` + lower-triangle `SYRK` directly
    /// in-place on sub-windows of the resident buffer while `n - k >= options.min_front_dim`, and
    /// downloads the completed factor **once** (completing any small tail below `min_front_dim`
    /// transparently in `FP64` on CPU).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `front` is not square,
    /// [`SolveError::Numeric`] with [`NumericError::NotPositiveDefinite`] if a diagonal pivot is
    /// `<= 0`, or [`NumericError::NonFinite`] if a non-finite entry is encountered.
    pub fn potrf_lower_in_place(
        &mut self,
        mut front: MatrixViewMut<'_, f64>,
    ) -> Result<MetalFrontalStats, SolveError> {
        if front.nrows() != front.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = front.nrows();
        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        if n == 0 {
            return Ok(stats);
        }

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        if n >= min_front && n > panel_w && self.gpu.is_some() {
            match self.potrf_lower_uma(n, front.reborrow())? {
                UmaAttempt::Completed(uma_stats) => return Ok(uma_stats),
                UmaAttempt::FallbackToCpu => {}
            }
        }

        let mut work = pack_lower_row_major(front.as_view());
        let cpu_fallbacks = cpu_potrf_blocked_in_place(&mut work, n, panel_w, 0)?;
        stats.cpu_fallbacks = cpu_fallbacks;
        unpack_lower_row_major_to_view(&work, n, front);

        Ok(stats)
    }

    /// Blocked partial-pivoted LU factorization `P A = L U` in place on an `n × n` general dense
    /// frontal matrix.
    ///
    /// Stores the unit lower-triangular factor `L` strictly below the diagonal and upper-triangular
    /// factor `U` on and above the diagonal, recording the sequence of row pivot swaps into `piv`
    /// (`piv[k]` is the row swapped with row `k` at step `k`, so applying swaps `k = 0..n` in
    /// order to `A` yields `P A = L U`).
    ///
    /// When `n >= options.min_front_dim` and Metal is active, uploads the frontal matrix **once**
    /// into a UMA-resident [`SharedMetalBuffer`], factors each `rem × nb` panel and `L_11 U_12 = A_12`
    /// in `FP64` on CPU, applies row swaps directly in UMA memory, dispatches the trailing
    /// `A_22 <- A_22 - L_21 U_12` Schur complement in-place on sub-windows of the resident buffer
    /// while `n - k >= options.min_front_dim`, and reads back **once** (completing any small tail
    /// below `min_front_dim` seamlessly in `FP64` on CPU).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `front` is not square,
    /// [`SolveError::DimensionMismatch`] if `piv.len() != front.nrows()`,
    /// [`SolveError::Numeric`] with [`NumericError::Singular`] on a zero pivot, or
    /// [`NumericError::NonFinite`] if a non-finite entry is encountered.
    pub fn lu_in_place(
        &mut self,
        mut front: MatrixViewMut<'_, f64>,
        piv: &mut [usize],
    ) -> Result<MetalFrontalStats, SolveError> {
        if front.nrows() != front.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = front.nrows();
        if piv.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (piv.len(), 1),
            });
        }

        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        if n == 0 {
            return Ok(stats);
        }

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        if n >= min_front && n > panel_w && self.gpu.is_some() {
            match self.lu_uma(n, front.reborrow(), piv)? {
                UmaAttempt::Completed(uma_stats) => return Ok(uma_stats),
                UmaAttempt::FallbackToCpu => {}
            }
        }

        let mut work = pack_view_row_major(front.as_view());
        let cpu_fallbacks = cpu_lu_blocked_from(&mut work, n, panel_w, 0, piv)?;
        stats.cpu_fallbacks = cpu_fallbacks;
        unpack_row_major_to_view(&work, n, n, front);

        Ok(stats)
    }

    /// Return `true` when `symbolic`'s peak supernodal front dimension meets or exceeds
    /// [`MetalFrontalOptions::min_front_dim`] and Metal GPU offload is active.
    #[cfg(feature = "sparse")]
    #[inline]
    pub fn should_offload_symbolic_cholesky<I: SparseIndex>(
        &self,
        symbolic: &SymbolicCholesky<I>,
    ) -> bool {
        self.is_using_metal()
            && symbolic.memory_telemetry::<f64>().max_front_dim >= self.options.min_front_dim
    }

    /// Gather the dense symmetric frontal submatrix indexed by `front_nodes` from a sparse SPD
    /// matrix `mat` into row-major `front_buf` (`front_nodes.len()²`) and factor its lower
    /// triangle in place via [`Self::potrf_lower_in_place`].
    ///
    /// Useful for offloading large supernodal separator or Schur-complement fronts extracted from
    /// sparse SPD assemblies.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::OutOfRange`] if
    /// any node index in `front_nodes` is `>= mat.nrows()` or `front_nodes.len()²` overflows,
    /// [`SolveError::DimensionMismatch`] if `front_buf.len() != front_nodes.len()²`, or
    /// propagates [`SolveError`] from [`Self::potrf_lower_in_place`].
    #[cfg(feature = "sparse")]
    pub fn assemble_and_factor_sparse_front<I: SparseIndex>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
        front_nodes: &[usize],
        front_buf: &mut [f64],
    ) -> Result<MetalFrontalStats, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n_sparse = mat.nrows();
        let m = front_nodes.len();
        let expected = m.checked_mul(m).ok_or(SolveError::OutOfRange)?;
        if front_buf.len() != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, 1),
                actual: (front_buf.len(), 1),
            });
        }

        let mut local_of = vec![usize::MAX; n_sparse];
        for (local_idx, &node) in front_nodes.iter().enumerate() {
            if node >= n_sparse {
                return Err(SolveError::OutOfRange);
            }
            local_of[node] = local_idx;
        }

        front_buf.fill(0.0);

        match mat.major() {
            Major::Row => {
                for (local_r, &global_r) in front_nodes.iter().enumerate() {
                    let (cols, vals) = mat.lane(global_r);
                    for (&global_c_i, &v) in cols.iter().zip(vals) {
                        let local_c = local_of[global_c_i.to_usize()];
                        if local_c != usize::MAX {
                            let (lo_r, lo_c) = if local_r >= local_c {
                                (local_r, local_c)
                            } else {
                                (local_c, local_r)
                            };
                            front_buf[lo_r * m + lo_c] = v;
                        }
                    }
                }
            }
            Major::Col => {
                for (local_c, &global_c) in front_nodes.iter().enumerate() {
                    let (rows, vals) = mat.lane(global_c);
                    for (&global_r_i, &v) in rows.iter().zip(vals) {
                        let local_r = local_of[global_r_i.to_usize()];
                        if local_r != usize::MAX {
                            let (lo_r, lo_c) = if local_r >= local_c {
                                (local_r, local_c)
                            } else {
                                (local_c, local_r)
                            };
                            front_buf[lo_r * m + lo_c] = v;
                        }
                    }
                }
            }
        }

        let view = MatrixViewMut::from_row_major(front_buf, m, m)?;
        self.potrf_lower_in_place(view)
    }

    fn potrf_lower_uma(
        &self,
        n: usize,
        mut front: MatrixViewMut<'_, f64>,
    ) -> Result<UmaAttempt, SolveError> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Ok(n_u32) = u32::try_from(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Some(nn) = n.checked_mul(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.syrk_f32) {
                    return Ok(UmaAttempt::FallbackToCpu);
                }

                let Ok(mut front_buf) = gpu.arena.lease::<f32>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload lower triangle ONCE into the UMA-resident buffer.
                match upload_lower_f64_to_f32(front.as_view(), n, front_buf.as_mut_slice::<f32>(nn))
                {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut l11 = vec![0.0_f64; panel_w * panel_w];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `nb × nb` lower diagonal block `A_11` from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<f32>(nn);
                        for r in 0..nb {
                            let src_row = (k + r) * n + k;
                            for c in 0..=r {
                                l11[r * nb + c] = f64::from(src[src_row + c]);
                            }
                        }
                    }

                    cpu_potrf_lower_diag_block(&mut l11, nb, 0, nb, k)?;

                    // 2. Write ONLY factored `L_11` (`nb × nb`) back into UMA.
                    {
                        let dst = front_buf.as_mut_slice::<f32>(nn);
                        for r in 0..nb {
                            let dst_row = (k + r) * n + k;
                            for c in 0..=r {
                                let v = l11[r * nb + c] as f32;
                                if !v.is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                dst[dst_row + c] = v;
                            }
                        }
                    }

                    // 3. Fuse `TRSM(A_21)` + `SYRK(A_22)` in-place on `front_buf` in ONE command buffer.
                    if trail > 0 {
                        let Ok(gpu_us) = dispatch_potrf_panel_f32_resident(
                            gpu, &front_buf, n_u32, k as u32, nb as u32, trail,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        stats.gpu_dispatches += 2;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats.total_gpu_us.saturating_add(gpu_us);
                    }

                    k += nb;
                }

                // 4. Download ONCE from UMA; finish any remaining `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<f32>(nn);

                if k < n {
                    let rem = n - k;
                    let mut tail = vec![0.0_f64; rem * rem];
                    for r in 0..rem {
                        let src_row = (k + r) * n + k;
                        let dst_row = r * rem;
                        for c in 0..=r {
                            let v = f64::from(src[src_row + c]);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            tail[dst_row + c] = v;
                        }
                    }

                    let cpu_fb = cpu_potrf_blocked_in_place(&mut tail, rem, panel_w, k)?;
                    stats.cpu_fallbacks += cpu_fb;

                    download_lower_f32_cols_to_view(src, n, k, front.reborrow())?;
                    unpack_lower_submatrix_to_view(&tail, rem, k, front);
                } else {
                    download_lower_f32_cols_to_view(src, n, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
            MetalFrontalPrecision::DoubleSingle => {
                let Ok(mut front_buf) = gpu.arena.lease::<[f32; 2]>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload lower triangle ONCE into the UMA-resident buffer.
                match upload_lower_f64_to_ds(
                    front.as_view(),
                    n,
                    front_buf.as_mut_slice::<[f32; 2]>(nn),
                ) {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut l11 = vec![0.0_f64; panel_w * panel_w];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `nb × nb` lower diagonal block `A_11` from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<[f32; 2]>(nn);
                        for r in 0..nb {
                            let src_row = (k + r) * n + k;
                            for c in 0..=r {
                                l11[r * nb + c] = ds_to_f64(src[src_row + c]);
                            }
                        }
                    }

                    cpu_potrf_lower_diag_block(&mut l11, nb, 0, nb, k)?;

                    // 2. Write ONLY factored `L_11` (`nb × nb`) back into UMA.
                    {
                        let dst = front_buf.as_mut_slice::<[f32; 2]>(nn);
                        for r in 0..nb {
                            let dst_row = (k + r) * n + k;
                            for c in 0..=r {
                                let ds = f64_to_ds(l11[r * nb + c]);
                                if !ds[0].is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                dst[dst_row + c] = ds;
                            }
                        }
                    }

                    // 3. Fuse `TRSM(A_21)` + `SYRK(A_22)` in-place on `front_buf` in ONE command buffer.
                    if trail > 0 {
                        let Ok(gpu_us) = dispatch_potrf_panel_ds_resident(
                            gpu, &front_buf, n_u32, k as u32, nb as u32, trail,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        stats.gpu_dispatches += 2;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats.total_gpu_us.saturating_add(gpu_us);
                    }

                    k += nb;
                }

                // 4. Download ONCE from UMA; finish any remaining `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<[f32; 2]>(nn);

                if k < n {
                    let rem = n - k;
                    let mut tail = vec![0.0_f64; rem * rem];
                    for r in 0..rem {
                        let src_row = (k + r) * n + k;
                        let dst_row = r * rem;
                        for c in 0..=r {
                            let v = ds_to_f64(src[src_row + c]);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            tail[dst_row + c] = v;
                        }
                    }

                    let cpu_fb = cpu_potrf_blocked_in_place(&mut tail, rem, panel_w, k)?;
                    stats.cpu_fallbacks += cpu_fb;

                    download_lower_ds_cols_to_view(src, n, k, front.reborrow())?;
                    unpack_lower_submatrix_to_view(&tail, rem, k, front);
                } else {
                    download_lower_ds_cols_to_view(src, n, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
        }
    }

    fn lu_uma(
        &self,
        n: usize,
        mut front: MatrixViewMut<'_, f64>,
        piv: &mut [usize],
    ) -> Result<UmaAttempt, SolveError> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Ok(n_u32) = u32::try_from(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };
        let Some(nn) = n.checked_mul(n) else {
            return Ok(UmaAttempt::FallbackToCpu);
        };

        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        let mut stats = MetalFrontalStats {
            front_dim: n,
            ..Default::default()
        };

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.gemm_f32) {
                    return Ok(UmaAttempt::FallbackToCpu);
                }

                let Ok(mut front_buf) = gpu.arena.lease::<f32>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload full matrix ONCE into UMA-resident buffer.
                match upload_full_f64_to_f32(front.as_view(), n, front_buf.as_mut_slice::<f32>(nn))
                {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut panel = vec![0.0_f64; n * panel_w];
                let mut u12 = vec![0.0_f64; panel_w * n];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `rem × nb` panel from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<f32>(nn);
                        for r in 0..rem {
                            let src_row = (k + r) * n + k;
                            let dst_row = r * nb;
                            for c in 0..nb {
                                panel[dst_row + c] = f64::from(src[src_row + c]);
                            }
                        }
                    }

                    // 2. Partial-pivoted panel LU in FP64 on CPU.
                    cpu_lu_panel_in_place(&mut panel[..rem * nb], rem, nb, k, piv)?;

                    // 3. Write factored `rem × nb` panel back to UMA and apply row swaps directly
                    //    in UMA memory (cols `0..k` and `k+nb..n`) with zero f64 conversion.
                    {
                        let buf = front_buf.as_mut_slice::<f32>(nn);
                        for r in 0..rem {
                            let dst_row = (k + r) * n + k;
                            let src_row = r * nb;
                            for c in 0..nb {
                                let v = panel[src_row + c] as f32;
                                if !v.is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                buf[dst_row + c] = v;
                            }
                        }

                        apply_row_swaps_outside_panel(buf, n, k, nb, piv);
                    }

                    if trail > 0 {
                        // 4. Read ONLY `A_12` (`nb × trail`), solve `L_11 U_12 = A_12` in FP64,
                        //    and write `U_12` back to UMA.
                        {
                            let src = front_buf.as_slice::<f32>(nn);
                            for r in 0..nb {
                                let src_row = (k + r) * n + (k + nb);
                                let dst_row = r * trail;
                                for c in 0..trail {
                                    u12[dst_row + c] = f64::from(src[src_row + c]);
                                }
                            }
                        }

                        cpu_lu_solve_u12(&panel[..rem * nb], nb, trail, &mut u12[..nb * trail]);

                        {
                            let dst = front_buf.as_mut_slice::<f32>(nn);
                            for r in 0..nb {
                                let dst_row = (k + r) * n + (k + nb);
                                let src_row = r * trail;
                                for c in 0..trail {
                                    let v = u12[src_row + c] as f32;
                                    if !v.is_finite() {
                                        return Err(SolveError::Numeric(NumericError::NonFinite));
                                    }
                                    dst[dst_row + c] = v;
                                }
                            }
                        }

                        // 5. Trailing Schur complement `A_22 <- A_22 - L_21 U_12` directly in-place in UMA.
                        let Ok(gemm_us) = dispatch_lu_schur_f32_resident(
                            gpu, &front_buf, n_u32, k as u32, nb as u32, trail,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        stats.gpu_dispatches += 1;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats.total_gpu_us.saturating_add(gemm_us);
                    }

                    k += nb;
                }

                // 6. Download ONCE from UMA; finish any `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<f32>(nn);
                if k < n {
                    if let Some(slice) = front.as_row_major_slice_mut() {
                        for (dst, &s) in slice.iter_mut().zip(src.iter()) {
                            let v = f64::from(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(slice, n, panel_w, k, piv)?;
                    } else {
                        let mut work = vec![0.0_f64; nn];
                        for (dst, &s) in work.iter_mut().zip(src.iter()) {
                            let v = f64::from(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(&mut work, n, panel_w, k, piv)?;
                        unpack_row_major_to_view(&work, n, n, front);
                    }
                } else {
                    download_full_f32_to_view(src, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
            MetalFrontalPrecision::DoubleSingle => {
                let Ok(mut front_buf) = gpu.arena.lease::<[f32; 2]>(nn) else {
                    return Ok(UmaAttempt::FallbackToCpu);
                };

                // Upload full matrix ONCE into UMA-resident buffer.
                match upload_full_f64_to_ds(
                    front.as_view(),
                    n,
                    front_buf.as_mut_slice::<[f32; 2]>(nn),
                ) {
                    Ok(()) => {}
                    Err(UploadError::NonFinite) => {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    Err(UploadError::Overflow) => return Ok(UmaAttempt::FallbackToCpu),
                }

                let mut panel = vec![0.0_f64; n * panel_w];
                let mut u12 = vec![0.0_f64; panel_w * n];
                let mut k = 0usize;

                while k < n && (n - k) >= min_front {
                    let rem = n - k;
                    let nb = panel_w.min(rem);
                    let trail = rem - nb;

                    // 1. Read ONLY the `rem × nb` panel from UMA into FP64.
                    {
                        let src = front_buf.as_slice::<[f32; 2]>(nn);
                        for r in 0..rem {
                            let src_row = (k + r) * n + k;
                            let dst_row = r * nb;
                            for c in 0..nb {
                                panel[dst_row + c] = ds_to_f64(src[src_row + c]);
                            }
                        }
                    }

                    // 2. Partial-pivoted panel LU in FP64 on CPU.
                    cpu_lu_panel_in_place(&mut panel[..rem * nb], rem, nb, k, piv)?;

                    // 3. Write factored `rem × nb` panel back to UMA and apply row swaps directly
                    //    in UMA memory (cols `0..k` and `k+nb..n`) with zero f64 conversion.
                    {
                        let buf = front_buf.as_mut_slice::<[f32; 2]>(nn);
                        for r in 0..rem {
                            let dst_row = (k + r) * n + k;
                            let src_row = r * nb;
                            for c in 0..nb {
                                let ds = f64_to_ds(panel[src_row + c]);
                                if !ds[0].is_finite() {
                                    return Err(SolveError::Numeric(NumericError::NonFinite));
                                }
                                buf[dst_row + c] = ds;
                            }
                        }

                        apply_row_swaps_outside_panel(buf, n, k, nb, piv);
                    }

                    if trail > 0 {
                        // 4. Read ONLY `A_12` (`nb × trail`), solve `L_11 U_12 = A_12` in FP64,
                        //    and write `U_12` back to UMA.
                        {
                            let src = front_buf.as_slice::<[f32; 2]>(nn);
                            for r in 0..nb {
                                let src_row = (k + r) * n + (k + nb);
                                let dst_row = r * trail;
                                for c in 0..trail {
                                    u12[dst_row + c] = ds_to_f64(src[src_row + c]);
                                }
                            }
                        }

                        cpu_lu_solve_u12(&panel[..rem * nb], nb, trail, &mut u12[..nb * trail]);

                        {
                            let dst = front_buf.as_mut_slice::<[f32; 2]>(nn);
                            for r in 0..nb {
                                let dst_row = (k + r) * n + (k + nb);
                                let src_row = r * trail;
                                for c in 0..trail {
                                    let ds = f64_to_ds(u12[src_row + c]);
                                    if !ds[0].is_finite() {
                                        return Err(SolveError::Numeric(NumericError::NonFinite));
                                    }
                                    dst[dst_row + c] = ds;
                                }
                            }
                        }

                        // 5. Trailing Schur complement `A_22 <- A_22 - L_21 U_12` directly in-place in UMA.
                        let Ok(gemm_us) = dispatch_lu_schur_ds_resident(
                            gpu, &front_buf, n_u32, k as u32, nb as u32, trail,
                        ) else {
                            return Ok(UmaAttempt::FallbackToCpu);
                        };
                        stats.gpu_dispatches += 1;
                        stats.used_gpu = true;
                        stats.total_gpu_us = stats.total_gpu_us.saturating_add(gemm_us);
                    }

                    k += nb;
                }

                // 6. Download ONCE from UMA; finish any `< min_front` tail on CPU in FP64.
                let src = front_buf.as_slice::<[f32; 2]>(nn);
                if k < n {
                    if let Some(slice) = front.as_row_major_slice_mut() {
                        for (dst, &s) in slice.iter_mut().zip(src.iter()) {
                            let v = ds_to_f64(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(slice, n, panel_w, k, piv)?;
                    } else {
                        let mut work = vec![0.0_f64; nn];
                        for (dst, &s) in work.iter_mut().zip(src.iter()) {
                            let v = ds_to_f64(s);
                            if !v.is_finite() {
                                return Err(SolveError::Numeric(NumericError::NonFinite));
                            }
                            *dst = v;
                        }
                        stats.cpu_fallbacks += cpu_lu_blocked_from(&mut work, n, panel_w, k, piv)?;
                        unpack_row_major_to_view(&work, n, n, front);
                    }
                } else {
                    download_full_ds_to_view(src, n, front)?;
                }

                Ok(UmaAttempt::Completed(stats))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm_views_gpu(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<u64, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_gemm m exceeds u32".into(),
        })?;
        let n_u32 = u32::try_from(n).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_gemm n exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_gemm k exceeds u32".into(),
        })?;

        let grid = MtlSize::new_2d(
            n.div_ceil(GEMM_SYRK_TILE_DIM),
            m.div_ceil(GEMM_SYRK_TILE_DIM),
        );

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.gemm_f32) {
                    return Err(MetalError::Unavailable);
                }

                let alpha_f32 = alpha as f32;
                let beta_f32 = beta as f32;
                if !alpha_f32.is_finite() || !beta_f32.is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow f32".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<f32>(m * k)?;
                let mut b_buf = gpu.arena.lease::<f32>(k * n)?;
                let mut c_buf = gpu.arena.lease::<f32>(m * n)?;

                pack_view_to_f32(a, a_buf.as_mut_slice::<f32>(m * k))?;
                pack_view_to_f32(b, b_buf.as_mut_slice::<f32>(k * n))?;
                if beta != 0.0 {
                    pack_view_to_f32(c.as_view(), c_buf.as_mut_slice::<f32>(m * n))?;
                }

                let params = FrontalGemmF32Params {
                    m: m_u32,
                    n: n_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldb: n_u32,
                    ldc: n_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    b_row_off: 0,
                    b_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_f32,
                    beta: beta_f32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &b_buf),
                    MetalBufferBinding::new(2, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(3, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.gemm_f32,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`), `b_buf` (`k*n`), and `c_buf` (`m*n`) are private arena
                // leases sized for `(m, n, k)`, all shader reads/writes are bounds-guarded via
                // `ulong` indices, and execution completes synchronously before reading `c_buf`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                unpack_f32_to_view(c_buf.as_slice::<f32>(m * n), m, n, c.reborrow());
                Ok(receipt.effective_elapsed_us())
            }
            MetalFrontalPrecision::DoubleSingle => {
                let alpha_ds = f64_to_ds(alpha);
                let beta_ds = f64_to_ds(beta);
                if !alpha_ds[0].is_finite() || !beta_ds[0].is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow ds_float2".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<[f32; 2]>(m * k)?;
                let mut b_buf = gpu.arena.lease::<[f32; 2]>(k * n)?;
                let mut c_buf = gpu.arena.lease::<[f32; 2]>(m * n)?;

                pack_view_to_ds(a, a_buf.as_mut_slice::<[f32; 2]>(m * k))?;
                pack_view_to_ds(b, b_buf.as_mut_slice::<[f32; 2]>(k * n))?;
                if beta != 0.0 {
                    pack_view_to_ds(c.as_view(), c_buf.as_mut_slice::<[f32; 2]>(m * n))?;
                }

                let params = FrontalGemmDsParams {
                    m: m_u32,
                    n: n_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldb: n_u32,
                    ldc: n_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    b_row_off: 0,
                    b_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_ds,
                    beta: beta_ds,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &b_buf),
                    MetalBufferBinding::new(2, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(3, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.gemm_ds,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`), `b_buf` (`k*n`), and `c_buf` (`m*n`) hold `float2`
                // double-single elements matching the kernel ABI, every access is bounds-guarded,
                // and execution completes before reading `c_buf`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                unpack_ds_to_view(c_buf.as_slice::<[f32; 2]>(m * n), m, n, c.reborrow());
                Ok(receipt.effective_elapsed_us())
            }
        }
    }

    fn dispatch_syrk_lower_views_gpu(
        &self,
        m: usize,
        k: usize,
        alpha: f64,
        a: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<u64, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_syrk_lower m exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_syrk_lower k exceeds u32".into(),
        })?;

        let tiles = m.div_ceil(GEMM_SYRK_TILE_DIM);
        let grid = MtlSize::new_2d(tiles, tiles);

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.syrk_f32) {
                    return Err(MetalError::Unavailable);
                }

                let alpha_f32 = alpha as f32;
                let beta_f32 = beta as f32;
                if !alpha_f32.is_finite() || !beta_f32.is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow f32".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<f32>(m * k)?;
                let mut c_buf = gpu.arena.lease::<f32>(m * m)?;

                pack_view_to_f32(a, a_buf.as_mut_slice::<f32>(m * k))?;
                if beta != 0.0 {
                    upload_lower_f64_to_f32(c.as_view(), m, c_buf.as_mut_slice::<f32>(m * m))
                        .map_err(|_| MetalError::InvalidArgument {
                            message: "matrix entry is non-finite or overflowed f32".into(),
                        })?;
                }

                let params = FrontalSyrkF32Params {
                    m: m_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldc: m_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_f32,
                    beta: beta_f32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.syrk_f32,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`) and `c_buf` (`m*m`) are private leases matching kernel
                // dimensions, upper tiles exit uniformly before touching memory, and lower writes
                // are strictly bounds-guarded by `g_row < m && g_col < m && g_row >= g_col`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                unpack_lower_f32_to_view(c_buf.as_slice::<f32>(m * m), m, c.reborrow());
                Ok(receipt.effective_elapsed_us())
            }
            MetalFrontalPrecision::DoubleSingle => {
                let alpha_ds = f64_to_ds(alpha);
                let beta_ds = f64_to_ds(beta);
                if !alpha_ds[0].is_finite() || !beta_ds[0].is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow ds_float2".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<[f32; 2]>(m * k)?;
                let mut c_buf = gpu.arena.lease::<[f32; 2]>(m * m)?;

                pack_view_to_ds(a, a_buf.as_mut_slice::<[f32; 2]>(m * k))?;
                if beta != 0.0 {
                    upload_lower_f64_to_ds(c.as_view(), m, c_buf.as_mut_slice::<[f32; 2]>(m * m))
                        .map_err(|_| MetalError::InvalidArgument {
                        message: "matrix entry is non-finite or overflowed ds_float2".into(),
                    })?;
                }

                let params = FrontalSyrkDsParams {
                    m: m_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldc: m_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_ds,
                    beta: beta_ds,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.syrk_ds,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`) and `c_buf` (`m*m`) hold `float2` double-single elements
                // sized for `(m, k)`, upper tiles exit uniformly, and all reads/writes are
                // bounds-guarded before synchronous completion.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                unpack_lower_ds_to_view(c_buf.as_slice::<[f32; 2]>(m * m), m, c.reborrow());
                Ok(receipt.effective_elapsed_us())
            }
        }
    }

    fn dispatch_trsm_views_gpu(
        &self,
        m: usize,
        k: usize,
        l: MatrixView<'_, f64>,
        mut b: MatrixViewMut<'_, f64>,
    ) -> Result<u64, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_trsm m exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_trsm k exceeds u32".into(),
        })?;

        let grid = MtlSize::new_2d(1, m.div_ceil(TRSM_TILE_DIM));
        let tg = MtlSize::new_2d(TRSM_TILE_DIM, TRSM_TILE_DIM);
        let params = FrontalTrsmParams {
            m: m_u32,
            k: k_u32,
            ldl: k_u32,
            ldb: k_u32,
            l_row_off: 0,
            l_col_off: 0,
            b_row_off: 0,
            b_col_off: 0,
        };

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                let mut l_buf = gpu.arena.lease::<f32>(k * k)?;
                let mut b_buf = gpu.arena.lease::<f32>(m * k)?;

                upload_lower_f64_to_f32(l, k, l_buf.as_mut_slice::<f32>(k * k)).map_err(|_| {
                    MetalError::InvalidArgument {
                        message: "L entry is non-finite or overflows f32".into(),
                    }
                })?;
                pack_view_to_f32(b.as_view(), b_buf.as_mut_slice::<f32>(m * k))?;

                let buffers = [
                    MetalBufferBinding::new(0, &l_buf),
                    MetalBufferBinding::new(1, &b_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.trsm_f32,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `l_buf` (`k*k`) and `b_buf` (`m*k`) are private leases matching `(m, k)`,
                // all diagonal entries of `L` were verified finite and non-zero, and each
                // threadgroup operates exclusively on its disjoint 16-row strip of `b_buf`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                let b_src = b_buf.as_slice::<f32>(m * k);
                if b_src.iter().any(|v| !v.is_finite()) {
                    return Err(MetalError::ExecutionFailed {
                        message: "frontal_trsm_right_lower_trans_f32 produced non-finite value"
                            .into(),
                    });
                }

                unpack_f32_to_view(b_src, m, k, b.reborrow());
                Ok(receipt.effective_elapsed_us())
            }
            MetalFrontalPrecision::DoubleSingle => {
                let mut l_buf = gpu.arena.lease::<[f32; 2]>(k * k)?;
                let mut b_buf = gpu.arena.lease::<[f32; 2]>(m * k)?;

                upload_lower_f64_to_ds(l, k, l_buf.as_mut_slice::<[f32; 2]>(k * k)).map_err(
                    |_| MetalError::InvalidArgument {
                        message: "L entry is non-finite or overflows ds_float2".into(),
                    },
                )?;
                pack_view_to_ds(b.as_view(), b_buf.as_mut_slice::<[f32; 2]>(m * k))?;

                let buffers = [
                    MetalBufferBinding::new(0, &l_buf),
                    MetalBufferBinding::new(1, &b_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.trsm_ds,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `l_buf` (`k*k`) and `b_buf` (`m*k`) hold `float2` double-single elements
                // matching `(m, k)`, all diagonals of `L` are finite and non-zero, and each
                // threadgroup writes exclusively to its disjoint 16-row strip of `b_buf`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                let b_src = b_buf.as_slice::<[f32; 2]>(m * k);
                if b_src.iter().any(|&v| !ds_to_f64(v).is_finite()) {
                    return Err(MetalError::ExecutionFailed {
                        message: "frontal_trsm_right_lower_trans_ds produced non-finite value"
                            .into(),
                    });
                }

                unpack_ds_to_view(b_src, m, k, b.reborrow());
                Ok(receipt.effective_elapsed_us())
            }
        }
    }
}

fn dispatch_potrf_panel_f32_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
) -> Result<u64, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let trsm_params = FrontalTrsmParams {
        m: trail_u32,
        k: nb_u32,
        ldl: n_u32,
        ldb: n_u32,
        l_row_off: k_u32,
        l_col_off: k_u32,
        b_row_off: next_u32,
        b_col_off: k_u32,
    };
    let syrk_params = FrontalSyrkF32Params {
        m: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: -1.0_f32,
        beta: 1.0_f32,
        _pad0: 0,
        _pad1: 0,
    };

    let buf_bindings = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
    ];
    let trsm_bytes = [MetalBytesBinding::from_pod(2, &trsm_params)];
    let syrk_bytes = [MetalBytesBinding::from_pod(2, &syrk_params)];

    let syrk_tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let specs = [
        MetalDispatchSpec {
            pipeline: &gpu.pipes.trsm_f32,
            buffers: &buf_bindings,
            bytes: &trsm_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(1, trail.div_ceil(TRSM_TILE_DIM)),
            threadgroup: MtlSize::new_2d(TRSM_TILE_DIM, TRSM_TILE_DIM),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &gpu.pipes.syrk_f32,
            buffers: &buf_bindings,
            bytes: &syrk_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(syrk_tiles, syrk_tiles),
            threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
            memory_barrier: true,
        },
    ];

    // SAFETY: `front_buf` holds `n * n` `f32` elements; pass 0 reads strictly lower `L_11` at
    // `(k..k+nb, k..k+nb)` and updates disjoint `A_21` at `(k+nb..n, k..k+nb)`; pass 1 inserts
    // `MTLBarrierScopeBuffers` before reading `L_21` and updating disjoint lower `A_22` at
    // `(k+nb..n, k+nb..n)`; execution finishes synchronously before any CPU access.
    let receipt = unsafe { gpu.ctx.execute_batch_timed(&specs) }?;
    Ok(receipt.effective_elapsed_us())
}

fn dispatch_potrf_panel_ds_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
) -> Result<u64, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let trsm_params = FrontalTrsmParams {
        m: trail_u32,
        k: nb_u32,
        ldl: n_u32,
        ldb: n_u32,
        l_row_off: k_u32,
        l_col_off: k_u32,
        b_row_off: next_u32,
        b_col_off: k_u32,
    };
    let syrk_params = FrontalSyrkDsParams {
        m: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: f64_to_ds(-1.0),
        beta: f64_to_ds(1.0),
    };

    let buf_bindings = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
    ];
    let trsm_bytes = [MetalBytesBinding::from_pod(2, &trsm_params)];
    let syrk_bytes = [MetalBytesBinding::from_pod(2, &syrk_params)];

    let syrk_tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let specs = [
        MetalDispatchSpec {
            pipeline: &gpu.pipes.trsm_ds,
            buffers: &buf_bindings,
            bytes: &trsm_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(1, trail.div_ceil(TRSM_TILE_DIM)),
            threadgroup: MtlSize::new_2d(TRSM_TILE_DIM, TRSM_TILE_DIM),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &gpu.pipes.syrk_ds,
            buffers: &buf_bindings,
            bytes: &syrk_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(syrk_tiles, syrk_tiles),
            threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
            memory_barrier: true,
        },
    ];

    // SAFETY: `front_buf` holds `n * n` `float2` double-single elements; pass 0 reads strictly
    // lower `L_11` at `(k..k+nb, k..k+nb)` and updates disjoint `A_21` at `(k+nb..n, k..k+nb)`;
    // pass 1 inserts `MTLBarrierScopeBuffers` before reading `L_21` and updating disjoint lower
    // `A_22` at `(k+nb..n, k+nb..n)`; execution completes before any CPU access.
    let receipt = unsafe { gpu.ctx.execute_batch_timed(&specs) }?;
    Ok(receipt.effective_elapsed_us())
}

fn dispatch_lu_schur_f32_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
) -> Result<u64, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let params = FrontalGemmF32Params {
        m: trail_u32,
        n: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldb: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        b_row_off: k_u32,
        b_col_off: next_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: -1.0_f32,
        beta: 1.0_f32,
        _pad0: 0,
        _pad1: 0,
    };
    let buffers = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
        MetalBufferBinding::new(2, front_buf),
    ];
    let bytes = [MetalBytesBinding::from_pod(3, &params)];
    let tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let spec = MetalDispatchSpec {
        pipeline: &gpu.pipes.gemm_f32,
        buffers: &buffers,
        bytes: &bytes,
        threadgroup_mem: &[],
        dispatch_by_threadgroups: true,
        grid: MtlSize::new_2d(tiles, tiles),
        threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
        memory_barrier: false,
    };

    // SAFETY: `front_buf` holds `n * n` `f32` elements; `L_21` (`k+nb..n, k..k+nb`), `U_12`
    // (`k..k+nb, k+nb..n`), and `A_22` (`k+nb..n, k+nb..n`) are strictly disjoint sub-windows of
    // `front_buf`, all shader accesses are bounds-guarded, and execution is synchronous.
    let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;
    Ok(receipt.effective_elapsed_us())
}

fn dispatch_lu_schur_ds_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
) -> Result<u64, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let params = FrontalGemmDsParams {
        m: trail_u32,
        n: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldb: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        b_row_off: k_u32,
        b_col_off: next_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: f64_to_ds(-1.0),
        beta: f64_to_ds(1.0),
    };
    let buffers = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
        MetalBufferBinding::new(2, front_buf),
    ];
    let bytes = [MetalBytesBinding::from_pod(3, &params)];
    let tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let spec = MetalDispatchSpec {
        pipeline: &gpu.pipes.gemm_ds,
        buffers: &buffers,
        bytes: &bytes,
        threadgroup_mem: &[],
        dispatch_by_threadgroups: true,
        grid: MtlSize::new_2d(tiles, tiles),
        threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
        memory_barrier: false,
    };

    // SAFETY: `front_buf` holds `n * n` `float2` double-single elements; `L_21`, `U_12`, and
    // `A_22` occupy strictly disjoint sub-windows of `front_buf`, all shader accesses are
    // bounds-guarded, and execution finishes synchronously before CPU reads.
    let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;
    Ok(receipt.effective_elapsed_us())
}

enum UploadError {
    NonFinite,
    Overflow,
}

fn upload_lower_f64_to_f32(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [f32],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for r in 0..n {
            let row = r * n;
            for c in 0..=r {
                let s = src[row + c];
                if !s.is_finite() {
                    return Err(UploadError::NonFinite);
                }
                let v = s as f32;
                if !v.is_finite() {
                    return Err(UploadError::Overflow);
                }
                dst[row + c] = v;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..=r {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let v = s as f32;
            if !v.is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = v;
        }
    }

    Ok(())
}

fn upload_lower_f64_to_ds(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [[f32; 2]],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for r in 0..n {
            let row = r * n;
            for c in 0..=r {
                let s = src[row + c];
                if !s.is_finite() {
                    return Err(UploadError::NonFinite);
                }
                let ds = f64_to_ds(s);
                if !ds[0].is_finite() {
                    return Err(UploadError::Overflow);
                }
                dst[row + c] = ds;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..=r {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = ds;
        }
    }

    Ok(())
}

fn upload_full_f64_to_f32(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [f32],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let v = s as f32;
            if !v.is_finite() {
                return Err(UploadError::Overflow);
            }
            *d = v;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let v = s as f32;
            if !v.is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = v;
        }
    }

    Ok(())
}

fn upload_full_f64_to_ds(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [[f32; 2]],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(UploadError::Overflow);
            }
            *d = ds;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = ds;
        }
    }

    Ok(())
}

fn download_lower_f32_cols_to_view(
    src: &[f32],
    n: usize,
    col_limit: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..n {
            let row = r * n;
            let c_end = (r + 1).min(col_limit);
            for c in 0..c_end {
                let v = f64::from(src[row + c]);
                if !v.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                slice[row + c] = v;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        let c_end = (r + 1).min(col_limit);
        for c in 0..c_end {
            let v = f64::from(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

fn download_lower_ds_cols_to_view(
    src: &[[f32; 2]],
    n: usize,
    col_limit: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..n {
            let row = r * n;
            let c_end = (r + 1).min(col_limit);
            for c in 0..c_end {
                let v = ds_to_f64(src[row + c]);
                if !v.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                slice[row + c] = v;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        let c_end = (r + 1).min(col_limit);
        for c in 0..c_end {
            let v = ds_to_f64(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

fn download_full_f32_to_view(
    src: &[f32],
    n: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            let v = f64::from(s);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *d = v;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let v = f64::from(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

fn download_full_ds_to_view(
    src: &[[f32; 2]],
    n: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            let v = ds_to_f64(s);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *d = v;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let v = ds_to_f64(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

fn pack_view_to_f32(view: MatrixView<'_, f64>, dst: &mut [f32]) -> Result<(), MetalError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            let v = s as f32;
            if !v.is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows f32".into(),
                });
            }
            *d = v;
        }
        return Ok(());
    }

    let (m, n) = view.shape();
    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            let v = (*view.get(r, c).unwrap()) as f32;
            if !v.is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows f32".into(),
                });
            }
            dst[row + c] = v;
        }
    }

    Ok(())
}

fn pack_view_to_ds(view: MatrixView<'_, f64>, dst: &mut [[f32; 2]]) -> Result<(), MetalError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows ds_float2".into(),
                });
            }
            *d = ds;
        }
        return Ok(());
    }

    let (m, n) = view.shape();
    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            let ds = f64_to_ds(*view.get(r, c).unwrap());
            if !ds[0].is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows ds_float2".into(),
                });
            }
            dst[row + c] = ds;
        }
    }

    Ok(())
}

fn unpack_f32_to_view(src: &[f32], m: usize, n: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            *d = f64::from(s);
        }
        return;
    }

    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            *dst.get_mut(r, c).unwrap() = f64::from(src[row + c]);
        }
    }
}

fn unpack_ds_to_view(src: &[[f32; 2]], m: usize, n: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            *d = ds_to_f64(s);
        }
        return;
    }

    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            *dst.get_mut(r, c).unwrap() = ds_to_f64(src[row + c]);
        }
    }
}

fn unpack_lower_f32_to_view(src: &[f32], m: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..m {
            let row = r * m;
            for c in 0..=r {
                slice[row + c] = f64::from(src[row + c]);
            }
        }
        return;
    }

    for r in 0..m {
        let row = r * m;
        for c in 0..=r {
            *dst.get_mut(r, c).unwrap() = f64::from(src[row + c]);
        }
    }
}

fn unpack_lower_ds_to_view(src: &[[f32; 2]], m: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..m {
            let row = r * m;
            for c in 0..=r {
                slice[row + c] = ds_to_f64(src[row + c]);
            }
        }
        return;
    }

    for r in 0..m {
        let row = r * m;
        for c in 0..=r {
            *dst.get_mut(r, c).unwrap() = ds_to_f64(src[row + c]);
        }
    }
}

fn unpack_lower_submatrix_to_view(
    tail: &[f64],
    rem: usize,
    offset: usize,
    mut dst: MatrixViewMut<'_, f64>,
) {
    let n = dst.nrows();
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..rem {
            let dst_row = (offset + r) * n + offset;
            let src_row = r * rem;
            slice[dst_row..dst_row + r + 1].copy_from_slice(&tail[src_row..src_row + r + 1]);
        }
        return;
    }

    for r in 0..rem {
        let src_row = r * rem;
        for c in 0..=r {
            *dst.get_mut(offset + r, offset + c).unwrap() = tail[src_row + c];
        }
    }
}

fn apply_row_swaps_outside_panel<T>(buf: &mut [T], n: usize, k: usize, nb: usize, piv: &[usize]) {
    let right_col = k + nb;

    for j in 0..nb {
        let r0 = k + j;
        let r1 = piv[r0];
        if r1 == r0 {
            continue;
        }

        debug_assert!(r1 > r0);
        let (top, bot) = buf.split_at_mut(r1 * n);
        let row0 = &mut top[r0 * n..(r0 + 1) * n];
        let row1 = &mut bot[..n];

        if k > 0 {
            row0[..k].swap_with_slice(&mut row1[..k]);
        }
        if right_col < n {
            row0[right_col..n].swap_with_slice(&mut row1[right_col..n]);
        }
    }
}

fn pack_view_row_major(view: MatrixView<'_, f64>) -> Vec<f64> {
    let (m, n) = view.shape();
    if let Some(slice) = view.as_row_major_slice() {
        return slice.to_vec();
    }

    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            out[r * n + c] = *view.get(r, c).unwrap();
        }
    }

    out
}

fn pack_lower_row_major(view: MatrixView<'_, f64>) -> Vec<f64> {
    let n = view.nrows();
    if let Some(slice) = view.as_row_major_slice() {
        return slice.to_vec();
    }

    let mut out = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..=r {
            out[r * n + c] = *view.get(r, c).unwrap();
        }
    }

    out
}

fn unpack_row_major_to_view(src: &[f64], m: usize, n: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        slice.copy_from_slice(&src[..m * n]);
        return;
    }

    for r in 0..m {
        for c in 0..n {
            *dst.get_mut(r, c).unwrap() = src[r * n + c];
        }
    }
}

fn unpack_lower_row_major_to_view(src: &[f64], n: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..n {
            let row = r * n;
            slice[row..row + r + 1].copy_from_slice(&src[row..row + r + 1]);
        }
        return;
    }

    for r in 0..n {
        for c in 0..=r {
            *dst.get_mut(r, c).unwrap() = src[r * n + c];
        }
    }
}

fn cpu_potrf_blocked_in_place(
    work: &mut [f64],
    n: usize,
    panel_w: usize,
    global_pivot_offset: usize,
) -> Result<usize, SolveError> {
    let mut l11 = vec![0.0_f64; panel_w * panel_w];
    let mut a21 = Vec::<f64>::new();
    let mut cpu_fallbacks = 0usize;

    let mut k = 0usize;
    while k < n {
        let rem = n - k;
        let nb = panel_w.min(rem);
        let trail = rem - nb;

        cpu_potrf_lower_diag_block(work, n, k, nb, global_pivot_offset)?;

        if trail > 0 {
            for r in 0..nb {
                for c in 0..=r {
                    l11[r * nb + c] = work[(k + r) * n + (k + c)];
                }
                for c in (r + 1)..nb {
                    l11[r * nb + c] = 0.0;
                }
            }

            a21.resize(trail * nb, 0.0);
            for r in 0..trail {
                let src_row = (k + nb + r) * n + k;
                a21[r * nb..(r + 1) * nb].copy_from_slice(&work[src_row..src_row + nb]);
            }

            cpu_trsm_right_lower_trans_rm(trail, nb, &l11[..nb * nb], &mut a21[..trail * nb])?;

            for r in 0..trail {
                let dst_row = (k + nb + r) * n + k;
                work[dst_row..dst_row + nb].copy_from_slice(&a21[r * nb..(r + 1) * nb]);
            }

            cpu_syrk_lower_submatrix(work, n, k + nb, trail, nb, &a21);
            cpu_fallbacks += 1;
        }

        k += nb;
    }

    Ok(cpu_fallbacks)
}

fn cpu_potrf_lower_diag_block(
    work: &mut [f64],
    ld: usize,
    offset: usize,
    nb: usize,
    global_pivot_offset: usize,
) -> Result<(), SolveError> {
    for j in 0..nb {
        let g_j = offset + j;
        let row_j = g_j * ld;

        let mut diag = work[row_j + g_j];
        if !diag.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }

        for p in 0..j {
            let l_jp = work[row_j + offset + p];
            diag = (-l_jp).mul_add(l_jp, diag);
        }

        if !diag.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }
        if diag <= 0.0 {
            return Err(SolveError::Numeric(NumericError::NotPositiveDefinite {
                pivot: global_pivot_offset + g_j,
            }));
        }

        let l_jj = diag.sqrt();
        let inv_l_jj = 1.0_f64 / l_jj;
        work[row_j + g_j] = l_jj;

        for i in (j + 1)..nb {
            let g_i = offset + i;
            let row_i = g_i * ld;
            let mut sum = work[row_i + g_j];
            for p in 0..j {
                sum = (-work[row_i + offset + p]).mul_add(work[row_j + offset + p], sum);
            }
            let val = sum * inv_l_jj;
            if !val.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            work[row_i + g_j] = val;
        }
    }

    Ok(())
}

fn cpu_lu_panel_in_place(
    panel: &mut [f64],
    rem: usize,
    nb: usize,
    k: usize,
    piv: &mut [usize],
) -> Result<(), SolveError> {
    for j in 0..nb {
        let mut piv_local = j;
        let v0 = panel[j * nb + j];
        if !v0.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }
        let mut max_abs = v0.abs();

        for r in (j + 1)..rem {
            let vc = panel[r * nb + j];
            if !vc.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            let cand = vc.abs();
            if cand > max_abs {
                max_abs = cand;
                piv_local = r;
            }
        }

        if max_abs == 0.0 {
            return Err(SolveError::Numeric(NumericError::Singular { pivot: k + j }));
        }

        piv[k + j] = k + piv_local;

        if piv_local != j {
            let (top, bot) = panel.split_at_mut(piv_local * nb);
            top[j * nb..(j + 1) * nb].swap_with_slice(&mut bot[..nb]);
        }

        let inv_diag = 1.0_f64 / panel[j * nb + j];
        if !inv_diag.is_finite() {
            return Err(SolveError::Numeric(NumericError::Singular { pivot: k + j }));
        }

        let (piv_part, rem_part) = panel.split_at_mut((j + 1) * nb);
        let piv_tail = &piv_part[j * nb + j + 1..j * nb + nb];

        for row in rem_part.chunks_exact_mut(nb) {
            let l_rj = row[j] * inv_diag;
            if !l_rj.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            row[j] = l_rj;

            let neg_l = -l_rj;
            for (dst, &u) in row[j + 1..nb].iter_mut().zip(piv_tail.iter()) {
                *dst = neg_l.mul_add(u, *dst);
            }
        }
    }

    Ok(())
}

fn cpu_lu_solve_u12(panel: &[f64], nb: usize, trail: usize, u12: &mut [f64]) {
    for i in 1..nb {
        let (top, bot) = u12.split_at_mut(i * trail);
        let dst = &mut bot[..trail];
        let l_row = &panel[i * nb..i * nb + i];
        let mut p = 0usize;

        while p + 4 <= i {
            let l0 = -l_row[p];
            let l1 = -l_row[p + 1];
            let l2 = -l_row[p + 2];
            let l3 = -l_row[p + 3];
            let s0 = &top[p * trail..(p + 1) * trail];
            let s1 = &top[(p + 1) * trail..(p + 2) * trail];
            let s2 = &top[(p + 2) * trail..(p + 3) * trail];
            let s3 = &top[(p + 3) * trail..(p + 4) * trail];

            for c in 0..trail {
                let v = l0.mul_add(s0[c], dst[c]);
                let v = l1.mul_add(s1[c], v);
                let v = l2.mul_add(s2[c], v);
                dst[c] = l3.mul_add(s3[c], v);
            }
            p += 4;
        }

        while p < i {
            let l_ip = -l_row[p];
            if l_ip != 0.0 {
                let s = &top[p * trail..(p + 1) * trail];
                for (d, &sv) in dst.iter_mut().zip(s.iter()) {
                    *d = l_ip.mul_add(sv, *d);
                }
            }
            p += 1;
        }
    }
}

fn cpu_lu_blocked_from(
    work: &mut [f64],
    n: usize,
    panel_w: usize,
    start_k: usize,
    piv: &mut [usize],
) -> Result<usize, SolveError> {
    let mut l21 = Vec::<f64>::new();
    let mut u12 = Vec::<f64>::new();
    let mut cpu_fallbacks = 0usize;

    let mut k = start_k;
    while k < n {
        let rem = n - k;
        let nb = panel_w.min(rem);
        let trail = rem - nb;

        for j in 0..nb {
            let col = k + j;
            let mut piv_row = col;
            let v0 = work[col * n + col];
            if !v0.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            let mut max_abs = v0.abs();

            for r in (col + 1)..n {
                let vc = work[r * n + col];
                if !vc.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                let cand = vc.abs();
                if cand > max_abs {
                    max_abs = cand;
                    piv_row = r;
                }
            }

            if max_abs == 0.0 {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: col }));
            }

            piv[col] = piv_row;

            if piv_row != col {
                let (top, bot) = work.split_at_mut(piv_row * n);
                top[col * n..(col + 1) * n].swap_with_slice(&mut bot[..n]);
            }

            let inv_diag = 1.0_f64 / work[col * n + col];
            if !inv_diag.is_finite() {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: col }));
            }

            let (piv_part, rem_part) = work.split_at_mut((col + 1) * n);
            let piv_tail = &piv_part[col * n + col + 1..col * n + (k + nb)];

            for row in rem_part.chunks_exact_mut(n) {
                let l_rc = row[col] * inv_diag;
                if !l_rc.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                row[col] = l_rc;

                let neg_l = -l_rc;
                for (dst, &u) in row[col + 1..k + nb].iter_mut().zip(piv_tail.iter()) {
                    *dst = neg_l.mul_add(u, *dst);
                }
            }
        }

        if trail > 0 {
            for i in 1..nb {
                let (top, bot) = work.split_at_mut((k + i) * n);
                let (l_part, u_part) = bot[..n].split_at_mut(k + nb);
                let l_row = &l_part[k..k + i];
                let dst = &mut u_part[..trail];
                let mut p = 0usize;

                while p + 4 <= i {
                    let l0 = -l_row[p];
                    let l1 = -l_row[p + 1];
                    let l2 = -l_row[p + 2];
                    let l3 = -l_row[p + 3];
                    let s0 = &top[(k + p) * n + (k + nb)..(k + p) * n + n];
                    let s1 = &top[(k + p + 1) * n + (k + nb)..(k + p + 1) * n + n];
                    let s2 = &top[(k + p + 2) * n + (k + nb)..(k + p + 2) * n + n];
                    let s3 = &top[(k + p + 3) * n + (k + nb)..(k + p + 3) * n + n];

                    for c in 0..trail {
                        let v = l0.mul_add(s0[c], dst[c]);
                        let v = l1.mul_add(s1[c], v);
                        let v = l2.mul_add(s2[c], v);
                        dst[c] = l3.mul_add(s3[c], v);
                    }
                    p += 4;
                }

                while p < i {
                    let l_ip = -l_row[p];
                    if l_ip != 0.0 {
                        let src = &top[(k + p) * n + (k + nb)..(k + p) * n + n];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = l_ip.mul_add(s, *d);
                        }
                    }
                    p += 1;
                }
            }

            l21.resize(trail * nb, 0.0);
            for r in 0..trail {
                let src = (k + nb + r) * n + k;
                l21[r * nb..(r + 1) * nb].copy_from_slice(&work[src..src + nb]);
            }

            u12.resize(nb * trail, 0.0);
            for r in 0..nb {
                let src = (k + r) * n + (k + nb);
                u12[r * trail..(r + 1) * trail].copy_from_slice(&work[src..src + trail]);
            }

            cpu_gemm_submatrix(work, n, k + nb, trail, nb, &l21, &u12);
            cpu_fallbacks += 1;
        }

        k += nb;
    }

    Ok(cpu_fallbacks)
}

fn cpu_trsm_right_lower_trans_rm(
    m: usize,
    k: usize,
    l_rm: &[f64],
    b_rm: &mut [f64],
) -> Result<(), SolveError> {
    for r in 0..m {
        let b_row = &mut b_rm[r * k..(r + 1) * k];
        for j in 0..k {
            let l_row = &l_rm[j * k..j * k + j + 1];
            let mut sum = b_row[j];
            for q in 0..j {
                sum = (-b_row[q]).mul_add(l_row[q], sum);
            }
            let diag = l_row[j];
            if !diag.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            if diag == 0.0 {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: j }));
            }
            let x = sum / diag;
            if !x.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            b_row[j] = x;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cpu_gemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a_rm: &[f64],
    b_rm: &[f64],
    beta: f64,
    c_rm: &mut [f64],
) {
    const BK: usize = 64;

    if beta == 0.0 {
        c_rm[..m * n].fill(0.0);
    } else if beta != 1.0 {
        for v in &mut c_rm[..m * n] {
            *v *= beta;
        }
    }

    let mut p0 = 0usize;
    while p0 < k {
        let p_end = (p0 + BK).min(k);
        for i in 0..m {
            let c_row = &mut c_rm[i * n..(i + 1) * n];
            let a_row = &a_rm[i * k..(i + 1) * k];
            for p in p0..p_end {
                let a_ip = alpha * a_row[p];
                if a_ip == 0.0 {
                    continue;
                }
                let b_row = &b_rm[p * n..(p + 1) * n];
                for j in 0..n {
                    c_row[j] = a_ip.mul_add(b_row[j], c_row[j]);
                }
            }
        }
        p0 = p_end;
    }
}

fn cpu_syrk_lower_rm(m: usize, k: usize, alpha: f64, a_rm: &[f64], beta: f64, c_rm: &mut [f64]) {
    for r in 0..m {
        let c_row = &mut c_rm[r * m..r * m + r + 1];
        let a_r = &a_rm[r * k..(r + 1) * k];

        for col in 0..=r {
            let a_c = &a_rm[col * k..(col + 1) * k];
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc = a_r[p].mul_add(a_c[p], acc);
            }
            c_row[col] = if beta == 0.0 {
                alpha * acc
            } else {
                alpha.mul_add(acc, beta * c_row[col])
            };
        }
    }
}

fn cpu_syrk_lower_submatrix(
    work: &mut [f64],
    ld: usize,
    offset: usize,
    trail: usize,
    nb: usize,
    l21: &[f64],
) {
    for r in 0..trail {
        let w_row = (offset + r) * ld + offset;
        let a_r = &l21[r * nb..(r + 1) * nb];
        let mut col = 0usize;

        while col + 4 <= r + 1 {
            let a_c0 = &l21[col * nb..(col + 1) * nb];
            let a_c1 = &l21[(col + 1) * nb..(col + 2) * nb];
            let a_c2 = &l21[(col + 2) * nb..(col + 3) * nb];
            let a_c3 = &l21[(col + 3) * nb..(col + 4) * nb];
            let mut acc0 = 0.0_f64;
            let mut acc1 = 0.0_f64;
            let mut acc2 = 0.0_f64;
            let mut acc3 = 0.0_f64;

            for p in 0..nb {
                let ar = a_r[p];
                acc0 = ar.mul_add(a_c0[p], acc0);
                acc1 = ar.mul_add(a_c1[p], acc1);
                acc2 = ar.mul_add(a_c2[p], acc2);
                acc3 = ar.mul_add(a_c3[p], acc3);
            }

            work[w_row + col] -= acc0;
            work[w_row + col + 1] -= acc1;
            work[w_row + col + 2] -= acc2;
            work[w_row + col + 3] -= acc3;
            col += 4;
        }

        while col <= r {
            let a_c = &l21[col * nb..(col + 1) * nb];
            let mut acc = 0.0_f64;
            for p in 0..nb {
                acc = a_r[p].mul_add(a_c[p], acc);
            }
            work[w_row + col] -= acc;
            col += 1;
        }
    }
}

fn cpu_gemm_submatrix(
    work: &mut [f64],
    ld: usize,
    offset: usize,
    trail: usize,
    nb: usize,
    l21: &[f64],
    u12: &[f64],
) {
    for r in 0..trail {
        let c_row = &mut work[(offset + r) * ld + offset..(offset + r) * ld + offset + trail];
        let a_row = &l21[r * nb..(r + 1) * nb];
        let mut p = 0usize;

        while p + 4 <= nb {
            let a0 = -a_row[p];
            let a1 = -a_row[p + 1];
            let a2 = -a_row[p + 2];
            let a3 = -a_row[p + 3];
            let b0 = &u12[p * trail..(p + 1) * trail];
            let b1 = &u12[(p + 1) * trail..(p + 2) * trail];
            let b2 = &u12[(p + 2) * trail..(p + 3) * trail];
            let b3 = &u12[(p + 3) * trail..(p + 4) * trail];

            for col in 0..trail {
                let v = a0.mul_add(b0[col], c_row[col]);
                let v = a1.mul_add(b1[col], v);
                let v = a2.mul_add(b2[col], v);
                c_row[col] = a3.mul_add(b3[col], v);
            }
            p += 4;
        }

        while p < nb {
            let a_rp = -a_row[p];
            if a_rp != 0.0 {
                let b_row = &u12[p * trail..(p + 1) * trail];
                for (c, &b) in c_row.iter_mut().zip(b_row.iter()) {
                    *c = a_rp.mul_add(b, *c);
                }
            }
            p += 1;
        }
    }
}
