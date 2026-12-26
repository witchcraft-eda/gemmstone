//! Supernodal frontal BLAS-3 GPU offload (`frontal_gemm`, `frontal_syrk_lower`,
//! `frontal_trsm_right_lower_trans`) and blocked dense frontal factorizations (`potrf_lower_in_place`,
//! `lu_in_place`) over Apple Silicon Unified Memory.
//!
//! Offloads large frontal Schur-complement updates (`N_front >= min_front_dim`, default `512`)
//! onto `16 × 16` threadgroup shared-memory tiled Metal compute kernels in either `Fp32` or
//! ~`48`-bit `DoubleSingle` (`float2(hi, lo)`), while keeping small fronts (`N_front < 512`),
//! diagonal panel factorizations (`nb = 64`), and `CAULDRUN_DISABLE_METAL=1` executions on a
//! cache-friendly CPU `FP64` path.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use gemmstone_core::{MatrixView, MatrixViewMut, NumericError, SolveError};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MetalPod, MtlSize, SharedMetalArena, ds_to_f64, f64_to_ds,
};

#[cfg(feature = "sparse")]
use gemmstone_sparse::{CompressedView, Major, SparseIndex, SymbolicCholesky};

const TILE_DIM: usize = 16;

/// Numeric precision selected for Metal GPU frontal BLAS-3 compute kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MetalFrontalPrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, maximum GPU throughput).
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
    _pad0: u32,
    alpha: f32,
    beta: f32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
struct FrontalGemmDsParams {
    m: u32,
    n: u32,
    k: u32,
    _pad0: u32,
    alpha: [f32; 2],
    beta: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FrontalSyrkF32Params {
    m: u32,
    k: u32,
    _pad0: u32,
    _pad1: u32,
    alpha: f32,
    beta: f32,
    _pad2: u32,
    _pad3: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
struct FrontalSyrkDsParams {
    m: u32,
    k: u32,
    _pad0: u32,
    _pad1: u32,
    alpha: [f32; 2],
    beta: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FrontalTrsmParams {
    m: u32,
    k: u32,
    _pad0: u32,
    _pad1: u32,
}

const _: () = {
    assert!(std::mem::size_of::<FrontalGemmF32Params>() == 32);
    assert!(std::mem::size_of::<FrontalGemmDsParams>() == 32);
    assert!(std::mem::align_of::<FrontalGemmDsParams>() == 8);
    assert!(std::mem::offset_of!(FrontalGemmDsParams, alpha) == 16);
    assert!(std::mem::offset_of!(FrontalGemmDsParams, beta) == 24);

    assert!(std::mem::size_of::<FrontalSyrkF32Params>() == 32);
    assert!(std::mem::size_of::<FrontalSyrkDsParams>() == 32);
    assert!(std::mem::align_of::<FrontalSyrkDsParams>() == 8);
    assert!(std::mem::offset_of!(FrontalSyrkDsParams, alpha) == 16);
    assert!(std::mem::offset_of!(FrontalSyrkDsParams, beta) == 24);

    assert!(std::mem::size_of::<FrontalTrsmParams>() == 16);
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
    uint _pad0;
    float alpha;
    float beta;
    uint _pad1;
    uint _pad2;
};

struct FrontalGemmDsParams {
    uint m;
    uint n;
    uint k;
    uint _pad0;
    float2 alpha;
    float2 beta;
};

struct FrontalSyrkF32Params {
    uint m;
    uint k;
    uint _pad0;
    uint _pad1;
    float alpha;
    float beta;
    uint _pad2;
    uint _pad3;
};

struct FrontalSyrkDsParams {
    uint m;
    uint k;
    uint _pad0;
    uint _pad1;
    float2 alpha;
    float2 beta;
};

struct FrontalTrsmParams {
    uint m;
    uint k;
    uint _pad0;
    uint _pad1;
};

static_assert(sizeof(FrontalGemmF32Params) == 32, "FrontalGemmF32Params size");
static_assert(sizeof(FrontalGemmDsParams) == 32, "FrontalGemmDsParams size");
static_assert(sizeof(FrontalSyrkF32Params) == 32, "FrontalSyrkF32Params size");
static_assert(sizeof(FrontalSyrkDsParams) == 32, "FrontalSyrkDsParams size");
static_assert(sizeof(FrontalTrsmParams) == 16, "FrontalTrsmParams size");

kernel void frontal_gemm_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant FrontalGemmF32Params& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float As[16][17];
    threadgroup float Bs[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint col = tg_id.x * 16u + lid.x;
    const uint num_tiles = (p.k + 15u) / 16u;

    float acc = 0.0f;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint a_col = t * 16u + lid.x;
        const uint b_row = t * 16u + lid.y;

        As[lid.y][lid.x] = (row < p.m && a_col < p.k) ? a[row * p.k + a_col] : 0.0f;
        Bs[lid.y][lid.x] = (b_row < p.k && col < p.n) ? b[b_row * p.n + col] : 0.0f;

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            acc = metal::fma(As[lid.y][q], Bs[q][lid.x], acc);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (row < p.m && col < p.n) {
        const uint idx = row * p.n + col;
        if (p.beta == 0.0f) {
            c[idx] = p.alpha * acc;
        } else {
            c[idx] = metal::fma(p.alpha, acc, p.beta * c[idx]);
        }
    }
}

kernel void frontal_gemm_ds(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* c [[buffer(2)]],
    constant FrontalGemmDsParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float2 As[16][17];
    threadgroup float2 Bs[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint col = tg_id.x * 16u + lid.x;
    const uint num_tiles = (p.k + 15u) / 16u;

    float2 acc = float2(0.0f, 0.0f);
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint a_col = t * 16u + lid.x;
        const uint b_row = t * 16u + lid.y;

        As[lid.y][lid.x] = (row < p.m && a_col < p.k) ? a[row * p.k + a_col] : float2(0.0f, 0.0f);
        Bs[lid.y][lid.x] = (b_row < p.k && col < p.n) ? b[b_row * p.n + col] : float2(0.0f, 0.0f);

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            acc = ds_fma(As[lid.y][q], Bs[q][lid.x], acc);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (row < p.m && col < p.n) {
        const uint idx = row * p.n + col;
        float2 scaled = ds_mul(p.alpha, acc);
        if (p.beta.x == 0.0f && p.beta.y == 0.0f) {
            c[idx] = scaled;
        } else {
            c[idx] = ds_add(scaled, ds_mul(p.beta, c[idx]));
        }
    }
}

kernel void frontal_syrk_lower_f32(
    device const float* a [[buffer(0)]],
    device float* c [[buffer(1)]],
    constant FrontalSyrkF32Params& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    // Entire tile lies strictly above the diagonal -> uniform early exit (half the FLOPs of GEMM).
    if (tg_id.x > tg_id.y) {
        return;
    }

    threadgroup float As[16][17];
    threadgroup float Bs[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint col = tg_id.x * 16u + lid.x;
    const uint col_load = tg_id.x * 16u + lid.y;
    const uint num_tiles = (p.k + 15u) / 16u;

    float acc = 0.0f;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint p_col = t * 16u + lid.x;

        As[lid.y][lid.x] = (row < p.m && p_col < p.k) ? a[row * p.k + p_col] : 0.0f;
        Bs[lid.y][lid.x] = (col_load < p.m && p_col < p.k) ? a[col_load * p.k + p_col] : 0.0f;

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            acc = metal::fma(As[lid.y][q], Bs[lid.x][q], acc);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (row < p.m && col < p.m && row >= col) {
        const uint idx = row * p.m + col;
        if (p.beta == 0.0f) {
            c[idx] = p.alpha * acc;
        } else {
            c[idx] = metal::fma(p.alpha, acc, p.beta * c[idx]);
        }
    }
}

kernel void frontal_syrk_lower_ds(
    device const float2* a [[buffer(0)]],
    device float2* c [[buffer(1)]],
    constant FrontalSyrkDsParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    // Entire tile lies strictly above the diagonal -> uniform early exit (half the FLOPs of GEMM).
    if (tg_id.x > tg_id.y) {
        return;
    }

    threadgroup float2 As[16][17];
    threadgroup float2 Bs[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint col = tg_id.x * 16u + lid.x;
    const uint col_load = tg_id.x * 16u + lid.y;
    const uint num_tiles = (p.k + 15u) / 16u;

    float2 acc = float2(0.0f, 0.0f);
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint p_col = t * 16u + lid.x;

        As[lid.y][lid.x] = (row < p.m && p_col < p.k) ? a[row * p.k + p_col] : float2(0.0f, 0.0f);
        Bs[lid.y][lid.x] =
            (col_load < p.m && p_col < p.k) ? a[col_load * p.k + p_col] : float2(0.0f, 0.0f);

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            acc = ds_fma(As[lid.y][q], Bs[lid.x][q], acc);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (row < p.m && col < p.m && row >= col) {
        const uint idx = row * p.m + col;
        float2 scaled = ds_mul(p.alpha, acc);
        if (p.beta.x == 0.0f && p.beta.y == 0.0f) {
            c[idx] = scaled;
        } else {
            c[idx] = ds_add(scaled, ds_mul(p.beta, c[idx]));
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

        float acc = (row < p.m && col_j < p.k) ? b[row * p.k + col_j] : 0.0f;

        for (uint qb = 0u; qb < tb; ++qb) {
            const uint q0 = qb * 16u;

            Xs[lid.y][lid.x] = (row < p.m && q0 + lid.x < p.k) ? b[row * p.k + (q0 + lid.x)] : 0.0f;
            Ls[lid.y][lid.x] =
                (j0 + lid.y < p.k && q0 + lid.x < p.k) ? l[(j0 + lid.y) * p.k + (q0 + lid.x)] : 0.0f;

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 16u; ++q) {
                acc = metal::fma(-Xs[lid.y][q], Ls[lid.x][q], acc);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        Ls[lid.y][lid.x] =
            (j0 + lid.y < p.k && j0 + lid.x < p.k) ? l[(j0 + lid.y) * p.k + (j0 + lid.x)] : 0.0f;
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
            b[row * p.k + col_j] = Xs[lid.y][lid.x];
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

        float2 acc =
            (row < p.m && col_j < p.k) ? b[row * p.k + col_j] : float2(0.0f, 0.0f);

        for (uint qb = 0u; qb < tb; ++qb) {
            const uint q0 = qb * 16u;

            Xs[lid.y][lid.x] = (row < p.m && q0 + lid.x < p.k)
                ? b[row * p.k + (q0 + lid.x)]
                : float2(0.0f, 0.0f);
            Ls[lid.y][lid.x] = (j0 + lid.y < p.k && q0 + lid.x < p.k)
                ? l[(j0 + lid.y) * p.k + (q0 + lid.x)]
                : float2(0.0f, 0.0f);

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 16u; ++q) {
                acc = ds_sub(acc, ds_mul(Xs[lid.y][q], Ls[lid.x][q]));
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        Ls[lid.y][lid.x] = (j0 + lid.y < p.k && j0 + lid.x < p.k)
            ? l[(j0 + lid.y) * p.k + (j0 + lid.x)]
            : float2(0.0f, 0.0f);
        Xs[lid.y][lid.x] = acc;

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint jj = 0u; jj < tile_cols; ++jj) {
            if (lid.x == jj) {
                Xs[lid.y][jj] = ds_div(Xs[lid.y][jj], Ls[jj][jj]);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (lid.x > jj && lid.x < tile_cols) {
                Xs[lid.y][lid.x] = ds_sub(Xs[lid.y][lid.x], ds_mul(Xs[lid.y][jj], Ls[lid.x][jj]));
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (row < p.m && col_j < p.k) {
            b[row * p.k + col_j] = Xs[lid.y][lid.x];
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
        let src = format!("#include <metal_stdlib>\n{DS_FLOAT2_MSL_HEADER}\n{FRONTAL_MSL_BODY}");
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
            .compile_library_kernels_with_options("gemmstone_frontal_msl_v1", &src, &names, false)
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

/// Reusable Apple Silicon Metal GPU / CPU offload engine for large supernodal frontal BLAS-3
/// operations (`GEMM`, lower `SYRK`, right lower-transpose `TRSM`) and blocked dense frontal
/// Cholesky / LU factorizations.
///
/// Automatically offloads fronts with dimension `>= options.min_front_dim` (default `512`) onto
/// `16 × 16` tiled Metal shaders over Unified Memory, and falls back transparently to CPU `FP64`
/// below the cutoff or whenever Metal is unavailable / disabled (`CAULDRUN_DISABLE_METAL=1`).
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
    /// Dispatches to the `16 × 16` shared-memory tiled Metal kernel when
    /// `max(m, n) >= options.min_front_dim` and Metal is active, falling back transparently to
    /// CPU `FP64` below the cutoff or when Metal is disabled.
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

        let a_rm = pack_view_row_major(a);
        let b_rm = pack_view_row_major(b);
        let mut c_rm = pack_view_row_major(c.as_view());

        let try_gpu = front_dim >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu
            && let Ok(gpu_us) =
                self.dispatch_gemm_gpu(m, n, k, alpha, &a_rm, &b_rm, beta, &mut c_rm)
        {
            unpack_row_major_to_view(&c_rm, m, n, c.reborrow());
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = gpu_us;
            return Ok(stats);
        }

        cpu_gemm_rm(m, n, k, alpha, &a_rm, &b_rm, beta, &mut c_rm);
        unpack_row_major_to_view(&c_rm, m, n, c);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Compute the lower-triangle symmetric rank-`k` update `C <- beta * C + alpha * A * A^T`
    /// (`A` is `m × k`, `C` is `m × m`, reading and writing only `row >= col`).
    ///
    /// Dispatches to the half-FLOP `16 × 16` lower-triangle Metal kernel when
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

        let a_rm = pack_view_row_major(a);
        let mut c_rm = pack_lower_row_major(c.as_view());

        let try_gpu = m >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu
            && let Ok(gpu_us) = self.dispatch_syrk_lower_gpu(m, k, alpha, &a_rm, beta, &mut c_rm)
        {
            unpack_lower_row_major_to_view(&c_rm, m, c.reborrow());
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = gpu_us;
            return Ok(stats);
        }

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

        let l_rm = pack_view_row_major(l);
        for j in 0..k {
            let d = l_rm[j * k + j];
            if !d.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            if d == 0.0 {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: j }));
            }
        }

        let mut b_rm = pack_view_row_major(b.as_view());

        let try_gpu = m >= self.options.min_front_dim && self.gpu.is_some();
        if try_gpu
            && let Ok(gpu_us) = self.dispatch_trsm_right_lower_trans_gpu(m, k, &l_rm, &mut b_rm)
        {
            unpack_row_major_to_view(&b_rm, m, k, b.reborrow());
            stats.gpu_dispatches = 1;
            stats.used_gpu = true;
            stats.total_gpu_us = gpu_us;
            return Ok(stats);
        }

        cpu_trsm_right_lower_trans_rm(m, k, &l_rm, &mut b_rm)?;
        unpack_row_major_to_view(&b_rm, m, k, b);
        stats.cpu_fallbacks = 1;
        Ok(stats)
    }

    /// Blocked lower-triangular Cholesky factorization `A = L L^T` in place on an `n × n`
    /// symmetric positive-definite frontal matrix (reading and overwriting only the lower
    /// triangle `row >= col`).
    ///
    /// Factors each `nb × nb` (`nb = options.panel_width`, default `64`) diagonal block in `FP64`
    /// on CPU, solves the off-diagonal panel `A_21 <- A_21 L_11^{-T}`, and offloads the trailing
    /// Schur complement `A_22 <- A_22 - A_21 A_21^T` onto Apple Metal GPU whenever the active
    /// frontal dimension `n - k >= options.min_front_dim` (with seamless CPU `FP64` fallback
    /// below cutoff or when `CAULDRUN_DISABLE_METAL=1`).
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

        let mut work = pack_lower_row_major(front.as_view());
        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        let mut l11 = vec![0.0_f64; panel_w * panel_w];
        let mut a21 = Vec::<f64>::new();
        let mut a22 = Vec::<f64>::new();

        let mut k = 0usize;
        while k < n {
            let rem = n - k;
            let nb = panel_w.min(rem);
            let trail = rem - nb;

            // 1. Factor diagonal `nb × nb` block `A_11` in `FP64` on CPU.
            cpu_potrf_lower_diag_block(&mut work, n, k, nb)?;

            if trail > 0 {
                let use_gpu = rem >= min_front && self.gpu.is_some();

                // Pack `L_11` (`nb × nb`) and `A_21` (`trail × nb`).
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

                // 2. Solve off-diagonal panel `A_21 <- A_21 L_11^{-T}`.
                if use_gpu
                    && let Ok(trsm_us) = self.dispatch_trsm_right_lower_trans_gpu(
                        trail,
                        nb,
                        &l11[..nb * nb],
                        &mut a21[..trail * nb],
                    )
                {
                    stats.gpu_dispatches += 1;
                    stats.used_gpu = true;
                    stats.total_gpu_us = stats.total_gpu_us.saturating_add(trsm_us);
                } else {
                    cpu_trsm_right_lower_trans_rm(
                        trail,
                        nb,
                        &l11[..nb * nb],
                        &mut a21[..trail * nb],
                    )?;
                }

                // Store solved panel `L_21` back into `work`.
                for r in 0..trail {
                    let dst_row = (k + nb + r) * n + k;
                    work[dst_row..dst_row + nb].copy_from_slice(&a21[r * nb..(r + 1) * nb]);
                }

                // 3. Trailing Schur complement `A_22 <- A_22 - L_21 L_21^T` (lower triangle only).
                if use_gpu {
                    a22.resize(trail * trail, 0.0);
                    for r in 0..trail {
                        let src_row = (k + nb + r) * n + (k + nb);
                        a22[r * trail..r * trail + r + 1]
                            .copy_from_slice(&work[src_row..src_row + r + 1]);
                    }

                    match self.dispatch_syrk_lower_gpu(
                        trail,
                        nb,
                        -1.0,
                        &a21[..trail * nb],
                        1.0,
                        &mut a22[..trail * trail],
                    ) {
                        Ok(syrk_us) => {
                            for r in 0..trail {
                                let dst_row = (k + nb + r) * n + (k + nb);
                                work[dst_row..dst_row + r + 1]
                                    .copy_from_slice(&a22[r * trail..r * trail + r + 1]);
                            }
                            stats.gpu_dispatches += 1;
                            stats.used_gpu = true;
                            stats.total_gpu_us = stats.total_gpu_us.saturating_add(syrk_us);
                        }
                        Err(_) => {
                            cpu_syrk_lower_submatrix(&mut work, n, k + nb, trail, nb, &a21);
                            stats.cpu_fallbacks += 1;
                        }
                    }
                } else {
                    cpu_syrk_lower_submatrix(&mut work, n, k + nb, trail, nb, &a21);
                    stats.cpu_fallbacks += 1;
                }
            }

            k += nb;
        }

        unpack_lower_row_major_to_view(&work, n, front.reborrow());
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
    /// Offloads the trailing Schur complement `A_22 <- A_22 - L_21 U_12` onto Apple Metal GPU
    /// whenever the active frontal dimension `n - k >= options.min_front_dim`, falling back
    /// seamlessly to CPU `FP64` below cutoff or when `CAULDRUN_DISABLE_METAL=1`.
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

        let mut work = pack_view_row_major(front.as_view());
        let panel_w = self.options.panel_width;
        let min_front = self.options.min_front_dim;

        let mut l21 = Vec::<f64>::new();
        let mut u12 = Vec::<f64>::new();
        let mut a22 = Vec::<f64>::new();

        let mut k = 0usize;
        while k < n {
            let rem = n - k;
            let nb = panel_w.min(rem);
            let trail = rem - nb;

            // 1. Panel LU factorization of columns `k..k+nb` with full-row pivoting in `FP64` on CPU.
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
                    let r0 = col * n;
                    let r1 = piv_row * n;
                    for c in 0..n {
                        work.swap(r0 + c, r1 + c);
                    }
                }

                let inv_diag = 1.0_f64 / work[col * n + col];
                if !inv_diag.is_finite() {
                    return Err(SolveError::Numeric(NumericError::Singular { pivot: col }));
                }

                for r in (col + 1)..n {
                    let l_rc = work[r * n + col] * inv_diag;
                    if !l_rc.is_finite() {
                        return Err(SolveError::Numeric(NumericError::NonFinite));
                    }
                    work[r * n + col] = l_rc;

                    let piv_base = col * n;
                    let row_base = r * n;
                    for c in (col + 1)..(k + nb) {
                        work[row_base + c] =
                            (-l_rc).mul_add(work[piv_base + c], work[row_base + c]);
                    }
                }
            }

            if trail > 0 {
                // 2. Solve `L_11 U_12 = A_12` (`nb × trail`) in `FP64` on CPU.
                for i in 1..nb {
                    let row_i = (k + i) * n;
                    for p in 0..i {
                        let l_ip = work[row_i + (k + p)];
                        if l_ip != 0.0 {
                            let row_p = (k + p) * n;
                            for c in (k + nb)..n {
                                work[row_i + c] = (-l_ip).mul_add(work[row_p + c], work[row_i + c]);
                            }
                        }
                    }
                }

                // 3. Trailing Schur complement `A_22 <- A_22 - L_21 U_12` (`trail × trail`).
                let use_gpu = rem >= min_front && self.gpu.is_some();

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

                if use_gpu {
                    a22.resize(trail * trail, 0.0);
                    for r in 0..trail {
                        let src = (k + nb + r) * n + (k + nb);
                        a22[r * trail..(r + 1) * trail].copy_from_slice(&work[src..src + trail]);
                    }

                    match self.dispatch_gemm_gpu(
                        trail,
                        trail,
                        nb,
                        -1.0,
                        &l21[..trail * nb],
                        &u12[..nb * trail],
                        1.0,
                        &mut a22[..trail * trail],
                    ) {
                        Ok(gemm_us) => {
                            for r in 0..trail {
                                let dst = (k + nb + r) * n + (k + nb);
                                work[dst..dst + trail]
                                    .copy_from_slice(&a22[r * trail..(r + 1) * trail]);
                            }
                            stats.gpu_dispatches += 1;
                            stats.used_gpu = true;
                            stats.total_gpu_us = stats.total_gpu_us.saturating_add(gemm_us);
                        }
                        Err(_) => {
                            cpu_gemm_submatrix(&mut work, n, k + nb, trail, nb, &l21, &u12);
                            stats.cpu_fallbacks += 1;
                        }
                    }
                } else {
                    cpu_gemm_submatrix(&mut work, n, k + nb, trail, nb, &l21, &u12);
                    stats.cpu_fallbacks += 1;
                }
            }

            k += nb;
        }

        unpack_row_major_to_view(&work, n, n, front.reborrow());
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

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm_gpu(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a_rm: &[f64],
        b_rm: &[f64],
        beta: f64,
        c_rm: &mut [f64],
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

        let grid = MtlSize::new_2d(n.div_ceil(TILE_DIM), m.div_ceil(TILE_DIM));
        let tg = MtlSize::new_2d(TILE_DIM, TILE_DIM);

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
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

                pack_f64_to_f32(a_rm, a_buf.as_mut_slice::<f32>(m * k))?;
                pack_f64_to_f32(b_rm, b_buf.as_mut_slice::<f32>(k * n))?;
                if beta != 0.0 {
                    pack_f64_to_f32(c_rm, c_buf.as_mut_slice::<f32>(m * n))?;
                }

                let params = FrontalGemmF32Params {
                    m: m_u32,
                    n: n_u32,
                    k: k_u32,
                    _pad0: 0,
                    alpha: alpha_f32,
                    beta: beta_f32,
                    _pad1: 0,
                    _pad2: 0,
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
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`), `b_buf` (`k*n`), and `c_buf` (`m*n`) are private arena
                // leases sized exactly for `(m, n, k)`, all shader accesses are bounds-guarded by
                // `(m, n, k)`, and execution is synchronous before reading `c_buf`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                for (dst, &src) in c_rm.iter_mut().zip(c_buf.as_slice::<f32>(m * n)) {
                    *dst = f64::from(src);
                }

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

                pack_f64_to_ds(a_rm, a_buf.as_mut_slice::<[f32; 2]>(m * k))?;
                pack_f64_to_ds(b_rm, b_buf.as_mut_slice::<[f32; 2]>(k * n))?;
                if beta != 0.0 {
                    pack_f64_to_ds(c_rm, c_buf.as_mut_slice::<[f32; 2]>(m * n))?;
                }

                let params = FrontalGemmDsParams {
                    m: m_u32,
                    n: n_u32,
                    k: k_u32,
                    _pad0: 0,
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
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`), `b_buf` (`k*n`), and `c_buf` (`m*n`) hold `float2`
                // double-single elements matching the kernel ABI, every access is bounds-guarded,
                // and execution completes before reading `c_buf`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                for (dst, &src) in c_rm.iter_mut().zip(c_buf.as_slice::<[f32; 2]>(m * n)) {
                    *dst = ds_to_f64(src);
                }

                Ok(receipt.effective_elapsed_us())
            }
        }
    }

    fn dispatch_syrk_lower_gpu(
        &self,
        m: usize,
        k: usize,
        alpha: f64,
        a_rm: &[f64],
        beta: f64,
        c_rm: &mut [f64],
    ) -> Result<u64, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_syrk_lower m exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_syrk_lower k exceeds u32".into(),
        })?;

        let tiles = m.div_ceil(TILE_DIM);
        let grid = MtlSize::new_2d(tiles, tiles);
        let tg = MtlSize::new_2d(TILE_DIM, TILE_DIM);

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                let alpha_f32 = alpha as f32;
                let beta_f32 = beta as f32;
                if !alpha_f32.is_finite() || !beta_f32.is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow f32".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<f32>(m * k)?;
                let mut c_buf = gpu.arena.lease::<f32>(m * m)?;

                pack_f64_to_f32(a_rm, a_buf.as_mut_slice::<f32>(m * k))?;
                if beta != 0.0 {
                    let c_dst = c_buf.as_mut_slice::<f32>(m * m);
                    for r in 0..m {
                        for col in 0..=r {
                            let v = c_rm[r * m + col] as f32;
                            if !v.is_finite() {
                                return Err(MetalError::InvalidArgument {
                                    message: "matrix entry overflowed f32".into(),
                                });
                            }
                            c_dst[r * m + col] = v;
                        }
                    }
                }

                let params = FrontalSyrkF32Params {
                    m: m_u32,
                    k: k_u32,
                    _pad0: 0,
                    _pad1: 0,
                    alpha: alpha_f32,
                    beta: beta_f32,
                    _pad2: 0,
                    _pad3: 0,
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
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`) and `c_buf` (`m*m`) are private leases matching kernel
                // dimensions, upper tiles exit uniformly before touching memory, and lower writes
                // are strictly bounds-guarded by `row < m && col < m && row >= col`.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                let c_src = c_buf.as_slice::<f32>(m * m);
                for r in 0..m {
                    for col in 0..=r {
                        c_rm[r * m + col] = f64::from(c_src[r * m + col]);
                    }
                }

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

                pack_f64_to_ds(a_rm, a_buf.as_mut_slice::<[f32; 2]>(m * k))?;
                if beta != 0.0 {
                    let c_dst = c_buf.as_mut_slice::<[f32; 2]>(m * m);
                    for r in 0..m {
                        for col in 0..=r {
                            let ds = f64_to_ds(c_rm[r * m + col]);
                            if !ds[0].is_finite() {
                                return Err(MetalError::InvalidArgument {
                                    message: "matrix entry overflowed ds_float2".into(),
                                });
                            }
                            c_dst[r * m + col] = ds;
                        }
                    }
                }

                let params = FrontalSyrkDsParams {
                    m: m_u32,
                    k: k_u32,
                    _pad0: 0,
                    _pad1: 0,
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
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`) and `c_buf` (`m*m`) hold `float2` double-single elements
                // sized for `(m, k)`, upper tiles exit uniformly, and all reads/writes are
                // bounds-guarded before synchronous completion.
                let receipt = unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?;

                let c_src = c_buf.as_slice::<[f32; 2]>(m * m);
                for r in 0..m {
                    for col in 0..=r {
                        c_rm[r * m + col] = ds_to_f64(c_src[r * m + col]);
                    }
                }

                Ok(receipt.effective_elapsed_us())
            }
        }
    }

    fn dispatch_trsm_right_lower_trans_gpu(
        &self,
        m: usize,
        k: usize,
        l_rm: &[f64],
        b_rm: &mut [f64],
    ) -> Result<u64, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_trsm m exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_trsm k exceeds u32".into(),
        })?;

        let grid = MtlSize::new_2d(1, m.div_ceil(TILE_DIM));
        let tg = MtlSize::new_2d(TILE_DIM, TILE_DIM);
        let params = FrontalTrsmParams {
            m: m_u32,
            k: k_u32,
            _pad0: 0,
            _pad1: 0,
        };

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                let mut l_buf = gpu.arena.lease::<f32>(k * k)?;
                let mut b_buf = gpu.arena.lease::<f32>(m * k)?;

                pack_f64_to_f32(l_rm, l_buf.as_mut_slice::<f32>(k * k))?;
                pack_f64_to_f32(b_rm, b_buf.as_mut_slice::<f32>(m * k))?;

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
                for (dst, &src) in b_rm.iter_mut().zip(b_src) {
                    if !src.is_finite() {
                        return Err(MetalError::ExecutionFailed {
                            message: "frontal_trsm_right_lower_trans_f32 produced non-finite value"
                                .into(),
                        });
                    }
                    *dst = f64::from(src);
                }

                Ok(receipt.effective_elapsed_us())
            }
            MetalFrontalPrecision::DoubleSingle => {
                let mut l_buf = gpu.arena.lease::<[f32; 2]>(k * k)?;
                let mut b_buf = gpu.arena.lease::<[f32; 2]>(m * k)?;

                pack_f64_to_ds(l_rm, l_buf.as_mut_slice::<[f32; 2]>(k * k))?;
                pack_f64_to_ds(b_rm, b_buf.as_mut_slice::<[f32; 2]>(m * k))?;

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
                for (dst, &src) in b_rm.iter_mut().zip(b_src) {
                    let val = ds_to_f64(src);
                    if !val.is_finite() {
                        return Err(MetalError::ExecutionFailed {
                            message: "frontal_trsm_right_lower_trans_ds produced non-finite value"
                                .into(),
                        });
                    }
                    *dst = val;
                }

                Ok(receipt.effective_elapsed_us())
            }
        }
    }
}

fn pack_f64_to_f32(src: &[f64], dst: &mut [f32]) -> Result<(), MetalError> {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let v = s as f32;
        if !v.is_finite() {
            return Err(MetalError::InvalidArgument {
                message: "matrix entry is non-finite or overflows f32".into(),
            });
        }
        *d = v;
    }
    Ok(())
}

fn pack_f64_to_ds(src: &[f64], dst: &mut [[f32; 2]]) -> Result<(), MetalError> {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let ds = f64_to_ds(s);
        if !ds[0].is_finite() {
            return Err(MetalError::InvalidArgument {
                message: "matrix entry is non-finite or overflows ds_float2".into(),
            });
        }
        *d = ds;
    }
    Ok(())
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

fn cpu_potrf_lower_diag_block(
    work: &mut [f64],
    ld: usize,
    offset: usize,
    nb: usize,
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
                pivot: g_j,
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
        for col in 0..=r {
            let a_c = &l21[col * nb..(col + 1) * nb];
            let mut acc = 0.0_f64;
            for p in 0..nb {
                acc = a_r[p].mul_add(a_c[p], acc);
            }
            work[w_row + col] -= acc;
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
        for p in 0..nb {
            let a_rp = -a_row[p];
            if a_rp == 0.0 {
                continue;
            }
            let b_row = &u12[p * trail..(p + 1) * trail];
            for col in 0..trail {
                c_row[col] = a_rp.mul_add(b_row[col], c_row[col]);
            }
        }
    }
}
