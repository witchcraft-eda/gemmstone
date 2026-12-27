//! Runtime-compiled (`hiprtc`) SHA-256-cached AMD HIP compute kernels for CSR-Adaptive `wave32`
//! SpMV, fused residual, vector `axpby`, tree-reduced dot products, symmetric Chebyshev/Jacobi
//! smoothers, and zero-atomic deterministic aggregation AMG restriction & prolongation.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

#[cfg(feature = "sparse")]
use cauldrun_hip::PinnedHostBuffer;
use cauldrun_hip::{
    Dim3, HipArena, HipBuffer, HipBufferLease, HipCompileOptions, HipContext, HipError, HipEvent,
    HipFlight, HipFp64Preference, HipKernelArgs, HipPipeline, HipPod, PinnedBufferLease,
};

/// Maximum nonzeros packed into a single `CSR-Stream` `wave32` LDS tile (`256 * 4 = 1 KiB` LDS).
pub const CSR_ADAPTIVE_STREAM_NNZ: usize = 256;
/// Row-length threshold above which a row gets its own dedicated `CSR-Vector` `wave32` block.
pub const CSR_ADAPTIVE_VECTOR_THRESHOLD: usize = 32;
/// Maximum rows packed into one `CSR-Stream` block (prevents imbalance on empty-row spans).
pub const CSR_ADAPTIVE_MAX_STREAM_ROWS: usize = 128;

#[cfg(feature = "sparse")]
const RESTRICT_CHUNK_SIZE: usize = 256;

/// Requested GPU numeric precision for batched LU solvers in `gemmstone-hip`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HipGpuPrecision {
    /// Automatically choose ~48-bit `DoubleSingle` on RDNA GPUs (where hardware `FP64` is
    /// throttled) and native IEEE-754 `Fp64` on CDNA (`gfx9*`) GPUs.
    #[default]
    Auto,
    /// Single-precision `FP32` (~24-bit mantissa, highest throughput; ideal with CPU `FP64` polish).
    Fp32,
    /// ~48-bit double-single (`float2(hi, lo)`) using exact IEEE-754 `-ffp-contract=off` arithmetic.
    DoubleSingle,
    /// Native hardware IEEE-754 `FP64` (`double`).
    Fp64,
}

impl HipGpuPrecision {
    /// Resolve [`Self::Auto`] against `ctx`'s detected RDNA/CDNA `FP64` preference.
    #[must_use]
    #[inline]
    pub fn resolve(self, ctx: &HipContext) -> Self {
        match self {
            Self::Auto => match ctx.fp64_preference() {
                HipFp64Preference::NativeFp64 => Self::Fp64,
                HipFp64Preference::DoubleSingle => Self::DoubleSingle,
            },
            other => other,
        }
    }
}

/// Uniform parameters for `csr_spmv_f32` and `csr_spmv_adaptive_f32`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CsrSpmvParams {
    /// Number of matrix rows `n` (scalar kernel) or row-blocks `num_blocks` (adaptive kernel).
    pub n: u32,
    /// Scalar multiplier `alpha`.
    pub alpha: f32,
    /// Scalar accumulation factor `beta`.
    pub beta: f32,
    /// Explicit struct padding.
    pub _pad: u32,
}

/// Uniform parameters for `vec_axpby_f32`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AxpbyParams {
    /// Vector length `n`.
    pub n: u32,
    /// Multiplier on `x`.
    pub alpha: f32,
    /// Multiplier on `y`.
    pub beta: f32,
    /// Explicit struct padding.
    pub _pad: u32,
}

/// Uniform parameters for `amg_first_smooth_f32` and `jacobi_chebyshev_smooth[_adaptive]_f32`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SmoothParams {
    /// Number of rows `n` (scalar kernel) or row-blocks `num_blocks` (adaptive kernel).
    pub n: u32,
    /// Damped-Jacobi / Chebyshev relaxation weight `omega`.
    pub omega: f32,
    /// Explicit padding word 0.
    pub _pad0: u32,
    /// Explicit padding word 1.
    pub _pad1: u32,
}

#[cfg(feature = "sparse")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RestrictChunk {
    start: u32,
    end: u32,
}

// SAFETY: All parameter structs are `#[repr(C)]` of `u32`/`f32` fields with no padding gaps.
unsafe impl HipPod for CsrSpmvParams {}
unsafe impl HipPod for AxpbyParams {}
unsafe impl HipPod for SmoothParams {}
#[cfg(feature = "sparse")]
unsafe impl HipPod for RestrictChunk {}

/// Precompute CSR-Adaptive `wave32` row-block boundaries from a validated CSR `row_ptr`.
///
/// Groups short rows (`nnz <= CSR_ADAPTIVE_VECTOR_THRESHOLD`) into LDS-buffered `CSR-Stream`
/// tiles (up to `CSR_ADAPTIVE_STREAM_NNZ` nonzeros and `CSR_ADAPTIVE_MAX_STREAM_ROWS` rows per
/// `wave32`) while dispatching medium/long rows (`nnz > CSR_ADAPTIVE_VECTOR_THRESHOLD`) as
/// single-row `CSR-Vector` blocks reduced cooperatively across all 32 lanes via `__shfl_down`.
///
/// Returns `row_blocks` of length `num_blocks + 1` where block `b` owns rows
/// `[row_blocks[b], row_blocks[b + 1])`.
#[must_use]
pub fn build_csr_adaptive_blocks(row_ptr: &[u32]) -> Vec<u32> {
    let n = row_ptr.len().saturating_sub(1);
    if n == 0 {
        return vec![0];
    }
    let est_blocks = (row_ptr[n] as usize / CSR_ADAPTIVE_STREAM_NNZ) + 16;
    let mut blocks = Vec::with_capacity(est_blocks);
    blocks.push(0u32);

    let mut acc_nnz = 0usize;
    let mut last_row = 0usize;
    for r in 0..n {
        let row_nnz = (row_ptr[r + 1] - row_ptr[r]) as usize;
        if row_nnz > CSR_ADAPTIVE_VECTOR_THRESHOLD {
            if r > last_row {
                blocks.push(r as u32);
            }
            blocks.push((r + 1) as u32);
            last_row = r + 1;
            acc_nnz = 0;
        } else if r > last_row
            && (acc_nnz + row_nnz > CSR_ADAPTIVE_STREAM_NNZ
                || (r - last_row) >= CSR_ADAPTIVE_MAX_STREAM_ROWS)
        {
            blocks.push(r as u32);
            last_row = r;
            acc_nnz = row_nnz;
        } else {
            acc_nnz += row_nnz;
        }
    }
    if last_row < n {
        blocks.push(n as u32);
    }
    blocks
}

const CORE_KERNELS_HIP: &str = r#"
struct CsrSpmvParams {
    unsigned int n;
    float alpha;
    float beta;
    unsigned int _pad;
};

struct AxpbyParams {
    unsigned int n;
    float alpha;
    float beta;
    unsigned int _pad;
};

struct SmoothParams {
    unsigned int n;
    float omega;
    unsigned int _pad0;
    unsigned int _pad1;
};

struct RestrictChunk {
    unsigned int start;
    unsigned int end;
};

__device__ __forceinline__ float wave32_reduce_sum(float v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx11__)
    // RDNA 3/4 zero-LDS wave32 reduction: 4 fused `v_add_f32_dpp` instructions within each
    // 16-lane row + 1 `v_permlanex16_b32` cross-half exchange (zero `ds_bpermute` LDS traffic).
    // `asm volatile` acts as a hard convergence barrier so LLVM cannot sink the `row_shl:8`
    // addition or `v_permlanex16_b32` into a subsequent `if (lane == 0u)` EXEC mask.
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x0b1, 0xf, 0xf, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x04e, 0xf, 0xf, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x104, 0xf, 0xf, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x108, 0xf, 0xf, true));
    unsigned int u = __float_as_uint(v);
    unsigned int hi = 0u;
    asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(hi) : "v"(u));
    v += __uint_as_float(hi);
    return v;
#else
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
#endif
}

extern "C" __global__ __launch_bounds__(256) void csr_spmv_f32(
    const unsigned int* row_ptr,
    const unsigned int* col_idx,
    const float* values,
    const float* x,
    float* y,
    CsrSpmvParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    unsigned int s = row_ptr[gid];
    unsigned int e = row_ptr[gid + 1u];
    float acc = 0.0f;
    for (unsigned int k = s; k < e; ++k) {
        acc = fmaf(values[k], x[col_idx[k]], acc);
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * acc;
    } else {
        y[gid] = fmaf(p.alpha, acc, p.beta * y[gid]);
    }
}

// CSR-Adaptive wave32 SpMV (1 wave32 = 32 threads per row-block):
// - Multi-row block (r1 - r0 > 1): CSR-Stream cooperative coalesced load into 256-float LDS tile.
// - Single-row block (r1 - r0 == 1): CSR-Vector 32-lane coalesced sweep + zero-LDS DPP/permlanex16.
extern "C" __global__ __launch_bounds__(32) void csr_spmv_adaptive_f32(
    const unsigned int* row_ptr,
    const unsigned int* col_idx,
    const float* values,
    const unsigned int* row_blocks,
    const float* x,
    float* y,
    CsrSpmvParams p)
{
    __shared__ float lds_prod[256];
    unsigned int blk = blockIdx.x;
    if (blk >= p.n) { return; }
    unsigned int lane = threadIdx.x;
    unsigned int r0 = row_blocks[blk];
    unsigned int r1 = row_blocks[blk + 1u];
    unsigned int num_rows = r1 - r0;

    if (num_rows > 1u) {
        unsigned int base = row_ptr[r0];
        unsigned int end = row_ptr[r1];
        unsigned int nnz_blk = end - base;
        for (unsigned int i = lane; i < nnz_blk; i += 32u) {
            unsigned int k = base + i;
            lds_prod[i] = values[k] * x[col_idx[k]];
        }
        __syncthreads();
        for (unsigned int r = r0 + lane; r < r1; r += 32u) {
            unsigned int rs = row_ptr[r] - base;
            unsigned int re = row_ptr[r + 1u] - base;
            float acc = 0.0f;
            for (unsigned int j = rs; j < re; ++j) {
                acc += lds_prod[j];
            }
            if (p.beta == 0.0f) {
                y[r] = p.alpha * acc;
            } else {
                y[r] = fmaf(p.alpha, acc, p.beta * y[r]);
            }
        }
    } else if (num_rows == 1u) {
        unsigned int rs = row_ptr[r0];
        unsigned int re = row_ptr[r0 + 1u];
        float acc = 0.0f;
        for (unsigned int k = rs + lane; k < re; k += 32u) {
            acc = fmaf(values[k], x[col_idx[k]], acc);
        }
        acc = wave32_reduce_sum(acc);
        if (lane == 0u) {
            if (p.beta == 0.0f) {
                y[r0] = p.alpha * acc;
            } else {
                y[r0] = fmaf(p.alpha, acc, p.beta * y[r0]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void csr_residual_adaptive_f32(
    const unsigned int* row_ptr,
    const unsigned int* col_idx,
    const float* values,
    const unsigned int* row_blocks,
    const float* x,
    const float* b,
    float* r_out,
    unsigned int num_blocks)
{
    __shared__ float lds_prod[256];
    unsigned int blk = blockIdx.x;
    if (blk >= num_blocks) { return; }
    unsigned int lane = threadIdx.x;
    unsigned int r0 = row_blocks[blk];
    unsigned int r1 = row_blocks[blk + 1u];
    unsigned int num_rows = r1 - r0;

    if (num_rows > 1u) {
        unsigned int base = row_ptr[r0];
        unsigned int end = row_ptr[r1];
        unsigned int nnz_blk = end - base;
        for (unsigned int i = lane; i < nnz_blk; i += 32u) {
            unsigned int k = base + i;
            lds_prod[i] = values[k] * x[col_idx[k]];
        }
        __syncthreads();
        for (unsigned int r = r0 + lane; r < r1; r += 32u) {
            unsigned int rs = row_ptr[r] - base;
            unsigned int re = row_ptr[r + 1u] - base;
            float acc = 0.0f;
            for (unsigned int j = rs; j < re; ++j) {
                acc += lds_prod[j];
            }
            r_out[r] = b[r] - acc;
        }
    } else if (num_rows == 1u) {
        unsigned int rs = row_ptr[r0];
        unsigned int re = row_ptr[r0 + 1u];
        float acc = 0.0f;
        for (unsigned int k = rs + lane; k < re; k += 32u) {
            acc = fmaf(values[k], x[col_idx[k]], acc);
        }
        acc = wave32_reduce_sum(acc);
        if (lane == 0u) {
            r_out[r0] = b[r0] - acc;
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void jacobi_chebyshev_smooth_adaptive_f32(
    const unsigned int* row_ptr,
    const unsigned int* col_idx,
    const float* values,
    const unsigned int* row_blocks,
    const float* inv_diag,
    const float* b,
    const float* x_in,
    float* x_out,
    SmoothParams p)
{
    __shared__ float lds_prod[256];
    unsigned int blk = blockIdx.x;
    if (blk >= p.n) { return; }
    unsigned int lane = threadIdx.x;
    unsigned int r0 = row_blocks[blk];
    unsigned int r1 = row_blocks[blk + 1u];
    unsigned int num_rows = r1 - r0;

    if (num_rows > 1u) {
        unsigned int base = row_ptr[r0];
        unsigned int end = row_ptr[r1];
        unsigned int nnz_blk = end - base;
        for (unsigned int i = lane; i < nnz_blk; i += 32u) {
            unsigned int k = base + i;
            lds_prod[i] = values[k] * x_in[col_idx[k]];
        }
        __syncthreads();
        for (unsigned int r = r0 + lane; r < r1; r += 32u) {
            unsigned int rs = row_ptr[r] - base;
            unsigned int re = row_ptr[r + 1u] - base;
            float ax = 0.0f;
            for (unsigned int j = rs; j < re; ++j) {
                ax += lds_prod[j];
            }
            float res = b[r] - ax;
            x_out[r] = fmaf(p.omega * inv_diag[r], res, x_in[r]);
        }
    } else if (num_rows == 1u) {
        unsigned int rs = row_ptr[r0];
        unsigned int re = row_ptr[r0 + 1u];
        float ax = 0.0f;
        for (unsigned int k = rs + lane; k < re; k += 32u) {
            ax = fmaf(values[k], x_in[col_idx[k]], ax);
        }
        ax = wave32_reduce_sum(ax);
        if (lane == 0u) {
            float res = b[r0] - ax;
            x_out[r0] = fmaf(p.omega * inv_diag[r0], res, x_in[r0]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void vec_axpby_f32(
    const float* x,
    float* y,
    AxpbyParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * x[gid];
    } else {
        y[gid] = fmaf(p.alpha, x[gid], p.beta * y[gid]);
    }
}

extern "C" __global__ __launch_bounds__(256) void dot_reduce_f32(
    const float* a,
    const float* b,
    float* partials,
    unsigned int n)
{
    extern __shared__ float smem[];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    float v = (gid < n) ? (a[gid] * b[gid]) : 0.0f;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx11__)
    if ((tgs & 31u) == 0u) {
        v = wave32_reduce_sum(v);
        unsigned int wid = lid >> 5;
        unsigned int lane = lid & 31u;
        unsigned int num_waves = tgs >> 5;
        if (lane == 0u) {
            smem[wid] = v;
        }
        __syncthreads();
        if (lid == 0u) {
            float total = 0.0f;
            for (unsigned int w = 0u; w < num_waves; ++w) {
                total += smem[w];
            }
            partials[blockIdx.x] = total;
        }
        return;
    }
#endif
    smem[lid] = v;
    __syncthreads();
    unsigned int active = tgs;
    while (active > 1u) {
        unsigned int half_active = active >> 1;
        unsigned int odd = active & 1u;
        if (lid < half_active) {
            smem[lid] += smem[lid + half_active + odd];
        }
        __syncthreads();
        active = half_active + odd;
    }
    if (lid == 0u) {
        partials[blockIdx.x] = smem[0];
    }
}

extern "C" __global__ __launch_bounds__(256) void amg_first_smooth_f32(
    const float* inv_diag,
    const float* b,
    float* x_out,
    SmoothParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    x_out[gid] = p.omega * inv_diag[gid] * b[gid];
}

extern "C" __global__ __launch_bounds__(256) void amg_restrict_f32(
    const unsigned int* agg_ptr,
    const unsigned int* agg_members,
    const float* r_fine,
    float* r_coarse,
    unsigned int n_coarse)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_coarse) { return; }
    unsigned int s = agg_ptr[gid];
    unsigned int e = agg_ptr[gid + 1u];
    float sum = 0.0f;
    for (unsigned int k = s; k < e; ++k) {
        sum += r_fine[agg_members[k]];
    }
    r_coarse[gid] = sum;
}

extern "C" __global__ __launch_bounds__(32) void amg_restrict_adaptive_f32(
    const unsigned int* agg_ptr,
    const unsigned int* agg_members,
    const unsigned int* agg_blocks,
    const float* r_fine,
    float* r_coarse,
    unsigned int num_blocks)
{
    __shared__ float lds_vals[256];
    unsigned int blk = blockIdx.x;
    if (blk >= num_blocks) { return; }
    unsigned int lane = threadIdx.x;
    unsigned int c0 = agg_blocks[blk];
    unsigned int c1 = agg_blocks[blk + 1u];
    unsigned int num_aggs = c1 - c0;

    if (num_aggs > 1u) {
        unsigned int base = agg_ptr[c0];
        unsigned int end = agg_ptr[c1];
        unsigned int cnt = end - base;
        for (unsigned int i = lane; i < cnt; i += 32u) {
            lds_vals[i] = r_fine[agg_members[base + i]];
        }
        __syncthreads();
        for (unsigned int c = c0 + lane; c < c1; c += 32u) {
            unsigned int s = agg_ptr[c] - base;
            unsigned int e = agg_ptr[c + 1u] - base;
            float sum = 0.0f;
            for (unsigned int j = s; j < e; ++j) {
                sum += lds_vals[j];
            }
            r_coarse[c] = sum;
        }
    } else if (num_aggs == 1u) {
        unsigned int s = agg_ptr[c0];
        unsigned int e = agg_ptr[c0 + 1u];
        float sum = 0.0f;
        for (unsigned int k = s + lane; k < e; k += 32u) {
            sum += r_fine[agg_members[k]];
        }
        sum = wave32_reduce_sum(sum);
        if (lane == 0u) {
            r_coarse[c0] = sum;
        }
    }
}

// Deterministic stage-1 chunk reducer for very large aggregates (64 threads = 2 wave32s per chunk).
extern "C" __global__ __launch_bounds__(64) void amg_restrict_chunks_f32(
    const unsigned int* agg_members,
    const float* r_fine,
    const RestrictChunk* chunks,
    float* partials,
    unsigned int num_chunks)
{
    __shared__ float wave_sums[2];
    unsigned int cid = blockIdx.x;
    if (cid >= num_chunks) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    RestrictChunk ch = chunks[cid];
    float sum = 0.0f;
    for (unsigned int k = ch.start + tid; k < ch.end; k += 64u) {
        sum += r_fine[agg_members[k]];
    }
    sum = wave32_reduce_sum(sum);
    if (lane == 0u) {
        wave_sums[wid] = sum;
    }
    __syncthreads();
    if (tid == 0u) {
        partials[cid] = wave_sums[0] + wave_sums[1];
    }
}

// Deterministic stage-2 chunk finalizer (1 wave32 per coarse node).
extern "C" __global__ __launch_bounds__(32) void amg_restrict_finalize_f32(
    const unsigned int* coarse_chunk_ptr,
    const float* partials,
    float* r_coarse,
    unsigned int n_coarse)
{
    unsigned int c = blockIdx.x;
    if (c >= n_coarse) { return; }
    unsigned int lane = threadIdx.x;
    unsigned int s = coarse_chunk_ptr[c];
    unsigned int e = coarse_chunk_ptr[c + 1u];
    float sum = 0.0f;
    for (unsigned int k = s + lane; k < e; k += 32u) {
        sum += partials[k];
    }
    sum = wave32_reduce_sum(sum);
    if (lane == 0u) {
        r_coarse[c] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256) void amg_prolong_add_f32(
    const unsigned int* agg_of,
    const float* x_coarse,
    float* x_fine,
    unsigned int n_fine)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_fine) { return; }
    x_fine[gid] += x_coarse[agg_of[gid]];
}
"#;

/// Validate `u32` CSR structure `(row_ptr, col_idx)` for an `n x n` matrix with `nnz` values.
///
/// # Errors
///
/// Returns [`HipError::InvalidArgument`] if `n > u32::MAX`, `row_ptr.len() != n + 1`,
/// `row_ptr` is non-monotonic or out of bounds, or any column index `>= n`.
pub fn validate_csr_u32(
    n: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    values_len: usize,
) -> Result<(), HipError> {
    if n > u32::MAX as usize || row_ptr.len() != n + 1 {
        return Err(HipError::InvalidArgument {
            message: format!("invalid CSR row_ptr length {} for n={n}", row_ptr.len()),
        });
    }
    if col_idx.len() != values_len {
        return Err(HipError::InvalidArgument {
            message: format!(
                "CSR col_idx length {} != values length {values_len}",
                col_idx.len()
            ),
        });
    }
    let Some(&first) = row_ptr.first() else {
        return Err(HipError::InvalidArgument {
            message: "empty CSR row_ptr".into(),
        });
    };
    if first != 0 {
        return Err(HipError::InvalidArgument {
            message: format!("CSR row_ptr[0] must be 0, got {first}"),
        });
    }
    for w in row_ptr.windows(2) {
        if w[1] < w[0] {
            return Err(HipError::InvalidArgument {
                message: "CSR row_ptr must be non-decreasing".into(),
            });
        }
    }
    let last = *row_ptr.last().unwrap_or(&0) as usize;
    if last != values_len {
        return Err(HipError::InvalidArgument {
            message: format!("CSR row_ptr[n]={last} != values_len={values_len}"),
        });
    }
    if col_idx.iter().any(|&c| (c as usize) >= n) {
        return Err(HipError::InvalidArgument {
            message: format!("CSR col_idx contains column >= n ({n})"),
        });
    }
    Ok(())
}

/// `OnceLock`-cached HIP compute pipelines for CSR-Adaptive `wave32` SpMV, vector ops, and AMG V-cycles.
pub struct HipCoreKernels {
    csr_spmv_f32: Arc<HipPipeline>,
    csr_spmv_adaptive_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    csr_residual_adaptive_f32: Arc<HipPipeline>,
    vec_axpby_f32: Arc<HipPipeline>,
    dot_reduce_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_first_smooth_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    jacobi_chebyshev_smooth_adaptive_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_restrict_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_restrict_adaptive_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_restrict_chunks_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_restrict_finalize_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_prolong_add_f32: Arc<HipPipeline>,
}

static CORE_KERNELS: OnceLock<Result<HipCoreKernels, HipError>> = OnceLock::new();

impl HipCoreKernels {
    /// Lazily compile (or load from SHA-256 HSACO cache) the core HIP linear-algebra kernels.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if no HIP GPU is available or `CAULDRUN_DISABLE_HIP=1`,
    /// or [`HipError::CompileFailed`] if `hiprtc` fails.
    pub fn global() -> Result<&'static Self, HipError> {
        let res = CORE_KERNELS.get_or_init(|| {
            let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
            let names = [
                "csr_spmv_f32",
                "csr_spmv_adaptive_f32",
                "csr_residual_adaptive_f32",
                "vec_axpby_f32",
                "dot_reduce_f32",
                "amg_first_smooth_f32",
                "jacobi_chebyshev_smooth_adaptive_f32",
                "amg_restrict_f32",
                "amg_restrict_adaptive_f32",
                "amg_restrict_chunks_f32",
                "amg_restrict_finalize_f32",
                "amg_prolong_add_f32",
            ];
            let mut it = ctx
                .compile_module_kernels(
                    "gemmstone_hip_core_v4",
                    CORE_KERNELS_HIP,
                    &names,
                    &HipCompileOptions::fast_math(),
                )?
                .into_iter();
            let csr_spmv_f32 = it.next().expect("csr_spmv_f32");
            let csr_spmv_adaptive_f32 = it.next().expect("csr_spmv_adaptive_f32");
            let _csr_residual_adaptive_f32 = it.next().expect("csr_residual_adaptive_f32");
            let vec_axpby_f32 = it.next().expect("vec_axpby_f32");
            let dot_reduce_f32 = it.next().expect("dot_reduce_f32");
            let _amg_first_smooth_f32 = it.next().expect("amg_first_smooth_f32");
            let _jacobi_chebyshev_smooth_adaptive_f32 =
                it.next().expect("jacobi_chebyshev_smooth_adaptive_f32");
            let _amg_restrict_f32 = it.next().expect("amg_restrict_f32");
            let _amg_restrict_adaptive_f32 = it.next().expect("amg_restrict_adaptive_f32");
            let _amg_restrict_chunks_f32 = it.next().expect("amg_restrict_chunks_f32");
            let _amg_restrict_finalize_f32 = it.next().expect("amg_restrict_finalize_f32");
            let _amg_prolong_add_f32 = it.next().expect("amg_prolong_add_f32");
            Ok(Self {
                csr_spmv_f32,
                csr_spmv_adaptive_f32,
                #[cfg(feature = "sparse")]
                csr_residual_adaptive_f32: _csr_residual_adaptive_f32,
                vec_axpby_f32,
                dot_reduce_f32,
                #[cfg(feature = "sparse")]
                amg_first_smooth_f32: _amg_first_smooth_f32,
                #[cfg(feature = "sparse")]
                jacobi_chebyshev_smooth_adaptive_f32: _jacobi_chebyshev_smooth_adaptive_f32,
                #[cfg(feature = "sparse")]
                amg_restrict_f32: _amg_restrict_f32,
                #[cfg(feature = "sparse")]
                amg_restrict_adaptive_f32: _amg_restrict_adaptive_f32,
                #[cfg(feature = "sparse")]
                amg_restrict_chunks_f32: _amg_restrict_chunks_f32,
                #[cfg(feature = "sparse")]
                amg_restrict_finalize_f32: _amg_restrict_finalize_f32,
                #[cfg(feature = "sparse")]
                amg_prolong_add_f32: _amg_prolong_add_f32,
            })
        });
        res.as_ref().map_err(Clone::clone)
    }

    /// Execute `y = alpha * A * x + beta * y` on pre-validated device CSR buffers using `flight`
    /// (scalar 1-thread-per-row kernel).
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `(row_ptr, col_idx, values)` was validated via [`validate_csr_u32`] for
    /// `n`, and `x`/`y` each hold at least `n` `f32` elements alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_csr_spmv_f32(
        &self,
        flight: &HipFlight,
        row_ptr: &HipBuffer,
        col_idx: &HipBuffer,
        values: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        let n_u32 = u32::try_from(n).map_err(|_| HipError::InvalidArgument {
            message: "CSR dimension exceeds u32".into(),
        })?;
        let params = CsrSpmvParams {
            n: n_u32,
            alpha,
            beta,
            _pad: 0,
        };
        let mut args = HipKernelArgs::with_capacity(6);
        args.push_buffer(row_ptr)
            .push_buffer(col_idx)
            .push_buffer(values)
            .push_buffer(x)
            .push_buffer(y)
            .push_pod(&params);
        let blk = self.csr_spmv_f32.recommended_1d_block_size(n);
        // SAFETY: Caller guarantees CSR validation and buffer lifetimes across `flight`.
        unsafe {
            flight.launch(
                &self.csr_spmv_f32,
                Dim3::grid_1d_for(n_u32, blk),
                Dim3::new_1d(blk),
                0,
                &args,
            )
        }
    }

    /// Execute `y = alpha * A * x + beta * y` using **CSR-Adaptive `wave32` SpMV** with
    /// precomputed [`build_csr_adaptive_blocks`] row-block schedule `row_blocks` (`num_blocks + 1`
    /// entries).
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `(row_ptr, col_idx, values)` was validated via [`validate_csr_u32`],
    /// `row_blocks` was generated by [`build_csr_adaptive_blocks`] for the same `row_ptr` with
    /// `num_blocks = row_blocks.len() - 1`, and all device buffers remain live until `flight`
    /// synchronizes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_csr_adaptive_spmv_f32(
        &self,
        flight: &HipFlight,
        row_ptr: &HipBuffer,
        col_idx: &HipBuffer,
        values: &HipBuffer,
        row_blocks: &HipBuffer,
        x: &HipBuffer,
        y: &HipBuffer,
        num_blocks: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if num_blocks == 0 {
            return Ok(());
        }
        let nb_u32 = u32::try_from(num_blocks).map_err(|_| HipError::InvalidArgument {
            message: "CSR-Adaptive block count exceeds u32".into(),
        })?;
        let params = CsrSpmvParams {
            n: nb_u32,
            alpha,
            beta,
            _pad: 0,
        };
        let mut args = HipKernelArgs::with_capacity(7);
        args.push_buffer(row_ptr)
            .push_buffer(col_idx)
            .push_buffer(values)
            .push_buffer(row_blocks)
            .push_buffer(x)
            .push_buffer(y)
            .push_pod(&params);
        // SAFETY: Caller guarantees CSR & block schedule validation and buffer lifetimes.
        unsafe {
            flight.launch(
                &self.csr_spmv_adaptive_f32,
                Dim3::new_1d(nb_u32),
                Dim3::new_1d(32),
                0,
                &args,
            )
        }
    }

    /// Compute `y = alpha * x + beta * y` synchronously on device buffers `x` and `y`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn run_axpby_f32(
        &self,
        flight: &HipFlight,
        x: &HipBuffer,
        y: &mut HipBuffer,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        let need = n
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| HipError::InvalidArgument {
                message: "axpby byte size overflow".into(),
            })?;
        if x.logical_bytes() < need || y.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "axpby buffer smaller than n * 4 bytes".into(),
            });
        }
        let n_u32 = u32::try_from(n).map_err(|_| HipError::InvalidArgument {
            message: "axpby n exceeds u32".into(),
        })?;
        let params = AxpbyParams {
            n: n_u32,
            alpha,
            beta,
            _pad: 0,
        };
        let mut args = HipKernelArgs::with_capacity(3);
        args.push_buffer(x).push_buffer(y).push_pod(&params);
        let blk = self.vec_axpby_f32.recommended_1d_block_size(n);
        // SAFETY: Bounds validated above; `flight.synchronize()` finishes before return.
        unsafe {
            flight.launch(
                &self.vec_axpby_f32,
                Dim3::grid_1d_for(n_u32, blk),
                Dim3::new_1d(blk),
                0,
                &args,
            )?;
        }
        flight.synchronize()
    }

    /// Compute inner product `a^T b` in `f32` using LDS tree reduction + exact `f64` host sum,
    /// pooling partial-sum buffers through [`HipArena::global`] when on the global device.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn run_dot_f32(
        &self,
        ctx: &HipContext,
        flight: &HipFlight,
        a: &HipBuffer,
        b: &HipBuffer,
        n: usize,
    ) -> Result<f64, HipError> {
        if n == 0 {
            return Ok(0.0);
        }
        let need = n
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| HipError::InvalidArgument {
                message: "dot byte size overflow".into(),
            })?;
        if a.logical_bytes() < need || b.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "dot buffer smaller than n * 4 bytes".into(),
            });
        }
        let n_u32 = u32::try_from(n).map_err(|_| HipError::InvalidArgument {
            message: "dot n exceeds u32".into(),
        })?;
        let blk = self.dot_reduce_f32.recommended_1d_block_size(n).min(256);
        let grid = Dim3::grid_1d_for(n_u32, blk);
        let num_blocks = grid.x as usize;
        let smem_bytes = blk * (size_of::<f32>() as u32);

        if let Some(arena) = HipArena::global()
            && arena.context().device_id() == ctx.device_id()
        {
            let partials_dev = arena.lease_device::<f32>(num_blocks)?;
            let mut partials_pin = arena.lease_pinned::<f32>(num_blocks)?;
            let mut args = HipKernelArgs::with_capacity(4);
            args.push_buffer(a)
                .push_buffer(b)
                .push_buffer(&partials_dev)
                .push_pod(&n_u32);
            // SAFETY: Leases stay alive through `flight.synchronize()`.
            unsafe {
                flight.launch(
                    &self.dot_reduce_f32,
                    grid,
                    Dim3::new_1d(blk),
                    smem_bytes,
                    &args,
                )?;
                flight.download_async(&partials_dev, &mut partials_pin, num_blocks * 4)?;
            }
            flight.synchronize()?;
            let sum: f64 = partials_pin
                .as_slice::<f32>(num_blocks)
                .iter()
                .map(|&v| f64::from(v))
                .sum();
            return Ok(sum);
        }

        let (partials_dev, mut partials_pin) = {
            let _alloc_guard = hip_alloc_guard();
            (
                ctx.alloc_device::<f32>(num_blocks)?,
                ctx.alloc_pinned::<f32>(num_blocks)?,
            )
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a)
            .push_buffer(b)
            .push_buffer(&partials_dev)
            .push_pod(&n_u32);
        // SAFETY: `a`, `b`, `partials_dev`, and `partials_pin` remain live until `synchronize()`.
        unsafe {
            flight.launch(
                &self.dot_reduce_f32,
                grid,
                Dim3::new_1d(blk),
                smem_bytes,
                &args,
            )?;
            flight.download_async(&partials_dev, &mut partials_pin, num_blocks * 4)?;
        }
        flight.synchronize()?;
        let sum: f64 = partials_pin
            .as_slice::<f32>(num_blocks)
            .iter()
            .map(|&v| f64::from(v))
            .sum();
        Ok(sum)
    }

    /// Encode (without synchronizing) the entire downward AMG V-cycle across `levels` onto
    /// `flight` — suitable for both `HipGraph` capture and direct `HipFlight` execution.
    ///
    /// # Safety
    /// All level device buffers and pinned staging buffers must remain alive and free of data
    /// races through completion of `flight` (or any instantiated [`cauldrun_hip::HipGraphExec`]
    /// captured from `flight`).
    #[cfg(feature = "sparse")]
    pub(crate) unsafe fn encode_amg_downward_vcycle(
        &self,
        flight: &HipFlight,
        levels: &mut [ValidatedHipAmgLevel],
        level_omegas: &[(f32, f32)],
        fine_rhs_pin: &PinnedHostBuffer,
        coarse_rhs_dev: &mut HipBuffer,
        coarse_rhs_pin: &mut PinnedHostBuffer,
    ) -> Result<(), HipError> {
        if levels.is_empty() || levels.len() != level_omegas.len() {
            return Err(HipError::InvalidArgument {
                message: "AMG downward V-cycle levels/omegas mismatch".into(),
            });
        }
        let n0 = levels[0].n_fine;
        let fine_bytes = n0 * size_of::<f32>();
        let coarse_n = levels.last().expect("non-empty").n_coarse;
        let coarse_bytes = coarse_n * size_of::<f32>();

        // SAFETY: Caller upholds buffer lifetimes across flight/graph completion.
        unsafe {
            flight.upload_async(fine_rhs_pin, &mut levels[0].b_buf, fine_bytes)?;

            for idx in 0..levels.len() {
                let (w0, w1) = level_omegas[idx];
                let n_f = levels[idx].n_fine as u32;
                let n_c = levels[idx].n_coarse as u32;
                let nb_rows = levels[idx].num_row_blocks as u32;

                // Pre-smooth step 1 (from x = 0): x_tmp = w0 * inv_diag * b
                let p0 = SmoothParams {
                    n: n_f,
                    omega: w0,
                    _pad0: 0,
                    _pad1: 0,
                };
                let mut a0 = HipKernelArgs::with_capacity(4);
                a0.push_buffer(&levels[idx].inv_diag)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].x_tmp)
                    .push_pod(&p0);
                let blk_f = self
                    .amg_first_smooth_f32
                    .recommended_1d_block_size(levels[idx].n_fine);
                flight.launch(
                    &self.amg_first_smooth_f32,
                    Dim3::grid_1d_for(n_f, blk_f),
                    Dim3::new_1d(blk_f),
                    0,
                    &a0,
                )?;

                // Pre-smooth step 2 (CSR-Adaptive wave32): x_buf = x_tmp + w1 * inv_diag * (b - A * x_tmp)
                let p1 = SmoothParams {
                    n: nb_rows,
                    omega: w1,
                    _pad0: 0,
                    _pad1: 0,
                };
                let mut a1 = HipKernelArgs::with_capacity(9);
                a1.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].row_blocks)
                    .push_buffer(&levels[idx].inv_diag)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].x_tmp)
                    .push_buffer(&levels[idx].x_buf)
                    .push_pod(&p1);
                flight.launch(
                    &self.jacobi_chebyshev_smooth_adaptive_f32,
                    Dim3::new_1d(nb_rows),
                    Dim3::new_1d(32),
                    0,
                    &a1,
                )?;

                // Fused CSR-Adaptive wave32 residual: r_buf = b_buf - A * x_buf
                let mut ar = HipKernelArgs::with_capacity(8);
                ar.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].row_blocks)
                    .push_buffer(&levels[idx].x_buf)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].r_buf)
                    .push_pod(&nb_rows);
                flight.launch(
                    &self.csr_residual_adaptive_f32,
                    Dim3::new_1d(nb_rows),
                    Dim3::new_1d(32),
                    0,
                    &ar,
                )?;

                // Zero-atomic deterministic restriction: r_coarse = R * r_buf -> next level's b_buf
                let dst_b: &HipBuffer = if idx + 1 < levels.len() {
                    &levels[idx + 1].b_buf
                } else {
                    coarse_rhs_dev
                };
                match &levels[idx].restrict_plan {
                    RestrictPlan::Scalar => {
                        let mut ares = HipKernelArgs::with_capacity(5);
                        ares.push_buffer(&levels[idx].agg_ptr)
                            .push_buffer(&levels[idx].agg_members)
                            .push_buffer(&levels[idx].r_buf)
                            .push_buffer(dst_b)
                            .push_pod(&n_c);
                        let blk_c = self
                            .amg_restrict_f32
                            .recommended_1d_block_size(levels[idx].n_coarse);
                        flight.launch(
                            &self.amg_restrict_f32,
                            Dim3::grid_1d_for(n_c, blk_c),
                            Dim3::new_1d(blk_c),
                            0,
                            &ares,
                        )?;
                    }
                    RestrictPlan::Adaptive {
                        agg_blocks,
                        num_blocks,
                    } => {
                        let nb = *num_blocks as u32;
                        let mut ares = HipKernelArgs::with_capacity(6);
                        ares.push_buffer(&levels[idx].agg_ptr)
                            .push_buffer(&levels[idx].agg_members)
                            .push_buffer(agg_blocks)
                            .push_buffer(&levels[idx].r_buf)
                            .push_buffer(dst_b)
                            .push_pod(&nb);
                        flight.launch(
                            &self.amg_restrict_adaptive_f32,
                            Dim3::new_1d(nb),
                            Dim3::new_1d(32),
                            0,
                            &ares,
                        )?;
                    }
                    RestrictPlan::Chunked {
                        chunks,
                        coarse_chunk_ptr,
                        partials,
                        num_chunks,
                    } => {
                        let nc_chunks = *num_chunks as u32;
                        let mut a_ch = HipKernelArgs::with_capacity(5);
                        a_ch.push_buffer(&levels[idx].agg_members)
                            .push_buffer(&levels[idx].r_buf)
                            .push_buffer(chunks)
                            .push_buffer(partials)
                            .push_pod(&nc_chunks);
                        flight.launch(
                            &self.amg_restrict_chunks_f32,
                            Dim3::new_1d(nc_chunks),
                            Dim3::new_1d(64),
                            0,
                            &a_ch,
                        )?;
                        let mut a_fin = HipKernelArgs::with_capacity(4);
                        a_fin
                            .push_buffer(coarse_chunk_ptr)
                            .push_buffer(partials)
                            .push_buffer(dst_b)
                            .push_pod(&n_c);
                        flight.launch(
                            &self.amg_restrict_finalize_f32,
                            Dim3::new_1d(n_c),
                            Dim3::new_1d(32),
                            0,
                            &a_fin,
                        )?;
                    }
                }
            }

            flight.download_async(coarse_rhs_dev, coarse_rhs_pin, coarse_bytes)?;
        }
        Ok(())
    }

    /// Encode and synchronize the downward AMG V-cycle across `levels` on `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    #[cfg(feature = "sparse")]
    pub(crate) fn run_amg_downward_vcycle(
        &self,
        flight: &HipFlight,
        levels: &mut [ValidatedHipAmgLevel],
        level_omegas: &[(f32, f32)],
        fine_rhs_pin: &PinnedHostBuffer,
        coarse_rhs_dev: &mut HipBuffer,
        coarse_rhs_pin: &mut PinnedHostBuffer,
    ) -> Result<(), HipError> {
        // SAFETY: All device level buffers and pinned staging buffers live across `synchronize()`.
        unsafe {
            self.encode_amg_downward_vcycle(
                flight,
                levels,
                level_omegas,
                fine_rhs_pin,
                coarse_rhs_dev,
                coarse_rhs_pin,
            )?;
        }
        flight.synchronize()
    }

    /// Encode (without synchronizing) the symmetric upward AMG V-cycle across `levels` onto
    /// `flight` — suitable for both `HipGraph` capture and direct `HipFlight` execution.
    ///
    /// # Safety
    /// All level device buffers and pinned staging buffers must remain alive and free of data
    /// races through completion of `flight` (or any instantiated [`cauldrun_hip::HipGraphExec`]
    /// captured from `flight`).
    #[cfg(feature = "sparse")]
    pub(crate) unsafe fn encode_amg_upward_vcycle(
        &self,
        flight: &HipFlight,
        levels: &mut [ValidatedHipAmgLevel],
        level_omegas: &[(f32, f32)],
        coarse_x_pin: &PinnedHostBuffer,
        coarse_x_dev: &mut HipBuffer,
        fine_x_pin: &mut PinnedHostBuffer,
    ) -> Result<(), HipError> {
        if levels.is_empty() || levels.len() != level_omegas.len() {
            return Err(HipError::InvalidArgument {
                message: "AMG upward V-cycle levels/omegas mismatch".into(),
            });
        }
        let n0 = levels[0].n_fine;
        let fine_bytes = n0 * size_of::<f32>();
        let coarse_n = levels.last().expect("non-empty").n_coarse;
        let coarse_bytes = coarse_n * size_of::<f32>();

        // SAFETY: Caller upholds buffer lifetimes across flight/graph completion.
        unsafe {
            flight.upload_async(coarse_x_pin, coarse_x_dev, coarse_bytes)?;

            for idx in (0..levels.len()).rev() {
                let (w0, w1) = level_omegas[idx];
                let n_f = levels[idx].n_fine as u32;
                let nb_rows = levels[idx].num_row_blocks as u32;
                let src_x: &HipBuffer = if idx + 1 < levels.len() {
                    &levels[idx + 1].x_buf
                } else {
                    coarse_x_dev
                };

                // Prolongation add: x_buf += P * src_x
                let mut ap = HipKernelArgs::with_capacity(4);
                ap.push_buffer(&levels[idx].agg_of)
                    .push_buffer(src_x)
                    .push_buffer(&levels[idx].x_buf)
                    .push_pod(&n_f);
                let blk_p = self
                    .amg_prolong_add_f32
                    .recommended_1d_block_size(levels[idx].n_fine);
                flight.launch(
                    &self.amg_prolong_add_f32,
                    Dim3::grid_1d_for(n_f, blk_p),
                    Dim3::new_1d(blk_p),
                    0,
                    &ap,
                )?;

                // Reversed degree-2 Chebyshev post-smoothing (w1 then w0) via CSR-Adaptive wave32
                let p1 = SmoothParams {
                    n: nb_rows,
                    omega: w1,
                    _pad0: 0,
                    _pad1: 0,
                };
                let mut a1 = HipKernelArgs::with_capacity(9);
                a1.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].row_blocks)
                    .push_buffer(&levels[idx].inv_diag)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].x_buf)
                    .push_buffer(&levels[idx].x_tmp)
                    .push_pod(&p1);
                flight.launch(
                    &self.jacobi_chebyshev_smooth_adaptive_f32,
                    Dim3::new_1d(nb_rows),
                    Dim3::new_1d(32),
                    0,
                    &a1,
                )?;

                let p0 = SmoothParams {
                    n: nb_rows,
                    omega: w0,
                    _pad0: 0,
                    _pad1: 0,
                };
                let mut a0 = HipKernelArgs::with_capacity(9);
                a0.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].row_blocks)
                    .push_buffer(&levels[idx].inv_diag)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].x_tmp)
                    .push_buffer(&levels[idx].x_buf)
                    .push_pod(&p0);
                flight.launch(
                    &self.jacobi_chebyshev_smooth_adaptive_f32,
                    Dim3::new_1d(nb_rows),
                    Dim3::new_1d(32),
                    0,
                    &a0,
                )?;
            }

            flight.download_async(&levels[0].x_buf, fine_x_pin, fine_bytes)?;
        }
        Ok(())
    }

    /// Upload CPU-solved `coarse_x_pin`, encode and synchronize the symmetric upward AMG V-cycle
    /// across `levels` in reverse order on `flight`, and download the finest solution `fine_x_pin`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    #[cfg(feature = "sparse")]
    pub(crate) fn run_amg_upward_vcycle(
        &self,
        flight: &HipFlight,
        levels: &mut [ValidatedHipAmgLevel],
        level_omegas: &[(f32, f32)],
        coarse_x_pin: &PinnedHostBuffer,
        coarse_x_dev: &mut HipBuffer,
        fine_x_pin: &mut PinnedHostBuffer,
    ) -> Result<(), HipError> {
        // SAFETY: All device level buffers and pinned staging buffers live across `synchronize()`.
        unsafe {
            self.encode_amg_upward_vcycle(
                flight,
                levels,
                level_omegas,
                coarse_x_pin,
                coarse_x_dev,
                fine_x_pin,
            )?;
        }
        flight.synchronize()
    }
}

#[cfg(feature = "sparse")]
enum RestrictPlan {
    Scalar,
    Adaptive {
        agg_blocks: HipBuffer,
        num_blocks: usize,
    },
    Chunked {
        chunks: HipBuffer,
        coarse_chunk_ptr: HipBuffer,
        partials: HipBuffer,
        num_chunks: usize,
    },
}

/// Pre-validated, VRAM-resident AMG hierarchy level with CSR-Adaptive `wave32` schedules and
/// reusable device scratch vectors.
#[cfg(feature = "sparse")]
pub struct ValidatedHipAmgLevel {
    n_fine: usize,
    n_coarse: usize,
    num_row_blocks: usize,
    row_ptr: HipBuffer,
    col_idx: HipBuffer,
    values: HipBuffer,
    row_blocks: HipBuffer,
    inv_diag: HipBuffer,
    agg_of: HipBuffer,
    agg_ptr: HipBuffer,
    agg_members: HipBuffer,
    restrict_plan: RestrictPlan,
    b_buf: HipBuffer,
    x_buf: HipBuffer,
    x_tmp: HipBuffer,
    r_buf: HipBuffer,
}

#[cfg(feature = "sparse")]
impl ValidatedHipAmgLevel {
    /// Fine-grid dimension.
    #[must_use]
    #[inline]
    pub fn n_fine(&self) -> usize {
        self.n_fine
    }

    /// Coarse-grid dimension.
    #[must_use]
    #[inline]
    pub fn n_coarse(&self) -> usize {
        self.n_coarse
    }

    /// Validate and upload all static CSR + aggregate structures and CSR-Adaptive `wave32`
    /// schedules for one AMG level into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::AllocationFailed`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        ctx: &HipContext,
        n_fine: usize,
        n_coarse: usize,
        row_ptr: &[u32],
        col_idx: &[u32],
        values: &[f32],
        inv_diag: &[f32],
        agg_of: &[u32],
        agg_ptr: &[u32],
        agg_members: &[u32],
    ) -> Result<Self, HipError> {
        validate_csr_u32(n_fine, row_ptr, col_idx, values.len())?;
        if inv_diag.len() != n_fine
            || agg_of.len() != n_fine
            || agg_ptr.len() != n_coarse + 1
            || agg_members.len() != n_fine
        {
            return Err(HipError::InvalidArgument {
                message: "invalid AMG level slice lengths".into(),
            });
        }
        let upload_u32 = |s: &[u32]| {
            if s.is_empty() {
                ctx.alloc_device::<u32>(1)
            } else {
                ctx.upload_device(s)
            }
        };
        let upload_f32 = |s: &[f32]| {
            if s.is_empty() {
                ctx.alloc_device::<f32>(1)
            } else {
                ctx.upload_device(s)
            }
        };

        let row_blocks_host = build_csr_adaptive_blocks(row_ptr);
        let num_row_blocks = row_blocks_host.len().saturating_sub(1);

        let max_agg_size = agg_ptr
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        let restrict_plan = if max_agg_size <= 32 {
            RestrictPlan::Scalar
        } else if max_agg_size <= 256 {
            let agg_blocks_host = build_csr_adaptive_blocks(agg_ptr);
            let num_blocks = agg_blocks_host.len().saturating_sub(1);
            RestrictPlan::Adaptive {
                agg_blocks: upload_u32(&agg_blocks_host)?,
                num_blocks,
            }
        } else {
            let mut chunks_host: Vec<RestrictChunk> = Vec::new();
            let mut coarse_chunk_ptr_host = Vec::with_capacity(n_coarse + 1);
            coarse_chunk_ptr_host.push(0u32);
            for w in agg_ptr.windows(2) {
                let mut pos = w[0];
                let end = w[1];
                while pos < end {
                    let next = (pos + RESTRICT_CHUNK_SIZE as u32).min(end);
                    chunks_host.push(RestrictChunk {
                        start: pos,
                        end: next,
                    });
                    pos = next;
                }
                coarse_chunk_ptr_host.push(chunks_host.len() as u32);
            }
            let num_chunks = chunks_host.len().max(1);
            let chunks = if chunks_host.is_empty() {
                ctx.alloc_device::<RestrictChunk>(1)?
            } else {
                ctx.upload_device(&chunks_host)?
            };
            RestrictPlan::Chunked {
                chunks,
                coarse_chunk_ptr: upload_u32(&coarse_chunk_ptr_host)?,
                partials: ctx.alloc_device::<f32>(num_chunks)?,
                num_chunks: chunks_host.len(),
            }
        };

        Ok(Self {
            n_fine,
            n_coarse,
            num_row_blocks,
            row_ptr: upload_u32(row_ptr)?,
            col_idx: upload_u32(col_idx)?,
            values: upload_f32(values)?,
            row_blocks: upload_u32(&row_blocks_host)?,
            inv_diag: upload_f32(inv_diag)?,
            agg_of: upload_u32(agg_of)?,
            agg_ptr: upload_u32(agg_ptr)?,
            agg_members: upload_u32(agg_members)?,
            restrict_plan,
            b_buf: ctx.alloc_device::<f32>(n_fine.max(1))?,
            x_buf: ctx.alloc_device::<f32>(n_fine.max(1))?,
            x_tmp: ctx.alloc_device::<f32>(n_fine.max(1))?,
            r_buf: ctx.alloc_device::<f32>(n_fine.max(1))?,
        })
    }
}

/// Pooled 3-stream (`h2d` / `compute` / `d2h`) triple-buffered synchronization ring reused across
/// solver calls to eliminate per-call `hipStreamCreate` and `hipEventCreate` overhead.
pub(crate) struct TripleStreamRing {
    pub(crate) h2d: HipFlight,
    pub(crate) compute: HipFlight,
    pub(crate) d2h: HipFlight,
    pub(crate) h2d_done: [HipEvent; 3],
    pub(crate) compute_start: [HipEvent; 3],
    pub(crate) compute_done: [HipEvent; 3],
    pub(crate) d2h_done: [HipEvent; 3],
}

impl TripleStreamRing {
    fn create(ctx: &HipContext) -> Result<Self, HipError> {
        Ok(Self {
            h2d: ctx.create_flight()?,
            compute: ctx.create_flight()?,
            d2h: ctx.create_flight()?,
            h2d_done: [
                ctx.create_event(false)?,
                ctx.create_event(false)?,
                ctx.create_event(false)?,
            ],
            compute_start: [
                ctx.create_event(true)?,
                ctx.create_event(true)?,
                ctx.create_event(true)?,
            ],
            compute_done: [
                ctx.create_event(true)?,
                ctx.create_event(true)?,
                ctx.create_event(true)?,
            ],
            d2h_done: [
                ctx.create_event(false)?,
                ctx.create_event(false)?,
                ctx.create_event(false)?,
            ],
        })
    }

    pub(crate) fn synchronize_all(&self) -> Result<(), HipError> {
        let r1 = self.h2d.synchronize();
        let r2 = self.compute.synchronize();
        let r3 = self.d2h.synchronize();
        r1?;
        r2?;
        r3
    }
}

/// RAII handle returning a [`TripleStreamRing`] to the process-wide pool on drop (after
/// synchronizing all streams if still armed by an early error/unwind).
pub(crate) struct PooledTripleStreams {
    ring: Option<TripleStreamRing>,
    device_id: i32,
    needs_sync_on_drop: bool,
}

static TRIPLE_STREAM_POOL: OnceLock<Mutex<Vec<TripleStreamRing>>> = OnceLock::new();

impl PooledTripleStreams {
    pub(crate) fn checkout(ctx: &HipContext) -> Result<Self, HipError> {
        let device_id = ctx.device_id();
        let pool = TRIPLE_STREAM_POOL.get_or_init(|| Mutex::new(Vec::new()));
        let reused = if let Ok(mut guard) = pool.lock() {
            guard
                .iter()
                .position(|r| r.compute.device_id() == device_id)
                .map(|idx| guard.swap_remove(idx))
        } else {
            None
        };
        let ring = match reused {
            Some(r) => r,
            None => TripleStreamRing::create(ctx)?,
        };
        Ok(Self {
            ring: Some(ring),
            device_id,
            needs_sync_on_drop: true,
        })
    }

    #[inline]
    pub(crate) fn ring(&self) -> &TripleStreamRing {
        self.ring.as_ref().expect("active PooledTripleStreams")
    }

    #[inline]
    pub(crate) fn mark_clean(&mut self) {
        self.needs_sync_on_drop = false;
    }
}

impl Drop for PooledTripleStreams {
    fn drop(&mut self) {
        if let Some(ring) = self.ring.take() {
            if self.needs_sync_on_drop {
                let _ = ring.synchronize_all();
            }
            if let Some(pool) = TRIPLE_STREAM_POOL.get()
                && let Ok(mut guard) = pool.lock()
                && guard.len() < 4
                && ring.compute.device_id() == self.device_id
            {
                guard.push(ring);
            }
        }
    }
}

/// Pooled single [`HipFlight`] handle returned to a process-wide pool on drop.
pub(crate) struct PooledFlight {
    flight: Option<HipFlight>,
    device_id: i32,
    needs_sync_on_drop: bool,
}

static FLIGHT_POOL: OnceLock<Mutex<Vec<HipFlight>>> = OnceLock::new();

impl PooledFlight {
    pub(crate) fn checkout(ctx: &HipContext) -> Result<Self, HipError> {
        let device_id = ctx.device_id();
        let pool = FLIGHT_POOL.get_or_init(|| Mutex::new(Vec::new()));
        let reused = if let Ok(mut guard) = pool.lock() {
            guard
                .iter()
                .position(|f| f.device_id() == device_id)
                .map(|idx| guard.swap_remove(idx))
        } else {
            None
        };
        let flight = match reused {
            Some(f) => f,
            None => ctx.create_flight()?,
        };
        Ok(Self {
            flight: Some(flight),
            device_id,
            needs_sync_on_drop: true,
        })
    }

    #[inline]
    pub(crate) fn flight(&self) -> &HipFlight {
        self.flight.as_ref().expect("active PooledFlight")
    }

    #[inline]
    pub(crate) fn mark_clean(&mut self) {
        self.needs_sync_on_drop = false;
    }
}

impl Drop for PooledFlight {
    fn drop(&mut self) {
        if let Some(flight) = self.flight.take() {
            if self.needs_sync_on_drop {
                let _ = flight.synchronize();
            }
            if let Some(pool) = FLIGHT_POOL.get()
                && let Ok(mut guard) = pool.lock()
                && guard.len() < 8
                && flight.device_id() == self.device_id
            {
                guard.push(flight);
            }
        }
    }
}

/// Process-wide reader-writer lock preventing ROCm 7.2's legacy-stream `hipMemset` inside
/// `ctx.alloc_device` / `ctx.upload_device` from colliding with concurrent `hipStreamBeginCapture`
/// calls on sibling threads.
static GRAPH_CAPTURE_LOCK: OnceLock<RwLock<()>> = OnceLock::new();

#[inline]
pub(crate) fn hip_alloc_guard() -> RwLockReadGuard<'static, ()> {
    GRAPH_CAPTURE_LOCK
        .get_or_init(|| RwLock::new(()))
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(crate) fn hip_graph_capture_guard() -> RwLockWriteGuard<'static, ()> {
    GRAPH_CAPTURE_LOCK
        .get_or_init(|| RwLock::new(()))
        .write()
        .unwrap_or_else(|e| e.into_inner())
}

/// Process-wide cached handle to [`HipArena::global`] so warm arena leases never re-query
/// `std::env::var("CAULDRUN_DISABLE_HIP")` (which allocates a UTF-16 buffer on Windows).
#[inline]
fn cached_global_arena() -> Option<&'static HipArena> {
    static CACHED_ARENA: OnceLock<Option<&'static HipArena>> = OnceLock::new();
    *CACHED_ARENA.get_or_init(HipArena::global)
}

/// Lease a device buffer from [`HipArena::global`] when `ctx` matches the global device,
/// ensuring 28 ns slab pooling with automatic return on drop and `0` host heap allocations.
#[inline]
pub(crate) fn lease_arena_device_bytes(
    ctx: &HipContext,
    bytes: usize,
) -> Result<HipBufferLease<'static>, HipError> {
    let _guard = hip_alloc_guard();
    let arena = cached_global_arena().ok_or(HipError::Unavailable)?;
    if arena.context().device_id() != ctx.device_id() {
        return Err(HipError::Unavailable);
    }
    arena.lease_device_bytes(bytes)
}

/// Lease a page-locked pinned host buffer from [`HipArena::global`] with `0` host heap allocations.
#[inline]
pub(crate) fn lease_arena_pinned_bytes(
    ctx: &HipContext,
    bytes: usize,
) -> Result<PinnedBufferLease<'static>, HipError> {
    let _guard = hip_alloc_guard();
    let arena = cached_global_arena().ok_or(HipError::Unavailable)?;
    if arena.context().device_id() != ctx.device_id() {
        return Err(HipError::Unavailable);
    }
    arena.lease_pinned_bytes(bytes)
}
