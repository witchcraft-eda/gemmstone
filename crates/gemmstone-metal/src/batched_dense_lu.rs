//! Unified-Memory Metal GPU engine for lockstep SoA batched dense `n × n` partial-pivoted
//! LU factorization and multi-RHS solves (`P A = L U`) in both `Fp32` and ~`48`-bit
//! `DoubleSingle` (`ds_float2`) precision, with transparent CPU fallback when Metal is
//! unavailable or disabled (`CAULDRUN_DISABLE_METAL=1`).
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use gemmstone_core::SolveError;

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MetalPod, MtlSize, SharedMetalArena, SharedMetalBuffer, ds_to_f64,
    f64_to_ds,
};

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

const _: () =
    assert!(std::mem::size_of::<BatchedDenseLuParams>() == 8 * std::mem::size_of::<u32>());
// SAFETY: `BatchedDenseLuParams` is `#[repr(C)]` composed solely of `u32`/`f32` words with explicit padding.
unsafe impl MetalPod for BatchedDenseLuParams {}

const MODE_FACTOR_AND_SOLVE: u32 = 0;
const MODE_FACTOR_ONLY: u32 = 1;
const MODE_SOLVE_ONLY: u32 = 2;

const BATCHED_DENSE_LU_MSL_FP32: &str = r#"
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
"#;

const BATCHED_DENSE_LU_MSL_DS_BODY: &str = r#"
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
"#;

struct BatchedDenseLuPipelines {
    f32_pipe: Arc<MetalPipeline>,
    ds_pipe: Arc<MetalPipeline>,
}

static BATCHED_DENSE_LU_PIPELINES: OnceLock<Result<BatchedDenseLuPipelines, String>> =
    OnceLock::new();

fn batched_dense_lu_pipelines(
    ctx: &MetalContext,
) -> Result<&'static BatchedDenseLuPipelines, MetalError> {
    let res = BATCHED_DENSE_LU_PIPELINES.get_or_init(|| {
        let mut f32_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_dense_lu_f32_v1",
                BATCHED_DENSE_LU_MSL_FP32,
                &["batched_dense_lu_f32"],
                false,
            )
            .map_err(|e| e.to_string())?;
        let ds_src = format!("{DS_FLOAT2_MSL_HEADER}\n{BATCHED_DENSE_LU_MSL_DS_BODY}");
        let mut ds_pipes = ctx
            .compile_library_kernels_with_options(
                "gemmstone_batched_dense_lu_ds_v1",
                &ds_src,
                &["batched_dense_lu_ds"],
                false,
            )
            .map_err(|e| e.to_string())?;
        Ok(BatchedDenseLuPipelines {
            f32_pipe: f32_pipes.pop().expect("f32 dense lu pipeline"),
            ds_pipe: ds_pipes.pop().expect("ds dense lu pipeline"),
        })
    });

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "batched_dense_lu".into(),
        message: msg.clone(),
    })
}

/// GPU numeric precision selected for [`MetalBatchedDenseLu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchedDensePrecision {
    /// IEEE-754 single precision (`f32`, ~`24`-bit mantissa, highest throughput).
    Fp32,
    /// Double-single (`float2(hi, lo)`, ~`48`-bit mantissa, `< 1e-12` relative accuracy vs `f64`).
    DoubleSingle,
}

/// Execution summary returned by [`MetalBatchedDenseLu`] batch solve methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedDenseLuReport {
    /// Number of batch lanes whose factorization and solve remained non-singular and finite.
    pub stable_lanes: usize,
    /// `true` if the batch executed on Metal GPU; `false` on CPU fallback.
    pub used_metal: bool,
    /// Precision requested for the batch.
    pub precision: BatchedDensePrecision,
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
