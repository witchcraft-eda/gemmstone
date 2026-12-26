//! Runtime-compiled (`hiprtc`) SHA-256-cached AMD HIP compute kernels for CSR SpMV, fused
//! residual, vector `axpby`, tree-reduced dot products, symmetric Chebyshev/Jacobi smoothers,
//! and zero-atomic aggregation AMG restriction & prolongation.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

#[cfg(feature = "sparse")]
use cauldrun_hip::PinnedHostBuffer;
use cauldrun_hip::{
    Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight, HipFp64Preference,
    HipKernelArgs, HipPipeline, HipPod,
};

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

/// Uniform parameters for `csr_spmv_f32`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CsrSpmvParams {
    /// Number of matrix rows `n`.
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

/// Uniform parameters for `amg_first_smooth_f32` and `jacobi_chebyshev_smooth_f32`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SmoothParams {
    /// Number of rows `n`.
    pub n: u32,
    /// Damped-Jacobi / Chebyshev relaxation weight `omega`.
    pub omega: f32,
    /// Explicit padding word 0.
    pub _pad0: u32,
    /// Explicit padding word 1.
    pub _pad1: u32,
}

// SAFETY: All three parameter structs are `#[repr(C)]` of `u32`/`f32` fields with no padding gaps.
unsafe impl HipPod for CsrSpmvParams {}
unsafe impl HipPod for AxpbyParams {}
unsafe impl HipPod for SmoothParams {}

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

extern "C" __global__ void csr_spmv_f32(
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

extern "C" __global__ void csr_residual_f32(
    const unsigned int* row_ptr,
    const unsigned int* col_idx,
    const float* values,
    const float* x,
    const float* b,
    float* r_out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) { return; }
    unsigned int s = row_ptr[gid];
    unsigned int e = row_ptr[gid + 1u];
    float acc = 0.0f;
    for (unsigned int k = s; k < e; ++k) {
        acc = fmaf(values[k], x[col_idx[k]], acc);
    }
    r_out[gid] = b[gid] - acc;
}

extern "C" __global__ void vec_axpby_f32(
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

extern "C" __global__ void dot_reduce_f32(
    const float* a,
    const float* b,
    float* partials,
    unsigned int n)
{
    extern __shared__ float smem[];
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    smem[lid] = (gid < n) ? (a[gid] * b[gid]) : 0.0f;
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

extern "C" __global__ void amg_first_smooth_f32(
    const float* inv_diag,
    const float* b,
    float* x_out,
    SmoothParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    x_out[gid] = p.omega * inv_diag[gid] * b[gid];
}

extern "C" __global__ void jacobi_chebyshev_smooth_f32(
    const unsigned int* row_ptr,
    const unsigned int* col_idx,
    const float* values,
    const float* inv_diag,
    const float* b,
    const float* x_in,
    float* x_out,
    SmoothParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) { return; }
    unsigned int s = row_ptr[gid];
    unsigned int e = row_ptr[gid + 1u];
    float ax = 0.0f;
    for (unsigned int k = s; k < e; ++k) {
        ax = fmaf(values[k], x_in[col_idx[k]], ax);
    }
    float res = b[gid] - ax;
    x_out[gid] = fmaf(p.omega * inv_diag[gid], res, x_in[gid]);
}

extern "C" __global__ void amg_restrict_f32(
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

extern "C" __global__ void amg_prolong_add_f32(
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

/// `OnceLock`-cached HIP compute pipelines for CSR SpMV, vector ops, and AMG V-cycles.
pub struct HipCoreKernels {
    csr_spmv_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    csr_residual_f32: Arc<HipPipeline>,
    vec_axpby_f32: Arc<HipPipeline>,
    dot_reduce_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_first_smooth_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    jacobi_chebyshev_smooth_f32: Arc<HipPipeline>,
    #[cfg(feature = "sparse")]
    amg_restrict_f32: Arc<HipPipeline>,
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
                "csr_residual_f32",
                "vec_axpby_f32",
                "dot_reduce_f32",
                "amg_first_smooth_f32",
                "jacobi_chebyshev_smooth_f32",
                "amg_restrict_f32",
                "amg_prolong_add_f32",
            ];
            let mut it = ctx
                .compile_module_kernels(
                    "gemmstone_hip_core_v1",
                    CORE_KERNELS_HIP,
                    &names,
                    &HipCompileOptions::fast_math(),
                )?
                .into_iter();
            let csr_spmv_f32 = it.next().expect("csr_spmv_f32");
            let _csr_residual_f32 = it.next().expect("csr_residual_f32");
            let vec_axpby_f32 = it.next().expect("vec_axpby_f32");
            let dot_reduce_f32 = it.next().expect("dot_reduce_f32");
            let _amg_first_smooth_f32 = it.next().expect("amg_first_smooth_f32");
            let _jacobi_chebyshev_smooth_f32 = it.next().expect("jacobi_chebyshev_smooth_f32");
            let _amg_restrict_f32 = it.next().expect("amg_restrict_f32");
            let _amg_prolong_add_f32 = it.next().expect("amg_prolong_add_f32");
            Ok(Self {
                csr_spmv_f32,
                #[cfg(feature = "sparse")]
                csr_residual_f32: _csr_residual_f32,
                vec_axpby_f32,
                dot_reduce_f32,
                #[cfg(feature = "sparse")]
                amg_first_smooth_f32: _amg_first_smooth_f32,
                #[cfg(feature = "sparse")]
                jacobi_chebyshev_smooth_f32: _jacobi_chebyshev_smooth_f32,
                #[cfg(feature = "sparse")]
                amg_restrict_f32: _amg_restrict_f32,
                #[cfg(feature = "sparse")]
                amg_prolong_add_f32: _amg_prolong_add_f32,
            })
        });
        res.as_ref().map_err(Clone::clone)
    }

    /// Execute `y = alpha * A * x + beta * y` on pre-validated device CSR buffers using `flight`.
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

    /// Compute inner product `a^T b` in `f32` using LDS tree reduction + exact `f64` host sum.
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
        let partials_dev = ctx.alloc_device::<f32>(num_blocks)?;
        let mut partials_pin = ctx.alloc_pinned::<f32>(num_blocks)?;
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a)
            .push_buffer(b)
            .push_buffer(&partials_dev)
            .push_pod(&n_u32);
        let smem_bytes = blk * (size_of::<f32>() as u32);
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

    /// Encode the entire downward AMG V-cycle across `levels` into one `HipFlight` and download
    /// the coarsest restricted residual into `coarse_rhs_pin`.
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
        if levels.is_empty() || levels.len() != level_omegas.len() {
            return Err(HipError::InvalidArgument {
                message: "AMG downward V-cycle levels/omegas mismatch".into(),
            });
        }
        let n0 = levels[0].n_fine;
        let fine_bytes = n0 * size_of::<f32>();
        let coarse_n = levels.last().expect("non-empty").n_coarse;
        let coarse_bytes = coarse_n * size_of::<f32>();

        // SAFETY: All device level buffers and pinned staging buffers live across `synchronize()`.
        unsafe {
            flight.upload_async(fine_rhs_pin, &mut levels[0].b_buf, fine_bytes)?;

            for idx in 0..levels.len() {
                let (w0, w1) = level_omegas[idx];
                let n_f = levels[idx].n_fine as u32;
                let n_c = levels[idx].n_coarse as u32;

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

                // Pre-smooth step 2: x_buf = x_tmp + w1 * inv_diag * (b - A * x_tmp)
                let p1 = SmoothParams {
                    n: n_f,
                    omega: w1,
                    _pad0: 0,
                    _pad1: 0,
                };
                let mut a1 = HipKernelArgs::with_capacity(8);
                a1.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].inv_diag)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].x_tmp)
                    .push_buffer(&levels[idx].x_buf)
                    .push_pod(&p1);
                let blk_s = self
                    .jacobi_chebyshev_smooth_f32
                    .recommended_1d_block_size(levels[idx].n_fine);
                flight.launch(
                    &self.jacobi_chebyshev_smooth_f32,
                    Dim3::grid_1d_for(n_f, blk_s),
                    Dim3::new_1d(blk_s),
                    0,
                    &a1,
                )?;

                // Fused residual: r_buf = b_buf - A * x_buf
                let mut ar = HipKernelArgs::with_capacity(7);
                ar.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].x_buf)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].r_buf)
                    .push_pod(&n_f);
                let blk_r = self
                    .csr_residual_f32
                    .recommended_1d_block_size(levels[idx].n_fine);
                flight.launch(
                    &self.csr_residual_f32,
                    Dim3::grid_1d_for(n_f, blk_r),
                    Dim3::new_1d(blk_r),
                    0,
                    &ar,
                )?;

                // Zero-atomic restriction: r_coarse = R * r_buf -> next level's b_buf (or coarse_rhs_dev)
                let dst_b: &HipBuffer = if idx + 1 < levels.len() {
                    &levels[idx + 1].b_buf
                } else {
                    coarse_rhs_dev
                };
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

            flight.download_async(coarse_rhs_dev, coarse_rhs_pin, coarse_bytes)?;
        }
        flight.synchronize()
    }

    /// Upload CPU-solved `coarse_x_pin`, encode the entire symmetric upward AMG V-cycle across
    /// `levels` in reverse order into one `HipFlight`, and download the finest solution `fine_x_pin`.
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
        if levels.is_empty() || levels.len() != level_omegas.len() {
            return Err(HipError::InvalidArgument {
                message: "AMG upward V-cycle levels/omegas mismatch".into(),
            });
        }
        let n0 = levels[0].n_fine;
        let fine_bytes = n0 * size_of::<f32>();
        let coarse_n = levels.last().expect("non-empty").n_coarse;
        let coarse_bytes = coarse_n * size_of::<f32>();

        // SAFETY: All device level buffers and pinned staging buffers live across `synchronize()`.
        unsafe {
            flight.upload_async(coarse_x_pin, coarse_x_dev, coarse_bytes)?;

            for idx in (0..levels.len()).rev() {
                let (w0, w1) = level_omegas[idx];
                let n_f = levels[idx].n_fine as u32;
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

                // Reversed degree-2 Chebyshev post-smoothing (w1 then w0) for exact symmetry!
                let p1 = SmoothParams {
                    n: n_f,
                    omega: w1,
                    _pad0: 0,
                    _pad1: 0,
                };
                let mut a1 = HipKernelArgs::with_capacity(8);
                a1.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].inv_diag)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].x_buf)
                    .push_buffer(&levels[idx].x_tmp)
                    .push_pod(&p1);
                let blk_s = self
                    .jacobi_chebyshev_smooth_f32
                    .recommended_1d_block_size(levels[idx].n_fine);
                flight.launch(
                    &self.jacobi_chebyshev_smooth_f32,
                    Dim3::grid_1d_for(n_f, blk_s),
                    Dim3::new_1d(blk_s),
                    0,
                    &a1,
                )?;

                let p0 = SmoothParams {
                    n: n_f,
                    omega: w0,
                    _pad0: 0,
                    _pad1: 0,
                };
                let mut a0 = HipKernelArgs::with_capacity(8);
                a0.push_buffer(&levels[idx].row_ptr)
                    .push_buffer(&levels[idx].col_idx)
                    .push_buffer(&levels[idx].values)
                    .push_buffer(&levels[idx].inv_diag)
                    .push_buffer(&levels[idx].b_buf)
                    .push_buffer(&levels[idx].x_tmp)
                    .push_buffer(&levels[idx].x_buf)
                    .push_pod(&p0);
                flight.launch(
                    &self.jacobi_chebyshev_smooth_f32,
                    Dim3::grid_1d_for(n_f, blk_s),
                    Dim3::new_1d(blk_s),
                    0,
                    &a0,
                )?;
            }

            flight.download_async(&levels[0].x_buf, fine_x_pin, fine_bytes)?;
        }
        flight.synchronize()
    }
}

/// Pre-validated, VRAM-resident AMG hierarchy level with reusable device scratch vectors.
#[cfg(feature = "sparse")]
pub struct ValidatedHipAmgLevel {
    n_fine: usize,
    n_coarse: usize,
    row_ptr: HipBuffer,
    col_idx: HipBuffer,
    values: HipBuffer,
    inv_diag: HipBuffer,
    agg_of: HipBuffer,
    agg_ptr: HipBuffer,
    agg_members: HipBuffer,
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

    /// Validate and upload all static CSR + aggregate structures for one AMG level into VRAM.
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
        Ok(Self {
            n_fine,
            n_coarse,
            row_ptr: upload_u32(row_ptr)?,
            col_idx: upload_u32(col_idx)?,
            values: upload_f32(values)?,
            inv_diag: upload_f32(inv_diag)?,
            agg_of: upload_u32(agg_of)?,
            agg_ptr: upload_u32(agg_ptr)?,
            agg_members: upload_u32(agg_members)?,
            b_buf: ctx.alloc_device::<f32>(n_fine.max(1))?,
            x_buf: ctx.alloc_device::<f32>(n_fine.max(1))?,
            x_tmp: ctx.alloc_device::<f32>(n_fine.max(1))?,
            r_buf: ctx.alloc_device::<f32>(n_fine.max(1))?,
        })
    }
}
