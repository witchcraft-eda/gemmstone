//! RDNA 4 (`gfx12`) hardware `FP16`/`BF16` WMMA (`16x16x16`) matrix multiplication and
//! 3-precision GMRES-IR (`HipWmmaGmresIr`: `FP16`/`BF16` WMMA blocked LU trailing Schur updates
//! paired with `FP32` panel pivots and Zen 5 `FP64` Ruiz equilibration & right-preconditioned
//! GMRES-IR), certifying `O(n * eps_64)` componentwise backward error with CPU `FP64` fallback.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    Dim3, HipCompileOptions, HipContext, HipError, HipKernelArgs, HipPipeline, HipPod,
    hip_disabled_by_env,
};
use gemmstone_core::{Executor, MatrixView, MemBuffer, MemStack, SolveError, VectorView};
use gemmstone_dense::{
    ConjTrans, Equilibration, Lu, LuOptions, LuWorkspace, componentwise_backward_error,
};
use gemmstone_matrix::Mat;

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

// SAFETY: `WmmaGemmParams` is `#[repr(C)]` of `u32`/`f32` words with no padding.
unsafe impl HipPod for WmmaGemmParams {}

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
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
#endif

// Computes row-major C[m x n] = alpha * (A[m x k] * B[k x n]) + beta * C[m x n]
// using RDNA 4 hardware `v_wmma_f32_16x16x16_f16` (one wave32 per 16x16 output tile) when
// targeting `gfx12*`, and a portable FP16-rounded LDS fallback on other AMD targets.
extern "C" __global__ void wmma_gemm_f16_f32(
    const float* a_mat,
    const float* b_mat,
    float* c_mat,
    WmmaGemmParams p)
{
    unsigned int tile_col = blockIdx.x * 16u;
    unsigned int tile_row = blockIdx.y * 16u;
    unsigned int lane = threadIdx.x; // 0..31 (one wave32)

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    float8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
    unsigned int k_sub = half_wave * 8u;

    for (unsigned int kk = 0u; kk < p.k; kk += 16u) {
        half8 frag_a;
        half8 frag_b;
        unsigned int r = tile_row + lane_mod;
        unsigned int c = tile_col + lane_mod;
        for (unsigned int i = 0u; i < 8u; ++i) {
            unsigned int k_idx = kk + k_sub + i;
            float va = (r < p.m && k_idx < p.k) ? a_mat[r * p.lda + k_idx] : 0.0f;
            float vb = (k_idx < p.k && c < p.n) ? b_mat[k_idx * p.ldb + c] : 0.0f;
            frag_a[i] = (_Float16)va;
            frag_b[i] = (_Float16)vb;
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(frag_a, frag_b, acc);
    }

    unsigned int out_col = tile_col + lane_mod;
    unsigned int out_row_base = tile_row + half_wave * 8u;
    if (out_col < p.n) {
        for (unsigned int i = 0u; i < 8u; ++i) {
            unsigned int out_row = out_row_base + i;
            if (out_row < p.m) {
                unsigned int idx = out_row * p.ldc + out_col;
                float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                c_mat[idx] = fmaf(p.alpha, acc[i], prev);
            }
        }
    }
#else
    unsigned int out_col = tile_col + (lane & 15u);
    unsigned int out_row_base = tile_row + (lane >> 4) * 8u;
    for (unsigned int i = 0u; i < 8u; ++i) {
        unsigned int r = out_row_base + i;
        if (r < p.m && out_col < p.n) {
            float acc = 0.0f;
            for (unsigned int kk = 0u; kk < p.k; ++kk) {
                float va = (float)((_Float16)a_mat[r * p.lda + kk]);
                float vb = (float)((_Float16)b_mat[kk * p.ldb + out_col]);
                acc = fmaf(va, vb, acc);
            }
            unsigned int idx = r * p.ldc + out_col;
            float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
            c_mat[idx] = fmaf(p.alpha, acc, prev);
        }
    }
#endif
}

// Same as above using RDNA 4 hardware `v_wmma_f32_16x16x16_bf16`.
extern "C" __global__ void wmma_gemm_bf16_f32(
    const float* a_mat,
    const float* b_mat,
    float* c_mat,
    WmmaGemmParams p)
{
    unsigned int tile_col = blockIdx.x * 16u;
    unsigned int tile_row = blockIdx.y * 16u;
    unsigned int lane = threadIdx.x;

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    float8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int lane_mod = lane & 15u;
    unsigned int half_wave = lane >> 4;
    unsigned int k_sub = half_wave * 8u;

    for (unsigned int kk = 0u; kk < p.k; kk += 16u) {
        short8 frag_a;
        short8 frag_b;
        unsigned int r = tile_row + lane_mod;
        unsigned int c = tile_col + lane_mod;
        for (unsigned int i = 0u; i < 8u; ++i) {
            unsigned int k_idx = kk + k_sub + i;
            float va = (r < p.m && k_idx < p.k) ? a_mat[r * p.lda + k_idx] : 0.0f;
            float vb = (k_idx < p.k && c < p.n) ? b_mat[k_idx * p.ldb + c] : 0.0f;
            frag_a[i] = f32_to_bf16_rne(va);
            frag_b[i] = f32_to_bf16_rne(vb);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(frag_a, frag_b, acc);
    }

    unsigned int out_col = tile_col + lane_mod;
    unsigned int out_row_base = tile_row + half_wave * 8u;
    if (out_col < p.n) {
        for (unsigned int i = 0u; i < 8u; ++i) {
            unsigned int out_row = out_row_base + i;
            if (out_row < p.m) {
                unsigned int idx = out_row * p.ldc + out_col;
                float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
                c_mat[idx] = fmaf(p.alpha, acc[i], prev);
            }
        }
    }
#else
    unsigned int out_col = tile_col + (lane & 15u);
    unsigned int out_row_base = tile_row + (lane >> 4) * 8u;
    for (unsigned int i = 0u; i < 8u; ++i) {
        unsigned int r = out_row_base + i;
        if (r < p.m && out_col < p.n) {
            float acc = 0.0f;
            for (unsigned int kk = 0u; kk < p.k; ++kk) {
                float va = bf16_to_f32(f32_to_bf16_rne(a_mat[r * p.lda + kk]));
                float vb = bf16_to_f32(f32_to_bf16_rne(b_mat[kk * p.ldb + out_col]));
                acc = fmaf(va, vb, acc);
            }
            unsigned int idx = r * p.ldc + out_col;
            float prev = (p.beta == 0.0f) ? 0.0f : (p.beta * c_mat[idx]);
            c_mat[idx] = fmaf(p.alpha, acc, prev);
        }
    }
#endif
}
"#;

struct WmmaPipelines {
    gemm_f16: Arc<HipPipeline>,
    gemm_bf16: Arc<HipPipeline>,
}

static WMMA_PIPES: OnceLock<Result<WmmaPipelines, HipError>> = OnceLock::new();

fn wmma_pipelines(ctx: &HipContext) -> Result<&'static WmmaPipelines, HipError> {
    let res = WMMA_PIPES.get_or_init(|| {
        let mut it = ctx
            .compile_module_kernels(
                "gemmstone_hip_wmma_gemm_v1",
                WMMA_GEMM_HIP,
                &["wmma_gemm_f16_f32", "wmma_gemm_bf16_f32"],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        Ok(WmmaPipelines {
            gemm_f16: it.next().expect("wmma_gemm_f16_f32"),
            gemm_bf16: it.next().expect("wmma_gemm_bf16_f32"),
        })
    });
    res.as_ref().map_err(Clone::clone)
}

/// Direct RDNA 4 (`gfx12`) `FP16`/`BF16` WMMA `C = alpha * A * B + beta * C` (`FP32` accumulate)
/// helper for row-major matrices.
pub struct HipWmmaGemm;

impl HipWmmaGemm {
    /// Execute row-major `C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]` using
    /// AMD RDNA 4 hardware WMMA (`FP16` or `BF16` inputs, `FP32` accumulator).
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

        let flight = ctx.create_flight()?;
        let dev_a = ctx.upload_device(a)?;
        let dev_b = ctx.upload_device(b)?;
        let mut dev_c = ctx.upload_device(c)?;
        let mut pin_c = ctx.alloc_pinned::<f32>(c.len())?;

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
        let gx = (n as u32).div_ceil(16);
        let gy = (m as u32).div_ceil(16);

        flight.record_start()?;
        // SAFETY: All buffers cover exact `(m, n, k)` row-major layouts and live until synchronize.
        unsafe {
            flight.launch(pipe, Dim3::new_2d(gx, gy), Dim3::new_1d(32), 0, &args)?;
            flight.download_async(&dev_c, &mut pin_c, std::mem::size_of_val(c))?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let ms = flight.elapsed_ms().ok();
        c.copy_from_slice(pin_c.as_slice::<f32>(c.len()));
        let _ = &mut dev_c;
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
    /// Panel block size for blocked LU (multiple of `16`, default `32`).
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
            block_size: 32,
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
/// Implements the 3-precision Carson–Higham GMRES-IR algorithm:
/// 1. Multi-pass Ruiz equilibration `A_hat = D_r^{-1} A D_c^{-1}` in `FP64` on Zen 5.
/// 2. Blocked partial-pivoted LU factorization using `FP32` skinny-panel pivots and AMD RDNA 4
///    hardware `FP16`/`BF16` WMMA (`16x16x16` -> `FP32` accumulate) trailing Schur updates
///    $A_{22} \leftarrow A_{22} - L_{21} U_{12}$ on the GPU.
/// 3. Working-precision (`FP64`) residuals + right-preconditioned GMRES-IR (`M^{-1} = U^{-1} L^{-1} P`)
///    certifying componentwise backward error $\le O(n \varepsilon_{64})$ (`<= 64 * n * f64::EPSILON`),
///    with transparent fallback to Zen 5 `FP64` [`Lu`] if HIP is disabled (`CAULDRUN_DISABLE_HIP=1`)
///    or $\kappa(A)$ exceeds the low-precision GMRES-IR envelope.
pub struct HipWmmaGmresIr;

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
        let berr =
            componentwise_backward_error(a, VectorView::from_slice(b), VectorView::from_slice(&x))?;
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
        // 1. Multi-pass FP64 Ruiz equilibration: A_hat = D_r^{-1} A D_c^{-1} in [-1, 1] for FP16/BF16!
        let mut a_hat = Mat::from_fn(n, n, |r, c| a[(r, c)]);
        let mut row_scales = vec![1.0_f64; n];
        let mut col_scales = vec![1.0_f64; n];
        if Equilibration::compute_and_apply_tracked_into(
            a_hat.view_mut(),
            &mut row_scales,
            &mut col_scales,
            options.ruiz_sweeps.max(1),
        )
        .is_err()
        {
            return Ok(None);
        }
        let mut b_hat = b.to_vec();
        for (i, bi) in b_hat.iter_mut().enumerate() {
            *bi /= row_scales[i];
        }

        // Convert equilibrated A_hat to row-major f32 for blocked WMMA LU factorization.
        let mut lu32 = vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                lu32[r * n + c] = a_hat[(r, c)] as f32;
            }
        }
        let mut piv: Vec<usize> = (0..n).collect();
        let nb = options.block_size.max(16).next_multiple_of(16).min(64);
        let pipe = match options.wmma_precision {
            HipWmmaPrecision::Fp16 => &pipes.gemm_f16,
            HipWmmaPrecision::Bf16 => &pipes.gemm_bf16,
        };
        let flight = ctx.create_flight()?;
        let mut used_wmma = false;

        // Reusable GPU buffers for trailing Schur updates `A22 -= L21 * U12` via WMMA.
        let mut dev_l = ctx.alloc_device::<f32>((n * nb).max(1))?;
        let mut dev_u = ctx.alloc_device::<f32>((nb * n).max(1))?;
        let mut dev_c = ctx.alloc_device::<f32>((n * n).max(1))?;
        let mut pin_l = ctx.alloc_pinned::<f32>((n * nb).max(1))?;
        let mut pin_u = ctx.alloc_pinned::<f32>((nb * n).max(1))?;
        let mut pin_c = ctx.alloc_pinned::<f32>((n * n).max(1))?;

        // 2. Blocked LU: skinny FP32 panel factorization + GPU RDNA 4 WMMA trailing Schur updates.
        let mut k0 = 0usize;
        while k0 < n {
            let kb = nb.min(n - k0);
            let k1 = k0 + kb;

            // Factor skinny panel columns k0..k1 with partial pivoting across rows k0..n.
            for k in k0..k1 {
                let mut p_row = k;
                let mut max_v = lu32[k * n + k].abs();
                for r in (k + 1)..n {
                    let v = lu32[r * n + k].abs();
                    if v > max_v {
                        max_v = v;
                        p_row = r;
                    }
                }
                if !max_v.is_finite() || max_v < 1e-12 {
                    return Ok(None);
                }
                if p_row != k {
                    for c in 0..n {
                        lu32.swap(k * n + c, p_row * n + c);
                    }
                    piv.swap(k, p_row);
                }
                let inv_p = 1.0_f32 / lu32[k * n + k];
                for r in (k + 1)..n {
                    let mult = lu32[r * n + k] * inv_p;
                    lu32[r * n + k] = mult;
                    for c in (k + 1)..k1 {
                        let ukc = lu32[k * n + c];
                        lu32[r * n + c] = (-mult).mul_add(ukc, lu32[r * n + c]);
                    }
                }
            }

            if k1 < n {
                let rem = n - k1;
                // Upper panel solve: L11 * U12 = A12 (rows k0..k1, cols k1..n)
                for r in (k0 + 1)..k1 {
                    for c in k1..n {
                        let mut s = lu32[r * n + c];
                        for j in k0..r {
                            s = (-lu32[r * n + j]).mul_add(lu32[j * n + c], s);
                        }
                        lu32[r * n + c] = s;
                    }
                }

                // Trailing Schur-complement update: A22[rem x rem] -= L21[rem x kb] * U12[kb x rem]
                // executed on RDNA 4 hardware WMMA (FP16/BF16 -> FP32 accumulate)!
                {
                    let l_slice = pin_l.as_mut_slice::<f32>(rem * kb);
                    for i in 0..rem {
                        l_slice[i * kb..(i + 1) * kb]
                            .copy_from_slice(&lu32[(k1 + i) * n + k0..(k1 + i) * n + k1]);
                    }
                    let u_slice = pin_u.as_mut_slice::<f32>(kb * rem);
                    for j in 0..kb {
                        u_slice[j * rem..(j + 1) * rem]
                            .copy_from_slice(&lu32[(k0 + j) * n + k1..(k0 + j) * n + n]);
                    }
                    let c_slice = pin_c.as_mut_slice::<f32>(rem * rem);
                    for i in 0..rem {
                        c_slice[i * rem..(i + 1) * rem]
                            .copy_from_slice(&lu32[(k1 + i) * n + k1..(k1 + i) * n + n]);
                    }
                }

                let params = WmmaGemmParams {
                    m: rem as u32,
                    n: rem as u32,
                    k: kb as u32,
                    lda: kb as u32,
                    ldb: rem as u32,
                    ldc: rem as u32,
                    alpha: -1.0,
                    beta: 1.0,
                };
                let mut args = HipKernelArgs::with_capacity(4);
                args.push_buffer(&dev_l)
                    .push_buffer(&dev_u)
                    .push_buffer(&dev_c)
                    .push_pod(&params);
                let gx = (rem as u32).div_ceil(16);
                let gy = (rem as u32).div_ceil(16);

                // SAFETY: All pinned & VRAM buffers hold at least `(rem*kb, kb*rem, rem*rem)` f32s
                // and remain alive until `flight.synchronize()`.
                unsafe {
                    flight.upload_async(&pin_l, &mut dev_l, rem * kb * 4)?;
                    flight.upload_async(&pin_u, &mut dev_u, kb * rem * 4)?;
                    flight.upload_async(&pin_c, &mut dev_c, rem * rem * 4)?;
                    flight.launch(pipe, Dim3::new_2d(gx, gy), Dim3::new_1d(32), 0, &args)?;
                    flight.download_async(&dev_c, &mut pin_c, rem * rem * 4)?;
                }
                flight.synchronize()?;
                used_wmma = true;

                let c_out = pin_c.as_slice::<f32>(rem * rem);
                for i in 0..rem {
                    lu32[(k1 + i) * n + k1..(k1 + i) * n + n]
                        .copy_from_slice(&c_out[i * rem..(i + 1) * rem]);
                }
            }
            k0 = k1;
        }

        // Helper: apply low-precision LU preconditioner `y = U^{-1} L^{-1} P r` in FP64 arithmetic.
        let apply_precond = |rhs: &[f64], out: &mut [f64]| -> bool {
            for i in 0..n {
                out[i] = rhs[piv[i]];
            }
            for r in 1..n {
                let mut s = out[r];
                let row = &lu32[r * n..(r + 1) * n];
                for c in 0..r {
                    s = (-f64::from(row[c])).mul_add(out[c], s);
                }
                out[r] = s;
            }
            for k in (0..n).rev() {
                let mut s = out[k];
                let row = &lu32[k * n..(k + 1) * n];
                for c in (k + 1)..n {
                    s = (-f64::from(row[c])).mul_add(out[c], s);
                }
                let d = f64::from(row[k]);
                if !d.is_finite() || d == 0.0 {
                    return false;
                }
                out[k] = s / d;
            }
            out.iter().all(|v| v.is_finite())
        };

        // Helper: compute unscaled solution `x = D_c^{-1} * x_hat` and exact FP64 backward error.
        let unscale_and_berr = |x_hat: &[f64], x_out: &mut [f64]| -> f64 {
            for i in 0..n {
                x_out[i] = x_hat[i] / col_scales[i];
            }
            componentwise_backward_error(
                a,
                VectorView::from_slice(b),
                VectorView::from_slice(x_out),
            )
            .unwrap_or(f64::INFINITY)
        };

        // Initial solve in equilibrated coordinates.
        let mut x_hat = vec![0.0_f64; n];
        if !apply_precond(&b_hat, &mut x_hat) {
            return Ok(None);
        }
        let mut x_unscaled = vec![0.0_f64; n];
        let mut berr = unscale_and_berr(&x_hat, &mut x_unscaled);
        if berr <= target_tol {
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

        // 3a. Classical FP64 iterative refinement (fast path for moderate kappa).
        let mut r_hat = vec![0.0_f64; n];
        let mut dx_hat = vec![0.0_f64; n];
        let mut x_cand = vec![0.0_f64; n];
        let mut ir_iters = 0usize;
        for step in 0..options.max_ir_steps {
            for r in 0..n {
                let mut ax = 0.0_f64;
                for c in 0..n {
                    ax = a_hat[(r, c)].mul_add(x_hat[c], ax);
                }
                r_hat[r] = b_hat[r] - ax;
            }
            if !apply_precond(&r_hat, &mut dx_hat) {
                break;
            }
            for i in 0..n {
                x_cand[i] = x_hat[i] + dx_hat[i];
            }
            let cand_berr = unscale_and_berr(&x_cand, &mut x_unscaled);
            ir_iters = step + 1;
            if cand_berr < berr {
                x_hat.copy_from_slice(&x_cand);
                berr = cand_berr;
                if berr <= target_tol {
                    let _ = unscale_and_berr(&x_hat, &mut x_unscaled);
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
            // Exact FP64 residual r_hat = b_hat - A_hat * x_hat
            let mut r_norm2 = 0.0_f64;
            for r in 0..n {
                let mut ax = 0.0_f64;
                for c in 0..n {
                    ax = a_hat[(r, c)].mul_add(x_hat[c], ax);
                }
                r_hat[r] = b_hat[r] - ax;
                r_norm2 += r_hat[r] * r_hat[r];
            }
            let beta = r_norm2.sqrt();
            if beta == 0.0 || !beta.is_finite() {
                break;
            }

            // Orthonormal Arnoldi basis V[0..=m_sub] and preconditioned Z[0..m_sub], Hessenberg H.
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
                if !apply_precond(&v_basis[j], &mut zj) {
                    return Ok(None);
                }
                let mut w = vec![0.0_f64; n];
                for r in 0..n {
                    let mut s = 0.0_f64;
                    for c in 0..n {
                        s = a_hat[(r, c)].mul_add(zj[c], s);
                    }
                    w[r] = s;
                }
                // Twice-reorthogonalized Modified Gram-Schmidt in FP64
                for _pass in 0..2 {
                    for i in 0..=j {
                        let dot: f64 = w.iter().zip(&v_basis[i]).map(|(&a, &b)| a * b).sum();
                        h[i * m_sub + j] += dot;
                        for (wi, &vi) in w.iter_mut().zip(&v_basis[i]) {
                            *wi -= dot * vi;
                        }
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

                // Apply previous Givens rotations to column j of H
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

            // Back-solve upper triangular H[0..k_done, 0..k_done] y = g[0..k_done]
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
            for i in 0..n {
                let mut upd = 0.0_f64;
                for j in 0..k_done {
                    upd = y[j].mul_add(z_basis[j][i], upd);
                }
                x_cand[i] = x_hat[i] + upd;
            }
            let cand_berr = unscale_and_berr(&x_cand, &mut x_unscaled);
            if cand_berr < berr {
                x_hat.copy_from_slice(&x_cand);
                berr = cand_berr;
                if berr <= target_tol {
                    let _ = unscale_and_berr(&x_hat, &mut x_unscaled);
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

        // Did not reach O(n * eps_64) in low-precision WMMA GMRES-IR -> escalate to FP64 direct LU.
        Ok(None)
    }
}
