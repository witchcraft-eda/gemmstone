//! Apple Silicon Metal INT8 (`i8 × i8 -> i32`), exact `simdgroup_half8x8 -> i32` batched
//! Ozaki-II `FP64` `DGEMM`, and `FP16` (`f16 × f16 -> f32`) tiled GEMM.
//!
//! - [`MetalOzakiGemm::gemm_i8_to_i32`] dispatches either direct integer tiled `i8 × i8 -> i32`
//!   or hardware Apple Silicon `simdgroup_half8x8 -> simdgroup_float8x8` exact `i8 × i8 -> i32`
//!   with 512-step exact integer flushes (`|sum| <= 2^23 < 2^24`).
//! - [`MetalOzakiGemm::gemm_f16_to_f32`] runs hardware `simdgroup_half8x8 -> f32` tiled GEMM.
//! - [`MetalOzakiGemm::dgemm_with_workspace`] runs Ozaki-II CRT `FP64` `DGEMM` across all `S`
//!   pairwise-coprime moduli in a **single 3D-batched Metal compute dispatch** over Unified Memory
//!   with 106-bit double-double CRT recombination, transparently falling back to CPU
//!   [`ozaki_dgemm_with_workspace`] when Metal is unavailable (`CAULDRUN_DISABLE_METAL=1`) or when
//!   [`gemmstone_kernels::OzakiGuard`] selects `NativeFp64` / `OzakiI`.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MetalError,
    MetalPipeline, MetalPod, MtlSize, SharedMetalBuffer,
};
use gemmstone_core::{Accum, Executor, MatrixView, MatrixViewMut, SolveError, check_shape};
use gemmstone_kernels::ozaki::{
    MAX_OZAKI_MODULI, MIN_OZAKI_MODULI, OzakiCrtPlan, OzakiDecision, OzakiFallbackReason,
    OzakiMode, OzakiOptions, OzakiReport, OzakiWorkspace, log2_modulus_product,
    ozaki_dgemm_with_workspace, scale_pow2,
};

const OZAKI_GEMM_MSL: &str = include_str!("../shaders/ozaki_gemm.metal");

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MetalInt8GemmParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    a_batch_stride: u32,
    b_batch_stride: u32,
    c_batch_stride: u32,
    batch_count: u32,
    accum: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MetalFp16GemmParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    alpha: f32,
    beta: f32,
}

const _: () = {
    assert!(std::mem::size_of::<MetalInt8GemmParams>() == 48);
    assert!(std::mem::size_of::<MetalFp16GemmParams>() == 32);
};

// SAFETY: Both structs are `#[repr(C)]` of `u32`/`f32` words with zero padding gaps.
unsafe impl MetalPod for MetalInt8GemmParams {}
unsafe impl MetalPod for MetalFp16GemmParams {}

/// Kernel implementation used by [`MetalOzakiGemm::gemm_i8_to_i32`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalInt8Kernel {
    /// Hardware Apple Silicon `simdgroup_half8x8 -> simdgroup_float8x8` exact `i8 × i8 -> i32`
    /// with 512-step exact integer flushes (`|sum| <= 2^23 < 2^24`).
    #[default]
    SimdgroupHalfExact,
    /// Direct integer threadgroup-tiled `i8 × i8 -> i32` (`32 × 32` tile, `16 × 16` threads).
    IntegerTiled,
}

/// Execution summary returned by [`MetalOzakiGemm::dgemm_with_workspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalOzakiReport {
    /// Underlying Ozaki decision and modulus/slice counts.
    pub ozaki: OzakiReport,
    /// `true` when batched INT8 matrix products executed on Metal GPU.
    pub used_metal_gpu: bool,
}

struct MetalOzakiPipelines {
    gemm_i8_tiled: Arc<MetalPipeline>,
    gemm_i8_simdgroup: Arc<MetalPipeline>,
    gemm_f16: Arc<MetalPipeline>,
}

static OZAKI_PIPES: OnceLock<Result<MetalOzakiPipelines, MetalError>> = OnceLock::new();
static METAL_OZAKI_RT: OnceLock<Option<(&'static MetalContext, &'static MetalOzakiPipelines)>> =
    OnceLock::new();

#[inline]
fn ozaki_runtime() -> Option<(&'static MetalContext, &'static MetalOzakiPipelines)> {
    *METAL_OZAKI_RT.get_or_init(|| {
        let ctx = MetalContext::global()?;

        if !ctx.has_unified_memory() {
            return None;
        }

        let pipes = ozaki_pipelines(ctx).ok()?;
        Some((ctx, pipes))
    })
}

fn ozaki_pipelines(ctx: &MetalContext) -> Result<&'static MetalOzakiPipelines, MetalError> {
    let res = OZAKI_PIPES.get_or_init(|| {
        let mut src = String::with_capacity(OZAKI_GEMM_MSL.len() + 32);
        src.push_str("#include <metal_stdlib>\n");
        src.push_str(OZAKI_GEMM_MSL);

        let names: &[&str] = &[
            "metal_gemm_i8_i32",
            "metal_gemm_i8_simdgroup_i32",
            "metal_gemm_f16_f32",
        ];

        // Compile with `fast_math = false` so exact integer `half -> float -> int` accumulation
        // preserves IEEE-754 rounding without reassociation hazards.
        let mut pipes =
            ctx.compile_library_kernels_with_options("gemmstone_ozaki_msl", &src, names, false)?;

        let gemm_f16 = pipes.pop().ok_or_else(|| MetalError::CompileFailed {
            kernel: "metal_gemm_f16_f32".into(),
            message: "missing compiled pipeline".into(),
        })?;
        let gemm_i8_simdgroup = pipes.pop().ok_or_else(|| MetalError::CompileFailed {
            kernel: "metal_gemm_i8_simdgroup_i32".into(),
            message: "missing compiled pipeline".into(),
        })?;
        let gemm_i8_tiled = pipes.pop().ok_or_else(|| MetalError::CompileFailed {
            kernel: "metal_gemm_i8_i32".into(),
            message: "missing compiled pipeline".into(),
        })?;

        Ok(MetalOzakiPipelines {
            gemm_i8_tiled,
            gemm_i8_simdgroup,
            gemm_f16,
        })
    });

    res.as_ref().map_err(Clone::clone)
}

#[inline]
fn ensure_len<T: Copy>(buf: &mut Vec<T>, len: usize, fill: T) {
    if buf.len() < len {
        buf.resize(len, fill);
    }
}

#[inline]
fn f64_exp(x: f64) -> i32 {
    (((x.to_bits() >> 52) & 0x7FF) as i32) - 1023
}

/// Reusable Unified-Memory GPU + host workspace enabling zero Rust heap allocations on warm
/// [`MetalOzakiGemm::dgemm_with_workspace`] calls.
pub struct MetalOzakiWorkspace {
    crt_plan: Option<OzakiCrtPlan>,
    a_row_exp: Vec<i32>,
    a_row_norm: Vec<f64>,
    a_row_shift: Vec<i32>,
    b_col_exp: Vec<i32>,
    b_col_norm: Vec<f64>,
    b_col_shift: Vec<i32>,
    a_col_rel: Vec<f64>,
    b_row_rel: Vec<f64>,
    a_hi: Vec<i32>,
    a_lo: Vec<i32>,
    b_hi: Vec<i32>,
    b_lo: Vec<i32>,
    crt_acc: Vec<u128>,

    gpu_a: Option<SharedMetalBuffer>,
    gpu_b: Option<SharedMetalBuffer>,
    gpu_c: Option<SharedMetalBuffer>,
    gpu_a_cap: usize,
    gpu_b_cap: usize,
    gpu_c_cap: usize,

    cpu_ws: OzakiWorkspace,
}

impl Default for MetalOzakiWorkspace {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MetalOzakiWorkspace {
    /// Construct an empty workspace that sizes itself lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            crt_plan: None,
            a_row_exp: Vec::new(),
            a_row_norm: Vec::new(),
            a_row_shift: Vec::new(),
            b_col_exp: Vec::new(),
            b_col_norm: Vec::new(),
            b_col_shift: Vec::new(),
            a_col_rel: Vec::new(),
            b_row_rel: Vec::new(),
            a_hi: Vec::new(),
            a_lo: Vec::new(),
            b_hi: Vec::new(),
            b_lo: Vec::new(),
            crt_acc: Vec::new(),
            gpu_a: None,
            gpu_b: None,
            gpu_c: None,
            gpu_a_cap: 0,
            gpu_b_cap: 0,
            gpu_c_cap: 0,
            cpu_ws: OzakiWorkspace::new(),
        }
    }

    /// Pre-size host and Unified-Memory GPU buffers for `m × k × n` `DGEMM` with up to
    /// `max_moduli` CRT moduli (`14..=20`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if Metal buffer allocation fails on an active Metal context.
    pub fn reserve(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        max_moduli: usize,
    ) -> Result<(), MetalError> {
        let s = max_moduli.clamp(MIN_OZAKI_MODULI, MAX_OZAKI_MODULI);
        let mk = m.saturating_mul(k);
        let kn = k.saturating_mul(n);
        let mn = m.saturating_mul(n);

        ensure_len(&mut self.a_row_exp, m, 0);
        ensure_len(&mut self.a_row_norm, m, 0.0);
        ensure_len(&mut self.a_row_shift, m, 0);
        ensure_len(&mut self.b_col_exp, n, 0);
        ensure_len(&mut self.b_col_norm, n, 0.0);
        ensure_len(&mut self.b_col_shift, n, 0);
        ensure_len(&mut self.a_col_rel, k, 0.0);
        ensure_len(&mut self.b_row_rel, k, 0.0);
        ensure_len(&mut self.a_hi, mk, 0);
        ensure_len(&mut self.a_lo, mk, 0);
        ensure_len(&mut self.b_hi, kn, 0);
        ensure_len(&mut self.b_lo, kn, 0);
        ensure_len(&mut self.crt_acc, mn, 0);
        self.cpu_ws.reserve_dgemm(m, k, n, Executor::Seq);

        if let Some((ctx, _)) = ozaki_runtime() {
            self.ensure_gpu_buffers(
                ctx,
                s.saturating_mul(mk),
                s.saturating_mul(kn),
                s.saturating_mul(mn),
            )?;
        }

        Ok(())
    }

    fn ensure_gpu_buffers(
        &mut self,
        ctx: &MetalContext,
        need_a: usize,
        need_b: usize,
        need_c: usize,
    ) -> Result<(), MetalError> {
        if self.gpu_a.is_none() || self.gpu_a_cap < need_a {
            let cap = need_a.max(1);
            self.gpu_a = Some(ctx.alloc_shared::<i8>(cap)?);
            self.gpu_a_cap = cap;
        }

        if self.gpu_b.is_none() || self.gpu_b_cap < need_b {
            let cap = need_b.max(1);
            self.gpu_b = Some(ctx.alloc_shared::<i8>(cap)?);
            self.gpu_b_cap = cap;
        }

        if self.gpu_c.is_none() || self.gpu_c_cap < need_c {
            let cap = need_c.max(1);
            self.gpu_c = Some(ctx.alloc_shared::<i32>(cap)?);
            self.gpu_c_cap = cap;
        }

        Ok(())
    }

    fn ensure_crt_plan(&mut self, num_moduli: usize) {
        let rebuild = match &self.crt_plan {
            Some(p) => p.num_moduli() != num_moduli,
            None => true,
        };

        if rebuild {
            self.crt_plan = Some(OzakiCrtPlan::new(num_moduli));
        }
    }
}

/// Apple Silicon Metal INT8, FP16, and batched Ozaki-II CRT `FP64` `DGEMM` driver.
pub struct MetalOzakiGemm;

impl MetalOzakiGemm {
    /// Return `true` when Metal GPU with Unified Memory is active and Ozaki shaders compile.
    #[must_use]
    pub fn is_available() -> bool {
        ozaki_runtime().is_some()
    }

    /// Execute row-major signed `i8 × i8 -> i32` GEMM on Apple Silicon Metal GPU.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable (`CAULDRUN_DISABLE_METAL=1`),
    /// [`MetalError::InvalidArgument`] on dimension mismatches, or [`MetalError`] on GPU failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_i8_to_i32(
        m: usize,
        n: usize,
        k: usize,
        a: &[i8],
        b: &[i8],
        c: &mut [i32],
        accum: Accum,
        kernel: MetalInt8Kernel,
    ) -> Result<(), MetalError> {
        if a.len() != m * k || b.len() != k * n || c.len() != m * n {
            return Err(MetalError::InvalidArgument {
                message: "MetalOzakiGemm::gemm_i8_to_i32 slice length mismatch".into(),
            });
        }

        if m == 0 || n == 0 {
            return Ok(());
        }

        if k == 0 {
            if accum == Accum::Replace {
                c.fill(0);
            }

            return Ok(());
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let pipes = ozaki_pipelines(ctx)?;
        let mut a_buf = ctx.alloc_shared::<i8>(a.len())?;
        let mut b_buf = ctx.alloc_shared::<i8>(b.len())?;
        let mut c_buf = ctx.alloc_shared::<i32>(c.len())?;

        a_buf.as_mut_slice::<i8>(a.len()).copy_from_slice(a);
        b_buf.as_mut_slice::<i8>(b.len()).copy_from_slice(b);

        if accum == Accum::Add {
            c_buf.as_mut_slice::<i32>(c.len()).copy_from_slice(c);
        }

        let params = MetalInt8GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: k as u32,
            ldb: n as u32,
            ldc: n as u32,
            a_batch_stride: (m * k) as u32,
            b_batch_stride: (k * n) as u32,
            c_batch_stride: (m * n) as u32,
            batch_count: 1,
            accum: u32::from(accum == Accum::Add),
            _pad: 0,
        };

        let (pipeline, threadgroup) = match kernel {
            MetalInt8Kernel::SimdgroupHalfExact => (&pipes.gemm_i8_simdgroup, MtlSize::new_1d(128)),
            MetalInt8Kernel::IntegerTiled => (&pipes.gemm_i8_tiled, MtlSize::new_2d(16, 16)),
        };

        let buffers = [
            MetalBufferBinding::new(0, &a_buf),
            MetalBufferBinding::new(1, &b_buf),
            MetalBufferBinding::new(2, &c_buf),
        ];
        let bytes = [MetalBytesBinding::from_pod(3, &params)];
        let spec = MetalDispatchSpec {
            pipeline,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize {
                width: n.div_ceil(32),
                height: m.div_ceil(32),
                depth: 1,
            },
            threadgroup,
            memory_barrier: false,
        };

        // SAFETY: `a_buf` (`m*k`), `b_buf` (`k*n`), `c_buf` (`m*n`) match `params`, all shader
        // accesses are bounds-guarded, and `execute_batch` completes synchronously before readback.
        unsafe {
            ctx.execute_batch(&[spec])?;
        }

        c.copy_from_slice(c_buf.as_slice::<i32>(c.len()));

        Ok(())
    }

    /// Execute row-major hardware `FP16 × FP16 -> FP32` (`u16` IEEE binary16 bit patterns)
    /// `simdgroup_half8x8` tiled GEMM on Apple Silicon Metal GPU: `C = alpha * A * B + beta * C`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, [`MetalError::InvalidArgument`]
    /// on dimension mismatches, or [`MetalError`] on GPU execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_to_f32(
        m: usize,
        n: usize,
        k: usize,
        a_f16_bits: &[u16],
        b_f16_bits: &[u16],
        c: &mut [f32],
        alpha: f32,
        beta: f32,
    ) -> Result<(), MetalError> {
        if a_f16_bits.len() != m * k || b_f16_bits.len() != k * n || c.len() != m * n {
            return Err(MetalError::InvalidArgument {
                message: "MetalOzakiGemm::gemm_f16_to_f32 slice length mismatch".into(),
            });
        }

        if m == 0 || n == 0 {
            return Ok(());
        }

        if k == 0 {
            if beta == 0.0 {
                c.fill(0.0);
            } else {
                for v in c.iter_mut() {
                    *v *= beta;
                }
            }

            return Ok(());
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let pipes = ozaki_pipelines(ctx)?;
        let mut a_buf = ctx.alloc_shared::<u16>(a_f16_bits.len())?;
        let mut b_buf = ctx.alloc_shared::<u16>(b_f16_bits.len())?;
        let mut c_buf = ctx.alloc_shared::<f32>(c.len())?;

        a_buf
            .as_mut_slice::<u16>(a_f16_bits.len())
            .copy_from_slice(a_f16_bits);
        b_buf
            .as_mut_slice::<u16>(b_f16_bits.len())
            .copy_from_slice(b_f16_bits);

        if beta != 0.0 {
            c_buf.as_mut_slice::<f32>(c.len()).copy_from_slice(c);
        }

        let params = MetalFp16GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: k as u32,
            ldb: n as u32,
            ldc: n as u32,
            alpha,
            beta,
        };

        let buffers = [
            MetalBufferBinding::new(0, &a_buf),
            MetalBufferBinding::new(1, &b_buf),
            MetalBufferBinding::new(2, &c_buf),
        ];
        let bytes = [MetalBytesBinding::from_pod(3, &params)];
        let spec = MetalDispatchSpec {
            pipeline: &pipes.gemm_f16,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(n.div_ceil(32), m.div_ceil(32)),
            threadgroup: MtlSize::new_1d(128),
            memory_barrier: false,
        };

        // SAFETY: Buffers are sized for `(m, n, k)`, all accesses are bounds-guarded, and
        // `execute_batch` synchronizes before host readback.
        unsafe {
            ctx.execute_batch(&[spec])?;
        }

        c.copy_from_slice(c_buf.as_slice::<f32>(c.len()));

        Ok(())
    }

    /// Compute `FP64` `DGEMM` (`c = alpha * a * b` or `c += alpha * a * b`) via 3D-batched
    /// Apple Silicon Metal Ozaki-II CRT (`simdgroup_half8x8 -> i32`) over Unified Memory,
    /// transparently falling back to CPU [`ozaki_dgemm_with_workspace`] when Metal is disabled
    /// (`CAULDRUN_DISABLE_METAL=1`) or when `options` / [`gemmstone_kernels::OzakiGuard`]
    /// select `NativeFp64` or `OzakiI`.
    ///
    /// Warm repeated calls reusing `ws` perform **zero Rust heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on dimension mismatch or cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn dgemm_with_workspace(
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        mut c: MatrixViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        options: OzakiOptions,
        exec: Executor<'_>,
        ws: &mut MetalOzakiWorkspace,
    ) -> Result<MetalOzakiReport, SolveError> {
        exec.check_cancelled()?;

        let (m, k) = a.shape();
        let n = b.ncols();
        check_shape((k, n), b.shape())?;
        check_shape((m, n), c.shape())?;

        if m == 0 || n == 0 || k == 0 || alpha == 0.0 {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(MetalOzakiReport {
                ozaki,
                used_metal_gpu: false,
            });
        }

        // Check whether Metal GPU is active and Ozaki-II is selected (lock-free OnceLock lookup).
        let rt = if options.mode != OzakiMode::NativeFp64
            && options.mode != OzakiMode::OzakiI
            && k <= 65_536
        {
            ozaki_runtime()
        } else {
            None
        };

        let Some((ctx, pipes)) = rt else {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(MetalOzakiReport {
                ozaki,
                used_metal_gpu: false,
            });
        };

        if options.mode == OzakiMode::Auto {
            let flops = m.saturating_mul(n).saturating_mul(k).saturating_mul(2);

            if flops < options.guard.min_flop_threshold {
                let ozaki = ozaki_dgemm_with_workspace(
                    a,
                    b,
                    c,
                    accum,
                    alpha,
                    options,
                    exec,
                    &mut ws.cpu_ws,
                )?;
                return Ok(MetalOzakiReport {
                    ozaki,
                    used_metal_gpu: false,
                });
            }
        }

        let mk = m * k;
        let kn = k * n;
        let mn = m * n;

        ensure_len(&mut ws.a_row_exp, m, 0);
        ensure_len(&mut ws.a_row_norm, m, 0.0);
        ensure_len(&mut ws.a_row_shift, m, 0);
        ensure_len(&mut ws.b_col_exp, n, 0);
        ensure_len(&mut ws.b_col_norm, n, 0.0);
        ensure_len(&mut ws.b_col_shift, n, 0);
        ensure_len(&mut ws.a_col_rel, k, 0.0);
        ensure_len(&mut ws.b_row_rel, k, 0.0);

        // Zero-allocation $O(mk + kn)$ guard scan.
        let guard = &options.guard;

        if !alpha.is_finite() {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(MetalOzakiReport {
                ozaki,
                used_metal_gpu: false,
            });
        }

        let alpha_abs = alpha.abs();

        if alpha_abs < f64::MIN_POSITIVE
            || f64_exp(alpha_abs) < guard.min_exponent
            || f64_exp(alpha_abs) > guard.max_exponent
        {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(MetalOzakiReport {
                ozaki,
                used_metal_gpu: false,
            });
        }

        ws.a_col_rel[..k].fill(0.0);
        ws.b_row_rel[..k].fill(0.0);

        let mut max_a_rel = 0.0_f64;
        let mut max_b_rel = 0.0_f64;
        let mut max_a_exp = i32::MIN;
        let mut min_a_exp = i32::MAX;
        let mut any_a = false;

        for i in 0..m {
            let mut r_max = 0.0_f64;
            let mut r_min = f64::INFINITY;

            for p in 0..k {
                let v = a[(i, p)];

                if !v.is_finite() {
                    let ozaki = ozaki_dgemm_with_workspace(
                        a,
                        b,
                        c,
                        accum,
                        alpha,
                        options,
                        exec,
                        &mut ws.cpu_ws,
                    )?;
                    return Ok(MetalOzakiReport {
                        ozaki,
                        used_metal_gpu: false,
                    });
                }

                let av = v.abs();

                if av > 0.0 {
                    if av < f64::MIN_POSITIVE {
                        let ozaki = ozaki_dgemm_with_workspace(
                            a,
                            b,
                            c,
                            accum,
                            alpha,
                            options,
                            exec,
                            &mut ws.cpu_ws,
                        )?;
                        return Ok(MetalOzakiReport {
                            ozaki,
                            used_metal_gpu: false,
                        });
                    }

                    r_max = r_max.max(av);
                    r_min = r_min.min(av);
                }
            }

            if r_max == 0.0 {
                ws.a_row_exp[i] = 0;
                ws.a_row_norm[i] = 0.0;
                continue;
            }

            any_a = true;
            let e_max = f64_exp(r_max);
            let e_min = f64_exp(r_min);

            if e_max > guard.max_exponent
                || e_min < guard.min_exponent
                || e_max.saturating_sub(e_min) > guard.max_exponent_spread
            {
                let ozaki = ozaki_dgemm_with_workspace(
                    a,
                    b,
                    c,
                    accum,
                    alpha,
                    options,
                    exec,
                    &mut ws.cpu_ws,
                )?;
                return Ok(MetalOzakiReport {
                    ozaki,
                    used_metal_gpu: false,
                });
            }

            max_a_exp = max_a_exp.max(e_max);
            min_a_exp = min_a_exp.min(e_max);

            let e_ceil = e_max + 1;
            ws.a_row_exp[i] = e_ceil;
            let inv = scale_pow2(1.0, -e_ceil);
            let mut sq = 0.0_f64;

            for p in 0..k {
                let s = (a[(i, p)] * inv).abs();
                sq = s.mul_add(s, sq);

                if s > ws.a_col_rel[p] {
                    ws.a_col_rel[p] = s;
                }
            }

            let rn = sq.sqrt();
            ws.a_row_norm[i] = rn;
            max_a_rel = max_a_rel.max(rn);
        }

        let mut max_b_exp = i32::MIN;
        let mut min_b_exp = i32::MAX;
        let mut any_b = false;

        for j in 0..n {
            let mut c_max = 0.0_f64;
            let mut c_min = f64::INFINITY;

            for p in 0..k {
                let v = b[(p, j)];

                if !v.is_finite() {
                    let ozaki = ozaki_dgemm_with_workspace(
                        a,
                        b,
                        c,
                        accum,
                        alpha,
                        options,
                        exec,
                        &mut ws.cpu_ws,
                    )?;
                    return Ok(MetalOzakiReport {
                        ozaki,
                        used_metal_gpu: false,
                    });
                }

                let av = v.abs();

                if av > 0.0 {
                    if av < f64::MIN_POSITIVE {
                        let ozaki = ozaki_dgemm_with_workspace(
                            a,
                            b,
                            c,
                            accum,
                            alpha,
                            options,
                            exec,
                            &mut ws.cpu_ws,
                        )?;
                        return Ok(MetalOzakiReport {
                            ozaki,
                            used_metal_gpu: false,
                        });
                    }

                    c_max = c_max.max(av);
                    c_min = c_min.min(av);
                }
            }

            if c_max == 0.0 {
                ws.b_col_exp[j] = 0;
                ws.b_col_norm[j] = 0.0;
                continue;
            }

            any_b = true;
            let e_max = f64_exp(c_max);
            let e_min = f64_exp(c_min);

            if e_max > guard.max_exponent
                || e_min < guard.min_exponent
                || e_max.saturating_sub(e_min) > guard.max_exponent_spread
            {
                let ozaki = ozaki_dgemm_with_workspace(
                    a,
                    b,
                    c,
                    accum,
                    alpha,
                    options,
                    exec,
                    &mut ws.cpu_ws,
                )?;
                return Ok(MetalOzakiReport {
                    ozaki,
                    used_metal_gpu: false,
                });
            }

            max_b_exp = max_b_exp.max(e_max);
            min_b_exp = min_b_exp.min(e_max);

            let e_ceil = e_max + 1;
            ws.b_col_exp[j] = e_ceil;
            let inv = scale_pow2(1.0, -e_ceil);
            let mut sq = 0.0_f64;

            for p in 0..k {
                let s = (b[(p, j)] * inv).abs();
                sq = s.mul_add(s, sq);

                if s > ws.b_row_rel[p] {
                    ws.b_row_rel[p] = s;
                }
            }

            let cn = sq.sqrt();
            ws.b_col_norm[j] = cn;
            max_b_rel = max_b_rel.max(cn);
        }

        if any_a && any_b {
            let max_prod_exp = max_a_exp
                .saturating_add(max_b_exp)
                .abs()
                .max(min_a_exp.saturating_add(min_b_exp).abs());

            if max_prod_exp.saturating_add(f64_exp(alpha_abs).abs()) > guard.max_product_exponent {
                let ozaki = ozaki_dgemm_with_workspace(
                    a,
                    b,
                    c,
                    accum,
                    alpha,
                    options,
                    exec,
                    &mut ws.cpu_ws,
                )?;
                return Ok(MetalOzakiReport {
                    ozaki,
                    used_metal_gpu: false,
                });
            }

            let mut align = 0.0_f64;

            for p in 0..k {
                align = align.max(ws.a_col_rel[p] * ws.b_row_rel[p]);
            }

            if align < guard.min_k_alignment {
                let ozaki = ozaki_dgemm_with_workspace(
                    a,
                    b,
                    c,
                    accum,
                    alpha,
                    options,
                    exec,
                    &mut ws.cpu_ws,
                )?;
                return Ok(MetalOzakiReport {
                    ozaki,
                    used_metal_gpu: false,
                });
            }
        }

        let r_max = max_a_rel.max(max_b_rel).max(0.5);
        let needed_bits = 107.5 + 2.0 * r_max.log2();
        let chosen = if let Some(forced) = options.num_moduli {
            let clamped = forced.clamp(MIN_OZAKI_MODULI, MAX_OZAKI_MODULI);
            (log2_modulus_product(clamped) >= needed_bits).then_some(clamped)
        } else {
            (MIN_OZAKI_MODULI..=MAX_OZAKI_MODULI).find(|&s| log2_modulus_product(s) >= needed_bits)
        };

        let Some(num_moduli) = chosen else {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(MetalOzakiReport {
                ozaki,
                used_metal_gpu: false,
            });
        };

        // Ensure host & UMA GPU buffers have sufficient capacity (zero-alloc on warm calls).
        ensure_len(&mut ws.a_hi, mk, 0);
        ensure_len(&mut ws.a_lo, mk, 0);
        ensure_len(&mut ws.b_hi, kn, 0);
        ensure_len(&mut ws.b_lo, kn, 0);
        ensure_len(&mut ws.crt_acc, mn, 0);

        let total_a = num_moduli.saturating_mul(mk);
        let total_b = num_moduli.saturating_mul(kn);
        let total_c = num_moduli.saturating_mul(mn);

        if ws
            .ensure_gpu_buffers(ctx, total_a, total_b, total_c)
            .is_err()
        {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(MetalOzakiReport {
                ozaki,
                used_metal_gpu: false,
            });
        }

        ws.ensure_crt_plan(num_moduli);

        let Some(plan) = ws.crt_plan.as_ref() else {
            return Err(SolveError::OutOfRange);
        };

        let half_budget = 0.5 * (plan.log2_m() - 1.5);

        for i in 0..m {
            let rn = ws.a_row_norm[i];

            if rn == 0.0 {
                ws.a_row_shift[i] = 0;
                ws.a_hi[i * k..(i + 1) * k].fill(0);
                ws.a_lo[i * k..(i + 1) * k].fill(0);
                continue;
            }

            let e_ceil = ws.a_row_exp[i];
            let shift = ((half_budget - rn.log2()).floor() as i32 - e_ceil).min(61 - e_ceil);
            ws.a_row_shift[i] = shift;

            for p in 0..k {
                let q = scale_pow2(a[(i, p)], shift).round() as i64;
                ws.a_hi[i * k + p] = (q >> 31) as i32;
                ws.a_lo[i * k + p] = (q as u64 & 0x7FFF_FFFF) as i32;
            }
        }

        for j in 0..n {
            let cn = ws.b_col_norm[j];

            if cn == 0.0 {
                ws.b_col_shift[j] = 0;
                continue;
            }

            let f_ceil = ws.b_col_exp[j];
            ws.b_col_shift[j] =
                ((half_budget - cn.log2()).floor() as i32 - f_ceil).min(61 - f_ceil);
        }

        // Pack `B` in row-major (`k × n`) for coalesced GPU loads.
        for p in 0..k {
            let row_off = p * n;

            for j in 0..n {
                if ws.b_col_norm[j] == 0.0 {
                    ws.b_hi[row_off + j] = 0;
                    ws.b_lo[row_off + j] = 0;
                } else {
                    let q = scale_pow2(b[(p, j)], ws.b_col_shift[j]).round() as i64;
                    ws.b_hi[row_off + j] = (q >> 31) as i32;
                    ws.b_lo[row_off + j] = (q as u64 & 0x7FFF_FFFF) as i32;
                }
            }
        }

        // Fill all `num_moduli` INT8 slices directly into UMA `SharedMetalBuffer`s (zero copy!).
        {
            let Some(gpu_a) = ws.gpu_a.as_mut() else {
                return Err(SolveError::OutOfRange);
            };
            let Some(gpu_b) = ws.gpu_b.as_mut() else {
                return Err(SolveError::OutOfRange);
            };

            let a_gpu_slice = gpu_a.as_mut_slice::<i8>(total_a);
            let b_gpu_slice = gpu_b.as_mut_slice::<i8>(total_b);

            for s in 0..num_moduli {
                plan.reduce_split_slice(
                    s,
                    &ws.a_hi[..mk],
                    &ws.a_lo[..mk],
                    &mut a_gpu_slice[s * mk..(s + 1) * mk],
                );
                plan.reduce_split_slice(
                    s,
                    &ws.b_hi[..kn],
                    &ws.b_lo[..kn],
                    &mut b_gpu_slice[s * kn..(s + 1) * kn],
                );
            }
        }

        // Launch ALL `num_moduli` exact `simdgroup_half8x8 -> i32` GEMMs in ONE 3D Metal dispatch!
        let (Some(gpu_a), Some(gpu_b), Some(gpu_c)) =
            (ws.gpu_a.as_ref(), ws.gpu_b.as_ref(), ws.gpu_c.as_ref())
        else {
            return Err(SolveError::OutOfRange);
        };

        let params = MetalInt8GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: k as u32,
            ldb: n as u32,
            ldc: n as u32,
            a_batch_stride: mk as u32,
            b_batch_stride: kn as u32,
            c_batch_stride: mn as u32,
            batch_count: num_moduli as u32,
            accum: 0,
            _pad: 0,
        };

        let buffers = [
            MetalBufferBinding::new(0, gpu_a),
            MetalBufferBinding::new(1, gpu_b),
            MetalBufferBinding::new(2, gpu_c),
        ];
        let bytes = [MetalBytesBinding::from_pod(3, &params)];
        let spec = MetalDispatchSpec {
            pipeline: &pipes.gemm_i8_simdgroup,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize {
                width: n.div_ceil(32),
                height: m.div_ceil(32),
                depth: num_moduli,
            },
            threadgroup: MtlSize::new_1d(128),
            memory_barrier: false,
        };

        // SAFETY: `gpu_a`, `gpu_b`, `gpu_c` are sized for `num_moduli` batched matrices and
        // synchronized before reading `gpu_c` on CPU.
        unsafe {
            ctx.execute_batch(&[spec])
                .map_err(|e| SolveError::operator(e.to_string()))?;
        }

        // Zero-copy UMA 120-bit fixed-point CRT recombination.
        let c_gpu_slice = gpu_c.as_slice::<i32>(total_c);

        for s in 0..num_moduli {
            let slice_c = &c_gpu_slice[s * mn..(s + 1) * mn];
            plan.fold_modulus_slice(s, slice_c, &mut ws.crt_acc[..mn]);
        }

        let unit_alpha = alpha == 1.0;

        for i in 0..m {
            let row_off = i * n;
            let a_zero = ws.a_row_norm[i] == 0.0;
            let mu_i = ws.a_row_shift[i];

            for j in 0..n {
                let val = if a_zero || ws.b_col_norm[j] == 0.0 {
                    0.0
                } else {
                    let c_int = plan.finalize_fp120(ws.crt_acc[row_off + j]);
                    let exp = -(mu_i + ws.b_col_shift[j]);
                    let unscaled = if (-1022..=1023).contains(&exp) {
                        c_int * f64::from_bits(((exp + 1023) as u64) << 52)
                    } else {
                        scale_pow2(c_int, exp)
                    };

                    if unit_alpha {
                        unscaled
                    } else {
                        alpha * unscaled
                    }
                };

                match accum {
                    Accum::Replace => c[(i, j)] = val,
                    Accum::Add => c[(i, j)] += val,
                }
            }
        }

        let decision = OzakiDecision::OzakiII { num_moduli };
        let _ = OzakiFallbackReason::ForcedNative;

        Ok(MetalOzakiReport {
            ozaki: OzakiReport {
                decision,
                num_moduli_used: num_moduli,
                num_slices_a: 0,
                num_slices_b: 0,
            },
            used_metal_gpu: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_ozaki_shaders_compile_when_metal_enabled() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };

        ozaki_pipelines(ctx).expect("ozaki_gemm.metal must compile cleanly");
        assert!(MetalOzakiGemm::is_available());
    }
}
