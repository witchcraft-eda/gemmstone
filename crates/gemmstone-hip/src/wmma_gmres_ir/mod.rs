//! RDNA 4 (`gfx12`) hardware `FP16`/`BF16`/`FP8` (`E4M3FN`) WMMA (`16x16x16`) MALL-swizzled
//! LDS-double-buffered register-blocked matrix multiplication ([`HipWmmaGemm`]) and GPU-resident
//! 4-precision GMRES-IR ([`HipWmmaGmresIr`]: `FP8 -> FP16 -> FP32 -> FP64` cascade with WMMA
//! blocked LU trailing Schur updates in VRAM paired with `FP32` panel pivots and Zen 5 `FP64`
//! Ruiz equilibration & right-preconditioned GMRES-IR), certifying `O(n * eps_64)` componentwise
//! backward error with transparent CPU `FP64` fallback.
#![deny(unsafe_op_in_unsafe_fn)]

mod equilibration;
mod gemm;
mod gpu_lu;
mod refine;
mod shaders;
mod workspace;

#[cfg(test)]
mod tests;

#[cfg(doc)]
use cauldrun_hip::HipGraphExec;
use gemmstone_core::{Executor, MatrixView, MatrixViewMut, MemStack, SolveError};
#[cfg(doc)]
use gemmstone_dense::Lu;
use gemmstone_dense::{ConjTrans, LuOptions};

use refine::fast_componentwise_berr_f64;

pub use gemm::HipWmmaGemm;
pub use workspace::HipWmmaGmresIrWorkspace;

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
            let rt = gpu_lu::HipWmmaRuntime { ctx, pipes };

            if let Ok(Some(report)) =
                Self::try_wmma_gmres_ir_into(rt, a, b, x_out, ws, options, target_tol)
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
                    Self::try_wmma_gmres_ir_into(rt, a, b, x_out, ws, fp16_opts, target_tol)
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
}
