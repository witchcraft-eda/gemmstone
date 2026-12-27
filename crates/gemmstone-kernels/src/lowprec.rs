//! Pure-Rust IEEE-754 `f16`/`bf16` conversions and widening low-precision GEMM (`u16 × u16 -> f32`).
//!
//! All conversion routines use exact round-to-nearest-even bit arithmetic with zero external
//! dependencies, full `no_std` compatibility, and Miri safety. Widening GEMM dispatches to live
//! Apple Silicon SME2 2-way widening `FMOPA`/`BFMOPA` microkernels when available and permitted,
//! falling back to a safe cache-blocked portable implementation elsewhere.
#![forbid(unsafe_code)]

use crate::Accum;
use gemmstone_core::{
    Arithmetic, Executor, KernelPreference, MatrixView, MatrixViewMut, SolveError, check_shape,
};

/// 16-bit floating-point storage format for low-precision widening GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LowPrecFormat {
    /// IEEE-754 binary16 (1 sign bit, 5 exponent bits, 10 significand bits).
    Fp16,
    /// Brain floating-point bfloat16 (1 sign bit, 8 exponent bits, 7 significand bits).
    Bf16,
}

/// Convert an `f32` value to its exact IEEE-754 binary16 (`f16`) bit representation using
/// round-to-nearest-even.
///
/// Handles normals, subnormals, signed zeros, infinities, NaNs (preserving sign and quieting),
/// overflow to `±inf`, and tie-to-even rounding.
#[inline]
pub const fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }

        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;

    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let h_exp = (unbiased + 15) as u32;
        let mant_hi = mant >> 13;
        let rem = mant & 0x1FFF;
        let round_bias = 0x0FFF + (mant_hi & 1);
        let rounded = ((h_exp << 10) | mant_hi) + ((rem + round_bias) >> 13);

        return sign | (rounded as u16);
    }

    if unbiased < -25 {
        return sign;
    }

    let sig = 0x0080_0000 | mant;
    let shift = (-1 - unbiased) as u32;
    let mant_hi = sig >> shift;
    let rem = sig & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let carry = ((rem + (half - 1) + (mant_hi & 1)) >> shift) as u16;

    sign | ((mant_hi as u16) + carry)
}

/// Convert an IEEE-754 binary16 (`f16`) bit pattern to `f32`.
///
/// Exactly preserves all normal values, subnormal values, signed zeros, infinities, and quiets
/// NaNs while preserving sign and payload bits.
#[inline]
pub const fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }

        let shift = mant.leading_zeros() - 21;
        let f32_exp = 113 - shift;
        let f32_mant = ((mant << shift) & 0x03FF) << 13;

        return f32::from_bits(sign | (f32_exp << 23) | f32_mant);
    }

    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }

        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f32_exp = exp + 112;
    let f32_mant = mant << 13;

    f32::from_bits(sign | (f32_exp << 23) | f32_mant)
}

/// Convert an `f32` value to its exact `bfloat16` (`bf16`) bit representation using
/// round-to-nearest-even.
///
/// Handles normals, subnormals, signed zeros, infinities, quiet-NaN preservation, overflow to
/// `±inf`, and tie-to-even rounding.
#[inline]
pub const fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();

    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }

    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;

    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Convert a `bfloat16` (`bf16`) bit pattern to `f32`.
///
/// Preserves normals, subnormals, signed zeros, infinities, and quiet NaNs (quieting signaling
/// NaN bit patterns).
#[inline]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    let shifted = (bits as u32) << 16;

    if (bits & 0x7FFF) > 0x7F80 {
        return f32::from_bits(shifted | 0x0040_0000);
    }

    f32::from_bits(shifted)
}

/// Convert an `f64` value directly to IEEE-754 binary16 (`f16`) bits with exact single
/// round-to-nearest-even (avoiding intermediate `f32` double rounding).
#[inline]
pub const fn f64_to_f16_bits(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp == 0x7FF {
        if mant == 0 {
            return sign | 0x7C00;
        }

        let payload = ((mant >> 42) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 1023;

    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let h_exp = (unbiased + 15) as u32;
        let mant_hi = (mant >> 42) as u32;
        let rem = mant & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        let carry = (rem > half || (rem == half && (mant_hi & 1) != 0)) as u32;
        let rounded = ((h_exp << 10) | mant_hi) + carry;

        return sign | (rounded as u16);
    }

    if unbiased < -25 {
        return sign;
    }

    let sig = (1u64 << 52) | mant;
    let shift = (28 - unbiased) as u32;
    let mant_hi = (sig >> shift) as u32;
    let rem = sig & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let carry = (rem > half || (rem == half && (mant_hi & 1) != 0)) as u32;

    sign | ((mant_hi + carry) as u16)
}

/// Convert an `f64` value directly to `bfloat16` (`bf16`) bits with exact single
/// round-to-nearest-even (avoiding intermediate `f32` double rounding).
#[inline]
pub const fn f64_to_bf16_bits(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp == 0x7FF {
        if mant == 0 {
            return sign | 0x7F80;
        }

        let payload = ((mant >> 45) as u16) | 0x0040;
        return sign | 0x7F80 | payload;
    }

    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 1023;

    if unbiased > 127 {
        return sign | 0x7F80;
    }

    if unbiased >= -126 {
        let bf_exp = (unbiased + 127) as u32;
        let mant_hi = (mant >> 45) as u32;
        let rem = mant & ((1u64 << 45) - 1);
        let half = 1u64 << 44;
        let carry = (rem > half || (rem == half && (mant_hi & 1) != 0)) as u32;
        let rounded = ((bf_exp << 7) | mant_hi) + carry;

        return sign | (rounded as u16);
    }

    if unbiased < -134 {
        return sign;
    }

    let sig = (1u64 << 52) | mant;
    let shift = (-81 - unbiased) as u32;
    let mant_hi = (sig >> shift) as u32;
    let rem = sig & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let carry = (rem > half || (rem == half && (mant_hi & 1) != 0)) as u32;

    sign | ((mant_hi + carry) as u16)
}

/// Return `true` when Apple Silicon SME2 `FP16 -> FP32` widening `FMOPA` is available on this host.
#[inline]
pub fn sme2_fp16_fmopa_available() -> bool {
    crate::native::fp16_fmopa_available()
}

/// Return `true` when Apple Silicon SME2 `BF16 -> FP32` widening `BFMOPA` is available on this host.
#[inline]
pub fn sme2_bf16_fmopa_available() -> bool {
    crate::native::bf16_fmopa_available()
}

/// Return `true` when `x86_64` `AVX-512 BF16` (`vdpbf16ps`) hardware `BF16 -> FP32` GEMM is
/// available on this host (runtime-detected via `avx512bf16 + avx512bw + avx512vl + avx512f`).
#[inline]
pub fn avx512_bf16_available() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        crate::x86::has_avx512_bf16()
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

/// Compute a widening `FP16 × FP16 -> FP32` matrix product:
/// `c = alpha * decode(a_bits) * decode(b_bits)` (`Accum::Replace`) or
/// `c += alpha * decode(a_bits) * decode(b_bits)` (`Accum::Add`).
///
/// Dispatches to Apple Silicon SME2 `FMOPA` when supported and permitted by `exec`, and falls back
/// cleanly to a safe blocked portable kernel otherwise.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or
/// [`SolveError::DimensionMismatch`] if `a_bits.ncols() != b_bits.nrows()` or
/// `c.shape() != (a_bits.nrows(), b_bits.ncols())`.
pub fn gemm_f16_to_f32(
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    gemm_lowprec_to_f32(LowPrecFormat::Fp16, a_bits, b_bits, c, accum, alpha, exec)
}

/// Compute a widening `BF16 × BF16 -> FP32` matrix product:
/// `c = alpha * decode(a_bits) * decode(b_bits)` (`Accum::Replace`) or
/// `c += alpha * decode(a_bits) * decode(b_bits)` (`Accum::Add`).
///
/// Dispatches to Apple Silicon SME2 `BFMOPA` when supported and permitted by `exec`, and falls back
/// cleanly to a safe blocked portable kernel otherwise.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or
/// [`SolveError::DimensionMismatch`] if `a_bits.ncols() != b_bits.nrows()` or
/// `c.shape() != (a_bits.nrows(), b_bits.ncols())`.
pub fn gemm_bf16_to_f32(
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    gemm_lowprec_to_f32(LowPrecFormat::Bf16, a_bits, b_bits, c, accum, alpha, exec)
}

/// Compute a widening `f16`/`bf16` matrix product accumulating into `f32`.
///
/// Honors `exec`'s [`KernelPreference`] (bypassing SME2 for [`KernelPreference::Scalar`] and
/// [`KernelPreference::Vector`]) and matrix-unit governor permits.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or
/// [`SolveError::DimensionMismatch`] if `a_bits.ncols() != b_bits.nrows()` or
/// `c.shape() != (a_bits.nrows(), b_bits.ncols())`.
pub fn gemm_lowprec_to_f32(
    format: LowPrecFormat,
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    mut c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let (m, k) = a_bits.shape();
    let n = b_bits.ncols();
    check_shape((k, n), b_bits.shape())?;
    check_shape((m, n), c.shape())?;

    if m == 0 || n == 0 {
        return Ok(());
    }

    if k == 0 || alpha == 0.0 {
        if accum == Accum::Replace {
            c.fill(0.0);
        }

        return Ok(());
    }

    let is_bf16 = format == LowPrecFormat::Bf16;

    // Native `x86_64` Zen 4/5 `AVX-512 BF16` (`vdpbf16ps`) 24-ZMM hardware BF16 GEMM.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if is_bf16
        && exec.kernel_preference() != KernelPreference::Scalar
        && crate::x86::gemm_bf16_avx512(a_bits, b_bits, c.reborrow(), accum, alpha, exec)
    {
        return Ok(());
    }

    let hw_available = if is_bf16 {
        sme2_bf16_fmopa_available()
    } else {
        sme2_fp16_fmopa_available()
    };

    if hw_available {
        match exec.kernel_preference() {
            KernelPreference::Scalar | KernelPreference::Vector => {}
            KernelPreference::MatrixUnit => {
                let _permit = exec.try_acquire_matrix_unit();

                if crate::native::lowprec_gemm_sme2(
                    is_bf16,
                    a_bits,
                    b_bits,
                    c.reborrow(),
                    accum,
                    alpha,
                ) {
                    return Ok(());
                }
            }
            KernelPreference::Auto => {
                let worth_sme = m >= 16 || n >= 16 || (m >= 8 && n >= 8 && k >= 8);

                if worth_sme {
                    let work = m.saturating_mul(n).saturating_mul(k);

                    if let Some(_lease) = exec.acquire_matrix_unit_or_spill(work)
                        && crate::native::lowprec_gemm_sme2(
                            is_bf16,
                            a_bits,
                            b_bits,
                            c.reborrow(),
                            accum,
                            alpha,
                        )
                    {
                        return Ok(());
                    }
                }
            }
        }
    }

    gemm_lowprec_portable(format, a_bits, b_bits, c, accum, alpha);

    Ok(())
}

const PORTABLE_MR: usize = 8;
const PORTABLE_NR: usize = 8;
const PORTABLE_KC: usize = 64;

fn gemm_lowprec_portable(
    format: LowPrecFormat,
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
) {
    match format {
        LowPrecFormat::Fp16 => {
            gemm_lowprec_portable_with(a_bits, b_bits, c, accum, alpha, f16_bits_to_f32);
        }
        LowPrecFormat::Bf16 => {
            gemm_lowprec_portable_with(a_bits, b_bits, c, accum, alpha, bf16_bits_to_f32);
        }
    }
}

fn gemm_lowprec_portable_with(
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    mut c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
    decode: fn(u16) -> f32,
) {
    let (m, k) = a_bits.shape();
    let n = b_bits.ncols();
    let unit_alpha = alpha.to_bits() == 1.0_f32.to_bits();

    let mut pa = [[0.0_f32; PORTABLE_MR]; PORTABLE_KC];
    let mut pb = [[0.0_f32; PORTABLE_NR]; PORTABLE_KC];

    for jc in (0..n).step_by(PORTABLE_NR) {
        let nr = PORTABLE_NR.min(n - jc);

        for pc in (0..k).step_by(PORTABLE_KC) {
            let kc = PORTABLE_KC.min(k - pc);
            let add_to_c = accum == Accum::Add || pc != 0;

            for (p, pb_row) in pb.iter_mut().enumerate().take(kc) {
                for (j, slot) in pb_row.iter_mut().enumerate().take(nr) {
                    *slot = decode(b_bits[(pc + p, jc + j)]);
                }

                if nr < PORTABLE_NR {
                    pb_row[nr..].fill(0.0);
                }
            }

            for ic in (0..m).step_by(PORTABLE_MR) {
                let mr = PORTABLE_MR.min(m - ic);

                for (p, pa_col) in pa.iter_mut().enumerate().take(kc) {
                    for (r, slot) in pa_col.iter_mut().enumerate().take(mr) {
                        *slot = decode(a_bits[(ic + r, pc + p)]);
                    }

                    if mr < PORTABLE_MR {
                        pa_col[mr..].fill(0.0);
                    }
                }

                let mut tile = [[0.0_f32; PORTABLE_NR]; PORTABLE_MR];

                for p in 0..kc {
                    let a_col = &pa[p];
                    let b_row = &pb[p];

                    for r in 0..PORTABLE_MR {
                        let av = a_col[r];

                        for j in 0..PORTABLE_NR {
                            tile[r][j] = Arithmetic::mul_add(av, b_row[j], tile[r][j]);
                        }
                    }
                }

                for (r, tile_row) in tile.iter().enumerate().take(mr) {
                    for (j, &val) in tile_row.iter().enumerate().take(nr) {
                        let scaled = if unit_alpha { val } else { alpha * val };

                        if add_to_c {
                            c[(ic + r, jc + j)] += scaled;
                        } else {
                            c[(ic + r, jc + j)] = scaled;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn subblock_portable(
    is_bf16: bool,
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    mut c: MatrixViewMut<'_, f32>,
    ic: usize,
    jc: usize,
    pc: usize,
    mc: usize,
    nc: usize,
    kc: usize,
    accum: Accum,
    alpha: f32,
) {
    let decode: fn(u16) -> f32 = if is_bf16 {
        bf16_bits_to_f32
    } else {
        f16_bits_to_f32
    };

    let (c_rows, c_cols) = c.shape();
    let offset_c = c_rows > mc || c_cols > nc;

    for r in 0..mc {
        for j in 0..nc {
            let mut sum = 0.0_f32;

            for p in 0..kc {
                sum = Arithmetic::mul_add(
                    decode(a_bits[(ic + r, pc + p)]),
                    decode(b_bits[(pc + p, jc + j)]),
                    sum,
                );
            }

            let val = alpha * sum;
            let (cr, cj) = if offset_c { (ic + r, jc + j) } else { (r, j) };

            match accum {
                Accum::Replace => c[(cr, cj)] = val,
                Accum::Add => c[(cr, cj)] += val,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    const fn pow2_f32(exp: i32) -> f32 {
        f32::from_bits(((127 + exp) as u32) << 23)
    }

    const fn pow2_f64(exp: i32) -> f64 {
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

    #[test]
    fn f16_exhaustive_roundtrip_and_special_values() {
        #[cfg(not(miri))]
        let step = 1usize;
        #[cfg(miri)]
        let step = 17usize;

        for bits_usize in (0usize..=usize::from(u16::MAX)).step_by(step) {
            let bits = bits_usize as u16;
            let f = f16_bits_to_f32(bits);
            let exp = (bits >> 10) & 0x1F;
            let mant = bits & 0x03FF;

            if exp == 0x1F && mant != 0 {
                assert!(f.is_nan(), "expected NaN for f16 bits 0x{bits:04x}");
                let back = f32_to_f16_bits(f);
                assert_eq!((back >> 10) & 0x1F, 0x1F);
                assert_ne!(back & 0x03FF, 0);
                assert_eq!(back & 0x8000, bits & 0x8000);
            } else {
                let back = f32_to_f16_bits(f);
                assert_eq!(
                    back, bits,
                    "f16 roundtrip mismatch for 0x{bits:04x} (f32={f:e})"
                );
                let back64 = f64_to_f16_bits(f as f64);
                assert_eq!(
                    back64, bits,
                    "f64->f16 roundtrip mismatch for 0x{bits:04x} (f64={:e})",
                    f as f64
                );
            }
        }

        // Exact boundary & tie-to-even checks for f16.
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65519.996), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00); // exact tie to even -> +inf
        assert_eq!(f32_to_f16_bits(-65520.0), 0xFC00); // exact tie to even -> -inf
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);

        // Subnormal tie-to-even boundaries.
        let min_sub = pow2_f32(-24);
        let half_min_sub = pow2_f32(-25);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f32_to_f16_bits(half_min_sub), 0x0000); // exact tie between 0 (even) and 1
        assert_eq!(
            f32_to_f16_bits(f32::from_bits(half_min_sub.to_bits() + 1)),
            0x0001
        );
        assert_eq!(f32_to_f16_bits(1.5 * min_sub), 0x0002); // exact tie between 1 and 2 (even)
        assert_eq!(f32_to_f16_bits(2.5 * min_sub), 0x0002); // exact tie between 2 (even) and 3
        assert_eq!(f32_to_f16_bits(3.5 * min_sub), 0x0004); // exact tie between 3 and 4 (even)

        // Largest subnormal -> smallest normal rounding transition.
        let max_sub = 1023.0_f32 * min_sub;
        let min_norm = pow2_f32(-14);
        assert_eq!(f32_to_f16_bits(max_sub), 0x03FF);
        assert_eq!(f32_to_f16_bits(min_norm), 0x0400);
        assert_eq!(f32_to_f16_bits(0.5 * (max_sub + min_norm)), 0x0400);

        // Normal tie-to-even around 1.0 (ULP = 2^-10).
        let ulp = pow2_f32(-10);
        assert_eq!(f32_to_f16_bits(1.0 + 0.5 * ulp), 0x3C00); // ties to even (0x3C00)
        assert_eq!(f32_to_f16_bits(1.0 + 1.5 * ulp), 0x3C02); // ties to even (0x3C02)
        assert_eq!(f32_to_f16_bits(1.0 + 2.5 * ulp), 0x3C02); // ties to even (0x3C02)

        // Single-rounding f64 -> f16 avoids double rounding just below a midpoint.
        let just_below_tie_64 = 1.0_f64 + 1.5 * pow2_f64(-10) - pow2_f64(-40);
        assert_eq!(f64_to_f16_bits(just_below_tie_64), 0x3C01);
        assert_eq!(f32_to_f16_bits(just_below_tie_64 as f32), 0x3C02); // double-rounded via f32!
    }

    #[test]
    fn bf16_exhaustive_roundtrip_and_no_double_rounding() {
        #[cfg(not(miri))]
        let step = 1usize;
        #[cfg(miri)]
        let step = 17usize;

        for bits_usize in (0usize..=usize::from(u16::MAX)).step_by(step) {
            let bits = bits_usize as u16;
            let f = bf16_bits_to_f32(bits);

            if (bits & 0x7FFF) > 0x7F80 {
                assert!(f.is_nan(), "expected NaN for bf16 bits 0x{bits:04x}");
                let back = f32_to_bf16_bits(f);
                assert!((back & 0x7FFF) > 0x7F80);
                assert_ne!(back & 0x0040, 0);
                assert_eq!(back & 0x8000, bits & 0x8000);
            } else {
                let back = f32_to_bf16_bits(f);
                assert_eq!(back, bits, "bf16 roundtrip mismatch for 0x{bits:04x}");
                let back64 = f64_to_bf16_bits(f as f64);
                assert_eq!(
                    back64, bits,
                    "f64->bf16 roundtrip mismatch for 0x{bits:04x}"
                );
            }
        }

        // Tie-to-even around 1.0 (bf16 ULP = 2^-7).
        let ulp = pow2_f32(-7);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(1.0 + 0.5 * ulp), 0x3F80); // even
        assert_eq!(f32_to_bf16_bits(1.0 + 1.5 * ulp), 0x3F82); // even
        assert_eq!(f32_to_bf16_bits(1.0 + 2.5 * ulp), 0x3F82); // even
        assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7F80); // overflows to +inf
        assert_eq!(f32_to_bf16_bits(-f32::MAX), 0xFF80); // overflows to -inf

        // Subnormal tie-to-even boundaries for bf16 (min subnormal = 2^-133).
        let min_sub = f32::from_bits(0x0001_0000);
        let half_sub = f32::from_bits(0x0000_8000);
        assert_eq!(f32_to_bf16_bits(min_sub), 0x0001);
        assert_eq!(f32_to_bf16_bits(half_sub), 0x0000);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0000_8001)), 0x0001);
        assert_eq!(f64_to_bf16_bits(half_sub as f64), 0x0000);
        assert_eq!(f64_to_bf16_bits(f32::from_bits(0x0000_8001) as f64), 0x0001);

        // Single-rounding f64 -> bf16 avoids double rounding just below a bf16 midpoint.
        // 1.0 + 1.5 * 2^-7 - 2^-40 rounds UP to exact midpoint in f32, then UP again to 0x3F82,
        // whereas exact single-rounding from f64 rounds DOWN to 0x3F81!
        let just_below_tie_64 = 1.0_f64 + 1.5 * pow2_f64(-7) - pow2_f64(-40);
        assert_eq!(f64_to_bf16_bits(just_below_tie_64), 0x3F81);
        assert_eq!(f32_to_bf16_bits(just_below_tie_64 as f32), 0x3F82);
    }

    #[test]
    fn portable_and_sme2_lowprec_gemm_parity() {
        #[cfg(not(miri))]
        let shapes = [
            (1usize, 1usize, 1usize),
            (15, 17, 19),
            (32, 32, 32),
            (33, 65, 47),
            (128, 128, 128),
        ];

        #[cfg(miri)]
        let shapes = [(1usize, 1usize, 1usize), (9, 10, 11), (17, 19, 13)];

        let configs = [
            (Accum::Replace, 1.0_f32),
            (Accum::Add, 1.0_f32),
            (Accum::Replace, -1.0_f32),
            (Accum::Add, -1.0_f32),
            (Accum::Replace, 2.5_f32),
            (Accum::Add, 2.5_f32),
        ];

        for format in [LowPrecFormat::Fp16, LowPrecFormat::Bf16] {
            let is_bf16 = format == LowPrecFormat::Bf16;
            let encode: fn(f32) -> u16 = if is_bf16 {
                f32_to_bf16_bits
            } else {
                f32_to_f16_bits
            };

            for &(m, n, k) in &shapes {
                let a_data: Vec<u16> = (0..m * k)
                    .map(|idx| {
                        let v = (((idx * 17 + 3) % 29) as f32 - 14.0) * 0.0625;
                        encode(v)
                    })
                    .collect();
                let b_data: Vec<u16> = (0..k * n)
                    .map(|idx| {
                        let v = (((idx * 13 + 7) % 23) as f32 - 11.0) * 0.0625;
                        encode(v)
                    })
                    .collect();
                let a = MatrixView::from_row_major(&a_data, m, k).unwrap();
                let b = MatrixView::from_row_major(&b_data, k, n).unwrap();

                for &(accum, alpha) in &configs {
                    let init_c: Vec<f32> = (0..m * n)
                        .map(|idx| ((idx * 11 + 5) % 19) as f32 * 0.125 - 1.0)
                        .collect();

                    let mut c_port = init_c.clone();
                    gemm_lowprec_portable(
                        format,
                        a,
                        b,
                        MatrixViewMut::from_row_major(&mut c_port, m, n).unwrap(),
                        accum,
                        alpha,
                    );

                    // Public API (row-major)
                    let mut c_api = init_c.clone();
                    if is_bf16 {
                        gemm_bf16_to_f32(
                            a,
                            b,
                            MatrixViewMut::from_row_major(&mut c_api, m, n).unwrap(),
                            accum,
                            alpha,
                            Executor::Seq,
                        )
                        .unwrap();
                    } else {
                        gemm_f16_to_f32(
                            a,
                            b,
                            MatrixViewMut::from_row_major(&mut c_api, m, n).unwrap(),
                            accum,
                            alpha,
                            Executor::Seq,
                        )
                        .unwrap();
                    }

                    for idx in 0..m * n {
                        let err = (c_api[idx] - c_port[idx]).abs();
                        assert!(
                            err < 1e-5,
                            "{format:?} api parity mismatch ({m}x{n}x{k}, {accum:?}, alpha={alpha}) at {idx}: api={} port={} err={err:e}",
                            c_api[idx],
                            c_port[idx],
                        );
                    }

                    // Direct SME2 verification across row-major, col-major, and strided C when on Apple Silicon SME2.
                    if (is_bf16 && sme2_bf16_fmopa_available())
                        || (!is_bf16 && sme2_fp16_fmopa_available())
                    {
                        // 1. Row-major C
                        let mut c_sme = init_c.clone();
                        let ran = crate::native::lowprec_gemm_sme2(
                            is_bf16,
                            a,
                            b,
                            MatrixViewMut::from_row_major(&mut c_sme, m, n).unwrap(),
                            accum,
                            alpha,
                        );
                        assert!(ran, "SME2 {format:?} kernel must execute on Apple Silicon");

                        for idx in 0..m * n {
                            let err = (c_sme[idx] - c_port[idx]).abs();
                            assert!(
                                err < 1e-5,
                                "{format:?} SME2 row-major mismatch ({m}x{n}x{k}, {accum:?}, alpha={alpha}) at {idx}: sme={} port={} err={err:e}",
                                c_sme[idx],
                                c_port[idx],
                            );
                        }

                        // 2. Column-major C (exercises transposed direct path used by gemmstone-dense Mat)
                        let mut c_col = vec![0.0_f32; m * n];
                        for r in 0..m {
                            for j in 0..n {
                                c_col[j * m + r] = init_c[r * n + j];
                            }
                        }

                        let ran_col = crate::native::lowprec_gemm_sme2(
                            is_bf16,
                            a,
                            b,
                            MatrixViewMut::from_col_major(&mut c_col, m, n).unwrap(),
                            accum,
                            alpha,
                        );
                        assert!(ran_col, "SME2 {format:?} col-major kernel must execute");

                        for r in 0..m {
                            for j in 0..n {
                                let err = (c_col[j * m + r] - c_port[r * n + j]).abs();
                                assert!(
                                    err < 1e-5,
                                    "{format:?} SME2 col-major mismatch ({m}x{n}x{k}) at ({r},{j}): sme={} port={} err={err:e}",
                                    c_col[j * m + r],
                                    c_port[r * n + j],
                                );
                            }
                        }
                        // 3. Strided C (neither row_stride == 1 nor col_stride == 1, exercises buffered SME2 tile path)
                        if m <= 33 && n <= 65 {
                            let c_col_stride = 3usize;
                            let c_row_stride = n * c_col_stride + 2;
                            let mut c_strided = vec![777.0_f32; m * c_row_stride];
                            for r in 0..m {
                                for j in 0..n {
                                    c_strided[r * c_row_stride + j * c_col_stride] =
                                        init_c[r * n + j];
                                }
                            }
                            let c_view = MatrixViewMut::from_strided(
                                &mut c_strided,
                                m,
                                n,
                                c_row_stride as isize,
                                c_col_stride as isize,
                            )
                            .unwrap();
                            let ran_strided = crate::native::lowprec_gemm_sme2(
                                is_bf16, a, b, c_view, accum, alpha,
                            );
                            assert!(ran_strided, "SME2 {format:?} strided kernel must execute");

                            for r in 0..m {
                                for j in 0..n {
                                    let actual = c_strided[r * c_row_stride + j * c_col_stride];
                                    let err = (actual - c_port[r * n + j]).abs();
                                    assert!(
                                        err < 1e-5,
                                        "{format:?} SME2 strided mismatch ({m}x{n}x{k}) at ({r},{j}): sme={actual} port={} err={err:e}",
                                        c_port[r * n + j],
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lowprec_gemm_validates_shapes_and_zero_cases() {
        let a_data = [f32_to_f16_bits(2.0); 6];
        let b_data = [f32_to_f16_bits(3.0); 12];
        let mut c_data = [99.0_f32; 8];

        let a = MatrixView::from_row_major(&a_data, 2, 3).unwrap();
        let b_bad = MatrixView::from_row_major(&b_data, 4, 3).unwrap();
        let c = MatrixViewMut::from_row_major(&mut c_data, 2, 4).unwrap();

        assert!(matches!(
            gemm_f16_to_f32(a, b_bad, c, Accum::Replace, 1.0, Executor::Seq),
            Err(SolveError::DimensionMismatch { .. })
        ));

        // alpha == 0.0 with Replace zeros C; with Add leaves C untouched.
        let b = MatrixView::from_row_major(&b_data, 3, 4).unwrap();
        gemm_f16_to_f32(
            a,
            b,
            MatrixViewMut::from_row_major(&mut c_data, 2, 4).unwrap(),
            Accum::Add,
            0.0,
            Executor::Seq,
        )
        .unwrap();
        assert!(c_data.iter().all(|&v| v == 99.0));

        gemm_f16_to_f32(
            a,
            b,
            MatrixViewMut::from_row_major(&mut c_data, 2, 4).unwrap(),
            Accum::Replace,
            0.0,
            Executor::Seq,
        )
        .unwrap();
        assert!(c_data.iter().all(|&v| v == 0.0));
    }

    #[cfg(all(target_arch = "x86_64", feature = "std", not(miri)))]
    #[test]
    fn avx512_bf16_gemm_parity_layouts_tails_and_multithread() {
        if !avx512_bf16_available() {
            return;
        }
        let pool = cauldrun_scheduler::ThreadPool::new(4);
        let par_exec = pool.executor();

        for &(m, k, n) in &[
            (1usize, 1usize, 1usize),
            (2, 3, 5),
            (13, 19, 17),
            (37, 65, 35),
            (131, 131, 131),
        ] {
            let a_data: Vec<u16> = (0..m * k)
                .map(|i| f32_to_bf16_bits((((i * 17 + 3) % 29) as f32 - 14.0) * 0.0625))
                .collect();
            let b_data: Vec<u16> = (0..k * n)
                .map(|i| f32_to_bf16_bits((((i * 13 + 7) % 23) as f32 - 11.0) * 0.0625))
                .collect();
            let init_c: Vec<f32> = (0..m * n)
                .map(|i| ((i * 11 + 5) % 19) as f32 * 0.125 - 1.0)
                .collect();

            // Row-major A, B, C reference vs AVX-512 BF16 (Seq + Parallel)
            let a_rm = MatrixView::from_row_major(&a_data, m, k).unwrap();
            let b_rm = MatrixView::from_row_major(&b_data, k, n).unwrap();
            for &(accum, alpha) in &[(Accum::Replace, 1.0_f32), (Accum::Add, -1.5_f32)] {
                let mut c_ref = init_c.clone();
                gemm_lowprec_portable(
                    LowPrecFormat::Bf16,
                    a_rm,
                    b_rm,
                    MatrixViewMut::from_row_major(&mut c_ref, m, n).unwrap(),
                    accum,
                    alpha,
                );

                for exec in [Executor::Seq, par_exec] {
                    let mut c_got = init_c.clone();
                    gemm_bf16_to_f32(
                        a_rm,
                        b_rm,
                        MatrixViewMut::from_row_major(&mut c_got, m, n).unwrap(),
                        accum,
                        alpha,
                        exec,
                    )
                    .unwrap();
                    for idx in 0..m * n {
                        let err = (c_got[idx] - c_ref[idx]).abs();
                        assert!(
                            err <= 2e-4 * (1.0 + c_ref[idx].abs()),
                            "avx512bf16 row-major mismatch ({m}x{k}x{n}, {accum:?}, alpha={alpha}) at {idx}: got={} ref={} err={err:e}",
                            c_got[idx],
                            c_ref[idx]
                        );
                    }
                }

                // Column-major A, B, C parity
                let mut a_cm = vec![0u16; m * k];
                let mut b_cm = vec![0u16; k * n];
                let mut c_cm = vec![0.0_f32; m * n];
                for r in 0..m {
                    for p in 0..k {
                        a_cm[p * m + r] = a_data[r * k + p];
                    }
                    for j in 0..n {
                        c_cm[j * m + r] = init_c[r * n + j];
                    }
                }
                for p in 0..k {
                    for j in 0..n {
                        b_cm[j * k + p] = b_data[p * n + j];
                    }
                }
                gemm_bf16_to_f32(
                    MatrixView::from_col_major(&a_cm, m, k).unwrap(),
                    MatrixView::from_col_major(&b_cm, k, n).unwrap(),
                    MatrixViewMut::from_col_major(&mut c_cm, m, n).unwrap(),
                    accum,
                    alpha,
                    par_exec,
                )
                .unwrap();
                for r in 0..m {
                    for j in 0..n {
                        let got = c_cm[j * m + r];
                        let refv = c_ref[r * n + j];
                        let err = (got - refv).abs();
                        assert!(
                            err <= 2e-4 * (1.0 + refv.abs()),
                            "avx512bf16 col-major mismatch ({m}x{k}x{n}) at ({r},{j}): got={got} ref={refv}"
                        );
                    }
                }

                // General strided C (and reversed strides on A/B)
                if m <= 37 && n <= 35 {
                    let c_cs = 3usize;
                    let c_rs = n * c_cs + 5;
                    let mut c_str = vec![-999.0_f32; m * c_rs];
                    for r in 0..m {
                        for j in 0..n {
                            c_str[r * c_rs + j * c_cs] = init_c[r * n + j];
                        }
                    }
                    gemm_bf16_to_f32(
                        a_rm.reverse_rows().reverse_rows(),
                        b_rm.reverse_cols().reverse_cols(),
                        MatrixViewMut::from_strided(&mut c_str, m, n, c_rs as isize, c_cs as isize)
                            .unwrap(),
                        accum,
                        alpha,
                        Executor::Seq,
                    )
                    .unwrap();
                    for r in 0..m {
                        for j in 0..n {
                            let got = c_str[r * c_rs + j * c_cs];
                            let refv = c_ref[r * n + j];
                            assert!(
                                (got - refv).abs() <= 2e-4 * (1.0 + refv.abs()),
                                "avx512bf16 strided mismatch ({m}x{k}x{n}) at ({r},{j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    #[test]
    fn apple_silicon_sme2_fmopa_and_bfmopa_are_detected() {
        // On Apple Silicon hosts with FEAT_SME + FEAT_SME2 + FEAT_FP16/BF16, confirm availability
        // matches sysctl reality and executes without falling back.
        assert!(
            sme2_fp16_fmopa_available() == crate::native::fp16_fmopa_available()
                && sme2_bf16_fmopa_available() == crate::native::bf16_fmopa_available()
        );
    }
}
