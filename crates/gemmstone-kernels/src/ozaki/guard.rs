//! $O(mk + kn)$ exponent-range, subnormal, and dynamic-range guard for Ozaki-I / Ozaki-II `FP64` GEMM.
#![forbid(unsafe_code)]

#[cfg(any(feature = "alloc", test))]
use super::crt::{
    MAX_OZAKI_MODULI, MIN_OZAKI_MODULI, f64_exponent, log2_approx_exact_f64, log2_modulus_product,
    scale_pow2,
};
#[cfg(any(feature = "alloc", test))]
use gemmstone_core::{Arithmetic, Elementary, MatrixView};

/// Execution mode for Ozaki-emulated `FP64` GEMM (`DGEMM` / `ZGEMM`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OzakiMode {
    /// Inspect input exponent spread and conditioning in $O(mk + kn)$ via [`OzakiGuard`]:
    /// use Ozaki-II CRT INT8 when well-conditioned, Ozaki-I adaptive slicing or native `FP64`
    /// fallback when extreme dynamic range, subnormals, or small dimensions make native `FP64`
    /// safer or faster.
    #[default]
    Auto,
    /// Force Ozaki-II (CRT modular INT8) whenever inputs are finite and within the safe
    /// exponent-spread guard; automatically fall back to native `FP64` only on non-finite,
    /// subnormal/extreme-exponent, or guard-violating inputs.
    OzakiII,
    /// Force Ozaki-I (adaptive fixed-point INT8 slicing with error-free truncation); falls back
    /// to native `FP64` only on non-finite, subnormal/extreme-exponent, or unsliceable inputs.
    OzakiI,
    /// Bypass Ozaki emulation and execute native `FP64` GEMM directly.
    NativeFp64,
}

/// Reason [`OzakiGuard`] selected native `FP64` GEMM instead of INT8 Ozaki emulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OzakiFallbackReason {
    /// Caller explicitly requested [`OzakiMode::NativeFp64`].
    ForcedNative,
    /// Problem size `(m, n, k)` is below [`OzakiGuard::min_flop_threshold`] under [`OzakiMode::Auto`].
    SmallProblem,
    /// `alpha`, `A`, or `B` contained `NaN` or `±Inf`.
    NonFiniteInput,
    /// Inputs contained subnormals or exponents too close to `f64` overflow/underflow limits.
    SubnormalOrExtremeExponent,
    /// Intra-row exponent spread of `A` or intra-column exponent spread of `B` exceeded the
    /// Ozaki-II fixed-point dynamic-range guard.
    WideExponentSpread,
    /// Inner contraction alignment `max_k (a_rel[k] * b_rel[k])` was too small (`A D * D^{-1} B`
    /// cancellation hazard).
    PoorInnerAlignment,
    /// Required CRT modulus product exceeded [`MAX_OZAKI_MODULI`].
    InsufficientModulusRange,
}

/// Outcome selected by [`OzakiGuard`] after inspecting `(A, B, alpha)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OzakiDecision {
    /// Execute Ozaki-II CRT modular INT8 GEMM with `num_moduli` pairwise-coprime moduli.
    OzakiII {
        /// Number of pairwise-coprime moduli (`14..=20`) selected for guaranteed zero wrap-around.
        num_moduli: usize,
    },
    /// Execute Ozaki-I adaptive INT8 slicing with up to `max_slices` slices per operand.
    OzakiI {
        /// Maximum number of adaptive 6-bit INT8 slices extracted per operand.
        max_slices: usize,
    },
    /// Fall back transparently to native IEEE-754 `FP64` GEMM.
    NativeFp64(OzakiFallbackReason),
}

/// Configurable $O(mk + kn)$ exponent-range and dynamic-range guard for Ozaki GEMM.
///
/// Guarantees that Ozaki-II / Ozaki-I never silently lose accuracy on non-finite values,
/// subnormals, overflow/underflow boundaries, or adversarial wide-exponent-spread inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OzakiGuard {
    /// Minimum `2 * m * n * k` FLOPs before [`OzakiMode::Auto`] selects Ozaki-II over native `FP64`.
    pub min_flop_threshold: usize,
    /// Maximum intra-row (`A`) or intra-column (`B`) binary exponent spread allowed for Ozaki-II.
    pub max_exponent_spread: i32,
    /// Minimum inner-dimension relative alignment `max_k (a_rel[k] * b_rel[k])` allowed for
    /// Ozaki-II (`2^-10` catches `A D * D^{-1} B` with `kappa(D) >= 1024`).
    pub min_k_alignment: f64,
    /// Minimum unbiased binary exponent allowed for non-zero inputs (guards subnormals/underflow).
    pub min_exponent: i32,
    /// Maximum unbiased binary exponent allowed for non-zero inputs (guards overflow).
    pub max_exponent: i32,
    /// Maximum combined product exponent `|a_row_exp + b_col_exp|` allowed for Ozaki emulation.
    pub max_product_exponent: i32,
}

impl Default for OzakiGuard {
    #[inline]
    fn default() -> Self {
        Self {
            // Below ~128^3 (`4M` FLOPs), native FP64 SME2 / NEON avoids O(n^2) CRT overhead.
            min_flop_threshold: 4_000_000,
            // Allows normal/Gaussian/uniform matrices up to ~1e9 per-row spread while catching
            // wide-exponent-spread adversarial matrices (`1e-10..1e10` etc.).
            max_exponent_spread: 30,
            min_k_alignment: 1.0 / 1024.0,
            min_exponent: -900,
            max_exponent: 900,
            max_product_exponent: 900,
        }
    }
}

/// Summary statistics collected in a single $O(mk + kn)$ scan over `A` and `B`.
#[cfg(any(feature = "alloc", test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScanStats {
    pub(crate) has_nonfinite: bool,
    pub(crate) has_extreme_or_subnormal: bool,
    pub(crate) max_a_row_spread: i32,
    pub(crate) max_b_col_spread: i32,
    pub(crate) max_abs_product_exp: i32,
    pub(crate) max_a_rel_norm: f64,
    pub(crate) max_b_rel_norm: f64,
    pub(crate) min_inner_alignment: f64,
}

/// Scan `A` (`m × k`) and `B` (`k × n`) in $O(mk + kn)$ time using caller-provided scratch
/// slices (zero heap allocation) and populate per-row/column maxima, exponents, and scaled norms.
#[cfg(any(feature = "alloc", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_ab_f64(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    guard: &OzakiGuard,
    a_row_exp: &mut [i32],
    a_row_norm: &mut [f64],
    b_col_exp: &mut [i32],
    b_col_norm: &mut [f64],
    a_col_rel: &mut [f64],
    b_row_rel: &mut [f64],
) -> ScanStats {
    let (m, k) = a.shape();
    let n = b.ncols();

    let mut stats = ScanStats {
        has_nonfinite: false,
        has_extreme_or_subnormal: false,
        max_a_row_spread: 0,
        max_b_col_spread: 0,
        max_abs_product_exp: 0,
        max_a_rel_norm: 0.0,
        max_b_rel_norm: 0.0,
        min_inner_alignment: 1.0,
    };

    a_col_rel[..k].fill(0.0);
    b_row_rel[..k].fill(0.0);

    let mut max_a_exp = i32::MIN;
    let mut min_a_exp = i32::MAX;
    let mut any_a_nz = false;

    for i in 0..m {
        let mut r_max = 0.0_f64;
        let mut r_min_nz = f64::INFINITY;

        for p in 0..k {
            let v = a[(i, p)];

            if !v.is_finite() {
                stats.has_nonfinite = true;
                return stats;
            }

            let av = v.abs();

            if av > 0.0 {
                if av < f64::MIN_POSITIVE {
                    stats.has_extreme_or_subnormal = true;
                }

                if av > r_max {
                    r_max = av;
                }

                if av < r_min_nz {
                    r_min_nz = av;
                }
            }
        }

        if r_max == 0.0 {
            a_row_exp[i] = 0;
            a_row_norm[i] = 0.0;
            continue;
        }

        any_a_nz = true;
        let e_max = f64_exponent(r_max);
        let e_min = f64_exponent(r_min_nz);

        if e_max > guard.max_exponent || e_min < guard.min_exponent {
            stats.has_extreme_or_subnormal = true;
        }

        let spread = e_max.saturating_sub(e_min);

        if spread > stats.max_a_row_spread {
            stats.max_a_row_spread = spread;
        }

        if e_max > max_a_exp {
            max_a_exp = e_max;
        }

        if e_max < min_a_exp {
            min_a_exp = e_max;
        }

        // Scale row by `2^(-(e_max + 1))` so max entry lies in `[0.5, 1.0)`.
        let e_ceil = e_max + 1;
        a_row_exp[i] = e_ceil;
        let inv_scale = scale_pow2(1.0, -e_ceil);
        let mut sq_sum = 0.0_f64;

        for p in 0..k {
            let s = (a[(i, p)] * inv_scale).abs();
            sq_sum = Arithmetic::mul_add(s, s, sq_sum);

            if s > a_col_rel[p] {
                a_col_rel[p] = s;
            }
        }

        let rn = Elementary::sqrt(sq_sum);
        a_row_norm[i] = rn;

        if rn > stats.max_a_rel_norm {
            stats.max_a_rel_norm = rn;
        }
    }

    let mut max_b_exp = i32::MIN;
    let mut min_b_exp = i32::MAX;
    let mut any_b_nz = false;

    for j in 0..n {
        let mut c_max = 0.0_f64;
        let mut c_min_nz = f64::INFINITY;

        for p in 0..k {
            let v = b[(p, j)];

            if !v.is_finite() {
                stats.has_nonfinite = true;
                return stats;
            }

            let av = v.abs();

            if av > 0.0 {
                if av < f64::MIN_POSITIVE {
                    stats.has_extreme_or_subnormal = true;
                }

                if av > c_max {
                    c_max = av;
                }

                if av < c_min_nz {
                    c_min_nz = av;
                }
            }
        }

        if c_max == 0.0 {
            b_col_exp[j] = 0;
            b_col_norm[j] = 0.0;
            continue;
        }

        any_b_nz = true;
        let e_max = f64_exponent(c_max);
        let e_min = f64_exponent(c_min_nz);

        if e_max > guard.max_exponent || e_min < guard.min_exponent {
            stats.has_extreme_or_subnormal = true;
        }

        let spread = e_max.saturating_sub(e_min);

        if spread > stats.max_b_col_spread {
            stats.max_b_col_spread = spread;
        }

        if e_max > max_b_exp {
            max_b_exp = e_max;
        }

        if e_max < min_b_exp {
            min_b_exp = e_max;
        }

        let e_ceil = e_max + 1;
        b_col_exp[j] = e_ceil;
        let inv_scale = scale_pow2(1.0, -e_ceil);
        let mut sq_sum = 0.0_f64;

        for p in 0..k {
            let s = (b[(p, j)] * inv_scale).abs();
            sq_sum = Arithmetic::mul_add(s, s, sq_sum);

            if s > b_row_rel[p] {
                b_row_rel[p] = s;
            }
        }

        let cn = Elementary::sqrt(sq_sum);
        b_col_norm[j] = cn;

        if cn > stats.max_b_rel_norm {
            stats.max_b_rel_norm = cn;
        }
    }

    if any_a_nz && any_b_nz {
        let hi_prod = max_a_exp.saturating_add(max_b_exp).abs();
        let lo_prod = min_a_exp.saturating_add(min_b_exp).abs();
        stats.max_abs_product_exp = hi_prod.max(lo_prod);

        let mut max_align = 0.0_f64;

        for p in 0..k {
            let prod = a_col_rel[p] * b_row_rel[p];

            if prod > max_align {
                max_align = prod;
            }
        }

        stats.min_inner_alignment = max_align;
    }

    stats
}

impl OzakiGuard {
    /// Decide execution path from pre-scanned statistics and mode/options.
    #[cfg(any(feature = "alloc", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decide_from_stats(
        &self,
        m: usize,
        k: usize,
        n: usize,
        alpha: f64,
        mode: OzakiMode,
        num_moduli_override: Option<usize>,
        ozaki_i_slices: usize,
        stats: &ScanStats,
    ) -> OzakiDecision {
        if mode == OzakiMode::NativeFp64 {
            return OzakiDecision::NativeFp64(OzakiFallbackReason::ForcedNative);
        }

        if !alpha.is_finite() || stats.has_nonfinite {
            return OzakiDecision::NativeFp64(OzakiFallbackReason::NonFiniteInput);
        }

        if alpha != 0.0 {
            let a_abs = alpha.abs();

            if a_abs < f64::MIN_POSITIVE {
                return OzakiDecision::NativeFp64(OzakiFallbackReason::SubnormalOrExtremeExponent);
            }

            let a_exp = f64_exponent(a_abs);

            if a_exp < self.min_exponent
                || a_exp > self.max_exponent
                || stats.max_abs_product_exp.saturating_add(a_exp.abs()) > self.max_product_exponent
            {
                return OzakiDecision::NativeFp64(OzakiFallbackReason::SubnormalOrExtremeExponent);
            }
        }

        if stats.has_extreme_or_subnormal || stats.max_abs_product_exp > self.max_product_exponent {
            return OzakiDecision::NativeFp64(OzakiFallbackReason::SubnormalOrExtremeExponent);
        }

        if mode == OzakiMode::Auto {
            let flops = m.saturating_mul(n).saturating_mul(k).saturating_mul(2);

            if flops < self.min_flop_threshold {
                return OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem);
            }
        }

        if mode == OzakiMode::OzakiI {
            if stats.max_a_row_spread > 52
                || stats.max_b_col_spread > 52
                || stats.min_inner_alignment < self.min_k_alignment
            {
                return OzakiDecision::NativeFp64(OzakiFallbackReason::WideExponentSpread);
            }

            return OzakiDecision::OzakiI {
                max_slices: ozaki_i_slices.clamp(1, 16),
            };
        }

        // Ozaki-II dynamic-range & alignment guards.
        if stats.max_a_row_spread > self.max_exponent_spread
            || stats.max_b_col_spread > self.max_exponent_spread
        {
            return OzakiDecision::NativeFp64(OzakiFallbackReason::WideExponentSpread);
        }

        if stats.min_inner_alignment < self.min_k_alignment {
            return OzakiDecision::NativeFp64(OzakiFallbackReason::PoorInnerAlignment);
        }

        // Select the minimal safe number of coprime moduli guaranteeing full 53-bit `f64`
        // mantissa resolution and strict `< M/2` non-wraparound via Cauchy–Schwarz.
        let r_max = stats.max_a_rel_norm.max(stats.max_b_rel_norm).max(0.5);
        let log2_r = log2_approx_exact_f64(r_max);
        // Require `0.5 * (log2(M) - 1.5) - log2(r_max) >= 53.0`, i.e., `log2(M) >= 107.5 + 2*log2(r)`.
        let needed_bits = 107.5 + 2.0 * log2_r;

        let chosen = if let Some(forced) = num_moduli_override {
            let clamped = forced.clamp(MIN_OZAKI_MODULI, MAX_OZAKI_MODULI);

            if log2_modulus_product(clamped) >= needed_bits {
                Some(clamped)
            } else {
                None
            }
        } else {
            (MIN_OZAKI_MODULI..=MAX_OZAKI_MODULI).find(|&s| log2_modulus_product(s) >= needed_bits)
        };

        match chosen {
            Some(num_moduli) => OzakiDecision::OzakiII { num_moduli },
            None => OzakiDecision::NativeFp64(OzakiFallbackReason::InsufficientModulusRange),
        }
    }

    /// Inspect `A`, `B`, and `alpha` in $O(mk + kn)$ without running a GEMM, returning the
    /// [`OzakiDecision`] that [`super::ozaki_dgemm_with_workspace`] would select.
    #[cfg(feature = "alloc")]
    pub fn inspect_f64(
        &self,
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        alpha: f64,
        mode: OzakiMode,
    ) -> OzakiDecision {
        let (m, k) = a.shape();
        let n = b.ncols();

        if m == 0 || n == 0 || k == 0 {
            return OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem);
        }

        let mut a_row_exp = alloc::vec![0i32; m];
        let mut a_row_norm = alloc::vec![0.0_f64; m];
        let mut b_col_exp = alloc::vec![0i32; n];
        let mut b_col_norm = alloc::vec![0.0_f64; n];
        let mut a_col_rel = alloc::vec![0.0_f64; k];
        let mut b_row_rel = alloc::vec![0.0_f64; k];

        let stats = scan_ab_f64(
            a,
            b,
            self,
            &mut a_row_exp,
            &mut a_row_norm,
            &mut b_col_exp,
            &mut b_col_norm,
            &mut a_col_rel,
            &mut b_row_rel,
        );

        self.decide_from_stats(m, k, n, alpha, mode, None, 10, &stats)
    }
}
