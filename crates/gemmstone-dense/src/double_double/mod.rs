//! Extended-precision `~105`-bit [`DoubleDouble`] dense factorizations and spectral solvers.
//!
//! Built on [`broomstick_core::DoubleDouble`] (paired `f64` compensated arithmetic with
//! approximately 106 bits of significand, `ε_dd ≈ 2^-105 ≈ 2.47e-32`), this module provides
//! standalone `#![no_std]` + `alloc` dense linear algebra routines capable of solving severely
//! ill-conditioned systems (`κ ~ 10^20..10^26`) where standard `f64` arithmetic loses all
//! significant digits:
//!
//! - [`DdLu`]: partial-pivoting LU factorization (`P A = L U`) with direct, transpose, inverse,
//!   and determinant routines.
//! - [`DdCholesky`]: symmetric positive-definite Cholesky factorization (`A = L L^T` or
//!   `A = U^T U`).
//! - [`DdQr`]: thin Householder QR factorization (`A = Q R`) and full-rank least-squares solver.
//! - [`DdSvd`]: preconditioned one-sided Jacobi SVD (`A = U Σ V^T`) with high relative accuracy
//!   even on extreme condition numbers, plus minimum-norm Moore–Penrose solves.
//! - [`DdSchur`]: Householder upper-Hessenberg reduction and Francis double-shift implicit QR
//!   iteration (`A = Q T Q^T`) with canonical `2 × 2` real Schur blocks.
#![forbid(unsafe_code)]

mod cholesky;
mod householder;
mod lu;
mod qr;
mod schur;
mod svd;

use crate::error::SolveError;
use crate::mat::Mat;
use gemmstone_core::{MatrixView, One, Zero};

pub use broomstick_core::DoubleDouble;
pub use cholesky::DdCholesky;
pub use lu::DdLu;
pub use qr::DdQr;
pub use schur::DdSchur;
pub use svd::DdSvd;

/// Approximate machine epsilon of [`DoubleDouble`] (`2^-105 ≈ 2.465e-32`).
const DD_EPS: DoubleDouble = DoubleDouble::ONE.shifted(-105);

/// Safe underflow floor well inside the full-precision normal range of [`DoubleDouble`].
const DD_SMALL_NUM: DoubleDouble = DoubleDouble::ONE.shifted(-900);

/// Return `true` iff both words of `x` are finite.
#[inline]
fn dd_is_finite(x: DoubleDouble) -> bool {
    x.rounded().is_finite() && x.lo().is_finite()
}

/// Return `true` iff either word of `x` is NaN.
#[inline]
fn dd_is_nan(x: DoubleDouble) -> bool {
    x.rounded().is_nan() || x.lo().is_nan()
}

/// Return the larger of `a` and `b`, propagating NaN if either operand is NaN.
#[inline]
fn dd_max(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
    if dd_is_nan(a) {
        return a;
    }

    if dd_is_nan(b) {
        return b;
    }

    if a >= b { a } else { b }
}

/// Return the smaller of `a` and `b`, propagating NaN if either operand is NaN.
#[inline]
fn dd_min(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
    if dd_is_nan(a) {
        return a;
    }

    if dd_is_nan(b) {
        return b;
    }

    if a <= b { a } else { b }
}

/// Extract an exact unbiased binary exponent for a positive finite [`DoubleDouble`] so that
/// `x.shifted(-exp)` lies cleanly near `[1, 2)` with zero rounding error.
#[inline]
fn dd_pow2_exponent(x: DoubleDouble) -> Option<i32> {
    let lead = x.rounded().abs();

    if !lead.is_finite() || lead == 0.0 {
        return None;
    }

    let bits = lead.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;

    if biased > 0 {
        Some(biased - 1023)
    } else {
        // Subnormal leading word: lift into normal range first, then extract exponent.
        let lifted = lead * DoubleDouble::ONE.shifted(100).rounded();
        let lifted_biased = ((lifted.to_bits() >> 52) & 0x7ff) as i32;

        Some(lifted_biased - 1023 - 100)
    }
}

/// Allocate an all-zero `rows × cols` [`Mat<DoubleDouble>`].
fn dd_zeros(rows: usize, cols: usize) -> Result<Mat<DoubleDouble>, SolveError> {
    Mat::try_from_fn(rows, cols, |_, _| DoubleDouble::ZERO).map_err(SolveError::from)
}

/// Allocate an `n × n` identity [`Mat<DoubleDouble>`].
fn dd_identity(n: usize) -> Result<Mat<DoubleDouble>, SolveError> {
    Mat::try_from_fn(n, n, |r, c| {
        if r == c {
            DoubleDouble::ONE
        } else {
            DoubleDouble::ZERO
        }
    })
    .map_err(SolveError::from)
}

/// Copy a matrix view while validating that every entry is finite.
fn dd_copy_checked(a: MatrixView<'_, DoubleDouble>) -> Result<Mat<DoubleDouble>, SolveError> {
    let (m, n) = a.shape();

    for c in 0..n {
        for r in 0..m {
            if !dd_is_finite(a[(r, c)]) {
                return Err(SolveError::NonFinite);
            }
        }
    }

    Mat::try_from_view(a).map_err(SolveError::from)
}

/// Compute the overflow- and underflow-safe Euclidean norm of a slice of [`DoubleDouble`] values.
fn dd_vec_norm(v: &[DoubleDouble]) -> DoubleDouble {
    let mut max_abs = DoubleDouble::ZERO;

    for &x in v {
        let a = x.abs();

        if dd_is_nan(a) || !a.rounded().is_finite() {
            return a;
        }

        if a > max_abs {
            max_abs = a;
        }
    }

    if max_abs.is_zero() {
        return DoubleDouble::ZERO;
    }

    if let Some(exp) = dd_pow2_exponent(max_abs) {
        let mut sum_sq = DoubleDouble::ZERO;

        for &x in v {
            let s = x.shifted(-exp);
            sum_sq += s * s;
        }

        sum_sq.sqrt().shifted(exp)
    } else {
        let mut sum_sq = DoubleDouble::ZERO;

        for &x in v {
            let s = x / max_abs;
            sum_sq += s * s;
        }

        sum_sq.sqrt() * max_abs
    }
}

/// Compute the overflow- and underflow-safe Euclidean norm of column `col` over rows `row_start..m`.
fn dd_col_norm(mat: &Mat<DoubleDouble>, col: usize, row_start: usize) -> DoubleDouble {
    let m = mat.nrows();
    let mut max_abs = DoubleDouble::ZERO;

    for r in row_start..m {
        let a = mat[(r, col)].abs();

        if dd_is_nan(a) || !a.rounded().is_finite() {
            return a;
        }

        if a > max_abs {
            max_abs = a;
        }
    }

    if max_abs.is_zero() {
        return DoubleDouble::ZERO;
    }

    if let Some(exp) = dd_pow2_exponent(max_abs) {
        let mut sum_sq = DoubleDouble::ZERO;

        for r in row_start..m {
            let s = mat[(r, col)].shifted(-exp);
            sum_sq += s * s;
        }

        sum_sq.sqrt().shifted(exp)
    } else {
        let mut sum_sq = DoubleDouble::ZERO;

        for r in row_start..m {
            let s = mat[(r, col)] / max_abs;
            sum_sq += s * s;
        }

        sum_sq.sqrt() * max_abs
    }
}

/// Convert a 64-bit signed integer to an exact [`DoubleDouble`] with zero rounding error.
#[inline]
pub fn dd_from_i64(value: i64) -> DoubleDouble {
    let hi = (value >> 32) as f64;
    let lo = (value as u32) as f64;

    DoubleDouble::from(hi).shifted(32) + DoubleDouble::from(lo)
}

/// Construct the rational value `numerator / denominator` to full `~106`-bit [`DoubleDouble`]
/// precision from exact 64-bit integers.
#[inline]
pub fn dd_rational(numerator: i64, denominator: i64) -> DoubleDouble {
    dd_from_i64(numerator) / dd_from_i64(denominator)
}

/// Construct the `n × n` Hilbert matrix `H[(i, j)] = 1 / (i + j + 1)` to full `~106`-bit
/// [`DoubleDouble`] precision.
pub fn dd_hilbert(n: usize) -> Mat<DoubleDouble> {
    Mat::from_fn(n, n, |i, j| {
        let denom = (i + j + 1) as i64;
        DoubleDouble::ONE / dd_from_i64(denom)
    })
}

/// Promote an `f64` matrix view into a [`Mat<DoubleDouble>`] with zero low words.
pub fn dd_mat_from_f64(a: MatrixView<'_, f64>) -> Mat<DoubleDouble> {
    let (m, n) = a.shape();

    Mat::from_fn(m, n, |r, c| DoubleDouble::from(a[(r, c)]))
}

/// Round each entry of a [`DoubleDouble`] matrix view down to its leading `f64` word.
pub fn dd_mat_to_f64(a: MatrixView<'_, DoubleDouble>) -> Mat<f64> {
    let (m, n) = a.shape();

    Mat::from_fn(m, n, |r, c| a[(r, c)].rounded())
}

/// Multiply two [`DoubleDouble`] matrices `C = A B` to full `~106`-bit precision.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `a.ncols() != b.nrows()`, or a shape/allocation
/// error if the output matrix cannot be allocated.
pub fn dd_matmul(
    a: MatrixView<'_, DoubleDouble>,
    b: MatrixView<'_, DoubleDouble>,
) -> Result<Mat<DoubleDouble>, SolveError> {
    dd_matmul_trans(a, false, b, false)
}

/// Multiply two [`DoubleDouble`] matrices `C = op(A) op(B)` where `trans_a` and `trans_b`
/// optionally transpose `A` and `B`.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if the inner dimensions of `op(A)` and `op(B)` do
/// not match, or a shape/allocation error if the output matrix cannot be allocated.
pub fn dd_matmul_trans(
    a: MatrixView<'_, DoubleDouble>,
    trans_a: bool,
    b: MatrixView<'_, DoubleDouble>,
    trans_b: bool,
) -> Result<Mat<DoubleDouble>, SolveError> {
    let (m, k_a) = if trans_a {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };

    let (k_b, n) = if trans_b {
        (b.ncols(), b.nrows())
    } else {
        (b.nrows(), b.ncols())
    };

    if k_a != k_b {
        return Err(SolveError::DimensionMismatch {
            expected: (k_a, n),
            actual: (k_b, n),
        });
    }

    let mut out = dd_zeros(m, n)?;

    for j in 0..n {
        for i in 0..m {
            let mut acc = DoubleDouble::ZERO;

            for p in 0..k_a {
                let lhs = if trans_a { a[(p, i)] } else { a[(i, p)] };
                let rhs = if trans_b { b[(j, p)] } else { b[(p, j)] };
                acc += lhs * rhs;
            }

            out[(i, j)] = acc;
        }
    }

    Ok(out)
}

/// Compute the overflow- and underflow-safe Frobenius norm `‖A‖_F` of a [`DoubleDouble`] matrix.
pub fn dd_frobenius_norm(a: MatrixView<'_, DoubleDouble>) -> DoubleDouble {
    let (m, n) = a.shape();
    let mut max_abs = DoubleDouble::ZERO;

    for c in 0..n {
        for r in 0..m {
            let v = a[(r, c)].abs();

            if dd_is_nan(v) || !v.rounded().is_finite() {
                return v;
            }

            if v > max_abs {
                max_abs = v;
            }
        }
    }

    if max_abs.is_zero() {
        return DoubleDouble::ZERO;
    }

    if let Some(exp) = dd_pow2_exponent(max_abs) {
        let mut sum_sq = DoubleDouble::ZERO;

        for c in 0..n {
            for r in 0..m {
                let s = a[(r, c)].shifted(-exp);
                sum_sq += s * s;
            }
        }

        sum_sq.sqrt().shifted(exp)
    } else {
        let mut sum_sq = DoubleDouble::ZERO;

        for c in 0..n {
            for r in 0..m {
                let s = a[(r, c)] / max_abs;
                sum_sq += s * s;
            }
        }

        sum_sq.sqrt() * max_abs
    }
}

/// Compute the maximum elementwise absolute difference `max_{i, j} |A[(i, j)] - B[(i, j)]|`.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `a` and `b` have different shapes.
pub fn dd_max_abs_diff(
    a: MatrixView<'_, DoubleDouble>,
    b: MatrixView<'_, DoubleDouble>,
) -> Result<DoubleDouble, SolveError> {
    if a.shape() != b.shape() {
        return Err(SolveError::DimensionMismatch {
            expected: a.shape(),
            actual: b.shape(),
        });
    }

    let (m, n) = a.shape();
    let mut max_diff = DoubleDouble::ZERO;

    for c in 0..n {
        for r in 0..m {
            let diff = (a[(r, c)] - b[(r, c)]).abs();

            if dd_is_nan(diff) {
                return Ok(diff);
            }

            if diff > max_diff {
                max_diff = diff;
            }
        }
    }

    Ok(max_diff)
}
