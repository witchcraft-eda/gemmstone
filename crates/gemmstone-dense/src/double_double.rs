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

use crate::error::{Side, SolveError};
use crate::mat::Mat;
use alloc::{vec, vec::Vec};
use gemmstone_core::{MatrixView, One, Zero};

pub use broomstick_core::DoubleDouble;

/// Approximate machine epsilon of [`DoubleDouble`] (`2^-105 ≈ 2.465e-32`).
const DD_EPS: DoubleDouble = DoubleDouble::ONE.shifted(-105);

/// Safe underflow floor well inside the full-precision normal range of [`DoubleDouble`].
const DD_SMALL_NUM: DoubleDouble = DoubleDouble::ONE.shifted(-900);

/// Scaling factor `2^-480` used by [`dd_lanv2`] to guard `2 × 2` norms against overflow.
const DD_SAFMN2: DoubleDouble = DoubleDouble::ONE.shifted(-480);

/// Inverse scaling factor `2^480` paired with [`DD_SAFMN2`].
const DD_SAFMX2: DoubleDouble = DoubleDouble::ONE.shifted(480);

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

// ============================================================================
// DdLu: Partial-pivoting LU factorization (P A = L U)
// ============================================================================

/// Extended-precision `~105`-bit LU factorization with partial pivoting (`P A = L U`).
///
/// The combined factor matrix stores the strict lower triangle of unit-diagonal `L` below the
/// main diagonal and the upper-triangular factor `U` on and above the main diagonal. The row
/// permutation slice [`Self::pivots`] satisfies `(P A)[(i, j)] = A[(pivots[i], j)]`.
#[derive(Clone, Debug)]
pub struct DdLu {
    factors: Mat<DoubleDouble>,
    pivots: Vec<usize>,
    row_swaps: usize,
}

impl DdLu {
    /// Compute the partial-pivoting LU factorization `P A = L U` of square matrix `a`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if any
    /// entry is non-finite, `SolveError::singular(k)` if column `k` has a zero pivot, or
    /// [`SolveError::OutOfRange`] if scaling a multiplier overflows.
    pub fn factor(a: MatrixView<'_, DoubleDouble>) -> Result<Self, SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = a.nrows();
        let mut factors = dd_copy_checked(a)?;
        let mut pivots: Vec<usize> = (0..n).collect();
        let mut row_swaps = 0usize;

        for k in 0..n {
            let mut piv_row = k;
            let mut max_abs = factors[(k, k)].abs();

            for r in (k + 1)..n {
                let candidate = factors[(r, k)].abs();

                if candidate > max_abs {
                    max_abs = candidate;
                    piv_row = r;
                }
            }

            if max_abs.is_zero() {
                return Err(SolveError::singular(k));
            }

            if piv_row != k {
                for c in 0..n {
                    let tmp = factors[(k, c)];
                    factors[(k, c)] = factors[(piv_row, c)];
                    factors[(piv_row, c)] = tmp;
                }

                pivots.swap(k, piv_row);
                row_swaps += 1;
            }

            let piv = factors[(k, k)];

            for i in (k + 1)..n {
                let mult = factors[(i, k)] / piv;

                if !dd_is_finite(mult) {
                    return Err(SolveError::OutOfRange);
                }

                factors[(i, k)] = mult;

                for j in (k + 1)..n {
                    let pivot_row_val = factors[(k, j)];
                    factors[(i, j)] -= mult * pivot_row_val;
                }
            }
        }

        Ok(Self {
            factors,
            pivots,
            row_swaps,
        })
    }

    /// Solve the linear system `A X = rhs` for all columns of `rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, or
    /// [`SolveError::OutOfRange`] if back-substitution overflows.
    pub fn solve(
        &self,
        rhs: MatrixView<'_, DoubleDouble>,
    ) -> Result<Mat<DoubleDouble>, SolveError> {
        let n = self.nrows();
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        for c in 0..nrhs {
            for r in 0..n {
                if !dd_is_finite(rhs[(r, c)]) {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let mut x = dd_zeros(n, nrhs)?;

        for c in 0..nrhs {
            for (i, &src_row) in self.pivots.iter().enumerate() {
                x[(i, c)] = rhs[(src_row, c)];
            }

            // Forward substitution: L y = P b (unit lower triangular).
            for i in 0..n {
                let mut sum = x[(i, c)];

                for j in 0..i {
                    sum -= self.factors[(i, j)] * x[(j, c)];
                }

                x[(i, c)] = sum;
            }

            // Backward substitution: U x = y.
            for i in (0..n).rev() {
                let mut sum = x[(i, c)];

                for j in (i + 1)..n {
                    sum -= self.factors[(i, j)] * x[(j, c)];
                }

                let val = sum / self.factors[(i, i)];

                if !dd_is_finite(val) {
                    return Err(SolveError::OutOfRange);
                }

                x[(i, c)] = val;
            }
        }

        Ok(x)
    }

    /// Solve the linear system `A x = rhs` for a single right-hand side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, or
    /// [`SolveError::OutOfRange`] if back-substitution overflows.
    pub fn solve_vec(&self, rhs: &[DoubleDouble]) -> Result<Vec<DoubleDouble>, SolveError> {
        let n = self.nrows();

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        for &v in rhs {
            if !dd_is_finite(v) {
                return Err(SolveError::NonFinite);
            }
        }

        let mut x = vec![DoubleDouble::ZERO; n];

        for (i, &src_row) in self.pivots.iter().enumerate() {
            x[i] = rhs[src_row];
        }

        for i in 0..n {
            let mut sum = x[i];

            for (j, &xj) in x.iter().enumerate().take(i) {
                sum -= self.factors[(i, j)] * xj;
            }

            x[i] = sum;
        }

        for i in (0..n).rev() {
            let mut sum = x[i];

            for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                sum -= self.factors[(i, j)] * xj;
            }

            let val = sum / self.factors[(i, i)];

            if !dd_is_finite(val) {
                return Err(SolveError::OutOfRange);
            }

            x[i] = val;
        }

        Ok(x)
    }

    /// Solve the transposed linear system `A^T X = rhs` for all columns of `rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, or
    /// [`SolveError::OutOfRange`] if triangular substitution overflows.
    pub fn solve_trans(
        &self,
        rhs: MatrixView<'_, DoubleDouble>,
    ) -> Result<Mat<DoubleDouble>, SolveError> {
        let n = self.nrows();
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        for c in 0..nrhs {
            for r in 0..n {
                if !dd_is_finite(rhs[(r, c)]) {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let mut x = dd_zeros(n, nrhs)?;
        let mut work = vec![DoubleDouble::ZERO; n];

        for c in 0..nrhs {
            // Forward substitution: U^T y = b.
            for i in 0..n {
                let mut sum = rhs[(i, c)];

                for (j, &yj) in work.iter().enumerate().take(i) {
                    sum -= self.factors[(j, i)] * yj;
                }

                let val = sum / self.factors[(i, i)];

                if !dd_is_finite(val) {
                    return Err(SolveError::OutOfRange);
                }

                work[i] = val;
            }

            // Backward substitution: L^T z = y (unit upper triangular).
            for i in (0..n).rev() {
                let mut sum = work[i];

                for (j, &zj) in work.iter().enumerate().skip(i + 1) {
                    sum -= self.factors[(j, i)] * zj;
                }

                work[i] = sum;
            }

            // Scatter inverse row permutation: P X = z => X[pivots[i]] = z[i].
            for (i, &dst_row) in self.pivots.iter().enumerate() {
                x[(dst_row, c)] = work[i];
            }
        }

        Ok(x)
    }

    /// Compute the explicit matrix inverse `A^-1` by solving `A X = I`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if solving overflows, or an allocation error if the
    /// identity or result matrix cannot be allocated.
    pub fn inverse(&self) -> Result<Mat<DoubleDouble>, SolveError> {
        let eye = dd_identity(self.nrows())?;

        self.solve(eye.view())
    }

    /// Compute `det(A)` from the diagonal of `U` and the row-swap parity.
    pub fn determinant(&self) -> DoubleDouble {
        let n = self.nrows();
        let mut det = if self.row_swaps.is_multiple_of(2) {
            DoubleDouble::ONE
        } else {
            -DoubleDouble::ONE
        };

        for i in 0..n {
            det *= self.factors[(i, i)];
        }

        det
    }

    /// Matrix order `n`.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.factors.nrows()
    }

    /// Composed row permutation vector `pivots` satisfying `(P A)[(i, j)] = A[(pivots[i], j)]`.
    #[inline]
    #[must_use]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Combined packed `L \ U` factor matrix.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, DoubleDouble> {
        self.factors.view()
    }
}

// ============================================================================
// DdCholesky: Symmetric positive-definite Cholesky factorization
// ============================================================================

/// Extended-precision `~105`-bit Cholesky factorization (`A = L L^T` for [`Side::Lower`] or
/// `A = U^T U` for [`Side::Upper`]).
#[derive(Clone, Debug)]
pub struct DdCholesky {
    factor: Mat<DoubleDouble>,
    side: Side,
}

impl DdCholesky {
    /// Compute the Cholesky factorization of symmetric positive-definite matrix `a`, reading only
    /// the triangle selected by `side` and zeroing the strict opposite triangle in the stored
    /// factor.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if an
    /// entry in the active triangle is non-finite, `SolveError::not_positive_definite(k)` if
    /// leading pivot `k` is non-positive, or [`SolveError::OutOfRange`] if scaling overflows.
    pub fn factor(a: MatrixView<'_, DoubleDouble>, side: Side) -> Result<Self, SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = a.nrows();
        let mut factor = dd_zeros(n, n)?;

        match side {
            Side::Lower => {
                for j in 0..n {
                    for i in j..n {
                        let v = a[(i, j)];

                        if !dd_is_finite(v) {
                            return Err(SolveError::NonFinite);
                        }

                        factor[(i, j)] = v;
                    }
                }

                for j in 0..n {
                    let mut diag = factor[(j, j)];

                    for k in 0..j {
                        let ljk = factor[(j, k)];
                        diag -= ljk * ljk;
                    }

                    if !dd_is_finite(diag) {
                        return Err(SolveError::NonFinite);
                    }

                    if diag <= DoubleDouble::ZERO {
                        return Err(SolveError::not_positive_definite(j));
                    }

                    let ljj = diag.sqrt();
                    factor[(j, j)] = ljj;

                    for i in (j + 1)..n {
                        let mut sum = factor[(i, j)];

                        for k in 0..j {
                            sum -= factor[(i, k)] * factor[(j, k)];
                        }

                        let val = sum / ljj;

                        if !dd_is_finite(val) {
                            return Err(SolveError::OutOfRange);
                        }

                        factor[(i, j)] = val;
                    }
                }
            }
            Side::Upper => {
                for j in 0..n {
                    for i in 0..=j {
                        let v = a[(i, j)];

                        if !dd_is_finite(v) {
                            return Err(SolveError::NonFinite);
                        }

                        factor[(i, j)] = v;
                    }
                }

                for i in 0..n {
                    let mut diag = factor[(i, i)];

                    for k in 0..i {
                        let uki = factor[(k, i)];
                        diag -= uki * uki;
                    }

                    if !dd_is_finite(diag) {
                        return Err(SolveError::NonFinite);
                    }

                    if diag <= DoubleDouble::ZERO {
                        return Err(SolveError::not_positive_definite(i));
                    }

                    let uii = diag.sqrt();
                    factor[(i, i)] = uii;

                    for j in (i + 1)..n {
                        let mut sum = factor[(i, j)];

                        for k in 0..i {
                            sum -= factor[(k, i)] * factor[(k, j)];
                        }

                        let val = sum / uii;

                        if !dd_is_finite(val) {
                            return Err(SolveError::OutOfRange);
                        }

                        factor[(i, j)] = val;
                    }
                }
            }
        }

        Ok(Self { factor, side })
    }

    /// Solve the SPD linear system `A X = rhs` for all columns of `rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, or
    /// [`SolveError::OutOfRange`] if triangular substitution overflows.
    pub fn solve(
        &self,
        rhs: MatrixView<'_, DoubleDouble>,
    ) -> Result<Mat<DoubleDouble>, SolveError> {
        let n = self.nrows();
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        let mut x = dd_copy_checked(rhs)?;

        match self.side {
            Side::Lower => {
                for c in 0..nrhs {
                    // Forward substitution: L y = b.
                    for i in 0..n {
                        let mut sum = x[(i, c)];

                        for j in 0..i {
                            sum -= self.factor[(i, j)] * x[(j, c)];
                        }

                        let val = sum / self.factor[(i, i)];

                        if !dd_is_finite(val) {
                            return Err(SolveError::OutOfRange);
                        }

                        x[(i, c)] = val;
                    }

                    // Backward substitution: L^T x = y.
                    for i in (0..n).rev() {
                        let mut sum = x[(i, c)];

                        for j in (i + 1)..n {
                            sum -= self.factor[(j, i)] * x[(j, c)];
                        }

                        let val = sum / self.factor[(i, i)];

                        if !dd_is_finite(val) {
                            return Err(SolveError::OutOfRange);
                        }

                        x[(i, c)] = val;
                    }
                }
            }
            Side::Upper => {
                for c in 0..nrhs {
                    // Forward substitution: U^T y = b.
                    for i in 0..n {
                        let mut sum = x[(i, c)];

                        for j in 0..i {
                            sum -= self.factor[(j, i)] * x[(j, c)];
                        }

                        let val = sum / self.factor[(i, i)];

                        if !dd_is_finite(val) {
                            return Err(SolveError::OutOfRange);
                        }

                        x[(i, c)] = val;
                    }

                    // Backward substitution: U x = y.
                    for i in (0..n).rev() {
                        let mut sum = x[(i, c)];

                        for j in (i + 1)..n {
                            sum -= self.factor[(i, j)] * x[(j, c)];
                        }

                        let val = sum / self.factor[(i, i)];

                        if !dd_is_finite(val) {
                            return Err(SolveError::OutOfRange);
                        }

                        x[(i, c)] = val;
                    }
                }
            }
        }

        Ok(x)
    }

    /// Solve the SPD linear system `A x = rhs` for a single right-hand side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, or
    /// [`SolveError::OutOfRange`] if triangular substitution overflows.
    pub fn solve_vec(&self, rhs: &[DoubleDouble]) -> Result<Vec<DoubleDouble>, SolveError> {
        let n = self.nrows();

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        for &v in rhs {
            if !dd_is_finite(v) {
                return Err(SolveError::NonFinite);
            }
        }

        let mut x = rhs.to_vec();

        match self.side {
            Side::Lower => {
                for i in 0..n {
                    let mut sum = x[i];

                    for (j, &xj) in x.iter().enumerate().take(i) {
                        sum -= self.factor[(i, j)] * xj;
                    }

                    let val = sum / self.factor[(i, i)];

                    if !dd_is_finite(val) {
                        return Err(SolveError::OutOfRange);
                    }

                    x[i] = val;
                }

                for i in (0..n).rev() {
                    let mut sum = x[i];

                    for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                        sum -= self.factor[(j, i)] * xj;
                    }

                    let val = sum / self.factor[(i, i)];

                    if !dd_is_finite(val) {
                        return Err(SolveError::OutOfRange);
                    }

                    x[i] = val;
                }
            }
            Side::Upper => {
                for i in 0..n {
                    let mut sum = x[i];

                    for (j, &xj) in x.iter().enumerate().take(i) {
                        sum -= self.factor[(j, i)] * xj;
                    }

                    let val = sum / self.factor[(i, i)];

                    if !dd_is_finite(val) {
                        return Err(SolveError::OutOfRange);
                    }

                    x[i] = val;
                }

                for i in (0..n).rev() {
                    let mut sum = x[i];

                    for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                        sum -= self.factor[(i, j)] * xj;
                    }

                    let val = sum / self.factor[(i, i)];

                    if !dd_is_finite(val) {
                        return Err(SolveError::OutOfRange);
                    }

                    x[i] = val;
                }
            }
        }

        Ok(x)
    }

    /// Borrow the triangular Cholesky factor (`L` for [`Side::Lower`], `U` for [`Side::Upper`]).
    #[inline]
    pub fn factor_matrix(&self) -> MatrixView<'_, DoubleDouble> {
        self.factor.view()
    }

    /// Which triangle was factored.
    #[inline]
    #[must_use]
    pub fn side(&self) -> Side {
        self.side
    }

    /// Matrix order `n`.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.factor.nrows()
    }
}

// ============================================================================
// Householder helper shared by DdQr, DdSvd, and DdSchur
// ============================================================================

/// Compute an overflow-safe real Householder reflector `H = I - tau * v * v^T` on
/// `mat[row_start..m, col]` in place, overwriting `mat[(row_start, col)]` with `beta` and
/// `mat[(row_start + 1)..m, col]` with `v[1..]` (implicit `v[0] = 1`), and returning `tau`.
fn dd_householder_column(
    mat: &mut Mat<DoubleDouble>,
    row_start: usize,
    col: usize,
) -> Result<DoubleDouble, SolveError> {
    let m = mat.nrows();

    if row_start >= m {
        return Ok(DoubleDouble::ZERO);
    }

    let x0 = mat[(row_start, col)];
    let mut tail_scale = DoubleDouble::ZERO;

    for r in (row_start + 1)..m {
        let a = mat[(r, col)].abs();

        if a > tail_scale {
            tail_scale = a;
        }
    }

    if tail_scale.is_zero() {
        return Ok(DoubleDouble::ZERO);
    }

    let full_scale = dd_max(tail_scale, x0.abs());
    let pow2 = dd_pow2_exponent(full_scale);

    let scale_down = |v: DoubleDouble| -> DoubleDouble {
        if let Some(exp) = pow2 {
            v.shifted(-exp)
        } else {
            v / full_scale
        }
    };

    let scale_up = |v: DoubleDouble| -> DoubleDouble {
        if let Some(exp) = pow2 {
            v.shifted(exp)
        } else {
            v * full_scale
        }
    };

    let mut sum_sq = DoubleDouble::ZERO;

    for r in row_start..m {
        let s = scale_down(mat[(r, col)]);
        sum_sq += s * s;
    }

    let norm_s = sum_sq.sqrt();
    let x0_s = scale_down(x0);
    let beta_s = if x0_s >= DoubleDouble::ZERO {
        -norm_s
    } else {
        norm_s
    };
    let beta = scale_up(beta_s);

    if !dd_is_finite(beta) || beta.is_zero() {
        return Err(SolveError::OutOfRange);
    }

    let v0_s = x0_s - beta_s;
    let tau = (beta_s - x0_s) / beta_s;

    if !dd_is_finite(tau) {
        return Err(SolveError::OutOfRange);
    }

    mat[(row_start, col)] = beta;

    for r in (row_start + 1)..m {
        let xr_s = scale_down(mat[(r, col)]);
        let v_r = xr_s / v0_s;

        if !dd_is_finite(v_r) {
            return Err(SolveError::OutOfRange);
        }

        mat[(r, col)] = v_r;
    }

    Ok(tau)
}

/// Apply `H = I - tau * v * v^T` from the left to `mat[row_start..m, col_start..col_end]`,
/// reading `v[1..]` from `v_source[(row_start + 1)..m, v_col]` with implicit `v[0] = 1`.
fn dd_apply_householder_left_in_place(
    mat: &mut Mat<DoubleDouble>,
    row_start: usize,
    v_col: usize,
    tau: DoubleDouble,
    col_start: usize,
    col_end: usize,
) {
    if tau.is_zero() {
        return;
    }

    let m = mat.nrows();

    for c in col_start..col_end {
        let mut dot = mat[(row_start, c)];

        for r in (row_start + 1)..m {
            dot += mat[(r, v_col)] * mat[(r, c)];
        }

        let w = tau * dot;
        mat[(row_start, c)] -= w;

        for r in (row_start + 1)..m {
            let vr = mat[(r, v_col)];
            mat[(r, c)] -= w * vr;
        }
    }
}

/// Accumulate thin orthogonal `Q` (`m × k`) from `k` Householder reflectors stored below the
/// diagonal of `work` (`m × n`) with reflector scalars `taus[0..k]`.
fn dd_accumulate_q_thin(
    work: &Mat<DoubleDouble>,
    taus: &[DoubleDouble],
    m: usize,
    k: usize,
) -> Result<Mat<DoubleDouble>, SolveError> {
    let mut q = Mat::try_from_fn(m, k, |r, c| {
        if r == c {
            DoubleDouble::ONE
        } else {
            DoubleDouble::ZERO
        }
    })?;

    for j in (0..k).rev() {
        let tau = taus[j];

        if tau.is_zero() {
            continue;
        }

        for c in j..k {
            let mut dot = q[(j, c)];

            for r in (j + 1)..m {
                dot += work[(r, j)] * q[(r, c)];
            }

            let w = tau * dot;
            q[(j, c)] -= w;

            for r in (j + 1)..m {
                q[(r, c)] -= w * work[(r, j)];
            }
        }
    }

    Ok(q)
}

// ============================================================================
// DdQr: Thin Householder QR factorization (A = Q R)
// ============================================================================

/// Extended-precision `~105`-bit thin Householder QR factorization (`A = Q R`).
///
/// For an `m × n` matrix `A` with `k = min(m, n)`, [`Self::q`] is `m × k` with orthonormal
/// columns (`Q^T Q = I_k`) and [`Self::r`] is `k × n` upper trapezoidal, satisfying `Q R = A`
/// for tall (`m > n`), square (`m == n`), and wide (`m < n`) inputs alike.
#[derive(Clone, Debug)]
pub struct DdQr {
    q: Mat<DoubleDouble>,
    r: Mat<DoubleDouble>,
}

impl DdQr {
    /// Compute the thin Householder QR factorization `A = Q R` of `a` (`m × n`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `a` contains non-finite entries,
    /// [`SolveError::OutOfRange`] if reflector normalization overflows, or an allocation error if
    /// factor storage cannot be allocated.
    pub fn factor(a: MatrixView<'_, DoubleDouble>) -> Result<Self, SolveError> {
        let (m, n) = a.shape();
        let k = m.min(n);
        let mut work = dd_copy_checked(a)?;
        let mut taus = vec![DoubleDouble::ZERO; k];

        for (j, tau_slot) in taus.iter_mut().enumerate() {
            let tau = dd_householder_column(&mut work, j, j)?;
            *tau_slot = tau;
            dd_apply_householder_left_in_place(&mut work, j, j, tau, j + 1, n);
        }

        let r = Mat::try_from_fn(k, n, |row, col| {
            if row <= col {
                work[(row, col)]
            } else {
                DoubleDouble::ZERO
            }
        })?;

        let q = dd_accumulate_q_thin(&work, &taus, m, k)?;

        Ok(Self { q, r })
    }

    /// Borrow the thin orthogonal factor `Q` (`m × min(m, n)`).
    #[inline]
    pub fn q(&self) -> MatrixView<'_, DoubleDouble> {
        self.q.view()
    }

    /// Borrow the upper-trapezoidal factor `R` (`min(m, n) × n`).
    #[inline]
    pub fn r(&self) -> MatrixView<'_, DoubleDouble> {
        self.r.view()
    }

    /// Solve the full-column-rank linear least-squares problem `min_X ‖A X - rhs‖_F` (`m >= n`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `m < n` or `rhs.nrows() != m`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, `SolveError::singular(i)`
    /// if `R[(i, i)] == 0`, or [`SolveError::OutOfRange`] if back-substitution overflows.
    pub fn solve_least_squares(
        &self,
        rhs: MatrixView<'_, DoubleDouble>,
    ) -> Result<Mat<DoubleDouble>, SolveError> {
        let m = self.nrows();
        let n = self.ncols();
        let nrhs = rhs.ncols();

        if m < n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (m, n),
            });
        }

        if rhs.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, nrhs),
                actual: rhs.shape(),
            });
        }

        for c in 0..nrhs {
            for r in 0..m {
                if !dd_is_finite(rhs[(r, c)]) {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let mut x = dd_matmul_trans(self.q.view(), true, rhs, false)?;

        for c in 0..nrhs {
            for i in (0..n).rev() {
                let diag = self.r[(i, i)];

                if diag.is_zero() {
                    return Err(SolveError::singular(i));
                }

                let mut sum = x[(i, c)];

                for j in (i + 1)..n {
                    sum -= self.r[(i, j)] * x[(j, c)];
                }

                let val = sum / diag;

                if !dd_is_finite(val) {
                    return Err(SolveError::OutOfRange);
                }

                x[(i, c)] = val;
            }
        }

        Ok(x)
    }

    /// Number of rows `m` of the factored matrix.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.q.nrows()
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.r.ncols()
    }
}

// ============================================================================
// DdSvd: Preconditioned one-sided Jacobi SVD (A = U Σ V^T)
// ============================================================================

/// Column-pivoted QR outputs `(Q, R, perm)` for internal [`DdSvd`] preconditioning.
struct DdColPivQrParts {
    q: Mat<DoubleDouble>,
    r: Mat<DoubleDouble>,
    perm: Vec<usize>,
}

/// Internal `(U, sigma, V_or_Vt)` factorization parts for [`DdSvd`].
struct DdSvdParts {
    u: Mat<DoubleDouble>,
    sigma: Vec<DoubleDouble>,
    v_mat: Mat<DoubleDouble>,
}

/// Column-pivoted thin Householder QR (`A Π = Q R`) used to precondition [`DdSvd`].
fn dd_col_piv_qr(a: &Mat<DoubleDouble>) -> Result<DdColPivQrParts, SolveError> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let mut work = a.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut taus = vec![DoubleDouble::ZERO; k];

    for (j, tau_slot) in taus.iter_mut().enumerate() {
        let mut piv_col = j;
        let mut max_norm = dd_col_norm(&work, j, j);

        for c in (j + 1)..n {
            let candidate = dd_col_norm(&work, c, j);

            if candidate > max_norm {
                max_norm = candidate;
                piv_col = c;
            }
        }

        if piv_col != j {
            for r in 0..m {
                let tmp = work[(r, j)];
                work[(r, j)] = work[(r, piv_col)];
                work[(r, piv_col)] = tmp;
            }

            perm.swap(j, piv_col);
        }

        if max_norm.is_zero() {
            break;
        }

        let tau = dd_householder_column(&mut work, j, j)?;
        *tau_slot = tau;
        dd_apply_householder_left_in_place(&mut work, j, j, tau, j + 1, n);
    }

    let r = Mat::try_from_fn(k, n, |row, col| {
        if row <= col {
            work[(row, col)]
        } else {
            DoubleDouble::ZERO
        }
    })?;

    let q = dd_accumulate_q_thin(&work, &taus, m, k)?;

    Ok(DdColPivQrParts { q, r, perm })
}

/// Complete columns `filled..n` of an `n × n` matrix `u` to an orthonormal basis of `R^n` using
/// two-pass reorthogonalized modified Gram–Schmidt on canonical basis vectors.
fn dd_complete_orthonormal_columns(u: &mut Mat<DoubleDouble>, mut filled: usize) {
    let n = u.nrows();
    let mut candidate = vec![DoubleDouble::ZERO; n];
    let threshold = DoubleDouble::from(0.1);

    for e_idx in 0..n {
        if filled >= n {
            break;
        }

        candidate.fill(DoubleDouble::ZERO);
        candidate[e_idx] = DoubleDouble::ONE;

        // Two passes of modified Gram–Schmidt guarantee `< 1e-31` orthogonality.
        for _ in 0..2 {
            for col in 0..filled {
                let mut dot = DoubleDouble::ZERO;

                for (r, &cr) in candidate.iter().enumerate() {
                    dot += u[(r, col)] * cr;
                }

                for (r, cr) in candidate.iter_mut().enumerate() {
                    *cr -= dot * u[(r, col)];
                }
            }
        }

        let norm = dd_vec_norm(&candidate);

        if norm > threshold {
            for (r, &cr) in candidate.iter().enumerate() {
                u[(r, filled)] = cr / norm;
            }

            filled += 1;
        }
    }
}

/// Compute the one-sided Hestenes–Jacobi SVD of square `n × n` matrix `b`: `b = U Σ V^T`.
fn dd_one_sided_jacobi_square(mut b: Mat<DoubleDouble>) -> Result<DdSvdParts, SolveError> {
    let n = b.nrows();
    let mut v = dd_identity(n)?;

    if n == 0 {
        return Ok(DdSvdParts {
            u: dd_zeros(0, 0)?,
            sigma: Vec::new(),
            v_mat: v,
        });
    }

    let base_tol = DoubleDouble::from(4.0) * DoubleDouble::from(n as f64).sqrt() * DD_EPS;
    let relaxed_tol = DoubleDouble::from(16.0) * DoubleDouble::from(n as f64) * DD_EPS;
    let max_sweeps = 60usize;
    let mut col_norms: Vec<DoubleDouble> = (0..n).map(|j| dd_col_norm(&b, j, 0)).collect();
    let mut converged = false;

    for sweep in 0..max_sweeps {
        let active_tol = if sweep < 30 { base_tol } else { relaxed_tol };
        let mut rotated = false;

        for p in 0..n {
            for q in (p + 1)..n {
                let np = col_norms[p];
                let nq = col_norms[q];

                if np.is_zero() || nq.is_zero() {
                    continue;
                }

                // Compute exact normalized cosine cos(phi) = (b_p / np) . (b_q / nq).
                let mut cos_phi = DoubleDouble::ZERO;

                for r in 0..n {
                    cos_phi += (b[(r, p)] / np) * (b[(r, q)] / nq);
                }

                if cos_phi.abs() <= active_tol {
                    continue;
                }

                rotated = true;

                // Overflow-safe Jacobi angle from `t^2 + 2 * zeta * t - 1 = 0`.
                let (r_ratio, neg_zeta) = if np >= nq {
                    (nq / np, cos_phi >= DoubleDouble::ZERO)
                } else {
                    (np / nq, cos_phi < DoubleDouble::ZERO)
                };

                let num = (DoubleDouble::ONE - r_ratio) * (DoubleDouble::ONE + r_ratio);
                let abs_den = (r_ratio * cos_phi.abs()).shifted(1);
                let abs_t = if num.is_zero() {
                    DoubleDouble::ONE
                } else if abs_den > DoubleDouble::ZERO && num <= abs_den.shifted(180) {
                    let abs_zeta = num / abs_den;
                    DoubleDouble::ONE / (abs_zeta + DoubleDouble::ONE.hypot(abs_zeta))
                } else {
                    abs_den / num.shifted(1)
                };

                let t = if neg_zeta { -abs_t } else { abs_t };
                let c = DoubleDouble::ONE / DoubleDouble::ONE.hypot(t);
                let s = c * t;

                for r in 0..n {
                    let bp = b[(r, p)];
                    let bq = b[(r, q)];
                    b[(r, p)] = c * bp - s * bq;
                    b[(r, q)] = s * bp + c * bq;
                }

                for r in 0..n {
                    let vp = v[(r, p)];
                    let vq = v[(r, q)];
                    v[(r, p)] = c * vp - s * vq;
                    v[(r, q)] = s * vp + c * vq;
                }

                col_norms[p] = dd_col_norm(&b, p, 0);
                col_norms[q] = dd_col_norm(&b, q, 0);
            }
        }

        if !rotated {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(SolveError::ConvergenceFailure);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &c_idx| {
        col_norms[c_idx]
            .partial_cmp(&col_norms[a])
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut sigma = vec![DoubleDouble::ZERO; n];
    let mut u = dd_zeros(n, n)?;
    let mut v_sorted = dd_zeros(n, n)?;
    let mut nonzero_count = 0usize;

    for (dst, &src) in order.iter().enumerate() {
        let s_val = col_norms[src];
        sigma[dst] = s_val;

        for r in 0..n {
            v_sorted[(r, dst)] = v[(r, src)];
        }

        if s_val > DoubleDouble::ZERO {
            for r in 0..n {
                u[(r, dst)] = b[(r, src)] / s_val;
            }

            nonzero_count += 1;
        }
    }

    if nonzero_count < n {
        dd_complete_orthonormal_columns(&mut u, nonzero_count);
    }

    Ok(DdSvdParts {
        u,
        sigma,
        v_mat: v_sorted,
    })
}

/// Core thin SVD for tall or square matrices (`m >= n`): `A = U Σ V^T`.
fn dd_svd_tall(a: MatrixView<'_, DoubleDouble>) -> Result<DdSvdParts, SolveError> {
    let (m, n) = a.shape();

    if n == 0 {
        return Ok(DdSvdParts {
            u: dd_zeros(m, 0)?,
            sigma: Vec::new(),
            v_mat: dd_zeros(0, 0)?,
        });
    }

    let mut work = dd_copy_checked(a)?;
    let mut max_abs = DoubleDouble::ZERO;

    for c in 0..n {
        for r in 0..m {
            let v = work[(r, c)].abs();

            if v > max_abs {
                max_abs = v;
            }
        }
    }

    if max_abs.is_zero() {
        let u = Mat::try_from_fn(m, n, |r, c| {
            if r == c {
                DoubleDouble::ONE
            } else {
                DoubleDouble::ZERO
            }
        })?;

        return Ok(DdSvdParts {
            u,
            sigma: vec![DoubleDouble::ZERO; n],
            v_mat: dd_identity(n)?,
        });
    }

    // Power-of-two scaling eliminates intermediate overflow/underflow with zero rounding error.
    let scale_exp = dd_pow2_exponent(max_abs).unwrap_or(0);

    if scale_exp != 0 {
        for c in 0..n {
            for r in 0..m {
                work[(r, c)] = work[(r, c)].shifted(-scale_exp);
            }
        }
    }

    // Drmač–Veselić double-QR preconditioning:
    // 1. A Π = Q_0 R_0 (column-pivoted QR grades the rows of R_0).
    let DdColPivQrParts { q: q0, r: r0, perm } = dd_col_piv_qr(&work)?;

    // 2. R_0^T = Q_1 R_1 => R_0 = R_1^T Q_1^T (columns of L_1 = R_1^T are graded and nearly orthogonal).
    let r0_t = r0.transpose();
    let qr1 = DdQr::factor(r0_t.view())?;
    let l1 = qr1.r().to_owned_transpose();

    // 3. One-sided Hestenes–Jacobi on square L_1: L_1 = U_j Σ V_j^T.
    let DdSvdParts {
        u: u_j,
        mut sigma,
        v_mat: v_j,
    } = dd_one_sided_jacobi_square(l1)?;

    // 4. Assemble U = Q_0 U_j and V^T = (Q_1 V_j)^T Π^T.
    let u = dd_matmul(q0.view(), u_j.view())?;
    let w = dd_matmul(qr1.q(), v_j.view())?;
    let mut vt = dd_zeros(n, n)?;

    for (j, &orig_col) in perm.iter().enumerate() {
        for i in 0..n {
            vt[(i, orig_col)] = w[(j, i)];
        }
    }

    if scale_exp != 0 {
        for s in &mut sigma {
            *s = s.shifted(scale_exp);

            if !dd_is_finite(*s) {
                return Err(SolveError::OutOfRange);
            }
        }
    }

    Ok(DdSvdParts {
        u,
        sigma,
        v_mat: vt,
    })
}

/// Helper trait for transposing a [`MatrixView<'_, DoubleDouble>`] into an owned [`Mat`].
trait MatrixViewTransposeExt {
    fn to_owned_transpose(&self) -> Mat<DoubleDouble>;
}

impl MatrixViewTransposeExt for MatrixView<'_, DoubleDouble> {
    fn to_owned_transpose(&self) -> Mat<DoubleDouble> {
        Mat::from_fn(self.ncols(), self.nrows(), |r, c| self[(c, r)])
    }
}

/// Extended-precision `~105`-bit thin singular value decomposition (`A = U Σ V^T`).
///
/// For an `m × n` matrix `A` with `k = min(m, n)`, [`Self::u`] is `m × k`, [`Self::vt`] is
/// `k × n`, and [`Self::singular_values`] holds the `k` non-negative singular values in
/// descending order. Computed via Drmač–Veselić double-QR preconditioning followed by one-sided
/// Hestenes–Jacobi rotations in [`DoubleDouble`] precision.
#[derive(Clone, Debug)]
pub struct DdSvd {
    u: Mat<DoubleDouble>,
    singular_values: Vec<DoubleDouble>,
    vt: Mat<DoubleDouble>,
}

impl DdSvd {
    /// Compute the thin SVD `A = U Σ V^T` of `a` (`m × n`, supporting both `m >= n` and `m < n`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `a` contains non-finite entries,
    /// [`SolveError::ConvergenceFailure`] if Jacobi iteration fails to converge,
    /// [`SolveError::OutOfRange`] if scaling overflows, or an allocation error if storage cannot
    /// be allocated.
    pub fn compute(a: MatrixView<'_, DoubleDouble>) -> Result<Self, SolveError> {
        let (m, n) = a.shape();

        if m >= n {
            let DdSvdParts {
                u,
                sigma: singular_values,
                v_mat: vt,
            } = dd_svd_tall(a)?;

            Ok(Self {
                u,
                singular_values,
                vt,
            })
        } else {
            // Wide matrix: factor A^T = U_t Σ V_t^T, then A = V_t Σ U_t^T.
            let a_t = a.to_owned_transpose();
            let DdSvdParts {
                u: u_t,
                sigma: singular_values,
                v_mat: vt_t,
            } = dd_svd_tall(a_t.view())?;
            let u = vt_t.transpose();
            let vt = u_t.transpose();

            Ok(Self {
                u,
                singular_values,
                vt,
            })
        }
    }

    /// Borrow the thin left singular vector matrix `U` (`m × min(m, n)`).
    #[inline]
    pub fn u(&self) -> MatrixView<'_, DoubleDouble> {
        self.u.view()
    }

    /// Borrow the descending non-negative singular values (`len == min(m, n)`).
    #[inline]
    #[must_use]
    pub fn singular_values(&self) -> &[DoubleDouble] {
        &self.singular_values
    }

    /// Borrow the thin transposed right singular vector matrix `V^T` (`min(m, n) × n`).
    #[inline]
    pub fn vt(&self) -> MatrixView<'_, DoubleDouble> {
        self.vt.view()
    }

    /// Number of rows `m` of the factored matrix.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.u.nrows()
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.vt.ncols()
    }

    /// Reconstruct `U Σ V^T` in [`DoubleDouble`] precision.
    #[must_use]
    pub fn reconstruct(&self) -> Mat<DoubleDouble> {
        let m = self.u.nrows();
        let n = self.vt.ncols();
        let k = self.singular_values.len();

        Mat::from_fn(m, n, |r, c| {
            let mut acc = DoubleDouble::ZERO;

            for (p, &sigma) in self.singular_values.iter().enumerate().take(k) {
                acc += (self.u[(r, p)] * sigma) * self.vt[(p, c)];
            }

            acc
        })
    }

    /// Compute the Moore–Penrose minimum-norm least-squares solution `X = V_r Σ_r^-1 U_r^T rhs`.
    ///
    /// Singular values `σ_i <= rcond * σ_0` are truncated; when `rcond` is `None`, defaults to
    /// `max(m, n) * 2^-105`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `rcond` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, or
    /// [`SolveError::OutOfRange`] if scaling by `1 / σ_i` overflows.
    pub fn solve_min_norm(
        &self,
        rhs: MatrixView<'_, DoubleDouble>,
        rcond: Option<DoubleDouble>,
    ) -> Result<Mat<DoubleDouble>, SolveError> {
        let m = self.nrows();
        let n = self.ncols();
        let nrhs = rhs.ncols();

        let rcond_val = match rcond {
            Some(rc) => {
                if !dd_is_finite(rc) || rc < DoubleDouble::ZERO {
                    return Err(SolveError::InvalidOption {
                        name: "rcond",
                        requirement: "finite and >= 0",
                    });
                }

                rc
            }
            None => DoubleDouble::from(m.max(n).max(1) as f64) * DD_EPS,
        };

        if rhs.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, nrhs),
                actual: rhs.shape(),
            });
        }

        for c in 0..nrhs {
            for r in 0..m {
                if !dd_is_finite(rhs[(r, c)]) {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let Some(&s_max) = self.singular_values.first() else {
            return dd_zeros(n, nrhs);
        };

        if s_max.is_zero() {
            return dd_zeros(n, nrhs);
        }

        let cutoff = s_max * rcond_val;
        let rank = self
            .singular_values
            .iter()
            .take_while(|&&s| s > cutoff && s > DoubleDouble::ZERO)
            .count();

        if rank == 0 {
            return dd_zeros(n, nrhs);
        }

        let mut projected = dd_zeros(rank, nrhs)?;

        for c in 0..nrhs {
            for (i, &sigma) in self.singular_values.iter().enumerate().take(rank) {
                let mut dot = DoubleDouble::ZERO;

                for r in 0..m {
                    dot += self.u[(r, i)] * rhs[(r, c)];
                }

                let scaled = dot / sigma;

                if !dd_is_finite(scaled) {
                    return Err(SolveError::OutOfRange);
                }

                projected[(i, c)] = scaled;
            }
        }

        let mut x = dd_zeros(n, nrhs)?;

        for c in 0..nrhs {
            for r in 0..n {
                let mut acc = DoubleDouble::ZERO;

                for i in 0..rank {
                    acc += self.vt[(i, r)] * projected[(i, c)];
                }

                if !dd_is_finite(acc) {
                    return Err(SolveError::OutOfRange);
                }

                x[(r, c)] = acc;
            }
        }

        Ok(x)
    }

    /// 2-norm condition number `κ_2(A) = σ_max / σ_min` (`+inf` when singular or zero, `1` when
    /// empty).
    pub fn cond_2(&self) -> DoubleDouble {
        let Some(&s_max) = self.singular_values.first() else {
            return DoubleDouble::ONE;
        };

        let s_min = *self.singular_values.last().expect("non-empty");

        if s_max.is_zero() || s_min <= DoubleDouble::ZERO {
            return DoubleDouble::from(f64::INFINITY);
        }

        s_max / s_min
    }
}

// ============================================================================
// DdSchur: Real Schur decomposition via Hessenberg + Francis double-shift QR
// ============================================================================

/// Compute a 2- or 3-element real Householder reflector `(v, tau, alpha)` in [`DoubleDouble`]
/// mapping `x[0..nr]` to `[alpha, 0, ...]` via `(I - tau * v * v^T) x`.
fn dd_householder_small(
    x: &[DoubleDouble; 3],
    nr: usize,
) -> ([DoubleDouble; 3], DoubleDouble, DoubleDouble) {
    let mut scale = dd_max(x[0].abs(), x[1].abs());

    if nr == 3 {
        scale = dd_max(scale, x[2].abs());
    }

    if scale.is_zero() {
        return (
            [DoubleDouble::ZERO; 3],
            DoubleDouble::ZERO,
            DoubleDouble::ZERO,
        );
    }

    let x0 = x[0] / scale;
    let x1 = x[1] / scale;
    let x2 = if nr == 3 {
        x[2] / scale
    } else {
        DoubleDouble::ZERO
    };

    let tail_sq = x1 * x1 + x2 * x2;

    if tail_sq.is_zero() {
        return ([DoubleDouble::ZERO; 3], DoubleDouble::ZERO, x[0]);
    }

    let norm = (x0 * x0 + tail_sq).sqrt();
    let beta = if x0 >= DoubleDouble::ZERO {
        -norm
    } else {
        norm
    };
    let v0 = x0 - beta;
    let vtv = v0 * v0 + tail_sq;
    let tau = DoubleDouble::from(2.0) / vtv;

    ([v0, x1, x2], tau, scale * beta)
}

/// Canonical `2 × 2` real Schur standardization (`LAPACK dlanv2`) in [`DoubleDouble`] precision.
///
/// Computes orthogonal `G = [[cs, sn], [-sn, cs]]` such that
/// `G [[a, b], [c, d]] G^T = [[aa, bb], [cc, dd]]`, guaranteeing either:
/// - Real eigenvalues with `cc == 0`, OR
/// - Complex conjugate pair with `aa == dd`, `bb != 0`, `cc != 0`, and opposite signs on `bb`, `cc`.
fn dd_lanv2(
    mut a: DoubleDouble,
    mut b: DoubleDouble,
    mut c: DoubleDouble,
    mut d: DoubleDouble,
) -> (
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
) {
    if c.is_zero() {
        return (
            DoubleDouble::ONE,
            DoubleDouble::ZERO,
            a,
            b,
            DoubleDouble::ZERO,
            d,
        );
    }

    if b.is_zero() {
        return (
            DoubleDouble::ZERO,
            DoubleDouble::ONE,
            d,
            -c,
            DoubleDouble::ZERO,
            a,
        );
    }

    let same_sign_bc = (b >= DoubleDouble::ZERO) == (c >= DoubleDouble::ZERO);

    if a == d && !same_sign_bc {
        return (DoubleDouble::ONE, DoubleDouble::ZERO, a, b, c, d);
    }

    let max_abs = dd_max(dd_max(a.abs(), b.abs()), dd_max(c.abs(), d.abs()));
    let rescale_exp = if max_abs.rounded() > 1.0e200 {
        a = a.shifted(-3);
        b = b.shifted(-3);
        c = c.shifted(-3);
        d = d.shifted(-3);
        3
    } else {
        0
    };

    let mut temp = a - d;
    let p = temp.halved();
    let ab = b.abs();
    let ac = c.abs();
    let bcmax = dd_max(ab, ac);
    let bcmis = if same_sign_bc {
        dd_min(ab, ac)
    } else {
        -dd_min(ab, ac)
    };
    let scale = dd_max(p.abs(), bcmax);
    let z = (p / scale) * p + (bcmax / scale) * bcmis;

    if z >= DoubleDouble::from(4.0) * DD_EPS * scale {
        // Real eigenvalues: compute exact upper-triangular entries and rotation.
        let root = scale.sqrt() * z.sqrt();
        let z_shifted = if p >= DoubleDouble::ZERO {
            p + root
        } else {
            p - root
        };
        a = d + z_shifted;
        d -= (bcmax / z_shifted) * bcmis;
        let tau = c.hypot(z_shifted);
        let cs = z_shifted / tau;
        let sn = c / tau;
        b -= c;
        c = DoubleDouble::ZERO;

        return (
            cs,
            sn,
            a.shifted(rescale_exp),
            b.shifted(rescale_exp),
            c,
            d.shifted(rescale_exp),
        );
    }

    // Complex conjugate or near-coincident real pair: equalize diagonal `a == d`.
    let mut sigma = b + c;

    for _ in 0..20 {
        let sc = dd_max(temp.abs(), sigma.abs());

        if sc >= DD_SAFMX2 {
            sigma *= DD_SAFMN2;
            temp *= DD_SAFMN2;
        } else if sc <= DD_SAFMN2 && sc > DoubleDouble::ZERO {
            sigma *= DD_SAFMX2;
            temp *= DD_SAFMX2;
        } else {
            break;
        }
    }

    let p_scaled = temp.halved();
    let tau = sigma.hypot(temp);

    if tau.is_zero() {
        let mid = (a + d).halved();

        return (
            DoubleDouble::ONE,
            DoubleDouble::ZERO,
            mid.shifted(rescale_exp),
            b.shifted(rescale_exp),
            c.shifted(rescale_exp),
            mid.shifted(rescale_exp),
        );
    }

    let mut cs = ((DoubleDouble::ONE + sigma.abs() / tau).halved()).sqrt();
    let sn_mag = -p_scaled / (tau * cs);
    let mut sn = if sigma >= DoubleDouble::ZERO {
        sn_mag
    } else {
        -sn_mag
    };

    // Compute [aa, bb; cc, dd] = [a, b; c, d] * [cs, -sn; sn, cs]
    let aa = a * cs + b * sn;
    let bb = -a * sn + b * cs;
    let cc = c * cs + d * sn;
    let dd = -c * sn + d * cs;

    // Compute [a, b; c, d] = [cs, sn; -sn, cs] * [aa, bb; cc, dd]
    a = aa * cs + cc * sn;
    b = bb * cs + dd * sn;
    c = -aa * sn + cc * cs;
    d = -bb * sn + dd * cs;

    let mid = (a + d).halved();
    a = mid;
    d = mid;

    if !c.is_zero() {
        if !b.is_zero() {
            if (b >= DoubleDouble::ZERO) == (c >= DoubleDouble::ZERO) {
                // Actually real eigenvalues: compose a second rotation to zero `c`.
                let sab = b.abs().sqrt();
                let sac = c.abs().sqrt();
                let p_eig = if c >= DoubleDouble::ZERO {
                    sab * sac
                } else {
                    -(sab * sac)
                };
                let inv_tau = DoubleDouble::ONE / (b + c).abs().sqrt();

                a = mid + p_eig;
                d = mid - p_eig;
                b -= c;
                c = DoubleDouble::ZERO;

                let cs1 = sab * inv_tau;
                let sn1 = sac * inv_tau;
                let new_cs = cs * cs1 - sn * sn1;
                sn = cs * sn1 + sn * cs1;
                cs = new_cs;
            }
        } else {
            b = -c;
            c = DoubleDouble::ZERO;
            let old_cs = cs;
            cs = -sn;
            sn = old_cs;
        }
    }

    (
        cs,
        sn,
        a.shifted(rescale_exp),
        b.shifted(rescale_exp),
        c.shifted(rescale_exp),
        d.shifted(rescale_exp),
    )
}

/// Apply [`dd_lanv2`] similarity standardization to the `2 × 2` block at `(k, k + 1)`.
fn dd_standardize_2x2(h: &mut Mat<DoubleDouble>, q: &mut Mat<DoubleDouble>, k: usize, n: usize) {
    let (cs, sn, aa, bb, cc, dd) =
        dd_lanv2(h[(k, k)], h[(k, k + 1)], h[(k + 1, k)], h[(k + 1, k + 1)]);

    if !(sn.is_zero() && cs == DoubleDouble::ONE) {
        // Left-multiply rows (k, k + 1) of H across trailing columns by G.
        for col in (k + 2)..n {
            let x = h[(k, col)];
            let y = h[(k + 1, col)];
            h[(k, col)] = cs * x + sn * y;
            h[(k + 1, col)] = -sn * x + cs * y;
        }

        // Right-multiply columns (k, k + 1) of H across leading rows by G^T.
        for row in 0..k {
            let x = h[(row, k)];
            let y = h[(row, k + 1)];
            h[(row, k)] = cs * x + sn * y;
            h[(row, k + 1)] = -sn * x + cs * y;
        }

        // Accumulate Q <- Q * G^T.
        for row in 0..n {
            let x = q[(row, k)];
            let y = q[(row, k + 1)];
            q[(row, k)] = cs * x + sn * y;
            q[(row, k + 1)] = -sn * x + cs * y;
        }
    }

    h[(k, k)] = aa;
    h[(k, k + 1)] = bb;
    h[(k + 1, k)] = cc;
    h[(k + 1, k + 1)] = dd;
}

/// Reduce square matrix `h` to upper Hessenberg form `Q_0^T A Q_0` in place, accumulating `q`.
fn dd_hessenberg_reduce(
    h: &mut Mat<DoubleDouble>,
    q: &mut Mat<DoubleDouble>,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let mut v_tail = vec![DoubleDouble::ZERO; n];

    for k in 0..n.saturating_sub(2) {
        let tau = dd_householder_column(h, k + 1, k)?;

        if tau.is_zero() {
            continue;
        }

        for r in (k + 2)..n {
            v_tail[r] = h[(r, k)];
            h[(r, k)] = DoubleDouble::ZERO;
        }

        // Left update: H[(k+1)..n, (k+1)..n] <- (I - tau v v^T) H[(k+1)..n, (k+1)..n].
        for c in (k + 1)..n {
            let mut dot = h[(k + 1, c)];

            for (r, &vr) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                dot += vr * h[(r, c)];
            }

            let w = tau * dot;
            h[(k + 1, c)] -= w;

            for (r, &vr) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                h[(r, c)] -= w * vr;
            }
        }

        // Right update: H[0..n, (k+1)..n] <- H[0..n, (k+1)..n] (I - tau v v^T).
        for r in 0..n {
            let mut dot = h[(r, k + 1)];

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                dot += h[(r, c)] * vc;
            }

            let w = tau * dot;
            h[(r, k + 1)] -= w;

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                h[(r, c)] -= w * vc;
            }
        }

        // Accumulate Q <- Q (I - tau v v^T).
        for r in 0..n {
            let mut dot = q[(r, k + 1)];

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                dot += q[(r, c)] * vc;
            }

            let w = tau * dot;
            q[(r, k + 1)] -= w;

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                q[(r, c)] -= w * vc;
            }
        }
    }

    Ok(())
}

/// Francis double-shift implicit QR iteration (`dlahqr`) in [`DoubleDouble`] precision.
fn dd_schur_iterate(
    h: &mut Mat<DoubleDouble>,
    q: &mut Mat<DoubleDouble>,
    scale_exp: i32,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let defl_tol = DoubleDouble::from(4.0) * DD_EPS;
    let dat1 = DoubleDouble::from(0.75);
    let dat2 = DoubleDouble::from(-0.4375);
    let alt1 = DoubleDouble::from(0.618_033_988_749_894_9);
    let alt2 = DoubleDouble::from(-0.381_966_011_250_105_1);
    let max_total_iter = 120 * n.max(10);
    let mut total_iter = 0usize;
    let mut iter_block = 0usize;
    let mut iu = n - 1;

    while iu > 0 {
        let mut l = 0usize;

        for i in (1..=iu).rev() {
            let sub = h[(i, i - 1)].abs();

            if sub <= DD_SMALL_NUM {
                h[(i, i - 1)] = DoubleDouble::ZERO;
                l = i;
                break;
            }

            let mut tst = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();

            if tst.is_zero() {
                if i >= 2 {
                    tst += h[(i - 1, i - 2)].abs();
                }

                if i + 1 < n {
                    tst += h[(i + 1, i)].abs();
                }
            }

            if sub <= dd_max(defl_tol * tst, DD_SMALL_NUM) {
                h[(i, i - 1)] = DoubleDouble::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu -= 1;
            iter_block = 0;
            continue;
        }

        if l == iu - 1 {
            dd_standardize_2x2(h, q, l, n);

            if l == 0 {
                break;
            }

            iu = l - 1;
            iter_block = 0;
            continue;
        }

        iter_block += 1;
        total_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let (h11, h22, h12, h21) = if iter_block.is_multiple_of(10) {
            let s = h[(iu, iu - 1)].abs() + h[(iu - 1, iu - 2)].abs();
            let diag = dat1 * s + h[(iu, iu)];
            (diag, diag, dat2 * s, s)
        } else if iter_block % 20 == 15 {
            let s = h[(iu, iu - 1)].abs() + h[(iu - 1, iu - 2)].abs();
            let diag = alt1 * s + h[(iu, iu)];
            (diag, diag, alt2 * s, s)
        } else if iter_block % 10 == 5 {
            let s = h[(l + 1, l)].abs() + h[(l + 2, l + 1)].abs();
            let diag = dat1 * s + h[(l, l)];
            (diag, diag, dat2 * s, s)
        } else {
            (
                h[(iu - 1, iu - 1)],
                h[(iu, iu)],
                h[(iu - 1, iu)],
                h[(iu, iu - 1)],
            )
        };

        let mut m = l;
        let mut v = [DoubleDouble::ZERO; 3];

        for cand in (l..=(iu - 2)).rev() {
            let h00 = h[(cand, cand)];
            let h01 = h[(cand, cand + 1)];
            let h10 = h[(cand + 1, cand)];
            let s = h11 - h00;
            let t = h22 - h00;
            let q_val = h[(cand + 1, cand + 1)] - h00 - s - t;
            let r = h[(cand + 2, cand + 1)];

            let m_scale = dd_max(
                dd_max(dd_max(s.abs(), t.abs()), dd_max(h12.abs(), h21.abs())),
                dd_max(dd_max(h10.abs(), h01.abs()), dd_max(q_val.abs(), r.abs())),
            );

            let (p_s, q_s, r_s) = if m_scale.is_zero() {
                (DoubleDouble::ONE, DoubleDouble::ZERO, DoubleDouble::ZERO)
            } else {
                let ss = s / m_scale;
                let ts = t / m_scale;
                let h12s = h12 / m_scale;
                let h21s = h21 / m_scale;
                let h10s = h10 / m_scale;
                let h01s = h01 / m_scale;
                let qs = q_val / m_scale;
                let rs = r / m_scale;

                (ss * ts - h12s * h21s + h01s * h10s, qs * h10s, rs * h10s)
            };

            let sum = p_s.abs() + q_s.abs() + r_s.abs();

            if !dd_is_finite(sum) {
                return Err(SolveError::NonFinite);
            }

            if sum.is_zero() {
                v = [DoubleDouble::ONE, DoubleDouble::ZERO, DoubleDouble::ZERO];
            } else {
                v = [p_s / sum, q_s / sum, r_s / sum];
            }

            m = cand;

            if cand == l {
                break;
            }

            let lhs = h[(cand, cand - 1)].abs() * (v[1].abs() + v[2].abs());
            let rhs = DD_EPS
                * v[0].abs()
                * (h[(cand - 1, cand - 1)].abs() + h00.abs() + h[(cand + 1, cand + 1)].abs());

            if lhs <= rhs {
                break;
            }
        }

        for k in m..iu {
            let nr = (iu - k + 1).min(3);

            if k > m {
                v[0] = h[(k, k - 1)];
                v[1] = h[(k + 1, k - 1)];
                v[2] = if nr == 3 {
                    h[(k + 2, k - 1)]
                } else {
                    DoubleDouble::ZERO
                };
            }

            let (refl, tau, alpha) = dd_householder_small(&v, nr);

            if tau.is_zero() {
                continue;
            }

            if k > m {
                h[(k, k - 1)] = alpha;
                h[(k + 1, k - 1)] = DoubleDouble::ZERO;

                if nr == 3 {
                    h[(k + 2, k - 1)] = DoubleDouble::ZERO;
                }
            } else if m > l {
                let factor = DoubleDouble::ONE - tau * refl[0] * refl[0];
                h[(m, m - 1)] *= factor;
            }

            if nr == 3 {
                let (v0, v1, v2) = (refl[0], refl[1], refl[2]);
                let (t0, t1, t2) = (tau * v0, tau * v1, tau * v2);

                for c in k..n {
                    let dot = h[(k, c)] * v0 + h[(k + 1, c)] * v1 + h[(k + 2, c)] * v2;
                    h[(k, c)] -= dot * t0;
                    h[(k + 1, c)] -= dot * t1;
                    h[(k + 2, c)] -= dot * t2;
                }

                let r_end = (k + 4).min(iu + 1);

                for r in 0..r_end {
                    let dot = h[(r, k)] * v0 + h[(r, k + 1)] * v1 + h[(r, k + 2)] * v2;
                    h[(r, k)] -= dot * t0;
                    h[(r, k + 1)] -= dot * t1;
                    h[(r, k + 2)] -= dot * t2;
                }

                for r in 0..n {
                    let dot = q[(r, k)] * v0 + q[(r, k + 1)] * v1 + q[(r, k + 2)] * v2;
                    q[(r, k)] -= dot * t0;
                    q[(r, k + 1)] -= dot * t1;
                    q[(r, k + 2)] -= dot * t2;
                }
            } else {
                let (v0, v1) = (refl[0], refl[1]);
                let (t0, t1) = (tau * v0, tau * v1);

                for c in k..n {
                    let dot = h[(k, c)] * v0 + h[(k + 1, c)] * v1;
                    h[(k, c)] -= dot * t0;
                    h[(k + 1, c)] -= dot * t1;
                }

                let r_end = iu + 1;

                for r in 0..r_end {
                    let dot = h[(r, k)] * v0 + h[(r, k + 1)] * v1;
                    h[(r, k)] -= dot * t0;
                    h[(r, k + 1)] -= dot * t1;
                }

                for r in 0..n {
                    let dot = q[(r, k)] * v0 + q[(r, k + 1)] * v1;
                    q[(r, k)] -= dot * t0;
                    q[(r, k + 1)] -= dot * t1;
                }
            }
        }
    }

    // Zero strict lower triangle below the first subdiagonal and unscale T.
    for i in 0..n {
        for j in 0..n {
            if i > j + 1 {
                h[(i, j)] = DoubleDouble::ZERO;
            } else if scale_exp != 0 {
                let scaled = h[(i, j)].shifted(scale_exp);

                if !dd_is_finite(scaled) {
                    return Err(SolveError::OutOfRange);
                }

                h[(i, j)] = scaled;
            }
        }
    }

    // Re-check standardized 2x2 blocks after rescaling.
    let mut i = 0usize;

    while i + 1 < n {
        if !h[(i + 1, i)].is_zero() {
            if h[(i, i + 1)].is_zero() {
                dd_standardize_2x2(h, q, i, n);
            }

            i += 2;
        } else {
            i += 1;
        }
    }

    Ok(())
}

/// Extended-precision `~105`-bit real Schur decomposition (`A = Q T Q^T`).
///
/// [`Self::q`] is orthogonal (`Q^T Q = I`) and [`Self::t`] is real quasi-upper-triangular with
/// `1 × 1` blocks for real eigenvalues and standardized `2 × 2` blocks for complex-conjugate
/// eigenvalue pairs.
#[derive(Clone, Debug)]
pub struct DdSchur {
    q: Mat<DoubleDouble>,
    t: Mat<DoubleDouble>,
}

impl DdSchur {
    /// Compute the real Schur decomposition `A = Q T Q^T` of square matrix `a`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if `a`
    /// contains non-finite entries, [`SolveError::ConvergenceFailure`] if Francis QR iteration
    /// does not converge, or [`SolveError::OutOfRange`] if scaling overflows.
    pub fn compute(a: MatrixView<'_, DoubleDouble>) -> Result<Self, SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = a.nrows();

        if n == 0 {
            return Ok(Self {
                q: dd_zeros(0, 0)?,
                t: dd_zeros(0, 0)?,
            });
        }

        let mut h = dd_copy_checked(a)?;
        let mut q = dd_identity(n)?;
        let mut max_abs = DoubleDouble::ZERO;
        let mut strictly_upper = true;

        for c in 0..n {
            for r in 0..n {
                let v = h[(r, c)];
                let a_abs = v.abs();

                if r > c && !v.is_zero() {
                    strictly_upper = false;
                }

                if a_abs > max_abs {
                    max_abs = a_abs;
                }
            }
        }

        if strictly_upper || max_abs.is_zero() {
            return Ok(Self { q, t: h });
        }

        let scale_exp = dd_pow2_exponent(max_abs).unwrap_or(0);

        if scale_exp != 0 {
            for c in 0..n {
                for r in 0..n {
                    h[(r, c)] = h[(r, c)].shifted(-scale_exp);
                }
            }
        }

        dd_hessenberg_reduce(&mut h, &mut q)?;
        dd_schur_iterate(&mut h, &mut q, scale_exp)?;

        Ok(Self { q, t: h })
    }

    /// Borrow the orthogonal Schur vector matrix `Q` (`A = Q T Q^T`).
    #[inline]
    pub fn q(&self) -> MatrixView<'_, DoubleDouble> {
        self.q.view()
    }

    /// Borrow the real quasi-upper-triangular Schur matrix `T`.
    #[inline]
    pub fn t(&self) -> MatrixView<'_, DoubleDouble> {
        self.t.view()
    }

    /// Extract all `n` eigenvalues as `(real, imag)` pairs from the `1 × 1` and `2 × 2` diagonal
    /// blocks of `T`.
    #[must_use]
    pub fn eigenvalues(&self) -> Vec<(DoubleDouble, DoubleDouble)> {
        let n = self.nrows();
        let mut out = Vec::with_capacity(n);
        let mut i = 0usize;

        while i < n {
            if i + 1 < n && !self.t[(i + 1, i)].is_zero() {
                let a = self.t[(i, i)];
                let b = self.t[(i, i + 1)];
                let c = self.t[(i + 1, i)];
                let d = self.t[(i + 1, i + 1)];
                let tr_half = (a + d).halved();
                let diff_half = (a - d).halved();
                let scale = dd_max(dd_max(diff_half.abs(), b.abs()), c.abs());

                if scale.is_zero() {
                    out.push((tr_half, DoubleDouble::ZERO));
                    out.push((tr_half, DoubleDouble::ZERO));
                } else {
                    let dh = diff_half / scale;
                    let bs = b / scale;
                    let cs = c / scale;
                    let disc = dh * dh + bs * cs;

                    if disc < DoubleDouble::ZERO {
                        let imag = scale * (-disc).sqrt();
                        out.push((tr_half, imag));
                        out.push((tr_half, -imag));
                    } else {
                        let root = scale * disc.sqrt();
                        out.push((tr_half + root, DoubleDouble::ZERO));
                        out.push((tr_half - root, DoubleDouble::ZERO));
                    }
                }

                i += 2;
            } else {
                out.push((self.t[(i, i)], DoubleDouble::ZERO));
                i += 1;
            }
        }

        out
    }

    /// Reconstruct `Q T Q^T` in [`DoubleDouble`] precision.
    #[must_use]
    pub fn reconstruct(&self) -> Mat<DoubleDouble> {
        let qt = dd_matmul(self.q.view(), self.t.view())
            .expect("Schur Q and T always have matching square dimensions");

        dd_matmul_trans(qt.view(), false, self.q.view(), true)
            .expect("Schur QT and Q^T always have matching square dimensions")
    }

    /// Matrix order `n`.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.t.nrows()
    }
}
