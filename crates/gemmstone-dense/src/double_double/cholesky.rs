//! Extended-precision `~105`-bit symmetric positive-definite Cholesky factorization.

use alloc::vec::Vec;
use gemmstone_core::{MatrixView, Zero};

use crate::error::{Side, SolveError};
use crate::mat::Mat;

use super::{DoubleDouble, dd_copy_checked, dd_is_finite, dd_zeros};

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
