//! Extended-precision `~105`-bit partial-pivoting LU factorization (`P A = L U`).

use alloc::{vec, vec::Vec};
use gemmstone_core::{MatrixView, One, Zero};

use crate::error::SolveError;
use crate::mat::Mat;

use super::{DoubleDouble, dd_copy_checked, dd_identity, dd_is_finite, dd_zeros};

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
