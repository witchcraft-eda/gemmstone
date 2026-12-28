//! Extended-precision `~105`-bit thin Householder QR factorization (`A = Q R`).

use alloc::vec;
use gemmstone_core::{MatrixView, Zero};

use crate::error::SolveError;
use crate::mat::Mat;

use super::householder::{
    dd_accumulate_q_thin, dd_apply_householder_left_in_place, dd_householder_column,
};
use super::{DoubleDouble, dd_copy_checked, dd_is_finite, dd_matmul_trans};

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
