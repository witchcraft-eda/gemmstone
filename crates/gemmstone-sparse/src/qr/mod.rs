//! Generic sparse least squares by COLAMD-ordered elimination-tree supernodal / blocked
//! Householder QR over real and complex scalars (`f32`, `f64`, `Complex32`, `Complex64`),
//! with reusable [`SymbolicSparseQr`] analysis, [`SparseQrWorkspace`] zero-allocation
//! numerical refactorization, Compact-WY Level-3 BLAS frontal updates, `R`-factor extraction,
//! multi-RHS solves, and rank-deficiency detection.

mod factor;
mod householder;
mod solve;
mod symbolic;
#[cfg(test)]
mod tests;

pub use factor::{SparseQr, SparseQrWorkspace};
pub use symbolic::SymbolicSparseQr;

#[cfg(doc)]
use crate::SolveError;
#[cfg(doc)]
use gemmstone_core::NumericError;

const NONE: usize = usize::MAX;

/// Configuration options for [`SparseQr`] numeric factorization.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SparseQrOptions {
    /// Optional explicit absolute rank tolerance.
    ///
    /// When `None` (default), each column `k` uses an automatic pivot threshold
    /// `EPSILON * nonzero_rows * max_abs_col[k]`. When `Some(tol)`, every column uses
    /// `tol` directly. Must be finite and nonnegative when provided.
    pub rank_tolerance: Option<f64>,
    /// When `true`, factorization succeeds on rank-deficient matrices so [`SparseQr::rank`],
    /// [`SparseQr::is_full_rank`], and [`SparseQr::r_factor`] can be inspected. When `false`
    /// (default), rank-deficient matrices fail with [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`].
    pub allow_rank_deficient: bool,
}

impl SparseQrOptions {
    /// Construct options that allow rank-deficient factorizations for rank inspection and
    /// `R`-factor extraction.
    #[inline]
    pub fn rank_revealing() -> Self {
        Self {
            rank_tolerance: None,
            allow_rank_deficient: true,
        }
    }

    /// Set an explicit absolute rank tolerance.
    #[inline]
    pub fn with_rank_tolerance(mut self, tol: f64) -> Self {
        self.rank_tolerance = Some(tol);
        self
    }

    /// Configure whether factorization should succeed on rank-deficient inputs.
    #[inline]
    pub fn with_allow_rank_deficient(mut self, allow: bool) -> Self {
        self.allow_rank_deficient = allow;
        self
    }
}
