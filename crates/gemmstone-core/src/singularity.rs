//! Shared singularity-localization and approximate-nullspace witness diagnostics for dense and
//! sparse direct factorizations.
#![forbid(unsafe_code)]

use crate::{Arithmetic, Float, KernelReal, KernelScalar, Zero};
use alloc::vec::Vec;

/// Ranked offending row or column index extracted from an approximate left or right nullspace
/// vector.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffendingIndex<R: KernelReal> {
    /// Original 0-based row or column index in the input matrix.
    pub index: usize,
    /// Absolute entry magnitude `|v[index]|` in the normalized witness vector.
    pub magnitude: R,
    /// Relative magnitude `|v[index]| / ||v||_∞` in `[0, 1]`.
    pub relative_magnitude: R,
}

/// Configuration for [`SingularityWitness`] inverse-iteration nullspace localization.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingularityOptions {
    /// Number of shifted inverse-iteration steps used to isolate the right and left nullspace
    /// vectors (typically `2..=4`, default `3`).
    pub inverse_iterations: usize,
    /// Optional relative diagonal regularization shift `σ` applied during shifted inverse
    /// iteration (when `None`, defaults to an adaptive precision-scaled shift).
    pub relative_shift: Option<f64>,
    /// Maximum number of top ranked offending rows and columns returned in
    /// [`SingularityWitness::top_rows`] and [`SingularityWitness::top_columns`] (default `16`).
    pub max_ranked: usize,
    /// Relative magnitude cutoff (`|v_i| >= support_threshold * ||v||_∞`) used to filter
    /// significant offending indices (default `1e-3`).
    pub support_threshold: f64,
}

impl Default for SingularityOptions {
    #[inline]
    fn default() -> Self {
        Self {
            inverse_iterations: 3,
            relative_shift: None,
            max_ranked: 16,
            support_threshold: 1e-3,
        }
    }
}

/// Approximate right and left nullspace witness diagnosing why a matrix is singular or
/// numerically rank-deficient.
///
/// For circuit MNA systems (`G v = i`), the right nullspace vector `v` (`||A v|| << ||A|| ||v||`)
/// highlights floating high-impedance subnetworks (variables that can shift together without
/// violating KCL), while the left nullspace vector `u` (`||Aᴴ u|| << ||A|| ||u||`) highlights
/// redundant KCL equations or inconsistent ideal voltage-source loops.
#[derive(Clone, Debug, PartialEq)]
pub struct SingularityWitness<T: KernelScalar> {
    /// 0-based pivot index where singularity was detected (or the dominant offending index if
    /// localized directly without a failing pivot).
    pub failing_pivot: usize,
    /// Unit-norm approximate right nullspace vector `v` (`||v||_2 == 1`) minimizing `||A v||_2`.
    pub right_nullspace: Vec<T>,
    /// Unit-norm approximate left nullspace vector `u` (`||u||_2 == 1`) minimizing `||Aᴴ u||_2`.
    pub left_nullspace: Vec<T>,
    /// Relative right nullspace residual `||A v||_2 / ||A||_F` (zero for an exact null vector).
    pub right_residual_ratio: T::Real,
    /// Relative left nullspace residual `||Aᴴ u||_2 / ||A||_F` (zero for an exact left null vector).
    pub left_residual_ratio: T::Real,
    /// Whether structural rank deficiency (an unmatched row/column in the sparsity pattern or an
    /// exact zero row/column) was detected prior to numeric inverse iteration.
    pub structurally_singular: bool,
    /// Top offending column/variable indices sorted by descending `|v[j]|`.
    pub top_columns: Vec<OffendingIndex<T::Real>>,
    /// Top offending row/equation indices sorted by descending `|u[i]|`.
    pub top_rows: Vec<OffendingIndex<T::Real>>,
}

impl<T: KernelScalar> SingularityWitness<T> {
    /// Return all column/variable indices whose right-nullspace entry satisfies
    /// `|v[j]| >= threshold * ||v||_∞`, ordered by descending magnitude.
    pub fn offending_columns(&self, threshold: T::Real) -> Vec<usize> {
        rank_vector_indices(&self.right_nullspace, usize::MAX, threshold)
            .into_iter()
            .map(|entry| entry.index)
            .collect()
    }

    /// Return all row/equation indices whose left-nullspace entry satisfies
    /// `|u[i]| >= threshold * ||u||_∞`, ordered by descending magnitude.
    pub fn offending_rows(&self, threshold: T::Real) -> Vec<usize> {
        rank_vector_indices(&self.left_nullspace, usize::MAX, threshold)
            .into_iter()
            .map(|entry| entry.index)
            .collect()
    }
}

/// Rank entries of a witness vector by descending magnitude, filtering by `relative_threshold` and
/// capping at `max_ranked`.
pub fn rank_vector_indices<T: KernelScalar>(
    vec: &[T],
    max_ranked: usize,
    relative_threshold: T::Real,
) -> Vec<OffendingIndex<T::Real>> {
    if vec.is_empty() || max_ranked == 0 {
        return Vec::new();
    }

    let mut max_abs = T::Real::ZERO;
    for &entry in vec {
        let mag = entry.abs();
        if mag > max_abs {
            max_abs = mag;
        }
    }

    if !max_abs.is_finite() || max_abs <= T::Real::ZERO {
        return Vec::new();
    }

    let cutoff = relative_threshold.max(T::Real::ZERO);
    let mut ranked = Vec::new();

    for (index, &entry) in vec.iter().enumerate() {
        let mag = entry.abs();
        let rel = mag / max_abs;

        if rel >= cutoff {
            ranked.push(OffendingIndex {
                index,
                magnitude: mag,
                relative_magnitude: rel,
            });
        }
    }

    ranked.sort_by(|a, b| {
        b.magnitude
            .partial_cmp(&a.magnitude)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.index.cmp(&b.index))
    });

    if ranked.len() > max_ranked {
        ranked.truncate(max_ranked);
    }

    ranked
}
