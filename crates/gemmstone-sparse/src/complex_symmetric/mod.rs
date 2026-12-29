//! Sparse complex-symmetric (`A = Aᵀ`, non-Hermitian) supernodal and Bunch–Kaufman `LDLᵀ` solver.
//!
//! Passive reciprocal RF networks (`.sp` / AC / harmonic-balance `Y`-matrices) and 3D-EM BEM/FEM
//! impedance matrices are **complex-symmetric** (`A = Aᵀ`, *not* Hermitian `A = Aᴴ`): imaginary
//! parts do not flip sign across the diagonal (`Y_ij = G_ij + j ω C_ij = Y_ji`).
//!
//! Storing only the lower triangular factor `L` and factoring `P A Pᵀ = L D Lᵀ` with complex
//! diagonal/block-diagonal `D` and **unconjugated** inner products, Schur updates, and triangular
//! solves cuts both factor storage and factorization FLOPs by roughly `2×` compared to general
//! unsymmetric complex `SparseLu`.
//!
//! ## Static Supernodal Fast Path vs. Dynamic Bunch–Kaufman `1 × 1` / `2 × 2` Pivoting
//! - [`SymbolicComplexSymmetric`] computes a symmetric fill-reducing ordering (`Ordering::Amd`,
//!   `Ordering::NestedDissection`, `Ordering::MultilevelNd`, `Ordering::Rcm`, or
//!   `Ordering::Natural`), elimination tree with
//!   post-ordering, exact lower-triangle CSC pattern of `L`, amalgamated supernodes, and
//!   pre-resolved input value gather maps so [`SparseComplexSymmetricLdlt::refactor`] needs zero
//!   symbolic rebuild across AC frequency sweeps.
//! - [`SparseComplexSymmetricLdlt`] first attempts the static BLAS-3 supernodal fast path (or
//!   simplicial fast path when supernodes are disabled or small), applying trailing Schur updates
//!   `A_t -= L_s1 D_ss L_s2ᵀ` via unconjugated `gemmstone_kernels::gemm_conj(..., Conj::No, ...,
//!   Conj::No, ...)`.
//! - If any static `1 × 1` pivot violates `|d_k| > pivot_threshold * col_scale` or
//!   `|d_k| > min_pivot_abs` (for instance on lossless resonant LC tanks, zero-diagonal ideal
//!   branches, or complex-symmetric cancellation), the solver cleanly switches to the dynamic
//!   sparse Bunch–Kaufman `1 × 1` / `2 × 2` complex-symmetric pivot engine with an explicit
//!   complex-symmetric `2 × 2` determinant guard (`|d_1 d_2 - e²| > τ max(|d_1|, |d_2|, |e|)²`).
//!
//! ## Lower-Triangle and Full-Symmetric Inputs
//! Both full symmetric compressed patterns (storing `A[i, j]` and `A[j, i]` with `A[i, j] ==
//! A[j, i]`, validated without conjugation) and single-triangle compressed patterns (lower-only or
//! upper-only) are accepted cleanly.
#![forbid(unsafe_code)]

mod bk;
mod etree;
mod factor;
mod llt;
mod supernodal;
mod symbolic;

pub use factor::{SparseComplexSymmetricLdlt, SparseComplexSymmetricLdltWorkspace};
pub use llt::{SparseComplexSymmetricLlt, SparseComplexSymmetricLltWorkspace};
pub use symbolic::SymbolicComplexSymmetric;

use crate::index::SparseIndex;
use crate::lu::Ordering;
use gemmstone_core::{Arithmetic, Complex, KernelReal, SolveError};

use self::symbolic::PermutedSymEntry;

const NONE: usize = usize::MAX;

/// Maximum columns in one amalgamated supernode.
const MAX_SUPERNODE_WIDTH: usize = 64;
/// Deterministic fixed multi-RHS column tile width for BLAS-3 supernodal solves.
const SUPERNODAL_SOLVE_RHS_BLK: usize = 4;

/// Configuration options for [`SymbolicComplexSymmetric`] and [`SparseComplexSymmetricLdlt`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexSymmetricOptions {
    /// Fill-reducing symmetric permutation policy (`Ordering::Amd` by default).
    ///
    /// Supports `Ordering::Natural`, `Ordering::Amd`, `Ordering::Rcm`,
    /// `Ordering::NestedDissection`, and `Ordering::MultilevelNd`. Unsymmetric orderings
    /// (`Colamd`, `Markowitz`) fall back to `Ordering::Amd` on the symmetrized graph.
    pub ordering: Ordering,
    /// Relative stability threshold in `[0.0, 1.0]` (default `0.01`).
    ///
    /// During static supernodal/simplicial `1 × 1` factorization, any pivot failing
    /// `|d_k| > pivot_threshold * col_scale` triggers a clean fallback to dynamic sparse
    /// Bunch–Kaufman `1 × 1` / `2 × 2` complex-symmetric pivoting with threshold
    /// `((1 + sqrt(17)) / 8) * pivot_threshold`.
    pub pivot_threshold: f64,
    /// Nonnegative finite absolute pivot floor (default `0.0`).
    pub min_pivot_abs: f64,
    /// Enable the BLAS-3 supernodal fast path when supernode amalgamation exposes dense fronts
    /// (default `true`).
    pub use_supernodal: bool,
}

impl Default for ComplexSymmetricOptions {
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
            pivot_threshold: 0.01,
            min_pivot_abs: 0.0,
            use_supernodal: true,
        }
    }
}

impl ComplexSymmetricOptions {
    /// Return a copy with `ordering` updated.
    #[inline]
    pub fn with_ordering(mut self, ordering: Ordering) -> Self {
        self.ordering = ordering;
        self
    }

    /// Return a copy with `pivot_threshold` updated.
    #[inline]
    pub fn with_pivot_threshold(mut self, pivot_threshold: f64) -> Self {
        self.pivot_threshold = pivot_threshold;
        self
    }

    /// Return a copy with `min_pivot_abs` updated.
    #[inline]
    pub fn with_min_pivot_abs(mut self, min_pivot_abs: f64) -> Self {
        self.min_pivot_abs = min_pivot_abs;
        self
    }

    /// Return a copy with `use_supernodal` updated.
    #[inline]
    pub fn with_use_supernodal(mut self, use_supernodal: bool) -> Self {
        self.use_supernodal = use_supernodal;
        self
    }

    /// Validate all configuration fields before symbolic analysis or numeric factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `pivot_threshold` is non-finite or outside
    /// `[0.0, 1.0]`, or if `min_pivot_abs` is non-finite or negative.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.pivot_threshold.is_finite()
            || self.pivot_threshold < 0.0
            || self.pivot_threshold > 1.0
        {
            return Err(SolveError::InvalidOption {
                name: "pivot_threshold",
                requirement: "finite and in [0.0, 1.0]",
            });
        }

        if !self.min_pivot_abs.is_finite() || self.min_pivot_abs < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "min_pivot_abs",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }
}

#[inline]
fn gather_sym_value<R: KernelReal, I: SparseIndex>(
    vals: &[Complex<R>],
    entry: &PermutedSymEntry<I>,
) -> Complex<R> {
    let v0 = vals[entry.src_offset];

    if entry.mirror_offset != NONE {
        let v1 = vals[entry.mirror_offset];

        if v0 == v1 {
            v0
        } else {
            let half = R::from_f64(0.5);
            v0.scale(half) + v1.scale(half)
        }
    } else {
        v0
    }
}
