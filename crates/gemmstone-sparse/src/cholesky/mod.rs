//! Sparse symmetric and Hermitian solvers with symbolic analysis, supernodal BLAS-3
//! numerical factorization, and allocation-free refactorization and solves.
//!
//! - [`SparseCholesky`] computes `P A Pᵀ = L Lᴴ` for positive definite matrices,
//!   automatically dispatching to a BLAS-3 supernodal kernel when supernode amalgamation
//!   exposes dense fronts (`avg_supernode_width >= 3`, `n >= 16`) and preserving the
//!   simplicial fast path on small or tree-like graphs.
//!   A nonpositive pivot produces [`gemmstone_core::NumericError::NotPositiveDefinite`].
//!   Inconsistent triangles or a non-real diagonal produce [`gemmstone_core::NumericError::NotHermitian`].
//! - [`SparseLdlt`] computes `P A Pᵀ = L D Lᴴ` with unit lower triangular `L`
//!   and block-diagonal `D` (`1 × 1` real and `2 × 2` Hermitian Bunch–Kaufman pivots),
//!   supporting positive-definite, quasi-definite, saddle-point, and general symmetric/Hermitian
//!   indefinite systems with supernodal static block updates and automatic `2 × 2` fallback.

pub(crate) mod multifrontal_bk;
pub(crate) mod numeric;
pub mod static_schedule;
mod workspace;
pub use workspace::*;
pub(crate) mod symbolic;

pub use crate::lu::{
    compressed_hermitian_norm_1, compressed_hermitian_norm_1_scratch_req,
    compressed_hermitian_norm_1_with_scratch,
};
pub use static_schedule::{
    DEFAULT_STATIC_SCHEDULE_LANES, DEFAULT_STATIC_SCHEDULE_ROW_TILE, LowerScatterEntry,
    StaticScheduleOptions, StaticScheduleWave, StaticSupernodalSchedule, SupernodalTask,
    SupernodalTaskKind, SupernodeLayoutInfo,
};
pub use symbolic::SymbolicCholesky;

use crate::lu::Ordering;

/// Configuration options for [`SymbolicCholesky::analyze`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CholeskyOptions {
    /// Fill-reducing symmetric permutation policy (`Ordering::Amd` by default).
    /// A COLAMD request uses AMD on the symmetric graph.
    pub ordering: Ordering,
}

impl Default for CholeskyOptions {
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
        }
    }
}
