//! 4-stage KLU-style sparse LU solver (`analyze` / `factor` / `refactor` / `solve_in_place`)
//! with Block Triangular Form (BTF), AMD / COLAMD fill-reducing orderings, Gilbert-Peierls
//! left-looking block factorization, parallel BTF block execution via `Executor` fission,
//! pattern-reusing fast refactorization, and extended-range backward error / refinement.

use crate::{CompressedPattern, Major, SolveError, SparseIndex, StructureError};

pub mod batch_tape;
pub mod btf;
#[cfg(feature = "dense")]
pub mod btf_qz;
pub(crate) mod numeric;
mod plan;
pub use batch_tape::{
    BatchRefactorTape, DEFAULT_TAPE_MIN_PIVOT, SOA_SLAB_WIDTH, TapeDivOp, TapeFmaOp, TapeTriOp,
};
#[cfg(feature = "dense")]
pub use btf_qz::{BtfQzOptions, BtfQzResult, btf_qz, btf_qz_dense};
pub use plan::{SparseLu, SparseLuRef, SparseLuWorkspace};
pub mod ordering;
pub mod speculative;
mod staged;
pub(crate) mod symbolic;

pub use btf::{
    BtfDecomposition, WeightedTransversal, btf_decompose, max_product_transversal,
    max_product_transversal_scratch_req, max_product_transversal_with_scratch, max_transversal,
};
pub(crate) use numeric::NumericLu;
pub use numeric::{
    DirtyRefactorReport, DirtyRefactorWorkspace, compressed_hermitian_norm_1,
    compressed_hermitian_norm_1_scratch_req, compressed_hermitian_norm_1_with_scratch,
    compressed_norm_1, compressed_norm_1_scratch_req, compressed_norm_1_with_scratch,
    sparse_backward_error_with_residuals, sparse_componentwise_backward_error,
    sparse_componentwise_backward_error_scratch_req, sparse_componentwise_backward_error_trans,
    sparse_componentwise_backward_error_trans_with_scratch,
    sparse_componentwise_backward_error_with_scratch,
};
pub use ordering::{
    CircuitOrderingKind, CircuitOrderingResult, amd_order, amf_order, camd_order, colamd_order,
    incomplete_nd_camd_order, markowitz_order, nested_dissection_order, rcm_order,
    select_best_circuit_ordering, select_best_circuit_ordering_with_executor,
};
pub use speculative::{
    DEFAULT_CLUSTER_MIN_WIDTH, SpeculativeEGraphLu, SpeculativeEGraphWorkspace,
    SpeculativeFactorReport, SpeculativeLuOptions,
};
pub use staged::{StagedLuPlan, StagedLuWorkspace, StagedSparseLu};
pub use symbolic::{SymbolicLu, SymbolicLuDiskCache};

fn check_csc<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<(), SolveError> {
    if pattern.major() != Major::Col {
        return Err(StructureError::WrongMajor {
            expected: Major::Col,
            actual: pattern.major(),
        }
        .into());
    }
    Ok(())
}

fn check_square_csc<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<(), SolveError> {
    check_csc(pattern)?;
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }
    Ok(())
}

/// Fill-reducing ordering policy for [`SymbolicLu::analyze`].
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ordering {
    /// Keep original order (within each BTF block, or globally when `use_btf == false`).
    Natural,
    /// Approximate Minimum Degree on the symmetrized graph `A + A^T` (ideal for MNA/SPD-like blocks).
    Amd,
    /// Column Approximate Minimum Degree on the unsymmetric bipartite graph.
    Colamd,
    /// Reverse Cuthill–McKee bandwidth-reducing ordering on the symmetrized graph `A + A^T`.
    Rcm,
    /// Recursive Nested Dissection ordering on the symmetrized graph `A + A^T`
    /// (minimizes fill-in and maximizes elimination-tree parallelism on 2D/3D PDE meshes).
    NestedDissection,
    /// Multilevel vertex-separator Nested Dissection ordering (`METIS`-style heavy-edge
    /// coarsening, minimum-weight bipartite vertex separator, `FM-VSEP` refinement, and
    /// halo-aware constrained `AMD` leaves) on the symmetrized graph `A + A^T`.
    MultilevelNd,
    /// Unsymmetric Markowitz minimum-degree ordering (`(row_deg - 1)(col_deg - 1)`) with
    /// dense-hub deferral (well-suited for asymmetric analog/mixed-signal MNA blocks).
    Markowitz,
}

/// Ordering choices fixed for the lifetime of a symbolic analysis.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolicLuOptions {
    /// Fill-reducing ordering, applied independently to each block.
    pub ordering: Ordering,
    /// Compute block triangular form before ordering.
    pub use_btf: bool,
}

impl Default for SymbolicLuOptions {
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
            use_btf: true,
        }
    }
}

/// Pivot policy for factorization and subsequent numeric updates.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericLuOptions {
    /// Prefer the natural pivot when its magnitude reaches this fraction of the column maximum.
    /// Must be finite and in `(0, 1]`.
    pub pivot_tolerance: f64,
    /// Repivot below this fraction of the column maximum, in `[0, 1]`.
    pub refactor_pivot_tolerance: f64,
    /// Finite, nonnegative absolute pivot floor.
    pub min_pivot_abs: f64,
}

impl Default for NumericLuOptions {
    fn default() -> Self {
        Self {
            pivot_tolerance: 0.01,
            refactor_pivot_tolerance: 1e-12,
            min_pivot_abs: 0.0,
        }
    }
}

impl NumericLuOptions {
    /// Check all pivot settings before allocating storage or updating a factor.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `pivot_tolerance` is not in `(0, 1]`,
    /// `refactor_pivot_tolerance` is not in `[0, 1]`, or `min_pivot_abs` is negative or
    /// non-finite.
    pub fn validate(&self) -> Result<(), gemmstone_core::SolveError> {
        use gemmstone_core::SolveError;
        if !(self.pivot_tolerance > 0.0 && self.pivot_tolerance <= 1.0) {
            return Err(SolveError::InvalidOption {
                name: "pivot_tolerance",
                requirement: "in (0, 1]",
            });
        }
        if !(0.0..=1.0).contains(&self.refactor_pivot_tolerance) {
            return Err(SolveError::InvalidOption {
                name: "refactor_pivot_tolerance",
                requirement: "in [0, 1]",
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

/// Options for entry points that perform both symbolic and numerical setup.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LuOptions {
    /// Ordering and block structure.
    pub symbolic: SymbolicLuOptions,
    /// Pivot selection and reuse.
    pub numeric: NumericLuOptions,
}

impl LuOptions {
    /// Select a symbolic ordering with the default pivot policy.
    pub fn new(ordering: Ordering, use_btf: bool) -> Self {
        Self {
            symbolic: SymbolicLuOptions { ordering, use_btf },
            numeric: NumericLuOptions::default(),
        }
    }
}

/// Result status returned by [`SparseLu::refactor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefactorStatus {
    /// Reused existing pivot permutations and `L`/`U` sparsity pattern without DFS or pivot search.
    Reused,
    /// Rebuilt one or more blocks after pivot instability or an unsuccessful update.
    Repivoted,
}
