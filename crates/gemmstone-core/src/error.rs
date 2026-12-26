//! Errors shared across dense, sparse, and matrix-free linear algebra.
#![forbid(unsafe_code)]

use crate::{LayoutError, ShapeError};

pub use crate::layout::{Accum, Major};

/// Failure modes for dense and sparse factorization, solve, operator application, and refinement routines.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SolveError {
    /// A square matrix or operator was required.
    #[error("matrix must be square")]
    NonSquare,

    /// An operand or output buffer has incompatible dimensions.
    #[error("dimension mismatch: expected {expected:?}, got {actual:?}")]
    DimensionMismatch {
        /// Required `(rows, columns)`, with vectors treated as single columns.
        expected: (usize, usize),
        /// Supplied `(rows, columns)`.
        actual: (usize, usize),
    },

    /// A solver setting is outside its supported range.
    #[error("invalid {name}: expected {requirement}")]
    InvalidOption {
        /// Configuration field.
        name: &'static str,
        /// Supported values.
        requirement: &'static str,
    },

    /// Factors or stamp slots belong to a different symbolic plan or pattern.
    #[error("symbolic plan or matrix pattern mismatch")]
    SymbolicMismatch,

    /// Inconsistent factor metadata or an unsuccessful numeric update.
    #[error("invalid factorization or factor metadata")]
    InvalidFactorization,

    /// Numerical failure on a well-formed input.
    #[error("{0}")]
    Numeric(#[from] NumericError),

    /// Malformed sparse input, with original offsets and indices.
    #[error("{0}")]
    Structure(#[from] StructureError),

    /// The scratch layout overflowed, the fixed stack was too small, or growth failed.
    #[error(
        "insufficient scratch memory: required {required_bytes} bytes, available {available_bytes} bytes"
    )]
    InsufficientScratch {
        /// Required scratch bytes.
        required_bytes: usize,
        /// Bytes in the supplied scratch buffer before the request.
        available_bytes: usize,
    },

    /// The requested transpose/adjoint mode or operation is not supported by this operator.
    #[error("requested transpose or operator mode is not supported")]
    UnsupportedOperation,

    /// Execution was cooperatively cancelled via the scheduler backend.
    #[error("linear algebra execution was cancelled")]
    Cancelled,

    /// An external matrix-free operator or preconditioner rejected the application.
    #[cfg(feature = "alloc")]
    #[error("operator failed: {0}")]
    Operator(alloc::boxed::Box<str>),

    /// A view or storage layout was invalid.
    #[error("{0}")]
    Shape(ShapeError),
}

impl From<ShapeError> for SolveError {
    fn from(error: ShapeError) -> Self {
        match error {
            ShapeError::ShapeMismatch { expected, actual } => {
                Self::DimensionMismatch { expected, actual }
            }
            ShapeError::LengthMismatch { expected, actual } => Self::DimensionMismatch {
                expected: (expected, 1),
                actual: (actual, 1),
            },
            other => Self::Shape(other),
        }
    }
}

impl From<LayoutError> for SolveError {
    fn from(error: LayoutError) -> Self {
        Self::Shape(error.into())
    }
}

impl From<cauldrun_core::Cancelled> for SolveError {
    #[inline]
    fn from(_: cauldrun_core::Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<cauldrun_core::ScratchError> for SolveError {
    #[inline]
    fn from(error: cauldrun_core::ScratchError) -> Self {
        match error {
            cauldrun_core::ScratchError::InsufficientScratch {
                required_bytes,
                available_bytes,
            } => Self::InsufficientScratch {
                required_bytes,
                available_bytes,
            },
            _ => Self::InsufficientScratch {
                required_bytes: usize::MAX,
                available_bytes: 0,
            },
        }
    }
}

impl From<broomstick_sum::LengthMismatch> for SolveError {
    fn from(error: broomstick_sum::LengthMismatch) -> Self {
        Self::DimensionMismatch {
            expected: (error.expected, 1),
            actual: (error.actual, 1),
        }
    }
}

/// Arithmetic and convergence failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NumericError {
    /// A pivot was zero or below the numerical singularity threshold.
    #[error("matrix is singular at pivot {pivot}")]
    Singular {
        /// Zero-based index in the input matrix, before fill-reducing permutations.
        pivot: usize,
    },

    /// A pivot failed the positive-definiteness check.
    #[error("matrix is not positive definite at pivot {pivot}")]
    NotPositiveDefinite {
        /// Zero-based diagonal index in the input matrix.
        pivot: usize,
    },

    /// The stored triangles are inconsistent with a symmetric or Hermitian matrix.
    #[error("matrix is not Hermitian")]
    NotHermitian,

    /// The least-squares solve requires full column rank.
    #[error("detected rank {rank}, expected {expected} independent columns")]
    RankDeficient {
        /// Number of pivots above the solver's numerical rank threshold.
        rank: usize,
        /// Number of columns needed for a unique solution.
        expected: usize,
    },

    /// An input or intermediate value was NaN or infinite.
    #[error("encountered a non-finite value")]
    NonFinite,

    /// Intermediate scaling or the solution exceeded the backing float's representable range.
    #[error("numeric scaling or result exceeded representable range")]
    OutOfRange,

    /// The computed solution failed componentwise backward-error validation.
    #[error("solution failed componentwise backward-error check")]
    Inaccurate,

    /// An iterative eigensolver, Schur decomposition, or Krylov solver did not converge.
    #[error("iteration did not converge")]
    ConvergenceFailure,
}

/// Sparse input validation failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StructureError {
    /// A dimension, index, or stored count exceeds the supported index range.
    #[error("sparse index type overflow")]
    IndexOverflow,

    /// A coordinate falls outside the declared matrix.
    #[error("sparse index {index} out of bounds for dimension {bound}")]
    IndexOutOfBounds {
        /// Invalid zero-based coordinate.
        index: usize,
        /// Exclusive upper bound along that axis.
        bound: usize,
    },

    /// The pointer array must contain one entry per lane and a final sentinel.
    #[error("expected {expected} lane pointers, got {actual}")]
    InvalidPointerLength {
        /// Required array length.
        expected: usize,
        /// Supplied array length.
        actual: usize,
    },

    /// The first lane must start at offset zero.
    #[error("first sparse pointer must be zero, got {actual}")]
    FirstPointerNotZero {
        /// Supplied initial offset.
        actual: usize,
    },

    /// A lane ends before it starts.
    #[error("sparse pointers decrease from {prev} to {next} in lane {lane}")]
    NonMonotonicPointers {
        /// Offending column in CSC or row in CSR.
        lane: usize,
        /// Start offset.
        prev: usize,
        /// Invalid offset.
        next: usize,
    },

    /// A lane extends beyond the index array or its final boundary leaves unused indices.
    #[error("final lane pointer {ptr_nnz} does not match indices length {indices_len}")]
    PointerIndexMismatch {
        /// Offset supplied in the pointer array.
        ptr_nnz: usize,
        /// Number of supplied minor indices.
        indices_len: usize,
    },

    /// The numeric array length differs from the number of stored positions.
    #[error("pattern has {ptr_nnz} entries, got {values_len} values")]
    PointerValueMismatch {
        /// Number of entries in the validated pattern.
        ptr_nnz: usize,
        /// Number of supplied numeric entries.
        values_len: usize,
    },

    /// Minor indices decrease within a lane.
    #[error("indices in lane {lane} are not strictly sorted")]
    UnsortedIndices {
        /// Offending column in CSC or row in CSR.
        lane: usize,
    },

    /// Two adjacent entries share a coordinate in compressed storage.
    #[error("duplicate index {index} in lane {lane}")]
    DuplicateIndex {
        /// Offending column in CSC or row in CSR.
        lane: usize,
        /// Repeated minor index.
        index: usize,
    },

    /// The requested operation requires a particular storage axis.
    #[error("expected {expected:?}-major sparse storage, got {actual:?}")]
    WrongMajor {
        /// Required layout.
        expected: Major,
        /// Supplied layout.
        actual: Major,
    },

    /// The slot belongs to a different pattern.
    #[error("slot belongs to a different sparse pattern")]
    ForeignStampSlot,

    /// Numeric buffers refer to different compressed coordinates or storage order.
    #[error("sparse patterns differ")]
    PatternMismatch,
}

// Preserve source compatibility for expressions and match patterns.
#[allow(non_upper_case_globals)]
impl SolveError {
    /// An external matrix-free operator or preconditioner error message.
    #[cfg(feature = "alloc")]
    pub fn operator(message: impl Into<alloc::boxed::Box<str>>) -> Self {
        Self::Operator(message.into())
    }

    /// A singular pivot at a zero-based input index.
    pub const fn singular(pivot: usize) -> Self {
        Self::Numeric(NumericError::Singular { pivot })
    }

    /// A failed positive-definiteness check at a zero-based input index.
    pub const fn not_positive_definite(pivot: usize) -> Self {
        Self::Numeric(NumericError::NotPositiveDefinite { pivot })
    }

    /// Number of independent pivots detected by a rank check.
    pub const fn rank_deficient(rank: usize, expected: usize) -> Self {
        Self::Numeric(NumericError::RankDeficient { rank, expected })
    }

    /// Translate a panel or permutation-local pivot back to the caller's coordinates.
    pub fn map_pivot(self, map: impl FnOnce(usize) -> usize) -> Self {
        match self {
            Self::Numeric(NumericError::Singular { pivot }) => Self::singular(map(pivot)),
            Self::Numeric(NumericError::NotPositiveDefinite { pivot }) => {
                Self::not_positive_definite(map(pivot))
            }
            other => other,
        }
    }

    /// Asymmetric input to an operation requiring a Hermitian matrix.
    pub const NotHermitian: Self = Self::Numeric(NumericError::NotHermitian);
    /// Shorthand for [`NumericError::NonFinite`].
    pub const NonFinite: Self = Self::Numeric(NumericError::NonFinite);
    /// Shorthand for [`NumericError::OutOfRange`].
    pub const OutOfRange: Self = Self::Numeric(NumericError::OutOfRange);
    /// Shorthand for [`NumericError::Inaccurate`].
    pub const Inaccurate: Self = Self::Numeric(NumericError::Inaccurate);
    /// Shorthand for [`NumericError::ConvergenceFailure`].
    pub const ConvergenceFailure: Self = Self::Numeric(NumericError::ConvergenceFailure);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_and_layout_conversions_collapse_dimension_mismatches() {
        assert_eq!(
            SolveError::from(ShapeError::ShapeMismatch {
                expected: (2, 3),
                actual: (4, 5),
            }),
            SolveError::DimensionMismatch {
                expected: (2, 3),
                actual: (4, 5),
            }
        );
        assert_eq!(
            SolveError::from(ShapeError::LengthMismatch {
                expected: 3,
                actual: 2,
            }),
            SolveError::DimensionMismatch {
                expected: (3, 1),
                actual: (2, 1),
            }
        );
        let layout_err = LayoutError::NegativeOffset;
        assert_eq!(
            SolveError::from(layout_err.clone()),
            SolveError::Shape(ShapeError::Layout(layout_err))
        );
        assert_eq!(
            SolveError::operator("boom").to_string(),
            "operator failed: boom"
        );
    }
}
