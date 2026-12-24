//! Matrix layouts and operation selectors for linear algebra.
pub use broomstick_views::{
    Layout, LayoutError, Shape, ShapeError, Strides, check_shape, checked_count,
};

/// Transpose / conjugate-transpose operation selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(
    clippy::enum_variant_names,
    reason = "retain the conventional BLAS operation names"
)]
pub enum ConjTrans {
    /// Use the matrix as stored.
    NoTrans,
    /// Transpose without conjugating entries.
    Trans,
    /// Transpose and conjugate each entry.
    ConjTrans,
}

/// Triangular storage side selector. Must always be chosen explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Use entries on and below the diagonal.
    Lower,
    /// Use entries on and above the diagonal.
    Upper,
}

/// Triangular diagonal convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Diag {
    /// Read the diagonal values from storage.
    NonUnit,
    /// Assume ones on the diagonal without reading the stored values.
    Unit,
}

/// Which side the triangular operator multiplies on in `trsm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpSide {
    /// Solve `op(A) X = B` for `X`.
    Left,
    /// Solve `X op(A) = B` for `X`.
    Right,
}

/// Optional elementwise complex conjugation applied on the fly during matrix multiplication
/// with zero temporary matrix allocation (no-op for real scalars).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Conj {
    /// Use the input as stored.
    #[default]
    No,
    /// Conjugate each entry without transposing the matrix.
    Yes,
}

/// Accumulation mode for linear operator and kernel output updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accum {
    /// Overwrite `output` with `alpha * op(A) * x`.
    Replace,
    /// Accumulate into `output`: `output += alpha * op(A) * x`.
    Add,
}

/// Compressed storage major axis (`Col` = CSC, `Row` = CSR).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Major {
    /// Compressed sparse columns (CSC). Each lane lists row indices for one column.
    Col,
    /// Compressed sparse rows (CSR). Each lane lists column indices for one row.
    Row,
}

impl Major {
    /// Storage axis of the zero-copy transpose.
    #[inline]
    pub const fn flip(self) -> Self {
        match self {
            Self::Col => Self::Row,
            Self::Row => Self::Col,
        }
    }
}
