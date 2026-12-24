//! Sealed sparse index trait implemented for `u32` and `usize`.
use std::fmt::Debug;
use std::hash::Hash;

mod private {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for usize {}
}

/// Sealed unsigned index type for compressed and COO sparse matrices (`u32` or `usize`).
pub trait SparseIndex:
    private::Sealed + Copy + Ord + Eq + Hash + Debug + Default + Send + Sync + 'static
{
    /// Largest representable sparse index.
    const MAX_USIZE: usize;

    /// Zero index used for empty offsets.
    fn zero() -> Self;
    /// Convert this index to a slice offset.
    fn to_usize(self) -> usize;
    /// Convert a slice offset, returning `None` if it is too large for this index type.
    fn try_from_usize(v: usize) -> Option<Self>;
}

impl SparseIndex for u32 {
    const MAX_USIZE: usize = u32::MAX as usize;

    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn to_usize(self) -> usize {
        self as usize
    }

    #[inline]
    fn try_from_usize(v: usize) -> Option<Self> {
        u32::try_from(v).ok()
    }
}

impl SparseIndex for usize {
    const MAX_USIZE: usize = usize::MAX;

    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn to_usize(self) -> usize {
        self
    }

    #[inline]
    fn try_from_usize(v: usize) -> Option<Self> {
        Some(v)
    }
}
