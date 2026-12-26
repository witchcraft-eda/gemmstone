//! Sealed sparse index trait implemented for `u32`, `u64`, `i64`, and `usize`.
use std::fmt::Debug;
use std::hash::Hash;

mod private {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for i64 {}
    impl Sealed for usize {}
}

/// Sealed index type for compressed and COO sparse matrices (`u32`, `u64`, `i64`, or `usize`).
///
/// Signed indices (`i64`) are validated to be nonnegative and within `usize` range at pattern
/// construction and deserialization boundaries via [`SparseIndex::try_to_usize`].
pub trait SparseIndex:
    private::Sealed + Copy + Ord + Eq + Hash + Debug + Default + Send + Sync + 'static
{
    /// Largest representable nonnegative sparse index fitting in `usize`.
    const MAX_USIZE: usize;

    /// Zero index used for empty offsets.
    fn zero() -> Self;

    /// Convert a validated nonnegative index to a slice offset.
    fn to_usize(self) -> usize;

    /// Checked conversion to a slice offset, returning `None` if this index is negative
    /// (e.g., negative `i64`) or exceeds `usize::MAX`.
    #[inline]
    fn try_to_usize(self) -> Option<usize> {
        Some(self.to_usize())
    }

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
    fn try_to_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }

    #[inline]
    fn try_from_usize(v: usize) -> Option<Self> {
        u32::try_from(v).ok()
    }
}

impl SparseIndex for u64 {
    const MAX_USIZE: usize = if u64::BITS <= usize::BITS {
        u64::MAX as usize
    } else {
        usize::MAX
    };

    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn to_usize(self) -> usize {
        debug_assert!(usize::try_from(self).is_ok());
        self as usize
    }

    #[inline]
    fn try_to_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }

    #[inline]
    fn try_from_usize(v: usize) -> Option<Self> {
        u64::try_from(v).ok()
    }
}

impl SparseIndex for i64 {
    const MAX_USIZE: usize = if usize::BITS >= 64 {
        i64::MAX as usize
    } else {
        usize::MAX
    };

    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn to_usize(self) -> usize {
        debug_assert!(self >= 0);
        debug_assert!(usize::try_from(self).is_ok());
        self as usize
    }

    #[inline]
    fn try_to_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }

    #[inline]
    fn try_from_usize(v: usize) -> Option<Self> {
        i64::try_from(v).ok()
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
    fn try_to_usize(self) -> Option<usize> {
        Some(self)
    }

    #[inline]
    fn try_from_usize(v: usize) -> Option<Self> {
        Some(v)
    }
}
