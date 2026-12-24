//! Unified CSC/CSR compressed sparse pattern, owned matrix, and zero-copy view.
//!
//! All constructed patterns enforce sorted, duplicate-free minor indices per lane.
//! Transposing flips [`Major::Col`] <-> [`Major::Row`] in O(1) with zero copying.
use crate::coo::StampSlot;
use crate::error::SparseError;
use crate::index::SparseIndex;
use gemmstone_core::{KernelScalar, SolveError, StructureError};
use gemmstone_matrix::Mat;
use std::ops::{AddAssign, Range};
use std::sync::Arc;

pub use gemmstone_core::Major;

/// Validated, immutable CSC or CSR sparsity pattern with strictly sorted, duplicate-free lanes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedPattern<I: SparseIndex = usize> {
    major: Major,
    nrows: usize,
    ncols: usize,
    ptrs: Arc<[I]>,
    indices: Arc<[I]>,
    pattern_hash: u128,
}

#[inline]
fn compute_pattern_hash<I: SparseIndex>(ptrs: &[I], indices: &[I]) -> u128 {
    // Two independent 64-bit SplitMix/FNV-1a accumulators over lane pointers and minor indices.
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &p in ptrs {
        let v = p.to_usize() as u64;
        h1 = (h1 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = (h2.wrapping_add(v.wrapping_mul(0x9e37_79b9_7f4a_7c15))).rotate_left(27);
    }
    h1 ^= 0xff51_afd7_ed55_8ccd;
    h2 ^= 0xc4ce_b9fe_1a85_ec53;
    for &idx in indices {
        let v = idx.to_usize() as u64;
        h1 = (h1 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = (h2.wrapping_add(v.wrapping_mul(0xbf58_476d_1ce4_e5b9))).rotate_left(31);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

impl<I: SparseIndex> CompressedPattern<I> {
    /// Validate and construct a compressed pattern.
    ///
    /// Enforces:
    /// - `ptrs.len() == major_dim + 1` and `ptrs[0] == 0`
    /// - Monotonic non-decreasing `ptrs` with `ptrs[major_dim] == indices.len()`
    /// - Every lane has strictly increasing minor indices `< minor_dim` (no duplicates).
    pub fn new(
        major: Major,
        nrows: usize,
        ncols: usize,
        ptrs: Vec<I>,
        indices: Vec<I>,
    ) -> Result<Self, SparseError> {
        if nrows > I::MAX_USIZE
            || ncols > I::MAX_USIZE
            || nrows.checked_add(1).is_none()
            || ncols.checked_add(1).is_none()
        {
            return Err(StructureError::IndexOverflow.into());
        }
        let (major_dim, minor_dim) = match major {
            Major::Col => (ncols, nrows),
            Major::Row => (nrows, ncols),
        };
        let expected_ptrs = major_dim
            .checked_add(1)
            .ok_or(StructureError::IndexOverflow)?;
        if ptrs.len() != expected_ptrs {
            return Err(StructureError::InvalidPointerLength {
                expected: expected_ptrs,
                actual: ptrs.len(),
            }
            .into());
        }
        if ptrs[0].to_usize() != 0 {
            return Err(StructureError::FirstPointerNotZero {
                actual: ptrs[0].to_usize(),
            }
            .into());
        }

        for lane in 0..major_dim {
            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();
            if end < start {
                return Err(StructureError::NonMonotonicPointers {
                    lane,
                    prev: start,
                    next: end,
                }
                .into());
            }
            if end > indices.len() {
                return Err(StructureError::PointerIndexMismatch {
                    ptr_nnz: end,
                    indices_len: indices.len(),
                }
                .into());
            }
            let mut prev: Option<usize> = None;
            for &idx in &indices[start..end] {
                let minor = idx.to_usize();
                if minor >= minor_dim {
                    return Err(StructureError::IndexOutOfBounds {
                        index: minor,
                        bound: minor_dim,
                    }
                    .into());
                }
                if let Some(p) = prev {
                    match minor.cmp(&p) {
                        std::cmp::Ordering::Equal => {
                            return Err(
                                StructureError::DuplicateIndex { lane, index: minor }.into()
                            );
                        }
                        std::cmp::Ordering::Less => {
                            return Err(StructureError::UnsortedIndices { lane }.into());
                        }
                        std::cmp::Ordering::Greater => {}
                    }
                }
                prev = Some(minor);
            }
        }

        let ptr_nnz = ptrs[major_dim].to_usize();
        if ptr_nnz != indices.len() {
            return Err(StructureError::PointerIndexMismatch {
                ptr_nnz,
                indices_len: indices.len(),
            }
            .into());
        }

        let pattern_hash = compute_pattern_hash(&ptrs, &indices);
        Ok(Self {
            major,
            nrows,
            ncols,
            ptrs: ptrs.into(),
            indices: indices.into(),
            pattern_hash,
        })
    }

    /// Construct from already-validated internal arrays.
    pub(crate) fn from_validated(
        major: Major,
        nrows: usize,
        ncols: usize,
        ptrs: Vec<I>,
        indices: Vec<I>,
    ) -> Self {
        let pattern_hash = compute_pattern_hash(&ptrs, &indices);
        Self {
            major,
            nrows,
            ncols,
            ptrs: ptrs.into(),
            indices: indices.into(),
            pattern_hash,
        }
    }

    #[inline]
    pub(crate) fn pattern_hash(&self) -> u128 {
        self.pattern_hash
    }

    /// Axis along which entries are grouped into lanes.
    #[inline]
    pub fn major(&self) -> Major {
        self.major
    }

    /// Number of rows, including empty rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns, including empty columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Matrix dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Number of lanes, one per column in CSC or row in CSR.
    #[inline]
    pub fn major_dim(&self) -> usize {
        match self.major {
            Major::Col => self.ncols,
            Major::Row => self.nrows,
        }
    }

    /// Exclusive upper bound for indices within each lane.
    #[inline]
    pub fn minor_dim(&self) -> usize {
        match self.major {
            Major::Col => self.nrows,
            Major::Row => self.ncols,
        }
    }

    /// Number of stored positions, including any explicit zeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Lane boundaries in the index and value arrays, including a final offset equal to `nnz()`.
    #[inline]
    pub fn ptrs(&self) -> &[I] {
        &self.ptrs
    }

    /// Sorted minor indices within each lane, concatenated in storage order.
    #[inline]
    pub fn indices(&self) -> &[I] {
        &self.indices
    }

    /// Offsets occupied by `lane`. Panics for `lane >= major_dim()`.
    #[inline]
    pub fn lane_range(&self, lane: usize) -> Range<usize> {
        self.ptrs[lane].to_usize()..self.ptrs[lane + 1].to_usize()
    }

    /// Sorted minor indices of `lane`. Panics for `lane >= major_dim()`.
    #[inline]
    pub fn lane_indices(&self, lane: usize) -> &[I] {
        &self.indices[self.lane_range(lane)]
    }

    /// Binary search for `(lane, minor)` in this sorted pattern, returning its value offset.
    #[inline]
    pub fn find_offset(&self, lane: usize, minor: usize) -> Option<usize> {
        if lane >= self.major_dim() {
            return None;
        }
        let target = I::try_from_usize(minor)?;
        let range = self.lane_range(lane);
        let pos = self.indices[range.clone()].binary_search(&target).ok()?;
        Some(range.start + pos)
    }

    /// O(1) zero-copy pattern transpose flipping `Major::Col <-> Major::Row`.
    #[inline]
    pub fn into_transpose(self) -> Self {
        Self {
            major: self.major.flip(),
            nrows: self.ncols,
            ncols: self.nrows,
            ptrs: self.ptrs,
            indices: self.indices,
            pattern_hash: self.pattern_hash,
        }
    }
}

/// Owned compressed sparse matrix (CSC or CSR) with an immutable pattern and mutable values.
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedMat<T, I: SparseIndex = usize> {
    pattern: CompressedPattern<I>,
    values: Vec<T>,
}

impl<T, I: SparseIndex> CompressedMat<T, I> {
    /// Validate and construct an owned compressed sparse matrix from raw CSC/CSR components.
    pub fn new(
        major: Major,
        nrows: usize,
        ncols: usize,
        ptrs: Vec<I>,
        indices: Vec<I>,
        values: Vec<T>,
    ) -> Result<Self, SparseError> {
        let pattern = CompressedPattern::new(major, nrows, ncols, ptrs, indices)?;
        Self::from_pattern_and_values(pattern, values)
    }

    /// Pair a validated [`CompressedPattern`] with its value buffer.
    pub fn from_pattern_and_values(
        pattern: CompressedPattern<I>,
        values: Vec<T>,
    ) -> Result<Self, SparseError> {
        if pattern.nnz() != values.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: pattern.nnz(),
                values_len: values.len(),
            }
            .into());
        }
        Ok(Self { pattern, values })
    }

    /// Allocate a zero-valued sparse matrix sharing `pattern`.
    pub fn zeros_with_pattern(pattern: CompressedPattern<I>) -> Self
    where
        T: KernelScalar,
    {
        let nnz = pattern.nnz();
        Self {
            pattern,
            values: vec![T::ZERO; nnz],
        }
    }

    /// Immutable layout shared by all numerical updates to this matrix.
    #[inline]
    pub fn pattern(&self) -> &CompressedPattern<I> {
        &self.pattern
    }

    /// Axis along which entries are grouped into lanes.
    #[inline]
    pub fn major(&self) -> Major {
        self.pattern.major()
    }

    /// Number of rows, including empty rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.pattern.nrows()
    }

    /// Number of columns, including empty columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.pattern.ncols()
    }

    /// Matrix dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        self.pattern.shape()
    }

    /// Number of stored positions, including any explicit zeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Stored values in the same order as [`CompressedPattern::indices`].
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Direct mutable access to numerical entries for zero-allocation hot-loop stamping
    /// while preserving the immutable sparsity pattern.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Zero all numerical entries without altering the sparsity pattern or reallocating.
    #[inline]
    pub fn fill_zero(&mut self)
    where
        T: KernelScalar,
    {
        self.values.fill(T::ZERO);
    }

    /// Accumulate `delta` into a pre-compiled [`StampSlot`] in O(1) without searching.
    ///
    /// # Panics
    /// Panics if the slot belongs to a different pattern. Use [`Self::try_stamp`]
    /// to handle mismatches without panicking.
    #[inline]
    pub fn stamp(&mut self, slot: StampSlot, delta: T)
    where
        T: AddAssign,
    {
        self.try_stamp(slot, delta)
            .expect("slot belongs to a different sparse pattern");
    }

    /// Add `delta` after checking the slot's shape, storage axis and cached
    /// 128-bit pattern fingerprint. A mismatch returns [`StructureError::ForeignStampSlot`]
    /// without changing the matrix. The check and the update are allocation-free.
    #[inline]
    pub fn try_stamp(&mut self, slot: StampSlot, delta: T) -> Result<(), SparseError>
    where
        T: AddAssign,
    {
        if !slot.matches(&self.pattern) {
            return Err(StructureError::ForeignStampSlot.into());
        }
        self.values[slot.offset()] += delta;
        Ok(())
    }

    /// Borrow a zero-copy [`CompressedView`].
    #[inline]
    pub fn as_view(&self) -> CompressedView<'_, T, I> {
        CompressedView {
            major: self.pattern.major,
            nrows: self.pattern.nrows,
            ncols: self.pattern.ncols,
            ptrs: &self.pattern.ptrs,
            indices: &self.pattern.indices,
            values: &self.values,
            pattern_hash: self.pattern.pattern_hash,
        }
    }

    /// O(1) zero-copy transpose flipping `Major::Col <-> Major::Row`.
    #[inline]
    pub fn into_transpose(self) -> Self {
        Self {
            pattern: self.pattern.into_transpose(),
            values: self.values,
        }
    }

    /// Materialize into a dense [`Mat<T>`] (primarily for small problems and verification).
    pub fn to_dense(&self) -> Mat<T>
    where
        T: KernelScalar,
    {
        self.as_view().to_dense()
    }
}

/// Zero-copy borrowed view of a CSC or CSR sparse matrix.
#[derive(Debug)]
pub struct CompressedView<'a, T, I: SparseIndex = usize> {
    major: Major,
    nrows: usize,
    ncols: usize,
    ptrs: &'a Arc<[I]>,
    indices: &'a Arc<[I]>,
    values: &'a [T],
    pattern_hash: u128,
}

impl<T, I: SparseIndex> Copy for CompressedView<'_, T, I> {}

impl<T, I: SparseIndex> Clone for CompressedView<'_, T, I> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T, I: SparseIndex> CompressedView<'a, T, I> {
    /// Pair a pattern with a borrowed value per stored position, rejecting length mismatches.
    #[inline]
    pub fn from_parts(
        pattern: &'a CompressedPattern<I>,
        values: &'a [T],
    ) -> Result<Self, SparseError> {
        if pattern.nnz() != values.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: pattern.nnz(),
                values_len: values.len(),
            }
            .into());
        }
        Ok(Self {
            major: pattern.major,
            nrows: pattern.nrows,
            ncols: pattern.ncols,
            ptrs: &pattern.ptrs,
            indices: &pattern.indices,
            values,
            pattern_hash: pattern.pattern_hash,
        })
    }

    /// Share the immutable coordinates of this view, including its orientation.
    pub fn to_pattern(self) -> CompressedPattern<I> {
        CompressedPattern {
            major: self.major,
            nrows: self.nrows,
            ncols: self.ncols,
            ptrs: self.ptrs.clone(),
            indices: self.indices.clone(),
            pattern_hash: self.pattern_hash,
        }
    }

    pub(crate) fn check_pattern(self, pattern: &CompressedPattern<I>) -> Result<(), SparseError> {
        if self.shape() != pattern.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: pattern.shape(),
                actual: self.shape(),
            }
            .into());
        }
        if self.major != pattern.major {
            return Err(StructureError::WrongMajor {
                expected: pattern.major,
                actual: self.major,
            }
            .into());
        }
        if !self.matches_pattern(pattern) {
            return Err(StructureError::PatternMismatch.into());
        }
        Ok(())
    }

    /// Check exact coordinates. A shared pattern only requires pointer comparisons.
    pub fn matches_pattern(self, pattern: &CompressedPattern<I>) -> bool {
        self.major == pattern.major
            && self.shape() == pattern.shape()
            && self.pattern_hash == pattern.pattern_hash
            && (Arc::ptr_eq(self.ptrs, &pattern.ptrs) || *self.ptrs == pattern.ptrs)
            && (Arc::ptr_eq(self.indices, &pattern.indices) || *self.indices == pattern.indices)
    }

    #[inline]
    pub(crate) fn pattern_hash(self) -> u128 {
        self.pattern_hash
    }

    /// Axis along which entries are grouped into lanes.
    #[inline]
    pub fn major(self) -> Major {
        self.major
    }

    /// Number of rows, including empty rows.
    #[inline]
    pub fn nrows(self) -> usize {
        self.nrows
    }

    /// Number of columns, including empty columns.
    #[inline]
    pub fn ncols(self) -> usize {
        self.ncols
    }

    /// Matrix dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Number of lanes, one per column in CSC or row in CSR.
    #[inline]
    pub fn major_dim(self) -> usize {
        match self.major {
            Major::Col => self.ncols,
            Major::Row => self.nrows,
        }
    }

    /// Exclusive upper bound for indices within each lane.
    #[inline]
    pub fn minor_dim(self) -> usize {
        match self.major {
            Major::Col => self.nrows,
            Major::Row => self.ncols,
        }
    }

    /// Number of stored positions, including any explicit zeros.
    #[inline]
    pub fn nnz(self) -> usize {
        self.values.len()
    }

    /// Lane boundaries, including a final offset equal to `nnz()`.
    #[inline]
    pub fn ptrs(self) -> &'a [I] {
        self.ptrs
    }

    /// Sorted minor indices within each lane, concatenated in storage order.
    #[inline]
    pub fn indices(self) -> &'a [I] {
        self.indices
    }

    /// Numerical entries in the same order as [`Self::indices`].
    #[inline]
    pub fn values(self) -> &'a [T] {
        self.values
    }

    /// Sorted minor indices and corresponding values. Panics for `lane >= major_dim()`.
    #[inline]
    pub fn lane(self, lane: usize) -> (&'a [I], &'a [T]) {
        let start = self.ptrs[lane].to_usize();
        let end = self.ptrs[lane + 1].to_usize();
        (&self.indices[start..end], &self.values[start..end])
    }

    /// O(1) zero-copy transpose flipping `Major::Col <-> Major::Row` and swapping dimensions.
    #[inline]
    pub fn transpose(self) -> Self {
        Self {
            major: self.major.flip(),
            nrows: self.ncols,
            ncols: self.nrows,
            ptrs: self.ptrs,
            indices: self.indices,
            values: self.values,
            pattern_hash: self.pattern_hash,
        }
    }

    /// Materialize into a dense [`Mat<T>`].
    pub fn to_dense(self) -> Mat<T>
    where
        T: KernelScalar,
    {
        let mut out = Mat::<T>::zeros(self.nrows, self.ncols);
        match self.major {
            Major::Col => {
                for col in 0..self.ncols {
                    let (rows, vals) = self.lane(col);
                    for (&r, &v) in rows.iter().zip(vals) {
                        out[(r.to_usize(), col)] = v;
                    }
                }
            }
            Major::Row => {
                for row in 0..self.nrows {
                    let (cols, vals) = self.lane(row);
                    for (&c, &v) in cols.iter().zip(vals) {
                        out[(row, c.to_usize())] = v;
                    }
                }
            }
        }
        out
    }
}

#[cfg(feature = "serde")]
impl<I: SparseIndex + serde::Serialize> serde::Serialize for CompressedPattern<I> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct PatternRef<'a, I> {
            major: Major,
            nrows: usize,
            ncols: usize,
            ptrs: &'a [I],
            indices: &'a [I],
        }

        PatternRef {
            major: self.major,
            nrows: self.nrows,
            ncols: self.ncols,
            ptrs: &self.ptrs,
            indices: &self.indices,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, I: SparseIndex + serde::Deserialize<'de>> serde::Deserialize<'de>
    for CompressedPattern<I>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawPattern<I> {
            major: Major,
            nrows: usize,
            ncols: usize,
            ptrs: Vec<I>,
            indices: Vec<I>,
        }

        let raw = RawPattern::<I>::deserialize(deserializer)?;
        Self::new(raw.major, raw.nrows, raw.ncols, raw.ptrs, raw.indices)
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "serde")]
impl<T: serde::Serialize, I: SparseIndex + serde::Serialize> serde::Serialize
    for CompressedMat<T, I>
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct CompressedMatRef<'a, T, I> {
            major: Major,
            nrows: usize,
            ncols: usize,
            ptrs: &'a [I],
            indices: &'a [I],
            values: &'a [T],
        }

        CompressedMatRef {
            major: self.pattern.major,
            nrows: self.pattern.nrows,
            ncols: self.pattern.ncols,
            ptrs: &self.pattern.ptrs,
            indices: &self.pattern.indices,
            values: &self.values,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de>, I: SparseIndex + serde::Deserialize<'de>>
    serde::Deserialize<'de> for CompressedMat<T, I>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawCompressedMat<T, I> {
            major: Major,
            nrows: usize,
            ncols: usize,
            ptrs: Vec<I>,
            indices: Vec<I>,
            values: Vec<T>,
        }

        let raw = RawCompressedMat::<T, I>::deserialize(deserializer)?;
        Self::new(
            raw.major,
            raw.nrows,
            raw.ncols,
            raw.ptrs,
            raw.indices,
            raw.values,
        )
        .map_err(serde::de::Error::custom)
    }
}

/// A numeric buffer tied to an immutable pattern. Different scalar types can
/// borrow the same index arrays and use exactly the same stamp slots.
///
/// ```
/// use gemmstone_sparse::{Complex,PatternBuilder,SparseError};
/// let mut builder=PatternBuilder::<u32>::new(1,1);
/// let node=builder.push(0,0);
/// let (pattern,map)=builder.compile_csc()?;
/// let mut g=pattern.filled(0.0_f64);
/// let mut c=pattern.filled(0.0_f64);
/// g.try_stamp(map.slot(node),2.0)?;
/// c.try_stamp(map.slot(node),0.5)?;
/// let mut y=pattern.filled(Complex::from_cartesian(0.0,0.0));
/// y.zip_linear(&g,1.0,&c,Complex::from_cartesian(0.0,8.0))?;
/// assert_eq!(y.values()[0],Complex::from_cartesian(2.0,4.0));
/// # Ok::<(),SparseError>(())
/// ```
#[derive(Clone, Debug)]
pub struct PatternValues<'a, T, I: SparseIndex = usize> {
    pattern: &'a CompressedPattern<I>,
    values: Vec<T>,
}

impl<I: SparseIndex> CompressedPattern<I> {
    /// Allocate a numeric buffer without copying any part of the pattern.
    pub fn filled<T: Clone>(&self, value: T) -> PatternValues<'_, T, I> {
        PatternValues {
            pattern: self,
            values: vec![value; self.nnz()],
        }
    }
    /// Adopt an existing value vector after validating its length.
    pub fn bind<T>(&self, values: Vec<T>) -> Result<PatternValues<'_, T, I>, SparseError> {
        CompressedView::from_parts(self, &values)?;
        Ok(PatternValues {
            pattern: self,
            values,
        })
    }
}

impl<'a, T, I: SparseIndex> PatternValues<'a, T, I> {
    /// The common compressed structure.
    pub fn pattern(&self) -> &'a CompressedPattern<I> {
        self.pattern
    }
    /// Numeric entries in compressed order.
    pub fn values(&self) -> &[T] {
        &self.values
    }
    /// Mutable entries, with fixed length.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
    /// Recover the vector for use elsewhere.
    pub fn into_values(self) -> Vec<T> {
        self.values
    }
    /// Borrow the matrix without allocation.
    pub fn as_view(&self) -> CompressedView<'_, T, I> {
        CompressedView::from_parts(self.pattern, &self.values).expect("fixed value count")
    }
    /// Add to a slot after checking its originating pattern.
    pub fn try_stamp(&mut self, slot: StampSlot, delta: T) -> Result<(), SparseError>
    where
        T: AddAssign,
    {
        if !slot.matches(self.pattern) {
            return Err(StructureError::ForeignStampSlot.into());
        }
        self.values[slot.offset()] += delta;
        Ok(())
    }
    /// Form `self = alpha * a + beta * b` without allocating or restamping.
    /// Both patterns must match before the first write. Shared patterns take
    /// constant time to validate. Equivalent patterns compare structurally.
    pub fn zip_linear<A: Copy, B: Copy, L, R>(
        &mut self,
        a: &PatternValues<'_, A, I>,
        alpha: L,
        b: &PatternValues<'_, B, I>,
        beta: R,
    ) -> Result<(), SparseError>
    where
        L: Copy + std::ops::Mul<A>,
        R: Copy + std::ops::Mul<B>,
        L::Output: std::ops::Add<R::Output, Output = T>,
    {
        for p in [a.pattern, b.pattern] {
            if !std::ptr::eq(p, self.pattern) && p != self.pattern {
                return Err(StructureError::PatternMismatch.into());
            }
        }
        for ((dst, &a), &b) in self.values.iter_mut().zip(&a.values).zip(&b.values) {
            *dst = alpha * a + beta * b;
        }
        Ok(())
    }
}
