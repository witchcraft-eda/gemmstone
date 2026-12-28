//! Unified CSC/CSR compressed sparse pattern, owned matrix, and zero-copy view.
//!
//! All constructed patterns enforce sorted, duplicate-free minor indices per lane.
//! Transposing flips [`Major::Col`] <-> [`Major::Row`] in O(1) with zero copying.
use crate::coo::StampSlot;
use crate::index::SparseIndex;
use gemmstone_core::product::ProductBounds;
use gemmstone_core::{
    Arithmetic, Float, KernelScalar, Magnitude, MatrixView, SolveError, StructureError, Zero,
};
use gemmstone_matrix::Mat;
use std::iter::FusedIterator;
use std::ops::{AddAssign, Range};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering as AtomicOrdering};

pub use gemmstone_core::Major;

const BOUNDS_DIRTY: u8 = 0;
const BOUNDS_VALID: u8 = 1;
const BOUNDS_NONFINITE: u8 = 2;

/// Lock-free lazy cache of exact component magnitude bounds `(min_nonzero_comp, max_comp)`
/// for a compressed sparse matrix's values. Eliminates repeated `O(nnz)` range scans in scaled
/// `spmv`/`spmm` while invalidating in O(1) on any mutable value access.
#[derive(Debug)]
pub(crate) struct CachedValueBounds {
    state: AtomicU8,
    min_nonzero_bits: AtomicU64,
    max_comp_bits: AtomicU64,
}

impl Default for CachedValueBounds {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for CachedValueBounds {
    #[inline]
    fn clone(&self) -> Self {
        let state = self.state.load(AtomicOrdering::Acquire);

        if state == BOUNDS_VALID {
            Self {
                state: AtomicU8::new(BOUNDS_VALID),
                min_nonzero_bits: AtomicU64::new(
                    self.min_nonzero_bits.load(AtomicOrdering::Relaxed),
                ),
                max_comp_bits: AtomicU64::new(self.max_comp_bits.load(AtomicOrdering::Relaxed)),
            }
        } else {
            Self {
                state: AtomicU8::new(state),
                min_nonzero_bits: AtomicU64::new(0),
                max_comp_bits: AtomicU64::new(0),
            }
        }
    }
}

impl PartialEq for CachedValueBounds {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CachedValueBounds {}

impl CachedValueBounds {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicU8::new(BOUNDS_DIRTY),
            min_nonzero_bits: AtomicU64::new(0),
            max_comp_bits: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) const fn all_zero() -> Self {
        Self {
            state: AtomicU8::new(BOUNDS_VALID),
            min_nonzero_bits: AtomicU64::new(f64::INFINITY.to_bits()),
            max_comp_bits: AtomicU64::new(0.0_f64.to_bits()),
        }
    }

    #[inline]
    pub(crate) fn invalidate(&self) {
        self.state.store(BOUNDS_DIRTY, AtomicOrdering::Relaxed);
    }

    #[inline]
    pub(crate) fn set_all_zero(&self) {
        self.min_nonzero_bits
            .store(f64::INFINITY.to_bits(), AtomicOrdering::Relaxed);
        self.max_comp_bits
            .store(0.0_f64.to_bits(), AtomicOrdering::Relaxed);
        self.state.store(BOUNDS_VALID, AtomicOrdering::Release);
    }

    #[inline]
    fn values_within<A: KernelScalar>(&self, values: &[A], bounds: ProductBounds<A::Real>) -> bool {
        if bounds.lower() > bounds.upper() {
            return false;
        }

        let state = self.state.load(AtomicOrdering::Acquire);

        if state == BOUNDS_VALID {
            let max_c = f64::from_bits(self.max_comp_bits.load(AtomicOrdering::Relaxed));

            if max_c == 0.0 {
                return true;
            }

            let min_nz = f64::from_bits(self.min_nonzero_bits.load(AtomicOrdering::Relaxed));
            return min_nz >= bounds.lower().to_f64() && max_c <= bounds.upper().to_f64();
        }

        if state == BOUNDS_NONFINITE {
            return false;
        }

        let mut min_nz = f64::INFINITY;
        let mut max_c = 0.0_f64;

        for &v in values {
            let re = v.real();

            if !re.is_finite() {
                self.state.store(BOUNDS_NONFINITE, AtomicOrdering::Release);
                return false;
            }

            let ra = Magnitude::abs(re).to_f64();

            if ra > 0.0 {
                if ra < min_nz {
                    min_nz = ra;
                }

                if ra > max_c {
                    max_c = ra;
                }
            }

            if !A::IS_REAL {
                let im = v.imag();

                if !im.is_finite() {
                    self.state.store(BOUNDS_NONFINITE, AtomicOrdering::Release);
                    return false;
                }

                let ia = Magnitude::abs(im).to_f64();

                if ia > 0.0 {
                    if ia < min_nz {
                        min_nz = ia;
                    }

                    if ia > max_c {
                        max_c = ia;
                    }
                }
            }
        }

        self.min_nonzero_bits
            .store(min_nz.to_bits(), AtomicOrdering::Relaxed);
        self.max_comp_bits
            .store(max_c.to_bits(), AtomicOrdering::Relaxed);
        self.state.store(BOUNDS_VALID, AtomicOrdering::Release);

        if max_c == 0.0 {
            true
        } else {
            min_nz >= bounds.lower().to_f64() && max_c <= bounds.upper().to_f64()
        }
    }
}

/// Validated, immutable CSC or CSR sparsity pattern with strictly sorted, duplicate-free lanes.
#[derive(Clone, Debug, Eq)]
pub struct CompressedPattern<I: SparseIndex = usize> {
    major: Major,
    nrows: usize,
    ncols: usize,
    ptrs: Arc<[I]>,
    indices: Arc<[I]>,
    pattern_hash: u128,
}

impl<I: SparseIndex> PartialEq for CompressedPattern<I> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.major == other.major
            && self.nrows == other.nrows
            && self.ncols == other.ncols
            && self.pattern_hash == other.pattern_hash
            && (Arc::ptr_eq(&self.ptrs, &other.ptrs) || *self.ptrs == *other.ptrs)
            && (Arc::ptr_eq(&self.indices, &other.indices) || *self.indices == *other.indices)
    }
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
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if dimensions exceed `I::MAX_USIZE`,
    /// `major_dim + 1` overflows `usize`, or any pointer/minor index is negative (for signed
    /// [`SparseIndex`] such as `i64`) or exceeds `usize::MAX`;
    /// [`StructureError::InvalidPointerLength`] if `ptrs.len() != major_dim + 1`;
    /// [`StructureError::FirstPointerNotZero`] if `ptrs[0] != 0`;
    /// [`StructureError::NonMonotonicPointers`] if `ptrs` decreases;
    /// [`StructureError::PointerIndexMismatch`] if pointers exceed or disagree with
    /// `indices.len()`; [`StructureError::IndexOutOfBounds`] if a minor index is `>= minor_dim`;
    /// or [`StructureError::DuplicateIndex`] / [`StructureError::UnsortedIndices`] if indices in a
    /// lane are not strictly ascending.
    pub fn new(
        major: Major,
        nrows: usize,
        ncols: usize,
        ptrs: Vec<I>,
        indices: Vec<I>,
    ) -> Result<Self, StructureError> {
        if nrows > I::MAX_USIZE
            || ncols > I::MAX_USIZE
            || nrows.checked_add(1).is_none()
            || ncols.checked_add(1).is_none()
        {
            return Err(StructureError::IndexOverflow);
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
            });
        }

        let first_ptr = ptrs[0]
            .try_to_usize()
            .ok_or(StructureError::IndexOverflow)?;

        if first_ptr != 0 {
            return Err(StructureError::FirstPointerNotZero { actual: first_ptr });
        }

        for lane in 0..major_dim {
            let start = ptrs[lane]
                .try_to_usize()
                .ok_or(StructureError::IndexOverflow)?;
            let end = ptrs[lane + 1]
                .try_to_usize()
                .ok_or(StructureError::IndexOverflow)?;

            if end < start {
                return Err(StructureError::NonMonotonicPointers {
                    lane,
                    prev: start,
                    next: end,
                });
            }

            if end > indices.len() {
                return Err(StructureError::PointerIndexMismatch {
                    ptr_nnz: end,
                    indices_len: indices.len(),
                });
            }

            let mut prev: Option<usize> = None;

            for &idx in &indices[start..end] {
                let minor = idx.try_to_usize().ok_or(StructureError::IndexOverflow)?;

                if minor >= minor_dim {
                    return Err(StructureError::IndexOutOfBounds {
                        index: minor,
                        bound: minor_dim,
                    });
                }

                if let Some(p) = prev {
                    match minor.cmp(&p) {
                        std::cmp::Ordering::Equal => {
                            return Err(StructureError::DuplicateIndex { lane, index: minor });
                        }
                        std::cmp::Ordering::Less => {
                            return Err(StructureError::UnsortedIndices { lane });
                        }
                        std::cmp::Ordering::Greater => {}
                    }
                }

                prev = Some(minor);
            }
        }

        let ptr_nnz = ptrs[major_dim]
            .try_to_usize()
            .ok_or(StructureError::IndexOverflow)?;

        if ptr_nnz != indices.len() {
            return Err(StructureError::PointerIndexMismatch {
                ptr_nnz,
                indices_len: indices.len(),
            });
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

    /// Iterate over all `(row, col, offset)` structural entries in compressed storage order.
    pub(crate) fn iter_coords(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..self.major_dim()).flat_map(move |lane| {
            let start = self.ptrs[lane].to_usize();
            let end = self.ptrs[lane + 1].to_usize();
            (start..end).map(move |offset| {
                let minor = self.indices[offset].to_usize();
                match self.major {
                    Major::Col => (minor, lane, offset),
                    Major::Row => (lane, minor, offset),
                }
            })
        })
    }

    /// Convert this pattern to the requested storage orientation (`Major::Col` for CSC,
    /// `Major::Row` for CSR) while preserving the logical `(row, col)` coordinates.
    ///
    /// When the pattern is already stored in `major`, clones the shared `Arc` buffers in O(1).
    /// Otherwise performs an O(`nrows + ncols + nnz`) counting transpose producing strictly sorted
    /// lanes.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    pub fn to_major(&self, major: Major) -> Result<Self, StructureError> {
        self.to_major_with_perm(major).map(|(p, _)| p)
    }

    /// Convert this pattern to `major`, also returning the offset map `dst_to_src` where
    /// `dst_values[pos] = src_values[dst_to_src[pos]]` whenever a transpose occurred.
    pub(crate) fn to_major_with_perm(
        &self,
        major: Major,
    ) -> Result<(Self, Option<Vec<usize>>), StructureError> {
        if self.major == major {
            return Ok((self.clone(), None));
        }
        let src_major = self.major_dim();
        let dst_major = self.minor_dim();
        let nnz = self.nnz();

        let mut counts = vec![0usize; dst_major];
        for &minor in self.indices.iter() {
            counts[minor.to_usize()] += 1;
        }
        let mut dst_ptrs = Vec::with_capacity(dst_major + 1);
        dst_ptrs.push(I::zero());
        let mut acc = 0usize;
        for &c in &counts {
            acc += c;
            dst_ptrs.push(I::try_from_usize(acc).ok_or(StructureError::IndexOverflow)?);
        }
        let mut cursor: Vec<usize> = dst_ptrs[..dst_major].iter().map(|p| p.to_usize()).collect();
        let mut dst_indices = vec![I::zero(); nnz];
        let mut dst_to_src = vec![0usize; nnz];
        for lane in 0..src_major {
            let lane_i = I::try_from_usize(lane).ok_or(StructureError::IndexOverflow)?;
            let start = self.ptrs[lane].to_usize();
            let end = self.ptrs[lane + 1].to_usize();
            for (offset, &minor) in self.indices[start..end].iter().enumerate() {
                let dst_lane = minor.to_usize();
                let pos = cursor[dst_lane];
                dst_indices[pos] = lane_i;
                dst_to_src[pos] = start + offset;
                cursor[dst_lane] = pos + 1;
            }
        }
        Ok((
            Self::from_validated(major, self.nrows, self.ncols, dst_ptrs, dst_indices),
            Some(dst_to_src),
        ))
    }

    /// Convert this pattern to CSC (`Major::Col`), sharing storage in O(1) if already CSC.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    #[inline]
    pub fn to_csc(&self) -> Result<Self, StructureError> {
        self.to_major(Major::Col)
    }

    /// Convert this pattern to CSR (`Major::Row`), sharing storage in O(1) if already CSR.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    #[inline]
    pub fn to_csr(&self) -> Result<Self, StructureError> {
        self.to_major(Major::Row)
    }
}

/// Owned compressed sparse matrix (CSC or CSR) with an immutable pattern and mutable values.
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedMat<T, I: SparseIndex = usize> {
    pattern: CompressedPattern<I>,
    values: Vec<T>,
    bounds: CachedValueBounds,
}

impl<T, I: SparseIndex> CompressedMat<T, I> {
    /// Validate and construct an owned compressed sparse matrix from raw CSC/CSR components.
    ///
    /// # Errors
    ///
    /// Propagates any validation [`StructureError`] from [`CompressedPattern::new`], or returns
    /// [`StructureError::PointerValueMismatch`] if `values.len() != indices.len()`.
    pub fn new(
        major: Major,
        nrows: usize,
        ncols: usize,
        ptrs: Vec<I>,
        indices: Vec<I>,
        values: Vec<T>,
    ) -> Result<Self, StructureError> {
        let pattern = CompressedPattern::new(major, nrows, ncols, ptrs, indices)?;
        Self::from_pattern_and_values(pattern, values)
    }

    /// Pair a validated [`CompressedPattern`] with its value buffer.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `values.len() != pattern.nnz()`.
    pub fn from_pattern_and_values(
        pattern: CompressedPattern<I>,
        values: Vec<T>,
    ) -> Result<Self, StructureError> {
        if pattern.nnz() != values.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: pattern.nnz(),
                values_len: values.len(),
            });
        }
        Ok(Self {
            pattern,
            values,
            bounds: CachedValueBounds::new(),
        })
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
            bounds: CachedValueBounds::all_zero(),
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
        self.bounds.invalidate();
        &mut self.values
    }

    /// Simultaneously borrow the immutable sparsity pattern and mutable value slice without
    /// cloning the pattern.
    #[inline]
    pub fn pattern_and_values_mut(&mut self) -> (&CompressedPattern<I>, &mut [T]) {
        self.bounds.invalidate();
        (&self.pattern, &mut self.values)
    }

    /// Look up the stored value at logical coordinate `(row, col)` in O(`log deg`), returning
    /// `None` if `(row, col)` is out of bounds or structurally absent.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        self.as_view().get(row, col)
    }

    /// Mutably look up the stored value at logical coordinate `(row, col)` in O(`log deg`),
    /// returning `None` if `(row, col)` is out of bounds or structurally absent.
    #[inline]
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        let (lane, minor) = match self.pattern.major {
            Major::Col => (col, row),
            Major::Row => (row, col),
        };
        let offset = self.pattern.find_offset(lane, minor)?;
        self.bounds.invalidate();
        self.values.get_mut(offset)
    }

    /// Iterate over all stored `(row, col, &value)` entries in compressed storage order.
    #[inline]
    pub fn iter(&self) -> CompressedIter<'_, T, I> {
        self.as_view().iter()
    }

    /// Zero all numerical entries without altering the sparsity pattern or reallocating.
    #[inline]
    pub fn fill_zero(&mut self)
    where
        T: KernelScalar,
    {
        self.values.fill(T::ZERO);
        self.bounds.set_all_zero();
    }

    /// Replace every stored entry with its complex conjugate in place (a no-op for real scalars).
    #[inline]
    pub fn conjugate(&mut self)
    where
        T: KernelScalar,
    {
        if !T::IS_REAL {
            for v in &mut self.values {
                *v = v.conj();
            }
        }
    }

    /// Return a conjugated copy sharing the same immutable sparsity pattern.
    pub fn conjugated(&self) -> Self
    where
        T: KernelScalar,
    {
        let mut copy = self.clone();
        copy.conjugate();
        copy
    }

    /// Scale all stored entries in place by `alpha` (`self *= alpha`).
    #[inline]
    pub fn scale(&mut self, alpha: T)
    where
        T: KernelScalar,
    {
        self.bounds.invalidate();
        for v in &mut self.values {
            *v = KernelScalar::mul_fast(alpha, *v);
        }
    }

    /// In-place same-pattern accumulation `self += alpha * other` with zero heap allocations.
    ///
    /// Rejects orientation mismatches with [`StructureError::WrongMajor`] and structural
    /// mismatches with [`StructureError::PatternMismatch`].
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::WrongMajor`] if `other` has a different storage orientation, or
    /// [`StructureError::PatternMismatch`] if its sparsity pattern differs from `self.pattern()`.
    pub fn axpy(&mut self, alpha: T, other: CompressedView<'_, T, I>) -> Result<(), StructureError>
    where
        T: KernelScalar,
    {
        if other.major() != self.pattern.major {
            return Err(StructureError::WrongMajor {
                expected: self.pattern.major,
                actual: other.major(),
            });
        }
        if !other.matches_pattern(&self.pattern) {
            return Err(StructureError::PatternMismatch);
        }
        self.bounds.invalidate();
        for (dst, &src) in self.values.iter_mut().zip(other.values()) {
            *dst = Arithmetic::mul_add(alpha, src, *dst);
        }
        Ok(())
    }

    /// In-place diagonal equilibration `A <- diag(row_scale) * A * diag(col_scale)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `row_scale.len() != self.nrows()` or
    /// `col_scale.len() != self.ncols()`.
    pub fn scale_rows_cols(
        &mut self,
        row_scale: &[T::Real],
        col_scale: &[T::Real],
    ) -> Result<(), SolveError>
    where
        T: KernelScalar,
    {
        if row_scale.len() != self.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows(), 1),
                actual: (row_scale.len(), 1),
            });
        }
        if col_scale.len() != self.ncols() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.ncols(), 1),
                actual: (col_scale.len(), 1),
            });
        }
        self.bounds.invalidate();
        match self.pattern.major {
            Major::Col => {
                for (col, &cs) in col_scale.iter().enumerate() {
                    let range = self.pattern.lane_range(col);
                    let rows = &self.pattern.indices[range.clone()];
                    let vals = &mut self.values[range];
                    for (&r, v) in rows.iter().zip(vals.iter_mut()) {
                        *v = v.scale(row_scale[r.to_usize()] * cs);
                    }
                }
            }
            Major::Row => {
                for (row, &rs) in row_scale.iter().enumerate() {
                    let range = self.pattern.lane_range(row);
                    let cols = &self.pattern.indices[range.clone()];
                    let vals = &mut self.values[range];
                    for (&c, v) in cols.iter().zip(vals.iter_mut()) {
                        *v = v.scale(rs * col_scale[c.to_usize()]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Snapshot numeric entries into a newly allocated vector for later [`Self::restore_from`].
    #[inline]
    pub fn snapshot(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.values.clone()
    }

    /// Snapshot numeric entries into `dst`, reusing its capacity with zero heap allocations
    /// once warm.
    #[inline]
    pub fn snapshot_into(&self, dst: &mut Vec<T>)
    where
        T: Clone,
    {
        dst.clone_from(&self.values);
    }

    /// Restore numeric entries in place from a previously captured snapshot slice
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `src.len() != self.nnz()`.
    #[inline]
    pub fn restore_from(&mut self, src: &[T]) -> Result<(), StructureError>
    where
        T: Clone,
    {
        if src.len() != self.values.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: self.values.len(),
                values_len: src.len(),
            });
        }
        self.bounds.invalidate();
        self.values.clone_from_slice(src);
        Ok(())
    }

    /// Convert to the requested storage orientation (`Major::Col` for CSC, `Major::Row` for CSR),
    /// preserving logical `(row, col)` entries.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    #[inline]
    pub fn to_major(&self, major: Major) -> Result<Self, StructureError>
    where
        T: Copy,
    {
        self.as_view().to_major(major)
    }

    /// Convert this matrix to CSC (`Major::Col`).
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    #[inline]
    pub fn to_csc(&self) -> Result<Self, StructureError>
    where
        T: Copy,
    {
        self.as_view().to_csc()
    }

    /// Convert this matrix to CSR (`Major::Row`).
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    #[inline]
    pub fn to_csr(&self) -> Result<Self, StructureError>
    where
        T: Copy,
    {
        self.as_view().to_csr()
    }

    /// Return `self + shift * I` for a square sparse matrix, inserting any missing diagonal
    /// positions while preserving storage orientation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `self` is not square, or [`SolveError::Structure`]
    /// wrapping [`StructureError::IndexOverflow`] if updated diagonal indices or pointers overflow
    /// `I`.
    #[inline]
    pub fn add_diag(&self, shift: T) -> Result<Self, SolveError>
    where
        T: KernelScalar,
    {
        self.as_view().add_diag(shift)
    }

    /// Compute the general-pattern sparse linear combination `alpha * self + beta * other`,
    /// preserving `self`'s orientation (converting `other` if its orientation differs).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `self.shape() != other.shape()`, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if converting
    /// orientations or forming the structural union overflows `I`.
    #[inline]
    pub fn try_add(
        &self,
        alpha: T,
        other: CompressedView<'_, T, I>,
        beta: T,
    ) -> Result<Self, SolveError>
    where
        T: KernelScalar,
    {
        self.as_view().try_add(alpha, other, beta)
    }

    /// Compute the sparse matrix product `self * rhs` (SpGEMM) in `self`'s storage orientation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `self.ncols() != rhs.nrows()`, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if result dimensions,
    /// indices, or pointers overflow `I`.
    #[inline]
    pub fn try_mul(&self, rhs: CompressedView<'_, T, I>) -> Result<Self, SolveError>
    where
        T: KernelScalar,
    {
        self.as_view().try_mul(rhs)
    }

    /// Construct a sparse matrix from a dense [`MatrixView`], retaining all nonzero entries.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if matrix
    /// dimensions, indices, or nonzero counts overflow `I`.
    pub fn from_dense(view: MatrixView<'_, T>, major: Major) -> Result<Self, SolveError>
    where
        T: KernelScalar,
    {
        Self::from_dense_with_tol(view, major, T::Real::ZERO)
    }

    /// Construct a sparse matrix from a dense [`MatrixView`], retaining entries with `|v| > drop_tol`
    /// (and all non-finite entries).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `drop_tol` is negative or non-finite, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if dimensions,
    /// indices, or nonzero counts overflow `I`.
    pub fn from_dense_with_tol(
        view: MatrixView<'_, T>,
        major: Major,
        drop_tol: T::Real,
    ) -> Result<Self, SolveError>
    where
        T: KernelScalar,
    {
        if !drop_tol.is_finite() || drop_tol < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "drop_tol",
                requirement: "finite and nonnegative",
            });
        }
        let (nrows, ncols) = view.shape();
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
        let mut ptrs = Vec::with_capacity(major_dim + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        ptrs.push(I::zero());

        for lane in 0..major_dim {
            for minor in 0..minor_dim {
                let (r, c) = match major {
                    Major::Col => (minor, lane),
                    Major::Row => (lane, minor),
                };
                let val = view[(r, c)];
                let keep = if drop_tol == T::Real::ZERO {
                    val != T::ZERO
                } else {
                    let mag = val.abs();
                    !mag.is_finite() || mag > drop_tol
                };
                if keep {
                    indices.push(I::try_from_usize(minor).ok_or(StructureError::IndexOverflow)?);
                    values.push(val);
                }
            }
            ptrs.push(I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?);
        }

        let pattern = CompressedPattern::from_validated(major, nrows, ncols, ptrs, indices);
        Ok(Self {
            pattern,
            values,
            bounds: CachedValueBounds::new(),
        })
    }

    /// Fallibly materialize into a dense [`Mat<T>`], returning an error on allocation/layout
    /// overflow rather than panicking.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if `self.nrows() * self.ncols()` overflows dense layout
    /// bounds or memory allocation fails.
    #[inline]
    pub fn try_to_dense(&self) -> Result<Mat<T>, SolveError>
    where
        T: KernelScalar,
    {
        self.as_view().try_to_dense()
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
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::ForeignStampSlot`] if `slot` does not belong to `self.pattern()`.
    #[inline]
    pub fn try_stamp(&mut self, slot: StampSlot, delta: T) -> Result<(), StructureError>
    where
        T: AddAssign,
    {
        if !slot.matches(&self.pattern) {
            return Err(StructureError::ForeignStampSlot);
        }
        self.bounds.invalidate();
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
            bounds: Some(&self.bounds),
        }
    }

    /// O(1) zero-copy transpose flipping `Major::Col <-> Major::Row`.
    #[inline]
    pub fn into_transpose(self) -> Self {
        Self {
            pattern: self.pattern.into_transpose(),
            values: self.values,
            bounds: self.bounds,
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

mod view;

pub use view::{CompressedIter, CompressedView, PatternValues};
