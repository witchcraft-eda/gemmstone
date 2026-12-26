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
        if other.major != self.pattern.major {
            return Err(StructureError::WrongMajor {
                expected: self.pattern.major,
                actual: other.major,
            });
        }
        if !other.matches_pattern(&self.pattern) {
            return Err(StructureError::PatternMismatch);
        }
        self.bounds.invalidate();
        for (dst, &src) in self.values.iter_mut().zip(other.values) {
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
    bounds: Option<&'a CachedValueBounds>,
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
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `values.len() != pattern.nnz()`.
    #[inline]
    pub fn from_parts(
        pattern: &'a CompressedPattern<I>,
        values: &'a [T],
    ) -> Result<Self, StructureError> {
        if pattern.nnz() != values.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: pattern.nnz(),
                values_len: values.len(),
            });
        }
        Ok(Self {
            major: pattern.major,
            nrows: pattern.nrows,
            ncols: pattern.ncols,
            ptrs: &pattern.ptrs,
            indices: &pattern.indices,
            values,
            pattern_hash: pattern.pattern_hash,
            bounds: None,
        })
    }

    #[inline]
    pub(crate) fn values_within_bounds(self, bounds: ProductBounds<T::Real>) -> bool
    where
        T: KernelScalar,
    {
        match self.bounds {
            Some(cache) => cache.values_within(self.values, bounds),
            None => self.values.iter().all(|&v| bounds.contains(v)),
        }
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

    pub(crate) fn check_pattern(self, pattern: &CompressedPattern<I>) -> Result<(), SolveError> {
        if self.shape() != pattern.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: pattern.shape(),
                actual: self.shape(),
            });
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

    /// Binary search for `(lane, minor)` in this sorted view, returning its flat value offset.
    #[inline]
    pub fn find_offset(self, lane: usize, minor: usize) -> Option<usize> {
        if lane >= self.major_dim() {
            return None;
        }
        let target = I::try_from_usize(minor)?;
        let start = self.ptrs[lane].to_usize();
        let end = self.ptrs[lane + 1].to_usize();
        let pos = self.indices[start..end].binary_search(&target).ok()?;
        Some(start + pos)
    }

    /// Look up the stored value at logical coordinate `(row, col)` in O(`log deg`), returning
    /// `None` if `(row, col)` is out of bounds or structurally absent.
    #[inline]
    pub fn get(self, row: usize, col: usize) -> Option<&'a T> {
        let (lane, minor) = match self.major {
            Major::Col => (col, row),
            Major::Row => (row, col),
        };
        let offset = self.find_offset(lane, minor)?;
        self.values.get(offset)
    }

    /// Iterate over all stored `(row, col, &value)` entries in compressed storage order.
    #[inline]
    pub fn iter(self) -> CompressedIter<'a, T, I> {
        let mut iter = CompressedIter {
            major: self.major,
            ptrs: self.ptrs,
            indices: self.indices,
            values: self.values,
            lane: 0,
            pos: 0,
            lane_end: 0,
            num_lanes: self.major_dim(),
        };
        iter.advance_to_nonempty_lane();
        iter
    }

    /// Convert this view to an owned [`CompressedMat`] with the requested storage orientation
    /// (`Major::Col` for CSC, `Major::Row` for CSR), preserving logical `(row, col)` entries.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    pub fn to_major(self, major: Major) -> Result<CompressedMat<T, I>, StructureError>
    where
        T: Copy,
    {
        if self.major == major {
            return Ok(CompressedMat {
                pattern: self.to_pattern(),
                values: self.values.to_vec(),
                bounds: self.bounds.cloned().unwrap_or_default(),
            });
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
        let mut dst_values = if nnz == 0 {
            Vec::new()
        } else {
            vec![self.values[0]; nnz]
        };

        for lane in 0..src_major {
            let lane_i = I::try_from_usize(lane).ok_or(StructureError::IndexOverflow)?;
            let (minors, vals) = self.lane(lane);
            for (&minor, &val) in minors.iter().zip(vals) {
                let dst_lane = minor.to_usize();
                let pos = cursor[dst_lane];
                dst_indices[pos] = lane_i;
                dst_values[pos] = val;
                cursor[dst_lane] = pos + 1;
            }
        }
        let pattern =
            CompressedPattern::from_validated(major, self.nrows, self.ncols, dst_ptrs, dst_indices);
        Ok(CompressedMat {
            pattern,
            values: dst_values,
            bounds: self.bounds.cloned().unwrap_or_default(),
        })
    }

    /// Convert this view to an owned CSC (`Major::Col`) matrix.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    #[inline]
    pub fn to_csc(self) -> Result<CompressedMat<T, I>, StructureError>
    where
        T: Copy,
    {
        self.to_major(Major::Col)
    }

    /// Convert this view to an owned CSR (`Major::Row`) matrix.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if converted lane pointers or minor indices
    /// overflow `I`.
    #[inline]
    pub fn to_csr(self) -> Result<CompressedMat<T, I>, StructureError>
    where
        T: Copy,
    {
        self.to_major(Major::Row)
    }

    /// Return `self + shift * I` for a square sparse matrix, inserting any missing diagonal
    /// entries into the sorted lanes while preserving storage orientation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `self` is not square, or [`SolveError::Structure`]
    /// wrapping [`StructureError::IndexOverflow`] if diagonal indices or pointers overflow `I`.
    pub fn add_diag(self, shift: T) -> Result<CompressedMat<T, I>, SolveError>
    where
        T: KernelScalar,
    {
        if self.nrows != self.ncols {
            return Err(SolveError::NonSquare);
        }
        let n = self.nrows;
        let mut ptrs = Vec::with_capacity(n + 1);
        let mut indices = Vec::with_capacity(self.nnz().saturating_add(n));
        let mut values = Vec::with_capacity(self.nnz().saturating_add(n));
        ptrs.push(I::zero());

        for lane in 0..n {
            let diag_i = I::try_from_usize(lane).ok_or(StructureError::IndexOverflow)?;
            let (minors, vals) = self.lane(lane);
            let mut emitted_diag = false;
            for (&m, &v) in minors.iter().zip(vals) {
                let mu = m.to_usize();
                if !emitted_diag && mu > lane {
                    indices.push(diag_i);
                    values.push(shift);
                    emitted_diag = true;
                }
                if mu == lane {
                    indices.push(m);
                    values.push(v + shift);
                    emitted_diag = true;
                } else {
                    indices.push(m);
                    values.push(v);
                }
            }
            if !emitted_diag {
                indices.push(diag_i);
                values.push(shift);
            }
            ptrs.push(I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?);
        }

        let pattern = CompressedPattern::from_validated(self.major, n, n, ptrs, indices);
        Ok(CompressedMat {
            pattern,
            values,
            bounds: CachedValueBounds::new(),
        })
    }

    /// Compute the general-pattern sparse linear combination `alpha * self + beta * other`.
    ///
    /// Preserves `self`'s orientation (converting `other` if its orientation differs) and the
    /// structural union of both patterns. When both views share an identical pattern, shares the
    /// pattern `Arc` in O(`nnz`) without rebuilding indices.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `self.shape() != other.shape()`, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if converting
    /// orientations or forming the structural union overflows `I`.
    pub fn try_add(
        self,
        alpha: T,
        other: CompressedView<'_, T, I>,
        beta: T,
    ) -> Result<CompressedMat<T, I>, SolveError>
    where
        T: KernelScalar,
    {
        if self.shape() != other.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: self.shape(),
                actual: other.shape(),
            });
        }
        if self.major != other.major {
            let converted = other.to_major(self.major)?;
            return self.try_add(alpha, converted.as_view(), beta);
        }

        // Fast path: identical pattern (O(1) Arc pointer check when shared).
        let same_pattern = self.pattern_hash == other.pattern_hash
            && (Arc::ptr_eq(self.ptrs, other.ptrs) || *self.ptrs == *other.ptrs)
            && (Arc::ptr_eq(self.indices, other.indices) || *self.indices == *other.indices);
        if same_pattern {
            let mut values = Vec::with_capacity(self.values.len());
            for (&a, &b) in self.values.iter().zip(other.values) {
                values.push(Arithmetic::mul_add(
                    alpha,
                    a,
                    KernelScalar::mul_fast(beta, b),
                ));
            }
            return Ok(CompressedMat {
                pattern: self.to_pattern(),
                values,
                bounds: CachedValueBounds::new(),
            });
        }

        let major_dim = self.major_dim();
        let mut ptrs = Vec::with_capacity(major_dim + 1);
        let mut indices = Vec::with_capacity(self.nnz().max(other.nnz()));
        let mut values = Vec::with_capacity(self.nnz().max(other.nnz()));
        ptrs.push(I::zero());

        for lane in 0..major_dim {
            let (ia, va) = self.lane(lane);
            let (ib, vb) = other.lane(lane);
            let (mut pa, mut pb) = (0usize, 0usize);
            while pa < ia.len() && pb < ib.len() {
                match ia[pa].cmp(&ib[pb]) {
                    std::cmp::Ordering::Less => {
                        indices.push(ia[pa]);
                        values.push(KernelScalar::mul_fast(alpha, va[pa]));
                        pa += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        indices.push(ib[pb]);
                        values.push(KernelScalar::mul_fast(beta, vb[pb]));
                        pb += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        indices.push(ia[pa]);
                        values.push(Arithmetic::mul_add(
                            alpha,
                            va[pa],
                            KernelScalar::mul_fast(beta, vb[pb]),
                        ));
                        pa += 1;
                        pb += 1;
                    }
                }
            }
            while pa < ia.len() {
                indices.push(ia[pa]);
                values.push(KernelScalar::mul_fast(alpha, va[pa]));
                pa += 1;
            }
            while pb < ib.len() {
                indices.push(ib[pb]);
                values.push(KernelScalar::mul_fast(beta, vb[pb]));
                pb += 1;
            }
            ptrs.push(I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?);
        }

        let pattern =
            CompressedPattern::from_validated(self.major, self.nrows, self.ncols, ptrs, indices);
        Ok(CompressedMat {
            pattern,
            values,
            bounds: CachedValueBounds::new(),
        })
    }

    /// Compute the sparse matrix product `C = self * rhs` (Gustavson SpGEMM) in `self`'s
    /// storage orientation.
    ///
    /// Accepts any CSC/CSR combination for `self` and `rhs`, converting `rhs` to match `self`'s
    /// orientation when needed. Explicit zero products are omitted while non-finite entries are
    /// preserved.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `self.ncols() != rhs.nrows()`, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if result dimensions,
    /// indices, or pointers overflow `I`.
    pub fn try_mul(self, rhs: CompressedView<'_, T, I>) -> Result<CompressedMat<T, I>, SolveError>
    where
        T: KernelScalar,
    {
        if self.ncols != rhs.nrows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.ncols, rhs.ncols),
                actual: rhs.shape(),
            });
        }
        let m = self.nrows;
        let n = rhs.ncols;
        if m > I::MAX_USIZE
            || n > I::MAX_USIZE
            || m.checked_add(1).is_none()
            || n.checked_add(1).is_none()
        {
            return Err(StructureError::IndexOverflow.into());
        }
        if self.major != rhs.major {
            let converted = rhs.to_major(self.major)?;
            return self.try_mul(converted.as_view());
        }

        let (major_dim, minor_dim) = match self.major {
            Major::Row => (m, n),
            Major::Col => (n, m),
        };
        if m == 0 || n == 0 || self.ncols == 0 || self.nnz() == 0 || rhs.nnz() == 0 {
            let ptrs = vec![I::zero(); major_dim + 1];
            let pattern = CompressedPattern::from_validated(self.major, m, n, ptrs, Vec::new());
            return Ok(CompressedMat {
                pattern,
                values: Vec::new(),
                bounds: CachedValueBounds::all_zero(),
            });
        }

        let mut ptrs = Vec::with_capacity(major_dim + 1);
        let mut indices = Vec::with_capacity(self.nnz().max(rhs.nnz()));
        let mut values = Vec::with_capacity(self.nnz().max(rhs.nnz()));
        ptrs.push(I::zero());

        let mut marker = vec![usize::MAX; minor_dim];
        let mut acc = vec![T::ZERO; minor_dim];
        let mut active: Vec<usize> = Vec::new();

        match self.major {
            Major::Row => {
                // CSR * CSR -> CSR: row i of C = sum_{k in row(A, i)} A[i, k] * row(B, k).
                for i in 0..m {
                    active.clear();
                    let (a_cols, a_vals) = self.lane(i);
                    for (&k_i, &a_ik) in a_cols.iter().zip(a_vals) {
                        let (b_cols, b_vals) = rhs.lane(k_i.to_usize());
                        for (&j_i, &b_kj) in b_cols.iter().zip(b_vals) {
                            let j = j_i.to_usize();
                            if marker[j] != i {
                                marker[j] = i;
                                active.push(j);
                                acc[j] = KernelScalar::mul_fast(a_ik, b_kj);
                            } else {
                                acc[j] = Arithmetic::mul_add(a_ik, b_kj, acc[j]);
                            }
                        }
                    }
                    active.sort_unstable();
                    for &j in &active {
                        let val = acc[j];
                        acc[j] = T::ZERO;
                        if val != T::ZERO {
                            indices
                                .push(I::try_from_usize(j).ok_or(StructureError::IndexOverflow)?);
                            values.push(val);
                        }
                    }
                    ptrs.push(
                        I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?,
                    );
                }
            }
            Major::Col => {
                // CSC * CSC -> CSC: col j of C = sum_{k in col(B, j)} B[k, j] * col(A, k).
                for j in 0..n {
                    active.clear();
                    let (b_rows, b_vals) = rhs.lane(j);
                    for (&k_i, &b_kj) in b_rows.iter().zip(b_vals) {
                        let (a_rows, a_vals) = self.lane(k_i.to_usize());
                        for (&i_i, &a_ik) in a_rows.iter().zip(a_vals) {
                            let i = i_i.to_usize();
                            if marker[i] != j {
                                marker[i] = j;
                                active.push(i);
                                acc[i] = KernelScalar::mul_fast(a_ik, b_kj);
                            } else {
                                acc[i] = Arithmetic::mul_add(a_ik, b_kj, acc[i]);
                            }
                        }
                    }
                    active.sort_unstable();
                    for &i in &active {
                        let val = acc[i];
                        acc[i] = T::ZERO;
                        if val != T::ZERO {
                            indices
                                .push(I::try_from_usize(i).ok_or(StructureError::IndexOverflow)?);
                            values.push(val);
                        }
                    }
                    ptrs.push(
                        I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?,
                    );
                }
            }
        }

        let pattern = CompressedPattern::from_validated(self.major, m, n, ptrs, indices);
        Ok(CompressedMat {
            pattern,
            values,
            bounds: CachedValueBounds::new(),
        })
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
            bounds: self.bounds,
        }
    }

    /// Materialize into a dense [`Mat<T>`].
    pub fn to_dense(self) -> Mat<T>
    where
        T: KernelScalar,
    {
        self.try_to_dense()
            .expect("dense matrix dimensions overflow layout or memory")
    }

    /// Fallibly materialize into a dense [`Mat<T>`], returning an error if `nrows * ncols`
    /// overflows layout bounds or memory allocation fails.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if `self.nrows() * self.ncols()` overflows dense layout
    /// bounds or memory allocation fails.
    pub fn try_to_dense(self) -> Result<Mat<T>, SolveError>
    where
        T: KernelScalar,
    {
        let mut out = Mat::<T>::try_zeros(self.nrows, self.ncols)?;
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
        Ok(out)
    }
}

/// Iterator over stored `(row, col, &value)` entries of a [`CompressedView`] or [`CompressedMat`]
/// in compressed storage order.
#[derive(Clone, Debug)]
pub struct CompressedIter<'a, T, I: SparseIndex = usize> {
    major: Major,
    ptrs: &'a [I],
    indices: &'a [I],
    values: &'a [T],
    lane: usize,
    pos: usize,
    lane_end: usize,
    num_lanes: usize,
}

impl<T, I: SparseIndex> CompressedIter<'_, T, I> {
    #[inline]
    fn advance_to_nonempty_lane(&mut self) {
        while self.lane < self.num_lanes {
            let end = self.ptrs[self.lane + 1].to_usize();
            if self.pos < end {
                self.lane_end = end;
                return;
            }
            self.lane += 1;
        }
        self.lane_end = self.pos;
    }
}

impl<'a, T, I: SparseIndex> Iterator for CompressedIter<'a, T, I> {
    type Item = (usize, usize, &'a T);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.values.len() {
            return None;
        }
        let minor = self.indices[self.pos].to_usize();
        let val = &self.values[self.pos];
        let coord = match self.major {
            Major::Col => (minor, self.lane),
            Major::Row => (self.lane, minor),
        };
        self.pos += 1;
        if self.pos >= self.lane_end {
            self.lane += 1;
            self.advance_to_nonempty_lane();
        }
        Some((coord.0, coord.1, val))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.values.len().saturating_sub(self.pos);
        (rem, Some(rem))
    }
}

impl<T, I: SparseIndex> ExactSizeIterator for CompressedIter<'_, T, I> {}
impl<T, I: SparseIndex> FusedIterator for CompressedIter<'_, T, I> {}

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
/// use gemmstone_sparse::{Complex, PatternBuilder, StructureError};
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
/// # Ok::<(), StructureError>(())
/// ```
#[derive(Clone, Debug)]
pub struct PatternValues<'a, T, I: SparseIndex = usize> {
    pattern: &'a CompressedPattern<I>,
    values: Vec<T>,
    bounds: CachedValueBounds,
}

impl<I: SparseIndex> CompressedPattern<I> {
    /// Allocate a numeric buffer without copying any part of the pattern.
    pub fn filled<T: Clone>(&self, value: T) -> PatternValues<'_, T, I> {
        PatternValues {
            pattern: self,
            values: vec![value; self.nnz()],
            bounds: CachedValueBounds::new(),
        }
    }
    /// Adopt an existing value vector after validating its length.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `values.len() != self.nnz()`.
    pub fn bind<T>(&self, values: Vec<T>) -> Result<PatternValues<'_, T, I>, StructureError> {
        CompressedView::from_parts(self, &values)?;
        Ok(PatternValues {
            pattern: self,
            values,
            bounds: CachedValueBounds::new(),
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
        self.bounds.invalidate();
        &mut self.values
    }
    /// Recover the vector for use elsewhere.
    pub fn into_values(self) -> Vec<T> {
        self.values
    }
    /// Borrow the matrix without allocation.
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

    /// Look up the stored value at logical coordinate `(row, col)` in O(`log deg`).
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        self.as_view().get(row, col)
    }

    /// Mutably look up the stored value at logical coordinate `(row, col)` in O(`log deg`).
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

    /// Zero all numeric entries without altering the sparsity pattern or reallocating.
    #[inline]
    pub fn fill_zero(&mut self)
    where
        T: KernelScalar,
    {
        self.values.fill(T::ZERO);
        self.bounds.set_all_zero();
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
    /// Returns [`StructureError::PointerValueMismatch`] if `src.len() != self.values().len()`.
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
    /// Add to a slot after checking its originating pattern.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::ForeignStampSlot`] if `slot` does not belong to `self.pattern()`.
    pub fn try_stamp(&mut self, slot: StampSlot, delta: T) -> Result<(), StructureError>
    where
        T: AddAssign,
    {
        if !slot.matches(self.pattern) {
            return Err(StructureError::ForeignStampSlot);
        }
        self.bounds.invalidate();
        self.values[slot.offset()] += delta;
        Ok(())
    }
    /// Form `self = alpha * a + beta * b` without allocating or restamping.
    /// Both patterns must match before the first write. Shared patterns take
    /// constant time to validate. Equivalent patterns compare structurally.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PatternMismatch`] if `a` or `b` has a sparsity pattern different
    /// from `self.pattern()`.
    pub fn zip_linear<A: Copy, B: Copy, L, R>(
        &mut self,
        a: &PatternValues<'_, A, I>,
        alpha: L,
        b: &PatternValues<'_, B, I>,
        beta: R,
    ) -> Result<(), StructureError>
    where
        L: Copy + std::ops::Mul<A>,
        R: Copy + std::ops::Mul<B>,
        L::Output: std::ops::Add<R::Output, Output = T>,
    {
        for p in [a.pattern, b.pattern] {
            if !std::ptr::eq(p, self.pattern) && p != self.pattern {
                return Err(StructureError::PatternMismatch);
            }
        }
        self.bounds.invalidate();
        for ((dst, &a), &b) in self.values.iter_mut().zip(&a.values).zip(&b.values) {
            *dst = alpha * a + beta * b;
        }
        Ok(())
    }
}

impl<T: std::fmt::Display, I: SparseIndex> std::fmt::Display for CompressedView<'_, T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const MAX_PREVIEW: usize = 16;

        let major_str = match self.major() {
            Major::Col => "CSC",
            Major::Row => "CSR",
        };
        let total = (self.nrows() as f64) * (self.ncols() as f64);
        let density_pct = if total > 0.0 {
            100.0 * (self.nnz() as f64) / total
        } else {
            0.0
        };

        write!(
            f,
            "CompressedMat({}x{}, {}, nnz={}, density={density_pct:.2}%)",
            self.nrows(),
            self.ncols(),
            major_str,
            self.nnz()
        )?;

        if self.nnz() == 0 {
            return Ok(());
        }

        f.write_str(" [")?;
        for (idx, (r, c, v)) in self.iter().take(MAX_PREVIEW).enumerate() {
            if idx > 0 {
                f.write_str(", ")?;
            }
            write!(f, "({r}, {c})={v}")?;
        }

        if self.nnz() > MAX_PREVIEW {
            write!(f, ", ... ({} more)", self.nnz() - MAX_PREVIEW)?;
        }
        f.write_str("]")
    }
}

impl<T: std::fmt::Display, I: SparseIndex> std::fmt::Display for CompressedMat<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_view().fmt(f)
    }
}
