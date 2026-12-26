//! Triplet (COO) sparse assembly and pattern-locked EDA stamping (`StampMap`, `StampSlot`).
use crate::compressed::{CompressedMat, CompressedPattern, Major, PatternValues};
use crate::index::SparseIndex;
use gemmstone_core::{KernelScalar, ProductAccumulator, SolveError, StructureError};
use std::ops::AddAssign;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

static NEXT_PATTERN_SLOTS_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_pattern_slots_id() -> u64 {
    NEXT_PATTERN_SLOTS_ID.fetch_add(1, AtomicOrdering::Relaxed)
}

// The pointer/index hash is unchanged by a zero-copy transpose and does
// not encode the minor dimension. Check both the layout and shape too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StampPattern {
    major: Major,
    shape: (usize, usize),
    hash: u128,
}

impl StampPattern {
    fn of<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Self {
        Self {
            major: pattern.major(),
            shape: pattern.shape(),
            hash: pattern.pattern_hash(),
        }
    }
}

/// A position in the compressed pattern used to produce a [`StampMap`].
///
/// Slots can be reused after value changes and with clones of the same pattern.
/// Transposing the matrix or changing its storage order invalidates them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StampSlot {
    offset: usize,
    pattern: StampPattern,
}

impl StampSlot {
    /// Position in the original matrix's values. Direct indexing skips pattern validation.
    #[inline]
    pub const fn offset(self) -> usize {
        self.offset
    }

    pub(crate) fn matches<I: SparseIndex>(self, pattern: &CompressedPattern<I>) -> bool {
        self.offset < pattern.nnz() && self.pattern == StampPattern::of(pattern)
    }
}

/// Mapping from original COO triplet index to compressed value-array offset.
///
/// Multiple triplets targeting the same `(row, col)` entry resolve to the same [`StampSlot`],
/// enabling O(1) zero-allocation Newton-Raphson / transient device stamping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StampMap {
    offsets: Vec<usize>,
    nnz: usize,
    pattern: StampPattern,
}

impl StampMap {
    /// Resolve `triplet_idx` for [`CompressedMat::stamp`] or [`CompressedMat::try_stamp`].
    ///
    /// # Panics
    /// Panics if `triplet_idx >= self.len()`.
    #[inline]
    pub fn slot(&self, triplet_idx: usize) -> StampSlot {
        self.try_slot(triplet_idx)
            .expect("triplet index out of bounds")
    }

    /// Fallible version of [`Self::slot`].
    #[inline]
    pub fn try_slot(&self, triplet_idx: usize) -> Option<StampSlot> {
        Some(StampSlot {
            offset: *self.offsets.get(triplet_idx)?,
            pattern: self.pattern,
        })
    }

    /// Number of original triplets, counting duplicates.
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Whether there were no triplets.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Number of unique compressed nonzero slots produced during compilation.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }
}

/// Zero-allocation slot-bound gather and accumulation map linking external dense source arrays
/// (e.g. element/device conductance buffers) directly to a fixed [`CompressedPattern`].
///
/// Entries with a single contributor copy in one linear pass (`dst[k] = src[primary[k]]`),
/// while duplicate coordinates mapped to the same compressed slot accumulate via `extra_slots`.
#[derive(Clone, Debug)]
pub struct PatternSlots<I: SparseIndex = usize> {
    slots_id: u64,
    pattern: CompressedPattern<I>,
    primary_slots: Arc<[usize]>,
    extra_slots: Arc<[(usize, usize)]>,
    min_src_len: usize,
}

impl<I: SparseIndex> PartialEq for PatternSlots<I> {
    fn eq(&self, other: &Self) -> bool {
        self.min_src_len == other.min_src_len
            && self.pattern == other.pattern
            && (Arc::ptr_eq(&self.primary_slots, &other.primary_slots)
                || *self.primary_slots == *other.primary_slots)
            && (Arc::ptr_eq(&self.extra_slots, &other.extra_slots)
                || *self.extra_slots == *other.extra_slots)
    }
}

impl<I: SparseIndex> Eq for PatternSlots<I> {}

impl<I: SparseIndex> PatternSlots<I> {
    /// Build a reusable gather/stamp plan mapping each triplet `k` in `map` to `src_slots[k]`.
    ///
    /// Rejects foreign stamp maps, mismatched `src_slots.len() != map.len()`, or patterns
    /// containing entries with no mapped source slot.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PatternMismatch`] if `map` does not match `pattern` or leaves any
    /// compressed entry unmapped, [`StructureError::PointerValueMismatch`] if
    /// `src_slots.len() != map.len()`, or [`StructureError::IndexOverflow`] if a source slot index
    /// equals `usize::MAX`.
    pub fn from_stamp_map(
        pattern: &CompressedPattern<I>,
        map: &StampMap,
        src_slots: &[usize],
    ) -> Result<Self, StructureError> {
        if map.pattern != StampPattern::of(pattern) {
            return Err(StructureError::PatternMismatch);
        }
        if src_slots.len() != map.offsets.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: map.offsets.len(),
                values_len: src_slots.len(),
            });
        }
        let nnz = pattern.nnz();
        let mut primary_slots = vec![usize::MAX; nnz];
        let mut extra_slots = Vec::new();
        let mut min_src_len = 0usize;
        for (&dst_pos, &src_slot) in map.offsets.iter().zip(src_slots.iter()) {
            let next_len = src_slot
                .checked_add(1)
                .ok_or(StructureError::IndexOverflow)?;
            if next_len > min_src_len {
                min_src_len = next_len;
            }
            if primary_slots[dst_pos] == usize::MAX {
                primary_slots[dst_pos] = src_slot;
            } else {
                extra_slots.push((dst_pos, src_slot));
            }
        }
        if primary_slots.contains(&usize::MAX) {
            return Err(StructureError::PatternMismatch);
        }
        Ok(Self {
            slots_id: next_pattern_slots_id(),
            pattern: pattern.clone(),
            primary_slots: primary_slots.into(),
            extra_slots: extra_slots.into(),
            min_src_len,
        })
    }

    /// Build a unique 1-to-1 gather/stamp plan where compressed nonzero `pos` reads directly
    /// from `src[primary_slots[pos]]` (zero duplicate contributors).
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `primary_slots.len() != pattern.nnz()`,
    /// or [`StructureError::IndexOverflow`] if any source slot index equals `usize::MAX`.
    pub fn from_primary_slots(
        pattern: &CompressedPattern<I>,
        primary_slots: Vec<usize>,
    ) -> Result<Self, StructureError> {
        if primary_slots.len() != pattern.nnz() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: pattern.nnz(),
                values_len: primary_slots.len(),
            });
        }

        let mut min_src_len = 0usize;

        for &src_slot in &primary_slots {
            let next_len = src_slot
                .checked_add(1)
                .ok_or(StructureError::IndexOverflow)?;

            if next_len > min_src_len {
                min_src_len = next_len;
            }
        }

        Ok(Self {
            slots_id: next_pattern_slots_id(),
            pattern: pattern.clone(),
            primary_slots: primary_slots.into(),
            extra_slots: Vec::new().into(),
            min_src_len,
        })
    }

    /// Build a gather/stamp plan where triplet `k` in `map` reads directly from `src[k]`.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PatternMismatch`] if `map` does not match `pattern` or leaves any
    /// compressed entry unmapped, or [`StructureError::IndexOverflow`] if a triplet index
    /// overflows `usize`.
    pub fn from_map(
        pattern: &CompressedPattern<I>,
        map: &StampMap,
    ) -> Result<Self, StructureError> {
        let src_slots: Vec<usize> = (0..map.len()).collect();
        Self::from_stamp_map(pattern, map, &src_slots)
    }

    /// Unique internal cache tag identifying this immutable slot binding.
    #[inline]
    pub(crate) fn slots_id(&self) -> u64 {
        self.slots_id
    }

    /// Returns `true` when every compressed entry maps to exactly one source slot (no additive
    /// duplicate entries in [`Self::extra_slots`]).
    #[inline]
    pub fn is_unique(&self) -> bool {
        self.extra_slots.is_empty()
    }

    /// Primary source slot index for each compressed nonzero position (`0..self.nnz()`).
    #[inline]
    pub fn primary_slots(&self) -> &[usize] {
        &self.primary_slots
    }

    /// Additional `(compressed_pos, src_slot)` additive contributors when multiple source slots
    /// map to the same `(row, col)` entry.
    #[inline]
    pub fn extra_slots(&self) -> &[(usize, usize)] {
        &self.extra_slots
    }

    /// Immutable sparsity pattern bound to this gather plan.
    #[inline]
    pub fn pattern(&self) -> &CompressedPattern<I> {
        &self.pattern
    }

    /// Number of unique compressed nonzero slots written by this plan.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.primary_slots.len()
    }

    /// Minimum source slice length required by [`Self::gather_into_slice`] and friends.
    #[inline]
    pub fn min_source_len(&self) -> usize {
        self.min_src_len
    }

    /// Overwrite `dst` (length `self.nnz()`) by gathering and summing mapped source slots from
    /// `src` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `dst.len() != self.nnz()`, or
    /// [`StructureError::IndexOutOfBounds`] if `src.len() < self.min_source_len()`.
    #[inline]
    pub fn gather_into_slice<T: Copy + AddAssign>(
        &self,
        src: &[T],
        dst: &mut [T],
    ) -> Result<(), StructureError> {
        if dst.len() != self.primary_slots.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: self.primary_slots.len(),
                values_len: dst.len(),
            });
        }
        if src.len() < self.min_src_len {
            return Err(StructureError::IndexOutOfBounds {
                index: self.min_src_len - 1,
                bound: src.len(),
            });
        }
        for (d, &slot) in dst.iter_mut().zip(self.primary_slots.iter()) {
            *d = src[slot];
        }
        for &(pos, slot) in self.extra_slots.iter() {
            dst[pos] += src[slot];
        }
        Ok(())
    }

    /// Overwrite `dst.values_mut()` by gathering mapped source slots from `src` after verifying
    /// pattern equality (O(1) when sharing an `Arc` pattern).
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PatternMismatch`] if `dst.pattern() != self.pattern()`, or
    /// [`StructureError::IndexOutOfBounds`] if `src.len() < self.min_source_len()`.
    #[inline]
    pub fn gather_into_mat<T: Copy + AddAssign>(
        &self,
        src: &[T],
        dst: &mut CompressedMat<T, I>,
    ) -> Result<(), StructureError> {
        if dst.pattern() != &self.pattern {
            return Err(StructureError::PatternMismatch);
        }
        self.gather_into_slice(src, dst.values_mut())
    }

    /// Overwrite `dst.values_mut()` on a [`PatternValues`] buffer after verifying pattern equality.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PatternMismatch`] if `dst.pattern() != self.pattern()`, or
    /// [`StructureError::IndexOutOfBounds`] if `src.len() < self.min_source_len()`.
    #[inline]
    pub fn gather_into_values<T: Copy + AddAssign>(
        &self,
        src: &[T],
        dst: &mut PatternValues<'_, T, I>,
    ) -> Result<(), StructureError> {
        if dst.pattern() != &self.pattern {
            return Err(StructureError::PatternMismatch);
        }
        self.gather_into_slice(src, dst.values_mut())
    }

    /// Additively accumulate mapped `deltas` into `dst` (without clearing `dst` first) with
    /// **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `dst.len() != self.nnz()`, or
    /// [`StructureError::IndexOutOfBounds`] if `deltas.len() < self.min_source_len()`.
    #[inline]
    pub fn stamp_into_slice<T: Copy + AddAssign>(
        &self,
        deltas: &[T],
        dst: &mut [T],
    ) -> Result<(), StructureError> {
        if dst.len() != self.primary_slots.len() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: self.primary_slots.len(),
                values_len: dst.len(),
            });
        }
        if deltas.len() < self.min_src_len {
            return Err(StructureError::IndexOutOfBounds {
                index: self.min_src_len - 1,
                bound: deltas.len(),
            });
        }
        for (d, &slot) in dst.iter_mut().zip(self.primary_slots.iter()) {
            *d += deltas[slot];
        }
        for &(pos, slot) in self.extra_slots.iter() {
            dst[pos] += deltas[slot];
        }
        Ok(())
    }

    /// Additively accumulate mapped `deltas` into a [`CompressedMat`] after verifying pattern equality.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PatternMismatch`] if `dst.pattern() != self.pattern()`, or
    /// [`StructureError::IndexOutOfBounds`] if `deltas.len() < self.min_source_len()`.
    #[inline]
    pub fn stamp_into_mat<T: Copy + AddAssign>(
        &self,
        deltas: &[T],
        dst: &mut CompressedMat<T, I>,
    ) -> Result<(), StructureError> {
        if dst.pattern() != &self.pattern {
            return Err(StructureError::PatternMismatch);
        }
        self.stamp_into_slice(deltas, dst.values_mut())
    }

    /// Additively accumulate mapped `deltas` into a [`PatternValues`] buffer after verifying
    /// pattern equality.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PatternMismatch`] if `dst.pattern() != self.pattern()`, or
    /// [`StructureError::IndexOutOfBounds`] if `deltas.len() < self.min_source_len()`.
    #[inline]
    pub fn stamp_into_values<T: Copy + AddAssign>(
        &self,
        deltas: &[T],
        dst: &mut PatternValues<'_, T, I>,
    ) -> Result<(), StructureError> {
        if dst.pattern() != &self.pattern {
            return Err(StructureError::PatternMismatch);
        }
        self.stamp_into_slice(deltas, dst.values_mut())
    }
}

/// Reduced sparse linear system produced by [`Coo::compile_dirichlet_csr`] or
/// [`Coo::compile_dirichlet_csc`].
#[derive(Clone, Debug, PartialEq)]
pub struct DirichletSystem<T, I: SparseIndex = usize> {
    /// Reduced sparse matrix over the free (non-eliminated) unknowns.
    pub matrix: CompressedMat<T, I>,
    /// Reduced right-hand side `rhs[orig] - sum_{j eliminated} A[orig, j] * known_values[j]`.
    pub rhs: Vec<T>,
    /// Mapping `free_to_orig[u]` from reduced unknown `u` back to its original index.
    pub free_to_orig: Vec<usize>,
}

impl<T: Copy, I: SparseIndex> DirichletSystem<T, I> {
    /// Reconstruct the full solution vector by starting from `known_values` and scattering
    /// `x_free[u]` into `result[free_to_orig[u]]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x_free.len() != self.free_to_orig.len()`, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOutOfBounds`] if any index in
    /// `self.free_to_orig` is out of bounds for `known_values`.
    pub fn scatter_solution(&self, x_free: &[T], known_values: &[T]) -> Result<Vec<T>, SolveError> {
        let n_free = self.free_to_orig.len();
        if x_free.len() != n_free {
            return Err(SolveError::DimensionMismatch {
                expected: (n_free, 1),
                actual: (x_free.len(), 1),
            });
        }
        let mut full = known_values.to_vec();
        let full_len = full.len();
        for (&orig, &val) in self.free_to_orig.iter().zip(x_free.iter()) {
            let slot = full.get_mut(orig).ok_or(StructureError::IndexOutOfBounds {
                index: orig,
                bound: full_len,
            })?;
            *slot = val;
        }
        Ok(full)
    }
}

/// Coordinate (triplet) builder for assembling sparse matrices and compiling to CSC/CSR.
///
/// Compilation sums duplicates in insertion order with extended-range compensation.
/// The result occupies one slot even when the sum is zero.
///
/// ```
/// use gemmstone_sparse::Coo;
///
/// let mut coo = Coo::<f64, u32>::new(2, 2);
/// let i = coo.push(1, 0, 3.0);
/// coo.push(1, 0, 4.0);
/// let (mut matrix, map) = coo.compile_csc()?;
/// matrix.try_stamp(map.slot(i), -1.0)?;
/// assert_eq!(matrix.values(), &[6.0]);
/// # Ok::<(), gemmstone_sparse::StructureError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coo<T, I: SparseIndex = usize> {
    nrows: usize,
    ncols: usize,
    rows: Vec<I>,
    cols: Vec<I>,
    values: Vec<T>,
}

impl<T, I: SparseIndex> Coo<T, I> {
    /// Start an empty triplet list with fixed matrix dimensions.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            rows: Vec::new(),
            cols: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Reserve room for `capacity` triplets, counting duplicates separately.
    pub fn with_capacity(nrows: usize, ncols: usize, capacity: usize) -> Self {
        Self {
            nrows,
            ncols,
            rows: Vec::with_capacity(capacity),
            cols: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }

    /// Number of rows in the matrix being assembled.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns in the matrix being assembled.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Matrix dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Number of appended triplets, counting duplicates.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether no triplets have been appended.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Append a `(row, col, value)` triplet and return its triplet index for [`StampMap::slot`].
    ///
    /// # Panics
    /// Panics if `row >= self.nrows()`, `col >= self.ncols()`, or either index overflows `I`.
    #[inline]
    pub fn push(&mut self, row: usize, col: usize, value: T) -> usize {
        self.try_push(row, col, value)
            .expect("COO triplet index out of bounds or overflows SparseIndex")
    }

    /// Fallible version of [`Self::push`].
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOutOfBounds`] if `row >= self.nrows()` or
    /// `col >= self.ncols()`, or [`StructureError::IndexOverflow`] if `row` or `col` cannot be
    /// represented in `I`.
    #[inline]
    pub fn try_push(&mut self, row: usize, col: usize, value: T) -> Result<usize, StructureError> {
        if row >= self.nrows {
            return Err(StructureError::IndexOutOfBounds {
                index: row,
                bound: self.nrows,
            });
        }
        if col >= self.ncols {
            return Err(StructureError::IndexOutOfBounds {
                index: col,
                bound: self.ncols,
            });
        }
        let r = I::try_from_usize(row).ok_or(StructureError::IndexOverflow)?;
        let c = I::try_from_usize(col).ok_or(StructureError::IndexOverflow)?;
        let idx = self.values.len();
        self.rows.push(r);
        self.cols.push(c);
        self.values.push(value);
        Ok(idx)
    }

    /// Compile into a sorted, duplicate-summed CSC [`CompressedMat`] and its [`StampMap`].
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if dimensions or deduplicated nonzero counts
    /// overflow `I` (or `usize` for pointer length).
    pub fn compile_csc(self) -> Result<(CompressedMat<T, I>, StampMap), StructureError>
    where
        T: KernelScalar,
    {
        self.compile(Major::Col)
    }

    /// Compile into a sorted, duplicate-summed CSR [`CompressedMat`] and its [`StampMap`].
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if dimensions or deduplicated nonzero counts
    /// overflow `I` (or `usize` for pointer length).
    pub fn compile_csr(self) -> Result<(CompressedMat<T, I>, StampMap), StructureError>
    where
        T: KernelScalar,
    {
        self.compile(Major::Row)
    }

    /// Filter out every row and column marked `eliminated[i] == true` from a square triplet
    /// matrix and compile the remaining free submatrix into CSR storage.
    ///
    /// Returns `(reduced_mat, free_to_orig)` where `free_to_orig[u]` gives the original row/column
    /// index corresponding to reduced index `u`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the matrix is not square,
    /// [`SolveError::DimensionMismatch`] if `eliminated.len() != self.nrows()`, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if reduced dimensions
    /// or nonzero counts overflow `I`.
    pub fn compile_eliminated_csr(
        self,
        eliminated: &[bool],
    ) -> Result<(CompressedMat<T, I>, Vec<usize>), SolveError>
    where
        T: KernelScalar,
    {
        self.compile_eliminated(Major::Row, eliminated)
    }

    /// Filter out every row and column marked `eliminated[i] == true` from a square triplet
    /// matrix and compile the remaining free submatrix into CSC storage.
    ///
    /// Returns `(reduced_mat, free_to_orig)` where `free_to_orig[u]` gives the original row/column
    /// index corresponding to reduced index `u`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the matrix is not square,
    /// [`SolveError::DimensionMismatch`] if `eliminated.len() != self.nrows()`, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if reduced dimensions
    /// or nonzero counts overflow `I`.
    pub fn compile_eliminated_csc(
        self,
        eliminated: &[bool],
    ) -> Result<(CompressedMat<T, I>, Vec<usize>), SolveError>
    where
        T: KernelScalar,
    {
        self.compile_eliminated(Major::Col, eliminated)
    }

    /// Enforce Dirichlet boundary conditions `x[j] = known_values[j]` for every index with
    /// `eliminated[j] == true` on the square linear system `A x = rhs`, compiling the reduced
    /// free-unknown submatrix into CSR storage in a single pass.
    ///
    /// For each free unknown `u` (`orig = free_to_orig[u]`), the reduced right-hand side is
    /// accumulated with extended-range compensation as:
    ///
    /// `reduced_rhs[u] = rhs[orig] - sum_{j eliminated} A[orig, j] * known_values[j]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the matrix is not square,
    /// [`SolveError::DimensionMismatch`] if `eliminated`, `known_values`, or `rhs` does not have
    /// length `self.nrows()`, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if reduced dimensions or nonzero counts overflow `I`.
    pub fn compile_dirichlet_csr(
        self,
        eliminated: &[bool],
        known_values: &[T],
        rhs: &[T],
    ) -> Result<DirichletSystem<T, I>, SolveError>
    where
        T: KernelScalar,
    {
        self.compile_dirichlet(Major::Row, eliminated, known_values, rhs)
    }

    /// CSC-ordered counterpart of [`Self::compile_dirichlet_csr`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the matrix is not square,
    /// [`SolveError::DimensionMismatch`] if `eliminated`, `known_values`, or `rhs` does not have
    /// length `self.nrows()`, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if reduced dimensions or nonzero counts overflow `I`.
    pub fn compile_dirichlet_csc(
        self,
        eliminated: &[bool],
        known_values: &[T],
        rhs: &[T],
    ) -> Result<DirichletSystem<T, I>, SolveError>
    where
        T: KernelScalar,
    {
        self.compile_dirichlet(Major::Col, eliminated, known_values, rhs)
    }

    fn build_elimination_map(
        &self,
        eliminated: &[bool],
    ) -> Result<(Vec<usize>, Vec<usize>), SolveError> {
        if self.nrows != self.ncols {
            return Err(SolveError::NonSquare);
        }
        let n = self.nrows;
        if eliminated.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (eliminated.len(), 1),
            });
        }
        let mut orig_to_free = vec![usize::MAX; n];
        let mut free_to_orig = Vec::with_capacity(n);
        for (i, &is_elim) in eliminated.iter().enumerate() {
            if !is_elim {
                orig_to_free[i] = free_to_orig.len();
                free_to_orig.push(i);
            }
        }
        Ok((orig_to_free, free_to_orig))
    }

    fn compile_eliminated(
        self,
        major: Major,
        eliminated: &[bool],
    ) -> Result<(CompressedMat<T, I>, Vec<usize>), SolveError>
    where
        T: KernelScalar,
    {
        let (orig_to_free, free_to_orig) = self.build_elimination_map(eliminated)?;
        let n_free = free_to_orig.len();
        let mut reduced = Coo::<T, I>::with_capacity(n_free, n_free, self.len());
        for ((&r, &c), &v) in self.rows.iter().zip(&self.cols).zip(&self.values) {
            let ur = orig_to_free[r.to_usize()];
            let uc = orig_to_free[c.to_usize()];
            if ur != usize::MAX && uc != usize::MAX {
                reduced.try_push(ur, uc, v)?;
            }
        }
        let (mat, _) = reduced.compile(major)?;
        Ok((mat, free_to_orig))
    }

    fn compile_dirichlet(
        self,
        major: Major,
        eliminated: &[bool],
        known_values: &[T],
        rhs: &[T],
    ) -> Result<DirichletSystem<T, I>, SolveError>
    where
        T: KernelScalar,
    {
        let (orig_to_free, free_to_orig) = self.build_elimination_map(eliminated)?;
        let n = self.nrows;
        if known_values.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (known_values.len(), 1),
            });
        }
        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }
        let n_free = free_to_orig.len();
        let mut rhs_acc = Vec::with_capacity(n_free);
        for &orig in &free_to_orig {
            let mut acc = ProductAccumulator::new();
            acc.add_term(rhs[orig]);
            rhs_acc.push(acc);
        }
        let mut reduced = Coo::<T, I>::with_capacity(n_free, n_free, self.len());
        for ((&r, &c), &v) in self.rows.iter().zip(&self.cols).zip(&self.values) {
            let ru = r.to_usize();
            let cu = c.to_usize();
            let ur = orig_to_free[ru];
            if ur == usize::MAX {
                continue;
            }
            let uc = orig_to_free[cu];
            if uc != usize::MAX {
                reduced.try_push(ur, uc, v)?;
            } else {
                rhs_acc[ur].add_product(-v, known_values[cu]);
            }
        }
        let (matrix, _) = reduced.compile(major)?;
        let reduced_rhs = rhs_acc
            .into_iter()
            .map(ProductAccumulator::rounded)
            .collect();
        Ok(DirichletSystem {
            matrix,
            rhs: reduced_rhs,
            free_to_orig,
        })
    }

    fn compile(self, major: Major) -> Result<(CompressedMat<T, I>, StampMap), StructureError>
    where
        T: KernelScalar,
    {
        let mut values = Vec::with_capacity(self.len());
        let (pattern, map) = self.compile_structure(major, |group| {
            if group.len() == 1 {
                values.push(self.values[group[0]]);
            } else {
                let mut sum = ProductAccumulator::new();
                for &idx in group {
                    sum.add_term(self.values[idx]);
                }
                values.push(sum.rounded());
            }
        })?;
        let mat = CompressedMat::from_pattern_and_values(pattern, values)?;
        Ok((mat, map))
    }

    fn compile_structure(
        &self,
        major: Major,
        mut emit: impl FnMut(&[usize]),
    ) -> Result<(CompressedPattern<I>, StampMap), StructureError> {
        if self.nrows > I::MAX_USIZE
            || self.ncols > I::MAX_USIZE
            || self.nrows.checked_add(1).is_none()
            || self.ncols.checked_add(1).is_none()
        {
            return Err(StructureError::IndexOverflow);
        }
        let (major_dim, _) = match major {
            Major::Col => (self.ncols, self.nrows),
            Major::Row => (self.nrows, self.ncols),
        };
        let ptrs_len = major_dim
            .checked_add(1)
            .ok_or(StructureError::IndexOverflow)?;
        let n_triplets = self.values.len();
        let mut order: Vec<usize> = (0..n_triplets).collect();

        match major {
            Major::Col => order.sort_by_key(|&k| (self.cols[k], self.rows[k])),
            Major::Row => order.sort_by_key(|&k| (self.rows[k], self.cols[k])),
        }

        let mut ptrs = vec![I::zero(); ptrs_len];
        let mut indices = Vec::with_capacity(n_triplets);
        let mut offsets = vec![0usize; n_triplets];

        let mut cur_lane = 0usize;
        for group in
            order.chunk_by(|&a, &b| self.rows[a] == self.rows[b] && self.cols[a] == self.cols[b])
        {
            let orig_idx = group[0];
            let (maj, min_i) = match major {
                Major::Col => (self.cols[orig_idx].to_usize(), self.rows[orig_idx]),
                Major::Row => (self.rows[orig_idx].to_usize(), self.cols[orig_idx]),
            };

            while cur_lane < maj {
                cur_lane += 1;
                ptrs[cur_lane] =
                    I::try_from_usize(indices.len()).ok_or(StructureError::IndexOverflow)?;
            }

            for &idx in group {
                offsets[idx] = indices.len();
            }
            indices.push(min_i);
            emit(group);
        }

        let final_nnz = I::try_from_usize(indices.len()).ok_or(StructureError::IndexOverflow)?;
        for ptr in &mut ptrs[(cur_lane + 1)..=major_dim] {
            *ptr = final_nnz;
        }

        let pattern =
            CompressedPattern::from_validated(major, self.nrows, self.ncols, ptrs, indices);
        let map = StampMap {
            offsets,
            nnz: pattern.nnz(),
            pattern: StampPattern::of(&pattern),
        };
        Ok((pattern, map))
    }
}

/// Coordinate-only assembly. Duplicate coordinates share a stamp slot.
/// The unit payload is zero-sized, so assembly allocates only index buffers.
#[derive(Clone, Debug)]
pub struct PatternBuilder<I: SparseIndex = usize>(Coo<(), I>);

impl<I: SparseIndex> PatternBuilder<I> {
    /// Start a pattern with no stored entries.
    pub fn new(rows: usize, cols: usize) -> Self {
        Self(Coo::new(rows, cols))
    }
    /// Reserve space for coordinates, including duplicates.
    pub fn with_capacity(rows: usize, cols: usize, capacity: usize) -> Self {
        Self(Coo::with_capacity(rows, cols, capacity))
    }
    /// Record a location, returning its index in the eventual stamp map.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOutOfBounds`] if `row` or `col` is out of bounds, or
    /// [`StructureError::IndexOverflow`] if either index cannot be represented in `I`.
    pub fn try_push(&mut self, row: usize, col: usize) -> Result<usize, StructureError> {
        self.0.try_push(row, col, ())
    }
    /// Record an in-bounds location. Panics for invalid indices.
    pub fn push(&mut self, row: usize, col: usize) -> usize {
        self.0.push(row, col, ())
    }
    /// Compile sorted, duplicate-free columns and a map of every input location.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if dimensions or deduplicated nonzero counts
    /// overflow `I` (or `usize` for pointer length).
    pub fn compile_csc(self) -> Result<(CompressedPattern<I>, StampMap), StructureError> {
        self.0.compile_structure(Major::Col, |_| {})
    }
    /// Compile sorted, duplicate-free rows and a map of every input location.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if dimensions or deduplicated nonzero counts
    /// overflow `I` (or `usize` for pointer length).
    pub fn compile_csr(self) -> Result<(CompressedPattern<I>, StampMap), StructureError> {
        self.0.compile_structure(Major::Row, |_| {})
    }
}

#[cfg(feature = "serde")]
impl<T: serde::Serialize, I: SparseIndex + serde::Serialize> serde::Serialize for Coo<T, I> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct CooRef<'a, T, I> {
            nrows: usize,
            ncols: usize,
            rows: &'a [I],
            cols: &'a [I],
            vals: &'a [T],
        }

        CooRef {
            nrows: self.nrows,
            ncols: self.ncols,
            rows: &self.rows,
            cols: &self.cols,
            vals: &self.values,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de>, I: SparseIndex + serde::Deserialize<'de>>
    serde::Deserialize<'de> for Coo<T, I>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawCoo<T, I> {
            nrows: usize,
            ncols: usize,
            rows: Vec<I>,
            cols: Vec<I>,
            vals: Vec<T>,
        }

        let raw = RawCoo::<T, I>::deserialize(deserializer)?;
        if raw.rows.len() != raw.cols.len() || raw.rows.len() != raw.vals.len() {
            return Err(serde::de::Error::custom(format!(
                "Coo triplet length mismatch: rows={}, cols={}, vals={}",
                raw.rows.len(),
                raw.cols.len(),
                raw.vals.len()
            )));
        }
        if raw.nrows > I::MAX_USIZE
            || raw.ncols > I::MAX_USIZE
            || raw.nrows.checked_add(1).is_none()
            || raw.ncols.checked_add(1).is_none()
        {
            return Err(serde::de::Error::custom(StructureError::IndexOverflow));
        }
        for (&r, &c) in raw.rows.iter().zip(&raw.cols) {
            let ru = r
                .try_to_usize()
                .ok_or_else(|| serde::de::Error::custom(StructureError::IndexOverflow))?;

            if ru >= raw.nrows {
                return Err(serde::de::Error::custom(StructureError::IndexOutOfBounds {
                    index: ru,
                    bound: raw.nrows,
                }));
            }

            let cu = c
                .try_to_usize()
                .ok_or_else(|| serde::de::Error::custom(StructureError::IndexOverflow))?;

            if cu >= raw.ncols {
                return Err(serde::de::Error::custom(StructureError::IndexOutOfBounds {
                    index: cu,
                    bound: raw.ncols,
                }));
            }
        }
        Ok(Self {
            nrows: raw.nrows,
            ncols: raw.ncols,
            rows: raw.rows,
            cols: raw.cols,
            values: raw.vals,
        })
    }
}
