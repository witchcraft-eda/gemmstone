//! Triplet (COO) sparse assembly and pattern-locked EDA stamping (`StampMap`, `StampSlot`).
use crate::compressed::{CompressedMat, CompressedPattern, Major};
use crate::error::SparseError;
use crate::index::SparseIndex;
use gemmstone_core::{KernelScalar, ProductAccumulator, StructureError};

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
/// # Ok::<(), gemmstone_sparse::SparseError>(())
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
    #[inline]
    pub fn try_push(&mut self, row: usize, col: usize, value: T) -> Result<usize, SparseError> {
        if row >= self.nrows {
            return Err(StructureError::IndexOutOfBounds {
                index: row,
                bound: self.nrows,
            }
            .into());
        }
        if col >= self.ncols {
            return Err(StructureError::IndexOutOfBounds {
                index: col,
                bound: self.ncols,
            }
            .into());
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
    pub fn compile_csc(self) -> Result<(CompressedMat<T, I>, StampMap), SparseError>
    where
        T: KernelScalar,
    {
        self.compile(Major::Col)
    }

    /// Compile into a sorted, duplicate-summed CSR [`CompressedMat`] and its [`StampMap`].
    pub fn compile_csr(self) -> Result<(CompressedMat<T, I>, StampMap), SparseError>
    where
        T: KernelScalar,
    {
        self.compile(Major::Row)
    }

    fn compile(self, major: Major) -> Result<(CompressedMat<T, I>, StampMap), SparseError>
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
    ) -> Result<(CompressedPattern<I>, StampMap), SparseError> {
        if self.nrows > I::MAX_USIZE
            || self.ncols > I::MAX_USIZE
            || self.nrows.checked_add(1).is_none()
            || self.ncols.checked_add(1).is_none()
        {
            return Err(StructureError::IndexOverflow.into());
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
    pub fn try_push(&mut self, row: usize, col: usize) -> Result<usize, SparseError> {
        self.0.try_push(row, col, ())
    }
    /// Record an in-bounds location. Panics for invalid indices.
    pub fn push(&mut self, row: usize, col: usize) -> usize {
        self.0.push(row, col, ())
    }
    /// Compile sorted, duplicate-free columns and a map of every input location.
    pub fn compile_csc(self) -> Result<(CompressedPattern<I>, StampMap), SparseError> {
        self.0.compile_structure(Major::Col, |_| {})
    }
    /// Compile sorted, duplicate-free rows and a map of every input location.
    pub fn compile_csr(self) -> Result<(CompressedPattern<I>, StampMap), SparseError> {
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
            return Err(serde::de::Error::custom(SparseError::Structure(
                StructureError::IndexOverflow,
            )));
        }
        for (&r, &c) in raw.rows.iter().zip(&raw.cols) {
            let ru = r.to_usize();
            if ru >= raw.nrows {
                return Err(serde::de::Error::custom(SparseError::Structure(
                    StructureError::IndexOutOfBounds {
                        index: ru,
                        bound: raw.nrows,
                    },
                )));
            }
            let cu = c.to_usize();
            if cu >= raw.ncols {
                return Err(serde::de::Error::custom(SparseError::Structure(
                    StructureError::IndexOutOfBounds {
                        index: cu,
                        bound: raw.ncols,
                    },
                )));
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
