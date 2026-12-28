//! Borrowed views, iterators, `serde` codecs, and formatting for compressed sparse matrices.

use super::*;

/// Zero-copy borrowed view of a CSC or CSR sparse matrix.
#[derive(Debug)]
pub struct CompressedView<'a, T, I: SparseIndex = usize> {
    pub(super) major: Major,
    pub(super) nrows: usize,
    pub(super) ncols: usize,
    pub(super) ptrs: &'a Arc<[I]>,
    pub(super) indices: &'a Arc<[I]>,
    pub(super) values: &'a [T],
    pub(super) pattern_hash: u128,
    pub(super) bounds: Option<&'a CachedValueBounds>,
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
