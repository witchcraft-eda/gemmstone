//! Owned dense matrix storage (`Mat<T>`) backed by row-major, column-major, or padded layouts
//! with zero-allocation buffer reuse across varying smaller dimensions.
use crate::zeroed_buffer;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Index, IndexMut, Range};
use gemmstone_core::{
    Float, KernelScalar, Layout, MatrixLayout, MatrixStorage, MatrixView, MatrixViewMut, One,
    ProductAccumulator, Scaled, ScaledSum, ShapeError, SolveError, VectorView, VectorViewMut, Zero,
    checked_count,
};

/// Owned dense matrix with general non-negative strides (`Layout`), defaulting to column-major.
///
/// Internally retains a `Vec<T>` allocation so [`Mat::resize_zeros`], [`Mat::resize_identity`],
/// [`Mat::resize_and_copy_from`], and [`Mat::resize_with`] can reshape into any dimension whose
/// element count fits within [`Mat::capacity`] with **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct Mat<T> {
    storage: MatrixStorage<T>,
}

impl<T> Default for Mat<T> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: PartialEq> PartialEq for Mat<T> {
    fn eq(&self, other: &Self) -> bool {
        self.shape() == other.shape() && self.view().iter().eq(other.view().iter())
    }
}

impl<T: Eq> Eq for Mat<T> {}

impl<T> Mat<T> {
    /// Construct an empty `0 × 0` matrix with **zero heap allocations**.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            storage: MatrixStorage::empty(),
        }
    }

    fn from_buffer(layout: Layout, data: Vec<T>) -> Result<Self, ShapeError> {
        Ok(Self {
            storage: MatrixStorage::new(MatrixLayout::from_layout(layout)?, data)?,
        })
    }

    /// Physical element capacity retained by the backing buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.storage.backing().capacity()
    }

    /// Adopt a physical allocation, including any padding, without copying.
    /// The origin is the first element and logical cells must be disjoint.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Layout`] if `layout` has negative offsets, overlapping elements, or
    /// stride overflow, or if `data` is shorter than `layout` requires.
    pub fn from_layout(layout: Layout, data: Box<[T]>) -> Result<Self, ShapeError> {
        Self::from_buffer(layout, data.into_vec())
    }

    /// Adopt the complete storage descriptor, preserving offsets and padding.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Layout`] if `data` is shorter than required by `layout`.
    pub fn from_parts(layout: MatrixLayout, data: Box<[T]>) -> Result<Self, ShapeError> {
        Ok(Self {
            storage: MatrixStorage::new(layout, data.into_vec())?,
        })
    }

    /// Transfer all physical entries and their descriptor. Excess vector capacity
    /// may be released when converting the allocation to a boxed slice.
    pub fn into_parts(self) -> (MatrixLayout, Box<[T]>) {
        let (layout, values) = self.storage.into_parts();
        (layout, values.into_boxed_slice())
    }
}

impl<T: KernelScalar> Mat<T> {
    /// Allocate a packed column-major matrix.
    ///
    /// # Panics
    ///
    /// Panics if the shape or allocation is invalid. Use [`Self::try_zeros`]
    /// for dimensions supplied at runtime.
    #[track_caller]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::try_zeros(rows, cols).expect("cannot allocate matrix")
    }

    /// Allocate a packed column-major matrix, checking dimensions, strides and capacity.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_zeros(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        let layout = MatrixLayout::from_layout(Layout::try_col_major(rows, cols)?)?;
        Self::zeros_with_layout(layout)
    }

    fn zeros_with_layout(layout: MatrixLayout) -> Result<Self, ShapeError> {
        let data = zeroed_buffer(layout.buffer_len())?;
        let storage = MatrixStorage::new(layout, data)?;

        Ok(Self { storage })
    }

    /// Explicit column-major variant of [`Self::zeros`].
    #[track_caller]
    pub fn zeros_col_major(rows: usize, cols: usize) -> Self {
        Self::zeros(rows, cols)
    }

    /// Allocate a zero-initialized row-major `rows × cols` matrix with explicit
    /// row leading dimension `row_stride >= cols.max(1)`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if the logical dimensions overflow `usize`,
    /// [`ShapeError::Layout`] if `row_stride` is too small or overflows `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn zeros_padded(rows: usize, cols: usize, row_stride: usize) -> Result<Self, ShapeError> {
        Self::zeros_with_layout(MatrixLayout::row_major(rows, cols, row_stride)?)
    }

    /// Allocate a zero-initialized column-major `rows × cols` matrix with explicit
    /// column leading dimension `col_stride >= rows.max(1)`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if the logical dimensions overflow `usize`,
    /// [`ShapeError::Layout`] if `col_stride` is too small or overflows `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn zeros_col_major_padded(
        rows: usize,
        cols: usize,
        col_stride: usize,
    ) -> Result<Self, ShapeError> {
        Self::zeros_with_layout(MatrixLayout::col_major(rows, cols, col_stride)?)
    }

    /// Allocate a packed column-major matrix filled with ones (`1`).
    #[track_caller]
    pub fn ones(rows: usize, cols: usize) -> Self {
        Self::try_ones(rows, cols).expect("cannot allocate matrix")
    }

    /// Allocate a packed column-major matrix filled with ones (`1`), checking shape and capacity.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_ones(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Self::try_from_fn(rows, cols, |_, _| T::ONE)
    }

    /// Construct an `n × n` column-major identity matrix.
    pub fn identity(n: usize) -> Self {
        Self::try_identity(n).expect("cannot allocate identity matrix")
    }

    /// Construct an `n × n` column-major identity matrix, checking shape and capacity.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `n * n` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_identity(n: usize) -> Result<Self, ShapeError> {
        let mut mat = Self::try_zeros(n, n)?;
        for i in 0..n {
            mat.storage.as_buffer_mut()[i * n + i] = T::ONE;
        }
        Ok(mat)
    }

    /// Construct an `n × n` diagonal matrix from `diag`.
    #[track_caller]
    pub fn from_diag(diag: &[T]) -> Self {
        Self::try_from_diag(diag).expect("cannot allocate diagonal matrix")
    }

    /// Construct an `n × n` diagonal matrix from `diag`, checking shape and capacity.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `diag.len() * diag.len()` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_from_diag(diag: &[T]) -> Result<Self, ShapeError> {
        let n = diag.len();
        let mut mat = Self::try_zeros(n, n)?;
        for (i, &val) in diag.iter().enumerate() {
            mat.storage.as_buffer_mut()[i * n + i] = val;
        }
        Ok(mat)
    }

    /// Reshape `self` to a zero-initialized packed column-major `rows × cols` matrix, reusing the
    /// existing allocation with **zero heap allocations** whenever `self.capacity() >= rows * cols`.
    #[track_caller]
    pub fn resize_zeros(&mut self, rows: usize, cols: usize) {
        self.try_resize_zeros(rows, cols)
            .expect("cannot resize zero matrix");
    }

    /// Reshape `self` to an `n × n` packed column-major identity matrix, reusing the existing
    /// allocation with **zero heap allocations** whenever `self.capacity() >= n * n`.
    #[track_caller]
    pub fn resize_identity(&mut self, n: usize) {
        self.try_resize_identity(n)
            .expect("cannot resize identity matrix");
    }

    /// Refill with zeros, preserving the existing matrix if reservation fails.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_resize_zeros(&mut self, rows: usize, cols: usize) -> Result<(), ShapeError> {
        self.try_resize_with(rows, cols, |_, _| T::ZERO)
    }

    /// Refill with an identity matrix, checking the layout and allocation first.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `n * n` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_resize_identity(&mut self, n: usize) -> Result<(), ShapeError> {
        self.try_resize_zeros(n, n)?;
        for i in 0..n {
            self.storage.as_buffer_mut()[i * n + i] = T::ONE;
        }
        Ok(())
    }

    /// Return a new column-major matrix scaled elementwise by `alpha` using overflow-safe
    /// field multiplication.
    pub fn scale(&self, alpha: T) -> Self {
        Self::from_fn(self.nrows(), self.ncols(), |r, c| self[(r, c)] * alpha)
    }

    /// Matrix trace `tr(A) = Σᵢ A[i, i]` accumulated via
    /// extended-range [`ProductAccumulator`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `self.nrows() != self.ncols()`,
    /// [`SolveError::NonFinite`] if any diagonal entry is non-finite, or
    /// [`SolveError::OutOfRange`] if the accumulated trace overflows `T`.
    pub fn trace(&self) -> Result<T, SolveError> {
        if self.nrows() != self.ncols() {
            return Err(SolveError::NonSquare);
        }
        let mut acc = ProductAccumulator::<T>::new();
        for i in 0..self.nrows() {
            let v = self[(i, i)];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            acc.add_term(v);
        }
        let out = acc.rounded();
        if !out.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        Ok(out)
    }

    /// Frobenius norm with extended accumulation.
    pub fn norm_frobenius(&self) -> T::Real {
        gemmstone_core::reduction::norm2_iter(
            || self.view().iter().copied(),
            gemmstone_core::Accuracy::Extended,
        )
    }

    /// Induced matrix 1-norm `‖A‖₁ = max_j Σᵢ |A[i, j]|` (maximum absolute column sum).
    pub fn norm_1(&self) -> T::Real {
        let (rows, cols) = self.shape();
        let one = Scaled::new(T::Real::ONE);
        let mut best = T::Real::ZERO;

        for c in 0..cols {
            let mut sum = ScaledSum::<T::Real>::new();
            let mut saw_inf = false;

            for r in 0..rows {
                let a = self[(r, c)].abs();
                if a.is_nan() {
                    return a;
                }
                if a.is_infinite() {
                    saw_inf = true;
                } else {
                    sum.add(Scaled::new(a));
                }
            }

            let col_norm = if saw_inf {
                T::Real::INFINITY
            } else {
                sum.total().ratio(one)
            };
            if col_norm > best {
                best = col_norm;
            }
        }

        best
    }

    /// Induced matrix infinity-norm `‖A‖_∞ = max_i Σⱼ |A[i, j]|` (maximum absolute row sum).
    pub fn norm_inf(&self) -> T::Real {
        let (rows, cols) = self.shape();
        let one = Scaled::new(T::Real::ONE);
        let mut best = T::Real::ZERO;

        for r in 0..rows {
            let mut sum = ScaledSum::<T::Real>::new();
            let mut saw_inf = false;

            for c in 0..cols {
                let a = self[(r, c)].abs();
                if a.is_nan() {
                    return a;
                }
                if a.is_infinite() {
                    saw_inf = true;
                } else {
                    sum.add(Scaled::new(a));
                }
            }

            let row_norm = if saw_inf {
                T::Real::INFINITY
            } else {
                sum.total().ratio(one)
            };
            if row_norm > best {
                best = row_norm;
            }
        }

        best
    }

    /// Elementwise max-magnitude norm `max_{i,j} |A[i, j]|` (`0` for empty matrices).
    pub fn norm_max(&self) -> T::Real {
        let mut best = T::Real::ZERO;
        for &v in self.view().iter() {
            let a = v.abs();
            if a.is_nan() {
                return a;
            }
            if a > best {
                best = a;
            }
        }
        best
    }

    /// Horizontally concatenate matrices `[A, B, ...]` with identical row counts.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ShapeMismatch`] if any block has a different row count,
    /// [`ShapeError::DimensionOverflow`] if the total column count or element count overflows
    /// `usize`, [`ShapeError::Layout`] if the output strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn hstack(blocks: &[MatrixView<'_, T>]) -> Result<Self, ShapeError> {
        let Some(&first) = blocks.first() else {
            return Ok(Self::empty());
        };

        let rows = first.nrows();
        let mut total_cols = 0usize;
        for &blk in blocks {
            if blk.nrows() != rows {
                return Err(ShapeError::ShapeMismatch {
                    expected: (rows, blk.ncols()),
                    actual: blk.shape(),
                });
            }
            total_cols =
                total_cols
                    .checked_add(blk.ncols())
                    .ok_or(ShapeError::DimensionOverflow {
                        rows,
                        cols: usize::MAX,
                    })?;
        }

        let mut out = Self::try_zeros(rows, total_cols)?;
        let mut col_offset = 0usize;
        for &blk in blocks {
            let bc = blk.ncols();
            for c in 0..bc {
                for r in 0..rows {
                    out[(r, col_offset + c)] = blk[(r, c)];
                }
            }
            col_offset += bc;
        }

        Ok(out)
    }

    /// Vertically concatenate matrices `[A; B; ...]` with identical column counts.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ShapeMismatch`] if any block has a different column count,
    /// [`ShapeError::DimensionOverflow`] if the total row count or element count overflows
    /// `usize`, [`ShapeError::Layout`] if the output strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn vstack(blocks: &[MatrixView<'_, T>]) -> Result<Self, ShapeError> {
        let Some(&first) = blocks.first() else {
            return Ok(Self::empty());
        };

        let cols = first.ncols();
        let mut total_rows = 0usize;
        for &blk in blocks {
            if blk.ncols() != cols {
                return Err(ShapeError::ShapeMismatch {
                    expected: (blk.nrows(), cols),
                    actual: blk.shape(),
                });
            }
            total_rows =
                total_rows
                    .checked_add(blk.nrows())
                    .ok_or(ShapeError::DimensionOverflow {
                        rows: usize::MAX,
                        cols,
                    })?;
        }

        let mut out = Self::try_zeros(total_rows, cols)?;
        let mut row_offset = 0usize;
        for &blk in blocks {
            let br = blk.nrows();
            for c in 0..cols {
                for r in 0..br {
                    out[(row_offset + r, c)] = blk[(r, c)];
                }
            }
            row_offset += br;
        }

        Ok(out)
    }

    /// Assemble a block matrix from a rectangular grid of views `[[A, B], [C, D], ...]`.
    ///
    /// Every block in row `i` must share the same row count, and every block in column `j` must
    /// share the same column count.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ShapeMismatch`] if `grid` is ragged or any blocks in the same block
    /// row or column disagree in height or width, [`ShapeError::DimensionOverflow`] if total
    /// dimensions or element count overflow `usize`, [`ShapeError::Layout`] if the output strides
    /// overflow `isize`, or [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn from_blocks(grid: &[&[MatrixView<'_, T>]]) -> Result<Self, ShapeError> {
        if grid.is_empty() {
            return Ok(Self::empty());
        }

        let block_cols = grid[0].len();
        if block_cols == 0 {
            if grid.iter().any(|row| !row.is_empty()) {
                return Err(ShapeError::ShapeMismatch {
                    expected: (grid.len(), 0),
                    actual: (grid.len(), 1),
                });
            }
            return Ok(Self::empty());
        }

        let mut row_heights = Vec::with_capacity(grid.len());
        let mut col_widths = vec![0usize; block_cols];
        for (br, row) in grid.iter().enumerate() {
            if row.len() != block_cols {
                return Err(ShapeError::ShapeMismatch {
                    expected: (grid.len(), block_cols),
                    actual: (grid.len(), row.len()),
                });
            }
            let h = row[0].nrows();
            row_heights.push(h);

            for (bc, &blk) in row.iter().enumerate() {
                if blk.nrows() != h {
                    return Err(ShapeError::ShapeMismatch {
                        expected: (h, blk.ncols()),
                        actual: blk.shape(),
                    });
                }
                if br == 0 {
                    col_widths[bc] = blk.ncols();
                } else if blk.ncols() != col_widths[bc] {
                    return Err(ShapeError::ShapeMismatch {
                        expected: (h, col_widths[bc]),
                        actual: blk.shape(),
                    });
                }
            }
        }

        let total_rows = row_heights
            .iter()
            .try_fold(0usize, |acc, &h| acc.checked_add(h))
            .ok_or(ShapeError::DimensionOverflow {
                rows: usize::MAX,
                cols: 0,
            })?;
        let total_cols = col_widths
            .iter()
            .try_fold(0usize, |acc, &w| acc.checked_add(w))
            .ok_or(ShapeError::DimensionOverflow {
                rows: total_rows,
                cols: usize::MAX,
            })?;

        let mut out = Self::try_zeros(total_rows, total_cols)?;
        let mut r_off = 0usize;
        for (br, row) in grid.iter().enumerate() {
            let mut c_off = 0usize;
            for (bc, &blk) in row.iter().enumerate() {
                for c in 0..col_widths[bc] {
                    for r in 0..row_heights[br] {
                        out[(r_off + r, c_off + c)] = blk[(r, c)];
                    }
                }
                c_off += col_widths[bc];
            }
            r_off += row_heights[br];
        }

        Ok(out)
    }

    /// Compute the dense Kronecker product `A ⊗ B` of shape `(A.nrows() * B.nrows(), A.ncols() * B.ncols())`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if the output dimensions or element count
    /// overflow `usize`, [`ShapeError::Layout`] if the output strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn kron(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Result<Self, ShapeError> {
        let (ma, na) = a.shape();
        let (mb, nb) = b.shape();
        let rows = ma
            .checked_mul(mb)
            .ok_or(ShapeError::DimensionOverflow { rows: ma, cols: mb })?;
        let cols = na
            .checked_mul(nb)
            .ok_or(ShapeError::DimensionOverflow { rows: na, cols: nb })?;
        let _ = checked_count(rows, cols)?;

        let mut out = Self::try_zeros(rows, cols)?;
        for ca in 0..na {
            for ra in 0..ma {
                let a_val = a[(ra, ca)];
                let r_base = ra * mb;
                let c_base = ca * nb;
                for cb in 0..nb {
                    for rb in 0..mb {
                        out[(r_base + rb, c_base + cb)] = a_val * b[(rb, cb)];
                    }
                }
            }
        }

        Ok(out)
    }

    /// Compute the Hermitian rank-1 outer product `u * vᴴ`, where `out[(i, j)] = u[i] * conj(v[j])`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `u.len() * v.len()` overflows `usize`,
    /// [`ShapeError::Layout`] if the output strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn outer(u: VectorView<'_, T>, v: VectorView<'_, T>) -> Result<Self, ShapeError> {
        let m = u.len();
        let n = v.len();
        let mut out = Self::try_zeros(m, n)?;
        for j in 0..n {
            let vj = v[j].conj();
            for i in 0..m {
                out[(i, j)] = u[i] * vj;
            }
        }

        Ok(out)
    }

    /// Compute the unconjugated rank-1 outer product `u * vᵀ`, where `out[(i, j)] = u[i] * v[j]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `u.len() * v.len()` overflows `usize`,
    /// [`ShapeError::Layout`] if the output strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn outer_unconj(u: VectorView<'_, T>, v: VectorView<'_, T>) -> Result<Self, ShapeError> {
        let m = u.len();
        let n = v.len();
        let mut out = Self::try_zeros(m, n)?;
        for j in 0..n {
            let vj = v[j];
            for i in 0..m {
                out[(i, j)] = u[i] * vj;
            }
        }

        Ok(out)
    }
}

impl<T> Mat<T> {
    /// Move a rectangular array of rows into packed column-major storage.
    pub fn from_rows<const R: usize, const C: usize>(rows: [[T; C]; R]) -> Self {
        let mut rows = rows.map(IntoIterator::into_iter);

        Self::from_fn(R, C, |r, _| rows[r].next().expect("one entry per column"))
    }

    /// Construct a column-major matrix. The callback runs down each column.
    ///
    /// # Panics
    ///
    /// Panics if the shape or allocation is invalid. Use [`Self::try_from_fn`]
    /// to handle these errors.
    #[track_caller]
    pub fn from_fn(rows: usize, cols: usize, f: impl FnMut(usize, usize) -> T) -> Self {
        Self::try_from_fn(rows, cols, f).expect("cannot allocate matrix")
    }

    /// Check the shape and reserve storage before calling `f` in column-major order.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_from_fn(
        rows: usize,
        cols: usize,
        f: impl FnMut(usize, usize) -> T,
    ) -> Result<Self, ShapeError> {
        let mut mat = Self::empty();
        mat.try_resize_with(rows, cols, f)?;

        Ok(mat)
    }

    /// Explicit column-major variant of [`Self::from_fn`].
    pub fn from_fn_col_major(rows: usize, cols: usize, f: impl FnMut(usize, usize) -> T) -> Self {
        Self::from_fn(rows, cols, f)
    }

    /// Construct packed row-major storage, visiting the rows in order.
    pub fn from_fn_row_major(rows: usize, cols: usize, f: impl FnMut(usize, usize) -> T) -> Self {
        let mut mat = Self::empty();
        mat.storage
            .resize_with(rows, cols, f)
            .expect("matrix size overflow");
        mat
    }

    /// Construct a packed column-major matrix by cloning a flat column-major slice of length `rows * cols`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`,
    /// [`ShapeError::LengthMismatch`] if `data.len() != rows * cols`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn from_col_major_slice(rows: usize, cols: usize, data: &[T]) -> Result<Self, ShapeError>
    where
        T: Clone,
    {
        let layout = Layout::try_col_major(rows, cols)?;
        let expected = layout.len();
        if data.len() != expected {
            return Err(ShapeError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(expected)
            .map_err(|_| ShapeError::AllocationFailed { elements: expected })?;
        owned.extend_from_slice(data);
        Self::from_buffer(layout, owned)
    }

    /// Construct a packed row-major matrix by cloning a flat row-major slice of length `rows * cols`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the row-major strides overflow `isize`,
    /// [`ShapeError::LengthMismatch`] if `data.len() != rows * cols`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn from_row_major_slice(rows: usize, cols: usize, data: &[T]) -> Result<Self, ShapeError>
    where
        T: Clone,
    {
        let layout = Layout::try_row_major(rows, cols)?;
        let expected = layout.len();
        if data.len() != expected {
            return Err(ShapeError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(expected)
            .map_err(|_| ShapeError::AllocationFailed { elements: expected })?;
        owned.extend_from_slice(data);
        Self::from_buffer(layout, owned)
    }

    /// Adopt exactly `rows * cols` column-major entries without copying.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::LengthMismatch`] if `data.len() != rows * cols`.
    pub fn from_col_major_vec(rows: usize, cols: usize, data: Vec<T>) -> Result<Self, ShapeError> {
        Self::from_packed_buffer(Layout::try_col_major(rows, cols)?, data)
    }

    /// Construct a packed row-major matrix from a flat `Vec<T>` of length `rows * cols`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the row-major strides overflow `isize`, or
    /// [`ShapeError::LengthMismatch`] if `data.len() != rows * cols`.
    pub fn from_row_major_vec(rows: usize, cols: usize, data: Vec<T>) -> Result<Self, ShapeError> {
        Self::from_packed_buffer(Layout::try_row_major(rows, cols)?, data)
    }

    fn from_packed_buffer(layout: Layout, data: Vec<T>) -> Result<Self, ShapeError> {
        let expected = layout.len();

        if data.len() != expected {
            return Err(ShapeError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }

        Self::from_buffer(layout, data)
    }

    /// Materialize any strided [`MatrixView`] into a new packed column-major `Mat<T>`.
    #[track_caller]
    pub fn from_view(view: MatrixView<'_, T>) -> Self
    where
        T: Clone,
    {
        Self::try_from_view(view).expect("cannot copy matrix")
    }

    /// Copy a strided view after reserving the full column-major output.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `view.nrows() * view.ncols()` overflows
    /// `usize`, [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_from_view(view: MatrixView<'_, T>) -> Result<Self, ShapeError>
    where
        T: Clone,
    {
        let mut mat = Self::empty();
        mat.try_resize_and_copy_from(view)?;
        Ok(mat)
    }

    /// Return a new column-major transposed (`ncols × nrows`) matrix `Aᵀ`.
    pub fn transpose(&self) -> Self
    where
        T: Clone,
    {
        Self::from_fn(self.ncols(), self.nrows(), |r, c| self[(c, r)].clone())
    }

    /// Reshape `self` to a packed column-major matrix matching `view.shape()` and copy all entries
    /// from `view`, performing **zero heap allocations** whenever `self.capacity() >= view.nrows() * view.ncols()`.
    #[track_caller]
    pub fn resize_and_copy_from(&mut self, view: MatrixView<'_, T>)
    where
        T: Clone,
    {
        self.try_resize_and_copy_from(view)
            .expect("cannot copy matrix");
    }

    /// Copy a view into reusable storage after validating the shape and capacity.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `view.nrows() * view.ncols()` overflows
    /// `usize`, [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_resize_and_copy_from(&mut self, view: MatrixView<'_, T>) -> Result<(), ShapeError>
    where
        T: Clone,
    {
        self.try_resize_with(view.nrows(), view.ncols(), |r, c| view[(r, c)].clone())
    }

    /// Reshape `self` to a packed column-major `rows × cols` matrix populated by `f(row, col)`,
    /// performing **zero heap allocations** whenever `self.capacity() >= rows * cols`.
    #[track_caller]
    pub fn resize_with(&mut self, rows: usize, cols: usize, f: impl FnMut(usize, usize) -> T) {
        self.try_resize_with(rows, cols, f)
            .expect("cannot resize matrix");
    }

    /// Refill in column-major order, retaining the existing allocation when possible.
    ///
    /// A shape or reservation error leaves the previous matrix intact and skips `f`.
    /// If `f` panics, the matrix is left empty.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `rows * cols` overflows `usize`,
    /// [`ShapeError::Layout`] if the column-major strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage fails.
    pub fn try_resize_with(
        &mut self,
        rows: usize,
        cols: usize,
        f: impl FnMut(usize, usize) -> T,
    ) -> Result<(), ShapeError> {
        self.storage.resize_col_major_with(rows, cols, f)
    }

    /// Number of logical rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.layout().rows()
    }

    /// Number of logical columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.layout().cols()
    }

    /// Logical dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.layout().rows(), self.layout().cols())
    }

    /// Row and column strides measured in elements.
    #[inline]
    pub fn strides(&self) -> (isize, isize) {
        (self.layout().row_stride(), self.layout().col_stride())
    }

    /// Dimensions and strides of the underlying storage.
    #[inline]
    pub fn layout(&self) -> Layout {
        self.storage.layout().layout()
    }

    /// Number of logical elements, excluding padding.
    #[inline]
    pub fn len(&self) -> usize {
        self.layout().rows() * self.layout().cols()
    }

    /// Whether either dimension is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.layout().is_empty()
    }

    /// Borrow a single logical entry if `(row, col)` is in bounds.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        self.view().get(row, col)
    }

    /// Mutably borrow a single logical entry if `(row, col)` is in bounds.
    #[inline]
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        if row < self.nrows() && col < self.ncols() {
            Some(&mut self.storage[(row, col)])
        } else {
            None
        }
    }

    /// Borrow row `index` as a strided [`VectorView`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `index >= self.nrows()`.
    #[inline]
    pub fn row(&self, index: usize) -> Result<VectorView<'_, T>, ShapeError> {
        self.view().row(index)
    }

    /// Mutably borrow row `index` as a strided [`VectorViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `index >= self.nrows()`.
    #[inline]
    pub fn row_mut(&mut self, index: usize) -> Result<VectorViewMut<'_, T>, ShapeError> {
        self.view_mut().into_row(index)
    }

    /// Borrow column `index` as a strided [`VectorView`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `index >= self.ncols()`.
    #[inline]
    pub fn column(&self, index: usize) -> Result<VectorView<'_, T>, ShapeError> {
        self.view().column(index)
    }

    /// Mutably borrow column `index` as a strided [`VectorViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `index >= self.ncols()`.
    #[inline]
    pub fn column_mut(&mut self, index: usize) -> Result<VectorViewMut<'_, T>, ShapeError> {
        self.view_mut().into_column(index)
    }

    /// Borrow a logical submatrix `[rows, cols]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidSlice`] if `rows` or `cols` is reversed or extends beyond the
    /// matrix dimensions.
    #[inline]
    pub fn slice(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixView<'_, T>, ShapeError> {
        self.view().slice(rows, cols)
    }

    /// Mutably borrow a logical submatrix `[rows, cols]`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::InvalidSlice`] if `rows` or `cols` is reversed or extends beyond the
    /// matrix dimensions.
    #[inline]
    pub fn slice_mut(
        &mut self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixViewMut<'_, T>, ShapeError> {
        self.view_mut().into_slice(rows, cols)
    }

    /// Borrow the main diagonal (`len = min(nrows, ncols)`) as a strided [`VectorView`].
    #[inline]
    pub fn diagonal(&self) -> VectorView<'_, T> {
        self.view().diagonal()
    }

    /// Mutably borrow the main diagonal (`len = min(nrows, ncols)`) as a strided [`VectorViewMut`].
    #[inline]
    pub fn diagonal_mut(&mut self) -> VectorViewMut<'_, T> {
        self.view_mut().into_diagonal()
    }

    /// Overwrite every logical entry with clones of `value`.
    #[inline]
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        self.view_mut().fill(value);
    }

    /// Borrow all logical entries with their current strides.
    #[inline]
    pub fn view(&self) -> MatrixView<'_, T> {
        self.storage.view()
    }

    /// Mutably borrow all logical entries with their current strides.
    #[inline]
    pub fn view_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.storage.view_mut()
    }

    /// Logical entries only, when contiguous in row-major order.
    #[inline]
    pub fn as_row_major_slice(&self) -> Option<&[T]> {
        self.view().as_row_major_slice()
    }

    /// Mutably borrow the logical entries when contiguous in row-major order.
    #[inline]
    pub fn as_row_major_slice_mut(&mut self) -> Option<&mut [T]> {
        self.storage.as_row_major_slice_mut()
    }

    /// Logical entries only, when contiguous in column-major order.
    pub fn as_col_major_slice(&self) -> Option<&[T]> {
        self.view().as_col_major_slice()
    }
    /// Mutable column-major entries, excluding padding.
    pub fn as_col_major_slice_mut(&mut self) -> Option<&mut [T]> {
        self.storage.as_col_major_slice_mut()
    }

    /// Borrow the entire initialized storage, including any padding.
    #[inline]
    pub fn as_buffer(&self) -> &[T] {
        self.storage.as_buffer()
    }

    /// Mutably borrow the entire initialized storage, including any padding.
    #[inline]
    pub fn as_buffer_mut(&mut self) -> &mut [T] {
        self.storage.as_buffer_mut()
    }
}

impl<T, const R: usize, const C: usize> From<[[T; C]; R]> for Mat<T> {
    #[inline]
    fn from(rows: [[T; C]; R]) -> Self {
        Self::from_rows(rows)
    }
}

impl<T> Index<(usize, usize)> for Mat<T> {
    type Output = T;

    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &T {
        &self.storage[(r, c)]
    }
}

impl<T> IndexMut<(usize, usize)> for Mat<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut T {
        &mut self.storage[(r, c)]
    }
}

impl<T: core::fmt::Display> core::fmt::Display for Mat<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (rows, cols) = self.shape();
        if rows == 0 {
            return f.write_str("[]");
        }
        f.write_str("[")?;
        for r in 0..rows {
            if r > 0 {
                f.write_str(",\n ")?;
            }
            f.write_str("[")?;
            for c in 0..cols {
                if c > 0 {
                    f.write_str(", ")?;
                }
                self[(r, c)].fmt(f)?;
            }
            f.write_str("]")?;
        }
        f.write_str("]")
    }
}
