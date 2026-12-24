//! Owned dense matrix storage (`Mat<T>`) backed by row-major, column-major, or padded layouts
//! with zero-allocation buffer reuse across varying smaller dimensions.
use crate::zeroed_buffer;
use gemmstone_core::{
    KernelScalar, Layout, MatrixLayout, MatrixStorage, MatrixView, MatrixViewMut,
    ProductAccumulator, ShapeError, SolveError,
};
use std::ops::{Index, IndexMut};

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
    pub fn from_layout(layout: Layout, data: Box<[T]>) -> Result<Self, ShapeError> {
        Self::from_buffer(layout, data.into_vec())
    }

    /// Adopt the complete storage descriptor, preserving offsets and padding.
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
    pub fn zeros_padded(rows: usize, cols: usize, row_stride: usize) -> Result<Self, ShapeError> {
        Self::zeros_with_layout(MatrixLayout::row_major(rows, cols, row_stride)?)
    }

    /// Allocate a zero-initialized column-major `rows × cols` matrix with explicit
    /// column leading dimension `col_stride >= rows.max(1)`.
    pub fn zeros_col_major_padded(
        rows: usize,
        cols: usize,
        col_stride: usize,
    ) -> Result<Self, ShapeError> {
        Self::zeros_with_layout(MatrixLayout::col_major(rows, cols, col_stride)?)
    }

    /// Construct an `n × n` column-major identity matrix.
    pub fn identity(n: usize) -> Self {
        Self::from_fn(n, n, |r, c| if r == c { T::ONE } else { T::ZERO })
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
    pub fn try_resize_zeros(&mut self, rows: usize, cols: usize) -> Result<(), ShapeError> {
        self.try_resize_with(rows, cols, |_, _| T::ZERO)
    }

    /// Refill with an identity matrix, checking the layout and allocation first.
    pub fn try_resize_identity(&mut self, n: usize) -> Result<(), ShapeError> {
        self.try_resize_zeros(n, n)?;
        for i in 0..n {
            self.storage.as_buffer_mut()[i * n + i] = T::ONE;
        }
        Ok(())
    }

    /// Return a new column-major matrix scaled elementwise by `alpha`.
    pub fn scale(&self, alpha: T) -> Self {
        Self::from_fn(self.nrows(), self.ncols(), |r, c| {
            KernelScalar::mul_fast(self[(r, c)], alpha)
        })
    }

    /// Matrix trace `tr(A) = Σᵢ A[i, i]` accumulated via
    /// extended-range [`ProductAccumulator`].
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

    /// Adopt exactly `rows * cols` column-major entries without copying.
    pub fn from_col_major_vec(rows: usize, cols: usize, data: Vec<T>) -> Result<Self, ShapeError> {
        Self::from_packed_buffer(Layout::try_col_major(rows, cols)?, data)
    }

    /// Construct a packed row-major matrix from a flat `Vec<T>` of length `rows * cols`.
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

impl<T: std::fmt::Display> std::fmt::Display for Mat<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
