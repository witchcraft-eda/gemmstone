//! Owned dense column vector (`Col<T>`) backed by `Vec<T>` with zero-allocation buffer reuse,
//! overflow-safe Euclidean norm, and extended-range `ProductAccumulator` inner products.
use crate::{Mat, ShapeError, zeroed_buffer};
use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Index, IndexMut};
use gemmstone_core::{
    Float, KernelScalar, MatrixView, MatrixViewMut, One, ProductAccumulator, Scaled, ScaledSum,
    SolveError, VectorView, VectorViewMut, Zero,
};

/// Owned dense column vector backed by `Vec<T>`, interoperating zero-cost with [`VectorView`]
/// and single-column [`MatrixView`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Col<T> {
    data: Vec<T>,
}

impl<T> Default for Col<T> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<T> Col<T> {
    /// Construct an empty length-`0` column vector with **zero heap allocations**.
    #[inline]
    pub const fn empty() -> Self {
        Self { data: Vec::new() }
    }

    /// Adopt an existing `Vec<T>` without copying.
    #[inline]
    pub fn from_vec(data: Vec<T>) -> Self {
        Self { data }
    }

    /// Clone elements from a contiguous slice into a new [`Col<T>`].
    #[inline]
    pub fn from_slice(slice: &[T]) -> Self
    where
        T: Clone,
    {
        Self {
            data: slice.to_vec(),
        }
    }

    /// Construct a length-`n` column vector filled with clones of `val`.
    #[inline]
    pub fn from_elem(n: usize, val: T) -> Self
    where
        T: Clone,
    {
        Self { data: vec![val; n] }
    }

    /// Construct a length-`n` column vector populated by calling `f(i)` for `i in 0..n`.
    pub fn from_fn(n: usize, f: impl FnMut(usize) -> T) -> Self {
        let mut col = Self::empty();
        col.resize_with(n, f);
        col
    }

    /// Materialize any strided [`VectorView`] into a contiguous [`Col<T>`].
    #[track_caller]
    pub fn from_view(view: VectorView<'_, T>) -> Self
    where
        T: Clone,
    {
        Self::try_from_view(view).expect("cannot copy column")
    }

    /// Copy a strided vector after reserving the full output.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving storage for `view.len()` elements
    /// fails.
    pub fn try_from_view(view: VectorView<'_, T>) -> Result<Self, ShapeError>
    where
        T: Clone,
    {
        let mut col = Self::empty();
        col.try_resize_and_copy_from(view)?;
        Ok(col)
    }

    /// Resize `self` to `view.len()` and copy all entries from `view`, performing **zero heap
    /// allocations** whenever `self.capacity() >= view.len()`.
    #[track_caller]
    pub fn resize_and_copy_from(&mut self, view: VectorView<'_, T>)
    where
        T: Clone,
    {
        self.try_resize_and_copy_from(view)
            .expect("cannot copy column");
    }

    /// Reuse existing capacity and leave the column intact if reservation fails.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving storage for `view.len()` elements
    /// fails.
    pub fn try_resize_and_copy_from(&mut self, view: VectorView<'_, T>) -> Result<(), ShapeError>
    where
        T: Clone,
    {
        let elements = view.len();
        self.data
            .try_reserve_exact(elements.saturating_sub(self.len()))
            .map_err(|_| ShapeError::AllocationFailed { elements })?;

        self.data.clear();
        if let Some(slice) = view.as_slice() {
            self.data.extend_from_slice(slice);
        } else {
            self.data.extend(view.iter().cloned());
        }

        Ok(())
    }

    /// Resize `self` to length `n` populated by `f(i)`, performing **zero heap allocations**
    /// whenever `self.capacity() >= n`.
    pub fn resize_with(&mut self, n: usize, mut f: impl FnMut(usize) -> T) {
        self.data.clear();
        if n > self.data.capacity() {
            self.data.reserve(n);
        }
        for i in 0..n {
            self.data.push(f(i));
        }
    }

    /// Logical vector length `n`.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` iff `self.len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Retained physical element capacity of the backing buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// Borrow element `index` if in bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.data.get(index)
    }

    /// Mutably borrow element `index` if in bounds.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.data.get_mut(index)
    }

    /// Overwrite every element with clones of `value`.
    #[inline]
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        self.data.fill(value);
    }

    /// Borrow `self` as a [`VectorView`].
    #[inline]
    pub fn view(&self) -> VectorView<'_, T> {
        VectorView::from_slice(&self.data)
    }

    /// Mutably borrow `self` as a [`VectorViewMut`].
    #[inline]
    pub fn view_mut(&mut self) -> VectorViewMut<'_, T> {
        VectorViewMut::from_slice(&mut self.data)
    }

    /// Borrow `self` as an `n × 1` [`MatrixView`].
    #[inline]
    pub fn as_mat_view(&self) -> MatrixView<'_, T> {
        self.view().as_matrix()
    }

    /// Mutably borrow `self` as an `n × 1` [`MatrixViewMut`].
    #[inline]
    pub fn as_mat_view_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.view_mut().into_matrix()
    }

    /// Contiguous slice of elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable contiguous slice of elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Unwrap the underlying `Vec<T>`.
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Shared element iterator.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Mutable element iterator.
    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }
}

impl<T: KernelScalar> Col<T> {
    /// Allocate a zero-initialized column vector of length `n`.
    #[track_caller]
    pub fn zeros(n: usize) -> Self {
        Self::try_zeros(n).expect("cannot allocate column")
    }

    /// Allocate a zero-filled column of length `n`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving storage for `n` elements fails.
    pub fn try_zeros(n: usize) -> Result<Self, ShapeError> {
        Ok(Self::from_vec(zeroed_buffer(n)?))
    }

    /// Allocate a column vector of length `n` filled with ones (`1`).
    #[track_caller]
    pub fn ones(n: usize) -> Self {
        Self::try_ones(n).expect("cannot allocate column")
    }

    /// Allocate a column vector of length `n` filled with ones (`1`).
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::AllocationFailed`] if reserving storage for `n` elements fails.
    pub fn try_ones(n: usize) -> Result<Self, ShapeError> {
        let mut data = Vec::new();
        data.try_reserve_exact(n)
            .map_err(|_| ShapeError::AllocationFailed { elements: n })?;
        data.resize(n, T::ONE);
        Ok(Self::from_vec(data))
    }

    /// Resize `self` to `n` zero entries, performing **zero heap allocations**
    /// whenever `self.capacity() >= n`.
    #[inline]
    #[track_caller]
    pub fn resize_zeros(&mut self, n: usize) {
        self.data.clear();
        self.data.resize(n, T::ZERO);
    }

    /// Return a new vector scaled elementwise by `alpha` using overflow-safe field multiplication.
    pub fn scale(&self, alpha: T) -> Self {
        Self::from_fn(self.len(), |i| self.data[i] * alpha)
    }

    /// Sesquilinear inner product `xᴴ y = Σᵢ conj(xᵢ) yᵢ` accumulated via
    /// extended-range [`gemmstone_core::ProductAccumulator`] to avoid intermediate overflow and cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `self.len() != other.len()`,
    /// [`SolveError::NonFinite`] if any entry of `self` or `other` is non-finite, or
    /// [`SolveError::OutOfRange`] if the accumulated sum overflows `T`.
    pub fn dot(&self, other: VectorView<'_, T>) -> Result<T, SolveError> {
        gemmstone_core::reduction::dot(self.view(), other, gemmstone_core::Accuracy::Extended)
    }

    /// Bilinear (unconjugated) inner product `xᵀ y = Σᵢ xᵢ yᵢ` accumulated via
    /// extended-range [`ProductAccumulator`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `self.len() != other.len()`,
    /// [`SolveError::NonFinite`] if any entry of `self` or `other` is non-finite, or
    /// [`SolveError::OutOfRange`] if the accumulated sum overflows `T`.
    pub fn dot_unconj(&self, other: VectorView<'_, T>) -> Result<T, SolveError> {
        if self.len() != other.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.len(), 1),
                actual: (other.len(), 1),
            });
        }

        let mut acc = ProductAccumulator::<T>::new();
        for (&a, &b) in self.data.iter().zip(other.iter()) {
            if !a.is_finite() || !b.is_finite() {
                return Err(SolveError::NonFinite);
            }
            acc.add_product(a, b);
        }

        let out = acc.rounded();
        if !out.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        Ok(out)
    }

    /// Overflow-safe Euclidean 2-norm `‖x‖₂` with extended accumulation.
    pub fn norm2(&self) -> T::Real {
        gemmstone_core::reduction::norm2(self.view(), gemmstone_core::Accuracy::Extended)
    }

    /// Overflow-safe Manhattan 1-norm `‖x‖₁ = Σᵢ |xᵢ|` with extended accumulation.
    pub fn norm_1(&self) -> T::Real {
        let mut sum = ScaledSum::<T::Real>::new();
        let mut saw_inf = false;

        for &v in &self.data {
            let a = v.abs();
            if a.is_nan() {
                return a;
            }
            if a.is_infinite() {
                saw_inf = true;
            } else {
                sum.add(Scaled::new(a));
            }
        }

        if saw_inf {
            T::Real::INFINITY
        } else {
            sum.total().ratio(Scaled::new(T::Real::ONE))
        }
    }

    /// Infinity (maximum-magnitude) norm `‖x‖_∞ = maxᵢ |xᵢ|` (`0` for empty vectors).
    pub fn norm_inf(&self) -> T::Real {
        let mut best = T::Real::ZERO;
        for &v in &self.data {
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

    /// Compute the Hermitian rank-1 outer product `self * otherᴴ`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `self.len() * other.len()` overflows `usize`,
    /// [`ShapeError::Layout`] if the output strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn outer(&self, other: VectorView<'_, T>) -> Result<Mat<T>, ShapeError> {
        Mat::outer(self.view(), other)
    }

    /// Compute the unconjugated rank-1 outer product `self * otherᵀ`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::DimensionOverflow`] if `self.len() * other.len()` overflows `usize`,
    /// [`ShapeError::Layout`] if the output strides overflow `isize`, or
    /// [`ShapeError::AllocationFailed`] if allocating the output matrix fails.
    pub fn outer_unconj(&self, other: VectorView<'_, T>) -> Result<Mat<T>, ShapeError> {
        Mat::outer_unconj(self.view(), other)
    }
}

impl<T> From<Vec<T>> for Col<T> {
    #[inline]
    fn from(data: Vec<T>) -> Self {
        Self::from_vec(data)
    }
}

impl<T: Clone> From<&[T]> for Col<T> {
    #[inline]
    fn from(slice: &[T]) -> Self {
        Self::from_slice(slice)
    }
}

impl<T, const N: usize> From<[T; N]> for Col<T> {
    #[inline]
    fn from(array: [T; N]) -> Self {
        Self::from_vec(array.into())
    }
}

impl<T> AsRef<[T]> for Col<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        &self.data
    }
}

impl<T> AsMut<[T]> for Col<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        &mut self.data
    }
}

impl<T> Index<usize> for Col<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &T {
        &self.data[index]
    }
}

impl<T> IndexMut<usize> for Col<T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.data[index]
    }
}

impl<T> IntoIterator for Col<T> {
    type Item = T;
    type IntoIter = alloc::vec::IntoIter<T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a Col<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Col<T> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter_mut()
    }
}

impl<T: core::fmt::Display> core::fmt::Display for Col<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("[")?;
        for (i, item) in self.data.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            item.fmt(f)?;
        }
        f.write_str("]")
    }
}
