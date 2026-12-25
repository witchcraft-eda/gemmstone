//! Ergonomic algebraic operators (`*`, `+`, `-`, unary `-`, scalar `*`) for [`Mat`] and [`Col`].
//!
//! Matrix-matrix multiplication uses the selected backend.
//! For dimensions supplied at runtime, use [`Mat::try_add`], [`Mat::try_sub`],
//! [`Mat::try_mul`] and [`Mat::try_mul_vec`] to handle shape and allocation errors.
use crate::{Col, Mat, OpView};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use gemmstone_core::{Complex, KernelScalar, MatrixView, ShapeError, VectorView, check_shape};

// --- Transformed matrices ---

impl<T: KernelScalar> Mul<OpView<'_, T>> for &Mat<T> {
    type Output = Mat<T>;

    fn mul(self, rhs: OpView<'_, T>) -> Mat<T> {
        OpView::from(self.view())
            .try_mul(rhs)
            .expect("matrix product shape")
    }
}

impl<T: KernelScalar> Mul<&OpView<'_, T>> for &Mat<T> {
    type Output = Mat<T>;

    fn mul(self, rhs: &OpView<'_, T>) -> Mat<T> {
        self * *rhs
    }
}

impl<T: KernelScalar> Mul<&Mat<T>> for OpView<'_, T> {
    type Output = Mat<T>;

    fn mul(self, rhs: &Mat<T>) -> Mat<T> {
        self.try_mul(rhs.view().into())
            .expect("matrix product shape")
    }
}

impl<T: KernelScalar> Mul for OpView<'_, T> {
    type Output = Mat<T>;

    fn mul(self, rhs: Self) -> Mat<T> {
        self.try_mul(rhs).expect("matrix product shape")
    }
}

impl<T: KernelScalar> Mul<MatrixView<'_, T>> for OpView<'_, T> {
    type Output = Mat<T>;

    fn mul(self, rhs: MatrixView<'_, T>) -> Mat<T> {
        self.try_mul(rhs.into()).expect("matrix product shape")
    }
}

impl<T: KernelScalar> Mul<OpView<'_, T>> for MatrixView<'_, T> {
    type Output = Mat<T>;

    fn mul(self, rhs: OpView<'_, T>) -> Mat<T> {
        OpView::from(self)
            .try_mul(rhs)
            .expect("matrix product shape")
    }
}

impl<T: KernelScalar> Mul<&Col<T>> for OpView<'_, T> {
    type Output = Col<T>;

    fn mul(self, rhs: &Col<T>) -> Col<T> {
        self.try_mul_vec(rhs.view())
            .expect("matrix-vector product shape")
    }
}

impl<T: KernelScalar> Mul<Col<T>> for OpView<'_, T> {
    type Output = Col<T>;

    fn mul(self, rhs: Col<T>) -> Col<T> {
        self * &rhs
    }
}

impl<T: KernelScalar> Mul<VectorView<'_, T>> for OpView<'_, T> {
    type Output = Col<T>;

    fn mul(self, rhs: VectorView<'_, T>) -> Col<T> {
        self.try_mul_vec(rhs).expect("matrix-vector product shape")
    }
}

// --- Matrix * Matrix -> Mat<T> ---

impl<T: KernelScalar> Mul<&Mat<T>> for &Mat<T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: &Mat<T>) -> Mat<T> {
        self.try_mul(rhs.view())
            .unwrap_or_else(|e| panic!("matrix multiplication dimension mismatch: {e}"))
    }
}

impl<T: KernelScalar> Mul<Mat<T>> for Mat<T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: Mat<T>) -> Mat<T> {
        &self * &rhs
    }
}

impl<T: KernelScalar> Mul<&Mat<T>> for Mat<T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: &Mat<T>) -> Mat<T> {
        &self * rhs
    }
}

impl<T: KernelScalar> Mul<Mat<T>> for &Mat<T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: Mat<T>) -> Mat<T> {
        self * &rhs
    }
}

impl<T: KernelScalar> Mul<MatrixView<'_, T>> for &Mat<T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: MatrixView<'_, T>) -> Mat<T> {
        self.try_mul(rhs)
            .unwrap_or_else(|e| panic!("matrix multiplication dimension mismatch: {e}"))
    }
}

impl<T: KernelScalar> Mul<MatrixView<'_, T>> for Mat<T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: MatrixView<'_, T>) -> Mat<T> {
        &self * rhs
    }
}

impl<T: KernelScalar> Mul<&Mat<T>> for MatrixView<'_, T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: &Mat<T>) -> Mat<T> {
        Mat::try_mul_views(self, rhs.view())
            .unwrap_or_else(|e| panic!("matrix multiplication dimension mismatch: {e}"))
    }
}

impl<T: KernelScalar> Mul<Mat<T>> for MatrixView<'_, T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, rhs: Mat<T>) -> Mat<T> {
        self * &rhs
    }
}

// --- Matrix * Vector -> Col<T> ---

impl<T: KernelScalar> Mul<&Col<T>> for &Mat<T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: &Col<T>) -> Col<T> {
        self.try_mul_vec(rhs.view())
            .unwrap_or_else(|e| panic!("matrix-vector multiplication dimension mismatch: {e}"))
    }
}

impl<T: KernelScalar> Mul<Col<T>> for Mat<T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: Col<T>) -> Col<T> {
        &self * &rhs
    }
}

impl<T: KernelScalar> Mul<&Col<T>> for Mat<T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: &Col<T>) -> Col<T> {
        &self * rhs
    }
}

impl<T: KernelScalar> Mul<Col<T>> for &Mat<T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: Col<T>) -> Col<T> {
        self * &rhs
    }
}

impl<T: KernelScalar> Mul<VectorView<'_, T>> for &Mat<T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: VectorView<'_, T>) -> Col<T> {
        self.try_mul_vec(rhs)
            .unwrap_or_else(|e| panic!("matrix-vector multiplication dimension mismatch: {e}"))
    }
}

impl<T: KernelScalar> Mul<VectorView<'_, T>> for Mat<T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: VectorView<'_, T>) -> Col<T> {
        &self * rhs
    }
}

impl<T: KernelScalar> Mul<&Col<T>> for MatrixView<'_, T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: &Col<T>) -> Col<T> {
        Mat::try_mul_view_vec(self, rhs.view())
            .unwrap_or_else(|e| panic!("matrix-vector multiplication dimension mismatch: {e}"))
    }
}

impl<T: KernelScalar> Mul<Col<T>> for MatrixView<'_, T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, rhs: Col<T>) -> Col<T> {
        self * &rhs
    }
}

// --- Elementwise arithmetic ---

impl<T: KernelScalar> Mat<T> {
    /// Add two matrices of the same shape, checking dimensions before allocation.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ShapeMismatch`] if `self.shape() != rhs.shape()`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage for the result fails.
    pub fn try_add(&self, rhs: &Self) -> Result<Self, ShapeError> {
        check_shape(self.shape(), rhs.shape())?;

        Self::try_from_fn(self.nrows(), self.ncols(), |r, c| {
            self[(r, c)] + rhs[(r, c)]
        })
    }

    /// Subtract two matrices of the same shape, checking dimensions before allocation.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ShapeMismatch`] if `self.shape() != rhs.shape()`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage for the result fails.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, ShapeError> {
        check_shape(self.shape(), rhs.shape())?;

        Self::try_from_fn(self.nrows(), self.ncols(), |r, c| {
            self[(r, c)] - rhs[(r, c)]
        })
    }
}

impl<T: KernelScalar> Col<T> {
    /// Add two columns of equal length.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ShapeMismatch`] if `self.len() != rhs.len()`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage for the result fails.
    pub fn try_add(&self, rhs: &Self) -> Result<Self, ShapeError> {
        self.zip_map(rhs, |a, b| a + b)
    }

    /// Subtract two columns of equal length.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ShapeMismatch`] if `self.len() != rhs.len()`, or
    /// [`ShapeError::AllocationFailed`] if reserving storage for the result fails.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, ShapeError> {
        self.zip_map(rhs, |a, b| a - b)
    }

    fn zip_map(&self, rhs: &Self, f: impl Fn(T, T) -> T) -> Result<Self, ShapeError> {
        check_shape((self.len(), 1), (rhs.len(), 1))?;

        let mut result = Self::try_zeros(self.len())?;
        for i in 0..self.len() {
            result[i] = f(self[i], rhs[i]);
        }

        Ok(result)
    }
}

// Forward all ownership combinations to the same checked implementation.
macro_rules! elementwise_op {
    ($container:ident, $op:ident, $method:ident, $checked:ident) => {
        impl<T: KernelScalar> $op<&$container<T>> for &$container<T> {
            type Output = $container<T>;

            #[track_caller]
            fn $method(self, rhs: &$container<T>) -> Self::Output {
                self.$checked(rhs).expect(concat!(
                    stringify!($container),
                    "::",
                    stringify!($method),
                    " failed"
                ))
            }
        }

        impl<T: KernelScalar> $op for $container<T> {
            type Output = Self;

            #[track_caller]
            fn $method(self, rhs: Self) -> Self {
                (&self).$method(&rhs)
            }
        }

        impl<T: KernelScalar> $op<&Self> for $container<T> {
            type Output = Self;

            #[track_caller]
            fn $method(self, rhs: &Self) -> Self {
                (&self).$method(rhs)
            }
        }

        impl<T: KernelScalar> $op<$container<T>> for &$container<T> {
            type Output = $container<T>;

            #[track_caller]
            fn $method(self, rhs: $container<T>) -> Self::Output {
                self.$method(&rhs)
            }
        }
    };
}

elementwise_op!(Mat, Add, add, try_add);
elementwise_op!(Mat, Sub, sub, try_sub);
elementwise_op!(Col, Add, add, try_add);
elementwise_op!(Col, Sub, sub, try_sub);

impl<T: KernelScalar> AddAssign<&Mat<T>> for Mat<T> {
    #[track_caller]
    fn add_assign(&mut self, rhs: &Mat<T>) {
        check_shape(self.shape(), rhs.shape()).expect("Mat::add_assign shape mismatch");
        for c in 0..self.ncols() {
            for r in 0..self.nrows() {
                self[(r, c)] += rhs[(r, c)];
            }
        }
    }
}

impl<T: KernelScalar> AddAssign<Mat<T>> for Mat<T> {
    #[track_caller]
    fn add_assign(&mut self, rhs: Mat<T>) {
        *self += &rhs;
    }
}

impl<T: KernelScalar> SubAssign<&Mat<T>> for Mat<T> {
    #[track_caller]
    fn sub_assign(&mut self, rhs: &Mat<T>) {
        check_shape(self.shape(), rhs.shape()).expect("Mat::sub_assign shape mismatch");
        for c in 0..self.ncols() {
            for r in 0..self.nrows() {
                self[(r, c)] -= rhs[(r, c)];
            }
        }
    }
}

impl<T: KernelScalar> SubAssign<Mat<T>> for Mat<T> {
    #[track_caller]
    fn sub_assign(&mut self, rhs: Mat<T>) {
        *self -= &rhs;
    }
}

impl<T: KernelScalar> AddAssign<&Col<T>> for Col<T> {
    #[track_caller]
    fn add_assign(&mut self, rhs: &Col<T>) {
        check_shape((self.len(), 1), (rhs.len(), 1)).expect("Col::add_assign length mismatch");
        for (dst, &src) in self.as_mut_slice().iter_mut().zip(rhs.as_slice()) {
            *dst += src;
        }
    }
}

impl<T: KernelScalar> AddAssign<Col<T>> for Col<T> {
    #[track_caller]
    fn add_assign(&mut self, rhs: Col<T>) {
        *self += &rhs;
    }
}

impl<T: KernelScalar> SubAssign<&Col<T>> for Col<T> {
    #[track_caller]
    fn sub_assign(&mut self, rhs: &Col<T>) {
        check_shape((self.len(), 1), (rhs.len(), 1)).expect("Col::sub_assign length mismatch");
        for (dst, &src) in self.as_mut_slice().iter_mut().zip(rhs.as_slice()) {
            *dst -= src;
        }
    }
}

impl<T: KernelScalar> SubAssign<Col<T>> for Col<T> {
    #[track_caller]
    fn sub_assign(&mut self, rhs: Col<T>) {
        *self -= &rhs;
    }
}

impl<T: KernelScalar> Neg for &Mat<T> {
    type Output = Mat<T>;

    fn neg(self) -> Mat<T> {
        Mat::from_fn(self.nrows(), self.ncols(), |r, c| -self[(r, c)])
    }
}

impl<T: KernelScalar> Neg for Mat<T> {
    type Output = Mat<T>;

    fn neg(mut self) -> Mat<T> {
        self.view_mut().map_in_place(|x| *x = -*x);
        self
    }
}

impl<T: KernelScalar> Neg for &Col<T> {
    type Output = Col<T>;

    fn neg(self) -> Col<T> {
        Col::from_fn(self.len(), |i| -self[i])
    }
}

impl<T: KernelScalar> Neg for Col<T> {
    type Output = Col<T>;

    fn neg(mut self) -> Col<T> {
        for x in self.as_mut_slice() {
            *x = -*x;
        }
        self
    }
}

// --- Scalar * Mat / Mat * Scalar and Scalar * Col / Col * Scalar ---

impl<T: KernelScalar> Mul<T> for &Mat<T> {
    type Output = Mat<T>;

    #[inline]
    fn mul(self, alpha: T) -> Mat<T> {
        self.scale(alpha)
    }
}

impl<T: KernelScalar> Mul<T> for Mat<T> {
    type Output = Mat<T>;

    fn mul(mut self, alpha: T) -> Mat<T> {
        self *= alpha;
        self
    }
}

impl<T: KernelScalar> MulAssign<T> for Mat<T> {
    fn mul_assign(&mut self, alpha: T) {
        self.view_mut().map_in_place(|x| *x *= alpha);
    }
}

impl<T: KernelScalar> Div<T> for &Mat<T> {
    type Output = Mat<T>;

    fn div(self, alpha: T) -> Mat<T> {
        Mat::from_fn(self.nrows(), self.ncols(), |r, c| self[(r, c)] / alpha)
    }
}

impl<T: KernelScalar> Div<T> for Mat<T> {
    type Output = Mat<T>;

    fn div(mut self, alpha: T) -> Mat<T> {
        self /= alpha;
        self
    }
}

impl<T: KernelScalar> DivAssign<T> for Mat<T> {
    fn div_assign(&mut self, alpha: T) {
        self.view_mut().map_in_place(|x| *x /= alpha);
    }
}

impl<T: KernelScalar> Mul<T> for &Col<T> {
    type Output = Col<T>;

    #[inline]
    fn mul(self, alpha: T) -> Col<T> {
        self.scale(alpha)
    }
}

impl<T: KernelScalar> Mul<T> for Col<T> {
    type Output = Col<T>;

    fn mul(mut self, alpha: T) -> Col<T> {
        self *= alpha;
        self
    }
}

impl<T: KernelScalar> MulAssign<T> for Col<T> {
    fn mul_assign(&mut self, alpha: T) {
        for x in self.as_mut_slice() {
            *x *= alpha;
        }
    }
}

impl<T: KernelScalar> Div<T> for &Col<T> {
    type Output = Col<T>;

    fn div(self, alpha: T) -> Col<T> {
        Col::from_fn(self.len(), |i| self[i] / alpha)
    }
}

impl<T: KernelScalar> Div<T> for Col<T> {
    type Output = Col<T>;

    fn div(mut self, alpha: T) -> Col<T> {
        self /= alpha;
        self
    }
}

impl<T: KernelScalar> DivAssign<T> for Col<T> {
    fn div_assign(&mut self, alpha: T) {
        for x in self.as_mut_slice() {
            *x /= alpha;
        }
    }
}

macro_rules! impl_lhs_scalar_mul {
    ($scalar:ty) => {
        impl Mul<&Mat<$scalar>> for $scalar {
            type Output = Mat<$scalar>;

            #[inline]
            fn mul(self, rhs: &Mat<$scalar>) -> Mat<$scalar> {
                rhs.scale(self)
            }
        }

        impl Mul<Mat<$scalar>> for $scalar {
            type Output = Mat<$scalar>;

            #[inline]
            fn mul(self, rhs: Mat<$scalar>) -> Mat<$scalar> {
                rhs * self
            }
        }

        impl Mul<&Col<$scalar>> for $scalar {
            type Output = Col<$scalar>;

            #[inline]
            fn mul(self, rhs: &Col<$scalar>) -> Col<$scalar> {
                rhs.scale(self)
            }
        }

        impl Mul<Col<$scalar>> for $scalar {
            type Output = Col<$scalar>;

            #[inline]
            fn mul(self, rhs: Col<$scalar>) -> Col<$scalar> {
                rhs * self
            }
        }
    };
}

macro_rules! impl_mixed_real_complex_ops {
    ($real:ty) => {
        impl Mul<$real> for &Mat<Complex<$real>> {
            type Output = Mat<Complex<$real>>;

            #[inline]
            fn mul(self, alpha: $real) -> Mat<Complex<$real>> {
                Mat::from_fn(self.nrows(), self.ncols(), |r, c| self[(r, c)] * alpha)
            }
        }

        impl Mul<$real> for Mat<Complex<$real>> {
            type Output = Mat<Complex<$real>>;

            #[inline]
            fn mul(mut self, alpha: $real) -> Mat<Complex<$real>> {
                self *= alpha;
                self
            }
        }

        impl MulAssign<$real> for Mat<Complex<$real>> {
            fn mul_assign(&mut self, alpha: $real) {
                self.view_mut().map_in_place(|x| *x = *x * alpha);
            }
        }

        impl Div<$real> for &Mat<Complex<$real>> {
            type Output = Mat<Complex<$real>>;

            #[inline]
            fn div(self, alpha: $real) -> Mat<Complex<$real>> {
                let s = Complex::from_real(alpha);
                Mat::from_fn(self.nrows(), self.ncols(), |r, c| self[(r, c)] / s)
            }
        }

        impl Div<$real> for Mat<Complex<$real>> {
            type Output = Mat<Complex<$real>>;

            #[inline]
            fn div(mut self, alpha: $real) -> Mat<Complex<$real>> {
                self /= alpha;
                self
            }
        }

        impl DivAssign<$real> for Mat<Complex<$real>> {
            fn div_assign(&mut self, alpha: $real) {
                let s = Complex::from_real(alpha);
                self.view_mut().map_in_place(|x| *x /= s);
            }
        }

        impl Mul<&Mat<Complex<$real>>> for $real {
            type Output = Mat<Complex<$real>>;

            #[inline]
            fn mul(self, rhs: &Mat<Complex<$real>>) -> Mat<Complex<$real>> {
                rhs * self
            }
        }

        impl Mul<Mat<Complex<$real>>> for $real {
            type Output = Mat<Complex<$real>>;

            #[inline]
            fn mul(self, rhs: Mat<Complex<$real>>) -> Mat<Complex<$real>> {
                rhs * self
            }
        }

        impl Mul<$real> for &Col<Complex<$real>> {
            type Output = Col<Complex<$real>>;

            #[inline]
            fn mul(self, alpha: $real) -> Col<Complex<$real>> {
                Col::from_fn(self.len(), |i| self[i] * alpha)
            }
        }

        impl Mul<$real> for Col<Complex<$real>> {
            type Output = Col<Complex<$real>>;

            #[inline]
            fn mul(mut self, alpha: $real) -> Col<Complex<$real>> {
                self *= alpha;
                self
            }
        }

        impl MulAssign<$real> for Col<Complex<$real>> {
            fn mul_assign(&mut self, alpha: $real) {
                for x in self.as_mut_slice() {
                    *x = *x * alpha;
                }
            }
        }

        impl Div<$real> for &Col<Complex<$real>> {
            type Output = Col<Complex<$real>>;

            #[inline]
            fn div(self, alpha: $real) -> Col<Complex<$real>> {
                let s = Complex::from_real(alpha);
                Col::from_fn(self.len(), |i| self[i] / s)
            }
        }

        impl Div<$real> for Col<Complex<$real>> {
            type Output = Col<Complex<$real>>;

            #[inline]
            fn div(mut self, alpha: $real) -> Col<Complex<$real>> {
                self /= alpha;
                self
            }
        }

        impl DivAssign<$real> for Col<Complex<$real>> {
            fn div_assign(&mut self, alpha: $real) {
                let s = Complex::from_real(alpha);
                for x in self.as_mut_slice() {
                    *x /= s;
                }
            }
        }

        impl Mul<&Col<Complex<$real>>> for $real {
            type Output = Col<Complex<$real>>;

            #[inline]
            fn mul(self, rhs: &Col<Complex<$real>>) -> Col<Complex<$real>> {
                rhs * self
            }
        }

        impl Mul<Col<Complex<$real>>> for $real {
            type Output = Col<Complex<$real>>;

            #[inline]
            fn mul(self, rhs: Col<Complex<$real>>) -> Col<Complex<$real>> {
                rhs * self
            }
        }
    };
}

impl_lhs_scalar_mul!(f32);
impl_lhs_scalar_mul!(f64);
impl_lhs_scalar_mul!(Complex<f32>);
impl_lhs_scalar_mul!(Complex<f64>);
impl_mixed_real_complex_ops!(f32);
impl_mixed_real_complex_ops!(f64);
