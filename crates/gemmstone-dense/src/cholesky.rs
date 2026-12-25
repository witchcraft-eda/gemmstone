//! Unblocked and blocked Cholesky factorization (`L Lᴴ` / `Uᴴ U`) for real SPD and complex HPD matrices.
//!
//! Explicitly requires [`Side`] (`Lower` or `Upper`) and never infers positive definiteness from storage.
use crate::col::Col;
use crate::{Mat, Side, SolveError};
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, MatrixView, MatrixViewMut, MemStack, Scaled,
    ScaledSum, StackReq, VectorView, VectorViewMut, Zero,
};

/// Cholesky factorization (`L * L^H = A` for [`Side::Lower`], or `U^H * U = A` for [`Side::Upper`]).
///
/// Reuse storage through [`CholeskyWorkspace`].
#[derive(Clone, Debug)]
pub struct Cholesky<T: KernelScalar> {
    factors: Mat<T>,
    side: Side,
}

impl<T: KernelScalar> Cholesky<T> {
    /// Construct an empty [`Cholesky<T>`] workspace ready for [`CholeskyWorkspace::factor`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            factors: Mat::empty(),
            side: Side::Lower,
        }
    }
}

impl<T: KernelScalar> Cholesky<T> {
    /// Scratch memory required for [`Cholesky::factor`] or [`Cholesky::factor_in_place`].
    pub fn factor_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        gemmstone_kernels::potrf::factor_scratch_req::<T>(n, exec)
    }

    /// Scratch memory required for [`Cholesky::solve_in_place`] with dimension `n` and `nrhs`
    /// right-hand side columns before a factor has been constructed.
    pub fn solve_scratch_req_for(n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        gemmstone_kernels::potrf::solve_scratch_req::<T>(n, nrhs, exec)
    }

    /// Scratch memory required for solving `nrhs` right-hand side columns with this factor.
    #[inline]
    pub fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req_for(self.nrows(), nrhs, exec)
    }

    /// Factorize the selected triangle (`side`) of `mat` into an owned [`Cholesky<T>`].
    pub fn factor<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(mat.nrows(), exec))?;
        let mut chol = Self::empty();
        chol.factor_into(mat, side, exec, stack)?;
        Ok(chol)
    }

    /// Factorize the selected triangle (`side`) of `mat` into `self`, reusing the internal
    /// matrix buffer with **zero heap allocations** whenever physical capacity `>= n * n`.
    ///
    pub(crate) fn factor_into(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        self.factors.try_resize_and_copy_from(mat)?;
        Self::factor_in_place(self.factors.view_mut(), side, exec, stack)?;
        self.side = side;
        Ok(())
    }

    /// Factorize the selected triangle (`side`) of `mat` in place with **zero heap allocations**.
    ///
    /// Only the triangle specified by `side` is read and modified; the opposite triangle is untouched.
    /// Fixed scratch can be empty. In that case the unblocked algorithm runs.
    pub fn factor_in_place<'s>(
        mat: MatrixViewMut<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let mut scratch = scratch.into();
        let req = match scratch {
            gemmstone_core::Scratch::Fixed(_) => StackReq::EMPTY,
            gemmstone_core::Scratch::Growable(_) => Self::factor_scratch_req(mat.nrows(), exec),
        };
        let stack = scratch.try_as_stack(req)?;
        gemmstone_kernels::potrf::factor_in_place::<T>(mat, side, exec, stack)
    }

    /// Triangle containing the Cholesky factor.
    #[inline]
    pub fn side(&self) -> Side {
        self.side
    }

    /// Order of the square matrix in the workspace.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.factors.nrows()
    }

    /// The selected triangle stores the factor. The opposite triangle is unused.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        self.factors.view()
    }

    /// Solve `A * X = B` in place inside `rhs` with **zero heap allocations**.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;
        solve_with_cholesky_in_place(self.factors.view(), self.side, rhs, exec, stack)
    }

    /// Convenience single-vector solve `A * x = b` in place with **zero heap allocations**.
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_in_place(rhs.into_matrix(), exec, scratch)
    }

    /// Factorize the selected triangle (`side`) of `mat` with internally managed scratch memory
    /// on [`Executor::Seq`].
    pub fn new(mat: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        Self::factor(mat, side, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Solve `A * X = rhs` and return the owned `n × nrhs` solution matrix.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        crate::owned::solve(self, rhs)
    }

    /// Solve `A * x = rhs` and return the owned length-`n` solution column vector.
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        crate::owned::solve_vec(self, rhs)
    }

    /// Overflow-safe log-determinant `ln det(A) = 2 Σᵢ ln(factors[i, i])`
    /// accumulated via compensated [`ScaledSum`] (`0` for `0 × 0`).
    pub fn log_determinant(&self) -> T::Real {
        let n = self.nrows();
        if n == 0 {
            return T::Real::ZERO;
        }
        let mut acc = ScaledSum::<T::Real>::new();
        for i in 0..n {
            acc.add(Scaled::new(self.factors[(i, i)].real().ln()));
        }
        acc.total()
            .product(Scaled::new(T::Real::from_f64(2.0)))
            .rounded()
    }
}

pub use gemmstone_kernels::potrf::solve_with_cholesky_in_place;

/// Reusable factor storage for [`Cholesky`]. Only a successful update yields a factor.
pub struct CholeskyWorkspace<T: KernelScalar> {
    factor: Cholesky<T>,
    valid: bool,
}
/// A factor borrowed until the next mutable use of the workspace.
pub type CholeskyRef<'a, T> = &'a Cholesky<T>;

impl<T: KernelScalar> Default for CholeskyWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: KernelScalar> CholeskyWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: Cholesky::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<CholeskyRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and check scratch before any buffers are overwritten.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<CholeskyRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let stack = scratch.try_as_stack(Cholesky::<T>::factor_scratch_req(mat.nrows(), exec))?;
        self.valid = false;
        self.factor.factor_into(mat, side, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}

impl<T: KernelScalar> gemmstone_core::DirectWorkspace for CholeskyWorkspace<T> {
    type Scalar = T;
    type Input<'a> = (MatrixView<'a, T>, Side);
    type Factor = Cholesky<T>;

    fn factor_with_context(
        &mut self,
        (mat, side): (MatrixView<'_, T>, Side),
        ctx: gemmstone_core::ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(mat, side, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

impl<T: KernelScalar> gemmstone_core::Factorization<T> for Cholesky<T> {
    fn dim(&self) -> usize {
        self.nrows()
    }
    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req_for(self.nrows(), nrhs, exec)
    }
    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: crate::ConjTrans,
        exec: Executor<'_>,
        mut scratch: crate::Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        if rhs.nrows() != self.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows(), rhs.ncols()),
                actual: rhs.shape(),
            });
        }
        let stack = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;

        let mut rhs = rhs;
        if mode != crate::ConjTrans::Trans {
            return self.solve_in_place(rhs, exec, stack);
        }
        // A is Hermitian, so solving Aᵀ x = b is equivalent to A conj(x) = conj(b).
        for v in rhs.iter_mut() {
            *v = v.conj();
        }
        let result = self.solve_in_place(rhs.reborrow(), exec, stack);
        for v in rhs.iter_mut() {
            *v = v.conj();
        }
        result
    }
}
