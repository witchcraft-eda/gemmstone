//! Unblocked and blocked Cholesky factorization (`L Lᴴ` / `Uᴴ U`) for real SPD and complex HPD matrices.
//!
//! Explicitly requires [`Side`] (`Lower` or `Upper`) and never infers positive definiteness from storage.

mod append;
mod pivoted;
mod rank1_downdate;
mod rank1_update;
mod se99;

use crate::col::Col;
use crate::{ConjTrans, Mat, Side, SolveError};
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut,
    MemStack, Scaled, ScaledSum, Scratch, StackReq, VectorView, VectorViewMut, Zero,
};

pub use gemmstone_kernels::potrf::{HermitianDiagPolicy, solve_with_cholesky_in_place};
pub use pivoted::PivotedCholesky;
pub use se99::{
    ModifiedCholesky, ModifiedCholeskyOptions, ModifiedCholeskyRef, ModifiedCholeskyReport,
    ModifiedCholeskyWorkspace,
};

/// Configuration options for [`Cholesky`] factorizations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CholeskyOptions {
    /// Policy for handling imaginary parts on the diagonal of Hermitian input matrices.
    pub hermitian_diag_policy: HermitianDiagPolicy,
}

impl CholeskyOptions {
    /// Set the policy for handling imaginary parts on the diagonal of Hermitian input matrices.
    #[inline]
    pub const fn hermitian_diag_policy(mut self, policy: HermitianDiagPolicy) -> Self {
        self.hermitian_diag_policy = policy;
        self
    }
}

/// Configuration options for [`Cholesky::rank1_downdate_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CholeskyDowndateOptions {
    /// Optional minimum permitted diagonal entry after downdate.
    ///
    /// When `None`, defaults to `T::Real::MIN_POSITIVE`.
    pub min_diag_abs: Option<f64>,
    /// Optional non-negative diagonal floor/relaxation applied if `1 - ||p||_2^2` barely dips
    /// below `0` due to roundoff.
    ///
    /// When `None`, enforces strict positive definiteness and returns
    /// [`SolveError::Numeric`] with [`gemmstone_core::NumericError::NotPositiveDefinite`].
    pub jitter: Option<f64>,
}

impl CholeskyDowndateOptions {
    /// Set the minimum permitted diagonal entry after downdate.
    #[inline]
    pub const fn min_diag_abs(mut self, min_diag_abs: f64) -> Self {
        self.min_diag_abs = Some(min_diag_abs);
        self
    }

    /// Set the non-negative roundoff relaxation jitter for borderline downdates.
    #[inline]
    pub const fn jitter(mut self, jitter: f64) -> Self {
        self.jitter = Some(jitter);
        self
    }
}

/// Cholesky factorization (`L * L^H = A` for [`Side::Lower`], or `U^H * U = A` for [`Side::Upper`]).
///
/// Reuse storage through [`CholeskyWorkspace`].
#[derive(Clone, Debug)]
pub struct Cholesky<T: KernelScalar> {
    pub(super) factors: Mat<T>,
    pub(super) dim: usize,
    pub(super) side: Side,
}

impl<T: KernelScalar> Cholesky<T> {
    /// Construct an empty [`Cholesky<T>`] workspace ready for [`CholeskyWorkspace::factor`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            factors: Mat::empty(),
            dim: 0,
            side: Side::Lower,
        }
    }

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

    /// Scratch memory required for [`Cholesky::rank1_update_with_scratch`] at dimension `n`.
    pub fn rank1_update_scratch_req(n: usize) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<T>(n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T::Real>(n, LANE_ALIGN))
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN))
    }

    /// Scratch memory required for [`Cholesky::rank1_downdate_with_scratch`] and
    /// [`Cholesky::rank1_downdate_with_options_and_scratch`] at dimension `n`.
    pub fn rank1_downdate_scratch_req(n: usize) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        let vec_t = StackReq::new_aligned::<T>(n, LANE_ALIGN);

        vec_t
            .and(StackReq::new_aligned::<T::Real>(n, LANE_ALIGN))
            .and(vec_t)
            .and(vec_t)
    }

    /// Factorize the selected triangle (`side`) of `mat` into an owned [`Cholesky<T>`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, scratch is insufficient, or execution is cancelled.
    pub fn factor<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::factor_with(mat, side, CholeskyOptions::default(), exec, scratch)
    }

    /// Factorize the selected triangle (`side`) of `mat` into an owned [`Cholesky<T>`] using
    /// explicit [`CholeskyOptions`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, fails the configured Hermitian
    /// diagonal policy, is not positive definite, scratch is insufficient, or execution is
    /// cancelled.
    pub fn factor_with<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        options: CholeskyOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(mat.nrows(), exec))?;
        let mut chol = Self::empty();
        chol.factor_into_with(mat, side, options, exec, stack)?;

        Ok(chol)
    }

    /// Factorize the selected triangle (`side`) of `mat` into `self`, reusing the internal
    /// matrix buffer with **zero heap allocations** whenever physical capacity `>= n * n`.
    pub(crate) fn factor_into_with(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        options: CholeskyOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        self.factors.try_resize_and_copy_from(mat)?;
        Self::factor_in_place_with(self.factors.view_mut(), side, options, exec, stack)?;
        self.dim = mat.nrows();
        self.side = side;

        Ok(())
    }

    /// Populate an `n × n` Cholesky factorization via a custom in-crate routine (such as
    /// low-precision `FP16`/`BF16` blocked Cholesky), reusing internal matrix storage.
    #[cfg(feature = "mixed-lu")]
    pub(crate) fn factor_custom_into<F>(
        &mut self,
        n: usize,
        side: Side,
        factor_fn: F,
    ) -> Result<(), SolveError>
    where
        F: FnOnce(MatrixViewMut<'_, T>) -> Result<(), SolveError>,
    {
        self.factors.try_resize_zeros(n, n)?;
        factor_fn(self.factors.view_mut())?;
        self.dim = n;
        self.side = side;

        Ok(())
    }

    /// Factorize the selected triangle (`side`) of `mat` in place with **zero heap allocations**.
    ///
    /// Only the triangle specified by `side` is read and modified; the opposite triangle is untouched.
    /// Fixed scratch can be empty. In that case the unblocked algorithm runs.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, or execution is cancelled.
    pub fn factor_in_place<'s>(
        mat: MatrixViewMut<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        Self::factor_in_place_with(mat, side, CholeskyOptions::default(), exec, scratch)
    }

    /// Factorize the selected triangle (`side`) of `mat` in place under explicit
    /// [`CholeskyOptions`] with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, fails the configured Hermitian
    /// diagonal policy, is not positive definite, or execution is cancelled.
    pub fn factor_in_place_with<'s>(
        mat: MatrixViewMut<'_, T>,
        side: Side,
        options: CholeskyOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut scratch = scratch.into();
        let req = match scratch {
            Scratch::Fixed(_) => StackReq::EMPTY,
            Scratch::Growable(_) => Self::factor_scratch_req(mat.nrows(), exec),
        };
        let stack = scratch.try_as_stack(req)?;

        gemmstone_kernels::potrf::factor_in_place_with_policy::<T>(
            mat,
            side,
            options.hermitian_diag_policy,
            exec,
            stack,
        )
    }

    /// Triangle containing the Cholesky factor.
    #[inline]
    pub fn side(&self) -> Side {
        self.side
    }

    /// Order of the square matrix in the workspace.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.dim
    }

    /// The selected triangle stores the factor. The opposite triangle is unused.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        let view = self.factors.view();

        if view.nrows() == self.dim && view.ncols() == self.dim {
            view
        } else {
            view.slice(0..self.dim, 0..self.dim)
                .expect("active Cholesky dimension fits within backing storage")
        }
    }

    #[inline]
    pub(super) fn factors_mut(&mut self) -> MatrixViewMut<'_, T> {
        let dim = self.dim;
        let nrows = self.factors.nrows();
        let ncols = self.factors.ncols();

        if nrows == dim && ncols == dim {
            self.factors.view_mut()
        } else {
            self.factors
                .view_mut()
                .into_slice(0..dim, 0..dim)
                .expect("active Cholesky dimension fits within backing storage")
        }
    }

    /// Solve `A * X = B` in place inside `rhs` with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` row count does not match `self.nrows()`, scratch is
    /// insufficient, `rhs` or an intermediate value is non-finite or overflows, or execution is
    /// cancelled.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;

        solve_with_cholesky_in_place(self.factors(), self.side, rhs, exec, stack)
    }

    /// Convenience single-vector solve `A * x = b` in place with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_in_place(rhs.into_matrix(), exec, scratch)
    }

    /// Factorize the selected triangle (`side`) of `mat` with internally managed scratch memory
    /// on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, non-Hermitian on the diagonal,
    /// or not positive definite.
    pub fn new(mat: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        Self::new_with(mat, side, CholeskyOptions::default())
    }

    /// Factorize the selected triangle (`side`) of `mat` under explicit [`CholeskyOptions`] with
    /// internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, fails the configured Hermitian
    /// diagonal policy, or is not positive definite.
    pub fn new_with(
        mat: MatrixView<'_, T>,
        side: Side,
        options: CholeskyOptions,
    ) -> Result<Self, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        Self::factor_with(
            mat,
            side,
            options,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Solve `A * X = rhs` and return the owned `n × nrhs` solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` has mismatched rows, allocation fails, or the triangular
    /// solve encounters non-finite or out-of-range values.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        crate::owned::solve(self, rhs)
    }

    /// Solve `A * x = rhs` and return the owned length-`n` solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` has mismatched length, allocation fails, or the triangular
    /// solve encounters non-finite or out-of-range values.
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

        let factors = self.factors();
        let mut acc = ScaledSum::<T::Real>::new();

        for i in 0..n {
            acc.add(Scaled::new(factors[(i, i)].real().ln()));
        }

        acc.total()
            .product(Scaled::new(T::Real::from_f64(2.0)))
            .rounded()
    }
}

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
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, non-Hermitian on the diagonal,
    /// not positive definite, scratch is insufficient, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<CholeskyRef<'_, T>, SolveError> {
        self.factor_with(mat, side, CholeskyOptions::default(), ctx)
    }

    /// Reuse storage with explicit [`CholeskyOptions`], checking scratch before any buffers are
    /// overwritten.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, fails the configured Hermitian
    /// diagonal policy, is not positive definite, scratch is insufficient, or execution is
    /// cancelled.
    pub fn factor_with<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        options: CholeskyOptions,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<CholeskyRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let stack = scratch.try_as_stack(Cholesky::<T>::factor_scratch_req(mat.nrows(), exec))?;
        self.valid = false;
        self.factor
            .factor_into_with(mat, side, options, exec, stack)?;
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
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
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

        if mode != ConjTrans::Trans {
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

pub(super) fn copy_triangle_into<T: KernelScalar>(
    src: MatrixView<'_, T>,
    mut dst: MatrixViewMut<'_, T>,
    side: Side,
    n: usize,
) {
    if n == 0 {
        return;
    }

    if src.layout().row_stride() == 1 && dst.layout().row_stride() == 1 {
        match side {
            Side::Lower => {
                for c in 0..n {
                    let src_col = src
                        .column(c)
                        .expect("col in bounds")
                        .as_slice()
                        .expect("unit stride");
                    let mut dst_view = dst.column_mut(c).expect("col in bounds");
                    let dst_col = dst_view.as_mut_slice().expect("unit stride");
                    dst_col[c..n].copy_from_slice(&src_col[c..n]);
                }
            }
            Side::Upper => {
                for c in 0..n {
                    let src_col = src
                        .column(c)
                        .expect("col in bounds")
                        .as_slice()
                        .expect("unit stride");
                    let mut dst_view = dst.column_mut(c).expect("col in bounds");
                    let dst_col = dst_view.as_mut_slice().expect("unit stride");
                    dst_col[..=c].copy_from_slice(&src_col[..=c]);
                }
            }
        }
    } else {
        match side {
            Side::Lower => {
                for c in 0..n {
                    for r in c..n {
                        dst[(r, c)] = src[(r, c)];
                    }
                }
            }
            Side::Upper => {
                for c in 0..n {
                    for r in 0..=c {
                        dst[(r, c)] = src[(r, c)];
                    }
                }
            }
        }
    }
}

pub(super) fn vec_norm_sq<T: KernelScalar>(x: &[T]) -> T::Real {
    let mut sum = T::Real::ZERO;

    for &v in x {
        sum += v.abs_sq();
    }

    if sum.is_finite() {
        return sum;
    }

    let norm = gemmstone_core::reduction::norm2_iter(
        || x.iter().copied(),
        gemmstone_core::Accuracy::Extended,
    );
    norm * norm
}

#[inline]
pub(super) fn dot_conj_left_slice<T: KernelScalar>(a: &[T], b: &[T]) -> T {
    gemmstone_kernels::panel::dot_conj_contiguous(a, b)
}

#[inline]
pub(super) fn apply_rot_pair_slice<T: KernelScalar>(
    a: &mut [T],
    b: &mut [T],
    c: T::Real,
    s_ab: T,
    s_ba: T,
) {
    gemmstone_kernels::panel::rot_pair_contiguous(a, b, c, s_ab, s_ba);
}
