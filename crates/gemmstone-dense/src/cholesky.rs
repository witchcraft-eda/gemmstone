//! Unblocked and blocked Cholesky factorization (`L Lᴴ` / `Uᴴ U`) for real SPD and complex HPD matrices.
//!
//! Explicitly requires [`Side`] (`Lower` or `Upper`) and never infers positive definiteness from storage.
use crate::col::Col;
use crate::{ConjTrans, Diag, Givens, Mat, OpSide, Side, SolveError};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MatrixView,
    MatrixViewMut, MemStack, One, Scaled, ScaledSum, Scratch, ShapeError, StackReq, VectorView,
    VectorViewMut, Zero, div_entry_scale,
};
use gemmstone_kernels::{Accum, HerkTrans, herk, herk_scratch_req, trsm, trsm_scratch_req};

pub use gemmstone_kernels::potrf::HermitianDiagPolicy;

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
    factors: Mat<T>,
    dim: usize,
    side: Side,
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
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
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
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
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
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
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
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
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
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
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

    /// Augment the factorized `n × n` Hermitian positive-definite matrix `A₁₁` in place to the
    /// `(n + k) × (n + k)` Hermitian matrix `[[A₁₁, A₂₁ᴴ], [A₂₁, A₂₂]]` in `O(k n² + k³)` time.
    ///
    /// `cross` has shape `k × n` (`A₂₁`), and `diag_block` has shape `k × k` (`A₂₂`, reading only
    /// the triangle matching [`Self::side`]).
    ///
    /// This operation is strictly atomic: if validation, Schur factorization, or buffer growth
    /// fails, `self` is left completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `diag_block` is non-square, `cross` does not have shape `(k, n)`,
    /// `n + k` overflows, any referenced entry is non-finite, a diagonal entry of `diag_block` is
    /// non-Hermitian, the augmented matrix is not positive definite (with pivot offset `n + i`),
    /// allocation fails, or execution is cancelled.
    pub fn append_rows_in_place(
        &mut self,
        cross: MatrixView<'_, T>,
        diag_block: MatrixView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if diag_block.nrows() != diag_block.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim;
        let k = diag_block.nrows();

        if cross.shape() != (k, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, n),
                actual: cross.shape(),
            });
        }

        if k == 0 {
            return Ok(());
        }

        let new_dim = n
            .checked_add(k)
            .ok_or(ShapeError::DimensionOverflow { rows: n, cols: k })?;

        if k == 1 {
            let row = cross.row(0)?;
            return self.append_row_in_place(row, diag_block[(0, 0)], exec);
        }

        if n == 0 {
            let mut s = copy_diag_triangle_validated(diag_block, self.side, k, 0)?;
            let req = Self::factor_scratch_req(k, exec);
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;
            Self::factor_in_place(s.view_mut(), self.side, exec, stack)?;

            self.factors = s;
            self.dim = k;

            return Ok(());
        }

        let (border, schur_factor) =
            compute_append_block(self.factors(), self.side, cross, diag_block, exec)?;

        self.ensure_capacity_for_append(new_dim)?;
        self.write_appended_block(n, k, border.view(), schur_factor.view());
        self.dim = new_dim;

        Ok(())
    }

    /// Return a new [`Cholesky<T>`] factorizing the augmented `(n + k) × (n + k)` Hermitian matrix
    /// `[[A₁₁, A₂₁ᴴ], [A₂₁, A₂₂]]` in `O(k n² + k³)` time without modifying `self`.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::append_rows_in_place`].
    pub fn append_rows(
        &self,
        cross: MatrixView<'_, T>,
        diag_block: MatrixView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if diag_block.nrows() != diag_block.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim;
        let k = diag_block.nrows();

        if cross.shape() != (k, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, n),
                actual: cross.shape(),
            });
        }

        if k == 0 {
            let mut out = Mat::<T>::try_zeros(n, n)?;
            copy_triangle_into(self.factors(), out.view_mut(), self.side, n);

            return Ok(Self {
                factors: out,
                dim: n,
                side: self.side,
            });
        }

        let new_dim = n
            .checked_add(k)
            .ok_or(ShapeError::DimensionOverflow { rows: n, cols: k })?;

        if n == 0 {
            let mut s = copy_diag_triangle_validated(diag_block, self.side, k, 0)?;
            let req = Self::factor_scratch_req(k, exec);
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;
            Self::factor_in_place(s.view_mut(), self.side, exec, stack)?;

            return Ok(Self {
                factors: s,
                dim: k,
                side: self.side,
            });
        }

        if k == 1 {
            let row = cross.row(0)?;
            let (border, root) =
                compute_append_1(self.factors(), self.side, row, diag_block[(0, 0)], exec)?;

            let mut out = Mat::<T>::try_zeros(new_dim, new_dim)?;
            copy_triangle_into(self.factors(), out.view_mut(), self.side, n);

            let mut chol = Self {
                factors: out,
                dim: n,
                side: self.side,
            };
            chol.write_appended_row(n, &border, root);
            chol.dim = new_dim;

            return Ok(chol);
        }

        let (border, schur_factor) =
            compute_append_block(self.factors(), self.side, cross, diag_block, exec)?;

        let mut out = Mat::<T>::try_zeros(new_dim, new_dim)?;
        copy_triangle_into(self.factors(), out.view_mut(), self.side, n);

        let mut chol = Self {
            factors: out,
            dim: n,
            side: self.side,
        };
        chol.write_appended_block(n, k, border.view(), schur_factor.view());
        chol.dim = new_dim;

        Ok(chol)
    }

    /// Convenience specialization of [`Self::append_rows_in_place`] appending a single row/column
    /// `(cross_row, diag)` in `O(n²)` time.
    ///
    /// `cross_row` has length `n` (the new bottom row `A₂₁`), and `diag` is the new `(n, n)`
    /// diagonal scalar `A₂₂`.
    ///
    /// This operation is strictly atomic: on any error `self` is left untouched.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `cross_row.len() != self.nrows()`, `n + 1` overflows, any entry
    /// is non-finite, `diag` is non-Hermitian, the augmented matrix is not positive definite,
    /// allocation fails, or execution is cancelled.
    pub fn append_row_in_place(
        &mut self,
        cross_row: VectorView<'_, T>,
        diag: T,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.dim;
        if cross_row.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (cross_row.len(), 1),
            });
        }

        let new_dim = n
            .checked_add(1)
            .ok_or(ShapeError::DimensionOverflow { rows: n, cols: 1 })?;

        let (border, root) = compute_append_1(self.factors(), self.side, cross_row, diag, exec)?;

        self.ensure_capacity_for_append(new_dim)?;
        self.write_appended_row(n, &border, root);
        self.dim = new_dim;

        Ok(())
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky update `A ← A + α v vᴴ` (`α ≥ 0`) using
    /// overflow-safe unitary Givens rotations while preserving strictly positive real diagonals.
    ///
    /// This operation is strictly atomic: if validation or arithmetic fails, `self` is left
    /// completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, allocation fails, or an intermediate rotation overflows.
    pub fn rank1_update(&mut self, v: VectorView<'_, T>, alpha: T::Real) -> Result<(), SolveError> {
        self.rank1_update_with_scratch(v, alpha, &mut crate::owned::scratch())
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky update `A ← A + α v vᴴ` (`α ≥ 0`) using
    /// caller-provided `scratch` with **zero heap allocations** on the normal path.
    ///
    /// Size `scratch` via [`Cholesky::rank1_update_scratch_req`]. This operation is strictly
    /// atomic: if validation, scratch sizing, or arithmetic fails, `self` is left completely
    /// unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, `scratch` is insufficient, allocation fails on extreme
    /// near-overflow inputs, or an intermediate rotation overflows.
    pub fn rank1_update_with_scratch<'s>(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        let n = self.dim;
        if v.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (v.len(), 1),
            });
        }

        if !alpha.is_finite() || alpha < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "alpha",
                requirement: "finite and nonnegative",
            });
        }

        for i in 0..n {
            if !v[i].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::rank1_update_scratch_req(n))?;

        if n == 0 || alpha == T::Real::ZERO {
            return Ok(());
        }

        let sqrt_alpha = alpha.sqrt();
        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let mut max_w = T::Real::ZERO;
        for i in 0..n {
            let scaled = v[i].scale(sqrt_alpha);
            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let mag = scaled.abs();
            if mag > max_w {
                max_w = mag;
            }
            w[i] = scaled;
        }

        if max_w == T::Real::ZERO {
            return Ok(());
        }

        let side = self.side;
        let safe_limit = T::Real::MAX * T::Real::from_f64(0.0625);
        let mut max_diag = T::Real::ZERO;
        {
            let factors = self.factors();
            for k in 0..n {
                let d = factors[(k, k)].real();
                if d > max_diag {
                    max_diag = d;
                }
            }
        }

        if max_w > safe_limit || max_diag > safe_limit {
            let mut staged = Mat::<T>::try_zeros(n, n)?;
            copy_triangle_into(self.factors(), staged.view_mut(), side, n);
            rank1_update_factors_checked(staged.view_mut(), side, &mut w, stack)?;
            copy_triangle_into(staged.view(), self.factors_mut(), side, n);

            return Ok(());
        }

        rank1_update_factors_fast(self.factors_mut(), side, &mut w, stack)
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) using the
    /// backward-stable LINPACK `dchdd` / Stewart–Björck–Park orthogonal Givens algorithm with
    /// strict positive-definiteness enforcement.
    ///
    /// This operation is strictly atomic: if `A − α v vᴴ` is not positive definite, `self` is
    /// left completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, allocation fails, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
    ) -> Result<(), SolveError> {
        self.rank1_downdate_with_options(v, alpha, CholeskyDowndateOptions::default())
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) using
    /// caller-provided `scratch` with **zero heap allocations**.
    ///
    /// Size `scratch` via [`Cholesky::rank1_downdate_scratch_req`]. This operation is strictly
    /// atomic: if validation, scratch sizing, or positive definiteness fails, `self` is left
    /// completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, `scratch` is insufficient, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate_with_scratch<'s>(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.rank1_downdate_with_options_and_scratch(
            v,
            alpha,
            CholeskyDowndateOptions::default(),
            scratch,
        )
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) with
    /// explicit [`CholeskyDowndateOptions`] controlling diagonal floor and roundoff jitter.
    ///
    /// This operation is strictly atomic: if validation fails or `A − α v vᴴ` is not positive
    /// definite, `self` is left completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` or any option is invalid,
    /// `v` contains a non-finite entry, allocation fails, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate_with_options(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
        opts: CholeskyDowndateOptions,
    ) -> Result<(), SolveError> {
        self.rank1_downdate_with_options_and_scratch(v, alpha, opts, &mut crate::owned::scratch())
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) with
    /// explicit [`CholeskyDowndateOptions`] and caller-provided `scratch` with **zero heap
    /// allocations**.
    ///
    /// Size `scratch` via [`Cholesky::rank1_downdate_scratch_req`]. This operation is strictly
    /// atomic: if validation, scratch sizing, or positive definiteness fails, `self` is left
    /// completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` or any option is invalid,
    /// `v` contains a non-finite entry, `scratch` is insufficient, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate_with_options_and_scratch<'s>(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
        opts: CholeskyDowndateOptions,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        let n = self.dim;
        if v.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (v.len(), 1),
            });
        }

        if !alpha.is_finite() || alpha < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "alpha",
                requirement: "finite and nonnegative",
            });
        }

        let min_diag = match opts.min_diag_abs {
            Some(val) => {
                if !val.is_finite() || val < 0.0 {
                    return Err(SolveError::InvalidOption {
                        name: "min_diag_abs",
                        requirement: "finite and nonnegative",
                    });
                }

                let casted = T::Real::from_f64(val);
                if !casted.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "min_diag_abs",
                        requirement: "finite and nonnegative",
                    });
                }
                casted
            }
            None => T::Real::MIN_POSITIVE,
        };

        let jitter = match opts.jitter {
            Some(val) => {
                if !val.is_finite() || val < 0.0 {
                    return Err(SolveError::InvalidOption {
                        name: "jitter",
                        requirement: "finite and nonnegative",
                    });
                }

                let casted = T::Real::from_f64(val);
                if !casted.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "jitter",
                        requirement: "finite and nonnegative",
                    });
                }
                Some(casted)
            }
            None => None,
        };

        for i in 0..n {
            if !v[i].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::rank1_downdate_scratch_req(n))?;

        if n == 0 {
            return Ok(());
        }

        if alpha == T::Real::ZERO {
            if opts.min_diag_abs.is_some() {
                let factors = self.factors();
                for k in 0..n {
                    if factors[(k, k)].real() < min_diag {
                        return Err(SolveError::not_positive_definite(k));
                    }
                }
            }

            return Ok(());
        }

        let sqrt_alpha = alpha.sqrt();
        let (mut p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        for i in 0..n {
            let scaled = v[i].scale(sqrt_alpha);
            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            p[i] = scaled;
        }

        // Step 1: Solve L p = w (Lower) or U^H p = w (Upper) without mutating `self`.
        match self.side {
            Side::Lower => solve_lower_vec_downdate(self.factors(), &mut p)?,
            Side::Upper => solve_upper_conj_trans_vec_downdate(self.factors(), &mut p)?,
        }

        // Step 2: Check `rho_sq = 1 - ||p||_2^2` and validate all new diagonals BEFORE mutating `self`.
        let norm_p_sq = vec_norm_sq(&p);
        let raw_rho_sq = T::Real::ONE - norm_p_sq;

        let mut rho_sq = if raw_rho_sq > T::Real::ZERO {
            raw_rho_sq
        } else if let Some(j) = jitter
            && j > T::Real::ZERO
            && raw_rho_sq + j > T::Real::ZERO
        {
            j
        } else {
            return Err(SolveError::not_positive_definite(downdate_failing_pivot(
                &p,
            )));
        };

        let (mut cs, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut sn, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let diag_ok =
            build_downdate_rotations(self.factors(), &p, rho_sq, min_diag, &mut cs, &mut sn);
        if let Err(pivot) = diag_ok {
            if let Some(j) = jitter
                && j > T::Real::ZERO
                && raw_rho_sq < j
                && raw_rho_sq + j > T::Real::ZERO
            {
                rho_sq = j;
                if let Err(retry_pivot) =
                    build_downdate_rotations(self.factors(), &p, rho_sq, min_diag, &mut cs, &mut sn)
                {
                    return Err(SolveError::not_positive_definite(retry_pivot));
                }
            } else {
                return Err(SolveError::not_positive_definite(pivot));
            }
        }

        // Step 3: Apply the backward orthogonal Givens sweep in place.
        let side = self.side;
        match side {
            Side::Lower => {
                let (mut z, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

                let mut factors = self.factors_mut();
                if factors.layout().row_stride() == 1 {
                    let mut rem = n;
                    while rem >= 4 {
                        let k0 = rem - 4;
                        let (_, tail) = factors.reborrow().split_at_columns(k0)?;
                        let (mut m0, tail) = tail.split_at_columns(1)?;
                        let (mut m1, tail) = tail.split_at_columns(1)?;
                        let (mut m2, tail) = tail.split_at_columns(1)?;
                        let (mut m3, _) = tail.split_at_columns(1)?;

                        let mut v0 = m0.column_mut(0)?;
                        let mut v1 = m1.column_mut(0)?;
                        let mut v2 = m2.column_mut(0)?;
                        let mut v3 = m3.column_mut(0)?;

                        let c0 = v0.as_mut_slice().expect("unit row stride");
                        let c1 = v1.as_mut_slice().expect("unit row stride");
                        let c2 = v2.as_mut_slice().expect("unit row stride");
                        let c3 = v3.as_mut_slice().expect("unit row stride");

                        let (k1, k2, k3) = (k0 + 1, k0 + 2, k0 + 3);
                        let cs4 = [cs[k3], cs[k2], cs[k1], cs[k0]];
                        let sba4 = [sn[k3], sn[k2], sn[k1], sn[k0]];
                        let sab4 = [
                            -sba4[0].conj(),
                            -sba4[1].conj(),
                            -sba4[2].conj(),
                            -sba4[3].conj(),
                        ];

                        // Apply the 4x4 lower-triangular corner in exact order k3 -> k2 -> k1 -> k0.
                        let l33 = c3[k3].real();
                        c3[k3] = T::from_real(cs4[0] * l33);
                        z[k3] = sba4[0].scale(l33);

                        let l22 = c2[k2].real();
                        c2[k2] = T::from_real(cs4[1] * l22);
                        z[k2] = sba4[1].scale(l22);
                        apply_rot_pair_slice(
                            &mut c2[k3..rem],
                            &mut z[k3..rem],
                            cs4[1],
                            sab4[1],
                            sba4[1],
                        );

                        let l11 = c1[k1].real();
                        c1[k1] = T::from_real(cs4[2] * l11);
                        z[k1] = sba4[2].scale(l11);
                        apply_rot_pair_slice(
                            &mut c1[k2..rem],
                            &mut z[k2..rem],
                            cs4[2],
                            sab4[2],
                            sba4[2],
                        );

                        let l00 = c0[k0].real();
                        c0[k0] = T::from_real(cs4[3] * l00);
                        z[k0] = sba4[3].scale(l00);
                        apply_rot_pair_slice(
                            &mut c0[k1..rem],
                            &mut z[k1..rem],
                            cs4[3],
                            sab4[3],
                            sba4[3],
                        );

                        if rem < n {
                            gemmstone_kernels::panel::rot_pair_cols4_contiguous(
                                &mut c3[rem..n],
                                &mut c2[rem..n],
                                &mut c1[rem..n],
                                &mut c0[rem..n],
                                &mut z[rem..n],
                                cs4,
                                sab4,
                                sba4,
                            );
                        }

                        rem = k0;
                    }

                    for k in (0..rem).rev() {
                        let c = cs[k];
                        let s = sn[k];
                        let neg_s_conj = -s.conj();

                        let mut col_view = factors.column_mut(k)?;
                        let col = col_view.as_mut_slice().expect("unit row stride");

                        let lkk = col[k].real();
                        col[k] = T::from_real(c * lkk);
                        z[k] = s.scale(lkk);

                        apply_rot_pair_slice(
                            &mut col[(k + 1)..n],
                            &mut z[(k + 1)..n],
                            c,
                            neg_s_conj,
                            s,
                        );
                    }
                } else {
                    for k in (0..n).rev() {
                        let c = cs[k];
                        let s = sn[k];
                        let neg_s_conj = -s.conj();

                        let lkk = factors[(k, k)].real();
                        factors[(k, k)] = T::from_real(c * lkk);
                        z[k] = s.scale(lkk);

                        for i in (k + 1)..n {
                            let lik = factors[(i, k)];
                            let zi = z[i];
                            factors[(i, k)] = Arithmetic::mul_add(neg_s_conj, zi, lik.scale(c));
                            z[i] = Arithmetic::mul_add(s, lik, zi.scale(c));
                        }
                    }
                }
            }
            Side::Upper => {
                let mut factors = self.factors_mut();
                if factors.layout().row_stride() == 1 {
                    let mut i0 = 0usize;
                    while i0 + 4 <= n {
                        let (_, tail) = factors.reborrow().split_at_columns(i0)?;
                        let (mut m0, tail) = tail.split_at_columns(1)?;
                        let (mut m1, tail) = tail.split_at_columns(1)?;
                        let (mut m2, tail) = tail.split_at_columns(1)?;
                        let (mut m3, _) = tail.split_at_columns(1)?;

                        let mut v0 = m0.column_mut(0)?;
                        let mut v1 = m1.column_mut(0)?;
                        let mut v2 = m2.column_mut(0)?;
                        let mut v3 = m3.column_mut(0)?;

                        let c0 = v0.as_mut_slice().expect("unit row stride");
                        let c1 = v1.as_mut_slice().expect("unit row stride");
                        let c2 = v2.as_mut_slice().expect("unit row stride");
                        let c3 = v3.as_mut_slice().expect("unit row stride");

                        let u00 = c0[i0].real();
                        c0[i0] = T::from_real(cs[i0] * u00);
                        let y0 = sn[i0].conj().scale(u00);

                        let u11 = c1[i0 + 1].real();
                        c1[i0 + 1] = T::from_real(cs[i0 + 1] * u11);
                        let mut y1 = sn[i0 + 1].conj().scale(u11);
                        apply_upper_downdate_entry(&mut c1[i0], &mut y1, cs[i0], sn[i0]);

                        let u22 = c2[i0 + 2].real();
                        c2[i0 + 2] = T::from_real(cs[i0 + 2] * u22);
                        let mut y2 = sn[i0 + 2].conj().scale(u22);
                        apply_upper_downdate_entry(
                            &mut c2[i0 + 1],
                            &mut y2,
                            cs[i0 + 1],
                            sn[i0 + 1],
                        );
                        apply_upper_downdate_entry(&mut c2[i0], &mut y2, cs[i0], sn[i0]);

                        let u33 = c3[i0 + 3].real();
                        c3[i0 + 3] = T::from_real(cs[i0 + 3] * u33);
                        let mut y3 = sn[i0 + 3].conj().scale(u33);
                        apply_upper_downdate_entry(
                            &mut c3[i0 + 2],
                            &mut y3,
                            cs[i0 + 2],
                            sn[i0 + 2],
                        );
                        apply_upper_downdate_entry(
                            &mut c3[i0 + 1],
                            &mut y3,
                            cs[i0 + 1],
                            sn[i0 + 1],
                        );
                        apply_upper_downdate_entry(&mut c3[i0], &mut y3, cs[i0], sn[i0]);

                        let mut ys = [y0, y1, y2, y3];
                        gemmstone_kernels::panel::rot_upper_cols4_contiguous(
                            &mut c0[..i0],
                            &mut c1[..i0],
                            &mut c2[..i0],
                            &mut c3[..i0],
                            &cs[..i0],
                            &sn[..i0],
                            &mut ys,
                            true,
                            true,
                        );

                        i0 += 4;
                    }

                    for i in i0..n {
                        let mut col_view = factors.column_mut(i)?;
                        let col = col_view.as_mut_slice().expect("unit row stride");

                        let uii = col[i].real();
                        col[i] = T::from_real(cs[i] * uii);
                        let mut yi = sn[i].conj().scale(uii);

                        for ((uki_slot, &c), &s) in
                            col[..i].iter_mut().zip(&cs[..i]).zip(&sn[..i]).rev()
                        {
                            apply_upper_downdate_entry(uki_slot, &mut yi, c, s);
                        }
                    }
                } else {
                    for i in 0..n {
                        let uii = factors[(i, i)].real();
                        factors[(i, i)] = T::from_real(cs[i] * uii);
                        let mut yi = sn[i].conj().scale(uii);

                        for k in (0..i).rev() {
                            let c = cs[k];
                            let s = sn[k];
                            let s_conj = s.conj();
                            let uki = factors[(k, i)];
                            factors[(k, i)] = Arithmetic::mul_add(-s, yi, uki.scale(c));
                            yi = Arithmetic::mul_add(s_conj, uki, yi.scale(c));
                        }
                    }
                }
            }
        }

        Ok(())
    }

    #[inline]
    fn factors_mut(&mut self) -> MatrixViewMut<'_, T> {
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

    fn ensure_capacity_for_append(&mut self, new_dim: usize) -> Result<(), SolveError> {
        if new_dim <= self.factors.nrows() && new_dim <= self.factors.ncols() {
            return Ok(());
        }

        let old_cap = self.factors.nrows();
        let growth = (old_cap / 16).clamp(16, 64);
        let new_cap = old_cap
            .checked_add(growth)
            .map_or(new_dim, |cap| cap.max(new_dim));

        let mut grown = Mat::<T>::try_zeros(new_cap, new_cap)?;
        copy_triangle_into(self.factors(), grown.view_mut(), self.side, self.dim);
        self.factors = grown;

        Ok(())
    }

    fn write_appended_row(&mut self, n: usize, border: &[T], root: T::Real) {
        match self.side {
            Side::Lower => {
                for (j, &val) in border.iter().enumerate() {
                    self.factors[(n, j)] = val;
                    self.factors[(j, n)] = T::ZERO;
                }
                self.factors[(n, n)] = T::from_real(root);
            }
            Side::Upper => {
                for (j, &val) in border.iter().enumerate() {
                    self.factors[(j, n)] = val;
                    self.factors[(n, j)] = T::ZERO;
                }
                self.factors[(n, n)] = T::from_real(root);
            }
        }
    }

    fn write_appended_block(
        &mut self,
        n: usize,
        k: usize,
        border: MatrixView<'_, T>,
        schur_factor: MatrixView<'_, T>,
    ) {
        match self.side {
            Side::Lower => {
                for j in 0..n {
                    for i in 0..k {
                        self.factors[(n + i, j)] = border[(i, j)];
                        self.factors[(j, n + i)] = T::ZERO;
                    }
                }
                for j in 0..k {
                    for i in 0..k {
                        self.factors[(n + i, n + j)] = if i >= j {
                            schur_factor[(i, j)]
                        } else {
                            T::ZERO
                        };
                    }
                }
            }
            Side::Upper => {
                for i in 0..k {
                    for j in 0..n {
                        self.factors[(j, n + i)] = border[(j, i)];
                        self.factors[(n + i, j)] = T::ZERO;
                    }
                }
                for j in 0..k {
                    for i in 0..k {
                        self.factors[(n + i, n + j)] = if i <= j {
                            schur_factor[(i, j)]
                        } else {
                            T::ZERO
                        };
                    }
                }
            }
        }
    }
}

#[inline]
fn validate_spd_diag<T: KernelScalar>(
    diag: T,
    n: usize,
    pivot: usize,
) -> Result<T::Real, SolveError> {
    if !diag.is_finite() {
        return Err(SolveError::NonFinite);
    }

    let re = diag.real();
    if re <= T::Real::ZERO {
        return Err(SolveError::not_positive_definite(pivot));
    }

    let imag_tol = T::Real::EPSILON
        * re
        * T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
    if diag.imag().abs() > imag_tol {
        return Err(SolveError::NotHermitian);
    }

    let root = re.sqrt();
    if !root.is_finite() || root == T::Real::ZERO {
        return Err(SolveError::not_positive_definite(pivot));
    }

    Ok(root)
}

fn copy_triangle_into<T: KernelScalar>(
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

fn copy_diag_triangle_validated<T: KernelScalar>(
    diag_block: MatrixView<'_, T>,
    side: Side,
    total_dim: usize,
    pivot_offset: usize,
) -> Result<Mat<T>, SolveError> {
    let k = diag_block.nrows();
    let mut out = Mat::<T>::try_zeros(k, k)?;

    // Check finiteness of the entire referenced triangle before checking positivity or Hermiticity.
    match side {
        Side::Lower => {
            for j in 0..k {
                for i in j..k {
                    let v = diag_block[(i, j)];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    out[(i, j)] = v;
                }
            }
        }
        Side::Upper => {
            for j in 0..k {
                for i in 0..=j {
                    let v = diag_block[(i, j)];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    out[(i, j)] = v;
                }
            }
        }
    }

    for i in 0..k {
        let _ = validate_spd_diag(out[(i, i)], total_dim, pivot_offset + i)?;
    }

    Ok(out)
}

fn vec_norm_sq<T: KernelScalar>(x: &[T]) -> T::Real {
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

fn solve_lower_vec<T: KernelScalar>(l: MatrixView<'_, T>, x: &mut [T]) -> Result<(), SolveError> {
    let n = x.len();
    if l.layout().row_stride() == 1 {
        for j in 0..n {
            let col = l.column(j)?.as_slice().expect("unit row stride");
            let ljj = col[j].real();
            let xj = div_entry_scale(x[j], ljj)?;
            x[j] = xj;

            if xj == T::ZERO {
                continue;
            }

            let neg_xj = -xj;
            let _ =
                gemmstone_kernels::panel::axpy_contiguous(neg_xj, &col[j + 1..n], &mut x[j + 1..n]);
        }
    } else {
        for j in 0..n {
            let ljj = l[(j, j)].real();
            let xj = div_entry_scale(x[j], ljj)?;
            x[j] = xj;

            if xj == T::ZERO {
                continue;
            }

            let neg_xj = -xj;
            for i in (j + 1)..n {
                x[i] = Arithmetic::mul_add(neg_xj, l[(i, j)], x[i]);
            }
        }
    }

    Ok(())
}

#[inline]
fn dot_conj_left_slice<T: KernelScalar>(a: &[T], b: &[T]) -> T {
    gemmstone_kernels::panel::dot_conj_contiguous(a, b)
}

fn solve_upper_conj_trans_vec<T: KernelScalar>(
    u: MatrixView<'_, T>,
    x: &mut [T],
) -> Result<(), SolveError> {
    let n = x.len();
    if u.layout().row_stride() == 1 {
        for j in 0..n {
            let col = u.column(j)?.as_slice().expect("unit row stride");
            let sum = dot_conj_left_slice(&col[..j], &x[..j]);

            let rhs = x[j] - sum;
            let ujj = col[j].real();
            x[j] = div_entry_scale(rhs, ujj)?;
        }
    } else {
        for j in 0..n {
            let mut sum = T::ZERO;
            for i in 0..j {
                sum = Arithmetic::mul_add(u[(i, j)].conj(), x[i], sum);
            }

            let rhs = x[j] - sum;
            let ujj = u[(j, j)].real();
            x[j] = div_entry_scale(rhs, ujj)?;
        }
    }

    Ok(())
}

fn solve_lower_vec_downdate<T: KernelScalar>(
    l: MatrixView<'_, T>,
    p: &mut [T],
) -> Result<(), SolveError> {
    const NB: usize = 16;
    let n = p.len();

    if l.layout().row_stride() == 1 {
        let mut j0 = 0usize;
        while j0 < n {
            let jb = (n - j0).min(NB);
            let j_end = j0 + jb;

            for j in j0..j_end {
                let col = l.column(j)?.as_slice().expect("unit row stride");
                let ljj = col[j].real();
                if p[j].real().is_nan() || p[j].imag().is_nan() {
                    return Err(SolveError::NonFinite);
                }

                let pj = KernelScalar::div_fast(p[j], T::from_real(ljj));
                if !pj.is_finite() {
                    return Err(SolveError::not_positive_definite(j));
                }
                p[j] = pj;

                if pj == T::ZERO {
                    continue;
                }

                let neg_pj = -pj;
                for i in (j + 1)..j_end {
                    p[i] = Arithmetic::mul_add(neg_pj, col[i], p[i]);
                }
            }

            if j_end < n {
                let (p_head, p_tail) = p.split_at_mut(j_end);
                let sub = l.slice(j_end..n, j0..j_end)?;
                gemmstone_kernels::panel::gemv(
                    sub,
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&p_head[j0..j_end]),
                    VectorViewMut::from_slice(p_tail),
                    Accum::Add,
                    -T::ONE,
                )?;
            }

            j0 = j_end;
        }
    } else {
        for j in 0..n {
            let ljj = l[(j, j)].real();
            if p[j].real().is_nan() || p[j].imag().is_nan() {
                return Err(SolveError::NonFinite);
            }

            let pj = KernelScalar::div_fast(p[j], T::from_real(ljj));
            if !pj.is_finite() {
                return Err(SolveError::not_positive_definite(j));
            }
            p[j] = pj;

            if pj == T::ZERO {
                continue;
            }

            let neg_pj = -pj;
            for i in (j + 1)..n {
                p[i] = Arithmetic::mul_add(neg_pj, l[(i, j)], p[i]);
            }
        }
    }

    Ok(())
}

fn solve_upper_conj_trans_vec_downdate<T: KernelScalar>(
    u: MatrixView<'_, T>,
    p: &mut [T],
) -> Result<(), SolveError> {
    let n = p.len();
    if u.layout().row_stride() == 1 {
        for j in 0..n {
            let col = u.column(j)?.as_slice().expect("unit row stride");
            let sum = dot_conj_left_slice(&col[..j], &p[..j]);

            let rhs = p[j] - sum;
            if rhs.real().is_nan() || rhs.imag().is_nan() {
                return Err(SolveError::NonFinite);
            }

            let ujj = col[j].real();
            let pj = KernelScalar::div_fast(rhs, T::from_real(ujj));
            if !pj.is_finite() {
                return Err(SolveError::not_positive_definite(j));
            }
            p[j] = pj;
        }
    } else {
        for j in 0..n {
            let mut sum = T::ZERO;
            for i in 0..j {
                sum = Arithmetic::mul_add(u[(i, j)].conj(), p[i], sum);
            }

            let rhs = p[j] - sum;
            if rhs.real().is_nan() || rhs.imag().is_nan() {
                return Err(SolveError::NonFinite);
            }

            let ujj = u[(j, j)].real();
            let pj = KernelScalar::div_fast(rhs, T::from_real(ujj));
            if !pj.is_finite() {
                return Err(SolveError::not_positive_definite(j));
            }
            p[j] = pj;
        }
    }

    Ok(())
}

fn compute_append_1<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    side: Side,
    cross_row: VectorView<'_, T>,
    diag: T,
    exec: Executor<'_>,
) -> Result<(Vec<T>, T::Real), SolveError> {
    exec.check_cancelled()?;

    let n = factors.nrows();
    if !diag.is_finite() {
        return Err(SolveError::NonFinite);
    }

    for j in 0..n {
        if !cross_row[j].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let diag_root = validate_spd_diag(diag, n + 1, n)?;
    if n == 0 {
        return Ok((Vec::new(), diag_root));
    }

    let mut work = Vec::new();
    crate::owned::reserve(&mut work, n)?;
    for j in 0..n {
        work.push(cross_row[j].conj());
    }

    match side {
        Side::Lower => solve_lower_vec(factors, &mut work)?,
        Side::Upper => solve_upper_conj_trans_vec(factors, &mut work)?,
    }

    let norm_sq = vec_norm_sq(&work);
    let schur = diag.real() - norm_sq;
    if schur.is_nan() {
        return Err(SolveError::NonFinite);
    }
    if schur <= T::Real::ZERO {
        return Err(SolveError::not_positive_definite(n));
    }

    let root = schur.sqrt();
    if !root.is_finite() || root == T::Real::ZERO {
        return Err(SolveError::not_positive_definite(n));
    }

    if side == Side::Lower {
        for v in &mut work {
            *v = v.conj();
        }
    }

    Ok((work, root))
}

fn compute_append_block<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    side: Side,
    cross: MatrixView<'_, T>,
    diag_block: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<(Mat<T>, Mat<T>), SolveError> {
    exec.check_cancelled()?;

    let n = factors.nrows();
    let k = diag_block.nrows();

    for j in 0..n {
        for i in 0..k {
            if !cross[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let mut s = copy_diag_triangle_validated(diag_block, side, n + k, n)?;

    match side {
        Side::Lower => {
            let mut l21 = Mat::<T>::try_from_view(cross)?;
            let req = trsm_scratch_req::<T>(OpSide::Right, k, n, exec)
                .or(herk_scratch_req::<T>(k, n, exec))
                .or(Cholesky::<T>::factor_scratch_req(k, exec));
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;

            trsm(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                factors,
                l21.view_mut(),
                exec,
                stack,
            )?;

            herk(
                Side::Lower,
                HerkTrans::NoTrans,
                l21.view(),
                s.view_mut(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                stack,
            )?;

            Cholesky::factor_in_place(s.view_mut(), Side::Lower, exec, &mut *stack)
                .map_err(|e| e.map_pivot(|i| n + i))?;

            Ok((l21, s))
        }
        Side::Upper => {
            let mut u12 = Mat::<T>::try_from_fn(n, k, |j, i| cross[(i, j)].conj())?;
            let req = trsm_scratch_req::<T>(OpSide::Left, n, k, exec)
                .or(herk_scratch_req::<T>(k, n, exec))
                .or(Cholesky::<T>::factor_scratch_req(k, exec));
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                factors,
                u12.view_mut(),
                exec,
                stack,
            )?;

            herk(
                Side::Upper,
                HerkTrans::ConjTrans,
                u12.view(),
                s.view_mut(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                stack,
            )?;

            Cholesky::factor_in_place(s.view_mut(), Side::Upper, exec, &mut *stack)
                .map_err(|e| e.map_pivot(|i| n + i))?;

            Ok((u12, s))
        }
    }
}

#[inline(always)]
fn apply_upper_update_entry<T: KernelScalar>(u: &mut T, y: &mut T, c: T::Real, s: T) {
    let uv = *u;
    let yv = *y;
    *u = Arithmetic::mul_add(s, yv, uv.scale(c));
    *y = Arithmetic::mul_add(-s.conj(), uv, yv.scale(c));
}

#[inline(always)]
fn apply_upper_downdate_entry<T: KernelScalar>(u: &mut T, y: &mut T, c: T::Real, s: T) {
    let uv = *u;
    let yv = *y;
    *u = Arithmetic::mul_add(-s, yv, uv.scale(c));
    *y = Arithmetic::mul_add(s.conj(), uv, yv.scale(c));
}

#[inline]
fn finish_upper_update_diag<T: KernelScalar>(
    diag_slot: &mut T,
    yj: T,
    c_slot: &mut T::Real,
    s_slot: &mut T,
) -> Result<(T::Real, T), SolveError> {
    if yj == T::ZERO {
        *c_slot = T::Real::ONE;
        *s_slot = T::ZERO;

        return Ok((T::Real::ONE, T::ZERO));
    }

    let ujj = diag_slot.real();
    let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
    let r_real = r.real();
    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    *diag_slot = T::from_real(r_real);
    *c_slot = rot.c;
    *s_slot = rot.s;

    Ok((rot.c, rot.s))
}

#[inline]
fn apply_rot_pair_slice<T: KernelScalar>(a: &mut [T], b: &mut [T], c: T::Real, s_ab: T, s_ba: T) {
    gemmstone_kernels::panel::rot_pair_contiguous(a, b, c, s_ab, s_ba);
}

fn rank1_update_factors_fast<T: KernelScalar>(
    mut factors: MatrixViewMut<'_, T>,
    side: Side,
    w: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = w.len();

    match side {
        Side::Lower => {
            if factors.layout().row_stride() == 1 {
                for k in 0..n {
                    let wk = w[k];
                    if wk == T::ZERO {
                        continue;
                    }

                    let mut col_view = factors.column_mut(k)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");

                    let lkk = col[k].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();
                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    col[k] = T::from_real(r_real);
                    apply_rot_pair_slice(
                        &mut col[(k + 1)..n],
                        &mut w[(k + 1)..n],
                        rot.c,
                        rot.s.conj(),
                        -rot.s,
                    );
                }
            } else {
                for k in 0..n {
                    let wk = w[k];
                    if wk == T::ZERO {
                        continue;
                    }

                    let lkk = factors[(k, k)].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();
                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    factors[(k, k)] = T::from_real(r_real);

                    let c = rot.c;
                    let s = rot.s;
                    let s_conj = s.conj();
                    let neg_s = -s;

                    for i in (k + 1)..n {
                        let lik = factors[(i, k)];
                        let wi = w[i];
                        factors[(i, k)] = Arithmetic::mul_add(s_conj, wi, lik.scale(c));
                        w[i] = Arithmetic::mul_add(neg_s, lik, wi.scale(c));
                    }
                }
            }
        }
        Side::Upper => {
            let (mut cs, stack) =
                stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
            let (mut sn, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            if factors.layout().row_stride() == 1 {
                let mut j0 = 0usize;
                while j0 + 4 <= n {
                    let (_, tail) = factors.reborrow().split_at_columns(j0)?;
                    let (mut m0, tail) = tail.split_at_columns(1)?;
                    let (mut m1, tail) = tail.split_at_columns(1)?;
                    let (mut m2, tail) = tail.split_at_columns(1)?;
                    let (mut m3, _) = tail.split_at_columns(1)?;

                    let mut v0 = m0.column_mut(0)?;
                    let mut v1 = m1.column_mut(0)?;
                    let mut v2 = m2.column_mut(0)?;
                    let mut v3 = m3.column_mut(0)?;

                    let c0 = v0.as_mut_slice().expect("unit row stride");
                    let c1 = v1.as_mut_slice().expect("unit row stride");
                    let c2 = v2.as_mut_slice().expect("unit row stride");
                    let c3 = v3.as_mut_slice().expect("unit row stride");

                    let mut y0 = w[j0].conj();
                    let mut y1 = w[j0 + 1].conj();
                    let mut y2 = w[j0 + 2].conj();
                    let mut y3 = w[j0 + 3].conj();

                    let mut ys = [y0, y1, y2, y3];
                    gemmstone_kernels::panel::rot_upper_cols4_contiguous(
                        &mut c0[..j0],
                        &mut c1[..j0],
                        &mut c2[..j0],
                        &mut c3[..j0],
                        &cs[..j0],
                        &sn[..j0],
                        &mut ys,
                        false,
                        false,
                    );
                    [y0, y1, y2, y3] = ys;

                    let (ck0, sk0) =
                        finish_upper_update_diag(&mut c0[j0], y0, &mut cs[j0], &mut sn[j0])?;
                    apply_upper_update_entry(&mut c1[j0], &mut y1, ck0, sk0);
                    apply_upper_update_entry(&mut c2[j0], &mut y2, ck0, sk0);
                    apply_upper_update_entry(&mut c3[j0], &mut y3, ck0, sk0);

                    let (ck1, sk1) = finish_upper_update_diag(
                        &mut c1[j0 + 1],
                        y1,
                        &mut cs[j0 + 1],
                        &mut sn[j0 + 1],
                    )?;
                    apply_upper_update_entry(&mut c2[j0 + 1], &mut y2, ck1, sk1);
                    apply_upper_update_entry(&mut c3[j0 + 1], &mut y3, ck1, sk1);

                    let (ck2, sk2) = finish_upper_update_diag(
                        &mut c2[j0 + 2],
                        y2,
                        &mut cs[j0 + 2],
                        &mut sn[j0 + 2],
                    )?;
                    apply_upper_update_entry(&mut c3[j0 + 2], &mut y3, ck2, sk2);

                    let _ = finish_upper_update_diag(
                        &mut c3[j0 + 3],
                        y3,
                        &mut cs[j0 + 3],
                        &mut sn[j0 + 3],
                    )?;

                    j0 += 4;
                }

                for j in j0..n {
                    let mut col_view = factors.column_mut(j)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");
                    let mut yj = w[j].conj();

                    for ((ukj_slot, &ck), &sk) in col[..j].iter_mut().zip(&cs[..j]).zip(&sn[..j]) {
                        apply_upper_update_entry(ukj_slot, &mut yj, ck, sk);
                    }

                    let _ = finish_upper_update_diag(&mut col[j], yj, &mut cs[j], &mut sn[j])?;
                }
            } else {
                for j in 0..n {
                    let mut yj = w[j].conj();

                    for k in 0..j {
                        let ck = cs[k];
                        let sk = sn[k];
                        let ukj = factors[(k, j)];
                        factors[(k, j)] = Arithmetic::mul_add(sk, yj, ukj.scale(ck));
                        yj = Arithmetic::mul_add(-sk.conj(), ukj, yj.scale(ck));
                    }

                    if yj == T::ZERO {
                        cs[j] = T::Real::ONE;
                        sn[j] = T::ZERO;
                    } else {
                        let ujj = factors[(j, j)].real();
                        let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
                        let r_real = r.real();
                        if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        factors[(j, j)] = T::from_real(r_real);
                        cs[j] = rot.c;
                        sn[j] = rot.s;
                    }
                }
            }
        }
    }

    Ok(())
}

fn rank1_update_factors_checked<T: KernelScalar>(
    mut factors: MatrixViewMut<'_, T>,
    side: Side,
    w: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = w.len();

    match side {
        Side::Lower => {
            if factors.layout().row_stride() == 1 {
                for k in 0..n {
                    let wk = w[k];
                    if wk == T::ZERO {
                        continue;
                    }

                    let mut col_view = factors.column_mut(k)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");

                    let lkk = col[k].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();
                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    col[k] = T::from_real(r_real);

                    let c = rot.c;
                    let s = rot.s;
                    let s_conj = s.conj();
                    let neg_s = -s;

                    for i in (k + 1)..n {
                        let lik = col[i];
                        let wi = w[i];
                        let new_lik = Arithmetic::mul_add(s_conj, wi, lik.scale(c));
                        let new_wi = Arithmetic::mul_add(neg_s, lik, wi.scale(c));
                        if !new_lik.is_finite() || !new_wi.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        col[i] = new_lik;
                        w[i] = new_wi;
                    }
                }
            } else {
                for k in 0..n {
                    let wk = w[k];
                    if wk == T::ZERO {
                        continue;
                    }

                    let lkk = factors[(k, k)].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();
                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    factors[(k, k)] = T::from_real(r_real);

                    let c = rot.c;
                    let s = rot.s;
                    let s_conj = s.conj();
                    let neg_s = -s;

                    for i in (k + 1)..n {
                        let lik = factors[(i, k)];
                        let wi = w[i];
                        let new_lik = Arithmetic::mul_add(s_conj, wi, lik.scale(c));
                        let new_wi = Arithmetic::mul_add(neg_s, lik, wi.scale(c));
                        if !new_lik.is_finite() || !new_wi.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        factors[(i, k)] = new_lik;
                        w[i] = new_wi;
                    }
                }
            }
        }
        Side::Upper => {
            let (mut cs, stack) =
                stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
            let (mut sn, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            if factors.layout().row_stride() == 1 {
                for j in 0..n {
                    let mut col_view = factors.column_mut(j)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");
                    let mut yj = w[j].conj();

                    for k in 0..j {
                        let sk = sn[k];
                        if sk == T::ZERO {
                            continue;
                        }

                        let ck = cs[k];
                        let ukj = col[k];
                        let new_ukj = Arithmetic::mul_add(sk, yj, ukj.scale(ck));
                        let new_yj = Arithmetic::mul_add(-sk.conj(), ukj, yj.scale(ck));
                        if !new_ukj.is_finite() || !new_yj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        col[k] = new_ukj;
                        yj = new_yj;
                    }

                    if yj == T::ZERO {
                        cs[j] = T::Real::ONE;
                        sn[j] = T::ZERO;
                    } else {
                        let ujj = col[j].real();
                        let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
                        let r_real = r.real();
                        if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        col[j] = T::from_real(r_real);
                        cs[j] = rot.c;
                        sn[j] = rot.s;
                    }
                }
            } else {
                for j in 0..n {
                    let mut yj = w[j].conj();

                    for k in 0..j {
                        let sk = sn[k];
                        if sk == T::ZERO {
                            continue;
                        }

                        let ck = cs[k];
                        let ukj = factors[(k, j)];
                        let new_ukj = Arithmetic::mul_add(sk, yj, ukj.scale(ck));
                        let new_yj = Arithmetic::mul_add(-sk.conj(), ukj, yj.scale(ck));
                        if !new_ukj.is_finite() || !new_yj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        factors[(k, j)] = new_ukj;
                        yj = new_yj;
                    }

                    if yj == T::ZERO {
                        cs[j] = T::Real::ONE;
                        sn[j] = T::ZERO;
                    } else {
                        let ujj = factors[(j, j)].real();
                        let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
                        let r_real = r.real();
                        if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        factors[(j, j)] = T::from_real(r_real);
                        cs[j] = rot.c;
                        sn[j] = rot.s;
                    }
                }
            }
        }
    }

    Ok(())
}

fn downdate_failing_pivot<T: KernelScalar>(p: &[T]) -> usize {
    let mut partial = T::Real::ZERO;
    for (k, &pk) in p.iter().enumerate() {
        partial += pk.abs_sq();
        if !partial.is_finite() || partial >= T::Real::ONE {
            return k;
        }
    }

    p.len().saturating_sub(1)
}

fn build_downdate_rotations<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    p: &[T],
    rho_sq: T::Real,
    min_diag: T::Real,
    cs: &mut [T::Real],
    sn: &mut [T],
) -> Result<(), usize> {
    let n = p.len();
    let mut alpha_next = rho_sq.sqrt();
    if !alpha_next.is_finite() || alpha_next == T::Real::ZERO {
        return Err(downdate_failing_pivot(p));
    }

    for k in (0..n).rev() {
        let pk_abs = p[k].abs();
        let alpha_cur = alpha_next.hypot(pk_abs);
        if !alpha_cur.is_finite() || alpha_cur == T::Real::ZERO {
            return Err(k);
        }

        let ck = KernelScalar::div_fast(alpha_next, alpha_cur);
        let sk = KernelScalar::div_fast(p[k], T::from_real(alpha_cur));
        if !ck.is_finite() || !sk.is_finite() {
            return Err(k);
        }

        cs[k] = ck;
        sn[k] = sk;
        alpha_next = alpha_cur;
    }

    for (k, &ck) in cs.iter().enumerate() {
        let new_diag = ck * factors[(k, k)].real();
        if !new_diag.is_finite() || new_diag <= T::Real::ZERO || new_diag < min_diag {
            return Err(k);
        }
    }

    Ok(())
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

/// Rank-revealing complete-pivoting Cholesky factorization (`DPSTRF` / `ZPSTRF`) for real
/// symmetric or complex Hermitian positive semi-definite (`PSD`) matrices:
///
/// `Pᵀ A P = L Lᴴ`, where `L` is `n × rank` lower-trapezoidal with positive diagonals.
///
/// Use [`Self::factor_unpermuted`] to obtain `G = P L` (`n × rank`) satisfying `G Gᴴ ≈ A`
/// directly in original coordinates (for example, low-rank covariance square roots).
#[derive(Clone, Debug)]
pub struct PivotedCholesky<T: KernelScalar> {
    n: usize,
    rank: usize,
    /// `perm[k]` is the original row/column index selected at pivot step `k`.
    perm: Vec<usize>,
    /// `n × rank` lower-trapezoidal factor in pivoted order (`L Lᴴ ≈ Pᵀ A P`).
    l_pivoted: Mat<T>,
}

impl<T: KernelScalar> PivotedCholesky<T> {
    /// Compute the rank-revealing pivoted Cholesky factorization reading only `side`, using the
    /// standard LAPACK stopping tolerance `n * EPSILON * max_i A_{ii}`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, has a non-real diagonal entry,
    /// or is strongly indefinite.
    pub fn new(mat: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        Self::factor_with_tolerance(mat, side, None, Executor::Seq)
    }

    /// Compute the rank-revealing pivoted Cholesky factorization with an explicit optional
    /// absolute stopping tolerance `tol` (`None` uses `n * EPSILON * max_i A_{ii}`).
    ///
    /// Rejects non-square matrices, non-finite entries, non-real diagonal entries, and strongly
    /// indefinite matrices (where remaining diagonal Schur pivots fall strictly below
    /// `-max(tol, 64 * n * EPSILON * max_|A|)`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, `tol` is negative or non-finite, `mat`
    /// contains non-finite values or non-real diagonal entries, the matrix is strongly indefinite,
    /// or execution is cancelled.
    pub fn factor_with_tolerance(
        mat: MatrixView<'_, T>,
        side: Side,
        tol: Option<T::Real>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        if let Some(t) = tol
            && (!t.is_finite() || t < T::Real::ZERO)
        {
            return Err(SolveError::InvalidOption {
                name: "tol",
                requirement: "finite and nonnegative",
            });
        }
        let n = mat.nrows();
        if n == 0 {
            return Ok(Self {
                n: 0,
                rank: 0,
                perm: Vec::new(),
                l_pivoted: Mat::zeros(0, 0),
            });
        }

        // Mirror selected triangle into full Hermitian working buffer and validate finiteness +
        // real diagonal.
        let mut work = Mat::<T>::zeros(n, n);
        let mut max_abs = T::Real::ZERO;
        let mut max_diag = T::Real::ZERO;
        let mut diag = vec![T::Real::ZERO; n];
        match side {
            Side::Lower => {
                for i in 0..n {
                    for j in 0..=i {
                        let v = mat[(i, j)];
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        let a = v.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                        if i == j {
                            if v.imag() != T::Real::ZERO {
                                return Err(SolveError::NotHermitian);
                            }
                            let d = v.real();
                            diag[i] = d;
                            if d > max_diag {
                                max_diag = d;
                            }
                            work[(i, i)] = T::from_real(d);
                        } else {
                            work[(i, j)] = v;
                            work[(j, i)] = v.conj();
                        }
                    }
                }
            }
            Side::Upper => {
                for i in 0..n {
                    for j in i..n {
                        let v = mat[(i, j)];
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        let a = v.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                        if i == j {
                            if v.imag() != T::Real::ZERO {
                                return Err(SolveError::NotHermitian);
                            }
                            let d = v.real();
                            diag[i] = d;
                            if d > max_diag {
                                max_diag = d;
                            }
                            work[(i, i)] = T::from_real(d);
                        } else {
                            work[(i, j)] = v;
                            work[(j, i)] = v.conj();
                        }
                    }
                }
            }
        }

        let n_real = T::Real::from_usize(n).unwrap_or(T::Real::from_f64(n as f64));
        let stop_tol = match tol {
            Some(t) => t,
            None => n_real * T::Real::EPSILON * max_diag,
        };
        let neg_guard =
            (T::Real::from_f64(64.0) * n_real * T::Real::EPSILON * max_abs).max(stop_tol);

        let mut perm: Vec<usize> = (0..n).collect();
        let mut rank = 0usize;

        for k in 0..n {
            exec.check_cancelled()?;
            // Select maximum diagonal pivot among remaining rows/columns `k..n`.
            let mut best = k;
            let mut best_val = diag[k];
            for (i, &d) in diag.iter().enumerate().skip(k + 1) {
                if d > best_val {
                    best_val = d;
                    best = i;
                }
            }

            if !best_val.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if best_val <= T::Real::ZERO || best_val <= stop_tol {
                for (i, &d) in diag.iter().enumerate().skip(k) {
                    if d < -neg_guard {
                        return Err(SolveError::not_positive_definite(perm[i]));
                    }
                }
                break;
            }

            if best != k {
                perm.swap(k, best);
                diag.swap(k, best);
                // Swap rows `k` and `best` of already-computed L columns `0..k`.
                for c in 0..k {
                    let tmp = work[(k, c)];
                    work[(k, c)] = work[(best, c)];
                    work[(best, c)] = tmp;
                }
                // Symmetrically permute trailing `(k..n) × (k..n)` submatrix `P A Pᵀ`.
                for c in k..n {
                    let tmp = work[(k, c)];
                    work[(k, c)] = work[(best, c)];
                    work[(best, c)] = tmp;
                }
                for r in k..n {
                    let tmp = work[(r, k)];
                    work[(r, k)] = work[(r, best)];
                    work[(r, best)] = tmp;
                }
            }

            let l_kk = best_val.sqrt();
            if !l_kk.is_finite() || l_kk == T::Real::ZERO {
                return Err(SolveError::OutOfRange);
            }
            work[(k, k)] = T::from_real(l_kk);

            let inv_lkk = T::from_real(l_kk);
            for i in (k + 1)..n {
                let l_ik = crate::equilibrate::div_entry_field(work[(i, k)], inv_lkk)?;
                work[(i, k)] = l_ik;
            }

            // Right-looking Hermitian Schur complement update on trailing `(k+1..n) × (k+1..n)`.
            for i in (k + 1)..n {
                let l_ik = work[(i, k)];
                for j in (k + 1)..=i {
                    let l_jk_conj = work[(j, k)].conj();
                    let updated = work[(i, j)] - l_ik * l_jk_conj;
                    if !updated.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    if i == j {
                        let d_new = updated.real();
                        work[(i, i)] = T::from_real(d_new);
                        diag[i] = d_new;
                    } else {
                        work[(i, j)] = updated;
                        work[(j, i)] = updated.conj();
                    }
                }
            }

            rank = k + 1;
        }

        let mut l_pivoted = Mat::<T>::zeros(n, rank);
        for j in 0..rank {
            for i in j..n {
                l_pivoted[(i, j)] = work[(i, j)];
            }
        }

        Ok(Self {
            n,
            rank,
            perm,
            l_pivoted,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Numerical rank revealed by complete diagonal pivoting (`0 <= rank <= n`).
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Pivot permutation (`perm[k]` is the original row/column placed at pivot position `k`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Lower-trapezoidal factor `L` (`n × rank`) in pivoted order (`L Lᴴ ≈ Pᵀ A P`).
    #[inline]
    pub fn l_pivoted(&self) -> MatrixView<'_, T> {
        self.l_pivoted.view()
    }

    /// Unpermuted square-root factor `G = P L` (`n × rank`) satisfying `G Gᴴ ≈ A` in original
    /// row/column coordinates.
    pub fn factor_unpermuted(&self) -> Mat<T> {
        let mut g = Mat::<T>::zeros(self.n, self.rank);
        for (piv_r, &orig_r) in self.perm.iter().enumerate() {
            for c in 0..self.rank {
                g[(orig_r, c)] = self.l_pivoted[(piv_r, c)];
            }
        }
        g
    }

    /// Reconstruct the rank-`r` PSD approximation `A_r = G Gᴴ = P L Lᴴ Pᵀ`.
    pub fn reconstruct(&self) -> Mat<T> {
        let g = self.factor_unpermuted();
        let mut out = Mat::<T>::zeros(self.n, self.n);
        for i in 0..self.n {
            for j in 0..=i {
                let mut sum = T::ZERO;
                for k in 0..self.rank {
                    sum = gemmstone_core::Arithmetic::mul_add(g[(i, k)], g[(j, k)].conj(), sum);
                }
                if i == j {
                    out[(i, i)] = T::from_real(sum.real());
                } else {
                    out[(i, j)] = sum;
                    out[(j, i)] = sum.conj();
                }
            }
        }
        out
    }
}
