//! Unblocked and blocked Cholesky factorization (`L Lᴴ` / `Uᴴ U`) for real SPD and complex HPD matrices.
//!
//! Explicitly requires [`Side`] (`Lower` or `Upper`) and never infers positive definiteness from storage.
use crate::col::Col;
use crate::{Mat, Side, SolveError};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, MatrixView, MatrixViewMut, MemStack,
    Scaled, ScaledSum, StackReq, VectorView, VectorViewMut, Zero,
};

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
        self.factors.nrows()
    }

    /// The selected triangle stores the factor. The opposite triangle is unused.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        self.factors.view()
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
        solve_with_cholesky_in_place(self.factors.view(), self.side, rhs, exec, stack)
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
