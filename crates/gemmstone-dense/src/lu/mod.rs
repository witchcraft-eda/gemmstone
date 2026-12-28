//! Unblocked and blocked partial-pivoting LU factorization with optional equilibration.
//!
//! `Lu<T>` does **not** clone the original matrix; equilibration, iterative refinement,
//! and backward-error checks are explicit, composable operations.

mod factor;
mod solve;

pub use solve::solve_with_factors_in_place;

use crate::col::Col;
use crate::equilibrate::Equilibration;
use crate::error::{ConjTrans, OpSide, SolveError};
use crate::mat::Mat;
use crate::trsm::trsm_scratch_req;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Arithmetic, DirectWorkspace, ExecContext, Executor, KernelScalar, LANE_ALIGN, MatrixView,
    MatrixViewMut, MemStack, One, Scaled, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_kernels::gemm_scratch_req;

pub(super) const LU_BLOCK: usize = 64;

/// Options for dense partial-pivoting LU. Defaults to damped Ruiz equilibration
/// and an automatic pivot tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LuOptions<R> {
    equilibrate: bool,
    pivot_tol: Option<R>,
}

impl<R> Default for LuOptions<R> {
    fn default() -> Self {
        Self {
            equilibrate: true,
            pivot_tol: None,
        }
    }
}

impl<R> LuOptions<R> {
    /// Scale rows and columns before pivoting. Disable for already scaled inputs.
    pub fn equilibrate(mut self, enabled: bool) -> Self {
        self.equilibrate = enabled;
        self
    }

    /// Set a finite, nonnegative tolerance. Zero rejects only exact zero pivots,
    /// matching LAPACK GETRF. Invalid values return an error during factorization.
    pub fn pivot_tolerance(mut self, tolerance: R) -> Self {
        self.pivot_tol = Some(tolerance);
        self
    }
}

/// Partial-pivoting LU factorization `P * D_r^{-1} * A * D_c^{-1} = L * U`
/// (with `D_r = D_c = I` when un-equilibrated).
///
/// Reuse storage through [`LuWorkspace`].
#[derive(Clone, Debug)]
pub struct Lu<T: KernelScalar> {
    factors: Mat<T>,
    /// `row_perm[i]` is the original row index residing at row `i` of `factors`.
    row_perm: Vec<usize>,
    /// Cached safe reciprocals `1 / U[j, j]` (`T::ZERO` when out of normal range).
    u_inv_diag: Vec<T>,
    equilibration_buf: Equilibration<T::Real>,
    is_equilibrated: bool,
}

impl<T: KernelScalar> Lu<T> {
    /// Construct an empty [`Lu<T>`] workspace ready for [`LuWorkspace::factor`] with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            factors: Mat::empty(),
            row_perm: Vec::new(),
            u_inv_diag: Vec::new(),
            equilibration_buf: Equilibration::empty(),
            is_equilibrated: false,
        }
    }
}

impl<T: KernelScalar> Lu<T> {
    /// Scratch memory required for rectangular [`Lu::factor_with_scratch`], [`LuWorkspace::factor`],
    /// [`LuWorkspace::factor_with`], or [`Lu::factor_in_place`] on an `m × n` matrix.
    pub fn factor_rect_scratch_req(m: usize, n: usize, exec: Executor<'_>) -> StackReq {
        let k = m.min(n);

        if k == 0 || n <= LU_BLOCK {
            return StackReq::EMPTY;
        }

        let nb = LU_BLOCK.min(k);
        let rem_rows = m - nb;
        let rem_cols = n - nb;
        let pivots_req = StackReq::new::<usize>(nb);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, nb, rem_cols, exec);
        let gemm_req = if rem_rows > 0 {
            gemm_scratch_req::<T>(rem_rows, nb, rem_cols, exec)
        } else {
            StackReq::EMPTY
        };

        pivots_req.and(trsm_req.or(gemm_req))
    }

    /// Scratch memory required for square [`Lu::factor_with_scratch`], [`LuWorkspace::factor`],
    /// [`LuWorkspace::factor_with`], or [`Lu::factor_in_place`].
    pub fn factor_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        Self::factor_rect_scratch_req(n, n, exec)
    }

    /// Scratch memory required for [`Lu::solve_in_place`] with dimension `n` and `nrhs`
    /// right-hand side columns before a factor has been constructed.
    pub fn solve_scratch_req_for(n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let total = n.saturating_mul(nrhs);
        let orig_req = StackReq::new_aligned::<T>(total, LANE_ALIGN);
        let work_req = StackReq::new_aligned::<T>(total, LANE_ALIGN);
        let col_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let trsm_batch = trsm_scratch_req::<T>(OpSide::Left, n, nrhs, exec);
        let trsm_col = trsm_scratch_req::<T>(OpSide::Left, n, 1, exec);

        orig_req.and(work_req.and(trsm_batch).or(col_req.and(trsm_col)))
    }

    /// Scratch memory required for solving `nrhs` right-hand side columns with this factor.
    #[inline]
    pub fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req_for(self.nrows(), nrhs, exec)
    }

    /// Compute an owned partial-pivoting LU factor for an `m × n` matrix with a named scaling and
    /// pivot policy.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-finite or rank-deficient/singular at one of the
    /// `min(m, n)` pivot steps, `options.pivot_tol` is invalid, or allocation fails.
    pub fn factor_with(
        mat: MatrixView<'_, T>,
        options: LuOptions<T::Real>,
    ) -> Result<Self, SolveError> {
        Self::factor_with_scratch(mat, options, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Factor an `m × n` matrix with an explicit executor and fixed or growable scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-finite or singular at one of the `min(m, n)` pivot
    /// steps, `options.pivot_tol` is invalid, scratch is insufficient, allocation fails, or
    /// execution is cancelled.
    pub fn factor_with_scratch<'s>(
        mat: MatrixView<'_, T>,
        options: LuOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        let mut lu = Self::empty();
        lu.update(mat, options, exec, scratch)?;

        Ok(lu)
    }

    /// Factor `mat` (`m × n`) after applying a caller-supplied pre-[`Equilibration`] `(D_r, D_c)`
    /// (`P D_r^{-1} A D_c^{-1} = L U`), skipping Ruiz equilibration scans when domain/unit scales
    /// are already known.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-finite or singular at one of the `min(m, n)` pivot
    /// steps, `pivot_tol` or `equilibration` is invalid, scratch is insufficient, allocation
    /// fails, or execution is cancelled.
    pub fn factor_with_equilibration<'s>(
        mat: MatrixView<'_, T>,
        equilibration: &Equilibration<T::Real>,
        pivot_tol: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        let mut lu = Self::empty();
        lu.update_with_equilibration(mat, equilibration, pivot_tol, exec, scratch)?;

        Ok(lu)
    }

    fn update_with_equilibration<'s>(
        &mut self,
        mat: MatrixView<'_, T>,
        equilibration: &Equilibration<T::Real>,
        pivot_tol: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if pivot_tol.is_some_and(|tol| !tol.is_finite() || tol < T::Real::ZERO) {
            return Err(SolveError::InvalidOption {
                name: "pivot_tol",
                requirement: "finite and nonnegative",
            });
        }

        let (m, n) = mat.shape();
        let k = m.min(n);
        equilibration.validate(m, n)?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Lu::<T>::factor_rect_scratch_req(m, n, exec))?;

        self.factors.try_resize_and_copy_from(mat)?;
        crate::owned::reserve(&mut self.row_perm, m)?;
        self.row_perm.clear();
        self.row_perm.resize(m, 0);
        crate::owned::reserve(&mut self.u_inv_diag, k)?;
        self.u_inv_diag.clear();
        self.u_inv_diag.resize(k, T::ZERO);

        equilibration.apply_to_matrix(self.factors.view_mut())?;
        self.equilibration_buf
            .row_scales
            .clone_from(&equilibration.row_scales);
        self.equilibration_buf
            .col_scales
            .clone_from(&equilibration.col_scales);
        self.is_equilibrated = true;

        factor::factor_in_place_inner(
            self.factors.view_mut(),
            &mut self.row_perm,
            Some(&mut self.u_inv_diag),
            true,
            pivot_tol,
            exec,
            stack,
        )
    }

    fn update<'s>(
        &mut self,
        mat: MatrixView<'_, T>,
        options: LuOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        let LuOptions {
            equilibrate,
            pivot_tol,
        } = options;
        exec.check_cancelled()?;

        if pivot_tol.is_some_and(|tol| !tol.is_finite() || tol < T::Real::ZERO) {
            return Err(SolveError::InvalidOption {
                name: "pivot_tol",
                requirement: "finite and nonnegative",
            });
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Lu::<T>::factor_rect_scratch_req(
            mat.nrows(),
            mat.ncols(),
            exec,
        ))?;

        self.factor_with_pivot_tol_into(mat, equilibrate, pivot_tol, exec, stack)
    }

    /// Factorize `mat` (`m × n`) into `self` with an optional explicit singularity pivot tolerance,
    /// reusing all internal buffers with **zero heap allocations** on warm calls.
    pub(crate) fn factor_with_pivot_tol_into(
        &mut self,
        mat: MatrixView<'_, T>,
        equilibrate: bool,
        pivot_tol: Option<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (m, n) = mat.shape();
        let k = m.min(n);

        self.factors.try_resize_and_copy_from(mat)?;
        crate::owned::reserve(&mut self.row_perm, m)?;
        self.row_perm.clear();
        self.row_perm.resize(m, 0);
        crate::owned::reserve(&mut self.u_inv_diag, k)?;
        self.u_inv_diag.clear();
        self.u_inv_diag.resize(k, T::ZERO);

        if equilibrate {
            match self
                .equilibration_buf
                .compute_and_apply_reuse(self.factors.view_mut())
            {
                Ok(()) => {}
                Err(SolveError::Numeric(gemmstone_core::NumericError::Singular { .. }))
                    if m != n =>
                {
                    factor::equilibrate_rect_nonzero_lines(
                        self.factors.view_mut(),
                        &mut self.equilibration_buf.row_scales,
                        &mut self.equilibration_buf.col_scales,
                    )?;
                }
                Err(e) => return Err(e),
            }

            self.is_equilibrated = true;
        } else {
            self.is_equilibrated = false;
        }

        factor::factor_in_place_inner(
            self.factors.view_mut(),
            &mut self.row_perm,
            Some(&mut self.u_inv_diag),
            equilibrate,
            pivot_tol,
            exec,
            stack,
        )?;

        Ok(())
    }

    /// Populate an unequilibrated square `n × n` LU factorization via a custom in-crate routine
    /// (such as low-precision `FP16`/`BF16` blocked LU), reusing internal buffers and finalizing
    /// cached diagonal reciprocals `1 / U[j, j]`.
    #[cfg(feature = "mixed-lu")]
    pub(crate) fn factor_custom_into<F>(&mut self, n: usize, factor_fn: F) -> Result<(), SolveError>
    where
        F: FnOnce(MatrixViewMut<'_, T>, &mut [usize]) -> Result<(), SolveError>,
    {
        self.factors.try_resize_zeros(n, n)?;
        crate::owned::reserve(&mut self.row_perm, n)?;
        self.row_perm.clear();
        self.row_perm.resize(n, 0);

        for (i, slot) in self.row_perm.iter_mut().enumerate() {
            *slot = i;
        }

        crate::owned::reserve(&mut self.u_inv_diag, n)?;
        self.u_inv_diag.clear();
        self.u_inv_diag.resize(n, T::ZERO);
        self.is_equilibrated = false;

        factor_fn(self.factors.view_mut(), &mut self.row_perm)?;

        for j in 0..n {
            let diag = self.factors[(j, j)];

            if !diag.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if diag == T::ZERO {
                return Err(SolveError::singular(j));
            }

            let inv = KernelScalar::div_fast(T::ONE, diag);
            self.u_inv_diag[j] = factor::safe_inv_diag_from(diag, inv);
        }

        Ok(())
    }

    /// Factorize `mat` (`m × n`) in place directly on a caller-owned strided view with **zero heap
    /// allocations**.
    ///
    /// Writes `L` (`m × min(m, n)`, unit diagonal implicit) below the diagonal and `U`
    /// (`min(m, n) × n`) on and above the diagonal, and writes the row permutation into `row_perm`
    /// (`row_perm.len() == mat.nrows()`). Fixed scratch can be empty, in which case the unblocked
    /// algorithm runs.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `row_perm.len() != mat.nrows()`, `mat` is non-finite or singular
    /// at one of the `min(m, n)` pivot steps, growable scratch allocation fails, or execution is
    /// cancelled.
    pub fn factor_in_place<'s>(
        mat: MatrixViewMut<'_, T>,
        row_perm: &mut [usize],
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (m, n) = mat.shape();

        if row_perm.len() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, 1),
                actual: (row_perm.len(), 1),
            });
        }

        let mut scratch = scratch.into();
        let req = match scratch {
            gemmstone_core::Scratch::Fixed(_) => StackReq::EMPTY,
            gemmstone_core::Scratch::Growable(_) => Self::factor_rect_scratch_req(m, n, exec),
        };
        let stack = scratch.try_as_stack(req)?;

        factor::factor_in_place_inner(mat, row_perm, None, false, None, exec, stack)
    }

    #[inline]
    fn check_square(&self) -> Result<(), SolveError> {
        if self.nrows() != self.ncols() {
            return Err(SolveError::NonSquare);
        }

        Ok(())
    }

    /// Number of rows in the factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.factors.nrows()
    }

    /// Number of columns in the factored matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.factors.ncols()
    }

    /// Dimensions `(nrows, ncols)` of the factored matrix.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        self.factors.shape()
    }

    /// Packed factors with `U` (`min(m, n) × n`) on and above the diagonal and `L`
    /// (`m × min(m, n)`) below it. The unit diagonal of `L` is implicit.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        self.factors.view()
    }

    /// Original row index (`0..m`) residing at each row of the packed factors.
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Row and column divisors, or `None` if equilibration was disabled or the factors are invalid.
    #[inline]
    pub fn equilibration(&self) -> Option<&Equilibration<T::Real>> {
        (self.is_equilibrated).then_some(&self.equilibration_buf)
    }

    /// Solve `op(A) * X = B` in place inside `rhs` (single or multi-RHS) with **zero heap allocations**.
    ///
    /// Automatically retries per-column with a normalized RHS if unscaled equilibration or
    /// triangular substitution overflows/underflows (`OutOfRange`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if the factor is non-square ([`SolveError::NonSquare`]),
    /// `rhs.nrows() != self.nrows()`, scratch is insufficient, `rhs` or the solution is non-finite
    /// or out of range, or execution is cancelled.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.check_square()?;
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;
        let lu = solve::LuFactors {
            factors: self.factors.view(),
            row_perm: &self.row_perm,
            equilibration: self.equilibration(),
            u_inv_diag: Some(&self.u_inv_diag),
        };

        solve::solve_validated(lu, rhs, trans, exec, stack)
    }

    /// Convenience single-vector solve `op(A) * x = b` in place with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_in_place(rhs.into_matrix(), trans, exec, scratch)
    }

    /// Factorize `mat` (`m × n`) with damped Ruiz equilibration (`equilibrate = true`) and
    /// internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-finite or singular at one of the `min(m, n)` pivot
    /// steps, or if allocation fails.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::factor_with(mat, LuOptions::default())
    }

    /// Solve `A * X = rhs` and return the owned `n × nrhs` solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the factor is non-square ([`SolveError::NonSquare`]), `rhs` has
    /// mismatched rows, allocation fails, or the solve encounters non-finite or out-of-range
    /// values.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        self.check_square()?;
        crate::owned::solve(self, rhs)
    }

    /// Solve `op(A) * X = rhs` and return the owned `n × nrhs` solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the factor is non-square ([`SolveError::NonSquare`]), `rhs` has
    /// mismatched rows, allocation fails, or the solve encounters non-finite or out-of-range
    /// values.
    pub fn solve_trans(
        &self,
        mode: ConjTrans,
        rhs: MatrixView<'_, T>,
    ) -> Result<Mat<T>, SolveError> {
        self.check_square()?;
        crate::owned::solve_trans(self, mode, rhs)
    }

    /// Solve `A * x = rhs` and return the owned length-`n` solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the factor is non-square ([`SolveError::NonSquare`]), `rhs` has
    /// mismatched length, allocation fails, or the solve encounters non-finite or out-of-range
    /// values.
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        self.check_square()?;
        crate::owned::solve_vec(self, rhs)
    }

    /// Solve `op(A) * x = rhs` and return the owned length-`n` solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the factor is non-square ([`SolveError::NonSquare`]), `rhs` has
    /// mismatched length, allocation fails, or the solve encounters non-finite or out-of-range
    /// values.
    pub fn solve_vec_trans(
        &self,
        mode: ConjTrans,
        rhs: VectorView<'_, T>,
    ) -> Result<Col<T>, SolveError> {
        self.check_square()?;
        crate::owned::solve_vec_trans(self, mode, rhs)
    }

    /// Compute `det(A)` from the square LU factors, row permutation parity, and optional Ruiz
    /// equilibration scales using extended-range [`Scaled`] products so intermediate factors
    /// do not prematurely overflow or underflow.
    ///
    /// # Panics
    /// Panics if `self.nrows() != self.ncols()`.
    pub fn determinant(&self) -> T {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "determinant requires a square LU factorization"
        );

        let n = self.nrows();

        if n == 0 {
            return T::ONE;
        }

        let odd_swaps = permutation_is_odd(&self.row_perm);
        let mut phase = if odd_swaps { -T::ONE } else { T::ONE };
        let mut mag = Scaled::new(T::Real::ONE);
        let eq = self.equilibration();

        for i in 0..n {
            let u_ii = self.factors[(i, i)];

            if !u_ii.is_finite() {
                return u_ii;
            }

            let u_abs = u_ii.abs();

            if u_abs == T::Real::ZERO {
                return T::ZERO;
            }

            mag = mag.product(Scaled::new(u_abs));
            phase =
                KernelScalar::mul_fast(phase, KernelScalar::div_fast(u_ii, T::from_real(u_abs)));

            if (i & 15) == 15 {
                let pa = phase.abs();

                if pa > T::Real::ZERO {
                    phase = KernelScalar::div_fast(phase, T::from_real(pa));
                }
            }

            if let Some(scales) = eq {
                mag = mag
                    .product(Scaled::new(scales.row_scales[i]))
                    .product(Scaled::new(scales.col_scales[i]));
            }
        }

        let re = Scaled::new(phase.real()).product(mag).rounded();
        let im = Scaled::new(phase.imag()).product(mag).rounded();

        T::from_real_imag(re, im)
    }

    /// Scratch memory required for [`Self::inverse_into`].
    #[inline]
    pub fn inverse_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.solve_scratch_req(self.nrows(), exec)
    }

    /// Compute the explicit matrix inverse `A^{-1}` by solving `A X = I`, allocating the result
    /// and transient scratch internally on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if the factor is non-square ([`SolveError::NonSquare`]), allocation
    /// fails, or solving `A X = I` fails (for example, on overflow or non-finite values).
    pub fn inverse(&self) -> Result<Mat<T>, SolveError> {
        self.check_square()?;

        let n = self.nrows();
        let mut inv = Mat::<T>::try_identity(n)?;
        self.inverse_into(inv.view_mut(), Executor::Seq, &mut crate::owned::scratch())?;

        Ok(inv)
    }

    /// Write the explicit matrix inverse `A^{-1}` into `out` (`n × n`) with checked scratch and
    /// **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the factor is non-square ([`SolveError::NonSquare`]),
    /// `out.shape() != (n, n)`, scratch is insufficient, execution is cancelled, or solving
    /// `A X = I` fails.
    pub fn inverse_into<'s>(
        &self,
        mut out: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.check_square()?;

        let n = self.nrows();

        if out.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: out.shape(),
            });
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.inverse_scratch_req(exec))?;

        for i in 0..n {
            for j in 0..n {
                out[(i, j)] = if i == j { T::ONE } else { T::ZERO };
            }
        }

        self.solve_in_place(out, ConjTrans::NoTrans, exec, stack)
    }
}

fn permutation_is_odd(perm: &[usize]) -> bool {
    let n = perm.len();

    if n <= 1 {
        return false;
    }

    let mut cycles = 0usize;

    if n <= 128 {
        let mut visited = 0u128;

        for start in 0..n {
            if (visited & (1u128 << start)) == 0 {
                cycles += 1;
                let mut cur = start;

                while (visited & (1u128 << cur)) == 0 {
                    visited |= 1u128 << cur;
                    cur = perm[cur];
                }
            }
        }
    } else {
        let mut visited = vec![false; n];

        for start in 0..n {
            if !visited[start] {
                cycles += 1;
                let mut cur = start;

                while !visited[cur] {
                    visited[cur] = true;
                    cur = perm[cur];
                }
            }
        }
    }

    !(n - cycles).is_multiple_of(2)
}

/// One-shot square solves for owned matrices. Import this trait to use `a.solve(&b)`.
pub trait DenseSolve<T: KernelScalar> {
    /// Solve with partial-pivoting LU.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the matrix is non-square, non-finite, or singular, `rhs` length
    /// mismatches, allocation fails, or solving overflows.
    fn solve(&self, rhs: &Col<T>) -> Result<Col<T>, SolveError>;
}

impl<T: KernelScalar> DenseSolve<T> for Mat<T> {
    /// Solve a square system by partial-pivoting LU. For repeated solves,
    /// factor once with [`Lu::new`] and reuse [`Lu::solve_vec`].
    fn solve(&self, rhs: &Col<T>) -> Result<Col<T>, SolveError> {
        if self.nrows() != self.ncols() {
            return Err(SolveError::NonSquare);
        }

        Lu::new(self.view())?.solve_vec(rhs.view())
    }
}

/// Reusable factor storage for [`Lu`]. Only a successful update yields a factor.
///
/// Pair with a shared [`gemmstone_core::SolveWorkspace`] for multi-solver scratch reuse, or call
/// [`DirectWorkspace::into_solver`] for single-object factor-and-solve ergonomics.
pub struct LuWorkspace<T: KernelScalar> {
    lu: Lu<T>,
    valid: bool,
}

/// A factor borrowed until the next mutable use of the workspace.
pub type LuRef<'a, T> = &'a Lu<T>;

impl<T: KernelScalar> Default for LuWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> LuWorkspace<T> {
    /// Create empty factor storage with **zero heap allocations**.
    pub const fn new() -> Self {
        Self {
            lu: Lu::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<LuRef<'_, T>> {
        self.valid.then_some(&self.lu)
    }

    /// Factor `mat` (`m × n`) with [`LuOptions::default()`] using `ctx` (`&mut SolveWorkspace`,
    /// `&mut MemBuffer`, `&mut MemStack`, or `(Executor, scratch)`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-finite or singular at one of the `min(m, n)` pivot
    /// steps, scratch is insufficient, allocation fails, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<LuRef<'_, T>, SolveError> {
        self.factor_with(mat, LuOptions::default(), ctx)
    }

    /// Factor `mat` (`m × n`) with custom [`LuOptions`] using `ctx`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-finite or singular at one of the `min(m, n)` pivot
    /// steps, `options.pivot_tol` is invalid, scratch is insufficient, allocation fails, or
    /// execution is cancelled.
    pub fn factor_with<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        options: LuOptions<T::Real>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<LuRef<'_, T>, SolveError> {
        let ExecContext { exec, scratch } = ctx.into();
        self.valid = false;
        self.lu.update(mat, options, exec, scratch)?;
        self.valid = true;

        Ok(&self.lu)
    }

    /// Factor `mat` (`m × n`) after applying a caller-supplied pre-[`Equilibration`] `(D_r, D_c)`
    /// using `ctx`, retaining workspace storage across repeated factorizations.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-finite or singular at one of the `min(m, n)` pivot
    /// steps, `pivot_tol` or `equilibration` is invalid, scratch is insufficient, allocation
    /// fails, or execution is cancelled.
    pub fn factor_with_equilibration<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        equilibration: &Equilibration<T::Real>,
        pivot_tol: Option<T::Real>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<LuRef<'_, T>, SolveError> {
        let ExecContext { exec, scratch } = ctx.into();
        self.valid = false;
        self.lu
            .update_with_equilibration(mat, equilibration, pivot_tol, exec, scratch)?;
        self.valid = true;

        Ok(&self.lu)
    }
}

impl<T: KernelScalar> DirectWorkspace for LuWorkspace<T> {
    type Scalar = T;
    type Input<'a> = MatrixView<'a, T>;
    type Factor = Lu<T>;

    fn factor_with_context(
        &mut self,
        input: MatrixView<'_, T>,
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(input, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

impl<T: KernelScalar> gemmstone_core::Factorization<T> for Lu<T> {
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
        self.check_square()?;

        if rhs.nrows() != self.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows(), rhs.ncols()),
                actual: rhs.shape(),
            });
        }

        let stack = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;
        self.solve_in_place(rhs, mode, exec, stack)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_with_factors_validates_row_perm_even_for_zero_rhs_columns() {
        let factors = Mat::identity(3);
        let mut empty_rhs = Mat::<f64>::zeros(3, 0);

        // Out-of-bounds permutation index must be rejected even when `nrhs == 0`.
        let err_oob = solve_with_factors_in_place(
            factors.view(),
            &[0, 1, 5],
            None,
            empty_rhs.view_mut(),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap_err();
        assert_eq!(err_oob, SolveError::InvalidFactorization);

        // Duplicate permutation index must be rejected even when `nrhs == 0`.
        let err_dup = solve_with_factors_in_place(
            factors.view(),
            &[0, 1, 1],
            None,
            empty_rhs.view_mut(),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap_err();
        assert_eq!(err_dup, SolveError::InvalidFactorization);

        // Valid permutation succeeds with zero scratch when `nrhs == 0`.
        solve_with_factors_in_place(
            factors.view(),
            &[2, 0, 1],
            None,
            empty_rhs.view_mut(),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    }
}
