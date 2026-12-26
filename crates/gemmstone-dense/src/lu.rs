//! Unblocked and blocked partial-pivoting LU factorization with optional equilibration.
//!
//! `Lu<T>` does **not** clone the original matrix; equilibration, iterative refinement,
//! and backward-error checks are explicit, composable operations.
use crate::col::Col;
use crate::equilibrate::{
    Equilibration, RUIZ_MAX_SWEEPS, checked_div_scale, div_entry_field, div_entry_scale,
    rescale_field,
};
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::{vec, vec::Vec};
use gemmstone_core::Arithmetic;
use gemmstone_core::Elementary;
use gemmstone_core::Magnitude;
use gemmstone_core::{
    DirectWorkspace, ExecContext, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView,
    MatrixViewMut, MemStack, One, Scaled, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

const LU_BLOCK: usize = 64;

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

#[inline]
fn safe_inv_diag_from<T: KernelScalar>(diag: T, inv_diag: T) -> T {
    if !inv_diag.is_finite() || inv_diag == T::ZERO {
        return T::ZERO;
    }

    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let diag_max = diag.real().abs().max(diag.imag().abs());
    let inv_max = inv_diag.real().abs().max(inv_diag.imag().abs());

    if diag_max >= min_norm && inv_max >= min_norm {
        inv_diag
    } else {
        T::ZERO
    }
}

#[cold]
#[inline(never)]
fn checked_div_cold<T: KernelScalar>(v: T, diag: T) -> Result<T, SolveError> {
    gemmstone_core::equilibrate::checked_div_field(v, diag)
}

#[inline(always)]
fn div_diag_cached<T: KernelScalar>(v: T, diag: T, inv_diag: T) -> Result<T, SolveError> {
    if inv_diag != T::ZERO {
        let m = KernelScalar::mul_fast(v, inv_diag);

        if m.is_finite() && (m != T::ZERO || v == T::ZERO) {
            return Ok(m);
        }
    }

    checked_div_cold(v, diag)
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

        factor_in_place_inner(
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
                    equilibrate_rect_nonzero_lines(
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

        factor_in_place_inner(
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
            self.u_inv_diag[j] = safe_inv_diag_from(diag, inv);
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

        factor_in_place_inner(mat, row_perm, None, false, None, exec, stack)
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

        solve_validated(
            self.factors.view(),
            &self.row_perm,
            self.equilibration(),
            Some(&self.u_inv_diag),
            rhs,
            trans,
            exec,
            stack,
        )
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

/// Solve `op(A) * X = B` from caller-owned factors. The row permutation must be
/// a bijection of `0..n` and both scale vectors must contain n positive finite entries.
/// Uses the same workspace as [`Lu::solve_scratch_req_for`].
///
/// # Errors
/// Returns [`SolveError`] if `factors` is non-square, `row_perm`, `equilibration`, or `rhs`
/// dimensions are mismatched, `row_perm` or `equilibration` is invalid, `stack` is insufficient,
/// execution is cancelled, or the triangular solve fails.
pub fn solve_with_factors_in_place<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    row_perm: &[usize],
    equilibration: Option<&Equilibration<T::Real>>,
    rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if factors.nrows() != factors.ncols() {
        return Err(SolveError::NonSquare);
    }
    let n = factors.nrows();
    if row_perm.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (row_perm.len(), 1),
        });
    }
    if let Some(eq) = equilibration {
        for scales in [&eq.row_scales, &eq.col_scales] {
            if scales.len() != n {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (scales.len(), 1),
                });
            }
            if scales.iter().any(|&v| !v.is_finite() || v <= T::Real::ZERO) {
                return Err(SolveError::InvalidFactorization);
            }
        }
    }
    crate::owned::check_rhs(n, rhs.shape())?;
    let mut scratch = gemmstone_core::Scratch::Fixed(stack);
    let stack = scratch.try_as_stack(Lu::<T>::solve_scratch_req_for(
        factors.nrows(),
        rhs.ncols(),
        exec,
    ))?;
    validate_row_perm(row_perm, n, stack)?;
    solve_validated(
        factors,
        row_perm,
        equilibration,
        None,
        rhs,
        trans,
        exec,
        stack,
    )
}

fn validate_row_perm(row_perm: &[usize], n: usize, stack: &mut MemStack) -> Result<(), SolveError> {
    if n == 0 {
        return Ok(());
    }
    if n <= 4096 {
        let mut bits = [0u64; 64];
        for &row in row_perm {
            if row >= n {
                return Err(SolveError::InvalidFactorization);
            }
            let word = &mut bits[row >> 6];
            let mask = 1u64 << (row & 63);
            if (*word & mask) != 0 {
                return Err(SolveError::InvalidFactorization);
            }
            *word |= mask;
        }
        return Ok(());
    }
    if stack.can_hold(StackReq::new::<bool>(n)) {
        let (mut seen, _) = stack.make_with::<bool>(n, |_| false);
        for &row in row_perm {
            if row >= n || seen[row] {
                return Err(SolveError::InvalidFactorization);
            }
            seen[row] = true;
        }
        return Ok(());
    }
    for (i, &row) in row_perm.iter().enumerate() {
        if row >= n || row_perm[..i].contains(&row) {
            return Err(SolveError::InvalidFactorization);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve_validated<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    row_perm: &[usize],
    equilibration: Option<&Equilibration<T::Real>>,
    u_inv_diag: Option<&[T]>,
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = factors.nrows();
    let (m, nrhs) = rhs.shape();
    if m != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nrhs),
            actual: (m, nrhs),
        });
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    // Validate finiteness and back up original RHS into MemStack so OutOfRange can retry
    // with normalized columns (contiguous fast path for single-RHS unit-stride vectors).
    let (orig, stack) = if nrhs == 1 && rhs.layout().row_stride() == 1 {
        let rhs_slice = rhs
            .as_view()
            .column(0)?
            .as_slice()
            .expect("unit row stride column");

        for &v in rhs_slice {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        stack.make_aligned_with::<T>(n, LANE_ALIGN, |idx| rhs_slice[idx])
    } else {
        for j in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |idx| rhs[(idx / nrhs, idx % nrhs)])
    };

    // Fast batched attempt across all RHS columns with rhs_scale = 1.
    let batch_res = {
        let (mut work_buf, sub_stack) =
            stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        solve_batch_attempt(
            factors,
            row_perm,
            equilibration,
            u_inv_diag,
            &orig,
            &mut work_buf,
            rhs.reborrow(),
            trans,
            exec,
            sub_stack,
        )
    };

    match batch_res {
        Ok(()) => Ok(()),
        Err(SolveError::OutOfRange) => {
            // Retry column-by-column: keep unscaled first (preserves small components when
            // scales differ across columns), then retry that column with max-norm scaling.
            let (mut col_buf, sub_stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            for j in 0..nrhs {
                let single_res = solve_single_col_attempt(
                    factors,
                    row_perm,
                    equilibration,
                    &orig,
                    nrhs,
                    j,
                    T::Real::ONE,
                    &mut col_buf,
                    rhs.reborrow(),
                    trans,
                    exec,
                    sub_stack,
                );
                match single_res {
                    Ok(()) => {}
                    Err(SolveError::OutOfRange) => {
                        let mut scale = T::Real::ZERO;
                        for i in 0..n {
                            let a = orig[i * nrhs + j].abs();
                            if a > scale {
                                scale = a;
                            }
                        }
                        if scale == T::Real::ZERO || scale == T::Real::ONE {
                            return Err(SolveError::OutOfRange);
                        }
                        solve_single_col_attempt(
                            factors,
                            row_perm,
                            equilibration,
                            &orig,
                            nrhs,
                            j,
                            scale,
                            &mut col_buf,
                            rhs.reborrow(),
                            trans,
                            exec,
                            sub_stack,
                        )?;
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }
        Err(e) => Err(e),
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_batch_attempt<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    row_perm: &[usize],
    equilibration: Option<&Equilibration<T::Real>>,
    u_inv_diag: Option<&[T]>,
    orig: &[T],
    work_buf: &mut [T],
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (n, nrhs) = rhs.shape();

    if factors.layout().row_stride() == 1 && (nrhs == 1 || (n <= LU_BLOCK && nrhs <= 8)) {
        let work_col = &mut work_buf[..n];

        for col in 0..nrhs {
            solve_small_col_major_col(
                factors,
                row_perm,
                equilibration,
                u_inv_diag,
                orig,
                nrhs,
                col,
                work_col,
                rhs.reborrow(),
                trans,
            )?;
        }

        return Ok(());
    }

    let mut work = MatrixViewMut::from_row_major(work_buf, n, nrhs)?;
    let _batch_permit =
        if nrhs >= gemmstone_core::KernelThresholds::DEFAULT.multi_rhs_batch_min && n > 64 {
            exec.record_batch();
            exec.try_acquire_matrix_unit()
        } else {
            None
        };
    match trans {
        ConjTrans::NoTrans => {
            if let Some(eq) = equilibration {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    let s = eq.row_scales[orig_row];
                    for j in 0..nrhs {
                        let v = orig[orig_row * nrhs + j];
                        let w = checked_div_scale(v, s)?;
                        if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                            return Err(SolveError::OutOfRange);
                        }
                        work[(i, j)] = w;
                    }
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        work[(i, j)] = orig[orig_row * nrhs + j];
                    }
                }
            }
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                factors,
                work.reborrow(),
                exec,
                stack,
            )?;
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                factors,
                work.reborrow(),
                exec,
                stack,
            )?;
            if let Some(eq) = equilibration {
                for i in 0..n {
                    let s = eq.col_scales[i];
                    for j in 0..nrhs {
                        rhs[(i, j)] = checked_div_scale(work[(i, j)], s)?;
                    }
                }
            } else {
                rhs.copy_from(work.as_view())?;
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            if let Some(eq) = equilibration {
                for i in 0..n {
                    let s = eq.col_scales[i];
                    for j in 0..nrhs {
                        let v = orig[i * nrhs + j];
                        let w = checked_div_scale(v, s)?;
                        if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                            return Err(SolveError::OutOfRange);
                        }
                        work[(i, j)] = w;
                    }
                }
            } else {
                for i in 0..n {
                    for j in 0..nrhs {
                        work[(i, j)] = orig[i * nrhs + j];
                    }
                }
            }
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                trans,
                factors,
                work.reborrow(),
                exec,
                stack,
            )?;
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                trans,
                factors,
                work.reborrow(),
                exec,
                stack,
            )?;
            if let Some(eq) = equilibration {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    let s = eq.row_scales[orig_row];
                    for j in 0..nrhs {
                        rhs[(orig_row, j)] = checked_div_scale(work[(i, j)], s)?;
                    }
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        rhs[(orig_row, j)] = work[(i, j)];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Fast stride-1 column-major triangular solve for single-RHS and small-dimension multi-RHS
/// systems, reusing cached `u_inv_diag` reciprocals and avoiding `trsm` dispatch & validation
/// overhead while preserving exact overflow/underflow checks.
#[allow(clippy::too_many_arguments)]
fn solve_small_col_major_col<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    row_perm: &[usize],
    equilibration: Option<&Equilibration<T::Real>>,
    u_inv_diag: Option<&[T]>,
    orig: &[T],
    nrhs: usize,
    col: usize,
    work: &mut [T],
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
) -> Result<(), SolveError> {
    let n = factors.nrows();

    match trans {
        ConjTrans::NoTrans => {
            if let Some(eq) = equilibration {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    let v = orig[orig_row * nrhs + col];
                    let w = checked_div_scale(v, eq.row_scales[orig_row])?;

                    if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                        return Err(SolveError::OutOfRange);
                    }

                    work[i] = w;
                }
            } else if nrhs == 1 {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[i] = orig[orig_row];
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[i] = orig[orig_row * nrhs + col];
                }
            }

            // Forward unit-lower solve L * y = P * b (contiguous NEON-vectorizable AXPY).
            for j in 0..n {
                let yj = work[j];

                if !yj.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                if yj == T::ZERO {
                    continue;
                }

                let neg_yj = -yj;
                let col_j = factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");

                for (dst, &l_ij) in work[j + 1..n].iter_mut().zip(&col_j[j + 1..n]) {
                    *dst = Arithmetic::mul_add(neg_yj, l_ij, *dst);
                }
            }

            // Backward upper solve U * x = y (contiguous NEON-vectorizable AXPY + cached 1/U_jj).
            for j in (0..n).rev() {
                let col_j = factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");
                let inv_j = u_inv_diag.map_or(T::ZERO, |inv| inv[j]);
                let xj = div_diag_cached(work[j], col_j[j], inv_j)?;
                work[j] = xj;

                if xj == T::ZERO {
                    continue;
                }

                let neg_xj = -xj;

                for (dst, &u_ij) in work[..j].iter_mut().zip(&col_j[..j]) {
                    *dst = Arithmetic::mul_add(neg_xj, u_ij, *dst);
                }
            }

            if let Some(eq) = equilibration {
                if rhs.layout().row_stride() == 1 {
                    let mut rhs_col = rhs.column_mut(col)?;
                    let rhs_slice = rhs_col.as_mut_slice().expect("unit row stride");

                    for i in 0..n {
                        rhs_slice[i] = checked_div_scale(work[i], eq.col_scales[i])?;
                    }
                } else {
                    for i in 0..n {
                        rhs[(i, col)] = checked_div_scale(work[i], eq.col_scales[i])?;
                    }
                }
            } else if rhs.layout().row_stride() == 1 {
                let mut rhs_col = rhs.column_mut(col)?;
                rhs_col
                    .as_mut_slice()
                    .expect("unit row stride")
                    .copy_from_slice(&work[..n]);
            } else {
                for (i, &val) in work[..n].iter().enumerate() {
                    rhs[(i, col)] = val;
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let conj = trans == ConjTrans::ConjTrans;

            if let Some(eq) = equilibration {
                for i in 0..n {
                    let v = orig[i * nrhs + col];
                    let w = checked_div_scale(v, eq.col_scales[i])?;

                    if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                        return Err(SolveError::OutOfRange);
                    }

                    work[i] = w;
                }
            } else if nrhs == 1 {
                work[..n].copy_from_slice(&orig[..n]);
            } else {
                for (i, slot) in work[..n].iter_mut().enumerate() {
                    *slot = orig[i * nrhs + col];
                }
            }

            // Forward op(U) * y = b (contiguous dot product down column j + cached 1/op(U_jj)).
            for j in 0..n {
                let col_j = factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");
                let mut sum = work[j];

                for (&u_raw, &wi) in col_j[..j].iter().zip(&work[..j]) {
                    let u_ij = if conj { u_raw.conj() } else { u_raw };
                    sum = Arithmetic::mul_add(-u_ij, wi, sum);
                }

                let diag = if conj { col_j[j].conj() } else { col_j[j] };
                let inv_j =
                    u_inv_diag.map_or(T::ZERO, |inv| if conj { inv[j].conj() } else { inv[j] });
                work[j] = div_diag_cached(sum, diag, inv_j)?;
            }

            // Backward op(L) * x = y (contiguous dot product down column j).
            for j in (0..n).rev() {
                let col_j = factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");
                let mut sum = work[j];

                for (&l_raw, &wi) in col_j[j + 1..n].iter().zip(&work[j + 1..n]) {
                    let l_ij = if conj { l_raw.conj() } else { l_raw };
                    sum = Arithmetic::mul_add(-l_ij, wi, sum);
                }

                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                work[j] = sum;
            }

            if let Some(eq) = equilibration {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    rhs[(orig_row, col)] = checked_div_scale(work[i], eq.row_scales[orig_row])?;
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    rhs[(orig_row, col)] = work[i];
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve_single_col_attempt<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    row_perm: &[usize],
    equilibration: Option<&Equilibration<T::Real>>,
    orig: &[T],
    nrhs: usize,
    col: usize,
    rhs_scale: T::Real,
    work_slice: &mut [T],
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = factors.nrows();
    match trans {
        ConjTrans::NoTrans => {
            for (i, &orig_row) in row_perm.iter().enumerate() {
                let normalized = checked_div_scale(orig[orig_row * nrhs + col], rhs_scale)?;
                work_slice[i] = if let Some(eq) = equilibration {
                    let w = checked_div_scale(normalized, eq.row_scales[orig_row])?;
                    if normalized.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE
                    {
                        return Err(SolveError::OutOfRange);
                    }
                    w
                } else {
                    normalized
                };
            }
            {
                let mut w = MatrixViewMut::from_row_major(work_slice, n, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::NoTrans,
                    factors,
                    w.reborrow(),
                    exec,
                    stack,
                )?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    factors,
                    w,
                    exec,
                    stack,
                )?;
            }
            for i in 0..n {
                let col_scale = equilibration.map_or(T::Real::ONE, |eq| eq.col_scales[i]);
                rhs[(i, col)] = rescale_field(work_slice[i], rhs_scale, col_scale)?;
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            for i in 0..n {
                let normalized = checked_div_scale(orig[i * nrhs + col], rhs_scale)?;
                work_slice[i] = if let Some(eq) = equilibration {
                    let w = checked_div_scale(normalized, eq.col_scales[i])?;
                    if normalized.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE
                    {
                        return Err(SolveError::OutOfRange);
                    }
                    w
                } else {
                    normalized
                };
            }
            {
                let mut w = MatrixViewMut::from_row_major(work_slice, n, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    trans,
                    factors,
                    w.reborrow(),
                    exec,
                    stack,
                )?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    trans,
                    factors,
                    w,
                    exec,
                    stack,
                )?;
            }
            for (i, &orig_row) in row_perm.iter().enumerate() {
                let row_scale = equilibration.map_or(T::Real::ONE, |eq| eq.row_scales[orig_row]);
                rhs[(orig_row, col)] = rescale_field(work_slice[i], rhs_scale, row_scale)?;
            }
        }
    }
    Ok(())
}

fn equilibrate_rect_nonzero_lines<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    row_scales: &mut [T::Real],
    col_scales: &mut [T::Real],
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();

    for i in 0..m {
        for j in 0..n {
            if !mat[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    row_scales.fill(T::Real::ONE);
    col_scales.fill(T::Real::ONE);

    if m == 0 || n == 0 {
        return Ok(());
    }

    for _ in 0..RUIZ_MAX_SWEEPS {
        let mut changed = false;

        for (i, r_scale) in row_scales.iter_mut().enumerate() {
            let mut rmax = T::Real::ZERO;

            for j in 0..n {
                let a = mat[(i, j)].abs();

                if a > rmax {
                    rmax = a;
                }
            }

            if rmax == T::Real::ZERO {
                continue;
            }

            let dr = rmax.sqrt();

            if dr != T::Real::ONE && dr.is_finite() && dr > T::Real::ZERO {
                changed = true;
                let next_rs = *r_scale * dr;

                if !next_rs.is_finite() || next_rs == T::Real::ZERO {
                    return Err(SolveError::OutOfRange);
                }

                *r_scale = next_rs;

                for j in 0..n {
                    mat[(i, j)] = div_entry_scale(mat[(i, j)], dr)?;
                }
            }
        }

        for (j, c_scale) in col_scales.iter_mut().enumerate() {
            let mut cmax = T::Real::ZERO;

            for i in 0..m {
                let a = mat[(i, j)].abs();

                if a > cmax {
                    cmax = a;
                }
            }

            if cmax == T::Real::ZERO {
                continue;
            }

            let dc = cmax.sqrt();

            if dc != T::Real::ONE && dc.is_finite() && dc > T::Real::ZERO {
                changed = true;
                let next_cs = *c_scale * dc;

                if !next_cs.is_finite() || next_cs == T::Real::ZERO {
                    return Err(SolveError::OutOfRange);
                }

                *c_scale = next_cs;

                for i in 0..m {
                    mat[(i, j)] = div_entry_scale(mat[(i, j)], dc)?;
                }
            }
        }

        if !changed {
            break;
        }
    }

    for (i, r_scale) in row_scales.iter_mut().enumerate() {
        let mut rmax = T::Real::ZERO;

        for j in 0..n {
            let a = mat[(i, j)].abs();

            if a > rmax {
                rmax = a;
            }
        }

        if rmax == T::Real::ZERO || rmax == T::Real::ONE {
            continue;
        }

        let next_rs = *r_scale * rmax;

        if !next_rs.is_finite() || next_rs == T::Real::ZERO {
            return Err(SolveError::OutOfRange);
        }

        *r_scale = next_rs;

        for j in 0..n {
            mat[(i, j)] = div_entry_scale(mat[(i, j)], rmax)?;
        }
    }

    for (j, c_scale) in col_scales.iter_mut().enumerate() {
        let mut cmax = T::Real::ZERO;

        for i in 0..m {
            let a = mat[(i, j)].abs();

            if a > cmax {
                cmax = a;
            }
        }

        if cmax == T::Real::ZERO || cmax == T::Real::ONE {
            continue;
        }

        let next_cs = *c_scale * cmax;

        if !next_cs.is_finite() || next_cs == T::Real::ZERO {
            return Err(SolveError::OutOfRange);
        }

        *c_scale = next_cs;

        for i in 0..m {
            mat[(i, j)] = div_entry_scale(mat[(i, j)], cmax)?;
        }
    }

    Ok(())
}

fn factor_in_place_inner<T: KernelScalar>(
    mat: MatrixViewMut<'_, T>,
    row_perm: &mut [usize],
    u_inv_diag: Option<&mut [T]>,
    equilibrated: bool,
    pivot_tol: Option<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    for (i, slot) in row_perm.iter_mut().enumerate() {
        *slot = i;
    }

    if k == 0 {
        return Ok(());
    }

    // Validate finiteness and determine scale-appropriate singularity threshold
    // in the matrix's contiguous layout order (using `abs_sq` for complex to avoid `m*n` `hypot`s).
    let mut max_norm = T::Real::ZERO;

    if mat.layout().row_stride() == 1 {
        let view = mat.as_view();

        if T::IS_REAL {
            for j in 0..n {
                let col = view.column(j)?.as_slice().expect("unit row stride column");

                for &v in col {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let a = v.real().abs();

                    if a > max_norm {
                        max_norm = a;
                    }
                }
            }
        } else {
            let mut max_sq = T::Real::ZERO;
            let mut any_nonzero = false;

            for j in 0..n {
                let col = view.column(j)?.as_slice().expect("unit row stride column");

                for &v in col {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    if v != T::ZERO {
                        any_nonzero = true;
                        let sq = v.abs_sq();

                        if sq > max_sq || !sq.is_finite() {
                            max_sq = sq;
                        }
                    }
                }
            }

            let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);

            if !any_nonzero {
                max_norm = T::Real::ZERO;
            } else if max_sq.is_finite() && max_sq >= min_sq {
                max_norm = max_sq.sqrt();
            } else {
                for j in 0..n {
                    let col = view.column(j)?.as_slice().expect("unit row stride column");

                    for &v in col {
                        let a = v.abs();

                        if a > max_norm {
                            max_norm = a;
                        }
                    }
                }
            }
        }
    } else {
        for i in 0..m {
            for j in 0..n {
                let v = mat[(i, j)];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let a = v.abs();

                if a > max_norm {
                    max_norm = a;
                }
            }
        }
    }

    if max_norm == T::Real::ZERO {
        return Err(SolveError::singular(0));
    }

    let tolerance = if let Some(tol) = pivot_tol {
        tol
    } else {
        let factor_scale =
            T::Real::from_usize(m.max(n).saturating_mul(8)).ok_or(SolveError::OutOfRange)?;

        if equilibrated {
            T::Real::EPSILON * factor_scale
        } else {
            T::Real::EPSILON * factor_scale * max_norm
        }
    };

    if n <= LU_BLOCK || !stack.can_hold(Lu::<T>::factor_rect_scratch_req(m, n, exec)) {
        return lu_unblocked_panel(mat, k, row_perm, None, u_inv_diag, tolerance);
    }

    lu_blocked(mat, row_perm, u_inv_diag, tolerance, exec, stack)
}

fn lu_blocked<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    row_perm: &mut [usize],
    mut u_inv_diag: Option<&mut [T]>,
    tolerance: T::Real,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);
    let nb = LU_BLOCK.min(k);
    let (mut panel_pivs, stack) = stack.make_with::<usize>(nb, |_| 0);

    for step in (0..k).step_by(LU_BLOCK) {
        exec.check_cancelled()?;
        let kb = LU_BLOCK.min(k - step);

        // 1. Factorize panel A[step..m, step..step+kb] with partial pivoting, recording local swaps.
        {
            let panel = mat.slice_mut(step..m, step..step + kb)?;
            let inv_slice = u_inv_diag
                .as_deref_mut()
                .map(|inv| &mut inv[step..step + kb]);
            lu_unblocked_panel(
                panel,
                kb,
                &mut row_perm[step..m],
                Some(&mut panel_pivs[..kb]),
                inv_slice,
                tolerance,
            )
            .map_err(|e| e.map_pivot(|j| step + j))?;
        }

        // 2. Apply panel row swaps to left columns 0..step and trailing columns step+kb..n
        //    column-by-column when column-major so each column stays cache-resident.
        if mat.layout().row_stride() == 1 {
            for c in (0..step).chain((step + kb)..n) {
                let mut col_view = mat.column_mut(c)?;
                let col_slice = col_view.as_mut_slice().expect("unit row stride column");

                for (j, &piv_rel) in panel_pivs[..kb].iter().enumerate() {
                    if piv_rel != j {
                        col_slice.swap(step + j, step + piv_rel);
                    }
                }
            }
        } else {
            for (j, &piv_rel) in panel_pivs[..kb].iter().enumerate() {
                if piv_rel != j {
                    let r1 = step + j;
                    let r2 = step + piv_rel;

                    for c in 0..step {
                        let tmp = mat[(r1, c)];
                        mat[(r1, c)] = mat[(r2, c)];
                        mat[(r2, c)] = tmp;
                    }

                    for c in (step + kb)..n {
                        let tmp = mat[(r1, c)];
                        mat[(r1, c)] = mat[(r2, c)];
                        mat[(r2, c)] = tmp;
                    }
                }
            }
        }

        // 3. Solve L11 * U12 = A12 and update Schur complement A22 -= L21 * U12.
        if step + kb < n {
            let (_, mut bottom_right) = mat.reborrow().split_at_rows(step)?;
            let (mut top_strip, mut bot_strip) = bottom_right.reborrow().split_at_rows(kb)?;

            // Top strip: [A10 | L11\U11 | A12]
            let (_, mut top_active) = top_strip.reborrow().split_at_columns(step)?;
            let (l11_mut, mut a12) = top_active.reborrow().split_at_columns(kb)?;
            let l11 = l11_mut.as_view();

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                l11,
                a12.reborrow(),
                exec,
                stack,
            )?;

            // Bottom strip: [A20 | L21 | A22] (present when rows remain below the panel).
            if step + kb < m {
                let (_, mut bot_active) = bot_strip.reborrow().split_at_columns(step)?;
                let (l21_mut, a22) = bot_active.reborrow().split_at_columns(kb)?;
                let l21 = l21_mut.as_view();

                gemm(l21, a12.as_view(), a22, Accum::Add, -T::ONE, exec, stack)?;
            }
        }
    }

    Ok(())
}

/// Unblocked partial-pivoting LU on an `m × cols` panel (`width <= m.min(cols)`).
pub(crate) fn lu_unblocked_panel<T: KernelScalar>(
    mut panel: MatrixViewMut<'_, T>,
    width: usize,
    row_perm: &mut [usize],
    mut local_swaps: Option<&mut [usize]>,
    mut u_inv_diag: Option<&mut [T]>,
    tolerance: T::Real,
) -> Result<(), SolveError> {
    let m = panel.nrows();
    let cols = panel.ncols();
    debug_assert!(width <= m && width <= cols);

    // Fast stride-1 column-major path: pivot search, multiplier scaling, and trailing rank-1
    // updates all stream contiguously down each column with zero inner-loop finiteness branches
    // so LLVM vectorizes the O(n³) rank-1 AXPY updates to NEON.
    if panel.layout().row_stride() == 1 {
        let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
        let tol_sq = tolerance * tolerance;
        let tol_sq_ok = tolerance == T::Real::ZERO || (tol_sq.is_finite() && tol_sq >= min_sq);

        for j in 0..width {
            let mut pivot_row = j;
            let mut pivot_abs = T::Real::ZERO;

            {
                let col_j = panel
                    .as_view()
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");

                if T::IS_REAL {
                    for (offset, &v) in col_j[j..m].iter().enumerate() {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let a = v.real().abs();

                        if a > pivot_abs {
                            pivot_abs = a;
                            pivot_row = j + offset;
                        }
                    }

                    if pivot_abs <= tolerance {
                        return Err(SolveError::singular(j));
                    }
                } else {
                    let mut pivot_sq = T::Real::ZERO;
                    let mut need_exact = !tol_sq_ok;

                    for (offset, &v) in col_j[j..m].iter().enumerate() {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let sq = v.abs_sq();

                        if !sq.is_finite() {
                            need_exact = true;
                        } else if sq > pivot_sq {
                            pivot_sq = sq;
                            pivot_row = j + offset;
                        }
                    }

                    if !need_exact && pivot_sq >= min_sq {
                        if pivot_sq <= tol_sq {
                            return Err(SolveError::singular(j));
                        }
                    } else {
                        pivot_row = j;

                        for (offset, &v) in col_j[j..m].iter().enumerate() {
                            let a = v.abs();

                            if a > pivot_abs {
                                pivot_abs = a;
                                pivot_row = j + offset;
                            }
                        }

                        if pivot_abs <= tolerance {
                            return Err(SolveError::singular(j));
                        }
                    }
                }
            }

            if let Some(swaps) = local_swaps.as_deref_mut() {
                swaps[j] = pivot_row;
            }

            if pivot_row != j {
                row_perm.swap(j, pivot_row);

                for c in 0..cols {
                    let mut col_c = panel.column_mut(c)?;
                    col_c
                        .as_mut_slice()
                        .expect("unit row stride column")
                        .swap(j, pivot_row);
                }
            }

            {
                let mut col_j_view = panel.column_mut(j)?;
                let col_j = col_j_view.as_mut_slice().expect("unit row stride column");
                let pivot = col_j[j];
                let inv_piv = KernelScalar::div_fast(T::ONE, pivot);
                let safe_inv = safe_inv_diag_from(pivot, inv_piv);

                if let Some(inv_out) = u_inv_diag.as_deref_mut() {
                    inv_out[j] = safe_inv;
                }

                if safe_inv != T::ZERO {
                    for v in &mut col_j[j + 1..m] {
                        *v = KernelScalar::mul_fast(*v, safe_inv);
                    }
                } else {
                    for v in &mut col_j[j + 1..m] {
                        *v = div_entry_field(*v, pivot)?;
                    }
                }
            }

            if j + 1 < cols && j + 1 < m {
                let (left_part, mut right_part) = panel.reborrow().split_at_columns(j + 1)?;
                let l_col = &left_part
                    .as_view()
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column")[j + 1..m];

                for c_rel in 0..right_part.ncols() {
                    let mut col_c_view = right_part.column_mut(c_rel)?;
                    let col_c = col_c_view.as_mut_slice().expect("unit row stride column");
                    let u_jc = col_c[j];

                    if u_jc == T::ZERO {
                        continue;
                    }

                    let neg_u = -u_jc;

                    for (dst, &l_rj) in col_c[j + 1..m].iter_mut().zip(l_col.iter()) {
                        *dst = gemmstone_core::Arithmetic::mul_add(neg_u, l_rj, *dst);
                    }
                }
            }
        }

        return Ok(());
    }

    for j in 0..width {
        let mut pivot_row = j;
        let mut pivot_abs = T::Real::ZERO;
        for r in j..m {
            let v = panel[(r, j)];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let a = v.abs();
            if a > pivot_abs {
                pivot_abs = a;
                pivot_row = r;
            }
        }
        if pivot_abs <= tolerance {
            return Err(SolveError::singular(j));
        }

        if let Some(swaps) = local_swaps.as_deref_mut() {
            swaps[j] = pivot_row;
        }
        if pivot_row != j {
            row_perm.swap(j, pivot_row);
            for c in 0..cols {
                let tmp = panel[(j, c)];
                panel[(j, c)] = panel[(pivot_row, c)];
                panel[(pivot_row, c)] = tmp;
            }
        }

        let pivot = panel[(j, j)];

        if let Some(inv_out) = u_inv_diag.as_deref_mut() {
            inv_out[j] = safe_inv_diag_from(pivot, KernelScalar::div_fast(T::ONE, pivot));
        }

        for r in (j + 1)..m {
            let factor = div_entry_field(panel[(r, j)], pivot)?;
            panel[(r, j)] = factor;
            let neg_factor = -factor;
            for c in (j + 1)..cols {
                let pv = panel[(j, c)];
                let updated = gemmstone_core::Arithmetic::mul_add(neg_factor, pv, panel[(r, c)]);
                if !updated.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                panel[(r, c)] = updated;
            }
        }
    }

    Ok(())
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
