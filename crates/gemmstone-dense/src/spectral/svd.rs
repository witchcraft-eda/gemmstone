//! Real and complex Singular Value Decomposition (`A = U * Sigma * V^H`) and
//! Moore–Penrose pseudoinverse minimum-norm least-squares solver.
//!
//! Supports arbitrary `m × n` matrices (`m >= n`, `m == n`, `m < n`, and empty dimensions)
//! across `f32`, `f64`, `Complex<f32>`, and `Complex<f64>` via:
//! 1. Householder upper-bidiagonalization (reducing wide `m < n` matrices via `A^H`),
//! 2. Exact unitary phase diagonalization reducing complex bidiagonal matrices to a real
//!    non-negative bidiagonal core, and
//! 3. Implicit Wilkinson-shift Golub–Kahan bidiagonal QR bulge chasing with zero-diagonal
//!    decoupling and descending singular-value ordering.
use crate::col::Col;
use crate::equilibrate::checked_div_field;
use crate::error::SolveError;
use crate::givens::Givens;
use crate::householder::{
    apply_householder_left, apply_householder_right, apply_wy_sequence_left, householder_column,
    householder_row_conj, wy_scratch_req,
};
use crate::mat::Mat;
use alloc::vec::Vec;
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    One, ProductAccumulator, StackReq, VectorView, VectorViewMut, Zero,
};

const SVD_WY_BLOCK: usize = 32;
const SVD_WY_THRESHOLD: usize = 64;

/// Owned `(U, singular values, Vᴴ)` returned by [`Svd::into_parts`].
pub type SvdParts<T> = (Mat<T>, Vec<<T as gemmstone_core::Magnitude>::Real>, Mat<T>);

/// Singular vector computation policy for [`Svd::compute`] and [`SvdWorkspace::compute`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvdJob {
    /// Compute thin/economy singular vectors: `U` has shape `m × min(m, n)`,
    /// `V` has shape `n × min(m, n)`, and `V^H` has shape `min(m, n) × n`.
    Thin,
    /// Compute full square unitary/orthogonal matrices: `U` (`m × m`), `V` (`n × n`),
    /// and `V^H` (`n × n`).
    Full,
}

/// Singular values and condition diagnostics without storing singular vectors.
///
/// ```compile_fail
/// use gemmstone_dense::{SingularValues, MatrixView};
/// fn cannot_solve(s: &SingularValues<f64>, b: MatrixView<'_, f64>) {
///     s.solve(b);
/// }
/// ```
#[derive(Clone, Debug)]
pub struct SingularValues<T: KernelScalar> {
    nrows: usize,
    ncols: usize,
    singular_values: Vec<T::Real>,
}

impl<T: KernelScalar> SingularValues<T> {
    /// Compute the singular spectrum with temporary scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, normalization loses a nonzero
    /// component ([`SolveError::OutOfRange`]), allocation fails, or bidiagonal QR iteration fails
    /// to converge.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute(mat, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Scratch required to compute the spectrum alone.
    pub fn compute_scratch_req(m: usize, n: usize, exec: Executor<'_>) -> StackReq {
        Svd::<T>::scratch_req(m, n, None, exec)
    }

    /// Compute the spectrum without accumulating singular vectors.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// normalization loses a nonzero component ([`SolveError::OutOfRange`]), allocation fails,
    /// execution is cancelled, or bidiagonal QR iteration fails to converge.
    pub fn compute<'s>(
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        let mut ws = SvdWorkspace::new();
        ws.compute_values(mat, (exec, scratch.into()))?;
        Ok(ws.factor.values)
    }

    /// Number of rows in the input matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns in the input matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Input dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Non-negative singular values in descending order, including zeros.
    #[inline]
    pub fn singular_values(&self) -> &[T::Real] {
        &self.singular_values
    }

    /// Induced matrix 2-norm (largest singular value `‖A‖₂ = σ_max`, `0` if empty).
    #[inline]
    pub fn spectral_norm(&self) -> T::Real {
        self.singular_values
            .first()
            .copied()
            .unwrap_or(T::Real::ZERO)
    }

    /// Default relative rank threshold `max(m, n) * EPSILON`.
    #[inline]
    pub fn default_rtol(&self) -> T::Real {
        let dim = self.nrows.max(self.ncols).max(1);
        T::Real::from_usize(dim).unwrap_or(T::Real::ONE) * T::Real::EPSILON
    }

    /// Numerical rank at relative threshold `rtol`: count of singular values satisfying
    /// `σᵢ > max(rtol, 0) × σ₀`.
    #[inline]
    pub fn numerical_rank(&self, rtol: T::Real) -> usize {
        let Some(&s0) = self.singular_values.first() else {
            return 0;
        };
        if s0 == T::Real::ZERO || !s0.is_finite() {
            return 0;
        }
        let threshold = Scaled::new(rtol.max(T::Real::ZERO)).product(Scaled::new(s0));
        let mut count = 0usize;
        for &si in &self.singular_values {
            if Scaled::new(si).abs_greater_than(threshold) {
                count += 1;
            } else {
                break;
            }
        }
        count
    }

    /// Numerical rank using [`SingularValues::default_rtol`].
    #[inline]
    pub fn rank(&self) -> usize {
        self.numerical_rank(self.default_rtol())
    }

    /// 2-norm condition number `κ₂(A) = σ_max / σ_min`
    /// (`+inf` when singular or zero, `1.0` for empty `0 × 0` or `m × 0` / `0 × n`).
    #[inline]
    pub fn cond_2(&self) -> T::Real {
        let Some(&s_max) = self.singular_values.first() else {
            return T::Real::ONE;
        };
        let s_min = *self.singular_values.last().expect("non-empty");
        if s_min <= T::Real::ZERO || s_max == T::Real::ZERO {
            return KernelScalar::div_fast(T::Real::ONE, T::Real::ZERO);
        }
        Scaled::new(s_max).ratio(Scaled::new(s_min))
    }

    /// Reciprocal 2-norm condition number `0 ≤ σ_min / σ_max ≤ 1`
    /// (`0.0` when singular or zero, `1.0` when empty).
    #[inline]
    pub fn rcond_2(&self) -> T::Real {
        let Some(&s_max) = self.singular_values.first() else {
            return T::Real::ONE;
        };
        if s_max <= T::Real::ZERO {
            return T::Real::ZERO;
        }
        let s_min = *self.singular_values.last().expect("non-empty");
        Scaled::new(s_min)
            .ratio(Scaled::new(s_max))
            .max(T::Real::ZERO)
            .min(T::Real::ONE)
    }
}

impl<T: KernelScalar> core::ops::Deref for Svd<T> {
    type Target = SingularValues<T>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

/// Singular value decomposition `A = U Σ Vᴴ` with `min(m, n)` non-negative
/// singular values in descending order.
///
/// Reuse storage through [`SvdWorkspace`].
#[derive(Clone, Debug)]
pub struct Svd<T: KernelScalar> {
    values: SingularValues<T>,
    job: SvdJob,
    u_buf: Mat<T>,
    v_buf: Mat<T>,
    vh_buf: Mat<T>,
    work: Mat<T>,
}

impl<T: KernelScalar> Svd<T> {
    /// Construct an empty [`Svd<T>`] workspace ready for [`SvdWorkspace::compute`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            values: SingularValues {
                nrows: 0,
                ncols: 0,
                singular_values: Vec::new(),
            },
            job: SvdJob::Thin,
            u_buf: Mat::empty(),
            v_buf: Mat::empty(),
            vh_buf: Mat::empty(),
            work: Mat::empty(),
        }
    }
}

impl<T: KernelScalar> Svd<T> {
    /// Scratch memory required for [`Svd::compute`] and [`SvdWorkspace::compute`].
    pub fn compute_scratch_req(m: usize, n: usize, job: SvdJob, exec: Executor<'_>) -> StackReq {
        Self::scratch_req(m, n, Some(job), exec)
    }

    fn scratch_req(m: usize, n: usize, job: Option<SvdJob>, exec: Executor<'_>) -> StackReq {
        let tall_m = m.max(n);
        let tall_n = m.min(n);
        if tall_n == 0 {
            return StackReq::EMPTY;
        }
        let tau_l = StackReq::new_aligned::<T>(tall_n, LANE_ALIGN);
        let tau_r = StackReq::new_aligned::<T>(tall_n, LANE_ALIGN);
        let work_t = StackReq::new_aligned::<T>(tall_m, LANE_ALIGN);
        let d_req = StackReq::new_aligned::<T::Real>(tall_n, LANE_ALIGN);
        let e_req = StackReq::new_aligned::<T::Real>(tall_n, LANE_ALIGN);
        let base = tau_l.and(tau_r).and(work_t).and(d_req).and(e_req);
        if job.is_some() && tall_n >= SVD_WY_THRESHOLD {
            let u_cols = match job {
                Some(SvdJob::Thin) => tall_n,
                Some(SvdJob::Full) => tall_m,
                None => 0,
            };
            let wy_u = wy_scratch_req::<T>(tall_m, SVD_WY_BLOCK, u_cols, exec);
            let wy_v =
                wy_scratch_req::<T>(tall_n - 1, SVD_WY_BLOCK.min(tall_n - 2), tall_n - 1, exec);
            base.and(wy_u.or(wy_v))
        } else {
            base
        }
    }

    /// Scratch memory required for [`Svd::solve_min_norm_into`] with `nrhs` right-hand side columns.
    pub fn solve_scratch_req(m: usize, n: usize, nrhs: usize, _exec: Executor<'_>) -> StackReq {
        let k = m.min(n);
        if k == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }
        StackReq::new_aligned::<T>(k.saturating_mul(nrhs), LANE_ALIGN)
    }

    /// Compute the Singular Value Decomposition of `mat` (`m × n`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// normalization loses a nonzero component ([`SolveError::OutOfRange`]), allocation fails,
    /// execution is cancelled, or bidiagonal QR iteration fails to converge.
    pub fn compute<'s>(
        mat: MatrixView<'_, T>,
        job: SvdJob,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::compute_scratch_req(
            mat.nrows(),
            mat.ncols(),
            job,
            exec,
        ))?;
        let mut svd = Self::empty();
        svd.compute_into(mat, Some(job), exec, stack)?;
        Ok(svd)
    }

    /// Compute the Singular Value Decomposition of `mat` (`m × n`) into `self`, reusing all
    /// owned matrix and singular-value buffers with **zero heap allocations** on warm calls.
    /// Diagonal matrices need no common scale. If normalization of a general matrix
    /// would lose a nonzero component, returns [`SolveError::OutOfRange`].
    ///
    fn compute_into(
        &mut self,
        mat: MatrixView<'_, T>,
        job: Option<SvdJob>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (m, n) = mat.shape();
        let mut scratch = gemmstone_core::Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(Self::scratch_req(m, n, job, exec))?;

        self.values.nrows = m;
        self.values.ncols = n;
        if let Some(job) = job {
            self.job = job;
        }

        // Handle zero-dimensional matrices cleanly.
        if m == 0 || n == 0 {
            self.values.singular_values.clear();
            match job {
                None => {}
                Some(SvdJob::Thin) => {
                    self.u_buf.try_resize_zeros(m, 0)?;
                    self.v_buf.try_resize_zeros(n, 0)?;
                    self.vh_buf.try_resize_zeros(0, n)?;
                }
                Some(SvdJob::Full) => {
                    self.u_buf.try_resize_identity(m)?;
                    self.v_buf.try_resize_identity(n)?;
                    self.vh_buf.try_resize_identity(n)?;
                }
            }
            return Ok(());
        }

        // Validate finiteness and find global max magnitude for overflow/underflow-safe scaling.
        let mut max_abs = T::Real::ZERO;
        let mut diagonal = true;
        for i in 0..m {
            for j in 0..n {
                let v = mat[(i, j)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let a = v.abs();
                if !a.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                if i != j && v != T::ZERO {
                    diagonal = false;
                }
                if a > max_abs {
                    max_abs = a;
                }
            }
        }

        let k = m.min(n);
        crate::owned::reserve(&mut self.values.singular_values, k)?;
        if max_abs == T::Real::ZERO {
            self.values.singular_values.clear();
            self.values.singular_values.resize(k, T::Real::ZERO);
            match job {
                None => {}
                Some(SvdJob::Thin) => {
                    self.u_buf.try_resize_with(
                        m,
                        k,
                        |r, c| if r == c { T::ONE } else { T::ZERO },
                    )?;
                    self.v_buf.try_resize_with(
                        n,
                        k,
                        |r, c| if r == c { T::ONE } else { T::ZERO },
                    )?;
                    self.vh_buf.try_resize_with(
                        k,
                        n,
                        |r, c| if r == c { T::ONE } else { T::ZERO },
                    )?;
                }
                Some(SvdJob::Full) => {
                    self.u_buf.try_resize_identity(m)?;
                    self.v_buf.try_resize_identity(n)?;
                    self.vh_buf.try_resize_identity(n)?;
                }
            }
            return Ok(());
        }

        // A diagonal input only needs local phases and sorting. In particular
        // two representable singular values may have an unrepresentable ratio.
        let scale = if diagonal { T::Real::ONE } else { max_abs };
        let scale_t = T::from_real(scale);
        self.work.try_resize_zeros(m.max(n), k)?;
        for r in 0..m.max(n) {
            for c in 0..k {
                let value = if m >= n {
                    mat[(r, c)]
                } else {
                    mat[(c, r)].conj()
                };
                self.work[(r, c)] = if diagonal {
                    if value.imag() != T::Real::ZERO {
                        // The unit phase itself must also be representable.
                        checked_div_field(value, T::from_real(value.abs()))?;
                    }
                    value
                } else {
                    checked_div_field(value, scale_t)?
                };
            }
        }
        let (u_opt, v_opt) = if job.is_none() {
            (None, None)
        } else if m >= n {
            (Some(&mut self.u_buf), Some(&mut self.v_buf))
        } else {
            // The tall work matrix is A^H, so swap the left and right vectors.
            (Some(&mut self.v_buf), Some(&mut self.u_buf))
        };
        compute_tall_svd_in_place(
            &mut self.work,
            scale,
            job,
            u_opt,
            v_opt,
            &mut self.values.singular_values,
            exec,
            stack,
        )?;

        if job.is_some() {
            let (v_rows, v_cols) = self.v_buf.shape();
            let v_view = self.v_buf.view();
            self.vh_buf
                .try_resize_with(v_cols, v_rows, |r, c| v_view[(c, r)].conj())?;
        }

        Ok(())
    }

    /// Singular vector policy for this decomposition.
    #[inline]
    pub fn job(&self) -> SvdJob {
        self.job
    }

    /// Left singular vectors `U` (`m × min(m, n)` for [`SvdJob::Thin`], `m × m` for [`SvdJob::Full`]).
    #[inline]
    pub fn u(&self) -> MatrixView<'_, T> {
        self.u_buf.view()
    }

    /// Right singular vectors `V` (`n × min(m, n)` for [`SvdJob::Thin`], `n × n` for [`SvdJob::Full`]).
    #[inline]
    pub fn v(&self) -> MatrixView<'_, T> {
        self.v_buf.view()
    }

    /// Conjugate-transposed right singular vectors `V^H` (`min(m, n) × n` for [`SvdJob::Thin`],
    /// `n × n` for [`SvdJob::Full`]).
    #[inline]
    pub fn vh(&self) -> MatrixView<'_, T> {
        self.vh_buf.view()
    }

    /// Consume `self` and return `(u, singular_values, vh)`.
    #[inline]
    pub fn into_parts(self) -> SvdParts<T> {
        (self.u_buf, self.values.singular_values, self.vh_buf)
    }

    /// Compute the Moore–Penrose minimum-norm least-squares solution
    /// `X = V_r Σ_r⁻¹ U_rᴴ B`
    /// into caller-supplied `sol` (`n × nrhs`) with **zero heap allocations**, returning the
    /// effective numerical rank `r` retained at threshold `rtol` (or [`SingularValues::default_rtol`]).
    ///
    /// Requires singular vectors ([`SvdJob::Thin`] or [`SvdJob::Full`]).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rtol` is negative or non-finite, `rhs` or `sol` dimensions
    /// mismatch, `rhs` contains non-finite entries, scratch is insufficient, back-projection
    /// overflows ([`SolveError::OutOfRange`]), or execution is cancelled.
    pub fn solve_min_norm_into<'s>(
        &self,
        rhs: MatrixView<'_, T>,
        mut sol: MatrixViewMut<'_, T>,
        rtol: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rtol(rtol)?;
        crate::owned::check_least_squares((self.nrows, self.ncols), rhs.shape(), sol.shape())?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;
        let (u, v) = (self.u(), self.v());
        let (m, n) = (self.nrows, self.ncols);
        let nrhs = rhs.ncols();

        crate::owned::check_finite(rhs)?;

        let eff_rtol = rtol.unwrap_or_else(|| self.default_rtol());
        let rank = self.numerical_rank(eff_rtol);

        for i in 0..n {
            for j in 0..nrhs {
                sol[(i, j)] = T::ZERO;
            }
        }
        if rank == 0 || nrhs == 0 || m == 0 || n == 0 {
            return Ok(rank);
        }

        let (mut w_buf, _) = stack.make_aligned_with::<T>(rank * nrhs, LANE_ALIGN, |_| T::ZERO);
        for j in 0..nrhs {
            for k in 0..rank {
                // Keep both components of U^H b in extended range through
                // division. A common RHS scale can erase the entire projection.
                let mut sum = ProductAccumulator::<T>::new();
                for i in 0..m {
                    let left = u[(i, k)].conj();
                    let right = rhs[(i, j)];
                    if left != T::ZERO && right != T::ZERO {
                        sum.add_product(left, right);
                    }
                }
                let scaled = sum.div_real(self.values.singular_values[k]);
                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                w_buf[k * nrhs + j] = scaled;
            }
        }

        for i in 0..n {
            for j in 0..nrhs {
                let mut acc = ProductAccumulator::<T>::new();
                for k in 0..rank {
                    let vik = v[(i, k)];
                    let wkj = w_buf[k * nrhs + j];
                    if vik != T::ZERO && wkj != T::ZERO {
                        acc.add_product(vik, wkj);
                    }
                }
                let val = acc.rounded();
                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                sol[(i, j)] = val;
            }
        }

        Ok(rank)
    }

    /// Compute and return the owned Moore–Penrose minimum-norm least-squares solution
    /// `X = V_r Σ_r⁻¹ U_rᴴ B` (`n × nrhs`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rtol` is invalid, `rhs` has mismatched rows or non-finite
    /// entries, allocation fails, or back-projection overflows.
    pub fn solve_min_norm(
        &self,
        rhs: MatrixView<'_, T>,
        rtol: Option<T::Real>,
    ) -> Result<Mat<T>, SolveError> {
        crate::owned::check_rtol(rtol)?;
        crate::owned::check_rhs(self.nrows, rhs.shape())?;
        let mut sol = Mat::try_zeros(self.ncols, rhs.ncols())?;

        self.solve_min_norm_into(
            rhs,
            sol.view_mut(),
            rtol,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;
        Ok(sol)
    }

    /// Single-vector convenience wrapper around [`Self::solve_min_norm_into`].
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_min_norm_into`].
    pub fn solve_vec_min_norm_into<'s>(
        &self,
        rhs: VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        rtol: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        self.solve_min_norm_into(rhs.as_matrix(), sol.into_matrix(), rtol, exec, scratch)
    }

    /// Compute the Singular Value Decomposition of `mat` (`m × n`) with internally managed
    /// scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, normalization loses a nonzero
    /// component ([`SolveError::OutOfRange`]), allocation fails, or bidiagonal QR iteration fails
    /// to converge.
    pub fn new(mat: MatrixView<'_, T>, job: SvdJob) -> Result<Self, SolveError> {
        Self::compute(mat, job, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Solve the Moore–Penrose minimum-norm least-squares problem `min_X ‖A X − rhs‖_F`
    /// using [`SingularValues::default_rtol`] and return the owned `n × nrhs` solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` has mismatched rows or non-finite entries, allocation
    /// fails, or back-projection overflows.
    #[inline]
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        self.solve_min_norm(rhs, None)
    }

    /// Solve the Moore–Penrose minimum-norm least-squares problem `min_x ‖A x − rhs‖₂`
    /// using [`SingularValues::default_rtol`] and return the owned length-`n` solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` has mismatched length or non-finite entries, allocation
    /// fails, or back-projection overflows.
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        crate::owned::check_rhs(self.nrows, (rhs.len(), 1))?;
        let mut sol = Col::try_zeros(self.ncols)?;

        self.solve_vec_min_norm_into(
            rhs,
            sol.view_mut(),
            None,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;
        Ok(sol)
    }
}

/// Core allocation-free tall SVD (`m >= n >= 1`) operating in place on normalized `w` (`m × n`).
#[allow(clippy::too_many_arguments)]
fn compute_tall_svd_in_place<T: KernelScalar>(
    w: &mut Mat<T>,
    max_abs: T::Real,
    job: Option<SvdJob>,
    mut u_mat: Option<&mut Mat<T>>,
    mut v_mat: Option<&mut Mat<T>>,
    singular_values: &mut Vec<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = w.shape();
    debug_assert!(m >= n && n >= 1);

    let (mut tau_l, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut tau_r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut work_t, stack) = stack.make_aligned_with::<T>(m, LANE_ALIGN, |_| T::ZERO);
    let (mut d, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
    let (mut e, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);

    // 1. Householder upper-bidiagonalization: `U_0^H * W * V_0 = B_c`.
    for k in 0..n {
        exec.check_cancelled()?;
        let tl = householder_column(w.view_mut(), k, k)?;
        tau_l[k] = tl;
        if k + 1 < n && tl != T::ZERO {
            let (left, right) = w.view_mut().split_at_columns(k + 1)?;
            let v_tail = left.as_view().slice((k + 1)..m, k..(k + 1))?.column(0)?;
            let trailing = right.into_slice(k..m, 0..(n - k - 1))?;
            apply_householder_left(v_tail, tl, trailing, &mut work_t[..(n - k - 1)])?;
        }

        if k + 2 < n {
            let tr = householder_row_conj(w.view_mut(), k, k + 1)?;
            tau_r[k] = tr;
            if tr != T::ZERO && k + 1 < m {
                let (top, bot) = w.view_mut().split_at_rows(k + 1)?;
                let v_tail = top.as_view().slice(k..(k + 1), (k + 2)..n)?.row(0)?;
                let trailing = bot.into_slice(0..(m - k - 1), (k + 1)..n)?;
                apply_householder_right(v_tail, tr.conj(), trailing)?;
            }
        }
    }

    // 2. Materialize U_0 and V_0 if singular vectors were requested, using Compact-WY GEMM for `n >= 64`.
    let use_wy = n >= SVD_WY_THRESHOLD;
    if let Some(ref mut u) = u_mat {
        match job {
            Some(SvdJob::Thin) => {
                u.try_resize_with(m, n, |r, c| if r == c { T::ONE } else { T::ZERO })?
            }
            Some(SvdJob::Full) => u.try_resize_identity(m)?,
            None => {}
        }
        if use_wy {
            apply_wy_sequence_left(
                w.view(),
                &tau_l[..n],
                u.view_mut(),
                false,
                SVD_WY_BLOCK,
                true,
                exec,
                stack,
            )?;
        } else {
            let u_cols = u.ncols();
            for k in (0..n).rev() {
                let coeff = tau_l[k].conj();
                if coeff != T::ZERO {
                    let v_tail = w.view().slice((k + 1)..m, k..(k + 1))?.column(0)?;
                    let dst = u.view_mut().into_slice(k..m, 0..u_cols)?;
                    apply_householder_left(v_tail, coeff, dst, &mut work_t[..u_cols])?;
                }
            }
        }
    }
    if let Some(ref mut v) = v_mat {
        v.try_resize_identity(n)?;
        if n > 2 {
            if use_wy {
                let r_factors = w.view().slice(0..(n - 2), 1..n)?.transpose();
                let v_sub = v.view_mut().into_slice(1..n, 1..n)?;
                apply_wy_sequence_left(
                    r_factors,
                    &tau_r[..(n - 2)],
                    v_sub,
                    false,
                    SVD_WY_BLOCK,
                    true,
                    exec,
                    stack,
                )?;
            } else {
                for k in (0..(n - 2)).rev() {
                    let coeff = tau_r[k].conj();
                    if coeff != T::ZERO {
                        let v_tail = w.view().slice(k..(k + 1), (k + 2)..n)?.row(0)?;
                        let dst = v.view_mut().into_slice((k + 1)..n, 0..n)?;
                        apply_householder_left(v_tail, coeff, dst, &mut work_t[..n])?;
                    }
                }
            }
        }
    }

    // 3. Complex phase diagonalization: reduce `B_c` to a real non-negative bidiagonal core.
    let mut psi = T::ONE;
    for k in 0..n {
        let z = KernelScalar::mul_fast(w[(k, k)], psi);
        let z_abs = z.abs();
        let phi = if z_abs > T::Real::ZERO {
            let p = KernelScalar::div_fast(z, T::from_real(z_abs));
            if p.is_finite() { p } else { T::ONE }
        } else {
            T::ONE
        };
        d[k] = z_abs;

        if let Some(ref mut v) = v_mat
            && psi != T::ONE
        {
            for r in 0..n {
                v[(r, k)] = KernelScalar::mul_fast(v[(r, k)], psi);
            }
        }
        if let Some(ref mut u) = u_mat
            && phi != T::ONE
        {
            for r in 0..m {
                u[(r, k)] = KernelScalar::mul_fast(u[(r, k)], phi);
            }
        }

        if k + 1 < n {
            let g = KernelScalar::mul_fast(phi.conj(), w[(k, k + 1)]);
            let g_abs = g.abs();
            psi = if g_abs > T::Real::ZERO {
                let p = KernelScalar::div_fast(g.conj(), T::from_real(g_abs));
                if p.is_finite() { p } else { T::ONE }
            } else {
                T::ONE
            };
            e[k] = g_abs;
        }
    }
    e[n - 1] = T::Real::ZERO;

    // 4. Implicit Wilkinson-shift Golub–Kahan bidiagonal SVD on `(d[0..n], e[0..n-1])`.
    golub_kahan_real_bidiag(
        &mut d,
        &mut e[..n.saturating_sub(1)],
        u_mat.as_deref_mut(),
        v_mat.as_deref_mut(),
        exec,
    )?;

    // 5. Ensure non-negative singular values, sort descending, and rescale by `max_abs`.
    for k in 0..n {
        if d[k] < T::Real::ZERO {
            d[k] = -d[k];
            if let Some(ref mut u) = u_mat {
                for r in 0..m {
                    u[(r, k)] = -u[(r, k)];
                }
            }
        }
    }

    for i in 0..n.saturating_sub(1) {
        let mut max_idx = i;
        let mut max_val = d[i];
        for (j, &val) in d.iter().enumerate().take(n).skip(i + 1) {
            if val > max_val {
                max_val = val;
                max_idx = j;
            }
        }
        if max_idx != i {
            d.swap(i, max_idx);
            if let Some(ref mut u) = u_mat {
                swap_mat_cols(u, i, max_idx);
            }
            if let Some(ref mut v) = v_mat {
                swap_mat_cols(v, i, max_idx);
            }
        }
    }

    singular_values.clear();
    crate::owned::reserve(singular_values, n)?;
    let s_max = d[0];
    let roundoff_zero = T::Real::EPSILON
        * T::Real::from_usize(m.max(n).max(1).saturating_mul(64)).unwrap_or(T::Real::ONE)
        * s_max;
    for &sv in d.iter().take(n) {
        let scaled = sv * max_abs;
        if !scaled.is_finite() || (sv > roundoff_zero && scaled == T::Real::ZERO) {
            return Err(SolveError::OutOfRange);
        }
        singular_values.push(scaled);
    }

    Ok(())
}

/// Implicit Wilkinson-shift / Demmel–Kahan Golub–Kahan SVD on real upper bidiagonal
/// `(d[0..n], e[0..n-1])` with adaptive downward (`|d[l]| >= |d[q]|`) QR and upward
/// (`|d[l]| < |d[q]|`) QL sweeps (`LAPACK dbdsqr`) for relative accuracy on graded matrices.
fn golub_kahan_real_bidiag<T: KernelScalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    mut u_mat: Option<&mut Mat<T>>,
    mut v_mat: Option<&mut Mat<T>>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = d.len();
    if n <= 1 {
        return Ok(());
    }

    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let max_total_iter = 75 * n.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut prev_block: Option<(usize, usize)> = None;
    let mut downward = true;
    let mut q = n - 1;

    while q > 0 {
        exec.check_cancelled()?;
        for ei in e.iter_mut().take(q) {
            if ei.abs() <= small_num {
                *ei = T::Real::ZERO;
            }
        }
        while q > 0 && e[q - 1] == T::Real::ZERO {
            q -= 1;
        }
        if q == 0 {
            break;
        }

        let mut l = q;
        while l > 0 && e[l - 1] != T::Real::ZERO {
            l -= 1;
        }

        if prev_block != Some((l, q)) {
            downward = d[l].abs() >= d[q].abs();
            prev_block = Some((l, q));
            block_iter = 0;
        }

        // Directional Demmel–Kahan relative convergence test (`dbdsqr`).
        let mut split_any = false;
        if downward {
            let mut mu = d[l].abs();
            for i in l..q {
                let thresh = if block_iter > 30 {
                    eps * (d[i].abs() + d[i + 1].abs())
                } else {
                    (eps * mu).max(small_num)
                };
                if e[i].abs() <= thresh {
                    e[i] = T::Real::ZERO;
                    split_any = true;
                }
                let denom = mu + e[i].abs();
                mu = if denom > T::Real::ZERO {
                    d[i + 1].abs() * KernelScalar::div_fast(mu, denom)
                } else {
                    T::Real::ZERO
                };
            }
        } else {
            let mut mu = d[q].abs();
            for i in (l..q).rev() {
                let thresh = if block_iter > 30 {
                    eps * (d[i].abs() + d[i + 1].abs())
                } else {
                    (eps * mu).max(small_num)
                };
                if e[i].abs() <= thresh {
                    e[i] = T::Real::ZERO;
                    split_any = true;
                }
                let denom = mu + e[i].abs();
                mu = if denom > T::Real::ZERO {
                    d[i].abs() * KernelScalar::div_fast(mu, denom)
                } else {
                    T::Real::ZERO
                };
            }
        }
        if split_any {
            continue;
        }

        total_iter += 1;
        block_iter += 1;
        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let mut local_scale = T::Real::ZERO;
        let mut min_d = d[l].abs();
        for i in l..=q {
            let di = d[i].abs();
            local_scale = local_scale.max(di);
            min_d = min_d.min(di);
            if i < q {
                local_scale = local_scale.max(e[i].abs());
            }
        }

        // Demmel–Kahan lower bound `smin` on the smallest singular value of `B[l..=q, l..=q]`.
        let mut mu_s = d[l].abs();
        let mut smin = mu_s;
        for j in (l + 1)..=q {
            let denom = mu_s + e[j - 1].abs();
            mu_s = if denom > T::Real::ZERO {
                d[j].abs() * KernelScalar::div_fast(mu_s, denom)
            } else {
                T::Real::ZERO
            };
            smin = smin.min(mu_s);
        }
        let len_f = T::Real::from_usize(q - l + 1).unwrap_or(T::Real::ONE);
        let dk_thresh = (eps * KernelScalar::div_fast(smin, len_f.sqrt())).max(small_num);

        // Near-zero diagonal decoupling: decouple `e[i]` cleanly via Givens rotations whenever
        // `|d[i]|` is negligible relative to both its row/column off-diagonals or `dk_thresh`.
        let mut decoupled = false;
        for i in l..q {
            let adj_off = if i > l {
                e[i - 1].abs().min(e[i].abs())
            } else {
                T::Real::ZERO
            };
            let d_tol = dk_thresh.max(eps * adj_off);
            if d[i].abs() <= d_tol {
                d[i] = T::Real::ZERO;
                let mut bulge = e[i];
                e[i] = T::Real::ZERO;
                for k in (i + 1)..=q {
                    if bulge == T::Real::ZERO {
                        break;
                    }
                    let (rot, r) = Givens::<T::Real>::lartg(d[k], bulge);
                    d[k] = r;
                    if k < q {
                        bulge = -rot.s * e[k];
                        e[k] = rot.c * e[k];
                    }
                    if let Some(ref mut u) = u_mat {
                        let rows = u.nrows();
                        Givens::<T>::from_real(rot.c, rot.s).apply_cols(
                            u.view_mut(),
                            i,
                            k,
                            0..rows,
                        );
                    }
                }
                decoupled = true;
                break;
            }
        }
        if decoupled {
            continue;
        }

        if d[q].abs() <= dk_thresh {
            d[q] = T::Real::ZERO;
            let mut bulge = e[q - 1];
            e[q - 1] = T::Real::ZERO;
            for k in (l..q).rev() {
                if bulge == T::Real::ZERO {
                    break;
                }
                let (rot, r) = Givens::<T::Real>::lartg(d[k], bulge);
                d[k] = r;
                if k > l {
                    bulge = -rot.s * e[k - 1];
                    e[k - 1] = rot.c * e[k - 1];
                }
                if let Some(ref mut v) = v_mat {
                    let rows = v.nrows();
                    Givens::<T>::from_real(rot.c, rot.s).adjoint().apply_cols(
                        v.view_mut(),
                        k,
                        q,
                        0..rows,
                    );
                }
            }
            continue;
        }

        let use_zero_shift = block_iter.is_multiple_of(12)
            || min_d <= eps.sqrt() * local_scale
            || smin <= eps.sqrt() * local_scale;

        if downward {
            if use_zero_shift {
                let mut cr = T::Real::ONE;
                let mut cl = T::Real::ONE;
                let mut sl = T::Real::ZERO;
                for k in l..q {
                    let (rot_r, r) = Givens::<T::Real>::lartg(d[k] * cr, e[k]);
                    cr = rot_r.c;
                    let sr = rot_r.s;
                    if k > l {
                        e[k - 1] = sl * r;
                    }
                    let (rot_l, dk_new) = Givens::<T::Real>::lartg(cl * r, d[k + 1] * sr);
                    cl = rot_l.c;
                    sl = rot_l.s;
                    d[k] = dk_new;
                    if let Some(ref mut v) = v_mat {
                        let rows = v.nrows();
                        Givens::<T>::from_real(cr, sr).adjoint().apply_cols(
                            v.view_mut(),
                            k,
                            k + 1,
                            0..rows,
                        );
                    }
                    if let Some(ref mut u) = u_mat {
                        let rows = u.nrows();
                        Givens::<T>::from_real(cl, sl).adjoint().apply_cols(
                            u.view_mut(),
                            k,
                            k + 1,
                            0..rows,
                        );
                    }
                }
                let tail = d[q] * cr;
                d[q] = tail * cl;
                e[q - 1] = tail * sl;
                continue;
            }

            // Downward implicit Golub–Kahan QR sweep (`l -> q`, shift from trailing 2x2 at `q`).
            let f_prev = if q - 1 > l { e[q - 2] } else { T::Real::ZERO };
            let s_norm = d[q - 1]
                .abs()
                .max(d[q].abs())
                .max(e[q - 1].abs())
                .max(f_prev.abs())
                .max(d[l].abs())
                .max(e[l].abs());

            let (mut y, mut z) = {
                let dq1 = KernelScalar::div_fast(d[q - 1], s_norm);
                let dq = KernelScalar::div_fast(d[q], s_norm);
                let eq1 = KernelScalar::div_fast(e[q - 1], s_norm);
                let fp = KernelScalar::div_fast(f_prev, s_norm);

                let t11 = dq1 * dq1 + fp * fp;
                let t22 = dq * dq + eq1 * eq1;
                let t12 = dq1 * eq1;
                let delta = (t11 - t22) * T::Real::from_f64(0.5);
                let hypot_dt = delta.hypot(t12);
                let mu_s = if hypot_dt == T::Real::ZERO {
                    t22
                } else {
                    let denom = if delta >= T::Real::ZERO {
                        delta + hypot_dt
                    } else {
                        delta - hypot_dt
                    };
                    t22 - KernelScalar::div_fast(t12 * t12, denom)
                };

                let dl = KernelScalar::div_fast(d[l], s_norm);
                let el = KernelScalar::div_fast(e[l], s_norm);
                (dl * dl - mu_s, dl * el)
            };

            for k in l..q {
                let (rot_r, rr) = Givens::<T::Real>::lartg(y, z);
                let (cr, sr) = (rot_r.c, rot_r.s);
                if k > l {
                    e[k - 1] = rr;
                }
                let dk = d[k];
                let ek = e[k];
                let dk1 = d[k + 1];
                let f = cr * dk + sr * ek;
                e[k] = -sr * dk + cr * ek;
                let g = sr * dk1;
                d[k + 1] = cr * dk1;
                if let Some(ref mut v) = v_mat {
                    let rows = v.nrows();
                    Givens::<T>::from_real(cr, sr).adjoint().apply_cols(
                        v.view_mut(),
                        k,
                        k + 1,
                        0..rows,
                    );
                }

                let (rot_l, rl) = Givens::<T::Real>::lartg(f, g);
                let (cl, sl) = (rot_l.c, rot_l.s);
                d[k] = rl;
                let ek_cur = e[k];
                let dk1_cur = d[k + 1];
                let f_next = cl * ek_cur + sl * dk1_cur;
                d[k + 1] = -sl * ek_cur + cl * dk1_cur;
                e[k] = f_next;
                if k + 1 < q {
                    let ek1 = e[k + 1];
                    z = sl * ek1;
                    e[k + 1] = cl * ek1;
                    y = f_next;
                }
                if let Some(ref mut u) = u_mat {
                    let rows = u.nrows();
                    Givens::<T>::from_real(cl, sl).adjoint().apply_cols(
                        u.view_mut(),
                        k,
                        k + 1,
                        0..rows,
                    );
                }
            }
        } else {
            if use_zero_shift {
                let mut cr = T::Real::ONE;
                let mut cl = T::Real::ONE;
                let mut sl = T::Real::ZERO;
                for k in ((l + 1)..=q).rev() {
                    let (rot_r, r) = Givens::<T::Real>::lartg(d[k] * cr, e[k - 1]);
                    cr = rot_r.c;
                    let sr = rot_r.s;
                    if k < q {
                        e[k] = sl * r;
                    }
                    let (rot_l, dk_new) = Givens::<T::Real>::lartg(cl * r, d[k - 1] * sr);
                    cl = rot_l.c;
                    sl = rot_l.s;
                    d[k] = dk_new;
                    if let Some(ref mut u) = u_mat {
                        let rows = u.nrows();
                        Givens::<T>::from_real(cr, sr).apply_cols(u.view_mut(), k - 1, k, 0..rows);
                    }
                    if let Some(ref mut v) = v_mat {
                        let rows = v.nrows();
                        Givens::<T>::from_real(cl, sl).apply_cols(v.view_mut(), k - 1, k, 0..rows);
                    }
                }
                let tail = d[l] * cr;
                d[l] = tail * cl;
                e[l] = tail * sl;
                continue;
            }

            // Upward implicit Golub–Kahan QL sweep (`q -> l`, shift from leading 2x2 at `l`).
            let f_next_lead = if l + 1 < q { e[l + 1] } else { T::Real::ZERO };
            let s_norm = d[l + 1]
                .abs()
                .max(d[l].abs())
                .max(e[l].abs())
                .max(f_next_lead.abs())
                .max(d[q].abs())
                .max(e[q - 1].abs());

            let (mut y, mut z) = {
                let dl1 = KernelScalar::div_fast(d[l + 1], s_norm);
                let dl = KernelScalar::div_fast(d[l], s_norm);
                let el = KernelScalar::div_fast(e[l], s_norm);
                let fnl = KernelScalar::div_fast(f_next_lead, s_norm);

                let t11 = dl1 * dl1 + fnl * fnl;
                let t22 = dl * dl + el * el;
                let t12 = dl1 * el;
                let delta = (t11 - t22) * T::Real::from_f64(0.5);
                let hypot_dt = delta.hypot(t12);
                let mu_s = if hypot_dt == T::Real::ZERO {
                    t22
                } else {
                    let denom = if delta >= T::Real::ZERO {
                        delta + hypot_dt
                    } else {
                        delta - hypot_dt
                    };
                    t22 - KernelScalar::div_fast(t12 * t12, denom)
                };

                let dq = KernelScalar::div_fast(d[q], s_norm);
                let eq1 = KernelScalar::div_fast(e[q - 1], s_norm);
                (dq * dq - mu_s, dq * eq1)
            };

            for k in ((l + 1)..=q).rev() {
                let (rot_r, rr) = Givens::<T::Real>::lartg(y, z);
                let (cr, sr) = (rot_r.c, rot_r.s);
                if k < q {
                    e[k] = rr;
                }
                let dk = d[k];
                let ek1 = e[k - 1];
                let dkm1 = d[k - 1];
                let f = cr * dk + sr * ek1;
                e[k - 1] = -sr * dk + cr * ek1;
                let g = sr * dkm1;
                d[k - 1] = cr * dkm1;
                if let Some(ref mut u) = u_mat {
                    let rows = u.nrows();
                    Givens::<T>::from_real(cr, sr).apply_cols(u.view_mut(), k - 1, k, 0..rows);
                }

                let (rot_l, rl) = Givens::<T::Real>::lartg(f, g);
                let (cl, sl) = (rot_l.c, rot_l.s);
                d[k] = rl;
                let ek1_cur = e[k - 1];
                let dkm1_cur = d[k - 1];
                let f_next = cl * ek1_cur + sl * dkm1_cur;
                d[k - 1] = -sl * ek1_cur + cl * dkm1_cur;
                e[k - 1] = f_next;
                if k - 1 > l {
                    let ek2 = e[k - 2];
                    z = sl * ek2;
                    e[k - 2] = cl * ek2;
                    y = f_next;
                }
                if let Some(ref mut v) = v_mat {
                    let rows = v.nrows();
                    Givens::<T>::from_real(cl, sl).apply_cols(v.view_mut(), k - 1, k, 0..rows);
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn swap_mat_cols<T: Copy>(mat: &mut Mat<T>, c1: usize, c2: usize) {
    let nrows = mat.nrows();
    for r in 0..nrows {
        let tmp = mat[(r, c1)];
        mat[(r, c1)] = mat[(r, c2)];
        mat[(r, c2)] = tmp;
    }
}

/// Reusable factor storage for [`Svd`]. Only a successful update yields a factor.
pub struct SvdWorkspace<T: KernelScalar> {
    factor: Svd<T>,
    valid_svd: bool,
    valid_values: bool,
}
/// A factor borrowed until the next mutable use of the workspace.
pub type SvdRef<'a, T> = &'a Svd<T>;

impl<T: KernelScalar> Default for SvdWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SvdWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: Svd::empty(),
            valid_svd: false,
            valid_values: false,
        }
    }

    /// Borrow the last valid full/thin SVD, if any.
    #[inline]
    pub fn current(&self) -> Option<SvdRef<'_, T>> {
        self.valid_svd.then_some(&self.factor)
    }

    /// Borrow the last valid singular values (from either [`Self::compute`] or [`Self::compute_values`]).
    #[inline]
    pub fn current_values(&self) -> Option<&SingularValues<T>> {
        self.valid_values.then_some(&self.factor.values)
    }

    /// Compute only singular values, reusing the workspace on subsequent calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// normalization loses a nonzero component ([`SolveError::OutOfRange`]), allocation fails,
    /// execution is cancelled, or bidiagonal QR iteration fails to converge.
    pub fn compute_values<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<&SingularValues<T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        let stack = scratch.try_as_stack(SingularValues::<T>::compute_scratch_req(
            mat.nrows(),
            mat.ncols(),
            exec,
        ))?;
        self.valid_svd = false;
        self.valid_values = false;
        self.factor.compute_into(mat, None, exec, stack)?;
        self.valid_values = true;
        Ok(&self.factor.values)
    }

    /// Reuse storage and check scratch before any buffers are overwritten.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// normalization loses a nonzero component ([`SolveError::OutOfRange`]), allocation fails,
    /// execution is cancelled, or bidiagonal QR iteration fails to converge.
    pub fn compute<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        job: SvdJob,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<SvdRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        let stack = scratch.try_as_stack(Svd::<T>::compute_scratch_req(
            mat.nrows(),
            mat.ncols(),
            job,
            exec,
        ))?;
        self.valid_svd = false;
        self.valid_values = false;
        self.factor.compute_into(mat, Some(job), exec, stack)?;
        self.valid_svd = true;
        self.valid_values = true;
        Ok(&self.factor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemBuffer;

    #[test]
    fn svd_tiny_scale_rank_deficient_matrices_do_not_error_out_of_range() {
        // Rank-1 matrices scaled near `MIN_POSITIVE` whose roundoff-sized trailing singular
        // values underflow to `0.0` when multiplied back by `max_abs`.
        let scale64 = 1e-308_f64;
        let a64 = Mat::from_row_major_vec(
            3,
            3,
            vec![
                1.0 * scale64,
                2.0 * scale64,
                3.0 * scale64,
                2.0 * scale64,
                4.0 * scale64,
                6.0 * scale64,
                3.0 * scale64,
                6.0 * scale64,
                9.0 * scale64,
            ],
        )
        .unwrap();
        let mut buf64 = MemBuffer::new(Svd::<f64>::compute_scratch_req(
            3,
            3,
            SvdJob::Thin,
            Executor::Seq,
        ));
        let svd64 = Svd::compute(
            a64.view(),
            SvdJob::Thin,
            Executor::Seq,
            MemStack::new(&mut buf64),
        )
        .expect("tiny-scale rank-deficient f64 matrix must succeed");
        let s64 = svd64.singular_values();
        assert!((s64[0] - 14.0 * scale64).abs() <= 1e-13 * 14.0 * scale64);
        assert!(s64[1] <= 1e-13 * s64[0]);
        assert!(s64[2] <= 1e-13 * s64[0]);

        let scale32 = 1e-37_f32;
        let a32 = Mat::from_row_major_vec(
            2,
            2,
            vec![scale32, 2.0 * scale32, 2.0 * scale32, 4.0 * scale32],
        )
        .unwrap();
        let mut buf32 = MemBuffer::new(Svd::<f32>::compute_scratch_req(
            2,
            2,
            SvdJob::Thin,
            Executor::Seq,
        ));
        let svd32 = Svd::compute(
            a32.view(),
            SvdJob::Thin,
            Executor::Seq,
            MemStack::new(&mut buf32),
        )
        .expect("tiny-scale rank-deficient f32 matrix must succeed");
        let s32 = svd32.singular_values();
        assert!((s32[0] - 5.0 * scale32).abs() <= 1e-5 * 5.0 * scale32);
        assert!(s32[1] <= 1e-5 * s32[0]);
    }
}
