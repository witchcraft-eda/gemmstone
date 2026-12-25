//! Blocked Householder LQ factorization with Compact WY trailing updates (`A = L * Q`).
//!
//! Supports arbitrary rectangular systems (`m ≤ n` square/underdetermined and tall `m > n`) for
//! `f32`, `f64`, `Complex<f32>`, and `Complex<f64>` without forming normal equations, providing
//! direct minimum-Euclidean-norm solves (`min ‖X‖_F` subject to `A X = B`) for full-row-rank
//! underdetermined systems.
use crate::col::Col;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::householder::{
    apply_householder_left, apply_householder_right, apply_wy_block_left, build_wy_t,
    householder_row_conj, wy_scratch_req,
};
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::{
    DirectWorkspace, ExecContext, Executor, Factorization, Float, KernelScalar, LANE_ALIGN,
    MatrixView, MatrixViewMut, MemStack, Scratch, StackReq, VectorView, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req};

const LQ_BLOCK: usize = 64;
const LQ_WY_MIN_DIM: usize = 16;

/// Householder LQ factorization (`A = L * Q`) for general `m × n` matrices.
///
/// - `factors` stores the lower-triangular/lower-trapezoidal factor `L` (`m × min(m, n)`) on and
///   below the diagonal (`i >= j`), and the tails of the `k = min(m, n)` unit-diagonal-implicit
///   right Householder reflector vectors `v_i` in the strict upper triangle of rows `0..k`
///   (`factors[i, (i + 1)..n]`).
/// - `tau` holds the `k = min(m, n)` reflector scalars such that each elementary reflector is
///   `H_i = I - tau[i] * v_i * v_i^H`, satisfying `A * H_0^H * ... * H_{k-1}^H = L`,
///   `Q = H_{k-1} * ... * H_0`, and `Q^H = H_0^H * ... * H_{k-1}^H`.
///
/// Reuse storage through [`LqWorkspace`].
#[derive(Clone, Debug)]
pub struct Lq<T: KernelScalar> {
    factors: Mat<T>,
    tau: Vec<T>,
}

fn check_wide(m: usize, n: usize) -> Result<(), SolveError> {
    if m > n {
        return Err(SolveError::DimensionMismatch {
            expected: (m, m),
            actual: (m, n),
        });
    }

    Ok(())
}

impl<T: KernelScalar> Lq<T> {
    /// Construct an empty [`Lq<T>`] workspace ready for [`LqWorkspace::factor`] with **zero heap
    /// allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            factors: Mat::empty(),
            tau: Vec::new(),
        }
    }
}

impl<T: KernelScalar> Lq<T> {
    /// Scratch memory required for [`Lq::factor`], [`LqWorkspace::factor`], or
    /// [`Lq::factor_in_place`].
    pub fn factor_scratch_req(m: usize, n: usize, exec: Executor<'_>) -> StackReq {
        let k = m.min(n);

        if k == 0 || m <= LQ_BLOCK {
            return StackReq::EMPTY;
        }

        let nb = LQ_BLOCK.min(k);
        let trailing_rows = m - nb;

        wy_right_scratch_req::<T>(trailing_rows, n, nb, exec)
    }

    /// Scratch memory required for [`Lq::apply_q_left_in_place`] on an `n × nrhs` matrix.
    pub fn apply_q_left_scratch_req(
        m: usize,
        n: usize,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let k = m.min(n);

        if k == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let nb = LQ_BLOCK.min(k);

        if k > LQ_BLOCK || (k >= LQ_WY_MIN_DIM && nrhs >= LQ_WY_MIN_DIM) {
            wy_scratch_req::<T>(n, nb, nrhs, exec)
        } else {
            StackReq::new_aligned::<T>(nrhs, LANE_ALIGN)
        }
    }

    /// Scratch memory required for [`Lq::apply_q_right_in_place`] on an `nrows × n` matrix.
    pub fn apply_q_right_scratch_req(
        m: usize,
        n: usize,
        nrows: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let k = m.min(n);

        if k == 0 || nrows == 0 {
            return StackReq::EMPTY;
        }

        let nb = LQ_BLOCK.min(k);

        if k > LQ_BLOCK || (k >= LQ_WY_MIN_DIM && nrows >= LQ_WY_MIN_DIM) {
            wy_right_scratch_req::<T>(nrows, n, nb, exec)
        } else {
            StackReq::EMPTY
        }
    }

    /// Scratch memory required for full-row-rank [`Lq::solve_min_norm_in_place`],
    /// [`Lq::solve_min_norm_into`], [`Lq::solve_min_norm`], [`Lq::apply_q_left_in_place`], or
    /// [`Lq::apply_q_right_in_place`].
    pub fn solve_scratch_req(m: usize, n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        let k = m.min(n);

        if k == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, k, nrhs, exec);
        let q_left_req = Self::apply_q_left_scratch_req(m, n, nrhs, exec);
        let q_right_req = Self::apply_q_right_scratch_req(m, n, nrhs, exec);

        trsm_req.or(q_left_req).or(q_right_req)
    }

    /// Factorize `mat` (`m × n`) with internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, allocation fails, or a
    /// Householder reflection fails.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::factor(mat, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Factorize `mat` (`m × n`) into an owned [`Lq<T>`] without retaining a clone of `mat`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// allocation fails, a Householder reflection fails, or execution is cancelled.
    pub fn factor<'s>(
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        let mut workspace = LqWorkspace::new();
        workspace.factor(mat, (exec, scratch.into()))?;
        Ok(workspace.factor)
    }

    /// Factorize `mat` (`m × n`) into `self`, reusing internal `factors` and `tau` buffers
    /// with **zero heap allocations** whenever capacities are `>= (m * n, min(m, n))`.
    pub(crate) fn factor_into(
        &mut self,
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let k = mat.nrows().min(mat.ncols());

        self.factors.try_resize_and_copy_from(mat)?;
        crate::owned::reserve(&mut self.tau, k)?;
        self.tau.clear();
        self.tau.resize(k, T::ZERO);
        Self::factor_in_place(self.factors.view_mut(), &mut self.tau, exec, stack)?;

        Ok(())
    }

    /// Factorize `mat` (`m × n`) in place with **zero heap allocations**.
    ///
    /// Writes `L` on and below the diagonal (`i >= j`), right Householder reflector tails in the
    /// strict upper triangle of rows `0..min(m, n)`, and reflector coefficients into `tau`
    /// (`tau.len() == min(m, n)`). Fixed scratch can be empty, in which case the unblocked
    /// algorithm runs.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `tau.len() != mat.nrows().min(mat.ncols())`, `mat` contains
    /// non-finite entries, growable scratch allocation fails, a Householder reflection fails, or
    /// execution is cancelled.
    pub fn factor_in_place<'s>(
        mat: MatrixViewMut<'_, T>,
        tau: &mut [T],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (m, n) = mat.shape();
        let k = m.min(n);

        if tau.len() != k {
            return Err(SolveError::DimensionMismatch {
                expected: (k, 1),
                actual: (tau.len(), 1),
            });
        }

        if k == 0 {
            return Ok(());
        }

        let mut scratch = scratch.into();
        let req = match scratch {
            Scratch::Fixed(_) => StackReq::EMPTY,
            Scratch::Growable(_) => Self::factor_scratch_req(m, n, exec),
        };
        let stack = scratch.try_as_stack(req)?;

        for i in 0..m {
            for j in 0..n {
                if !mat[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        if m <= LQ_BLOCK || !stack.can_hold(Self::factor_scratch_req(m, n, exec)) {
            return lq_unblocked_panel(mat, tau);
        }

        lq_blocked(mat, tau, exec, stack)
    }

    /// Number of rows in the input matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.factors.nrows()
    }

    /// Number of columns in the input matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.factors.ncols()
    }

    /// Input dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        self.factors.shape()
    }

    /// Packed lower-triangular/trapezoidal `L` on and below the diagonal and right Householder
    /// reflector tails above the diagonal of the leading `min(m, n)` rows.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        self.factors.view()
    }

    /// One Householder coefficient per reflector (`len == min(m, n)`) in factorization order.
    #[inline]
    pub fn tau(&self) -> &[T] {
        &self.tau
    }

    /// Materialize the explicit `m × min(m, n)` lower-triangular/lower-trapezoidal factor `L`
    /// (`m × m` when `m <= n`).
    pub fn l_mat(&self) -> Mat<T> {
        let (m, n) = self.shape();
        let k = m.min(n);

        Mat::from_fn(m, k, |r, c| {
            if r >= c {
                self.factors[(r, c)]
            } else {
                T::ZERO
            }
        })
    }

    /// Materialize the thin `min(m, n) × n` unitary/orthogonal factor `Q`, satisfying
    /// `L * Q == A` and `Q * Q^H == I_{min(m, n)}`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if allocating `Q` or temporary scratch fails, or if applying the
    /// Householder reflectors encounters a non-finite entry.
    pub fn q_mat(&self) -> Result<Mat<T>, SolveError> {
        let (m, n) = self.shape();
        let k = m.min(n);
        let mut q = Mat::try_from_fn(k, n, |r, c| if r == c { T::ONE } else { T::ZERO })?;

        if k == 0 {
            return Ok(q);
        }

        self.apply_q_right_in_place(
            q.view_mut(),
            ConjTrans::NoTrans,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;

        Ok(q)
    }

    /// Apply `op(Q)` (`Q`, `Q^T`, or `Q^H`) from the left in place (`rhs <- op(Q) * rhs`) to an
    /// `n × nrhs` matrix with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows() != self.ncols()`, `rhs` contains non-finite entries,
    /// scratch is insufficient, applying the reflectors fails, or execution is cancelled.
    pub fn apply_q_left_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rhs(self.ncols(), rhs.shape())?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::apply_q_left_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;

        apply_q_left_in_place_raw(self.factors.view(), &self.tau, rhs, trans, exec, stack)
    }

    /// Apply `op(Q)` (`Q`, `Q^T`, or `Q^H`) from the right in place (`mat <- mat * op(Q)`) to a
    /// `p × n` matrix with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat.ncols() != self.ncols()`, `mat` contains non-finite entries,
    /// scratch is insufficient, applying the reflectors fails, or execution is cancelled.
    pub fn apply_q_right_in_place<'s>(
        &self,
        mat: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if mat.ncols() != self.ncols() {
            return Err(SolveError::DimensionMismatch {
                expected: (mat.nrows(), self.ncols()),
                actual: mat.shape(),
            });
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::apply_q_right_scratch_req(
            self.nrows(),
            self.ncols(),
            mat.nrows(),
            exec,
        ))?;

        apply_q_right_in_place_raw(self.factors.view(), &self.tau, mat, trans, exec, stack)
    }

    /// Solve the full-row-rank minimum-norm problem `min ‖X‖_F` subject to `A X = B` (`m <= n`)
    /// in place with **zero heap allocations**.
    ///
    /// On entry, `rhs` has shape `n × nrhs` with `B` stored in the top `m` rows (`rhs[0..m, :]`).
    /// On success, all `n` rows of `rhs` contain the minimum-Euclidean-norm solution `X`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m > n`, `rhs.nrows() != self.ncols()`, `rhs[0..m, :]` contains
    /// non-finite entries, `L` is numerically rank-deficient, scratch is insufficient, the
    /// triangular solve or reflector application fails, or execution is cancelled.
    pub fn solve_min_norm_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (m, n) = self.shape();
        check_wide(m, n)?;
        crate::owned::check_rhs(n, rhs.shape())?;

        let nrhs = rhs.ncols();
        let top_rhs = rhs.as_view().slice(0..m, 0..nrhs)?;
        check_min_norm_solve(self.factors.view(), &self.tau, top_rhs)?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(m, n, nrhs, exec))?;

        solve_min_norm_full_rank(self.factors.view(), &self.tau, rhs, exec, stack)
    }

    /// Solve the full-row-rank minimum-norm problem `min ‖X‖_F` subject to `A X = B` (`m <= n`)
    /// from `rhs` (`m × nrhs`) into caller-supplied `sol` (`n × nrhs`) with **zero heap
    /// allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m > n`, `rhs` or `sol` dimensions mismatch, `rhs` contains
    /// non-finite entries, `L` is numerically rank-deficient, scratch is insufficient, the
    /// triangular solve or reflector application fails, or execution is cancelled.
    pub fn solve_min_norm_into<'s>(
        &self,
        rhs: MatrixView<'_, T>,
        mut sol: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (m, n) = self.shape();
        check_wide(m, n)?;
        crate::owned::check_least_squares((m, n), rhs.shape(), sol.shape())?;

        let nrhs = rhs.ncols();
        check_min_norm_solve(self.factors.view(), &self.tau, rhs)?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(m, n, nrhs, exec))?;

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        if m > 0 {
            sol.slice_mut(0..m, 0..nrhs)?.copy_from(rhs)?;
        }

        solve_min_norm_full_rank(self.factors.view(), &self.tau, sol, exec, stack)
    }

    /// Solve the full-row-rank minimum-norm problem `min ‖X‖_F` subject to `A X = B` (`m <= n`)
    /// and return the owned `n × nrhs` solution matrix `X`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m > n`, `rhs` has mismatched rows or non-finite entries, `L` is
    /// numerically rank-deficient, allocation fails, scratch is insufficient, execution is
    /// cancelled, or the solve fails.
    pub fn solve_min_norm<'s>(
        &self,
        rhs: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Mat<T>, SolveError> {
        exec.check_cancelled()?;
        let (m, n) = self.shape();
        check_wide(m, n)?;
        crate::owned::check_rhs(m, rhs.shape())?;

        let mut sol = Mat::try_zeros(n, rhs.ncols())?;
        self.solve_min_norm_into(rhs, sol.view_mut(), exec, scratch)?;

        Ok(sol)
    }

    /// Solve the full-row-rank minimum-norm problem `min ‖X‖_F` subject to `A X = rhs` (`m <= n`)
    /// with internally managed scratch memory on [`Executor::Seq`] and return the owned `n × nrhs`
    /// solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m > n`, `rhs` has mismatched rows or non-finite entries, `L` is
    /// numerically rank-deficient, allocation fails, or the solve fails.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        self.solve_min_norm(rhs, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Solve the full-row-rank minimum-norm problem `min ‖x‖₂` subject to `A x = rhs` (`m <= n`)
    /// with internally managed scratch memory on [`Executor::Seq`] and return the owned length-`n`
    /// solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m > n`, `rhs` has mismatched length or non-finite entries, `L`
    /// is numerically rank-deficient, allocation fails, or the solve fails.
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        let (m, n) = self.shape();
        check_wide(m, n)?;
        crate::owned::check_rhs(m, (rhs.len(), 1))?;

        let mut sol = Col::try_zeros(n)?;
        self.solve_min_norm_into(
            rhs.as_matrix(),
            sol.as_mat_view_mut(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;

        Ok(sol)
    }
}

/// Solve `min ‖X‖_F` subject to `A X = B` (`m <= n`) directly from caller-owned LQ factors
/// (`factors`, `tau`) in place inside `rhs` (`n × nrhs`, with `B` in the top `m` rows).
///
/// # Errors
/// Returns [`SolveError`] if `factors` has more rows than columns, `tau` or `rhs` dimensions
/// mismatch, any input contains non-finite entries, `L` is numerically rank-deficient, the
/// triangular solve or reflector application fails, or execution is cancelled.
pub fn solve_min_norm_raw<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let (m, n) = factors.shape();
    check_wide(m, n)?;
    crate::owned::check_rhs(n, rhs.shape())?;

    let top_rhs = rhs.as_view().slice(0..m, 0..rhs.ncols())?;
    check_min_norm_solve(factors, tau, top_rhs)?;

    solve_min_norm_full_rank(factors, tau, rhs, exec, stack)
}

fn check_min_norm_solve<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    rhs_top: MatrixView<'_, T>,
) -> Result<(), SolveError> {
    let (m, n) = factors.shape();
    check_wide(m, n)?;

    if tau.len() != m {
        return Err(SolveError::DimensionMismatch {
            expected: (m, 1),
            actual: (tau.len(), 1),
        });
    }

    crate::owned::check_rhs(m, rhs_top.shape())?;

    if tau.iter().any(|tk| !tk.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    crate::owned::check_finite(rhs_top)?;

    if m == 0 || rhs_top.ncols() == 0 {
        return Ok(());
    }

    let mut max_diag = T::Real::ZERO;

    for i in 0..m {
        let v = factors[(i, i)];

        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let a = v.abs();

        if a > max_diag {
            max_diag = a;
        }
    }

    let scale = T::Real::from_usize(n.max(1).saturating_mul(8)).ok_or(SolveError::OutOfRange)?;
    let rtol = T::Real::EPSILON * scale;
    let rank_tol = rtol * max_diag;

    if max_diag == T::Real::ZERO || (0..m).any(|i| factors[(i, i)].abs() <= rank_tol) {
        let rank = (0..m).filter(|&i| factors[(i, i)].abs() > rank_tol).count();
        return Err(SolveError::rank_deficient(rank, m));
    }

    Ok(())
}

fn solve_min_norm_full_rank<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = factors.shape();
    let nrhs = rhs.ncols();

    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    for j in 0..nrhs {
        for i in m..n {
            rhs[(i, j)] = T::ZERO;
        }
    }

    if m == 0 {
        return Ok(());
    }

    // 1. Solve L * Y = B in the top `m` rows.
    let l_mat = factors.slice(0..m, 0..m)?;
    let top_rhs = rhs.slice_mut(0..m, 0..nrhs)?;
    trsm(
        OpSide::Left,
        Side::Lower,
        Diag::NonUnit,
        ConjTrans::NoTrans,
        l_mat,
        top_rhs,
        exec,
        stack,
    )?;

    // 2. Apply Q^H from the left to [Y; 0] to form the minimum-norm solution X = Q^H [Y; 0].
    apply_q_left_in_place_raw(factors, tau, rhs, ConjTrans::ConjTrans, exec, stack)
}

fn lq_unblocked_panel<T: KernelScalar>(
    mut panel: MatrixViewMut<'_, T>,
    tau: &mut [T],
) -> Result<(), SolveError> {
    let (m, n) = panel.shape();
    let k_max = m.min(n);

    for (k, slot) in tau.iter_mut().enumerate().take(k_max) {
        let t = householder_row_conj(panel.reborrow(), k, k)?;
        *slot = t;

        if k + 1 < m && t != T::ZERO {
            let (top, bottom) = panel.reborrow().split_at_rows(k + 1)?;
            let v_tail = top.as_view().slice(k..(k + 1), (k + 1)..n)?.row(0)?;
            let trailing = bottom.into_slice(0..(m - k - 1), k..n)?;
            apply_householder_right(v_tail, t.conj(), trailing)?;
        }
    }

    Ok(())
}

fn lq_blocked<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    tau: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();
    let k_max = m.min(n);

    for step in (0..k_max).step_by(LQ_BLOCK) {
        exec.check_cancelled()?;
        let kb = LQ_BLOCK.min(k_max - step);

        // 1. Panel LQ on mat[step..step+kb, step..n].
        {
            let panel = mat.slice_mut(step..step + kb, step..n)?;
            lq_unblocked_panel(panel, &mut tau[step..step + kb])?;
        }

        // 2. Blocked Compact WY trailing update on mat[step+kb..m, step..n] via GEMM + Executor.
        if step + kb < m {
            let (_, mut active) = mat.reborrow().split_at_columns(step)?;
            let (_, mut rows) = active.reborrow().split_at_rows(step)?;
            let (panel_mut, trailing) = rows.reborrow().split_at_rows(kb)?;
            apply_wy_block_right(
                panel_mut.as_view(),
                &tau[step..step + kb],
                trailing,
                true,
                exec,
                stack,
            )?;
        }
    }

    Ok(())
}

fn wy_right_scratch_req<T: KernelScalar>(
    nr: usize,
    rem_n: usize,
    kb: usize,
    exec: Executor<'_>,
) -> StackReq {
    let t_req = StackReq::new_aligned::<T>(kb.saturating_mul(kb), LANE_ALIGN);
    let v_req = StackReq::new_aligned::<T>(rem_n.saturating_mul(kb), LANE_ALIGN);
    let w_req = StackReq::new_aligned::<T>(nr.saturating_mul(kb), LANE_ALIGN);
    let w2_req = StackReq::new_aligned::<T>(nr.saturating_mul(kb), LANE_ALIGN);
    let g1 = gemm_scratch_req::<T>(nr, rem_n, kb, exec);
    let g2 = gemm_scratch_req::<T>(nr, kb, kb, exec);
    let g3 = gemm_scratch_req::<T>(nr, kb, rem_n, exec);

    t_req
        .and(v_req)
        .and(w_req)
        .and(w2_req)
        .and(g1.or(g2).or(g3))
}

/// Apply Compact-WY right block reflector `Q_b^H = I - V * T * V^H` (`apply_qh == true`) or
/// `Q_b = I - V * T^H * V^H` (`apply_qh == false`) from the right to `dst` (`nr × rem_n`),
/// where `panel` (`kb × rem_n`) stores the `kb` reflector vectors in its strict upper triangle.
fn apply_wy_block_right<T: KernelScalar>(
    panel: MatrixView<'_, T>,
    tau: &[T],
    dst: MatrixViewMut<'_, T>,
    apply_qh: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let (kb, rem_n) = panel.shape();
    let nr = dst.nrows();

    if dst.ncols() != rem_n {
        return Err(SolveError::DimensionMismatch {
            expected: (nr, rem_n),
            actual: dst.shape(),
        });
    }

    if rem_n < kb || tau.len() < kb {
        return Err(SolveError::DimensionMismatch {
            expected: (kb, kb),
            actual: panel.shape(),
        });
    }

    if nr == 0 || rem_n == 0 || kb == 0 {
        return Ok(());
    }

    let mut scratch = Scratch::Fixed(stack);
    let stack = scratch.try_as_stack(wy_right_scratch_req::<T>(nr, rem_n, kb, exec))?;

    let (mut t_buf, stack) = stack.make_aligned_with::<T>(kb * kb, LANE_ALIGN, |_| T::ZERO);
    build_wy_t(panel.transpose(), tau, &mut t_buf, kb)?;

    // Materialize unit-lower-triangular V (`rem_n × kb`) where column `c` is reflector `v_c`.
    let (v_buf, stack) = stack.make_aligned_with::<T>(rem_n * kb, LANE_ALIGN, |idx| {
        let r = idx / kb;
        let c = idx % kb;

        if r > c {
            panel[(c, r)]
        } else if r == c {
            T::ONE
        } else {
            T::ZERO
        }
    });
    let v_view = MatrixView::from_row_major(&v_buf, rem_n, kb)?;

    let (mut w_buf, stack) = stack.make_aligned_with::<T>(nr * kb, LANE_ALIGN, |_| T::ZERO);
    let (mut w2_buf, stack) = stack.make_aligned_with::<T>(nr * kb, LANE_ALIGN, |_| T::ZERO);

    // 1. W = C * V (`nr × kb`)
    {
        let w_mut = MatrixViewMut::from_row_major(&mut w_buf, nr, kb)?;
        gemm(
            dst.as_view(),
            v_view,
            w_mut,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    }

    // 2. W2 = W * (T if apply_qh else T^H) (`nr × kb`)
    {
        let t_view = MatrixView::from_row_major(&t_buf, kb, kb)?;
        let w_view = MatrixView::from_row_major(&w_buf, nr, kb)?;
        let w2_mut = MatrixViewMut::from_row_major(&mut w2_buf, nr, kb)?;
        let (t_op, conj_t) = if apply_qh {
            (t_view, Conj::No)
        } else {
            (t_view.transpose(), Conj::Yes)
        };
        gemm_conj(
            w_view,
            Conj::No,
            t_op,
            conj_t,
            w2_mut,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    }

    // 3. C -= W2 * V^H (`nr × rem_n`)
    let w2_view = MatrixView::from_row_major(&w2_buf, nr, kb)?;
    gemm_conj(
        w2_view,
        Conj::No,
        v_view.transpose(),
        Conj::Yes,
        dst,
        Accum::Add,
        -T::ONE,
        exec,
        stack,
    )?;

    Ok(())
}

fn validate_lq_reflectors<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
) -> Result<usize, SolveError> {
    let (m, n) = factors.shape();
    let k_max = m.min(n);

    if tau.len() < k_max {
        return Err(SolveError::DimensionMismatch {
            expected: (k_max, 1),
            actual: (tau.len(), 1),
        });
    }

    for &tk in &tau[..k_max] {
        if !tk.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    for k in 0..k_max {
        if tau[k] != T::ZERO {
            for c in (k + 1)..n {
                if !factors[(k, c)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }
    }

    Ok(k_max)
}

fn apply_q_left_in_place_raw<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = factors.ncols();
    let nc = rhs.ncols();

    if rhs.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nc),
            actual: rhs.shape(),
        });
    }

    let k_max = validate_lq_reflectors(factors, tau)?;
    crate::owned::check_finite(rhs.as_view())?;

    if k_max == 0 || nc == 0 {
        return Ok(());
    }

    // For complex `Trans`, use the identity `Q^T B = conj(Q^H conj(B))`.
    let conj_wrap = !T::IS_REAL && trans == ConjTrans::Trans;
    let apply_qh = trans != ConjTrans::NoTrans;

    if conj_wrap {
        for v in rhs.iter_mut() {
            *v = v.conj();
        }
    }

    let result = apply_q_left_core(
        factors,
        &tau[..k_max],
        rhs.reborrow(),
        apply_qh,
        exec,
        stack,
    );

    if conj_wrap {
        for v in rhs.iter_mut() {
            *v = v.conj();
        }
    }

    result
}

fn apply_q_left_core<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut rhs: MatrixViewMut<'_, T>,
    apply_qh: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = factors.ncols();
    let k_max = tau.len();
    let nc = rhs.ncols();
    let nb = LQ_BLOCK.min(k_max);
    let can_block = (k_max > LQ_BLOCK || (k_max >= LQ_WY_MIN_DIM && nc >= LQ_WY_MIN_DIM))
        && stack.can_hold(wy_scratch_req::<T>(n, nb, nc, exec));

    if can_block {
        if apply_qh {
            // Q^H * rhs = H_0^H * ... * H_{k-1}^H * rhs -> reverse block order, Q_b^H = I - V T V^H.
            let num_blocks = k_max.div_ceil(LQ_BLOCK);

            for b in (0..num_blocks).rev() {
                exec.check_cancelled()?;
                let step = b * LQ_BLOCK;
                let kb = LQ_BLOCK.min(k_max - step);
                let panel = factors.slice(step..step + kb, step..n)?;
                let dst = rhs.slice_mut(step..n, 0..nc)?;
                apply_wy_block_left(
                    panel.transpose(),
                    &tau[step..step + kb],
                    dst,
                    false,
                    exec,
                    stack,
                )?;
            }
        } else {
            // Q * rhs = H_{k-1} * ... * H_0 * rhs -> forward block order, Q_b = I - V T^H V^H.
            for step in (0..k_max).step_by(LQ_BLOCK) {
                exec.check_cancelled()?;
                let kb = LQ_BLOCK.min(k_max - step);
                let panel = factors.slice(step..step + kb, step..n)?;
                let dst = rhs.slice_mut(step..n, 0..nc)?;
                apply_wy_block_left(
                    panel.transpose(),
                    &tau[step..step + kb],
                    dst,
                    true,
                    exec,
                    stack,
                )?;
            }
        }

        return Ok(());
    }

    let work_req = StackReq::new_aligned::<T>(nc, LANE_ALIGN);

    if stack.can_hold(work_req) {
        let (mut work, _) = stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);
        apply_unblocked_q_left_loop(factors, tau, rhs, apply_qh, &mut work)
    } else {
        apply_unblocked_q_left_loop(factors, tau, rhs, apply_qh, &mut [])
    }
}

fn apply_unblocked_q_left_loop<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut rhs: MatrixViewMut<'_, T>,
    apply_qh: bool,
    work: &mut [T],
) -> Result<(), SolveError> {
    let n = factors.ncols();
    let k_max = tau.len();
    let nc = rhs.ncols();

    if apply_qh {
        for step in (0..k_max).rev() {
            let tk_conj = tau[step].conj();

            if tk_conj != T::ZERO {
                let v_tail = factors.slice(step..(step + 1), (step + 1)..n)?.row(0)?;
                let dst = rhs.slice_mut(step..n, 0..nc)?;
                apply_householder_left(v_tail, tk_conj, dst, work)?;
            }
        }
    } else {
        for (step, &tk) in tau.iter().enumerate().take(k_max) {
            if tk != T::ZERO {
                let v_tail = factors.slice(step..(step + 1), (step + 1)..n)?.row(0)?;
                let dst = rhs.slice_mut(step..n, 0..nc)?;
                apply_householder_left(v_tail, tk, dst, work)?;
            }
        }
    }

    Ok(())
}

fn apply_q_right_in_place_raw<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut mat: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = factors.ncols();
    let nr = mat.nrows();

    if mat.ncols() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (nr, n),
            actual: mat.shape(),
        });
    }

    let k_max = validate_lq_reflectors(factors, tau)?;
    crate::owned::check_finite(mat.as_view())?;

    if k_max == 0 || nr == 0 {
        return Ok(());
    }

    // For complex `Trans`, use the identity `M Q^T = conj(conj(M) Q^H)`.
    let conj_wrap = !T::IS_REAL && trans == ConjTrans::Trans;
    let apply_qh = trans != ConjTrans::NoTrans;

    if conj_wrap {
        for v in mat.iter_mut() {
            *v = v.conj();
        }
    }

    let result = apply_q_right_core(
        factors,
        &tau[..k_max],
        mat.reborrow(),
        apply_qh,
        exec,
        stack,
    );

    if conj_wrap {
        for v in mat.iter_mut() {
            *v = v.conj();
        }
    }

    result
}

fn apply_q_right_core<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut mat: MatrixViewMut<'_, T>,
    apply_qh: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = factors.ncols();
    let k_max = tau.len();
    let nr = mat.nrows();
    let nb = LQ_BLOCK.min(k_max);
    let can_block = (k_max > LQ_BLOCK || (k_max >= LQ_WY_MIN_DIM && nr >= LQ_WY_MIN_DIM))
        && stack.can_hold(wy_right_scratch_req::<T>(nr, n, nb, exec));

    if can_block {
        if apply_qh {
            // M * Q^H = M * H_0^H * ... * H_{k-1}^H -> forward block order.
            for step in (0..k_max).step_by(LQ_BLOCK) {
                exec.check_cancelled()?;
                let kb = LQ_BLOCK.min(k_max - step);
                let panel = factors.slice(step..step + kb, step..n)?;
                let dst = mat.slice_mut(0..nr, step..n)?;
                apply_wy_block_right(panel, &tau[step..step + kb], dst, true, exec, stack)?;
            }
        } else {
            // M * Q = M * H_{k-1} * ... * H_0 -> reverse block order.
            let num_blocks = k_max.div_ceil(LQ_BLOCK);

            for b in (0..num_blocks).rev() {
                exec.check_cancelled()?;
                let step = b * LQ_BLOCK;
                let kb = LQ_BLOCK.min(k_max - step);
                let panel = factors.slice(step..step + kb, step..n)?;
                let dst = mat.slice_mut(0..nr, step..n)?;
                apply_wy_block_right(panel, &tau[step..step + kb], dst, false, exec, stack)?;
            }
        }

        return Ok(());
    }

    apply_unblocked_q_right_loop(factors, tau, mat, apply_qh)
}

fn apply_unblocked_q_right_loop<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut mat: MatrixViewMut<'_, T>,
    apply_qh: bool,
) -> Result<(), SolveError> {
    let n = factors.ncols();
    let k_max = tau.len();
    let nr = mat.nrows();

    if apply_qh {
        for (step, &tk) in tau.iter().enumerate().take(k_max) {
            let tk_conj = tk.conj();

            if tk_conj != T::ZERO {
                let v_tail = factors.slice(step..(step + 1), (step + 1)..n)?.row(0)?;
                let dst = mat.slice_mut(0..nr, step..n)?;
                apply_householder_right(v_tail, tk_conj, dst)?;
            }
        }
    } else {
        for step in (0..k_max).rev() {
            let tk = tau[step];

            if tk != T::ZERO {
                let v_tail = factors.slice(step..(step + 1), (step + 1)..n)?.row(0)?;
                let dst = mat.slice_mut(0..nr, step..n)?;
                apply_householder_right(v_tail, tk, dst)?;
            }
        }
    }

    Ok(())
}

/// Reusable factor storage for [`Lq`]. Only a successful update yields a factor.
pub struct LqWorkspace<T: KernelScalar> {
    factor: Lq<T>,
    valid: bool,
}

/// A factor borrowed until the next mutable use of the workspace.
pub type LqRef<'a, T> = &'a Lq<T>;

impl<T: KernelScalar> Default for LqWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> LqWorkspace<T> {
    /// Create empty factor storage with **zero heap allocations**.
    pub const fn new() -> Self {
        Self {
            factor: Lq::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<LqRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `mat` (`m × n`) reusing workspace storage with **zero heap allocations** on warm
    /// calls whenever capacities are sufficient, checking scratch before overwriting buffers.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// allocation fails, a Householder reflection fails, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<LqRef<'_, T>, SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        let (m, n) = mat.shape();
        let stack = scratch.try_as_stack(Lq::<T>::factor_scratch_req(m, n, exec))?;

        self.valid = false;
        self.factor.factor_into(mat, exec, stack)?;
        self.valid = true;

        Ok(&self.factor)
    }
}

impl<T: KernelScalar> DirectWorkspace for LqWorkspace<T> {
    type Scalar = T;
    type Input<'a> = MatrixView<'a, T>;
    type Factor = Lq<T>;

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

impl<T: KernelScalar> Factorization<T> for Lq<T> {
    fn dim(&self) -> usize {
        self.nrows()
    }

    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req(self.nrows(), self.ncols(), nrhs, exec)
    }

    fn solve_with_scratch(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if self.nrows() != self.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.nrows();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, rhs.ncols()),
                actual: rhs.shape(),
            });
        }

        check_min_norm_solve(self.factors.view(), &self.tau, rhs.as_view())?;
        let stack = scratch.try_as_stack(Self::solve_scratch_req(n, n, rhs.ncols(), exec))?;

        if n == 0 || rhs.ncols() == 0 {
            return Ok(());
        }

        match mode {
            ConjTrans::NoTrans => {
                solve_min_norm_full_rank(self.factors.view(), &self.tau, rhs, exec, stack)
            }
            ConjTrans::ConjTrans => {
                apply_q_left_in_place_raw(
                    self.factors.view(),
                    &self.tau,
                    rhs.reborrow(),
                    ConjTrans::NoTrans,
                    exec,
                    stack,
                )?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::ConjTrans,
                    self.factors.view(),
                    rhs,
                    exec,
                    stack,
                )
            }
            ConjTrans::Trans => {
                if T::IS_REAL {
                    apply_q_left_in_place_raw(
                        self.factors.view(),
                        &self.tau,
                        rhs.reborrow(),
                        ConjTrans::NoTrans,
                        exec,
                        stack,
                    )?;
                    return trsm(
                        OpSide::Left,
                        Side::Lower,
                        Diag::NonUnit,
                        ConjTrans::Trans,
                        self.factors.view(),
                        rhs,
                        exec,
                        stack,
                    );
                }

                // `A^T X = B` is equivalent to `A^H conj(X) = conj(B)`.
                for v in rhs.iter_mut() {
                    *v = v.conj();
                }

                let res = apply_q_left_in_place_raw(
                    self.factors.view(),
                    &self.tau,
                    rhs.reborrow(),
                    ConjTrans::NoTrans,
                    exec,
                    stack,
                )
                .and_then(|()| {
                    trsm(
                        OpSide::Left,
                        Side::Lower,
                        Diag::NonUnit,
                        ConjTrans::ConjTrans,
                        self.factors.view(),
                        rhs.reborrow(),
                        exec,
                        stack,
                    )
                });

                for v in rhs.iter_mut() {
                    *v = v.conj();
                }

                res
            }
        }
    }
}
