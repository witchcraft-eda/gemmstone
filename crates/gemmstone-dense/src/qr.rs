//! Blocked Householder QR factorization with Compact WY trailing updates (`Q = I - Y T Y^H`).
//!
//! Supports arbitrary rectangular systems (`m ≥ n` and underdetermined `m < n`) for `f32`, `f64`,
//! `Complex<f32>`, and `Complex<f64>` without forming normal equations.
use crate::col::Col;
use crate::col_piv_qr::ColPivQr;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::householder::{
    apply_householder_left, apply_wy_block_left, householder_column, wy_scratch_req,
};
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::{
    Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq,
    VectorView, Zero,
};

pub(crate) const QR_BLOCK: usize = 64;
pub(crate) const QR_WY_MIN_COLS: usize = 16;

/// Householder QR factorization (`A = Q * R`) for general `m × n` matrices.
///
/// `factors` stores the upper-trapezoidal factor `R` (`min(m, n) × n`) on and above its diagonal
/// and the unit-diagonal-implicit Householder vectors below the diagonal of its leading
/// `min(m, n)` columns; `tau` holds reflector scalars (`len == min(m, n)`).
///
/// Full-rank least-squares solves require `m ≥ n`. For underdetermined minimum-norm solves, use
/// `Lq`; for rank-deficient problems, prefer [`ColPivQr`]. See [`Qr::rank_scratch_req`] for
/// diagnostic storage.
///
/// Reuse storage through [`QrWorkspace`].
#[derive(Clone, Debug)]
pub struct Qr<T: KernelScalar> {
    factors: Mat<T>,
    tau: Vec<T>,
}

fn check_tall(m: usize, n: usize) -> Result<(), SolveError> {
    if m < n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: (m, n),
        });
    }
    Ok(())
}

impl<T: KernelScalar> Qr<T> {
    /// Construct an empty [`Qr<T>`] workspace ready for [`QrWorkspace::factor`] with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            factors: Mat::empty(),
            tau: Vec::new(),
        }
    }
}

impl<T: KernelScalar> Qr<T> {
    /// Scratch memory required for [`Qr::factor`], [`QrWorkspace::factor`], or [`Qr::factor_in_place`].
    pub fn factor_scratch_req(m: usize, n: usize, exec: Executor<'_>) -> StackReq {
        let k = m.min(n);

        if k == 0 {
            return StackReq::EMPTY;
        }

        if n <= QR_BLOCK {
            return StackReq::new_aligned::<T>(n, LANE_ALIGN);
        }

        let nb = QR_BLOCK.min(k);
        let trailing = n - nb;
        let panel_work = StackReq::new_aligned::<T>(nb, LANE_ALIGN);

        panel_work.and(wy_scratch_req::<T>(m, nb, trailing, exec))
    }

    /// Worst-case scratch for diagnosing a rank-deficient triangular factor.
    ///
    /// An early zero pivot can hide independent columns to its right. When
    /// that happens the solver pivots the remaining columns to report the
    /// rank. Growable scratch expands on demand. For fixed storage combine
    /// `solve_scratch_req(...).or(rank_scratch_req(n, exec))` to guarantee
    /// a rank diagnostic even in the worst case.
    pub fn rank_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        if n <= 2 {
            return StackReq::EMPTY;
        }
        let cols = n - 1;
        StackReq::new::<T>(n.saturating_mul(cols))
            .and(StackReq::new::<T>(cols))
            .and(StackReq::new::<usize>(cols))
            .and(ColPivQr::<T>::factor_scratch_req(n, cols, exec))
    }

    /// Scratch memory required for full-rank [`Qr::solve_least_squares_in_place`],
    /// [`Qr::solve_least_squares_into`], [`Qr::apply_q_conj_trans_in_place`],
    /// or [`Qr::apply_q_in_place`]. See [`Qr::rank_scratch_req`] for singular inputs.
    pub fn solve_scratch_req(m: usize, n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        let k = m.min(n);

        if k == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let nb = QR_BLOCK.min(k);
        let wy_req = if k > QR_BLOCK || (k >= QR_WY_MIN_COLS && nrhs >= QR_WY_MIN_COLS) {
            wy_scratch_req::<T>(m, nb, nrhs, exec)
        } else {
            StackReq::new_aligned::<T>(nrhs, LANE_ALIGN)
        };
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, k, nrhs, exec);
        let rhs_copy_req = StackReq::new_aligned::<T>(m.saturating_mul(nrhs), LANE_ALIGN);

        rhs_copy_req.and(wy_req.or(trsm_req))
    }

    /// Factorize `mat` (`m × n`) into an owned [`Qr<T>`] without retaining a clone of `mat`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// allocation fails, a Householder reflection fails, or execution is cancelled.
    pub fn factor<'s>(
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        let mut workspace = QrWorkspace::new();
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
    /// Fixed scratch can be empty, in which case the unblocked algorithm runs.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `tau.len() != mat.nrows().min(mat.ncols())`, `mat` contains
    /// non-finite entries, a Householder reflection fails, or execution is cancelled.
    pub fn factor_in_place<'s>(
        mat: MatrixViewMut<'_, T>,
        tau: &mut [T],
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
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
            gemmstone_core::Scratch::Fixed(_) => StackReq::EMPTY,
            gemmstone_core::Scratch::Growable(_) => Self::factor_scratch_req(m, n, exec),
        };
        let stack = scratch.try_as_stack(req)?;

        for i in 0..m {
            for j in 0..n {
                if !mat[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        if n <= QR_BLOCK || !stack.can_hold(Self::factor_scratch_req(m, n, exec)) {
            let work_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);

            if stack.can_hold(work_req) {
                let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
                return qr_unblocked_panel(mat, tau, &mut work);
            }

            return qr_unblocked_panel(mat, tau, &mut []);
        }

        qr_blocked(mat, tau, exec, stack)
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

    /// Packed upper-trapezoidal `R` (`min(m, n) × n`) and Householder vectors below the
    /// diagonal of the leading `min(m, n)` columns.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        self.factors.view()
    }

    /// One Householder coefficient per reflector (`len == min(m, n)`) in factorization order.
    #[inline]
    pub fn tau(&self) -> &[T] {
        &self.tau
    }

    /// Apply `Q^H` from the left in place (`rhs <- Q^H * rhs`) with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows() != self.nrows()`, scratch is insufficient, applying
    /// the reflectors fails, or execution is cancelled.
    pub fn apply_q_conj_trans_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;
        apply_q_in_place_raw(self.factors.view(), &self.tau, rhs, true, exec, stack)
    }

    /// Apply `Q` from the left in place (`rhs <- Q * rhs`) with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows() != self.nrows()`, scratch is insufficient, applying
    /// the reflectors fails, or execution is cancelled.
    pub fn apply_q_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;
        apply_q_in_place_raw(self.factors.view(), &self.tau, rhs, false, exec, stack)
    }

    /// Solve the full-rank linear least-squares problem `min_X ‖A X − B‖_F` in place
    /// using the supplied scratch. See [`Qr::rank_scratch_req`] for singular inputs.
    ///
    /// On entry, `rhs` has shape `m × nrhs` containing `B`.
    /// On success, the top `n × nrhs` rows of `rhs` contain the least-squares solution `X`,
    /// and the remaining `(m - n) × nrhs` rows contain the orthogonal residual components
    /// (whose Frobenius norm equals `‖A X − B‖_F`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m < n`, `rhs` has mismatched rows or non-finite entries, the
    /// factor is numerically rank-deficient, scratch is insufficient, the triangular solve fails,
    /// or execution is cancelled.
    pub fn solve_least_squares_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let factors = self.factors.view();
        check_solve(factors, &self.tau, rhs.as_view(), exec, scratch.reborrow())?;

        let stack = scratch.try_as_stack(Self::solve_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;
        solve_full_rank(factors, &self.tau, rhs, exec, stack)
    }

    /// Solve the full-rank linear least-squares problem `min_X ‖A X − B‖_F` (`m >= n`)
    /// from `rhs` (`m × nrhs`) into caller-supplied `sol` (`n × nrhs`).
    /// See [`Qr::rank_scratch_req`] for singular inputs.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m < n`, `rhs` or `sol` dimensions mismatch, `rhs` contains
    /// non-finite entries, the factor is numerically rank-deficient, scratch is insufficient, the
    /// triangular solve fails, or execution is cancelled.
    pub fn solve_least_squares_into<'s>(
        &self,
        rhs: MatrixView<'_, T>,
        mut sol: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        check_tall(self.nrows(), self.ncols())?;
        crate::owned::check_least_squares(self.shape(), rhs.shape(), sol.shape())?;

        let mut scratch = scratch.into();
        let factors = self.factors.view();
        check_solve(factors, &self.tau, rhs, exec, scratch.reborrow())?;

        let (m, n) = factors.shape();
        let nrhs = rhs.ncols();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(m, n, nrhs, exec))?;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let (mut work_buf, sub_stack) =
            stack.make_aligned_with::<T>(m * nrhs, LANE_ALIGN, |idx| rhs[(idx / nrhs, idx % nrhs)]);
        let mut work = MatrixViewMut::from_row_major(&mut work_buf, m, nrhs)?;
        solve_full_rank(factors, &self.tau, work.reborrow(), exec, sub_stack)?;
        let x_top = work.as_view().slice(0..n, 0..nrhs)?;
        sol.copy_from(x_top)?;
        Ok(())
    }

    /// Solve the full-rank linear least-squares problem `min_X ‖A X − B‖_F` (`m >= n`)
    /// and return the owned `n × nrhs` solution matrix `X`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m < n`, `rhs` has mismatched rows or non-finite entries, the
    /// factor is rank-deficient, allocation fails, scratch is insufficient, execution is
    /// cancelled, or the solve fails.
    pub fn solve_least_squares<'s>(
        &self,
        rhs: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Mat<T>, SolveError> {
        exec.check_cancelled()?;
        let (m, n) = self.shape();
        check_tall(m, n)?;
        crate::owned::check_rhs(m, rhs.shape())?;

        let mut sol = Mat::try_zeros(n, rhs.ncols())?;
        self.solve_least_squares_into(rhs, sol.view_mut(), exec, scratch)?;

        Ok(sol)
    }

    /// Factorize `mat` (`m × n`) with internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, allocation fails, or a
    /// Householder reflection fails.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::factor(mat, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Solve the full-rank linear least-squares problem `min_X ‖A X − rhs‖_F` (`m >= n`)
    /// and return the owned `n × nrhs` solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m < n`, `rhs` has mismatched rows or non-finite entries, the
    /// factor is rank-deficient, allocation fails, or the triangular solve fails.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        self.solve_least_squares(rhs, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Solve the full-rank linear least-squares problem `min_x ‖A x − rhs‖₂` (`m >= n`)
    /// and return the owned length-`n` solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `m < n`, `rhs` has mismatched length or non-finite entries, the
    /// factor is rank-deficient, allocation fails, or the triangular solve fails.
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        let (m, n) = self.shape();
        check_tall(m, n)?;
        crate::owned::check_rhs(m, (rhs.len(), 1))?;

        let mut sol = Col::try_zeros(n)?;
        self.solve_least_squares_into(
            rhs.as_matrix(),
            sol.as_mat_view_mut(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;

        Ok(sol)
    }
}

// A zero pivot in unpivoted QR can hide independent columns to its right.
// Pivot only the unresolved trailing triangle, excluding Householder vectors.
fn deficient_rank<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    first: usize,
    rtol: T::Real,
    max_diag: T::Real,
    exec: Executor<'_>,
    mut scratch: gemmstone_core::Scratch<'_>,
) -> Result<usize, SolveError> {
    let n = factors.ncols();
    let rows = n - first;
    let cols = rows - 1;
    if cols == 0 || (first + 1..n).all(|j| (first..=j).all(|i| factors[(i, j)] == T::ZERO)) {
        return Ok(first);
    }
    if cols == 1 {
        let norm = crate::col_piv_qr::column_norm2(factors.slice(0..n, 0..n)?, first, n - 1)?;
        return Ok(first + usize::from(norm > rtol * max_diag));
    }

    // The failed column is already below the threshold. Only later columns
    // can contribute rank beyond the leading nonsingular block.
    let stack = scratch.try_as_stack(Qr::<T>::rank_scratch_req(rows, exec))?;
    let (mut data, stack) = stack.make_with::<T>(rows * cols, |idx| {
        let i = first + idx % rows;
        let j = first + 1 + idx / rows;
        if i <= j { factors[(i, j)] } else { T::ZERO }
    });
    let (mut tau, stack) = stack.make_with::<T>(cols, |_| T::ZERO);
    let (mut perm, stack) = stack.make_with::<usize>(cols, |_| 0);
    let mut r = MatrixViewMut::from_col_major(&mut data, rows, cols)?;

    ColPivQr::factor_in_place(r.reborrow(), &mut tau, &mut perm, exec, stack)?;
    let cutoff = rtol * max_diag.max(r[(0, 0)].abs());
    let additional = (0..cols).take_while(|&i| r[(i, i)].abs() > cutoff).count();
    Ok(first + additional)
}

/// Solve `min_X ‖A X − B‖_F` directly from caller-owned QR factors (`factors`, `tau`).
/// See [`Qr::rank_scratch_req`] for singular inputs.
///
/// # Errors
/// Returns [`SolveError`] if `factors` has fewer rows than columns, `tau` or `rhs` dimensions
/// mismatch, any input contains non-finite entries, the factor is rank-deficient, `stack` is
/// insufficient, the triangular solve fails, or execution is cancelled.
pub fn solve_least_squares_raw<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    check_solve(factors, tau, rhs.as_view(), exec, (&mut *stack).into())?;
    solve_full_rank(factors, tau, rhs, exec, stack)
}

fn check_solve<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    rhs: MatrixView<'_, T>,
    exec: Executor<'_>,
    scratch: gemmstone_core::Scratch<'_>,
) -> Result<(), SolveError> {
    let (m, n) = factors.shape();
    check_tall(m, n)?;
    if tau.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (tau.len(), 1),
        });
    }
    crate::owned::check_rhs(m, rhs.shape())?;
    if tau.iter().any(|tk| !tk.is_finite()) {
        return Err(SolveError::NonFinite);
    }
    crate::owned::check_finite(rhs)?;
    if n == 0 || rhs.ncols() == 0 {
        return Ok(());
    }

    // Check R's diagonal for numerical rank deficiency.
    let mut max_diag = T::Real::ZERO;
    for i in 0..n {
        let v = factors[(i, i)];
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
        let a = v.abs();
        if a > max_diag {
            max_diag = a;
        }
    }
    let scale = T::Real::from_usize(m.max(1).saturating_mul(8)).ok_or(SolveError::OutOfRange)?;
    let rtol = T::Real::EPSILON * scale;
    let rank_tol = rtol * max_diag;
    if let Some(first) = (0..n).find(|&i| factors[(i, i)].abs() <= rank_tol) {
        let rank = deficient_rank(factors, first, rtol, max_diag, exec, scratch)?;
        return Err(SolveError::rank_deficient(rank, n));
    }

    Ok(())
}

fn solve_full_rank<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = factors.ncols();
    if n == 0 || rhs.ncols() == 0 {
        return Ok(());
    }

    // 1. rhs <- Q^H * rhs
    apply_q_in_place_raw(factors, tau, rhs.reborrow(), true, exec, stack)?;

    // 2. Solve R * X = (Q^H * rhs)[0..n, :]
    let r_mat = factors.slice(0..n, 0..n)?;
    let top_rhs = rhs.slice_mut(0..n, 0..rhs.ncols())?;
    trsm(
        OpSide::Left,
        Side::Upper,
        Diag::NonUnit,
        ConjTrans::NoTrans,
        r_mat,
        top_rhs,
        exec,
        stack,
    )
}

/// Unblocked Householder QR on a general `m × n` panel.
pub(crate) fn qr_unblocked_panel<T: KernelScalar>(
    mut panel: MatrixViewMut<'_, T>,
    tau: &mut [T],
    work: &mut [T],
) -> Result<(), SolveError> {
    let (m, n) = panel.shape();
    let k_max = m.min(n);

    for (k, slot) in tau.iter_mut().enumerate().take(k_max) {
        let t = householder_column(panel.reborrow(), k, k)?;
        *slot = t;

        if k + 1 < n && t != T::ZERO {
            let (left, right) = panel.reborrow().split_at_columns(k + 1)?;
            let v_tail = left.as_view().slice((k + 1)..m, k..(k + 1))?.column(0)?;
            let trailing = right.into_slice(k..m, 0..(n - k - 1))?;
            apply_householder_left(v_tail, t, trailing, work)?;
        }
    }

    Ok(())
}

fn qr_blocked<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    tau: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();
    let k_max = m.min(n);
    let nb = QR_BLOCK.min(k_max);
    let (mut panel_work, stack) = stack.make_aligned_with::<T>(nb, LANE_ALIGN, |_| T::ZERO);

    for k in (0..k_max).step_by(QR_BLOCK) {
        exec.check_cancelled()?;
        let kb = QR_BLOCK.min(k_max - k);

        // 1. Panel QR on mat[k..m, k..k+kb]
        {
            let panel = mat.slice_mut(k..m, k..k + kb)?;
            qr_unblocked_panel(panel, &mut tau[k..k + kb], &mut panel_work[..kb])?;
        }

        // 2. Blocked Compact WY trailing update on mat[k..m, k+kb..n] via GEMM + Executor
        if k + kb < n {
            let (_, mut active) = mat.reborrow().split_at_rows(k)?;
            let (_, mut cols) = active.reborrow().split_at_columns(k)?;
            let (panel_mut, trailing) = cols.reborrow().split_at_columns(kb)?;
            apply_wy_block_left(
                panel_mut.as_view(),
                &tau[k..k + kb],
                trailing,
                true,
                exec,
                stack,
            )?;
        }
    }

    Ok(())
}

pub(crate) fn apply_q_in_place_raw<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut rhs: MatrixViewMut<'_, T>,
    conj_trans: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = factors.shape();
    let k_max = m.min(n);
    let nc = rhs.ncols();

    if rhs.nrows() != m {
        return Err(SolveError::DimensionMismatch {
            expected: (m, nc),
            actual: rhs.shape(),
        });
    }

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

    for j in 0..nc {
        for i in 0..m {
            if !rhs[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    for k in 0..k_max {
        if tau[k] != T::ZERO {
            for r in (k + 1)..m {
                if !factors[(r, k)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }
    }

    if k_max == 0 || nc == 0 {
        return Ok(());
    }

    let nb = QR_BLOCK.min(k_max);
    let can_block = (k_max > QR_BLOCK || (k_max >= QR_WY_MIN_COLS && nc >= QR_WY_MIN_COLS))
        && stack.can_hold(wy_scratch_req::<T>(m, nb, nc, exec));

    if can_block {
        if conj_trans {
            for k in (0..k_max).step_by(QR_BLOCK) {
                exec.check_cancelled()?;
                let kb = QR_BLOCK.min(k_max - k);
                let panel = factors.slice(k..m, k..k + kb)?;
                let dst = rhs.slice_mut(k..m, 0..nc)?;
                apply_wy_block_left(panel, &tau[k..k + kb], dst, true, exec, stack)?;
            }
        } else {
            let num_blocks = k_max.div_ceil(QR_BLOCK);

            for b in (0..num_blocks).rev() {
                exec.check_cancelled()?;
                let k = b * QR_BLOCK;
                let kb = QR_BLOCK.min(k_max - k);
                let panel = factors.slice(k..m, k..k + kb)?;
                let dst = rhs.slice_mut(k..m, 0..nc)?;
                apply_wy_block_left(panel, &tau[k..k + kb], dst, false, exec, stack)?;
            }
        }

        return Ok(());
    }

    let work_req = StackReq::new_aligned::<T>(nc, LANE_ALIGN);

    if stack.can_hold(work_req) {
        let (mut work, _) = stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);
        apply_unblocked_q_loop(factors, &tau[..k_max], rhs, conj_trans, &mut work)
    } else {
        apply_unblocked_q_loop(factors, &tau[..k_max], rhs, conj_trans, &mut [])
    }
}

fn apply_unblocked_q_loop<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut rhs: MatrixViewMut<'_, T>,
    conj_trans: bool,
    work: &mut [T],
) -> Result<(), SolveError> {
    let (m, n) = factors.shape();
    let k_max = m.min(n);
    let nc = rhs.ncols();

    if conj_trans {
        for (k, &tk) in tau.iter().enumerate().take(k_max) {
            if tk != T::ZERO {
                let v_tail = factors.slice((k + 1)..m, k..(k + 1))?.column(0)?;
                let dst = rhs.slice_mut(k..m, 0..nc)?;
                apply_householder_left(v_tail, tk, dst, work)?;
            }
        }
    } else {
        for k in (0..k_max).rev() {
            let tk_conj = tau[k].conj();

            if tk_conj != T::ZERO {
                let v_tail = factors.slice((k + 1)..m, k..(k + 1))?.column(0)?;
                let dst = rhs.slice_mut(k..m, 0..nc)?;
                apply_householder_left(v_tail, tk_conj, dst, work)?;
            }
        }
    }

    Ok(())
}

/// Reusable factor storage for [`Qr`]. Only a successful update yields a factor.
pub struct QrWorkspace<T: KernelScalar> {
    factor: Qr<T>,
    valid: bool,
}
/// A factor borrowed until the next mutable use of the workspace.
pub type QrRef<'a, T> = &'a Qr<T>;

impl<T: KernelScalar> Default for QrWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: KernelScalar> QrWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: Qr::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<QrRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and check scratch before any buffers are overwritten.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, scratch is insufficient,
    /// allocation fails, a Householder reflection fails, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<QrRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        let (m, n) = mat.shape();

        let stack = scratch.try_as_stack(Qr::<T>::factor_scratch_req(m, n, exec))?;
        self.valid = false;
        self.factor.factor_into(mat, exec, stack)?;
        self.valid = true;

        Ok(&self.factor)
    }
}
