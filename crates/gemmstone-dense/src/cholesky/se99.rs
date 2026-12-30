//! Blocked Modified Cholesky Factorization (`SE99`, Schnabel & Eskow 1999) with inertia control
//! and minimal non-negative diagonal perturbation.
//!
//! For any real symmetric or complex Hermitian matrix `A` (positive definite, semidefinite, or
//! indefinite), computes:
//!
//! ```text
//! P (A + E) P^T = L L^H
//! ```
//!
//! where `P` is a permutation, `E = diag(e_0, ..., e_{n-1}) >= 0` is a minimal non-negative
//! diagonal perturbation, and `L` is lower triangular with strictly positive real diagonal.
//!
//! - **Phase 1 (Level-3 Blocked SPD):** While the remaining active Schur complement stays safely
//!   positive definite, factors panels of width `block_size` with diagonal pivoting and applies
//!   Level-3 BLAS-3 `herk` trailing updates — producing `E = 0` (zero modification) on SPD inputs.
//! - **Phase 2 (Gershgorin-Pivoted Indefinite Modification):** Once indefiniteness or near-zero
//!   curvature is detected, pivots on the largest Gershgorin lower bound to minimize diagonal
//!   perturbation and finishes the final `2 × 2` block with the exact Schnabel–Eskow eigenvalue
//!   shift.
//!
//! Reuse storage through [`ModifiedCholeskyWorkspace`] for **zero warm-loop heap allocations**.
#![forbid(unsafe_code)]

use crate::col::Col;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::{
    Elementary, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN, Magnitude, MatrixView,
    MatrixViewMut, MemStack, One, Scratch, StackReq, VectorView, Zero,
};
use gemmstone_kernels::{Accum, HerkTrans, her2k_scratch_req, herk, herk_scratch_req};

/// Default Phase-1 panel width for blocked [`ModifiedCholesky`] (`SE99`).
const SE99_DEFAULT_BLOCK: usize = 32;

/// Configuration options for [`ModifiedCholesky`] (`SE99`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModifiedCholeskyOptions<R: KernelReal> {
    /// Phase-1 safe positive-definiteness threshold `tau` (default `EPSILON^{1/3}`).
    pub tau: R,
    /// Phase-2 minimum diagonal floor `tau_bar` (default `EPSILON^{2/3}`).
    pub tau_bar: R,
    /// Phase-1 lookahead safety ratio `mu` (default `0.1`).
    pub mu: R,
    /// Panel width for Level-3 blocked Phase-1 `herk` updates (default `32`).
    pub block_size: usize,
}

impl<R: KernelReal> Default for ModifiedCholeskyOptions<R> {
    #[inline]
    fn default() -> Self {
        let eps = R::EPSILON.to_f64();
        let tau = Elementary::powf(eps, 1.0 / 3.0);
        let tau_bar = tau * tau;

        Self {
            tau: R::from_f64(tau),
            tau_bar: R::from_f64(tau_bar),
            mu: R::from_f64(0.1),
            block_size: SE99_DEFAULT_BLOCK,
        }
    }
}

/// Diagnostic summary of a [`ModifiedCholesky`] (`SE99`) factorization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModifiedCholeskyReport<R: KernelReal> {
    /// Number of columns factored cleanly in Phase 1 (unmodified SPD phase).
    pub phase1_columns: usize,
    /// Number of diagonal entries modified (`E[i, i] > 0`).
    pub num_modified: usize,
    /// Maximum diagonal modification `max_i E[i, i]` (`0` when `A` was safely SPD).
    pub max_perturbation: R,
    /// Trace of the diagonal perturbation `sum_i E[i, i]`.
    pub total_perturbation: R,
}

/// Blocked Modified Cholesky (`SE99`) factorization `P (A + E) P^T = L L^H` generic over
/// [`KernelScalar`] (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
///
/// Reuse storage through [`ModifiedCholeskyWorkspace`].
#[derive(Clone, Debug)]
pub struct ModifiedCholesky<T: KernelScalar> {
    l_mat: Mat<T>,
    perm: Vec<usize>,
    perturbation: Vec<T::Real>,
    report: ModifiedCholeskyReport<T::Real>,
}

impl<T: KernelScalar> ModifiedCholesky<T> {
    /// Construct an empty [`ModifiedCholesky`] with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            l_mat: Mat::empty(),
            perm: Vec::new(),
            perturbation: Vec::new(),
            report: ModifiedCholeskyReport {
                phase1_columns: 0,
                num_modified: 0,
                max_perturbation: T::Real::ZERO,
                total_perturbation: T::Real::ZERO,
            },
        }
    }

    /// Scratch memory required for [`Self::factor_with_options`] and
    /// [`ModifiedCholeskyWorkspace::factor_with_options`].
    pub fn factor_scratch_req(
        n: usize,
        options: ModifiedCholeskyOptions<T::Real>,
        exec: Executor<'_>,
    ) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        let nb = options.block_size.max(1).min(n);
        let g_req = StackReq::new_aligned::<T::Real>(n, LANE_ALIGN);
        let herk_req = herk_scratch_req::<T>(n, nb, exec);
        let _ = her2k_scratch_req::<T>(0, 0, exec);

        g_req.and(herk_req)
    }

    /// Scratch memory required for [`Self::solve_in_place`] with `nrhs` right-hand side columns.
    pub fn solve_scratch_req_for(n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let buf_req = StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, n, nrhs, exec);
        buf_req.and(trsm_req)
    }

    /// Compute the SE99 Modified Cholesky factorization of `mat` (reading only `side`) with
    /// default [`ModifiedCholeskyOptions`] on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, has a non-real diagonal, or
    /// allocation fails.
    pub fn new(mat: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        Self::factor_with_options(
            mat,
            side,
            ModifiedCholeskyOptions::default(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Compute the SE99 Modified Cholesky factorization of `mat` (reading only `side`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, options are invalid, `mat` contains
    /// non-finite entries or non-real diagonal entries, scratch is insufficient, allocation fails,
    /// or execution is cancelled.
    pub fn factor_with_options<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        options: ModifiedCholeskyOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        validate_se99_options(options)?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(mat.nrows(), options, exec))?;
        let mut out = Self::empty();
        out.factor_into(mat, side, options, exec, stack)?;
        Ok(out)
    }

    fn factor_into(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        options: ModifiedCholeskyOptions<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        validate_se99_options(options)?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        self.l_mat.try_resize_zeros(n, n)?;
        crate::owned::reserve(&mut self.perm, n)?;
        self.perm.clear();

        for i in 0..n {
            self.perm.push(i);
        }

        crate::owned::reserve(&mut self.perturbation, n)?;
        self.perturbation.clear();
        self.perturbation.resize(n, T::Real::ZERO);

        if n == 0 {
            self.report = ModifiedCholeskyReport {
                phase1_columns: 0,
                num_modified: 0,
                max_perturbation: T::Real::ZERO,
                total_perturbation: T::Real::ZERO,
            };
            return Ok(());
        }

        // Validate finiteness and mirror selected triangle into lower triangle of `self.l_mat`.
        let mut max_diag = T::Real::ZERO;
        let mut max_all = T::Real::ZERO;

        match side {
            Side::Lower => {
                for i in 0..n {
                    for j in 0..=i {
                        let v = mat[(i, j)];

                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        if i == j {
                            let ra = v.real().abs();
                            max_diag = max_diag.max(ra);
                            max_all = max_all.max(ra);
                            self.l_mat[(i, i)] = T::from_real(v.real());
                        } else {
                            let a = v.abs();
                            max_all = max_all.max(a);
                            self.l_mat[(i, j)] = v;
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

                        if i == j {
                            let ra = v.real().abs();
                            max_diag = max_diag.max(ra);
                            max_all = max_all.max(ra);
                            self.l_mat[(i, i)] = T::from_real(v.real());
                        } else {
                            let a = v.abs();
                            max_all = max_all.max(a);
                            self.l_mat[(j, i)] = v.conj();
                        }
                    }
                }
            }
        }

        let imag_tol = T::Real::EPSILON
            * T::Real::from_usize(n.saturating_mul(64)).unwrap_or(T::Real::ONE)
            * max_all.max(T::Real::ONE);

        for i in 0..n {
            if mat[(i, i)].imag().abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }

        let gamma = if max_diag > T::Real::ZERO {
            max_diag
        } else if max_all > T::Real::ZERO {
            max_all
        } else {
            T::Real::ONE
        };

        let tau = options.tau;
        let tau_bar = options.tau_bar;
        let mu = options.mu;
        let nb = options.block_size.max(1);
        let (mut g_bounds, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);

        let mut k = 0usize;
        let mut phase2 = false;

        // Track active Schur diagonals in `g_bounds[0..n]` during Phase 1 for O(n) pivot search
        // and exact lookahead without touching delayed trailing off-diagonal columns.
        for i in 0..n {
            g_bounds[i] = self.l_mat[(i, i)].real();
        }

        // Phase 1: Blocked Level-3 Cholesky with diagonal pivoting and lookahead SPD verification.
        while !phase2 && k < n {
            exec.check_cancelled()?;
            let panel_lim = nb.min(n - k);
            let mut j_done = 0usize;

            for j in 0..panel_lim {
                let col = k + j;

                // Scan remaining active Schur diagonals `col..n`.
                let mut d_max = g_bounds[col];
                let mut d_min = d_max;
                let mut p_max = col;

                for (i, &di) in g_bounds.iter().enumerate().take(n).skip(col + 1) {
                    if di > d_max {
                        d_max = di;
                        p_max = i;
                    }

                    if di < d_min {
                        d_min = di;
                    }
                }

                // Phase-1 exit test (SE99): non-positive or strongly indefinite diagonal detected.
                if d_max < tau * gamma || d_min < -(mu * d_max) {
                    phase2 = true;
                    break;
                }

                // Swap pivot `p_max` into `col` across lower triangle, already-factored `L`,
                // `perm`, and tracked Schur diagonals `g_bounds`.
                if p_max != col {
                    symmetric_swap_lower(&mut self.l_mat, col, p_max);
                    self.perm.swap(col, p_max);
                    g_bounds.swap(col, p_max);
                }

                // Evaluate lookahead on the exact Schur column `col` (applying delayed panel
                // columns `k..col` on the fly) BEFORE modifying `self.l_mat[col..n, col]`.
                let pivot = g_bounds[col];
                let mut lookahead_fail = false;

                for i in (col + 1)..n {
                    let mut a_ic = self.l_mat[(i, col)];

                    for p in k..col {
                        a_ic -=
                            KernelScalar::mul_fast(self.l_mat[(i, p)], self.l_mat[(col, p)].conj());
                    }

                    let updated_ii = g_bounds[i] - KernelScalar::div_fast(a_ic.abs_sq(), pivot);

                    if updated_ii < -(mu * gamma) {
                        lookahead_fail = true;
                        break;
                    }
                }

                if lookahead_fail {
                    phase2 = true;
                    break;
                }

                // Commit exact Schur column `col`, scale by `1 / sqrt(pivot)`, and update `g_bounds`.
                let l_cc = pivot.sqrt();
                self.l_mat[(col, col)] = T::from_real(l_cc);
                let inv_l = KernelScalar::div_fast(T::Real::ONE, l_cc);

                for i in (col + 1)..n {
                    let mut a_ic = self.l_mat[(i, col)];

                    for p in k..col {
                        a_ic -=
                            KernelScalar::mul_fast(self.l_mat[(i, p)], self.l_mat[(col, p)].conj());
                    }

                    let l_ic = a_ic.scale(inv_l);
                    self.l_mat[(i, col)] = l_ic;
                    g_bounds[i] -= l_ic.abs_sq();
                }

                j_done += 1;
            }

            // Flush Level-3 BLAS-3 `herk` update to ALL trailing columns `trail..n`
            // (`A_22 -= L[trail..n, k..trail] * L[trail..n, k..trail]^H`)!
            if j_done > 0 {
                let trail = k + j_done;

                if trail < n {
                    let (left, right) = self.l_mat.view_mut().split_at_columns(trail)?;
                    let l_blk = left.as_view().slice(trail..n, k..trail)?;
                    let a_trail = right.into_slice(trail..n, 0..(n - trail))?;
                    herk(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        l_blk,
                        a_trail,
                        Accum::Add,
                        -T::Real::ONE,
                        exec,
                        stack,
                    )?;

                    for r in trail..n {
                        let d_real = self.l_mat[(r, r)].real();
                        self.l_mat[(r, r)] = T::from_real(d_real);
                        g_bounds[r] = d_real;
                    }
                }

                k += j_done;
            }
        }

        let phase1_columns = k;
        let mut delta_prev = T::Real::ZERO;
        let mut num_modified = 0usize;
        let mut max_perturbation = T::Real::ZERO;
        let mut total_perturbation = T::Real::ZERO;

        // Phase 2: Gershgorin-pivoted minimal diagonal modification (`SE99`).
        if k < n {
            // Compute initial Gershgorin lower bounds for rows `k..n`.
            for i in k..n {
                let mut off_sum = T::Real::ZERO;

                for j in k..i {
                    off_sum += self.l_mat[(i, j)].abs();
                }

                for r in (i + 1)..n {
                    off_sum += self.l_mat[(r, i)].abs();
                }

                g_bounds[i] = self.l_mat[(i, i)].real() - off_sum;
            }

            // Factor columns `k..(n - 2)` via Gershgorin pivoting.
            let stop_2x2 = n.saturating_sub(2);

            for j in k..stop_2x2 {
                exec.check_cancelled()?;

                // Pivot on maximum Gershgorin lower bound `p = argmax_{i >= j} g[i]`.
                let mut p_best = j;
                let mut g_best = g_bounds[j];

                for (i, &gi) in g_bounds.iter().enumerate().take(n).skip(j + 1) {
                    if gi > g_best {
                        g_best = gi;
                        p_best = i;
                    }
                }

                if p_best != j {
                    symmetric_swap_lower(&mut self.l_mat, j, p_best);
                    self.perm.swap(j, p_best);
                    g_bounds.swap(j, p_best);
                }

                let a_jj = self.l_mat[(j, j)].real();
                let mut col_norm1 = T::Real::ZERO;

                for i in (j + 1)..n {
                    col_norm1 += self.l_mat[(i, j)].abs();
                }

                let target_diag = col_norm1.max(tau_bar * gamma);
                let delta_raw = target_diag - a_jj;
                let delta = if delta_raw > T::Real::ZERO {
                    delta_raw.max(delta_prev)
                } else {
                    T::Real::ZERO
                };

                if delta > T::Real::ZERO {
                    self.l_mat[(j, j)] = T::from_real(a_jj + delta);
                    self.perturbation[self.perm[j]] = delta;
                    delta_prev = delta;
                    num_modified += 1;
                    max_perturbation = max_perturbation.max(delta);
                    total_perturbation += delta;
                }

                let diag_pos = self.l_mat[(j, j)].real().max(T::Real::MIN_POSITIVE);
                let l_jj = diag_pos.sqrt();
                self.l_mat[(j, j)] = T::from_real(l_jj);
                let inv_l = KernelScalar::div_fast(T::Real::ONE, l_jj);

                for i in (j + 1)..n {
                    self.l_mat[(i, j)] = self.l_mat[(i, j)].scale(inv_l);
                }

                // Rank-1 Schur update of trailing lower triangle `(j+1)..n`.
                for c in (j + 1)..n {
                    let l_cj_conj = self.l_mat[(c, j)].conj();

                    for r in c..n {
                        let updated = self.l_mat[(r, c)]
                            - KernelScalar::mul_fast(self.l_mat[(r, j)], l_cj_conj);
                        self.l_mat[(r, c)] = if r == c {
                            T::from_real(updated.real())
                        } else {
                            updated
                        };
                    }
                }

                // Refresh Gershgorin lower bounds for `(j+1)..n`.
                for i in (j + 1)..n {
                    let mut off_sum = T::Real::ZERO;

                    for c in (j + 1)..i {
                        off_sum += self.l_mat[(i, c)].abs();
                    }

                    for r in (i + 1)..n {
                        off_sum += self.l_mat[(r, i)].abs();
                    }

                    g_bounds[i] = self.l_mat[(i, i)].real() - off_sum;
                }
            }

            // Exact SE99 final `1 × 1` or `2 × 2` eigenvalue shift.
            let rem = n - stop_2x2.max(k);
            let s0 = n - rem;

            if rem == 1 {
                let a00 = self.l_mat[(s0, s0)].real();
                let delta_raw = (tau_bar * gamma) - a00;
                let delta = if delta_raw > T::Real::ZERO {
                    delta_raw.max(delta_prev)
                } else {
                    T::Real::ZERO
                };

                if delta > T::Real::ZERO {
                    self.l_mat[(s0, s0)] = T::from_real(a00 + delta);
                    self.perturbation[self.perm[s0]] = delta;
                    num_modified += 1;
                    max_perturbation = max_perturbation.max(delta);
                    total_perturbation += delta;
                }

                let diag_pos = self.l_mat[(s0, s0)].real().max(T::Real::MIN_POSITIVE);
                self.l_mat[(s0, s0)] = T::from_real(diag_pos.sqrt());
            } else if rem == 2 {
                let a = self.l_mat[(s0, s0)].real();
                let b = self.l_mat[(s0 + 1, s0)];
                let c = self.l_mat[(s0 + 1, s0 + 1)].real();
                let half = T::Real::from_f64(0.5);
                let tr_h = (a + c) * half;
                let diff_h = (a - c) * half;
                let rad = diff_h.hypot(b.abs());
                let lam_lo = tr_h - rad;
                let lam_hi = tr_h + rad;

                let spread_floor =
                    KernelScalar::div_fast(tau * (lam_hi - lam_lo), T::Real::ONE - tau);
                let target_floor = spread_floor.max(tau_bar * gamma);
                let delta_raw = target_floor - lam_lo;
                let delta = if delta_raw > T::Real::ZERO {
                    delta_raw.max(delta_prev)
                } else {
                    T::Real::ZERO
                };

                let a_mod = (a + delta).max(T::Real::MIN_POSITIVE);
                let c_mod = (c + delta).max(T::Real::MIN_POSITIVE);

                if delta > T::Real::ZERO {
                    self.perturbation[self.perm[s0]] = delta;
                    self.perturbation[self.perm[s0 + 1]] = delta;
                    num_modified += 2;
                    max_perturbation = max_perturbation.max(delta);
                    total_perturbation += delta + delta;
                }

                let l00 = a_mod.sqrt();
                let l10 = b.scale(KernelScalar::div_fast(T::Real::ONE, l00));
                let l11_sq = (c_mod - l10.abs_sq()).max(T::Real::MIN_POSITIVE);
                self.l_mat[(s0, s0)] = T::from_real(l00);
                self.l_mat[(s0 + 1, s0)] = l10;
                self.l_mat[(s0 + 1, s0 + 1)] = T::from_real(l11_sq.sqrt());
            }
        }

        // Zero strictly upper triangle so `self.l_mat` is cleanly lower-triangular.
        for i in 0..n {
            for j in (i + 1)..n {
                self.l_mat[(i, j)] = T::ZERO;
            }
        }

        self.report = ModifiedCholeskyReport {
            phase1_columns,
            num_modified,
            max_perturbation,
            total_perturbation,
        };

        Ok(())
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.l_mat.nrows()
    }

    /// Lower-triangular Cholesky factor `L` (`P (A + E) P^T = L L^H`).
    #[inline]
    pub fn l_factor(&self) -> MatrixView<'_, T> {
        self.l_mat.view()
    }

    /// Symmetric permutation `perm` (`(P A P^T)[i, j] = A[perm[i], perm[j]]`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Non-negative diagonal perturbation `E[i, i]` indexed in the **original** matrix ordering.
    #[inline]
    pub fn perturbation(&self) -> &[T::Real] {
        &self.perturbation
    }

    /// Diagnostic summary (Phase-1 columns, modified count, max/total perturbation).
    #[inline]
    pub fn report(&self) -> ModifiedCholeskyReport<T::Real> {
        self.report
    }

    /// Solve the modified positive-definite system `(A + E) X = B` in place inside `rhs` with
    /// **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` row count mismatches `self.nrows()`, scratch is
    /// insufficient, or execution is cancelled.
    pub fn solve_in_place<'s>(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.nrows();
        crate::owned::check_rhs(n, rhs.shape())?;
        let nrhs = rhs.ncols();

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req_for(n, nrhs, exec))?;
        let (mut work_buf, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);

        // Permute `work = P * rhs`.
        for (i, &src_row) in self.perm.iter().enumerate() {
            let off = i * nrhs;

            for j in 0..nrhs {
                work_buf[off + j] = rhs[(src_row, j)];
            }
        }

        // Solve `L * L^H * Y = P * rhs` via two Level-3 BLAS-3 `trsm` calls.
        {
            let y_mut = MatrixViewMut::from_row_major(&mut work_buf, n, nrhs)?;
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                self.l_mat.view(),
                y_mut,
                exec,
                &mut *stack,
            )?;
        }
        {
            let y_mut = MatrixViewMut::from_row_major(&mut work_buf, n, nrhs)?;
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                self.l_mat.view(),
                y_mut,
                exec,
                stack,
            )?;
        }

        // Unpermute `rhs = P^T * Y`.
        for (i, &dst_row) in self.perm.iter().enumerate() {
            let off = i * nrhs;

            for j in 0..nrhs {
                rhs[(dst_row, j)] = work_buf[off + j];
            }
        }

        Ok(())
    }

    /// Solve `(A + E) X = rhs` and return the owned solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;
        let mut x = Mat::<T>::try_zeros(rhs.nrows(), rhs.ncols())?;
        x.try_resize_and_copy_from(rhs)?;
        self.solve_in_place(x.view_mut(), Executor::Seq, &mut crate::owned::scratch())?;
        Ok(x)
    }

    /// Solve `(A + E) x = rhs` and return the owned solution vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        crate::owned::check_rhs(self.nrows(), (rhs.len(), 1))?;
        let mut x = Col::<T>::try_zeros(rhs.len())?;

        for i in 0..rhs.len() {
            x[i] = rhs[i];
        }

        self.solve_in_place(
            x.view_mut().into_matrix(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;
        Ok(x)
    }
}

/// Reusable factor storage for [`ModifiedCholesky`] (`SE99`) with **zero warm-loop heap
/// allocations**.
pub struct ModifiedCholeskyWorkspace<T: KernelScalar> {
    factor: ModifiedCholesky<T>,
    valid: bool,
}

/// Borrowed [`ModifiedCholesky`] reference tied to a [`ModifiedCholeskyWorkspace`].
pub type ModifiedCholeskyRef<'a, T> = &'a ModifiedCholesky<T>;

impl<T: KernelScalar> Default for ModifiedCholeskyWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> ModifiedCholeskyWorkspace<T> {
    /// Create empty storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: ModifiedCholesky::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<ModifiedCholeskyRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `mat` (reading only `side`) reusing all internal buffers with **zero warm-loop heap
    /// allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if options are invalid, `mat` is non-square, non-finite, or
    /// non-Hermitian on the diagonal, scratch is insufficient, or execution is cancelled.
    pub fn factor_with_options<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        options: ModifiedCholeskyOptions<T::Real>,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<ModifiedCholeskyRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        validate_se99_options(options)?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let stack = scratch.try_as_stack(ModifiedCholesky::<T>::factor_scratch_req(
            mat.nrows(),
            options,
            exec,
        ))?;
        self.valid = false;
        self.factor.factor_into(mat, side, options, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}

fn validate_se99_options<R: KernelReal>(
    options: ModifiedCholeskyOptions<R>,
) -> Result<(), SolveError> {
    if !options.tau.is_finite() || options.tau <= R::ZERO || options.tau >= R::ONE {
        return Err(SolveError::InvalidOption {
            name: "tau",
            requirement: "finite and strictly between 0 and 1",
        });
    }

    if !options.tau_bar.is_finite() || options.tau_bar <= R::ZERO {
        return Err(SolveError::InvalidOption {
            name: "tau_bar",
            requirement: "finite and positive",
        });
    }

    if !options.mu.is_finite() || options.mu <= R::ZERO {
        return Err(SolveError::InvalidOption {
            name: "mu",
            requirement: "finite and positive",
        });
    }

    if options.block_size == 0 {
        return Err(SolveError::InvalidOption {
            name: "block_size",
            requirement: "greater than 0",
        });
    }

    Ok(())
}

/// Symmetrically swap rows and columns `(k, p)` (`k < p`) in a Hermitian matrix stored in the
/// lower triangle of `a` (plus already-factored lower columns `0..k`).
fn symmetric_swap_lower<T: KernelScalar>(a: &mut Mat<T>, k: usize, p: usize) {
    debug_assert!(k < p);
    let n = a.nrows();

    // 1. Swap rows `(k, p)` in already-factored columns `0..k`.
    for c in 0..k {
        let tmp = a[(k, c)];
        a[(k, c)] = a[(p, c)];
        a[(p, c)] = tmp;
    }

    // 2. Swap diagonals `(k, k)` and `(p, p)`.
    let tmp_d = a[(k, k)];
    a[(k, k)] = a[(p, p)];
    a[(p, p)] = tmp_d;

    // 3. Swap off-diagonal strictly below `p`: `(r, k)` <-> `(r, p)` for `r in (p+1)..n`.
    for r in (p + 1)..n {
        let tmp = a[(r, k)];
        a[(r, k)] = a[(r, p)];
        a[(r, p)] = tmp;
    }

    // 4. Swap intermediate entries between `k` and `p`: `(i, k)` <-> `conj((p, i))` for `i in (k+1)..p`.
    for i in (k + 1)..p {
        let aik = a[(i, k)];
        let api = a[(p, i)];
        a[(i, k)] = api.conj();
        a[(p, i)] = aik.conj();
    }

    // 5. Entry `(p, k)` becomes its conjugate `(k, p)^H = conj((p, k))` under symmetric swap!
    a[(p, k)] = a[(p, k)].conj();
}
