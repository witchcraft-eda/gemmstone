//! Gu–Eisenstat Strong Rank-Revealing QR Factorization (`sRRQR`, Gu & Eisenstat 1996,
//! Algorithm 4).
//!
//! Computes `A * P = Q * [R_11, R_12; 0, R_22]` (`R_11` of shape `k × k`) with guaranteed
//! spectral gap bounds even on adversarial matrices (such as Kahan matrices) where standard
//! greedy Businger–Golub [`crate::ColPivQr`] fails to reveal the true numerical rank:
//!
//! ```text
//! sqrt(|(R_11^{-1} R_12)[i, j]|^2 + (||(R_11^{-1})[i, :]||_2 * ||R_22[:, j]||_2)^2) <= f
//! ```
//!
//! for every `0 <= i < k`, `0 <= j < n - k` (default `f = 2.0`), guaranteeing:
//! - `sigma_i(R_11) >= sigma_i(A) / sqrt(1 + f^2 * k * (n - k))` (`1 <= i <= k`),
//! - `sigma_j(R_22) <= sigma_{k + j}(A) * sqrt(1 + f^2 * k * (n - k))`.
#![forbid(unsafe_code)]

use crate::col_piv_qr::ColPivQr;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::givens::Givens;
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, MatrixView, MemBuffer,
    MemStack, One, Zero,
};

/// Configuration options for [`StrongRrqr::compute_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrongRrqrOptions<R: KernelReal> {
    /// Gu–Eisenstat growth bound `f > 1.0` (default `2.0`). Smaller `f` produces tighter spectral
    /// bounds at the cost of a few additional column swaps.
    pub f: R,
    /// Explicit split rank `k` (`1 <= k < min(m, n)`). When `None`, `k` is selected from the
    /// initial [`ColPivQr`] numerical rank at `rcond` (or `min(m, n) - 1` if full rank).
    pub target_rank: Option<usize>,
    /// Relative rank cutoff used when `target_rank` is `None` (`None` uses `max(m, n) * EPSILON`).
    pub rcond: Option<R>,
    /// Maximum number of Gu–Eisenstat column interchanges (`None` uses `4 * n`).
    pub max_swaps: Option<usize>,
}

impl<R: KernelReal> Default for StrongRrqrOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            f: R::from_f64(2.0),
            target_rank: None,
            rcond: None,
            max_swaps: None,
        }
    }
}

/// Gu–Eisenstat Strong Rank-Revealing QR factorization `A * P = Q * R` (`Q` is `m × p`, `R` is
/// `p × n` upper trapezoidal where `p = min(m, n)`).
#[derive(Clone, Debug)]
pub struct StrongRrqr<T: KernelScalar> {
    nrows: usize,
    ncols: usize,
    q: Mat<T>,
    r: Mat<T>,
    col_perm: Vec<usize>,
    rank: usize,
    swaps: usize,
    max_growth_factor: T::Real,
}

impl<T: KernelScalar> StrongRrqr<T> {
    /// Compute the Strong RRQR factorization of `mat` using default [`StrongRrqrOptions`]
    /// (`f = 2.0`) on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries or allocation fails.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute_with_options(mat, StrongRrqrOptions::default(), Executor::Seq)
    }

    /// Compute the Strong RRQR factorization of `mat` with explicit [`StrongRrqrOptions`] and
    /// [`Executor`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if options are invalid (`f <= 1.0`, out-of-range `target_rank`),
    /// `mat` contains non-finite entries, allocation fails, or execution is cancelled.
    pub fn compute_with_options(
        mat: MatrixView<'_, T>,
        options: StrongRrqrOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rtol(options.rcond)?;

        if !options.f.is_finite() || options.f <= T::Real::ONE {
            return Err(SolveError::InvalidOption {
                name: "f",
                requirement: "finite and strictly greater than 1.0",
            });
        }

        let (m, n) = mat.shape();
        let p = m.min(n);

        if m == 0 || n == 0 {
            return Ok(Self {
                nrows: m,
                ncols: n,
                q: Mat::zeros(m, 0),
                r: Mat::zeros(0, n),
                col_perm: (0..n).collect(),
                rank: 0,
                swaps: 0,
                max_growth_factor: T::Real::ZERO,
            });
        }

        if let Some(k) = options.target_rank
            && k > p
        {
            return Err(SolveError::InvalidOption {
                name: "target_rank",
                requirement: "target_rank <= min(m, n)",
            });
        }

        // 1. Compute initial column-pivoted QR (`A * P = Q * R`).
        let mut qr_buf = MemBuffer::new(
            ColPivQr::<T>::factor_scratch_req(m, n, exec)
                .or(ColPivQr::<T>::apply_q_scratch_req(m, n, p, exec)),
        );
        let cpqr = ColPivQr::factor(mat, exec, MemStack::new(&mut qr_buf))?;

        let mut q = Mat::<T>::try_zeros(m, p)?;

        for i in 0..p {
            q[(i, i)] = T::ONE;
        }

        cpqr.apply_q_in_place(q.view_mut(), exec, MemStack::new(&mut qr_buf))?;

        let mut r = Mat::<T>::try_zeros(p, n)?;
        let f_view = cpqr.factors();

        for i in 0..p {
            for j in i..n {
                r[(i, j)] = f_view[(i, j)];
            }
        }

        let mut col_perm = cpqr.col_perm().to_vec();

        // Determine split index `k` (`1 <= k < n`).
        let tol = options.rcond.unwrap_or_else(|| {
            let dim = m.max(n).max(1);
            T::Real::from_usize(dim).unwrap_or(T::Real::ONE) * T::Real::EPSILON
        });
        let init_rank = cpqr.numerical_rank(tol);
        let k = match options.target_rank {
            Some(rk) => rk,
            None => {
                if init_rank > 0 && init_rank < n {
                    init_rank
                } else {
                    p.saturating_sub(1)
                }
            }
        };

        if k == 0 || k >= n {
            return Ok(Self {
                nrows: m,
                ncols: n,
                q,
                r,
                col_perm,
                rank: init_rank,
                swaps: 0,
                max_growth_factor: T::Real::ZERO,
            });
        }

        let max_swaps = options.max_swaps.unwrap_or(4 * n.max(1));
        let f_bound = options.f;
        let rem_cols = n - k;
        let rem_rows = p.saturating_sub(k);

        let mut trsm_buf = MemBuffer::new(trsm_scratch_req::<T>(
            OpSide::Left,
            k,
            rem_cols.max(k),
            exec,
        ));
        let mut w_mat = Mat::<T>::try_zeros(k, rem_cols)?;
        let mut r11_inv = Mat::<T>::try_zeros(k, k)?;
        let mut omega = vec![T::Real::ZERO; k];
        let mut gamma = vec![T::Real::ZERO; rem_cols];

        let mut swaps = 0usize;
        let mut max_growth = T::Real::ZERO;

        loop {
            exec.check_cancelled()?;

            // Check that `R_11` is nonsingular before inverting.
            let mut r11_singular = false;

            for i in 0..k {
                if r[(i, i)].abs() <= T::Real::MIN_POSITIVE {
                    r11_singular = true;
                    break;
                }
            }

            if r11_singular {
                break;
            }

            // Compute `W = R_11^{-1} * R_12` (`k × (n - k)`).
            for i in 0..k {
                for j in 0..rem_cols {
                    w_mat[(i, j)] = r[(i, k + j)];
                }
            }

            {
                let r11 = r.view().slice(0..k, 0..k)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    r11,
                    w_mat.view_mut(),
                    exec,
                    MemStack::new(&mut trsm_buf),
                )?;
            }

            // Compute `R_11^{-1}` (`k × k`) and row Euclidean norms `omega[i] = ||(R_11^{-1})[i, :]||_2`.
            for i in 0..k {
                for j in 0..k {
                    r11_inv[(i, j)] = if i == j { T::ONE } else { T::ZERO };
                }
            }

            {
                let r11 = r.view().slice(0..k, 0..k)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    r11,
                    r11_inv.view_mut(),
                    exec,
                    MemStack::new(&mut trsm_buf),
                )?;
            }

            for i in 0..k {
                let mut sum_sq = T::Real::ZERO;

                for j in i..k {
                    sum_sq += r11_inv[(i, j)].abs_sq();
                }

                omega[i] = sum_sq.sqrt();
            }

            // Compute column norms `gamma[j] = ||R_22[:, j]||_2`.
            for j in 0..rem_cols {
                let mut sum_sq = T::Real::ZERO;

                for i in 0..rem_rows {
                    sum_sq += r[(k + i, k + j)].abs_sq();
                }

                gamma[j] = sum_sq.sqrt();
            }

            // Find the pair `(best_i, best_j)` maximizing `rho(i, j) = hypot(|W[i, j]|, omega[i] * gamma[j])`.
            let mut best_rho = T::Real::ZERO;
            let mut best_pair = (0usize, 0usize);

            for i in 0..k {
                for j in 0..rem_cols {
                    let rho = w_mat[(i, j)].abs().hypot(omega[i] * gamma[j]);

                    if rho > best_rho {
                        best_rho = rho;
                        best_pair = (i, j);
                    }
                }
            }

            max_growth = best_rho;

            if best_rho <= f_bound || swaps >= max_swaps {
                break;
            }

            // Perform Gu–Eisenstat column interchange `(best_i, k + best_j)` and retriangularize `R`!
            let (i_swap, j_rel) = best_pair;
            let j_swap = k + j_rel;

            // 1. Move column `j_swap` to column `k` (start of trailing block), then reduce
            //    `R[k..p, k]` to a single entry at `(k, k)` via Givens rotations.
            if j_swap != k {
                swap_cols(&mut r, k, j_swap);
                col_perm.swap(k, j_swap);
            }

            if rem_rows > 1 {
                for row in ((k + 1)..p).rev() {
                    let (rot, rv) = Givens::lartg(r[(row - 1, k)], r[(row, k)]);

                    if !rot.is_identity() {
                        rot.apply_rows(r.view_mut(), row - 1, row, k..n);
                        r[(row - 1, k)] = rv;
                        r[(row, k)] = T::ZERO;
                        rot.adjoint().apply_cols(q.view_mut(), row - 1, row, 0..m);
                    }
                }
            }

            // 2. Cyclically shift column `i_swap` right to column `k - 1`, eliminating the single
            //    subdiagonal bulge created at each adjacent shift via Givens rotations.
            for c in i_swap..(k - 1) {
                swap_cols(&mut r, c, c + 1);
                col_perm.swap(c, c + 1);

                let (rot, rv) = Givens::lartg(r[(c, c)], r[(c + 1, c)]);

                if !rot.is_identity() {
                    rot.apply_rows(r.view_mut(), c, c + 1, c..n);
                    r[(c, c)] = rv;
                    r[(c + 1, c)] = T::ZERO;
                    rot.adjoint().apply_cols(q.view_mut(), c, c + 1, 0..m);
                }
            }

            // 3. Swap adjacent columns `(k - 1, k)` and eliminate `R[k, k - 1]` (when `k < p`).
            swap_cols(&mut r, k - 1, k);
            col_perm.swap(k - 1, k);

            if k < p {
                let (rot, rv) = Givens::lartg(r[(k - 1, k - 1)], r[(k, k - 1)]);

                if !rot.is_identity() {
                    rot.apply_rows(r.view_mut(), k - 1, k, (k - 1)..n);
                    r[(k - 1, k - 1)] = rv;
                    r[(k, k - 1)] = T::ZERO;
                    rot.adjoint().apply_cols(q.view_mut(), k - 1, k, 0..m);
                }
            }

            swaps += 1;
        }

        // Compute revealed numerical rank on the final strong-RRQR `R`.
        let mut final_rank = 0usize;
        let r00 = r[(0, 0)].abs();

        if r00 > T::Real::ZERO {
            let cutoff = tol * r00;

            for i in 0..p {
                if r[(i, i)].abs() > cutoff {
                    final_rank += 1;
                } else {
                    break;
                }
            }
        }

        Ok(Self {
            nrows: m,
            ncols: n,
            q,
            r,
            col_perm,
            rank: options.target_rank.unwrap_or(final_rank),
            swaps,
            max_growth_factor: max_growth,
        })
    }

    /// Input dimensions `(m, n)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Orthonormal/unitary factor `Q` (`m × min(m, n)`).
    #[inline]
    pub fn q(&self) -> MatrixView<'_, T> {
        self.q.view()
    }

    /// Upper-trapezoidal factor `R` (`min(m, n) × n`) satisfying `A * P = Q * R`.
    #[inline]
    pub fn r(&self) -> MatrixView<'_, T> {
        self.r.view()
    }

    /// Column permutation `col_perm` (`(A * P)[:, j] = A[:, col_perm[j]]`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Split / revealed rank `k` at which the Gu–Eisenstat bound was enforced.
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of Gu–Eisenstat strong column interchanges executed.
    #[inline]
    pub fn swaps(&self) -> usize {
        self.swaps
    }

    /// Final maximum growth factor `max_{i,j} hypot(|W[i, j]|, omega[i] * gamma[j])`
    /// (`<= options.f` upon convergence).
    #[inline]
    pub fn max_growth_factor(&self) -> T::Real {
        self.max_growth_factor
    }
}

#[inline]
fn swap_cols<T: Copy>(mat: &mut Mat<T>, c1: usize, c2: usize) {
    if c1 == c2 {
        return;
    }

    let nrows = mat.nrows();

    for r in 0..nrows {
        let tmp = mat[(r, c1)];
        mat[(r, c1)] = mat[(r, c2)];
        mat[(r, c2)] = tmp;
    }
}
