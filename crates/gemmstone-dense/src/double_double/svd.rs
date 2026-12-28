//! Extended-precision `~105`-bit preconditioned one-sided Jacobi SVD (`A = U Σ V^T`).

use alloc::{vec, vec::Vec};
use gemmstone_core::{MatrixView, One, Zero};

use crate::error::SolveError;
use crate::mat::Mat;

use super::householder::{
    dd_accumulate_q_thin, dd_apply_householder_left_in_place, dd_householder_column,
};
use super::{
    DD_EPS, DdQr, DoubleDouble, dd_col_norm, dd_copy_checked, dd_identity, dd_is_finite, dd_matmul,
    dd_pow2_exponent, dd_vec_norm, dd_zeros,
};

/// Column-pivoted QR outputs `(Q, R, perm)` for internal [`DdSvd`] preconditioning.
struct DdColPivQrParts {
    q: Mat<DoubleDouble>,
    r: Mat<DoubleDouble>,
    perm: Vec<usize>,
}

/// Internal `(U, sigma, V_or_Vt)` factorization parts for [`DdSvd`].
struct DdSvdParts {
    u: Mat<DoubleDouble>,
    sigma: Vec<DoubleDouble>,
    v_mat: Mat<DoubleDouble>,
}

/// Column-pivoted thin Householder QR (`A Π = Q R`) used to precondition [`DdSvd`].
fn dd_col_piv_qr(a: &Mat<DoubleDouble>) -> Result<DdColPivQrParts, SolveError> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let mut work = a.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut taus = vec![DoubleDouble::ZERO; k];

    for (j, tau_slot) in taus.iter_mut().enumerate() {
        let mut piv_col = j;
        let mut max_norm = dd_col_norm(&work, j, j);

        for c in (j + 1)..n {
            let candidate = dd_col_norm(&work, c, j);

            if candidate > max_norm {
                max_norm = candidate;
                piv_col = c;
            }
        }

        if piv_col != j {
            for r in 0..m {
                let tmp = work[(r, j)];
                work[(r, j)] = work[(r, piv_col)];
                work[(r, piv_col)] = tmp;
            }

            perm.swap(j, piv_col);
        }

        if max_norm.is_zero() {
            break;
        }

        let tau = dd_householder_column(&mut work, j, j)?;
        *tau_slot = tau;
        dd_apply_householder_left_in_place(&mut work, j, j, tau, j + 1, n);
    }

    let r = Mat::try_from_fn(k, n, |row, col| {
        if row <= col {
            work[(row, col)]
        } else {
            DoubleDouble::ZERO
        }
    })?;

    let q = dd_accumulate_q_thin(&work, &taus, m, k)?;

    Ok(DdColPivQrParts { q, r, perm })
}

/// Complete columns `filled..n` of an `n × n` matrix `u` to an orthonormal basis of `R^n` using
/// two-pass reorthogonalized modified Gram–Schmidt on canonical basis vectors.
fn dd_complete_orthonormal_columns(u: &mut Mat<DoubleDouble>, mut filled: usize) {
    let n = u.nrows();
    let mut candidate = vec![DoubleDouble::ZERO; n];
    let threshold = DoubleDouble::from(0.1);

    for e_idx in 0..n {
        if filled >= n {
            break;
        }

        candidate.fill(DoubleDouble::ZERO);
        candidate[e_idx] = DoubleDouble::ONE;

        // Two passes of modified Gram–Schmidt guarantee `< 1e-31` orthogonality.
        for _ in 0..2 {
            for col in 0..filled {
                let mut dot = DoubleDouble::ZERO;

                for (r, &cr) in candidate.iter().enumerate() {
                    dot += u[(r, col)] * cr;
                }

                for (r, cr) in candidate.iter_mut().enumerate() {
                    *cr -= dot * u[(r, col)];
                }
            }
        }

        let norm = dd_vec_norm(&candidate);

        if norm > threshold {
            for (r, &cr) in candidate.iter().enumerate() {
                u[(r, filled)] = cr / norm;
            }

            filled += 1;
        }
    }
}

/// Compute the one-sided Hestenes–Jacobi SVD of square `n × n` matrix `b`: `b = U Σ V^T`.
fn dd_one_sided_jacobi_square(mut b: Mat<DoubleDouble>) -> Result<DdSvdParts, SolveError> {
    let n = b.nrows();
    let mut v = dd_identity(n)?;

    if n == 0 {
        return Ok(DdSvdParts {
            u: dd_zeros(0, 0)?,
            sigma: Vec::new(),
            v_mat: v,
        });
    }

    let base_tol = DoubleDouble::from(4.0) * DoubleDouble::from(n as f64).sqrt() * DD_EPS;
    let relaxed_tol = DoubleDouble::from(16.0) * DoubleDouble::from(n as f64) * DD_EPS;
    let max_sweeps = 60usize;
    let mut col_norms: Vec<DoubleDouble> = (0..n).map(|j| dd_col_norm(&b, j, 0)).collect();
    let mut converged = false;

    for sweep in 0..max_sweeps {
        let active_tol = if sweep < 30 { base_tol } else { relaxed_tol };
        let mut rotated = false;

        for p in 0..n {
            for q in (p + 1)..n {
                let np = col_norms[p];
                let nq = col_norms[q];

                if np.is_zero() || nq.is_zero() {
                    continue;
                }

                // Compute exact normalized cosine cos(phi) = (b_p / np) . (b_q / nq).
                let mut cos_phi = DoubleDouble::ZERO;

                for r in 0..n {
                    cos_phi += (b[(r, p)] / np) * (b[(r, q)] / nq);
                }

                if cos_phi.abs() <= active_tol {
                    continue;
                }

                rotated = true;

                // Overflow-safe Jacobi angle from `t^2 + 2 * zeta * t - 1 = 0`.
                let (r_ratio, neg_zeta) = if np >= nq {
                    (nq / np, cos_phi >= DoubleDouble::ZERO)
                } else {
                    (np / nq, cos_phi < DoubleDouble::ZERO)
                };

                let num = (DoubleDouble::ONE - r_ratio) * (DoubleDouble::ONE + r_ratio);
                let abs_den = (r_ratio * cos_phi.abs()).shifted(1);
                let abs_t = if num.is_zero() {
                    DoubleDouble::ONE
                } else if abs_den > DoubleDouble::ZERO && num <= abs_den.shifted(180) {
                    let abs_zeta = num / abs_den;
                    DoubleDouble::ONE / (abs_zeta + DoubleDouble::ONE.hypot(abs_zeta))
                } else {
                    abs_den / num.shifted(1)
                };

                let t = if neg_zeta { -abs_t } else { abs_t };
                let c = DoubleDouble::ONE / DoubleDouble::ONE.hypot(t);
                let s = c * t;

                for r in 0..n {
                    let bp = b[(r, p)];
                    let bq = b[(r, q)];
                    b[(r, p)] = c * bp - s * bq;
                    b[(r, q)] = s * bp + c * bq;
                }

                for r in 0..n {
                    let vp = v[(r, p)];
                    let vq = v[(r, q)];
                    v[(r, p)] = c * vp - s * vq;
                    v[(r, q)] = s * vp + c * vq;
                }

                col_norms[p] = dd_col_norm(&b, p, 0);
                col_norms[q] = dd_col_norm(&b, q, 0);
            }
        }

        if !rotated {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(SolveError::ConvergenceFailure);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &c_idx| {
        col_norms[c_idx]
            .partial_cmp(&col_norms[a])
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut sigma = vec![DoubleDouble::ZERO; n];
    let mut u = dd_zeros(n, n)?;
    let mut v_sorted = dd_zeros(n, n)?;
    let mut nonzero_count = 0usize;

    for (dst, &src) in order.iter().enumerate() {
        let s_val = col_norms[src];
        sigma[dst] = s_val;

        for r in 0..n {
            v_sorted[(r, dst)] = v[(r, src)];
        }

        if s_val > DoubleDouble::ZERO {
            for r in 0..n {
                u[(r, dst)] = b[(r, src)] / s_val;
            }

            nonzero_count += 1;
        }
    }

    if nonzero_count < n {
        dd_complete_orthonormal_columns(&mut u, nonzero_count);
    }

    Ok(DdSvdParts {
        u,
        sigma,
        v_mat: v_sorted,
    })
}

/// Core thin SVD for tall or square matrices (`m >= n`): `A = U Σ V^T`.
fn dd_svd_tall(a: MatrixView<'_, DoubleDouble>) -> Result<DdSvdParts, SolveError> {
    let (m, n) = a.shape();

    if n == 0 {
        return Ok(DdSvdParts {
            u: dd_zeros(m, 0)?,
            sigma: Vec::new(),
            v_mat: dd_zeros(0, 0)?,
        });
    }

    let mut work = dd_copy_checked(a)?;
    let mut max_abs = DoubleDouble::ZERO;

    for c in 0..n {
        for r in 0..m {
            let v = work[(r, c)].abs();

            if v > max_abs {
                max_abs = v;
            }
        }
    }

    if max_abs.is_zero() {
        let u = Mat::try_from_fn(m, n, |r, c| {
            if r == c {
                DoubleDouble::ONE
            } else {
                DoubleDouble::ZERO
            }
        })?;

        return Ok(DdSvdParts {
            u,
            sigma: vec![DoubleDouble::ZERO; n],
            v_mat: dd_identity(n)?,
        });
    }

    // Power-of-two scaling eliminates intermediate overflow/underflow with zero rounding error.
    let scale_exp = dd_pow2_exponent(max_abs).unwrap_or(0);

    if scale_exp != 0 {
        for c in 0..n {
            for r in 0..m {
                work[(r, c)] = work[(r, c)].shifted(-scale_exp);
            }
        }
    }

    // Drmač–Veselić double-QR preconditioning:
    // 1. A Π = Q_0 R_0 (column-pivoted QR grades the rows of R_0).
    let DdColPivQrParts { q: q0, r: r0, perm } = dd_col_piv_qr(&work)?;

    // 2. R_0^T = Q_1 R_1 => R_0 = R_1^T Q_1^T (columns of L_1 = R_1^T are graded and nearly orthogonal).
    let r0_t = r0.transpose();
    let qr1 = DdQr::factor(r0_t.view())?;
    let l1 = qr1.r().to_owned_transpose();

    // 3. One-sided Hestenes–Jacobi on square L_1: L_1 = U_j Σ V_j^T.
    let DdSvdParts {
        u: u_j,
        mut sigma,
        v_mat: v_j,
    } = dd_one_sided_jacobi_square(l1)?;

    // 4. Assemble U = Q_0 U_j and V^T = (Q_1 V_j)^T Π^T.
    let u = dd_matmul(q0.view(), u_j.view())?;
    let w = dd_matmul(qr1.q(), v_j.view())?;
    let mut vt = dd_zeros(n, n)?;

    for (j, &orig_col) in perm.iter().enumerate() {
        for i in 0..n {
            vt[(i, orig_col)] = w[(j, i)];
        }
    }

    if scale_exp != 0 {
        for s in &mut sigma {
            *s = s.shifted(scale_exp);

            if !dd_is_finite(*s) {
                return Err(SolveError::OutOfRange);
            }
        }
    }

    Ok(DdSvdParts {
        u,
        sigma,
        v_mat: vt,
    })
}

/// Helper trait for transposing a [`MatrixView<'_, DoubleDouble>`] into an owned [`Mat`].
trait MatrixViewTransposeExt {
    fn to_owned_transpose(&self) -> Mat<DoubleDouble>;
}

impl MatrixViewTransposeExt for MatrixView<'_, DoubleDouble> {
    fn to_owned_transpose(&self) -> Mat<DoubleDouble> {
        Mat::from_fn(self.ncols(), self.nrows(), |r, c| self[(c, r)])
    }
}

/// Extended-precision `~105`-bit thin singular value decomposition (`A = U Σ V^T`).
///
/// For an `m × n` matrix `A` with `k = min(m, n)`, [`Self::u`] is `m × k`, [`Self::vt`] is
/// `k × n`, and [`Self::singular_values`] holds the `k` non-negative singular values in
/// descending order. Computed via Drmač–Veselić double-QR preconditioning followed by one-sided
/// Hestenes–Jacobi rotations in [`DoubleDouble`] precision.
#[derive(Clone, Debug)]
pub struct DdSvd {
    u: Mat<DoubleDouble>,
    singular_values: Vec<DoubleDouble>,
    vt: Mat<DoubleDouble>,
}

impl DdSvd {
    /// Compute the thin SVD `A = U Σ V^T` of `a` (`m × n`, supporting both `m >= n` and `m < n`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `a` contains non-finite entries,
    /// [`SolveError::ConvergenceFailure`] if Jacobi iteration fails to converge,
    /// [`SolveError::OutOfRange`] if scaling overflows, or an allocation error if storage cannot
    /// be allocated.
    pub fn compute(a: MatrixView<'_, DoubleDouble>) -> Result<Self, SolveError> {
        let (m, n) = a.shape();

        if m >= n {
            let DdSvdParts {
                u,
                sigma: singular_values,
                v_mat: vt,
            } = dd_svd_tall(a)?;

            Ok(Self {
                u,
                singular_values,
                vt,
            })
        } else {
            // Wide matrix: factor A^T = U_t Σ V_t^T, then A = V_t Σ U_t^T.
            let a_t = a.to_owned_transpose();
            let DdSvdParts {
                u: u_t,
                sigma: singular_values,
                v_mat: vt_t,
            } = dd_svd_tall(a_t.view())?;
            let u = vt_t.transpose();
            let vt = u_t.transpose();

            Ok(Self {
                u,
                singular_values,
                vt,
            })
        }
    }

    /// Borrow the thin left singular vector matrix `U` (`m × min(m, n)`).
    #[inline]
    pub fn u(&self) -> MatrixView<'_, DoubleDouble> {
        self.u.view()
    }

    /// Borrow the descending non-negative singular values (`len == min(m, n)`).
    #[inline]
    #[must_use]
    pub fn singular_values(&self) -> &[DoubleDouble] {
        &self.singular_values
    }

    /// Borrow the thin transposed right singular vector matrix `V^T` (`min(m, n) × n`).
    #[inline]
    pub fn vt(&self) -> MatrixView<'_, DoubleDouble> {
        self.vt.view()
    }

    /// Number of rows `m` of the factored matrix.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.u.nrows()
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.vt.ncols()
    }

    /// Reconstruct `U Σ V^T` in [`DoubleDouble`] precision.
    #[must_use]
    pub fn reconstruct(&self) -> Mat<DoubleDouble> {
        let m = self.u.nrows();
        let n = self.vt.ncols();
        let k = self.singular_values.len();

        Mat::from_fn(m, n, |r, c| {
            let mut acc = DoubleDouble::ZERO;

            for (p, &sigma) in self.singular_values.iter().enumerate().take(k) {
                acc += (self.u[(r, p)] * sigma) * self.vt[(p, c)];
            }

            acc
        })
    }

    /// Compute the Moore–Penrose minimum-norm least-squares solution `X = V_r Σ_r^-1 U_r^T rhs`.
    ///
    /// Singular values `σ_i <= rcond * σ_0` are truncated; when `rcond` is `None`, defaults to
    /// `max(m, n) * 2^-105`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `rcond` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite entries, or
    /// [`SolveError::OutOfRange`] if scaling by `1 / σ_i` overflows.
    pub fn solve_min_norm(
        &self,
        rhs: MatrixView<'_, DoubleDouble>,
        rcond: Option<DoubleDouble>,
    ) -> Result<Mat<DoubleDouble>, SolveError> {
        let m = self.nrows();
        let n = self.ncols();
        let nrhs = rhs.ncols();

        let rcond_val = match rcond {
            Some(rc) => {
                if !dd_is_finite(rc) || rc < DoubleDouble::ZERO {
                    return Err(SolveError::InvalidOption {
                        name: "rcond",
                        requirement: "finite and >= 0",
                    });
                }

                rc
            }
            None => DoubleDouble::from(m.max(n).max(1) as f64) * DD_EPS,
        };

        if rhs.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, nrhs),
                actual: rhs.shape(),
            });
        }

        for c in 0..nrhs {
            for r in 0..m {
                if !dd_is_finite(rhs[(r, c)]) {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let Some(&s_max) = self.singular_values.first() else {
            return dd_zeros(n, nrhs);
        };

        if s_max.is_zero() {
            return dd_zeros(n, nrhs);
        }

        let cutoff = s_max * rcond_val;
        let rank = self
            .singular_values
            .iter()
            .take_while(|&&s| s > cutoff && s > DoubleDouble::ZERO)
            .count();

        if rank == 0 {
            return dd_zeros(n, nrhs);
        }

        let mut projected = dd_zeros(rank, nrhs)?;

        for c in 0..nrhs {
            for (i, &sigma) in self.singular_values.iter().enumerate().take(rank) {
                let mut dot = DoubleDouble::ZERO;

                for r in 0..m {
                    dot += self.u[(r, i)] * rhs[(r, c)];
                }

                let scaled = dot / sigma;

                if !dd_is_finite(scaled) {
                    return Err(SolveError::OutOfRange);
                }

                projected[(i, c)] = scaled;
            }
        }

        let mut x = dd_zeros(n, nrhs)?;

        for c in 0..nrhs {
            for r in 0..n {
                let mut acc = DoubleDouble::ZERO;

                for i in 0..rank {
                    acc += self.vt[(i, r)] * projected[(i, c)];
                }

                if !dd_is_finite(acc) {
                    return Err(SolveError::OutOfRange);
                }

                x[(r, c)] = acc;
            }
        }

        Ok(x)
    }

    /// 2-norm condition number `κ_2(A) = σ_max / σ_min` (`+inf` when singular or zero, `1` when
    /// empty).
    pub fn cond_2(&self) -> DoubleDouble {
        let Some(&s_max) = self.singular_values.first() else {
            return DoubleDouble::ONE;
        };

        let s_min = *self.singular_values.last().expect("non-empty");

        if s_max.is_zero() || s_min <= DoubleDouble::ZERO {
            return DoubleDouble::from(f64::INFINITY);
        }

        s_max / s_min
    }
}
