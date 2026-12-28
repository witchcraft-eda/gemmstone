use crate::{Mat, Side, SolveError};
use alloc::{vec, vec::Vec};
use gemmstone_core::{Arithmetic, Elementary, Executor, Float, KernelScalar, MatrixView, Zero};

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
                    sum = Arithmetic::mul_add(g[(i, k)], g[(j, k)].conj(), sum);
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
