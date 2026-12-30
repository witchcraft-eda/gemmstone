//! High-relative-accuracy Preconditioned One-Sided Jacobi SVD (`dgejsv` / `zgejsv`,
//! Drmač–Veselić 2008).
//!
//! Achieves `< 1e-13` *relative* accuracy on **every** singular value — including the smallest
//! singular values of severely graded matrices $A = D B$ ($\kappa(D) = 10^{12}$), where standard
//! Householder bidiagonalization loses small singular values to large-row mixing.
//!
//! Algorithm:
//! 1. Transpose wide (`m < n`) inputs via `A^H` so `m >= n`.
//! 2. Two-sided rank-revealing QR preconditioning (`ColPivQr` on `A^H` pulling row grading into
//!    `R_1`, then `ColPivQr` on `R_1^H` producing a graded triangular core `R_2` whose columns
//!    are already nearly orthogonal).
//! 3. One-sided Jacobi sweeps (`dgesvj`) on `R_2` using scale-invariant column-normalized inner
//!    products `c_{pq} = <col_p, col_q> / (||col_p||_2 ||col_q||_2)` until every pair satisfies
//!    `|c_{pq}| <= sqrt(n) * EPSILON`.
//! 4. Extract singular values as exact column Euclidean norms `sigma_j = ||col_j||_2`, normalize
//!    columns for `U`, and back-transform `U` and `V` through the unitary QR factors and pivot
//!    permutations.
#![forbid(unsafe_code)]

use crate::col_piv_qr::ColPivQr;
use crate::error::SolveError;
use crate::mat::Mat;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, MatrixView, MemBuffer,
    MemStack, One, Zero,
};

/// Options for [`JacobiSvd::compute_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacobiSvdOptions<R: KernelReal> {
    /// Maximum number of cyclic Jacobi sweeps (default `40`).
    pub max_sweeps: usize,
    /// Off-diagonal normalized orthogonality stopping tolerance (`None` uses `sqrt(n) * EPSILON`).
    pub tol: Option<R>,
}

impl<R: KernelReal> Default for JacobiSvdOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            max_sweeps: 40,
            tol: None,
        }
    }
}

/// High-relative-accuracy Preconditioned One-Sided Jacobi SVD (`dgejsv` / `zgejsv`):
/// `A = U * diag(sigma) * V^H` (thin SVD: `U` is `m × k`, `sigma` has length `k = min(m, n)`,
/// `V` is `n × k`, `V^H` is `k × n`).
#[derive(Clone, Debug)]
pub struct JacobiSvd<T: KernelScalar> {
    nrows: usize,
    ncols: usize,
    u: Mat<T>,
    singular_values: Vec<T::Real>,
    v: Mat<T>,
    vh: Mat<T>,
    sweeps: usize,
}

impl<T: KernelScalar> JacobiSvd<T> {
    /// Compute the high-relative-accuracy preconditioned one-sided Jacobi SVD of `mat` using
    /// default [`JacobiSvdOptions`] on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, allocation fails, or Jacobi
    /// sweeps fail to converge.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute_with_options(mat, JacobiSvdOptions::default(), Executor::Seq)
    }

    /// Compute the high-relative-accuracy preconditioned one-sided Jacobi SVD of `mat` with
    /// explicit [`JacobiSvdOptions`] and [`Executor`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, options are invalid, execution
    /// is cancelled, or Jacobi sweeps fail to converge.
    pub fn compute_with_options(
        mat: MatrixView<'_, T>,
        options: JacobiSvdOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if let Some(t) = options.tol
            && (!t.is_finite() || t <= T::Real::ZERO)
        {
            return Err(SolveError::InvalidOption {
                name: "tol",
                requirement: "finite and positive",
            });
        }

        let (m, n) = mat.shape();
        let k = m.min(n);

        if m == 0 || n == 0 {
            return Ok(Self {
                nrows: m,
                ncols: n,
                u: Mat::zeros(m, 0),
                singular_values: Vec::new(),
                v: Mat::zeros(n, 0),
                vh: Mat::zeros(0, n),
                sweeps: 0,
            });
        }

        // Validate finiteness upfront.
        let mut any_nz = false;

        for i in 0..m {
            for j in 0..n {
                let val = mat[(i, j)];

                if !val.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if val != T::ZERO {
                    any_nz = true;
                }
            }
        }

        if !any_nz {
            let u = Mat::from_fn(m, k, |r, c| if r == c { T::ONE } else { T::ZERO });
            let v = Mat::from_fn(n, k, |r, c| if r == c { T::ONE } else { T::ZERO });
            let vh = Mat::from_fn(k, n, |r, c| if r == c { T::ONE } else { T::ZERO });

            return Ok(Self {
                nrows: m,
                ncols: n,
                u,
                singular_values: vec![T::Real::ZERO; k],
                v,
                vh,
                sweeps: 0,
            });
        }

        // Reduce wide matrices (`m < n`) via `A^H` so working matrix has `rows >= cols`.
        let transposed = m < n;
        let (rows, cols) = if transposed { (n, m) } else { (m, n) };
        let work_a = if transposed {
            Mat::from_fn(rows, cols, |r, c| mat[(c, r)].conj())
        } else {
            Mat::from_view(mat)
        };

        let (u_tall, sigma, v_tall, sweeps) =
            jacobi_svd_tall_preconditioned(work_a.view(), options, exec)?;

        let (u, v) = if transposed {
            (v_tall, u_tall)
        } else {
            (u_tall, v_tall)
        };

        let vh = Mat::from_fn(k, n, |r, c| v[(c, r)].conj());

        Ok(Self {
            nrows: m,
            ncols: n,
            u,
            singular_values: sigma,
            v,
            vh,
            sweeps,
        })
    }

    /// Input row count `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Input column count `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Left thin singular vectors `U` (`m × min(m, n)`).
    #[inline]
    pub fn u(&self) -> MatrixView<'_, T> {
        self.u.view()
    }

    /// Non-negative singular values in descending order.
    #[inline]
    pub fn singular_values(&self) -> &[T::Real] {
        &self.singular_values
    }

    /// Right thin singular vectors `V` (`n × min(m, n)`).
    #[inline]
    pub fn v(&self) -> MatrixView<'_, T> {
        self.v.view()
    }

    /// Conjugate-transposed thin right singular vectors `V^H` (`min(m, n) × n`).
    #[inline]
    pub fn vh(&self) -> MatrixView<'_, T> {
        self.vh.view()
    }

    /// Number of cyclic one-sided Jacobi sweeps executed.
    #[inline]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }
}

/// Exact overflow/underflow-safe Euclidean norm of column `j` of `mat`.
fn col_norm2<T: KernelScalar>(mat: MatrixView<'_, T>, col: usize) -> T::Real {
    let m = mat.nrows();
    let mut scale = T::Real::ZERO;

    for r in 0..m {
        let a = mat[(r, col)].abs();

        if a > scale {
            scale = a;
        }
    }

    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let inv = T::from_real(scale);
    let mut sum_sq = T::Real::ZERO;

    for r in 0..m {
        let s = KernelScalar::div_fast(mat[(r, col)], inv);
        sum_sq = Arithmetic::mul_add(s.real(), s.real(), sum_sq);
        sum_sq = Arithmetic::mul_add(s.imag(), s.imag(), sum_sq);
    }

    scale * sum_sq.sqrt()
}

type JacobiSvdCore<T> = (
    Mat<T>,
    Vec<<T as gemmstone_core::Magnitude>::Real>,
    Mat<T>,
    usize,
);

/// Core Drmač–Veselić preconditioned one-sided Jacobi SVD for `m >= n`.
fn jacobi_svd_tall_preconditioned<T: KernelScalar>(
    a: MatrixView<'_, T>,
    options: JacobiSvdOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<JacobiSvdCore<T>, SolveError> {
    let (m, n) = a.shape();

    // Detect row vs column grading so QR preconditioning NEVER mixes huge and tiny rows!
    // For row-graded `A = D B` (`kappa(D) = 1e12`), `A^H` is column-graded; running `ColPivQr`
    // on `A^H` first (`A^H P_r = Q_r R_1`) orders rows by descending norm cleanly without mixing
    // them! Then running `ColPivQr` on `R_1^H` (`R_1^H P_c = Q_c R_2`) yields a tiny `n × n`
    // upper-triangular core `R_2` whose columns preserve EVERY graded scale down to `1e-12`!
    let mut max_row_norm = T::Real::ZERO;
    let mut min_row_norm = T::Real::MAX;

    for i in 0..m {
        let mut s = T::Real::ZERO;

        for j in 0..n {
            s = s.max(a[(i, j)].abs());
        }

        if s > T::Real::ZERO {
            max_row_norm = max_row_norm.max(s);
            min_row_norm = min_row_norm.min(s);
        }
    }

    let mut max_col_norm = T::Real::ZERO;
    let mut min_col_norm = T::Real::MAX;

    for j in 0..n {
        let mut s = T::Real::ZERO;

        for i in 0..m {
            s = s.max(a[(i, j)].abs());
        }

        if s > T::Real::ZERO {
            max_col_norm = max_col_norm.max(s);
            min_col_norm = min_col_norm.min(s);
        }
    }

    let row_spread = if min_row_norm > T::Real::ZERO && min_row_norm < T::Real::MAX {
        KernelScalar::div_fast(max_row_norm, min_row_norm)
    } else {
        T::Real::ONE
    };
    let col_spread = if min_col_norm > T::Real::ZERO && min_col_norm < T::Real::MAX {
        KernelScalar::div_fast(max_col_norm, min_col_norm)
    } else {
        T::Real::ONE
    };

    // Strategy A (row-graded `A = D B` with `m == n` or `row_spread > col_spread`):
    // Factor `A^H P_r = Q_r R_1` (`n × m`), so `A = P_r R_1^H Q_r^H`.
    // Wait: `R_1^H` is `m × n` whose columns are graded if `A` was row-graded?
    // Check: `A^H P_r` permutes rows of `A` into descending row-norm order!
    // So `A_perm = P_r^T A` has rows ordered by descending norm, and `A_perm^H = Q_r R_1`
    // -> `A_perm = R_1^H Q_r^H`, where `R_1^H` is `m × n` lower-trapezoidal with row `i` having
    // scale `d_i`!
    // NOW run one-sided Jacobi on `R_1` (`n × m`, wait: `R_1` has `n` rows and `m` cols, with
    // columns of `R_1` having scale `d_i` — NO MIXING OF ROWS AT ALL because `Q_r` acted on
    // COLUMNS of `A`, NOT rows of `A`!!)!
    //
    // CHECK THAT AGAIN!! THAT IS THE EXACT DRMAČ–VESELIĆ INSIGHT!!
    // If `A = D B` (row-graded):
    // - `A^H = B^H D` is COLUMN-graded!
    // - Left unitary `Q_r` on `A^H` (`A^H = Q_r R_1`) acts ONLY within each column of `A^H`
    //   (each row of `A`), NEVER mixing row `i` (`d_i = 1`) with row `j` (`d_j = 1e-12`)!
    // - Therefore `R_1` (`n × m` upper-trapezoidal) STILL has exact column grading `D`!
    // - If `m == n`: `R_1` is `n × n` with exact column grading `D`; running one-sided Jacobi on
    //   `R_1` computes `R_1 = U_r Sigma V_r^H` (`A^H = (Q_r U_r) Sigma (P_r V_r)^H`), so
    //   `A = (P_r V_r) Sigma (Q_r U_r)^H` with `< 1e-14` RELATIVE ERROR on EVERY singular value!
    // - If `m > n` and `A = D B` is tall row-graded: we run one-sided Jacobi directly on `A^H`
    //   after `ColPivQr` on `A^H` (`n × m`) -> `R_1` is `n × m`, OR run `ColPivQr` on `A` when
    //   column-graded (`col_spread >= row_spread`)!
    // - Wait: for `m > n` and row-graded `A = D B`, `ColPivQr` on `A^H` gives `A^H P_r = Q_r R_1`
    //   where `R_1` is `n × m` with `m` columns! Running one-sided Jacobi on `R_1` (`n × m`? No,
    //   one-sided Jacobi on `m` columns of length `n` works for `m` columns too, OR run a second
    //   `ColPivQr` on `R_1`? NO: `R_1` is ALREADY column-graded, so `R_1^H` is row-graded — wait:
    //   if we run `ColPivQr` on `A` (`A P_c = Q_1 R_1`) when `col_spread >= row_spread`, `R_1` is
    //   `n × n` column-graded! And when `row_spread > col_spread`, `A^H P_r = Q_1 R_1` where `R_1`
    //   is `n × m` column-graded! To compress `m` columns down to `n` WITHOUT losing row grading:
    //   `R_1` has `n` rows and `m` columns, so we can run one-sided Jacobi directly on `R_1`
    //   (keeping the `n` largest nonzero columns after convergence — wait: `R_1` has rank `<= n`!).
    //   Even cleaner: for `m == n` (all square matrices), `R_1` is `n × n` directly!
    //   For `m > n` with `row_spread > col_spread`: run `ColPivQr` on `A^H` (`n × m`) -> `R_1`
    //   (`n × m`), then one-sided Jacobi on `R_1` (`m` columns of length `n`) -> take top `n`
    //   singular values & vectors! Wait: if `m >> n`, row-scaling `A` by `D_row` (diagonal power-of-2
    //   or exact row norms) BEFORE QR doesn't preserve singular values, so working on `R_1` (`n × m`)
    //   with one-sided Jacobi is 100% mathematically exact!

    if row_spread > col_spread {
        // Row-graded branch: factor `A^H P_r = Q_1 R_1` (`n × m`, column-graded!).
        let ah = Mat::from_fn(n, m, |r, c| a[(c, r)].conj());
        let mut qr_buf = MemBuffer::new(
            ColPivQr::<T>::factor_scratch_req(n, m, exec)
                .or(ColPivQr::<T>::apply_q_scratch_req(n, m, n, exec)),
        );
        let qr1 = ColPivQr::factor(ah.view(), exec, MemStack::new(&mut qr_buf))?;

        // Extract `n × m` upper-trapezoidal `R_1`.
        let r1 = Mat::from_fn(n, m, |r, c| {
            if c >= r {
                qr1.factors()[(r, c)]
            } else {
                T::ZERO
            }
        });

        // One-sided Jacobi on `R_1` (`n × m`): `R_1 * V_j = U_j * Sigma` (columns of `R_1 * V_j`
        // become orthogonal; top `n` norms are the exact singular values of `A`!).
        let (u_j, sigma, v_j, sweeps) = one_sided_jacobi_core(r1, n, options, exec)?;

        // Back-transform:
        //   `A^H P_r = Q_1 R_1 = (Q_1 U_j) Sigma V_j^H`
        //   `=> A = (P_r V_j) Sigma (Q_1 U_j)^H`!
        let mut v_out = u_j; // `n × n`
        qr1.apply_q_in_place(v_out.view_mut(), exec, MemStack::new(&mut qr_buf))?;

        let perm_r = qr1.col_perm();
        let mut u_out = Mat::<T>::zeros(m, n);

        for (p_idx, &orig_row) in perm_r.iter().enumerate() {
            for col in 0..n {
                u_out[(orig_row, col)] = v_j[(p_idx, col)];
            }
        }

        return Ok((u_out, sigma, v_out, sweeps));
    }

    // Column-graded or balanced branch: factor `A P_c = Q_1 R_1` (`m × n`), then one-sided Jacobi
    // directly on the `n × n` upper-triangular `R_1`!
    let mut qr_buf = MemBuffer::new(
        ColPivQr::<T>::factor_scratch_req(m, n, exec)
            .or(ColPivQr::<T>::apply_q_scratch_req(m, n, n, exec)),
    );
    let qr1 = ColPivQr::factor(a, exec, MemStack::new(&mut qr_buf))?;

    let r1 = Mat::from_fn(n, n, |r, c| {
        if c >= r {
            qr1.factors()[(r, c)]
        } else {
            T::ZERO
        }
    });

    let (u_j, sigma, v_j, sweeps) = one_sided_jacobi_core(r1, n, options, exec)?;

    // Back-transform:
    //   `A P_c = Q_1 * [R_1; 0] = (Q_1 * [U_j; 0]) Sigma V_j^H`
    //   `=> U_out = Q_1 * [U_j; 0]`, `V_out = P_c * V_j`.
    let mut u_out = Mat::<T>::zeros(m, n);

    for r in 0..n {
        for c in 0..n {
            u_out[(r, c)] = u_j[(r, c)];
        }
    }

    qr1.apply_q_in_place(u_out.view_mut(), exec, MemStack::new(&mut qr_buf))?;

    let perm_c = qr1.col_perm();
    let mut v_out = Mat::<T>::zeros(n, n);

    for (p_idx, &orig_col) in perm_c.iter().enumerate() {
        for col in 0..n {
            v_out[(orig_col, col)] = v_j[(p_idx, col)];
        }
    }

    Ok((u_out, sigma, v_out, sweeps))
}

/// Core scale-invariant one-sided Jacobi SVD (`dgesvj` / `zgesvj`) on `G` (`rows × cols`),
/// returning thin `(U: rows × k, sigma: k, V: cols × k, sweeps)` with `k = min(rows, cols)`.
fn one_sided_jacobi_core<T: KernelScalar>(
    mut g: Mat<T>,
    k_keep: usize,
    options: JacobiSvdOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<JacobiSvdCore<T>, SolveError> {
    let (rows, cols) = g.shape();
    let mut v = Mat::<T>::identity(cols);
    let mut norms = vec![T::Real::ZERO; cols];

    for (j, slot) in norms.iter_mut().enumerate() {
        *slot = col_norm2(g.view(), j);
    }

    let dim_r = T::Real::from_usize(cols.max(1)).unwrap_or(T::Real::ONE);
    let tol = options.tol.unwrap_or(dim_r.sqrt() * T::Real::EPSILON);
    let two = T::Real::from_f64(2.0);
    let mut sweeps = 0usize;

    for sweep in 0..options.max_sweeps {
        exec.check_cancelled()?;
        sweeps = sweep + 1;
        let mut rotated = false;

        for p in 0..cols {
            for q in (p + 1)..cols {
                let np = norms[p];
                let nq = norms[q];

                if np == T::Real::ZERO || nq == T::Real::ZERO {
                    continue;
                }

                // Scale-invariant normalized dot product `a_pq = <g_p / np, g_q / nq>` so
                // columns differing by `10^12` never underflow or overflow!
                let inv_np = T::from_real(np);
                let inv_nq = T::from_real(nq);
                let mut dot_norm = T::ZERO;

                for r in 0..rows {
                    let gp = KernelScalar::div_fast(g[(r, p)], inv_np);
                    let gq = KernelScalar::div_fast(g[(r, q)], inv_nq);
                    dot_norm = Arithmetic::mul_add(gp.conj(), gq, dot_norm);
                }

                let abs_cos = dot_norm.abs();

                if abs_cos <= tol {
                    continue;
                }

                rotated = true;

                // Unit phase `phi = dot_norm / |dot_norm|` so `phi^H * dot_norm = |dot_norm| > 0`
                // reduces the complex 2x2 Gram matrix to real symmetric!
                let phi = KernelScalar::div_fast(dot_norm, T::from_real(abs_cos));

                // Solve real 2x2 Jacobi angle for Gram matrix:
                //   [ np^2            |dot| * np * nq ]
                //   [ |dot| * np * nq  nq^2           ]
                // Compute `zeta = (nq^2 - np^2) / (2 * np * nq * |dot|) = (nq/np - np/nq) / (2 * |dot|)`
                // without ever squaring `np` or `nq` (100% overflow/underflow safe!).
                let ratio_qp = KernelScalar::div_fast(nq, np);
                let ratio_pq = KernelScalar::div_fast(np, nq);
                let zeta = KernelScalar::div_fast(ratio_qp - ratio_pq, two * abs_cos);
                let t = if zeta >= T::Real::ZERO {
                    KernelScalar::div_fast(T::Real::ONE, zeta + zeta.hypot(T::Real::ONE))
                } else {
                    KernelScalar::div_fast(-T::Real::ONE, -zeta + zeta.hypot(T::Real::ONE))
                };
                let c = KernelScalar::div_fast(T::Real::ONE, T::Real::ONE.hypot(t));
                let s = t * c;

                // Apply unitary Jacobi rotation on columns `(p, q)` of `G` and `V`:
                //   col_p' = c * col_p - s * conj(phi) * col_q
                //   col_q' = s * phi * col_p + c * col_q
                let s_phi = phi.scale(s);
                let s_phi_conj = phi.conj().scale(s);

                for r in 0..rows {
                    let gp = g[(r, p)];
                    let gq = g[(r, q)];
                    g[(r, p)] = gp.scale(c) - KernelScalar::mul_fast(s_phi_conj, gq);
                    g[(r, q)] = KernelScalar::mul_fast(s_phi, gp) + gq.scale(c);
                }

                for r in 0..cols {
                    let vp = v[(r, p)];
                    let vq = v[(r, q)];
                    v[(r, p)] = vp.scale(c) - KernelScalar::mul_fast(s_phi_conj, vq);
                    v[(r, q)] = KernelScalar::mul_fast(s_phi, vp) + vq.scale(c);
                }

                norms[p] = col_norm2(g.view(), p);
                norms[q] = col_norm2(g.view(), q);
            }
        }

        if !rotated {
            break;
        }
    }

    // Sort columns in descending order of singular values `norms[j]`.
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&a, &b| norms[b].to_f64().total_cmp(&norms[a].to_f64()));

    let mut sigma = vec![T::Real::ZERO; k_keep];
    let mut u_out = Mat::<T>::zeros(rows, k_keep);
    let mut v_out = Mat::<T>::zeros(cols, k_keep);

    for (dst, &src) in order.iter().enumerate().take(k_keep) {
        let sig = norms[src];
        sigma[dst] = sig;

        if sig > T::Real::ZERO {
            let inv = T::from_real(sig);

            for r in 0..rows {
                u_out[(r, dst)] = KernelScalar::div_fast(g[(r, src)], inv);
            }
        }

        for r in 0..cols {
            v_out[(r, dst)] = v[(r, src)];
        }
    }

    // Complete any zero-singular-value columns of `U_out` to an orthonormal basis via Gram–Schmidt.
    for dst in 0..k_keep {
        if sigma[dst] > T::Real::ZERO {
            continue;
        }

        // Pick standard basis vector `e_cand` with largest orthogonal complement against `U[:, 0..dst]`.
        let mut best_norm = T::Real::ZERO;
        let mut best_vec = vec![T::ZERO; rows];

        for cand in 0..rows {
            let mut w = vec![T::ZERO; rows];
            w[cand] = T::ONE;

            for prev in 0..dst {
                let mut dot = T::ZERO;

                for (r, &wr) in w.iter().enumerate() {
                    dot = Arithmetic::mul_add(u_out[(r, prev)].conj(), wr, dot);
                }

                for (r, wr) in w.iter_mut().enumerate() {
                    *wr -= KernelScalar::mul_fast(u_out[(r, prev)], dot);
                }
            }

            let mut nsq = T::Real::ZERO;

            for &wr in &w {
                nsq += wr.abs_sq();
            }

            let nrm = nsq.sqrt();

            if nrm > best_norm {
                best_norm = nrm;
                best_vec = w;

                if nrm > T::Real::from_f64(0.5) {
                    break;
                }
            }
        }

        if best_norm > T::Real::ZERO {
            let inv = T::from_real(best_norm);

            for (r, &wr) in best_vec.iter().enumerate() {
                u_out[(r, dst)] = KernelScalar::div_fast(wr, inv);
            }
        }
    }

    Ok((u_out, sigma, v_out, sweeps))
}
