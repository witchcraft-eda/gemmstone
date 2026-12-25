//! Continuous-time Sylvester (`A X + X B = C`) and Lyapunov (`A X + X Aᴴ = Q`) equation solvers
//! using the Bartels–Stewart algorithm over real and complex [`Schur`] factorizations, plus small
//! complete-pivoting linear helpers shared with Schur/QZ eigenvector and reordering routines.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::mat::Mat;
use crate::spectral::schur::Schur;
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Complex, Float, KernelReal, KernelScalar, Magnitude, MatrixView, One, Zero,
};

/// Partition a quasi-upper-triangular (real) or upper-triangular (complex) Schur matrix into
/// contiguous `(start, size)` diagonal blocks (`size ∈ {1, 2}`).
pub(crate) fn schur_blocks<T: KernelScalar>(t: MatrixView<'_, T>) -> Vec<(usize, usize)> {
    let n = t.nrows();
    let mut blocks = Vec::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        if T::IS_REAL && i + 1 < n && t[(i + 1, i)] != T::ZERO {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }

    blocks
}

/// Solve a tiny `d × d` (`d <= 4`) dense system `M x = b` with complete pivoting.
///
/// Returns `Err(SolveError::singular(k))` when a pivot falls below `tol`.
pub(crate) fn solve_small_complete_pivot<T: KernelScalar, const D: usize>(
    mut a: [[T; D]; D],
    mut b: [T; D],
    d: usize,
    tol: T::Real,
) -> Result<[T; D], SolveError> {
    let mut col_perm = [0usize; D];
    for (idx, slot) in col_perm.iter_mut().enumerate().take(d) {
        *slot = idx;
    }

    for k in 0..d {
        let mut piv_r = k;
        let mut piv_c = k;
        let mut piv_max = T::Real::ZERO;

        for (r, row) in a.iter().enumerate().take(d).skip(k) {
            for (c, &val) in row.iter().enumerate().take(d).skip(k) {
                let mag = val.abs();
                if mag > piv_max {
                    piv_max = mag;
                    piv_r = r;
                    piv_c = c;
                }
            }
        }

        if !piv_max.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if piv_max <= tol {
            return Err(SolveError::singular(k));
        }

        if piv_r != k {
            a.swap(k, piv_r);
            b.swap(k, piv_r);
        }
        if piv_c != k {
            for row in a.iter_mut().take(d) {
                row.swap(k, piv_c);
            }
            col_perm.swap(k, piv_c);
        }

        let diag = a[k][k];
        for r in (k + 1)..d {
            let factor = KernelScalar::div_fast(a[r][k], diag);
            a[r][k] = T::ZERO;
            for c in (k + 1)..d {
                a[r][c] = Arithmetic::mul_add(-factor, a[k][c], a[r][c]);
            }
            b[r] = Arithmetic::mul_add(-factor, b[k], b[r]);
        }
    }

    let mut y = [T::ZERO; D];
    for k in (0..d).rev() {
        let mut sum = b[k];
        for c in (k + 1)..d {
            sum = Arithmetic::mul_add(-a[k][c], y[c], sum);
        }
        let val = KernelScalar::div_fast(sum, a[k][k]);
        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        y[k] = val;
    }

    let mut x = [T::ZERO; D];
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }

    Ok(x)
}

/// Solve a `2 × 2` complex system `M x = b` with complete pivoting and a minimum-pivot floor
/// `smin` (LAPACK `dlaln2` / `zlatrs`-style safeguard for near-defective eigenvector back-solves).
pub(crate) fn solve_small_complex_2x2_safeguarded<R: KernelReal>(
    mut a: [[Complex<R>; 2]; 2],
    mut b: [Complex<R>; 2],
    smin: R,
) -> Result<[Complex<R>; 2], SolveError> {
    let mut col_perm = [0usize, 1];
    let safe_floor = smin.max(R::MIN_POSITIVE);

    for k in 0..2 {
        let mut piv_r = k;
        let mut piv_c = k;
        let mut piv_max = R::ZERO;

        for (r, row) in a.iter().enumerate().skip(k) {
            for (c, &val) in row.iter().enumerate().skip(k) {
                let mag = val.abs();
                if mag > piv_max {
                    piv_max = mag;
                    piv_r = r;
                    piv_c = c;
                }
            }
        }

        if piv_r != k {
            a.swap(k, piv_r);
            b.swap(k, piv_r);
        }
        if piv_c != k {
            for row in &mut a {
                row.swap(k, piv_c);
            }
            col_perm.swap(k, piv_c);
        }

        if a[k][k].abs() < safe_floor {
            a[k][k] = Complex::from_cartesian(safe_floor, R::ZERO);
        }

        if k == 0 {
            let factor = KernelScalar::div_fast(a[1][0], a[0][0]);
            a[1][0] = Complex::ZERO;
            a[1][1] = Arithmetic::mul_add(-factor, a[0][1], a[1][1]);
            b[1] = Arithmetic::mul_add(-factor, b[0], b[1]);
        }
    }

    let y1 = KernelScalar::div_fast(b[1], a[1][1]);
    let y0 = KernelScalar::div_fast(Arithmetic::mul_add(-a[0][1], y1, b[0]), a[0][0]);
    if !y0.is_finite() || !y1.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let mut x = [Complex::ZERO; 2];
    x[col_perm[0]] = y0;
    x[col_perm[1]] = y1;

    Ok(x)
}

/// Solve the continuous-time Sylvester equation `A X + X B = C` using the Bartels–Stewart
/// algorithm over [`Schur`] decompositions of `A` (`m × m`) and `B` (`n × n`).
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `A` or `B` is not square,
/// [`SolveError::DimensionMismatch`] if `C` is not `m × n`,
/// [`SolveError::Numeric`] (`Singular`) if `A` and `-B` share an eigenvalue, or propagates
/// [`SolveError`] if either [`Schur`] decomposition or small-block solve fails.
pub fn solve_sylvester<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    c: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    if a.nrows() != a.ncols() || b.nrows() != b.ncols() {
        return Err(SolveError::NonSquare);
    }

    let m = a.nrows();
    let n = b.nrows();
    if c.shape() != (m, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (m, n),
            actual: c.shape(),
        });
    }

    if m == 0 || n == 0 {
        return Ok(Mat::zeros(m, n));
    }

    let schur_a = Schur::new(a)?;
    let schur_b = Schur::new(b)?;
    let u = Mat::from_view(schur_a.q());
    let r = schur_a.t();
    let v = Mat::from_view(schur_b.q());
    let s = schur_b.t();

    // Transform RHS: F = Uᴴ C V.
    let c_mat = Mat::from_view(c);
    let mut y = &(u.adjoint() * &c_mat) * &v;

    let r_blocks = schur_blocks(r);
    let s_blocks = schur_blocks(s);
    let scale = Mat::from_view(r)
        .norm_max()
        .max(Mat::from_view(s).norm_max());
    let tol = (T::Real::EPSILON
        * T::Real::from_usize(m.max(n).max(1) * 16).unwrap_or(T::Real::ONE))
        * scale.max(T::Real::ONE);

    // Solve R Y + Y S = F: column blocks of S left-to-right, row blocks of R bottom-to-top.
    for &(l, nb) in &s_blocks {
        for &(k, na) in r_blocks.iter().rev() {
            let mut rhs = [T::ZERO; 4];

            for q in 0..nb {
                for p in 0..na {
                    let mut val = y[(k + p, l + q)];

                    for i in (k + na)..m {
                        val = Arithmetic::mul_add(-r[(k + p, i)], y[(i, l + q)], val);
                    }
                    for j in 0..l {
                        val = Arithmetic::mul_add(-y[(k + p, j)], s[(j, l + q)], val);
                    }

                    rhs[q * na + p] = val;
                }
            }

            let d = na * nb;
            let mut sys = [[T::ZERO; 4]; 4];
            for q in 0..nb {
                for p in 0..na {
                    let row_idx = q * na + p;
                    for rr in 0..na {
                        sys[row_idx][q * na + rr] += r[(k + p, k + rr)];
                    }
                    for ss in 0..nb {
                        sys[row_idx][ss * na + p] += s[(l + ss, l + q)];
                    }
                }
            }

            let sol = solve_small_complete_pivot(sys, rhs, d, tol)?;
            for q in 0..nb {
                for p in 0..na {
                    y[(k + p, l + q)] = sol[q * na + p];
                }
            }
        }
    }

    // Back-transform X = U Y Vᴴ.
    Ok(&(&u * &y) * v.adjoint())
}

/// Solve the continuous-time Lyapunov equation `A X + X Aᴴ = Q` using a single [`Schur`]
/// decomposition `A = U R Uᴴ` (Bartels–Stewart).
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `A` is not square,
/// [`SolveError::DimensionMismatch`] if `Q` does not match `A.shape()`,
/// [`SolveError::Numeric`] (`Singular`) if `λᵢ + conj(λⱼ) == 0` for any eigenvalues of `A`, or
/// propagates [`SolveError`] if the [`Schur`] decomposition or small-block solve fails.
pub fn solve_lyapunov<T: KernelScalar>(
    a: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();
    if q.shape() != (n, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: q.shape(),
        });
    }

    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let schur_a = Schur::new(a)?;
    let u = Mat::from_view(schur_a.q());
    let r = schur_a.t();

    // Transform RHS: F = Uᴴ Q U.
    let q_mat = Mat::from_view(q);
    let mut y = &(u.adjoint() * &q_mat) * &u;

    let blocks = schur_blocks(r);
    let scale = Mat::from_view(r).norm_max();
    let tol = (T::Real::EPSILON * T::Real::from_usize(n.max(1) * 16).unwrap_or(T::Real::ONE))
        * scale.max(T::Real::ONE);

    // Solve R Y + Y Rᴴ = F: since Rᴴ is lower quasi-triangular, sweep column blocks right-to-left
    // and row blocks bottom-to-top.
    for &(l, nb) in blocks.iter().rev() {
        for &(k, na) in blocks.iter().rev() {
            let mut rhs = [T::ZERO; 4];

            for col_off in 0..nb {
                for row_off in 0..na {
                    let mut val = y[(k + row_off, l + col_off)];

                    for i in (k + na)..n {
                        val = Arithmetic::mul_add(-r[(k + row_off, i)], y[(i, l + col_off)], val);
                    }
                    for j in (l + nb)..n {
                        // (Rᴴ)[j, l + col_off] = conj(R[l + col_off, j])
                        val = Arithmetic::mul_add(
                            -y[(k + row_off, j)],
                            r[(l + col_off, j)].conj(),
                            val,
                        );
                    }

                    rhs[col_off * na + row_off] = val;
                }
            }

            let d = na * nb;
            let mut sys = [[T::ZERO; 4]; 4];
            for col_off in 0..nb {
                for row_off in 0..na {
                    let row_idx = col_off * na + row_off;
                    for rr in 0..na {
                        sys[row_idx][col_off * na + rr] += r[(k + row_off, k + rr)];
                    }
                    for ss in 0..nb {
                        // (Rᴴ)[l + ss, l + col_off] = conj(R[l + col_off, l + ss])
                        sys[row_idx][ss * na + row_off] += r[(l + col_off, l + ss)].conj();
                    }
                }
            }

            let sol = solve_small_complete_pivot(sys, rhs, d, tol)?;
            for col_off in 0..nb {
                for row_off in 0..na {
                    y[(k + row_off, l + col_off)] = sol[col_off * na + row_off];
                }
            }
        }
    }

    // Back-transform X = U Y Uᴴ.
    Ok(&(&u * &y) * u.adjoint())
}
