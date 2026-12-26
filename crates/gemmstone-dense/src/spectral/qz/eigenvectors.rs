//! Generalized right and left eigenvector back-substitution (`TGEVC`).

use alloc::vec;
use gemmstone_core::{
    Arithmetic, Complex, Elementary, Float, KernelReal, KernelScalar, Magnitude, MatrixView, One,
    Zero,
};

use crate::error::SolveError;
use crate::mat::Mat;
use crate::spectral::sylvester::{schur_blocks, solve_small_complex_2x2_safeguarded};

use super::PencilBalance;

#[inline]
fn qz_to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
}

fn qz_normalize_complex_vec<R: KernelReal>(v: &mut [Complex<R>]) {
    let mut max_abs = R::ZERO;
    for &x in v.iter() {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }

    if max_abs == R::ZERO || !max_abs.is_finite() {
        return;
    }

    let mut sum_sq = R::ZERO;
    for &x in v.iter() {
        let sr = KernelScalar::div_fast(x.re, max_abs);
        let si = KernelScalar::div_fast(x.im, max_abs);
        sum_sq += sr * sr + si * si;
    }

    let scale = max_abs * sum_sq.sqrt();
    if scale > R::ZERO && scale.is_finite() {
        for x in v.iter_mut() {
            *x = Complex::from_cartesian(
                KernelScalar::div_fast(x.re, scale),
                KernelScalar::div_fast(x.im, scale),
            );
        }
    }
}

fn qz_2x2_nullvector<R: KernelReal>(
    m00: Complex<R>,
    m01: Complex<R>,
    m10: Complex<R>,
    m11: Complex<R>,
) -> [Complex<R>; 2] {
    let r0 = m00.abs() + m01.abs();
    let r1 = m10.abs() + m11.abs();

    let mut v = if r0 >= r1 {
        if r0 == R::ZERO {
            [Complex::ONE, Complex::ZERO]
        } else {
            [m01, -m00]
        }
    } else {
        [m11, -m10]
    };

    qz_normalize_complex_vec(&mut v);
    v
}

/// Compute overflow- and underflow-safe normalized pencil coefficients `(c_s, c_t)` such that
/// `c_s * S_hat - c_t * T_hat` is proportional to `beta * S - alpha * T`, where
/// `S_hat = S / scale_s`, `T_hat = T / scale_t`, and `max(|c_s|, |c_t|) <= 1`.
///
/// Dividing `beta * scale_s * S_hat - alpha * scale_t * T_hat` by `scale_s * scale_t` gives
/// `(beta / scale_t) * S_hat - (alpha / scale_s) * T_hat`, where both quotients are `O(1)` even
/// when `scale_s / scale_t` spans the full IEEE-754 exponent range (e.g. `1e+300` vs `1e-300`).
fn qz_normalized_pencil_coeffs<R: KernelReal>(
    alpha: Complex<R>,
    beta_r: R,
    scale_s: R,
    scale_t: R,
) -> (Complex<R>, Complex<R>) {
    let cs_raw = if scale_s > R::ZERO && scale_t > R::ZERO {
        Complex::from_cartesian(KernelScalar::div_fast(beta_r, scale_t), R::ZERO)
    } else if scale_s > R::ZERO && beta_r > R::ZERO {
        Complex::ONE
    } else {
        Complex::ZERO
    };

    let ct_raw = if scale_t > R::ZERO && scale_s > R::ZERO {
        Complex::from_cartesian(
            KernelScalar::div_fast(alpha.re, scale_s),
            KernelScalar::div_fast(alpha.im, scale_s),
        )
    } else if scale_t > R::ZERO && alpha != Complex::ZERO {
        Complex::ONE
    } else {
        Complex::ZERO
    };

    let c_max = cs_raw.abs().max(ct_raw.abs());
    if c_max == R::ZERO || !c_max.is_finite() {
        (Complex::ZERO, Complex::ZERO)
    } else {
        (
            Complex::from_cartesian(KernelScalar::div_fast(cs_raw.re, c_max), R::ZERO),
            Complex::from_cartesian(
                KernelScalar::div_fast(ct_raw.re, c_max),
                KernelScalar::div_fast(ct_raw.im, c_max),
            ),
        )
    }
}

pub(super) fn qz_right_eigenvectors<T: KernelScalar>(
    z: MatrixView<'_, T>,
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
    eigenvalues: &[(Complex<T::Real>, T::Real)],
    balance: Option<&PencilBalance<T::Real>>,
) -> Result<Mat<Complex<T::Real>>, SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let blocks = schur_blocks(s);
    let scale_s = Mat::from_view(s).norm_max();
    let scale_t = Mat::from_view(t).norm_max();

    let s_hat = Mat::from_fn(n, n, |r, c| {
        if scale_s > T::Real::ZERO {
            let v = s[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_s),
                KernelScalar::div_fast(v.imag(), scale_s),
            )
        } else {
            Complex::ZERO
        }
    });
    let t_hat = Mat::from_fn(n, n, |r, c| {
        if scale_t > T::Real::ZERO {
            let v = t[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_t),
                KernelScalar::div_fast(v.imag(), scale_t),
            )
        } else {
            Complex::ZERO
        }
    });

    let overflow_cap = T::Real::MAX.sqrt();
    let inv_cap = KernelScalar::div_fast(T::Real::ONE, overflow_cap);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut y = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let (alpha, beta_r) = eigenvalues[j];
        let (cs, ct) = qz_normalized_pencil_coeffs(alpha, beta_r, scale_s, scale_t);
        let cs_abs = cs.abs();
        let ct_abs = ct.abs();
        let j_end = j + nb;
        y[..j_end].fill(Complex::ZERO);

        if nb == 1 {
            y[j] = Complex::ONE;
        } else {
            // Solve (cs * S_hat_jj - ct * T_hat_jj) [v0, v1] = 0
            let m00 = cs * s_hat[(j, j)] - ct * t_hat[(j, j)];
            let m01 = cs * s_hat[(j, j + 1)] - ct * t_hat[(j, j + 1)];
            let m10 = cs * s_hat[(j + 1, j)] - ct * t_hat[(j + 1, j)];
            let m11 = cs * s_hat[(j + 1, j + 1)] - ct * t_hat[(j + 1, j + 1)];
            let v2 = qz_2x2_nullvector(m00, m01, m10, m11);
            y[j] = v2[0];
            y[j + 1] = v2[1];
        }

        for &(k, nk) in blocks[..b_idx].iter().rev() {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &ym) in y.iter().enumerate().take(j_end).skip(k + 1) {
                    let c_km = cs * s_hat[(k, m)] - ct * t_hat[(k, m)];
                    rhs = Arithmetic::mul_add(-c_km, ym, rhs);
                }

                let local_k = cs_abs * s_hat[(k, k)].abs() + ct_abs * t_hat[(k, k)].abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let mut diag = cs * s_hat[(k, k)] - ct * t_hat[(k, k)];
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin, T::Real::ZERO);
                }

                let rhs_abs = rhs.abs();
                let diag_abs = diag.abs();
                if rhs_abs * inv_cap > diag_abs {
                    let down = KernelScalar::div_fast(diag_abs, rhs_abs);
                    for val in &mut y[k + 1..j_end] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs = Complex::from_cartesian(rhs.re * down, rhs.im * down);
                }

                y[k] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::<T::Real>::ZERO; 2];
                for (m, &ym) in y.iter().enumerate().take(j_end).skip(k + 2) {
                    let c0 = cs * s_hat[(k, m)] - ct * t_hat[(k, m)];
                    let c1 = cs * s_hat[(k + 1, m)] - ct * t_hat[(k + 1, m)];
                    rhs[0] = Arithmetic::mul_add(-c0, ym, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-c1, ym, rhs[1]);
                }

                let s_blk = s_hat[(k, k)]
                    .abs()
                    .max(s_hat[(k, k + 1)].abs())
                    .max(s_hat[(k + 1, k)].abs())
                    .max(s_hat[(k + 1, k + 1)].abs());
                let t_blk = t_hat[(k, k)]
                    .abs()
                    .max(t_hat[(k, k + 1)].abs())
                    .max(t_hat[(k + 1, k)].abs())
                    .max(t_hat[(k + 1, k + 1)].abs());
                let smin = (T::Real::EPSILON * (cs_abs * s_blk + ct_abs * t_blk))
                    .max(T::Real::MIN_POSITIVE);

                let rhs_max = rhs[0].abs().max(rhs[1].abs());
                if rhs_max > overflow_cap {
                    let down = KernelScalar::div_fast(T::Real::ONE, rhs_max);
                    for val in &mut y[k + 2..j_end] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs[0] = Complex::from_cartesian(rhs[0].re * down, rhs[0].im * down);
                    rhs[1] = Complex::from_cartesian(rhs[1].re * down, rhs[1].im * down);
                }

                let sys = [
                    [
                        cs * s_hat[(k, k)] - ct * t_hat[(k, k)],
                        cs * s_hat[(k, k + 1)] - ct * t_hat[(k, k + 1)],
                    ],
                    [
                        cs * s_hat[(k + 1, k)] - ct * t_hat[(k + 1, k)],
                        cs * s_hat[(k + 1, k + 1)] - ct * t_hat[(k + 1, k + 1)],
                    ],
                ];
                let sol = solve_small_complex_2x2_safeguarded(sys, rhs, smin)?;
                y[k] = sol[0];
                y[k + 1] = sol[1];
            }

            let mut max_y = T::Real::ZERO;
            for &val in &y[k..j_end] {
                max_y = max_y.max(val.abs());
            }
            if max_y > overflow_cap {
                for val in &mut y[k..j_end] {
                    *val = Complex::from_cartesian(
                        KernelScalar::div_fast(val.re, max_y),
                        KernelScalar::div_fast(val.im, max_y),
                    );
                }
            }
        }

        // Back-transform v = D_c * Z * y and normalize.
        for (r, dst) in col_vec.iter_mut().enumerate().take(n) {
            let mut sum = Complex::<T::Real>::ZERO;
            for (m, &ym) in y.iter().enumerate().take(j_end) {
                sum = Arithmetic::mul_add(qz_to_complex(z[(r, m)]), ym, sum);
            }
            if let Some(bal) = balance {
                let dc = bal.col_scale(r);
                sum = Complex::from_cartesian(sum.re * dc, sum.im * dc);
            }
            *dst = sum;
        }
        qz_normalize_complex_vec(&mut col_vec);

        for (r, &val) in col_vec.iter().enumerate().take(n) {
            out[(r, j)] = val;
            if nb == 2 {
                out[(r, j + 1)] = val.conj();
            }
        }
    }

    Ok(out)
}

pub(super) fn qz_left_eigenvectors<T: KernelScalar>(
    q: MatrixView<'_, T>,
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
    eigenvalues: &[(Complex<T::Real>, T::Real)],
    balance: Option<&PencilBalance<T::Real>>,
) -> Result<Mat<Complex<T::Real>>, SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let blocks = schur_blocks(s);
    let scale_s = Mat::from_view(s).norm_max();
    let scale_t = Mat::from_view(t).norm_max();

    let s_hat = Mat::from_fn(n, n, |r, c| {
        if scale_s > T::Real::ZERO {
            let v = s[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_s),
                KernelScalar::div_fast(v.imag(), scale_s),
            )
        } else {
            Complex::ZERO
        }
    });
    let t_hat = Mat::from_fn(n, n, |r, c| {
        if scale_t > T::Real::ZERO {
            let v = t[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_t),
                KernelScalar::div_fast(v.imag(), scale_t),
            )
        } else {
            Complex::ZERO
        }
    });

    let overflow_cap = T::Real::MAX.sqrt();
    let inv_cap = KernelScalar::div_fast(T::Real::ONE, overflow_cap);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut w = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let (alpha, beta_r) = eigenvalues[j];
        let (cs, ct) = qz_normalized_pencil_coeffs(alpha, beta_r, scale_s, scale_t);
        let ct_c = ct.conj();
        let cs_abs = cs.abs();
        let ct_abs = ct.abs();
        w[j..n].fill(Complex::ZERO);

        if nb == 1 {
            w[j] = Complex::ONE;
        } else {
            // Solve (cs * S_hat_jj^H - conj(ct) * T_hat_jj^H) [w0, w1] = 0
            let m00 = cs * s_hat[(j, j)].conj() - ct_c * t_hat[(j, j)].conj();
            let m01 = cs * s_hat[(j + 1, j)].conj() - ct_c * t_hat[(j + 1, j)].conj();
            let m10 = cs * s_hat[(j, j + 1)].conj() - ct_c * t_hat[(j, j + 1)].conj();
            let m11 = cs * s_hat[(j + 1, j + 1)].conj() - ct_c * t_hat[(j + 1, j + 1)].conj();
            let w2 = qz_2x2_nullvector(m00, m01, m10, m11);
            w[j] = w2[0];
            w[j + 1] = w2[1];
        }

        for &(k, nk) in &blocks[b_idx + 1..] {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &wm) in w.iter().enumerate().take(k).skip(j) {
                    let c_mk = cs * s_hat[(m, k)].conj() - ct_c * t_hat[(m, k)].conj();
                    rhs = Arithmetic::mul_add(-c_mk, wm, rhs);
                }

                let local_k = cs_abs * s_hat[(k, k)].abs() + ct_abs * t_hat[(k, k)].abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let mut diag = cs * s_hat[(k, k)].conj() - ct_c * t_hat[(k, k)].conj();
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin, T::Real::ZERO);
                }

                let rhs_abs = rhs.abs();
                let diag_abs = diag.abs();
                if rhs_abs * inv_cap > diag_abs {
                    let down = KernelScalar::div_fast(diag_abs, rhs_abs);
                    for val in &mut w[j..k] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs = Complex::from_cartesian(rhs.re * down, rhs.im * down);
                }

                w[k] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::<T::Real>::ZERO; 2];
                for (m, &wm) in w.iter().enumerate().take(k).skip(j) {
                    let c0 = cs * s_hat[(m, k)].conj() - ct_c * t_hat[(m, k)].conj();
                    let c1 = cs * s_hat[(m, k + 1)].conj() - ct_c * t_hat[(m, k + 1)].conj();
                    rhs[0] = Arithmetic::mul_add(-c0, wm, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-c1, wm, rhs[1]);
                }

                let s_blk = s_hat[(k, k)]
                    .abs()
                    .max(s_hat[(k, k + 1)].abs())
                    .max(s_hat[(k + 1, k)].abs())
                    .max(s_hat[(k + 1, k + 1)].abs());
                let t_blk = t_hat[(k, k)]
                    .abs()
                    .max(t_hat[(k, k + 1)].abs())
                    .max(t_hat[(k + 1, k)].abs())
                    .max(t_hat[(k + 1, k + 1)].abs());
                let smin = (T::Real::EPSILON * (cs_abs * s_blk + ct_abs * t_blk))
                    .max(T::Real::MIN_POSITIVE);

                let rhs_max = rhs[0].abs().max(rhs[1].abs());
                if rhs_max > overflow_cap {
                    let down = KernelScalar::div_fast(T::Real::ONE, rhs_max);
                    for val in &mut w[j..k] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs[0] = Complex::from_cartesian(rhs[0].re * down, rhs[0].im * down);
                    rhs[1] = Complex::from_cartesian(rhs[1].re * down, rhs[1].im * down);
                }

                let sys = [
                    [
                        cs * s_hat[(k, k)].conj() - ct_c * t_hat[(k, k)].conj(),
                        cs * s_hat[(k + 1, k)].conj() - ct_c * t_hat[(k + 1, k)].conj(),
                    ],
                    [
                        cs * s_hat[(k, k + 1)].conj() - ct_c * t_hat[(k, k + 1)].conj(),
                        cs * s_hat[(k + 1, k + 1)].conj() - ct_c * t_hat[(k + 1, k + 1)].conj(),
                    ],
                ];
                let sol = solve_small_complex_2x2_safeguarded(sys, rhs, smin)?;
                w[k] = sol[0];
                w[k + 1] = sol[1];
            }

            let mut max_w = T::Real::ZERO;
            for &val in &w[j..k + nk] {
                max_w = max_w.max(val.abs());
            }
            if max_w > overflow_cap {
                for val in &mut w[j..k + nk] {
                    *val = Complex::from_cartesian(
                        KernelScalar::div_fast(val.re, max_w),
                        KernelScalar::div_fast(val.im, max_w),
                    );
                }
            }
        }

        // Back-transform u = D_r * Q * w and normalize.
        for (r, dst) in col_vec.iter_mut().enumerate().take(n) {
            let mut sum = Complex::<T::Real>::ZERO;
            for (m, &wm) in w.iter().enumerate().take(n).skip(j) {
                sum = Arithmetic::mul_add(qz_to_complex(q[(r, m)]), wm, sum);
            }
            if let Some(bal) = balance {
                let dr = bal.row_scale(r);
                sum = Complex::from_cartesian(sum.re * dr, sum.im * dr);
            }
            *dst = sum;
        }
        qz_normalize_complex_vec(&mut col_vec);

        for (r, &val) in col_vec.iter().enumerate().take(n) {
            out[(r, j)] = val;
            if nb == 2 {
                out[(r, j + 1)] = val.conj();
            }
        }
    }

    Ok(out)
}
