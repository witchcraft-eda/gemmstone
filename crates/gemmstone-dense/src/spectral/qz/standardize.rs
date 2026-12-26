//! Real `2 × 2` generalized Schur block standardization (`DLAG2` / `DLAGV2`) and
//! homogeneous `(α, β)` generalized eigenvalue extraction.

use alloc::vec::Vec;
use gemmstone_core::{Complex, Elementary, Float, KernelScalar, Magnitude, One, Zero};

use crate::givens::{Givens, sym_jacobi_2x2};
use crate::mat::Mat;

use super::hessenberg::{
    apply_left_qz_givens, apply_right_qz_givens, deflate_zero_t_diagonal, normalize_t_diag_phase,
};

/// Standardize a `2x2` real pencil block `(S[k..=k+1, k..=k+1], T[k..=k+1, k..=k+1])`
/// following LAPACK `DLAG2` / `DLAGV2` without inverting `T_2`.
pub(super) fn standardize_real_qz_2x2<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    k: usize,
    n: usize,
    small_num: T::Real,
) -> bool {
    let eps = T::Real::EPSILON;
    let half = T::Real::from_f64(0.5);
    let four = T::Real::from_f64(4.0);
    let split_tol_factor = T::Real::from_f64(64.0);

    for _pass in 0..3 {
        t[(k + 1, k)] = T::ZERO;
        normalize_t_diag_phase(s, t, q, k, n);
        normalize_t_diag_phase(s, t, q, k + 1, n);

        if s[(k + 1, k)] == T::ZERO {
            return true;
        }

        let s11 = s[(k, k)].real();
        let s12 = s[(k, k + 1)].real();
        let s21 = s[(k + 1, k)].real();
        let s22 = s[(k + 1, k + 1)].real();
        let t11 = t[(k, k)].real();
        let t12 = t[(k, k + 1)].real();
        let t22 = t[(k + 1, k + 1)].real();

        let s_max = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
        if s_max == T::Real::ZERO {
            s[(k + 1, k)] = T::ZERO;
            return true;
        }

        if s21.abs() <= eps * (s11.abs() + s22.abs()).max(s_max) {
            s[(k + 1, k)] = T::ZERO;
            return true;
        }

        let t_max = t11.abs().max(t12.abs()).max(t22.abs());
        if t_max == T::Real::ZERO {
            deflate_zero_t_diagonal(s, t, q, z, k, k, k + 1);
            return true;
        }

        let as11 = KernelScalar::div_fast(s11, s_max);
        let as12 = KernelScalar::div_fast(s12, s_max);
        let as21 = KernelScalar::div_fast(s21, s_max);
        let as22 = KernelScalar::div_fast(s22, s_max);
        let bt11 = KernelScalar::div_fast(t11, t_max);
        let bt12 = KernelScalar::div_fast(t12, t_max);
        let bt22 = KernelScalar::div_fast(t22, t_max);

        let aq = bt11 * bt22;
        let bq = as11 * bt22 + as22 * bt11 - as21 * bt12;
        let cq = as11 * as22 - as12 * as21;

        let term1 = as11 * bt22 - as22 * bt11 + as21 * bt12;
        let term2 = four * as21 * bt22 * (as12 * bt11 - as11 * bt12);
        let disc = term1 * term1 + term2;

        if disc < T::Real::ZERO {
            diagonalize_real_upper_2x2(s, t, q, z, k, n);
            normalize_t_diag_phase(s, t, q, k, n);
            normalize_t_diag_phase(s, t, q, k + 1, n);

            if t[(k, k)].abs() <= small_num {
                deflate_zero_t_diagonal(s, t, q, z, k, k, k + 1);
                return true;
            }

            if t[(k + 1, k + 1)].abs() <= small_num {
                deflate_zero_t_diagonal(s, t, q, z, k, k + 1, k + 1);
                return true;
            }

            if s[(k + 1, k)] == T::ZERO {
                return true;
            }

            // Verify the diagonalized 2x2 block still has a strictly negative discriminant
            // using the same normalized formula as `extract_generalized_eigenvalues_into`;
            // if rounding after diagonalizing `T` makes `disc >= 0`, loop to split the real pair.
            let ds11 = s[(k, k)].real();
            let ds12 = s[(k, k + 1)].real();
            let ds21 = s[(k + 1, k)].real();
            let ds22 = s[(k + 1, k + 1)].real();
            let dt1 = t[(k, k)].real();
            let dt2 = t[(k + 1, k + 1)].real();
            let ds_max = ds11.abs().max(ds12.abs()).max(ds21.abs()).max(ds22.abs());
            if ds_max == T::Real::ZERO {
                s[(k + 1, k)] = T::ZERO;
                return true;
            }

            let (da, dd, dr) = if dt1 >= dt2 {
                let r = KernelScalar::div_fast(dt2, dt1);
                (
                    KernelScalar::div_fast(ds11, ds_max) * r,
                    KernelScalar::div_fast(ds22, ds_max),
                    r,
                )
            } else {
                let r = KernelScalar::div_fast(dt1, dt2);
                (
                    KernelScalar::div_fast(ds11, ds_max),
                    KernelScalar::div_fast(ds22, ds_max) * r,
                    r,
                )
            };

            let ddiff = da.midpoint(-dd);
            let ddisc = ddiff * ddiff
                + (KernelScalar::div_fast(ds12, ds_max) * KernelScalar::div_fast(ds21, ds_max))
                    * dr;
            if ddisc < T::Real::ZERO {
                return false;
            }

            continue;
        }

        let r_disc = disc.sqrt();
        let qq = half
            * if bq >= T::Real::ZERO {
                bq + r_disc
            } else {
                bq - r_disc
            };

        let root1 = if qq == T::Real::ZERO && aq == T::Real::ZERO {
            (T::Real::ONE, T::Real::ZERO)
        } else {
            (qq, aq)
        };
        let root2 = if qq != T::Real::ZERO {
            (cq, qq)
        } else {
            (T::Real::ZERO, T::Real::ONE)
        };

        let mut best_err = T::Real::MAX;
        let mut best_pair = (Givens::<T>::IDENTITY, Givens::<T>::IDENTITY);

        for (raw_al, raw_be) in [root1, root2] {
            let ab_max = raw_al.abs().max(raw_be.abs());
            if ab_max == T::Real::ZERO {
                continue;
            }

            let al = KernelScalar::div_fast(raw_al, ab_max);
            let be = KernelScalar::div_fast(raw_be, ab_max);

            let m00 = be * as11 - al * bt11;
            let m01 = be * as12 - al * bt12;
            let m10 = be * as21;
            let m11 = be * as22 - al * bt22;

            let norm_r0 = m00.hypot(m01);
            let norm_r1 = m10.hypot(m11);
            let (mx_row, my_row) = if norm_r0 >= norm_r1 {
                (m00, m01)
            } else {
                (m10, m11)
            };
            let (gr_row, _) =
                Givens::<T>::lartg_eliminate_first_col(T::from_real(mx_row), T::from_real(my_row));

            let g00 = m00 * m00 + m10 * m10;
            let g11 = m01 * m01 + m11 * m11;
            let g01 = m00 * m01 + m10 * m11;
            let gr_svd = if g01 == T::Real::ZERO {
                if g00 <= g11 {
                    Givens::<T>::IDENTITY
                } else {
                    Givens::<T>::from_real(T::Real::ZERO, T::Real::ONE)
                }
            } else {
                let jac = sym_jacobi_2x2(g00, g01, g11);
                Givens::<T>::from_real(jac.c, jac.s)
            };

            for gr in [gr_row, gr_svd] {
                let (cr, sr_r) = (gr.c, gr.s.real());
                let su0 = cr * as11 - sr_r * as12;
                let su1 = cr * as21 - sr_r * as22;
                let tv0 = cr * bt11 - sr_r * bt12;
                let tv1 = -sr_r * bt22;

                let (gl_s, _) = Givens::<T>::lartg(T::from_real(su0), T::from_real(su1));
                let (gl_t, _) = Givens::<T>::lartg(T::from_real(tv0), T::from_real(tv1));

                // Following LAPACK DLAGV2: when |be| >= |al|, `(B * G_R)[:, 0]` is free of
                // catastrophic cancellation so `gl_t` zeroes `T[(k+1, k)]` cleanly while preserving
                // tiny `T[(k+1, k+1)]` determinants; when |al| > |be|, `gl_s` is better conditioned.
                let preferred_gl = if be.abs() >= al.abs() { gl_t } else { gl_s };
                let (cl, sl_r) = (preferred_gl.c, preferred_gl.s.real());
                let res_s = (-sl_r * su0 + cl * su1).abs();
                let res_t = (-sl_r * tv0 + cl * tv1).abs();
                let err = res_s.max(res_t);
                if err < best_err {
                    best_err = err;
                    best_pair = (gr, preferred_gl);
                }
            }
        }

        let (gr, gl) = best_pair;
        apply_right_qz_givens(s, t, z, k, k + 1, gr, k + 2, k + 1, n);
        apply_left_qz_givens(s, t, q, k, k + 1, gl, k, k, n);

        if t[(k + 1, k)] != T::ZERO {
            if t[(k, k)].abs() >= t[(k + 1, k + 1)].abs() {
                let (gl_fix, rl) = Givens::lartg(t[(k, k)], t[(k + 1, k)]);
                apply_left_qz_givens(s, t, q, k, k + 1, gl_fix, k, k, n);
                t[(k, k)] = rl;
                t[(k + 1, k)] = T::ZERO;
            } else {
                let (gr_fix, rr) =
                    Givens::lartg_eliminate_first_col(t[(k + 1, k)], t[(k + 1, k + 1)]);
                apply_right_qz_givens(s, t, z, k, k + 1, gr_fix, k + 2, k + 1, n);
                t[(k + 1, k)] = T::ZERO;
                t[(k + 1, k + 1)] = rr;
            }
        }

        if s[(k + 1, k)].abs() <= split_tol_factor * eps * s_max {
            s[(k + 1, k)] = T::ZERO;
            normalize_t_diag_phase(s, t, q, k, n);
            normalize_t_diag_phase(s, t, q, k + 1, n);
            return true;
        }
    }

    diagonalize_real_upper_2x2(s, t, q, z, k, n);
    normalize_t_diag_phase(s, t, q, k, n);
    normalize_t_diag_phase(s, t, q, k + 1, n);

    if t[(k, k)].abs() <= small_num {
        deflate_zero_t_diagonal(s, t, q, z, k, k, k + 1);
        return true;
    }

    if t[(k + 1, k + 1)].abs() <= small_num {
        deflate_zero_t_diagonal(s, t, q, z, k, k + 1, k + 1);
        return true;
    }

    if s[(k + 1, k)].abs()
        <= split_tol_factor
            * eps
            * s[(k, k)]
                .abs()
                .max(s[(k, k + 1)].abs())
                .max(s[(k + 1, k + 1)].abs())
    {
        s[(k + 1, k)] = T::ZERO;
        return true;
    }

    false
}

/// Diagonalize real `2x2` upper-triangular `T[k..=k+1, k..=k+1] = [[a, b], [0, d]]` via exact
/// `2x2` SVD, applying orthogonal left/right Givens rotations across full `(S, T, Q, Z)`.
fn diagonalize_real_upper_2x2<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    k: usize,
    n: usize,
) {
    t[(k + 1, k)] = T::ZERO;
    let a = t[(k, k)].real();
    let b = t[(k, k + 1)].real();
    let d = t[(k + 1, k + 1)].real();
    if b == T::Real::ZERO {
        return;
    }

    let scale = a.abs().max(b.abs()).max(d.abs());
    if scale == T::Real::ZERO {
        t[(k, k + 1)] = T::ZERO;
        return;
    }

    let as_v = KernelScalar::div_fast(a, scale);
    let bs_v = KernelScalar::div_fast(b, scale);
    let ds_v = KernelScalar::div_fast(d, scale);

    let m11 = as_v * as_v + bs_v * bs_v;
    let m22 = ds_v * ds_v;
    let m12 = bs_v * ds_v;
    if m12 != T::Real::ZERO {
        let jac = sym_jacobi_2x2(m11, m12, m22);
        let gl = Givens::<T>::from_real(jac.c, -jac.s);
        apply_left_qz_givens(s, t, q, k, k + 1, gl, k, k, n);
    }

    let r0_norm = t[(k, k)].abs().hypot(t[(k, k + 1)].abs());
    let r1_norm = t[(k + 1, k)].abs().hypot(t[(k + 1, k + 1)].abs());
    let gr = if r0_norm >= r1_norm {
        Givens::lartg_eliminate_second_col(t[(k, k)], t[(k, k + 1)]).0
    } else {
        Givens::lartg_eliminate_first_col(t[(k + 1, k)], t[(k + 1, k + 1)]).0
    };

    apply_right_qz_givens(s, t, z, k, k + 1, gr, k + 2, k + 1, n);
    t[(k + 1, k)] = T::ZERO;
    t[(k, k + 1)] = T::ZERO;
}

pub(super) fn extract_generalized_eigenvalues_into<T: KernelScalar>(
    s: &Mat<T>,
    t: &Mat<T>,
    is_real_field: bool,
    out: &mut Vec<(Complex<T::Real>, T::Real)>,
) {
    let n = s.nrows();
    out.clear();
    debug_assert!(out.capacity() >= n);

    if !is_real_field {
        for i in 0..n {
            let sii = s[(i, i)];
            let beta = t[(i, i)].real().max(T::Real::ZERO);
            out.push((Complex::from_cartesian(sii.real(), sii.imag()), beta));
        }
        return;
    }

    let mut i = 0usize;
    while i < n {
        if i + 1 < n && s[(i + 1, i)] != T::ZERO {
            let t1 = t[(i, i)].real().max(T::Real::ZERO);
            let t2 = t[(i + 1, i + 1)].real().max(T::Real::ZERO);

            if t1 > T::Real::ZERO && t2 > T::Real::ZERO {
                let s11 = s[(i, i)].real();
                let s12 = s[(i, i + 1)].real();
                let s21 = s[(i + 1, i)].real();
                let s22 = s[(i + 1, i + 1)].real();
                let s_scale = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());

                if s_scale == T::Real::ZERO {
                    out.push((Complex::from_cartesian(T::Real::ZERO, T::Real::ZERO), t1));
                    out.push((Complex::from_cartesian(T::Real::ZERO, T::Real::ZERO), t2));
                } else {
                    // Normalize S by `s_scale` and use ratio `r = min(t1, t2) / max(t1, t2) <= 1`
                    // so neither `a_term` nor `d_term` can overflow `T::Real::MAX` on extreme
                    // `(large, small)` pencils.
                    let as11 = KernelScalar::div_fast(s11, s_scale);
                    let as12 = KernelScalar::div_fast(s12, s_scale);
                    let as21 = KernelScalar::div_fast(s21, s_scale);
                    let as22 = KernelScalar::div_fast(s22, s_scale);
                    let (a_term, d_term, r, beta_raw) = if t1 >= t2 {
                        let r = KernelScalar::div_fast(t2, t1);
                        (as11 * r, as22, r, t2)
                    } else {
                        let r = KernelScalar::div_fast(t1, t2);
                        (as11, as22 * r, r, t1)
                    };

                    let tr_half = a_term.midpoint(d_term);
                    let diff_half = a_term.midpoint(-d_term);
                    let bc_r = (as12 * as21) * r;
                    let disc = diff_half * diff_half + bc_r;

                    if disc < T::Real::ZERO {
                        let imag_norm = (-disc).sqrt();
                        // Keep `alpha` strictly finite even when `s_scale` is near `T::Real::MAX`.
                        let mag = tr_half.abs().max(imag_norm);
                        let (alpha_re, alpha_im, beta) = if mag > T::Real::ONE {
                            let inv = KernelScalar::div_fast(T::Real::ONE, mag);
                            (
                                (tr_half * inv) * s_scale,
                                (imag_norm * inv) * s_scale,
                                beta_raw * inv,
                            )
                        } else {
                            (tr_half * s_scale, imag_norm * s_scale, beta_raw)
                        };
                        let alpha_re = if alpha_re == T::Real::ZERO {
                            T::Real::ZERO
                        } else {
                            alpha_re
                        };
                        out.push((Complex::from_cartesian(alpha_re, alpha_im), beta));
                        out.push((Complex::from_cartesian(alpha_re, -alpha_im), beta));
                    } else {
                        let root = disc.sqrt();
                        let e1 = tr_half + root;
                        let e2 = tr_half - root;
                        let mag = e1.abs().max(e2.abs());
                        let (a1, a2, beta) = if mag > T::Real::ONE {
                            let inv = KernelScalar::div_fast(T::Real::ONE, mag);
                            ((e1 * inv) * s_scale, (e2 * inv) * s_scale, beta_raw * inv)
                        } else {
                            (e1 * s_scale, e2 * s_scale, beta_raw)
                        };
                        out.push((Complex::from_cartesian(a1, T::Real::ZERO), beta));
                        out.push((Complex::from_cartesian(a2, T::Real::ZERO), beta));
                    }
                }
            } else {
                out.push((Complex::from_cartesian(s[(i, i)].real(), T::Real::ZERO), t1));
                out.push((
                    Complex::from_cartesian(s[(i + 1, i + 1)].real(), T::Real::ZERO),
                    t2,
                ));
            }
            i += 2;
        } else {
            out.push((
                Complex::from_cartesian(s[(i, i)].real(), T::Real::ZERO),
                t[(i, i)].real().max(T::Real::ZERO),
            ));
            i += 1;
        }
    }
}
