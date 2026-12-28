//! Zero-allocation view-based `2 × 2` QZ standardization and adjacent QZ block swapping.

use gemmstone_core::{
    Arithmetic, Elementary, Float, KernelReal, KernelScalar, Magnitude, MatrixViewMut, One, Zero,
};

use crate::error::SolveError;
use crate::givens::{Givens, sym_jacobi_2x2};

use super::super::hessenberg::{
    apply_left_qz_givens_view, apply_right_qz_givens_view, canonicalize_zero,
    deflate_zero_t_diagonal_view, normalize_t_diag_phase_view,
};
use super::super::reorder::{
    householder_qr_small_real, qz_scale_down, solve_small_complete_pivot_scaled,
};

pub(super) fn standardize_real_qz_2x2_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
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
        normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k, n);
        normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k + 1, n);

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
            deflate_zero_t_diagonal_view(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                z.reborrow(),
                k,
                k,
                k + 1,
            );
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
            diagonalize_real_upper_2x2_view(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                z.reborrow(),
                k,
                n,
            );
            normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k, n);
            normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k + 1, n);

            if t[(k, k)].abs() <= small_num {
                deflate_zero_t_diagonal_view(
                    s.reborrow(),
                    t.reborrow(),
                    q.reborrow(),
                    z.reborrow(),
                    k,
                    k,
                    k + 1,
                );
                return true;
            }

            if t[(k + 1, k + 1)].abs() <= small_num {
                deflate_zero_t_diagonal_view(
                    s.reborrow(),
                    t.reborrow(),
                    q.reborrow(),
                    z.reborrow(),
                    k,
                    k + 1,
                    k + 1,
                );
                return true;
            }

            if s[(k + 1, k)] == T::ZERO {
                return true;
            }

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
        apply_right_qz_givens_view(
            s.reborrow(),
            t.reborrow(),
            z.reborrow(),
            k,
            k + 1,
            gr,
            k + 2,
            k + 1,
            n,
        );
        apply_left_qz_givens_view(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            k,
            k + 1,
            gl,
            k,
            k,
            n,
        );

        if t[(k + 1, k)] != T::ZERO {
            if t[(k, k)].abs() >= t[(k + 1, k + 1)].abs() {
                let (gl_fix, rl) = Givens::lartg(t[(k, k)], t[(k + 1, k)]);
                apply_left_qz_givens_view(
                    s.reborrow(),
                    t.reborrow(),
                    q.reborrow(),
                    k,
                    k + 1,
                    gl_fix,
                    k,
                    k,
                    n,
                );
                t[(k, k)] = rl;
                t[(k + 1, k)] = T::ZERO;
            } else {
                let (gr_fix, rr) =
                    Givens::lartg_eliminate_first_col(t[(k + 1, k)], t[(k + 1, k + 1)]);
                apply_right_qz_givens_view(
                    s.reborrow(),
                    t.reborrow(),
                    z.reborrow(),
                    k,
                    k + 1,
                    gr_fix,
                    k + 2,
                    k + 1,
                    n,
                );
                t[(k + 1, k)] = T::ZERO;
                t[(k + 1, k + 1)] = rr;
            }
        }

        if s[(k + 1, k)].abs() <= split_tol_factor * eps * s_max {
            s[(k + 1, k)] = T::ZERO;
            normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k, n);
            normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k + 1, n);
            return true;
        }
    }

    diagonalize_real_upper_2x2_view(s.reborrow(), t.reborrow(), q.reborrow(), z.reborrow(), k, n);
    normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k, n);
    normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k + 1, n);

    if t[(k, k)].abs() <= small_num {
        deflate_zero_t_diagonal_view(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            k,
            k,
            k + 1,
        );
        return true;
    }

    if t[(k + 1, k + 1)].abs() <= small_num {
        deflate_zero_t_diagonal_view(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            k,
            k + 1,
            k + 1,
        );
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

fn diagonalize_real_upper_2x2_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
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
        apply_left_qz_givens_view(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            k,
            k + 1,
            gl,
            k,
            k,
            n,
        );
    }

    let r0_norm = t[(k, k)].abs().hypot(t[(k, k + 1)].abs());
    let r1_norm = t[(k + 1, k)].abs().hypot(t[(k + 1, k + 1)].abs());
    let gr = if r0_norm >= r1_norm {
        Givens::lartg_eliminate_second_col(t[(k, k)], t[(k, k + 1)]).0
    } else {
        Givens::lartg_eliminate_first_col(t[(k + 1, k)], t[(k + 1, k + 1)]).0
    };

    apply_right_qz_givens_view(
        s.reborrow(),
        t.reborrow(),
        z.reborrow(),
        k,
        k + 1,
        gr,
        k + 2,
        k + 1,
        n,
    );
    t[(k + 1, k)] = T::ZERO;
    t[(k, k + 1)] = T::ZERO;
}

fn small_frob_2x2_view<T: KernelScalar>(m: [[T; 2]; 2]) -> T::Real {
    let mut scale = T::Real::ZERO;
    for row in &m {
        for &val in row {
            scale = scale.max(val.abs());
        }
    }

    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let mut sum = T::Real::ZERO;
    for row in &m {
        for &val in row {
            let v = qz_scale_down(val, scale);
            sum += v.abs_sq();
        }
    }

    scale * sum.sqrt()
}

fn small_frob_rect_view<R: KernelReal>(
    m: &[[R; 4]; 4],
    rows: core::ops::Range<usize>,
    cols: core::ops::Range<usize>,
) -> R {
    let mut scale = R::ZERO;
    for row in &m[rows.clone()] {
        for &val in &row[cols.clone()] {
            scale = scale.max(val.abs());
        }
    }

    if scale == R::ZERO {
        return R::ZERO;
    }

    let mut sum = R::ZERO;
    for row in &m[rows] {
        for &val in &row[cols.clone()] {
            let v = KernelScalar::div_fast(val, scale);
            sum += v * v;
        }
    }

    scale * sum.sqrt()
}

fn eval_1x1_candidate_view<T: KernelScalar>(
    s_loc: [[T; 2]; 2],
    t_loc: [[T; 2]; 2],
    gl: Givens<T>,
    gr: Givens<T>,
) -> (T::Real, T::Real) {
    let (sr00, _) = gr.apply_2_right(s_loc[0][0], s_loc[0][1]);
    let (sr10, _) = gr.apply_2_right(s_loc[1][0], s_loc[1][1]);
    let (_, s10_new) = gl.apply_2(sr00, sr10);

    let (tr00, _) = gr.apply_2_right(t_loc[0][0], t_loc[0][1]);
    let (tr10, _) = gr.apply_2_right(t_loc[1][0], t_loc[1][1]);
    let (_, t10_new) = gl.apply_2(tr00, tr10);

    (s10_new.abs(), t10_new.abs())
}

pub(super) fn swap_qz_1x1_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    j: usize,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let s00 = s[(j, j)];
    let s01 = s[(j, j + 1)];
    let s11 = s[(j + 1, j + 1)];
    let t00 = t[(j, j)];
    let t01 = t[(j, j + 1)];
    let t11 = t[(j + 1, j + 1)];

    let s_loc = [[s00, s01], [T::ZERO, s11]];
    let t_loc = [[t00, t01], [T::ZERO, t11]];

    let s_frob = small_frob_2x2_view(s_loc);
    let t_frob = small_frob_2x2_view(t_loc);

    let eps = T::Real::EPSILON;
    let smlnum = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps);
    let twenty = T::Real::from_f64(20.0);
    let thresha = (twenty * eps * s_frob).max(smlnum);
    let threshb = (twenty * eps * t_frob).max(smlnum);

    let s_sc = s00.abs().max(s01.abs()).max(s11.abs());
    let t_sc = t00.abs().max(t01.abs()).max(t11.abs());

    let g_swap_l = Givens::<T>::from_real(T::Real::ZERO, T::Real::ONE);
    let g_swap_r = Givens::<T>::from_real(T::Real::ZERO, -T::Real::ONE);

    let mut chosen: Option<(Givens<T>, Givens<T>)> = None;

    if s_sc == T::Real::ZERO && t_sc == T::Real::ZERO {
        chosen = Some((Givens::IDENTITY, Givens::IDENTITY));
    } else if s_sc == T::Real::ZERO {
        let (gl, gr) = if t00 == T::ZERO && t11 != T::ZERO {
            let (v0, _) = g_swap_r.apply_2_right(t00, t01);
            let (v1, _) = g_swap_r.apply_2_right(T::ZERO, t11);
            let (gl_c, _) = Givens::lartg(v0, v1);
            (gl_c, g_swap_r)
        } else if t00 != T::ZERO && t11 == T::ZERO {
            let (_, r0) = g_swap_l.apply_2(t00, T::ZERO);
            let (_, r1) = g_swap_l.apply_2(t01, t11);
            let (gr_c, _) = Givens::lartg_eliminate_first_col(r0, r1);
            (g_swap_l, gr_c)
        } else {
            (Givens::IDENTITY, Givens::IDENTITY)
        };
        let (da, db) = eval_1x1_candidate_view(s_loc, t_loc, gl, gr);
        if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
            chosen = Some((gl, gr));
        }
    } else if t_sc == T::Real::ZERO {
        let (gl, gr) = if s00 == T::ZERO && s11 != T::ZERO {
            let (v0, _) = g_swap_r.apply_2_right(s00, s01);
            let (v1, _) = g_swap_r.apply_2_right(T::ZERO, s11);
            let (gl_c, _) = Givens::lartg(v0, v1);
            (gl_c, g_swap_r)
        } else if s00 != T::ZERO && s11 == T::ZERO {
            let (_, r0) = g_swap_l.apply_2(s00, T::ZERO);
            let (_, r1) = g_swap_l.apply_2(s01, s11);
            let (gr_c, _) = Givens::lartg_eliminate_first_col(r0, r1);
            (g_swap_l, gr_c)
        } else {
            (Givens::IDENTITY, Givens::IDENTITY)
        };
        let (da, db) = eval_1x1_candidate_view(s_loc, t_loc, gl, gr);
        if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
            chosen = Some((gl, gr));
        }
    } else {
        let sh00 = qz_scale_down(s00, s_sc);
        let sh01 = qz_scale_down(s01, s_sc);
        let sh11 = qz_scale_down(s11, s_sc);
        let th00 = qz_scale_down(t00, t_sc);
        let th01 = qz_scale_down(t01, t_sc);
        let th11 = qz_scale_down(t11, t_sc);

        let zero_0 = s00 == T::ZERO && t00 == T::ZERO;
        let zero_1 = s11 == T::ZERO && t11 == T::ZERO;

        if zero_0 && zero_1 {
            chosen = Some((Givens::IDENTITY, Givens::IDENTITY));
        } else if zero_0 {
            let (sa0, _) = g_swap_r.apply_2_right(sh00, sh01);
            let (sa1, _) = g_swap_r.apply_2_right(T::ZERO, sh11);
            let (ta0, _) = g_swap_r.apply_2_right(th00, th01);
            let (ta1, _) = g_swap_r.apply_2_right(T::ZERO, th11);
            let (gl_c, _) = if sa0.abs() + sa1.abs() >= ta0.abs() + ta1.abs() {
                Givens::lartg(sa0, sa1)
            } else {
                Givens::lartg(ta0, ta1)
            };
            let (da, db) = eval_1x1_candidate_view(s_loc, t_loc, gl_c, g_swap_r);
            if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
                chosen = Some((gl_c, g_swap_r));
            }
        } else if zero_1 {
            let (_, sb0) = g_swap_l.apply_2(sh00, T::ZERO);
            let (_, sb1) = g_swap_l.apply_2(sh01, sh11);
            let (_, tb0) = g_swap_l.apply_2(th00, T::ZERO);
            let (_, tb1) = g_swap_l.apply_2(th01, th11);
            let (gr_c, _) = if sb0.abs() + sb1.abs() >= tb0.abs() + tb1.abs() {
                Givens::lartg_eliminate_first_col(sb0, sb1)
            } else {
                Givens::lartg_eliminate_first_col(tb0, tb1)
            };
            let (da, db) = eval_1x1_candidate_view(s_loc, t_loc, g_swap_l, gr_c);
            if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
                chosen = Some((g_swap_l, gr_c));
            }
        } else {
            let p1 = sh11.abs().max(th11.abs());
            let st11 = qz_scale_down(sh11, p1);
            let tt11 = qz_scale_down(th11, p1);
            let f_p = KernelScalar::mul_fast(tt11, sh01) - KernelScalar::mul_fast(st11, th01);
            let g_p = KernelScalar::mul_fast(tt11, sh00) - KernelScalar::mul_fast(st11, th00);

            if g_p == T::ZERO {
                chosen = Some((Givens::IDENTITY, Givens::IDENTITY));
            } else {
                let mut best_score = T::Real::MAX;

                let (gr_p, _) = Givens::lartg_eliminate_first_col(g_p, f_p);
                let (sa0, _) = gr_p.apply_2_right(sh00, sh01);
                let (sa1, _) = gr_p.apply_2_right(T::ZERO, sh11);
                let (ta0, _) = gr_p.apply_2_right(th00, th01);
                let (ta1, _) = gr_p.apply_2_right(T::ZERO, th11);
                let (gl_p, _) = if sa0.abs() + sa1.abs() >= ta0.abs() + ta1.abs() {
                    Givens::lartg(sa0, sa1)
                } else {
                    Givens::lartg(ta0, ta1)
                };
                let (da_p, db_p) = eval_1x1_candidate_view(s_loc, t_loc, gl_p, gr_p);
                if da_p.is_finite() && db_p.is_finite() && da_p <= thresha && db_p <= threshb {
                    let score = KernelScalar::div_fast(da_p, thresha)
                        .max(KernelScalar::div_fast(db_p, threshb));
                    best_score = score;
                    chosen = Some((gl_p, gr_p));
                }

                let p0 = sh00.abs().max(th00.abs());
                let st00 = qz_scale_down(sh00, p0);
                let tt00 = qz_scale_down(th00, p0);
                let f_d = KernelScalar::mul_fast(tt00, sh01) - KernelScalar::mul_fast(st00, th01);
                let g_d = KernelScalar::mul_fast(tt00, sh11) - KernelScalar::mul_fast(st00, th11);
                if g_d != T::ZERO {
                    let (gl_d, _) = Givens::lartg(f_d, g_d);
                    let (_, sb0) = gl_d.apply_2(sh00, T::ZERO);
                    let (_, sb1) = gl_d.apply_2(sh01, sh11);
                    let (_, tb0) = gl_d.apply_2(th00, T::ZERO);
                    let (_, tb1) = gl_d.apply_2(th01, th11);
                    let (gr_d, _) = if sb0.abs() + sb1.abs() >= tb0.abs() + tb1.abs() {
                        Givens::lartg_eliminate_first_col(sb0, sb1)
                    } else {
                        Givens::lartg_eliminate_first_col(tb0, tb1)
                    };
                    let (da_d, db_d) = eval_1x1_candidate_view(s_loc, t_loc, gl_d, gr_d);
                    if da_d.is_finite() && db_d.is_finite() && da_d <= thresha && db_d <= threshb {
                        let score = KernelScalar::div_fast(da_d, thresha)
                            .max(KernelScalar::div_fast(db_d, threshb));
                        if score < best_score {
                            chosen = Some((gl_d, gr_d));
                        }
                    }
                }
            }
        }
    }

    let Some((gl, gr)) = chosen else {
        return Err(SolveError::ConvergenceFailure);
    };

    apply_left_qz_givens_view(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        j,
        j + 1,
        gl,
        j,
        j,
        n,
    );
    apply_right_qz_givens_view(
        s.reborrow(),
        t.reborrow(),
        z.reborrow(),
        j,
        j + 1,
        gr,
        j + 2,
        j + 1,
        n,
    );

    s[(j + 1, j)] = T::ZERO;
    t[(j + 1, j)] = T::ZERO;

    normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), j, n);
    normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), j + 1, n);

    s[(j, j)] = canonicalize_zero(s[(j, j)]);
    s[(j, j + 1)] = canonicalize_zero(s[(j, j + 1)]);
    s[(j + 1, j + 1)] = canonicalize_zero(s[(j + 1, j + 1)]);
    t[(j, j)] = canonicalize_zero(t[(j, j)]);
    t[(j, j + 1)] = canonicalize_zero(t[(j, j + 1)]);
    t[(j + 1, j + 1)] = canonicalize_zero(t[(j + 1, j + 1)]);

    Ok(())
}

type LocalQzPair4<R> = ([[R; 4]; 4], [[R; 4]; 4]);

fn solve_qz_block_swap_local_view<R: KernelReal>(
    s_loc: [[R; 4]; 4],
    t_loc: [[R; 4]; 4],
    n1: usize,
    n2: usize,
    thresha: R,
    threshb: R,
) -> Option<LocalQzPair4<R>> {
    let m = n1 + n2;
    let k = n1 * n2;
    let d = 2 * k;
    let eps = R::EPSILON;

    let mut s_sc = R::ZERO;
    let mut t_sc = R::ZERO;
    for r in 0..m {
        for c in 0..m {
            s_sc = s_sc.max(s_loc[r][c].abs());
            t_sc = t_sc.max(t_loc[r][c].abs());
        }
    }

    let mut s_hat = [[R::ZERO; 4]; 4];
    let mut t_hat = [[R::ZERO; 4]; 4];
    for r in 0..m {
        for c in 0..m {
            if s_sc > R::ZERO {
                s_hat[r][c] = KernelScalar::div_fast(s_loc[r][c], s_sc);
            }
            if t_sc > R::ZERO {
                t_hat[r][c] = KernelScalar::div_fast(t_loc[r][c], t_sc);
            }
        }
    }

    let mut sys = [[R::ZERO; 8]; 8];
    let mut rhs = [R::ZERO; 8];

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let eq1 = q_idx * n1 + p_idx;
            let eq2 = k + eq1;

            rhs[eq1] = s_hat[p_idx][n1 + q_idx];
            rhs[eq2] = t_hat[p_idx][n1 + q_idx];

            for r in 0..n1 {
                sys[eq1][q_idx * n1 + r] += s_hat[p_idx][r];
                sys[eq2][q_idx * n1 + r] += t_hat[p_idx][r];
            }

            for s_i in 0..n2 {
                sys[eq1][k + s_i * n1 + p_idx] -= s_hat[n1 + s_i][n1 + q_idx];
                sys[eq2][k + s_i * n1 + p_idx] -= t_hat[n1 + s_i][n1 + q_idx];
            }
        }
    }

    let (sol, scale, exact_zero) = solve_small_complete_pivot_scaled::<R, 8>(sys, rhs, d);
    if !scale.is_finite() || scale == R::ZERO {
        return None;
    }

    let mut r_max = R::ZERO;
    let mut l_max = R::ZERO;
    let mut w_r = [[R::ZERO; 2]; 4];
    let mut w_l = [[R::ZERO; 2]; 4];

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let idx = q_idx * n1 + p_idx;
            let rv = sol[idx];
            let lv = sol[k + idx];
            w_r[p_idx][q_idx] = rv;
            w_l[p_idx][q_idx] = lv;
            r_max = r_max.max(rv.abs());
            l_max = l_max.max(lv.abs());
        }
        w_r[n1 + q_idx][q_idx] = -scale;
        w_l[n1 + q_idx][q_idx] = -scale;
    }

    if n1 == 2 && n2 == 2 && (exact_zero || scale <= eps * r_max.max(l_max)) {
        return None;
    }

    let z_loc = householder_qr_small_real(w_r, m, n2);
    let q_loc = householder_qr_small_real(w_l, m, n2);

    let mut sz = [[R::ZERO; 4]; 4];
    let mut tz = [[R::ZERO; 4]; 4];
    for i in 0..m {
        for j in 0..m {
            let mut acc_s = R::ZERO;
            let mut acc_t = R::ZERO;
            for p in 0..m {
                acc_s += s_hat[i][p] * z_loc[p][j];
                acc_t += t_hat[i][p] * z_loc[p][j];
            }
            sz[i][j] = acc_s;
            tz[i][j] = acc_t;
        }
    }

    let mut s_new = [[R::ZERO; 4]; 4];
    let mut t_new = [[R::ZERO; 4]; 4];
    for i in 0..m {
        for j in 0..m {
            let mut acc_s = R::ZERO;
            let mut acc_t = R::ZERO;
            for p in 0..m {
                acc_s += q_loc[p][i] * sz[p][j];
                acc_t += q_loc[p][i] * tz[p][j];
            }
            s_new[i][j] = acc_s;
            t_new[i][j] = acc_t;
        }
    }

    let dnorma = small_frob_rect_view(&s_new, n2..m, 0..n2) * s_sc;
    let dnormb = small_frob_rect_view(&t_new, n2..m, 0..n2) * t_sc;
    if dnorma.is_finite() && dnormb.is_finite() && dnorma <= thresha && dnormb <= threshb {
        Some((q_loc, z_loc))
    } else {
        None
    }
}

fn standardize_swapped_qz_block_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    k: usize,
    blk_size: usize,
) {
    let n = s.nrows();
    if blk_size == 1 {
        normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k, n);
        s[(k, k)] = canonicalize_zero(s[(k, k)]);
        t[(k, k)] = canonicalize_zero(t[(k, k)]);
        return;
    }

    if t[(k + 1, k)] != T::ZERO {
        let (gl, r) = Givens::lartg(t[(k, k)], t[(k + 1, k)]);
        apply_left_qz_givens_view(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            k,
            k + 1,
            gl,
            k,
            k,
            n,
        );
        t[(k, k)] = r;
        t[(k + 1, k)] = T::ZERO;
    }

    let eps = T::Real::EPSILON;
    let t_blk_max = t[(k, k)]
        .abs()
        .max(t[(k, k + 1)].abs())
        .max(t[(k + 1, k + 1)].abs());
    let blk_small_num = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps).min(t_blk_max * eps);

    let _ = standardize_real_qz_2x2_view(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        z.reborrow(),
        k,
        n,
        blk_small_num,
    );

    t[(k + 1, k)] = T::ZERO;
    normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k, n);
    normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), k + 1, n);

    for r in k..=(k + 1) {
        for c in k..=(k + 1) {
            s[(r, c)] = canonicalize_zero(s[(r, c)]);
            t[(r, c)] = canonicalize_zero(t[(r, c)]);
        }
    }
}

fn swap_qz_block_real_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let m = n1 + n2;

    let mut s_loc = [[T::Real::ZERO; 4]; 4];
    let mut t_loc = [[T::Real::ZERO; 4]; 4];
    for r in 0..m {
        for c in 0..m {
            s_loc[r][c] = s[(j1 + r, j1 + c)].real();
            t_loc[r][c] = t[(j1 + r, j1 + c)].real();
        }
    }

    let mut zero_coupling = true;
    for p in 0..n1 {
        for q_idx in 0..n2 {
            if s_loc[p][n1 + q_idx] != T::Real::ZERO || t_loc[p][n1 + q_idx] != T::Real::ZERO {
                zero_coupling = false;
                break;
            }
        }
    }

    let (q_loc, z_loc) = if zero_coupling {
        let mut perm = [[T::Real::ZERO; 4]; 4];
        for q_idx in 0..n2 {
            perm[n1 + q_idx][q_idx] = T::Real::ONE;
        }
        for p in 0..n1 {
            perm[p][n2 + p] = T::Real::ONE;
        }
        (perm, perm)
    } else {
        let eps = T::Real::EPSILON;
        let smlnum = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps);
        let twenty = T::Real::from_f64(20.0);
        let s_frob = small_frob_rect_view(&s_loc, 0..m, 0..m);
        let t_frob = small_frob_rect_view(&t_loc, 0..m, 0..m);
        let thresha = (twenty * eps * s_frob).max(smlnum);
        let threshb = (twenty * eps * t_frob).max(smlnum);

        if let Some(pair) = solve_qz_block_swap_local_view(s_loc, t_loc, n1, n2, thresha, threshb) {
            pair
        } else {
            let mut s_rev = [[T::Real::ZERO; 4]; 4];
            let mut t_rev = [[T::Real::ZERO; 4]; 4];
            for r in 0..m {
                for c in 0..m {
                    s_rev[r][c] = s_loc[m - 1 - c][m - 1 - r];
                    t_rev[r][c] = t_loc[m - 1 - c][m - 1 - r];
                }
            }

            let Some((q_rev, z_rev)) =
                solve_qz_block_swap_local_view(s_rev, t_rev, n2, n1, thresha, threshb)
            else {
                return Err(SolveError::ConvergenceFailure);
            };

            let mut q_dual = [[T::Real::ZERO; 4]; 4];
            let mut z_dual = [[T::Real::ZERO; 4]; 4];
            for r in 0..m {
                for c in 0..m {
                    q_dual[r][c] = z_rev[m - 1 - r][m - 1 - c];
                    z_dual[r][c] = q_rev[m - 1 - r][m - 1 - c];
                }
            }
            (q_dual, z_dual)
        }
    };

    for c in j1..n {
        let mut tmp_s = [T::ZERO; 4];
        let mut tmp_t = [T::ZERO; 4];
        for i in 0..m {
            let mut acc_s = T::ZERO;
            let mut acc_t = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(m) {
                let q_pi = T::from_real(q_row[i]);
                acc_s = Arithmetic::mul_add(q_pi, s[(j1 + p, c)], acc_s);
                acc_t = Arithmetic::mul_add(q_pi, t[(j1 + p, c)], acc_t);
            }
            tmp_s[i] = acc_s;
            tmp_t[i] = acc_t;
        }
        for i in 0..m {
            s[(j1 + i, c)] = tmp_s[i];
            t[(j1 + i, c)] = tmp_t[i];
        }
    }

    for r in 0..n {
        let mut tmp_q = [T::ZERO; 4];
        for (j, dst) in tmp_q.iter_mut().enumerate().take(m) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(m) {
                acc = Arithmetic::mul_add(q[(r, j1 + p)], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp_q.iter().enumerate().take(m) {
            q[(r, j1 + j)] = val;
        }
    }

    for r in 0..(j1 + m) {
        let mut tmp_s = [T::ZERO; 4];
        let mut tmp_t = [T::ZERO; 4];
        for j in 0..m {
            let mut acc_s = T::ZERO;
            let mut acc_t = T::ZERO;
            for (p, z_row) in z_loc.iter().enumerate().take(m) {
                let z_pj = T::from_real(z_row[j]);
                acc_s = Arithmetic::mul_add(s[(r, j1 + p)], z_pj, acc_s);
                acc_t = Arithmetic::mul_add(t[(r, j1 + p)], z_pj, acc_t);
            }
            tmp_s[j] = acc_s;
            tmp_t[j] = acc_t;
        }
        for j in 0..m {
            s[(r, j1 + j)] = tmp_s[j];
            t[(r, j1 + j)] = tmp_t[j];
        }
    }

    for r in 0..n {
        let mut tmp_z = [T::ZERO; 4];
        for (j, dst) in tmp_z.iter_mut().enumerate().take(m) {
            let mut acc = T::ZERO;
            for (p, z_row) in z_loc.iter().enumerate().take(m) {
                acc = Arithmetic::mul_add(z[(r, j1 + p)], T::from_real(z_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp_z.iter().enumerate().take(m) {
            z[(r, j1 + j)] = val;
        }
    }

    for r in n2..m {
        for c in 0..n2 {
            s[(j1 + r, j1 + c)] = T::ZERO;
            t[(j1 + r, j1 + c)] = T::ZERO;
        }
    }

    standardize_swapped_qz_block_view(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        z.reborrow(),
        j1,
        n2,
    );
    standardize_swapped_qz_block_view(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        z.reborrow(),
        j1 + n2,
        n1,
    );

    Ok(())
}

pub(super) fn swap_adjacent_qz_blocks_view<T: KernelScalar>(
    s: MatrixViewMut<'_, T>,
    t: MatrixViewMut<'_, T>,
    q: MatrixViewMut<'_, T>,
    z: MatrixViewMut<'_, T>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    if n1 == 1 && n2 == 1 {
        swap_qz_1x1_view(s, t, q, z, j1)
    } else {
        swap_qz_block_real_view(s, t, q, z, j1, n1, n2)
    }
}
