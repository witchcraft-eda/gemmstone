//! Generalized Schur block swapping and reordering (`TGSEN` / `DTGEX2` / `ZTGEX2`),
//! plus small safeguarded linear algebra kernels reused across Schur and QZ reordering.

use alloc::vec::Vec;
use gemmstone_core::{Arithmetic, Complex, Elementary, Float, KernelReal, KernelScalar, One, Zero};

use crate::error::SolveError;
use crate::givens::Givens;
use crate::mat::Mat;
use crate::spectral::sylvester::schur_blocks;

use super::hessenberg::{
    apply_left_qz_givens, apply_right_qz_givens, canonicalize_zero, normalize_t_diag_phase,
};
use super::standardize::standardize_real_qz_2x2;

#[inline]
pub(super) fn qz_scale_down<T: KernelScalar>(v: T, scale: T::Real) -> T {
    T::from_real_imag(
        KernelScalar::div_fast(v.real(), scale),
        KernelScalar::div_fast(v.imag(), scale),
    )
}

fn small_frob_2x2<T: KernelScalar>(m: [[T; 2]; 2]) -> T::Real {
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

fn small_frob_rect<R: KernelReal>(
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

/// Complete-pivoting `d × d` (`d <= D`) safeguarded linear solver (`DGETC2` + `DGESC2`)
/// solving `A x = scale * b` with `0 <= scale <= 1`, returning `(x, scale, exact_zero_pivot)`.
pub(crate) fn solve_small_complete_pivot_scaled<T: KernelScalar, const D: usize>(
    mut a: [[T; D]; D],
    mut b: [T; D],
    d: usize,
) -> ([T; D], T::Real, bool) {
    let eps = T::Real::EPSILON;
    let smlnum = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps);
    let big_cap = if T::Real::IS_F32 {
        T::Real::from_f64(1e6)
    } else {
        T::Real::from_f64(1e30)
    };
    let inv_big = KernelScalar::div_fast(T::Real::ONE, big_cap);
    let smin_safe = (smlnum * big_cap * T::Real::from_f64(1024.0)).max(smlnum);

    let mut col_perm = [0usize; D];
    for (idx, slot) in col_perm.iter_mut().enumerate().take(d) {
        *slot = idx;
    }

    let mut a_max = T::Real::ZERO;
    let mut b_max = T::Real::ZERO;
    for (r, row) in a.iter().enumerate().take(d) {
        b_max = b_max.max(b[r].abs());
        for &val in row.iter().take(d) {
            a_max = a_max.max(val.abs());
        }
    }

    if !a_max.is_finite() || !b_max.is_finite() {
        return ([T::ZERO; D], T::Real::ZERO, true);
    }

    if a_max == T::Real::ZERO {
        return ([T::ZERO; D], T::Real::ONE, true);
    }

    let mut scale = T::Real::ONE;
    if b_max > big_cap {
        let inv = KernelScalar::div_fast(T::Real::ONE, b_max);
        for val in b.iter_mut().take(d) {
            *val = val.scale(inv);
        }
        scale *= inv;
    }

    let mut exact_zero_pivot = false;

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
            return ([T::ZERO; D], T::Real::ZERO, true);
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

        if piv_max == T::Real::ZERO {
            exact_zero_pivot = true;
            a[k][k] = T::from_real(smin_safe);
        } else if piv_max < smin_safe {
            let up = KernelScalar::div_fast(smin_safe, piv_max);
            let scaled_piv = a[k][k].scale(up);
            a[k][k] = if scaled_piv.is_finite() && scaled_piv.abs() >= smin_safe {
                scaled_piv
            } else {
                T::from_real(smin_safe)
            };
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

        let mut cur_b_max = T::Real::ZERO;
        for &val in b.iter().take(d) {
            cur_b_max = cur_b_max.max(val.abs());
        }
        if cur_b_max > big_cap {
            let inv = KernelScalar::div_fast(T::Real::ONE, cur_b_max);
            for val in b.iter_mut().take(d) {
                *val = val.scale(inv);
            }
            scale *= inv;
        }
    }

    if b_max == T::Real::ZERO {
        return ([T::ZERO; D], T::Real::ONE, exact_zero_pivot);
    }

    let mut y = [T::ZERO; D];
    for k in (0..d).rev() {
        let mut sum = b[k];
        for c in (k + 1)..d {
            sum = Arithmetic::mul_add(-a[k][c], y[c], sum);
        }

        let diag = a[k][k];
        let diag_abs = diag.abs();
        let sum_abs = sum.abs();
        if !sum_abs.is_finite() || !diag_abs.is_finite() {
            return ([T::ZERO; D], T::Real::ZERO, true);
        }

        if sum_abs * inv_big > diag_abs {
            let temp = KernelScalar::div_fast(diag_abs, sum_abs);
            if temp == T::Real::ZERO {
                return ([T::ZERO; D], T::Real::ZERO, exact_zero_pivot);
            }
            for val in y.iter_mut().take(d).skip(k + 1) {
                *val = val.scale(temp);
            }
            for val in b.iter_mut().take(k) {
                *val = val.scale(temp);
            }
            scale *= temp;
            sum = sum.scale(temp);
        }

        let yk = KernelScalar::div_fast(sum, diag);
        if !yk.is_finite() {
            return ([T::ZERO; D], T::Real::ZERO, true);
        }
        y[k] = yk;
    }

    let mut x = [T::ZERO; D];
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }

    (x, scale, exact_zero_pivot)
}

/// Column-normalized, norm-pivoted Householder QR of an `m × p` (`m <= 4, p <= 2`) real matrix
/// returning an explicit orthogonal `m × m` matrix `U` whose first `p` columns span `col(W)`.
pub(crate) fn householder_qr_small_real<R: KernelReal>(
    mut w: [[R; 2]; 4],
    m: usize,
    p: usize,
) -> [[R; 4]; 4] {
    for c in 0..p {
        let mut col_max = R::ZERO;
        for row in w.iter().take(m) {
            col_max = col_max.max(row[c].abs());
        }
        if col_max > R::ZERO && col_max.is_finite() {
            for row in w.iter_mut().take(m) {
                row[c] = KernelScalar::div_fast(row[c], col_max);
            }
        }
    }

    if p == 2 {
        let mut n0 = R::ZERO;
        let mut n1 = R::ZERO;
        for row in w.iter().take(m) {
            n0 += row[0] * row[0];
            n1 += row[1] * row[1];
        }
        if n1 > n0 {
            for row in w.iter_mut().take(m) {
                row.swap(0, 1);
            }
        }
    }

    let mut u = [[R::ZERO; 4]; 4];
    for (i, row) in u.iter_mut().enumerate().take(m) {
        row[i] = R::ONE;
    }

    let two = R::from_f64(2.0);
    for col in 0..p {
        let mut norm_sq = R::ZERO;
        for row in w.iter().take(m).skip(col) {
            norm_sq += row[col] * row[col];
        }

        let norm = norm_sq.sqrt();
        if norm == R::ZERO || !norm.is_finite() {
            continue;
        }

        let sign = if w[col][col] >= R::ZERO {
            R::ONE
        } else {
            -R::ONE
        };
        let mut v = [R::ZERO; 4];
        v[col] = w[col][col] + sign * norm;
        let mut v_sq = v[col] * v[col];
        for (r, vr) in v.iter_mut().enumerate().take(m).skip(col + 1) {
            *vr = w[r][col];
            v_sq += *vr * *vr;
        }

        if v_sq == R::ZERO || !v_sq.is_finite() {
            continue;
        }

        let beta = KernelScalar::div_fast(two, v_sq);

        for c in col..p {
            let mut dot = R::ZERO;
            for r in col..m {
                dot += v[r] * w[r][c];
            }
            let s = beta * dot;
            for r in col..m {
                w[r][c] -= s * v[r];
            }
        }

        for row in u.iter_mut().take(m) {
            let mut dot = R::ZERO;
            for r in col..m {
                dot += row[r] * v[r];
            }
            let s = beta * dot;
            for r in col..m {
                row[r] -= s * v[r];
            }
        }
    }

    u
}

fn eval_1x1_candidate<T: KernelScalar>(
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

/// Swap two adjacent `1 × 1` generalized Schur blocks at `(j, j + 1)` (`DTGEX2` / `ZTGEX2`)
/// for both real and complex pencils, trying primal and dual Givens formulations and enforcing
/// LAPACK's weak backward-stability check.
fn swap_qz_1x1<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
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

    let s_frob = small_frob_2x2(s_loc);
    let t_frob = small_frob_2x2(t_loc);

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
        let (da, db) = eval_1x1_candidate(s_loc, t_loc, gl, gr);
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
        let (da, db) = eval_1x1_candidate(s_loc, t_loc, gl, gr);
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
            let (da, db) = eval_1x1_candidate(s_loc, t_loc, gl_c, g_swap_r);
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
            let (da, db) = eval_1x1_candidate(s_loc, t_loc, g_swap_l, gr_c);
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
                // Identical generalized eigenvalues: identity preserves the ordered pencil exactly.
                chosen = Some((Givens::IDENTITY, Givens::IDENTITY));
            } else {
                let mut best_score = T::Real::MAX;

                // Primal formulation: form right Givens Z from (s11, t11), then left Givens Q.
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
                let (da_p, db_p) = eval_1x1_candidate(s_loc, t_loc, gl_p, gr_p);
                if da_p.is_finite() && db_p.is_finite() && da_p <= thresha && db_p <= threshb {
                    let score = KernelScalar::div_fast(da_p, thresha)
                        .max(KernelScalar::div_fast(db_p, threshb));
                    best_score = score;
                    chosen = Some((gl_p, gr_p));
                }

                // Dual formulation: form left Givens Q from (s00, t00), then right Givens Z.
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
                    let (da_d, db_d) = eval_1x1_candidate(s_loc, t_loc, gl_d, gr_d);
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

    apply_left_qz_givens(s, t, q, j, j + 1, gl, j, j, n);
    apply_right_qz_givens(s, t, z, j, j + 1, gr, j + 2, j + 1, n);

    s[(j + 1, j)] = T::ZERO;
    t[(j + 1, j)] = T::ZERO;

    normalize_t_diag_phase(s, t, q, j, n);
    normalize_t_diag_phase(s, t, q, j + 1, n);

    s[(j, j)] = canonicalize_zero(s[(j, j)]);
    s[(j, j + 1)] = canonicalize_zero(s[(j, j + 1)]);
    s[(j + 1, j + 1)] = canonicalize_zero(s[(j + 1, j + 1)]);
    t[(j, j)] = canonicalize_zero(t[(j, j)]);
    t[(j, j + 1)] = canonicalize_zero(t[(j, j + 1)]);
    t[(j + 1, j + 1)] = canonicalize_zero(t[(j + 1, j + 1)]);

    Ok(())
}

type LocalQzPair4<R> = ([[R; 4]; 4], [[R; 4]; 4]);

/// Solve the local `(n1, n2)` real coupled Sylvester swap (`n1 + n2 in {3, 4}`) and verify
/// weak backward stability on the bottom-left `n1 × n2` subdiagonal block.
fn solve_qz_block_swap_local<R: KernelReal>(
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

    // Guard against a defective (2, 2) system collapsing W_R / W_L into a non-swap identity basis.
    if n1 == 2 && n2 == 2 && (exact_zero || scale <= eps * r_max.max(l_max)) {
        return None;
    }

    let z_loc = householder_qr_small_real(w_r, m, n2);
    let q_loc = householder_qr_small_real(w_l, m, n2);

    // Evaluate S_hat_new = Q_loc^T S_hat Z_loc and T_hat_new = Q_loc^T T_hat Z_loc
    // in normalized coordinates so intermediate sums never overflow or underflow.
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

    let dnorma = small_frob_rect(&s_new, n2..m, 0..n2) * s_sc;
    let dnormb = small_frob_rect(&t_new, n2..m, 0..n2) * t_sc;
    if dnorma.is_finite() && dnormb.is_finite() && dnorma <= thresha && dnormb <= threshb {
        Some((q_loc, z_loc))
    } else {
        None
    }
}

/// Standardize a `1 × 1` or `2 × 2` real diagonal block at index `k` after a block swap,
/// ensuring upper-triangular `T` with non-negative diagonal and canonical real Schur `S`.
fn standardize_swapped_qz_block<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    k: usize,
    blk_size: usize,
) {
    let n = s.nrows();
    if blk_size == 1 {
        normalize_t_diag_phase(s, t, q, k, n);
        s[(k, k)] = canonicalize_zero(s[(k, k)]);
        t[(k, k)] = canonicalize_zero(t[(k, k)]);
        return;
    }

    if t[(k + 1, k)] != T::ZERO {
        let (gl, r) = Givens::lartg(t[(k, k)], t[(k + 1, k)]);
        apply_left_qz_givens(s, t, q, k, k + 1, gl, k, k, n);
        t[(k, k)] = r;
        t[(k + 1, k)] = T::ZERO;
    }

    let eps = T::Real::EPSILON;
    let t_blk_max = t[(k, k)]
        .abs()
        .max(t[(k, k + 1)].abs())
        .max(t[(k + 1, k + 1)].abs());
    let blk_small_num = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps).min(t_blk_max * eps);

    let _ = standardize_real_qz_2x2(s, t, q, z, k, n, blk_small_num);

    t[(k + 1, k)] = T::ZERO;
    normalize_t_diag_phase(s, t, q, k, n);
    normalize_t_diag_phase(s, t, q, k + 1, n);

    for r in k..=(k + 1) {
        for c in k..=(k + 1) {
            s[(r, c)] = canonicalize_zero(s[(r, c)]);
            t[(r, c)] = canonicalize_zero(t[(r, c)]);
        }
    }
}

/// Swap two adjacent real generalized Schur blocks `(n1, n2)` with `n1 + n2 in {3, 4}`
/// (Kågström–Poromaa / LAPACK `DTGEX2`).
fn swap_qz_block_real<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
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
        let s_frob = small_frob_rect(&s_loc, 0..m, 0..m);
        let t_frob = small_frob_rect(&t_loc, 0..m, 0..m);
        let thresha = (twenty * eps * s_frob).max(smlnum);
        let threshb = (twenty * eps * t_frob).max(smlnum);

        if let Some(pair) = solve_qz_block_swap_local(s_loc, t_loc, n1, n2, thresha, threshb) {
            pair
        } else {
            // Dual fallback via reverse-transposed pencil (J S_loc^T J, J T_loc^T J).
            let mut s_rev = [[T::Real::ZERO; 4]; 4];
            let mut t_rev = [[T::Real::ZERO; 4]; 4];
            for r in 0..m {
                for c in 0..m {
                    s_rev[r][c] = s_loc[m - 1 - c][m - 1 - r];
                    t_rev[r][c] = t_loc[m - 1 - c][m - 1 - r];
                }
            }

            let Some((q_rev, z_rev)) =
                solve_qz_block_swap_local(s_rev, t_rev, n2, n1, thresha, threshb)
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

    // Apply Q_loc^T from the left to rows j1..j1+m of S and T (cols j1..n).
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

    // Apply Q_loc from the right to cols j1..j1+m of Q (rows 0..n).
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

    // Apply Z_loc from the right to cols j1..j1+m of S and T (rows 0..j1+m).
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

    // Apply Z_loc from the right to cols j1..j1+m of Z (rows 0..n).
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

    // Zero verified subdiagonal block below the moved leading block.
    for r in n2..m {
        for c in 0..n2 {
            s[(j1 + r, j1 + c)] = T::ZERO;
            t[(j1 + r, j1 + c)] = T::ZERO;
        }
    }

    standardize_swapped_qz_block(s, t, q, z, j1, n2);
    standardize_swapped_qz_block(s, t, q, z, j1 + n2, n1);

    Ok(())
}

fn swap_adjacent_qz_blocks<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    if n1 == 1 && n2 == 1 {
        swap_qz_1x1(s, t, q, z, j1)
    } else {
        swap_qz_block_real(s, t, q, z, j1, n1, n2)
    }
}

pub(super) fn reorder_qz_in_place<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    eigenvalues: &[(Complex<T::Real>, T::Real)],
    select: &mut impl FnMut(Complex<T::Real>, T::Real) -> bool,
) -> Result<usize, SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(0);
    }

    let initial_blocks = schur_blocks(s.view());

    let mut blocks: Vec<(usize, usize, bool)> = initial_blocks
        .into_iter()
        .map(|(start, sz)| {
            let sel = if sz == 2 {
                let (a0, b0) = eigenvalues[start];
                let (a1, b1) = eigenvalues[start + 1];
                let s0 = select(a0, b0);
                let s1 = select(a1, b1);
                s0 || s1
            } else {
                let (a0, b0) = eigenvalues[start];
                select(a0, b0)
            };
            (start, sz, sel)
        })
        .collect();

    let mut target_block = 0usize;
    let mut selected_dim = 0usize;

    while let Some(b) = (target_block..blocks.len()).find(|&idx| blocks[idx].2) {
        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;

            swap_adjacent_qz_blocks(s, t, q, z, j1, n1, n2)?;

            let prev_sel = blocks[prev].2;
            let cur_sel = blocks[cur].2;
            blocks[prev] = (j1, n2, cur_sel);
            blocks[cur] = (j1 + n2, n1, prev_sel);

            // Reflect any real 2×2 block that split into two 1×1 blocks during standardization.
            // Update `cur` (higher index) before `prev` so indices remain valid.
            if T::IS_REAL && n1 == 2 && s[(j1 + n2 + 1, j1 + n2)] == T::ZERO {
                blocks[cur] = (j1 + n2, 1, prev_sel);
                blocks.insert(cur + 1, (j1 + n2 + 1, 1, prev_sel));
            }
            if T::IS_REAL && n2 == 2 && s[(j1 + 1, j1)] == T::ZERO {
                blocks[prev] = (j1, 1, cur_sel);
                blocks.insert(prev + 1, (j1 + 1, 1, cur_sel));
            }

            cur = prev;
        }

        selected_dim += blocks[target_block].1;
        target_block += 1;
    }

    Ok(selected_dim)
}
