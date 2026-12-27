//! Stage 2 & 3 implicit single-shift (`zhgeqz`) and double-shift (`dhgeqz`) QZ iteration.

use gemmstone_core::{Arithmetic, Elementary, Executor, Float, KernelScalar, Magnitude, One, Zero};

use crate::error::SolveError;
use crate::givens::Givens;
use crate::householder::householder_small_real;
use crate::mat::Mat;

use super::hessenberg::{
    apply_left_qz_givens, apply_right_qz_givens, deflate_zero_t_diagonal, make_complex_field,
    normalize_t_diag_phase,
};
use super::standardize::standardize_real_qz_2x2;

/// Row/column-local off-diagonal 1-norm tolerance for upper-triangular `T[k, k]`
/// within active subblock `l..=iu`.
///
/// When `T` has nonzero off-diagonal couplings touching `k` inside `l..=iu`, rounding fill-in
/// from an exact zero singular value of `B` scales as `O(eps * local_t)`. When `local_t == 0`
/// (an isolated diagonal entry in the active block), `T[k, k]` is only deflated to zero if it
/// is at the underflow floor `small_num`, preserving genuine multi-scale finite poles
/// (such as `10 mF` + `0.1 fF` MNA capacitances with `1e-17` ratio).
#[inline]
fn local_t_deflation_tol<T: KernelScalar>(
    t: &Mat<T>,
    k: usize,
    l: usize,
    iu: usize,
    eps: T::Real,
    small_num: T::Real,
) -> T::Real {
    let mut local_t = T::Real::ZERO;
    for i in l..k {
        local_t += t[(i, k)].abs();
    }
    for j in (k + 1)..=iu {
        local_t += t[(k, j)].abs();
    }

    if local_t > T::Real::ZERO {
        (eps * local_t).max(small_num)
    } else {
        small_num
    }
}

/// Overflow- and cancellation-safe homogeneous `2 × 2` generalized Wilkinson shift `(alpha, beta)`
/// for the trailing pencil `(S[iu-1..=iu, iu-1..=iu], T[iu-1..=iu, iu-1..=iu])`.
///
/// Evaluates the shift closest to the `(iu, iu)` corner via the division-free adjugate product
/// `M = A_2 * adj(B_2)` on locally normalized `2 × 2` blocks, returning `(alpha, beta, real_disc)`
/// normalized to `max(|alpha|, |beta|) <= 1`.
fn homogeneous_wilkinson_shift_2x2<T: KernelScalar>(
    s: &Mat<T>,
    t: &Mat<T>,
    iu: usize,
    is_real_field: bool,
) -> (T, T, bool) {
    let s11 = s[(iu - 1, iu - 1)];
    let s12 = s[(iu - 1, iu)];
    let s21 = s[(iu, iu - 1)];
    let s22 = s[(iu, iu)];

    let t11 = t[(iu - 1, iu - 1)];
    let t12 = t[(iu - 1, iu)];
    let t22 = t[(iu, iu)];

    let s_scale = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
    if s_scale == T::Real::ZERO {
        return (T::ZERO, T::ONE, true);
    }

    let t_scale = t11.abs().max(t12.abs()).max(t22.abs());
    if t_scale == T::Real::ZERO {
        return (T::ONE, T::ZERO, true);
    }

    let sc_s = T::from_real(s_scale);
    let sc_t = T::from_real(t_scale);
    let a11 = KernelScalar::div_fast(s11, sc_s);
    let a12 = KernelScalar::div_fast(s12, sc_s);
    let a21 = KernelScalar::div_fast(s21, sc_s);
    let a22 = KernelScalar::div_fast(s22, sc_s);
    let b11 = KernelScalar::div_fast(t11, sc_t);
    let b12 = KernelScalar::div_fast(t12, sc_t);
    let b22 = KernelScalar::div_fast(t22, sc_t);

    // M = A_2 * adj(B_2) = (b11 * b22) * A_2 * B_2^{-1} with zero divisions.
    let m11 = KernelScalar::mul_fast(a11, b22);
    let m12 = KernelScalar::mul_fast(a12, b11) - KernelScalar::mul_fast(a11, b12);
    let m21 = KernelScalar::mul_fast(a21, b22);
    let m22 = KernelScalar::mul_fast(a22, b11) - KernelScalar::mul_fast(a21, b12);

    let m_max = m11.abs().max(m12.abs()).max(m21.abs()).max(m22.abs());
    let (mu_tilde, real_disc) = if m_max == T::Real::ZERO {
        (T::ZERO, true)
    } else {
        let ms = T::from_real(m_max);
        let n11 = KernelScalar::div_fast(m11, ms);
        let n12 = KernelScalar::div_fast(m12, ms);
        let n21 = KernelScalar::div_fast(m21, ms);
        let n22 = KernelScalar::div_fast(m22, ms);

        let half = T::Real::from_f64(0.5);
        let diff = (n11 - n22).scale(half);
        let disc = KernelScalar::mul_fast(diff, diff) + KernelScalar::mul_fast(n12, n21);
        let is_nonneg_disc = !is_real_field || disc.real() >= T::Real::ZERO;
        let root = if is_real_field {
            T::from_real(disc.real().max(T::Real::ZERO).sqrt())
        } else {
            complex_sqrt_field(disc)
        };
        let d_plus = diff + root;
        let d_minus = diff - root;
        let denom = if d_plus.abs() >= d_minus.abs() {
            d_plus
        } else {
            d_minus
        };
        let mu_norm = if denom == T::ZERO {
            n22
        } else {
            n22 - KernelScalar::div_fast(KernelScalar::mul_fast(n12, n21), denom)
        };
        (mu_norm.scale(m_max), is_nonneg_disc)
    };

    let b_prod = KernelScalar::mul_fast(b11, b22);
    let mb_max = mu_tilde.abs().max(b_prod.abs());
    if mb_max == T::Real::ZERO {
        return (T::ZERO, T::ONE, real_disc);
    }

    let mu_u = KernelScalar::div_fast(mu_tilde, T::from_real(mb_max));
    let bp_u = KernelScalar::div_fast(b_prod, T::from_real(mb_max));
    let st_max = s_scale.max(t_scale);
    let alpha = mu_u.scale(KernelScalar::div_fast(s_scale, st_max));
    let beta = bp_u.scale(KernelScalar::div_fast(t_scale, st_max));
    let ab_max = alpha.abs().max(beta.abs());
    if ab_max == T::Real::ZERO {
        (T::ZERO, T::ONE, real_disc)
    } else {
        (
            KernelScalar::div_fast(alpha, T::from_real(ab_max)),
            KernelScalar::div_fast(beta, T::from_real(ab_max)),
            real_disc,
        )
    }
}

/// Execute one single-shift implicit Givens QZ bulge-chasing sweep from `m_start` to `iu`
/// (within active block `l..=iu`) using homogeneous shift `(alpha, beta)` without dividing
/// `alpha / beta`.
#[allow(clippy::too_many_arguments)]
fn single_shift_qz_sweep<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    l: usize,
    m_start: usize,
    iu: usize,
    (alpha, beta): (T, T),
) {
    let n = s.nrows();
    let mut x0 = KernelScalar::mul_fast(beta, s[(m_start, m_start)])
        - KernelScalar::mul_fast(alpha, t[(m_start, m_start)]);
    let mut x1 = KernelScalar::mul_fast(beta, s[(m_start + 1, m_start)]);

    for k in m_start..iu {
        if k > m_start {
            x0 = s[(k, k - 1)];
            x1 = s[(k + 1, k - 1)];
        }

        let (gl, rl) = Givens::lartg(x0, x1);

        if k == m_start && m_start > l {
            // Apply the exact `(0, 0)` component of `gl` to `s[(m_start, m_start - 1)]`;
            // vigilant start guaranteed the dropped `(1, 0)` fill-in is `<= eps * tst`.
            s[(m_start, m_start - 1)] = s[(m_start, m_start - 1)].scale(gl.c);
        }

        let s_start = if k > m_start { k - 1 } else { m_start };
        apply_left_qz_givens(s, t, q, k, k + 1, gl, s_start, k, n);

        if k > m_start {
            s[(k, k - 1)] = rl;
            s[(k + 1, k - 1)] = T::ZERO;
        }

        let tx = t[(k + 1, k)];

        if tx != T::ZERO {
            let ty = t[(k + 1, k + 1)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
            let s_end = (k + 3).min(iu + 1);
            apply_right_qz_givens(s, t, z, k, k + 1, gr, s_end, k + 1, n);
            t[(k + 1, k)] = T::ZERO;
            t[(k + 1, k + 1)] = rr;
        }
    }
}

/// Find the lowest vigilant mid-block start `m_start` in `(l + 1)..iu` for a single-shift QZ
/// sweep `(alpha, beta)`, or `l` when no interior subdiagonal satisfies the backward-error test.
#[inline]
fn single_shift_vigilant_start<T: KernelScalar>(
    s: &Mat<T>,
    t: &Mat<T>,
    l: usize,
    iu: usize,
    (alpha, beta): (T, T),
    eps: T::Real,
    s_frob: T::Real,
) -> usize {
    if iu < l + 2 {
        return l;
    }

    let quick_ratio = T::Real::from_f64(0.01);

    for m in ((l + 1)..iu).rev() {
        let h_sub = s[(m, m - 1)].abs();
        let mut tst = s[(m - 1, m - 1)].abs() + s[(m, m)].abs();

        if tst == T::Real::ZERO {
            tst = s_frob;
        }

        if h_sub > quick_ratio * tst {
            continue;
        }

        let x0 = KernelScalar::mul_fast(beta, s[(m, m)]) - KernelScalar::mul_fast(alpha, t[(m, m)]);
        let x1 = KernelScalar::mul_fast(beta, s[(m + 1, m)]);

        if h_sub * x1.abs() <= eps * x0.abs() * tst {
            return m;
        }
    }

    l
}

/// Complex single-shift implicit QZ iteration (`zhgeqz`).
pub(super) fn qz_iterate_complex<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let eps = T::Real::EPSILON;
    let n_real = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE);
    let small_num = KernelScalar::div_fast(T::Real::MIN_POSITIVE * n_real, eps);
    let s_frob = frob_est(s).max(T::Real::ONE);

    // By Cauchy–Schwarz, the off-diagonal 1-norm of row `k` + column `k` in `T[l..=iu, l..=iu]`
    // has `iu - l < n` distinct entries and is bounded by `sqrt(n) * ||T||_F`. The `sqrt(2n)`
    // factor safely absorbs unitary rounding drift while bypassing >99% of exact row/col scans.
    let t_frob_bound =
        (eps * (T::Real::from_f64(2.0) * n_real).sqrt() * frob_est(t)).max(small_num);

    let max_total_iter = 80 * n.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = n - 1;

    loop {
        exec.check_cancelled()?;

        let mut l = 0usize;

        for i in (1..=iu).rev() {
            let sub = s[(i, i - 1)].abs();
            let mut tst = s[(i - 1, i - 1)].abs() + s[(i, i)].abs();

            if tst == T::Real::ZERO {
                tst = s_frob;
            }

            if sub <= (eps * tst).max(small_num) {
                s[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            if t[(iu, iu)].abs() <= small_num {
                t[(iu, iu)] = T::ZERO;
            } else {
                normalize_t_diag_phase(s, t, q, iu, n);
            }

            if iu == 0 {
                break;
            }

            iu -= 1;
            block_iter = 0;
            continue;
        }

        let mut zero_k = None;

        for k in (l..=iu).rev() {
            let tkk_abs = t[(k, k)].abs();

            if tkk_abs <= t_frob_bound {
                let tol_k = local_t_deflation_tol(t, k, l, iu, eps, small_num);

                if tkk_abs <= tol_k {
                    zero_k = Some(k);
                    break;
                }
            }
        }

        if let Some(k) = zero_k {
            deflate_zero_t_diagonal(s, t, q, z, l, k, iu);
            continue;
        }

        total_iter += 1;
        block_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let exceptional = block_iter.is_multiple_of(10);
        let (alpha, beta) = if exceptional {
            let t1 = t[(iu - 1, iu - 1)];
            let t2 = t[(iu, iu)];
            let tm = t1.abs().max(t2.abs());

            if tm == T::Real::ZERO {
                (T::ONE, T::ZERO)
            } else {
                let b1_abs = KernelScalar::div_fast(t1.abs(), tm);
                let b2 = KernelScalar::div_fast(t2, T::from_real(tm));
                let unit = make_complex_field::<T>(
                    T::Real::from_f64(0.736_512),
                    T::Real::from_f64(0.676_424),
                );
                let raw_a = s[(iu, iu)].scale(b1_abs)
                    + KernelScalar::mul_fast(unit.scale(s[(iu, iu - 1)].abs()), b2);
                let raw_b = b2.scale(b1_abs * tm);
                let ab = raw_a.abs().max(raw_b.abs());

                if ab == T::Real::ZERO {
                    (T::ZERO, T::ONE)
                } else {
                    (
                        KernelScalar::div_fast(raw_a, T::from_real(ab)),
                        KernelScalar::div_fast(raw_b, T::from_real(ab)),
                    )
                }
            }
        } else {
            let (al, be, _) = homogeneous_wilkinson_shift_2x2(s, t, iu, false);
            (al, be)
        };

        let m_start = if exceptional {
            l
        } else {
            single_shift_vigilant_start(s, t, l, iu, (alpha, beta), eps, s_frob)
        };

        single_shift_qz_sweep(s, t, q, z, l, m_start, iu, (alpha, beta));
    }

    Ok(())
}

/// Float Moler–Stewart implicit double-shift QZ iteration (`dhgeqz`) with exact `2x2` pencil
/// standardization (`dlagv2`) and homogeneous single-shift deflation on stiff multi-scale blocks.
pub(super) fn qz_iterate_real<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let eps = T::Real::EPSILON;
    let n_real = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE);
    let small_num = KernelScalar::div_fast(T::Real::MIN_POSITIVE * n_real, eps);
    let s_frob = frob_est(s).max(T::Real::ONE);

    // Guaranteed Cauchy–Schwarz upper bound for `local_t_deflation_tol`, skipping O(iu - l)
    // row/col scans whenever `|T[k, k]|` is clearly above deflation range.
    let t_frob_bound =
        (eps * (T::Real::from_f64(2.0) * n_real).sqrt() * frob_est(t)).max(small_num);
    let quick_ratio = T::Real::from_f64(0.01);

    let max_total_iter = 80 * n.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = n - 1;

    loop {
        exec.check_cancelled()?;

        let mut l = 0usize;

        for i in (1..=iu).rev() {
            let sub = s[(i, i - 1)].abs();
            let mut tst = s[(i - 1, i - 1)].abs() + s[(i, i)].abs();

            if tst == T::Real::ZERO {
                tst = s_frob;
            }

            if sub <= (eps * tst).max(small_num) {
                s[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            if t[(iu, iu)].abs() <= small_num {
                t[(iu, iu)] = T::ZERO;
            } else {
                normalize_t_diag_phase(s, t, q, iu, n);
            }

            if iu == 0 {
                break;
            }

            iu -= 1;
            block_iter = 0;
            continue;
        }

        let mut zero_k = None;

        for k in (l..=iu).rev() {
            let tkk_abs = t[(k, k)].abs();

            if tkk_abs <= t_frob_bound {
                let tol_k = local_t_deflation_tol(t, k, l, iu, eps, small_num);

                if tkk_abs <= tol_k {
                    zero_k = Some(k);
                    break;
                }
            }
        }

        if let Some(k) = zero_k {
            deflate_zero_t_diagonal(s, t, q, z, l, k, iu);
            continue;
        }

        if l == iu - 1 {
            let split = standardize_real_qz_2x2(s, t, q, z, l, n, small_num);

            if split {
                continue;
            }

            if l == 0 {
                break;
            }

            iu = l - 1;
            block_iter = 0;
            continue;
        }

        total_iter += 1;
        block_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let exceptional = block_iter.is_multiple_of(10);

        // When the trailing 2x2 has disparate T diagonal scales and real eigenvalues, a real
        // homogeneous single-shift Givens sweep deflates the extreme pole without mixing scales
        // across a 3x3 double-shift reflector.
        if !exceptional {
            let t1_abs = t[(iu - 1, iu - 1)].abs();
            let t2_abs = t[(iu, iu)].abs();

            if t1_abs.min(t2_abs) <= eps.sqrt() * t1_abs.max(t2_abs) {
                let (alpha, beta, real_disc) = homogeneous_wilkinson_shift_2x2(s, t, iu, true);

                if real_disc {
                    let m_start =
                        single_shift_vigilant_start(s, t, l, iu, (alpha, beta), eps, s_frob);
                    single_shift_qz_sweep(s, t, q, z, l, m_start, iu, (alpha, beta));
                    continue;
                }
            }
        }

        let mut m_start = l;
        let mut v = [T::Real::ZERO; 3];

        if !exceptional && iu >= l + 3 {
            let mut found = false;

            for m in ((l + 1)..=(iu - 2)).rev() {
                let h_sub = s[(m, m - 1)].abs();
                let mut tst = s[(m - 1, m - 1)].abs() + s[(m, m)].abs() + s[(m + 1, m + 1)].abs();

                if tst == T::Real::ZERO {
                    tst = s_frob;
                }

                if h_sub > quick_ratio * tst {
                    continue;
                }

                let cand = compute_real_double_shift_bulge(s, t, m, iu, block_iter);
                let tail = cand[1].abs() + cand[2].abs();

                if h_sub * tail <= eps * cand[0].abs() * tst {
                    m_start = m;
                    v = cand;
                    found = true;
                    break;
                }
            }

            if !found {
                v = compute_real_double_shift_bulge(s, t, l, iu, block_iter);
            }
        } else {
            v = compute_real_double_shift_bulge(s, t, l, iu, block_iter);
        }

        for k in m_start..iu {
            let nr = (iu - k + 1).min(3);

            if k > m_start {
                v[0] = s[(k, k - 1)].real();
                v[1] = s[(k + 1, k - 1)].real();
                v[2] = if nr == 3 {
                    s[(k + 2, k - 1)].real()
                } else {
                    T::Real::ZERO
                };
            }

            let (refl, tau_r, alpha_r) = householder_small_real(&v, nr);

            if tau_r != T::Real::ZERO {
                if k > m_start {
                    s[(k, k - 1)] = T::from_real(alpha_r);
                    s[(k + 1, k - 1)] = T::ZERO;

                    if nr == 3 {
                        s[(k + 2, k - 1)] = T::ZERO;
                    }
                } else if m_start > l {
                    // Apply the exact `(0, 0)` reflection factor `1 - tau * v0^2` to the
                    // subdiagonal entry entering `m_start`; vigilant start bounded the dropped
                    // bulge components below `eps * tst`.
                    let h = s[(k, k - 1)];
                    s[(k, k - 1)] = h - h.scale(tau_r * refl[0] * refl[0]);
                }

                apply_left_small_householder_real(s, t, q, k, nr, &refl, tau_r, k, k, n);
            }

            if nr == 3 {
                let t20 = t[(k + 2, k)];

                if t20 != T::ZERO {
                    let t21 = t[(k + 2, k + 1)];
                    let (gr, rr) = Givens::lartg_eliminate_first_col(t20, t21);
                    apply_right_qz_givens(s, t, z, k, k + 1, gr, (k + 4).min(iu + 1), k + 2, n);
                    t[(k + 2, k)] = T::ZERO;
                    t[(k + 2, k + 1)] = rr;
                }

                let t21 = t[(k + 2, k + 1)];

                if t21 != T::ZERO {
                    let t22 = t[(k + 2, k + 2)];
                    let (gr, rr) = Givens::lartg_eliminate_first_col(t21, t22);
                    apply_right_qz_givens(s, t, z, k + 1, k + 2, gr, (k + 4).min(iu + 1), k + 2, n);
                    t[(k + 2, k + 1)] = T::ZERO;
                    t[(k + 2, k + 2)] = rr;
                }
            }

            let t10 = t[(k + 1, k)];

            if t10 != T::ZERO {
                let t11 = t[(k + 1, k + 1)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(t10, t11);
                let s_end = (k + nr + 1).min(iu + 1);
                apply_right_qz_givens(s, t, z, k, k + 1, gr, s_end, k + 1, n);
                t[(k + 1, k)] = T::ZERO;
                t[(k + 1, k + 1)] = rr;
            }
        }
    }

    Ok(())
}

/// Compute the normalized `3`-element initial bulge vector for Moler–Stewart real double-shift QZ
/// with scale-invariant normalization so stiff pencils with tiny comparable `T` diagonals neither
/// overflow `det` nor collapse to a no-op `[1, 0, 0]` sweep.
fn compute_real_double_shift_bulge<T: KernelScalar>(
    s: &Mat<T>,
    t: &Mat<T>,
    l: usize,
    iu: usize,
    block_iter: usize,
) -> [T::Real; 3] {
    let fallback_bulge = |iter: usize| -> [T::Real; 3] {
        let raw = match iter % 3 {
            0 => [0.5_f64, 0.75, 0.25],
            1 => [0.3_f64, -0.8, 0.5],
            _ => [-0.6_f64, 0.5, 0.625],
        };
        let norm = raw[0].abs() + raw[1].abs() + raw[2].abs();
        [
            T::Real::from_f64(raw[0] / norm),
            T::Real::from_f64(raw[1] / norm),
            T::Real::from_f64(raw[2] / norm),
        ]
    };

    let sl00 = s[(l, l)].real();
    let sl10 = s[(l + 1, l)].real();
    let sl01 = s[(l, l + 1)].real();
    let sl11 = s[(l + 1, l + 1)].real();
    let sl21 = s[(l + 2, l + 1)].real();

    let st11 = s[(iu - 1, iu - 1)].real();
    let st21 = s[(iu, iu - 1)].real();
    let st12 = s[(iu - 1, iu)].real();
    let st22 = s[(iu, iu)].real();
    let st_sub2 = s[(iu - 1, iu - 2)].real();

    let s_sc = sl00
        .abs()
        .max(sl10.abs())
        .max(sl01.abs())
        .max(sl11.abs())
        .max(sl21.abs())
        .max(st11.abs())
        .max(st21.abs())
        .max(st12.abs())
        .max(st22.abs())
        .max(st_sub2.abs());
    if !s_sc.is_finite() || s_sc == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    let tl0 = t[(l, l)].real();
    let tl01 = t[(l, l + 1)].real();
    let tl1 = t[(l + 1, l + 1)].real();
    let t11 = t[(iu - 1, iu - 1)].real();
    let t12 = t[(iu - 1, iu)].real();
    let t22 = t[(iu, iu)].real();
    let t_iu2 = t[(iu - 2, iu - 2)].real();

    let t_sc = tl0
        .abs()
        .max(tl01.abs())
        .max(tl1.abs())
        .max(t11.abs())
        .max(t12.abs())
        .max(t22.abs())
        .max(t_iu2.abs());
    if !t_sc.is_finite() || t_sc == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    let as_l00 = KernelScalar::div_fast(sl00, s_sc);
    let as_l10 = KernelScalar::div_fast(sl10, s_sc);
    let as_l01 = KernelScalar::div_fast(sl01, s_sc);
    let as_l11 = KernelScalar::div_fast(sl11, s_sc);
    let as_l21 = KernelScalar::div_fast(sl21, s_sc);
    let as_11 = KernelScalar::div_fast(st11, s_sc);
    let as_21 = KernelScalar::div_fast(st21, s_sc);
    let as_12 = KernelScalar::div_fast(st12, s_sc);
    let as_22 = KernelScalar::div_fast(st22, s_sc);
    let as_sub2 = KernelScalar::div_fast(st_sub2, s_sc);

    let bt_l0 = KernelScalar::div_fast(tl0, t_sc);
    let bt_l01 = KernelScalar::div_fast(tl01, t_sc);
    let bt_l1 = KernelScalar::div_fast(tl1, t_sc);
    let bt_11 = KernelScalar::div_fast(t11, t_sc);
    let bt_12 = KernelScalar::div_fast(t12, t_sc);
    let bt_22 = KernelScalar::div_fast(t22, t_sc);
    let bt_iu2 = KernelScalar::div_fast(t_iu2, t_sc);

    let exceptional = block_iter.is_multiple_of(10);
    let mut m_scale = bt_l0
        .abs()
        .min(bt_l1.abs())
        .min(bt_11.abs())
        .min(bt_22.abs());
    if exceptional {
        m_scale = m_scale.min(bt_iu2.abs());
    }
    if m_scale == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    let r_l0 = KernelScalar::div_fast(m_scale, bt_l0);
    let r_l1 = KernelScalar::div_fast(m_scale, bt_l1);
    let r_11 = KernelScalar::div_fast(m_scale, bt_11);
    let r_22 = KernelScalar::div_fast(m_scale, bt_22);

    let mut u00 = as_l00 * r_l0;
    let mut u10 = as_l10 * r_l0;
    let mut u01 = as_l01 * r_l1 - u00 * KernelScalar::div_fast(bt_l01, bt_l1);
    let mut u11 = as_l11 * r_l1 - u10 * KernelScalar::div_fast(bt_l01, bt_l1);
    let mut u21 = as_l21 * r_l1;

    let (tr, det) = if exceptional {
        let r_iu2 = KernelScalar::div_fast(m_scale, bt_iu2);
        let a1 = as_21.abs() * r_11.abs();
        let a2 = as_sub2.abs() * r_iu2.abs();
        let mut mag = a1 + a2;
        let base = as_22 * r_22;
        let mut s1 = base + T::Real::from_f64(0.75) * mag;

        let g = u00
            .abs()
            .max(u10.abs())
            .max(u01.abs())
            .max(u11.abs())
            .max(u21.abs())
            .max(s1.abs())
            .max(mag.abs());
        if !g.is_finite() || g == T::Real::ZERO {
            return fallback_bulge(block_iter);
        }

        u00 = KernelScalar::div_fast(u00, g);
        u10 = KernelScalar::div_fast(u10, g);
        u01 = KernelScalar::div_fast(u01, g);
        u11 = KernelScalar::div_fast(u11, g);
        u21 = KernelScalar::div_fast(u21, g);
        s1 = KernelScalar::div_fast(s1, g);
        mag = KernelScalar::div_fast(mag, g);

        let tr_e = T::Real::from_f64(2.0) * s1;
        let det_e = s1 * s1 + T::Real::from_f64(0.4375) * mag * mag;
        (tr_e, det_e)
    } else {
        let mut w11 = as_11 * r_11;
        let mut w21 = as_21 * r_11;
        let mut w12 = as_12 * r_22 - w11 * KernelScalar::div_fast(bt_12, bt_22);
        let mut w22 = as_22 * r_22 - w21 * KernelScalar::div_fast(bt_12, bt_22);

        let g = u00
            .abs()
            .max(u10.abs())
            .max(u01.abs())
            .max(u11.abs())
            .max(u21.abs())
            .max(w11.abs())
            .max(w21.abs())
            .max(w12.abs())
            .max(w22.abs());
        if !g.is_finite() || g == T::Real::ZERO {
            return fallback_bulge(block_iter);
        }

        u00 = KernelScalar::div_fast(u00, g);
        u10 = KernelScalar::div_fast(u10, g);
        u01 = KernelScalar::div_fast(u01, g);
        u11 = KernelScalar::div_fast(u11, g);
        u21 = KernelScalar::div_fast(u21, g);
        w11 = KernelScalar::div_fast(w11, g);
        w21 = KernelScalar::div_fast(w21, g);
        w12 = KernelScalar::div_fast(w12, g);
        w22 = KernelScalar::div_fast(w22, g);

        (w11 + w22, w11 * w22 - w12 * w21)
    };

    let raw_v0 = u00 * u00 + u01 * u10 - tr * u00 + det;
    let raw_v1 = u10 * (u00 + u11 - tr);
    let raw_v2 = u10 * u21;
    let v_sum = raw_v0.abs() + raw_v1.abs() + raw_v2.abs();
    if !v_sum.is_finite() || v_sum == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    let v = [
        KernelScalar::div_fast(raw_v0, v_sum),
        KernelScalar::div_fast(raw_v1, v_sum),
        KernelScalar::div_fast(raw_v2, v_sum),
    ];

    // Preserve genuinely tiny O(t_small / t_large) bulge angles so multiscale T diagonals
    // are not swamped by O(1) mixing; only substitute a non-trivial bulge when `householder_small_real`
    // would produce a zero-angle no-op (`v1^2 + v2^2 == 0`).
    let v_scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
    let x1 = KernelScalar::div_fast(v[1], v_scale);
    let x2 = KernelScalar::div_fast(v[2], v_scale);
    if x1 * x1 + x2 * x2 == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    v
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_left_small_householder_real<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    k: usize,
    nr: usize,
    v: &[T::Real; 3],
    tau: T::Real,
    s_col_start: usize,
    t_col_start: usize,
    n: usize,
) {
    if nr == 3 {
        let (v0, v1, v2) = (v[0], v[1], v[2]);
        let (t0, t1, t2) = (tau * v0, tau * v1, tau * v2);

        for c in s_col_start..n {
            let dot = s[(k, c)].scale(v0) + s[(k + 1, c)].scale(v1) + s[(k + 2, c)].scale(v2);
            s[(k, c)] -= dot.scale(t0);
            s[(k + 1, c)] -= dot.scale(t1);
            s[(k + 2, c)] -= dot.scale(t2);
        }

        for c in t_col_start..n {
            let dot = t[(k, c)].scale(v0) + t[(k + 1, c)].scale(v1) + t[(k + 2, c)].scale(v2);
            t[(k, c)] -= dot.scale(t0);
            t[(k + 1, c)] -= dot.scale(t1);
            t[(k + 2, c)] -= dot.scale(t2);
        }

        if let Some(q_data) = q.as_col_major_slice_mut() {
            let (_, tail) = q_data.split_at_mut(k * n);
            let (q0, tail) = tail.split_at_mut(n);
            let (q1, tail) = tail.split_at_mut(n);
            let q2 = &mut tail[..n];

            for ((r0, r1), r2) in q0.iter_mut().zip(q1.iter_mut()).zip(q2.iter_mut()) {
                let dot = r0.scale(v0) + r1.scale(v1) + r2.scale(v2);
                *r0 -= dot.scale(t0);
                *r1 -= dot.scale(t1);
                *r2 -= dot.scale(t2);
            }
        } else {
            for r in 0..n {
                let dot = q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1) + q[(r, k + 2)].scale(v2);
                q[(r, k)] -= dot.scale(t0);
                q[(r, k + 1)] -= dot.scale(t1);
                q[(r, k + 2)] -= dot.scale(t2);
            }
        }
    } else {
        let (v0, v1) = (v[0], v[1]);
        let (t0, t1) = (tau * v0, tau * v1);

        for c in s_col_start..n {
            let dot = s[(k, c)].scale(v0) + s[(k + 1, c)].scale(v1);
            s[(k, c)] -= dot.scale(t0);
            s[(k + 1, c)] -= dot.scale(t1);
        }

        for c in t_col_start..n {
            let dot = t[(k, c)].scale(v0) + t[(k + 1, c)].scale(v1);
            t[(k, c)] -= dot.scale(t0);
            t[(k + 1, c)] -= dot.scale(t1);
        }

        if let Some(q_data) = q.as_col_major_slice_mut() {
            let (_, tail) = q_data.split_at_mut(k * n);
            let (q0, tail) = tail.split_at_mut(n);
            let q1 = &mut tail[..n];

            for (r0, r1) in q0.iter_mut().zip(q1.iter_mut()) {
                let dot = r0.scale(v0) + r1.scale(v1);
                *r0 -= dot.scale(t0);
                *r1 -= dot.scale(t1);
            }
        } else {
            for r in 0..n {
                let dot = q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1);
                q[(r, k)] -= dot.scale(t0);
                q[(r, k + 1)] -= dot.scale(t1);
            }
        }
    }
}

fn frob_est<T: KernelScalar>(m: &Mat<T>) -> T::Real {
    let n = m.nrows();
    let mut scale = T::Real::ZERO;

    for j in 0..n {
        for i in 0..n {
            let a = m[(i, j)].abs();

            if a > scale {
                scale = a;
            }
        }
    }

    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let st = T::from_real(scale);
    let mut sum = T::Real::ZERO;

    for j in 0..n {
        for i in 0..n {
            let v = KernelScalar::div_fast(m[(i, j)], st);
            sum += v.abs_sq();
        }
    }

    scale * sum.sqrt()
}

#[inline]
fn complex_sqrt_field<T: KernelScalar>(z: T) -> T {
    let re = z.real();
    let im = z.imag();
    if re == T::Real::ZERO && im == T::Real::ZERO {
        return T::ZERO;
    }

    let mag = z.abs();
    let half = T::Real::from_f64(0.5);
    if re >= T::Real::ZERO {
        let u = ((mag + re) * half).sqrt();
        let v = if u == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im, T::Real::from_f64(2.0) * u)
        };
        make_complex_field(u, v)
    } else {
        let v_mag = ((mag - re) * half).sqrt();
        let v = if im >= T::Real::ZERO { v_mag } else { -v_mag };
        let u = if v_mag == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), T::Real::from_f64(2.0) * v_mag)
        };
        make_complex_field(u, v)
    }
}
