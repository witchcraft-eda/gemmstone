//! Stage 2 & 3 implicit single-shift (`zhgeqz` / `zlaqz0`) and double-shift (`dhgeqz` / `dlaqz0`)
//! QZ iteration with Kågström–Kressner Aggressive Early Deflation (`LAQZ3`) and tightly-coupled
//! Level-3 multi-shift double-shift bulge chasing (`LAQZ4`).

mod aed;
mod bulge;
mod multishift;
mod swap;

use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut,
    MemStack, One, StackReq, Zero,
};
use gemmstone_kernels::gemm_scratch_req;

use crate::error::SolveError;
use crate::givens::Givens;
use crate::householder::householder_small_real;
use crate::mat::Mat;

use super::hessenberg::{
    apply_left_qz_givens_view, apply_right_qz_givens_view, deflate_zero_t_diagonal_view,
    make_complex_field, normalize_t_diag_phase_view,
};

use aed::{aed_deflate_complex, aed_deflate_real};
use bulge::{apply_left_small_householder_real_view, compute_real_double_shift_bulge};
use multishift::multi_shift_qz_sweep_double;
use swap::standardize_real_qz_2x2_view;

/// Outer matrix dimension threshold to allocate AED / `LAQZ4` scratch and activate blocked QZ.
const QZ_AED_THRESHOLD: usize = 64;

/// Outer matrix dimension threshold to activate complex AED / `LAQZ4` (complex single-shift QZ
/// is already faster than AED window overhead below `n = 144`, while `DGGHD3` still accelerates
/// Stage-1 reduction from `n = 64`).
const QZ_AED_COMPLEX_THRESHOLD: usize = 144;

/// Minimum active subblock size `m = iu - l + 1` on which AED + `LAQZ4` remains active once the
/// outer matrix is large (`n >= QZ_AED_THRESHOLD`).
const QZ_AED_ACTIVE_MIN: usize = 64;

/// Maximum deflation window size `nw` in AED (`LAQZ3`).
const QZ_AED_MAX_NW: usize = 36;

/// Maximum diagonal window dimension for blocked multi-shift bulge chasing (`LAQZ4`).
const QZ_LAQZ4_MAX_WIN: usize = 64;

/// Maximum number of `2 × 2` shift pairs chased simultaneously in one `LAQZ4` train
/// (`8` pairs = `16` shifts with stride `4`, `train_span = 28`, `step = 34` in `64 × 64` window).
const QZ_LAQZ4_MAX_PAIRS: usize = 8;

/// `2 × 2` shift pencil `(S_2, T_2)` extracted from undeflated AED Schur blocks for both real
/// (`2 × 2` conjugate block or two `1 × 1` real blocks) and complex (two `1 × 1` blocks) pencils.
#[derive(Clone, Copy)]
struct ShiftPair<T> {
    s11: T,
    s12: T,
    s21: T,
    s22: T,
    t11: T,
    t12: T,
    t22: T,
}

impl<T: KernelScalar> ShiftPair<T> {
    #[inline]
    fn zero() -> Self {
        Self {
            s11: T::ZERO,
            s12: T::ZERO,
            s21: T::ZERO,
            s22: T::ZERO,
            t11: T::ZERO,
            t12: T::ZERO,
            t22: T::ZERO,
        }
    }
}

/// Scratch memory required for [`qz_iterate_real`] and [`qz_iterate_complex`].
pub(super) fn iterate_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n < QZ_AED_THRESHOLD {
        return StackReq::EMPTY;
    }

    let max_nw = QZ_AED_MAX_NW.min(n);
    let win_mat = StackReq::new_aligned::<T>(max_nw.saturating_mul(max_nw), LANE_ALIGN);
    let spike_req = StackReq::new_aligned::<T>(max_nw, LANE_ALIGN);
    let aed_tmp = StackReq::new_aligned::<T>(max_nw.saturating_mul(n), LANE_ALIGN);
    let aed_gemm = gemm_scratch_req::<T>(max_nw, max_nw, n, exec)
        .or(gemm_scratch_req::<T>(n, max_nw, max_nw, exec));
    let aed_req = win_mat
        .and(win_mat)
        .and(win_mat)
        .and(win_mat)
        .and(spike_req)
        .and(aed_tmp)
        .and(aed_gemm);

    let max_win = QZ_LAQZ4_MAX_WIN.min(n);
    let u_req = StackReq::new_aligned::<T>(max_win.saturating_mul(max_win), LANE_ALIGN);
    let chase_tmp = StackReq::new_aligned::<T>(max_win.saturating_mul(n), LANE_ALIGN);
    let chase_gemm = gemm_scratch_req::<T>(max_win, max_win, n, exec)
        .or(gemm_scratch_req::<T>(n, max_win, max_win, exec));
    let chase_req = u_req.and(u_req).and(chase_tmp).and(chase_gemm);

    aed_req.or(chase_req)
}

/// Row/column-local off-diagonal 1-norm tolerance for upper-triangular `T[k, k]`
/// within active subblock `l..=iu`.
#[inline]
fn local_t_deflation_tol<T: KernelScalar>(
    t: MatrixView<'_, T>,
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
fn homogeneous_wilkinson_shift_2x2<T: KernelScalar>(
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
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
/// (within active block `l..=iu`) using homogeneous shift `(alpha, beta)`.
#[allow(clippy::too_many_arguments)]
fn single_shift_qz_sweep<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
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
            s[(m_start, m_start - 1)] = s[(m_start, m_start - 1)].scale(gl.c);
        }

        let s_start = if k > m_start { k - 1 } else { m_start };
        apply_left_qz_givens_view(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            k,
            k + 1,
            gl,
            s_start,
            k,
            n,
        );

        if k > m_start {
            s[(k, k - 1)] = rl;
            s[(k + 1, k - 1)] = T::ZERO;
        }

        let tx = t[(k + 1, k)];

        if tx != T::ZERO {
            let ty = t[(k + 1, k + 1)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
            let s_end = (k + 3).min(iu + 1);
            apply_right_qz_givens_view(
                s.reborrow(),
                t.reborrow(),
                z.reborrow(),
                k,
                k + 1,
                gr,
                s_end,
                k + 1,
                n,
            );
            t[(k + 1, k)] = T::ZERO;
            t[(k + 1, k + 1)] = rr;
        }
    }
}

/// Find the lowest vigilant mid-block start `m_start` in `(l + 1)..iu` for a single-shift QZ sweep.
#[inline]
fn single_shift_vigilant_start<T: KernelScalar>(
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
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

/// Complex implicit QZ iteration (`zhgeqz` / `zlaqz0`) with Kågström–Kressner Aggressive Early
/// Deflation (`ZLAQZ3`) and tightly-coupled Level-3 double-shift bulge chasing (`ZLAQZ4`).
pub(super) fn qz_iterate_complex<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let allow_aed = s.nrows() >= QZ_AED_COMPLEX_THRESHOLD
        && stack.can_hold(iterate_scratch_req::<T>(s.nrows(), exec));

    qz_iterate_complex_view(
        s.view_mut(),
        t.view_mut(),
        q.view_mut(),
        z.view_mut(),
        allow_aed,
        exec,
        stack,
    )
}

fn qz_iterate_complex_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    allow_aed: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(());
    }

    let eps = T::Real::EPSILON;
    let n_real = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE);
    let small_num = KernelScalar::div_fast(T::Real::MIN_POSITIVE * n_real, eps);
    let s_frob = frob_est_view(s.as_view()).max(T::Real::ONE);
    let t_frob_bound =
        (eps * (T::Real::from_f64(2.0) * n_real).sqrt() * frob_est_view(t.as_view()))
            .max(small_num);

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
                normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), iu, n);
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
                let tol_k = local_t_deflation_tol(t.as_view(), k, l, iu, eps, small_num);

                if tkk_abs <= tol_k {
                    zero_k = Some(k);
                    break;
                }
            }
        }

        if let Some(k) = zero_k {
            deflate_zero_t_diagonal_view(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                z.reborrow(),
                l,
                k,
                iu,
            );
            continue;
        }

        let m = iu - l + 1;
        let exceptional = block_iter > 0 && block_iter.is_multiple_of(10);

        if allow_aed && m >= QZ_AED_ACTIVE_MIN && !exceptional {
            let mut shift_pairs = [ShiftPair::<T>::zero(); QZ_AED_MAX_NW / 2];
            let (nd, n_pairs, nw) = aed_deflate_complex(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                z.reborrow(),
                l,
                iu,
                eps,
                small_num,
                s_frob,
                &mut shift_pairs,
                exec,
                stack,
            )?;

            if nd > 0 {
                iu -= nd;
                block_iter = 0;

                if nd * 4 >= nw || iu < l + QZ_AED_ACTIVE_MIN - 1 {
                    continue;
                }
            }

            let cur_m = iu - l + 1;
            let nb_cap = if cur_m >= 112 { QZ_LAQZ4_MAX_PAIRS } else { 6 };
            let nb = n_pairs.min(nb_cap).min(cur_m.saturating_sub(4) / 4);

            if cur_m >= QZ_AED_ACTIVE_MIN && nb >= 2 {
                total_iter += 1;
                block_iter += 1;

                if total_iter > max_total_iter {
                    return Err(SolveError::ConvergenceFailure);
                }

                multi_shift_qz_sweep_double(
                    s.reborrow(),
                    t.reborrow(),
                    q.reborrow(),
                    z.reborrow(),
                    l,
                    iu,
                    &shift_pairs[..nb],
                    block_iter,
                    exec,
                    stack,
                )?;
                continue;
            }

            if nd > 0 {
                continue;
            }
        }

        total_iter += 1;
        block_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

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
            let (al, be, _) = homogeneous_wilkinson_shift_2x2(s.as_view(), t.as_view(), iu, false);
            (al, be)
        };

        let m_start = if exceptional {
            l
        } else {
            single_shift_vigilant_start(s.as_view(), t.as_view(), l, iu, (alpha, beta), eps, s_frob)
        };

        single_shift_qz_sweep(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            l,
            m_start,
            iu,
            (alpha, beta),
        );
    }

    Ok(())
}

/// Float Moler–Stewart implicit double-shift QZ iteration (`dhgeqz` / `dlaqz0`) with exact `2x2`
/// pencil standardization (`dlagv2`), Kågström–Kressner Aggressive Early Deflation (`DLAQZ3`),
/// Level-3 multi-shift bulge chasing (`DLAQZ4`), and homogeneous single-shift deflation on stiff
/// multi-scale blocks.
pub(super) fn qz_iterate_real<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let allow_aed =
        s.nrows() >= QZ_AED_THRESHOLD && stack.can_hold(iterate_scratch_req::<T>(s.nrows(), exec));

    qz_iterate_real_view(
        s.view_mut(),
        t.view_mut(),
        q.view_mut(),
        z.view_mut(),
        allow_aed,
        exec,
        stack,
    )
}

fn qz_iterate_real_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    allow_aed: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(());
    }

    let eps = T::Real::EPSILON;
    let n_real = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE);
    let small_num = KernelScalar::div_fast(T::Real::MIN_POSITIVE * n_real, eps);
    let s_frob = frob_est_view(s.as_view()).max(T::Real::ONE);
    let t_frob_bound =
        (eps * (T::Real::from_f64(2.0) * n_real).sqrt() * frob_est_view(t.as_view()))
            .max(small_num);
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
                normalize_t_diag_phase_view(s.reborrow(), t.reborrow(), q.reborrow(), iu, n);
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
                let tol_k = local_t_deflation_tol(t.as_view(), k, l, iu, eps, small_num);

                if tkk_abs <= tol_k {
                    zero_k = Some(k);
                    break;
                }
            }
        }

        if let Some(k) = zero_k {
            deflate_zero_t_diagonal_view(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                z.reborrow(),
                l,
                k,
                iu,
            );
            continue;
        }

        if l == iu - 1 {
            let split = standardize_real_qz_2x2_view(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                z.reborrow(),
                l,
                n,
                small_num,
            );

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

        let m = iu - l + 1;
        let exceptional = block_iter > 0 && block_iter.is_multiple_of(10);

        if allow_aed && m >= QZ_AED_ACTIVE_MIN && !exceptional {
            let mut shift_pairs = [ShiftPair::<T>::zero(); QZ_AED_MAX_NW / 2];
            let (nd, n_pairs, nw) = aed_deflate_real(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                z.reborrow(),
                l,
                iu,
                eps,
                small_num,
                s_frob,
                &mut shift_pairs,
                exec,
                stack,
            )?;

            if nd > 0 {
                iu -= nd;
                block_iter = 0;

                if nd * 4 >= nw || iu < l + QZ_AED_ACTIVE_MIN - 1 {
                    continue;
                }
            }

            let cur_m = iu - l + 1;
            let nb_cap = if cur_m >= 112 { QZ_LAQZ4_MAX_PAIRS } else { 6 };
            let nb = n_pairs.min(nb_cap).min(cur_m.saturating_sub(4) / 4);

            if cur_m >= QZ_AED_ACTIVE_MIN && nb >= 2 {
                total_iter += 1;
                block_iter += 1;

                if total_iter > max_total_iter {
                    return Err(SolveError::ConvergenceFailure);
                }

                multi_shift_qz_sweep_double(
                    s.reborrow(),
                    t.reborrow(),
                    q.reborrow(),
                    z.reborrow(),
                    l,
                    iu,
                    &shift_pairs[..nb],
                    block_iter,
                    exec,
                    stack,
                )?;
                continue;
            }

            if nd > 0 {
                continue;
            }
        }

        total_iter += 1;
        block_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        if !exceptional {
            let t1_abs = t[(iu - 1, iu - 1)].abs();
            let t2_abs = t[(iu, iu)].abs();

            if t1_abs.min(t2_abs) <= eps.sqrt() * t1_abs.max(t2_abs) {
                let (alpha, beta, real_disc) =
                    homogeneous_wilkinson_shift_2x2(s.as_view(), t.as_view(), iu, true);

                if real_disc {
                    let m_start = single_shift_vigilant_start(
                        s.as_view(),
                        t.as_view(),
                        l,
                        iu,
                        (alpha, beta),
                        eps,
                        s_frob,
                    );
                    single_shift_qz_sweep(
                        s.reborrow(),
                        t.reborrow(),
                        q.reborrow(),
                        z.reborrow(),
                        l,
                        m_start,
                        iu,
                        (alpha, beta),
                    );
                    continue;
                }
            }
        }

        let mut m_start = l;
        let mut v = [T::Real::ZERO; 3];

        if !exceptional && iu >= l + 3 {
            let mut found = false;

            for m_cand in ((l + 1)..=(iu - 2)).rev() {
                let h_sub = s[(m_cand, m_cand - 1)].abs();
                let mut tst = s[(m_cand - 1, m_cand - 1)].abs()
                    + s[(m_cand, m_cand)].abs()
                    + s[(m_cand + 1, m_cand + 1)].abs();

                if tst == T::Real::ZERO {
                    tst = s_frob;
                }

                if h_sub > quick_ratio * tst {
                    continue;
                }

                let cand = compute_real_double_shift_bulge(
                    s.as_view(),
                    t.as_view(),
                    m_cand,
                    iu,
                    block_iter,
                );
                let tail = cand[1].abs() + cand[2].abs();

                if h_sub * tail <= eps * cand[0].abs() * tst {
                    m_start = m_cand;
                    v = cand;
                    found = true;
                    break;
                }
            }

            if !found {
                v = compute_real_double_shift_bulge(s.as_view(), t.as_view(), l, iu, block_iter);
            }
        } else {
            v = compute_real_double_shift_bulge(s.as_view(), t.as_view(), l, iu, block_iter);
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
                    let h = s[(k, k - 1)];
                    s[(k, k - 1)] = h - h.scale(tau_r * refl[0] * refl[0]);
                }

                apply_left_small_householder_real_view(
                    s.reborrow(),
                    t.reborrow(),
                    q.reborrow(),
                    k,
                    nr,
                    &refl,
                    tau_r,
                    k,
                    k,
                    n,
                );
            }

            if nr == 3 {
                let t20 = t[(k + 2, k)];

                if t20 != T::ZERO {
                    let t21 = t[(k + 2, k + 1)];
                    let (gr, rr) = Givens::lartg_eliminate_first_col(t20, t21);
                    apply_right_qz_givens_view(
                        s.reborrow(),
                        t.reborrow(),
                        z.reborrow(),
                        k,
                        k + 1,
                        gr,
                        (k + 4).min(iu + 1),
                        k + 2,
                        n,
                    );
                    t[(k + 2, k)] = T::ZERO;
                    t[(k + 2, k + 1)] = rr;
                }

                let t21 = t[(k + 2, k + 1)];

                if t21 != T::ZERO {
                    let t22 = t[(k + 2, k + 2)];
                    let (gr, rr) = Givens::lartg_eliminate_first_col(t21, t22);
                    apply_right_qz_givens_view(
                        s.reborrow(),
                        t.reborrow(),
                        z.reborrow(),
                        k + 1,
                        k + 2,
                        gr,
                        (k + 4).min(iu + 1),
                        k + 2,
                        n,
                    );
                    t[(k + 2, k + 1)] = T::ZERO;
                    t[(k + 2, k + 2)] = rr;
                }
            }

            let t10 = t[(k + 1, k)];

            if t10 != T::ZERO {
                let t11 = t[(k + 1, k + 1)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(t10, t11);
                let s_end = (k + nr + 1).min(iu + 1);
                apply_right_qz_givens_view(
                    s.reborrow(),
                    t.reborrow(),
                    z.reborrow(),
                    k,
                    k + 1,
                    gr,
                    s_end,
                    k + 1,
                    n,
                );
                t[(k + 1, k)] = T::ZERO;
                t[(k + 1, k + 1)] = rr;
            }
        }
    }

    Ok(())
}

fn frob_est_view<T: KernelScalar>(m: MatrixView<'_, T>) -> T::Real {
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
