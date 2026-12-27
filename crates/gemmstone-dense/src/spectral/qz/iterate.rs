//! Stage 2 & 3 implicit single-shift (`zhgeqz` / `zlaqz0`) and double-shift (`dhgeqz` / `dlaqz0`)
//! QZ iteration with Kågström–Kressner Aggressive Early Deflation (`LAQZ3`) and tightly-coupled
//! Level-3 multi-shift double-shift bulge chasing (`LAQZ4`).

use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN, Magnitude,
    MatrixView, MatrixViewMut, MemStack, One, StackReq, Zero,
};
use gemmstone_kernels::{Conj, gemm_scratch_req};

use crate::error::SolveError;
use crate::givens::{Givens, sym_jacobi_2x2};
use crate::householder::householder_small_real;
use crate::mat::Mat;

use super::hessenberg::{
    apply_block_left_gemm, apply_block_right_gemm, apply_givens_cols_col_major_slice,
    apply_left_qz_givens_view, apply_right_givens_cols_view, apply_right_qz_givens_view,
    canonicalize_zero, copy_view_fast, deflate_zero_t_diagonal_view, make_complex_field,
    normalize_t_diag_phase_view,
};
use super::reorder::{householder_qr_small_real, qz_scale_down, solve_small_complete_pivot_scaled};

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

// =================================================================================================
// Kågström–Kressner Aggressive Early Deflation (`LAQZ3`)
// =================================================================================================

#[inline]
fn choose_aed_window(m: usize) -> usize {
    (m / 4).clamp(16, QZ_AED_MAX_NW).min(m - 2)
}

/// Complex Aggressive Early Deflation (`ZLAQZ3`) on the trailing `nw × nw` window of `l..=iu`.
/// Returns `(nd_deflated, n_shift_pairs_extracted, nw)`.
#[allow(clippy::too_many_arguments)]
fn aed_deflate_complex<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    l: usize,
    iu: usize,
    eps: T::Real,
    small_num: T::Real,
    s_frob: T::Real,
    pairs_out: &mut [ShiftPair<T>; QZ_AED_MAX_NW / 2],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(usize, usize, usize), SolveError> {
    let n = s.nrows();
    let m = iu - l + 1;
    let nw = choose_aed_window(m);
    let kw = iu + 1 - nw;
    let spike_scalar = s[(kw, kw - 1)];

    if spike_scalar == T::ZERO {
        return Ok((0, 0, nw));
    }

    let nw2 = nw * nw;
    let (mut sw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut tw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut qw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut zw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut spike, stack) = stack.make_aligned_with::<T>(nw, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp_buf, gemm_stack) = stack.make_aligned_with::<T>(nw * n, LANE_ALIGN, |_| T::ZERO);

    let mut sw = MatrixViewMut::from_col_major(&mut sw_buf, nw, nw)?;
    let mut tw = MatrixViewMut::from_col_major(&mut tw_buf, nw, nw)?;
    let mut qw = MatrixViewMut::from_col_major(&mut qw_buf, nw, nw)?;
    let mut zw = MatrixViewMut::from_col_major(&mut zw_buf, nw, nw)?;

    copy_view_fast(
        s.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        sw.reborrow(),
    );
    copy_view_fast(
        t.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        tw.reborrow(),
    );

    for i in 0..nw {
        qw[(i, i)] = T::ONE;
        zw[(i, i)] = T::ONE;
    }

    if qz_iterate_complex_view(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        false,
        exec,
        gemm_stack,
    )
    .is_err()
    {
        return Ok((0, 0, nw));
    }

    let win_s_frob = frob_est_view(sw.as_view());
    let mut kw_top = 0usize;
    let mut kw_bot = nw;
    let mut swap_budget = nw * nw;

    'deflate: while kw_bot > kw_top {
        let pos = kw_bot - 1;
        let spike_mag = KernelScalar::mul_fast(qw[(0, pos)].conj(), spike_scalar).abs();
        let local_s = sw[(pos, pos)].abs();
        let tst = if local_s > T::Real::ZERO {
            local_s
        } else {
            s_frob.max(win_s_frob)
        };

        if spike_mag <= (eps * tst).max(small_num) {
            kw_bot -= 1;
            continue;
        }

        if pos == kw_top {
            kw_top += 1;
            continue;
        }

        let mut cur = pos;

        while cur > kw_top {
            if swap_budget == 0 {
                break 'deflate;
            }
            swap_budget -= 1;

            if swap_qz_1x1_view(
                sw.reborrow(),
                tw.reborrow(),
                qw.reborrow(),
                zw.reborrow(),
                cur - 1,
            )
            .is_err()
            {
                break 'deflate;
            }

            cur -= 1;
        }

        kw_top += 1;
    }

    let ns = kw_bot;
    let nd = nw - ns;

    // Pair well-conditioned complex shifts from `0..ns` (bottom-up) into `2 × 2` shift pairs.
    let mut t_win_max = T::Real::ZERO;

    for i in 0..ns {
        t_win_max = t_win_max.max(tw[(i, i)].abs());
    }

    let eps_sqrt = eps.sqrt();
    let t_min_accept = eps_sqrt * t_win_max;
    let mut n_pairs = 0usize;
    let mut pending: Option<(T, T)> = None;

    for k in (0..ns).rev() {
        if n_pairs >= pairs_out.len() {
            break;
        }

        let s_val = sw[(k, k)];
        let t_val = tw[(k, k)];

        if t_val.abs() > T::Real::ZERO && t_val.abs() >= t_min_accept {
            if let Some((s_prev, t_prev)) = pending.take() {
                let t_lo = t_val.abs().min(t_prev.abs());
                let t_hi = t_val.abs().max(t_prev.abs());

                if t_lo > eps_sqrt * t_hi {
                    pairs_out[n_pairs] = ShiftPair {
                        s11: s_val,
                        s12: T::ZERO,
                        s21: T::ZERO,
                        s22: s_prev,
                        t11: t_val,
                        t12: T::ZERO,
                        t22: t_prev,
                    };
                    n_pairs += 1;
                } else {
                    pending = Some((s_val, t_val));
                }
            } else {
                pending = Some((s_val, t_val));
            }
        }
    }

    if nd == 0 {
        return Ok((0, n_pairs, nw));
    }

    let spike_out = re_hessenbergize_aed_window(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        &mut spike,
        spike_scalar,
        ns,
        nw,
    );

    flush_aed_window_gemm(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        z.reborrow(),
        sw.as_view(),
        tw.as_view(),
        qw.as_view(),
        zw.as_view(),
        spike_out,
        kw,
        iu,
        &mut tmp_buf,
        exec,
        gemm_stack,
    )?;

    Ok((nd, n_pairs, nw))
}

/// Real Aggressive Early Deflation (`DLAQZ3`) on the trailing `nw × nw` window of `l..=iu`.
/// Returns `(nd_deflated, n_shift_pairs_extracted, nw)`.
#[allow(clippy::too_many_arguments)]
fn aed_deflate_real<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    l: usize,
    iu: usize,
    eps: T::Real,
    small_num: T::Real,
    s_frob: T::Real,
    pairs_out: &mut [ShiftPair<T>; QZ_AED_MAX_NW / 2],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(usize, usize, usize), SolveError> {
    let n = s.nrows();
    let m = iu - l + 1;
    let nw = choose_aed_window(m);
    let kw = iu + 1 - nw;
    let spike_scalar = s[(kw, kw - 1)];

    if spike_scalar == T::ZERO {
        return Ok((0, 0, nw));
    }

    let nw2 = nw * nw;
    let (mut sw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut tw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut qw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut zw_buf, stack) = stack.make_aligned_with::<T>(nw2, LANE_ALIGN, |_| T::ZERO);
    let (mut spike, stack) = stack.make_aligned_with::<T>(nw, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp_buf, gemm_stack) = stack.make_aligned_with::<T>(nw * n, LANE_ALIGN, |_| T::ZERO);

    let mut sw = MatrixViewMut::from_col_major(&mut sw_buf, nw, nw)?;
    let mut tw = MatrixViewMut::from_col_major(&mut tw_buf, nw, nw)?;
    let mut qw = MatrixViewMut::from_col_major(&mut qw_buf, nw, nw)?;
    let mut zw = MatrixViewMut::from_col_major(&mut zw_buf, nw, nw)?;

    copy_view_fast(
        s.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        sw.reborrow(),
    );
    copy_view_fast(
        t.as_view().slice(kw..(iu + 1), kw..(iu + 1))?,
        tw.reborrow(),
    );

    for i in 0..nw {
        qw[(i, i)] = T::ONE;
        zw[(i, i)] = T::ONE;
    }

    if qz_iterate_real_view(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        false,
        exec,
        gemm_stack,
    )
    .is_err()
    {
        return Ok((0, 0, nw));
    }

    let win_s_frob = frob_est_view(sw.as_view());
    let mut kw_top = 0usize;
    let mut kw_bot = nw;
    let mut swap_budget = nw * nw;

    'deflate: while kw_bot > kw_top {
        let sz = if kw_bot >= kw_top + 2 && sw[(kw_bot - 1, kw_bot - 2)] != T::ZERO {
            2
        } else {
            1
        };
        let pos = kw_bot - sz;

        let spike_mag = if sz == 1 {
            KernelScalar::mul_fast(qw[(0, pos)].conj(), spike_scalar).abs()
        } else {
            KernelScalar::mul_fast(qw[(0, pos)].conj(), spike_scalar)
                .abs()
                .max(KernelScalar::mul_fast(qw[(0, pos + 1)].conj(), spike_scalar).abs())
        };

        let local_s = if sz == 1 {
            sw[(pos, pos)].abs()
        } else {
            sw[(pos, pos)].abs()
                + sw[(pos, pos + 1)].abs()
                + sw[(pos + 1, pos)].abs()
                + sw[(pos + 1, pos + 1)].abs()
        };

        let tst = if local_s > T::Real::ZERO {
            local_s
        } else {
            s_frob.max(win_s_frob)
        };

        if spike_mag <= (eps * tst).max(small_num) {
            kw_bot -= sz;
            continue;
        }

        if pos == kw_top {
            kw_top += sz;
            continue;
        }

        let mut cur_pos = pos;
        let cur_sz = sz;
        let mut split_during_swap = false;

        while cur_pos > kw_top {
            if swap_budget == 0 {
                break 'deflate;
            }
            swap_budget -= 1;

            let prev_sz = if cur_pos >= kw_top + 2 && sw[(cur_pos - 1, cur_pos - 2)] != T::ZERO {
                2
            } else {
                1
            };
            let prev_pos = cur_pos - prev_sz;

            if swap_adjacent_qz_blocks_view(
                sw.reborrow(),
                tw.reborrow(),
                qw.reborrow(),
                zw.reborrow(),
                prev_pos,
                prev_sz,
                cur_sz,
            )
            .is_err()
            {
                break 'deflate;
            }

            cur_pos = prev_pos;

            if cur_sz == 2 && sw[(cur_pos + 1, cur_pos)] == T::ZERO {
                split_during_swap = true;
                break;
            }
        }

        if !split_during_swap {
            kw_top += cur_sz;
        }
    }

    let ns = kw_bot;
    let nd = nw - ns;

    let mut t_win_max = T::Real::ZERO;

    for i in 0..ns {
        t_win_max = t_win_max.max(tw[(i, i)].abs());
    }

    let eps_sqrt = eps.sqrt();
    let t_min_accept = eps_sqrt * t_win_max;
    let mut n_pairs = 0usize;
    let mut pending_1x1: Option<(T, T)> = None;
    let mut k = ns;

    while k > 0 && n_pairs < pairs_out.len() {
        let is_2x2 = k >= 2 && sw[(k - 1, k - 2)] != T::ZERO;

        if is_2x2 {
            let p = k - 2;
            let t11 = tw[(p, p)];
            let t12 = tw[(p, p + 1)];
            let t22 = tw[(p + 1, p + 1)];
            let t_lo = t11.abs().min(t22.abs());
            let t_hi = t11.abs().max(t22.abs());

            if t_lo > T::Real::ZERO && t_lo > eps_sqrt * t_hi && t_hi >= t_min_accept {
                pairs_out[n_pairs] = ShiftPair {
                    s11: sw[(p, p)],
                    s12: sw[(p, p + 1)],
                    s21: sw[(p + 1, p)],
                    s22: sw[(p + 1, p + 1)],
                    t11,
                    t12,
                    t22,
                };
                n_pairs += 1;
            }

            k -= 2;
        } else {
            let p = k - 1;
            let s_val = sw[(p, p)];
            let t_val = tw[(p, p)];

            if t_val.abs() > T::Real::ZERO && t_val.abs() >= t_min_accept {
                if let Some((s_prev, t_prev)) = pending_1x1.take() {
                    let t_lo = t_val.abs().min(t_prev.abs());
                    let t_hi = t_val.abs().max(t_prev.abs());

                    if t_lo > eps_sqrt * t_hi {
                        pairs_out[n_pairs] = ShiftPair {
                            s11: s_val,
                            s12: T::ZERO,
                            s21: T::ZERO,
                            s22: s_prev,
                            t11: t_val,
                            t12: T::ZERO,
                            t22: t_prev,
                        };
                        n_pairs += 1;
                    } else {
                        pending_1x1 = Some((s_val, t_val));
                    }
                } else {
                    pending_1x1 = Some((s_val, t_val));
                }
            }

            k -= 1;
        }
    }

    if nd == 0 {
        return Ok((0, n_pairs, nw));
    }

    let spike_out = re_hessenbergize_aed_window(
        sw.reborrow(),
        tw.reborrow(),
        qw.reborrow(),
        zw.reborrow(),
        &mut spike,
        spike_scalar,
        ns,
        nw,
    );

    flush_aed_window_gemm(
        s.reborrow(),
        t.reborrow(),
        q.reborrow(),
        z.reborrow(),
        sw.as_view(),
        tw.as_view(),
        qw.as_view(),
        zw.as_view(),
        spike_out,
        kw,
        iu,
        &mut tmp_buf,
        exec,
        gemm_stack,
    )?;

    Ok((nd, n_pairs, nw))
}

/// Re-reduce the undeflated `ns × ns` top-left corner `(sw[0..ns, 0..ns], tw[0..ns, 0..ns])`
/// and spike vector `spike[0..ns]` back to upper Hessenberg–Triangular form.
#[allow(clippy::too_many_arguments)]
fn re_hessenbergize_aed_window<T: KernelScalar>(
    mut sw: MatrixViewMut<'_, T>,
    mut tw: MatrixViewMut<'_, T>,
    mut qw: MatrixViewMut<'_, T>,
    mut zw: MatrixViewMut<'_, T>,
    spike: &mut [T],
    spike_scalar: T,
    ns: usize,
    nw: usize,
) -> T {
    if ns == 0 {
        return T::ZERO;
    }

    for (i, slot) in spike.iter_mut().enumerate().take(ns) {
        *slot = KernelScalar::mul_fast(qw[(0, i)].conj(), spike_scalar);
    }

    if ns == 1 {
        return spike[0];
    }

    for i in (1..ns).rev() {
        let y = spike[i];
        if y == T::ZERO {
            continue;
        }

        let x = spike[i - 1];
        let (gl, rl) = Givens::lartg(x, y);
        spike[i - 1] = rl;
        spike[i] = T::ZERO;

        gl.apply_rows(sw.reborrow(), i - 1, i, 0..nw);
        gl.apply_rows(tw.reborrow(), i - 1, i, (i - 1)..nw);
        apply_right_givens_cols_view(qw.reborrow(), i - 1, i, 0, nw, gl.adjoint());

        let tx = tw[(i, i - 1)];
        if tx != T::ZERO {
            let ty = tw[(i, i)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
            apply_right_givens_cols_view(sw.reborrow(), i - 1, i, 0, ns, gr);
            apply_right_givens_cols_view(tw.reborrow(), i - 1, i, 0, i + 1, gr);
            apply_right_givens_cols_view(zw.reborrow(), i - 1, i, 0, nw, gr);
            tw[(i, i - 1)] = T::ZERO;
            tw[(i, i)] = rr;
        }
    }

    for j in 0..ns.saturating_sub(2) {
        for i in ((j + 2)..ns).rev() {
            let y = sw[(i, j)];
            if y == T::ZERO {
                continue;
            }

            let x = sw[(i - 1, j)];
            let (gl, rl) = Givens::lartg(x, y);
            gl.apply_rows(sw.reborrow(), i - 1, i, j..nw);
            gl.apply_rows(tw.reborrow(), i - 1, i, (i - 1)..nw);
            apply_right_givens_cols_view(qw.reborrow(), i - 1, i, 0, nw, gl.adjoint());
            sw[(i - 1, j)] = rl;
            sw[(i, j)] = T::ZERO;

            let tx = tw[(i, i - 1)];
            if tx != T::ZERO {
                let ty = tw[(i, i)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
                apply_right_givens_cols_view(sw.reborrow(), i - 1, i, 0, ns, gr);
                apply_right_givens_cols_view(tw.reborrow(), i - 1, i, 0, i + 1, gr);
                apply_right_givens_cols_view(zw.reborrow(), i - 1, i, 0, nw, gr);
                tw[(i, i - 1)] = T::ZERO;
                tw[(i, i)] = rr;
            }
        }
    }

    spike[0]
}

/// Apply the converged AED window `(sw, tw, qw, zw)` back to `(S, T, Q, Z)` via BLAS-3 GEMM.
#[allow(clippy::too_many_arguments)]
fn flush_aed_window_gemm<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    sw: MatrixView<'_, T>,
    tw: MatrixView<'_, T>,
    qw: MatrixView<'_, T>,
    zw: MatrixView<'_, T>,
    spike_out: T,
    kw: usize,
    iu: usize,
    tmp_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let end = iu + 1;

    copy_view_fast(sw, s.slice_mut(kw..end, kw..end)?);
    copy_view_fast(tw, t.slice_mut(kw..end, kw..end)?);

    s[(kw, kw - 1)] = spike_out;
    for r in (kw + 1)..end {
        s[(r, kw - 1)] = T::ZERO;
    }

    if end < n {
        apply_block_left_gemm(
            qw.transpose(),
            Conj::Yes,
            s.slice_mut(kw..end, end..n)?,
            tmp_buf,
            exec,
            stack,
        )?;
        apply_block_left_gemm(
            qw.transpose(),
            Conj::Yes,
            t.slice_mut(kw..end, end..n)?,
            tmp_buf,
            exec,
            stack,
        )?;
    }

    apply_block_right_gemm(
        s.slice_mut(0..kw, kw..end)?,
        zw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;
    apply_block_right_gemm(
        t.slice_mut(0..kw, kw..end)?,
        zw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;
    apply_block_right_gemm(
        q.slice_mut(0..n, kw..end)?,
        qw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;
    apply_block_right_gemm(
        z.slice_mut(0..n, kw..end)?,
        zw,
        Conj::No,
        tmp_buf,
        exec,
        stack,
    )?;

    Ok(())
}

// =================================================================================================
// Unified Real & Complex Blocked Multi-Shift Double-Shift QZ Bulge Chasing (`LAQZ4`)
// =================================================================================================

/// Compute a 2- or 3-element Hermitian unitary Householder reflector `H = I - tau * v * v^H`
/// with purely real `tau = 2 / ||v||_2^2` mapping `x[0..nr]` to `[alpha, 0, ...]^T` across
/// both real and complex `KernelScalar` types.
#[inline]
fn householder_small_field<T: KernelScalar>(x: &[T; 3], nr: usize) -> ([T; 3], T::Real, T) {
    let mut scale = x[0].abs().max(x[1].abs());
    if nr == 3 {
        scale = scale.max(x[2].abs());
    }

    if scale == T::Real::ZERO {
        return ([T::ZERO; 3], T::Real::ZERO, T::ZERO);
    }

    let sc = T::from_real(scale);
    let x0 = KernelScalar::div_fast(x[0], sc);
    let x1 = KernelScalar::div_fast(x[1], sc);
    let x2 = if nr == 3 {
        KernelScalar::div_fast(x[2], sc)
    } else {
        T::ZERO
    };

    let tail_sq = x1.abs_sq() + x2.abs_sq();
    if tail_sq == T::Real::ZERO {
        return ([T::ZERO; 3], T::Real::ZERO, x[0]);
    }

    let x0_abs = x0.abs();
    let norm = (x0.abs_sq() + tail_sq).sqrt();
    let sign_x0 = if x0_abs == T::Real::ZERO {
        T::ONE
    } else {
        KernelScalar::div_fast(x0, T::from_real(x0_abs))
    };

    let beta = -sign_x0.scale(norm);
    let v0 = x0 - beta;
    let vtv = v0.abs_sq() + tail_sq;
    let tau = KernelScalar::div_fast(T::Real::from_f64(2.0), vtv);

    ([v0, x1, x2], tau, beta.scale(scale))
}

/// Apply a `2`- or `3`-element Hermitian left Householder reflector `I - tau * v * v^H`
/// (with real `tau`) to rows `r0..r0+nr` across columns `c_lo..c_hi` of a row-major buffer.
#[inline]
fn apply_householder_rows_row_major_slice<T: KernelScalar>(
    buf: &mut [T],
    stride: usize,
    r0: usize,
    nr: usize,
    cols: core::ops::Range<usize>,
    v: &[T; 3],
    tau: T::Real,
) {
    let (c_lo, c_hi) = (cols.start, cols.end);
    if nr == 3 {
        let (v0c, v1c, v2c) = (v[0].conj(), v[1].conj(), v[2].conj());
        let (t0, t1, t2) = (v[0].scale(tau), v[1].scale(tau), v[2].scale(tau));
        let (top, bot2) = buf.split_at_mut((r0 + 2) * stride);
        let (top0, mid1) = top.split_at_mut((r0 + 1) * stride);
        let row0 = &mut top0[(r0 * stride + c_lo)..(r0 * stride + c_hi)];
        let row1 = &mut mid1[c_lo..c_hi];
        let row2 = &mut bot2[c_lo..c_hi];

        for ((x0, x1), x2) in row0.iter_mut().zip(row1.iter_mut()).zip(row2.iter_mut()) {
            let dot = Arithmetic::mul_add(
                v2c,
                *x2,
                Arithmetic::mul_add(v1c, *x1, KernelScalar::mul_fast(v0c, *x0)),
            );
            *x0 = Arithmetic::mul_add(-t0, dot, *x0);
            *x1 = Arithmetic::mul_add(-t1, dot, *x1);
            *x2 = Arithmetic::mul_add(-t2, dot, *x2);
        }
    } else {
        let (v0c, v1c) = (v[0].conj(), v[1].conj());
        let (t0, t1) = (v[0].scale(tau), v[1].scale(tau));
        let (top0, mid1) = buf.split_at_mut((r0 + 1) * stride);
        let row0 = &mut top0[(r0 * stride + c_lo)..(r0 * stride + c_hi)];
        let row1 = &mut mid1[c_lo..c_hi];

        for (x0, x1) in row0.iter_mut().zip(row1.iter_mut()) {
            let dot = Arithmetic::mul_add(v1c, *x1, KernelScalar::mul_fast(v0c, *x0));
            *x0 = Arithmetic::mul_add(-t0, dot, *x0);
            *x1 = Arithmetic::mul_add(-t1, dot, *x1);
        }
    }
}

/// Flush accumulated diagonal-window transforms `(u_left, u_right)` (`w_len × w_len`, acting on
/// `w_lo..w_hi`) to the off-diagonal panels of `S`, `T`, `Q`, and `Z` via BLAS-3 GEMM.
#[allow(clippy::too_many_arguments)]
fn flush_chase_window_gemm<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    u_left: &[T],
    u_right: &[T],
    w_lo: usize,
    w_hi: usize,
    any_left: bool,
    any_right: bool,
    tmp_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let w_len = w_hi - w_lo;

    if any_left {
        let u_left_view = MatrixView::from_row_major(u_left, w_len, w_len)?;

        if w_hi < n {
            apply_block_left_gemm(
                u_left_view,
                Conj::No,
                s.slice_mut(w_lo..w_hi, w_hi..n)?,
                tmp_buf,
                exec,
                stack,
            )?;
            apply_block_left_gemm(
                u_left_view,
                Conj::No,
                t.slice_mut(w_lo..w_hi, w_hi..n)?,
                tmp_buf,
                exec,
                stack,
            )?;
        }

        apply_block_right_gemm(
            q.slice_mut(0..n, w_lo..w_hi)?,
            u_left_view.transpose(),
            Conj::Yes,
            tmp_buf,
            exec,
            stack,
        )?;
    }

    if any_right {
        let u_right_view = MatrixView::from_col_major(u_right, w_len, w_len)?;

        if w_lo > 0 {
            apply_block_right_gemm(
                s.slice_mut(0..w_lo, w_lo..w_hi)?,
                u_right_view,
                Conj::No,
                tmp_buf,
                exec,
                stack,
            )?;
            apply_block_right_gemm(
                t.slice_mut(0..w_lo, w_lo..w_hi)?,
                u_right_view,
                Conj::No,
                tmp_buf,
                exec,
                stack,
            )?;
        }

        apply_block_right_gemm(
            z.slice_mut(0..n, w_lo..w_hi)?,
            u_right_view,
            Conj::No,
            tmp_buf,
            exec,
            stack,
        )?;
    }

    Ok(())
}

#[inline]
fn init_window_accumulators<T: KernelScalar>(
    u_left: &mut [T],
    u_right: &mut [T],
    w_len: usize,
    l_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    l_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
) {
    u_left.fill(T::ZERO);
    u_right.fill(T::ZERO);

    for i in 0..w_len {
        u_left[i * w_len + i] = T::ONE;
        u_right[i * w_len + i] = T::ONE;
        l_lo[i] = i;
        l_hi[i] = i + 1;
        r_lo[i] = i;
        r_hi[i] = i + 1;
    }
}

/// Apply one local real or complex double-shift bulge step (`nr in {2, 3}`) at index `k` inside
/// diagonal window `[w_lo, w_hi)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn chase_double_bulge_step_local<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    u_left: &mut [T],
    u_right: &mut [T],
    l_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    l_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_lo: &mut [usize; QZ_LAQZ4_MAX_WIN],
    r_hi: &mut [usize; QZ_LAQZ4_MAX_WIN],
    any_left: &mut bool,
    any_right: &mut bool,
    k: usize,
    w_lo: usize,
    w_hi: usize,
    iu: usize,
    intro_v: Option<[T; 3]>,
) {
    let w_len = w_hi - w_lo;
    let nr = (iu - k + 1).min(3);

    let v = match intro_v {
        Some(v_init) => v_init,
        None => [
            s[(k, k - 1)],
            s[(k + 1, k - 1)],
            if nr == 3 { s[(k + 2, k - 1)] } else { T::ZERO },
        ],
    };

    let (refl, tau_r, alpha) = householder_small_field(&v, nr);

    if tau_r != T::Real::ZERO {
        *any_left = true;

        if intro_v.is_none() {
            s[(k, k - 1)] = alpha;
            s[(k + 1, k - 1)] = T::ZERO;

            if nr == 3 {
                s[(k + 2, k - 1)] = T::ZERO;
            }
        }

        if nr == 3 {
            let (v0c, v1c, v2c) = (refl[0].conj(), refl[1].conj(), refl[2].conj());
            let (t0, t1, t2) = (
                refl[0].scale(tau_r),
                refl[1].scale(tau_r),
                refl[2].scale(tau_r),
            );

            for c in k..w_hi {
                let dot_s = Arithmetic::mul_add(
                    v2c,
                    s[(k + 2, c)],
                    Arithmetic::mul_add(v1c, s[(k + 1, c)], KernelScalar::mul_fast(v0c, s[(k, c)])),
                );
                s[(k, c)] = Arithmetic::mul_add(-t0, dot_s, s[(k, c)]);
                s[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_s, s[(k + 1, c)]);
                s[(k + 2, c)] = Arithmetic::mul_add(-t2, dot_s, s[(k + 2, c)]);

                let dot_t = Arithmetic::mul_add(
                    v2c,
                    t[(k + 2, c)],
                    Arithmetic::mul_add(v1c, t[(k + 1, c)], KernelScalar::mul_fast(v0c, t[(k, c)])),
                );
                t[(k, c)] = Arithmetic::mul_add(-t0, dot_t, t[(k, c)]);
                t[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_t, t[(k + 1, c)]);
                t[(k + 2, c)] = Arithmetic::mul_add(-t2, dot_t, t[(k + 2, c)]);
            }

            let r0 = k - w_lo;
            let c_lo = l_lo[r0].min(l_lo[r0 + 1]).min(l_lo[r0 + 2]);
            let c_hi = l_hi[r0].max(l_hi[r0 + 1]).max(l_hi[r0 + 2]);
            apply_householder_rows_row_major_slice(u_left, w_len, r0, 3, c_lo..c_hi, &refl, tau_r);
            l_lo[r0] = c_lo;
            l_hi[r0] = c_hi;
            l_lo[r0 + 1] = c_lo;
            l_hi[r0 + 1] = c_hi;
            l_lo[r0 + 2] = c_lo;
            l_hi[r0 + 2] = c_hi;
        } else {
            let (v0c, v1c) = (refl[0].conj(), refl[1].conj());
            let (t0, t1) = (refl[0].scale(tau_r), refl[1].scale(tau_r));

            for c in k..w_hi {
                let dot_s =
                    Arithmetic::mul_add(v1c, s[(k + 1, c)], KernelScalar::mul_fast(v0c, s[(k, c)]));
                s[(k, c)] = Arithmetic::mul_add(-t0, dot_s, s[(k, c)]);
                s[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_s, s[(k + 1, c)]);

                let dot_t =
                    Arithmetic::mul_add(v1c, t[(k + 1, c)], KernelScalar::mul_fast(v0c, t[(k, c)]));
                t[(k, c)] = Arithmetic::mul_add(-t0, dot_t, t[(k, c)]);
                t[(k + 1, c)] = Arithmetic::mul_add(-t1, dot_t, t[(k + 1, c)]);
            }

            let r0 = k - w_lo;
            let c_lo = l_lo[r0].min(l_lo[r0 + 1]);
            let c_hi = l_hi[r0].max(l_hi[r0 + 1]);
            apply_householder_rows_row_major_slice(u_left, w_len, r0, 2, c_lo..c_hi, &refl, tau_r);
            l_lo[r0] = c_lo;
            l_hi[r0] = c_hi;
            l_lo[r0 + 1] = c_lo;
            l_hi[r0 + 1] = c_hi;
        }
    }

    let mut apply_local_right = |s_m: &mut MatrixViewMut<'_, T>,
                                 t_m: &mut MatrixViewMut<'_, T>,
                                 c1: usize,
                                 c2: usize,
                                 s_end: usize,
                                 t_end: usize,
                                 gr: Givens<T>| {
        if gr.is_identity() {
            return;
        }
        *any_right = true;
        apply_right_givens_cols_view(s_m.reborrow(), c1, c2, w_lo, s_end, gr);
        apply_right_givens_cols_view(t_m.reborrow(), c1, c2, w_lo, t_end + 1, gr);

        let lc1 = c1 - w_lo;
        let lc2 = c2 - w_lo;
        let row_lo = r_lo[lc1].min(r_lo[lc2]);
        let row_hi = r_hi[lc1].max(r_hi[lc2]);
        apply_givens_cols_col_major_slice(u_right, w_len, lc1, lc2, row_lo, row_hi, gr);
        r_lo[lc1] = row_lo;
        r_hi[lc1] = row_hi;
        r_lo[lc2] = row_lo;
        r_hi[lc2] = row_hi;
    };

    if nr == 3 {
        let t20 = t[(k + 2, k)];
        if t20 != T::ZERO {
            let t21 = t[(k + 2, k + 1)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(t20, t21);
            apply_local_right(&mut s, &mut t, k, k + 1, (k + 4).min(iu + 1), k + 2, gr);
            t[(k + 2, k)] = T::ZERO;
            t[(k + 2, k + 1)] = rr;
        }

        let t21 = t[(k + 2, k + 1)];
        if t21 != T::ZERO {
            let t22 = t[(k + 2, k + 2)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(t21, t22);
            apply_local_right(&mut s, &mut t, k + 1, k + 2, (k + 4).min(iu + 1), k + 2, gr);
            t[(k + 2, k + 1)] = T::ZERO;
            t[(k + 2, k + 2)] = rr;
        }
    }

    let t10 = t[(k + 1, k)];
    if t10 != T::ZERO {
        let t11 = t[(k + 1, k + 1)];
        let (gr, rr) = Givens::lartg_eliminate_first_col(t10, t11);
        let s_end = (k + nr + 1).min(iu + 1);
        apply_local_right(&mut s, &mut t, k, k + 1, s_end, k + 1, gr);
        t[(k + 1, k)] = T::ZERO;
        t[(k + 1, k + 1)] = rr;
    }
}

/// Tightly-coupled Level-3 real and complex multi-shift double-shift bulge chasing (`DLAQZ4` /
/// `ZLAQZ4`) chasing `pairs.len()` `2 × 2` shift pairs simultaneously across `l..=iu` with stride `4`.
#[allow(clippy::too_many_arguments)]
fn multi_shift_qz_sweep_double<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    l: usize,
    iu: usize,
    pairs: &[ShiftPair<T>],
    block_iter: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let nb = pairs.len();
    let max_win = QZ_LAQZ4_MAX_WIN.min(n);

    let (mut u_left_buf, stack) =
        stack.make_aligned_with::<T>(max_win * max_win, LANE_ALIGN, |_| T::ZERO);
    let (mut u_right_buf, stack) =
        stack.make_aligned_with::<T>(max_win * max_win, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp_buf, gemm_stack) =
        stack.make_aligned_with::<T>(max_win * n, LANE_ALIGN, |_| T::ZERO);

    let mut l_lo = [0usize; QZ_LAQZ4_MAX_WIN];
    let mut l_hi = [0usize; QZ_LAQZ4_MAX_WIN];
    let mut r_lo = [0usize; QZ_LAQZ4_MAX_WIN];
    let mut r_hi = [0usize; QZ_LAQZ4_MAX_WIN];

    // Phase 1: Intro window — introduce all `nb` double-shift bulges at `l` separated by stride `4`.
    let w_lo_intro = l;
    let w_hi_intro = (l + 4 * (nb - 1) + 3).min(iu + 1);
    let w_len_intro = w_hi_intro - w_lo_intro;
    {
        let u_left = &mut u_left_buf[..(w_len_intro * w_len_intro)];
        let u_right = &mut u_right_buf[..(w_len_intro * w_len_intro)];
        init_window_accumulators(
            u_left,
            u_right,
            w_len_intro,
            &mut l_lo,
            &mut l_hi,
            &mut r_lo,
            &mut r_hi,
        );

        let mut any_left = false;
        let mut any_right = false;

        for (b, &pair) in pairs.iter().enumerate() {
            let v_init = compute_double_shift_bulge_from_pair(
                s.as_view(),
                t.as_view(),
                l,
                pair,
                block_iter + b,
            );
            let k_stop = l + 4 * (nb - 1 - b);

            chase_double_bulge_step_local(
                s.reborrow(),
                t.reborrow(),
                u_left,
                u_right,
                &mut l_lo,
                &mut l_hi,
                &mut r_lo,
                &mut r_hi,
                &mut any_left,
                &mut any_right,
                l,
                w_lo_intro,
                w_hi_intro,
                iu,
                Some(v_init),
            );

            for k in (l + 1)..=k_stop {
                chase_double_bulge_step_local(
                    s.reborrow(),
                    t.reborrow(),
                    u_left,
                    u_right,
                    &mut l_lo,
                    &mut l_hi,
                    &mut r_lo,
                    &mut r_hi,
                    &mut any_left,
                    &mut any_right,
                    k,
                    w_lo_intro,
                    w_hi_intro,
                    iu,
                    None,
                );
            }
        }

        flush_chase_window_gemm(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            u_left,
            u_right,
            w_lo_intro,
            w_hi_intro,
            any_left,
            any_right,
            &mut tmp_buf,
            exec,
            gemm_stack,
        )?;
    }

    // Phase 2: Middle windows — advance the entire `nb`-bulge train down the diagonal.
    let train_span = 4 * (nb - 1);
    let mut pos_back = l + 1;
    let mut pos_front = pos_back + train_span;
    let max_step = (max_win - (train_span + 2)).max(1);

    while pos_front < iu {
        let step = max_step.min(iu - pos_front);
        let w_lo = pos_back;
        let w_hi = (pos_front + step + 2).min(iu + 1);
        let w_len = w_hi - w_lo;
        let u_left = &mut u_left_buf[..(w_len * w_len)];
        let u_right = &mut u_right_buf[..(w_len * w_len)];
        init_window_accumulators(
            u_left, u_right, w_len, &mut l_lo, &mut l_hi, &mut r_lo, &mut r_hi,
        );

        let mut any_left = false;
        let mut any_right = false;

        for b in 0..nb {
            let p = pos_back + 4 * (nb - 1 - b);
            for k in p..(p + step) {
                chase_double_bulge_step_local(
                    s.reborrow(),
                    t.reborrow(),
                    u_left,
                    u_right,
                    &mut l_lo,
                    &mut l_hi,
                    &mut r_lo,
                    &mut r_hi,
                    &mut any_left,
                    &mut any_right,
                    k,
                    w_lo,
                    w_hi,
                    iu,
                    None,
                );
            }
        }

        flush_chase_window_gemm(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            u_left,
            u_right,
            w_lo,
            w_hi,
            any_left,
            any_right,
            &mut tmp_buf,
            exec,
            gemm_stack,
        )?;

        pos_back += step;
        pos_front += step;
    }

    // Phase 3: Exit window — chase remaining `nb - 1` bulges off the bottom `iu`.
    let w_lo_exit = pos_back;
    let w_hi_exit = iu + 1;
    let w_len_exit = w_hi_exit - w_lo_exit;
    {
        let u_left = &mut u_left_buf[..(w_len_exit * w_len_exit)];
        let u_right = &mut u_right_buf[..(w_len_exit * w_len_exit)];
        init_window_accumulators(
            u_left, u_right, w_len_exit, &mut l_lo, &mut l_hi, &mut r_lo, &mut r_hi,
        );

        let mut any_left = false;
        let mut any_right = false;

        for b in 1..nb {
            let p = pos_back + 4 * (nb - 1 - b);
            for k in p..iu {
                chase_double_bulge_step_local(
                    s.reborrow(),
                    t.reborrow(),
                    u_left,
                    u_right,
                    &mut l_lo,
                    &mut l_hi,
                    &mut r_lo,
                    &mut r_hi,
                    &mut any_left,
                    &mut any_right,
                    k,
                    w_lo_exit,
                    w_hi_exit,
                    iu,
                    None,
                );
            }
        }

        flush_chase_window_gemm(
            s.reborrow(),
            t.reborrow(),
            q.reborrow(),
            z.reborrow(),
            u_left,
            u_right,
            w_lo_exit,
            w_hi_exit,
            any_left,
            any_right,
            &mut tmp_buf,
            exec,
            gemm_stack,
        )?;
    }

    Ok(())
}

// =================================================================================================
// Double-Shift Bulge Computations & Small-Block Helpers
// =================================================================================================

#[inline]
fn fallback_real_bulge<R: KernelReal>(iter: usize) -> [R; 3] {
    let raw = match iter % 3 {
        0 => [0.5_f64, 0.75, 0.25],
        1 => [0.3_f64, -0.8, 0.5],
        _ => [-0.6_f64, 0.5, 0.625],
    };
    let norm = raw[0].abs() + raw[1].abs() + raw[2].abs();
    [
        R::from_f64(raw[0] / norm),
        R::from_f64(raw[1] / norm),
        R::from_f64(raw[2] / norm),
    ]
}

#[inline]
fn fallback_field_bulge<T: KernelScalar>(iter: usize) -> [T; 3] {
    let r = fallback_real_bulge::<T::Real>(iter);
    [T::from_real(r[0]), T::from_real(r[1]), T::from_real(r[2])]
}

/// Compute the normalized `3`-element initial bulge vector at index `l` for an explicit real
/// or complex `2 × 2` shift pencil `pair` extracted from AED.
fn compute_double_shift_bulge_from_pair<T: KernelScalar>(
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
    l: usize,
    pair: ShiftPair<T>,
    iter_seed: usize,
) -> [T; 3] {
    let sl00 = s[(l, l)];
    let sl10 = s[(l + 1, l)];
    let sl01 = s[(l, l + 1)];
    let sl11 = s[(l + 1, l + 1)];
    let sl21 = s[(l + 2, l + 1)];

    let s_sc = sl00
        .abs()
        .max(sl10.abs())
        .max(sl01.abs())
        .max(sl11.abs())
        .max(sl21.abs())
        .max(pair.s11.abs())
        .max(pair.s12.abs())
        .max(pair.s21.abs())
        .max(pair.s22.abs());
    if !s_sc.is_finite() || s_sc == T::Real::ZERO {
        return fallback_field_bulge(iter_seed);
    }

    let tl0 = t[(l, l)];
    let tl01 = t[(l, l + 1)];
    let tl1 = t[(l + 1, l + 1)];

    let t_sc = tl0
        .abs()
        .max(tl01.abs())
        .max(tl1.abs())
        .max(pair.t11.abs())
        .max(pair.t12.abs())
        .max(pair.t22.abs());
    if !t_sc.is_finite() || t_sc == T::Real::ZERO {
        return fallback_field_bulge(iter_seed);
    }

    let sc_s = T::from_real(s_sc);
    let sc_t = T::from_real(t_sc);
    let as_l00 = KernelScalar::div_fast(sl00, sc_s);
    let as_l10 = KernelScalar::div_fast(sl10, sc_s);
    let as_l01 = KernelScalar::div_fast(sl01, sc_s);
    let as_l11 = KernelScalar::div_fast(sl11, sc_s);
    let as_l21 = KernelScalar::div_fast(sl21, sc_s);
    let as_11 = KernelScalar::div_fast(pair.s11, sc_s);
    let as_12 = KernelScalar::div_fast(pair.s12, sc_s);
    let as_21 = KernelScalar::div_fast(pair.s21, sc_s);
    let as_22 = KernelScalar::div_fast(pair.s22, sc_s);

    let bt_l0 = KernelScalar::div_fast(tl0, sc_t);
    let bt_l01 = KernelScalar::div_fast(tl01, sc_t);
    let bt_l1 = KernelScalar::div_fast(tl1, sc_t);
    let bt_11 = KernelScalar::div_fast(pair.t11, sc_t);
    let bt_12 = KernelScalar::div_fast(pair.t12, sc_t);
    let bt_22 = KernelScalar::div_fast(pair.t22, sc_t);

    let m_scale = bt_l0
        .abs()
        .min(bt_l1.abs())
        .min(bt_11.abs())
        .min(bt_22.abs());
    if m_scale == T::Real::ZERO {
        return fallback_field_bulge(iter_seed);
    }

    let ms_t = T::from_real(m_scale);
    let r_l0 = KernelScalar::div_fast(ms_t, bt_l0);
    let r_l1 = KernelScalar::div_fast(ms_t, bt_l1);
    let r_11 = KernelScalar::div_fast(ms_t, bt_11);
    let r_22 = KernelScalar::div_fast(ms_t, bt_22);

    let mut u00 = KernelScalar::mul_fast(as_l00, r_l0);
    let mut u10 = KernelScalar::mul_fast(as_l10, r_l0);
    let ratio_tl = KernelScalar::div_fast(bt_l01, bt_l1);
    let mut u01 = KernelScalar::mul_fast(as_l01, r_l1) - KernelScalar::mul_fast(u00, ratio_tl);
    let mut u11 = KernelScalar::mul_fast(as_l11, r_l1) - KernelScalar::mul_fast(u10, ratio_tl);
    let mut u21 = KernelScalar::mul_fast(as_l21, r_l1);

    let mut w11 = KernelScalar::mul_fast(as_11, r_11);
    let mut w21 = KernelScalar::mul_fast(as_21, r_11);
    let ratio_tp = KernelScalar::div_fast(bt_12, bt_22);
    let mut w12 = KernelScalar::mul_fast(as_12, r_22) - KernelScalar::mul_fast(w11, ratio_tp);
    let mut w22 = KernelScalar::mul_fast(as_22, r_22) - KernelScalar::mul_fast(w21, ratio_tp);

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
        return fallback_field_bulge(iter_seed);
    }

    let gt = T::from_real(g);
    u00 = KernelScalar::div_fast(u00, gt);
    u10 = KernelScalar::div_fast(u10, gt);
    u01 = KernelScalar::div_fast(u01, gt);
    u11 = KernelScalar::div_fast(u11, gt);
    u21 = KernelScalar::div_fast(u21, gt);
    w11 = KernelScalar::div_fast(w11, gt);
    w21 = KernelScalar::div_fast(w21, gt);
    w12 = KernelScalar::div_fast(w12, gt);
    w22 = KernelScalar::div_fast(w22, gt);

    let tr = w11 + w22;
    let det = KernelScalar::mul_fast(w11, w22) - KernelScalar::mul_fast(w12, w21);

    let raw_v0 = KernelScalar::mul_fast(u00, u00) + KernelScalar::mul_fast(u01, u10)
        - KernelScalar::mul_fast(tr, u00)
        + det;
    let raw_v1 = KernelScalar::mul_fast(u10, u00 + u11 - tr);
    let raw_v2 = KernelScalar::mul_fast(u10, u21);
    let v_sum = raw_v0.abs() + raw_v1.abs() + raw_v2.abs();
    if !v_sum.is_finite() || v_sum == T::Real::ZERO {
        return fallback_field_bulge(iter_seed);
    }

    let vs_t = T::from_real(v_sum);
    let v = [
        KernelScalar::div_fast(raw_v0, vs_t),
        KernelScalar::div_fast(raw_v1, vs_t),
        KernelScalar::div_fast(raw_v2, vs_t),
    ];

    let v_scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
    let x1 = KernelScalar::div_fast(v[1], T::from_real(v_scale));
    let x2 = KernelScalar::div_fast(v[2], T::from_real(v_scale));
    if x1.abs_sq() + x2.abs_sq() == T::Real::ZERO {
        return fallback_field_bulge(iter_seed);
    }

    v
}

/// Compute the normalized `3`-element initial bulge vector for Moler–Stewart real double-shift QZ.
fn compute_real_double_shift_bulge<T: KernelScalar>(
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
    l: usize,
    iu: usize,
    block_iter: usize,
) -> [T::Real; 3] {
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
        return fallback_real_bulge(block_iter);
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
        return fallback_real_bulge(block_iter);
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
        return fallback_real_bulge(block_iter);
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
            return fallback_real_bulge(block_iter);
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
            return fallback_real_bulge(block_iter);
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
        return fallback_real_bulge(block_iter);
    }

    let v = [
        KernelScalar::div_fast(raw_v0, v_sum),
        KernelScalar::div_fast(raw_v1, v_sum),
        KernelScalar::div_fast(raw_v2, v_sum),
    ];

    let v_scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
    let x1 = KernelScalar::div_fast(v[1], v_scale);
    let x2 = KernelScalar::div_fast(v[2], v_scale);
    if x1 * x1 + x2 * x2 == T::Real::ZERO {
        return fallback_real_bulge(block_iter);
    }

    v
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_left_small_householder_real_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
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

        if q.layout().row_stride() == 1
            && let Ok((_, mut q_tail)) = q.reborrow().split_at_columns(k)
            && let Ok((mut c0, mut rest)) = q_tail.reborrow().split_at_columns(1)
            && let Ok((mut c1, mut c2)) = rest.reborrow().split_at_columns(1)
            && let (Ok(mut col0), Ok(mut col1), Ok(mut col2)) =
                (c0.column_mut(0), c1.column_mut(0), c2.column_mut(0))
            && let (Some(q0), Some(q1), Some(q2)) = (
                col0.as_mut_slice(),
                col1.as_mut_slice(),
                col2.as_mut_slice(),
            )
        {
            for ((r0, r1), r2) in q0.iter_mut().zip(q1.iter_mut()).zip(q2.iter_mut()).take(n) {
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

        if q.layout().row_stride() == 1
            && let Ok((_, mut q_tail)) = q.reborrow().split_at_columns(k)
            && let Ok((mut c0, mut c1)) = q_tail.reborrow().split_at_columns(1)
            && let (Ok(mut col0), Ok(mut col1)) = (c0.column_mut(0), c1.column_mut(0))
            && let (Some(q0), Some(q1)) = (col0.as_mut_slice(), col1.as_mut_slice())
        {
            for (r0, r1) in q0.iter_mut().zip(q1.iter_mut()).take(n) {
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

// =================================================================================================
// View-Based 2x2 Standardization & Adjacent QZ Block Swapping (Zero Heap Allocations)
// =================================================================================================

fn standardize_real_qz_2x2_view<T: KernelScalar>(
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

fn swap_qz_1x1_view<T: KernelScalar>(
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

fn swap_adjacent_qz_blocks_view<T: KernelScalar>(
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
