//! Double-shift QZ bulge computations and small real Householder view helpers.

use gemmstone_core::{
    Arithmetic, Float, KernelReal, KernelScalar, Magnitude, MatrixView, MatrixViewMut, Zero,
};

use super::ShiftPair;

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
pub(super) fn compute_double_shift_bulge_from_pair<T: KernelScalar>(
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
pub(super) fn compute_real_double_shift_bulge<T: KernelScalar>(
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
pub(super) fn apply_left_small_householder_real_view<T: KernelScalar>(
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
