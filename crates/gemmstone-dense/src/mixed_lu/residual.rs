use super::MixedPrecisionScalar;
use crate::equilibrate::{Equilibration, RUIZ_MAX_SWEEPS};
use crate::error::{ConjTrans, SolveError};
use crate::mat::Mat;
use alloc::vec::Vec;
use gemmstone_core::scaled::ProductAccumulator;
use gemmstone_core::{Arithmetic, KernelScalar, MatrixView, VectorView, VectorViewMut, Zero};
use gemmstone_kernels::{Accum, gemv};

const GEMV_SCALE_MIN: f64 = 1.0e-60;
const GEMV_SCALE_MAX: f64 = 1.0e60;

/// Equilibrate `a` via shared damped `sqrt`-Ruiz [`Equilibration`] into `work64` and demote to `a32`.
pub(super) fn equilibrate_and_demote_into<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    sweeps: usize,
    eq: &mut Equilibration<f64>,
    work64: &mut Mat<T>,
    a32: &mut Mat<T::Inner>,
    row_nz: &mut Vec<bool>,
    col_nz: &mut Vec<bool>,
) -> Result<bool, SolveError> {
    let (n, ncols) = a.shape();

    if n != ncols {
        return Err(SolveError::NonSquare);
    }

    if n == 0 {
        eq.row_scales.clear();
        eq.col_scales.clear();
        a32.try_resize_zeros(0, 0)?;

        return Ok(false);
    }

    work64.try_resize_and_copy_from(a)?;
    let max_sweeps = sweeps.min(RUIZ_MAX_SWEEPS);
    let mut had_underflow = eq.compute_and_apply_tracked_reuse(work64.view_mut(), max_sweeps)?;

    a32.try_resize_zeros(n, n)?;
    crate::owned::reserve(row_nz, n)?;
    crate::owned::reserve(col_nz, n)?;
    row_nz.clear();
    row_nz.resize(n, false);
    col_nz.clear();
    col_nz.resize(n, false);

    for i in 0..n {
        for j in 0..n {
            let orig = work64[(i, j)];
            let dem = orig.demote();

            if !dem.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if orig != T::ZERO && dem == T::Inner::ZERO {
                had_underflow = true;
            }

            if dem != T::Inner::ZERO {
                row_nz[i] = true;
                col_nz[j] = true;
            }

            a32[(i, j)] = dem;
        }
    }

    if had_underflow && (row_nz.iter().any(|&nz| !nz) || col_nz.iter().any(|&nz| !nz)) {
        return Err(SolveError::OutOfRange);
    }

    Ok(had_underflow)
}

/// Accumulate `- (a * x) / dr` into `acc` without intermediate overflow or underflow.
#[inline]
pub(crate) fn sub_scaled_row_product<T: MixedPrecisionScalar>(
    acc: &mut ProductAccumulator<T>,
    aij: T,
    xj: T,
    dr: f64,
) {
    if aij == T::ZERO || xj == T::ZERO {
        return;
    }

    let dr_t = T::from_real(dr);
    let a_dr = KernelScalar::div_fast(aij, dr_t);

    if a_dr.is_finite() && a_dr.abs() >= f64::MIN_POSITIVE {
        acc.sub_product(a_dr, xj);
        return;
    }

    let x_dr = KernelScalar::div_fast(xj, dr_t);

    if x_dr.is_finite() && x_dr.abs() >= f64::MIN_POSITIVE {
        acc.sub_product(aij, x_dr);
        return;
    }

    let s = T::from_real(gemmstone_core::Elementary::sqrt(dr));
    acc.sub_product(
        KernelScalar::div_fast(aij, s),
        KernelScalar::div_fast(xj, s),
    );
}

/// Accumulate `+ (a * x) / dr` into `acc` without intermediate overflow or underflow.
#[inline]
pub(crate) fn add_scaled_row_product<T: MixedPrecisionScalar>(
    acc: &mut ProductAccumulator<T>,
    aij: T,
    xj: T,
    dr: f64,
) {
    if aij == T::ZERO || xj == T::ZERO {
        return;
    }

    let dr_t = T::from_real(dr);
    let a_dr = KernelScalar::div_fast(aij, dr_t);

    if a_dr.is_finite() && a_dr.abs() >= f64::MIN_POSITIVE {
        acc.add_product(a_dr, xj);
        return;
    }

    let x_dr = KernelScalar::div_fast(xj, dr_t);

    if x_dr.is_finite() && x_dr.abs() >= f64::MIN_POSITIVE {
        acc.add_product(aij, x_dr);
        return;
    }

    let s = T::from_real(gemmstone_core::Elementary::sqrt(dr));
    acc.add_product(
        KernelScalar::div_fast(aij, s),
        KernelScalar::div_fast(xj, s),
    );
}

/// Return `true` when all equilibration row/column scales lie comfortably inside normal `FP64`
/// range so inner GMRES Arnoldi can execute BLAS-2 [`gemv`] directly without overflow/underflow.
#[inline]
pub(crate) fn equilibration_gemv_safe(eq: &Equilibration<f64>) -> bool {
    eq.row_scales
        .iter()
        .chain(&eq.col_scales)
        .all(|&s| (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&s))
}

/// Compute `w = D_r^{-1} * (original * zj)` inside inner GMRES Arnoldi in working `FP64`
/// precision using SIMD BLAS-2 [`gemv`] + `O(n)` row-scale division (Carson–Higham 2017/2018:
/// extra precision is only needed for the outer residual `r = b - A x`). Falls back seamlessly to
/// overflow/underflow-guarded [`add_scaled_row_product`] on extreme-exponent inputs.
pub(crate) fn apply_equilibrated_matvec<T: MixedPrecisionScalar>(
    original: MatrixView<'_, T>,
    eq: &Equilibration<f64>,
    gemv_scales_safe: bool,
    zj: &[T],
    w: &mut [T],
) -> Result<(), SolveError> {
    let mut zj_max = 0.0_f64;

    for &zv in zj {
        let a = zv.abs();

        if a > zj_max {
            zj_max = a;
        }
    }

    if zj_max == 0.0 {
        w.fill(T::ZERO);
        return Ok(());
    }

    if gemv_scales_safe && zj_max.is_finite() && (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&zj_max)
    {
        gemv(
            original,
            ConjTrans::NoTrans,
            VectorView::from_slice(zj),
            VectorViewMut::from_slice(w),
            Accum::Replace,
            T::ONE,
        )?;

        let mut all_finite = true;

        for (w_slot, &dr) in w.iter_mut().zip(&eq.row_scales) {
            let scaled = if dr == 1.0 {
                *w_slot
            } else {
                KernelScalar::div_fast(*w_slot, T::from_real(dr))
            };

            if !scaled.is_finite() {
                all_finite = false;
                break;
            }

            *w_slot = scaled;
        }

        if all_finite {
            return Ok(());
        }
    }

    for (i, w_slot) in w.iter_mut().enumerate() {
        let dr = eq.row_scales[i];
        let mut acc = ProductAccumulator::<T>::new();

        for (col, &z_col) in zj.iter().enumerate() {
            add_scaled_row_product(&mut acc, original[(i, col)], z_col, dr);
        }

        *w_slot = acc.rounded();
    }

    Ok(())
}

/// Compute extended-precision equilibrated residual `r_eq = D_r^{-1} (b - A * x)` in `FP64`
/// using [`ProductAccumulator`] directly in row-equilibrated space so tiny row scales never
/// underflow `A[i, j] * x[j]` before dividing by `D_r[i]`.
fn compute_equilibrated_residual_fp64_guarded<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    b: VectorView<'_, T>,
    x: &[T],
    eq: &Equilibration<f64>,
    r_eq_out: &mut [T],
) -> Result<f64, SolveError> {
    let n = x.len();
    let mut max_eq = 0.0_f64;

    for (i, slot) in r_eq_out.iter_mut().enumerate().take(n) {
        let dr = eq.row_scales[i];
        let mut acc = ProductAccumulator::<T>::new();

        if b[i] != T::ZERO {
            let b_dr = KernelScalar::div_fast(b[i], T::from_real(dr));

            if !b_dr.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            acc.add_term(b_dr);
        }

        for (j, &xj) in x.iter().enumerate().take(n) {
            sub_scaled_row_product(&mut acc, a[(i, j)], xj, dr);
        }

        let val = acc.rounded();

        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let av = val.abs();

        if av > max_eq {
            max_eq = av;
        }

        *slot = val;
    }

    Ok(max_eq)
}

/// Compute extended-precision equilibrated residual `r_eq = D_r^{-1} (b - A * x)` in `FP64`
/// using exact [`ProductAccumulator`] arithmetic. Uses a zero-allocation 16-row column-streaming
/// fast path on column-major matrices in normal exponent range (avoiding `O(n^2)` divisions and
/// cache-strided reads) and falls back to [`compute_equilibrated_residual_fp64_guarded`] for
/// extreme exponents.
pub(crate) fn compute_equilibrated_residual_fp64<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    b: VectorView<'_, T>,
    x: &[T],
    eq: &Equilibration<f64>,
    r_eq_out: &mut [T],
) -> Result<f64, SolveError> {
    const STRIP: usize = 16;

    let n = x.len();
    let mut x_max = 0.0_f64;
    let mut b_max = 0.0_f64;

    for i in 0..n {
        let ax = x[i].abs();

        if ax > x_max {
            x_max = ax;
        }

        let ab = b[i].abs();

        if ab > b_max {
            b_max = ab;
        }
    }

    let safe_direct = equilibration_gemv_safe(eq)
        && x_max.is_finite()
        && b_max.is_finite()
        && (x_max == 0.0 || (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&x_max))
        && (b_max == 0.0 || (GEMV_SCALE_MIN..=GEMV_SCALE_MAX).contains(&b_max));

    if safe_direct && a.layout().row_stride() == 1 {
        let mut max_eq = 0.0_f64;
        let mut i0 = 0usize;

        while i0 < n {
            let rows = STRIP.min(n - i0);
            let mut accs = core::array::from_fn::<_, STRIP, _>(|_| ProductAccumulator::<T>::new());

            for (r, acc) in accs.iter_mut().enumerate().take(rows) {
                let bi = b[i0 + r];

                if bi != T::ZERO {
                    acc.add_term(bi);
                }
            }

            for (j, &xj) in x.iter().enumerate() {
                if xj == T::ZERO {
                    continue;
                }

                let col = a.column(j)?;

                if let Some(col_slice) = col.as_slice() {
                    let strip = &col_slice[i0..i0 + rows];

                    for (acc, &aij) in accs.iter_mut().zip(strip) {
                        acc.sub_product(aij, xj);
                    }
                } else {
                    for (r, acc) in accs.iter_mut().enumerate().take(rows) {
                        acc.sub_product(col[i0 + r], xj);
                    }
                }
            }

            for (r, acc) in accs.into_iter().enumerate().take(rows) {
                let raw = acc.rounded();
                let dr = eq.row_scales[i0 + r];
                let val = if dr == 1.0 {
                    raw
                } else {
                    KernelScalar::div_fast(raw, T::from_real(dr))
                };

                if !val.is_finite() {
                    return compute_equilibrated_residual_fp64_guarded(a, b, x, eq, r_eq_out);
                }

                r_eq_out[i0 + r] = val;
                let av = val.abs();

                if av > max_eq {
                    max_eq = av;
                }
            }

            i0 += rows;
        }

        return Ok(max_eq);
    }

    compute_equilibrated_residual_fp64_guarded(a, b, x, eq, r_eq_out)
}

pub(crate) fn accumulate_scaled_solution<T: MixedPrecisionScalar>(
    col_scales: &[f64],
    work32: &[T::Inner],
    r_eq_scale: f64,
    factor_scale: f64,
    z_out: &mut [T],
) -> Result<(), SolveError> {
    for j in 0..work32.len() {
        if work32[j] == T::Inner::ZERO {
            continue;
        }

        let promoted = T::promote(work32[j]);
        let p = if factor_scale == 1.0 {
            promoted
        } else {
            let scaled = promoted.scale(factor_scale);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            scaled
        };

        let dc = col_scales[j];
        let dc_t = T::from_real(dc);
        let s1 = p.scale(r_eq_scale);

        let v = if s1.is_finite() && s1.abs() >= f64::MIN_POSITIVE {
            KernelScalar::div_fast(s1, dc_t)
        } else {
            let s2 = KernelScalar::div_fast(p, dc_t);

            if s2.is_finite() && s2.abs() >= f64::MIN_POSITIVE {
                s2.scale(r_eq_scale)
            } else {
                let ratio = r_eq_scale / dc;

                if !ratio.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                p.scale(ratio)
            }
        };

        z_out[j] += v;

        if !z_out[j].is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn equilibrate_respects_caller_ruiz_sweeps_instead_of_forcing_max() {
        let a = Mat::from_row_major_vec(
            3,
            3,
            vec![
                1e8_f64, 1.0, 1e-4, //
                1.0, 1e-2, 1.0, //
                1e-4, 1.0, 1e6, //
            ],
        )
        .unwrap();

        let mut eq1 = Equilibration::empty();
        let mut w1 = Mat::zeros(0, 0);
        let mut a32_1 = Mat::zeros(0, 0);
        let mut rnz = Vec::new();
        let mut cnz = Vec::new();
        equilibrate_and_demote_into(
            a.view(),
            1,
            &mut eq1,
            &mut w1,
            &mut a32_1,
            &mut rnz,
            &mut cnz,
        )
        .unwrap();

        let mut eq10 = Equilibration::empty();
        let mut w10 = Mat::zeros(0, 0);
        let mut a32_10 = Mat::zeros(0, 0);
        equilibrate_and_demote_into(
            a.view(),
            RUIZ_MAX_SWEEPS,
            &mut eq10,
            &mut w10,
            &mut a32_10,
            &mut rnz,
            &mut cnz,
        )
        .unwrap();

        assert_ne!(
            eq1.row_scales, eq10.row_scales,
            "ruiz_sweeps=1 must stop after 1 sweep rather than running RUIZ_MAX_SWEEPS"
        );
    }
}
