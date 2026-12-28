//! Power-of-two Ruiz equilibration, Higham–Pranesh–Zounon low-precision global scaling,
//! panel pivot perturbation thresholds, and `FP32 -> FP64` LU factor widening.
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::MatrixView;

use super::HipWmmaPrecision;
use super::workspace::HipWmmaGmresIrWorkspace;

/// IEEE-754 binary16 finite maximum (`65504.0`).
const FP16_MAX: f64 = 65_504.0;

/// Higham–Pranesh–Zounon (2019) safe global scaling factor `theta = 0.1` for `FP16` LU.
const FP16_THETA: f64 = 0.1;

/// Upper threshold `theta * FP16_MAX = 6550.4` above which `FP16` inputs are scaled down.
pub(super) const FP16_THETA_MAX: f64 = FP16_THETA * FP16_MAX;

/// Lower threshold below which `FP16` inputs are scaled up to avoid binary16 subnormal underflow.
const FP16_UNDERFLOW_THRESH: f64 = 1.0e-3;

/// OCP `FP8` `E4M3FN` finite maximum (`448.0`).
const FP8_MAX: f64 = 448.0;

/// Higham–Pranesh–Zounon safe global scaling threshold `0.1 * FP8_MAX = 44.8` for `FP8` LU.
const FP8_THETA_MAX: f64 = 0.1 * FP8_MAX;

/// Lower threshold below which `FP8` inputs are scaled up to avoid `E4M3FN` subnormal underflow.
const FP8_UNDERFLOW_THRESH: f64 = 0.25;

/// Branchless IEEE-754 finiteness sentinel: returns `0.0` for any finite `v` and `NaN` for
/// `±Inf` or `NaN`, allowing LLVM to auto-vectorize loops without per-element branches.
#[inline(always)]
#[allow(clippy::eq_op)]
fn finite_zero_f64(v: f64) -> f64 {
    v - v
}

/// Branchless IEEE-754 finiteness sentinel (`f32`).
#[inline(always)]
#[allow(clippy::eq_op)]
pub(super) fn finite_zero_f32(v: f32) -> f32 {
    v - v
}

/// Exact power-of-two square-root scale `2^{floor(log2(v)/2)}` for rounding-free Ruiz equilibration.
#[inline]
fn pow2_sqrt_f64(v: f64) -> f64 {
    if !v.is_finite() || v <= 0.0 {
        return 1.0;
    }
    let exp = ((v.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let half = exp >> 1;
    let biased = (half + 1023).clamp(1, 2046) as u64;
    f64::from_bits(biased << 52)
}

/// Zero-allocation cache-friendly row-major `FP64` Ruiz equilibration (`A_hat = D_r^{-1} A D_c^{-1}`),
/// updating `ws.a_hat_rm[..n*n]`, `ws.row_scales[..n]`, and `ws.col_scales[..n]` in place using
/// exact power-of-two row/column scales (zero mantissa rounding).
pub(super) fn ruiz_equilibrate_row_major_f64_into(
    a: MatrixView<'_, f64>,
    sweeps: usize,
    ws: &mut HipWmmaGmresIrWorkspace,
) -> bool {
    let n = a.nrows();
    let a_rm = &mut ws.a_hat_rm[..n * n];

    if let Some(data) = a.as_row_major_slice() {
        a_rm.copy_from_slice(data);
    } else if let Some(data) = a.as_col_major_slice() {
        // Blocked 32x32 transpose from column-major `a` into row-major `a_rm` for L1 locality.
        let bs = 32usize;
        let mut c0 = 0usize;

        while c0 < n {
            let c1 = (c0 + bs).min(n);
            let mut r0 = 0usize;

            while r0 < n {
                let r1 = (r0 + bs).min(n);

                for c in c0..c1 {
                    let col = &data[c * n..];

                    for r in r0..r1 {
                        a_rm[r * n + c] = col[r];
                    }
                }

                r0 = r1;
            }

            c0 = c1;
        }
    } else {
        for r in 0..n {
            for c in 0..n {
                a_rm[r * n + c] = a[(r, c)];
            }
        }
    }

    let row_max = &mut ws.row_max[..n];
    let col_max = &mut ws.col_max[..n];
    row_max.fill(0.0);
    col_max.fill(0.0);

    for r in 0..n {
        let row = &a_rm[r * n..(r + 1) * n];
        let mut rm = 0.0_f64;
        let mut fin_chk = 0.0_f64;

        for (c, &v) in row.iter().enumerate() {
            fin_chk += finite_zero_f64(v);
            let av = v.abs();
            rm = rm.max(av);
            col_max[c] = col_max[c].max(av);
        }

        if fin_chk != 0.0 || rm == 0.0 {
            return false;
        }

        row_max[r] = rm;
    }

    if col_max.contains(&0.0) {
        return false;
    }

    let row_scales = &mut ws.row_scales[..n];
    let col_scales = &mut ws.col_scales[..n];
    let inv_dr = &mut ws.inv_dr[..n];
    let inv_dc = &mut ws.inv_dc[..n];
    row_scales.fill(1.0);
    col_scales.fill(1.0);

    for _ in 0..sweeps {
        let mut changed = false;

        for r in 0..n {
            let dr = pow2_sqrt_f64(row_max[r]);

            if dr != 1.0 {
                changed = true;
                let ns = row_scales[r] * dr;

                if !ns.is_finite() || ns == 0.0 {
                    return false;
                }

                row_scales[r] = ns;
            }

            inv_dr[r] = 1.0 / dr;
        }

        for c in 0..n {
            let dc = pow2_sqrt_f64(col_max[c]);

            if dc != 1.0 {
                changed = true;
                let ns = col_scales[c] * dc;

                if !ns.is_finite() || ns == 0.0 {
                    return false;
                }

                col_scales[c] = ns;
            }

            inv_dc[c] = 1.0 / dc;
        }

        if !changed {
            break;
        }

        row_max.fill(0.0);
        col_max.fill(0.0);

        for r in 0..n {
            let sr = inv_dr[r];
            let row = &mut a_rm[r * n..(r + 1) * n];
            let mut rm = 0.0_f64;
            let mut fin_chk = 0.0_f64;

            for c in 0..n {
                let v = row[c] * (sr * inv_dc[c]);
                fin_chk += finite_zero_f64(v);
                row[c] = v;
                let av = v.abs();
                rm = rm.max(av);
                col_max[c] = col_max[c].max(av);
            }

            if fin_chk != 0.0 {
                return false;
            }

            row_max[r] = rm;
        }
    }

    true
}

/// Compute Higham–Pranesh–Zounon (2019) global safe scaling `(scale, max_abs)` from `vals`
/// (either precomputed per-row maxima `ws.row_max[..n]` or the full matrix) prior to
/// low-precision factorization (`theta = 0.1` for `Fp16`, protecting against both binary16
/// overflow above `0.1 * 65504.0` and subnormal underflow below `1e-3`).
pub(super) fn compute_higham_scale(
    precision: HipWmmaPrecision,
    vals: &[f64],
) -> Option<(f64, f64)> {
    let mut max_abs = 0.0_f64;
    let mut fin_chk = 0.0_f64;

    for &v in vals {
        fin_chk += finite_zero_f64(v);
        max_abs = max_abs.max(v.abs());
    }

    if fin_chk != 0.0 || max_abs == 0.0 {
        return None;
    }

    let scale = match precision {
        HipWmmaPrecision::Fp16 => {
            if max_abs > FP16_THETA_MAX || max_abs < FP16_UNDERFLOW_THRESH {
                FP16_THETA_MAX / max_abs
            } else {
                1.0
            }
        }
        HipWmmaPrecision::Bf16 => {
            if max_abs > 1.0e30 || max_abs < 1.0e-30 {
                1.0 / max_abs
            } else {
                1.0
            }
        }
        HipWmmaPrecision::Fp8E4m3 => {
            if max_abs > FP8_THETA_MAX || max_abs < FP8_UNDERFLOW_THRESH {
                FP8_THETA_MAX / max_abs
            } else {
                1.0
            }
        }
    };

    let inv_scale = 1.0 / scale;

    if !scale.is_finite() || scale <= 0.0 || !inv_scale.is_finite() || inv_scale <= 0.0 {
        return None;
    }

    Some((scale, max_abs))
}

/// Compute safe low-precision panel pivot perturbation thresholds `(tiny_piv, tiny_pert)` scaled
/// to `max_abs_scaled = max_abs * factor_scale`.
#[inline]
pub(super) fn pivot_perturbation_thresholds(max_abs_scaled: f64) -> (f32, f32) {
    let norm = if max_abs_scaled.is_finite() && max_abs_scaled > 0.0 {
        max_abs_scaled
    } else {
        1.0
    };
    let tiny_piv = (1.0e-10 * norm).clamp(1.0e-12, 1.0e-4) as f32;
    let tiny_pert = (1.0e-7 * norm)
        .clamp(1.0e-7, 1.0e-1)
        .max(f64::from(tiny_piv)) as f32;

    (tiny_piv, tiny_pert)
}

/// Zero-allocation widen of row-major `FP32` LU factors into `lu64` and `inv_diag`, unscaling
/// upper-triangular `U` by `1 / factor_scale` so `L * U ≈ P * A_hat` while leaving unit `L` exact.
pub(super) fn unscale_and_widen_lu32_into(
    lu32: &[f32],
    n: usize,
    factor_scale: f64,
    lu64: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let inv_scale = 1.0 / factor_scale;

    if !inv_scale.is_finite() || inv_scale <= 0.0 {
        return false;
    }

    for r in 0..n {
        let row_off = r * n;
        let src_row = &lu32[row_off..row_off + n];
        let dst_row = &mut lu64[row_off..row_off + n];
        let mut fin_chk = 0.0_f64;

        for c in 0..r {
            let v = f64::from(src_row[c]);
            fin_chk += finite_zero_f64(v);
            dst_row[c] = v;
        }

        if factor_scale == 1.0 {
            for c in r..n {
                let v = f64::from(src_row[c]);
                fin_chk += finite_zero_f64(v);
                dst_row[c] = v;
            }
        } else {
            for c in r..n {
                let v = f64::from(src_row[c]) * inv_scale;
                fin_chk += finite_zero_f64(v);
                dst_row[c] = v;
            }
        }

        if fin_chk != 0.0 {
            return false;
        }

        let d = dst_row[r];

        if !d.is_finite() || d == 0.0 {
            return false;
        }

        let inv = 1.0 / d;

        if !inv.is_finite() {
            return false;
        }

        inv_diag[r] = inv;
    }

    true
}
