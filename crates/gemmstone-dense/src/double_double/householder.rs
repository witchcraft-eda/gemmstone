//! Shared [`DoubleDouble`] Householder reflector helpers for QR, SVD, and Schur.

use gemmstone_core::{One, Zero};

use crate::error::SolveError;
use crate::mat::Mat;

use super::{DoubleDouble, dd_is_finite, dd_max, dd_pow2_exponent};

/// Compute an overflow-safe real Householder reflector `H = I - tau * v * v^T` on
/// `mat[row_start..m, col]` in place, overwriting `mat[(row_start, col)]` with `beta` and
/// `mat[(row_start + 1)..m, col]` with `v[1..]` (implicit `v[0] = 1`), and returning `tau`.
pub(super) fn dd_householder_column(
    mat: &mut Mat<DoubleDouble>,
    row_start: usize,
    col: usize,
) -> Result<DoubleDouble, SolveError> {
    let m = mat.nrows();

    if row_start >= m {
        return Ok(DoubleDouble::ZERO);
    }

    let x0 = mat[(row_start, col)];
    let mut tail_scale = DoubleDouble::ZERO;

    for r in (row_start + 1)..m {
        let a = mat[(r, col)].abs();

        if a > tail_scale {
            tail_scale = a;
        }
    }

    if tail_scale.is_zero() {
        return Ok(DoubleDouble::ZERO);
    }

    let full_scale = dd_max(tail_scale, x0.abs());
    let pow2 = dd_pow2_exponent(full_scale);

    let scale_down = |v: DoubleDouble| -> DoubleDouble {
        if let Some(exp) = pow2 {
            v.shifted(-exp)
        } else {
            v / full_scale
        }
    };

    let scale_up = |v: DoubleDouble| -> DoubleDouble {
        if let Some(exp) = pow2 {
            v.shifted(exp)
        } else {
            v * full_scale
        }
    };

    let mut sum_sq = DoubleDouble::ZERO;

    for r in row_start..m {
        let s = scale_down(mat[(r, col)]);
        sum_sq += s * s;
    }

    let norm_s = sum_sq.sqrt();
    let x0_s = scale_down(x0);
    let beta_s = if x0_s >= DoubleDouble::ZERO {
        -norm_s
    } else {
        norm_s
    };
    let beta = scale_up(beta_s);

    if !dd_is_finite(beta) || beta.is_zero() {
        return Err(SolveError::OutOfRange);
    }

    let v0_s = x0_s - beta_s;
    let tau = (beta_s - x0_s) / beta_s;

    if !dd_is_finite(tau) {
        return Err(SolveError::OutOfRange);
    }

    mat[(row_start, col)] = beta;

    for r in (row_start + 1)..m {
        let xr_s = scale_down(mat[(r, col)]);
        let v_r = xr_s / v0_s;

        if !dd_is_finite(v_r) {
            return Err(SolveError::OutOfRange);
        }

        mat[(r, col)] = v_r;
    }

    Ok(tau)
}

/// Apply `H = I - tau * v * v^T` from the left to `mat[row_start..m, col_start..col_end]`,
/// reading `v[1..]` from `v_source[(row_start + 1)..m, v_col]` with implicit `v[0] = 1`.
pub(super) fn dd_apply_householder_left_in_place(
    mat: &mut Mat<DoubleDouble>,
    row_start: usize,
    v_col: usize,
    tau: DoubleDouble,
    col_start: usize,
    col_end: usize,
) {
    if tau.is_zero() {
        return;
    }

    let m = mat.nrows();

    for c in col_start..col_end {
        let mut dot = mat[(row_start, c)];

        for r in (row_start + 1)..m {
            dot += mat[(r, v_col)] * mat[(r, c)];
        }

        let w = tau * dot;
        mat[(row_start, c)] -= w;

        for r in (row_start + 1)..m {
            let vr = mat[(r, v_col)];
            mat[(r, c)] -= w * vr;
        }
    }
}

/// Accumulate thin orthogonal `Q` (`m × k`) from `k` Householder reflectors stored below the
/// diagonal of `work` (`m × n`) with reflector scalars `taus[0..k]`.
pub(super) fn dd_accumulate_q_thin(
    work: &Mat<DoubleDouble>,
    taus: &[DoubleDouble],
    m: usize,
    k: usize,
) -> Result<Mat<DoubleDouble>, SolveError> {
    let mut q = Mat::try_from_fn(m, k, |r, c| {
        if r == c {
            DoubleDouble::ONE
        } else {
            DoubleDouble::ZERO
        }
    })?;

    for j in (0..k).rev() {
        let tau = taus[j];

        if tau.is_zero() {
            continue;
        }

        for c in j..k {
            let mut dot = q[(j, c)];

            for r in (j + 1)..m {
                dot += work[(r, j)] * q[(r, c)];
            }

            let w = tau * dot;
            q[(j, c)] -= w;

            for r in (j + 1)..m {
                q[(r, c)] -= w * work[(r, j)];
            }
        }
    }

    Ok(q)
}
