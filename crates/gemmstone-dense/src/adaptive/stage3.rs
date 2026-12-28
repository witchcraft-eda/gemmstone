use super::{AdaptiveMode, AdaptiveReport, AdaptiveScalar, DD_RESIDUAL_UNIT, cond_from_rcond};
use crate::double_double::{DdLu, DoubleDouble};
use crate::error::{ConjTrans, SolveError};
use crate::mat::Mat;
use crate::rcond::{estimate_rcond_1_with, rcond_estimate_scratch_req};
use crate::refine::componentwise_backward_error;
use alloc::{vec, vec::Vec};
use gemmstone_core::{Complex, Executor, MatrixView, MemBuffer, MemStack, One, StackReq, Zero};

const DD_EPS_F64: f64 = 2.465_190_328_815_662e-32;
const DD_EQUIL_EXP_LIMIT: i32 = 480;

#[inline]
fn dd_unbiased_exponent(x: DoubleDouble) -> Option<i32> {
    let lead = x.rounded().abs();

    if !lead.is_finite() || lead == 0.0 {
        return None;
    }

    let bits = lead.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;

    if biased > 0 {
        Some(biased - 1023)
    } else {
        let lifted = lead * DoubleDouble::ONE.shifted(100).rounded();
        let lifted_biased = ((lifted.to_bits() >> 52) & 0x7ff) as i32;

        Some(lifted_biased - 1023 - 100)
    }
}

struct DdEquilibratedSystem {
    lu: DdLu,
    a_eq: Mat<DoubleDouble>,
    row_exp: Vec<i32>,
    col_exp: Vec<i32>,
}

/// Power-of-2 damped Ruiz equilibration in `DoubleDouble` (zero mantissa rounding error!) paired
/// with [`DdLu`] factorization and `~105`-bit singularity screening.
fn factor_dd_equilibrated(
    mut a_eq: Mat<DoubleDouble>,
    pivot_mod: usize,
    exec: Executor<'_>,
) -> Result<DdEquilibratedSystem, SolveError> {
    exec.check_cancelled()?;
    let m = a_eq.nrows();

    // Detect structurally zero rows or columns upfront.
    for i in 0..m {
        let mut rmax = DoubleDouble::ZERO;

        for j in 0..m {
            let v = a_eq[(i, j)].abs();

            if v > rmax {
                rmax = v;
            }
        }

        if rmax.is_zero() {
            return Err(SolveError::singular(i % pivot_mod));
        }
    }

    for j in 0..m {
        let mut cmax = DoubleDouble::ZERO;

        for i in 0..m {
            let v = a_eq[(i, j)].abs();

            if v > cmax {
                cmax = v;
            }
        }

        if cmax.is_zero() {
            return Err(SolveError::singular(j % pivot_mod));
        }
    }

    let mut row_exp = vec![0_i32; m];
    let mut col_exp = vec![0_i32; m];

    // 4 damped power-of-2 Ruiz passes + 1 full-exponent polish pass (all shifts are bit-exact).
    for sweep in 0..5 {
        let mut changed = false;
        let damped = sweep < 4;

        for (i, r_exp) in row_exp.iter_mut().enumerate() {
            let mut rmax = DoubleDouble::ZERO;

            for j in 0..m {
                let v = a_eq[(i, j)].abs();

                if v > rmax {
                    rmax = v;
                }
            }

            if let Some(e) = dd_unbiased_exponent(rmax) {
                let step = if damped { e / 2 } else { e };
                let clamped =
                    (*r_exp + step).clamp(-DD_EQUIL_EXP_LIMIT, DD_EQUIL_EXP_LIMIT) - *r_exp;

                if clamped != 0 {
                    changed = true;
                    *r_exp += clamped;

                    for j in 0..m {
                        a_eq[(i, j)] = a_eq[(i, j)].shifted(-clamped);
                    }
                }
            }
        }

        for (j, c_exp) in col_exp.iter_mut().enumerate() {
            let mut cmax = DoubleDouble::ZERO;

            for i in 0..m {
                let v = a_eq[(i, j)].abs();

                if v > cmax {
                    cmax = v;
                }
            }

            if let Some(e) = dd_unbiased_exponent(cmax) {
                let step = if damped { e / 2 } else { e };
                let clamped =
                    (*c_exp + step).clamp(-DD_EQUIL_EXP_LIMIT, DD_EQUIL_EXP_LIMIT) - *c_exp;

                if clamped != 0 {
                    changed = true;
                    *c_exp += clamped;

                    for i in 0..m {
                        a_eq[(i, j)] = a_eq[(i, j)].shifted(-clamped);
                    }
                }
            }
        }

        if damped && !changed {
            break;
        }
    }

    exec.check_cancelled()?;
    let lu = DdLu::factor(a_eq.view()).map_err(|err| err.map_pivot(|p| p % pivot_mod))?;

    // Reject matrices that remain numerically rank-deficient even at ~105-bit precision.
    let factors = lu.factors();
    let mut u_max = 0.0_f64;

    for k in 0..m {
        let diag = factors[(k, k)].abs().rounded();

        if !diag.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if diag > u_max {
            u_max = diag;
        }
    }

    let dd_sing_tol = (m.max(1) as f64) * 64.0 * DD_EPS_F64 * u_max.max(1.0);

    for k in 0..m {
        let diag = factors[(k, k)].abs().rounded();

        if diag <= dd_sing_tol {
            return Err(SolveError::singular(k % pivot_mod));
        }
    }

    Ok(DdEquilibratedSystem {
        lu,
        a_eq,
        row_exp,
        col_exp,
    })
}

/// Solve `A_orig X = B_orig` in `DoubleDouble` using `sys` with 1 `DoubleDouble` iterative
/// refinement step per column, returning `(X_dd, worst_dd_berr)`.
fn solve_dd_equilibrated(
    sys: &DdEquilibratedSystem,
    b_orig: MatrixView<'_, DoubleDouble>,
    exec: Executor<'_>,
) -> Result<(Mat<DoubleDouble>, f64), SolveError> {
    let m = sys.lu.nrows();
    let nrhs = b_orig.ncols();
    let mut x_out = Mat::try_from_fn(m, nrhs, |_, _| DoubleDouble::ZERO)?;

    if nrhs == 0 {
        return Ok((x_out, 0.0));
    }

    let mut b_eq = vec![DoubleDouble::ZERO; m];
    let mut r_eq = vec![DoubleDouble::ZERO; m];
    let mut worst_dd_berr = 0.0_f64;

    for col in 0..nrhs {
        exec.check_cancelled()?;

        // Normalize column scale by exact power of two so extreme RHS magnitudes never underflow.
        let mut col_max = DoubleDouble::ZERO;

        for i in 0..m {
            let scaled = b_orig[(i, col)].shifted(-sys.row_exp[i]).abs();

            if scaled > col_max {
                col_max = scaled;
            }
        }

        let rhs_exp = dd_unbiased_exponent(col_max).unwrap_or(0);

        for i in 0..m {
            b_eq[i] = b_orig[(i, col)].shifted(-sys.row_exp[i] - rhs_exp);
        }

        let mut y = sys.lu.solve_vec(&b_eq)?;

        // One ~105-bit DoubleDouble iterative refinement step so residual reaches < 1e-31.
        for i in 0..m {
            let mut acc = b_eq[i];

            for (j, &yj) in y.iter().enumerate() {
                acc -= sys.a_eq[(i, j)] * yj;
            }

            r_eq[i] = acc;
        }

        if let Ok(dy) = sys.lu.solve_vec(&r_eq) {
            let mut refined_ok = true;

            for i in 0..m {
                let cand = y[i] + dy[i];

                if !cand.rounded().is_finite() || !cand.lo().is_finite() {
                    refined_ok = false;
                    break;
                }
            }

            if refined_ok {
                for i in 0..m {
                    y[i] += dy[i];
                }
            }
        }

        // Measure equilibrated DoubleDouble componentwise backward error.
        let mut col_dd_berr = 0.0_f64;

        for i in 0..m {
            let mut res = b_eq[i];
            let mut mag = b_eq[i].abs();

            for (j, &yj) in y.iter().enumerate() {
                let aij = sys.a_eq[(i, j)];
                res -= aij * yj;
                mag += aij.abs() * yj.abs();
            }

            let r_abs = res.abs().rounded();
            let m_abs = mag.rounded();

            if r_abs > 0.0 && m_abs > 0.0 {
                let ratio = r_abs / m_abs;

                if ratio > col_dd_berr {
                    col_dd_berr = ratio;
                }
            }
        }

        worst_dd_berr = worst_dd_berr.max(col_dd_berr);

        for i in 0..m {
            let unscaled = y[i].shifted(rhs_exp - sys.col_exp[i]);

            if !unscaled.rounded().is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x_out[(i, col)] = unscaled;
        }
    }

    Ok((x_out, worst_dd_berr))
}

fn dd_apply_solve_vec(
    sys: &DdEquilibratedSystem,
    trans: ConjTrans,
    rhs_dd: &[DoubleDouble],
) -> Result<Vec<DoubleDouble>, SolveError> {
    let m = sys.lu.nrows();
    let (in_exp, out_exp) = match trans {
        ConjTrans::NoTrans => (&sys.row_exp, &sys.col_exp),
        ConjTrans::Trans | ConjTrans::ConjTrans => (&sys.col_exp, &sys.row_exp),
    };

    let mut scaled_rhs = vec![DoubleDouble::ZERO; m];

    for i in 0..m {
        scaled_rhs[i] = rhs_dd[i].shifted(-in_exp[i]);
    }

    let mut sol_dd = match trans {
        ConjTrans::NoTrans => sys.lu.solve_vec(&scaled_rhs)?,
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let rhs_mat = Mat::try_from_fn(m, 1, |i, _| scaled_rhs[i])?;
            let sol_mat = sys.lu.solve_trans(rhs_mat.view())?;
            (0..m).map(|i| sol_mat[(i, 0)]).collect()
        }
    };

    for i in 0..m {
        sol_dd[i] = sol_dd[i].shifted(-out_exp[i]);
    }

    Ok(sol_dd)
}

fn estimate_dd_rcond_1_real(sys: &DdEquilibratedSystem, norm_1: f64) -> Result<f64, SolveError> {
    let n = sys.lu.nrows();
    let mut buf = MemBuffer::new(rcond_estimate_scratch_req::<f64>(n, StackReq::EMPTY));
    let stack = MemStack::new(&mut buf);

    estimate_rcond_1_with::<f64, _>(n, norm_1, stack, |trans, mut v, _| {
        let rhs_dd: Vec<DoubleDouble> = (0..n).map(|i| DoubleDouble::from(v[i])).collect();
        let sol_dd = dd_apply_solve_vec(sys, trans, &rhs_dd)?;

        for i in 0..n {
            v[i] = sol_dd[i].rounded();
        }

        Ok(())
    })
}

fn estimate_dd_rcond_1_complex(
    sys: &DdEquilibratedSystem,
    n: usize,
    norm_1: f64,
) -> Result<f64, SolveError> {
    let mut buf = MemBuffer::new(rcond_estimate_scratch_req::<Complex<f64>>(
        n,
        StackReq::EMPTY,
    ));
    let stack = MemStack::new(&mut buf);

    estimate_rcond_1_with::<Complex<f64>, _>(n, norm_1, stack, |trans, mut v, _| {
        let mut rhs_dd = vec![DoubleDouble::ZERO; 2 * n];

        for i in 0..n {
            rhs_dd[i] = DoubleDouble::from(v[i].re);
            rhs_dd[n + i] = DoubleDouble::from(v[i].im);
        }

        // The transpose of the 2n x 2n real block [[A_r, -A_i], [A_i, A_r]] is
        // [[A_r^T, A_i^T], [-A_i^T, A_r^T]], which is the exact real block form of A^H.
        let sol_dd = dd_apply_solve_vec(sys, trans, &rhs_dd)?;

        for i in 0..n {
            v[i] = Complex::from_cartesian(sol_dd[i].rounded(), sol_dd[n + i].rounded());
        }

        Ok(())
    })
}

fn worst_f64_backward_error<T: AdaptiveScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
) -> Result<f64, SolveError> {
    let mut worst = 0.0_f64;

    for col in 0..rhs.ncols() {
        let berr = componentwise_backward_error(a, rhs.column(col)?, x.column(col)?)?;

        if berr > worst {
            worst = berr;
        }
    }

    Ok(worst)
}

pub(super) fn solve_stage3_dd_real(
    a: MatrixView<'_, f64>,
    rhs: MatrixView<'_, f64>,
    norm_1: f64,
    known_rcond_1: Option<f64>,
    escalations: usize,
    exec: Executor<'_>,
) -> Result<(Mat<f64>, AdaptiveReport), SolveError> {
    let n = a.nrows();
    let nrhs = rhs.ncols();

    let a_dd = Mat::try_from_fn(n, n, |i, j| DoubleDouble::from(a[(i, j)]))?;
    let sys = factor_dd_equilibrated(a_dd, n, exec)?;

    let b_dd = Mat::try_from_fn(n, nrhs, |i, c| DoubleDouble::from(rhs[(i, c)]))?;
    let (x_dd, dd_berr) = solve_dd_equilibrated(&sys, b_dd.view(), exec)?;

    let mut x = Mat::<f64>::try_zeros(n, nrhs)?;

    for c in 0..nrhs {
        for i in 0..n {
            let v = x_dd[(i, c)].rounded();

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x[(i, c)] = v;
        }
    }

    let rcond_1 = match known_rcond_1 {
        Some(rc) if rc > 0.0 && rc.is_finite() => rc,
        _ => estimate_dd_rcond_1_real(&sys, norm_1)?,
    };
    let cond_est = cond_from_rcond(rcond_1);
    let backward_error = worst_f64_backward_error(a, rhs, x.view())?;
    let estimated_forward_error = if nrhs == 0 {
        0.0
    } else {
        cond_est * dd_berr.max(DD_RESIDUAL_UNIT)
    };

    Ok((
        x,
        AdaptiveReport {
            mode: AdaptiveMode::DoubleDoubleLu,
            estimated_cond_1: cond_est,
            rcond_1,
            backward_error,
            estimated_forward_error,
            escalations,
            refinement_iterations: nrhs,
        },
    ))
}

pub(super) fn solve_stage3_dd_complex(
    a: MatrixView<'_, Complex<f64>>,
    rhs: MatrixView<'_, Complex<f64>>,
    norm_1: f64,
    known_rcond_1: Option<f64>,
    escalations: usize,
    exec: Executor<'_>,
) -> Result<(Mat<Complex<f64>>, AdaptiveReport), SolveError> {
    let n = a.nrows();
    let nrhs = rhs.ncols();
    let m = n
        .checked_mul(2)
        .ok_or(gemmstone_core::ShapeError::DimensionOverflow { rows: n, cols: 2 })?;

    // Build exact equivalent 2n x 2n real block system:
    //   [ A_r  -A_i ] [ x_r ] = [ b_r ]
    //   [ A_i   A_r ] [ x_i ]   [ b_i ]
    let a_block = Mat::try_from_fn(m, m, |r, c| {
        let i = if r < n { r } else { r - n };
        let j = if c < n { c } else { c - n };
        let entry = a[(i, j)];

        match (r < n, c < n) {
            (true, true) | (false, false) => DoubleDouble::from(entry.re),
            (true, false) => DoubleDouble::from(-entry.im),
            (false, true) => DoubleDouble::from(entry.im),
        }
    })?;

    let sys = factor_dd_equilibrated(a_block, n, exec)?;

    let b_block = Mat::try_from_fn(m, nrhs, |r, col| {
        if r < n {
            DoubleDouble::from(rhs[(r, col)].re)
        } else {
            DoubleDouble::from(rhs[(r - n, col)].im)
        }
    })?;

    let (x_block, dd_berr) = solve_dd_equilibrated(&sys, b_block.view(), exec)?;
    let mut x = Mat::<Complex<f64>>::try_zeros(n, nrhs)?;

    for col in 0..nrhs {
        for i in 0..n {
            let re = x_block[(i, col)].rounded();
            let im = x_block[(n + i, col)].rounded();

            if !re.is_finite() || !im.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x[(i, col)] = Complex::from_cartesian(re, im);
        }
    }

    let rcond_1 = match known_rcond_1 {
        Some(rc) if rc > 0.0 && rc.is_finite() => rc,
        _ => estimate_dd_rcond_1_complex(&sys, n, norm_1)?,
    };
    let cond_est = cond_from_rcond(rcond_1);
    let backward_error = worst_f64_backward_error(a, rhs, x.view())?;
    let estimated_forward_error = if nrhs == 0 {
        0.0
    } else {
        cond_est * dd_berr.max(DD_RESIDUAL_UNIT)
    };

    Ok((
        x,
        AdaptiveReport {
            mode: AdaptiveMode::DoubleDoubleLu,
            estimated_cond_1: cond_est,
            rcond_1,
            backward_error,
            estimated_forward_error,
            escalations,
            refinement_iterations: nrhs,
        },
    ))
}
