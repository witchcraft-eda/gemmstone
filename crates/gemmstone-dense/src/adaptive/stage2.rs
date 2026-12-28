use super::{
    AdaptiveMode, AdaptiveOptions, AdaptiveReport, AdaptiveScalar, DD_RESIDUAL_UNIT,
    cond_from_rcond,
};
use crate::error::{ConjTrans, SolveError};
use crate::lu::{Lu, LuOptions};
use crate::mat::Mat;
use crate::refine::{componentwise_backward_error, compute_residual_scaled_trans};
use alloc::vec;
use gemmstone_core::{Executor, MatrixView, MatrixViewMut, NumericError, VectorView};

/// Stage 2: Equilibrated `FP64` [`Lu`] + exact Hager–Higham `rcond_1` + compensated
/// `ProductAccumulator` iterative refinement, with silent escalation to Stage 3 (`DoubleDoubleLu`).
pub(super) fn run_stage2_fp64<T: AdaptiveScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    norm_1: f64,
    target_berr: f64,
    opts: AdaptiveOptions,
    exec: Executor<'_>,
    mut escalations: usize,
) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
    exec.check_cancelled()?;

    let n = a.nrows();
    let nrhs = rhs.ncols();

    #[cfg(feature = "double-double")]
    let can_dd_escalate = opts.allow_double_double_escalation;
    #[cfg(not(feature = "double-double"))]
    let can_dd_escalate = false;

    let mut scratch = crate::owned::scratch();
    let lu = match Lu::<T>::factor_with_scratch(
        a,
        LuOptions::default().equilibrate(true),
        exec,
        &mut scratch,
    ) {
        Ok(lu) => lu,
        Err(
            err @ (SolveError::Numeric(NumericError::Singular { .. })
            | SolveError::Numeric(NumericError::OutOfRange)),
        ) => {
            if can_dd_escalate {
                escalations += 1;
                return escalate_to_stage3(a, rhs, norm_1, None, escalations, exec);
            }

            return Err(err);
        }
        Err(err) => return Err(err),
    };

    let rcond_1 = lu.estimate_rcond_1(norm_1, exec, &mut scratch)?;
    let cond_est = cond_from_rcond(rcond_1);

    if nrhs == 0 {
        if cond_est > opts.fp64_max_cond && can_dd_escalate {
            escalations += 1;
            return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
        }

        let x = Mat::<T>::try_zeros(n, 0)?;

        return Ok((
            x,
            AdaptiveReport {
                mode: AdaptiveMode::Fp64Lu,
                estimated_cond_1: cond_est,
                rcond_1,
                backward_error: 0.0,
                estimated_forward_error: 0.0,
                escalations,
                refinement_iterations: 0,
            },
        ));
    }

    if cond_est > opts.fp64_max_cond && can_dd_escalate {
        escalations += 1;
        return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
    }

    let mut x = Mat::<T>::try_from_view(rhs)?;

    match lu.solve_in_place(x.view_mut(), ConjTrans::NoTrans, exec, &mut scratch) {
        Ok(()) => {}
        Err(err @ SolveError::Numeric(NumericError::OutOfRange)) => {
            if can_dd_escalate {
                escalations += 1;
                return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
            }

            return Err(err);
        }
        Err(err) => return Err(err),
    }

    let mut res_buf = vec![T::ZERO; n];
    let mut cand_buf = vec![T::ZERO; n];
    let mut worst_berr = 0.0_f64;
    let mut worst_est_fwd = 0.0_f64;
    let mut total_ir_iters = 0usize;
    let mut all_certified = true;

    let lu_contraction_ok = cond_est.is_finite() && cond_est * f64::EPSILON < 0.1;

    for col in 0..nrhs {
        exec.check_cancelled()?;

        let b_col = rhs.column(col)?;
        let mut x_col = x.column_mut(col)?;

        let mut berr = match componentwise_backward_error(a, b_col, x_col.as_view()) {
            Ok(val) => val,
            Err(SolveError::Numeric(NumericError::Inaccurate | NumericError::OutOfRange)) => {
                f64::INFINITY
            }
            Err(err) => return Err(err),
        };

        let mut est_fwd = cond_est * berr;
        let mut col_ir_iters = 0usize;
        let mut certified_fwd: Option<f64> = None;

        if (!berr.is_finite() || berr > target_berr || est_fwd > opts.target_forward_error)
            && opts.max_fp64_ir_steps > 0
        {
            let mut prev_rel_dx: Option<f64> = None;

            for step in 1..=opts.max_fp64_ir_steps {
                exec.check_cancelled()?;

                match compute_residual_scaled_trans(
                    a,
                    ConjTrans::NoTrans,
                    b_col,
                    x_col.as_view(),
                    &mut res_buf,
                ) {
                    Ok(()) => {}
                    Err(SolveError::Numeric(NumericError::OutOfRange)) => break,
                    Err(err) => return Err(err),
                }

                {
                    let res_mat = MatrixViewMut::from_row_major(&mut res_buf, n, 1)?;

                    match lu.solve_in_place(res_mat, ConjTrans::NoTrans, exec, &mut scratch) {
                        Ok(()) => {}
                        Err(SolveError::Numeric(NumericError::OutOfRange)) => break,
                        Err(err) => return Err(err),
                    }
                }

                let mut dx_norm = 0.0_f64;
                let mut x_norm = 0.0_f64;
                let mut cand_finite = true;

                for i in 0..n {
                    let d = res_buf[i];
                    let updated = x_col[i] + d;

                    if !d.is_finite() || !updated.is_finite() {
                        cand_finite = false;
                        break;
                    }

                    dx_norm = dx_norm.max(d.abs());
                    x_norm = x_norm.max(updated.abs());
                    cand_buf[i] = updated;
                }

                if !cand_finite {
                    break;
                }

                let rel_dx = if x_norm == 0.0 {
                    dx_norm
                } else {
                    dx_norm / x_norm
                };

                let cand_berr =
                    match componentwise_backward_error(a, b_col, VectorView::from_slice(&cand_buf))
                    {
                        Ok(val) => val,
                        Err(SolveError::Numeric(
                            NumericError::Inaccurate | NumericError::OutOfRange,
                        )) => break,
                        Err(err) => return Err(err),
                    };

                let step_contracting = prev_rel_dx.is_some_and(|prev| rel_dx <= 0.5 * prev);
                let accept = cand_berr < berr
                    || (cand_berr <= target_berr
                        && (step == 1 || step_contracting || rel_dx <= 4.0 * f64::EPSILON));

                if !accept {
                    break;
                }

                for i in 0..n {
                    x_col[i] = cand_buf[i];
                }

                berr = cand_berr;
                col_ir_iters = step;
                est_fwd = cond_est * berr;

                if lu_contraction_ok && berr <= target_berr {
                    let residual_floor = cond_est * DD_RESIDUAL_UNIT;

                    if rel_dx <= 4.0 * f64::EPSILON {
                        let factor = 1.0 - (cond_est * f64::EPSILON).min(0.5);
                        let bound = (rel_dx / factor).max(residual_floor);
                        certified_fwd = Some(bound);
                        break;
                    }

                    if let Some(prev) = prev_rel_dx {
                        let rho = rel_dx / prev.max(f64::MIN_POSITIVE);

                        if rho < 0.5 {
                            let rem = (rel_dx * (rho / (1.0 - rho)))
                                .max(f64::EPSILON)
                                .max(residual_floor);

                            if rem <= opts.target_forward_error
                                && rel_dx <= opts.target_forward_error
                            {
                                certified_fwd = Some(rem);
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }

                prev_rel_dx = Some(rel_dx);
            }
        }

        if let Some(cert) = certified_fwd {
            est_fwd = est_fwd.min(cert);
        }

        total_ir_iters += col_ir_iters;

        if berr > worst_berr {
            worst_berr = berr;
        }

        if est_fwd > worst_est_fwd {
            worst_est_fwd = est_fwd;
        }

        if !berr.is_finite()
            || berr > target_berr
            || !est_fwd.is_finite()
            || est_fwd > opts.target_forward_error
        {
            all_certified = false;

            if can_dd_escalate {
                break;
            }
        }
    }

    if !all_certified && can_dd_escalate {
        escalations += 1;
        return escalate_to_stage3(a, rhs, norm_1, Some(rcond_1), escalations, exec);
    }

    if !worst_berr.is_finite() || worst_berr > target_berr {
        return Err(SolveError::Inaccurate);
    }

    let mode = if total_ir_iters > 0 {
        AdaptiveMode::Fp64Refined
    } else {
        AdaptiveMode::Fp64Lu
    };

    Ok((
        x,
        AdaptiveReport {
            mode,
            estimated_cond_1: cond_est,
            rcond_1,
            backward_error: worst_berr,
            estimated_forward_error: worst_est_fwd,
            escalations,
            refinement_iterations: total_ir_iters,
        },
    ))
}

#[cfg(feature = "double-double")]
fn escalate_to_stage3<T: AdaptiveScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    norm_1: f64,
    known_rcond_1: Option<f64>,
    escalations: usize,
    exec: Executor<'_>,
) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
    T::solve_stage3_double_double(a, rhs, norm_1, known_rcond_1, escalations, exec)
}

#[cfg(not(feature = "double-double"))]
fn escalate_to_stage3<T: AdaptiveScalar>(
    _a: MatrixView<'_, T>,
    _rhs: MatrixView<'_, T>,
    _norm_1: f64,
    _known_rcond_1: Option<f64>,
    _escalations: usize,
    _exec: Executor<'_>,
) -> Result<(Mat<T>, AdaptiveReport), SolveError> {
    Err(SolveError::Inaccurate)
}
