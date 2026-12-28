use super::{AdaptiveMode, AdaptiveOptions, AdaptiveReport, DD_RESIDUAL_UNIT, cond_from_rcond};
use crate::equilibrate::{Equilibration, RUIZ_MAX_SWEEPS};
use crate::error::{ConjTrans, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use crate::mixed_lu::{
    MixedFactorPrecision, MixedPrecisionScalar, accumulate_scaled_solution,
    apply_equilibrated_matvec, compute_equilibrated_residual_fp64, demote_scaled_lowprec,
    equilibration_gemv_safe, factor_lowprec_lu_blocked, lowprec_lu_factor_scratch_req,
};
use crate::refine::componentwise_backward_error;
use alloc::vec;
use gemmstone_core::{
    Arithmetic, Executor, KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MemBuffer, MemStack,
    NumericError, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_krylov::cycle::FlexibleArnoldiCycle;

const FP16_MAX: f64 = 65_504.0;
const FP16_SAFE_THETA_MAX: f64 = 0.1 * FP16_MAX;
const STAGE1_RUIZ_SWEEPS: usize = 5;
const STAGE1_MAX_IR_STEPS: usize = 4;
const STAGE1_FP32_FGMRES_STEPS: usize = 8;
const STAGE1_LOWPREC_FGMRES_STEPS: usize = 32;

#[derive(Clone, Copy)]
struct PrecondCtx<'e> {
    trans: ConjTrans,
    exec: Executor<'e>,
}

#[derive(Clone, Copy, Debug)]
struct GmresIrTargets {
    target_berr: f64,
    cond_est: f64,
    target_fwd: f64,
}

fn adaptive_mode_for_lowprec(precision: MixedFactorPrecision) -> AdaptiveMode {
    match precision {
        MixedFactorPrecision::Fp16 => AdaptiveMode::Fp16GmresIr,
        MixedFactorPrecision::Bf16 => AdaptiveMode::Bf16GmresIr,
        MixedFactorPrecision::Fp32 => AdaptiveMode::Fp32GmresIr,
    }
}

struct LowPrecFactor<'a, T: MixedPrecisionScalar> {
    precision: MixedFactorPrecision,
    factor_scale: f64,
    equilibration: &'a Equilibration<f64>,
    lu32: Lu<T::Inner>,
}

impl<'a, T: MixedPrecisionScalar> LowPrecFactor<'a, T> {
    fn factor_from_equilibrated(
        work64: MatrixView<'_, T>,
        equilibration: &'a Equilibration<f64>,
        had_eq_underflow: bool,
        precision: MixedFactorPrecision,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let n = work64.nrows();
        let mut lu32 = Lu::<T::Inner>::empty();

        match precision {
            MixedFactorPrecision::Fp32 => {
                let mut a32 = Mat::<T::Inner>::try_zeros(n, n)?;
                let mut row_nz = vec![false; n];
                let mut col_nz = vec![false; n];
                let mut had_underflow = had_eq_underflow;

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

                let mut buf = MemBuffer::new(Lu::<T::Inner>::factor_scratch_req(n, exec));
                let stack = MemStack::new(&mut buf);

                match lu32.factor_with_pivot_tol_into(a32.view(), false, Some(0.0), exec, stack) {
                    Ok(()) => Ok(Self {
                        precision,
                        factor_scale: 1.0,
                        equilibration,
                        lu32,
                    }),
                    Err(SolveError::Numeric(NumericError::Singular { .. })) if had_underflow => {
                        Err(SolveError::OutOfRange)
                    }
                    Err(err) => Err(err),
                }
            }
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => {
                let format = precision.lowprec_format().expect("lowprec format");
                let mut max_abs = 0.0_f64;

                for i in 0..n {
                    for j in 0..n {
                        let av = work64[(i, j)].abs();

                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }

                if max_abs == 0.0 {
                    return Err(SolveError::singular(0));
                }

                let theta_candidates: &[f64] = match precision {
                    MixedFactorPrecision::Fp16 => &[FP16_SAFE_THETA_MAX, 64.0, 1.0],
                    MixedFactorPrecision::Bf16 => &[1.0],
                    MixedFactorPrecision::Fp32 => unreachable!(),
                };

                let mut buf = MemBuffer::new(lowprec_lu_factor_scratch_req::<T>(n, exec));
                let mut last_err = SolveError::OutOfRange;

                for &theta_max in theta_candidates {
                    let scale = theta_max / max_abs;

                    if !scale.is_finite() || scale == 0.0 {
                        last_err = SolveError::OutOfRange;
                        continue;
                    }

                    let stack = MemStack::new(&mut buf);
                    let attempt = lu32.factor_custom_into(n, |mut factors, row_perm| {
                        for j in 0..n {
                            for i in 0..n {
                                factors[(i, j)] =
                                    demote_scaled_lowprec(work64[(i, j)], scale, format)?;
                            }
                        }

                        factor_lowprec_lu_blocked::<T>(format, factors, row_perm, exec, stack)
                    });

                    match attempt {
                        Ok(()) => {
                            return Ok(Self {
                                precision,
                                factor_scale: scale,
                                equilibration,
                                lu32,
                            });
                        }
                        Err(SolveError::Numeric(NumericError::OutOfRange)) => {
                            last_err = SolveError::OutOfRange;
                        }
                        Err(err) => return Err(err),
                    }
                }

                Err(last_err)
            }
        }
    }

    fn apply_precond_equilibrated(
        &self,
        ctx: PrecondCtx<'_>,
        r_eq: &[T],
        z_out: &mut [T],
        work32: &mut [T::Inner],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (_, out_scales) = self.equilibration.scales_for(ctx.trans);
        let mut r_eq_scale = 0.0_f64;

        for &ri in r_eq {
            if !ri.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let a = ri.abs();

            if a > r_eq_scale {
                r_eq_scale = a;
            }
        }

        if !r_eq_scale.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        z_out.fill(T::ZERO);

        while r_eq_scale > 0.0 {
            let min = r_eq_scale * f64::from(f32::MIN_POSITIVE);
            let scale_t = T::from_real(r_eq_scale);
            let mut next_scale = 0.0_f64;

            for (slot, &ri) in work32.iter_mut().zip(r_eq) {
                let magnitude = ri.abs();
                *slot = if magnitude > r_eq_scale {
                    T::Inner::ZERO
                } else if magnitude < min {
                    next_scale = next_scale.max(magnitude);
                    T::Inner::ZERO
                } else {
                    KernelScalar::div_fast(ri, scale_t).demote()
                };
            }

            self.lu32.solve_vec_in_place(
                VectorViewMut::from_slice(work32),
                ctx.trans,
                ctx.exec,
                &mut *stack,
            )?;
            accumulate_scaled_solution(out_scales, work32, r_eq_scale, self.factor_scale, z_out)?;
            r_eq_scale = next_scale;
        }

        Ok(())
    }

    /// Cheap `O(n)` exact lower bound on `κ₂(U)`: `max_i |U_ii| / min_i |U_ii| <= κ₂(U)`.
    ///
    /// Because `U` is upper triangular, `||U||₂ >= max_i |U_ii|` and
    /// `||U⁻¹||₂ >= max_i |1 / U_ii| = 1 / min_i |U_ii|`. When this lower bound already exceeds
    /// `4.0 * max_cond` (or hits zero / non-finite), the Stage 1 low-precision factor is
    /// manifestly beyond the stage's condition budget and we can skip the `O(n²)` Hager–Higham
    /// `rcond_1` triangular-solve loop.
    fn u_diag_cond_lower_bound(&self) -> f64 {
        let n = self.lu32.nrows();

        if n == 0 {
            return 1.0;
        }

        let factors = self.lu32.factors();
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;

        for i in 0..n {
            let d = f64::from(factors[(i, i)].abs());

            if !d.is_finite() {
                return f64::INFINITY;
            }

            if d < min_diag {
                min_diag = d;
            }

            if d > max_diag {
                max_diag = d;
            }
        }

        if min_diag <= 0.0 {
            f64::INFINITY
        } else {
            max_diag / min_diag
        }
    }

    /// Estimate the 1-norm reciprocal condition number of the original matrix `A` in `O(n^2)`
    /// via Hager–Higham [`crate::rcond::estimate_rcond_1_with`] using this low-precision factor.
    fn estimate_rcond_1(&self, norm_1: f64, exec: Executor<'_>) -> Result<f64, SolveError> {
        let n = self.lu32.nrows();
        let solve_inner_req = Lu::<T::Inner>::solve_scratch_req_for(n, 1, exec);
        let op_req = StackReq::new_aligned::<T>(n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN))
            .and(StackReq::new_aligned::<T::Inner>(n, LANE_ALIGN))
            .and(solve_inner_req);
        let total_req = crate::rcond::rcond_estimate_scratch_req::<T>(n, op_req);
        let mut buf = MemBuffer::new(total_req);
        let stack = MemStack::new(&mut buf);

        crate::rcond::estimate_rcond_1_with::<T, _>(n, norm_1, stack, |trans, mut v, sub_stack| {
            let (in_scales, _) = self.equilibration.scales_for(trans);
            let (mut r_eq, sub_stack) =
                sub_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut z_out, sub_stack) =
                sub_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let (mut work32, sub_stack) =
                sub_stack.make_aligned_with::<T::Inner>(n, LANE_ALIGN, |_| T::Inner::ZERO);

            for i in 0..n {
                let vi = v[i];
                let scaled = if vi == T::ZERO {
                    T::ZERO
                } else {
                    KernelScalar::div_fast(vi, T::from_real(in_scales[i]))
                };

                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                r_eq[i] = scaled;
            }

            let ctx = PrecondCtx { trans, exec };
            self.apply_precond_equilibrated(ctx, &r_eq, &mut z_out, &mut work32, sub_stack)?;

            for i in 0..n {
                v[i] = z_out[i];
            }

            Ok(())
        })
    }

    fn solve_col_gmres_ir(
        &self,
        original: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        targets: GmresIrTargets,
        exec: Executor<'_>,
    ) -> Result<(f64, f64, usize), SolveError> {
        let GmresIrTargets {
            target_berr,
            cond_est,
            target_fwd,
        } = targets;
        let precond_ctx = PrecondCtx {
            trans: ConjTrans::NoTrans,
            exec,
        };
        let n = self.lu32.nrows();
        let max_fgmres_steps = match self.precision {
            MixedFactorPrecision::Fp32 => STAGE1_FP32_FGMRES_STEPS,
            MixedFactorPrecision::Fp16 | MixedFactorPrecision::Bf16 => STAGE1_LOWPREC_FGMRES_STEPS,
        };

        let lu32_solve_req = Lu::<T::Inner>::solve_scratch_req_for(n, 1, exec);
        let v_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let ir_req = v_req
            .and(v_req)
            .and(v_req)
            .and(v_req)
            .and(StackReq::new_aligned::<T::Inner>(n, LANE_ALIGN));
        let fgmres_req = FlexibleArnoldiCycle::<T>::scratch_req(n, max_fgmres_steps);
        let mut buf = MemBuffer::new(ir_req.and(fgmres_req).and(lu32_solve_req));
        let ws_stack = MemStack::new(&mut buf);

        let (mut x, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut r_eq, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut delta, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work32, ws_stack) =
            ws_stack.make_aligned_with::<T::Inner>(n, LANE_ALIGN, |_| T::Inner::ZERO);

        // Aim tightly enough that well-conditioned systems satisfy cond_est * berr <= target_fwd
        // directly without early GMRES termination at a loose backward tolerance.
        let goal_berr = target_berr
            .min(target_fwd / cond_est.max(1.0))
            .max(4.0 * f64::EPSILON)
            .min(target_berr);
        let ir_stop_tol = goal_berr.min(8.0 * f64::EPSILON);

        for i in 0..n {
            let ri = if rhs[i] == T::ZERO {
                T::ZERO
            } else {
                KernelScalar::div_fast(rhs[i], T::from_real(self.equilibration.row_scales[i]))
            };

            if !ri.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            r_eq[i] = ri;
        }

        self.apply_precond_equilibrated(precond_ctx, &r_eq, &mut x, &mut work32, ws_stack)?;

        let mut omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
        let mut ir_iters = 0usize;

        for step in 1..=STAGE1_MAX_IR_STEPS {
            exec.check_cancelled()?;

            if omega <= ir_stop_tol {
                break;
            }

            let prev_r_eq =
                compute_equilibrated_residual(original, rhs, &x, self.equilibration, &mut r_eq)?;
            self.apply_precond_equilibrated(precond_ctx, &r_eq, &mut delta, &mut work32, ws_stack)?;

            for j in 0..n {
                cand[j] = x[j] + delta[j];
            }

            let cand_omega =
                componentwise_backward_error(original, rhs, VectorView::from_slice(&cand))?;

            if cand_omega < omega {
                let improved_ratio = cand_omega / omega.max(f64::MIN_POSITIVE);
                x.copy_from_slice(&cand);
                omega = cand_omega;
                ir_iters = step;

                if omega <= ir_stop_tol {
                    break;
                }

                if improved_ratio > 0.5 {
                    let next_r_eq = compute_equilibrated_residual(
                        original,
                        rhs,
                        &x,
                        self.equilibration,
                        &mut r_eq,
                    )?;

                    if !(next_r_eq.is_finite() && next_r_eq < 0.1 * prev_r_eq) {
                        break;
                    }
                }
            } else if cand_omega == omega {
                let next_r_eq = compute_equilibrated_residual(
                    original,
                    rhs,
                    &cand,
                    self.equilibration,
                    &mut r_eq,
                )?;

                if next_r_eq.is_finite() && next_r_eq < 0.1 * prev_r_eq {
                    x.copy_from_slice(&cand);
                    ir_iters = step;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        let mut fgmres_iters = 0usize;
        let gemv_scales_safe = equilibration_gemv_safe(self.equilibration);

        if omega > goal_berr && max_fgmres_steps > 0 {
            if !omega.is_finite() || omega > 1.0 {
                x.fill(T::ZERO);
                omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
            }

            while fgmres_iters < max_fgmres_steps && omega > goal_berr {
                let remaining = max_fgmres_steps - fgmres_iters;
                let prev_omega = omega;
                compute_equilibrated_residual(original, rhs, &x, self.equilibration, &mut r_eq)?;

                let mut cycle_steps = 0usize;

                FlexibleArnoldiCycle::with(
                    n,
                    remaining,
                    &r_eq,
                    ws_stack,
                    |cycle_opt, sub_stack| -> Result<(), SolveError> {
                        let Some(cycle) = cycle_opt else {
                            return Ok(());
                        };
                        let beta = cycle.beta();
                        let mut converged_cand_omega: Option<f64> = None;

                        loop {
                            exec.check_cancelled()?;

                            let result = cycle.advance(|vj, zj, w| {
                                self.apply_precond_equilibrated(
                                    precond_ctx,
                                    vj,
                                    zj,
                                    &mut work32,
                                    sub_stack,
                                )?;

                                apply_equilibrated_matvec(
                                    original,
                                    self.equilibration,
                                    gemv_scales_safe,
                                    zj,
                                    w,
                                )
                            });

                            let step = match result {
                                Ok(Some(step)) => step,
                                Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
                                Ok(None) | Err(_) => break,
                            };

                            cycle_steps = cycle.steps_done();

                            if step.happy_breakdown {
                                break;
                            }

                            if step.est_residual <= goal_berr * beta * 0.25
                                && cycle.write_candidate(&x, &mut cand).is_ok()
                                && let Ok(co) = componentwise_backward_error(
                                    original,
                                    rhs,
                                    VectorView::from_slice(&cand),
                                )
                                && co <= goal_berr
                            {
                                converged_cand_omega = Some(co);
                                break;
                            }

                            if step.est_residual <= 1.0e-12 * beta {
                                break;
                            }
                        }

                        if let Some(cand_omega) = converged_cand_omega {
                            if cand_omega < omega {
                                x.copy_from_slice(&cand);
                                omega = cand_omega;
                            }
                        } else if cycle.steps_done() > 0
                            && cycle.write_candidate(&x, &mut cand).is_ok()
                            && let Ok(cand_omega) = componentwise_backward_error(
                                original,
                                rhs,
                                VectorView::from_slice(&cand),
                            )
                            && cand_omega < omega
                        {
                            x.copy_from_slice(&cand);
                            omega = cand_omega;
                        }

                        Ok(())
                    },
                )??;

                fgmres_iters += cycle_steps;

                if cycle_steps == 0 || omega <= goal_berr || omega >= 0.5 * prev_omega {
                    break;
                }
            }
        }

        if !omega.is_finite() || omega > target_berr {
            return Err(SolveError::Inaccurate);
        }

        let mut est_fwd = cond_est * omega;
        let prec_contraction = cond_est * self.precision.unit_roundoff();
        let residual_floor = cond_est * DD_RESIDUAL_UNIT;

        // When `cond_est * omega > target_fwd`, polish and certify the forward error using
        // compensated `ProductAccumulator` residuals:
        // - In the stationary contraction regime (`cond_est * u_factor < 0.25`), 1–3 cheap
        //   preconditioned IR solves certify `est_fwd`.
        // - Beyond stationary contraction (notably `BF16` for `64 <= cond_est <= 500`, where
        //   `u_bf16 = 2^-8`), Carson–Higham GMRES-IR still converges reliably; solve the
        //   compensated residual correction via a short right-preconditioned `FlexibleArnoldiCycle`
        //   and certify only if inner GMRES reaches the contraction tolerance.
        if est_fwd > target_fwd && prec_contraction < 0.25 {
            let mut prev_rel_dx: Option<f64> = None;

            for _ in 0..3 {
                exec.check_cancelled()?;
                compute_equilibrated_residual(original, rhs, &x, self.equilibration, &mut r_eq)?;
                self.apply_precond_equilibrated(
                    precond_ctx,
                    &r_eq,
                    &mut delta,
                    &mut work32,
                    ws_stack,
                )?;

                let mut dx_norm = 0.0_f64;
                let mut x_norm = 0.0_f64;
                let mut ok_finite = true;

                for j in 0..n {
                    let updated = x[j] + delta[j];

                    if !delta[j].is_finite() || !updated.is_finite() {
                        ok_finite = false;
                        break;
                    }

                    dx_norm = dx_norm.max(delta[j].abs());
                    x_norm = x_norm.max(updated.abs());
                    cand[j] = updated;
                }

                if !ok_finite {
                    break;
                }

                let rel_dx = if x_norm == 0.0 {
                    dx_norm
                } else {
                    dx_norm / x_norm
                };

                let cand_omega =
                    componentwise_backward_error(original, rhs, VectorView::from_slice(&cand))?;

                if cand_omega > target_berr {
                    break;
                }

                x.copy_from_slice(&cand);
                omega = cand_omega;
                ir_iters += 1;

                if rel_dx <= 4.0 * f64::EPSILON {
                    let bound = (rel_dx / (1.0 - prec_contraction)).max(residual_floor);
                    est_fwd = est_fwd.min(bound);
                    break;
                }

                if let Some(prev) = prev_rel_dx {
                    let rho = rel_dx / prev.max(f64::MIN_POSITIVE);

                    if rho < 0.5 {
                        let bound = (rel_dx * (rho / (1.0 - rho)))
                            .max(f64::EPSILON)
                            .max(residual_floor);

                        if bound <= target_fwd && rel_dx <= target_fwd {
                            est_fwd = est_fwd.min(bound);
                            break;
                        }
                    } else {
                        break;
                    }
                }

                prev_rel_dx = Some(rel_dx);
            }
        } else if est_fwd > target_fwd && max_fgmres_steps > 0 && residual_floor <= target_fwd {
            let gmres_cert_tol = (0.05 / cond_est.max(1.0)).clamp(1.0e-12, 1.0e-3);
            let mut prev_rel_dx: Option<f64> = None;

            for _ in 0..3 {
                exec.check_cancelled()?;

                let max_res = compute_equilibrated_residual(
                    original,
                    rhs,
                    &x,
                    self.equilibration,
                    &mut r_eq,
                )?;

                if max_res == 0.0 {
                    est_fwd = est_fwd.min(residual_floor);
                    break;
                }

                let mut cycle_steps = 0usize;
                let mut last_rel_res = f64::INFINITY;
                let mut reached_tol = false;
                let mut wrote_delta = false;

                FlexibleArnoldiCycle::with(
                    n,
                    max_fgmres_steps,
                    &r_eq,
                    ws_stack,
                    |cycle_opt, sub_stack| -> Result<(), SolveError> {
                        let Some(cycle) = cycle_opt else {
                            return Ok(());
                        };
                        let beta = cycle.beta();

                        loop {
                            exec.check_cancelled()?;

                            let result = cycle.advance(|vj, zj, w| {
                                self.apply_precond_equilibrated(
                                    precond_ctx,
                                    vj,
                                    zj,
                                    &mut work32,
                                    sub_stack,
                                )?;

                                apply_equilibrated_matvec(
                                    original,
                                    self.equilibration,
                                    gemv_scales_safe,
                                    zj,
                                    w,
                                )
                            });

                            let step = match result {
                                Ok(Some(step)) => step,
                                Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
                                Ok(None) | Err(_) => break,
                            };

                            cycle_steps = cycle.steps_done();
                            last_rel_res = if step.happy_breakdown {
                                0.0
                            } else {
                                step.est_residual / beta
                            };

                            if step.happy_breakdown || last_rel_res <= gmres_cert_tol {
                                reached_tol = true;
                                break;
                            }
                        }

                        if reached_tol && cycle.steps_done() > 0 {
                            delta.fill(T::ZERO);

                            if cycle.add_correction(&mut delta).is_ok() {
                                wrote_delta = true;
                            }
                        }

                        Ok(())
                    },
                )??;

                if !reached_tol || !wrote_delta {
                    break;
                }

                let mut dx_norm = 0.0_f64;
                let mut x_norm = 0.0_f64;
                let mut ok_finite = true;

                for j in 0..n {
                    let updated = x[j] + delta[j];

                    if !delta[j].is_finite() || !updated.is_finite() {
                        ok_finite = false;
                        break;
                    }

                    dx_norm = dx_norm.max(delta[j].abs());
                    x_norm = x_norm.max(updated.abs());
                    cand[j] = updated;
                }

                if !ok_finite {
                    break;
                }

                let rel_dx = if x_norm == 0.0 {
                    dx_norm
                } else {
                    dx_norm / x_norm
                };

                let cand_omega =
                    componentwise_backward_error(original, rhs, VectorView::from_slice(&cand))?;

                if cand_omega > target_berr {
                    break;
                }

                x.copy_from_slice(&cand);
                omega = cand_omega;
                fgmres_iters += cycle_steps;

                let eta = (last_rel_res * cond_est).min(0.25);

                if rel_dx <= 4.0 * f64::EPSILON {
                    let bound = (rel_dx / (1.0 - eta)).max(residual_floor);
                    est_fwd = est_fwd.min(bound);
                    break;
                }

                if let Some(prev) = prev_rel_dx {
                    let rho = rel_dx / prev.max(f64::MIN_POSITIVE);

                    if rho < 0.5 {
                        let bound = (rel_dx * (rho / (1.0 - rho)))
                            .max(f64::EPSILON)
                            .max(residual_floor);

                        if bound <= target_fwd && rel_dx <= target_fwd {
                            est_fwd = est_fwd.min(bound);
                            break;
                        }
                    } else {
                        break;
                    }
                }

                prev_rel_dx = Some(rel_dx);
            }
        }

        if !est_fwd.is_finite() || est_fwd > target_fwd {
            return Err(SolveError::Inaccurate);
        }

        for j in 0..n {
            sol[j] = x[j];
        }

        Ok((omega, est_fwd, ir_iters + fgmres_iters))
    }
}

#[inline]
fn compute_equilibrated_residual<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    b: VectorView<'_, T>,
    x: &[T],
    eq: &Equilibration<f64>,
    r_eq_out: &mut [T],
) -> Result<f64, SolveError> {
    compute_equilibrated_residual_fp64(a, b, x, eq, r_eq_out)
}

fn equilibration_spread(eq: &Equilibration<f64>) -> f64 {
    let spread = |scales: &[f64]| -> f64 {
        let mut min_s = f64::INFINITY;
        let mut max_s = 0.0_f64;

        for &s in scales {
            if s < min_s {
                min_s = s;
            }

            if s > max_s {
                max_s = s;
            }
        }

        if min_s > 0.0 && min_s.is_finite() && max_s.is_finite() {
            max_s / min_s
        } else {
            f64::INFINITY
        }
    };

    spread(&eq.row_scales).max(spread(&eq.col_scales))
}

pub(super) fn try_stage1_reduced_impl<T: MixedPrecisionScalar>(
    a: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    norm_1: f64,
    target_berr: f64,
    opts: AdaptiveOptions,
    exec: Executor<'_>,
    escalations: &mut usize,
) -> Result<Option<(Mat<T>, AdaptiveReport)>, SolveError> {
    let n = a.nrows();
    let nrhs = rhs.ncols();

    let mut work64 = Mat::<T>::try_from_view(a)?;
    let mut eq = Equilibration::<f64>::empty();

    let had_eq_underflow = match eq
        .compute_and_apply_tracked_reuse(work64.view_mut(), STAGE1_RUIZ_SWEEPS.min(RUIZ_MAX_SWEEPS))
    {
        Ok(underflow) => underflow,
        Err(err @ SolveError::Numeric(NumericError::Singular { .. })) => return Err(err),
        Err(SolveError::Numeric(NumericError::OutOfRange)) => {
            *escalations += 1;
            return Ok(None);
        }
        Err(err) => return Err(err),
    };

    let eq_spread = equilibration_spread(&eq);
    let low_prec = if opts.prefer_bf16_over_fp16 {
        MixedFactorPrecision::Bf16
    } else {
        MixedFactorPrecision::Fp16
    };

    let try_lowprec =
        !had_eq_underflow && opts.fp16_max_cond >= 1.0 && eq_spread <= opts.fp16_max_cond * 64.0;
    let try_fp32 = opts.fp32_max_cond >= 1.0 && eq_spread <= opts.fp32_max_cond * 64.0;

    let mut candidates = [None, None];
    let mut count = 0usize;

    if try_lowprec {
        candidates[count] = Some((low_prec, opts.fp16_max_cond));
        count += 1;
    }

    if try_fp32 {
        candidates[count] = Some((MixedFactorPrecision::Fp32, opts.fp32_max_cond));
        count += 1;
    }

    if count == 0 {
        return Ok(None);
    }

    let mut x = Mat::<T>::try_zeros(n, nrhs)?;

    for &(precision, max_cond) in candidates[..count].iter().flatten() {
        exec.check_cancelled()?;

        let factor = match LowPrecFactor::<T>::factor_from_equilibrated(
            work64.view(),
            &eq,
            had_eq_underflow,
            precision,
            exec,
        ) {
            Ok(f) => f,
            Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
            Err(SolveError::Shape(err)) => return Err(SolveError::Shape(err)),
            Err(_) => {
                *escalations += 1;
                continue;
            }
        };

        let u_diag_cond_lb = factor.u_diag_cond_lower_bound();

        if !u_diag_cond_lb.is_finite() || u_diag_cond_lb > 4.0 * max_cond {
            *escalations += 1;
            continue;
        }

        let rcond_1 = match factor.estimate_rcond_1(norm_1, exec) {
            Ok(rc) => rc,
            Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
            Err(SolveError::Shape(err)) => return Err(SolveError::Shape(err)),
            Err(_) => {
                *escalations += 1;
                continue;
            }
        };
        let cond_est = cond_from_rcond(rcond_1);

        if !(rcond_1 > 0.0 && cond_est <= max_cond) {
            *escalations += 1;
            continue;
        }

        let targets = GmresIrTargets {
            target_berr,
            cond_est,
            target_fwd: opts.target_forward_error,
        };
        let mut worst_berr = 0.0_f64;
        let mut worst_est_fwd = 0.0_f64;
        let mut total_iters = 0usize;
        let mut all_ok = true;

        for col in 0..nrhs {
            exec.check_cancelled()?;

            let b_col = rhs.column(col)?;
            let x_col = x.column_mut(col)?;

            match factor.solve_col_gmres_ir(a, b_col, x_col, targets, exec) {
                Ok((berr, est_fwd, iters)) => {
                    worst_berr = worst_berr.max(berr);
                    worst_est_fwd = worst_est_fwd.max(est_fwd);
                    total_iters += iters;
                }
                Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
                Err(_) => {
                    all_ok = false;
                    break;
                }
            }
        }

        if all_ok {
            return Ok(Some((
                x,
                AdaptiveReport {
                    mode: adaptive_mode_for_lowprec(precision),
                    estimated_cond_1: cond_est,
                    rcond_1,
                    backward_error: worst_berr,
                    estimated_forward_error: worst_est_fwd,
                    escalations: *escalations,
                    refinement_iterations: total_iters,
                },
            )));
        }

        *escalations += 1;
    }

    Ok(None)
}
