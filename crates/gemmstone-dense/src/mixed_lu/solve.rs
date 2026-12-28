use super::residual::{
    accumulate_scaled_solution, apply_equilibrated_matvec, compute_equilibrated_residual_fp64,
    equilibration_gemv_safe,
};
use super::{
    MixedFactorPrecision, MixedLu, MixedLuOptions, MixedPrecisionScalar, MixedSolveMode,
    MixedSolveReport,
};
use crate::equilibrate::Equilibration;
use crate::error::{ConjTrans, SolveError};
use crate::lu::Lu;
use crate::refine::componentwise_backward_error;
use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MatrixView, MemStack, VectorView, VectorViewMut, Zero,
};
use gemmstone_krylov::cycle::FlexibleArnoldiCycle;

#[derive(Clone, Copy)]
struct Lu32Precond<'a, T: MixedPrecisionScalar> {
    lu32: &'a Lu<T::Inner>,
    eq: &'a Equilibration<f64>,
    factor_scale: f64,
}

impl<T: MixedPrecisionScalar> Lu32Precond<'_, T> {
    /// Apply equilibrated low-precision LU solve `z = factor_scale * D_c^{-1} (L U)^{-1} P r_eq`
    /// into `z_out` where `r_eq = D_r^{-1} r` has already been scaled into equilibrated residual
    /// space.
    fn apply(
        &self,
        r_eq: &[T],
        z_out: &mut [T],
        work32: &mut [T::Inner],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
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

        // Split only when a single scale would push a nonzero row below normal FP32 range.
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
                ConjTrans::NoTrans,
                exec,
                &mut *stack,
            )?;

            accumulate_scaled_solution(
                &self.eq.col_scales,
                work32,
                r_eq_scale,
                self.factor_scale,
                z_out,
            )?;
            r_eq_scale = next_scale;
        }

        Ok(())
    }
}

impl<T: MixedPrecisionScalar> MixedLu<T> {
    /// Solve `A * x = b` using this equilibrated low-precision factorization + `FP64` iterative
    /// refinement and automatic `GMRES-IR` escalation (`FP64` right-preconditioned FGMRES via
    /// [`FlexibleArnoldiCycle`]). Supply [`Self::solve_scratch_req`] to avoid a temporary
    /// allocation.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `original`, `rhs`, or `sol` dimensions mismatch, `options` are
    /// invalid, inputs are non-finite, scratch is insufficient, execution is cancelled, or the
    /// final backward error fails to meet the target tolerance ([`SolveError::Inaccurate`]).
    pub fn solve_with_original<'s>(
        &self,
        original: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        options: MixedLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedSolveReport, SolveError> {
        exec.check_cancelled()?;
        let n = self.n;

        if original.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: original.shape(),
            });
        }

        let target_tol = options.validate_solve(n, rhs.len(), sol.len())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(self.n, options, exec))?;

        if n == 0 {
            return Ok(MixedSolveReport {
                mode: MixedSolveMode::for_ir(self.factor_precision),
                ir_iterations: 0,
                fgmres_iterations: 0,
                backward_error: 0.0,
                converged: true,
            });
        }

        for i in 0..n {
            if !rhs[i].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let ir_stop_tol = target_tol.min(8.0 * f64::EPSILON);
        let precond = Lu32Precond {
            lu32: &self.lu32,
            eq: &self.equilibration,
            factor_scale: self.factor_scale,
        };
        let ws_stack = stack;

        let (mut x, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut r_eq, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut delta, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand, ws_stack) = ws_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work32, ws_stack) =
            ws_stack.make_aligned_with::<T::Inner>(n, LANE_ALIGN, |_| T::Inner::ZERO);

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

        precond.apply(&r_eq, &mut x, &mut work32, exec, ws_stack)?;
        let mut omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
        let mut ir_iters = 0usize;

        // Stage 1: Classic FP64 iterative refinement
        for step in 1..=options.max_ir_steps {
            exec.check_cancelled()?;

            if omega <= ir_stop_tol {
                break;
            }

            let prev_r_eq = compute_equilibrated_residual_fp64(
                original,
                rhs,
                &x,
                &self.equilibration,
                &mut r_eq,
            )?;

            precond.apply(&r_eq, &mut delta, &mut work32, exec, ws_stack)?;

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
                    let next_r_eq = compute_equilibrated_residual_fp64(
                        original,
                        rhs,
                        &x,
                        &self.equilibration,
                        &mut r_eq,
                    )?;

                    if !(next_r_eq.is_finite() && next_r_eq < 0.1 * prev_r_eq) {
                        break;
                    }
                }
            } else if cand_omega == omega {
                let next_r_eq = compute_equilibrated_residual_fp64(
                    original,
                    rhs,
                    &cand,
                    &self.equilibration,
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

        if omega <= target_tol {
            for j in 0..n {
                sol[j] = x[j];
            }

            return Ok(MixedSolveReport {
                mode: MixedSolveMode::for_ir(self.factor_precision),
                ir_iterations: ir_iters,
                fgmres_iterations: 0,
                backward_error: omega,
                converged: true,
            });
        }

        // Stage 2: Carson–Higham 3-precision right-preconditioned FGMRES (`GMRES-IR`).
        // If the initial low-precision solve overshot (omega > 1), reset to x = 0 before GMRES.
        let mut fgmres_iters = 0usize;

        if options.max_fgmres_steps > 0 {
            let gemv_scales_safe = equilibration_gemv_safe(&self.equilibration);

            if !omega.is_finite() || omega > 1.0 {
                x.fill(T::ZERO);
                omega = componentwise_backward_error(original, rhs, VectorView::from_slice(&x))?;
            }

            while fgmres_iters < options.max_fgmres_steps && omega > target_tol {
                let remaining = options.max_fgmres_steps - fgmres_iters;
                let prev_omega = omega;
                compute_equilibrated_residual_fp64(
                    original,
                    rhs,
                    &x,
                    &self.equilibration,
                    &mut r_eq,
                )?;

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
                                precond.apply(vj, zj, &mut work32, exec, sub_stack)?;

                                apply_equilibrated_matvec(
                                    original,
                                    &self.equilibration,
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

                            if step.est_residual <= target_tol * beta * 0.25
                                && cycle.write_candidate(&x, &mut cand).is_ok()
                                && let Ok(co) = componentwise_backward_error(
                                    original,
                                    rhs,
                                    VectorView::from_slice(&cand),
                                )
                                && co <= target_tol
                            {
                                converged_cand_omega = Some(co);
                                break;
                            }

                            if step.est_residual <= 1e-12 * beta {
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

                if cycle_steps == 0 || omega <= target_tol || omega >= 0.5 * prev_omega {
                    break;
                }
            }
        }

        if !omega.is_finite() || omega > target_tol {
            return Err(SolveError::Inaccurate);
        }

        for j in 0..n {
            sol[j] = x[j];
        }

        Ok(MixedSolveReport {
            mode: if fgmres_iters > 0 {
                MixedSolveMode::for_fgmres(self.factor_precision)
            } else {
                MixedSolveMode::for_ir(self.factor_precision)
            },
            ir_iterations: ir_iters,
            fgmres_iterations: fgmres_iters,
            backward_error: omega,
            converged: omega <= target_tol,
        })
    }

    /// One-shot Ruiz-equilibrated `FP32 -> FP64` dense solve with automatic `GMRES-IR` escalation
    /// and guaranteed `FP64` fallback (`componentwise_backward_error <= 64 * n * f64::EPSILON`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, `rhs` or `sol` length
    /// mismatches, scratch is insufficient, execution is cancelled, or even the `FP64` fallback
    /// fails to meet the target backward error ([`SolveError::Inaccurate`]).
    pub fn solve_equilibrated<'s>(
        a: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedSolveReport, SolveError> {
        Self::solve_equilibrated_with_options(a, rhs, sol, MixedLuOptions::default(), exec, scratch)
    }

    /// Configurable one-shot Ruiz-equilibrated mixed-precision solve (`Fp32`, `Fp16`, or `Bf16`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, `rhs` or `sol` length
    /// mismatches, `options` are invalid, scratch is insufficient, execution is cancelled, or the
    /// final backward error exceeds the target tolerance ([`SolveError::Inaccurate`]).
    pub fn solve_equilibrated_with_options<'s>(
        a: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        options: MixedLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<MixedSolveReport, SolveError> {
        exec.check_cancelled()?;
        let (n, ncols) = a.shape();

        if n != ncols {
            return Err(SolveError::NonSquare);
        }

        let target_tol = options.validate_solve(n, rhs.len(), sol.len())?;
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Self::scratch_req_with_options(a.nrows(), options, exec))?;

        if n == 0 {
            return Ok(MixedSolveReport {
                mode: MixedSolveMode::Fp64Direct,
                ir_iterations: 0,
                fgmres_iterations: 0,
                backward_error: 0.0,
                converged: true,
            });
        }

        let try_mixed = options.force_mixed
            || options.factor_precision != MixedFactorPrecision::Fp32
            || n >= T::default_min_dim(exec);

        if try_mixed {
            let work_stack = &mut *stack;

            if let Ok(mixed) = Self::factor_with_options(a, options, exec, &mut *work_stack)
                && let Ok(report) = mixed.solve_with_original(
                    a,
                    rhs,
                    sol.reborrow(),
                    options,
                    exec,
                    &mut *work_stack,
                )
                && report.converged
            {
                return Ok(report);
            }
        }

        exec.check_cancelled()?;

        // Guaranteed full-FP64 fallback (equilibrated Lu<T> + iterative refinement).
        let lu64 = Lu::<T>::factor_with_scratch(
            a,
            crate::LuOptions::default().pivot_tolerance(0.0),
            exec,
            &mut *stack,
        )?;

        for i in 0..n {
            sol[i] = rhs[i];
        }

        lu64.solve_vec_in_place(sol.reborrow(), ConjTrans::NoTrans, exec, &mut *stack)?;
        let ref_rep = lu64.refine_in_place(a, rhs, sol.reborrow(), 3, exec, &mut *stack)?;

        if !ref_rep.final_backward_error.is_finite() || ref_rep.final_backward_error > target_tol {
            return Err(SolveError::Inaccurate);
        }

        Ok(MixedSolveReport {
            mode: MixedSolveMode::Fp64Direct,
            ir_iterations: ref_rep.iterations,
            fgmres_iterations: 0,
            backward_error: ref_rep.final_backward_error,
            converged: ref_rep.final_backward_error <= target_tol,
        })
    }
}
