//! Parks et al. (2006) deflated and recycled Krylov solver (`GCRO-DR`) for sequential shifted
//! and perturbed linear systems.
//!
//! [`GcroDr`] solves sequences of related nonsymmetric / non-Hermitian linear systems
//! `A_s x_s = b_s` (over `f32`, `f64`, `Complex32`, or `Complex64`) by extracting a
//! `k`-dimensional harmonic Ritz subspace `(U_k, C_k)` satisfying `A M⁻¹ U_k = C_k` and
//! `C_kᴴ C_k = I_k`, carrying it across both inner restart cycles and subsequent calls to
//! [`GcroDr::solve_in_place`] / [`GcroDr::solve`].
#![forbid(unsafe_code)]

use crate::{
    IterativeOutcome, KrylovError, StoppingNorm, TerminationReason, inner_product as dot_conj,
    norm_inf, norm2, stopping_norm, view_stopping_norm,
};
#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;
use gemmstone_core::{
    Accum, Arithmetic, Complex, Elementary, ExecContext, Executor, Float, Givens, KernelReal,
    KernelScalar, LANE_ALIGN, LinOp, Magnitude, MemBuffer, MemStack, One, Preconditioner, Scratch,
    ShapeError, SolveError, StackReq, VectorView, VectorViewMut, Zero, lanv2_real_canonical,
};
use gemmstone_matrix::Col;

/// L1-friendly row strip length for blocked 4-way basis orthogonalization and linear combinations.
const BASIS_TILE: usize = 1024;

/// Configuration options for [`GcroDr`] (Parks et al., 2006).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GcroDrOptions<R: KernelReal> {
    /// Maximum number of inner Arnoldi iterations per solve (default `500`).
    /// Zero checks only the initial residual without applying the preconditioner.
    pub max_iterations: usize,
    /// Relative residual tolerance: converge when `||b - A x|| <= max(atol, rtol * ||b||)`
    /// in the norm selected by [`Self::norm`] (default `R::EPSILON.sqrt()`).
    pub rtol: R,
    /// Absolute residual tolerance floor (default `0`).
    pub atol: R,
    /// Total subspace dimension `m` per cycle (`k` recycled + `m - k` new Arnoldi vectors,
    /// default `30`).
    pub subspace_dim: usize,
    /// Maximum number of harmonic Ritz vectors `k < m` retained across restarts and subsequent
    /// linear systems (default `10`).
    pub recycle_dim: usize,
    /// Residual norm used for stopping checks (defaults to [`StoppingNorm::L2`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub norm: StoppingNorm,
}

impl<R: KernelReal> Default for GcroDrOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            max_iterations: 500,
            rtol: R::EPSILON.sqrt(),
            atol: R::ZERO,
            subspace_dim: 30,
            recycle_dim: 10,
            norm: StoppingNorm::L2,
        }
    }
}

impl<R: KernelReal> GcroDrOptions<R> {
    /// Return a copy with [`Self::max_iterations`] updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Return a copy with [`Self::rtol`] updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.rtol = rtol;
        self
    }

    /// Return a copy with [`Self::atol`] updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.atol = atol;
        self
    }

    /// Return a copy with [`Self::subspace_dim`] (`m`) updated.
    #[inline]
    pub fn with_subspace_dim(mut self, subspace_dim: usize) -> Self {
        self.subspace_dim = subspace_dim;
        self
    }

    /// Return a copy with [`Self::recycle_dim`] (`k`) updated.
    #[inline]
    pub fn with_recycle_dim(mut self, recycle_dim: usize) -> Self {
        self.recycle_dim = recycle_dim;
        self
    }

    /// Return a copy with [`Self::norm`] updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Validate all option fields before starting a solve.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `rtol` or `atol` is negative or non-finite,
    /// `subspace_dim == 0`, or `recycle_dim >= subspace_dim`.
    pub fn validate(&self) -> Result<(), SolveError> {
        for (name, value) in [("rtol", self.rtol), ("atol", self.atol)] {
            if !value.is_finite() || value < R::ZERO {
                return Err(SolveError::InvalidOption {
                    name,
                    requirement: "finite and nonnegative",
                });
            }
        }

        if self.subspace_dim == 0 {
            return Err(SolveError::InvalidOption {
                name: "subspace_dim",
                requirement: "at least one",
            });
        }

        if self.recycle_dim >= self.subspace_dim {
            return Err(SolveError::InvalidOption {
                name: "recycle_dim",
                requirement: "strictly less than subspace_dim",
            });
        }

        Ok(())
    }
}

/// Right-preconditioned GCRO-DR (`Generalized Conjugate Residual with inner Orthogonalization
/// and Deflated Restarting`) solver maintaining a persistent harmonic Ritz recycled subspace
/// `(U_k, C_k)` across restarts and sequential linear systems.
#[derive(Clone, Debug)]
pub struct GcroDr<T: KernelScalar> {
    dim: usize,
    recycled_cols: usize,
    u_data: Vec<T>,
    c_data: Vec<T>,
    options: GcroDrOptions<T::Real>,
}

impl<T: KernelScalar> Default for GcroDr<T> {
    #[inline]
    fn default() -> Self {
        Self::new(GcroDrOptions::default())
    }
}

impl<T: KernelScalar> GcroDr<T> {
    /// Create a new [`GcroDr`] solver with an empty recycled subspace and the given `options`.
    #[inline]
    pub fn new(options: GcroDrOptions<T::Real>) -> Self {
        Self {
            dim: 0,
            recycled_cols: 0,
            u_data: Vec::new(),
            c_data: Vec::new(),
            options,
        }
    }

    /// Return the current solver options.
    #[inline]
    pub fn options(&self) -> GcroDrOptions<T::Real> {
        self.options
    }

    /// Replace the solver options while preserving any recycled subspace.
    #[inline]
    pub fn set_options(&mut self, options: GcroDrOptions<T::Real>) {
        self.options = options;
    }

    /// Discard the stored recycled subspace (e.g. before solving an unrelated linear system).
    #[inline]
    pub fn clear_subspace(&mut self) {
        self.dim = 0;
        self.recycled_cols = 0;
        self.u_data.clear();
        self.c_data.clear();
    }

    /// Number of harmonic Ritz basis vectors `k` currently retained in the recycled subspace.
    #[inline]
    pub fn recycled_dim(&self) -> usize {
        self.recycled_cols
    }

    /// Problem dimension `n` associated with the currently stored recycled subspace (`0` if empty).
    #[inline]
    pub fn subspace_problem_dim(&self) -> usize {
        self.dim
    }

    /// Borrow the `index`-th recycled preconditioned-space basis column `u_index` of `U_k`.
    #[inline]
    pub fn u_column(&self, index: usize) -> Option<&[T]> {
        if index < self.recycled_cols {
            let start = index * self.dim;
            Some(&self.u_data[start..start + self.dim])
        } else {
            None
        }
    }

    /// Borrow the `index`-th recycled image basis column `c_index` of `C_k` (`A M⁻¹ u_index = c_index`).
    #[inline]
    pub fn c_column(&self, index: usize) -> Option<&[T]> {
        if index < self.recycled_cols {
            let start = index * self.dim;
            Some(&self.c_data[start..start + self.dim])
        } else {
            None
        }
    }

    /// Transient scratch required by [`Self::solve_in_place`] for operator `op` and
    /// preconditioner `precond` under executor `exec`.
    #[inline]
    pub fn scratch_req<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        if op.nrows() == 0 {
            return StackReq::EMPTY;
        }

        op.apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec))
    }

    /// Transient scratch required by [`Self::solve_same_operator_in_place`] (and zero-allocation
    /// warm solves with [`Self::solve_in_place`]) for operator `op`, preconditioner `precond`,
    /// and the current [`Self::options`] under executor `exec`.
    #[inline]
    pub fn solve_same_operator_scratch_req<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &self,
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();
        let m = self.options.subspace_dim.min(n);

        if n == 0 || m == 0 {
            return StackReq::EMPTY;
        }

        let op_precond_req = Self::scratch_req(op, precond, exec);

        full_solve_scratch_req::<T>(
            n,
            self.options.subspace_dim,
            self.options.recycle_dim,
            op_precond_req,
            false,
        )
    }

    /// Start from a zero initial guess and return both the iterate and [`IterativeOutcome`],
    /// updating the recycled subspace `(U_k, C_k)` for subsequent solves.
    ///
    /// # Errors
    /// Returns [`SolveError`] if validation, allocation, cancellation, or operator /
    /// preconditioner application fails.
    pub fn solve_with_outcome<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<(Col<T>, IterativeOutcome<T::Real>), SolveError> {
        validate_system(op, precond, rhs.len(), rhs.len())?;
        self.options.validate()?;

        let mut x = Col::try_zeros(rhs.len())?;
        let mut buf = MemBuffer::new(Self::scratch_req(op, precond, exec));
        let outcome = self.solve_in_place(op, precond, rhs, x.view_mut(), exec, &mut buf)?;

        Ok((x, outcome))
    }

    /// Start from a zero initial guess and require convergence, updating the recycled subspace
    /// `(U_k, C_k)` for subsequent solves.
    ///
    /// # Errors
    /// Returns [`KrylovError::Solve`] if validation, allocation, cancellation, or operator /
    /// preconditioner application fails, or [`KrylovError::NotConverged`] if the solver stops
    /// without converging.
    pub fn solve<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
    ) -> Result<Col<T>, KrylovError<T::Real>> {
        let (x, outcome) = self.solve_with_outcome(op, precond, rhs, Executor::Seq)?;
        outcome.ensure_converged()?;

        Ok(x)
    }

    /// Solve in place using a borrowed [`ExecContext`], retaining the initial guess in `x` and
    /// updating the recycled subspace `(U_k, C_k)` for subsequent solves.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_with_context<'c, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let ctx = ctx.into();

        self.solve_in_place(op, precond, rhs, x, ctx.exec, ctx.scratch)
    }

    /// Solve `A x = b` in place starting from the initial guess in `x` using right-preconditioned
    /// GCRO-DR (Parks et al., 2006), recycling and updating `(U_k, C_k)` across restarts and
    /// consecutive linear systems.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond`, `rhs`, or `x` has mismatched
    /// length, `options` are invalid, tolerance scaling overflows, `scratch` is insufficient for
    /// [`Self::scratch_req`], execution is cancelled, or an operator / preconditioner call fails.
    pub fn solve_in_place<'s, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let n = validate_system(op, precond, rhs.len(), x.len())?;
        self.options.validate()?;

        if n == 0 {
            self.clear_subspace();

            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let min_req = Self::scratch_req(op, precond, exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(min_req)?;

        let full_req = full_solve_scratch_req::<T>(
            n,
            self.options.subspace_dim,
            self.options.recycle_dim,
            min_req,
            true,
        );

        if stack.can_hold(full_req) {
            self.solve_core(op, precond, rhs, x, false, exec, stack)
        } else {
            let mut owned_buf = MemBuffer::new(full_req);

            self.solve_core(
                op,
                precond,
                rhs,
                x,
                false,
                exec,
                MemStack::new(&mut owned_buf),
            )
        }
    }

    /// Solve `A x = b` in place for a new right-hand side with the **exact same** `(op, precond)`
    /// pair as the previous solve, skipping the `k` redundant operator and preconditioner applies
    /// used to re-project `U_k` onto a changed operator.
    ///
    /// When `scratch` is sized via [`Self::solve_same_operator_scratch_req`] and the recycled
    /// subspace storage is already warmed up for the current dimension and options, this fast path
    /// executes with **zero heap allocations**.
    ///
    /// Callers must only use this method when `(op, precond)` is identical to the pair that
    /// produced the stored `(U_k, C_k)` subspace; use [`Self::solve_in_place`] whenever `op` or
    /// `precond` has changed.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `precond`, `rhs`, or `x` has mismatched
    /// length, `options` are invalid, tolerance scaling overflows, `scratch` is insufficient for
    /// [`Self::solve_same_operator_scratch_req`], execution is cancelled, or an operator /
    /// preconditioner call fails.
    pub fn solve_same_operator_in_place<'s, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let n = validate_system(op, precond, rhs.len(), x.len())?;
        self.options.validate()?;

        if n == 0 {
            self.clear_subspace();

            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let req = self.solve_same_operator_scratch_req(op, precond, exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(req)?;

        self.solve_core(op, precond, rhs, x, true, exec, stack)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_core<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        same_operator: bool,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let n = op.nrows();

        let b_norm = view_stopping_norm(rhs, self.options.norm);
        if !b_norm.is_finite()
            || rhs.iter().any(|v| !v.is_finite())
            || x.as_view().iter().any(|v| !v.is_finite())
        {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: T::Real::from_f64(f64::NAN),
            });
        }

        let tol = compute_tolerance(self.options, b_norm)?;

        let m = self.options.subspace_dim.min(n);
        let k_target = self.options.recycle_dim.min(m.saturating_sub(1));
        let k_max = max_recycled_dim::<T>(m, k_target);
        let k_slot = k_max.max(1);

        let (mut r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut dx_u, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut v_basis, stack) =
            stack.make_aligned_with::<T>((m + 1) * n, LANE_ALIGN, |_| T::ZERO);
        let (mut h_raw, stack) = stack.make_aligned_with::<T>((m + 1) * m, LANE_ALIGN, |_| T::ZERO);
        let (mut h_rot, stack) = stack.make_aligned_with::<T>((m + 1) * m, LANE_ALIGN, |_| T::ZERO);
        let (mut b_mat, stack) = stack.make_aligned_with::<T>(k_slot * m, LANE_ALIGN, |_| T::ZERO);
        let (mut rotations, stack) = stack.make_with::<Givens<T>>(m, |_| Givens::IDENTITY);
        let (mut g_rhs, stack) = stack.make_aligned_with::<T>(m + 1, LANE_ALIGN, |_| T::ZERO);
        let (mut y_v, stack) = stack.make_aligned_with::<T>(m, LANE_ALIGN, |_| T::ZERO);
        let (mut hy, stack) = stack.make_aligned_with::<T>(m + 1, LANE_ALIGN, |_| T::ZERO);
        let (mut t_u, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);
        let (mut delta_c, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);
        let (mut delta_v, stack) = stack.make_aligned_with::<T>(m + 1, LANE_ALIGN, |_| T::ZERO);

        compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;

        let init_res = stopping_norm(&r, self.options.norm);
        if !init_res.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: init_res,
            });
        }

        if init_res <= tol {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: init_res,
            });
        }

        if self.options.max_iterations == 0 {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                last_residual: init_res,
            });
        }

        if self.dim != n || k_target == 0 {
            self.clear_subspace();
        } else if self.recycled_cols > k_max {
            self.recycled_cols = k_max;
            self.u_data.truncate(k_max * n);
            self.c_data.truncate(k_max * n);
        }

        // Phase 1: Unless `same_operator` is set (so `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k`
        // already hold), refresh any stored recycled subspace for the new `(op, precond)`.
        // Then project `r` orthogonally to `C_k`.
        if self.recycled_cols > 0 {
            if !same_operator
                && let Err(reason) =
                    self.refresh_recycled_subspace(op, precond, &mut z, &mut w, exec, stack)?
            {
                return Ok(IterativeOutcome::NotConverged {
                    reason,
                    iterations: 0,
                    last_residual: init_res,
                });
            }

            if self.recycled_cols > 0 {
                if let Err(reason) = self.project_residual_onto_recycled(
                    precond,
                    &mut r,
                    x.reborrow(),
                    &mut dx_u,
                    &mut z,
                    &mut delta_c,
                    exec,
                    stack,
                )? {
                    return Ok(IterativeOutcome::NotConverged {
                        reason,
                        iterations: 0,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }

                let proj_res = stopping_norm(&r, self.options.norm);
                if !proj_res.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: 0,
                        last_residual: proj_res,
                    });
                }

                if proj_res <= tol {
                    compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                    let true_res = stopping_norm(&r, self.options.norm);

                    if !true_res.is_finite() {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: 0,
                            last_residual: true_res,
                        });
                    }

                    if true_res <= tol {
                        return Ok(IterativeOutcome::Converged {
                            iterations: 0,
                            residual: true_res,
                        });
                    }

                    // Re-orthogonalize against `C_k` after true residual refresh.
                    if let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
                        &mut delta_c,
                        exec,
                        stack,
                    )? {
                        return Ok(IterativeOutcome::NotConverged {
                            reason,
                            iterations: 0,
                            last_residual: T::Real::from_f64(f64::NAN),
                        });
                    }
                }
            }
        }

        let mut total_iters = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;
        let mut completed_cycles = 0usize;
        let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

        loop {
            exec.check_cancelled()?;

            let beta = norm2(&r);
            let cur_res = match self.options.norm {
                StoppingNorm::L2 => beta,
                StoppingNorm::LInf => norm_inf(&r),
            };

            if !beta.is_finite() || !cur_res.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: cur_res,
                });
            }

            if cur_res <= tol {
                compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                let true_res = stopping_norm(&r, self.options.norm);

                if !true_res.is_finite() || x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }

                if true_res <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: total_iters,
                        residual: true_res,
                    });
                }

                if self.recycled_cols > 0
                    && let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
                        &mut delta_c,
                        exec,
                        stack,
                    )?
                {
                    return Ok(IterativeOutcome::NotConverged {
                        reason,
                        iterations: total_iters,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }

                continue;
            }

            if total_iters >= self.options.max_iterations {
                compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                let true_res = stopping_norm(&r, self.options.norm);

                if true_res.is_finite() && true_res <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: total_iters,
                        residual: true_res,
                    });
                }

                return Ok(IterativeOutcome::NotConverged {
                    reason: if true_res.is_finite() {
                        TerminationReason::MaxIterations
                    } else {
                        TerminationReason::NonFinite
                    },
                    iterations: total_iters,
                    last_residual: true_res,
                });
            }

            if completed_cycles > 0
                && beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
            {
                stagnant_cycles += 1;

                if stagnant_cycles >= 3 {
                    compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                    let true_res = stopping_norm(&r, self.options.norm);

                    return Ok(IterativeOutcome::NotConverged {
                        reason: if true_res.is_finite() {
                            TerminationReason::Stagnated
                        } else {
                            TerminationReason::NonFinite
                        },
                        iterations: total_iters,
                        last_residual: true_res,
                    });
                }
            } else {
                stagnant_cycles = 0;
            }

            prev_cycle_beta = beta;
            let last_res = cur_res;

            let k = self.recycled_cols;
            let s_max = (m - k).min(self.options.max_iterations - total_iters);
            let h_stride = s_max + 1;

            // Initialize v_0 = r / ||r||_2 (maintaining strict orthogonality to C_k when k > 0).
            scale_div_slice(&r, beta, &mut v_basis[..n]);

            if k > 0 {
                let v0 = &mut v_basis[..n];

                basis_dot_conj_tiled(&self.c_data, n, k, v0, T::Real::ONE, &mut delta_c[..k])?;

                if delta_c[..k].iter().any(|val| !val.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                basis_axpy_sub_tiled(&self.c_data, n, k, &delta_c[..k], v0);

                let v0_norm = norm2(v0);
                if !v0_norm.is_finite() || v0_norm == T::Real::ZERO {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::Breakdown,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }
                scale_div_in_place(v0, v0_norm);
            }

            h_raw[..h_stride * s_max].fill(T::ZERO);
            h_rot[..h_stride * s_max].fill(T::ZERO);
            if k > 0 {
                b_mat[..k * s_max].fill(T::ZERO);
            }
            g_rhs[..=s_max].fill(T::ZERO);
            g_rhs[0] = T::from_real(beta);

            let mut steps = 0usize;
            let mut est_res = beta;
            let mut happy_breakdown = false;

            // Inner right-preconditioned Arnoldi cycle (standard when k == 0,
            // deflated against C_k when k > 0) with blocked 4-way BLAS-2 DGKS.
            for j in 0..s_max {
                exec.check_cancelled()?;
                total_iters += 1;

                let vj = &v_basis[j * n..(j + 1) * n];
                precond.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut z),
                    exec,
                    stack,
                )?;

                if z.iter().any(|val| !val.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                op.apply(
                    VectorView::from_slice(&z),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                let w_norm = norm2(&w);
                if !w_norm.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                // Blocked 4-way tiled DGKS (CGS2) orthogonalization against [C_k, V_{0..=j}].
                let mut cur_norm = w_norm;
                let mut h_next = T::Real::ZERO;

                for _pass in 0..3 {
                    if k > 0 {
                        basis_dot_conj_tiled(&self.c_data, n, k, &w, cur_norm, &mut delta_c[..k])?;

                        if delta_c[..k].iter().any(|val| !val.is_finite()) {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: total_iters,
                                last_residual: last_res,
                            });
                        }

                        for i in 0..k {
                            b_mat[j * k + i] += delta_c[i];
                        }
                    }

                    basis_dot_conj_tiled(&v_basis, n, j + 1, &w, cur_norm, &mut delta_v[..=j])?;

                    if delta_v[..=j].iter().any(|val| !val.is_finite()) {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    for i in 0..=j {
                        h_raw[j * h_stride + i] += delta_v[i];
                    }

                    if k > 0 {
                        basis_axpy_sub_tiled(&self.c_data, n, k, &delta_c[..k], &mut w);
                    }

                    basis_axpy_sub_tiled(&v_basis, n, j + 1, &delta_v[..=j], &mut w);

                    h_next = norm2(&w);
                    if !h_next.is_finite() {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    if h_next >= dgks_eta * cur_norm || h_next <= T::Real::EPSILON * w_norm {
                        break;
                    }

                    cur_norm = h_next;
                }

                let is_breakdown = h_next <= T::Real::EPSILON * w_norm;
                let next_dst = &mut v_basis[(j + 1) * n..(j + 2) * n];

                if is_breakdown {
                    h_raw[j * h_stride + (j + 1)] = T::ZERO;
                    next_dst.fill(T::ZERO);
                } else {
                    h_raw[j * h_stride + (j + 1)] = T::from_real(h_next);
                    scale_div_slice(&w, h_next, next_dst);
                }

                // Copy column j into `h_rot` and incrementally triangularize with Givens rotations.
                let col_start = j * h_stride;
                let rot_col = &mut h_rot[col_start..col_start + j + 2];
                rot_col.copy_from_slice(&h_raw[col_start..col_start + j + 2]);

                for (i, rot) in rotations.iter().copied().enumerate().take(j) {
                    let (a, b) = rot.apply_2(rot_col[i], rot_col[i + 1]);
                    rot_col[i] = a;
                    rot_col[i + 1] = b;
                }

                let (rot_j, r_jj) = Givens::lartg(rot_col[j], rot_col[j + 1]);
                if !r_jj.is_finite() || !rot_j.c.is_finite() || !rot_j.s.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }

                rotations[j] = rot_j;
                rot_col[j] = r_jj;
                rot_col[j + 1] = T::ZERO;

                let (g0, g1) = rot_j.apply_2(g_rhs[j], g_rhs[j + 1]);
                est_res = g1.abs();
                if !g0.is_finite() || !est_res.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: last_res,
                    });
                }
                g_rhs[j] = g0;
                g_rhs[j + 1] = g1;

                steps = j + 1;
                happy_breakdown = is_breakdown;

                if est_res <= tol || happy_breakdown {
                    break;
                }
            }

            // Solve upper-triangular `R_steps * y_v = g_rhs[0..steps]`.
            if let Err(err) =
                solve_upper_triangular(&h_rot, h_stride, &g_rhs, steps, &mut y_v[..steps])
            {
                return Ok(IterativeOutcome::NotConverged {
                    reason: match err {
                        SolveError::Numeric(gemmstone_core::NumericError::NonFinite) => {
                            TerminationReason::NonFinite
                        }
                        _ => TerminationReason::Breakdown,
                    },
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            // Form preconditioned-space update `dx_u = V_steps y_v - U_k (B_steps y_v)`.
            dx_u.fill(T::ZERO);
            basis_axpy_add_tiled(&v_basis, n, steps, &y_v[..steps], &mut dx_u);

            if k > 0 {
                for (i, slot) in t_u.iter_mut().enumerate().take(k) {
                    let mut acc = T::ZERO;

                    for (j, &yj) in y_v.iter().enumerate().take(steps) {
                        acc = Arithmetic::mul_add(b_mat[j * k + i], yj, acc);
                    }

                    *slot = acc;
                }

                basis_axpy_sub_tiled(&self.u_data, n, k, &t_u[..k], &mut dx_u);
            }

            precond.apply(
                VectorView::from_slice(&dx_u),
                VectorViewMut::from_slice(&mut z),
                exec,
                stack,
            )?;

            if z.iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            for row in 0..n {
                x[row] += z[row];
            }

            if x.as_view().iter().any(|val| !val.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            // Update residual `r <- r - V_{steps+1} (H_raw_steps * y_v)`.
            hy[..=steps].fill(T::ZERO);

            for (j, &yj) in y_v.iter().enumerate().take(steps) {
                let col_start = j * h_stride;

                for (i, slot) in hy.iter_mut().enumerate().take(j + 2) {
                    *slot = Arithmetic::mul_add(h_raw[col_start + i], yj, *slot);
                }
            }

            basis_axpy_sub_tiled(&v_basis, n, steps + 1, &hy[..=steps], &mut r);

            // ALWAYS update the recycled harmonic Ritz subspace (both at restarts AND upon
            // convergence!) so subsequent linear systems receive the refined subspace.
            if k_target > 0 && steps > 0 {
                self.update_harmonic_ritz_subspace(
                    n,
                    m,
                    &v_basis[..(steps + 1) * n],
                    &b_mat[..k * steps],
                    &h_raw,
                    h_stride,
                    steps,
                    k_target,
                    k_max,
                    stack,
                )?;
            }

            let updated_res = stopping_norm(&r, self.options.norm);
            let should_verify = !updated_res.is_finite()
                || updated_res <= tol
                || est_res <= tol
                || happy_breakdown
                || total_iters >= self.options.max_iterations;

            if should_verify {
                compute_true_residual(op, rhs, x.as_view(), &mut r, exec, stack)?;
                let true_res = stopping_norm(&r, self.options.norm);

                if !true_res.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: true_res,
                    });
                }

                if true_res <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: total_iters,
                        residual: true_res,
                    });
                }

                if total_iters >= self.options.max_iterations {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::MaxIterations,
                        iterations: total_iters,
                        last_residual: true_res,
                    });
                }

                // True residual drifted above tolerance: project against updated `C_k` before
                // continuing into the next cycle.
                if self.recycled_cols > 0
                    && let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
                        &mut delta_c,
                        exec,
                        stack,
                    )?
                {
                    return Ok(IterativeOutcome::NotConverged {
                        reason,
                        iterations: total_iters,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }
            }

            completed_cycles += 1;
        }
    }

    /// Recompute `W_k = A M⁻¹ U_k` for the current `(op, precond)` and simultaneously orthonormalize
    /// `W_k = C_k R_k` via blocked two-pass DGKS while applying `R_k⁻¹` to `U_k` and deflating any
    /// numerically dependent columns.
    fn refresh_recycled_subspace<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        z: &mut [T],
        w: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Result<(), TerminationReason>, SolveError> {
        let n = self.dim;
        let old_k = self.recycled_cols;
        let k_slot = old_k.max(1);

        let (mut new_u, stack) = stack.make_aligned_with::<T>(k_slot * n, LANE_ALIGN, |_| T::ZERO);
        let (mut new_c, stack) = stack.make_aligned_with::<T>(k_slot * n, LANE_ALIGN, |_| T::ZERO);
        let (mut u_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut proj, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);

        let mut new_cols = 0usize;
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for col in 0..old_k {
            exec.check_cancelled()?;

            u_cand.copy_from_slice(&self.u_data[col * n..(col + 1) * n]);

            let u_norm = norm2(&u_cand);
            if !u_norm.is_finite() {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }
            if u_norm == T::Real::ZERO {
                continue;
            }
            scale_div_in_place(&mut u_cand, u_norm);

            precond.apply(
                VectorView::from_slice(&u_cand),
                VectorViewMut::from_slice(z),
                exec,
                stack,
            )?;

            if z.iter().any(|val| !val.is_finite()) {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }

            op.apply(
                VectorView::from_slice(z),
                VectorViewMut::from_slice(w),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let w_init = norm2(w);
            if !w_init.is_finite() {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }
            if w_init == T::Real::ZERO {
                continue;
            }

            // Two-pass blocked DGKS preserving `A M⁻¹ u_cand = w` at every subtraction.
            if new_cols > 0 {
                let mut cur_w_norm = w_init;

                for _pass in 0..2 {
                    basis_dot_conj_tiled(
                        &new_c,
                        n,
                        new_cols,
                        w,
                        cur_w_norm,
                        &mut proj[..new_cols],
                    )?;

                    if proj[..new_cols].iter().any(|val| !val.is_finite()) {
                        self.clear_subspace();

                        return Ok(Err(TerminationReason::NonFinite));
                    }

                    basis_axpy_sub_tiled(&new_c, n, new_cols, &proj[..new_cols], w);
                    basis_axpy_sub_tiled(&new_u, n, new_cols, &proj[..new_cols], &mut u_cand);

                    cur_w_norm = norm2(w);
                    if !cur_w_norm.is_finite() {
                        self.clear_subspace();

                        return Ok(Err(TerminationReason::NonFinite));
                    }
                }
            }

            let rem = norm2(w);
            if !rem.is_finite() {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }
            if rem <= defl_tol * w_init {
                continue;
            }

            let dst_c = &mut new_c[new_cols * n..(new_cols + 1) * n];
            let dst_u = &mut new_u[new_cols * n..(new_cols + 1) * n];
            scale_div_slice(w, rem, dst_c);
            scale_div_slice(&u_cand, rem, dst_u);

            if dst_u.iter().any(|val| !val.is_finite()) || dst_c.iter().any(|val| !val.is_finite())
            {
                continue;
            }

            new_cols += 1;
        }

        if new_cols == 0 {
            self.clear_subspace();
        } else {
            let total = new_cols * n;
            self.u_data.clear();
            self.u_data.extend_from_slice(&new_u[..total]);
            self.c_data.clear();
            self.c_data.extend_from_slice(&new_c[..total]);
            self.recycled_cols = new_cols;
        }

        Ok(Ok(()))
    }

    /// Project residual `r` orthogonally to `C_k` (two blocked passes) and update `x <- x + M⁻¹ U_k γ`.
    #[allow(clippy::too_many_arguments)]
    fn project_residual_onto_recycled<P: Preconditioner<T> + ?Sized>(
        &self,
        precond: &P,
        r: &mut [T],
        mut x: VectorViewMut<'_, T>,
        dx_u: &mut [T],
        z: &mut [T],
        gamma: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Result<(), TerminationReason>, SolveError> {
        let k = self.recycled_cols;
        if k == 0 {
            return Ok(Ok(()));
        }

        dx_u.fill(T::ZERO);

        for _pass in 0..2 {
            let r_norm = norm2(r);
            if !r_norm.is_finite() {
                return Ok(Err(TerminationReason::NonFinite));
            }
            if r_norm == T::Real::ZERO {
                break;
            }

            basis_dot_conj_tiled(&self.c_data, n_of(r), k, r, r_norm, &mut gamma[..k])?;

            if gamma[..k].iter().any(|val| !val.is_finite()) {
                return Ok(Err(TerminationReason::NonFinite));
            }

            basis_axpy_sub_tiled(&self.c_data, n_of(r), k, &gamma[..k], r);
            basis_axpy_add_tiled(&self.u_data, n_of(r), k, &gamma[..k], dx_u);
        }

        precond.apply(
            VectorView::from_slice(dx_u),
            VectorViewMut::from_slice(z),
            exec,
            stack,
        )?;

        if z.iter().any(|val| !val.is_finite()) {
            return Ok(Err(TerminationReason::NonFinite));
        }

        for (xi, &zi) in x.iter_mut().zip(z.iter()) {
            *xi += zi;
        }

        if x.as_view().iter().any(|val| !val.is_finite()) {
            return Ok(Err(TerminationReason::NonFinite));
        }

        Ok(Ok(()))
    }

    /// Solve the exact Parks et al. (2006) harmonic Ritz problem on the combined `(k + s)`-dim
    /// subspace and update `(self.u_data, self.c_data)` to the smallest-magnitude harmonic Ritz
    /// vectors (preserving real `2 × 2` conjugate pairs whenever `k_target + 1 < subspace_dim`)
    /// while maintaining `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k`.
    #[allow(clippy::too_many_arguments)]
    fn update_harmonic_ritz_subspace(
        &mut self,
        n: usize,
        subspace_dim: usize,
        v_basis: &[T],
        b_mat: &[T],
        h_raw: &[T],
        h_stride: usize,
        steps: usize,
        k_target: usize,
        k_max: usize,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let k = self.recycled_cols;
        let p = k + steps;
        let rows = p + 1;

        if p == 0 || k_target == 0 {
            return Ok(());
        }

        let k_slot = k_max.max(1);
        let (mut d_scales, stack) = stack.make_with::<T::Real>(k_slot, |_| T::Real::ONE);
        let (mut g_hat, stack) = stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
        let (mut q_g, stack) = stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
        let (mut r_g, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);
        let (mut z_k, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);

        // Compute `D_k = diag(1 / ||u_i||_2)` normalizing `U_k` for numerical conditioning.
        for i in 0..k {
            let un = norm2(&self.u_data[i * n..(i + 1) * n]);
            if !un.is_finite() || un == T::Real::ZERO {
                return Ok(());
            }
            d_scales[i] = KernelScalar::div_fast(T::Real::ONE, un);
        }

        // Assemble `(p + 1) × p` column-major `G_hat = [[D_k, B_s], [0, H_bar_s]]`.
        for i in 0..k {
            g_hat[i * rows + i] = T::from_real(d_scales[i]);
        }

        for j in 0..steps {
            let col = k + j;

            for i in 0..k {
                g_hat[col * rows + i] = b_mat[j * k + i];
            }

            for i in 0..=(j + 1) {
                g_hat[col * rows + (k + i)] = h_raw[j * h_stride + i];
            }
        }

        // Thin Householder QR: `G_hat = Q_G * R_G` (`Q_G`: `(p+1) × p`, `R_G`: `p × p`).
        small_householder_qr_tall_in_place(&g_hat, rows, p, &mut q_g, &mut r_g, stack);

        let mut r_norm_sq = T::Real::ZERO;
        for &entry in r_g.iter() {
            r_norm_sq += entry.abs_sq();
        }
        let r_norm = r_norm_sq.sqrt();
        let sing_tol = T::Real::EPSILON * r_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

        if !r_norm.is_finite() || r_norm == T::Real::ZERO {
            return Ok(());
        }

        for i in 0..p {
            if r_g[i * p + i].abs() <= sing_tol {
                // Rank-deficient `G_hat` (e.g. singular operator); keep existing valid subspace.
                return Ok(());
            }
        }

        // Determine invariant subspace basis `Z_k` (`p × k_keep`) for the largest-magnitude
        // eigenvalues of `S = (Q_Gᴴ M_hat) R_G⁻¹` (= smallest harmonic Ritz).
        let k_keep = if p <= k_target {
            for i in 0..p {
                z_k[i * p + i] = T::ONE;
            }
            p
        } else {
            // Assemble `(p + 1) × p` matrix `M_hat = V_hatᴴ W_hat`:
            // left `k` cols: `[C_kᴴ (U_k D_k); V_{s+1}ᴴ (U_k D_k)]`,
            // right `steps` cols: `[0; [I_steps; 0]]`.
            let (mut m_hat, stack) =
                stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
            let (mut a1, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);
            let (mut s_mat, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);

            for j in 0..k {
                let uj = &self.u_data[j * n..(j + 1) * n];
                let dj = d_scales[j];
                let u_norm = KernelScalar::div_fast(T::Real::ONE, dj);
                let col_slice = &mut m_hat[j * rows..(j + 1) * rows];

                basis_dot_conj_tiled(&self.c_data, n, k, uj, u_norm, &mut col_slice[..k])?;
                basis_dot_conj_tiled(v_basis, n, steps + 1, uj, u_norm, &mut col_slice[k..rows])?;

                for slot in col_slice.iter_mut() {
                    *slot = slot.scale(dj);
                }
            }

            for j in 0..steps {
                m_hat[(k + j) * rows + (k + j)] = T::ONE;
            }

            // `A1 = Q_Gᴴ * M_hat` (`p × p`, column-major).
            for c in 0..p {
                for r in 0..p {
                    let mut sum = T::ZERO;

                    for l in 0..rows {
                        sum =
                            Arithmetic::mul_add(q_g[r * rows + l].conj(), m_hat[c * rows + l], sum);
                    }

                    a1[c * p + r] = sum;
                }
            }

            // `S = A1 * R_G⁻¹` (`p × p`, column-major): solve `S * R_G = A1` by forward sweep.
            for c in 0..p {
                let diag = r_g[c * p + c];

                for r in 0..p {
                    let mut acc = a1[c * p + r];

                    for l in 0..c {
                        acc = Arithmetic::mul_add(-s_mat[l * p + r], r_g[c * p + l], acc);
                    }

                    s_mat[c * p + r] = KernelScalar::div_fast(acc, diag);
                }
            }

            if s_mat.iter().any(|val| !val.is_finite()) {
                return Ok(());
            }

            let Ok(moved_dim) = small_schur_largest_mag_in_place(
                &mut s_mat,
                &mut z_k,
                p,
                k_target,
                subspace_dim,
                stack,
            ) else {
                return Ok(());
            };

            if moved_dim == 0 {
                return Ok(());
            }

            moved_dim.min(k_max)
        };

        // Post-Schur reconstruction using caller scratch (zero heap allocations).
        let (mut p_mat, stack) = stack.make_aligned_with::<T>(p * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut gp, stack) = stack.make_aligned_with::<T>(rows * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut q_final, stack) =
            stack.make_aligned_with::<T>(rows * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut p_final, stack) =
            stack.make_aligned_with::<T>(p * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut gp_col, stack) = stack.make_aligned_with::<T>(rows, LANE_ALIGN, |_| T::ZERO);
        let (mut p_col, stack) = stack.make_aligned_with::<T>(p, LANE_ALIGN, |_| T::ZERO);
        let (mut new_u, stack) = stack.make_aligned_with::<T>(k_keep * n, LANE_ALIGN, |_| T::ZERO);
        let (mut new_c, stack) = stack.make_aligned_with::<T>(k_keep * n, LANE_ALIGN, |_| T::ZERO);
        let (mut u_coeffs, _) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);

        // Solve `R_G * P_k = Z_k[:, 0..k_keep]` (`p × k_keep`).
        for col in 0..k_keep {
            let rhs_col = &z_k[col * p..(col + 1) * p];
            let dst_col = &mut p_mat[col * p..(col + 1) * p];

            if solve_upper_triangular(&r_g, p, rhs_col, p, dst_col).is_err() {
                return Ok(());
            }
        }

        // Compute `GP = G_hat * P_k` (`rows × k_keep`) and run two-pass MGS QR on `GP = Q_tilde R`
        // while applying `R⁻¹` to `P_k`, guaranteeing `G_hat * P_k = Q_tilde` and
        // `Q_tildeᴴ Q_tilde = I` to machine precision.
        for col in 0..k_keep {
            for c in 0..p {
                let coeff = p_mat[col * p + c];
                if coeff == T::ZERO {
                    continue;
                }

                for r in 0..rows {
                    gp[col * rows + r] =
                        Arithmetic::mul_add(g_hat[c * rows + r], coeff, gp[col * rows + r]);
                }
            }
        }

        let mut k_new = 0usize;
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for col in 0..k_keep {
            gp_col.copy_from_slice(&gp[col * rows..(col + 1) * rows]);
            p_col.copy_from_slice(&p_mat[col * p..(col + 1) * p]);

            let init_norm = norm2(&gp_col);
            if !init_norm.is_finite() || init_norm == T::Real::ZERO {
                continue;
            }

            for _pass in 0..2 {
                for i in 0..k_new {
                    let qi = &q_final[i * rows..(i + 1) * rows];
                    let pi = &p_final[i * p..(i + 1) * p];
                    let proj = dot_conj(qi, &gp_col)?;
                    if !proj.is_finite() {
                        return Ok(());
                    }
                    axpy_neg(&mut gp_col, proj, qi);
                    axpy_neg(&mut p_col, proj, pi);
                }
            }

            let rem = norm2(&gp_col);
            if !rem.is_finite() || rem <= defl_tol * init_norm {
                continue;
            }

            scale_div_in_place(&mut gp_col, rem);
            scale_div_in_place(&mut p_col, rem);

            if gp_col.iter().any(|val| !val.is_finite()) || p_col.iter().any(|val| !val.is_finite())
            {
                continue;
            }

            q_final[k_new * rows..(k_new + 1) * rows].copy_from_slice(&gp_col);
            p_final[k_new * p..(k_new + 1) * p].copy_from_slice(&p_col);
            k_new += 1;
        }

        if k_new == 0 {
            return Ok(());
        }

        // Reconstruct `U_new = W_hat * P_final` and `C_new = V_hat * Q_final` using tiled 4-way
        // BLAS-2 updates over contiguous column-major basis slabs.
        for col in 0..k_new {
            let p_c = &p_final[col * p..(col + 1) * p];
            let q_c = &q_final[col * rows..(col + 1) * rows];
            let u_dst = &mut new_u[col * n..(col + 1) * n];
            let c_dst = &mut new_c[col * n..(col + 1) * n];

            if k > 0 {
                for i in 0..k {
                    u_coeffs[i] = p_c[i].scale(d_scales[i]);
                }

                basis_axpy_add_tiled(&self.u_data, n, k, &u_coeffs[..k], u_dst);
                basis_axpy_add_tiled(&self.c_data, n, k, &q_c[..k], c_dst);
            }

            basis_axpy_add_tiled(v_basis, n, steps, &p_c[k..p], u_dst);
            basis_axpy_add_tiled(v_basis, n, steps + 1, &q_c[k..rows], c_dst);

            if u_dst.iter().any(|val| !val.is_finite()) || c_dst.iter().any(|val| !val.is_finite())
            {
                return Ok(());
            }
        }

        // Reserve `k_max * n` capacity once so warm same-operator solves never reallocate even
        // when `recycled_cols` fluctuates up to `k_max`.
        let cap_needed = k_max.saturating_mul(n);
        let total = k_new * n;

        self.u_data.clear();
        if self.u_data.capacity() < cap_needed {
            self.u_data.try_reserve_exact(cap_needed).map_err(|_| {
                SolveError::from(ShapeError::AllocationFailed {
                    elements: cap_needed,
                })
            })?;
        }
        self.u_data.extend_from_slice(&new_u[..total]);

        self.c_data.clear();
        if self.c_data.capacity() < cap_needed {
            self.c_data.try_reserve_exact(cap_needed).map_err(|_| {
                SolveError::from(ShapeError::AllocationFailed {
                    elements: cap_needed,
                })
            })?;
        }
        self.c_data.extend_from_slice(&new_c[..total]);

        self.dim = n;
        self.recycled_cols = k_new;

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Scratch requirements, blocked 4-way basis kernels, and vector helpers
// ---------------------------------------------------------------------------

#[inline]
fn n_of<T>(slice: &[T]) -> usize {
    slice.len()
}

#[inline]
fn max_recycled_dim<T: KernelScalar>(m: usize, k_target: usize) -> usize {
    if T::IS_REAL && k_target > 0 && k_target + 1 < m {
        k_target + 1
    } else {
        k_target
    }
}

fn harmonic_ritz_scratch_req<T: KernelScalar>(n: usize, m: usize, k_max: usize) -> StackReq {
    if k_max == 0 || m == 0 {
        return StackReq::EMPTY;
    }

    let p_max = m;
    let rows_max = m + 1;
    let k_slot = k_max.max(1);

    let base = StackReq::new::<T::Real>(k_slot)
        .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN));

    let qr_sub = StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
        .and(StackReq::new::<T::Real>(p_max));

    let schur_reorder = StackReq::new::<(usize, usize)>(p_max)
        .and(StackReq::new::<Complex<T::Real>>(p_max))
        .and(StackReq::new::<usize>(p_max))
        .and(StackReq::new::<bool>(p_max))
        .and(StackReq::new::<(usize, usize, bool)>(p_max));

    let schur_sub = StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
        .and(StackReq::new::<T>(p_max).or(schur_reorder));

    let recon_sub = StackReq::new_aligned::<T>(p_max * k_slot, LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(rows_max * k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(rows_max * k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(rows_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN));

    base.and(qr_sub.or(schur_sub).or(recon_sub))
}

fn full_solve_scratch_req<T: KernelScalar>(
    n: usize,
    subspace_dim: usize,
    recycle_dim: usize,
    op_precond_req: StackReq,
    include_refresh: bool,
) -> StackReq {
    let m = subspace_dim.min(n);

    if n == 0 || m == 0 {
        return StackReq::EMPTY;
    }

    let k_target = recycle_dim.min(m.saturating_sub(1));
    let k_max = max_recycled_dim::<T>(m, k_target);
    let k_slot = k_max.max(1);

    let vec_n = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let top = vec_n
        .and(vec_n)
        .and(vec_n)
        .and(vec_n)
        .and(StackReq::new_aligned::<T>((m + 1) * n, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>((m + 1) * m, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>((m + 1) * m, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot * m, LANE_ALIGN))
        .and(StackReq::new::<Givens<T>>(m))
        .and(StackReq::new_aligned::<T>(m + 1, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(m, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(m + 1, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(m + 1, LANE_ALIGN));

    let hr_req = harmonic_ritz_scratch_req::<T>(n, m, k_max);
    let sub = if include_refresh && k_max > 0 {
        let refresh_req = StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
            .and(vec_n)
            .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
            .and(op_precond_req);

        op_precond_req.or(hr_req).or(refresh_req)
    } else {
        op_precond_req.or(hr_req)
    };

    top.and(sub)
}

#[inline]
fn is_safe_dot_scale<R: KernelReal>(norm: R) -> bool {
    let lo = R::MIN_POSITIVE * R::from_f64(1e6);
    let hi = R::MAX.sqrt() * R::from_f64(1e-4);

    norm.is_finite() && norm >= lo && norm <= hi
}

/// Compute `out[c] = <basis_c, v>` (conjugate-linear in `basis_c`, linear in `v`) for `c in 0..ncols`
/// over a contiguous column-major basis slab using L1-tiled 4-column unrolled inner products so `v`
/// is loaded from memory once per tile rather than `ncols` times.
fn basis_dot_conj_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    v: &[T],
    v_norm: T::Real,
    out: &mut [T],
) -> Result<(), SolveError> {
    if ncols == 0 {
        return Ok(());
    }

    if n == 0 || v_norm == T::Real::ZERO {
        out[..ncols].fill(T::ZERO);

        return Ok(());
    }

    if !is_safe_dot_scale(v_norm) {
        for (c, slot) in out.iter_mut().enumerate().take(ncols) {
            *slot = dot_conj(&basis[c * n..(c + 1) * n], v)?;
        }

        return Ok(());
    }

    out[..ncols].fill(T::ZERO);

    for r0 in (0..n).step_by(BASIS_TILE) {
        let r_end = (r0 + BASIS_TILE).min(n);
        let len = r_end - r0;
        let v_tile = &v[r0..r_end];
        let mut c = 0usize;

        while c + 4 <= ncols {
            let b0 = &basis[c * n + r0..][..len];
            let b1 = &basis[(c + 1) * n + r0..][..len];
            let b2 = &basis[(c + 2) * n + r0..][..len];
            let b3 = &basis[(c + 3) * n + r0..][..len];

            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;

            for ((((&a0, &a1), &a2), &a3), &vr) in b0.iter().zip(b1).zip(b2).zip(b3).zip(v_tile) {
                s0 = Arithmetic::mul_add(a0.conj(), vr, s0);
                s1 = Arithmetic::mul_add(a1.conj(), vr, s1);
                s2 = Arithmetic::mul_add(a2.conj(), vr, s2);
                s3 = Arithmetic::mul_add(a3.conj(), vr, s3);
            }

            out[c] += s0;
            out[c + 1] += s1;
            out[c + 2] += s2;
            out[c + 3] += s3;
            c += 4;
        }

        while c < ncols {
            let bc = &basis[c * n + r0..][..len];
            let mut s = T::ZERO;

            for (&a, &vr) in bc.iter().zip(v_tile) {
                s = Arithmetic::mul_add(a.conj(), vr, s);
            }

            out[c] += s;
            c += 1;
        }
    }

    Ok(())
}

/// Update `dst += basis[:, 0..ncols] * coeffs[0..ncols]` using L1-tiled 4-column unrolled loops
/// over a contiguous column-major basis slab.
fn basis_axpy_add_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T],
    dst: &mut [T],
) {
    if n == 0 || ncols == 0 {
        return;
    }

    for r0 in (0..n).step_by(BASIS_TILE) {
        let r_end = (r0 + BASIS_TILE).min(n);
        let len = r_end - r0;
        let d_tile = &mut dst[r0..r_end];
        let mut c = 0usize;

        while c + 4 <= ncols {
            let a0 = coeffs[c];
            let a1 = coeffs[c + 1];
            let a2 = coeffs[c + 2];
            let a3 = coeffs[c + 3];

            if a0 != T::ZERO || a1 != T::ZERO || a2 != T::ZERO || a3 != T::ZERO {
                let b0 = &basis[c * n + r0..][..len];
                let b1 = &basis[(c + 1) * n + r0..][..len];
                let b2 = &basis[(c + 2) * n + r0..][..len];
                let b3 = &basis[(c + 3) * n + r0..][..len];

                for ((((d, &q0), &q1), &q2), &q3) in
                    d_tile.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3)
                {
                    let mut val = *d;
                    val = Arithmetic::mul_add(a0, q0, val);
                    val = Arithmetic::mul_add(a1, q1, val);
                    val = Arithmetic::mul_add(a2, q2, val);
                    val = Arithmetic::mul_add(a3, q3, val);
                    *d = val;
                }
            }

            c += 4;
        }

        while c < ncols {
            let a = coeffs[c];

            if a != T::ZERO {
                let bc = &basis[c * n + r0..][..len];

                for (d, &q) in d_tile.iter_mut().zip(bc) {
                    *d = Arithmetic::mul_add(a, q, *d);
                }
            }

            c += 1;
        }
    }
}

/// Update `dst -= basis[:, 0..ncols] * coeffs[0..ncols]` using L1-tiled 4-column unrolled loops
/// over a contiguous column-major basis slab.
fn basis_axpy_sub_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T],
    dst: &mut [T],
) {
    if n == 0 || ncols == 0 {
        return;
    }

    for r0 in (0..n).step_by(BASIS_TILE) {
        let r_end = (r0 + BASIS_TILE).min(n);
        let len = r_end - r0;
        let d_tile = &mut dst[r0..r_end];
        let mut c = 0usize;

        while c + 4 <= ncols {
            let a0 = -coeffs[c];
            let a1 = -coeffs[c + 1];
            let a2 = -coeffs[c + 2];
            let a3 = -coeffs[c + 3];

            if a0 != T::ZERO || a1 != T::ZERO || a2 != T::ZERO || a3 != T::ZERO {
                let b0 = &basis[c * n + r0..][..len];
                let b1 = &basis[(c + 1) * n + r0..][..len];
                let b2 = &basis[(c + 2) * n + r0..][..len];
                let b3 = &basis[(c + 3) * n + r0..][..len];

                for ((((d, &q0), &q1), &q2), &q3) in
                    d_tile.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3)
                {
                    let mut val = *d;
                    val = Arithmetic::mul_add(a0, q0, val);
                    val = Arithmetic::mul_add(a1, q1, val);
                    val = Arithmetic::mul_add(a2, q2, val);
                    val = Arithmetic::mul_add(a3, q3, val);
                    *d = val;
                }
            }

            c += 4;
        }

        while c < ncols {
            let a = -coeffs[c];

            if a != T::ZERO {
                let bc = &basis[c * n + r0..][..len];

                for (d, &q) in d_tile.iter_mut().zip(bc) {
                    *d = Arithmetic::mul_add(a, q, *d);
                }
            }

            c += 1;
        }
    }
}

fn validate_system<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
    op: &A,
    precond: &P,
    rhs_len: usize,
    x_len: usize,
) -> Result<usize, SolveError> {
    if op.ncols() != op.nrows() {
        return Err(SolveError::NonSquare);
    }

    let n = op.nrows();
    if precond.dim() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (precond.dim(), 1),
        });
    }

    if rhs_len != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs_len, 1),
        });
    }

    if x_len != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (x_len, 1),
        });
    }

    Ok(n)
}

fn compute_tolerance<R: KernelReal>(options: GcroDrOptions<R>, b_norm: R) -> Result<R, SolveError> {
    let rel = options.rtol * b_norm;
    if !rel.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let tol = options.atol.max(rel);
    if !tol.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok(tol)
}

fn compute_true_residual<T: KernelScalar, A: LinOp<T> + ?Sized>(
    op: &A,
    rhs: VectorView<'_, T>,
    x: VectorView<'_, T>,
    r: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    for (slot, &bi) in r.iter_mut().zip(rhs.iter()) {
        *slot = bi;
    }

    op.apply(
        x,
        VectorViewMut::from_slice(r),
        Accum::Add,
        -T::ONE,
        exec,
        stack,
    )
}

#[inline]
fn axpy_neg<T: KernelScalar>(dst: &mut [T], alpha: T, src: &[T]) {
    if alpha == T::ZERO {
        return;
    }

    let neg = -alpha;

    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = Arithmetic::mul_add(neg, s, *d);
    }
}

#[inline]
fn scale_div_slice<T: KernelScalar>(src: &[T], denom: T::Real, dst: &mut [T]) {
    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let inv = denom.recip();

    if inv.is_finite() && denom >= min_norm && inv >= min_norm {
        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = val.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = KernelScalar::div_fast(val, denom_t);
        }
    }
}

#[inline]
fn scale_div_in_place<T: KernelScalar>(v: &mut [T], denom: T::Real) {
    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let inv = denom.recip();

    if inv.is_finite() && denom >= min_norm && inv >= min_norm {
        for slot in v.iter_mut() {
            *slot = slot.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for slot in v.iter_mut() {
            *slot = KernelScalar::div_fast(*slot, denom_t);
        }
    }
}

fn solve_upper_triangular<T: KernelScalar>(
    r_mat: &[T],
    col_stride: usize,
    rhs: &[T],
    k: usize,
    y: &mut [T],
) -> Result<(), SolveError> {
    for i in (0..k).rev() {
        let mut sum = rhs[i];

        for col in (i + 1)..k {
            sum = Arithmetic::mul_add(-r_mat[col * col_stride + i], y[col], sum);
        }

        let diag = r_mat[i * col_stride + i];
        if !diag.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if diag == T::ZERO {
            return Err(SolveError::singular(i));
        }

        let yi = KernelScalar::div_fast(sum, diag);
        if !yi.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        y[i] = yi;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Self-contained small dense `m × m` QR + Schur + Reordering helpers
// ---------------------------------------------------------------------------

/// Compute thin Householder QR `A = Q * R` into `q_out` (`rows × cols`) and `r_out` (`cols × cols`)
/// for a tall `(rows × cols)` column-major matrix (`rows >= cols`) using `stack` (zero heap allocations).
fn small_householder_qr_tall_in_place<T: KernelScalar>(
    a: &[T],
    rows: usize,
    cols: usize,
    q_out: &mut [T],
    r_out: &mut [T],
    stack: &mut MemStack,
) {
    let (mut r_work, stack) = stack.make_aligned_with::<T>(rows * cols, LANE_ALIGN, |idx| a[idx]);
    let (mut v_store, stack) = stack.make_aligned_with::<T>(rows * cols, LANE_ALIGN, |_| T::ZERO);
    let (mut taus, _) = stack.make_with::<T::Real>(cols, |_| T::Real::ZERO);

    for j in 0..cols {
        let len = rows - j;
        let mut tail_sq = T::Real::ZERO;

        for r in 1..len {
            tail_sq += r_work[j * rows + j + r].abs_sq();
        }

        if tail_sq == T::Real::ZERO {
            taus[j] = T::Real::ZERO;
            continue;
        }

        let x0 = r_work[j * rows + j];
        let x0_abs = x0.abs();
        let x_norm = x0_abs.hypot(tail_sq.sqrt());
        let phase = if x0_abs == T::Real::ZERO {
            T::ONE
        } else {
            x0.scale(KernelScalar::div_fast(T::Real::ONE, x0_abs))
        };
        let beta = -phase.scale(x_norm);
        let v0 = x0 - beta;

        if v0.abs() == T::Real::ZERO {
            taus[j] = T::Real::ZERO;
            continue;
        }

        let v_col = &mut v_store[j * rows + j..j * rows + rows];
        v_col[0] = T::ONE;
        let mut v_sq = T::Real::ONE;

        for r in 1..len {
            let vr = KernelScalar::div_fast(r_work[j * rows + j + r], v0);
            v_col[r] = vr;
            v_sq += vr.abs_sq();
        }

        let tau = KernelScalar::div_fast(T::Real::from_f64(2.0), v_sq);
        taus[j] = tau;

        r_work[j * rows + j] = beta;
        for r in 1..len {
            r_work[j * rows + j + r] = T::ZERO;
        }

        for c in (j + 1)..cols {
            let mut dot = T::ZERO;

            for r in 0..len {
                dot = Arithmetic::mul_add(v_col[r].conj(), r_work[c * rows + j + r], dot);
            }

            let scaled = dot.scale(tau);

            for r in 0..len {
                r_work[c * rows + j + r] =
                    Arithmetic::mul_add(-v_col[r], scaled, r_work[c * rows + j + r]);
            }
        }
    }

    r_out[..cols * cols].fill(T::ZERO);

    for c in 0..cols {
        for r in 0..=c {
            r_out[c * cols + r] = r_work[c * rows + r];
        }
    }

    q_out[..rows * cols].fill(T::ZERO);

    for c in 0..cols {
        q_out[c * rows + c] = T::ONE;
    }

    for j in (0..cols).rev() {
        let tau = taus[j];
        if tau == T::Real::ZERO {
            continue;
        }

        let len = rows - j;
        let v_col = &v_store[j * rows + j..j * rows + rows];

        for c in j..cols {
            let mut dot = T::ZERO;

            for r in 0..len {
                dot = Arithmetic::mul_add(v_col[r].conj(), q_out[c * rows + j + r], dot);
            }

            let scaled = dot.scale(tau);

            for r in 0..len {
                q_out[c * rows + j + r] =
                    Arithmetic::mul_add(-v_col[r], scaled, q_out[c * rows + j + r]);
            }
        }
    }
}

#[inline]
fn to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
}

#[inline]
fn cmp_real<R: KernelReal>(a: R, b: R) -> core::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| {
        if a.is_nan() && b.is_nan() {
            core::cmp::Ordering::Equal
        } else if a.is_nan() {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Less
        }
    })
}

fn small_hessenberg_reduce_in_place<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
    stack: &mut MemStack,
) {
    u[..m * m].fill(T::ZERO);
    for i in 0..m {
        u[i * m + i] = T::ONE;
    }

    if m <= 2 {
        return;
    }

    let (mut v, _) = stack.make_with::<T>(m, |_| T::ZERO);

    for k in 0..(m - 2) {
        let start = k + 1;
        let len = m - start;

        let mut norm_sq = T::Real::ZERO;
        for r in 0..len {
            norm_sq += h[k * m + start + r].abs_sq();
        }
        let x_norm = norm_sq.sqrt();
        if x_norm == T::Real::ZERO {
            continue;
        }

        let alpha = h[k * m + start];
        let alpha_abs = alpha.abs();
        let phase = if alpha_abs == T::Real::ZERO {
            T::ONE
        } else {
            alpha.scale(KernelScalar::div_fast(T::Real::ONE, alpha_abs))
        };
        let beta = -phase.scale(x_norm);
        let v0 = alpha - beta;
        if v0.abs() == T::Real::ZERO {
            continue;
        }

        v[0] = T::ONE;
        let mut v_sq = T::Real::ONE;
        for r in 1..len {
            let vr = KernelScalar::div_fast(h[k * m + start + r], v0);
            v[r] = vr;
            v_sq += vr.abs_sq();
        }
        let tau = KernelScalar::div_fast(T::Real::from_f64(2.0), v_sq);

        for c in k..m {
            let mut dot = T::ZERO;
            for r in 0..len {
                dot = Arithmetic::mul_add(v[r].conj(), h[c * m + start + r], dot);
            }
            let s = dot.scale(tau);
            for r in 0..len {
                h[c * m + start + r] = Arithmetic::mul_add(-v[r], s, h[c * m + start + r]);
            }
        }
        h[k * m + start] = beta;
        for r in 1..len {
            h[k * m + start + r] = T::ZERO;
        }

        for row in 0..m {
            let mut dot = T::ZERO;
            for c in 0..len {
                dot = Arithmetic::mul_add(h[(start + c) * m + row], v[c], dot);
            }
            let s = dot.scale(tau);
            for c in 0..len {
                h[(start + c) * m + row] =
                    Arithmetic::mul_add(-s, v[c].conj(), h[(start + c) * m + row]);
            }
        }

        for row in 0..m {
            let mut dot = T::ZERO;
            for c in 0..len {
                dot = Arithmetic::mul_add(u[(start + c) * m + row], v[c], dot);
            }
            let s = dot.scale(tau);
            for c in 0..len {
                u[(start + c) * m + row] =
                    Arithmetic::mul_add(-s, v[c].conj(), u[(start + c) * m + row]);
            }
        }
    }
}

fn standardize_small_real_2x2<T: KernelScalar>(h: &mut [T], u: &mut [T], m: usize, k: usize) {
    let (rot, aa, bb, cc, dd) = lanv2_real_canonical(
        h[k * m + k].real(),
        h[(k + 1) * m + k].real(),
        h[k * m + (k + 1)].real(),
        h[(k + 1) * m + (k + 1)].real(),
    );
    let g = Givens::<T>::from_real(rot.c, rot.s);

    if !g.is_identity() {
        for c in (k + 2)..m {
            let (a, b) = g.apply_2(h[c * m + k], h[c * m + k + 1]);
            h[c * m + k] = a;
            h[c * m + k + 1] = b;
        }

        let g_adj = g.adjoint();

        for r in 0..k {
            let (a, b) = g_adj.apply_2_right(h[k * m + r], h[(k + 1) * m + r]);
            h[k * m + r] = a;
            h[(k + 1) * m + r] = b;
        }

        for r in 0..m {
            let (a, b) = g_adj.apply_2_right(u[k * m + r], u[(k + 1) * m + r]);
            u[k * m + r] = a;
            u[(k + 1) * m + r] = b;
        }
    }

    h[k * m + k] = T::from_real(aa);
    h[(k + 1) * m + k] = T::from_real(bb);
    h[k * m + (k + 1)] = T::from_real(cc);
    h[(k + 1) * m + (k + 1)] = T::from_real(dd);
}

fn householder_small_real_3<R: KernelReal>(v: &[R; 3], len: usize) -> ([R; 3], R, R) {
    let mut norm_sq = R::ZERO;
    for &entry in v.iter().take(len) {
        norm_sq += entry * entry;
    }

    let norm = norm_sq.sqrt();
    if norm == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, R::ZERO);
    }

    let alpha = if v[0] >= R::ZERO { -norm } else { norm };
    let v0 = v[0] - alpha;
    if v0 == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, alpha);
    }

    let mut refl = [R::ZERO; 3];
    refl[0] = R::ONE;
    let mut r_sq = R::ONE;

    for k in 1..len {
        refl[k] = KernelScalar::div_fast(v[k], v0);
        r_sq += refl[k] * refl[k];
    }

    let tau = KernelScalar::div_fast(R::from_f64(2.0), r_sq);
    (refl, tau, alpha)
}

fn small_schur_qr_real<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
) -> Result<(), SolveError> {
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(m.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let max_total = 60 * m.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = m.saturating_sub(1);

    while iu > 0 {
        let mut l = 0usize;

        for i in (1..=iu).rev() {
            let sub = h[(i - 1) * m + i].abs();
            if sub <= small_num {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }

            let mut tst = h[(i - 1) * m + (i - 1)].abs() + h[i * m + i].abs();
            if tst == T::Real::ZERO {
                if i >= 2 {
                    tst += h[(i - 2) * m + (i - 1)].abs();
                }
                if i + 1 < m {
                    tst += h[i * m + (i + 1)].abs();
                }
            }

            if sub <= eps * tst {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu = iu.saturating_sub(1);
            block_iter = 0;
            continue;
        }

        if l + 1 == iu {
            standardize_small_real_2x2(h, u, m, l);
            if iu < 2 {
                break;
            }
            iu -= 2;
            block_iter = 0;
            continue;
        }

        if total_iter >= max_total {
            return Err(SolveError::ConvergenceFailure);
        }
        total_iter += 1;
        block_iter += 1;

        let (s, t_det) = if block_iter.is_multiple_of(10) {
            let ex = h[(iu - 1) * m + iu].abs()
                + if iu >= 2 {
                    h[(iu - 2) * m + (iu - 1)].abs()
                } else {
                    T::Real::ZERO
                };
            let shift_a = T::Real::from_f64(0.75) * ex + h[iu * m + iu].real();
            let shift_b = -T::Real::from_f64(0.4375) * ex;
            (shift_a + shift_a, shift_a * shift_a - shift_b * ex)
        } else {
            let a = h[(iu - 1) * m + (iu - 1)].real();
            let b = h[iu * m + (iu - 1)].real();
            let c = h[(iu - 1) * m + iu].real();
            let d = h[iu * m + iu].real();
            (a + d, a * d - b * c)
        };

        let mut v = [T::Real::ZERO; 3];
        let mut start = l;

        for cand in (l..=(iu - 2)).rev() {
            let h00 = h[cand * m + cand].real();
            let h10 = h[cand * m + (cand + 1)].real();
            let h01 = h[(cand + 1) * m + cand].real();
            let h11 = h[(cand + 1) * m + (cand + 1)].real();
            let h21 = h[(cand + 1) * m + (cand + 2)].real();

            v[0] = (h00 * h00 - s * h00 + t_det) + h01 * h10;
            v[1] = h10 * (h00 + h11 - s);
            v[2] = h10 * h21;

            let scale = v[0].abs() + v[1].abs() + v[2].abs();
            if scale > T::Real::ZERO {
                let inv = KernelScalar::div_fast(T::Real::ONE, scale);
                v[0] *= inv;
                v[1] *= inv;
                v[2] *= inv;
            }

            start = cand;
            if cand == l {
                break;
            }

            let lhs = h[(cand - 1) * m + cand].abs() * (v[1].abs() + v[2].abs());
            let rhs =
                eps * v[0].abs() * (h[(cand - 1) * m + (cand - 1)].abs() + h00.abs() + h11.abs());
            if lhs <= rhs {
                break;
            }
        }

        for k in start..iu {
            let nr = (iu - k + 1).min(3);
            if k > start {
                v[0] = h[(k - 1) * m + k].real();
                v[1] = h[(k - 1) * m + (k + 1)].real();
                v[2] = if nr == 3 {
                    h[(k - 1) * m + (k + 2)].real()
                } else {
                    T::Real::ZERO
                };
            }

            let (refl, tau, alpha) = householder_small_real_3(&v, nr);
            if tau == T::Real::ZERO {
                continue;
            }

            if k > start {
                h[(k - 1) * m + k] = T::from_real(alpha);
                h[(k - 1) * m + (k + 1)] = T::ZERO;
                if nr == 3 {
                    h[(k - 1) * m + (k + 2)] = T::ZERO;
                }
            } else if start > l {
                let factor = T::Real::ONE - tau * refl[0] * refl[0];
                h[(start - 1) * m + start] = h[(start - 1) * m + start].scale(factor);
            }

            let r_end = (k + nr + 1).min(iu + 1);

            for c in k..m {
                let mut dot = T::ZERO;
                for r in 0..nr {
                    dot += h[c * m + (k + r)].scale(refl[r]);
                }
                let scaled = dot.scale(tau);
                for r in 0..nr {
                    h[c * m + (k + r)] -= scaled.scale(refl[r]);
                }
            }

            for row in 0..r_end {
                let mut dot = T::ZERO;
                for c in 0..nr {
                    dot += h[(k + c) * m + row].scale(refl[c]);
                }
                let scaled = dot.scale(tau);
                for c in 0..nr {
                    h[(k + c) * m + row] -= scaled.scale(refl[c]);
                }
            }

            for row in 0..m {
                let mut dot = T::ZERO;
                for c in 0..nr {
                    dot += u[(k + c) * m + row].scale(refl[c]);
                }
                let scaled = dot.scale(tau);
                for c in 0..nr {
                    u[(k + c) * m + row] -= scaled.scale(refl[c]);
                }
            }
        }
    }

    for c in 0..m {
        for r in (c + 2)..m {
            h[c * m + r] = T::ZERO;
        }
    }

    Ok(())
}

fn complex_sqrt_t<T: KernelScalar>(z: T) -> T {
    let re = z.real();
    let im = z.imag();
    if re == T::Real::ZERO && im == T::Real::ZERO {
        return T::ZERO;
    }

    let mag = z.abs();
    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);

    if re >= T::Real::ZERO {
        let u = ((mag + re) * half).sqrt();
        let v = if u == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im, two * u)
        };
        T::from_real_imag(u, v)
    } else {
        let v_mag = ((mag - re) * half).sqrt();
        let v = if im >= T::Real::ZERO { v_mag } else { -v_mag };
        let u = if v_mag == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), two * v_mag)
        };
        T::from_real_imag(u, v)
    }
}

fn small_schur_qr_complex<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
) -> Result<(), SolveError> {
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(m.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let half = T::Real::from_f64(0.5);
    let max_total = 60 * m.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = m.saturating_sub(1);

    while iu > 0 {
        let mut l = 0usize;

        for i in (1..=iu).rev() {
            let sub = h[(i - 1) * m + i].abs();
            if sub <= small_num {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }

            let tst = h[(i - 1) * m + (i - 1)].abs() + h[i * m + i].abs();
            if sub <= eps * tst.max(small_num) {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu = iu.saturating_sub(1);
            block_iter = 0;
            continue;
        }

        if total_iter >= max_total {
            return Err(SolveError::ConvergenceFailure);
        }
        total_iter += 1;
        block_iter += 1;

        let shift = if block_iter.is_multiple_of(10) {
            let ex = h[(iu - 1) * m + iu].abs();
            h[iu * m + iu]
                + T::from_real_imag(T::Real::from_f64(0.75) * ex, T::Real::from_f64(0.4375) * ex)
        } else {
            let a = h[(iu - 1) * m + (iu - 1)];
            let b = h[iu * m + (iu - 1)];
            let c = h[(iu - 1) * m + iu];
            let d = h[iu * m + iu];
            let tr = (a + d).scale(half);
            let diff = (a - d).scale(half);
            let disc = complex_sqrt_t(diff * diff + b * c);
            let lam1 = tr + disc;
            let lam2 = tr - disc;
            if (lam1 - d).abs() <= (lam2 - d).abs() {
                lam1
            } else {
                lam2
            }
        };

        let mut x = h[l * m + l] - shift;
        let mut y = h[l * m + (l + 1)];

        for k in l..iu {
            let (rot, r) = Givens::lartg(x, y);
            if k > l {
                h[(k - 1) * m + k] = r;
                h[(k - 1) * m + (k + 1)] = T::ZERO;
            }

            for c in k..m {
                let (a, b) = rot.apply_2(h[c * m + k], h[c * m + k + 1]);
                h[c * m + k] = a;
                h[c * m + k + 1] = b;
            }

            let rot_h = rot.adjoint();
            let row_end = (k + 3).min(iu + 1);

            for row in 0..row_end {
                let (a, b) = rot_h.apply_2_right(h[k * m + row], h[(k + 1) * m + row]);
                h[k * m + row] = a;
                h[(k + 1) * m + row] = b;
            }

            for row in 0..m {
                let (a, b) = rot_h.apply_2_right(u[k * m + row], u[(k + 1) * m + row]);
                u[k * m + row] = a;
                u[(k + 1) * m + row] = b;
            }

            if k + 1 < iu {
                x = h[k * m + (k + 1)];
                y = h[k * m + (k + 2)];
            }
        }
    }

    for c in 0..m {
        for r in (c + 1)..m {
            h[c * m + r] = T::ZERO;
        }
    }

    Ok(())
}

fn small_schur_blocks_into<T: KernelScalar>(
    t: &[T],
    m: usize,
    out: &mut [(usize, usize)],
) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;

    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            out[count] = (i, 2);
            count += 1;
            i += 2;
        } else {
            out[count] = (i, 1);
            count += 1;
            i += 1;
        }
    }

    count
}

fn small_schur_eigenvalues_into<T: KernelScalar>(t: &[T], m: usize, out: &mut [Complex<T::Real>]) {
    let half = T::Real::from_f64(0.5);
    let mut i = 0usize;

    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            let a = t[i * m + i].real();
            let b = t[(i + 1) * m + i].real();
            let c = t[i * m + (i + 1)].real();
            let d = t[(i + 1) * m + (i + 1)].real();
            let tr = (a + d) * half;
            let dh = (a - d) * half;
            let disc = dh * dh + b * c;

            if disc < T::Real::ZERO {
                let im = (-disc).sqrt();
                out[i] = Complex::from_cartesian(tr, im);
                out[i + 1] = Complex::from_cartesian(tr, -im);
            } else {
                let root = disc.sqrt();
                out[i] = Complex::from_cartesian(tr + root, T::Real::ZERO);
                out[i + 1] = Complex::from_cartesian(tr - root, T::Real::ZERO);
            }

            i += 2;
        } else {
            out[i] = to_complex(t[i * m + i]);
            i += 1;
        }
    }
}

fn solve_tiny_4x4<R: KernelReal>(
    mut a: [[R; 4]; 4],
    mut b: [R; 4],
    d: usize,
    tol: R,
) -> Option<[R; 4]> {
    let mut col_perm = [0usize, 1, 2, 3];

    for k in 0..d {
        let mut pr = k;
        let mut pc = k;
        let mut pmax = R::ZERO;

        for (r, row) in a.iter().enumerate().take(d).skip(k) {
            for (c, &val) in row.iter().enumerate().take(d).skip(k) {
                if val.abs() > pmax {
                    pmax = val.abs();
                    pr = r;
                    pc = c;
                }
            }
        }

        if !pmax.is_finite() || pmax <= tol {
            return None;
        }

        if pr != k {
            a.swap(k, pr);
            b.swap(k, pr);
        }

        if pc != k {
            for row in a.iter_mut().take(d) {
                row.swap(k, pc);
            }
            col_perm.swap(k, pc);
        }

        let diag = a[k][k];

        for r in (k + 1)..d {
            let f = KernelScalar::div_fast(a[r][k], diag);
            a[r][k] = R::ZERO;
            for c in (k + 1)..d {
                a[r][c] -= f * a[k][c];
            }
            b[r] -= f * b[k];
        }
    }

    let mut y = [R::ZERO; 4];

    for k in (0..d).rev() {
        let mut sum = b[k];
        for c in (k + 1)..d {
            sum -= a[k][c] * y[c];
        }
        y[k] = KernelScalar::div_fast(sum, a[k][k]);
        if !y[k].is_finite() {
            return None;
        }
    }

    let mut x = [R::ZERO; 4];
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }

    Some(x)
}

fn swap_small_schur_blocks<T: KernelScalar>(
    t: &mut [T],
    u: &mut [T],
    m: usize,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    if n1 == 1 && n2 == 1 {
        let t00 = t[j1 * m + j1];
        let t01 = t[(j1 + 1) * m + j1];
        let t11 = t[(j1 + 1) * m + (j1 + 1)];
        let (rot, _) = Givens::lartg(t01, t11 - t00);

        for c in j1..m {
            let (a, b) = rot.apply_2(t[c * m + j1], t[c * m + j1 + 1]);
            t[c * m + j1] = a;
            t[c * m + j1 + 1] = b;
        }

        let rot_h = rot.adjoint();

        for r in 0..=(j1 + 1) {
            let (a, b) = rot_h.apply_2_right(t[j1 * m + r], t[(j1 + 1) * m + r]);
            t[j1 * m + r] = a;
            t[(j1 + 1) * m + r] = b;
        }

        for r in 0..m {
            let (a, b) = rot_h.apply_2_right(u[j1 * m + r], u[(j1 + 1) * m + r]);
            u[j1 * m + r] = a;
            u[(j1 + 1) * m + r] = b;
        }

        t[j1 * m + (j1 + 1)] = T::ZERO;
        return Ok(());
    }

    let dim = n1 + n2;
    let d = n1 * n2;
    let mut sys = [[T::Real::ZERO; 4]; 4];
    let mut rhs = [T::Real::ZERO; 4];
    let mut lmax = T::Real::ZERO;

    for r in 0..dim {
        for c in 0..dim {
            lmax = lmax.max(t[(j1 + c) * m + (j1 + r)].abs());
        }
    }

    let tol = T::Real::EPSILON * lmax.max(T::Real::ONE) * T::Real::from_f64(16.0);

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let row = q_idx * n1 + p_idx;
            rhs[row] = t[(j1 + n1 + q_idx) * m + (j1 + p_idx)].real();

            for rr in 0..n1 {
                sys[row][q_idx * n1 + rr] += t[(j1 + rr) * m + (j1 + p_idx)].real();
            }

            for ss in 0..n2 {
                sys[row][ss * n1 + p_idx] -= t[(j1 + n1 + q_idx) * m + (j1 + n1 + ss)].real();
            }
        }
    }

    let x_vec = solve_tiny_4x4(sys, rhs, d, tol).ok_or(SolveError::ConvergenceFailure)?;

    let mut w = [[T::Real::ZERO; 2]; 4];
    let mut w_max = T::Real::ONE;

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let val = x_vec[q_idx * n1 + p_idx];
            w[p_idx][q_idx] = val;
            w_max = w_max.max(val.abs());
        }
        w[n1 + q_idx][q_idx] = -T::Real::ONE;
    }

    for row in w.iter_mut().take(dim) {
        for entry in row.iter_mut().take(n2) {
            *entry = KernelScalar::div_fast(*entry, w_max);
        }
    }

    let mut q_loc = [[T::Real::ZERO; 4]; 4];
    for (i, row) in q_loc.iter_mut().enumerate().take(dim) {
        row[i] = T::Real::ONE;
    }

    for col in 0..n2 {
        let mut nsq = T::Real::ZERO;
        for row in w.iter().take(dim).skip(col) {
            nsq += row[col] * row[col];
        }

        let nrm = nsq.sqrt();
        if nrm == T::Real::ZERO {
            continue;
        }

        let sgn = if w[col][col] >= T::Real::ZERO {
            T::Real::ONE
        } else {
            -T::Real::ONE
        };

        let mut v = [T::Real::ZERO; 4];
        v[col] = w[col][col] + sgn * nrm;
        let mut vsq = v[col] * v[col];

        for r in (col + 1)..dim {
            v[r] = w[r][col];
            vsq += v[r] * v[r];
        }

        if vsq == T::Real::ZERO {
            continue;
        }

        let beta = KernelScalar::div_fast(T::Real::from_f64(2.0), vsq);

        for c in col..n2 {
            let mut dot = T::Real::ZERO;
            for r in col..dim {
                dot += v[r] * w[r][c];
            }
            let s = beta * dot;
            for r in col..dim {
                w[r][c] -= s * v[r];
            }
        }

        for row in q_loc.iter_mut().take(dim) {
            let mut dot = T::Real::ZERO;
            for r in col..dim {
                dot += row[r] * v[r];
            }
            let s = beta * dot;
            for r in col..dim {
                row[r] -= s * v[r];
            }
        }
    }

    for c in j1..m {
        let mut tmp = [T::ZERO; 4];
        for (i, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(T::from_real(q_row[i]), t[c * m + j1 + p], acc);
            }
            *dst = acc;
        }
        for (i, &val) in tmp.iter().enumerate().take(dim) {
            t[c * m + j1 + i] = val;
        }
    }

    for r in 0..(j1 + dim) {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(t[(j1 + p) * m + r], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(dim) {
            t[(j1 + j) * m + r] = val;
        }
    }

    for r in 0..m {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(u[(j1 + p) * m + r], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(dim) {
            u[(j1 + j) * m + r] = val;
        }
    }

    for r in n2..dim {
        for c in 0..n2 {
            t[(j1 + c) * m + (j1 + r)] = T::ZERO;
        }
    }

    if T::IS_REAL {
        if n2 == 2 {
            standardize_small_real_2x2(t, u, m, j1);
        }
        if n1 == 2 {
            standardize_small_real_2x2(t, u, m, j1 + n2);
        }
    }

    Ok(())
}

/// Compute ordered Schur decomposition `S = U T Uᴴ` into `u_out`, moving up to `k_want`
/// highest-magnitude eigenvalue blocks to the top-left without splitting real `2 × 2` conjugate
/// pairs (expanding to `k_eff = k_want + 1` whenever a dominant `2 × 2` block lands at
/// `picked_dim == k_want - 1` and `k_want + 1 < subspace_dim`). Returns the retained dimension
/// `k_keep` using zero heap allocations.
fn small_schur_largest_mag_in_place<T: KernelScalar>(
    s: &mut [T],
    u_out: &mut [T],
    m: usize,
    k_want: usize,
    subspace_dim: usize,
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    small_hessenberg_reduce_in_place(s, u_out, m, stack);

    if T::IS_REAL {
        small_schur_qr_real(s, u_out, m)?;
    } else {
        small_schur_qr_complex(s, u_out, m)?;
    }

    let (mut raw_blocks, stack) = stack.make_with::<(usize, usize)>(m, |_| (0, 0));
    let (mut eigs, stack) = stack.make_with::<Complex<T::Real>>(m, |_| Complex::ZERO);
    let (mut ranked, stack) = stack.make_with::<usize>(m, |idx| idx);
    let (mut selected, stack) = stack.make_with::<bool>(m, |_| false);
    let (mut blocks, _) = stack.make_with::<(usize, usize, bool)>(m, |_| (0, 0, false));

    let num_blocks = small_schur_blocks_into(s, m, &mut raw_blocks);
    small_schur_eigenvalues_into(s, m, &mut eigs);

    // Zero-allocation stable insertion sort ranking Schur blocks by descending magnitude.
    for i in 1..num_blocks {
        let key = ranked[i];
        let ek = eigs[raw_blocks[key].0];
        let mut j = i;

        while j > 0 {
            let prev = ranked[j - 1];
            let ep = eigs[raw_blocks[prev].0];
            let ord = cmp_real(ek.abs(), ep.abs())
                .then_with(|| cmp_real(ek.im.abs(), ep.im.abs()))
                .then_with(|| cmp_real(ek.im, ep.im));

            if ord == core::cmp::Ordering::Greater {
                ranked[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }

        ranked[j] = key;
    }

    let can_expand_pair = k_want + 1 < subspace_dim;
    let mut picked_dim = 0usize;

    for &b_idx in ranked.iter().take(num_blocks) {
        if picked_dim >= k_want {
            break;
        }

        let sz = raw_blocks[b_idx].1;
        if picked_dim + sz > k_want {
            if sz == 2 && picked_dim + 2 == k_want + 1 && can_expand_pair {
                selected[b_idx] = true;
                break;
            }
            continue;
        }

        selected[b_idx] = true;
        picked_dim += sz;
    }

    for idx in 0..num_blocks {
        let (start, sz) = raw_blocks[idx];
        blocks[idx] = (start, sz, selected[idx]);
    }

    let mut target_block = 0usize;
    let mut moved_dim = 0usize;

    for b in 0..num_blocks {
        if !blocks[b].2 {
            continue;
        }

        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;

            if swap_small_schur_blocks(s, u_out, m, j1, n1, n2).is_err() {
                break;
            }

            let prev_sel = blocks[prev].2;
            let cur_sel = blocks[cur].2;
            blocks[prev] = (j1, n2, cur_sel);
            blocks[cur] = (j1 + n2, n1, prev_sel);
            cur = prev;
        }

        if cur == target_block {
            moved_dim += blocks[cur].1;
            target_block += 1;
        }
    }

    Ok(moved_dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_core::IdentityPreconditioner;
    use gemmstone_matrix::Mat;

    #[test]
    fn options_validation_enforces_invariants() {
        assert!(GcroDrOptions::<f64>::default().validate().is_ok());

        let bad_sub = GcroDrOptions::<f64>::default()
            .with_subspace_dim(0)
            .with_recycle_dim(0);
        assert!(matches!(
            bad_sub.validate(),
            Err(SolveError::InvalidOption {
                name: "subspace_dim",
                ..
            })
        ));

        let bad_rec = GcroDrOptions::<f64>::default()
            .with_subspace_dim(10)
            .with_recycle_dim(10);
        assert!(matches!(
            bad_rec.validate(),
            Err(SolveError::InvalidOption {
                name: "recycle_dim",
                ..
            })
        ));

        let bad_rtol = GcroDrOptions::<f64>::default().with_rtol(-1.0);
        assert!(matches!(
            bad_rtol.validate(),
            Err(SolveError::InvalidOption { name: "rtol", .. })
        ));
    }

    #[test]
    fn small_qr_tall_satisfies_orthonormality_and_factorization() {
        let rows = 6usize;
        let cols = 5usize;
        let mut a = vec![Complex::<f64>::ZERO; rows * cols];

        for c in 0..cols {
            for r in 0..rows {
                a[c * rows + r] = Complex::new(
                    ((r + 1) as f64) * 0.7 - ((c + 1) as f64) * 0.3,
                    ((r * c + 1) as f64) * 0.25,
                );
            }
        }

        let mut q = vec![Complex::<f64>::ZERO; rows * cols];
        let mut r = vec![Complex::<f64>::ZERO; cols * cols];
        let qr_req = StackReq::new_aligned::<Complex<f64>>(rows * cols, LANE_ALIGN)
            .and(StackReq::new_aligned::<Complex<f64>>(
                rows * cols,
                LANE_ALIGN,
            ))
            .and(StackReq::new::<f64>(cols));
        let mut qr_buf = MemBuffer::new(qr_req);

        small_householder_qr_tall_in_place(
            &a,
            rows,
            cols,
            &mut q,
            &mut r,
            MemStack::new(&mut qr_buf),
        );

        for i in 0..cols {
            for j in 0..cols {
                let mut dot = Complex::<f64>::ZERO;
                for row in 0..rows {
                    dot += q[i * rows + row].conj() * q[j * rows + row];
                }
                let expected = if i == j {
                    Complex::<f64>::ONE
                } else {
                    Complex::<f64>::ZERO
                };
                assert!((dot - expected).abs() < 1e-13);
            }
        }

        for c in 0..cols {
            for row in 0..rows {
                let mut prod = Complex::<f64>::ZERO;
                for k in 0..=c {
                    prod += q[k * rows + row] * r[c * cols + k];
                }
                assert!((prod - a[c * rows + row]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn small_system_converges_and_builds_subspace() {
        let a = Mat::from_row_major_vec(
            4,
            4,
            vec![
                4.0_f64, 1.0, 0.0, 0.2, -0.5, 5.0, 0.8, 0.0, 0.0, -0.4, 3.0, 0.5, 0.1, 0.0, -0.3,
                6.0,
            ],
        )
        .unwrap();
        let precond = IdentityPreconditioner::new(4);
        let rhs = [1.0_f64, -2.0, 3.0, 0.5];

        let mut solver = GcroDr::new(
            GcroDrOptions::default()
                .with_subspace_dim(4)
                .with_recycle_dim(2)
                .with_rtol(1e-12),
        );

        let (x, outcome) = solver
            .solve_with_outcome(&a, &precond, VectorView::from_slice(&rhs), Executor::Seq)
            .unwrap();

        assert!(outcome.is_converged());
        assert!(outcome.residual() < 1e-11);
        // `a` has smallest real eigenvalue ~3.0 followed by a complex conjugate pair ~4.5 +/- 0.5i,
        // so `recycle_dim = 2` expands cleanly to `k_eff = 3 < subspace_dim = 4`.
        assert!(solver.recycled_dim() > 0 && solver.recycled_dim() <= 3);

        let mut check = [0.0_f64; 4];
        let mut buf = MemBuffer::new(a.apply_scratch_req(Executor::Seq));
        a.apply(
            x.view(),
            VectorViewMut::from_slice(&mut check),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

        for i in 0..4 {
            assert!((check[i] - rhs[i]).abs() < 1e-11);
        }
    }
}
