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
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Complex, Elementary, ExecContext, Executor, Float, Givens, KernelReal,
    KernelScalar, LinOp, Magnitude, MemBuffer, MemStack, One, Preconditioner, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut, Zero, lanv2_real_canonical,
};
use gemmstone_matrix::Col;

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
    u_cols: Vec<Vec<T>>,
    c_cols: Vec<Vec<T>>,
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
            u_cols: Vec::new(),
            c_cols: Vec::new(),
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
        self.u_cols.clear();
        self.c_cols.clear();
    }

    /// Number of harmonic Ritz basis vectors `k` currently retained in the recycled subspace.
    #[inline]
    pub fn recycled_dim(&self) -> usize {
        self.u_cols.len()
    }

    /// Problem dimension `n` associated with the currently stored recycled subspace (`0` if empty).
    #[inline]
    pub fn subspace_problem_dim(&self) -> usize {
        self.dim
    }

    /// Borrow the `index`-th recycled preconditioned-space basis column `u_index` of `U_k`.
    #[inline]
    pub fn u_column(&self, index: usize) -> Option<&[T]> {
        self.u_cols.get(index).map(Vec::as_slice)
    }

    /// Borrow the `index`-th recycled image basis column `c_index` of `C_k` (`A M⁻¹ u_index = c_index`).
    #[inline]
    pub fn c_column(&self, index: usize) -> Option<&[T]> {
        self.c_cols.get(index).map(Vec::as_slice)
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
        mut x: VectorViewMut<'_, T>,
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

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::scratch_req(op, precond, exec))?;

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

        let mut r = vec![T::ZERO; n];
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

        let m = self.options.subspace_dim.min(n);
        let k_target = self.options.recycle_dim.min(m.saturating_sub(1));

        if self.dim != n || k_target == 0 {
            self.clear_subspace();
        } else if self.u_cols.len() > k_target {
            self.u_cols.truncate(k_target);
            self.c_cols.truncate(k_target);
        }

        let mut z = vec![T::ZERO; n];
        let mut w = vec![T::ZERO; n];
        let mut dx_u = vec![T::ZERO; n];

        // Phase 1: Refresh any stored recycled subspace for the new `(op, precond)` so
        // `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k` hold to machine precision, then project `r`.
        if !self.u_cols.is_empty() {
            if let Err(reason) =
                self.refresh_recycled_subspace(op, precond, &mut z, &mut w, exec, stack)?
            {
                return Ok(IterativeOutcome::NotConverged {
                    reason,
                    iterations: 0,
                    last_residual: init_res,
                });
            }

            if !self.u_cols.is_empty() {
                if let Err(reason) = self.project_residual_onto_recycled(
                    precond,
                    &mut r,
                    x.reborrow(),
                    &mut dx_u,
                    &mut z,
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

        // Reusable cycle workspaces sized for the worst-case cycle width `m`.
        let mut v_basis = vec![T::ZERO; (m + 1) * n];
        let mut h_raw = vec![T::ZERO; (m + 1) * m];
        let mut h_rot = vec![T::ZERO; (m + 1) * m];
        let mut b_mat = vec![T::ZERO; k_target.max(1) * m];
        let mut rotations = vec![Givens::<T>::IDENTITY; m];
        let mut g_rhs = vec![T::ZERO; m + 1];
        let mut y_v = vec![T::ZERO; m];
        let mut hy = vec![T::ZERO; m + 1];
        let mut t_u = vec![T::ZERO; k_target.max(1)];

        let mut total_iters = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;
        let mut completed_cycles = 0usize;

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

                if !self.u_cols.is_empty()
                    && let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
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

            let k = self.u_cols.len();
            let s_max = (m - k).min(self.options.max_iterations - total_iters);
            let h_stride = s_max + 1;

            // Initialize v_0 = r / ||r||_2 (maintaining strict orthogonality to C_k when k > 0).
            scale_div_slice(&r, beta, &mut v_basis[..n]);

            if k > 0 {
                let v0 = &mut v_basis[..n];

                for c_col in self.c_cols.iter().take(k) {
                    let proj = dot_conj(c_col, v0)?;
                    if !proj.is_finite() {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }
                    axpy_neg(v0, proj, c_col);
                }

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
            let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

            // Inner right-preconditioned Arnoldi cycle (standard when k == 0,
            // deflated against C_k when k > 0).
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

                // Two-pass DGKS MGS orthogonalization against [C_k, V_{0..=j}].
                let mut h_next = T::Real::ZERO;

                for pass in 0..2 {
                    for i in 0..k {
                        let proj = dot_conj(&self.c_cols[i], &w)?;
                        if !proj.is_finite() {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: total_iters,
                                last_residual: last_res,
                            });
                        }
                        b_mat[j * k + i] += proj;
                        axpy_neg(&mut w, proj, &self.c_cols[i]);
                    }

                    for i in 0..=j {
                        let vi = &v_basis[i * n..(i + 1) * n];
                        let proj = dot_conj(vi, &w)?;
                        if !proj.is_finite() {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: total_iters,
                                last_residual: last_res,
                            });
                        }
                        h_raw[j * h_stride + i] += proj;
                        axpy_neg(&mut w, proj, vi);
                    }

                    h_next = norm2(&w);
                    if !h_next.is_finite() {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    if pass == 0 && h_next >= dgks_eta * w_norm {
                        break;
                    }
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

            for (j, &yj) in y_v.iter().enumerate().take(steps) {
                let vj = &v_basis[j * n..(j + 1) * n];
                axpy_pos(&mut dx_u, yj, vj);
            }

            if k > 0 {
                for (i, slot) in t_u.iter_mut().enumerate().take(k) {
                    let mut acc = T::ZERO;

                    for (j, &yj) in y_v.iter().enumerate().take(steps) {
                        acc = Arithmetic::mul_add(b_mat[j * k + i], yj, acc);
                    }

                    *slot = acc;
                }

                for (i, &ti) in t_u.iter().enumerate().take(k) {
                    axpy_neg(&mut dx_u, ti, &self.u_cols[i]);
                }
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

            for (i, &hy_i) in hy.iter().enumerate().take(steps + 1) {
                let vi = &v_basis[i * n..(i + 1) * n];
                axpy_neg(&mut r, hy_i, vi);
            }

            // ALWAYS update the recycled harmonic Ritz subspace (both at restarts AND upon
            // convergence!) so subsequent linear systems receive the refined subspace.
            if k_target > 0 && steps > 0 {
                self.update_harmonic_ritz_subspace(
                    n,
                    &v_basis[..(steps + 1) * n],
                    &b_mat[..k * steps],
                    &h_raw,
                    h_stride,
                    steps,
                    k_target,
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
                if !self.u_cols.is_empty()
                    && let Err(reason) = self.project_residual_onto_recycled(
                        precond,
                        &mut r,
                        x.reborrow(),
                        &mut dx_u,
                        &mut z,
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
    /// `W_k = C_k R_k` via two-pass DGKS MGS while applying `R_k⁻¹` to `U_k` and deflating any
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
        let old_u = core::mem::take(&mut self.u_cols);
        self.c_cols.clear();

        let mut new_u: Vec<Vec<T>> = Vec::with_capacity(old_u.len());
        let mut new_c: Vec<Vec<T>> = Vec::with_capacity(old_u.len());
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for mut u_cand in old_u {
            exec.check_cancelled()?;

            let u_norm = norm2(&u_cand);
            if !u_norm.is_finite() {
                self.dim = 0;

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
                self.dim = 0;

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
                self.dim = 0;

                return Ok(Err(TerminationReason::NonFinite));
            }
            if w_init == T::Real::ZERO {
                continue;
            }

            // Two-pass DGKS MGS preserving `A M⁻¹ u_cand = w` at every subtraction.
            for _pass in 0..2 {
                for i in 0..new_c.len() {
                    let proj = dot_conj(&new_c[i], w)?;
                    if !proj.is_finite() {
                        self.dim = 0;

                        return Ok(Err(TerminationReason::NonFinite));
                    }
                    axpy_neg(w, proj, &new_c[i]);
                    axpy_neg(&mut u_cand, proj, &new_u[i]);
                }
            }

            let rem = norm2(w);
            if !rem.is_finite() {
                self.dim = 0;

                return Ok(Err(TerminationReason::NonFinite));
            }
            if rem <= defl_tol * w_init {
                continue;
            }

            let mut c_col = vec![T::ZERO; n];
            scale_div_slice(w, rem, &mut c_col);
            scale_div_in_place(&mut u_cand, rem);

            if u_cand.iter().any(|val| !val.is_finite()) || c_col.iter().any(|val| !val.is_finite())
            {
                continue;
            }

            new_u.push(u_cand);
            new_c.push(c_col);
        }

        if new_u.is_empty() {
            self.dim = 0;
        } else {
            self.u_cols = new_u;
            self.c_cols = new_c;
        }

        Ok(Ok(()))
    }

    /// Project residual `r` orthogonally to `C_k` (two passes) and update `x <- x + M⁻¹ U_k γ`.
    #[allow(clippy::too_many_arguments)]
    fn project_residual_onto_recycled<P: Preconditioner<T> + ?Sized>(
        &self,
        precond: &P,
        r: &mut [T],
        mut x: VectorViewMut<'_, T>,
        dx_u: &mut [T],
        z: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Result<(), TerminationReason>, SolveError> {
        let k = self.u_cols.len();
        if k == 0 {
            return Ok(Ok(()));
        }

        dx_u.fill(T::ZERO);

        for _pass in 0..2 {
            for i in 0..k {
                let gamma = dot_conj(&self.c_cols[i], r)?;
                if !gamma.is_finite() {
                    return Ok(Err(TerminationReason::NonFinite));
                }

                if gamma != T::ZERO {
                    axpy_neg(r, gamma, &self.c_cols[i]);
                    axpy_pos(dx_u, gamma, &self.u_cols[i]);
                }
            }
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
    /// subspace and update `(self.u_cols, self.c_cols)` to the `<= k_target` smallest-magnitude
    /// harmonic Ritz vectors while preserving `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k`.
    #[allow(clippy::too_many_arguments)]
    fn update_harmonic_ritz_subspace(
        &mut self,
        n: usize,
        v_basis: &[T],
        b_mat: &[T],
        h_raw: &[T],
        h_stride: usize,
        steps: usize,
        k_target: usize,
    ) -> Result<(), SolveError> {
        let k = self.u_cols.len();
        let p = k + steps;
        let rows = p + 1;

        if p == 0 || k_target == 0 {
            return Ok(());
        }

        // Compute `D_k = diag(1 / ||u_i||_2)` normalizing `U_k` for numerical conditioning.
        let mut d_scales = vec![T::Real::ONE; k];

        for i in 0..k {
            let un = norm2(&self.u_cols[i]);
            if !un.is_finite() || un == T::Real::ZERO {
                return Ok(());
            }
            d_scales[i] = KernelScalar::div_fast(T::Real::ONE, un);
        }

        // Assemble `(p + 1) × p` column-major `G_hat = [[D_k, B_s], [0, H_bar_s]]`.
        let mut g_hat = vec![T::ZERO; rows * p];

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
        let (q_g, r_g) = small_householder_qr_tall(&g_hat, rows, p);

        let mut r_norm_sq = T::Real::ZERO;
        for &entry in &r_g {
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

        // Determine invariant subspace basis `Z_k` (`p × k_keep`) for the `<= k_target`
        // largest-magnitude eigenvalues of `S = (Q_Gᴴ M_hat) R_G⁻¹` (= smallest harmonic Ritz).
        let (z_k, k_keep) = if p <= k_target {
            let mut eye = vec![T::ZERO; p * p];
            for i in 0..p {
                eye[i * p + i] = T::ONE;
            }
            (eye, p)
        } else {
            // Assemble `(p + 1) × p` matrix `M_hat = V_hatᴴ W_hat`:
            // left `k` cols: `[C_kᴴ (U_k D_k); V_{s+1}ᴴ (U_k D_k)]`,
            // right `steps` cols: `[0; [I_steps; 0]]`.
            let mut m_hat = vec![T::ZERO; rows * p];

            for j in 0..k {
                let uj = &self.u_cols[j];
                let dj = d_scales[j];

                for i in 0..k {
                    let dot = dot_conj(&self.c_cols[i], uj)?;
                    m_hat[j * rows + i] = dot.scale(dj);
                }

                for i in 0..=steps {
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let dot = dot_conj(vi, uj)?;
                    m_hat[j * rows + (k + i)] = dot.scale(dj);
                }
            }

            for j in 0..steps {
                m_hat[(k + j) * rows + (k + j)] = T::ONE;
            }

            // `A1 = Q_Gᴴ * M_hat` (`p × p`, column-major).
            let mut a1 = vec![T::ZERO; p * p];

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
            let mut s_mat = vec![T::ZERO; p * p];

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

            let Ok(ordered) = small_schur_largest_mag(&mut s_mat, p, k_target) else {
                return Ok(());
            };

            if ordered.k_keep == 0 {
                return Ok(());
            }

            (ordered.u, ordered.k_keep)
        };

        // Solve `R_G * P_k = Z_k[:, 0..k_keep]` (`p × k_keep`).
        let mut p_mat = vec![T::ZERO; p * k_keep];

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
        let mut gp = vec![T::ZERO; rows * k_keep];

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

        let mut q_final: Vec<Vec<T>> = Vec::with_capacity(k_keep);
        let mut p_final: Vec<Vec<T>> = Vec::with_capacity(k_keep);
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for col in 0..k_keep {
            let mut gp_col = gp[col * rows..(col + 1) * rows].to_vec();
            let mut p_col = p_mat[col * p..(col + 1) * p].to_vec();

            let init_norm = norm2(&gp_col);
            if !init_norm.is_finite() || init_norm == T::Real::ZERO {
                continue;
            }

            for _pass in 0..2 {
                for i in 0..q_final.len() {
                    let proj = dot_conj(&q_final[i], &gp_col)?;
                    if !proj.is_finite() {
                        return Ok(());
                    }
                    axpy_neg(&mut gp_col, proj, &q_final[i]);
                    axpy_neg(&mut p_col, proj, &p_final[i]);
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

            q_final.push(gp_col);
            p_final.push(p_col);
        }

        if q_final.is_empty() {
            return Ok(());
        }

        // Reconstruct `U_new = W_hat * P_final` and `C_new = V_hat * Q_final`.
        let k_new = q_final.len();
        let mut new_u: Vec<Vec<T>> = Vec::with_capacity(k_new);
        let mut new_c: Vec<Vec<T>> = Vec::with_capacity(k_new);

        for col in 0..k_new {
            let mut u_col = vec![T::ZERO; n];
            let p_col = &p_final[col];

            for i in 0..k {
                let coeff = p_col[i].scale(d_scales[i]);
                axpy_pos(&mut u_col, coeff, &self.u_cols[i]);
            }

            for j in 0..steps {
                let vj = &v_basis[j * n..(j + 1) * n];
                axpy_pos(&mut u_col, p_col[k + j], vj);
            }

            let mut c_col = vec![T::ZERO; n];
            let q_col = &q_final[col];

            for i in 0..k {
                axpy_pos(&mut c_col, q_col[i], &self.c_cols[i]);
            }

            for j in 0..=steps {
                let vj = &v_basis[j * n..(j + 1) * n];
                axpy_pos(&mut c_col, q_col[k + j], vj);
            }

            if u_col.iter().any(|val| !val.is_finite()) || c_col.iter().any(|val| !val.is_finite())
            {
                return Ok(());
            }

            new_u.push(u_col);
            new_c.push(c_col);
        }

        self.dim = n;
        self.u_cols = new_u;
        self.c_cols = new_c;

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Vector, residual, and tolerance helpers
// ---------------------------------------------------------------------------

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
fn axpy_pos<T: KernelScalar>(dst: &mut [T], alpha: T, src: &[T]) {
    if alpha == T::ZERO {
        return;
    }

    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = Arithmetic::mul_add(alpha, s, *d);
    }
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

/// Compute thin Householder QR `A = Q * R` for a tall `(rows × cols)` column-major matrix
/// with `rows >= cols`. Returns `(Q (rows × cols), R (cols × cols))`.
fn small_householder_qr_tall<T: KernelScalar>(
    a: &[T],
    rows: usize,
    cols: usize,
) -> (Vec<T>, Vec<T>) {
    let mut r_work = a.to_vec();
    let mut v_store = vec![T::ZERO; rows * cols];
    let mut taus = vec![T::Real::ZERO; cols];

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

    let mut r_out = vec![T::ZERO; cols * cols];

    for c in 0..cols {
        for r in 0..=c {
            r_out[c * cols + r] = r_work[c * rows + r];
        }
    }

    let mut q_out = vec![T::ZERO; rows * cols];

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

    (q_out, r_out)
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

fn small_hessenberg_reduce<T: KernelScalar>(h: &mut [T], m: usize) -> Vec<T> {
    let mut u = vec![T::ZERO; m * m];
    for i in 0..m {
        u[i * m + i] = T::ONE;
    }

    if m <= 2 {
        return u;
    }

    let mut v = vec![T::ZERO; m];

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

    u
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

fn small_schur_blocks<T: KernelScalar>(t: &[T], m: usize) -> Vec<(usize, usize)> {
    let mut blocks = Vec::with_capacity(m);
    let mut i = 0usize;

    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }

    blocks
}

fn small_schur_eigenvalues<T: KernelScalar>(t: &[T], m: usize) -> Vec<Complex<T::Real>> {
    let mut out = Vec::with_capacity(m);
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
                out.push(Complex::from_cartesian(tr, im));
                out.push(Complex::from_cartesian(tr, -im));
            } else {
                let root = disc.sqrt();
                out.push(Complex::from_cartesian(tr + root, T::Real::ZERO));
                out.push(Complex::from_cartesian(tr - root, T::Real::ZERO));
            }

            i += 2;
        } else {
            out.push(to_complex(t[i * m + i]));
            i += 1;
        }
    }

    out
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

struct SmallOrderedSchur<T: KernelScalar> {
    u: Vec<T>,
    k_keep: usize,
}

/// Compute ordered Schur decomposition `S = U T Uᴴ`, moving up to `k_want` highest-magnitude
/// eigenvalue blocks (respecting real `2 × 2` conjugate pairs without splitting) to the top-left.
fn small_schur_largest_mag<T: KernelScalar>(
    s: &mut [T],
    m: usize,
    k_want: usize,
) -> Result<SmallOrderedSchur<T>, SolveError> {
    let mut u = small_hessenberg_reduce(s, m);

    if T::IS_REAL {
        small_schur_qr_real(s, &mut u, m)?;
    } else {
        small_schur_qr_complex(s, &mut u, m)?;
    }

    let raw_blocks = small_schur_blocks(s, m);
    let eigs = small_schur_eigenvalues(s, m);

    let mut ranked: Vec<usize> = (0..raw_blocks.len()).collect();
    ranked.sort_by(|&a, &b| {
        let ea = eigs[raw_blocks[a].0];
        let eb = eigs[raw_blocks[b].0];
        cmp_real(eb.abs(), ea.abs())
            .then_with(|| cmp_real(eb.im.abs(), ea.im.abs()))
            .then_with(|| cmp_real(eb.im, ea.im))
    });

    let mut selected = vec![false; raw_blocks.len()];
    let mut picked_dim = 0usize;

    for &b_idx in &ranked {
        if picked_dim >= k_want {
            break;
        }

        let sz = raw_blocks[b_idx].1;
        if picked_dim + sz > k_want {
            continue;
        }

        selected[b_idx] = true;
        picked_dim += sz;
    }

    let mut blocks: Vec<(usize, usize, bool)> = raw_blocks
        .into_iter()
        .enumerate()
        .map(|(idx, (start, sz))| (start, sz, selected[idx]))
        .collect();

    let mut target_block = 0usize;
    let mut moved_dim = 0usize;

    for b in 0..blocks.len() {
        if !blocks[b].2 {
            continue;
        }

        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;

            if swap_small_schur_blocks(s, &mut u, m, j1, n1, n2).is_err() {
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

    Ok(SmallOrderedSchur {
        u,
        k_keep: moved_dim,
    })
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

        let (q, r) = small_householder_qr_tall(&a, rows, cols);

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
        assert!(solver.recycled_dim() > 0 && solver.recycled_dim() <= 2);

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
