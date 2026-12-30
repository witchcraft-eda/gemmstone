//! Deflated and Recycled Preconditioned MINRES (`R-MINRES`, Wang–de Sturler–Paulino) for
//! sequences of symmetric/Hermitian **indefinite** linear systems `A_s x_s = b_s` with an SPD/HPD
//! preconditioner `M`.
//!
//! Maintains a compact `M⁻¹`-orthonormal recycled image subspace `(U_k, C_k = A U_k,
//! C̃_k = M⁻¹ C_k)` satisfying `C_kᴴ C̃_k = I_k`:
//! - Performs optimal initial residual projection minimizing `‖r_0‖_{M⁻¹}` over `x_0 + span(U_k)`.
//! - Runs deflated preconditioned 3-term Lanczos (`A Z_m = C_k B_m + V_{m+1} T_m`) with
//!   decoupled incremental Givens QR minimization (`x = x_0 + Z_m y - U_k (B_m y)`).
//! - Extracts smallest-magnitude **harmonic Ritz** vectors closest to `0` (on both positive and
//!   negative sides of the indefinite spectrum!) via the small generalized Hermitian eigenproblem
//!   `(Wᴴ A W) g = ν (Hᴴ H) g` sorted by descending `|ν|`.
//! - Performs **adaptive Ritz-staleness detection & refresh** on shifted matrices, with **zero
//!   warm-loop heap allocations (`alloc_count == 0`)** over [`MemStack`].
#![forbid(unsafe_code)]

use crate::recycle_la::small_generalized_hermitian_eig;
use crate::{
    IterativeOptions, IterativeOutcome, MaxGain, StoppingNorm, TerminationReason,
    check_hermitian_positive, inner_product as dot_conj, inner_product_scaled_with_norms, norm2,
    stopping_norm, view_stopping_norm,
};
use alloc::vec::Vec;
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Accum, Arithmetic, Elementary, ExecContext, Executor, Float, KernelReal, KernelScalar,
    LANE_ALIGN, LinOp, Magnitude, MemBuffer, MemStack, One, Preconditioner, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut, Zero,
};

#[inline]
fn real_givens_ortho<R: KernelReal>(a: R, b: R) -> (R, R, R) {
    if b == R::ZERO {
        let c = if a >= R::ZERO { R::ONE } else { -R::ONE };
        return (c, R::ZERO, a.abs());
    }

    if a == R::ZERO {
        let s = if b >= R::ZERO { R::ONE } else { -R::ONE };
        return (R::ZERO, s, b.abs());
    }

    let rho = a.hypot(b);
    let c = KernelScalar::div_fast(a, rho);
    let s = KernelScalar::div_fast(b, rho);

    (c, s, rho)
}

/// Configuration options for [`RecycledMinres`] (`R-MINRES`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecycledMinresOptions<R: KernelReal> {
    /// Maximum number of Lanczos/MINRES iterations per solve (default `1000`).
    pub max_iterations: usize,
    /// Relative residual tolerance `||b - A x|| <= max(atol, rtol * ||b||)` (default `sqrt(eps)`).
    pub rtol: R,
    /// Absolute residual tolerance floor (default `0`).
    pub atol: R,
    /// Maximum number of harmonic Ritz vectors `k` retained across sequential solves (default `10`).
    pub recycle_dim: usize,
    /// Lanczos window length `s` recorded for harmonic Ritz extraction (default `24`).
    pub window_size: usize,
    /// Maximum allowed relative Ritz residual `||A u - θ u|| / ||A u||` before a recycled vector
    /// is considered stale and pruned/refreshed (default `0.75`).
    pub staleness_threshold: R,
    /// Residual norm used for stopping checks (default [`StoppingNorm::L2`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub norm: StoppingNorm,
}

impl<R: KernelReal> Default for RecycledMinresOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            rtol: R::EPSILON.sqrt(),
            atol: R::ZERO,
            recycle_dim: 10,
            window_size: 24,
            staleness_threshold: R::from_f64(0.75),
            norm: StoppingNorm::L2,
        }
    }
}

impl<R: KernelReal> RecycledMinresOptions<R> {
    /// Return a copy with `max_iterations` updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Return a copy with `rtol` updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.rtol = rtol;
        self
    }

    /// Return a copy with `atol` updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.atol = atol;
        self
    }

    /// Return a copy with `recycle_dim` (`k`) updated.
    #[inline]
    pub fn with_recycle_dim(mut self, recycle_dim: usize) -> Self {
        self.recycle_dim = recycle_dim;
        self
    }

    /// Return a copy with `window_size` (`s`) updated.
    #[inline]
    pub fn with_window_size(mut self, window_size: usize) -> Self {
        self.window_size = window_size;
        self
    }

    /// Return a copy with `staleness_threshold` updated.
    #[inline]
    pub fn with_staleness_threshold(mut self, threshold: R) -> Self {
        self.staleness_threshold = threshold;
        self
    }

    /// Return a copy with `norm` updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Validate all option fields before solving.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if tolerances or staleness threshold are negative or
    /// non-finite, or if `recycle_dim > 0` and `window_size == 0`.
    pub fn validate(&self) -> Result<(), SolveError> {
        for (name, val) in [
            ("rtol", self.rtol),
            ("atol", self.atol),
            ("staleness_threshold", self.staleness_threshold),
        ] {
            if !val.is_finite() || val < R::ZERO {
                return Err(SolveError::InvalidOption {
                    name,
                    requirement: "finite and nonnegative",
                });
            }
        }

        if self.recycle_dim > 0 && self.window_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "window_size",
                requirement: "at least one when recycle_dim > 0",
            });
        }

        Ok(())
    }
}

/// Per-solve convergence and recycling diagnostics returned by [`RecycledMinres`].
#[must_use = "check outcome convergence before using the iterate"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecycledMinresReport<R: KernelReal> {
    /// Standard Krylov convergence outcome (`Converged` or `NotConverged`).
    pub outcome: IterativeOutcome<R>,
    /// Active recycled subspace dimension retained after this solve.
    pub recycled_dim: usize,
    /// Number of stale recycled vectors pruned during the adaptive staleness check.
    pub pruned_stale_vectors: usize,
    /// `true` if the adaptive staleness check detected severe operator shift and refreshed the
    /// recycled subspace.
    pub subspace_refreshed: bool,
}

/// Deflated and Recycled Preconditioned MINRES (`R-MINRES`) solver for sequences of
/// symmetric/Hermitian indefinite linear systems.
#[derive(Clone, Debug)]
pub struct RecycledMinres<T: KernelScalar> {
    dim: usize,
    recycled_cols: usize,
    u_data: Vec<T>,
    c_data: Vec<T>,
    ct_data: Vec<T>,
    options: RecycledMinresOptions<T::Real>,
}

impl<T: KernelScalar> Default for RecycledMinres<T> {
    #[inline]
    fn default() -> Self {
        Self::new(RecycledMinresOptions::default())
    }
}

impl<T: KernelScalar> RecycledMinres<T> {
    /// Construct a new [`RecycledMinres`] solver with an empty recycle subspace.
    #[inline]
    pub fn new(options: RecycledMinresOptions<T::Real>) -> Self {
        Self {
            dim: 0,
            recycled_cols: 0,
            u_data: Vec::new(),
            c_data: Vec::new(),
            ct_data: Vec::new(),
            options,
        }
    }

    /// Construct a [`RecycledMinres`] pre-sized for operator dimension `dim` so subsequent solves
    /// perform **zero heap allocations (`alloc_count == 0`)**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid or [`SolveError::OutOfRange`]
    /// if capacity overflows `usize`.
    pub fn with_capacity(
        dim: usize,
        options: RecycledMinresOptions<T::Real>,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        let mut solver = Self::new(options);
        solver.prepare(dim)?;

        Ok(solver)
    }

    /// Pre-allocate internal recycled basis storage for operator dimension `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `dim * recycle_dim` overflows `usize`.
    pub fn prepare(&mut self, dim: usize) -> Result<(), SolveError> {
        let cap = dim
            .checked_mul(self.options.recycle_dim)
            .ok_or(SolveError::OutOfRange)?;

        if self.dim != dim {
            self.recycled_cols = 0;
            self.dim = dim;
        }

        if self.u_data.len() < cap {
            self.u_data.resize(cap, T::ZERO);
            self.c_data.resize(cap, T::ZERO);
            self.ct_data.resize(cap, T::ZERO);
        }

        Ok(())
    }

    /// Active options.
    #[inline]
    pub fn options(&self) -> RecycledMinresOptions<T::Real> {
        self.options
    }

    /// Current number of active recycled vectors `k`.
    #[inline]
    pub fn recycled_dim(&self) -> usize {
        self.recycled_cols
    }

    /// Clear all recycled vectors while preserving pre-allocated buffer capacity.
    #[inline]
    pub fn clear_subspace(&mut self) {
        self.recycled_cols = 0;
    }

    /// Exact transient scratch required by [`Self::solve_in_place`] for zero-allocation execution.
    pub fn scratch_req<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &self,
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let k_cap = self.options.recycle_dim.max(1);
        let s_cap = self.options.window_size.max(1);
        let m_cap = k_cap + s_cap;
        let rows_h = m_cap + 1;

        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let lanczos_vecs = v.and(v).and(v).and(v).and(v).and(v).and(v).and(v).and(v);
        let win_v = StackReq::new_aligned::<T>((s_cap + 1).saturating_mul(n), LANE_ALIGN);
        let win_vecs = win_v.and(win_v);
        let b_mat_req = StackReq::new_aligned::<T>(k_cap.saturating_mul(s_cap), LANE_ALIGN);
        let tri_v = StackReq::new_aligned::<T::Real>(s_cap + 2, LANE_ALIGN);
        let tri_req = tri_v.and(tri_v);
        let dv = StackReq::new_aligned::<T>(k_cap, LANE_ALIGN);
        let d_vecs = dv.and(dv).and(dv).and(dv).and(dv);

        let kn = StackReq::new_aligned::<T>(k_cap.saturating_mul(n), LANE_ALIGN);
        let refresh_req = kn.and(kn).and(kn).and(v).and(v).and(v).and(dv);

        let mm = StackReq::new_aligned::<T>(m_cap.saturating_mul(m_cap), LANE_ALIGN);
        let harmonic_req = StackReq::new_aligned::<T>(rows_h.saturating_mul(m_cap), LANE_ALIGN)
            .and(mm)
            .and(mm)
            .and(mm)
            .and(mm)
            .and(mm)
            .and(mm)
            .and(StackReq::new_aligned::<T::Real>(m_cap, LANE_ALIGN))
            .and(StackReq::new_aligned::<usize>(m_cap, LANE_ALIGN))
            .and(StackReq::new_aligned::<T>(
                rows_h.saturating_mul(k_cap),
                LANE_ALIGN,
            ))
            .and(kn)
            .and(kn)
            .and(kn);

        let op_sub = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec));

        lanczos_vecs
            .and(win_vecs)
            .and(b_mat_req)
            .and(tri_req)
            .and(d_vecs)
            .and(refresh_req.or(harmonic_req).or(op_sub))
    }

    /// Solve `op * x = rhs` in place for symmetric/Hermitian (possibly indefinite) `op` with
    /// SPD/HPD preconditioner `precond`, updating the recycled harmonic Ritz subspace for
    /// subsequent solves.
    ///
    /// Performs **zero heap allocations (`alloc_count == 0`)** when [`Self::prepare`] (or
    /// [`Self::with_capacity`]) has already sized the solver for `op.nrows()` and `ctx` provides
    /// sufficient fixed scratch from [`Self::scratch_req`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if options, dimensions, scratch size, cancellation, or operator
    /// application fail.
    pub fn solve_in_place<'s, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        ctx: impl Into<ExecContext<'s>>,
    ) -> Result<RecycledMinresReport<T::Real>, SolveError> {
        let mut ctx = ctx.into();
        let exec = ctx.exec;
        exec.check_cancelled()?;
        self.options.validate()?;

        let n = op.nrows();

        if op.ncols() != n {
            return Err(SolveError::NonSquare);
        }

        if precond.dim() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (precond.dim(), precond.dim()),
            });
        }

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if n == 0 {
            return Ok(RecycledMinresReport {
                outcome: IterativeOutcome::Converged {
                    iterations: 0,
                    residual: T::Real::ZERO,
                },
                recycled_dim: 0,
                pruned_stale_vectors: 0,
                subspace_refreshed: false,
            });
        }

        self.prepare(n)?;
        let req = self.scratch_req(op, precond, exec);
        let stack = ctx.scratch.try_as_stack(req)?;

        let b_norm = view_stopping_norm(rhs, self.options.norm);

        if !b_norm.is_finite()
            || rhs.iter().any(|v| !v.is_finite())
            || x.as_view().iter().any(|v| !v.is_finite())
        {
            return Ok(RecycledMinresReport {
                outcome: IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: T::Real::from_f64(f64::NAN),
                },
                recycled_dim: self.recycled_cols,
                pruned_stale_vectors: 0,
                subspace_refreshed: false,
            });
        }

        let iter_opts = IterativeOptions {
            max_iterations: self.options.max_iterations,
            rtol: self.options.rtol,
            atol: self.options.atol,
            restart: 1,
            norm: self.options.norm,
        };
        let tol = crate::plan::compute_tolerance(iter_opts, b_norm)?;

        let k_cap = self.options.recycle_dim.max(1);
        let s_cap = self.options.window_size.max(1);

        let (mut v_prev, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut v_cur, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i]);
        let (mut z_cur, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_vec, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z_next, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_dir2, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_dir1, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_dir0, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut r_true, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let (mut v_win, stack) =
            stack.make_aligned_with::<T>((s_cap + 1) * n, LANE_ALIGN, |_| T::ZERO);
        let (mut z_win, stack) =
            stack.make_aligned_with::<T>((s_cap + 1) * n, LANE_ALIGN, |_| T::ZERO);
        let (mut b_mat, stack) =
            stack.make_aligned_with::<T>(k_cap * s_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut alphas, stack) =
            stack.make_aligned_with::<T::Real>(s_cap + 2, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut betas, stack) =
            stack.make_aligned_with::<T::Real>(s_cap + 2, LANE_ALIGN, |_| T::Real::ZERO);

        let (mut d_coeff, stack) = stack.make_aligned_with::<T>(k_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut d_dir2, stack) = stack.make_aligned_with::<T>(k_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut d_dir1, stack) = stack.make_aligned_with::<T>(k_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut d_dir0, stack) = stack.make_aligned_with::<T>(k_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut b_col, stack) = stack.make_aligned_with::<T>(k_cap, LANE_ALIGN, |_| T::ZERO);

        // 1. Refresh existing recycled subspace with adaptive Ritz-staleness check.
        let (pruned_stale_vectors, subspace_refreshed) = if self.recycled_cols > 0 {
            self.refresh_subspace_with_staleness(op, precond, &mut r_true, exec, stack)?
        } else {
            (0, false)
        };

        let sqrt_n = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE).sqrt();
        let mut max_precond_gain: MaxGain<T::Real> = None;
        let mut total_iters = 0usize;
        let mut res_norm: T::Real;
        let final_outcome;
        let check_interval = 4usize;

        'cycle: loop {
            let k = self.recycled_cols;

            // Compute residual v_cur = b - A x, z_cur = M^{-1} v_cur, and optimal M^{-1}-orthogonal
            // projection onto C_k = A U_k.
            for i in 0..n {
                v_cur[i] = rhs[i];
            }

            op.apply(
                x.as_view(),
                VectorViewMut::from_slice(&mut v_cur),
                Accum::Add,
                -T::ONE,
                exec,
                stack,
            )?;

            precond.apply(
                VectorView::from_slice(&v_cur),
                VectorViewMut::from_slice(&mut z_cur),
                exec,
                stack,
            )?;

            if z_cur.iter().any(|val| !val.is_finite()) {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: T::Real::from_f64(f64::NAN),
                };
                break 'cycle;
            }

            if k > 0 {
                for _pass in 0..2 {
                    for j in 0..k {
                        b_col[j] = dot_conj(&self.ct_data[j * n..(j + 1) * n], &v_cur)?;
                    }

                    for j in 0..k {
                        let g = b_col[j];

                        if g == T::ZERO {
                            continue;
                        }

                        let u_col = &self.u_data[j * n..(j + 1) * n];
                        let c_col = &self.c_data[j * n..(j + 1) * n];
                        let ct_col = &self.ct_data[j * n..(j + 1) * n];

                        for i in 0..n {
                            x[i] = Arithmetic::mul_add(g, u_col[i], x[i]);
                            v_cur[i] = Arithmetic::mul_add(-g, c_col[i], v_cur[i]);
                            z_cur[i] = Arithmetic::mul_add(-g, ct_col[i], z_cur[i]);
                        }
                    }
                }
            }

            res_norm = stopping_norm(&v_cur, self.options.norm);

            if !res_norm.is_finite() {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: res_norm,
                };
                break 'cycle;
            }

            if res_norm <= tol {
                final_outcome = IterativeOutcome::Converged {
                    iterations: total_iters,
                    residual: res_norm,
                };
                break 'cycle;
            }

            if total_iters >= self.options.max_iterations {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::MaxIterations,
                    iterations: total_iters,
                    last_residual: res_norm,
                };
                break 'cycle;
            }

            let (vz0, v0_inf, z0_inf) = inner_product_scaled_with_norms(&v_cur, &z_cur)?;

            if !vz0.is_finite() {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: res_norm,
                };
                break 'cycle;
            }

            if !check_hermitian_positive(vz0, v0_inf, z0_inf, sqrt_n, &mut max_precond_gain) {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: total_iters,
                    last_residual: res_norm,
                };
                break 'cycle;
            }

            let beta1 = vz0
                .scale
                .product(Scaled::new(vz0.mantissa.real()))
                .sqrt()
                .rounded();

            if !beta1.is_finite() || beta1 <= T::Real::ZERO {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: total_iters,
                    last_residual: res_norm,
                };
                break 'cycle;
            }

            let inv_beta1 = KernelScalar::div_fast(T::Real::ONE, beta1);

            for i in 0..n {
                v_cur[i] = v_cur[i].scale(inv_beta1);
                z_cur[i] = z_cur[i].scale(inv_beta1);
            }

            v_prev.fill(T::ZERO);
            w_dir2.fill(T::ZERO);
            w_dir1.fill(T::ZERO);
            w_dir0.fill(T::ZERO);
            d_coeff[..k].fill(T::ZERO);
            d_dir2[..k].fill(T::ZERO);
            d_dir1[..k].fill(T::ZERO);
            d_dir0[..k].fill(T::ZERO);

            if self.options.recycle_dim > 0 {
                v_win[..n].copy_from_slice(&v_cur);
                z_win[..n].copy_from_slice(&z_cur);
                betas[0] = beta1;
            }

            let mut beta_prev = T::Real::ZERO;
            let mut c_old = T::Real::ONE;
            let mut s_old = T::Real::ZERO;
            let mut c_cur = T::Real::ONE;
            let mut s_cur = T::Real::ZERO;
            let mut phi_bar = beta1;
            let mut win_steps = 0usize;
            let cycle_limit = if self.options.recycle_dim > 0 && k < self.options.recycle_dim {
                s_cap.min(self.options.max_iterations - total_iters)
            } else {
                self.options.max_iterations - total_iters
            };

            for step in 1..=cycle_limit {
                exec.check_cancelled()?;
                total_iters += 1;

                op.apply(
                    VectorView::from_slice(&z_cur),
                    VectorViewMut::from_slice(&mut w_vec),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                if beta_prev != T::Real::ZERO {
                    let bp_t = T::from_real(beta_prev);

                    for i in 0..n {
                        w_vec[i] = Arithmetic::mul_add(-bp_t, v_prev[i], w_vec[i]);
                    }
                }

                // Deflate w against C_k in M^{-1}-inner product (recording b_j = C̃^H w).
                b_col[..k].fill(T::ZERO);

                if k > 0 {
                    for _pass in 0..2 {
                        for j in 0..k {
                            let g = dot_conj(&self.ct_data[j * n..(j + 1) * n], &w_vec)?;
                            b_col[j] += g;

                            if g != T::ZERO {
                                let c_col = &self.c_data[j * n..(j + 1) * n];

                                for i in 0..n {
                                    w_vec[i] = Arithmetic::mul_add(-g, c_col[i], w_vec[i]);
                                }
                            }
                        }
                    }
                }

                let alpha_j = dot_conj(&z_cur, &w_vec)?.real();

                if !alpha_j.is_finite() {
                    final_outcome = IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: res_norm,
                    };
                    break 'cycle;
                }

                let alpha_t = T::from_real(alpha_j);

                for i in 0..n {
                    w_vec[i] = Arithmetic::mul_add(-alpha_t, v_cur[i], w_vec[i]);
                }

                // Re-deflate w_vec against C_k to prevent roundoff drift into span(C_k) across
                // long indefinite solves (preserving M^{-1}-orthogonality without extra allocs).
                if k > 0 {
                    for j in 0..k {
                        let g = dot_conj(&self.ct_data[j * n..(j + 1) * n], &w_vec)?;

                        if g != T::ZERO {
                            let c_col = &self.c_data[j * n..(j + 1) * n];

                            for i in 0..n {
                                w_vec[i] = Arithmetic::mul_add(-g, c_col[i], w_vec[i]);
                            }
                        }
                    }
                }

                precond.apply(
                    VectorView::from_slice(&w_vec),
                    VectorViewMut::from_slice(&mut z_next),
                    exec,
                    stack,
                )?;

                if z_next.iter().any(|val| !val.is_finite()) {
                    final_outcome = IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: res_norm,
                    };
                    break 'cycle;
                }

                let (wz, w_inf, zn_inf) = inner_product_scaled_with_norms(&w_vec, &z_next)?;

                if !wz.is_finite() {
                    final_outcome = IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: res_norm,
                    };
                    break 'cycle;
                }

                let beta_next = if wz.is_zero() || wz.mantissa.real() <= T::Real::ZERO {
                    if wz.mantissa.real()
                        < -T::Real::EPSILON * w_inf * zn_inf * T::Real::from_f64(1024.0)
                    {
                        final_outcome = IterativeOutcome::NotConverged {
                            reason: TerminationReason::NotPositiveDefinite,
                            iterations: total_iters,
                            last_residual: res_norm,
                        };
                        break 'cycle;
                    }

                    T::Real::ZERO
                } else {
                    wz.scale
                        .product(Scaled::new(wz.mantissa.real()))
                        .sqrt()
                        .rounded()
                };

                // Record into harmonic Ritz window.
                if self.options.recycle_dim > 0 && win_steps < s_cap {
                    alphas[win_steps] = alpha_j;
                    betas[win_steps + 1] = beta_next;

                    for j in 0..k {
                        b_mat[win_steps * k + j] = b_col[j];
                    }

                    let next_off = (win_steps + 1) * n;

                    if beta_next > T::Real::ZERO {
                        let inv_bn = KernelScalar::div_fast(T::Real::ONE, beta_next);

                        for i in 0..n {
                            v_win[next_off + i] = w_vec[i].scale(inv_bn);
                            z_win[next_off + i] = z_next[i].scale(inv_bn);
                        }
                    } else {
                        v_win[next_off..next_off + n].fill(T::ZERO);
                        z_win[next_off..next_off + n].fill(T::ZERO);
                    }

                    win_steps += 1;
                }

                let eps_j = s_old * beta_prev;
                let delta1 = c_old * beta_prev;
                let gamma_j = c_cur * delta1 + s_cur * alpha_j;
                let delta2 = -s_cur * delta1 + c_cur * alpha_j;
                let (c_new, s_new, rho_j) = real_givens_ortho(delta2, beta_next);

                if !rho_j.is_finite() || rho_j == T::Real::ZERO {
                    final_outcome = IterativeOutcome::NotConverged {
                        reason: TerminationReason::Breakdown,
                        iterations: total_iters,
                        last_residual: res_norm,
                    };
                    break 'cycle;
                }

                let inv_rho = KernelScalar::div_fast(T::Real::ONE, rho_j);
                let phi_j = c_new * phi_bar;
                phi_bar = -s_new * phi_bar;

                let g_t = T::from_real(gamma_j);
                let e_t = T::from_real(eps_j);
                let phi_t = T::from_real(phi_j);

                for i in 0..n {
                    let num = z_cur[i] - g_t * w_dir1[i] - e_t * w_dir2[i];
                    let wd = num.scale(inv_rho);
                    w_dir0[i] = wd;
                    x[i] = Arithmetic::mul_add(phi_t, wd, x[i]);
                }

                for j in 0..k {
                    let num = b_col[j] - g_t * d_dir1[j] - e_t * d_dir2[j];
                    let dd = num.scale(inv_rho);
                    d_dir0[j] = dd;
                    d_coeff[j] = Arithmetic::mul_add(-phi_t, dd, d_coeff[j]);
                }

                w_dir2.copy_from_slice(&w_dir1);
                w_dir1.copy_from_slice(&w_dir0);
                d_dir2[..k].copy_from_slice(&d_dir1[..k]);
                d_dir1[..k].copy_from_slice(&d_dir0[..k]);

                c_old = c_cur;
                s_old = s_cur;
                c_cur = c_new;
                s_cur = s_new;

                let est_ratio = KernelScalar::div_fast(phi_bar.abs(), beta1);
                let should_check = beta_next == T::Real::ZERO
                    || est_ratio <= self.options.rtol * T::Real::from_f64(1.5)
                    || step == cycle_limit
                    || step.is_multiple_of(check_interval);

                if should_check {
                    for i in 0..n {
                        r_true[i] = x[i];
                    }

                    for j in 0..k {
                        let dc = d_coeff[j];

                        if dc == T::ZERO {
                            continue;
                        }

                        let u_col = &self.u_data[j * n..(j + 1) * n];

                        for i in 0..n {
                            r_true[i] = Arithmetic::mul_add(dc, u_col[i], r_true[i]);
                        }
                    }

                    for i in 0..n {
                        w_dir0[i] = rhs[i];
                    }

                    op.apply(
                        VectorView::from_slice(&r_true),
                        VectorViewMut::from_slice(&mut w_dir0),
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                    res_norm = stopping_norm(&w_dir0, self.options.norm);

                    if !res_norm.is_finite() {
                        final_outcome = IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: res_norm,
                        };
                        break 'cycle;
                    }

                    if res_norm <= tol {
                        for i in 0..n {
                            x[i] = r_true[i];
                        }

                        d_coeff[..k].fill(T::ZERO);

                        if self.options.recycle_dim > 0 && win_steps > 0 {
                            self.update_harmonic_ritz_subspace(
                                &v_win, &z_win, &b_mat, &alphas, &betas, win_steps, stack,
                            )?;
                        }

                        final_outcome = IterativeOutcome::Converged {
                            iterations: total_iters,
                            residual: res_norm,
                        };
                        break 'cycle;
                    }

                    if beta_next == T::Real::ZERO {
                        for i in 0..n {
                            x[i] = r_true[i];
                        }

                        d_coeff[..k].fill(T::ZERO);
                        final_outcome = IterativeOutcome::NotConverged {
                            reason: TerminationReason::Breakdown,
                            iterations: total_iters,
                            last_residual: res_norm,
                        };
                        break 'cycle;
                    }
                }

                if step == cycle_limit {
                    break;
                }

                v_prev.copy_from_slice(&v_cur);
                let inv_bn = KernelScalar::div_fast(T::Real::ONE, beta_next);

                for i in 0..n {
                    v_cur[i] = w_vec[i].scale(inv_bn);
                    z_cur[i] = z_next[i].scale(inv_bn);
                }

                beta_prev = beta_next;
            }

            // End of cycle: commit U * d_coeff into x and refine the harmonic Ritz subspace
            // before starting the next deflated cycle (or exiting on max_iterations).
            if k > 0 && d_coeff[..k].iter().any(|&v| v != T::ZERO) {
                for j in 0..k {
                    let dc = d_coeff[j];

                    if dc == T::ZERO {
                        continue;
                    }

                    let u_col = &self.u_data[j * n..(j + 1) * n];

                    for i in 0..n {
                        x[i] = Arithmetic::mul_add(dc, u_col[i], x[i]);
                    }
                }

                d_coeff[..k].fill(T::ZERO);
            }

            if self.options.recycle_dim > 0 && win_steps > 0 {
                self.update_harmonic_ritz_subspace(
                    &v_win, &z_win, &b_mat, &alphas, &betas, win_steps, stack,
                )?;
            }

            if total_iters >= self.options.max_iterations {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::MaxIterations,
                    iterations: total_iters,
                    last_residual: res_norm,
                };
                break 'cycle;
            }
        }

        Ok(RecycledMinresReport {
            outcome: final_outcome,
            recycled_dim: self.recycled_cols,
            pruned_stale_vectors,
            subspace_refreshed,
        })
    }

    /// Convenience wrapper allocating temporary scratch internally.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::solve_in_place`].
    pub fn solve_in_place_alloc<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
    ) -> Result<RecycledMinresReport<T::Real>, SolveError> {
        let mut buf = MemBuffer::new(self.scratch_req(op, precond, exec));
        self.solve_in_place(op, precond, rhs, x, (exec, Scratch::Growable(&mut buf)))
    }

    /// Refresh `C = A U`, `C̃ = M⁻¹ C` with `Cᴴ C̃ = I_k` and adaptive Ritz-staleness pruning.
    fn refresh_subspace_with_staleness<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        work: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(usize, bool), SolveError> {
        let n = self.dim;
        let old_k = self.recycled_cols;

        if old_k == 0 {
            return Ok((0, false));
        }

        let (mut new_u, stack) = stack.make_aligned_with::<T>(old_k * n, LANE_ALIGN, |_| T::ZERO);
        let (mut new_c, stack) = stack.make_aligned_with::<T>(old_k * n, LANE_ALIGN, |_| T::ZERO);
        let (mut new_ct, stack) = stack.make_aligned_with::<T>(old_k * n, LANE_ALIGN, |_| T::ZERO);
        let (mut u_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut c_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut ct_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut proj, stack) = stack.make_aligned_with::<T>(old_k, LANE_ALIGN, |_| T::ZERO);

        // Build an orthonormal Euclidean basis Q_U of span(U_old) in `new_u` temporarily so
        // adaptive staleness measures the true invariant-subspace residual
        // `||(I - Q_U Q_U^H) (A q_j)|| / ||A q_j||` (immune to MGS basis mixing & ±λ cancellation!).
        let mut q_cols = 0usize;
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for col in 0..old_k {
            u_cand.copy_from_slice(&self.u_data[col * n..(col + 1) * n]);
            let init_n = norm2(&u_cand);

            if !init_n.is_finite() || init_n == T::Real::ZERO {
                continue;
            }

            for _pass in 0..2 {
                for j in 0..q_cols {
                    let g = dot_conj(&new_u[j * n..(j + 1) * n], &u_cand)?;

                    if g != T::ZERO {
                        for i in 0..n {
                            u_cand[i] = Arithmetic::mul_add(-g, new_u[j * n + i], u_cand[i]);
                        }
                    }
                }
            }

            let rem_n = norm2(&u_cand);

            if !rem_n.is_finite() || rem_n <= defl_tol * init_n {
                continue;
            }

            let inv_n = KernelScalar::div_fast(T::Real::ONE, rem_n);
            let dst = &mut new_u[q_cols * n..(q_cols + 1) * n];

            for i in 0..n {
                dst[i] = u_cand[i].scale(inv_n);
            }

            q_cols += 1;
        }

        // Copy orthonormal Q_U into `new_ct` temporarily so `new_u` can hold the M^{-1}-orthonormal
        // refreshed basis without extra stack memory.
        new_ct[..q_cols * n].copy_from_slice(&new_u[..q_cols * n]);
        let mut kept = 0usize;
        let mut pruned = old_k - q_cols;

        for col in 0..q_cols {
            exec.check_cancelled()?;
            u_cand.copy_from_slice(&new_ct[col * n..(col + 1) * n]);

            op.apply(
                VectorView::from_slice(&u_cand),
                VectorViewMut::from_slice(&mut c_cand),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let c_norm = norm2(&c_cand);

            if !c_norm.is_finite() || c_norm == T::Real::ZERO {
                pruned += 1;
                continue;
            }

            // Subspace invariance residual: ||(I - Q_U Q_U^H) (A q_col)|| / ||A q_col||.
            work.copy_from_slice(&c_cand);

            for j in 0..q_cols {
                let g = dot_conj(&new_ct[j * n..(j + 1) * n], work)?;

                if g != T::ZERO {
                    let q_col = &new_ct[j * n..(j + 1) * n];

                    for i in 0..n {
                        work[i] = Arithmetic::mul_add(-g, q_col[i], work[i]);
                    }
                }
            }

            let sub_rel = KernelScalar::div_fast(norm2(work), c_norm);

            if !sub_rel.is_finite() || sub_rel > self.options.staleness_threshold {
                pruned += 1;
                continue;
            }

            precond.apply(
                VectorView::from_slice(&c_cand),
                VectorViewMut::from_slice(&mut ct_cand),
                exec,
                stack,
            )?;

            if ct_cand.iter().any(|v| !v.is_finite()) {
                pruned += 1;
                continue;
            }

            let init_m = dot_conj(&c_cand, &ct_cand)?.real();

            if !init_m.is_finite() || init_m <= T::Real::ZERO {
                pruned += 1;
                continue;
            }

            // Two-pass M^{-1}-orthonormalization against previously accepted columns (stored in
            // self.u_data / self.c_data / self.ct_data[0..kept] via `new_u`, `new_c`, `self.ct_data`).
            if kept > 0 {
                for _pass in 0..2 {
                    for j in 0..kept {
                        proj[j] = dot_conj(&self.ct_data[j * n..(j + 1) * n], &c_cand)?;
                    }

                    for j in 0..kept {
                        let g = proj[j];

                        if g == T::ZERO {
                            continue;
                        }

                        for i in 0..n {
                            u_cand[i] = Arithmetic::mul_add(-g, new_u[j * n + i], u_cand[i]);
                            c_cand[i] = Arithmetic::mul_add(-g, new_c[j * n + i], c_cand[i]);
                            ct_cand[i] =
                                Arithmetic::mul_add(-g, self.ct_data[j * n + i], ct_cand[i]);
                        }
                    }
                }
            }

            let rem_m = dot_conj(&c_cand, &ct_cand)?.real();

            if !rem_m.is_finite() || rem_m <= defl_tol * init_m {
                pruned += 1;
                continue;
            }

            let inv_m = KernelScalar::div_fast(T::Real::ONE, rem_m.sqrt());
            let dst_u = &mut new_u[kept * n..(kept + 1) * n];
            let dst_c = &mut new_c[kept * n..(kept + 1) * n];
            let dst_ct = &mut self.ct_data[kept * n..(kept + 1) * n];

            for i in 0..n {
                dst_u[i] = u_cand[i].scale(inv_m);
                dst_c[i] = c_cand[i].scale(inv_m);
                dst_ct[i] = ct_cand[i].scale(inv_m);
            }

            kept += 1;
        }

        let refreshed = pruned * 2 > old_k || kept == 0;

        if refreshed {
            self.recycled_cols = 0;

            return Ok((old_k, true));
        }

        let total = kept * n;
        self.u_data[..total].copy_from_slice(&new_u[..total]);
        self.c_data[..total].copy_from_slice(&new_c[..total]);
        self.recycled_cols = kept;

        Ok((pruned, false))
    }

    /// Extract up to `options.recycle_dim` smallest-magnitude harmonic Ritz vectors from
    /// `W = [U_k, Z_s]` via `S g = ν K g` where `K = Hᴴ H` (strictly HPD) and `S = Wᴴ A W`
    /// (Hermitian indefinite), sorted by descending `|ν|`.
    #[allow(clippy::too_many_arguments)]
    fn update_harmonic_ritz_subspace(
        &mut self,
        v_win: &[T],
        z_win: &[T],
        b_mat: &[T],
        alphas: &[T::Real],
        betas: &[T::Real],
        win_steps: usize,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim;
        let k_old = self.recycled_cols;
        let s = win_steps;
        let m = k_old + s;
        let k_new = m.min(self.options.recycle_dim);

        if k_new == 0 {
            return Ok(());
        }

        let rows_h = k_old + s + 1;
        let (mut h_aug, stack) = stack.make_aligned_with::<T>(rows_h * m, LANE_ALIGN, |_| T::ZERO);
        let (mut k_mat, stack) = stack.make_aligned_with::<T>(m * m, LANE_ALIGN, |_| T::ZERO);
        let (mut s_mat, stack) = stack.make_aligned_with::<T>(m * m, LANE_ALIGN, |_| T::ZERO);
        let (mut g_mat, stack) = stack.make_aligned_with::<T>(m * m, LANE_ALIGN, |_| T::ZERO);
        let (mut evals, stack) =
            stack.make_aligned_with::<T::Real>(m, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut order, stack) = stack.make_aligned_with::<usize>(m, LANE_ALIGN, |i| i);

        // 1. Assemble augmented coupling matrix H_aug ((k_old + s + 1) x (k_old + s)):
        //    A [U, Z_s] = [C, V_{s+1}] H_aug.
        for j in 0..k_old {
            h_aug[j * rows_h + j] = T::ONE;
        }

        for j in 0..s {
            let col = k_old + j;

            for r in 0..k_old {
                h_aug[col * rows_h + r] = b_mat[j * k_old + r];
            }

            if j > 0 {
                h_aug[col * rows_h + k_old + (j - 1)] = T::from_real(betas[j]);
            }

            h_aug[col * rows_h + k_old + j] = T::from_real(alphas[j]);
            h_aug[col * rows_h + k_old + j + 1] = T::from_real(betas[j + 1]);
        }

        // 2. Form K = H_aug^H H_aug (strictly HPD m x m).
        for c in 0..m {
            for r in c..m {
                let mut dot = T::ZERO;

                for row in 0..rows_h {
                    dot = Arithmetic::mul_add(
                        h_aug[r * rows_h + row].conj(),
                        h_aug[c * rows_h + row],
                        dot,
                    );
                }

                k_mat[c * m + r] = dot;
                k_mat[r * m + c] = dot.conj();
            }
        }

        // 3. Form S = W^H (A W) = (W^H [C, V_{s+1}]) * H_aug, symmetrized.
        //    Compute W^H [C, V_{s+1}] entries on the fly for each (row_w, col_w).
        for c in 0..m {
            for r in c..m {
                // Compute (W[:, r])^H * (A W[:, c]) = sum_p (W[:, r]^H [C, V_{s+1}][:, p]) * H_aug[p, c].
                let w_r = if r < k_old {
                    &self.u_data[r * n..(r + 1) * n]
                } else {
                    let z_idx = r - k_old;
                    &z_win[z_idx * n..(z_idx + 1) * n]
                };

                let mut acc = T::ZERO;

                for p in 0..rows_h {
                    let hp = h_aug[c * rows_h + p];

                    if hp == T::ZERO {
                        continue;
                    }

                    let inner = if p < k_old {
                        dot_conj(w_r, &self.c_data[p * n..(p + 1) * n])?
                    } else {
                        let v_idx = p - k_old;
                        dot_conj(w_r, &v_win[v_idx * n..(v_idx + 1) * n])?
                    };

                    acc = Arithmetic::mul_add(inner, hp, acc);
                }

                s_mat[c * m + r] = acc;
            }
        }

        let half = T::Real::from_f64(0.5);

        for c in 0..m {
            s_mat[c * m + c] = T::from_real(s_mat[c * m + c].real());

            for r in (c + 1)..m {
                // Mirror strictly lower triangle into upper (or average if both filled).
                let v = s_mat[c * m + r];
                s_mat[r * m + c] = v.conj();
            }
        }
        let _ = half;

        // 4. Solve S g = ν K g via small generalized Hermitian eigensolver.
        if !small_generalized_hermitian_eig(&s_mat, &k_mat, &mut g_mat, &mut evals, m, stack) {
            return Ok(());
        }

        // Sort indices by DESCENDING |ν| (smallest-magnitude harmonic Ritz values |θ| = 1/|ν|).
        order.sort_by(|&a, &b| {
            evals[b]
                .abs()
                .partial_cmp(&evals[a].abs())
                .unwrap_or(core::cmp::Ordering::Equal)
        });

        // 5. Compute HG_k = H_aug * G_k (rows_h x k_new) and rotate U, C, C̃ into pre-allocated buffers.
        let (mut hg_k, stack) =
            stack.make_aligned_with::<T>(rows_h * k_new, LANE_ALIGN, |_| T::ZERO);
        let (mut next_u, stack) = stack.make_aligned_with::<T>(k_new * n, LANE_ALIGN, |_| T::ZERO);
        let (mut next_c, stack) = stack.make_aligned_with::<T>(k_new * n, LANE_ALIGN, |_| T::ZERO);
        let (mut next_ct, _) = stack.make_aligned_with::<T>(k_new * n, LANE_ALIGN, |_| T::ZERO);

        for (out_j, &eig_idx) in order[..k_new].iter().enumerate() {
            for row in 0..rows_h {
                let mut sum = T::ZERO;

                for col in 0..m {
                    sum = Arithmetic::mul_add(
                        h_aug[col * rows_h + row],
                        g_mat[eig_idx * m + col],
                        sum,
                    );
                }

                hg_k[out_j * rows_h + row] = sum;
            }

            // U_new[:, out_j] = [U, Z_s] * G[:, eig_idx]
            let dst_u = &mut next_u[out_j * n..(out_j + 1) * n];

            for col in 0..m {
                let weight = g_mat[eig_idx * m + col];

                if weight == T::ZERO {
                    continue;
                }

                let src = if col < k_old {
                    &self.u_data[col * n..(col + 1) * n]
                } else {
                    let z_idx = col - k_old;
                    &z_win[z_idx * n..(z_idx + 1) * n]
                };

                for i in 0..n {
                    dst_u[i] = Arithmetic::mul_add(weight, src[i], dst_u[i]);
                }
            }

            // C_new[:, out_j] = [C, V_{s+1}] * HG[:, out_j]
            // C̃_new[:, out_j] = [C̃, Z_{s+1}] * HG[:, out_j]
            let dst_c = &mut next_c[out_j * n..(out_j + 1) * n];
            let dst_ct = &mut next_ct[out_j * n..(out_j + 1) * n];

            for row in 0..rows_h {
                let weight = hg_k[out_j * rows_h + row];

                if weight == T::ZERO {
                    continue;
                }

                let (src_c, src_ct) = if row < k_old {
                    (
                        &self.c_data[row * n..(row + 1) * n],
                        &self.ct_data[row * n..(row + 1) * n],
                    )
                } else {
                    let idx = row - k_old;
                    (
                        &v_win[idx * n..(idx + 1) * n],
                        &z_win[idx * n..(idx + 1) * n],
                    )
                };

                for i in 0..n {
                    dst_c[i] = Arithmetic::mul_add(weight, src_c[i], dst_c[i]);
                    dst_ct[i] = Arithmetic::mul_add(weight, src_ct[i], dst_ct[i]);
                }
            }
        }

        // Clean M^{-1}-orthonormalization polish on (next_u, next_c, next_ct) to eliminate any
        // roundoff drift before copying into persistent storage.
        let mut kept = 0usize;
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for j in 0..k_new {
            let src = j * n;
            let init_m = dot_conj(&next_c[src..src + n], &next_ct[src..src + n])?.real();

            if !init_m.is_finite() || init_m <= T::Real::ZERO {
                continue;
            }

            for _pass in 0..2 {
                for prev in 0..kept {
                    let p_off = prev * n;
                    let g = dot_conj(&self.ct_data[p_off..p_off + n], &next_c[src..src + n])?;

                    if g == T::ZERO {
                        continue;
                    }

                    for i in 0..n {
                        next_u[src + i] =
                            Arithmetic::mul_add(-g, self.u_data[p_off + i], next_u[src + i]);
                        next_c[src + i] =
                            Arithmetic::mul_add(-g, self.c_data[p_off + i], next_c[src + i]);
                        next_ct[src + i] =
                            Arithmetic::mul_add(-g, self.ct_data[p_off + i], next_ct[src + i]);
                    }
                }
            }

            let rem_m = dot_conj(&next_c[src..src + n], &next_ct[src..src + n])?.real();

            if !rem_m.is_finite() || rem_m <= defl_tol * init_m {
                continue;
            }

            let inv_m = KernelScalar::div_fast(T::Real::ONE, rem_m.sqrt());
            let dst = kept * n;

            for i in 0..n {
                self.u_data[dst + i] = next_u[src + i].scale(inv_m);
                self.c_data[dst + i] = next_c[src + i].scale(inv_m);
                self.ct_data[dst + i] = next_ct[src + i].scale(inv_m);
            }

            kept += 1;
        }

        self.recycled_cols = kept;

        Ok(())
    }
}
