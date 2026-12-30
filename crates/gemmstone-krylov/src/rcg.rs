//! Deflated and Recycled Preconditioned Conjugate Gradient (`R-PCG`,
//! Parks–de Sturler–Mackey–Johnson–Maiti) for sequences of shifted or slowly varying SPD/HPD
//! linear systems `A_s x_s = b_s`.
//!
//! Maintains a compact `A`-orthonormal recycled subspace `(U_k, C_k = A U_k, D_k = M⁻¹ C_k)`
//! across sequential solves:
//! - Deflates slow-converging smallest Ritz modes of `M⁻¹ A` at iteration `0` and maintains
//!   exact `A`-conjugacy `C_kᴴ p_i = 0` throughout the PCG loop.
//! - Extracts exact smallest Ritz vectors of `M⁻¹ A` from a periodic compression window using
//!   `M⁻¹ (A p_i) = (z_i - z_{i+1}) / α_i` (**zero extra SpMVs and zero extra preconditioner
//!   applications**).
//! - Performs **adaptive Ritz-staleness detection & refresh** on each new system `A_s`, pruning
//!   or resetting stale vectors whenever `A_s` shifts significantly.
//! - Runs warm solves with **zero heap allocations (`alloc_count == 0`)** when pre-sized via
//!   [`RecycledPcg::with_capacity`] / [`RecycledPcg::prepare`] and caller-provided [`MemStack`].
#![forbid(unsafe_code)]

use crate::recycle_la::small_hermitian_jacobi_eig;
use crate::{
    IterativeOptions, IterativeOutcome, MaxGain, StoppingNorm, TerminationReason,
    check_hermitian_positive, inner_product as dot_conj, inner_product_scaled_with_norms, norm2,
    stopping_norm, view_stopping_norm,
};
use alloc::vec::Vec;
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Accum, Arithmetic, Elementary, ExecContext, Executor, Float, KernelReal, KernelScalar,
    LANE_ALIGN, LinOp, MemBuffer, MemStack, One, Preconditioner, Scratch, SolveError, StackReq,
    VectorView, VectorViewMut, Zero,
};

/// Configuration options for [`RecycledPcg`] (`R-PCG`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecycledPcgOptions<R: KernelReal> {
    /// Maximum number of PCG iterations per solve (default `1000`).
    pub max_iterations: usize,
    /// Relative residual tolerance `||b - A x|| <= max(atol, rtol * ||b||)` (default `sqrt(eps)`).
    pub rtol: R,
    /// Absolute residual tolerance floor (default `0`).
    pub atol: R,
    /// Maximum number of Ritz vectors `k` retained across sequential solves (default `10`).
    pub recycle_dim: usize,
    /// Compression window length `s` of search directions accumulated before each Ritz subspace
    /// update (default `20`).
    pub window_size: usize,
    /// Maximum allowed relative Ritz residual `||A u - θ u|| / ||A u||` before a recycled vector
    /// is considered stale and pruned/refreshed (default `0.75`).
    pub staleness_threshold: R,
    /// Residual norm used for stopping checks (default [`StoppingNorm::L2`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub norm: StoppingNorm,
}

impl<R: KernelReal> Default for RecycledPcgOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            rtol: R::EPSILON.sqrt(),
            atol: R::ZERO,
            recycle_dim: 10,
            window_size: 20,
            staleness_threshold: R::from_f64(0.75),
            norm: StoppingNorm::L2,
        }
    }
}

impl<R: KernelReal> RecycledPcgOptions<R> {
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

/// Per-solve convergence and recycling diagnostics returned by [`RecycledPcg`].
#[must_use = "check outcome convergence before using the iterate"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecycledPcgReport<R: KernelReal> {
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

/// Deflated and Recycled Preconditioned Conjugate Gradient (`R-PCG`) solver maintaining a
/// compact `k`-vector Ritz subspace across sequential SPD/HPD linear solves.
#[derive(Clone, Debug)]
pub struct RecycledPcg<T: KernelScalar> {
    dim: usize,
    recycled_cols: usize,
    u_data: Vec<T>,
    c_data: Vec<T>,
    d_data: Vec<T>,
    options: RecycledPcgOptions<T::Real>,
}

impl<T: KernelScalar> Default for RecycledPcg<T> {
    #[inline]
    fn default() -> Self {
        Self::new(RecycledPcgOptions::default())
    }
}

impl<T: KernelScalar> RecycledPcg<T> {
    /// Construct a new [`RecycledPcg`] solver with an empty recycle subspace.
    #[inline]
    pub fn new(options: RecycledPcgOptions<T::Real>) -> Self {
        Self {
            dim: 0,
            recycled_cols: 0,
            u_data: Vec::new(),
            c_data: Vec::new(),
            d_data: Vec::new(),
            options,
        }
    }

    /// Construct a [`RecycledPcg`] pre-sized for dimension `dim` so subsequent solves over
    /// `dim × dim` operators perform **zero heap allocations (`alloc_count == 0`)**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid or [`SolveError::OutOfRange`]
    /// if capacity overflows `usize`.
    pub fn with_capacity(
        dim: usize,
        options: RecycledPcgOptions<T::Real>,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        let mut solver = Self::new(options);
        solver.prepare(dim)?;

        Ok(solver)
    }

    /// Pre-allocate internal subspace storage for operator dimension `dim`, clearing any prior
    /// recycled basis from a different dimension.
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
            self.d_data.resize(cap, T::ZERO);
        }

        Ok(())
    }

    /// Active options.
    #[inline]
    pub fn options(&self) -> RecycledPcgOptions<T::Real> {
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

        let core_v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let core_vecs = core_v
            .and(core_v)
            .and(core_v)
            .and(core_v)
            .and(core_v)
            .and(core_v);
        let win_v = StackReq::new_aligned::<T>(s_cap.saturating_mul(n), LANE_ALIGN);
        let win_vecs = win_v.and(win_v).and(win_v);
        let cand_v = StackReq::new_aligned::<T>(k_cap.saturating_mul(n), LANE_ALIGN);
        let cand_vecs = cand_v.and(cand_v).and(cand_v);
        let coeff_v = StackReq::new_aligned::<T>(m_cap, LANE_ALIGN);
        let coeff_vecs = coeff_v.and(coeff_v);

        let mm = StackReq::new_aligned::<T>(m_cap.saturating_mul(m_cap), LANE_ALIGN);
        let compress_req = mm
            .and(mm)
            .and(StackReq::new_aligned::<T::Real>(m_cap, LANE_ALIGN))
            .and(cand_v.and(cand_v).and(cand_v));

        let refresh_req = cand_v
            .and(cand_v)
            .and(cand_v)
            .and(core_v)
            .and(core_v)
            .and(StackReq::new_aligned::<T>(k_cap, LANE_ALIGN));

        let op_sub = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec));

        core_vecs
            .and(win_vecs)
            .and(cand_vecs)
            .and(coeff_vecs)
            .and(compress_req.or(refresh_req).or(op_sub))
    }

    /// Solve `op * x = rhs` in place with an SPD/HPD preconditioner `precond`, updating the
    /// recycled Ritz subspace for subsequent solves.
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
    ) -> Result<RecycledPcgReport<T::Real>, SolveError> {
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
            return Ok(RecycledPcgReport {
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
            return Ok(RecycledPcgReport {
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

        let (mut r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i]);
        let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z_prev, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut q, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut tmp, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let k_cap = self.options.recycle_dim.max(1);
        let s_cap = self.options.window_size.max(1);
        let m_cap = k_cap + s_cap;

        let (mut p_win, stack) = stack.make_aligned_with::<T>(s_cap * n, LANE_ALIGN, |_| T::ZERO);
        let (mut ap_win, stack) = stack.make_aligned_with::<T>(s_cap * n, LANE_ALIGN, |_| T::ZERO);
        let (mut map_win, stack) = stack.make_aligned_with::<T>(s_cap * n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand_u, stack) = stack.make_aligned_with::<T>(k_cap * n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand_c, stack) = stack.make_aligned_with::<T>(k_cap * n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand_d, stack) = stack.make_aligned_with::<T>(k_cap * n, LANE_ALIGN, |_| T::ZERO);
        let (mut coeff_a, stack) = stack.make_aligned_with::<T>(m_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut coeff_b, stack) = stack.make_aligned_with::<T>(m_cap, LANE_ALIGN, |_| T::ZERO);

        // 1. Refresh existing recycled subspace for current (op, precond) with adaptive staleness check.
        let (pruned_stale_vectors, subspace_refreshed) = if self.recycled_cols > 0 {
            self.refresh_subspace_with_staleness(op, precond, &mut tmp, exec, stack)?
        } else {
            (0, false)
        };

        // Initialize evolving candidate subspace from active recycled basis so active U_k stays
        // strictly invariant during the CG recurrence (exact deflated PCG optimality!).
        let mut cand_cols = self.recycled_cols;

        if cand_cols > 0 {
            let total = cand_cols * n;
            cand_u[..total].copy_from_slice(&self.u_data[..total]);
            cand_c[..total].copy_from_slice(&self.c_data[..total]);
            cand_d[..total].copy_from_slice(&self.d_data[..total]);
        }

        // 2. Initial residual r = b - A x, followed by A-orthogonal deflation onto span(U).
        op.apply(
            x.as_view(),
            VectorViewMut::from_slice(&mut r),
            Accum::Add,
            -T::ONE,
            exec,
            stack,
        )?;

        if self.recycled_cols > 0 {
            let k = self.recycled_cols;

            for _pass in 0..2 {
                for j in 0..k {
                    coeff_a[j] = dot_conj(&self.u_data[j * n..(j + 1) * n], &r)?;
                }

                for j in 0..k {
                    let g = coeff_a[j];

                    if g == T::ZERO {
                        continue;
                    }

                    let u_col = &self.u_data[j * n..(j + 1) * n];
                    let c_col = &self.c_data[j * n..(j + 1) * n];

                    for i in 0..n {
                        x[i] = Arithmetic::mul_add(g, u_col[i], x[i]);
                        r[i] = Arithmetic::mul_add(-g, c_col[i], r[i]);
                    }
                }
            }
        }

        let mut res_norm = stopping_norm(&r, self.options.norm);

        if !res_norm.is_finite() {
            return Ok(RecycledPcgReport {
                outcome: IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: res_norm,
                },
                recycled_dim: self.recycled_cols,
                pruned_stale_vectors,
                subspace_refreshed,
            });
        }

        if res_norm <= tol {
            return Ok(RecycledPcgReport {
                outcome: IterativeOutcome::Converged {
                    iterations: 0,
                    residual: res_norm,
                },
                recycled_dim: self.recycled_cols,
                pruned_stale_vectors,
                subspace_refreshed,
            });
        }

        // 3. Initial preconditioned residual z_0 = M^{-1} r_0 and deflated search direction p_0.
        precond.apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z),
            exec,
            stack,
        )?;

        if z.iter().any(|v| !v.is_finite()) {
            return Ok(RecycledPcgReport {
                outcome: IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: res_norm,
                },
                recycled_dim: self.recycled_cols,
                pruned_stale_vectors,
                subspace_refreshed,
            });
        }

        let sqrt_n = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE).sqrt();
        let mut max_precond_gain: MaxGain<T::Real> = None;
        let mut max_op_gain: MaxGain<T::Real> = None;

        let (mut rz, r_inf, z_inf) = inner_product_scaled_with_norms(&r, &z)?;

        if !rz.is_finite() {
            return Ok(RecycledPcgReport {
                outcome: IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: res_norm,
                },
                recycled_dim: self.recycled_cols,
                pruned_stale_vectors,
                subspace_refreshed,
            });
        }

        if !check_hermitian_positive(rz, r_inf, z_inf, sqrt_n, &mut max_precond_gain) {
            return Ok(RecycledPcgReport {
                outcome: IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: 0,
                    last_residual: res_norm,
                },
                recycled_dim: self.recycled_cols,
                pruned_stale_vectors,
                subspace_refreshed,
            });
        }

        p.copy_from_slice(&z);
        self.deflate_search_direction(&mut p, &mut coeff_a)?;

        let mut win_len = 0usize;
        let mut final_outcome = IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: self.options.max_iterations,
            last_residual: res_norm,
        };

        for iter in 1..=self.options.max_iterations {
            exec.check_cancelled()?;

            op.apply(
                VectorView::from_slice(&p),
                VectorViewMut::from_slice(&mut q),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let (pq, p_inf, q_inf) = inner_product_scaled_with_norms(&p, &q)?;

            if !pq.is_finite() {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            if !check_hermitian_positive(pq, p_inf, q_inf, sqrt_n, &mut max_op_gain) {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            let alpha = rz.div_real(pq);

            if !alpha.is_finite() || alpha <= T::Real::ZERO {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            let alpha_t = T::from_real(alpha);
            z_prev.copy_from_slice(&z);

            for i in 0..n {
                x[i] = Arithmetic::mul_add(alpha_t, p[i], x[i]);
                r[i] = Arithmetic::mul_add(-alpha_t, q[i], r[i]);
            }

            res_norm = stopping_norm(&r, self.options.norm);

            if !res_norm.is_finite() {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            // Apply preconditioner for next step (and exact M^{-1}(A p) = (z_prev - z) / alpha!).
            precond.apply(
                VectorView::from_slice(&r),
                VectorViewMut::from_slice(&mut z),
                exec,
                stack,
            )?;

            if z.iter().any(|v| !v.is_finite()) {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            // Record A-normalized search direction triplet (p_hat, A p_hat, M^{-1} A p_hat) in window.
            if self.options.recycle_dim > 0 {
                let sqrt_pq = pq
                    .scale
                    .product(Scaled::new(pq.mantissa.real()))
                    .sqrt()
                    .rounded();

                if sqrt_pq > T::Real::ZERO && sqrt_pq.is_finite() {
                    let inv_sqrt_pq = KernelScalar::div_fast(T::Real::ONE, sqrt_pq);
                    let inv_alpha_sqrt = KernelScalar::div_fast(inv_sqrt_pq, alpha);

                    if inv_sqrt_pq.is_finite() && inv_alpha_sqrt.is_finite() {
                        let off = win_len * n;

                        for i in 0..n {
                            p_win[off + i] = p[i].scale(inv_sqrt_pq);
                            ap_win[off + i] = q[i].scale(inv_sqrt_pq);
                            map_win[off + i] = (z_prev[i] - z[i]).scale(inv_alpha_sqrt);
                        }

                        win_len += 1;

                        if win_len == s_cap {
                            cand_cols = compress_window_into_candidate(
                                n,
                                self.options.recycle_dim,
                                &mut cand_u,
                                &mut cand_c,
                                &mut cand_d,
                                cand_cols,
                                &mut p_win,
                                &mut ap_win,
                                &mut map_win,
                                win_len,
                                &mut coeff_a,
                                &mut coeff_b,
                                stack,
                            )?;
                            win_len = 0;
                        }
                    }
                }
            }

            if res_norm <= tol {
                // Verify true residual `b - A x` before declaring convergence.
                for i in 0..n {
                    tmp[i] = rhs[i];
                }

                op.apply(
                    x.as_view(),
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Add,
                    -T::ONE,
                    exec,
                    stack,
                )?;
                res_norm = stopping_norm(&tmp, self.options.norm);

                if !res_norm.is_finite() {
                    final_outcome = IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: res_norm,
                    };
                    break;
                }

                if res_norm <= tol {
                    final_outcome = IterativeOutcome::Converged {
                        iterations: iter,
                        residual: res_norm,
                    };
                    break;
                }

                // True residual slightly exceeded tolerance: restart cleanly from true residual.
                r.copy_from_slice(&tmp);
                precond.apply(
                    VectorView::from_slice(&r),
                    VectorViewMut::from_slice(&mut z),
                    exec,
                    stack,
                )?;
            }

            if iter == self.options.max_iterations {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::MaxIterations,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            let (rz_next, r2_inf, z2_inf) = inner_product_scaled_with_norms(&r, &z)?;

            if !rz_next.is_finite() {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            if !check_hermitian_positive(rz_next, r2_inf, z2_inf, sqrt_n, &mut max_precond_gain) {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            let beta = rz_next.div_real(rz);

            if !beta.is_finite() {
                final_outcome = IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                };
                break;
            }

            let beta_t = T::from_real(beta);
            rz = rz_next;

            // Update search direction and deflate against recycled subspace U:
            // p_{i+1} = z_{i+1} + beta * p_i - U * (C^H z_{i+1}).
            for i in 0..n {
                p[i] = Arithmetic::mul_add(beta_t, p[i], z[i]);
            }

            self.deflate_search_direction(&mut p, &mut coeff_a)?;
        }

        // Flush any remaining window vectors into the candidate Ritz subspace, then install it
        // as the persistent recycled basis for the next linear solve.
        if self.options.recycle_dim > 0 {
            if win_len > 0 {
                cand_cols = compress_window_into_candidate(
                    n,
                    self.options.recycle_dim,
                    &mut cand_u,
                    &mut cand_c,
                    &mut cand_d,
                    cand_cols,
                    &mut p_win,
                    &mut ap_win,
                    &mut map_win,
                    win_len,
                    &mut coeff_a,
                    &mut coeff_b,
                    stack,
                )?;
            }

            if cand_cols > 0 {
                let total = cand_cols * n;
                self.u_data[..total].copy_from_slice(&cand_u[..total]);
                self.c_data[..total].copy_from_slice(&cand_c[..total]);
                self.d_data[..total].copy_from_slice(&cand_d[..total]);
                self.recycled_cols = cand_cols;
            }
        }

        Ok(RecycledPcgReport {
            outcome: final_outcome,
            recycled_dim: self.recycled_cols,
            pruned_stale_vectors,
            subspace_refreshed,
        })
    }

    /// Convenience wrapper allocating a temporary scratch buffer internally.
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
    ) -> Result<RecycledPcgReport<T::Real>, SolveError> {
        let mut buf = MemBuffer::new(self.scratch_req(op, precond, exec));
        self.solve_in_place(op, precond, rhs, x, (exec, Scratch::Growable(&mut buf)))
    }

    /// Project search direction `p` to be `A`-orthogonal to `U`: `p <- p - U (Cᴴ p)`.
    fn deflate_search_direction(&self, p: &mut [T], coeff: &mut [T]) -> Result<(), SolveError> {
        let k = self.recycled_cols;

        if k == 0 {
            return Ok(());
        }

        let n = self.dim;

        for _pass in 0..2 {
            for j in 0..k {
                coeff[j] = dot_conj(&self.c_data[j * n..(j + 1) * n], p)?;
            }

            for j in 0..k {
                let mu = coeff[j];

                if mu == T::ZERO {
                    continue;
                }

                let u_col = &self.u_data[j * n..(j + 1) * n];

                for i in 0..n {
                    p[i] = Arithmetic::mul_add(-mu, u_col[i], p[i]);
                }
            }
        }

        Ok(())
    }

    /// Refresh `C = A U` and `D = M⁻¹ C` for the active operator, detecting and pruning stale
    /// Ritz vectors whose relative Rayleigh residual exceeds `options.staleness_threshold`.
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
        let (mut new_d, stack) = stack.make_aligned_with::<T>(old_k * n, LANE_ALIGN, |_| T::ZERO);
        let (mut u_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut c_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut proj, stack) = stack.make_aligned_with::<T>(old_k, LANE_ALIGN, |_| T::ZERO);

        let mut kept = 0usize;
        let mut pruned = 0usize;
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for col in 0..old_k {
            exec.check_cancelled()?;
            u_cand.copy_from_slice(&self.u_data[col * n..(col + 1) * n]);
            let u_norm = norm2(&u_cand);

            if !u_norm.is_finite() || u_norm == T::Real::ZERO {
                pruned += 1;
                continue;
            }

            let inv_u = KernelScalar::div_fast(T::Real::ONE, u_norm);

            for v in u_cand.iter_mut() {
                *v = v.scale(inv_u);
            }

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

            // Adaptive Ritz-staleness check: evaluate relative Rayleigh residual ||A u - θ u|| / ||A u||.
            let rq = dot_conj(&u_cand, &c_cand)?.real();

            if !rq.is_finite() || rq <= T::Real::ZERO {
                pruned += 1;
                continue;
            }

            let rq_t = T::from_real(rq);

            for i in 0..n {
                work[i] = c_cand[i] - rq_t * u_cand[i];
            }

            let ritz_rel = KernelScalar::div_fast(norm2(work), c_norm);

            if !ritz_rel.is_finite() || ritz_rel > self.options.staleness_threshold {
                pruned += 1;
                continue;
            }

            // Two-pass A-orthonormalization against previously accepted columns.
            if kept > 0 {
                for _pass in 0..2 {
                    for j in 0..kept {
                        proj[j] = dot_conj(&new_c[j * n..(j + 1) * n], &u_cand)?;
                    }

                    for j in 0..kept {
                        let g = proj[j];

                        if g == T::ZERO {
                            continue;
                        }

                        for i in 0..n {
                            u_cand[i] = Arithmetic::mul_add(-g, new_u[j * n + i], u_cand[i]);
                            c_cand[i] = Arithmetic::mul_add(-g, new_c[j * n + i], c_cand[i]);
                        }
                    }
                }
            }

            let uac = dot_conj(&u_cand, &c_cand)?.real();

            if !uac.is_finite() || uac <= defl_tol * rq {
                pruned += 1;
                continue;
            }

            let inv_a = KernelScalar::div_fast(T::Real::ONE, uac.sqrt());
            let dst_u = &mut new_u[kept * n..(kept + 1) * n];
            let dst_c = &mut new_c[kept * n..(kept + 1) * n];
            let dst_d = &mut new_d[kept * n..(kept + 1) * n];

            for i in 0..n {
                dst_u[i] = u_cand[i].scale(inv_a);
                dst_c[i] = c_cand[i].scale(inv_a);
            }

            precond.apply(
                VectorView::from_slice(dst_c),
                VectorViewMut::from_slice(dst_d),
                exec,
                stack,
            )?;

            if dst_d.iter().any(|v| !v.is_finite()) {
                pruned += 1;
                continue;
            }

            kept += 1;
        }

        // If more than half of the recycled basis became stale on a strongly shifted system,
        // mark a full refresh and reset so the current solve harvests a clean new Ritz basis.
        let refreshed = pruned * 2 > old_k || kept == 0;

        if refreshed {
            self.recycled_cols = 0;

            return Ok((old_k, true));
        }

        let total = kept * n;
        self.u_data[..total].copy_from_slice(&new_u[..total]);
        self.c_data[..total].copy_from_slice(&new_c[..total]);
        self.d_data[..total].copy_from_slice(&new_d[..total]);
        self.recycled_cols = kept;

        Ok((pruned, false))
    }

    // Candidate subspace compression is implemented in free function `compress_window_into_candidate`.
}

/// Compress `[cand_u, p_win]` into at most `k_max` smallest Ritz vectors of `M⁻¹ A`
/// (maintaining exact `Uᴴ C = I`, `C = A U`, `D = M⁻¹ C`) without mutating the active CG
/// deflation subspace mid-solve, using zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn compress_window_into_candidate<T: KernelScalar>(
    n: usize,
    k_max: usize,
    cand_u: &mut [T],
    cand_c: &mut [T],
    cand_d: &mut [T],
    k_old: usize,
    p_win: &mut [T],
    ap_win: &mut [T],
    map_win: &mut [T],
    win_len: usize,
    coeff_a: &mut [T],
    _coeff_b: &mut [T],
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    if k_max == 0 || win_len == 0 {
        return Ok(k_old);
    }

    let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);
    let mut accepted = 0usize;

    for j in 0..win_len {
        let src_off = j * n;
        let init_a = dot_conj(&p_win[src_off..src_off + n], &ap_win[src_off..src_off + n])?.real();

        if !init_a.is_finite() || init_a <= T::Real::ZERO {
            continue;
        }

        for _pass in 0..2 {
            for u_i in 0..k_old {
                coeff_a[u_i] = dot_conj(
                    &cand_c[u_i * n..(u_i + 1) * n],
                    &p_win[src_off..src_off + n],
                )?;
            }

            for u_i in 0..k_old {
                let g = coeff_a[u_i];

                if g == T::ZERO {
                    continue;
                }

                for r in 0..n {
                    p_win[src_off + r] =
                        Arithmetic::mul_add(-g, cand_u[u_i * n + r], p_win[src_off + r]);
                    ap_win[src_off + r] =
                        Arithmetic::mul_add(-g, cand_c[u_i * n + r], ap_win[src_off + r]);
                    map_win[src_off + r] =
                        Arithmetic::mul_add(-g, cand_d[u_i * n + r], map_win[src_off + r]);
                }
            }

            for w_i in 0..accepted {
                coeff_a[w_i] = dot_conj(
                    &ap_win[w_i * n..(w_i + 1) * n],
                    &p_win[src_off..src_off + n],
                )?;
            }

            for (w_i, &g) in coeff_a.iter().enumerate().take(accepted) {
                if g == T::ZERO {
                    continue;
                }

                let w_off = w_i * n;

                for r in 0..n {
                    p_win[src_off + r] =
                        Arithmetic::mul_add(-g, p_win[w_off + r], p_win[src_off + r]);
                    ap_win[src_off + r] =
                        Arithmetic::mul_add(-g, ap_win[w_off + r], ap_win[src_off + r]);
                    map_win[src_off + r] =
                        Arithmetic::mul_add(-g, map_win[w_off + r], map_win[src_off + r]);
                }
            }
        }

        let rem_a = dot_conj(&p_win[src_off..src_off + n], &ap_win[src_off..src_off + n])?.real();

        if !rem_a.is_finite() || rem_a <= defl_tol * init_a {
            continue;
        }

        let inv_a = KernelScalar::div_fast(T::Real::ONE, rem_a.sqrt());
        let dst_off = accepted * n;

        for r in 0..n {
            p_win[dst_off + r] = p_win[src_off + r].scale(inv_a);
            ap_win[dst_off + r] = ap_win[src_off + r].scale(inv_a);
            map_win[dst_off + r] = map_win[src_off + r].scale(inv_a);
        }

        accepted += 1;
    }

    let m = k_old + accepted;

    if m == 0 {
        return Ok(0);
    }

    let k_new = m.min(k_max);

    let (mut h_mat, stack) = stack.make_aligned_with::<T>(m * m, LANE_ALIGN, |_| T::ZERO);
    let (mut y_mat, stack) = stack.make_aligned_with::<T>(m * m, LANE_ALIGN, |_| T::ZERO);
    let (mut evals, stack) = stack.make_aligned_with::<T::Real>(m, LANE_ALIGN, |_| T::Real::ZERO);

    let col_c = |idx: usize| -> &[T] {
        if idx < k_old {
            &cand_c[idx * n..(idx + 1) * n]
        } else {
            let w = idx - k_old;
            &ap_win[w * n..(w + 1) * n]
        }
    };

    let col_d = |idx: usize| -> &[T] {
        if idx < k_old {
            &cand_d[idx * n..(idx + 1) * n]
        } else {
            let w = idx - k_old;
            &map_win[w * n..(w + 1) * n]
        }
    };

    for c in 0..m {
        for r in c..m {
            let val = dot_conj(col_c(r), col_d(c))?;
            h_mat[c * m + r] = val;
            h_mat[r * m + c] = val.conj();
        }
    }

    small_hermitian_jacobi_eig(&mut h_mat, &mut y_mat, &mut evals, m);

    let (mut next_u, stack) = stack.make_aligned_with::<T>(k_new * n, LANE_ALIGN, |_| T::ZERO);
    let (mut next_c, stack) = stack.make_aligned_with::<T>(k_new * n, LANE_ALIGN, |_| T::ZERO);
    let (mut next_d, _) = stack.make_aligned_with::<T>(k_new * n, LANE_ALIGN, |_| T::ZERO);

    for new_j in 0..k_new {
        let dst = new_j * n;

        for src_i in 0..m {
            let weight = y_mat[new_j * m + src_i];

            if weight == T::ZERO {
                continue;
            }

            let (src_u, src_c, src_d) = if src_i < k_old {
                (
                    &cand_u[src_i * n..(src_i + 1) * n],
                    &cand_c[src_i * n..(src_i + 1) * n],
                    &cand_d[src_i * n..(src_i + 1) * n],
                )
            } else {
                let w = src_i - k_old;
                (
                    &p_win[w * n..(w + 1) * n],
                    &ap_win[w * n..(w + 1) * n],
                    &map_win[w * n..(w + 1) * n],
                )
            };

            for r in 0..n {
                next_u[dst + r] = Arithmetic::mul_add(weight, src_u[r], next_u[dst + r]);
                next_c[dst + r] = Arithmetic::mul_add(weight, src_c[r], next_c[dst + r]);
                next_d[dst + r] = Arithmetic::mul_add(weight, src_d[r], next_d[dst + r]);
            }
        }
    }

    let total = k_new * n;
    cand_u[..total].copy_from_slice(&next_u[..total]);
    cand_c[..total].copy_from_slice(&next_c[..total]);
    cand_d[..total].copy_from_slice(&next_d[..total]);

    Ok(k_new)
}
