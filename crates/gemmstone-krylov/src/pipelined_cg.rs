//! Ghysels–Vanroose single-allreduce Pipelined Preconditioned Conjugate Gradient (`PipelinedCg` /
//! `p-CG`) with periodic residual replacement preserving `<= 1e-12` backward accuracy and **zero
//! warm-loop heap allocations**.
#![forbid(unsafe_code)]

use crate::vec_ops::{
    DET_LEAF_LEN, can_det_tree_reduce, can_parallel_vec, par_for_mut, par_stopping_norm,
};
use crate::{
    IterativeOptions, IterativeOutcome, KrylovError, StoppingNorm, TerminationReason,
    inner_product_scaled_with_norms, stopping_norm, view_stopping_norm,
};
use core::sync::atomic::AtomicBool;
use gemmstone_core::{
    Accum, Arithmetic, DeterministicFold, Elementary, Executor, Float, KernelReal, KernelScalar,
    LANE_ALIGN, LinOp, MemBuffer, MemStack, One, Preconditioner, Scratch, SolveError, StackReq,
    VectorView, VectorViewMut, Zero,
};
use gemmstone_matrix::Col;

/// Configuration for [`PipelinedCg`], pairing standard [`IterativeOptions`] with the periodic
/// residual replacement interval that guards against floating-point drift in pipelined recurrences.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipelinedCgOptions<R: KernelReal> {
    /// Standard Krylov iteration limit, tolerances, and stopping norm.
    pub iterative: IterativeOptions<R>,
    /// Recompute exact residual and auxiliary recurrence vectors (`r, u, w, s, q, z`) every
    /// `residual_replacement_interval` iterations (`0` disables periodic replacement; default `50`).
    pub residual_replacement_interval: usize,
}

impl<R: KernelReal> Default for PipelinedCgOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            iterative: IterativeOptions::default(),
            residual_replacement_interval: 50,
        }
    }
}

impl<R: KernelReal> PipelinedCgOptions<R> {
    /// Wrap [`IterativeOptions`] with the default residual replacement interval (`50`).
    #[inline]
    pub const fn from_iterative(iterative: IterativeOptions<R>) -> Self {
        Self {
            iterative,
            residual_replacement_interval: 50,
        }
    }

    /// Return a copy with [`Self::residual_replacement_interval`] updated.
    #[inline]
    pub const fn with_residual_replacement_interval(mut self, interval: usize) -> Self {
        self.residual_replacement_interval = interval;
        self
    }

    /// Return a copy with [`IterativeOptions::max_iterations`] updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.iterative.max_iterations = max_iterations;
        self
    }

    /// Return a copy with [`IterativeOptions::rtol`] updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.iterative.rtol = rtol;
        self
    }

    /// Return a copy with [`IterativeOptions::atol`] updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.iterative.atol = atol;
        self
    }

    /// Return a copy with [`IterativeOptions::norm`] updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.iterative.norm = norm;
        self
    }
}

/// Ghysels–Vanroose single-allreduce Pipelined Preconditioned Conjugate Gradient (`p-CG`) solver
/// for real SPD and complex HPD systems, fusing `(<r, u>, <w, u>, ||r||)` into one reduction per
/// iteration and applying periodic residual replacement for full `FP64` backward accuracy.
#[derive(Clone, Copy, Debug, Default)]
pub struct PipelinedCg;

/// Single-pass fused deterministic reduction of `gamma = <r, u>`, `delta = <w, u>`, and
/// `||r||` (either L2 squared or LInf) in ONE pass over memory.
fn fused_pcg_reductions<T: KernelScalar>(
    r: &[T],
    u: &[T],
    w: &[T],
    norm: StoppingNorm,
    exec: Executor<'_>,
) -> Result<(T, T, T::Real), SolveError> {
    let n = r.len();

    let (gamma, delta, r_metric, nonfinite) = if can_det_tree_reduce(n, exec) {
        DeterministicFold::new(DET_LEAF_LEN).reduce_ranges(
            exec,
            MemStack::new(&mut []),
            n,
            || (T::ZERO, T::ZERO, T::Real::ZERO, false),
            |range, _| {
                let mut g = T::ZERO;
                let mut d = T::ZERO;
                let mut rm = T::Real::ZERO;
                let mut nf = false;

                for ((&ri, &ui), &wi) in r[range.clone()]
                    .iter()
                    .zip(&u[range.clone()])
                    .zip(&w[range])
                {
                    nf |= !ri.is_finite() || !ui.is_finite() || !wi.is_finite();
                    g = Arithmetic::mul_add(ri.conj(), ui, g);
                    d = Arithmetic::mul_add(wi.conj(), ui, d);

                    match norm {
                        StoppingNorm::L2 => {
                            rm += ri.abs_sq();
                        }
                        StoppingNorm::LInf => {
                            let a = ri.abs();

                            if a > rm {
                                rm = a;
                            }
                        }
                    }
                }

                (g, d, rm, nf)
            },
            |(g0, d0, r0, nf0), (g1, d1, r1, nf1)| {
                let rm = match norm {
                    StoppingNorm::L2 => r0 + r1,
                    StoppingNorm::LInf => {
                        if r0 >= r1 {
                            r0
                        } else {
                            r1
                        }
                    }
                };
                (g0 + g1, d0 + d1, rm, nf0 || nf1)
            },
        )
    } else {
        let mut g = T::ZERO;
        let mut d = T::ZERO;
        let mut rm = T::Real::ZERO;
        let mut nf = false;

        for ((&ri, &ui), &wi) in r.iter().zip(u.iter()).zip(w.iter()) {
            nf |= !ri.is_finite() || !ui.is_finite() || !wi.is_finite();
            g = Arithmetic::mul_add(ri.conj(), ui, g);
            d = Arithmetic::mul_add(wi.conj(), ui, d);

            match norm {
                StoppingNorm::L2 => {
                    rm += ri.abs_sq();
                }
                StoppingNorm::LInf => {
                    let a = ri.abs();

                    if a > rm {
                        rm = a;
                    }
                }
            }
        }

        (g, d, rm, nf)
    };

    if nonfinite {
        return Err(SolveError::NonFinite);
    }

    let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
    let max_sq = T::Real::MAX * T::Real::from_f64(1e-8);

    let r_norm = match norm {
        StoppingNorm::L2 => {
            if r_metric == T::Real::ZERO {
                T::Real::ZERO
            } else if r_metric.is_finite() && r_metric >= min_sq && r_metric <= max_sq {
                r_metric.sqrt()
            } else {
                par_stopping_norm(r, norm, exec)
            }
        }
        StoppingNorm::LInf => r_metric,
    };

    if gamma.is_finite() && delta.is_finite() && r_norm.is_finite() {
        return Ok((gamma, delta, r_norm));
    }

    // Fallback to scaled dot products on extreme scales.
    let (g_s, _, _) = inner_product_scaled_with_norms(r, u)?;
    let (d_s, _, _) = inner_product_scaled_with_norms(w, u)?;
    let one = gemmstone_core::Scaled::new(T::Real::ONE);
    let g_val = g_s.mantissa.scale(g_s.scale.ratio(one));
    let d_val = d_s.mantissa.scale(d_s.scale.ratio(one));
    let rn = stopping_norm(r, norm);

    if !g_val.is_finite() || !d_val.is_finite() || !rn.is_finite() {
        return Err(SolveError::NonFinite);
    }

    Ok((g_val, d_val, rn))
}

#[allow(clippy::too_many_arguments)]
fn update_pipelined_vectors<T: KernelScalar>(
    alpha: T,
    beta: T,
    has_beta: bool,
    m_vec: &[T],
    n_vec: &[T],
    x: &mut VectorViewMut<'_, T>,
    r: &mut [T],
    u: &mut [T],
    w: &mut [T],
    z: &mut [T],
    q: &mut [T],
    s: &mut [T],
    p: &mut [T],
    exec: Executor<'_>,
) -> bool {
    let n = r.len();
    let neg_alpha = -alpha;
    let mut nonfinite = false;

    if can_parallel_vec(n, exec)
        && let Some(xs) = x.as_mut_slice()
    {
        let min_chunk = (n / (exec.lanes() * 2)).max(2048);
        let cancelled = AtomicBool::new(false);

        // Update search direction quartet (z, q, s, p) in parallel, then state quartet (x, r, u, w).
        par_for_mut(
            z,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let ns = &n_vec[off..off + chunk.len()];

                if has_beta {
                    for (zi, &ni) in chunk.iter_mut().zip(ns) {
                        *zi = Arithmetic::mul_add(beta, *zi, ni);
                    }
                } else {
                    chunk.copy_from_slice(ns);
                }
            },
        );
        par_for_mut(
            q,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let ms = &m_vec[off..off + chunk.len()];

                if has_beta {
                    for (qi, &mi) in chunk.iter_mut().zip(ms) {
                        *qi = Arithmetic::mul_add(beta, *qi, mi);
                    }
                } else {
                    chunk.copy_from_slice(ms);
                }
            },
        );
        par_for_mut(
            s,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let ws = &w[off..off + chunk.len()];

                if has_beta {
                    for (si, &wi) in chunk.iter_mut().zip(ws) {
                        *si = Arithmetic::mul_add(beta, *si, wi);
                    }
                } else {
                    chunk.copy_from_slice(ws);
                }
            },
        );
        par_for_mut(
            p,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let us = &u[off..off + chunk.len()];

                if has_beta {
                    for (pi, &ui) in chunk.iter_mut().zip(us) {
                        *pi = Arithmetic::mul_add(beta, *pi, ui);
                    }
                } else {
                    chunk.copy_from_slice(us);
                }
            },
        );

        let nf_flag = AtomicBool::new(false);
        par_for_mut(
            xs,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let ps = &p[off..off + chunk.len()];
                let mut local_nf = false;

                for (xi, &pi) in chunk.iter_mut().zip(ps) {
                    let xv = Arithmetic::mul_add(alpha, pi, *xi);
                    *xi = xv;
                    local_nf |= !xv.is_finite();
                }

                if local_nf {
                    nf_flag.store(true, core::sync::atomic::Ordering::Relaxed);
                }
            },
        );
        par_for_mut(
            r,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let ss = &s[off..off + chunk.len()];

                for (ri, &si) in chunk.iter_mut().zip(ss) {
                    *ri = Arithmetic::mul_add(neg_alpha, si, *ri);
                }
            },
        );
        par_for_mut(
            u,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let qs = &q[off..off + chunk.len()];

                for (ui, &qi) in chunk.iter_mut().zip(qs) {
                    *ui = Arithmetic::mul_add(neg_alpha, qi, *ui);
                }
            },
        );
        par_for_mut(
            w,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let zs = &z[off..off + chunk.len()];

                for (wi, &zi) in chunk.iter_mut().zip(zs) {
                    *wi = Arithmetic::mul_add(neg_alpha, zi, *wi);
                }
            },
        );

        return nf_flag.load(core::sync::atomic::Ordering::Relaxed);
    }

    if let Some(xs) = x.as_mut_slice() {
        if has_beta {
            for i in 0..n {
                let zi = Arithmetic::mul_add(beta, z[i], n_vec[i]);
                let qi = Arithmetic::mul_add(beta, q[i], m_vec[i]);
                let si = Arithmetic::mul_add(beta, s[i], w[i]);
                let pi = Arithmetic::mul_add(beta, p[i], u[i]);
                z[i] = zi;
                q[i] = qi;
                s[i] = si;
                p[i] = pi;

                let xv = Arithmetic::mul_add(alpha, pi, xs[i]);
                xs[i] = xv;
                nonfinite |= !xv.is_finite();
                r[i] = Arithmetic::mul_add(neg_alpha, si, r[i]);
                u[i] = Arithmetic::mul_add(neg_alpha, qi, u[i]);
                w[i] = Arithmetic::mul_add(neg_alpha, zi, w[i]);
            }
        } else {
            for i in 0..n {
                let zi = n_vec[i];
                let qi = m_vec[i];
                let si = w[i];
                let pi = u[i];
                z[i] = zi;
                q[i] = qi;
                s[i] = si;
                p[i] = pi;

                let xv = Arithmetic::mul_add(alpha, pi, xs[i]);
                xs[i] = xv;
                nonfinite |= !xv.is_finite();
                r[i] = Arithmetic::mul_add(neg_alpha, si, r[i]);
                u[i] = Arithmetic::mul_add(neg_alpha, qi, u[i]);
                w[i] = Arithmetic::mul_add(neg_alpha, zi, w[i]);
            }
        }
    } else if has_beta {
        for i in 0..n {
            let zi = Arithmetic::mul_add(beta, z[i], n_vec[i]);
            let qi = Arithmetic::mul_add(beta, q[i], m_vec[i]);
            let si = Arithmetic::mul_add(beta, s[i], w[i]);
            let pi = Arithmetic::mul_add(beta, p[i], u[i]);
            z[i] = zi;
            q[i] = qi;
            s[i] = si;
            p[i] = pi;

            let xv = Arithmetic::mul_add(alpha, pi, x[i]);
            x[i] = xv;
            nonfinite |= !xv.is_finite();
            r[i] = Arithmetic::mul_add(neg_alpha, si, r[i]);
            u[i] = Arithmetic::mul_add(neg_alpha, qi, u[i]);
            w[i] = Arithmetic::mul_add(neg_alpha, zi, w[i]);
        }
    } else {
        for i in 0..n {
            let zi = n_vec[i];
            let qi = m_vec[i];
            let si = w[i];
            let pi = u[i];
            z[i] = zi;
            q[i] = qi;
            s[i] = si;
            p[i] = pi;

            let xv = Arithmetic::mul_add(alpha, pi, x[i]);
            x[i] = xv;
            nonfinite |= !xv.is_finite();
            r[i] = Arithmetic::mul_add(neg_alpha, si, r[i]);
            u[i] = Arithmetic::mul_add(neg_alpha, qi, u[i]);
            w[i] = Arithmetic::mul_add(neg_alpha, zi, w[i]);
        }
    }

    nonfinite
}

impl PipelinedCg {
    /// Transient scratch required by [`PipelinedCg::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let sub = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec));
        // 9 work vectors: r, u, w, m, n_vec, z, q, s, p
        let mut total = sub;

        for _ in 0..9 {
            total = total.and(v);
        }

        total
    }

    /// Solve `A * x = b` starting from the initial guess in `x` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `op` is non-square, dimensions mismatch, options are invalid,
    /// tolerance scaling overflows, scratch is insufficient, execution is cancelled, or `op` /
    /// `precond` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_in_place<
        's,
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: PipelinedCgOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let n = op.nrows();

        if op.ncols() != n {
            return Err(SolveError::NonSquare);
        }

        crate::plan::check_length(n, precond.dim())?;
        crate::plan::check_length(n, rhs.len())?;
        crate::plan::check_length(n, x.len())?;
        options.iterative.validate(false)?;

        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let mut scratch = scratch.into();

        if options.iterative.max_iterations == 0 {
            let stack = scratch.try_as_stack(crate::plan::initial_scratch_req(op, exec))?;
            return crate::plan::check_initial_guess(
                op,
                rhs,
                x.as_view(),
                options.iterative,
                exec,
                stack,
            );
        }

        let stack = scratch.try_as_stack(Self::scratch_req(op, precond, exec))?;

        let b_norm = view_stopping_norm(rhs, options.iterative.norm);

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

        let tol = crate::plan::compute_tolerance(options.iterative, b_norm)?;

        let (mut r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i]);
        let (mut u, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut m_vec, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut n_vec, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut q, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut s, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        // Initialize: r_0 = b - A x_0, u_0 = M^{-1} r_0, w_0 = A u_0.
        op.apply(
            x.as_view(),
            VectorViewMut::from_slice(&mut r),
            Accum::Add,
            -T::ONE,
            exec,
            stack,
        )?;
        let mut res_norm = par_stopping_norm(&r, options.iterative.norm, exec);

        if !res_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }

        if res_norm <= tol {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: res_norm,
            });
        }

        precond.apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut u),
            exec,
            stack,
        )?;
        op.apply(
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut w),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        let mut gamma_prev = T::Real::ZERO;
        let mut alpha_prev = T::Real::ZERO;
        let mut has_prev = false;
        let mut just_replaced = false;

        for iter in 1..=options.iterative.max_iterations {
            exec.check_cancelled()?;

            // 1. Single combined reduction per iteration: (<r, u>, <w, u>, ||r||).
            let (gamma_t, delta_t, est_res) =
                match fused_pcg_reductions(&r, &u, &w, options.iterative.norm, exec) {
                    Ok(vals) => vals,
                    Err(SolveError::Numeric(gemmstone_core::NumericError::NonFinite)) => {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: iter - 1,
                            last_residual: res_norm,
                        });
                    }
                    Err(e) => return Err(e),
                };

            res_norm = est_res;

            let gamma = gamma_t.real();
            let delta = delta_t.real();

            if !gamma.is_finite() || !delta.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter - 1,
                    last_residual: res_norm,
                });
            }

            // Compute scalar step parameters; guard against pipelined rounding loss via
            // immediate residual replacement before declaring non-SPD breakdown.
            let (beta, alpha) = if has_prev {
                let beta_try = KernelScalar::div_fast(gamma, gamma_prev);
                let denom = delta - beta_try * KernelScalar::div_fast(gamma, alpha_prev);

                if !beta_try.is_finite() || !denom.is_finite() || denom <= T::Real::ZERO {
                    if !just_replaced {
                        // Immediate residual replacement + fresh conjugate direction from exact r.
                        for i in 0..n {
                            r[i] = rhs[i];
                        }
                        op.apply(
                            x.as_view(),
                            VectorViewMut::from_slice(&mut r),
                            Accum::Add,
                            -T::ONE,
                            exec,
                            stack,
                        )?;
                        res_norm = par_stopping_norm(&r, options.iterative.norm, exec);

                        if !res_norm.is_finite() {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: TerminationReason::NonFinite,
                                iterations: iter - 1,
                                last_residual: res_norm,
                            });
                        }

                        if res_norm <= tol {
                            return Ok(IterativeOutcome::Converged {
                                iterations: iter - 1,
                                residual: res_norm,
                            });
                        }

                        precond.apply(
                            VectorView::from_slice(&r),
                            VectorViewMut::from_slice(&mut u),
                            exec,
                            stack,
                        )?;
                        op.apply(
                            VectorView::from_slice(&u),
                            VectorViewMut::from_slice(&mut w),
                            Accum::Replace,
                            T::ONE,
                            exec,
                            stack,
                        )?;

                        let (g2, d2, _) =
                            match fused_pcg_reductions(&r, &u, &w, options.iterative.norm, exec) {
                                Ok(v) => v,
                                Err(_) => {
                                    return Ok(IterativeOutcome::NotConverged {
                                        reason: TerminationReason::NonFinite,
                                        iterations: iter - 1,
                                        last_residual: res_norm,
                                    });
                                }
                            };

                        let g2r = g2.real();
                        let d2r = d2.real();

                        if g2r <= T::Real::ZERO || d2r <= T::Real::ZERO {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: TerminationReason::NotPositiveDefinite,
                                iterations: iter,
                                last_residual: res_norm,
                            });
                        }

                        has_prev = false;
                        just_replaced = true;
                        gamma_prev = g2r;
                        (T::Real::ZERO, KernelScalar::div_fast(g2r, d2r))
                    } else {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NotPositiveDefinite,
                            iterations: iter,
                            last_residual: res_norm,
                        });
                    }
                } else {
                    just_replaced = false;
                    (beta_try, KernelScalar::div_fast(gamma, denom))
                }
            } else {
                if gamma <= T::Real::ZERO || delta <= T::Real::ZERO {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NotPositiveDefinite,
                        iterations: iter,
                        last_residual: res_norm,
                    });
                }

                just_replaced = false;
                (T::Real::ZERO, KernelScalar::div_fast(gamma, delta))
            };

            if !alpha.is_finite() || alpha <= T::Real::ZERO {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            // 2. Pipelined preconditioner + operator applications: m = M^{-1} w, n_vec = A m.
            precond.apply(
                VectorView::from_slice(&w),
                VectorViewMut::from_slice(&mut m_vec),
                exec,
                stack,
            )?;
            op.apply(
                VectorView::from_slice(&m_vec),
                VectorViewMut::from_slice(&mut n_vec),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            // 3. Fused vector updates for (z, q, s, p) and (x, r, u, w).
            let alpha_t = T::from_real(alpha);
            let beta_t = T::from_real(beta);
            let x_nf = update_pipelined_vectors(
                alpha_t, beta_t, has_prev, &m_vec, &n_vec, &mut x, &mut r, &mut u, &mut w, &mut z,
                &mut q, &mut s, &mut p, exec,
            );

            if x_nf {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: T::Real::from_f64(f64::NAN),
                });
            }

            gamma_prev = if has_prev {
                gamma
            } else {
                gamma_prev.max(gamma)
            };

            if !has_prev && !just_replaced {
                gamma_prev = gamma;
            }

            alpha_prev = alpha;
            has_prev = true;

            // 4. Periodic residual replacement preserving full conjugacy (Ghysels–Vanroose §3.3).
            let periodic_replace = options.residual_replacement_interval > 0
                && iter.is_multiple_of(options.residual_replacement_interval);

            res_norm = par_stopping_norm(&r, options.iterative.norm, exec);

            if !res_norm.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            if res_norm <= tol || periodic_replace {
                for i in 0..n {
                    r[i] = rhs[i];
                }
                op.apply(
                    x.as_view(),
                    VectorViewMut::from_slice(&mut r),
                    Accum::Add,
                    -T::ONE,
                    exec,
                    stack,
                )?;
                let true_res = par_stopping_norm(&r, options.iterative.norm, exec);

                if !true_res.is_finite() || x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: true_res,
                    });
                }

                res_norm = true_res;

                if res_norm <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: iter,
                        residual: res_norm,
                    });
                }

                if iter < options.iterative.max_iterations {
                    // Refresh u, w, s, q, z from exact r and p to maintain exact conjugacy.
                    precond.apply(
                        VectorView::from_slice(&r),
                        VectorViewMut::from_slice(&mut u),
                        exec,
                        stack,
                    )?;
                    op.apply(
                        VectorView::from_slice(&u),
                        VectorViewMut::from_slice(&mut w),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;
                    op.apply(
                        VectorView::from_slice(&p),
                        VectorViewMut::from_slice(&mut s),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;
                    precond.apply(
                        VectorView::from_slice(&s),
                        VectorViewMut::from_slice(&mut q),
                        exec,
                        stack,
                    )?;
                    op.apply(
                        VectorView::from_slice(&q),
                        VectorViewMut::from_slice(&mut z),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;
                    just_replaced = true;
                }
            }
        }

        Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.iterative.max_iterations,
            last_residual: res_norm,
        })
    }

    /// Start at zero and require convergence.
    ///
    /// # Errors
    ///
    /// Returns [`KrylovError::Solve`] on invalid inputs / operator failure or
    /// [`KrylovError::NotConverged`] if the solve stops without converging.
    pub fn solve<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        options: PipelinedCgOptions<T::Real>,
    ) -> Result<Col<T>, KrylovError<T::Real>> {
        let mut x = Col::try_zeros(rhs.len()).map_err(SolveError::from)?;
        let mut buf = MemBuffer::new(Self::scratch_req(op, precond, Executor::Seq));
        let outcome = Self::solve_in_place(
            op,
            precond,
            rhs,
            x.view_mut(),
            options,
            Executor::Seq,
            &mut buf,
        )?;
        outcome.ensure_converged()?;
        Ok(x)
    }
}
