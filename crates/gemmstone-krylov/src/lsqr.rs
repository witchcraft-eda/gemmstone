//! Matrix-free rectangular least-squares and minimum-norm Krylov solvers (`LSQR` and `LSMR`)
//! based on Golub–Kahan bidiagonalization.
//!
//! Both [`Lsqr`] (Paige & Saunders, 1982) and [`Lsmr`] (Fong & Saunders, 2011) solve
//!
//! ```text
//! min_x  ||A x - b||_2^2 + damp^2 ||x||_2^2
//! ```
//!
//! for general real or complex `m × n` linear operators [`LinOp<T>`] that support both
//! `NoTrans` (`A v`) and `ConjTrans` (`Aᴴ u`) applications.
//!
//! - For compatible systems (`A x = b`), both solvers converge to the minimum-norm solution
//!   when `A` is underdetermined (`m < n`) or rank-deficient.
//! - For incompatible overdetermined systems (`m > n`), [`Lsqr`] minimizes `||r_k||_2`
//!   monotonically while [`Lsmr`] minimizes both `||r_k||_2` and `||Aᴴ r_k||_2` monotonically,
//!   often terminating earlier on ill-conditioned or incompatible least-squares problems.

use crate::{KrylovError, NonConvergence, TerminationReason, norm2, view_norm2};
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, ExecContext, Executor, Float, KernelReal, KernelScalar,
    LANE_ALIGN, LinOp, Magnitude, MemBuffer, One, Scratch, SolveError, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_matrix::Col;

/// Stopping criteria and Tikhonov damping for [`Lsqr`] and [`Lsmr`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LsqrOptions<R: KernelReal> {
    /// Maximum number of Golub–Kahan bidiagonalization iterations.
    pub max_iterations: usize,
    /// Relative tolerance on matrix/normal-equation perturbations (`A`).
    pub atol: R,
    /// Relative tolerance on right-hand side perturbations (`b`).
    pub btol: R,
    /// Upper bound on estimated `cond([A; damp I])`; zero disables condition-limit stopping.
    pub conlim: R,
    /// Nonnegative Tikhonov regularization parameter `λ` in `||A x - b||_2^2 + λ^2 ||x||_2^2`.
    pub damp: R,
}

impl<R: KernelReal> Default for LsqrOptions<R> {
    fn default() -> Self {
        let tol = R::EPSILON.sqrt();
        let conlim = if R::IS_F32 {
            R::from_f64(1e6)
        } else {
            R::from_f64(1e12)
        };

        Self {
            max_iterations: 1000,
            atol: tol,
            btol: tol,
            conlim,
            damp: R::ZERO,
        }
    }
}

impl<R: KernelReal> LsqrOptions<R> {
    /// Return a copy with `max_iterations` updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Return a copy with `atol` updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.atol = atol;
        self
    }

    /// Return a copy with `btol` updated.
    #[inline]
    pub fn with_btol(mut self, btol: R) -> Self {
        self.btol = btol;
        self
    }

    /// Return a copy with both `atol` and `btol` updated to `tol`.
    #[inline]
    pub fn with_tol(mut self, tol: R) -> Self {
        self.atol = tol;
        self.btol = tol;
        self
    }

    /// Return a copy with `conlim` updated (`0` disables condition-limit stopping).
    #[inline]
    pub fn with_conlim(mut self, conlim: R) -> Self {
        self.conlim = conlim;
        self
    }

    /// Return a copy with the Tikhonov damping parameter `damp` (`λ >= 0`) updated.
    #[inline]
    pub fn with_damp(mut self, damp: R) -> Self {
        self.damp = damp;
        self
    }

    /// Validate all option fields before allocating scratch or starting iteration.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `atol`, `btol`, `conlim`, or `damp` is negative
    /// or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        for (name, value) in [
            ("atol", self.atol),
            ("btol", self.btol),
            ("conlim", self.conlim),
            ("damp", self.damp),
        ] {
            if !value.is_finite() || value < R::ZERO {
                return Err(SolveError::InvalidOption {
                    name,
                    requirement: "finite and nonnegative",
                });
            }
        }

        Ok(())
    }
}

/// Condition that terminated an [`Lsqr`] or [`Lsmr`] solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsqrStopReason {
    /// Right-hand side `b` is identically zero (exact solution `x = 0`).
    ZeroRhs,
    /// Compatible residual bound met: `||r||_2 <= btol ||b||_2 + atol ||A||_F ||x||_2`.
    Compatible,
    /// Normal-equation optimality met: `||Aᴴ r - λ² x||_2 <= atol ||A||_F ||r||_2`.
    LeastSquares,
    /// Estimated condition number reached `options.conlim`.
    ConditionLimit,
    /// Iteration budget `options.max_iterations` was exhausted.
    MaxIterations,
    /// A non-finite input or intermediate scalar was encountered.
    NonFinite,
}

/// Convergence status and spectral/norm diagnostics returned by [`Lsqr`] and [`Lsmr`].
#[must_use = "check convergence before using the iterate"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LsqrOutcome<R: KernelReal> {
    /// Number of Golub–Kahan iterations completed.
    pub iterations: usize,
    /// Whether the stopping criterion was satisfied (`ZeroRhs`, `Compatible`, or `LeastSquares`).
    pub converged: bool,
    /// Exact condition that stopped the solver.
    pub reason: LsqrStopReason,
    /// Estimated augmented residual norm `sqrt(||b - A x||_2^2 + damp^2 ||x||_2^2)`.
    pub r_norm: R,
    /// Estimated normal-equation residual norm `||Aᴴ (b - A x) - damp^2 x||_2`.
    pub ar_norm: R,
    /// Estimated Frobenius norm of the augmented operator `[A; damp I]`.
    pub a_norm: R,
    /// Estimated condition number of `[A; damp I]`.
    pub a_cond: R,
    /// Euclidean norm `||x||_2` of the computed iterate.
    pub x_norm: R,
}

impl<R: KernelReal> LsqrOutcome<R> {
    /// Returns `true` if the solver reached a compatible or least-squares convergence criterion.
    #[inline]
    pub fn is_converged(&self) -> bool {
        self.converged
    }

    /// Require convergence, converting an unconverged outcome into [`NonConvergence`].
    ///
    /// # Errors
    /// Returns [`NonConvergence`] with the termination reason, iteration count, and final residual
    /// norm if the solve did not converge.
    #[inline]
    pub fn ensure_converged(self) -> Result<(), NonConvergence<R>> {
        if self.converged {
            return Ok(());
        }

        let reason = match self.reason {
            LsqrStopReason::MaxIterations => TerminationReason::MaxIterations,
            LsqrStopReason::ConditionLimit => TerminationReason::Stagnated,
            LsqrStopReason::NonFinite => TerminationReason::NonFinite,
            LsqrStopReason::ZeroRhs | LsqrStopReason::Compatible | LsqrStopReason::LeastSquares => {
                unreachable!()
            }
        };

        Err(NonConvergence {
            reason,
            iterations: self.iterations,
            last_residual: self.r_norm,
        })
    }
}

/// Matrix-free LSQR solver (Paige & Saunders, 1982) for general real or complex rectangular
/// linear least-squares and minimum-norm problems.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lsqr;

/// Matrix-free LSMR solver (Fong & Saunders, 2011) for general real or complex rectangular
/// linear least-squares problems with monotonic decrease of both `||r||_2` and `||Aᴴ r||_2`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lsmr;

#[inline]
fn op_bidiag_scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized>(
    op: &A,
    exec: Executor<'_>,
) -> StackReq {
    op.apply_scratch_req(exec)
        .or(op.apply_block_scratch_req(ConjTrans::ConjTrans, 1, exec))
}

#[inline]
fn sym_ortho<R: KernelReal>(a: R, b: R) -> (R, R, R) {
    if b == R::ZERO {
        let c = if a >= R::ZERO { R::ONE } else { -R::ONE };
        return (c, R::ZERO, a.abs());
    }
    if a == R::ZERO {
        let s = if b >= R::ZERO { R::ONE } else { -R::ONE };
        return (R::ZERO, s, b.abs());
    }

    if b.abs() > a.abs() {
        let tau = KernelScalar::div_fast(a, b);
        let sign_b = if b >= R::ZERO { R::ONE } else { -R::ONE };
        let s = KernelScalar::div_fast(sign_b, (R::ONE + tau * tau).sqrt());
        let c = s * tau;
        let r = KernelScalar::div_fast(b, s);
        (c, s, r)
    } else {
        let tau = KernelScalar::div_fast(b, a);
        let sign_a = if a >= R::ZERO { R::ONE } else { -R::ONE };
        let c = KernelScalar::div_fast(sign_a, (R::ONE + tau * tau).sqrt());
        let s = c * tau;
        let r = KernelScalar::div_fast(a, c);
        (c, s, r)
    }
}

#[inline]
fn scale_slice<T: KernelScalar>(v: &mut [T], factor: T::Real) {
    for entry in v.iter_mut() {
        *entry = entry.scale(factor);
    }
}

#[inline]
fn check_stop_criteria<R: KernelReal>(
    r_norm: R,
    ar_norm: R,
    a_norm: R,
    a_cond: R,
    x_norm: R,
    b_norm: R,
    options: LsqrOptions<R>,
) -> Option<(bool, LsqrStopReason)> {
    let eps = R::EPSILON;

    if !r_norm.is_finite()
        || !ar_norm.is_finite()
        || !a_norm.is_finite()
        || !x_norm.is_finite()
        || !a_cond.is_finite()
    {
        return Some((false, LsqrStopReason::NonFinite));
    }

    if r_norm == R::ZERO {
        return Some((true, LsqrStopReason::Compatible));
    }

    let rtol = options.btol * b_norm + options.atol * a_norm * x_norm;
    if r_norm <= rtol {
        return Some((true, LsqrStopReason::Compatible));
    }

    if ar_norm == R::ZERO || (a_norm > R::ZERO && ar_norm <= options.atol * a_norm * r_norm) {
        return Some((true, LsqrStopReason::LeastSquares));
    }

    if options.conlim > R::ZERO && a_cond >= options.conlim {
        return Some((false, LsqrStopReason::ConditionLimit));
    }

    // Machine-precision convergence fallback when caller passes very small tolerances.
    let test1 = KernelScalar::div_fast(r_norm, b_norm);
    let denom1 = R::ONE + KernelScalar::div_fast(a_norm * x_norm, b_norm);
    let t1 = KernelScalar::div_fast(test1, denom1);
    if t1 <= eps {
        return Some((true, LsqrStopReason::Compatible));
    }

    if a_norm > R::ZERO {
        let test2 = KernelScalar::div_fast(ar_norm, a_norm * r_norm);
        if test2 <= eps {
            return Some((true, LsqrStopReason::LeastSquares));
        }
    }

    if a_cond > R::ZERO && KernelScalar::div_fast(R::ONE, a_cond) <= eps {
        return Some((false, LsqrStopReason::ConditionLimit));
    }

    None
}

fn validate_dims<T: KernelScalar, A: LinOp<T> + ?Sized>(
    op: &A,
    rhs: VectorView<'_, T>,
    x: VectorView<'_, T>,
) -> Result<(), SolveError> {
    if rhs.len() != op.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (op.nrows(), 1),
            actual: (rhs.len(), 1),
        });
    }
    if x.len() != op.ncols() {
        return Err(SolveError::DimensionMismatch {
            expected: (op.ncols(), 1),
            actual: (x.len(), 1),
        });
    }

    Ok(())
}

impl Lsqr {
    /// Transient scratch required by [`Lsqr::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        exec: Executor<'_>,
    ) -> StackReq {
        let m = op.nrows();
        let n = op.ncols();
        if m == 0 || n == 0 {
            return StackReq::EMPTY;
        }

        let req_u = StackReq::new_aligned::<T>(m, LANE_ALIGN);
        let req_v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let req_w = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let req_op = op_bidiag_scratch_req(op, exec);

        req_u.and(req_v).and(req_w).and(req_op)
    }

    /// Solve `min_x ||A x - b||_2^2 + damp^2 ||x||_2^2` in place with zero heap allocations.
    ///
    /// Overwrites `x` starting from zero so underdetermined systems produce the minimum-norm
    /// solution and damped systems minimize `||A x - b||_2^2 + damp^2 ||x||_2^2`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` or `x` has mismatched length, `options` are invalid,
    /// scratch is insufficient, execution is cancelled, or `op.apply` / `op.apply_trans` fails.
    pub fn solve_in_place<'s, T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: LsqrOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<LsqrOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        validate_dims(op, rhs, x.as_view())?;
        options.validate()?;

        let m = op.nrows();
        let n = op.ncols();
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::scratch_req(op, exec))?;

        for i in 0..n {
            x[i] = T::ZERO;
        }

        if m == 0 {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::ZeroRhs,
                r_norm: T::Real::ZERO,
                ar_norm: T::Real::ZERO,
                a_norm: options.damp,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        let b_norm = view_norm2(rhs);
        if !b_norm.is_finite() || rhs.iter().any(|v| !v.is_finite()) {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: false,
                reason: LsqrStopReason::NonFinite,
                r_norm: T::Real::from_f64(f64::NAN),
                ar_norm: T::Real::from_f64(f64::NAN),
                a_norm: T::Real::ZERO,
                a_cond: T::Real::ZERO,
                x_norm: T::Real::ZERO,
            });
        }

        if b_norm == T::Real::ZERO {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::ZeroRhs,
                r_norm: T::Real::ZERO,
                ar_norm: T::Real::ZERO,
                a_norm: options.damp,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        if n == 0 {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::LeastSquares,
                r_norm: b_norm,
                ar_norm: T::Real::ZERO,
                a_norm: T::Real::ZERO,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        let (mut u, stack) = stack.make_aligned_with::<T>(m, LANE_ALIGN, |i| rhs[i]);
        let (mut v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let inv_beta = KernelScalar::div_fast(T::Real::ONE, b_norm);
        scale_slice(&mut u, inv_beta);

        op.apply_trans(
            ConjTrans::ConjTrans,
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut v),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        let mut alpha = norm2(&v);
        if !alpha.is_finite() {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: false,
                reason: LsqrStopReason::NonFinite,
                r_norm: b_norm,
                ar_norm: T::Real::from_f64(f64::NAN),
                a_norm: T::Real::ZERO,
                a_cond: T::Real::ZERO,
                x_norm: T::Real::ZERO,
            });
        }

        if alpha == T::Real::ZERO {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::LeastSquares,
                r_norm: b_norm,
                ar_norm: T::Real::ZERO,
                a_norm: options.damp,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        scale_slice(&mut v, KernelScalar::div_fast(T::Real::ONE, alpha));
        w.copy_from_slice(&v);

        let damp = options.damp;
        let mut phibar = b_norm;
        let mut rhobar = alpha;
        let mut anorm = T::Real::ZERO;
        let mut ddnorm_sqrt = T::Real::ZERO;
        let mut res2 = T::Real::ZERO;
        let mut r_norm = b_norm;
        let mut ar_norm = alpha * b_norm;
        let mut a_cond = T::Real::ONE;
        let mut x_norm = T::Real::ZERO;

        for iter in 1..=options.max_iterations {
            exec.check_cancelled()?;

            // 1. Golub–Kahan bidiagonalization: u <- A v - alpha u; v <- Aᴴ u - beta v.
            scale_slice(&mut u, -alpha);
            op.apply(
                VectorView::from_slice(&v),
                VectorViewMut::from_slice(&mut u),
                Accum::Add,
                T::ONE,
                exec,
                stack,
            )?;

            let beta = norm2(&u);
            anorm = anorm.hypot(alpha).hypot(beta).hypot(damp);

            if beta > T::Real::ZERO {
                scale_slice(&mut u, KernelScalar::div_fast(T::Real::ONE, beta));
                scale_slice(&mut v, -beta);
                op.apply_trans(
                    ConjTrans::ConjTrans,
                    VectorView::from_slice(&u),
                    VectorViewMut::from_slice(&mut v),
                    Accum::Add,
                    T::ONE,
                    exec,
                    stack,
                )?;

                alpha = norm2(&v);
                if alpha > T::Real::ZERO {
                    scale_slice(&mut v, KernelScalar::div_fast(T::Real::ONE, alpha));
                }
            } else {
                alpha = T::Real::ZERO;
            }

            // 2. Damping plane rotation (when damp > 0).
            let rhobar1 = if damp > T::Real::ZERO {
                let (cs1, sn1, r1) = sym_ortho(rhobar, damp);
                let psi = sn1 * phibar;
                phibar *= cs1;
                res2 = res2.hypot(psi);
                r1
            } else {
                rhobar
            };

            // 3. Main orthogonal rotation eliminating beta.
            let (cs, sn, rho) = sym_ortho(rhobar1, beta);
            if rho == T::Real::ZERO || !rho.is_finite() {
                return Ok(LsqrOutcome {
                    iterations: iter,
                    converged: false,
                    reason: LsqrStopReason::NonFinite,
                    r_norm,
                    ar_norm,
                    a_norm: anorm,
                    a_cond,
                    x_norm,
                });
            }

            let theta = sn * alpha;
            rhobar = -cs * alpha;
            let phi = cs * phibar;
            phibar *= sn;
            let tau = sn * phi;

            // 4. Update x, w, and condition/norm estimates.
            let t1 = KernelScalar::div_fast(phi, rho);
            let t2 = KernelScalar::div_fast(-theta, rho);
            let dk_norm = KernelScalar::div_fast(norm2(&w), rho);
            ddnorm_sqrt = ddnorm_sqrt.hypot(dk_norm);

            let t1_t = T::from_real(t1);
            let t2_t = T::from_real(t2);
            for i in 0..n {
                x[i] = Arithmetic::mul_add(t1_t, w[i], x[i]);
                w[i] = Arithmetic::mul_add(t2_t, w[i], v[i]);
            }

            x_norm = view_norm2(x.as_view());
            r_norm = phibar.hypot(res2);
            ar_norm = alpha * tau.abs();
            a_cond = anorm * ddnorm_sqrt;

            if let Some((converged, reason)) =
                check_stop_criteria(r_norm, ar_norm, anorm, a_cond, x_norm, b_norm, options)
            {
                return Ok(LsqrOutcome {
                    iterations: iter,
                    converged,
                    reason,
                    r_norm,
                    ar_norm,
                    a_norm: anorm,
                    a_cond,
                    x_norm,
                });
            }
        }

        Ok(LsqrOutcome {
            iterations: options.max_iterations,
            converged: false,
            reason: LsqrStopReason::MaxIterations,
            r_norm,
            ar_norm,
            a_norm: anorm,
            a_cond,
            x_norm,
        })
    }

    /// Solve in place using a borrowed [`ExecContext`] (e.g. `&mut SolveWorkspace`,
    /// `&mut MemBuffer`, `&mut MemStack`, or `(exec, scratch)`).
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_with_context<'c, T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        options: LsqrOptions<T::Real>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<LsqrOutcome<T::Real>, SolveError> {
        let ctx = ctx.into();
        Self::solve_in_place(op, rhs, x, options, ctx.exec, ctx.scratch)
    }

    /// Allocate the solution vector and return both the final iterate and [`LsqrOutcome`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if allocating the solution vector fails or under the same conditions
    /// as [`Self::solve_in_place`].
    pub fn solve_with_outcome<T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        options: LsqrOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<(Col<T>, LsqrOutcome<T::Real>), SolveError> {
        let mut x = Col::try_zeros(op.ncols())?;
        let mut buf = MemBuffer::new(Self::scratch_req(op, exec));
        let outcome = Self::solve_in_place(op, rhs, x.view_mut(), options, exec, &mut buf)?;
        Ok((x, outcome))
    }

    /// Allocate the solution vector and require convergence, returning [`KrylovError`] otherwise.
    ///
    /// # Errors
    /// Returns [`KrylovError::Solve`] if allocation, validation, cancellation, or operator
    /// application fails, or [`KrylovError::NotConverged`] if the iteration does not converge.
    pub fn solve<T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        options: LsqrOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<Col<T>, KrylovError<T::Real>> {
        let (x, outcome) = Self::solve_with_outcome(op, rhs, options, exec)?;
        outcome.ensure_converged()?;
        Ok(x)
    }
}

impl Lsmr {
    /// Transient scratch required by [`Lsmr::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        exec: Executor<'_>,
    ) -> StackReq {
        let m = op.nrows();
        let n = op.ncols();
        if m == 0 || n == 0 {
            return StackReq::EMPTY;
        }

        let req_u = StackReq::new_aligned::<T>(m, LANE_ALIGN);
        let req_v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let req_h = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let req_hbar = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let req_op = op_bidiag_scratch_req(op, exec);

        req_u.and(req_v).and(req_h).and(req_hbar).and(req_op)
    }

    /// Solve `min_x ||A x - b||_2^2 + damp^2 ||x||_2^2` in place with zero heap allocations.
    ///
    /// Overwrites `x` starting from zero so underdetermined systems produce the minimum-norm
    /// solution and damped systems minimize `||A x - b||_2^2 + damp^2 ||x||_2^2`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` or `x` has mismatched length, `options` are invalid,
    /// scratch is insufficient, execution is cancelled, or `op.apply` / `op.apply_trans` fails.
    pub fn solve_in_place<'s, T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: LsqrOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<LsqrOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        validate_dims(op, rhs, x.as_view())?;
        options.validate()?;

        let m = op.nrows();
        let n = op.ncols();
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::scratch_req(op, exec))?;

        for i in 0..n {
            x[i] = T::ZERO;
        }

        if m == 0 {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::ZeroRhs,
                r_norm: T::Real::ZERO,
                ar_norm: T::Real::ZERO,
                a_norm: options.damp,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        let b_norm = view_norm2(rhs);
        if !b_norm.is_finite() || rhs.iter().any(|v| !v.is_finite()) {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: false,
                reason: LsqrStopReason::NonFinite,
                r_norm: T::Real::from_f64(f64::NAN),
                ar_norm: T::Real::from_f64(f64::NAN),
                a_norm: T::Real::ZERO,
                a_cond: T::Real::ZERO,
                x_norm: T::Real::ZERO,
            });
        }

        if b_norm == T::Real::ZERO {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::ZeroRhs,
                r_norm: T::Real::ZERO,
                ar_norm: T::Real::ZERO,
                a_norm: options.damp,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        if n == 0 {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::LeastSquares,
                r_norm: b_norm,
                ar_norm: T::Real::ZERO,
                a_norm: T::Real::ZERO,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        let (mut u, stack) = stack.make_aligned_with::<T>(m, LANE_ALIGN, |i| rhs[i]);
        let (mut v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut h, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut hbar, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        scale_slice(&mut u, KernelScalar::div_fast(T::Real::ONE, b_norm));
        op.apply_trans(
            ConjTrans::ConjTrans,
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut v),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        let mut alpha = norm2(&v);
        if !alpha.is_finite() {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: false,
                reason: LsqrStopReason::NonFinite,
                r_norm: b_norm,
                ar_norm: T::Real::from_f64(f64::NAN),
                a_norm: T::Real::ZERO,
                a_cond: T::Real::ZERO,
                x_norm: T::Real::ZERO,
            });
        }

        if alpha == T::Real::ZERO {
            return Ok(LsqrOutcome {
                iterations: 0,
                converged: true,
                reason: LsqrStopReason::LeastSquares,
                r_norm: b_norm,
                ar_norm: T::Real::ZERO,
                a_norm: options.damp,
                a_cond: T::Real::ONE,
                x_norm: T::Real::ZERO,
            });
        }

        scale_slice(&mut v, KernelScalar::div_fast(T::Real::ONE, alpha));
        h.copy_from_slice(&v);

        let damp = options.damp;
        let mut alphabar = alpha;
        let mut zetabar = alpha * b_norm;
        let mut rho = T::Real::ONE;
        let mut rhobar = T::Real::ONE;
        let mut cbar = T::Real::ONE;
        let mut sbar = T::Real::ZERO;

        // Fong–Saunders residual and condition-number recurrence state.
        let mut betadd = b_norm;
        let mut betad = T::Real::ZERO;
        let mut rhodold = T::Real::ONE;
        let mut tautildeold = T::Real::ZERO;
        let mut thetatilde = T::Real::ZERO;
        let mut zeta = T::Real::ZERO;
        let mut d_sqrt = T::Real::ZERO;

        let mut anorm = T::Real::ZERO;
        let mut maxrbar = T::Real::ZERO;
        let mut minrbar = T::Real::MAX;

        let mut r_norm = b_norm;
        let mut ar_norm = zetabar;
        let mut a_cond = T::Real::ONE;
        let mut x_norm = T::Real::ZERO;

        for iter in 1..=options.max_iterations {
            exec.check_cancelled()?;

            // 1. Golub–Kahan bidiagonalization.
            scale_slice(&mut u, -alpha);
            op.apply(
                VectorView::from_slice(&v),
                VectorViewMut::from_slice(&mut u),
                Accum::Add,
                T::ONE,
                exec,
                stack,
            )?;

            let beta = norm2(&u);
            anorm = anorm.hypot(alpha).hypot(beta).hypot(damp);

            if beta > T::Real::ZERO {
                scale_slice(&mut u, KernelScalar::div_fast(T::Real::ONE, beta));
                scale_slice(&mut v, -beta);
                op.apply_trans(
                    ConjTrans::ConjTrans,
                    VectorView::from_slice(&u),
                    VectorViewMut::from_slice(&mut v),
                    Accum::Add,
                    T::ONE,
                    exec,
                    stack,
                )?;

                alpha = norm2(&v);
                if alpha > T::Real::ZERO {
                    scale_slice(&mut v, KernelScalar::div_fast(T::Real::ONE, alpha));
                }
            } else {
                alpha = T::Real::ZERO;
            }

            // 2. Damping rotation P_hat_k.
            let (chat, shat, alphahat) = if damp > T::Real::ZERO {
                sym_ortho(alphabar, damp)
            } else {
                (T::Real::ONE, T::Real::ZERO, alphabar)
            };

            // 3. First QR rotation P_k on B_k.
            let rhoold = rho;
            let (c, s, rho_new) = sym_ortho(alphahat, beta);
            rho = rho_new;
            if rho == T::Real::ZERO || !rho.is_finite() {
                return Ok(LsqrOutcome {
                    iterations: iter,
                    converged: false,
                    reason: LsqrStopReason::NonFinite,
                    r_norm,
                    ar_norm,
                    a_norm: anorm,
                    a_cond,
                    x_norm,
                });
            }

            let thetanew = s * alpha;
            alphabar = c * alpha;

            // 4. Second QR rotation P_bar_k on R_k^T.
            let rhobarold = rhobar;
            let zetaold = zeta;
            let thetabar = sbar * rho;
            let rhotemp = cbar * rho;
            let (cbar_new, sbar_new, rhobar_new) = sym_ortho(rhotemp, thetanew);
            cbar = cbar_new;
            sbar = sbar_new;
            rhobar = rhobar_new;
            if rhobar == T::Real::ZERO || !rhobar.is_finite() {
                return Ok(LsqrOutcome {
                    iterations: iter,
                    converged: false,
                    reason: LsqrStopReason::NonFinite,
                    r_norm,
                    ar_norm,
                    a_norm: anorm,
                    a_cond,
                    x_norm,
                });
            }

            zeta = cbar * zetabar;
            zetabar = -sbar * zetabar;

            // 5. Update hbar, x, and h.
            let hbar_scale = -KernelScalar::div_fast(thetabar * rho, rhoold * rhobarold);
            let x_scale = KernelScalar::div_fast(zeta, rho * rhobar);
            let h_scale = -KernelScalar::div_fast(thetanew, rho);

            let hbar_t = T::from_real(hbar_scale);
            let x_t = T::from_real(x_scale);
            let h_t = T::from_real(h_scale);
            for i in 0..n {
                let new_hbar = Arithmetic::mul_add(hbar_t, hbar[i], h[i]);
                hbar[i] = new_hbar;
                x[i] = Arithmetic::mul_add(x_t, new_hbar, x[i]);
                h[i] = Arithmetic::mul_add(h_t, h[i], v[i]);
            }

            // 6. Estimate ||r_k||_2, ||Aᴴ r_k - λ² x_k||_2, and cond(A).
            let betaacute = chat * betadd;
            let betacheck = -shat * betadd;
            let betahat = c * betaacute;
            betadd = -s * betaacute;

            let thetatildeold = thetatilde;
            let (ctildeold, stildeold, rhotildeold) = sym_ortho(rhodold, thetatildeold);
            thetatilde = stildeold * rhobar;
            rhodold = ctildeold * rhobar;
            betad = -stildeold * betad + ctildeold * betahat;

            tautildeold =
                KernelScalar::div_fast(zetaold - thetatildeold * tautildeold, rhotildeold);
            let taud = KernelScalar::div_fast(zeta - thetatilde * tautildeold, rhodold);
            d_sqrt = d_sqrt.hypot(betacheck);

            r_norm = d_sqrt.hypot(betad - taud).hypot(betadd);
            ar_norm = zetabar.abs();
            x_norm = view_norm2(x.as_view());

            if iter > 1 {
                maxrbar = maxrbar.max(rhobarold);
                minrbar = minrbar.min(rhobarold);
            }
            let r_max = maxrbar.max(rhotemp);
            let r_min = minrbar.min(rhotemp);
            a_cond = if r_min > T::Real::ZERO {
                KernelScalar::div_fast(r_max, r_min)
            } else {
                T::Real::ONE
            };

            if let Some((converged, reason)) =
                check_stop_criteria(r_norm, ar_norm, anorm, a_cond, x_norm, b_norm, options)
            {
                return Ok(LsqrOutcome {
                    iterations: iter,
                    converged,
                    reason,
                    r_norm,
                    ar_norm,
                    a_norm: anorm,
                    a_cond,
                    x_norm,
                });
            }
        }

        Ok(LsqrOutcome {
            iterations: options.max_iterations,
            converged: false,
            reason: LsqrStopReason::MaxIterations,
            r_norm,
            ar_norm,
            a_norm: anorm,
            a_cond,
            x_norm,
        })
    }

    /// Solve in place using a borrowed [`ExecContext`] (e.g. `&mut SolveWorkspace`,
    /// `&mut MemBuffer`, `&mut MemStack`, or `(exec, scratch)`).
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_with_context<'c, T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        options: LsqrOptions<T::Real>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<LsqrOutcome<T::Real>, SolveError> {
        let ctx = ctx.into();
        Self::solve_in_place(op, rhs, x, options, ctx.exec, ctx.scratch)
    }

    /// Allocate the solution vector and return both the final iterate and [`LsqrOutcome`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if allocating the solution vector fails or under the same conditions
    /// as [`Self::solve_in_place`].
    pub fn solve_with_outcome<T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        options: LsqrOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<(Col<T>, LsqrOutcome<T::Real>), SolveError> {
        let mut x = Col::try_zeros(op.ncols())?;
        let mut buf = MemBuffer::new(Self::scratch_req(op, exec));
        let outcome = Self::solve_in_place(op, rhs, x.view_mut(), options, exec, &mut buf)?;
        Ok((x, outcome))
    }

    /// Allocate the solution vector and require convergence, returning [`KrylovError`] otherwise.
    ///
    /// # Errors
    /// Returns [`KrylovError::Solve`] if allocation, validation, cancellation, or operator
    /// application fails, or [`KrylovError::NotConverged`] if the iteration does not converge.
    pub fn solve<T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        rhs: VectorView<'_, T>,
        options: LsqrOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<Col<T>, KrylovError<T::Real>> {
        let (x, outcome) = Self::solve_with_outcome(op, rhs, options, exec)?;
        outcome.ensure_converged()?;
        Ok(x)
    }
}
