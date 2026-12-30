#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod arnoldi;
mod bicgstab;
mod block_cg;
mod block_gmres;
mod ca_gmres;
mod cg;
pub mod cycle;
pub mod device_solvers;
pub mod eig;
mod fcg;
mod fgmres;
pub mod gcrodr;
mod gmres;
pub mod hb_precond;
mod lsqr;
mod minres;
mod mixed;
mod pipelined_cg;
mod pipelined_gmres;
mod plan;
mod rcg;
mod recycle_la;
mod rminres;
mod vec_ops;

use gemmstone_core::{Float, KernelReal, KernelScalar, Magnitude, Scaled, Zero};

pub use arnoldi::{
    Arnoldi, ArnoldiDecomposition, ArnoldiStep, EigenpairOutcome, ShiftInvertOptions,
    shift_invert_eigenpair, shift_invert_eigenpair_with_inverse,
};
pub use bicgstab::BiCgStab;
pub use block_cg::BlockCg;
pub use block_gmres::BlockGmres;
pub use ca_gmres::{CaBasisKind, CaGmres, CaGmresOptions};
pub use cg::Cg;
pub use device_solvers::{
    DeviceBlockGmres, DeviceBlockGmresWorkspace, DeviceBlockOutcome, DeviceCg, DeviceCgWorkspace,
    DeviceGmres, DeviceGmresWorkspace, DeviceKrylovSchur, DeviceKrylovSchurResult,
    DeviceKrylovSchurWorkspace, DeviceLanczos, DeviceLanczosWorkspace, DeviceSymmetricEigenResult,
};
pub use eig::{
    EigenWhich, KrylovSchur, KrylovSchurOptions, KrylovSchurResult, SparseEigenOptions,
    SymmetricEigenResult, UnsymmetricEigenResult, implicitly_restarted_arnoldi,
    implicitly_restarted_arnoldi_generalized, thick_restart_lanczos,
    thick_restart_lanczos_generalized,
};
pub use fcg::FlexibleCg;
pub use fgmres::Fgmres;
pub use gcrodr::{
    BlockGcroDr, BlockGcroDrOptions, BlockGcroDrOutcome, BlockGcroDrWorkspace, GcroDr,
    GcroDrOptions,
};
pub use gemmstone_matrix::Col;
pub use gmres::Gmres;
pub use hb_precond::{
    BlockDiagonalPreconditioner, CirculantBlockPreconditioner, RealCirculantBlockPreconditioner,
};
pub use lsqr::{Lsmr, Lsqr, LsqrOptions, LsqrOutcome, LsqrStopReason};
pub use minres::Minres;
pub use mixed::{DiagonalScaling, MixedPrecisionPreconditioner, MixedPrecisionScalar};
pub use pipelined_cg::{PipelinedCg, PipelinedCgOptions};
pub use pipelined_gmres::{PipelinedGmres, PipelinedGmresOptions};
pub use plan::{KrylovConfig, KrylovError, KrylovMethod, KrylovPlan};
pub use rcg::{RecycledPcg, RecycledPcgOptions, RecycledPcgReport};
pub use rminres::{RecycledMinres, RecycledMinresOptions, RecycledMinresReport};

/// Norm used to evaluate right-hand side and residual magnitudes in stopping checks.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StoppingNorm {
    /// Euclidean 2-norm `||v||_2` (default).
    #[default]
    L2,
    /// Infinity (maximum-magnitude) norm `||v||_∞ = max_i |v_i|`.
    LInf,
}

/// Stopping criteria for runtime method selection and one-shot solves.
///
/// For repeated solves, configure the method directly with [`Gmres::new`],
/// [`Cg::new`], or [`FlexibleCg::new`] and call [`KrylovConfig::prepare`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterativeOptions<R: KernelReal> {
    /// Maximum number of iterations (for GMRES, total inner Arnoldi iterations).
    /// Zero checks the initial residual without applying the preconditioner.
    pub max_iterations: usize,
    /// Relative residual tolerance: converge when `||b - A x|| <= max(atol, rtol * ||b||)`
    /// in the norm selected by [`Self::norm`].
    pub rtol: R,
    /// Absolute residual tolerance floor.
    pub atol: R,
    /// Restart Krylov subspace dimension (positive for [`Gmres`] and [`Fgmres`], ignored by other methods).
    pub restart: usize,
    /// Residual norm used for stopping checks (defaults to [`StoppingNorm::L2`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub norm: StoppingNorm,
}

impl<R: KernelReal> Default for IterativeOptions<R> {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            rtol: R::EPSILON.sqrt(),
            atol: R::ZERO,
            restart: 30,
            norm: StoppingNorm::L2,
        }
    }
}

impl<R: KernelReal> IterativeOptions<R> {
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

    /// Return a copy with `restart` updated.
    #[inline]
    pub fn with_restart(mut self, restart: usize) -> Self {
        self.restart = restart;
        self
    }

    /// Return a copy with the stopping [`StoppingNorm`] updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.norm = norm;
        self
    }
}

/// Explicit reason an iterative solver did not converge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminationReason {
    /// The iteration budget was exhausted.
    MaxIterations,
    /// The recurrence could no longer produce a valid step.
    Breakdown,
    /// The operator or preconditioner failed a positive-definiteness check.
    NotPositiveDefinite,
    /// An input vector or computed quantity failed a finiteness check.
    NonFinite,
    /// The iteration ceased to make sufficient progress.
    Stagnated,
}

/// Inspect this outcome even after applying `?` to the solver's result.
/// An incomplete iterate can still be useful, for example as a warm start.
///
/// ```compile_fail
/// #![deny(unused_must_use)]
/// use gemmstone_krylov::IterativeOutcome;
/// use gemmstone_core::SolveError;
/// fn solve(result: Result<IterativeOutcome<f64>, SolveError>) -> Result<(), SolveError> {
///     result?;
///     Ok(())
/// }
/// ```
///
/// Use [`Self::ensure_converged`] to propagate non-convergence with diagnostics.
#[must_use = "check convergence before using the iterate"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IterativeOutcome<R: KernelReal> {
    /// The residual met the requested tolerance.
    Converged {
        /// Iterations used, zero if the initial guess sufficed.
        iterations: usize,
        /// Final residual norm.
        residual: R,
    },
    /// The solver stopped before meeting the requested tolerance.
    NotConverged {
        /// Condition that stopped the iteration.
        reason: TerminationReason,
        /// Iteration count at termination.
        iterations: usize,
        /// Most recent residual norm, possibly non-finite.
        last_residual: R,
    },
}

/// Diagnostics returned by [`IterativeOutcome::ensure_converged`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error(
    "solver stopped after {iterations} iterations ({reason:?}, last residual {last_residual:?})"
)]
pub struct NonConvergence<R: KernelReal> {
    /// Condition that stopped the iteration.
    pub reason: TerminationReason,
    /// Iteration count at termination.
    pub iterations: usize,
    /// Most recent residual norm, possibly non-finite.
    pub last_residual: R,
}

impl<R: KernelReal> IterativeOutcome<R> {
    /// Require convergence while retaining the details of an incomplete solve.
    ///
    /// # Errors
    /// Returns [`NonConvergence`] with the termination reason, iteration count, and last residual
    /// norm if `self` is [`Self::NotConverged`].
    #[inline]
    pub fn ensure_converged(self) -> Result<(), NonConvergence<R>> {
        match self {
            Self::Converged { .. } => Ok(()),
            Self::NotConverged {
                reason,
                iterations,
                last_residual,
            } => Err(NonConvergence {
                reason,
                iterations,
                last_residual,
            }),
        }
    }

    /// Whether the residual met the requested tolerance.
    #[inline]
    pub fn is_converged(&self) -> bool {
        matches!(self, Self::Converged { .. })
    }

    /// Iteration count at termination, including unsuccessful solves.
    #[inline]
    pub fn iterations(&self) -> usize {
        match *self {
            Self::Converged { iterations, .. } | Self::NotConverged { iterations, .. } => {
                iterations
            }
        }
    }

    /// Last residual norm reported by the solver, possibly non-finite on failure.
    #[inline]
    pub fn residual(&self) -> R {
        match *self {
            Self::Converged { residual, .. }
            | Self::NotConverged {
                last_residual: residual,
                ..
            } => residual,
        }
    }
}

/// Convergence outcome and per-column diagnostics returned by block Krylov solvers
/// ([`BlockCg`] and [`BlockGmres`]).
#[must_use = "check convergence before using the iterate"]
#[derive(Clone, Debug, PartialEq)]
pub enum BlockIterativeOutcome<R: KernelReal> {
    /// Every right-hand side column met its requested stopping tolerance.
    Converged {
        /// Iterations executed, zero if the initial guess already satisfied all tolerances.
        iterations: usize,
        /// Final residual norm for each right-hand side column.
        column_residuals: alloc::vec::Vec<R>,
        /// Total number of linearly dependent or zero block columns deflated across the solve.
        deflated_columns: usize,
    },
    /// At least one right-hand side column stopped before meeting its requested tolerance.
    NotConverged {
        /// Condition that stopped the iteration.
        reason: TerminationReason,
        /// Iteration count at termination.
        iterations: usize,
        /// Most recent residual norm for each right-hand side column, possibly non-finite.
        column_residuals: alloc::vec::Vec<R>,
        /// Total number of linearly dependent or zero block columns deflated across the solve.
        deflated_columns: usize,
    },
}

impl<R: KernelReal> BlockIterativeOutcome<R> {
    /// Require convergence across all columns while retaining diagnostics on failure.
    ///
    /// # Errors
    /// Returns [`NonConvergence`] with the termination reason, iteration count, and maximum
    /// column residual norm if `self` is [`Self::NotConverged`].
    #[inline]
    pub fn ensure_converged(self) -> Result<(), NonConvergence<R>> {
        let max_res = self.max_residual();

        match self {
            Self::Converged { .. } => Ok(()),
            Self::NotConverged {
                reason, iterations, ..
            } => Err(NonConvergence {
                reason,
                iterations,
                last_residual: max_res,
            }),
        }
    }

    /// Whether every right-hand side column met its requested tolerance.
    #[inline]
    pub fn is_converged(&self) -> bool {
        matches!(self, Self::Converged { .. })
    }

    /// Iteration count at termination, including unsuccessful solves.
    #[inline]
    pub fn iterations(&self) -> usize {
        match self {
            Self::Converged { iterations, .. } | Self::NotConverged { iterations, .. } => {
                *iterations
            }
        }
    }

    /// Maximum residual norm across all right-hand side columns (`NaN` takes precedence).
    #[inline]
    pub fn max_residual(&self) -> R {
        let mut best = R::ZERO;

        for &res in self.column_residuals() {
            if res.is_nan() {
                return res;
            }
            if res > best {
                best = res;
            }
        }

        best
    }

    /// Per-column residual norms reported at termination.
    #[inline]
    pub fn column_residuals(&self) -> &[R] {
        match self {
            Self::Converged {
                column_residuals, ..
            }
            | Self::NotConverged {
                column_residuals, ..
            } => column_residuals.as_slice(),
        }
    }

    /// Total number of linearly dependent or zero block columns deflated across the solve.
    #[inline]
    pub fn deflated_columns(&self) -> usize {
        match self {
            Self::Converged {
                deflated_columns, ..
            }
            | Self::NotConverged {
                deflated_columns, ..
            } => *deflated_columns,
        }
    }

    /// Termination reason when `self` is [`Self::NotConverged`], or `None` if converged.
    #[inline]
    pub fn reason(&self) -> Option<TerminationReason> {
        match self {
            Self::Converged { .. } => None,
            Self::NotConverged { reason, .. } => Some(*reason),
        }
    }
}

type MaxGain<R> = Option<(Scaled<R>, Scaled<R>)>;

#[inline]
fn update_cancel_factor<R: KernelReal>(sa: R, sb: R, max_gain: &mut MaxGain<R>) -> R {
    if sa > R::ZERO && sb > R::ZERO {
        let sa_s = Scaled::new(sa);
        let sb_s = Scaled::new(sb);
        match *max_gain {
            None => {
                *max_gain = Some((sb_s, sa_s));
                R::ONE
            }
            Some((max_sb, max_sa)) => {
                let ratio = max_sb.product(sa_s).ratio(max_sa.product(sb_s));
                if !ratio.is_finite() {
                    R::from_f64(1e6)
                } else if ratio < R::ONE {
                    *max_gain = Some((sb_s, sa_s));
                    R::ONE
                } else {
                    ratio
                }
            }
        }
    } else {
        R::ONE
    }
}

/// Check a positive-definite quadratic form, allowing roundoff in its imaginary part.
#[inline]
fn check_hermitian_positive<T: KernelScalar>(
    dot: ScaledDot<T>,
    sa: T::Real,
    sb: T::Real,
    sqrt_n: T::Real,
    max_gain: &mut MaxGain<T::Real>,
) -> bool {
    !dot.is_zero()
        && dot.mantissa.real() > T::Real::ZERO
        && (dot.mantissa.imag() == T::Real::ZERO
            || check_hermitian_real(dot, sa, sb, sqrt_n, max_gain))
}

#[inline]
fn check_hermitian_real<T: KernelScalar>(
    dot: ScaledDot<T>,
    sa: T::Real,
    sb: T::Real,
    sqrt_n: T::Real,
    max_gain: &mut MaxGain<T::Real>,
) -> bool {
    // MINRES also uses this gain estimate in the real bilinear symmetry check.
    let cancel_factor = update_cancel_factor(sa, sb, max_gain);
    let im_abs = dot.mantissa.imag().abs();
    if im_abs == T::Real::ZERO {
        return true;
    }
    let base_bound = T::Real::from_f64(1024.0) * sqrt_n * T::Real::EPSILON;
    let cancel_rel = (T::Real::from_f64(64.0) * sqrt_n * T::Real::EPSILON * cancel_factor)
        .min(T::Real::from_f64(0.05));
    // Bound the imaginary component relative to ||a||∞ ||b||∞ + |Re(aᴴb)|.
    // The dot's scale is independent of the two vector norms.
    let reference = Scaled::new(sa)
        .product(Scaled::new(sb))
        .plus(dot.scale.product(Scaled::new(dot.mantissa.real().abs())));
    dot.scale.product(Scaled::new(im_abs)).ratio(reference) <= base_bound.max(cancel_rel)
}

pub(crate) use broomstick_sum::{
    adaptive_dot as inner_product, scaled_dot_with_norms as inner_product_scaled_with_norms,
};
pub use gemmstone_core::ScaledDot;

/// Keep the exponent separate until a Krylov recurrence has taken its ratio.
///
/// # Errors
/// Returns [`gemmstone_core::SolveError::DimensionMismatch`] if `a` and `b` have different
/// lengths.
#[inline]
pub fn inner_product_scaled<T: KernelScalar>(
    a: &[T],
    b: &[T],
) -> Result<ScaledDot<T>, gemmstone_core::SolveError> {
    Ok(inner_product_scaled_with_norms(a, b)?.0)
}

/// Euclidean norm with working-precision accumulation.
pub fn norm2<T: KernelScalar>(v: &[T]) -> T::Real {
    view_norm2(gemmstone_core::VectorView::from_slice(v))
}
pub(crate) fn view_norm2<T: KernelScalar>(v: gemmstone_core::VectorView<'_, T>) -> T::Real {
    gemmstone_core::reduction::norm2(v, gemmstone_core::Accuracy::Fast)
}

/// Infinity norm `max_i |v_i|` with `NaN` taking precedence over infinity.
pub fn norm_inf<T: KernelScalar>(v: &[T]) -> T::Real {
    view_norm_inf(gemmstone_core::VectorView::from_slice(v))
}

pub(crate) fn view_norm_inf<T: KernelScalar>(v: gemmstone_core::VectorView<'_, T>) -> T::Real {
    let mut max_val = T::Real::ZERO;
    let mut saw_nan = false;
    for x in v.iter() {
        let a = x.abs();
        if a.is_nan() {
            saw_nan = true;
        } else if a > max_val {
            max_val = a;
        }
    }
    if saw_nan {
        T::Real::from_f64(f64::NAN)
    } else {
        max_val
    }
}

#[inline]
pub(crate) fn stopping_norm<T: KernelScalar>(v: &[T], norm: StoppingNorm) -> T::Real {
    match norm {
        StoppingNorm::L2 => norm2(v),
        StoppingNorm::LInf => norm_inf(v),
    }
}

#[inline]
pub(crate) fn view_stopping_norm<T: KernelScalar>(
    v: gemmstone_core::VectorView<'_, T>,
    norm: StoppingNorm,
) -> T::Real {
    match norm {
        StoppingNorm::L2 => view_norm2(v),
        StoppingNorm::LInf => view_norm_inf(v),
    }
}
#[cfg(test)]
mod tests {
    use super::{inner_product, inner_product_scaled, inner_product_scaled_with_norms};
    use gemmstone_core::Complex;

    #[test]
    fn rejects_mismatched_lengths() {
        assert!(matches!(
            inner_product_scaled(&[2f64], &[3., 5.]),
            Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (1, 1),
                actual: (2, 1)
            })
        ));
        assert!(super::norm2(&[f64::INFINITY, f64::NAN]).is_nan());
    }
    #[test]
    fn scaled_dot_keeps_crossed_exponents() {
        let a = [1.0e200_f64, 1.0e-200];
        let b = [1.0e-200, 1.0e200];
        let (dot, sa, sb) = inner_product_scaled_with_norms(&a, &b).unwrap();
        assert_eq!((sa, sb), (a[0], b[1]));
        let one = inner_product_scaled(&[1.0], &[1.0]).unwrap();
        assert_eq!(dot.div_real(one), 2.0);
        assert_eq!(inner_product(&a, &b).unwrap(), 2.0);

        let c = Complex::from_cartesian;
        let x = [c(0.0, 1e30_f32), c(1e-30, 0.0)];
        let y = [c(1e-30, 0.0), c(0.0, -1e30)];
        assert_eq!(inner_product(&x, &y).unwrap(), c(0.0, -2.0));
        let one = inner_product_scaled(&[c(1.0, 0.0)], &[c(1.0, 0.0)]).unwrap();
        assert_eq!(
            inner_product_scaled(&x, &y).unwrap().ratio(one),
            c(0.0, -2.0)
        );
    }

    #[test]
    fn scaled_dot_takes_ratios_before_rounding_and_recovers_cancellation() {
        for value in [1.0e200_f64, 1.0e-200] {
            let square = inner_product_scaled(&[value], &[value]).unwrap();
            let twice = inner_product_scaled(&[value], &[value * 2.0]).unwrap();
            assert!(square.is_finite() && !square.is_zero());
            assert_eq!(twice.div_real(square), 2.0);
        }
        let m = f64::MAX;
        assert_eq!(inner_product(&[m, 1.0, m], &[m, 1.0, -m]).unwrap(), 1.0);
        let x = Complex::from_cartesian(1e200_f64, 1e-200);
        let y = Complex::from_cartesian(1.0, 0.0);
        assert_eq!(inner_product(&[y], &[x]).unwrap(), x);
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
