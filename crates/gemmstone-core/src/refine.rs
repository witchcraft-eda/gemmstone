//! Composable componentwise backward-error validation and iterative-refinement diagnostics
//! using extended-range [`ProductAccumulator`] and [`ScaledSum`] arithmetic.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::scaled::{ProductAccumulator, Scaled, ScaledSum};
use crate::{Arithmetic, ConjTrans, Float, KernelReal, KernelScalar, MatrixView, VectorView, Zero};

/// Outcome classification for iterative refinement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinementStatus {
    /// Backward error reached the target machine-precision tolerance.
    Converged,
    /// Refinement stopped early because further steps did not meaningfully reduce backward error.
    Stagnated,
    /// Reached `max_steps` while still making progress.
    MaxIterations,
}

/// Diagnostic summary returned by iterative refinement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefinementReport<R: KernelReal> {
    /// Reason refinement stopped.
    pub status: RefinementStatus,
    /// Number of correction steps attempted.
    pub iterations: usize,
    /// Componentwise backward error before refinement.
    pub initial_backward_error: R,
    /// Componentwise backward error of the returned solution.
    pub final_backward_error: R,
}

/// Compute the Skeel / Oettli-Prager componentwise backward error for `op(A) * x = b`:
/// `ω = max_i |(op(A) x − b)ᵢ| / (|op(A)| |x| + |b|)ᵢ`
/// using extended-range [`ProductAccumulator`] accumulation so independent row scales
/// and extreme intermediate products never overflow or silently underflow.
pub fn componentwise_backward_error_trans<T: KernelScalar>(
    original: MatrixView<'_, T>,
    trans: ConjTrans,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
) -> Result<T::Real, SolveError> {
    backward_error_with_residuals(original, trans, rhs, sol, |_, _| {})
}

/// Compute the componentwise backward error and visit each absolute residual
/// `|(op(A)x - b)[i]|` in row order before rounding it to the scalar range.
pub fn backward_error_with_residuals<T: KernelScalar>(
    original: MatrixView<'_, T>,
    trans: ConjTrans,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
    mut visit: impl FnMut(usize, Scaled<T::Real>),
) -> Result<T::Real, SolveError> {
    let (orig_m, orig_n) = original.shape();
    let (m, n) = match trans {
        ConjTrans::NoTrans => (orig_m, orig_n),
        ConjTrans::Trans | ConjTrans::ConjTrans => (orig_n, orig_m),
    };
    if rhs.len() != m {
        return Err(SolveError::DimensionMismatch {
            expected: (m, 1),
            actual: (rhs.len(), 1),
        });
    }
    if sol.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (sol.len(), 1),
        });
    }
    for i in 0..m {
        if !rhs[i].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }
    for j in 0..n {
        if !sol[j].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let mut worst = T::Real::ZERO;

    for i in 0..m {
        let mut res = ProductAccumulator::<T>::new();
        let mut mag = ScaledSum::<T::Real>::new();

        let bi = rhs[i];
        res.sub_term(bi);
        mag.add(Scaled::new(bi.abs()));

        for j in 0..n {
            let aij = match trans {
                ConjTrans::NoTrans => original[(i, j)],
                ConjTrans::Trans => original[(j, i)],
                ConjTrans::ConjTrans => original[(j, i)].conj(),
            };
            if !aij.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let xj = sol[j];
            res.add_product(aij, xj);
            mag.add(Scaled::new(aij.abs()).product(Scaled::new(xj.abs())));
        }

        let r_abs = res.abs_total();
        let m_tot = mag.total();

        if !r_abs.is_finite() || !m_tot.is_finite() {
            return Err(SolveError::NonFinite);
        }
        visit(i, r_abs);
        if r_abs.is_zero() {
            continue;
        }
        if m_tot.is_zero() {
            return Err(SolveError::Inaccurate);
        }
        let ratio = r_abs.ratio(m_tot);
        if !ratio.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        if ratio > worst {
            worst = ratio;
        }
    }

    Ok(worst)
}

/// Compute the Skeel / Oettli-Prager componentwise backward error
/// `ω = max_i |(A x − b)ᵢ| / (|A| |x| + |b|)ᵢ`
/// using extended-range [`ProductAccumulator`] accumulation so independent row scales
/// and extreme intermediate products never overflow or silently underflow.
pub fn componentwise_backward_error<T: KernelScalar>(
    original: MatrixView<'_, T>,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
) -> Result<T::Real, SolveError> {
    componentwise_backward_error_trans(original, ConjTrans::NoTrans, rhs, sol)
}

/// Validate `sol` against the standard componentwise backward-error threshold `64 * n * eps`,
/// matching `units/src/solver.rs`.
pub fn validate_backward_error<T: KernelScalar>(
    original: MatrixView<'_, T>,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
) -> Result<T::Real, SolveError> {
    let omega = componentwise_backward_error(original, rhs, sol)?;
    let n = original.ncols().max(1);
    let factor = T::Real::from_usize(n.saturating_mul(64)).ok_or(SolveError::OutOfRange)?;
    let tol = T::Real::EPSILON * factor;
    if omega > tol {
        Err(SolveError::Inaccurate)
    } else {
        Ok(omega)
    }
}

/// Compute extended-precision residual `r = b - op(A) * x` into `out` using [`ProductAccumulator`].
pub fn compute_residual_scaled_trans<T: KernelScalar>(
    original: MatrixView<'_, T>,
    trans: ConjTrans,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
    out: &mut [T],
) -> Result<(), SolveError> {
    let (orig_m, orig_n) = original.shape();
    let (m, n) = match trans {
        ConjTrans::NoTrans => (orig_m, orig_n),
        ConjTrans::Trans | ConjTrans::ConjTrans => (orig_n, orig_m),
    };
    for (i, slot) in out.iter_mut().enumerate().take(m) {
        let mut acc = ProductAccumulator::<T>::new();
        acc.add_term(rhs[i]);
        for j in 0..n {
            let aij = match trans {
                ConjTrans::NoTrans => original[(i, j)],
                ConjTrans::Trans => original[(j, i)],
                ConjTrans::ConjTrans => original[(j, i)].conj(),
            };
            acc.sub_product(aij, sol[j]);
        }
        let val = acc.rounded();
        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        *slot = val;
    }
    Ok(())
}
