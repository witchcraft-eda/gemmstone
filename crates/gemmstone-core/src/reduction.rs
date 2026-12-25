//! Shape-checked strided reductions and delayed-rounding dot products.
use crate::{KernelScalar, SolveError, VectorView};
pub use broomstick_sum::{Accuracy, norm2 as norm2_iter};

/// Hermitian dot product. Reject non-finite inputs and unrepresentable outputs.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x.len() != y.len()`, [`SolveError::NonFinite`] if
/// any element of `x` or `y` is non-finite, or [`SolveError::OutOfRange`] if the accumulated sum
/// overflows `T`.
pub fn dot<T: KernelScalar>(
    x: VectorView<'_, T>,
    y: VectorView<'_, T>,
    accuracy: Accuracy,
) -> Result<T, SolveError> {
    if x.len() != y.len() {
        return Err(SolveError::DimensionMismatch {
            expected: (x.len(), 1),
            actual: (y.len(), 1),
        });
    }
    if x.iter().chain(y.iter()).any(|x| !x.is_finite()) {
        return Err(SolveError::NonFinite);
    }
    let result = broomstick_sum::hermitian_sum(x.iter().copied().zip(y.iter().copied()), accuracy);
    if result.is_finite() {
        Ok(result)
    } else {
        Err(SolveError::OutOfRange)
    }
}

/// Overflow-safe Euclidean norm, with NaN precedence over infinity.
pub fn norm2<T: KernelScalar>(x: VectorView<'_, T>, accuracy: Accuracy) -> T::Real {
    broomstick_sum::norm2(|| x.iter().copied(), accuracy)
}

pub use broomstick_sum::ScaledDot;
