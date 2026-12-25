//! Shared validation and fallible storage for allocating solver entry points.
use crate::{Float, KernelScalar, MatrixView, MemBuffer, ShapeError, SolveError, StackReq};
use alloc::vec::Vec;
pub(crate) use gemmstone_matrix::solve::{
    check_rhs, solve, solve_trans, solve_vec, solve_vec_trans,
};

// Let the operation's checked scratch path determine the actual size.
pub(crate) fn scratch() -> MemBuffer {
    MemBuffer::new(StackReq::EMPTY)
}

pub(crate) fn check_least_squares(
    (m, n): (usize, usize),
    rhs: (usize, usize),
    solution: (usize, usize),
) -> Result<(), SolveError> {
    check_rhs(m, rhs)?;
    let expected = (n, rhs.1);
    if solution != expected {
        return Err(SolveError::DimensionMismatch {
            expected,
            actual: solution,
        });
    }

    Ok(())
}

pub(crate) fn check_finite<T: KernelScalar>(rhs: MatrixView<'_, T>) -> Result<(), SolveError> {
    if rhs.nrows() == 0 {
        return Ok(());
    }

    for j in 0..rhs.ncols() {
        for i in 0..rhs.nrows() {
            if !rhs[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    Ok(())
}

pub(crate) fn check_rtol<R: Float>(rtol: Option<R>) -> Result<(), SolveError> {
    if let Some(tol) = rtol
        && (!tol.is_finite() || tol < R::ZERO)
    {
        return Err(SolveError::InvalidOption {
            name: "rtol",
            requirement: "finite and nonnegative",
        });
    }
    Ok(())
}

pub(crate) fn reserve<T>(storage: &mut Vec<T>, elements: usize) -> Result<(), SolveError> {
    storage
        .try_reserve_exact(elements.saturating_sub(storage.len()))
        .map_err(|_| ShapeError::AllocationFailed { elements })?;
    Ok(())
}
