//! Fallible allocating solves shared by dense and sparse factors.
use crate::{Col, Mat};
use gemmstone_core::{
    ConjTrans, Executor, Factorization, KernelScalar, MatrixView, MemBuffer, SolveError, StackReq,
    VectorView,
};

/// Check the leading dimension before allocating output or scratch.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `actual.0 != rows`.
pub fn check_rhs(rows: usize, actual: (usize, usize)) -> Result<(), SolveError> {
    if actual.0 != rows {
        return Err(SolveError::DimensionMismatch {
            expected: (rows, actual.1),
            actual,
        });
    }
    Ok(())
}

/// Copy the right-hand sides and solve `A * X = rhs` using a temporary, growable workspace.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != factor.dim()`,
/// [`SolveError::Shape`] if allocating the output matrix fails, or any [`SolveError`] returned by
/// [`Factorization::solve_with_scratch`].
pub fn solve<T: KernelScalar>(
    factor: &(impl Factorization<T> + ?Sized),
    rhs: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    solve_trans(factor, ConjTrans::NoTrans, rhs)
}

/// Copy the right-hand sides and solve `op(A) * X = rhs` using a temporary, growable workspace.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != factor.dim()`,
/// [`SolveError::Shape`] if allocating the output matrix fails, or any [`SolveError`] returned by
/// [`Factorization::solve_with_scratch`] (including [`SolveError::UnsupportedOperation`] if `mode`
/// is unsupported).
pub fn solve_trans<T: KernelScalar>(
    factor: &(impl Factorization<T> + ?Sized),
    mode: ConjTrans,
    rhs: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    check_rhs(factor.dim(), rhs.shape())?;
    let mut out = Mat::try_from_view(rhs)?;
    if out.is_empty() {
        return Ok(out);
    }

    factor.solve_with_scratch(
        out.view_mut(),
        mode,
        Executor::Seq,
        (&mut MemBuffer::new(StackReq::EMPTY)).into(),
    )?;

    Ok(out)
}

/// Copy a strided right-hand side and solve `A * x = rhs` using a temporary, growable workspace.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != factor.dim()`,
/// [`SolveError::Shape`] if allocating the output vector fails, or any [`SolveError`] returned by
/// [`Factorization::solve_vec_with_scratch`].
pub fn solve_vec<T: KernelScalar>(
    factor: &(impl Factorization<T> + ?Sized),
    rhs: VectorView<'_, T>,
) -> Result<Col<T>, SolveError> {
    solve_vec_trans(factor, ConjTrans::NoTrans, rhs)
}

/// Copy a strided right-hand side and solve `op(A) * x = rhs` using a temporary, growable workspace.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != factor.dim()`,
/// [`SolveError::Shape`] if allocating the output vector fails, or any [`SolveError`] returned by
/// [`Factorization::solve_vec_with_scratch`] (including [`SolveError::UnsupportedOperation`] if
/// `mode` is unsupported).
pub fn solve_vec_trans<T: KernelScalar>(
    factor: &(impl Factorization<T> + ?Sized),
    mode: ConjTrans,
    rhs: VectorView<'_, T>,
) -> Result<Col<T>, SolveError> {
    check_rhs(factor.dim(), (rhs.len(), 1))?;
    let mut out = Col::try_from_view(rhs)?;

    factor.solve_vec_with_scratch(
        out.view_mut(),
        mode,
        Executor::Seq,
        (&mut MemBuffer::new(StackReq::EMPTY)).into(),
    )?;

    Ok(out)
}
