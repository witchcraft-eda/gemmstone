//! Fallible allocating solves shared by dense and sparse factors.
use crate::{Col, Mat};
use gemmstone_core::{
    ConjTrans, Executor, Factorization, KernelScalar, MatrixView, MemBuffer, SolveError, StackReq,
    VectorView,
};

/// Check the leading dimension before allocating output or scratch.
pub fn check_rhs(rows: usize, actual: (usize, usize)) -> Result<(), SolveError> {
    if actual.0 != rows {
        return Err(SolveError::DimensionMismatch {
            expected: (rows, actual.1),
            actual,
        });
    }
    Ok(())
}

/// Copy the right-hand sides and solve using a temporary, growable workspace.
pub fn solve<T: KernelScalar>(
    factor: &(impl Factorization<T> + ?Sized),
    rhs: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    check_rhs(factor.dim(), rhs.shape())?;
    let mut out = Mat::try_from_view(rhs)?;
    if out.is_empty() {
        return Ok(out);
    }

    factor.solve_with_scratch(
        out.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        (&mut MemBuffer::new(StackReq::EMPTY)).into(),
    )?;

    Ok(out)
}

/// Copy a strided right-hand side and solve using a temporary, growable workspace.
pub fn solve_vec<T: KernelScalar>(
    factor: &(impl Factorization<T> + ?Sized),
    rhs: VectorView<'_, T>,
) -> Result<Col<T>, SolveError> {
    check_rhs(factor.dim(), (rhs.len(), 1))?;
    let mut out = Col::try_from_view(rhs)?;

    factor.solve_vec_with_scratch(
        out.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        (&mut MemBuffer::new(StackReq::EMPTY)).into(),
    )?;

    Ok(out)
}
