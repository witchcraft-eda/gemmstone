//! Small independent linear systems, using a common LU workspace.
use crate::{
    ConjTrans, Executor, KernelScalar, LuWorkspace, MatrixView, MemBuffer, SolveError, StackReq,
    VectorViewMut,
};

/// Factor and solve each system in order. All systems have the same size.
/// A failing system reports its index. Earlier solutions remain in the
/// output and later right-hand sides are untouched.
pub struct BatchedLu<T: KernelScalar> {
    workspace: LuWorkspace<T>,
    scratch: MemBuffer,
}

impl<T: KernelScalar> Default for BatchedLu<T> {
    fn default() -> Self {
        Self {
            workspace: LuWorkspace::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }
}

impl<T: KernelScalar> BatchedLu<T> {
    /// Solve a batch of row-major small matrices. Storage grows on the
    /// first solve and when the order increases, independent of batch size.
    pub fn solve_in_place<const N: usize>(
        &mut self,
        matrices: &[[[T; N]; N]],
        rhs: &mut [[T; N]],
    ) -> Result<(), BatchError> {
        if matrices.len() != rhs.len() {
            return Err(BatchError {
                index: rhs.len().min(matrices.len()),
                error: SolveError::DimensionMismatch {
                    expected: (matrices.len(), N),
                    actual: (rhs.len(), N),
                },
            });
        }
        for (index, (matrix, b)) in matrices.iter().zip(rhs).enumerate() {
            let mut solve = || -> Result<(), SolveError> {
                let view = MatrixView::from_row_major(matrix.as_flattened(), N, N)?;
                let lu = self.workspace.factor_with_scratch(
                    view,
                    crate::LuOptions::default(),
                    Executor::Seq,
                    &mut self.scratch,
                )?;
                lu.solve_vec_in_place(
                    VectorViewMut::from_slice(b),
                    ConjTrans::NoTrans,
                    Executor::Seq,
                    &mut self.scratch,
                )
            };
            solve().map_err(|error| BatchError { index, error })?;
        }
        Ok(())
    }
}

/// The first failed system or missing input in a batch.
#[derive(Debug, thiserror::Error)]
#[error("system {index} failed with {error}")]
pub struct BatchError {
    /// Zero-based index of the failed system or the first unmatched input.
    pub index: usize,
    /// The underlying factorization or solve error.
    #[source]
    pub error: SolveError,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solve_batch() {
        let mut ws = BatchedLu::default();
        let mut b = [[2.0, 6.0], [3.0, 8.0], [7.0, 9.0]];
        let a = [[2.0, 0.0], [0.0, 2.0]];
        let err = ws
            .solve_in_place(&[a, [[1.0; 2]; 2], a], &mut b)
            .unwrap_err();
        assert_eq!(err.index, 1);
        assert_eq!(b[0], [1.0, 3.0]);
        assert_eq!(b[2], [7.0, 9.0]);
    }
}
