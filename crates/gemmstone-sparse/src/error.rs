//! Sparse assembly and solve errors.
use gemmstone_core::{ShapeError, SolveError, StructureError};

/// A malformed sparse structure or a rejected operation on that structure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SparseError {
    /// Invalid compressed coordinates, indices or stamp slots.
    #[error("{0}")]
    Structure(#[from] StructureError),

    /// Shape, execution or numerical failure.
    #[error("{0}")]
    Solve(#[source] SolveError),
}

impl From<ShapeError> for SparseError {
    fn from(error: ShapeError) -> Self {
        Self::Solve(error.into())
    }
}

impl From<SolveError> for SparseError {
    fn from(error: SolveError) -> Self {
        match error {
            SolveError::Structure(cause) => Self::Structure(cause),
            other => Self::Solve(other),
        }
    }
}

impl From<SparseError> for SolveError {
    fn from(error: SparseError) -> Self {
        match error {
            SparseError::Structure(cause) => Self::Structure(cause),
            SparseError::Solve(cause) => cause,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coo::Coo;
    use crate::lu::{LuOptions, NumericLu, SymbolicLu};
    use gemmstone_core::Major;
    use gemmstone_core::{ConjTrans, Executor, MemBuffer, MemStack, VectorViewMut};

    #[test]
    fn sparse_error_converts_faithfully_into_solve_error_and_composes_with_question_mark() {
        for error in [
            SolveError::singular(3),
            ShapeError::InvalidStep.into(),
            SolveError::NonSquare,
            SolveError::DimensionMismatch {
                expected: (3, 1),
                actual: (2, 1),
            },
            SolveError::Operator("bad op".to_owned()),
            SolveError::Cancelled,
        ] {
            let sparse = SparseError::from(error.clone());
            assert_eq!(sparse, SparseError::Solve(error.clone()));
            assert_eq!(SolveError::from(sparse), error);
        }

        for cause in [
            StructureError::WrongMajor {
                expected: Major::Col,
                actual: Major::Row,
            },
            StructureError::ForeignStampSlot,
            StructureError::PointerValueMismatch {
                ptr_nnz: 7,
                values_len: 8,
            },
            StructureError::NonMonotonicPointers {
                lane: 1,
                prev: 4,
                next: 2,
            },
            StructureError::UnsortedIndices { lane: 0 },
            StructureError::DuplicateIndex { lane: 0, index: 1 },
        ] {
            let sparse = SparseError::from(cause);
            let solve = SolveError::from(sparse.clone());
            assert_eq!(solve, SolveError::Structure(cause));
            assert_eq!(SparseError::from(solve), sparse);
        }

        fn solve_pipeline(rhs: &mut [f64; 2]) -> Result<(), SolveError> {
            let mut coo = Coo::<f64, u32>::new(2, 2);
            coo.push(0, 0, 4.0);
            coo.push(0, 1, -1.0);
            coo.push(1, 0, -1.0);
            coo.push(1, 1, 4.0);
            let (mat, _) = coo.compile_csc()?;
            let opts = LuOptions::default();
            let mut abuf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(2, Executor::Seq));
            let sym = SymbolicLu::analyze(
                mat.pattern(),
                opts.symbolic,
                Executor::Seq,
                MemStack::new(&mut abuf),
            )?;
            let mut fbuf = MemBuffer::new(
                sym.factor_scratch_req::<f64>(Executor::Seq)
                    .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
            );
            let lu = NumericLu::factor(
                mat.as_view(),
                &sym,
                opts.numeric,
                Executor::Seq,
                MemStack::new(&mut fbuf),
            )?;
            lu.solve_vec_in_place(
                &sym,
                VectorViewMut::from_slice(rhs),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut fbuf),
            )?;
            Ok(())
        }

        let mut x = [3.0, 3.0];
        solve_pipeline(&mut x).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 1.0).abs() < 1e-14);
    }
}
