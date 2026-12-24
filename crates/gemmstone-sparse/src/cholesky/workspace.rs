//! Typed workspaces for symmetric sparse solvers.
use super::numeric;
use crate::{CompressedView, SparseIndex, SymbolicCholesky};
use gemmstone_core::{
    ConjTrans, Executor, Factorization, KernelScalar, MatrixViewMut, Scratch, SolveError, StackReq,
};

macro_rules! symmetric_workspace {
    ($workspace:ident,$borrowed:ident,$factor:ident) => {
        /// Buffers tied to one immutable symbolic ordering.
        pub struct $workspace<T: KernelScalar, I: SparseIndex = usize> {
            symbolic: SymbolicCholesky<I>,
            storage: Option<$factor<T, I>>,
        }

        /// Completed factorization with shared ownership of the symbolic ordering.
        #[derive(Clone, Debug)]
        pub struct $factor<T: KernelScalar, I: SparseIndex = usize> {
            symbolic: SymbolicCholesky<I>,
            numeric: numeric::$factor<T, I>,
        }

        /// Borrow a successful factorization until the next workspace update.
        pub type $borrowed<'a, T, I = usize> = &'a $factor<T, I>;

        impl<T: KernelScalar, I: SparseIndex> $workspace<T, I> {
            /// Share the immutable symbolic ordering across updates.
            pub fn new(symbolic: &SymbolicCholesky<I>) -> Self {
                Self {
                    symbolic: symbolic.clone(),
                    storage: None,
                }
            }

            /// Return the completed factor only after a successful update.
            pub fn factor<'s>(
                &mut self,
                mat: CompressedView<'_, T, I>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<$borrowed<'_, T, I>, SolveError> {
                exec.check_cancelled()?;
                mat.check_pattern(self.symbolic.pattern())?;
                let mut scratch = scratch.into();
                let stack = scratch.try_as_stack(self.symbolic.factor_scratch_req::<T>(exec))?;
                match &mut self.storage {
                    Some(f) => {
                        f.numeric.refactor(mat, &self.symbolic, exec, stack)?;
                        Ok(f)
                    }
                    slot @ None => {
                        Ok(slot.insert($factor::factor(mat, &self.symbolic, exec, stack)?))
                    }
                }
            }
        }

        impl<T: KernelScalar, I: SparseIndex> $factor<T, I> {
            /// Analyze and factor with default ordering.
            pub fn new(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
                let sym = SymbolicCholesky::new(&mat.to_pattern())?;
                Self::factor(
                    mat,
                    &sym,
                    Executor::Seq,
                    &mut crate::MemBuffer::new(StackReq::EMPTY),
                )
            }

            /// Factor a matrix against an existing ordering.
            pub fn factor<'s>(
                mat: CompressedView<'_, T, I>,
                symbolic: &SymbolicCholesky<I>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<Self, SolveError> {
                exec.check_cancelled()?;
                mat.check_pattern(symbolic.pattern())?;
                let mut scratch = scratch.into();
                let stack = scratch.try_as_stack(symbolic.factor_scratch_req::<T>(exec))?;
                Ok(Self {
                    symbolic: symbolic.clone(),
                    numeric: numeric::$factor::factor(mat, symbolic, exec, stack)?,
                })
            }

            /// Reuse storage for an updated matrix with the same pattern.
            pub fn refactor<'s>(
                mut self,
                mat: CompressedView<'_, T, I>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<Self, SolveError> {
                exec.check_cancelled()?;
                mat.check_pattern(self.symbolic.pattern())?;
                let mut scratch = scratch.into();
                let stack = scratch.try_as_stack(self.symbolic.refactor_scratch_req::<T>(exec))?;
                self.numeric.refactor(mat, &self.symbolic, exec, stack)?;
                Ok(self)
            }

            /// The matching symbolic ordering.
            pub fn symbolic(&self) -> &SymbolicCholesky<I> {
                &self.symbolic
            }

            /// Order of the matrix.
            pub fn nrows(&self) -> usize {
                self.symbolic.nrows()
            }

            /// Solve a block, allocating output and scratch.
            pub fn solve(
                &self,
                rhs: crate::MatrixView<'_, T>,
            ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
                gemmstone_matrix::solve::solve(self, rhs)
            }

            /// Solve a vector, allocating output and scratch.
            pub fn solve_vec(
                &self,
                rhs: crate::VectorView<'_, T>,
            ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
                gemmstone_matrix::solve::solve_vec(self, rhs)
            }

            /// Solve a block with checked scratch.
            pub fn solve_in_place<'s>(
                &self,
                rhs: MatrixViewMut<'_, T>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                self.solve_with_scratch(rhs, ConjTrans::NoTrans, exec, scratch.into())
            }

            /// Solve a vector with checked scratch.
            pub fn solve_vec_in_place<'s>(
                &self,
                rhs: crate::VectorViewMut<'_, T>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                self.solve_vec_with_scratch(rhs, ConjTrans::NoTrans, exec, scratch.into())
            }

            /// Strictly lower entries of the triangular factor in symbolic order.
            pub fn l_values(&self) -> &[T] {
                self.numeric.l_values()
            }

            /// Estimate the reciprocal condition number using the original matrix 1-norm.
            pub fn estimate_rcond_1<'s>(
                &self,
                a_norm_1: T::Real,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<T::Real, SolveError> {
                exec.check_cancelled()?;
                let mut scratch = scratch.into();
                let stack = scratch.try_as_stack(self.symbolic.rcond_scratch_req::<T>(exec))?;
                self.numeric
                    .estimate_rcond_1(&self.symbolic, a_norm_1, exec, stack)
            }
        }

        impl<T: KernelScalar, I: SparseIndex> Factorization<T> for $factor<T, I> {
            fn dim(&self) -> usize {
                self.symbolic.nrows()
            }
            fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
                self.symbolic.solve_scratch_req::<T>(nrhs, exec)
            }
            fn solve_with_scratch(
                &self,
                rhs: MatrixViewMut<'_, T>,
                mode: ConjTrans,
                exec: Executor<'_>,
                mut scratch: Scratch<'_>,
            ) -> Result<(), SolveError> {
                exec.check_cancelled()?;
                gemmstone_matrix::solve::check_rhs(self.dim(), rhs.shape())?;
                let stack = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;
                self.numeric
                    .solve_with_trans_in_place(&self.symbolic, rhs, mode, exec, stack)
            }
        }
    };
}
symmetric_workspace!(SparseCholeskyWorkspace, SparseCholeskyRef, SparseCholesky);
symmetric_workspace!(SparseLdltWorkspace, SparseLdltRef, SparseLdlt);

impl<T: KernelScalar, I: SparseIndex> SparseCholesky<T, I> {
    /// Diagonal entries of the lower triangular factor.
    pub fn l_diag(&self) -> &[T::Real] {
        self.numeric.l_diag()
    }
}

impl<T: KernelScalar, I: SparseIndex> SparseLdlt<T, I> {
    /// Diagonal entries of D in pivot order.
    pub fn d(&self) -> &[T::Real] {
        self.numeric.d()
    }

    /// Counts of positive, negative and zero pivots.
    pub fn inertia(&self) -> (usize, usize, usize) {
        self.numeric.inertia()
    }

    /// Whether all pivots are positive.
    pub fn is_positive_definite(&self) -> bool {
        self.numeric.is_positive_definite()
    }
}
