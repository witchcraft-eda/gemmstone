//! Typed workspaces for symmetric sparse solvers.
use super::numeric;
use crate::{CholeskyOptions, CompressedPattern, CompressedView, SparseIndex, SymbolicCholesky};
use gemmstone_core::{
    ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization, KernelScalar, MatrixViewMut,
    MemStack, Scratch, SolveError, StackReq,
};

macro_rules! symmetric_workspace {
    ($workspace:ident,$borrowed:ident,$factor:ident) => {
        /// Buffers tied to one immutable symbolic ordering.
        ///
        /// Pair with a shared [`gemmstone_core::SolveWorkspace`] for multi-solver scratch reuse,
        /// or call [`DirectWorkspace::into_solver`] for single-object factor-and-solve ergonomics.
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
            /// Analyze a square symmetric/Hermitian CSC or CSR pattern using
            /// [`CholeskyOptions::default()`].
            ///
            /// # Errors
            ///
            /// Propagates [`SolveError`] from [`SymbolicCholesky::analyze`] (such as
            /// [`SolveError::NonSquare`], [`SolveError::NotHermitian`], or
            /// [`SolveError::Structure`] on index overflow).
            pub fn analyze(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
                Self::analyze_with_options(pattern, CholeskyOptions::default())
            }

            /// Analyze a square symmetric/Hermitian pattern with custom [`CholeskyOptions`].
            ///
            /// # Errors
            ///
            /// Propagates [`SolveError`] from [`SymbolicCholesky::analyze`] (such as
            /// [`SolveError::NonSquare`], [`SolveError::NotHermitian`], or
            /// [`SolveError::Structure`] on index overflow).
            pub fn analyze_with_options(
                pattern: &CompressedPattern<I>,
                options: CholeskyOptions,
            ) -> Result<Self, SolveError> {
                let symbolic = SymbolicCholesky::analyze(
                    pattern,
                    options,
                    Executor::Seq,
                    MemStack::new(&mut []),
                )?;
                Ok(Self::from_symbolic(symbolic))
            }

            /// Analyze a matrix view, deferring both structurally missing and numerically zero
            /// diagonal rows behind primal variables (useful for quasi-definite / saddle-point
            /// systems).
            ///
            /// # Errors
            ///
            /// Propagates [`SolveError`] from [`SymbolicCholesky::analyze_matrix`] (such as
            /// [`SolveError::NonSquare`], [`SolveError::NonFinite`], [`SolveError::NotHermitian`],
            /// [`SolveError::OutOfRange`], or [`SolveError::Structure`] on index overflow).
            pub fn analyze_matrix(
                mat: CompressedView<'_, T, I>,
                options: CholeskyOptions,
            ) -> Result<Self, SolveError> {
                let symbolic = SymbolicCholesky::analyze_matrix(
                    mat,
                    options,
                    Executor::Seq,
                    MemStack::new(&mut []),
                )?;
                Ok(Self::from_symbolic(symbolic))
            }

            /// Reuse an existing immutable symbolic ordering with fresh numeric storage.
            pub fn from_symbolic(symbolic: SymbolicCholesky<I>) -> Self {
                Self {
                    symbolic,
                    storage: None,
                }
            }

            /// Share the immutable symbolic ordering across updates.
            pub fn new(symbolic: &SymbolicCholesky<I>) -> Self {
                Self::from_symbolic(symbolic.clone())
            }

            /// Create an independent numeric workspace sharing the same symbolic ordering.
            pub fn fork<U: KernelScalar>(&self) -> $workspace<U, I> {
                $workspace {
                    symbolic: self.symbolic.clone(),
                    storage: None,
                }
            }

            /// Inspect the immutable symbolic ordering and elimination tree.
            pub fn symbolic(&self) -> &SymbolicCholesky<I> {
                &self.symbolic
            }

            /// Scratch required for [`Self::factor`] followed by sequential vector solves.
            pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
                self.symbolic
                    .factor_scratch_req::<T>(exec)
                    .or(self.symbolic.refactor_scratch_req::<T>(exec))
                    .or(self.symbolic.solve_scratch_req::<T>(1, Executor::Seq))
            }

            /// Borrow the last completed factor, if no subsequent update invalidated it.
            pub fn current(&self) -> Option<$borrowed<'_, T, I>> {
                self.storage.as_ref().filter(|f| f.numeric.is_valid())
            }

            /// Return the completed factor only after a successful update using `ctx`
            /// (`&mut SolveWorkspace`, `&mut MemBuffer`, `&mut MemStack`, or `(Executor, scratch)`).
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] or [`SolveError::Structure`] if `mat` does not
            /// match the analyzed pattern, [`SolveError::InsufficientScratch`] if fixed scratch is
            /// too small, or [`SolveError::Numeric`] if numeric factorization fails (e.g.,
            /// non-finite, non-Hermitian, out-of-range, singular, or non-positive-definite input).
            pub fn factor<'a, 'c>(
                &'a mut self,
                mat: CompressedView<'_, T, I>,
                ctx: impl Into<ExecContext<'c>>,
            ) -> Result<$borrowed<'a, T, I>, SolveError> {
                let ExecContext { exec, mut scratch } = ctx.into();
                exec.check_cancelled()?;
                mat.check_pattern(self.symbolic.pattern())?;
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

            /// Pattern-locked counterpart of [`Self::factor`] accepting a flat value slice aligned
            /// with `self.symbolic().pattern()` (skipping redundant pointer/index pattern equality
            /// validation on repeated warm-loop refactors).
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::Structure`] if `values.len() != self.symbolic().pattern().nnz()`,
            /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or
            /// [`SolveError::Numeric`] if numeric factorization fails.
            pub fn factor_slots<'a, 'c>(
                &'a mut self,
                values: &[T],
                ctx: impl Into<ExecContext<'c>>,
            ) -> Result<$borrowed<'a, T, I>, SolveError> {
                let ExecContext { exec, mut scratch } = ctx.into();
                exec.check_cancelled()?;
                let mat = CompressedView::from_parts(self.symbolic.pattern(), values)?;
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

        impl<T: KernelScalar, I: SparseIndex> DirectWorkspace for $workspace<T, I> {
            type Scalar = T;
            type Input<'a> = CompressedView<'a, T, I>;
            type Factor = $factor<T, I>;

            fn factor_with_context(
                &mut self,
                input: CompressedView<'_, T, I>,
                ctx: ExecContext<'_>,
            ) -> Result<&Self::Factor, SolveError> {
                self.factor(input, ctx)
            }

            fn current_factor(&self) -> Option<&Self::Factor> {
                self.current()
            }
        }

        impl<T: KernelScalar, I: SparseIndex> $factor<T, I> {
            /// Factor a matrix against an existing ordering.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] or [`SolveError::Structure`] if `mat` does not
            /// match `symbolic`, [`SolveError::InsufficientScratch`] if fixed scratch is too
            /// small, or [`SolveError::Numeric`] if numeric factorization fails (e.g., non-finite,
            /// non-Hermitian, out-of-range, singular, or non-positive-definite input).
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

            /// Transfer the factor buffers into a reusable workspace without copying them.
            pub fn into_workspace(self) -> $workspace<T, I> {
                $workspace {
                    symbolic: self.symbolic.clone(),
                    storage: Some(self),
                }
            }

            /// Reuse storage for an updated matrix with the same pattern.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] or [`SolveError::Structure`] if `mat` does not
            /// match the symbolic pattern, [`SolveError::InsufficientScratch`] if fixed scratch is
            /// too small, or [`SolveError::Numeric`] if numeric refactorization fails.
            pub fn refactor<'s>(
                mut self,
                mat: CompressedView<'_, T, I>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<Self, SolveError> {
                self.refactor_in_place(mat, exec, scratch)?;
                Ok(self)
            }

            /// Recompute numeric factors in place for an updated matrix sharing the same pattern,
            /// reusing both symbolic analysis and factor/Bunch–Kaufman buffers.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] or [`SolveError::Structure`] if `mat` does not
            /// match the symbolic pattern, [`SolveError::InsufficientScratch`] if fixed scratch is
            /// too small, or [`SolveError::Numeric`] if numeric refactorization fails.
            pub fn refactor_in_place<'s>(
                &mut self,
                mat: CompressedView<'_, T, I>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                exec.check_cancelled()?;
                mat.check_pattern(self.symbolic.pattern())?;
                let mut scratch = scratch.into();
                let stack = scratch.try_as_stack(self.symbolic.refactor_scratch_req::<T>(exec))?;
                self.numeric.refactor(mat, &self.symbolic, exec, stack)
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
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows()` does not match
            /// [`Self::nrows`], [`SolveError::Shape`] if allocating the output matrix fails, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve(
                &self,
                rhs: crate::MatrixView<'_, T>,
            ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
                gemmstone_matrix::solve::solve(self, rhs)
            }

            /// Solve `op(A) * X = rhs`, reusing existing factors and allocating only output and
            /// scratch.
            ///
            /// For Hermitian `A = Aᴴ`, `ConjTrans::NoTrans` and `ConjTrans::ConjTrans` solve
            /// `A X = rhs`, while `ConjTrans::Trans` solves `Aᵀ X = conj(A) X = rhs`.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows()` does not match
            /// [`Self::nrows`], [`SolveError::Shape`] if allocating the output matrix fails, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_trans(
                &self,
                mode: ConjTrans,
                rhs: crate::MatrixView<'_, T>,
            ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
                gemmstone_matrix::solve::solve_trans(self, mode, rhs)
            }

            /// Solve the adjoint system `Aᴴ * X = rhs`, allocating output and scratch.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows()` does not match
            /// [`Self::nrows`], [`SolveError::Shape`] if allocating the output matrix fails, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_conj_trans(
                &self,
                rhs: crate::MatrixView<'_, T>,
            ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
                self.solve_trans(ConjTrans::ConjTrans, rhs)
            }

            /// Solve a vector, allocating output and scratch.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` does not match
            /// [`Self::nrows`], [`SolveError::Shape`] if allocating the output vector fails, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_vec(
                &self,
                rhs: crate::VectorView<'_, T>,
            ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
                gemmstone_matrix::solve::solve_vec(self, rhs)
            }

            /// Solve `op(A) * x = rhs` for a single vector, reusing existing factors.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` does not match
            /// [`Self::nrows`], [`SolveError::Shape`] if allocating the output vector fails, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_vec_trans(
                &self,
                mode: ConjTrans,
                rhs: crate::VectorView<'_, T>,
            ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
                gemmstone_matrix::solve::solve_vec_trans(self, mode, rhs)
            }

            /// Solve `Aᴴ * x = rhs` for a single vector, allocating output and scratch.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` does not match
            /// [`Self::nrows`], [`SolveError::Shape`] if allocating the output vector fails, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_vec_conj_trans(
                &self,
                rhs: crate::VectorView<'_, T>,
            ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
                self.solve_vec_trans(ConjTrans::ConjTrans, rhs)
            }

            /// Solve a block with checked scratch.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] if `rhs.nrows()` does not match [`Self::nrows`],
            /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_in_place<'s>(
                &self,
                rhs: MatrixViewMut<'_, T>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                self.solve_with_scratch(rhs, ConjTrans::NoTrans, exec, scratch.into())
            }

            /// Solve `op(A) * X = rhs` in place with checked scratch and **zero heap allocations**.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] if `rhs.nrows()` does not match [`Self::nrows`],
            /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_trans_in_place<'s>(
                &self,
                rhs: MatrixViewMut<'_, T>,
                mode: ConjTrans,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                self.solve_with_scratch(rhs, mode, exec, scratch.into())
            }

            /// Solve a vector with checked scratch.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] if `rhs.len()` does not match [`Self::nrows`],
            /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_vec_in_place<'s>(
                &self,
                rhs: crate::VectorViewMut<'_, T>,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                self.solve_vec_with_scratch(rhs, ConjTrans::NoTrans, exec, scratch.into())
            }

            /// Solve `op(A) * x = rhs` in place for a vector with checked scratch and **zero heap
            /// allocations**.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] if `rhs.len()` does not match [`Self::nrows`],
            /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_vec_trans_in_place<'s>(
                &self,
                rhs: crate::VectorViewMut<'_, T>,
                mode: ConjTrans,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                self.solve_vec_with_scratch(rhs, mode, exec, scratch.into())
            }

            /// Solve `op(A) * x = rhs` in place on a contiguous slice with checked scratch and
            /// **zero heap allocations**.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::DimensionMismatch`] if `rhs.len()` does not match [`Self::nrows`],
            /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or
            /// [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
            pub fn solve_slice_trans_in_place<'s>(
                &self,
                rhs: &mut [T],
                mode: ConjTrans,
                exec: Executor<'_>,
                scratch: impl Into<Scratch<'s>>,
            ) -> Result<(), SolveError> {
                self.solve_vec_with_scratch(
                    crate::VectorViewMut::from_slice(rhs),
                    mode,
                    exec,
                    scratch.into(),
                )
            }

            /// Strictly lower entries of the triangular factor in symbolic order.
            pub fn l_values(&self) -> &[T] {
                self.numeric.l_values()
            }

            /// Number of strict lower-triangular nonzeros stored in `L` (`0` when invalid).
            #[inline]
            pub fn nnz_l(&self) -> usize {
                self.numeric.nnz_l()
            }

            /// Estimate the reciprocal condition number using the original matrix 1-norm.
            ///
            /// # Errors
            ///
            /// Returns [`SolveError::Cancelled`] if execution is cancelled,
            /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or
            /// [`SolveError::InvalidOption`] / [`SolveError::Numeric`] if `a_norm_1` is invalid or
            /// condition estimation fails numerically.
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
    /// Analyze and factor a symmetric/Hermitian positive-definite matrix with default ordering.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicCholesky::new`] and [`Self::factor`] (such as
    /// [`SolveError::NonSquare`], [`SolveError::NotHermitian`], [`SolveError::NonFinite`],
    /// [`SolveError::OutOfRange`], or [`SolveError::not_positive_definite`]).
    pub fn new(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        let sym = SymbolicCholesky::new(&mat.to_pattern())?;
        Self::factor(
            mat,
            &sym,
            Executor::Seq,
            &mut crate::MemBuffer::new(StackReq::EMPTY),
        )
    }

    /// Diagonal entries of the lower triangular factor.
    pub fn l_diag(&self) -> &[T::Real] {
        self.numeric.l_diag()
    }

    /// Whether this factorization uses the BLAS-3 supernodal kernel.
    #[inline]
    pub fn uses_supernodal(&self) -> bool {
        self.symbolic.uses_supernodal()
    }
}

impl<T: KernelScalar, I: SparseIndex> SparseLdlt<T, I> {
    /// Analyze and factor with default ordering, automatically deferring structurally missing
    /// or numerically zero diagonal rows behind primal variables.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicCholesky::from_matrix`] and [`Self::factor`] (such
    /// as [`SolveError::NonSquare`], [`SolveError::NotHermitian`], [`SolveError::NonFinite`],
    /// [`SolveError::OutOfRange`], or [`SolveError::singular`]).
    pub fn new(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        let sym = SymbolicCholesky::from_matrix(mat)?;
        Self::factor(
            mat,
            &sym,
            Executor::Seq,
            &mut crate::MemBuffer::new(StackReq::EMPTY),
        )
    }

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

    /// Whether the current factorization used `2 × 2` Bunch–Kaufman pivots.
    pub fn has_2x2_pivots(&self) -> bool {
        self.numeric.has_2x2_pivots()
    }

    /// Number of `2 × 2` Hermitian diagonal pivot blocks in the current factorization.
    pub fn num_2x2_pivots(&self) -> usize {
        self.numeric.num_2x2_pivots()
    }

    /// Whether the active factorization used the static BLAS-3 supernodal path without dynamic
    /// `2 × 2` Bunch–Kaufman fallback.
    #[inline]
    pub fn uses_supernodal(&self) -> bool {
        self.numeric.uses_supernodal(&self.symbolic)
    }
}
