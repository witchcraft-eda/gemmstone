//! Symbolic ordering is shared across numeric workspaces. Only a successful update
//! produces a handle with solve methods.
use super::numeric::{BoundLuSlots, DirtyRefactorReport, DirtyRefactorWorkspace, ValueSource};
use super::{LuOptions, NumericLu, NumericLuOptions, RefactorStatus, SymbolicLu};
use crate::{CompressedPattern, CompressedView, PatternSlots, SparseIndex, StructureError};
use gemmstone_core::{
    Complex, ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization, KernelReal,
    KernelScalar, MatrixView, MatrixViewMut, MemBuffer, MemStack, Preconditioner, Scratch,
    SolveError, StackReq, VectorView, VectorViewMut,
};
use std::sync::Arc;

/// Immutable analysis, shareable across scalar types and concurrent frequency sweeps.
#[derive(Debug)]
struct Analysis<I: SparseIndex> {
    symbolic: SymbolicLu<I>,
    options: NumericLuOptions,
}

enum CachedSlotBinding<T> {
    Unique(BoundLuSlots),
    WithDuplicates { slots_id: u64, gather_buf: Vec<T> },
}

/// Storage for repeated CSC factorizations. Each update checks the new pattern.
/// Shared index arrays make the check constant-time. Independently assembled
/// matrices with identical coordinates also work.
///
/// The initial ordering selects scalar or packed updates for each block.
/// Later updates use observed fill to choose between them. Run
/// `cargo run --release -p gemmstone-sparse --example block_dispatch` to compare
/// timings against a scalar-only scratch budget.
///
/// Pair with a shared [`gemmstone_core::SolveWorkspace`] for multi-solver scratch reuse, or call
/// [`DirectWorkspace::into_solver`] for single-object factor-and-solve ergonomics.
///
/// Only a successful factorization provides solve methods.
///
/// ```compile_fail
/// use gemmstone_sparse::{CompressedPattern, SparseLuWorkspace};
/// fn invalid(p: &CompressedPattern) {
///     let mut ws = SparseLuWorkspace::<f64>::analyze(p).unwrap();
///     ws.solve_in_place(&mut [0.0]).unwrap();
/// }
/// ```
pub struct SparseLuWorkspace<T: KernelScalar, I: SparseIndex = usize> {
    analysis: Arc<Analysis<I>>,
    numeric: Option<SparseLu<T, I>>,
    slot_binding: Option<CachedSlotBinding<T>>,
}

/// Successful sparse LU factorization with its exact ordering and pivot policy.
#[derive(Clone, Debug)]
pub struct SparseLu<T: KernelScalar, I: SparseIndex = usize> {
    analysis: Arc<Analysis<I>>,
    lu: NumericLu<T, I>,
    status: Option<RefactorStatus>,
}

/// A completed sparse LU borrowed from a reusable workspace.
pub type SparseLuRef<'a, T, I = usize> = &'a SparseLu<T, I>;

impl<T: KernelScalar, I: SparseIndex> SparseLuWorkspace<T, I> {
    /// Analyze a square CSC pattern using the default ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, or [`SolveError`] if
    /// symbolic analysis fails.
    pub fn analyze(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        Self::analyze_with_options(pattern, LuOptions::default())
    }

    /// Analyze once. Reuse through [`Self::factor`] or share via [`Self::fork`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.numeric` is invalid, or
    /// [`SolveError::NonSquare`] if `pattern` is not square.
    pub fn analyze_with_options(
        pattern: &CompressedPattern<I>,
        options: LuOptions,
    ) -> Result<Self, SolveError> {
        options.numeric.validate()?;
        let mut scratch = MemBuffer::new(StackReq::EMPTY);
        let symbolic = SymbolicLu::analyze(pattern, options.symbolic, Executor::Seq, &mut scratch)?;
        Ok(Self::with_analysis(options.numeric, symbolic))
    }

    /// Analyze a CSC matrix with value-aware matching before the first factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.numeric` is invalid,
    /// [`SolveError::NonSquare`] if `view` is not square, or [`SolveError::NonFinite`] if any
    /// entry is NaN or infinite.
    pub fn analyze_matrix(
        view: CompressedView<'_, T, I>,
        options: LuOptions,
    ) -> Result<Self, SolveError> {
        options.numeric.validate()?;
        let mut scratch = MemBuffer::new(StackReq::EMPTY);
        let symbolic =
            SymbolicLu::analyze_matrix(view, options.symbolic, Executor::Seq, &mut scratch)?;
        Ok(Self::with_analysis(options.numeric, symbolic))
    }

    fn with_analysis(options: NumericLuOptions, symbolic: SymbolicLu<I>) -> Self {
        Self {
            analysis: Arc::new(Analysis { symbolic, options }),
            numeric: None,
            slot_binding: None,
        }
    }

    /// Create an independent numeric workspace with the same pattern and ordering.
    pub fn fork<U: KernelScalar>(&self) -> SparseLuWorkspace<U, I> {
        SparseLuWorkspace {
            analysis: self.analysis.clone(),
            numeric: None,
            slot_binding: None,
        }
    }

    /// Reuse an existing analysis with fresh numeric storage.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn from_symbolic(
        symbolic: SymbolicLu<I>,
        options: NumericLuOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        Ok(Self::with_analysis(options, symbolic))
    }

    /// Inspect the ordering and structural diagnostics.
    pub fn symbolic(&self) -> &SymbolicLu<I> {
        &self.analysis.symbolic
    }

    /// Scratch for an update followed by sequential vector solves.
    pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        Self::update_req(self.symbolic(), exec)
    }

    fn update_req(symbolic: &SymbolicLu<I>, exec: Executor<'_>) -> StackReq {
        symbolic
            .factor_scratch_req::<T>(exec)
            .or(symbolic.refactor_scratch_req::<T>(exec))
            .or(symbolic.solve_scratch_req::<T>(1, Executor::Seq))
    }

    /// Factor a matrix with the analyzed CSC pattern using `ctx` (`&mut SolveWorkspace`,
    /// `&mut MemBuffer`, `&mut MemStack`, or `(Executor, scratch)`), reusing pivots and
    /// buffers when possible.
    ///
    /// A rejected pattern or short fixed stack fails before changing the factors.
    /// Persistent factor storage can still grow on first use or repivoting.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled, `view` does not match the analyzed
    /// pattern, fixed scratch is insufficient, any entry is non-finite, or numerical factorization
    /// encounters a singular pivot or numeric overflow.
    pub fn factor<'a, 'c>(
        &'a mut self,
        view: CompressedView<'_, T, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<SparseLuRef<'a, T, I>, SolveError> {
        let ExecContext { exec, scratch } = ctx.into();
        Self::update(&self.analysis, &mut self.numeric, view, exec, scratch)
    }

    /// Factor or refactor directly from an external flat value arena `slots` mapped to this
    /// workspace's pattern via [`PatternSlots`].
    ///
    /// When `map.is_unique()` (no duplicate contributors), values are read directly from `slots`
    /// through pre-composed block and refactor-tape indices with **zero intermediate gather copy**
    /// and **zero heap allocations** on warm updates. When duplicate contributors exist, they are
    /// accumulated into a reused internal buffer with zero heap allocations on warm updates.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::SymbolicMismatch`] if `map`
    /// does not match the analyzed pattern, [`SolveError`] wrapping
    /// [`StructureError::IndexOutOfBounds`] if `slots` is shorter than `map.min_source_len()`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, or [`SolveError`] on
    /// non-finite values, singular pivots, or numeric overflow.
    pub fn factor_slots<'a, 'c>(
        &'a mut self,
        slots: &[T],
        map: &PatternSlots<I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<SparseLuRef<'a, T, I>, SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        let symbolic = &self.analysis.symbolic;

        if map.pattern() != symbolic.pattern() {
            return Err(SolveError::SymbolicMismatch);
        }

        if slots.len() < map.min_source_len() {
            return Err(StructureError::IndexOutOfBounds {
                index: map.min_source_len() - 1,
                bound: slots.len(),
            }
            .into());
        }

        let stack = SparseLu::<T, I>::update_stack(symbolic, exec, &mut scratch)?;
        let slots_id = map.slots_id();

        if map.is_unique() {
            let needs_compile = !matches!(
                &self.slot_binding,
                Some(CachedSlotBinding::Unique(bound)) if bound.slots_id == slots_id
            );

            if needs_compile {
                self.slot_binding = Some(CachedSlotBinding::Unique(BoundLuSlots::compile(
                    symbolic, map,
                )));
            }

            let Some(CachedSlotBinding::Unique(bound)) = self.slot_binding.as_ref() else {
                unreachable!("unique slot binding initialized above");
            };

            return Self::update_values(
                &self.analysis,
                &mut self.numeric,
                slots,
                ValueSource::Bound(bound),
                exec,
                stack,
            );
        }

        let needs_buf = !matches!(
            &self.slot_binding,
            Some(CachedSlotBinding::WithDuplicates {
                slots_id: cached_id,
                gather_buf,
            }) if *cached_id == slots_id && gather_buf.len() == map.nnz()
        );

        if needs_buf {
            self.slot_binding = Some(CachedSlotBinding::WithDuplicates {
                slots_id,
                gather_buf: vec![T::ZERO; map.nnz()],
            });
        }

        let Some(CachedSlotBinding::WithDuplicates { gather_buf, .. }) = self.slot_binding.as_mut()
        else {
            unreachable!("duplicate gather buffer initialized above");
        };

        map.gather_into_slice(slots, gather_buf)?;

        Self::update_values(
            &self.analysis,
            &mut self.numeric,
            gather_buf,
            ValueSource::Pattern,
            exec,
            stack,
        )
    }

    fn update_values<'a>(
        analysis: &Arc<Analysis<I>>,
        numeric: &'a mut Option<SparseLu<T, I>>,
        vals: &[T],
        source: ValueSource<'_>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<SparseLuRef<'a, T, I>, SolveError> {
        let symbolic = &analysis.symbolic;

        match numeric {
            Some(factor) => {
                let status = factor.lu.refactor_values(
                    vals,
                    source,
                    symbolic,
                    analysis.options,
                    exec,
                    stack,
                )?;
                factor.status = Some(status);
                Ok(factor)
            }
            slot @ None => Ok(slot.insert(SparseLu {
                lu: NumericLu::factor_values(
                    vals,
                    source,
                    symbolic,
                    analysis.options,
                    exec,
                    stack,
                )?,
                analysis: analysis.clone(),
                status: None,
            })),
        }
    }

    fn update<'a>(
        analysis: &Arc<Analysis<I>>,
        numeric: &'a mut Option<SparseLu<T, I>>,
        view: CompressedView<'_, T, I>,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<SparseLuRef<'a, T, I>, SolveError> {
        exec.check_cancelled()?;
        let symbolic = &analysis.symbolic;
        view.check_pattern(symbolic.pattern())?;
        let stack = SparseLu::<T, I>::update_stack(symbolic, exec, &mut scratch)?;
        match numeric {
            Some(factor) => {
                let status = factor
                    .lu
                    .refactor(view, symbolic, analysis.options, exec, stack)?;
                factor.status = Some(status);
                Ok(factor)
            }
            slot @ None => Ok(slot.insert(SparseLu {
                lu: NumericLu::factor(view, symbolic, analysis.options, exec, stack)?,
                analysis: analysis.clone(),
                status: None,
            })),
        }
    }

    /// Borrow the last completed factor, if no subsequent update invalidated it.
    pub fn current(&self) -> Option<SparseLuRef<'_, T, I>> {
        self.numeric.as_ref().filter(|factor| factor.lu.valid)
    }

    /// Partially refactorize **only** the modified original columns in `dirty_cols` and their
    /// elimination-tree / `U`-factor ancestors in place using caller-owned `work` (**zero
    /// warm-loop heap allocations** when pivots remain stable).
    ///
    /// Untouched columns and subtrees remain strictly bit-for-bit identical.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if no valid factorization exists in this
    /// workspace yet, or propagates [`SolveError`] from [`SparseLu::refactor_dirty_columns`].
    pub fn refactor_dirty_columns<'a, 'c>(
        &'a mut self,
        view: CompressedView<'_, T, I>,
        dirty_cols: &[usize],
        work: &mut DirtyRefactorWorkspace<T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<(SparseLuRef<'a, T, I>, DirtyRefactorReport), SolveError> {
        let ExecContext { exec, scratch } = ctx.into();
        let Some(factor) = self.numeric.as_mut().filter(|f| f.lu.valid) else {
            return Err(SolveError::InvalidFactorization);
        };

        let report = factor.refactor_dirty_columns(view, dirty_cols, work, exec, scratch)?;
        Ok((factor, report))
    }

    /// Seed or reset this workspace's pivot order, `L`/`U` sparsity pattern, and refactorization
    /// tapes from a completed `source` sharing the same [`SymbolicLu`] plan.
    ///
    /// Reuses existing internal factor buffer capacities when possible, avoiding heap allocations
    /// on warm resets during parameter or frequency sweeps.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::SymbolicMismatch`] if `source` was built from a different
    /// [`SymbolicLu`] plan, or [`SolveError::InvalidFactorization`] if `source` is invalid.
    pub fn reset_pivots_from(&mut self, source: &SparseLu<T, I>) -> Result<(), SolveError> {
        if !Arc::ptr_eq(&self.analysis.symbolic.plan, &source.analysis.symbolic.plan) {
            return Err(SolveError::SymbolicMismatch);
        }
        if !source.lu.valid {
            return Err(SolveError::InvalidFactorization);
        }
        match &mut self.numeric {
            Some(dst) => {
                dst.lu.copy_from(&source.lu);
                dst.status = source.status;
            }
            slot @ None => {
                *slot = Some(SparseLu {
                    analysis: self.analysis.clone(),
                    lu: source.lu.clone(),
                    status: source.status,
                });
            }
        }
        Ok(())
    }
}

impl<T: KernelScalar, I: SparseIndex> DirectWorkspace for SparseLuWorkspace<T, I> {
    type Scalar = T;
    type Input<'a> = CompressedView<'a, T, I>;
    type Factor = SparseLu<T, I>;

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

impl<T: KernelScalar, I: SparseIndex> SparseLu<T, I> {
    fn update_stack<'s>(
        symbolic: &SymbolicLu<I>,
        exec: Executor<'_>,
        scratch: &'s mut Scratch<'_>,
    ) -> Result<&'s mut MemStack, SolveError> {
        let req = match scratch {
            Scratch::Fixed(_) => symbolic.scalar_factor_scratch_req::<T>(exec),
            Scratch::Growable(_) => symbolic.factor_scratch_req::<T>(exec),
        };
        scratch.try_as_stack(req).map_err(SolveError::from)
    }

    /// Analyze and factor a matrix with the default pivot policy.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `view` is not square, [`SolveError::NonFinite`] if
    /// any entry is NaN or infinite, or [`SolveError`] if factorization encounters a singular
    /// pivot or numeric overflow.
    pub fn new(view: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        let sym = SymbolicLu::new(&view.to_pattern())?;
        Self::factor(
            view,
            &sym,
            NumericLuOptions::default(),
            Executor::Seq,
            &mut MemBuffer::new(StackReq::EMPTY),
        )
    }

    /// Factor an analyzed matrix. Clones of the ordering share all immutable arrays.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled, `options` fails validation, `view` does
    /// not match `symbolic`, fixed scratch is insufficient, any entry is non-finite, or numerical
    /// factorization encounters a singular pivot or overflow.
    pub fn factor<'s>(
        view: CompressedView<'_, T, I>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;
        view.check_pattern(symbolic.pattern())?;
        let mut scratch = scratch.into();
        let stack = Self::update_stack(symbolic, exec, &mut scratch)?;
        Ok(Self {
            analysis: Arc::new(Analysis {
                symbolic: symbolic.clone(),
                options,
            }),
            lu: NumericLu::factor(view, symbolic, options, exec, stack)?,
            status: None,
        })
    }

    /// Transfer the factor buffers into a reusable workspace without copying them.
    pub fn into_workspace(self) -> SparseLuWorkspace<T, I> {
        SparseLuWorkspace {
            analysis: self.analysis.clone(),
            numeric: Some(self),
            slot_binding: None,
        }
    }

    /// Reuse this factor's storage. On failure the partially updated factor is dropped.
    /// Use a workspace to retain the buffers across failed attempts.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled, `view` does not match the analyzed
    /// pattern, fixed scratch is insufficient, any entry is non-finite, or refactorization
    /// encounters a singular pivot or numeric overflow.
    pub fn refactor<'s>(
        mut self,
        view: CompressedView<'_, T, I>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        view.check_pattern(self.symbolic().pattern())?;
        let mut scratch = scratch.into();
        let stack = Self::update_stack(self.symbolic(), exec, &mut scratch)?;
        self.status = Some(self.lu.refactor(
            view,
            &self.analysis.symbolic,
            self.analysis.options,
            exec,
            stack,
        )?);
        Ok(self)
    }

    /// Discard refactorization caches for solve-only retention.
    pub fn freeze(&mut self) {
        self.lu.freeze();
    }

    /// Partially refactorize **only** the modified original columns in `dirty_cols` and their
    /// elimination-tree / `U`-factor ancestors in place using caller-owned `work` (**zero
    /// warm-loop heap allocations** when pivots remain stable), leaving all untouched columns and
    /// subtrees strictly bit-for-bit identical.
    ///
    /// If any dirty column violates pivot stability, that BTF diagonal block automatically
    /// falls back to full pivoted refactorization and reports [`RefactorStatus::Repivoted`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::SymbolicMismatch`] or
    /// [`SolveError::DimensionMismatch`] if `view` does not match the analyzed pattern,
    /// [`SolveError::InvalidFactorization`] if stored factors are invalid,
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOutOfBounds`] if any index in
    /// `dirty_cols` is `>= self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is
    /// insufficient on repivot fallback, [`SolveError::NonFinite`] if a read entry is non-finite,
    /// or [`SolveError::Numeric`] if a pivot is singular.
    pub fn refactor_dirty_columns<'s>(
        &mut self,
        view: CompressedView<'_, T, I>,
        dirty_cols: &[usize],
        work: &mut DirtyRefactorWorkspace<T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<DirtyRefactorReport, SolveError> {
        exec.check_cancelled()?;
        view.check_pattern(self.symbolic().pattern())?;
        let mut scratch = scratch.into();
        let stack = Self::update_stack(self.symbolic(), exec, &mut scratch)?;
        let report = self.lu.refactor_dirty_columns(
            view,
            &self.analysis.symbolic,
            self.analysis.options,
            dirty_cols,
            work,
            exec,
            stack,
        )?;
        self.status = Some(report.status);
        Ok(report)
    }

    /// Return the sorted list of all original column indices that depend on `dirty_cols`
    /// (`dirty_cols` together with all elimination-tree / `U`-factor ancestors).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if factors are invalid, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOutOfBounds`] if any index in
    /// `dirty_cols` is `>= self.nrows()`.
    pub fn dirty_ancestors(
        &self,
        dirty_cols: &[usize],
        work: &mut DirtyRefactorWorkspace<T>,
    ) -> Result<Vec<usize>, SolveError> {
        self.lu
            .dirty_ancestors(&self.analysis.symbolic, dirty_cols, work)
    }

    /// Snapshot `(u_col_values, u_diag, l_col_values)` for an original column `orig_col`.
    ///
    /// Useful for verifying bit-identical preservation of untouched subtrees after
    /// [`Self::refactor_dirty_columns`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if factors are invalid, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOutOfBounds`] if
    /// `orig_col >= self.nrows()`.
    pub fn factor_column_snapshot(
        &self,
        orig_col: usize,
    ) -> Result<(Vec<T>, T, Vec<T>), SolveError> {
        self.lu
            .factor_column_snapshot(&self.analysis.symbolic, orig_col)
    }

    #[inline]
    pub(crate) fn numeric(&self) -> &NumericLu<T, I> {
        &self.lu
    }

    /// Order of the factored system.
    pub fn nrows(&self) -> usize {
        self.lu.nrows()
    }

    /// Dimension of the factored square system (alias for [`Self::nrows`]).
    #[inline]
    pub fn dim(&self) -> usize {
        self.lu.nrows()
    }

    /// Stored lower-triangular entries.
    pub fn l_nnz(&self) -> usize {
        self.lu.l_nnz()
    }

    /// Stored upper-triangular entries.
    pub fn u_nnz(&self) -> usize {
        self.lu.u_nnz()
    }

    /// Stored inter-block entries.
    pub fn off_diag_nnz(&self) -> usize {
        self.lu.off_diag_nnz()
    }

    pub(crate) fn global_row_perm(&self) -> Result<Vec<usize>, SolveError> {
        self.lu.global_row_perm(&self.analysis.symbolic)
    }

    /// Solve a block of right-hand sides (`A * X = rhs`), allocating the output and scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if the stored factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve(
        &self,
        rhs: crate::MatrixView<'_, T>,
    ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
        gemmstone_matrix::solve::solve(self, rhs)
    }

    /// Solve a block of right-hand sides (`op(A) * X = rhs`), allocating the output and scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if the stored factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_trans(
        &self,
        mode: ConjTrans,
        rhs: crate::MatrixView<'_, T>,
    ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
        gemmstone_matrix::solve::solve_trans(self, mode, rhs)
    }

    /// Solve the adjoint system (`Aᴴ * X = rhs`), reusing existing factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if the stored factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_conj_trans(
        &self,
        rhs: crate::MatrixView<'_, T>,
    ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
        self.solve_trans(ConjTrans::ConjTrans, rhs)
    }

    /// Solve a vector (`A * x = rhs`), allocating the output and scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if the stored factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec(
        &self,
        rhs: crate::VectorView<'_, T>,
    ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
        gemmstone_matrix::solve::solve_vec(self, rhs)
    }

    /// Solve a vector (`op(A) * x = rhs`), allocating the output and scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if the stored factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec_trans(
        &self,
        mode: ConjTrans,
        rhs: crate::VectorView<'_, T>,
    ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
        gemmstone_matrix::solve::solve_vec_trans(self, mode, rhs)
    }

    /// Solve the adjoint vector system (`Aᴴ * x = rhs`), reusing existing factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if the stored factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec_conj_trans(
        &self,
        rhs: crate::VectorView<'_, T>,
    ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
        self.solve_vec_trans(ConjTrans::ConjTrans, rhs)
    }

    /// Solve a matrix in place with checked scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.nrows() != self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs, mode, exec, scratch.into())
    }

    /// Solve a vector in place with checked scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_vec_with_scratch(rhs, mode, exec, scratch.into())
    }

    /// Required storage for iterative refinement.
    pub fn refine_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.lu.refine_scratch_req(self.symbolic(), exec)
    }

    /// Refine one solution against its original matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled, `original` does not match the analyzed
    /// pattern, `rhs` or `sol` dimensions do not match, fixed scratch is smaller than
    /// [`Self::refine_scratch_req`], factors are invalid, or inputs contain non-finite values.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_in_place<'s>(
        &self,
        original: CompressedView<'_, T, I>,
        rhs: crate::VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        max_steps: usize,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<crate::RefinementReport<T::Real>, SolveError> {
        self.refine_with_trans_in_place(
            original,
            ConjTrans::NoTrans,
            rhs,
            sol,
            max_steps,
            exec,
            scratch,
        )
    }

    /// Refine a forward, transpose or adjoint solution.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled, `original` does not match the analyzed
    /// pattern, `rhs` or `sol` dimensions do not match, fixed scratch is smaller than
    /// [`Self::refine_scratch_req`], factors are invalid, or inputs contain non-finite values.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_with_trans_in_place<'s>(
        &self,
        original: CompressedView<'_, T, I>,
        mode: ConjTrans,
        rhs: crate::VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        max_steps: usize,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<crate::RefinementReport<T::Real>, SolveError> {
        exec.check_cancelled()?;
        original.check_pattern(self.symbolic().pattern())?;
        gemmstone_matrix::solve::check_rhs(self.dim(), (rhs.len(), 1))?;
        gemmstone_matrix::solve::check_rhs(self.dim(), (sol.len(), 1))?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.refine_scratch_req(exec))?;
        self.lu.refine_with_trans_in_place(
            self.symbolic(),
            original,
            mode,
            rhs,
            sol,
            max_steps,
            exec,
            stack,
        )
    }

    /// Pivot reuse status, or `None` on first factorization.
    pub fn status(&self) -> Option<RefactorStatus> {
        self.status
    }

    /// The ordering used for this factorization.
    pub fn symbolic(&self) -> &SymbolicLu<I> {
        &self.analysis.symbolic
    }

    /// Required storage for a reciprocal condition estimate.
    pub fn rcond_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.symbolic().rcond_scratch_req::<T>(exec)
    }

    /// Estimate the reciprocal condition number given the original matrix 1-norm.
    /// For fixed scratch, include `symbolic().rcond_scratch_req::<T>(Executor::Seq)`
    /// when sizing the buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InsufficientScratch`] if
    /// fixed scratch is smaller than [`Self::rcond_scratch_req`],
    /// [`SolveError::InvalidFactorization`] if factors are invalid, or [`SolveError`] if
    /// `a_norm_1` is invalid or an internal solve overflows.
    pub fn estimate_rcond_1<'s>(
        &self,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<T::Real, SolveError> {
        exec.check_cancelled()?;
        let req = self.symbolic().rcond_scratch_req::<T>(exec);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(req)?;
        self.lu
            .estimate_rcond_1(self.symbolic(), a_norm_1, exec, stack)
    }

    /// Solve into a separate output with temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` length does not match
    /// `self.nrows()`, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_into(&self, rhs: &[T], x: &mut [T]) -> Result<(), SolveError> {
        gemmstone_core::SolveWorkspace::growable(Executor::Seq).solve_into(self, rhs, x)
    }

    /// Solve `op(A) * x = rhs` into a separate output slice with temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` length does not match
    /// `self.nrows()`, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_trans_into(
        &self,
        mode: ConjTrans,
        rhs: &[T],
        x: &mut [T],
    ) -> Result<(), SolveError> {
        let n = self.nrows();

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        x.copy_from_slice(rhs);
        let mut buf = MemBuffer::new(self.solve_scratch_req(1, Executor::Seq));
        self.solve_slice_trans_in_place(x, mode, Executor::Seq, &mut buf)
    }

    /// Solve a contiguous right-hand side with checked caller-provided scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_slice_in_place<'s>(
        &self,
        rhs: &mut [T],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_slice_trans_in_place(rhs, ConjTrans::NoTrans, exec, scratch)
    }

    /// Solve `op(A) * x = rhs` in place on a contiguous slice with checked caller-provided
    /// scratch and **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_slice_trans_in_place<'s>(
        &self,
        rhs: &mut [T],
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_vec_with_scratch(VectorViewMut::from_slice(rhs), mode, exec, scratch.into())
    }
}

impl<R: KernelReal, I: SparseIndex> SparseLu<R, I>
where
    Complex<R>: KernelScalar<Real = R>,
{
    /// Scratch memory required for [`Self::solve_complex_in_place`] with `nrhs` complex columns.
    #[inline]
    pub fn solve_complex_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        self.symbolic().solve_scratch_req::<Complex<R>>(nrhs, exec)
    }

    /// Solve `op(A) * Z = B` in place for a complex right-hand-side matrix `B` reusing real LU
    /// factors in a single pass over `L` and `U` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.nrows() != self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is
    /// smaller than [`Self::solve_complex_scratch_req`], [`SolveError::InvalidFactorization`] if
    /// factors are invalid, [`SolveError::NonFinite`] if `rhs` is non-finite, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_complex_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        gemmstone_matrix::solve::check_rhs(self.dim(), rhs.shape())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_complex_scratch_req(rhs.ncols(), exec))?;
        self.lu
            .solve_complex_in_place(self.symbolic(), rhs, mode, exec, stack)
    }

    /// Solve `op(A) * z = b` in place for a complex right-hand-side vector `b` reusing real LU
    /// factors with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_complex_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_complex_in_place(rhs.into_matrix(), mode, exec, scratch)
    }

    /// Solve `op(A) * z = b` in place for a contiguous complex slice reusing real LU factors
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_complex_slice_in_place<'s>(
        &self,
        rhs: &mut [Complex<R>],
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_complex_vec_in_place(VectorViewMut::from_slice(rhs), mode, exec, scratch)
    }
}

impl<T: KernelScalar, I: SparseIndex> Factorization<T> for SparseLu<T, I> {
    fn dim(&self) -> usize {
        self.symbolic().nrows()
    }
    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        self.symbolic().solve_scratch_req::<T>(nrhs, exec)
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
        self.lu
            .solve_in_place(self.symbolic(), rhs, mode, exec, stack)
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for SparseLu<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic().nrows()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.solve_scratch_req(1, exec)
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.solve_scratch_req(nrhs, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let expected = (self.dim(), r.ncols());

        if r.shape() != expected || z.shape() != expected {
            return Err(SolveError::DimensionMismatch {
                expected,
                actual: z.shape(),
            });
        }

        z.copy_from(r)?;
        self.solve_with_scratch(z, trans, exec, Scratch::Fixed(stack))
    }
}
