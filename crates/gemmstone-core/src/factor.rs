//! Direct, square-system solves. Iterative methods retain their initial guess and outcome.
use crate::{
    ConjTrans, ExecContext, Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack,
    Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
};

/// A completed square factorization. Implementors validate scratch before modifying a RHS.
pub trait Factorization<T: KernelScalar> {
    /// Order of the system.
    fn dim(&self) -> usize;
    /// Scratch for a block with `nrhs` columns, including transposed solves.
    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq;
    /// Solve in place using growable or pre-sized storage.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled, `rhs` has incompatible dimensions,
    /// `scratch` cannot satisfy [`Self::solve_scratch_req`], `mode` is unsupported, or the solve
    /// fails numerically.
    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError>;

    /// Solve a single strided right-hand side using the same scratch policy.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] for the same failure conditions as [`Self::solve_with_scratch`].
    fn solve_vec_with_scratch(
        &self,
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs.into_matrix(), mode, exec, scratch)
    }

    /// Solve from one contiguous slice into another, with caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs.len()` or `output.len()` differs from
    /// [`Self::dim`], [`SolveError::InsufficientScratch`] if `scratch` cannot satisfy the solve
    /// requirement, or any numerical [`SolveError`] from the underlying solve.
    fn solve_slice_into(
        &self,
        rhs: &[T],
        output: &mut [T],
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        self.solve_slice_trans_into(ConjTrans::NoTrans, rhs, output, exec, scratch)
    }

    /// Solve `op(A) x = b` from one contiguous slice into another, with caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs.len()` or `output.len()` differs from
    /// [`Self::dim`], [`SolveError::InsufficientScratch`] if `scratch` cannot satisfy the solve
    /// requirement, [`SolveError::UnsupportedOperation`] if `mode` is not supported, or any
    /// numerical [`SolveError`] from the underlying solve.
    fn solve_slice_trans_into(
        &self,
        mode: ConjTrans,
        rhs: &[T],
        output: &mut [T],
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        for len in [rhs.len(), output.len()] {
            if len != self.dim() {
                return Err(SolveError::DimensionMismatch {
                    expected: (self.dim(), 1),
                    actual: (len, 1),
                });
            }
        }
        let stack = scratch.try_as_stack(self.solve_scratch_req(1, exec))?;
        output.copy_from_slice(rhs);
        self.solve_vec_with_scratch(VectorViewMut::from_slice(output), mode, exec, stack.into())
    }

    /// Borrow this inverse operator as a preconditioner.
    fn as_preconditioner(&self) -> Inverse<'_, Self>
    where
        Self: Sized,
    {
        Inverse::new(self)
    }
}

impl<T: KernelScalar, F: Factorization<T> + ?Sized> Factorization<T> for &F {
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }
    #[inline]
    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        (**self).solve_scratch_req(nrhs, exec)
    }
    #[inline]
    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        (**self).solve_with_scratch(rhs, mode, exec, scratch)
    }
    #[inline]
    fn solve_vec_with_scratch(
        &self,
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        (**self).solve_vec_with_scratch(rhs, mode, exec, scratch)
    }
}

#[cfg(feature = "alloc")]
impl<T: KernelScalar, F: Factorization<T> + ?Sized> Factorization<T> for alloc::boxed::Box<F> {
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }
    #[inline]
    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        (**self).solve_scratch_req(nrhs, exec)
    }
    #[inline]
    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        (**self).solve_with_scratch(rhs, mode, exec, scratch)
    }
    #[inline]
    fn solve_vec_with_scratch(
        &self,
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        (**self).solve_vec_with_scratch(rhs, mode, exec, scratch)
    }
}

/// A zero-copy adapter from direct solves to preconditioner applications.
pub struct Inverse<'a, F: ?Sized>(&'a F);

impl<'a, F: ?Sized> Inverse<'a, F> {
    /// Wrap any borrowed factorization (including `&dyn Factorization<T>`) as a preconditioner.
    #[inline]
    pub const fn new(factor: &'a F) -> Self {
        Self(factor)
    }

    /// Borrow the underlying factorization.
    #[inline]
    pub const fn factor(&self) -> &'a F {
        self.0
    }
}

impl<F: ?Sized> Clone for Inverse<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: ?Sized> Copy for Inverse<'_, F> {}

impl<F: core::fmt::Debug + ?Sized> core::fmt::Debug for Inverse<'_, F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Inverse").field(&self.0).finish()
    }
}

impl<T: KernelScalar, F: Factorization<T> + ?Sized> Preconditioner<T> for Inverse<'_, F> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.0.solve_scratch_req(1, exec)
    }
    fn apply_block_scratch_req(&self, _: ConjTrans, nrhs: usize, exec: Executor<'_>) -> StackReq {
        self.0.solve_scratch_req(nrhs, exec)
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
        mode: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(mode, r.as_matrix(), z.into_matrix(), exec, stack)
    }
    fn apply_block(
        &self,
        mode: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let expected = (self.dim(), r.ncols());
        for actual in [r.shape(), z.shape()] {
            if actual != expected {
                return Err(SolveError::DimensionMismatch { expected, actual });
            }
        }
        let mut scratch = Scratch::Fixed(stack);
        scratch.try_as_stack(self.0.solve_scratch_req(r.ncols(), exec))?;
        z.copy_from(r)?;
        self.0.solve_with_scratch(z, mode, exec, scratch)
    }
}

/// Reusable temporary storage for direct and iterative solves. A prepared
/// workspace never grows. Factor storage and user operators remain separate.
#[cfg(feature = "alloc")]
pub struct SolveWorkspace<'a> {
    exec: Executor<'a>,
    buffer: crate::MemBuffer,
    fixed: bool,
}

#[cfg(feature = "alloc")]
impl core::fmt::Debug for SolveWorkspace<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SolveWorkspace")
            .field("exec", &self.exec)
            .field("fixed", &self.fixed)
            .field("buffer_bytes", &self.buffer.len())
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl SolveWorkspace<'static> {
    /// Shorthand for a sequential, growable workspace (`SolveWorkspace::growable(Executor::Seq)`).
    #[inline]
    pub fn seq() -> Self {
        Self::growable(Executor::Seq)
    }
}

#[cfg(feature = "alloc")]
impl<'a> SolveWorkspace<'a> {
    /// Start empty and retain storage across solves.
    pub fn growable(exec: Executor<'a>) -> Self {
        Self {
            exec,
            buffer: crate::MemBuffer::new(StackReq::EMPTY),
            fixed: false,
        }
    }

    /// Allocate once. Combine requirements for sequential operations with `StackReq::or`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `req` overflows or allocating the requested
    /// scratch buffer fails.
    pub fn prepared(exec: Executor<'a>, req: StackReq) -> Result<Self, SolveError> {
        let mut ws = Self::growable(exec);
        ws.scratch().try_as_stack(req)?;
        ws.fixed = true;
        Ok(ws)
    }

    /// Return the execution policy used by this workspace's solves.
    #[inline]
    pub fn executor(&self) -> Executor<'a> {
        self.exec
    }

    /// Return `true` if this workspace was created with [`Self::prepared`] and refuses to grow.
    #[inline]
    pub fn is_fixed(&self) -> bool {
        self.fixed
    }

    /// Borrow the temporary storage, respecting the workspace's growth policy.
    #[inline]
    pub fn scratch(&mut self) -> Scratch<'_> {
        if self.fixed {
            Scratch::Fixed(MemStack::new(&mut self.buffer))
        } else {
            Scratch::Growable(&mut self.buffer)
        }
    }

    /// Borrow both the execution policy and scratch storage as an [`ExecContext`].
    #[inline]
    pub fn context(&mut self) -> ExecContext<'_> {
        let exec = self.exec;
        let scratch = self.scratch();
        ExecContext { exec, scratch }
    }

    /// Solve a block in place using the workspace's execution policy.
    ///
    /// # Errors
    ///
    /// Returns any [`SolveError`] from [`Factorization::solve_with_scratch`], including dimension
    /// mismatch, insufficient scratch on a fixed workspace, cancellation, or numerical failure.
    pub fn solve_in_place<T: KernelScalar>(
        &mut self,
        factor: &(impl Factorization<T> + ?Sized),
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
    ) -> Result<(), SolveError> {
        factor.solve_with_scratch(rhs, mode, self.exec, self.scratch())
    }

    /// Solve a single strided right-hand side in place using the workspace's execution policy.
    ///
    /// # Errors
    ///
    /// Returns any [`SolveError`] from [`Factorization::solve_vec_with_scratch`], including
    /// dimension mismatch, insufficient scratch on a fixed workspace, cancellation, or numerical
    /// failure.
    pub fn solve_vec_in_place<T: KernelScalar>(
        &mut self,
        factor: &(impl Factorization<T> + ?Sized),
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
    ) -> Result<(), SolveError> {
        factor.solve_vec_with_scratch(rhs, mode, self.exec, self.scratch())
    }

    /// Check sizes, cancellation and scratch before copying the input.
    ///
    /// # Errors
    ///
    /// Returns any [`SolveError`] from [`Factorization::solve_slice_into`], including
    /// [`SolveError::DimensionMismatch`], [`SolveError::InsufficientScratch`],
    /// [`SolveError::Cancelled`], or numerical failure.
    pub fn solve_into<T: KernelScalar>(
        &mut self,
        factor: &(impl Factorization<T> + ?Sized),
        rhs: &[T],
        output: &mut [T],
    ) -> Result<(), SolveError> {
        factor.solve_slice_into(rhs, output, self.exec, self.scratch())
    }

    /// Solve `op(A) x = b` from `rhs` into `output`, checking sizes, cancellation, and scratch first.
    ///
    /// # Errors
    ///
    /// Returns any [`SolveError`] from [`Factorization::solve_slice_trans_into`], including
    /// [`SolveError::DimensionMismatch`], [`SolveError::InsufficientScratch`],
    /// [`SolveError::Cancelled`], [`SolveError::UnsupportedOperation`], or numerical failure.
    pub fn solve_trans_into<T: KernelScalar>(
        &mut self,
        factor: &(impl Factorization<T> + ?Sized),
        mode: ConjTrans,
        rhs: &[T],
        output: &mut [T],
    ) -> Result<(), SolveError> {
        factor.solve_slice_trans_into(mode, rhs, output, self.exec, self.scratch())
    }
}

/// Reusable direct-factorization storage that can be paired with a solve workspace
/// for single-object factor-and-solve workflows.
pub trait DirectWorkspace {
    /// Working scalar type of the linear system.
    type Scalar: KernelScalar;
    /// Matrix or view input accepted by [`Self::factor_with_context`].
    type Input<'a>;
    /// Completed factorization yielded by a successful update.
    type Factor: Factorization<Self::Scalar>;

    /// Factor `input` using the supplied execution and scratch context.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `input` is malformed or has incompatible dimensions, `ctx` has
    /// insufficient scratch or is cancelled, or the factorization fails numerically.
    fn factor_with_context(
        &mut self,
        input: Self::Input<'_>,
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError>;

    /// Borrow the last valid completed factorization, if any.
    fn current_factor(&self) -> Option<&Self::Factor>;

    /// Pair this workspace with a growable [`SolveWorkspace`] for single-object usage.
    #[cfg(feature = "alloc")]
    fn into_solver(self, exec: Executor<'_>) -> LinearSolver<'_, Self>
    where
        Self: Sized,
    {
        LinearSolver::new(self, exec)
    }
}

/// Single-object convenience wrapper bundling reusable factor storage (`W`) with a
/// [`SolveWorkspace`], split-borrowing them cleanly across [`Self::factor`] and solves.
#[cfg(feature = "alloc")]
pub struct LinearSolver<'a, W> {
    workspace: W,
    ctx: SolveWorkspace<'a>,
}

#[cfg(feature = "alloc")]
impl<W: core::fmt::Debug> core::fmt::Debug for LinearSolver<'_, W> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LinearSolver")
            .field("workspace", &self.workspace)
            .field("ctx", &self.ctx)
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl<W> LinearSolver<'static, W> {
    /// Pair `workspace` with a sequential growable [`SolveWorkspace`].
    #[inline]
    pub fn seq(workspace: W) -> Self {
        Self {
            workspace,
            ctx: SolveWorkspace::seq(),
        }
    }
}

#[cfg(feature = "alloc")]
impl<'a, W> LinearSolver<'a, W> {
    /// Pair `workspace` with a growable [`SolveWorkspace`] using `exec`.
    #[inline]
    pub fn new(workspace: W, exec: Executor<'a>) -> Self {
        Self {
            workspace,
            ctx: SolveWorkspace::growable(exec),
        }
    }

    /// Pair `workspace` with a fixed-budget prepared [`SolveWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `req` overflows or allocating the prepared
    /// scratch buffer fails.
    pub fn prepared(workspace: W, exec: Executor<'a>, req: StackReq) -> Result<Self, SolveError> {
        Ok(Self {
            workspace,
            ctx: SolveWorkspace::prepared(exec, req)?,
        })
    }

    /// Borrow the underlying factor workspace.
    #[inline]
    pub fn workspace(&self) -> &W {
        &self.workspace
    }

    /// Mutably borrow the underlying factor workspace.
    #[inline]
    pub fn workspace_mut(&mut self) -> &mut W {
        &mut self.workspace
    }

    /// Borrow the underlying scratch/execution workspace.
    #[inline]
    pub fn solve_workspace(&self) -> &SolveWorkspace<'a> {
        &self.ctx
    }

    /// Mutably borrow the underlying scratch/execution workspace.
    #[inline]
    pub fn solve_workspace_mut(&mut self) -> &mut SolveWorkspace<'a> {
        &mut self.ctx
    }

    /// Split back into `(workspace, solve_workspace)`.
    #[inline]
    pub fn into_parts(self) -> (W, SolveWorkspace<'a>) {
        (self.workspace, self.ctx)
    }
}

#[cfg(feature = "alloc")]
impl<W: DirectWorkspace> LinearSolver<'_, W> {
    /// Update the factorization using the bundled execution policy and scratch storage.
    ///
    /// # Errors
    ///
    /// Returns any [`SolveError`] produced by [`DirectWorkspace::factor_with_context`].
    pub fn factor(&mut self, input: W::Input<'_>) -> Result<&W::Factor, SolveError> {
        self.workspace
            .factor_with_context(input, self.ctx.context())
    }

    /// Borrow the last valid completed factorization, if any.
    #[inline]
    pub fn current(&self) -> Option<&W::Factor> {
        self.workspace.current_factor()
    }

    /// Solve a block right-hand side in place using the last completed factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if no valid factorization is currently stored,
    /// or any [`SolveError`] returned by [`SolveWorkspace::solve_in_place`].
    pub fn solve_in_place(
        &mut self,
        rhs: MatrixViewMut<'_, W::Scalar>,
        mode: ConjTrans,
    ) -> Result<(), SolveError> {
        let factor = self
            .workspace
            .current_factor()
            .ok_or(SolveError::InvalidFactorization)?;
        self.ctx.solve_in_place(factor, rhs, mode)
    }

    /// Solve a single strided right-hand side in place using the last completed factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if no valid factorization is currently stored,
    /// or any [`SolveError`] returned by [`SolveWorkspace::solve_vec_in_place`].
    pub fn solve_vec_in_place(
        &mut self,
        rhs: VectorViewMut<'_, W::Scalar>,
        mode: ConjTrans,
    ) -> Result<(), SolveError> {
        let factor = self
            .workspace
            .current_factor()
            .ok_or(SolveError::InvalidFactorization)?;
        self.ctx.solve_vec_in_place(factor, rhs, mode)
    }

    /// Solve from `rhs` into `output` using the last completed factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if no valid factorization is currently stored,
    /// or any [`SolveError`] returned by [`SolveWorkspace::solve_into`].
    pub fn solve_into(
        &mut self,
        rhs: &[W::Scalar],
        output: &mut [W::Scalar],
    ) -> Result<(), SolveError> {
        let factor = self
            .workspace
            .current_factor()
            .ok_or(SolveError::InvalidFactorization)?;
        self.ctx.solve_into(factor, rhs, output)
    }

    /// Solve `op(A) x = b` from `rhs` into `output` using the last completed factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if no valid factorization is currently stored,
    /// or any [`SolveError`] returned by [`SolveWorkspace::solve_trans_into`].
    pub fn solve_trans_into(
        &mut self,
        mode: ConjTrans,
        rhs: &[W::Scalar],
        output: &mut [W::Scalar],
    ) -> Result<(), SolveError> {
        let factor = self
            .workspace
            .current_factor()
            .ok_or(SolveError::InvalidFactorization)?;
        self.ctx.solve_trans_into(factor, mode, rhs, output)
    }

    /// Factor `input` and immediately solve `rhs` into `output`, reusing one scratch buffer.
    ///
    /// # Errors
    ///
    /// Returns any [`SolveError`] produced by factorization or the subsequent
    /// [`SolveWorkspace::solve_into`] call.
    pub fn factor_and_solve_into(
        &mut self,
        input: W::Input<'_>,
        rhs: &[W::Scalar],
        output: &mut [W::Scalar],
    ) -> Result<(), SolveError> {
        let factor = self
            .workspace
            .factor_with_context(input, self.ctx.context())?;
        self.ctx.solve_into(factor, rhs, output)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::MemBuffer;
    use alloc::boxed::Box;

    #[derive(Debug)]
    struct ScaleFactor {
        scale: f64,
    }

    impl Factorization<f64> for ScaleFactor {
        fn dim(&self) -> usize {
            2
        }
        fn solve_scratch_req(&self, _nrhs: usize, _exec: Executor<'_>) -> StackReq {
            StackReq::new::<f64>(2)
        }
        fn solve_with_scratch(
            &self,
            mut rhs: MatrixViewMut<'_, f64>,
            mode: ConjTrans,
            exec: Executor<'_>,
            mut scratch: Scratch<'_>,
        ) -> Result<(), SolveError> {
            exec.check_cancelled()?;
            let _ = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;
            let factor = match mode {
                ConjTrans::NoTrans => self.scale,
                ConjTrans::Trans | ConjTrans::ConjTrans => -self.scale,
            };
            for c in 0..rhs.ncols() {
                for r in 0..rhs.nrows() {
                    rhs[(r, c)] /= factor;
                }
            }
            Ok(())
        }
    }

    struct ScaleWorkspace(Option<ScaleFactor>);

    impl DirectWorkspace for ScaleWorkspace {
        type Scalar = f64;
        type Input<'a> = f64;
        type Factor = ScaleFactor;

        fn factor_with_context(
            &mut self,
            input: f64,
            mut ctx: ExecContext<'_>,
        ) -> Result<&Self::Factor, SolveError> {
            let (exec, _stack) = ctx.try_as_stack(StackReq::new::<f64>(2))?;
            exec.check_cancelled()?;
            if input == 0.0 {
                self.0 = None;
                return Err(SolveError::singular(0));
            }
            Ok(self.0.insert(ScaleFactor { scale: input }))
        }

        fn current_factor(&self) -> Option<&Self::Factor> {
            self.0.as_ref()
        }
    }

    #[test]
    fn inverse_supports_dyn_factorization_and_blanket_impls() {
        let f = ScaleFactor { scale: 2.0 };
        let dyn_ref: &dyn Factorization<f64> = &f;
        let inv = Inverse::new(dyn_ref);
        let inv_copy = inv;
        let mut buf = MemBuffer::new(inv_copy.apply_scratch_req(Executor::Seq));
        let mut out = [0.0; 2];
        inv_copy
            .apply_trans(
                ConjTrans::Trans,
                VectorView::from_slice(&[4.0, 6.0]),
                VectorViewMut::from_slice(&mut out),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
        assert_eq!(out, [-2.0, -3.0]);

        let boxed: Box<dyn Factorization<f64>> = Box::new(ScaleFactor { scale: 4.0 });
        let mut solve = SolveWorkspace::seq();
        solve
            .solve_trans_into(&boxed, ConjTrans::Trans, &[8.0, 12.0], &mut out)
            .unwrap();
        assert_eq!(out, [-2.0, -3.0]);
    }

    #[test]
    fn linear_solver_split_borrows_and_checks_validity() {
        let mut solver = ScaleWorkspace(None).into_solver(Executor::Seq);
        let mut out = [0.0; 2];
        assert_eq!(
            solver.solve_into(&[2.0, 4.0], &mut out),
            Err(SolveError::InvalidFactorization)
        );

        solver.factor(2.0).unwrap();
        solver.solve_into(&[4.0, 6.0], &mut out).unwrap();
        assert_eq!(out, [2.0, 3.0]);

        solver
            .solve_trans_into(ConjTrans::ConjTrans, &[4.0, 6.0], &mut out)
            .unwrap();
        assert_eq!(out, [-2.0, -3.0]);

        solver
            .factor_and_solve_into(4.0, &[8.0, 12.0], &mut out)
            .unwrap();
        assert_eq!(out, [2.0, 3.0]);
    }
}
