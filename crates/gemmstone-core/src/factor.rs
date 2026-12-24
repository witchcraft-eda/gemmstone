//! Direct, square-system solves. Iterative methods retain their initial guess and outcome.
use crate::{
    ConjTrans, Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack, Preconditioner,
    Scratch, SolveError, StackReq, VectorView, VectorViewMut,
};

/// A completed square factorization. Implementors validate scratch before modifying a RHS.
pub trait Factorization<T: KernelScalar> {
    /// Order of the system.
    fn dim(&self) -> usize;
    /// Scratch for a block with `nrhs` columns, including transposed solves.
    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq;
    /// Solve in place using growable or pre-sized storage.
    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError>;

    /// Solve a single strided right-hand side using the same scratch policy.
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
    fn solve_slice_into(
        &self,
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
        self.solve_vec_with_scratch(
            VectorViewMut::from_slice(output),
            ConjTrans::NoTrans,
            exec,
            stack.into(),
        )
    }

    /// Borrow this inverse operator as a preconditioner.
    fn as_preconditioner(&self) -> Inverse<'_, Self>
    where
        Self: Sized,
    {
        Inverse(self)
    }
}

/// A zero-copy adapter from direct solves to preconditioner applications.
pub struct Inverse<'a, F: ?Sized>(&'a F);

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
pub struct SolveWorkspace<'a> {
    exec: Executor<'a>,
    buffer: crate::MemBuffer,
    fixed: bool,
}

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
    pub fn prepared(exec: Executor<'a>, req: StackReq) -> Result<Self, SolveError> {
        let mut ws = Self::growable(exec);
        ws.scratch().try_as_stack(req)?;
        ws.fixed = true;
        Ok(ws)
    }

    /// Return the execution policy used by this workspace's solves.
    pub fn executor(&self) -> Executor<'a> {
        self.exec
    }

    /// Borrow the temporary storage, respecting the workspace's growth policy.
    pub fn scratch(&mut self) -> Scratch<'_> {
        if self.fixed {
            Scratch::Fixed(MemStack::new(&mut self.buffer))
        } else {
            Scratch::Growable(&mut self.buffer)
        }
    }

    /// Solve a block in place using the workspace's execution policy.
    pub fn solve_in_place<T: KernelScalar>(
        &mut self,
        factor: &(impl Factorization<T> + ?Sized),
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
    ) -> Result<(), SolveError> {
        factor.solve_with_scratch(rhs, mode, self.exec, self.scratch())
    }

    /// Check sizes, cancellation and scratch before copying the input.
    pub fn solve_into<T: KernelScalar>(
        &mut self,
        factor: &(impl Factorization<T> + ?Sized),
        rhs: &[T],
        output: &mut [T],
    ) -> Result<(), SolveError> {
        factor.solve_slice_into(rhs, output, self.exec, self.scratch())
    }
}
