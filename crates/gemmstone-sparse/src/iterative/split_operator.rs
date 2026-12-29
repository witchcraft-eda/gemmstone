//! Matrix-free split operator `A = M + alpha_c * C_c` and preconditioner driver
//! ([`SplitOperator`], [`SplitOperatorPrecond`]) for coupled circuit systems.
#![forbid(unsafe_code)]

use super::{MixedPrecisionLuOptions, MixedPrecisionLuPrecond};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::lu::SparseLu;
use gemmstone_core::{
    Accum, ConjTrans, Executor, KernelScalar, LinOp, MatrixView, MatrixViewMut, MemStack,
    Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{GcroDr, Gmres, IterativeOptions, IterativeOutcome, MixedPrecisionScalar};

/// Matrix-free split linear operator `A = M + alpha_c * C_c` implementing [`LinOp<T>`] across
/// `apply`, `apply_trans`, and `apply_block` with **zero heap allocations**.
///
/// Designed for `$C_c$-split` circuit formulations where only the sparse grounded/backbone
/// operator `M` is factored while off-diagonal coupling `C_c` (sparse or dense) enters strictly
/// through matrix-vector / matrix-matrix products inside `GcroDr` or `GMRES`.
#[derive(Clone, Copy, Debug)]
pub struct SplitOperator<T: KernelScalar, M, C> {
    m_op: M,
    c_op: C,
    alpha_c: T,
}

impl<T: KernelScalar, M: LinOp<T>, C: LinOp<T>> SplitOperator<T, M, C> {
    /// Construct `A = M + C_c` (`alpha_c = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `m_op` and `c_op` have different shapes.
    pub fn new(m_op: M, c_op: C) -> Result<Self, SolveError> {
        Self::with_scale(m_op, c_op, T::ONE)
    }

    /// Construct `A = M + alpha_c * C_c`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `m_op` and `c_op` have different shapes, or
    /// [`SolveError::NonFinite`] if `alpha_c` is non-finite.
    pub fn with_scale(m_op: M, c_op: C, alpha_c: T) -> Result<Self, SolveError> {
        if !alpha_c.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if (m_op.nrows(), m_op.ncols()) != (c_op.nrows(), c_op.ncols()) {
            return Err(SolveError::DimensionMismatch {
                expected: (m_op.nrows(), m_op.ncols()),
                actual: (c_op.nrows(), c_op.ncols()),
            });
        }

        Ok(Self {
            m_op,
            c_op,
            alpha_c,
        })
    }

    /// Borrow the backbone operator `M`.
    #[inline]
    pub fn backbone(&self) -> &M {
        &self.m_op
    }

    /// Borrow the coupling operator `C_c`.
    #[inline]
    pub fn coupling(&self) -> &C {
        &self.c_op
    }

    /// Coupling scalar multiplier `alpha_c`.
    #[inline]
    pub fn alpha_c(&self) -> T {
        self.alpha_c
    }
}

impl<T: KernelScalar, M: LinOp<T>, C: LinOp<T>> LinOp<T> for SplitOperator<T, M, C> {
    #[inline]
    fn nrows(&self) -> usize {
        self.m_op.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.m_op.ncols()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.m_op
            .apply_scratch_req(exec)
            .or(self.c_op.apply_scratch_req(exec))
    }

    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.m_op
            .apply_block_scratch_req(trans, nrhs, exec)
            .or(self.c_op.apply_block_scratch_req(trans, nrhs, exec))
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.m_op
            .apply(x, y.reborrow(), accum, alpha, exec, stack)?;
        let c_alpha = KernelScalar::mul_fast(alpha, self.alpha_c);

        if c_alpha != T::ZERO {
            self.c_op.apply(x, y, Accum::Add, c_alpha, exec, stack)?;
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.m_op
            .apply_trans(trans, x, y.reborrow(), accum, alpha, exec, stack)?;
        let eff_ac = if matches!(trans, ConjTrans::ConjTrans) {
            self.alpha_c.conj()
        } else {
            self.alpha_c
        };
        let c_alpha = KernelScalar::mul_fast(alpha, eff_ac);

        if c_alpha != T::ZERO {
            self.c_op
                .apply_trans(trans, x, y, Accum::Add, c_alpha, exec, stack)?;
        }

        Ok(())
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.m_op
            .apply_block(trans, x, y.reborrow(), accum, alpha, exec, stack)?;
        let eff_ac = if matches!(trans, ConjTrans::ConjTrans) {
            self.alpha_c.conj()
        } else {
            self.alpha_c
        };
        let c_alpha = KernelScalar::mul_fast(alpha, eff_ac);

        if c_alpha != T::ZERO {
            self.c_op
                .apply_block(trans, x, y, Accum::Add, c_alpha, exec, stack)?;
        }

        Ok(())
    }
}

/// Split-operator preconditioner wrapping a factored backbone preconditioner `P` for `M`
/// (either [`MixedPrecisionLuPrecond`] in `f32` or [`SparseLu`] in `f64`) to precondition
/// coupled systems `(M + C_c) x = b` inside [`GcroDr`] or [`Gmres`].
#[derive(Clone, Debug)]
pub struct SplitOperatorPrecond<T: KernelScalar, P> {
    m_precond: P,
    _marker: std::marker::PhantomData<fn() -> T>,
}

impl<T: MixedPrecisionScalar, I: SparseIndex>
    SplitOperatorPrecond<T, MixedPrecisionLuPrecond<T, I>>
{
    /// Factor only the sparse backbone matrix `M` in `FP32` (`MixedPrecisionLuPrecond`) for
    /// preconditioning `(M + C_c) x = b`.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`MixedPrecisionLuPrecond::factor_with_options`].
    pub fn from_fp32_lu(
        m_view: CompressedView<'_, T, I>,
        options: MixedPrecisionLuOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let m_precond = MixedPrecisionLuPrecond::factor_with_options(m_view, options, exec)?;
        Ok(Self::new(m_precond))
    }
}

impl<T: KernelScalar, I: SparseIndex> SplitOperatorPrecond<T, SparseLu<T, I>> {
    /// Factor only the sparse backbone matrix `M` in working precision (`SparseLu`) for
    /// preconditioning `(M + C_c) x = b`.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SparseLu::new`].
    pub fn from_fp64_lu(m_view: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        let m_precond = SparseLu::new(m_view)?;
        Ok(Self::new(m_precond))
    }
}

impl<T: KernelScalar, P: Preconditioner<T>> SplitOperatorPrecond<T, P> {
    /// Wrap any pre-factored backbone preconditioner `m_precond` (`M⁻¹`).
    #[inline]
    pub const fn new(m_precond: P) -> Self {
        Self {
            m_precond,
            _marker: std::marker::PhantomData,
        }
    }

    /// Borrow the inner backbone preconditioner `M⁻¹`.
    #[inline]
    pub fn inner(&self) -> &P {
        &self.m_precond
    }

    /// Mutably borrow the inner backbone preconditioner `M⁻¹` (e.g. for warm `refactor`).
    #[inline]
    pub fn inner_mut(&mut self) -> &mut P {
        &mut self.m_precond
    }

    /// Consume the wrapper and recover the inner backbone preconditioner `M⁻¹`.
    #[inline]
    pub fn into_inner(self) -> P {
        self.m_precond
    }

    /// Solve `(M + C_c) x = rhs` in place using right-preconditioned [`GcroDr`] with the recycled
    /// subspace and **zero warm-loop heap allocations** when `same_operator == true` and `scratch`
    /// is sized via `gcrodr.solve_same_operator_scratch_req(&split_op, self, exec)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `m_op` and `c_op` have incompatible dimensions or if [`GcroDr`]
    /// validation, scratch sizing, or operator/preconditioner application fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_gcrodr_in_place<'s, M: LinOp<T>, C: LinOp<T>>(
        &self,
        m_op: M,
        c_op: C,
        gcrodr: &mut GcroDr<T>,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        same_operator: bool,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let split_op = SplitOperator::new(m_op, c_op)?;

        if same_operator {
            gcrodr.solve_same_operator_in_place(&split_op, self, rhs, x, exec, scratch)
        } else {
            gcrodr.solve_in_place(&split_op, self, rhs, x, exec, scratch)
        }
    }

    /// Solve `(M + C_c) x = rhs` in place using right-preconditioned restarted [`Gmres`] with
    /// **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `m_op` and `c_op` have incompatible dimensions or if [`Gmres`]
    /// validation, scratch sizing, or operator/preconditioner application fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_gmres_in_place<'s, M: LinOp<T>, C: LinOp<T>>(
        &self,
        m_op: M,
        c_op: C,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        options: IterativeOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        let split_op = SplitOperator::new(m_op, c_op)?;
        Gmres::solve_in_place(&split_op, self, rhs, x, options, exec, scratch)
    }
}

impl<T: KernelScalar, P: Preconditioner<T>> Preconditioner<T> for SplitOperatorPrecond<T, P> {
    #[inline]
    fn dim(&self) -> usize {
        self.m_precond.dim()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.m_precond.apply_scratch_req(exec)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.m_precond.apply_block_scratch_req(trans, nrhs, exec)
    }

    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.m_precond.apply(r, z, exec, stack)
    }

    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.m_precond.apply_trans(trans, r, z, exec, stack)
    }

    #[inline]
    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.m_precond.apply_block(trans, r, z, exec, stack)
    }
}
