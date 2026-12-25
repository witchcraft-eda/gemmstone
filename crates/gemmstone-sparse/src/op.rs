//! Linear operator (`LinOp<T>`) and preconditioner (`Preconditioner<T>`) abstractions
//! shared by Krylov solvers (`Cg`, `Gmres`, `BiCgStab`).
use crate::compressed::{CompressedMat, CompressedView, Major, PatternValues};
use crate::index::SparseIndex;

use crate::spmv::{spmm_with_executor, spmv_with_executor};
use gemmstone_core::{ConjTrans, MatrixViewMut, SolveError};
use gemmstone_core::{Executor, KernelScalar, MatrixView, MemStack, VectorView, VectorViewMut};
use gemmstone_kernels::Accum;

pub use gemmstone_core::{IdentityPreconditioner, LinOp, Preconditioner};
impl<T: KernelScalar, I: SparseIndex> LinOp<T> for CompressedView<'_, T, I> {
    #[inline]
    fn nrows(&self) -> usize {
        (*self).nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        (*self).ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        spmv_with_executor(*self, ConjTrans::NoTrans, x, y, accum, alpha, exec)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_with_executor(*self, trans, x, y, accum, alpha, exec)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmm_with_executor(*self, trans, x, y, accum, alpha, exec)
    }
}

impl<T: KernelScalar, I: SparseIndex> LinOp<T> for CompressedMat<T, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        self.as_view().apply(x, y, accum, alpha, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmm_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }
}

impl<T: KernelScalar, I: SparseIndex> LinOp<T> for PatternValues<'_, T, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.pattern().nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.pattern().ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        self.as_view().apply(x, y, accum, alpha, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmm_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }
}

/// Diagonal (Jacobi) preconditioner `M^{-1} = diag(A)^{-1}`.
#[derive(Clone, Debug)]
pub struct JacobiPreconditioner<T: KernelScalar> {
    inv_diag: Vec<T>,
}

impl<T: KernelScalar> JacobiPreconditioner<T> {
    /// Extract diagonal entries from a square CSC or CSR matrix and invert them.
    pub fn from_compressed<I: SparseIndex>(
        view: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = view.nrows();
        let mut diag = vec![T::ZERO; n];
        match view.major() {
            Major::Col | Major::Row => {
                for (lane, slot) in diag.iter_mut().enumerate().take(n) {
                    let (idx, vals) = view.lane(lane);
                    if let Ok(pos) =
                        idx.binary_search(&I::try_from_usize(lane).ok_or(SolveError::OutOfRange)?)
                    {
                        *slot = vals[pos];
                    }
                }
            }
        }
        Self::from_diagonal(&diag)
    }

    /// Extract diagonal entries from a square CSC or CSR matrix and invert them, substituting
    /// `fallback_diag` wherever a diagonal entry is missing or zero (e.g. MNA voltage sources
    /// and inductor branch rows).
    pub fn from_compressed_with_fallback<I: SparseIndex>(
        view: CompressedView<'_, T, I>,
        fallback_diag: T,
    ) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = view.nrows();
        let mut diag = vec![T::ZERO; n];
        for (lane, slot) in diag.iter_mut().enumerate().take(n) {
            let (idx, vals) = view.lane(lane);
            if let Ok(pos) =
                idx.binary_search(&I::try_from_usize(lane).ok_or(SolveError::OutOfRange)?)
            {
                *slot = vals[pos];
            }
        }
        Self::from_diagonal_with_fallback(&diag, fallback_diag)
    }

    /// Extract diagonal entries from a square dense matrix and invert them.
    pub fn from_dense(view: MatrixView<'_, T>) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = view.nrows();
        let mut diag = Vec::with_capacity(n);
        for i in 0..n {
            diag.push(view[(i, i)]);
        }
        Self::from_diagonal(&diag)
    }

    /// Build directly from diagonal entries. Rejects zero or non-finite entries.
    pub fn from_diagonal(diag: &[T]) -> Result<Self, SolveError> {
        let mut inv_diag = Vec::with_capacity(diag.len());
        for (i, &d) in diag.iter().enumerate() {
            if !d.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if d == T::ZERO {
                return Err(SolveError::singular(i));
            }
            let inv = KernelScalar::div_fast(T::ONE, d);
            if !inv.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            inv_diag.push(inv);
        }
        Ok(Self { inv_diag })
    }

    /// Build directly from diagonal entries, substituting `fallback_diag` for zero entries.
    pub fn from_diagonal_with_fallback(diag: &[T], fallback_diag: T) -> Result<Self, SolveError> {
        if !fallback_diag.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if fallback_diag == T::ZERO {
            return Err(SolveError::InvalidOption {
                name: "fallback_diag",
                requirement: "nonzero",
            });
        }
        let inv_fallback = KernelScalar::div_fast(T::ONE, fallback_diag);
        if !inv_fallback.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        let mut inv_diag = Vec::with_capacity(diag.len());
        for &d in diag {
            if !d.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if d == T::ZERO {
                inv_diag.push(inv_fallback);
            } else {
                let inv = KernelScalar::div_fast(T::ONE, d);
                if !inv.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                inv_diag.push(inv);
            }
        }
        Ok(Self { inv_diag })
    }
}

impl<T: KernelScalar> Preconditioner<T> for JacobiPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.inv_diag.len()
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        let n = self.inv_diag.len();
        if r.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        for i in 0..n {
            if i % 1024 == 0 {
                exec.check_cancelled()?;
            }
            z[i] = KernelScalar::mul_fast(self.inv_diag[i], r[i]);
        }
        Ok(())
    }
}
