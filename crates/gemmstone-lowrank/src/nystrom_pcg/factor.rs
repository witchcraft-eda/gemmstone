#[cfg(doc)]
use super::NystromPcg;
use super::ops::{parallel_gemv_u_conj_trans, parallel_gemv_u_notrans_update};
use super::sketch::gemm_alloc_exec;
use crate::util::gemv_conj_notrans_add;
use alloc::vec::Vec;
use gemmstone_core::{
    Accum, ConjTrans, Executor, KernelScalar, LANE_ALIGN, LinOp, MatrixView, MemStack, Scratch,
    SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_kernels::gemv;
use gemmstone_matrix::Mat;

/// Stabilized low-rank Hermitian PSD Nyström factor `K̂ = U diag(Λ̂) Uᴴ` constructed by
/// [`NystromPcg::fit`] / [`NystromPcg::fit_op`] using executor-accelerated BLAS-3 sketching and
/// CholeskyQR2 thin SVD.
#[derive(Clone, Debug)]
pub struct NystromFactor<T: KernelScalar> {
    pub(super) eigenvectors: Mat<T>,
    pub(super) eigenvalues: Vec<T::Real>,
}

impl<T: KernelScalar> NystromFactor<T> {
    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Retained strictly positive numerical rank `r`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Approximate orthonormal eigenvectors `U` (`n × r`).
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, T> {
        self.eigenvectors.view()
    }

    /// Approximate strictly positive eigenvalues `Λ̂` in descending order (`len == r`).
    #[inline]
    pub fn eigenvalues(&self) -> &[T::Real] {
        &self.eigenvalues
    }

    /// Reconstruct the dense Hermitian PSD approximation `U diag(Λ̂) Uᴴ` (`n × n`).
    pub fn reconstruct(&self) -> Mat<T> {
        let n = self.nrows();
        let r = self.rank();

        if n == 0 || r == 0 {
            return Mat::zeros(n, n);
        }

        let u_scaled = Mat::from_fn(n, r, |row, col| {
            self.eigenvectors[(row, col)].scale(self.eigenvalues[col])
        });

        gemm_alloc_exec(
            u_scaled.view(),
            ConjTrans::NoTrans,
            self.eigenvectors.view(),
            ConjTrans::ConjTrans,
            T::ONE,
            Executor::Seq,
        )
        .expect("reconstruct dimensions match")
    }
}

impl<T: KernelScalar> LinOp<T> for NystromFactor<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.eigenvectors.nrows()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        if self.rank() == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(self.rank(), LANE_ALIGN)
        }
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.nrows();

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let r = self.rank();

        if n == 0 || r == 0 || alpha == T::ZERO {
            return Ok(());
        }

        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut tmp, sub_stack) = stack.make_aligned_with::<T>(r, LANE_ALIGN, |_| T::ZERO);
        let u = self.eigenvectors.view();

        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                parallel_gemv_u_conj_trans(
                    u,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    exec,
                    sub_stack,
                )?;

                for (slot, &lam) in tmp.iter_mut().zip(&self.eigenvalues) {
                    *slot = slot.scale(lam);
                }

                parallel_gemv_u_notrans_update(
                    u,
                    VectorView::from_slice(&tmp),
                    y,
                    alpha,
                    exec,
                    sub_stack,
                )?;
            }
            ConjTrans::Trans => {
                gemv(
                    u,
                    ConjTrans::Trans,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &lam) in tmp.iter_mut().zip(&self.eigenvalues) {
                    *slot = slot.scale(lam);
                }

                gemv_conj_notrans_add(u, VectorView::from_slice(&tmp), y, alpha)?;
            }
        }

        Ok(())
    }
}
