//! Matrix products and the matrix implementation of the linear operator interface.
use crate::{Col, Mat, OpView};
use gemmstone_core::{
    Accum, ConjTrans, Executor, KernelScalar, LinOp, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, Scratch, ShapeError, SolveError, StackReq, VectorView, VectorViewMut, check_shape,
};
#[cfg(feature = "kernels")]
use gemmstone_kernels::{gemm_conj, gemm_scratch_req, gemv};

impl<T: KernelScalar> Mat<T> {
    /// Fallible matrix-matrix multiplication `self * rhs` via matrix kernels,
    /// returning [`ShapeError::ShapeMismatch`] if `self.ncols() != rhs.nrows()`.
    pub fn try_mul(&self, rhs: MatrixView<'_, T>) -> Result<Self, ShapeError> {
        Self::try_mul_views(self.view(), rhs)
    }

    /// Fallible matrix-matrix multiplication `lhs * rhs` on two strided views via matrix kernels.
    pub fn try_mul_views(
        lhs: MatrixView<'_, T>,
        rhs: MatrixView<'_, T>,
    ) -> Result<Self, ShapeError> {
        OpView::from(lhs).try_mul(rhs.into())
    }

    /// Scratch required to multiply by a matrix with `cols` columns.
    pub fn mul_scratch_req(&self, cols: usize, exec: Executor<'_>) -> StackReq {
        OpView::from(self.view()).mul_scratch_req(cols, exec)
    }

    /// Overwrite `out` with `self * rhs`. See [`OpView::try_mul_into`] for buffer requirements.
    ///
    /// ```
    /// use gemmstone_core::{Executor, MemBuffer, MemStack, SolveError};
    /// use gemmstone_matrix::{Mat, mat};
    ///
    /// # fn main() -> Result<(), SolveError> {
    /// let a = mat![[2.0_f64, 1.0], [1.0, 3.0]];
    /// let b = mat![[1.0], [2.0]];
    /// let mut out = Mat::try_zeros(a.nrows(), b.ncols())?;
    /// let exec = Executor::Seq;
    /// let mut buf = MemBuffer::new(a.mul_scratch_req(b.ncols(), exec));
    ///
    /// a.try_mul_into(b.view(), out.view_mut(), exec, MemStack::new(&mut buf).into())?;
    /// assert_eq!(out, mat![[4.0], [7.0]]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_mul_into(
        &self,
        rhs: MatrixView<'_, T>,
        out: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        OpView::from(self.view()).try_mul_into(rhs.into(), out, exec, scratch)
    }

    /// Fallible matrix-vector multiplication `self * rhs`, returning [`ShapeError::ShapeMismatch`]
    /// if `self.ncols() != rhs.len()`.
    pub fn try_mul_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, ShapeError> {
        Self::try_mul_view_vec(self.view(), rhs)
    }

    /// Fallible matrix-vector multiplication `lhs * rhs` on strided views.
    pub fn try_mul_view_vec(
        lhs: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
    ) -> Result<Col<T>, ShapeError> {
        check_shape((lhs.ncols(), 1), (rhs.len(), 1))?;
        let (m, k) = lhs.shape();
        let mut out = Col::try_zeros(m)?;

        if m == 0 || k == 0 {
            return Ok(out);
        }

        #[cfg(not(feature = "kernels"))]
        for i in 0..m {
            for j in 0..k {
                out[i] = lhs[(i, j)].mul_add(rhs[j], out[i]);
            }
        }
        #[cfg(feature = "kernels")]
        gemv(
            lhs,
            ConjTrans::NoTrans,
            rhs,
            out.view_mut(),
            Accum::Replace,
            T::ONE,
        )?;

        Ok(out)
    }
}

impl<T: KernelScalar> OpView<'_, T> {
    /// Multiply transformed operands without materializing either view.
    pub fn try_mul(self, rhs: OpView<'_, T>) -> Result<Mat<T>, ShapeError> {
        let (m, k) = self.shape();
        let n = rhs.view.ncols();
        check_shape((k, n), rhs.shape())?;

        let mut out = Mat::try_zeros(m, n)?;
        if out.view().is_empty() || k == 0 {
            return Ok(out);
        }

        // Sequential kernels can fall back to an unpacked product if the
        // optional packing buffer does not fit.
        let req = self.mul_scratch_req(n, Executor::Seq);
        let mut buf = MemBuffer::try_new(req).ok();
        let stack = MemStack::new(buf.as_deref_mut().unwrap_or_default());

        self.write_product(rhs, out.view_mut(), Executor::Seq, stack)?;

        Ok(out)
    }

    /// Scratch required for [`Self::try_mul_into`] with `cols` right-hand columns.
    /// Without the `kernels` feature the product uses no scratch space.
    pub fn mul_scratch_req(self, cols: usize, exec: Executor<'_>) -> StackReq {
        #[cfg(feature = "kernels")]
        {
            let (m, k) = self.shape();
            gemm_scratch_req::<T>(m, k, cols, exec)
        }
        #[cfg(not(feature = "kernels"))]
        {
            let _ = (cols, exec);
            StackReq::EMPTY
        }
    }

    /// Overwrite `out` with the product of two transformed views.
    ///
    /// Use [`Self::mul_scratch_req`] to size fixed scratch, or pass a growable
    /// buffer. Shape, cancellation and scratch checks run before any writes.
    pub fn try_mul_into(
        self,
        rhs: OpView<'_, T>,
        out: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let (m, k) = self.shape();
        let n = rhs.view.ncols();
        check_shape((k, n), rhs.shape())?;
        check_shape((m, n), out.shape())?;

        let stack = scratch.try_as_stack(self.mul_scratch_req(n, exec))?;
        self.write_product(rhs, out, exec, stack)?;

        Ok(())
    }

    #[cfg(feature = "kernels")]
    fn write_product(
        self,
        rhs: OpView<'_, T>,
        out: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), ShapeError> {
        gemm_conj(
            self.view,
            self.conj,
            rhs.view,
            rhs.conj,
            out,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )
    }

    #[cfg(not(feature = "kernels"))]
    fn write_product(
        self,
        rhs: OpView<'_, T>,
        mut out: MatrixViewMut<'_, T>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), ShapeError> {
        let (m, k) = self.shape();
        out.fill(T::ZERO);

        if out.is_empty() || k == 0 {
            return Ok(());
        }

        for j in 0..rhs.view.ncols() {
            for l in 0..k {
                let v = rhs.get(l, j).unwrap();
                for i in 0..m {
                    out[(i, j)] = self.get(i, l).unwrap().mul_add(v, out[(i, j)]);
                }
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar> LinOp<T> for Mat<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols()
    }

    #[inline]
    #[cfg(feature = "kernels")]
    fn apply_block_scratch_req(
        &self,
        mode: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> gemmstone_core::StackReq {
        let (m, k) = self.shape_for(mode);
        gemm_scratch_req::<T>(m, k, nrhs, exec)
    }

    #[cfg(feature = "kernels")]
    fn apply_block(
        &self,
        mode: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        // Keep the extended-range scalar path for arbitrary scaling factors.
        if x.ncols() < 2
            || alpha != T::ONE
            || !stack.can_hold(self.apply_block_scratch_req(mode, x.ncols(), exec))
        {
            return self
                .view()
                .apply_block(mode, x, y, accum, alpha, exec, stack);
        }

        let a = match mode {
            ConjTrans::NoTrans => OpView::from(self.view()),
            ConjTrans::Trans => OpView::from(self.view().transpose()),
            ConjTrans::ConjTrans => self.adjoint(),
        };
        let (m, k) = a.shape();
        for (expected, actual) in [((k, x.ncols()), x.shape()), ((m, x.ncols()), y.shape())] {
            if expected != actual {
                return Err(SolveError::DimensionMismatch { expected, actual });
            }
        }

        gemm_conj(
            a.view,
            a.conj,
            x,
            gemmstone_core::Conj::No,
            y,
            accum,
            alpha,
            exec,
            stack,
        )?;

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.view()
            .apply_trans(trans, x, y, accum, alpha, exec, stack)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.view().apply(x, y, accum, alpha, exec, stack)
    }
}
