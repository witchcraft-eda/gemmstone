//! Borrowed transformations and matrix structure, without materializing unused entries.
use crate::Mat;
use gemmstone_core::product::{add_entry, finish_row};
use gemmstone_core::{
    Accum, Conj, ConjTrans, Diag, Executor, KernelScalar, LinOp, MatrixView, MemStack,
    ProductAccumulator, Side, SolveError, VectorView, VectorViewMut,
};
#[cfg(feature = "kernels")]
use gemmstone_core::{Elementary, Float, MatrixViewMut, OpSide, Scratch, StackReq, check_shape};
#[cfg(feature = "kernels")]
use gemmstone_kernels::{gemm_conj, gemm_scratch_req, trsm, trsm_scratch_req};

/// A strided view with a lazy conjugation flag. Transposition swaps the strides.
#[derive(Clone, Copy, Debug)]
pub struct OpView<'a, T> {
    pub(crate) view: MatrixView<'a, T>,
    pub(crate) conj: Conj,
}

impl<'a, T: KernelScalar> From<MatrixView<'a, T>> for OpView<'a, T> {
    fn from(view: MatrixView<'a, T>) -> Self {
        Self {
            view,
            conj: Conj::No,
        }
    }
}

impl<'a, T: KernelScalar> OpView<'a, T> {
    /// Dimensions after transformation.
    pub fn shape(self) -> (usize, usize) {
        self.view.shape()
    }

    /// Transpose without copying.
    pub fn transpose(self) -> Self {
        Self {
            view: self.view.transpose(),
            ..self
        }
    }

    /// Toggle elementwise conjugation.
    pub fn conjugate(self) -> Self {
        Self {
            conj: if self.conj == Conj::Yes {
                Conj::No
            } else {
                Conj::Yes
            },
            ..self
        }
    }

    /// Conjugate transpose without copying.
    pub fn adjoint(self) -> Self {
        self.transpose().conjugate()
    }

    /// Read one logical entry by value.
    pub fn get(self, r: usize, c: usize) -> Option<T> {
        self.view
            .get(r, c)
            .map(|&x| if self.conj == Conj::Yes { x.conj() } else { x })
    }

    /// Materialize only when owned storage is needed.
    pub fn to_owned(self) -> Mat<T> {
        Mat::from_fn(self.view.nrows(), self.view.ncols(), |r, c| {
            self.get(r, c).unwrap()
        })
    }
}

impl<T: KernelScalar> LinOp<T> for OpView<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.view.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.view.ncols()
    }

    #[inline]
    #[cfg(feature = "kernels")]
    fn apply_block_scratch_req(
        &self,
        mode: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        if nrhs < 2 {
            return StackReq::EMPTY;
        }

        let (m, k) = self.shape_for(mode);
        gemm_scratch_req::<T>(m, k, nrhs, exec)
    }

    #[cfg(feature = "kernels")]
    fn apply_block(
        &self,
        mode: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let eff = match mode {
            ConjTrans::NoTrans => *self,
            ConjTrans::Trans => self.transpose(),
            ConjTrans::ConjTrans => self.adjoint(),
        };
        let (m, k) = eff.shape();

        for (expected, actual) in [((k, x.ncols()), x.shape()), ((m, x.ncols()), y.shape())] {
            if expected != actual {
                return Err(SolveError::DimensionMismatch { expected, actual });
            }
        }

        if x.ncols() == 0 {
            return Ok(());
        }

        if x.ncols() == 1 {
            return self.apply_trans(
                mode,
                x.column(0)?,
                y.into_column(0)?,
                accum,
                alpha,
                exec,
                stack,
            );
        }

        let req = self.apply_block_scratch_req(mode, x.ncols(), exec);
        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(req)?;

        let alpha_abs = alpha.abs();
        let lo = T::Real::MIN_POSITIVE.sqrt() * T::Real::from_f64(1e4);
        let hi = T::Real::MAX.sqrt() * T::Real::from_f64(1e-4);
        let alpha_safe =
            alpha.is_finite() && (alpha == T::ZERO || (alpha_abs >= lo && alpha_abs <= hi));

        if !alpha_safe {
            for col in 0..x.ncols() {
                exec.check_cancelled()?;
                self.apply_trans(
                    mode,
                    x.column(col)?,
                    y.reborrow().into_column(col)?,
                    accum,
                    alpha,
                    exec,
                    stack,
                )?;
            }

            return Ok(());
        }

        gemm_conj(
            eff.view,
            eff.conj,
            x,
            Conj::No,
            y,
            accum,
            alpha,
            exec,
            stack,
        )?;
        Ok(())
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
        if self.conj == Conj::No {
            return self
                .view
                .apply_trans(trans, x, y, accum, alpha, exec, scratch);
        }
        // Combining `self.conj == Conj::Yes` with `trans`:
        // - `NoTrans`: `conj(A) * x`
        // - `Trans`: `A^H * x` (delegate directly to `ConjTrans`!)
        // - `ConjTrans`: `A^T * x` (delegate directly to `Trans`!)
        match trans {
            ConjTrans::Trans => {
                self.view
                    .apply_trans(ConjTrans::ConjTrans, x, y, accum, alpha, exec, scratch)
            }
            ConjTrans::ConjTrans => {
                self.view
                    .apply_trans(ConjTrans::Trans, x, y, accum, alpha, exec, scratch)
            }
            ConjTrans::NoTrans => {
                exec.check_cancelled()?;
                let (m, k) = self.shape();
                if x.len() != k || y.len() != m {
                    return Err(SolveError::DimensionMismatch {
                        expected: (m, k),
                        actual: (y.len(), x.len()),
                    });
                }
                if !alpha.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                if alpha == T::ZERO || k == 0 {
                    if accum == Accum::Replace {
                        y.fill(T::ZERO);
                    }
                    return Ok(());
                }
                for i in 0..m {
                    let mut sum = ProductAccumulator::<T>::new();
                    for j in 0..k {
                        let a = self.view[(i, j)].conj();
                        let xv = x[j];
                        if !a.is_finite() || !xv.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        add_entry(&mut sum, alpha, a, xv);
                    }
                    let scaled = finish_row(sum, alpha);
                    let out = match accum {
                        Accum::Replace => scaled,
                        Accum::Add => {
                            let yv = y[i];
                            if !yv.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            yv + scaled
                        }
                    };
                    if !out.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    y[i] = out;
                }
                Ok(())
            }
        }
    }
}

fn stored(side: Side, r: usize, c: usize) -> bool {
    match side {
        Side::Lower => r >= c,
        Side::Upper => r <= c,
    }
}

/// A square triangular operator. Unit diagonals and the unused half are never read.
#[derive(Clone, Copy, Debug)]
pub struct TriangularView<'a, T> {
    view: MatrixView<'a, T>,
    side: Side,
    diag: Diag,
}

impl<'a, T: KernelScalar> TriangularView<'a, T> {
    /// Validate dimensions once and select the stored triangle.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `view.nrows() != view.ncols()`.
    pub fn new(view: MatrixView<'a, T>, side: Side, diag: Diag) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        Ok(Self { view, side, diag })
    }

    /// Order `n` of the square triangular matrix.
    #[inline]
    pub fn nrows(self) -> usize {
        self.view.nrows()
    }

    /// Stored triangle side.
    #[inline]
    pub fn side(self) -> Side {
        self.side
    }

    /// Diagonal convention (`Unit` or `NonUnit`).
    #[inline]
    pub fn diag(self) -> Diag {
        self.diag
    }

    /// Read an entry including the implicit triangle and diagonal.
    pub fn get(self, r: usize, c: usize) -> Option<T> {
        if r >= self.view.nrows() || c >= self.view.ncols() {
            return None;
        }
        if r == c && self.diag == Diag::Unit {
            return Some(T::ONE);
        }
        Some(if stored(self.side, r, c) {
            self.view[(r, c)]
        } else {
            T::ZERO
        })
    }

    /// Solve `op(T) * X = B` from the left in place, honoring transpose or adjoint.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::InsufficientScratch`] if `scratch` cannot satisfy the solve requirement,
    /// [`SolveError::NonFinite`] if `rhs` or the referenced triangle contains a non-finite entry,
    /// [`SolveError::Numeric`] (with `NumericError::Singular`) if `self.diag() == Diag::NonUnit`
    /// and a diagonal entry is zero, or [`SolveError::OutOfRange`] if substitution overflows or
    /// loses precision.
    #[cfg(feature = "kernels")]
    pub fn solve_in_place(
        self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        check_shape((self.view.nrows(), rhs.ncols()), rhs.shape())?;
        let stack = scratch.try_as_stack(trsm_scratch_req::<T>(
            OpSide::Left,
            rhs.nrows(),
            rhs.ncols(),
            exec,
        ))?;
        trsm(
            OpSide::Left,
            self.side,
            self.diag,
            mode,
            self.view,
            rhs,
            exec,
            stack,
        )
    }

    /// Solve `X * op(T) = B` from the right in place, honoring transpose or adjoint.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs.ncols() != self.nrows()`,
    /// [`SolveError::InsufficientScratch`] if `scratch` cannot satisfy the solve requirement,
    /// [`SolveError::NonFinite`] if `rhs` or the referenced triangle contains a non-finite entry,
    /// [`SolveError::Numeric`] (with `NumericError::Singular`) if `self.diag() == Diag::NonUnit`
    /// and a diagonal entry is zero, or [`SolveError::OutOfRange`] if substitution overflows or
    /// loses precision.
    #[cfg(feature = "kernels")]
    pub fn solve_right_in_place(
        self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        check_shape((rhs.nrows(), self.view.nrows()), rhs.shape())?;
        let stack = scratch.try_as_stack(trsm_scratch_req::<T>(
            OpSide::Right,
            rhs.nrows(),
            rhs.ncols(),
            exec,
        ))?;
        trsm(
            OpSide::Right,
            self.side,
            self.diag,
            mode,
            self.view,
            rhs,
            exec,
            stack,
        )
    }
}

impl<T: KernelScalar> LinOp<T> for TriangularView<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.view.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.view.ncols()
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
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.view.nrows();
        if x.len() != n || y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (y.len(), x.len()),
            });
        }
        if !alpha.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if alpha == T::ZERO || n == 0 {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }
            return Ok(());
        }
        let effective_lower = match (self.side, trans) {
            (Side::Lower, ConjTrans::NoTrans) => true,
            (Side::Upper, ConjTrans::NoTrans) => false,
            (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans) => false,
            (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans) => true,
        };
        let conj = trans == ConjTrans::ConjTrans;
        for i in 0..n {
            let mut sum = ProductAccumulator::<T>::new();
            let (col_start, col_end) = if effective_lower { (0, i + 1) } else { (i, n) };
            for j in col_start..col_end {
                let xv = x[j];
                if !xv.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let a = if i == j && self.diag == Diag::Unit {
                    T::ONE
                } else {
                    let raw = match trans {
                        ConjTrans::NoTrans => self.view[(i, j)],
                        ConjTrans::Trans | ConjTrans::ConjTrans => self.view[(j, i)],
                    };
                    if !raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    if conj { raw.conj() } else { raw }
                };
                add_entry(&mut sum, alpha, a, xv);
            }
            let scaled = finish_row(sum, alpha);
            let out = match accum {
                Accum::Replace => scaled,
                Accum::Add => {
                    let yv = y[i];
                    if !yv.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    yv + scaled
                }
            };
            if !out.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            y[i] = out;
        }
        Ok(())
    }
}

/// A symmetric or Hermitian matrix represented by one triangle and a real diagonal.
#[derive(Clone, Copy, Debug)]
pub struct SelfAdjointView<'a, T> {
    view: MatrixView<'a, T>,
    side: Side,
}

impl<'a, T: KernelScalar> SelfAdjointView<'a, T> {
    /// Borrow the selected triangle. Imaginary diagonal components are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `view.nrows() != view.ncols()`.
    pub fn new(view: MatrixView<'a, T>, side: Side) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        Ok(Self { view, side })
    }

    /// Order `n` of the square symmetric/Hermitian matrix.
    #[inline]
    pub fn nrows(self) -> usize {
        self.view.nrows()
    }

    /// Stored triangle side.
    #[inline]
    pub fn side(self) -> Side {
        self.side
    }

    /// Reflect the stored triangle and conjugate reflected entries.
    pub fn get(self, r: usize, c: usize) -> Option<T> {
        if r == c {
            return self.view.get(r, c).map(|v| T::from_real(v.real()));
        }
        if stored(self.side, r, c) {
            self.view.get(r, c).copied()
        } else {
            self.view.get(c, r).map(|v| v.conj())
        }
    }

    /// Materialize the full matrix.
    pub fn to_owned(self) -> Mat<T> {
        Mat::from_fn(self.view.nrows(), self.view.ncols(), |r, c| {
            self.get(r, c).unwrap()
        })
    }
}

impl<T: KernelScalar> LinOp<T> for SelfAdjointView<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.view.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.view.ncols()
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
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.view.nrows();
        if x.len() != n || y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (y.len(), x.len()),
            });
        }
        if !alpha.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if alpha == T::ZERO || n == 0 {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }
            return Ok(());
        }
        // A is Hermitian (A == A^H), so Trans computes conj(A) * x while NoTrans/ConjTrans compute A * x.
        let conjugate_result = trans == ConjTrans::Trans;
        for i in 0..n {
            let mut sum = ProductAccumulator::<T>::new();
            for j in 0..n {
                let xv = x[j];
                if !xv.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let raw = self.get(i, j).unwrap();
                if !raw.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let a = if conjugate_result { raw.conj() } else { raw };
                add_entry(&mut sum, alpha, a, xv);
            }
            let scaled = finish_row(sum, alpha);
            let out = match accum {
                Accum::Replace => scaled,
                Accum::Add => {
                    let yv = y[i];
                    if !yv.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    yv + scaled
                }
            };
            if !out.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            y[i] = out;
        }
        Ok(())
    }
}

impl<T: KernelScalar> Mat<T> {
    /// Borrow the transpose without copying.
    pub fn transpose_view(&self) -> OpView<'_, T> {
        OpView::from(self.view().transpose())
    }

    /// Borrow the conjugate transpose.
    pub fn adjoint(&self) -> OpView<'_, T> {
        OpView::from(self.view()).adjoint()
    }

    /// Borrow the elementwise conjugate.
    pub fn conjugate(&self) -> OpView<'_, T> {
        OpView::from(self.view()).conjugate()
    }

    /// Borrow a square triangular operator.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `self.nrows() != self.ncols()`.
    pub fn triangular(&self, side: Side, diag: Diag) -> Result<TriangularView<'_, T>, SolveError> {
        TriangularView::new(self.view(), side, diag)
    }

    /// Borrow a symmetric or Hermitian matrix stored in one triangle.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `self.nrows() != self.ncols()`.
    pub fn self_adjoint(&self, side: Side) -> Result<SelfAdjointView<'_, T>, SolveError> {
        SelfAdjointView::new(self.view(), side)
    }
}
