//! Borrowed transformations and matrix structure, without materializing unused entries.
use crate::Mat;
use gemmstone_core::{Conj, Diag, KernelScalar, MatrixView, Side, SolveError};
#[cfg(feature = "kernels")]
use gemmstone_core::{ConjTrans, Executor, MatrixViewMut, OpSide, Scratch, check_shape};
#[cfg(feature = "kernels")]
use gemmstone_kernels::{trsm, trsm_scratch_req};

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
    pub fn new(view: MatrixView<'a, T>, side: Side, diag: Diag) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        Ok(Self { view, side, diag })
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

    /// Solve a triangular system from the left, honoring transpose or adjoint.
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
}

/// A symmetric or Hermitian matrix represented by one triangle and a real diagonal.
#[derive(Clone, Copy, Debug)]
pub struct SelfAdjointView<'a, T> {
    view: MatrixView<'a, T>,
    side: Side,
}

impl<'a, T: KernelScalar> SelfAdjointView<'a, T> {
    /// Borrow the selected triangle. Imaginary diagonal components are ignored.
    pub fn new(view: MatrixView<'a, T>, side: Side) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        Ok(Self { view, side })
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

impl<T: KernelScalar> Mat<T> {
    /// Borrow the conjugate transpose.
    pub fn adjoint(&self) -> OpView<'_, T> {
        OpView::from(self.view()).adjoint()
    }

    /// Borrow the elementwise conjugate.
    pub fn conjugate(&self) -> OpView<'_, T> {
        OpView::from(self.view()).conjugate()
    }

    /// Borrow a square triangular operator.
    pub fn triangular(&self, side: Side, diag: Diag) -> Result<TriangularView<'_, T>, SolveError> {
        TriangularView::new(self.view(), side, diag)
    }

    /// Borrow a symmetric or Hermitian matrix stored in one triangle.
    pub fn self_adjoint(&self, side: Side) -> Result<SelfAdjointView<'_, T>, SolveError> {
        SelfAdjointView::new(self.view(), side)
    }
}
