//! Closure adapters and zero-allocation combinators for [`LinOp`] and [`Preconditioner`].
#![forbid(unsafe_code)]

use core::fmt;
use core::marker::PhantomData;

use crate::error::{Accum, SolveError};
use crate::op::{LinOp, Preconditioner};
use crate::{
    Arithmetic, ConjTrans, Executor, KernelScalar, LANE_ALIGN, MemStack, Scratch, StackReq,
    VectorView, VectorViewMut,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClosureSymmetry {
    None,
    Symmetric,
    Hermitian,
}

#[inline]
fn validate_vec_dims(
    expected_in: usize,
    expected_out: usize,
    x_len: usize,
    y_len: usize,
) -> Result<(), SolveError> {
    if x_len != expected_in {
        return Err(SolveError::DimensionMismatch {
            expected: (expected_in, 1),
            actual: (x_len, 1),
        });
    }

    if y_len != expected_out {
        return Err(SolveError::DimensionMismatch {
            expected: (expected_out, 1),
            actual: (y_len, 1),
        });
    }

    Ok(())
}

fn apply_closure_with_accum<T: KernelScalar>(
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    scratch: &mut MemStack,
    f: &impl Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let out_rows = y.len();

    if out_rows == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }
        return Ok(());
    }

    if accum == Accum::Replace && alpha == T::ONE {
        return f(x, y);
    }

    let req = StackReq::new_aligned::<T>(out_rows, LANE_ALIGN);
    let mut fixed = Scratch::Fixed(scratch);
    let stack = fixed.try_as_stack(req)?;
    let (mut tmp_slice, _) = stack.make_aligned_with::<T>(out_rows, LANE_ALIGN, |_| T::ZERO);

    f(x, VectorViewMut::from_slice(&mut tmp_slice))?;

    if accum == Accum::Replace {
        for (dst, &val) in y.iter_mut().zip(tmp_slice.iter()) {
            *dst = KernelScalar::mul_fast(alpha, val);
        }
    } else if alpha == T::ONE {
        for (dst, &val) in y.iter_mut().zip(tmp_slice.iter()) {
            *dst += val;
        }
    } else {
        for (dst, &val) in y.iter_mut().zip(tmp_slice.iter()) {
            *dst = Arithmetic::mul_add(alpha, val, *dst);
        }
    }

    Ok(())
}

/// Closure-backed [`LinOp`] that writes `A * x` into `y`.
///
/// For `Accum::Replace` with `alpha == 1`, the closure writes directly into `y` with zero scratch.
/// Other accumulation modes or scales automatically buffer through `MemStack`.
pub struct FnLinOp<T: KernelScalar, F> {
    nrows: usize,
    ncols: usize,
    symmetry: ClosureSymmetry,
    f: F,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, F> fmt::Debug for FnLinOp<T, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnLinOp")
            .field("nrows", &self.nrows)
            .field("ncols", &self.ncols)
            .field("symmetry", &self.symmetry)
            .finish()
    }
}

impl<T: KernelScalar, F> FnLinOp<T, F>
where
    F: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
{
    /// Construct a general `nrows × ncols` closure-backed operator (`NoTrans` only).
    #[inline]
    pub fn new(nrows: usize, ncols: usize, f: F) -> Self {
        Self {
            nrows,
            ncols,
            symmetry: ClosureSymmetry::None,
            f,
            _marker: PhantomData,
        }
    }

    /// Construct a square `n × n` closure-backed operator (`NoTrans` only).
    #[inline]
    pub fn square(n: usize, f: F) -> Self {
        Self::new(n, n, f)
    }

    /// Construct a symmetric (`Aᵀ = A`) `n × n` closure-backed operator.
    #[inline]
    pub fn symmetric(n: usize, f: F) -> Self {
        Self {
            nrows: n,
            ncols: n,
            symmetry: ClosureSymmetry::Symmetric,
            f,
            _marker: PhantomData,
        }
    }

    /// Construct a Hermitian (`Aᴴ = A`) `n × n` closure-backed operator.
    #[inline]
    pub fn hermitian(n: usize, f: F) -> Self {
        Self {
            nrows: n,
            ncols: n,
            symmetry: ClosureSymmetry::Hermitian,
            f,
            _marker: PhantomData,
        }
    }

    /// Pair this forward action (`A * x`) with an explicit adjoint action (`Aᴴ * x`).
    #[inline]
    pub fn with_adjoint<Ft>(self, adjoint: Ft) -> FnAdjointLinOp<T, F, Ft>
    where
        Ft: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
    {
        FnAdjointLinOp::new(self.nrows, self.ncols, self.f, adjoint)
    }
}

impl<T: KernelScalar, F> LinOp<T> for FnLinOp<T, F>
where
    F: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
{
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::new_aligned::<T>(self.nrows, LANE_ALIGN)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        _nrhs: usize,
        _exec: Executor<'_>,
    ) -> StackReq {
        let (out_rows, _) = self.shape_for(trans);
        StackReq::new_aligned::<T>(out_rows, LANE_ALIGN)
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
        validate_vec_dims(self.ncols, self.nrows, x.len(), y.len())?;
        apply_closure_with_accum(x, y, accum, alpha, exec, scratch, &self.f)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        match (trans, self.symmetry) {
            (ConjTrans::NoTrans, _) => self.apply(x, y, accum, alpha, exec, scratch),
            (ConjTrans::Trans, ClosureSymmetry::Symmetric)
            | (ConjTrans::ConjTrans, ClosureSymmetry::Hermitian) => {
                self.apply(x, y, accum, alpha, exec, scratch)
            }
            (ConjTrans::Trans, ClosureSymmetry::Hermitian)
            | (ConjTrans::ConjTrans, ClosureSymmetry::Symmetric)
                if T::IS_REAL =>
            {
                self.apply(x, y, accum, alpha, exec, scratch)
            }
            _ => Err(SolveError::UnsupportedOperation),
        }
    }
}

/// Closure-backed rectangular or square [`LinOp`] providing both forward (`A * x`) and adjoint
/// (`Aᴴ * x`) actions.
///
/// For real scalars, `ConjTrans::Trans` and `ConjTrans::ConjTrans` both invoke the adjoint closure.
pub struct FnAdjointLinOp<T: KernelScalar, F, Ft> {
    nrows: usize,
    ncols: usize,
    forward: F,
    adjoint: Ft,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, F, Ft> fmt::Debug for FnAdjointLinOp<T, F, Ft> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnAdjointLinOp")
            .field("nrows", &self.nrows)
            .field("ncols", &self.ncols)
            .finish()
    }
}

impl<T: KernelScalar, F, Ft> FnAdjointLinOp<T, F, Ft>
where
    F: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
    Ft: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
{
    /// Construct an `nrows × ncols` operator from forward (`A * x`) and adjoint (`Aᴴ * x`) closures.
    #[inline]
    pub fn new(nrows: usize, ncols: usize, forward: F, adjoint: Ft) -> Self {
        Self {
            nrows,
            ncols,
            forward,
            adjoint,
            _marker: PhantomData,
        }
    }
}

impl<T: KernelScalar, F, Ft> LinOp<T> for FnAdjointLinOp<T, F, Ft>
where
    F: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
    Ft: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
{
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::new_aligned::<T>(self.nrows.max(self.ncols), LANE_ALIGN)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        _nrhs: usize,
        _exec: Executor<'_>,
    ) -> StackReq {
        let (out_rows, _) = self.shape_for(trans);
        StackReq::new_aligned::<T>(out_rows, LANE_ALIGN)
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
        validate_vec_dims(self.ncols, self.nrows, x.len(), y.len())?;
        apply_closure_with_accum(x, y, accum, alpha, exec, scratch, &self.forward)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        match trans {
            ConjTrans::NoTrans => self.apply(x, y, accum, alpha, exec, scratch),
            ConjTrans::ConjTrans => {
                validate_vec_dims(self.nrows, self.ncols, x.len(), y.len())?;
                apply_closure_with_accum(x, y, accum, alpha, exec, scratch, &self.adjoint)
            }
            ConjTrans::Trans if T::IS_REAL => {
                validate_vec_dims(self.nrows, self.ncols, x.len(), y.len())?;
                apply_closure_with_accum(x, y, accum, alpha, exec, scratch, &self.adjoint)
            }
            ConjTrans::Trans => Err(SolveError::UnsupportedOperation),
        }
    }
}

/// Closure-backed [`Preconditioner`] writing `M⁻¹ r` into `z`.
pub struct FnPreconditioner<T: KernelScalar, F> {
    dim: usize,
    symmetry: ClosureSymmetry,
    f: F,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, F> fmt::Debug for FnPreconditioner<T, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnPreconditioner")
            .field("dim", &self.dim)
            .field("symmetry", &self.symmetry)
            .finish()
    }
}

impl<T: KernelScalar, F> FnPreconditioner<T, F>
where
    F: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
{
    /// Construct a general `dim × dim` closure-backed preconditioner (`NoTrans` only).
    #[inline]
    pub fn new(dim: usize, f: F) -> Self {
        Self {
            dim,
            symmetry: ClosureSymmetry::None,
            f,
            _marker: PhantomData,
        }
    }

    /// Construct a symmetric (`Mᵀ = M`) `dim × dim` closure-backed preconditioner.
    #[inline]
    pub fn symmetric(dim: usize, f: F) -> Self {
        Self {
            dim,
            symmetry: ClosureSymmetry::Symmetric,
            f,
            _marker: PhantomData,
        }
    }

    /// Construct a Hermitian (`Mᴴ = M`) `dim × dim` closure-backed preconditioner.
    #[inline]
    pub fn hermitian(dim: usize, f: F) -> Self {
        Self {
            dim,
            symmetry: ClosureSymmetry::Hermitian,
            f,
            _marker: PhantomData,
        }
    }
}

impl<T: KernelScalar, F> Preconditioner<T> for FnPreconditioner<T, F>
where
    F: Fn(VectorView<'_, T>, VectorViewMut<'_, T>) -> Result<(), SolveError>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        validate_vec_dims(self.dim, self.dim, r.len(), z.len())?;
        (self.f)(r, z)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        match (trans, self.symmetry) {
            (ConjTrans::NoTrans, _) => self.apply(r, z, exec, scratch),
            (ConjTrans::Trans, ClosureSymmetry::Symmetric)
            | (ConjTrans::ConjTrans, ClosureSymmetry::Hermitian) => self.apply(r, z, exec, scratch),
            (ConjTrans::Trans, ClosureSymmetry::Hermitian)
            | (ConjTrans::ConjTrans, ClosureSymmetry::Symmetric)
                if T::IS_REAL =>
            {
                self.apply(r, z, exec, scratch)
            }
            _ => Err(SolveError::UnsupportedOperation),
        }
    }
}

/// Scalar-scaled linear operator `scale * A`.
#[derive(Clone, Copy, Debug)]
pub struct ScaledOp<T: KernelScalar, A> {
    scale: T,
    op: A,
}

impl<T: KernelScalar, A> ScaledOp<T, A> {
    /// Wrap `op` as `scale * op`.
    #[inline]
    pub const fn new(scale: T, op: A) -> Self {
        Self { scale, op }
    }

    /// Scalar multiplier applied to the inner operator.
    #[inline]
    pub const fn scale(&self) -> T {
        self.scale
    }

    /// Borrow the underlying operator.
    #[inline]
    pub const fn inner(&self) -> &A {
        &self.op
    }
}

impl<T: KernelScalar, A: LinOp<T>> LinOp<T> for ScaledOp<T, A> {
    #[inline]
    fn nrows(&self) -> usize {
        self.op.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.op.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.op.apply_scratch_req(exec)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.op.apply_block_scratch_req(trans, nrhs, exec)
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.op.apply(
            x,
            y,
            accum,
            KernelScalar::mul_fast(alpha, self.scale),
            exec,
            scratch,
        )
    }

    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        let eff_scale = match trans {
            ConjTrans::ConjTrans => self.scale.conj(),
            ConjTrans::NoTrans | ConjTrans::Trans => self.scale,
        };
        self.op.apply_trans(
            trans,
            x,
            y,
            accum,
            KernelScalar::mul_fast(alpha, eff_scale),
            exec,
            scratch,
        )
    }
}

/// Square diagonally shifted linear operator `A + shift * I`.
#[derive(Clone, Copy, Debug)]
pub struct ShiftedOp<T: KernelScalar, A> {
    op: A,
    shift: T,
}

impl<T: KernelScalar, A: LinOp<T>> ShiftedOp<T, A> {
    /// Construct `op + shift * I`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `op.nrows() != op.ncols()`.
    #[inline]
    pub fn try_new(op: A, shift: T) -> Result<Self, SolveError> {
        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        Ok(Self { op, shift })
    }

    /// Construct `op - sigma * I` (shift-invert convention).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `op.nrows() != op.ncols()`.
    #[inline]
    pub fn try_sub_shift(op: A, sigma: T) -> Result<Self, SolveError> {
        Self::try_new(op, -sigma)
    }

    /// Shift scalar `s` in `A + s * I`.
    #[inline]
    pub const fn shift(&self) -> T {
        self.shift
    }

    /// Borrow the underlying operator.
    #[inline]
    pub const fn inner(&self) -> &A {
        &self.op
    }
}

impl<T: KernelScalar, A: LinOp<T>> LinOp<T> for ShiftedOp<T, A> {
    #[inline]
    fn nrows(&self) -> usize {
        self.op.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.op.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.op.apply_scratch_req(exec)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.op.apply_block_scratch_req(trans, nrhs, exec)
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
        let n = self.op.nrows();
        validate_vec_dims(n, n, x.len(), y.len())?;

        self.op
            .apply_trans(trans, x, y.reborrow(), accum, alpha, exec, scratch)?;

        let eff_shift = match trans {
            ConjTrans::ConjTrans => self.shift.conj(),
            ConjTrans::NoTrans | ConjTrans::Trans => self.shift,
        };
        let coeff = KernelScalar::mul_fast(alpha, eff_shift);
        if coeff != T::ZERO {
            for (dst, &src) in y.iter_mut().zip(x.iter()) {
                *dst = Arithmetic::mul_add(coeff, src, *dst);
            }
        }

        Ok(())
    }
}

/// Linear combination of two compatible operators: `A + beta * B`.
#[derive(Clone, Copy, Debug)]
pub struct SumOp<T: KernelScalar, A, B> {
    left: A,
    right: B,
    beta: T,
}

impl<T: KernelScalar, A: LinOp<T>, B: LinOp<T>> SumOp<T, A, B> {
    /// Construct `left + right`, validating identical dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `left` and `right` have different shapes.
    #[inline]
    pub fn try_new(left: A, right: B) -> Result<Self, SolveError> {
        Self::try_weighted(left, T::ONE, right)
    }

    /// Construct `left - right`, validating identical dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `left` and `right` have different shapes.
    #[inline]
    pub fn try_sub(left: A, right: B) -> Result<Self, SolveError> {
        Self::try_weighted(left, -T::ONE, right)
    }

    /// Construct `left + beta * right`, validating identical dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `left` and `right` have different shapes.
    #[inline]
    pub fn try_weighted(left: A, beta: T, right: B) -> Result<Self, SolveError> {
        if left.nrows() != right.nrows() || left.ncols() != right.ncols() {
            return Err(SolveError::DimensionMismatch {
                expected: (left.nrows(), left.ncols()),
                actual: (right.nrows(), right.ncols()),
            });
        }

        Ok(Self { left, right, beta })
    }
}

impl<T: KernelScalar, A: LinOp<T>, B: LinOp<T>> LinOp<T> for SumOp<T, A, B> {
    #[inline]
    fn nrows(&self) -> usize {
        self.left.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.left.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.left
            .apply_scratch_req(exec)
            .or(self.right.apply_scratch_req(exec))
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.left
            .apply_block_scratch_req(trans, nrhs, exec)
            .or(self.right.apply_block_scratch_req(trans, nrhs, exec))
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
        self.left
            .apply_trans(trans, x, y.reborrow(), accum, alpha, exec, scratch)?;

        let eff_beta = match trans {
            ConjTrans::ConjTrans => self.beta.conj(),
            ConjTrans::NoTrans | ConjTrans::Trans => self.beta,
        };
        let coeff = KernelScalar::mul_fast(alpha, eff_beta);
        if coeff != T::ZERO {
            self.right
                .apply_trans(trans, x, y, Accum::Add, coeff, exec, scratch)?;
        }

        Ok(())
    }
}

/// Composed linear operator `outer * inner`, applying `inner` first then `outer`.
#[derive(Clone, Copy, Debug)]
pub struct ComposedOp<T: KernelScalar, A, B> {
    outer: A,
    inner: B,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, A: LinOp<T>, B: LinOp<T>> ComposedOp<T, A, B> {
    /// Construct `outer * inner`, validating `outer.ncols() == inner.nrows()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `outer.ncols() != inner.nrows()`.
    #[inline]
    pub fn try_new(outer: A, inner: B) -> Result<Self, SolveError> {
        if outer.ncols() != inner.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (outer.ncols(), inner.ncols()),
                actual: (inner.nrows(), inner.ncols()),
            });
        }

        Ok(Self {
            outer,
            inner,
            _marker: PhantomData,
        })
    }
}

impl<T: KernelScalar, A: LinOp<T>, B: LinOp<T>> LinOp<T> for ComposedOp<T, A, B> {
    #[inline]
    fn nrows(&self) -> usize {
        self.outer.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let mid = self.inner.nrows();
        let inner_req = self
            .outer
            .apply_scratch_req(exec)
            .or(self.inner.apply_scratch_req(exec));
        StackReq::new_aligned::<T>(mid, LANE_ALIGN).and(inner_req)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        _nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let mid = self.inner.nrows();
        let inner_req = self
            .outer
            .apply_block_scratch_req(trans, 1, exec)
            .or(self.inner.apply_block_scratch_req(trans, 1, exec));
        StackReq::new_aligned::<T>(mid, LANE_ALIGN).and(inner_req)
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
        let (out_rows, in_cols) = self.shape_for(trans);
        validate_vec_dims(in_cols, out_rows, x.len(), y.len())?;

        if out_rows == 0 || alpha == T::ZERO {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }
            return Ok(());
        }

        let mid = self.inner.nrows();
        let req = StackReq::new_aligned::<T>(mid, LANE_ALIGN);
        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(req)?;
        let (mut tmp_slice, rest) = stack.make_aligned_with::<T>(mid, LANE_ALIGN, |_| T::ZERO);

        match trans {
            ConjTrans::NoTrans => {
                self.inner.apply(
                    x,
                    VectorViewMut::from_slice(&mut tmp_slice),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    rest,
                )?;
                self.outer.apply(
                    VectorView::from_slice(&tmp_slice),
                    y,
                    accum,
                    alpha,
                    exec,
                    rest,
                )
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                self.outer.apply_trans(
                    trans,
                    x,
                    VectorViewMut::from_slice(&mut tmp_slice),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    rest,
                )?;
                self.inner.apply_trans(
                    trans,
                    VectorView::from_slice(&tmp_slice),
                    y,
                    accum,
                    alpha,
                    exec,
                    rest,
                )
            }
        }
    }
}

/// Transposed (`Aᵀ`) or conjugate-transposed (`Aᴴ`) view over a [`LinOp`].
#[derive(Clone, Copy, Debug)]
pub struct TransposeOp<A> {
    op: A,
    mode: ConjTrans,
}

impl<A> TransposeOp<A> {
    /// Wrap `op` as `opᵀ`.
    #[inline]
    pub const fn trans(op: A) -> Self {
        Self {
            op,
            mode: ConjTrans::Trans,
        }
    }

    /// Wrap `op` as `opᴴ`.
    #[inline]
    pub const fn adjoint(op: A) -> Self {
        Self {
            op,
            mode: ConjTrans::ConjTrans,
        }
    }

    /// Borrow the underlying operator.
    #[inline]
    pub const fn inner(&self) -> &A {
        &self.op
    }
}

fn compose_conj_trans<T: KernelScalar>(
    outer: ConjTrans,
    inner: ConjTrans,
) -> Result<ConjTrans, SolveError> {
    match (outer, inner) {
        (ConjTrans::NoTrans, x) | (x, ConjTrans::NoTrans) => Ok(x),
        (ConjTrans::Trans, ConjTrans::Trans) | (ConjTrans::ConjTrans, ConjTrans::ConjTrans) => {
            Ok(ConjTrans::NoTrans)
        }
        (ConjTrans::Trans, ConjTrans::ConjTrans) | (ConjTrans::ConjTrans, ConjTrans::Trans) => {
            if T::IS_REAL {
                Ok(ConjTrans::NoTrans)
            } else {
                Err(SolveError::UnsupportedOperation)
            }
        }
    }
}

impl<T: KernelScalar, A: LinOp<T>> LinOp<T> for TransposeOp<A> {
    #[inline]
    fn nrows(&self) -> usize {
        self.op.shape_for(self.mode).0
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.op.shape_for(self.mode).1
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.op.apply_block_scratch_req(self.mode, 1, exec)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        match compose_conj_trans::<T>(trans, self.mode) {
            Ok(eff) => self.op.apply_block_scratch_req(eff, nrhs, exec),
            Err(_) => StackReq::EMPTY,
        }
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.op
            .apply_trans(self.mode, x, y, accum, alpha, exec, scratch)
    }

    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        let eff = compose_conj_trans::<T>(trans, self.mode)?;
        self.op.apply_trans(eff, x, y, accum, alpha, exec, scratch)
    }
}

/// 2×2 block linear operator `[[A, B], [C, D]]`, useful for KKT / saddle-point / augmented systems.
#[derive(Clone, Copy, Debug)]
pub struct Block2x2Op<T: KernelScalar, A, B, C, D> {
    a: A,
    b: B,
    c: C,
    d: D,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, A: LinOp<T>, B: LinOp<T>, C: LinOp<T>, D: LinOp<T>>
    Block2x2Op<T, A, B, C, D>
{
    /// Construct `[[a, b], [c, d]]`, validating matching row and column partition sizes.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if block row counts (`a.nrows() != b.nrows()` or
    /// `c.nrows() != d.nrows()`) or column counts (`a.ncols() != c.ncols()` or
    /// `b.ncols() != d.ncols()`) disagree.
    pub fn try_new(a: A, b: B, c: C, d: D) -> Result<Self, SolveError> {
        if a.nrows() != b.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (a.nrows(), b.ncols()),
                actual: (b.nrows(), b.ncols()),
            });
        }
        if c.nrows() != d.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (c.nrows(), d.ncols()),
                actual: (d.nrows(), d.ncols()),
            });
        }
        if a.ncols() != c.ncols() {
            return Err(SolveError::DimensionMismatch {
                expected: (c.nrows(), a.ncols()),
                actual: (c.nrows(), c.ncols()),
            });
        }
        if b.ncols() != d.ncols() {
            return Err(SolveError::DimensionMismatch {
                expected: (d.nrows(), b.ncols()),
                actual: (d.nrows(), d.ncols()),
            });
        }

        Ok(Self {
            a,
            b,
            c,
            d,
            _marker: PhantomData,
        })
    }
}

impl<T: KernelScalar, A: LinOp<T>, B: LinOp<T>, C: LinOp<T>, D: LinOp<T>> LinOp<T>
    for Block2x2Op<T, A, B, C, D>
{
    #[inline]
    fn nrows(&self) -> usize {
        self.a.nrows() + self.c.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.a.ncols() + self.b.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.a
            .apply_scratch_req(exec)
            .or(self.b.apply_scratch_req(exec))
            .or(self.c.apply_scratch_req(exec))
            .or(self.d.apply_scratch_req(exec))
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.a
            .apply_block_scratch_req(trans, nrhs, exec)
            .or(self.b.apply_block_scratch_req(trans, nrhs, exec))
            .or(self.c.apply_block_scratch_req(trans, nrhs, exec))
            .or(self.d.apply_block_scratch_req(trans, nrhs, exec))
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
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (out_rows, in_cols) = self.shape_for(trans);
        validate_vec_dims(in_cols, out_rows, x.len(), y.len())?;

        match trans {
            ConjTrans::NoTrans => {
                let (x0, x1) = x.split_at(self.a.ncols())?;
                let (mut y0, mut y1) = y.split_at(self.a.nrows())?;

                self.a
                    .apply(x0, y0.reborrow(), accum, alpha, exec, scratch)?;
                self.b.apply(x1, y0, Accum::Add, alpha, exec, scratch)?;
                self.c
                    .apply(x0, y1.reborrow(), accum, alpha, exec, scratch)?;
                self.d.apply(x1, y1, Accum::Add, alpha, exec, scratch)
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                let (x0, x1) = x.split_at(self.a.nrows())?;
                let (mut y0, mut y1) = y.split_at(self.a.ncols())?;

                self.a
                    .apply_trans(trans, x0, y0.reborrow(), accum, alpha, exec, scratch)?;
                self.c
                    .apply_trans(trans, x1, y0, Accum::Add, alpha, exec, scratch)?;
                self.b
                    .apply_trans(trans, x0, y1.reborrow(), accum, alpha, exec, scratch)?;
                self.d
                    .apply_trans(trans, x1, y1, Accum::Add, alpha, exec, scratch)
            }
        }
    }
}

/// Scalar-scaled preconditioner `z = scale * M⁻¹ r`.
#[derive(Clone, Copy, Debug)]
pub struct ScaledPreconditioner<T: KernelScalar, P> {
    scale: T,
    inner: P,
}

impl<T: KernelScalar, P> ScaledPreconditioner<T, P> {
    /// Wrap `inner` as `scale * inner`.
    #[inline]
    pub const fn new(scale: T, inner: P) -> Self {
        Self { scale, inner }
    }
}

impl<T: KernelScalar, P: Preconditioner<T>> Preconditioner<T> for ScaledPreconditioner<T, P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.inner.apply_scratch_req(exec)
    }

    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.inner.apply_block_scratch_req(trans, nrhs, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.inner
            .apply_trans(trans, r, z.reborrow(), exec, scratch)?;

        let eff_scale = match trans {
            ConjTrans::ConjTrans => self.scale.conj(),
            ConjTrans::NoTrans | ConjTrans::Trans => self.scale,
        };
        if eff_scale != T::ONE {
            for v in z.iter_mut() {
                *v = KernelScalar::mul_fast(eff_scale, *v);
            }
        }

        Ok(())
    }
}

/// Additive preconditioner combinator `z = M₁⁻¹ r + M₂⁻¹ r` (e.g. additive Schwarz / coarse-grid).
#[derive(Clone, Copy, Debug)]
pub struct AdditivePreconditioner<T: KernelScalar, P1, P2> {
    first: P1,
    second: P2,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, P1: Preconditioner<T>, P2: Preconditioner<T>>
    AdditivePreconditioner<T, P1, P2>
{
    /// Construct `first + second`, validating equal dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `first.dim() != second.dim()`.
    #[inline]
    pub fn try_new(first: P1, second: P2) -> Result<Self, SolveError> {
        if first.dim() != second.dim() {
            return Err(SolveError::DimensionMismatch {
                expected: (first.dim(), 1),
                actual: (second.dim(), 1),
            });
        }

        Ok(Self {
            first,
            second,
            _marker: PhantomData,
        })
    }
}

impl<T: KernelScalar, P1: Preconditioner<T>, P2: Preconditioner<T>> Preconditioner<T>
    for AdditivePreconditioner<T, P1, P2>
{
    #[inline]
    fn dim(&self) -> usize {
        self.first.dim()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let sub = self
            .first
            .apply_scratch_req(exec)
            .or(self.second.apply_scratch_req(exec));
        StackReq::new_aligned::<T>(self.first.dim(), LANE_ALIGN).and(sub)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.first.dim();
        validate_vec_dims(n, n, r.len(), z.len())?;

        let req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(req)?;
        let (mut tmp_slice, rest) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        self.first.apply_trans(trans, r, z.reborrow(), exec, rest)?;
        self.second.apply_trans(
            trans,
            r,
            VectorViewMut::from_slice(&mut tmp_slice),
            exec,
            rest,
        )?;

        for (dst, &add) in z.iter_mut().zip(tmp_slice.iter()) {
            *dst += add;
        }

        Ok(())
    }
}

/// Sequential composite preconditioner `z = second(first(r))`.
///
/// Under `Trans` / `ConjTrans`, applies `op(first)(op(second)(r))` so `(M₂ M₁)ᴴ = M₁ᴴ M₂ᴴ`.
#[derive(Clone, Copy, Debug)]
pub struct CompositePreconditioner<T: KernelScalar, P1, P2> {
    first: P1,
    second: P2,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, P1: Preconditioner<T>, P2: Preconditioner<T>>
    CompositePreconditioner<T, P1, P2>
{
    /// Construct `second ∘ first`, validating equal dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `first.dim() != second.dim()`.
    #[inline]
    pub fn try_new(first: P1, second: P2) -> Result<Self, SolveError> {
        if first.dim() != second.dim() {
            return Err(SolveError::DimensionMismatch {
                expected: (first.dim(), 1),
                actual: (second.dim(), 1),
            });
        }

        Ok(Self {
            first,
            second,
            _marker: PhantomData,
        })
    }
}

impl<T: KernelScalar, P1: Preconditioner<T>, P2: Preconditioner<T>> Preconditioner<T>
    for CompositePreconditioner<T, P1, P2>
{
    #[inline]
    fn dim(&self) -> usize {
        self.first.dim()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let sub = self
            .first
            .apply_scratch_req(exec)
            .or(self.second.apply_scratch_req(exec));
        StackReq::new_aligned::<T>(self.first.dim(), LANE_ALIGN).and(sub)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.first.dim();
        validate_vec_dims(n, n, r.len(), z.len())?;

        let req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(req)?;
        let (mut tmp_slice, rest) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        match trans {
            ConjTrans::NoTrans => {
                self.first
                    .apply(r, VectorViewMut::from_slice(&mut tmp_slice), exec, rest)?;
                self.second
                    .apply(VectorView::from_slice(&tmp_slice), z, exec, rest)
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                self.second.apply_trans(
                    trans,
                    r,
                    VectorViewMut::from_slice(&mut tmp_slice),
                    exec,
                    rest,
                )?;
                self.first
                    .apply_trans(trans, VectorView::from_slice(&tmp_slice), z, exec, rest)
            }
        }
    }
}
