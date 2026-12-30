//! Backend-neutral device-resident vector-space, linear-operator, and preconditioner algebra
//! (`DeviceVectorSpace<T>`, `DeviceLinOp<T, S>`, `DevicePreconditioner<T, S>`), plus the
//! `Executor`-parallel deterministic CPU implementation ([`CpuVectorSpace`]).
#![forbid(unsafe_code)]

use crate::error::{Accum, SolveError};
use crate::{ConjTrans, KernelScalar};

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use cauldrun_core::DeterministicFold;
#[cfg(feature = "alloc")]
use core::fmt;
#[cfg(feature = "alloc")]
use core::marker::PhantomData;
#[cfg(feature = "alloc")]
use core::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
#[cfg(feature = "alloc")]
use dyn_stack::{MemBuffer, MemStack, StackReq};

#[cfg(feature = "alloc")]
use crate::{
    Arithmetic, Elementary, Executor, Float, LANE_ALIGN, LinOp, Preconditioner, VectorView,
    VectorViewMut, Zero,
};

/// Minimum vector length before [`CpuVectorSpace`] engages multi-lane [`Executor`] parallelism.
#[cfg(feature = "alloc")]
const CPU_PARALLEL_VEC_MIN: usize = 8192;

/// Fixed canonical leaf length for bit-identical deterministic tree reductions in
/// [`CpuVectorSpace`].
#[cfg(feature = "alloc")]
const CPU_DET_LEAF_LEN: usize = 4096;

/// Backend-neutral device-resident vector space supporting zero-allocation warm linear-algebra
/// primitives (fused `axpby`, `axpy`, `copy`, `scale`, `dot`, batched `dot_many`, `norm2`,
/// `gemv_basis`, and fused CG updates) across CPU, Apple Metal, and AMD HIP backends.
pub trait DeviceVectorSpace<T: KernelScalar> {
    /// Device-resident vector handle (e.g., [`CpuVec<T>`], Metal shared buffer, or HIP VRAM buffer).
    type Vec;

    /// Caller-owned reusable workspace scratch (e.g., GPU partial reduction buffers or `MemBuffer`)
    /// enabling zero warm-loop allocations.
    type Scratch;

    /// Logical vector dimension `n` managed by this space.
    fn dim(&self) -> usize;

    /// Allocate a zero-initialized device vector of length [`Self::dim`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if device allocation fails or the backend is unavailable.
    fn alloc_zero(&self) -> Result<Self::Vec, SolveError>;

    /// Allocate reusable backend scratch storage for reductions and operator invocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if scratch allocation fails or the backend is unavailable.
    fn alloc_scratch(&self) -> Result<Self::Scratch, SolveError>;

    /// Upload host slice `src` (`len == self.dim()`) into device vector `dst` at solve boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `src.len() != self.dim()` or device transfer
    /// fails.
    fn upload(&self, src: &[T], dst: &mut Self::Vec) -> Result<(), SolveError>;

    /// Download device vector `src` into host slice `dst` (`len == self.dim()`) at solve boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `dst.len() != self.dim()` or device transfer
    /// fails.
    fn download(&self, src: &Self::Vec, dst: &mut [T]) -> Result<(), SolveError>;

    /// Fill `dst` with zeros on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions are incompatible, cancelled, or execution fails.
    fn zero(&self, dst: &mut Self::Vec) -> Result<(), SolveError>;

    /// Copy `src` into `dst` on the device (`dst = src`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions are incompatible, cancelled, or execution fails.
    fn copy(&self, src: &Self::Vec, dst: &mut Self::Vec) -> Result<(), SolveError>;

    /// Scale `y` in place on the device: `y = alpha * y`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions are incompatible, cancelled, or execution fails.
    fn scale(&self, alpha: T, y: &mut Self::Vec) -> Result<(), SolveError>;

    /// Compute `y = alpha * x + y` on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions are incompatible, cancelled, or execution fails.
    fn axpy(&self, alpha: T, x: &Self::Vec, y: &mut Self::Vec) -> Result<(), SolveError>;

    /// Compute fused `y = alpha * x + beta * y` on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions are incompatible, cancelled, or execution fails.
    fn axpby(&self, alpha: T, x: &Self::Vec, beta: T, y: &mut Self::Vec) -> Result<(), SolveError>;

    /// Compute fused three-term combination `z = alpha * x + beta * y + gamma * z` on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions are incompatible, cancelled, or execution fails.
    #[allow(clippy::too_many_arguments)]
    fn axpbypcz(
        &self,
        alpha: T,
        x: &Self::Vec,
        beta: T,
        y: &Self::Vec,
        gamma: T,
        z: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.axpby(beta, y, gamma, z)?;
        self.axpy(alpha, x, z)
    }

    /// Compute Hermitian inner product `<x, y> = sum_i conj(x[i]) * y[i]` on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, inputs are non-finite, execution is
    /// cancelled, or device reduction fails.
    fn dot(
        &self,
        x: &Self::Vec,
        y: &Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<T, SolveError>;

    /// Compute batched Hermitian inner products `out[j] = <basis[j], y>` across all vectors in
    /// `basis`, allowing GPU backends to fuse all reductions into a single command submission.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `out.len() != basis.len()`, or propagates any
    /// reduction / cancellation error.
    fn dot_many(
        &self,
        basis: &[&Self::Vec],
        y: &Self::Vec,
        out: &mut [T],
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if out.len() != basis.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (out.len(), 1),
            });
        }

        for (slot, &vec_j) in out.iter_mut().zip(basis.iter()) {
            *slot = self.dot(vec_j, y, scratch)?;
        }

        Ok(())
    }

    /// Compute Euclidean 2-norm `||x||_2` on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, execution is cancelled, or device reduction
    /// fails.
    fn norm2(&self, x: &Self::Vec, scratch: &mut Self::Scratch) -> Result<T::Real, SolveError>;

    /// Compute basis linear combination `y = beta * y + sum_j coeffs[j] * basis[j]` on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `basis.len() != coeffs.len()`, or propagates
    /// any vector-operation error.
    fn gemv_basis(
        &self,
        basis: &[&Self::Vec],
        coeffs: &[T],
        beta: T,
        y: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        if basis.len() != coeffs.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (coeffs.len(), 1),
            });
        }

        let _ = scratch;

        if beta == T::ZERO {
            self.zero(y)?;
        } else if beta != T::ONE {
            self.scale(beta, y)?;
        }

        for (&v, &c) in basis.iter().zip(coeffs.iter()) {
            if c != T::ZERO {
                self.axpy(c, v, y)?;
            }
        }

        Ok(())
    }

    /// Compute fused PCG iterate and residual update: `x += alpha * p` and `r -= alpha * ap`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, execution is cancelled, or kernel dispatch
    /// fails.
    fn fused_cg_update(
        &self,
        alpha: T,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.axpy(alpha, p, x)?;
        self.axpy(-alpha, ap, r)
    }

    /// Compute fused PCG update `x += alpha * p`, `r -= alpha * ap`, and return `||r||_2` in a
    /// single memory pass / command buffer when supported by the backend.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, execution is cancelled, or device dispatch
    /// fails.
    #[allow(clippy::too_many_arguments)]
    fn fused_cg_update_and_norm2(
        &self,
        alpha: T,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<T::Real, SolveError> {
        self.fused_cg_update(alpha, p, ap, x, r)?;
        self.norm2(r, scratch)
    }

    /// Check cooperative cancellation associated with this vector space's execution context.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution has been cancelled.
    #[inline]
    fn check_cancelled(&self) -> Result<(), SolveError> {
        Ok(())
    }
}

/// Device-resident linear operator acting directly on [`DeviceVectorSpace::Vec`] handles with
/// zero per-iteration host↔device vector transfers.
pub trait DeviceLinOp<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> {
    /// Output dimension (`NoTrans` row count).
    fn nrows(&self) -> usize;

    /// Input dimension (`NoTrans` column count).
    fn ncols(&self) -> usize;

    /// Effective `(output_rows, input_cols)` dimensions under `trans`.
    #[inline]
    fn shape_for(&self, trans: ConjTrans) -> (usize, usize) {
        match trans {
            ConjTrans::NoTrans => (self.nrows(), self.ncols()),
            ConjTrans::Trans | ConjTrans::ConjTrans => (self.ncols(), self.nrows()),
        }
    }

    /// Compute `y = alpha * A * x` (`Accum::Replace`) or `y += alpha * A * x` (`Accum::Add`) on
    /// the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on dimension mismatch, cancellation, or operator execution failure.
    fn apply_device(
        &self,
        space: &S,
        x: &S::Vec,
        y: &mut S::Vec,
        accum: Accum,
        alpha: T,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError>;

    /// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x`
    /// (`Accum::Add`) under `trans` (`NoTrans`, `Trans`, or `ConjTrans`) on the device.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::UnsupportedOperation`] if `trans` is unsupported, or propagates any
    /// [`SolveError`] from operator application.
    #[allow(clippy::too_many_arguments)]
    fn apply_trans_device(
        &self,
        space: &S,
        trans: ConjTrans,
        x: &S::Vec,
        y: &mut S::Vec,
        accum: Accum,
        alpha: T,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        space.check_cancelled()?;

        match trans {
            ConjTrans::NoTrans => self.apply_device(space, x, y, accum, alpha, scratch),
            ConjTrans::Trans | ConjTrans::ConjTrans => Err(SolveError::UnsupportedOperation),
        }
    }

    /// Compute `y = A * x` and return `<x, y>` in a fused device pass / single command buffer when
    /// supported by the backend (eliminating a synchronization roundtrip in CG/Lanczos loops).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if operator application or inner-product reduction fails.
    fn apply_and_dot_device(
        &self,
        space: &S,
        x: &S::Vec,
        y: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<T, SolveError> {
        self.apply_device(space, x, y, Accum::Replace, T::ONE, scratch)?;
        space.dot(x, y, scratch)
    }
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized, A: DeviceLinOp<T, S> + ?Sized>
    DeviceLinOp<T, S> for &A
{
    #[inline]
    fn nrows(&self) -> usize {
        (**self).nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        (**self).ncols()
    }

    #[inline]
    fn apply_device(
        &self,
        space: &S,
        x: &S::Vec,
        y: &mut S::Vec,
        accum: Accum,
        alpha: T,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        (**self).apply_device(space, x, y, accum, alpha, scratch)
    }

    #[inline]
    fn apply_trans_device(
        &self,
        space: &S,
        trans: ConjTrans,
        x: &S::Vec,
        y: &mut S::Vec,
        accum: Accum,
        alpha: T,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        (**self).apply_trans_device(space, trans, x, y, accum, alpha, scratch)
    }

    #[inline]
    fn apply_and_dot_device(
        &self,
        space: &S,
        x: &S::Vec,
        y: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<T, SolveError> {
        (**self).apply_and_dot_device(space, x, y, scratch)
    }
}

#[cfg(feature = "alloc")]
impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized, A: DeviceLinOp<T, S> + ?Sized>
    DeviceLinOp<T, S> for Box<A>
{
    #[inline]
    fn nrows(&self) -> usize {
        (**self).nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        (**self).ncols()
    }

    #[inline]
    fn apply_device(
        &self,
        space: &S,
        x: &S::Vec,
        y: &mut S::Vec,
        accum: Accum,
        alpha: T,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        (**self).apply_device(space, x, y, accum, alpha, scratch)
    }

    #[inline]
    fn apply_trans_device(
        &self,
        space: &S,
        trans: ConjTrans,
        x: &S::Vec,
        y: &mut S::Vec,
        accum: Accum,
        alpha: T,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        (**self).apply_trans_device(space, trans, x, y, accum, alpha, scratch)
    }

    #[inline]
    fn apply_and_dot_device(
        &self,
        space: &S,
        x: &S::Vec,
        y: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<T, SolveError> {
        (**self).apply_and_dot_device(space, x, y, scratch)
    }
}

/// Device-resident preconditioner approximating `A^{-1}` (`z = M^{-1} r`) directly on
/// [`DeviceVectorSpace::Vec`] handles.
pub trait DevicePreconditioner<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> {
    /// Dimension of the preconditioned space.
    fn dim(&self) -> usize;

    /// Compute `z = M^{-1} r` on the device, overwriting `z`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on dimension mismatch, cancellation, or preconditioner failure.
    fn apply_device(
        &self,
        space: &S,
        r: &S::Vec,
        z: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError>;

    /// Compute `z = M^{-1} r` and return `<r, z>` in a fused pass when supported by the backend.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if preconditioner application or inner-product reduction fails.
    fn apply_and_dot_device(
        &self,
        space: &S,
        r: &S::Vec,
        z: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<T, SolveError> {
        self.apply_device(space, r, z, scratch)?;
        space.dot(r, z, scratch)
    }
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized, P: DevicePreconditioner<T, S> + ?Sized>
    DevicePreconditioner<T, S> for &P
{
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }

    #[inline]
    fn apply_device(
        &self,
        space: &S,
        r: &S::Vec,
        z: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        (**self).apply_device(space, r, z, scratch)
    }

    #[inline]
    fn apply_and_dot_device(
        &self,
        space: &S,
        r: &S::Vec,
        z: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<T, SolveError> {
        (**self).apply_and_dot_device(space, r, z, scratch)
    }
}

#[cfg(feature = "alloc")]
impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized, P: DevicePreconditioner<T, S> + ?Sized>
    DevicePreconditioner<T, S> for Box<P>
{
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }

    #[inline]
    fn apply_device(
        &self,
        space: &S,
        r: &S::Vec,
        z: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        (**self).apply_device(space, r, z, scratch)
    }

    #[inline]
    fn apply_and_dot_device(
        &self,
        space: &S,
        r: &S::Vec,
        z: &mut S::Vec,
        scratch: &mut S::Scratch,
    ) -> Result<T, SolveError> {
        (**self).apply_and_dot_device(space, r, z, scratch)
    }
}

/// Backend-agnostic no-op identity preconditioner (`z = r`) usable with any [`DeviceVectorSpace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceIdentityPreconditioner {
    dim: usize,
}

impl DeviceIdentityPreconditioner {
    /// Construct a device identity preconditioner of dimension `dim`.
    #[inline]
    pub const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> DevicePreconditioner<T, S>
    for DeviceIdentityPreconditioner
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn apply_device(
        &self,
        space: &S,
        r: &S::Vec,
        z: &mut S::Vec,
        _scratch: &mut S::Scratch,
    ) -> Result<(), SolveError> {
        space.check_cancelled()?;

        if space.dim() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (space.dim(), 1),
            });
        }

        space.copy(r, z)
    }
}

/// Contiguous CPU-resident vector handle used by [`CpuVectorSpace`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct CpuVec<T> {
    data: Vec<T>,
}

#[cfg(feature = "alloc")]
impl<T> CpuVec<T> {
    /// Wrap an owned `Vec<T>` as a [`CpuVec<T>`].
    #[inline]
    pub fn from_vec(data: Vec<T>) -> Self {
        Self { data }
    }

    /// Consume `self` and return the underlying `Vec<T>`.
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Number of elements in this vector.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Return `true` when the vector is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Borrow the contiguous element slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutably borrow the contiguous element slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
}

/// Reusable scratch buffer for [`CpuVectorSpace`], sized once so warm operations perform zero
/// heap allocations.
#[cfg(feature = "alloc")]
pub struct CpuVectorScratch {
    buf: MemBuffer,
}

#[cfg(feature = "alloc")]
impl fmt::Debug for CpuVectorScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuVectorScratch")
            .field("len_bytes", &self.buf.len())
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl CpuVectorScratch {
    /// Allocate scratch sized for `req`.
    pub fn new(req: StackReq) -> Self {
        Self {
            buf: MemBuffer::new(req),
        }
    }

    /// Ensure backing storage can satisfy `req`, growing only on cold calls when undersized.
    #[inline]
    pub fn ensure_and_stack(&mut self, req: StackReq) -> &mut MemStack {
        if self.buf.len() < req.size_bytes() {
            self.buf = MemBuffer::new(req);
        }

        MemStack::new(&mut self.buf)
    }
}

/// `Executor`-parallel, deterministic CPU implementation of [`DeviceVectorSpace<T>`].
///
/// Parallelizes vector operations and batched basis primitives across `exec` lanes with zero
/// warm-loop heap allocations, using canonical fixed-arity binary tree reductions
/// ([`DeterministicFold`]) for bit-identical dot products and norms across thread counts.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug)]
pub struct CpuVectorSpace<'a, T: KernelScalar> {
    dim: usize,
    exec: Executor<'a>,
    op_scratch_req: StackReq,
    _marker: PhantomData<T>,
}

#[cfg(feature = "alloc")]
impl<'a, T: KernelScalar> CpuVectorSpace<'a, T> {
    /// Construct a [`CpuVectorSpace`] of dimension `dim` running on `exec`.
    #[inline]
    pub const fn new(dim: usize, exec: Executor<'a>) -> Self {
        Self {
            dim,
            exec,
            op_scratch_req: StackReq::EMPTY,
            _marker: PhantomData,
        }
    }

    /// Construct a [`CpuVectorSpace`] pre-sized for operator / preconditioner scratch `req` so
    /// [`DeviceVectorSpace::alloc_scratch`] covers all warm solves with zero heap allocations.
    #[inline]
    pub const fn with_scratch_req(
        dim: usize,
        exec: Executor<'a>,
        op_scratch_req: StackReq,
    ) -> Self {
        Self {
            dim,
            exec,
            op_scratch_req,
            _marker: PhantomData,
        }
    }

    /// Construct a [`CpuVectorSpace`] pre-sized for a specific [`LinOp`] and [`Preconditioner`].
    #[inline]
    pub fn for_system<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        exec: Executor<'a>,
    ) -> Self {
        let req = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec));

        Self::with_scratch_req(op.nrows(), exec, req)
    }

    /// Return the underlying [`Executor`].
    #[inline]
    pub const fn executor(&self) -> Executor<'a> {
        self.exec
    }

    /// Adapt any [`LinOp<T>`] as a [`DeviceLinOp<T, CpuVectorSpace<T>>`].
    #[inline]
    pub const fn adapt_op<'op, A: LinOp<T> + ?Sized>(&self, op: &'op A) -> CpuLinOpAdapter<'op, A> {
        CpuLinOpAdapter(op)
    }

    /// Adapt any [`Preconditioner<T>`] as a [`DevicePreconditioner<T, CpuVectorSpace<T>>`].
    #[inline]
    pub const fn adapt_precond<'p, P: Preconditioner<T> + ?Sized>(
        &self,
        precond: &'p P,
    ) -> CpuPrecondAdapter<'p, P> {
        CpuPrecondAdapter(precond)
    }

    #[inline]
    fn can_parallel(&self) -> bool {
        self.exec.lanes() > 1
            && !self.exec.is_in_parallel_scope()
            && self.dim >= CPU_PARALLEL_VEC_MIN
            && self.exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0
    }

    #[inline]
    fn can_det_tree_reduce(&self) -> bool {
        self.dim >= CPU_PARALLEL_VEC_MIN
            && (self.exec.lanes() <= 1
                || (!self.exec.is_in_parallel_scope()
                    && self.exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0))
    }

    #[inline]
    fn check_vec(&self, v: &CpuVec<T>) -> Result<(), SolveError> {
        if v.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (v.len(), 1),
            });
        }

        Ok(())
    }
}

#[cfg(feature = "alloc")]
fn par_for_mut_slice<T: Send, F>(
    dst: &mut [T],
    offset: usize,
    min_chunk: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
    cancelled: &AtomicBool,
    f: &F,
) where
    F: Fn(usize, &mut [T]) + Sync,
{
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    if exec.lanes() > 1 && dst.len() > min_chunk {
        let mid = dst.len() / 2;
        let (lo, hi) = dst.split_at_mut(mid);
        exec.join(
            stack,
            |e, s| par_for_mut_slice(lo, offset, min_chunk, e, s, cancelled, f),
            |e, s| par_for_mut_slice(hi, offset + mid, min_chunk, e, s, cancelled, f),
        );
        return;
    }

    if exec.is_cancelled() {
        cancelled.store(true, AtomicOrdering::Relaxed);
        return;
    }

    f(offset, dst);
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn par_for_two_mut_slices<T: Send, F>(
    a: &mut [T],
    b: &mut [T],
    offset: usize,
    min_chunk: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
    cancelled: &AtomicBool,
    f: &F,
) where
    F: Fn(usize, &mut [T], &mut [T]) + Sync,
{
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    if exec.lanes() > 1 && a.len() > min_chunk {
        let mid = a.len() / 2;
        let (a_lo, a_hi) = a.split_at_mut(mid);
        let (b_lo, b_hi) = b.split_at_mut(mid);
        exec.join(
            stack,
            |e, s| par_for_two_mut_slices(a_lo, b_lo, offset, min_chunk, e, s, cancelled, f),
            |e, s| par_for_two_mut_slices(a_hi, b_hi, offset + mid, min_chunk, e, s, cancelled, f),
        );
        return;
    }

    if exec.is_cancelled() {
        cancelled.store(true, AtomicOrdering::Relaxed);
        return;
    }

    f(offset, a, b);
}

#[cfg(feature = "alloc")]
#[inline]
fn dot_slice_unrolled<T: KernelScalar>(a: &[T], b: &[T]) -> T {
    let mut s0 = T::ZERO;
    let mut s1 = T::ZERO;
    let mut s2 = T::ZERO;
    let mut s3 = T::ZERO;

    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();

    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in ac.iter().zip(bc.iter()) {
        s0 = Arithmetic::mul_add(a0.conj(), b0, s0);
        s1 = Arithmetic::mul_add(a1.conj(), b1, s1);
        s2 = Arithmetic::mul_add(a2.conj(), b2, s2);
        s3 = Arithmetic::mul_add(a3.conj(), b3, s3);
    }

    let mut sum = (s0 + s1) + (s2 + s3);

    for (&ai, &bi) in ar.iter().zip(br.iter()) {
        sum = Arithmetic::mul_add(ai.conj(), bi, sum);
    }

    sum
}

#[cfg(feature = "alloc")]
#[inline]
fn dot4_slice_unrolled<T: KernelScalar>(b0: &[T], b1: &[T], b2: &[T], b3: &[T], y: &[T]) -> [T; 4] {
    let mut s0 = T::ZERO;
    let mut s1 = T::ZERO;
    let mut s2 = T::ZERO;
    let mut s3 = T::ZERO;

    for ((((&a0, &a1), &a2), &a3), &yv) in b0.iter().zip(b1).zip(b2).zip(b3).zip(y) {
        s0 = Arithmetic::mul_add(a0.conj(), yv, s0);
        s1 = Arithmetic::mul_add(a1.conj(), yv, s1);
        s2 = Arithmetic::mul_add(a2.conj(), yv, s2);
        s3 = Arithmetic::mul_add(a3.conj(), yv, s3);
    }

    [s0, s1, s2, s3]
}

#[cfg(feature = "alloc")]
#[inline]
fn norm_sq_slice_unrolled<T: KernelScalar>(x: &[T]) -> (T::Real, bool) {
    let mut s0 = T::Real::ZERO;
    let mut s1 = T::Real::ZERO;
    let mut s2 = T::Real::ZERO;
    let mut s3 = T::Real::ZERO;
    let mut any_nz = false;

    let (xc, xr) = x.as_chunks::<4>();

    for &[x0, x1, x2, x3] in xc {
        if x0 != T::ZERO || x1 != T::ZERO || x2 != T::ZERO || x3 != T::ZERO {
            any_nz = true;
        }

        s0 += x0.abs_sq();
        s1 += x1.abs_sq();
        s2 += x2.abs_sq();
        s3 += x3.abs_sq();
    }

    let mut sum = (s0 + s1) + (s2 + s3);

    for &xi in xr {
        if xi != T::ZERO {
            any_nz = true;
        }

        sum += xi.abs_sq();
    }

    (sum, any_nz)
}

#[cfg(feature = "alloc")]
impl<T: KernelScalar> DeviceVectorSpace<T> for CpuVectorSpace<'_, T> {
    type Vec = CpuVec<T>;
    type Scratch = CpuVectorScratch;

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn alloc_zero(&self) -> Result<Self::Vec, SolveError> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.dim)
            .map_err(|_| SolveError::OutOfRange)?;
        data.resize(self.dim, T::ZERO);
        Ok(CpuVec { data })
    }

    fn alloc_scratch(&self) -> Result<Self::Scratch, SolveError> {
        let req = self
            .op_scratch_req
            .or(StackReq::new_aligned::<T>(1, LANE_ALIGN));
        Ok(CpuVectorScratch::new(req))
    }

    fn upload(&self, src: &[T], dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(dst)?;

        if src.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (src.len(), 1),
            });
        }

        dst.data.copy_from_slice(src);
        Ok(())
    }

    fn download(&self, src: &Self::Vec, dst: &mut [T]) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(src)?;

        if dst.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (dst.len(), 1),
            });
        }

        dst.copy_from_slice(&src.data);
        Ok(())
    }

    fn zero(&self, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(dst)?;

        if self.can_parallel() {
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_mut_slice(
                &mut dst.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|_, chunk| chunk.fill(T::ZERO),
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else {
            dst.data.fill(T::ZERO);
        }

        Ok(())
    }

    fn copy(&self, src: &Self::Vec, dst: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(src)?;
        self.check_vec(dst)?;

        if self.can_parallel() {
            let src_s = src.as_slice();
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_mut_slice(
                &mut dst.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|off, chunk| chunk.copy_from_slice(&src_s[off..off + chunk.len()]),
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else {
            dst.data.copy_from_slice(&src.data);
        }

        Ok(())
    }

    fn scale(&self, alpha: T, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(y)?;

        if alpha == T::ONE {
            return Ok(());
        }

        if alpha == T::ZERO {
            return self.zero(y);
        }

        if self.can_parallel() {
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_mut_slice(
                &mut y.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|_, chunk| {
                    for v in chunk.iter_mut() {
                        *v = KernelScalar::mul_fast(alpha, *v);
                    }
                },
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else {
            for v in &mut y.data {
                *v = KernelScalar::mul_fast(alpha, *v);
            }
        }

        Ok(())
    }

    fn axpy(&self, alpha: T, x: &Self::Vec, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(x)?;
        self.check_vec(y)?;

        if alpha == T::ZERO {
            return Ok(());
        }

        if self.can_parallel() {
            let xs = x.as_slice();
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_mut_slice(
                &mut y.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|off, chunk| {
                    let len = chunk.len();

                    for (yi, &xi) in chunk.iter_mut().zip(&xs[off..off + len]) {
                        *yi = Arithmetic::mul_add(alpha, xi, *yi);
                    }
                },
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else {
            for (yi, &xi) in y.data.iter_mut().zip(x.data.iter()) {
                *yi = Arithmetic::mul_add(alpha, xi, *yi);
            }
        }

        Ok(())
    }

    fn axpby(&self, alpha: T, x: &Self::Vec, beta: T, y: &mut Self::Vec) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(x)?;
        self.check_vec(y)?;

        if beta == T::ONE {
            return self.axpy(alpha, x, y);
        }

        if self.can_parallel() {
            let xs = x.as_slice();
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_mut_slice(
                &mut y.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|off, chunk| {
                    let len = chunk.len();

                    if beta == T::ZERO {
                        for (yi, &xi) in chunk.iter_mut().zip(&xs[off..off + len]) {
                            *yi = KernelScalar::mul_fast(alpha, xi);
                        }
                    } else {
                        for (yi, &xi) in chunk.iter_mut().zip(&xs[off..off + len]) {
                            *yi = Arithmetic::mul_add(alpha, xi, KernelScalar::mul_fast(beta, *yi));
                        }
                    }
                },
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else if beta == T::ZERO {
            for (yi, &xi) in y.data.iter_mut().zip(x.data.iter()) {
                *yi = KernelScalar::mul_fast(alpha, xi);
            }
        } else {
            for (yi, &xi) in y.data.iter_mut().zip(x.data.iter()) {
                *yi = Arithmetic::mul_add(alpha, xi, KernelScalar::mul_fast(beta, *yi));
            }
        }

        Ok(())
    }

    fn axpbypcz(
        &self,
        alpha: T,
        x: &Self::Vec,
        beta: T,
        y: &Self::Vec,
        gamma: T,
        z: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(x)?;
        self.check_vec(y)?;
        self.check_vec(z)?;

        let xs = x.as_slice();
        let ys = y.as_slice();

        if self.can_parallel() {
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_mut_slice(
                &mut z.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|off, chunk| {
                    let x_sub = &xs[off..off + chunk.len()];
                    let y_sub = &ys[off..off + chunk.len()];

                    for ((zi, &xi), &yi) in chunk.iter_mut().zip(x_sub).zip(y_sub) {
                        let base = if gamma == T::ZERO {
                            T::ZERO
                        } else if gamma == T::ONE {
                            *zi
                        } else {
                            KernelScalar::mul_fast(gamma, *zi)
                        };
                        let mid = Arithmetic::mul_add(beta, yi, base);
                        *zi = Arithmetic::mul_add(alpha, xi, mid);
                    }
                },
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else {
            for ((zi, &xi), &yi) in z.data.iter_mut().zip(xs).zip(ys) {
                let base = if gamma == T::ZERO {
                    T::ZERO
                } else if gamma == T::ONE {
                    *zi
                } else {
                    KernelScalar::mul_fast(gamma, *zi)
                };
                let mid = Arithmetic::mul_add(beta, yi, base);
                *zi = Arithmetic::mul_add(alpha, xi, mid);
            }
        }

        Ok(())
    }

    fn dot(
        &self,
        x: &Self::Vec,
        y: &Self::Vec,
        _scratch: &mut Self::Scratch,
    ) -> Result<T, SolveError> {
        self.check_cancelled()?;
        self.check_vec(x)?;
        self.check_vec(y)?;

        if self.dim == 0 {
            return Ok(T::ZERO);
        }

        let xs = x.as_slice();
        let ys = y.as_slice();

        let sum = if self.can_det_tree_reduce() {
            DeterministicFold::new(CPU_DET_LEAF_LEN).reduce_ranges(
                self.exec,
                MemStack::new(&mut []),
                self.dim,
                || T::ZERO,
                |range, _| dot_slice_unrolled(&xs[range.clone()], &ys[range]),
                |a, b| a + b,
            )
        } else {
            dot_slice_unrolled(xs, ys)
        };

        if sum.is_finite() {
            return Ok(sum);
        }

        let safe = broomstick_sum::adaptive_dot(xs, ys)?;

        if safe.is_finite() {
            Ok(safe)
        } else {
            Err(SolveError::NonFinite)
        }
    }

    fn dot_many(
        &self,
        basis: &[&Self::Vec],
        y: &Self::Vec,
        out: &mut [T],
        scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(y)?;

        if out.len() != basis.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (out.len(), 1),
            });
        }

        for &v in basis {
            self.check_vec(v)?;
        }

        let k = basis.len();

        if k == 0 {
            return Ok(());
        }

        if self.dim == 0 {
            out.fill(T::ZERO);
            return Ok(());
        }

        let ys = y.as_slice();
        let parallel = self.can_det_tree_reduce();
        let mut col = 0usize;

        while col + 4 <= k {
            let b0 = basis[col].as_slice();
            let b1 = basis[col + 1].as_slice();
            let b2 = basis[col + 2].as_slice();
            let b3 = basis[col + 3].as_slice();

            let sums = if parallel {
                DeterministicFold::new(CPU_DET_LEAF_LEN).reduce_ranges(
                    self.exec,
                    MemStack::new(&mut []),
                    self.dim,
                    || [T::ZERO; 4],
                    |range, _| {
                        dot4_slice_unrolled(
                            &b0[range.clone()],
                            &b1[range.clone()],
                            &b2[range.clone()],
                            &b3[range.clone()],
                            &ys[range],
                        )
                    },
                    |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
                )
            } else {
                dot4_slice_unrolled(b0, b1, b2, b3, ys)
            };

            for m in 0..4 {
                if sums[m].is_finite() {
                    out[col + m] = sums[m];
                } else {
                    out[col + m] = self.dot(basis[col + m], y, scratch)?;
                }
            }

            col += 4;
        }

        while col < k {
            out[col] = self.dot(basis[col], y, scratch)?;
            col += 1;
        }

        Ok(())
    }

    fn norm2(&self, x: &Self::Vec, _scratch: &mut Self::Scratch) -> Result<T::Real, SolveError> {
        self.check_cancelled()?;
        self.check_vec(x)?;

        if self.dim == 0 {
            return Ok(T::Real::ZERO);
        }

        let xs = x.as_slice();
        let (sq, any_nz) = if self.can_det_tree_reduce() {
            DeterministicFold::new(CPU_DET_LEAF_LEN).reduce_ranges(
                self.exec,
                MemStack::new(&mut []),
                self.dim,
                || (T::Real::ZERO, false),
                |range, _| norm_sq_slice_unrolled(&xs[range]),
                |(s0, nz0), (s1, nz1)| (s0 + s1, nz0 || nz1),
            )
        } else {
            norm_sq_slice_unrolled(xs)
        };

        if !any_nz && sq == T::Real::ZERO {
            return Ok(T::Real::ZERO);
        }

        let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
        let max_sq = T::Real::MAX * T::Real::from_f64(1e-8);

        if sq.is_finite() && sq >= min_sq && sq <= max_sq {
            return Ok(sq.sqrt());
        }

        let safe = crate::reduction::norm2(VectorView::from_slice(xs), crate::Accuracy::Fast);

        if safe.is_finite() {
            Ok(safe)
        } else {
            Err(SolveError::NonFinite)
        }
    }

    fn gemv_basis(
        &self,
        basis: &[&Self::Vec],
        coeffs: &[T],
        beta: T,
        y: &mut Self::Vec,
        _scratch: &mut Self::Scratch,
    ) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(y)?;

        if basis.len() != coeffs.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (basis.len(), 1),
                actual: (coeffs.len(), 1),
            });
        }

        for &v in basis {
            self.check_vec(v)?;
        }

        let k = basis.len();

        if self.can_parallel() {
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_mut_slice(
                &mut y.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|off, chunk| {
                    let len = chunk.len();

                    if beta == T::ZERO {
                        chunk.fill(T::ZERO);
                    } else if beta != T::ONE {
                        for v in chunk.iter_mut() {
                            *v = KernelScalar::mul_fast(beta, *v);
                        }
                    }

                    let mut c = 0usize;

                    while c + 4 <= k {
                        let c0 = coeffs[c];
                        let c1 = coeffs[c + 1];
                        let c2 = coeffs[c + 2];
                        let c3 = coeffs[c + 3];

                        if c0 != T::ZERO || c1 != T::ZERO || c2 != T::ZERO || c3 != T::ZERO {
                            let b0 = &basis[c].as_slice()[off..off + len];
                            let b1 = &basis[c + 1].as_slice()[off..off + len];
                            let b2 = &basis[c + 2].as_slice()[off..off + len];
                            let b3 = &basis[c + 3].as_slice()[off..off + len];

                            for ((((d, &v0), &v1), &v2), &v3) in
                                chunk.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3)
                            {
                                let mut acc = *d;
                                acc = Arithmetic::mul_add(c0, v0, acc);
                                acc = Arithmetic::mul_add(c1, v1, acc);
                                acc = Arithmetic::mul_add(c2, v2, acc);
                                acc = Arithmetic::mul_add(c3, v3, acc);
                                *d = acc;
                            }
                        }

                        c += 4;
                    }

                    while c < k {
                        let ci = coeffs[c];

                        if ci != T::ZERO {
                            let bi = &basis[c].as_slice()[off..off + len];

                            for (d, &vi) in chunk.iter_mut().zip(bi) {
                                *d = Arithmetic::mul_add(ci, vi, *d);
                            }
                        }

                        c += 1;
                    }
                },
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else {
            if beta == T::ZERO {
                y.data.fill(T::ZERO);
            } else if beta != T::ONE {
                for v in &mut y.data {
                    *v = KernelScalar::mul_fast(beta, *v);
                }
            }

            let mut c = 0usize;

            while c + 4 <= k {
                let c0 = coeffs[c];
                let c1 = coeffs[c + 1];
                let c2 = coeffs[c + 2];
                let c3 = coeffs[c + 3];

                if c0 != T::ZERO || c1 != T::ZERO || c2 != T::ZERO || c3 != T::ZERO {
                    let b0 = basis[c].as_slice();
                    let b1 = basis[c + 1].as_slice();
                    let b2 = basis[c + 2].as_slice();
                    let b3 = basis[c + 3].as_slice();

                    for ((((d, &v0), &v1), &v2), &v3) in
                        y.data.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3)
                    {
                        let mut acc = *d;
                        acc = Arithmetic::mul_add(c0, v0, acc);
                        acc = Arithmetic::mul_add(c1, v1, acc);
                        acc = Arithmetic::mul_add(c2, v2, acc);
                        acc = Arithmetic::mul_add(c3, v3, acc);
                        *d = acc;
                    }
                }

                c += 4;
            }

            while c < k {
                let ci = coeffs[c];

                if ci != T::ZERO {
                    let bi = basis[c].as_slice();

                    for (d, &vi) in y.data.iter_mut().zip(bi) {
                        *d = Arithmetic::mul_add(ci, vi, *d);
                    }
                }

                c += 1;
            }
        }

        Ok(())
    }

    fn fused_cg_update(
        &self,
        alpha: T,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
    ) -> Result<(), SolveError> {
        self.check_cancelled()?;
        self.check_vec(p)?;
        self.check_vec(ap)?;
        self.check_vec(x)?;
        self.check_vec(r)?;

        let neg_alpha = -alpha;
        let ps = p.as_slice();
        let aps = ap.as_slice();

        if self.can_parallel() {
            let min_chunk = (self.dim / (self.exec.lanes() * 2)).max(2048);
            let cancelled = AtomicBool::new(false);
            par_for_two_mut_slices(
                &mut x.data,
                &mut r.data,
                0,
                min_chunk,
                self.exec,
                MemStack::new(&mut []),
                &cancelled,
                &|off, xc, rc| {
                    let len = xc.len();
                    let pc = &ps[off..off + len];
                    let apc = &aps[off..off + len];

                    for (((xi, ri), &pi), &api) in xc.iter_mut().zip(rc.iter_mut()).zip(pc).zip(apc)
                    {
                        *xi = Arithmetic::mul_add(alpha, pi, *xi);
                        *ri = Arithmetic::mul_add(neg_alpha, api, *ri);
                    }
                },
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        } else {
            for (((xi, ri), &pi), &api) in x.data.iter_mut().zip(r.data.iter_mut()).zip(ps).zip(aps)
            {
                *xi = Arithmetic::mul_add(alpha, pi, *xi);
                *ri = Arithmetic::mul_add(neg_alpha, api, *ri);
            }
        }

        Ok(())
    }

    fn fused_cg_update_and_norm2(
        &self,
        alpha: T,
        p: &Self::Vec,
        ap: &Self::Vec,
        x: &mut Self::Vec,
        r: &mut Self::Vec,
        scratch: &mut Self::Scratch,
    ) -> Result<T::Real, SolveError> {
        self.fused_cg_update(alpha, p, ap, x, r)?;
        self.norm2(r, scratch)
    }

    #[inline]
    fn check_cancelled(&self) -> Result<(), SolveError> {
        self.exec.check_cancelled()?;
        Ok(())
    }
}

/// Zero-cost adapter exposing any CPU [`LinOp<T>`] as a
/// [`DeviceLinOp<T, CpuVectorSpace<'_, T>>`].
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug)]
pub struct CpuLinOpAdapter<'a, A: ?Sized>(pub &'a A);

#[cfg(feature = "alloc")]
impl<T: KernelScalar, A: LinOp<T> + ?Sized> DeviceLinOp<T, CpuVectorSpace<'_, T>>
    for CpuLinOpAdapter<'_, A>
{
    #[inline]
    fn nrows(&self) -> usize {
        LinOp::nrows(self.0)
    }

    #[inline]
    fn ncols(&self) -> usize {
        LinOp::ncols(self.0)
    }

    fn apply_device(
        &self,
        space: &CpuVectorSpace<'_, T>,
        x: &CpuVec<T>,
        y: &mut CpuVec<T>,
        accum: Accum,
        alpha: T,
        scratch: &mut CpuVectorScratch,
    ) -> Result<(), SolveError> {
        let exec = space.executor();
        let req = self.0.apply_scratch_req(exec);
        let stack = scratch.ensure_and_stack(req);
        LinOp::apply(
            self.0,
            VectorView::from_slice(x.as_slice()),
            VectorViewMut::from_slice(y.as_mut_slice()),
            accum,
            alpha,
            exec,
            stack,
        )
    }

    fn apply_trans_device(
        &self,
        space: &CpuVectorSpace<'_, T>,
        trans: ConjTrans,
        x: &CpuVec<T>,
        y: &mut CpuVec<T>,
        accum: Accum,
        alpha: T,
        scratch: &mut CpuVectorScratch,
    ) -> Result<(), SolveError> {
        let exec = space.executor();
        let req = self.0.apply_scratch_req(exec);
        let stack = scratch.ensure_and_stack(req);
        LinOp::apply_trans(
            self.0,
            trans,
            VectorView::from_slice(x.as_slice()),
            VectorViewMut::from_slice(y.as_mut_slice()),
            accum,
            alpha,
            exec,
            stack,
        )
    }
}

/// Zero-cost adapter exposing any CPU [`Preconditioner<T>`] as a
/// [`DevicePreconditioner<T, CpuVectorSpace<'_, T>>`].
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug)]
pub struct CpuPrecondAdapter<'a, P: ?Sized>(pub &'a P);

#[cfg(feature = "alloc")]
impl<T: KernelScalar, P: Preconditioner<T> + ?Sized> DevicePreconditioner<T, CpuVectorSpace<'_, T>>
    for CpuPrecondAdapter<'_, P>
{
    #[inline]
    fn dim(&self) -> usize {
        Preconditioner::dim(self.0)
    }

    fn apply_device(
        &self,
        space: &CpuVectorSpace<'_, T>,
        r: &CpuVec<T>,
        z: &mut CpuVec<T>,
        scratch: &mut CpuVectorScratch,
    ) -> Result<(), SolveError> {
        let exec = space.executor();
        let req = self.0.apply_scratch_req(exec);
        let stack = scratch.ensure_and_stack(req);
        Preconditioner::apply(
            self.0,
            VectorView::from_slice(r.as_slice()),
            VectorViewMut::from_slice(z.as_mut_slice()),
            exec,
            stack,
        )
    }
}
