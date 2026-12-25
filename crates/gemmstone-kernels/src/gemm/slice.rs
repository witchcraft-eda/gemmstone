//! Row-major slice adapters for matrix multiplication.
use super::{GemmShape, gemm, gemm_scratch_req};
use crate::Accum;
use gemmstone_core::{
    Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack, ShapeError, StackReq,
};

/// Scratch memory required for [`gemm_field_slice`] across any sealed [`KernelScalar`] scalar,
/// parameterized in `(rows = m, depth = k, cols = n)` order.
#[inline]
pub fn gemm_field_scratch_req<T: KernelScalar>(
    rows: usize,
    depth: usize,
    cols: usize,
    exec: Executor<'_>,
) -> StackReq {
    gemm_scratch_req::<T>(rows, depth, cols, exec)
}

/// Scratch memory required for [`gemm_field_slice_with_shape`] using an explicit [`GemmShape`].
#[inline]
pub fn gemm_field_scratch_req_with_shape<T: KernelScalar>(
    shape: GemmShape,
    exec: Executor<'_>,
) -> StackReq {
    gemm_scratch_req::<T>(shape.m, shape.k, shape.n, exec)
}

/// Safe monomorphized row-major dense GEMM (`c = alpha * a * b` or `+=`) for any sealed [`KernelScalar`]
/// (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`), enabling `#![forbid(unsafe_code)]` callers
/// (such as `gemmstone-sparse` supernodal LU) to invoke governed `SME2` microkernels directly.
///
/// Dimensions are ordered `(rows = m, depth = k, cols = n)` so `a` is `m × k`, `b` is `k × n`,
/// and `c` is `m × n`. See [`gemm_field_slice_with_shape`] for the self-describing [`GemmShape`] form.
///
/// # Errors
///
/// Returns [`ShapeError::DimensionOverflow`] if `m * k`, `k * n`, or `m * n` overflows `usize`,
/// [`ShapeError::LengthMismatch`] if `a`, `b`, or `c` has fewer than `m * k`, `k * n`, or `m * n`
/// elements respectively, or [`ShapeError::Layout`] if the row-major strides overflow `isize`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_field_slice<T: KernelScalar>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    m: usize,
    k: usize,
    n: usize,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let mk = gemmstone_core::checked_count(m, k)?;
    let kn = gemmstone_core::checked_count(k, n)?;
    let mn = gemmstone_core::checked_count(m, n)?;
    if a.len() < mk {
        return Err(ShapeError::LengthMismatch {
            expected: mk,
            actual: a.len(),
        });
    }
    if b.len() < kn {
        return Err(ShapeError::LengthMismatch {
            expected: kn,
            actual: b.len(),
        });
    }
    if c.len() < mn {
        return Err(ShapeError::LengthMismatch {
            expected: mn,
            actual: c.len(),
        });
    }
    gemm(
        MatrixView::from_row_major(&a[..mk], m, k)?,
        MatrixView::from_row_major(&b[..kn], k, n)?,
        MatrixViewMut::from_row_major(&mut c[..mn], m, n)?,
        accum,
        alpha,
        exec,
        stack,
    )
}

/// Like [`gemm_field_slice`], taking an explicit [`GemmShape`] (`C (m × n) <- alpha * A (m × k) * B (k × n)`).
///
/// # Errors
///
/// Returns [`ShapeError::DimensionOverflow`], [`ShapeError::LengthMismatch`], or
/// [`ShapeError::Layout`] under the same conditions as [`gemm_field_slice`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemm_field_slice_with_shape<T: KernelScalar>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    shape: GemmShape,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    gemm_field_slice(
        a, b, c, shape.m, shape.k, shape.n, accum, alpha, exec, stack,
    )
}
