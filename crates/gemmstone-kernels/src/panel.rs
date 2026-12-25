//! Allocation-free BLAS-1 and BLAS-2 operations for strided panels.
//!
//! Packed paths expose independent lanes to LLVM, retaining the original
//! reduction order for every output. General strides have a scalar fallback.
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, KernelScalar, MatrixView, MatrixViewMut, ShapeError, VectorView,
    VectorViewMut, check_shape,
};

/// Contiguous `y += alpha * x`, in working precision.
///
/// A length mismatch returns an error without modifying `y`.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `x.len() != y.len()`.
#[inline]
pub fn axpy_contiguous<T: KernelScalar>(alpha: T, x: &[T], y: &mut [T]) -> Result<(), ShapeError> {
    check_shape((x.len(), 1), (y.len(), 1))?;

    if alpha == T::ZERO {
        return Ok(());
    }

    for (out, &v) in y.iter_mut().zip(x) {
        *out = Arithmetic::mul_add(alpha, v, *out);
    }

    Ok(())
}

/// Add a scaled strided vector to `y`.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `x.len() != y.len()`.
pub fn axpy<T: KernelScalar>(
    alpha: T,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
) -> Result<(), ShapeError> {
    if let (Some(x), Some(y)) = (x.as_slice(), y.as_mut_slice()) {
        return axpy_contiguous(alpha, x, y);
    }

    check_shape((x.len(), 1), (y.len(), 1))?;

    if alpha == T::ZERO {
        return Ok(());
    }

    for (out, &v) in y.iter_mut().zip(x.iter()) {
        *out = Arithmetic::mul_add(alpha, v, *out);
    }

    Ok(())
}

/// In-place working-precision vector scaling.
pub fn scal<T: KernelScalar>(alpha: T, mut x: VectorViewMut<'_, T>) {
    if let Some(slice) = x.as_mut_slice() {
        for value in slice {
            *value = KernelScalar::mul_fast(alpha, *value);
        }
    } else {
        for value in x.iter_mut() {
            *value = KernelScalar::mul_fast(alpha, *value);
        }
    }
}

/// Rank-one update `a += alpha * x * yᵀ`. Set `conj_y` to use `yᴴ`.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `a.shape() != (x.len(), y.len())`.
pub fn ger<T: KernelScalar>(
    alpha: T,
    x: VectorView<'_, T>,
    y: VectorView<'_, T>,
    conj_y: crate::Conj,
    mut a: MatrixViewMut<'_, T>,
) -> Result<(), ShapeError> {
    check_shape((x.len(), y.len()), a.shape())?;
    if alpha == T::ZERO || x.is_empty() {
        return Ok(());
    }
    for (j, &v) in y.iter().enumerate() {
        let v = if conj_y == crate::Conj::Yes {
            v.conj()
        } else {
            v
        };
        axpy(KernelScalar::mul_fast(alpha, v), x, a.column_mut(j)?)?;
    }
    Ok(())
}

/// Compute `y = alpha * op(a) * x` or add that product to `y`.
/// A zero scale or empty contraction never reads either input.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `x.len()` does not match the input dimension of
/// `op(a)` or `y.len()` does not match its output dimension.
pub fn gemv<T: KernelScalar>(
    a: MatrixView<'_, T>,
    mode: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<(), ShapeError> {
    const LANES: usize = 8;

    let a = if mode == ConjTrans::NoTrans {
        a
    } else {
        a.transpose()
    };
    let (m, k) = a.shape();
    check_shape((k, 1), (x.len(), 1))?;
    check_shape((m, 1), (y.len(), 1))?;
    if alpha == T::ZERO || k == 0 || m == 0 {
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }
        return Ok(());
    }
    let conjugate = mode == ConjTrans::ConjTrans;
    let store = |out: &mut T, sum: T| {
        let v = if alpha == T::ONE {
            sum
        } else {
            KernelScalar::mul_fast(alpha, sum)
        };
        *out = if accum == Accum::Replace { v } else { *out + v };
    };
    let mut row = 0;
    // Keep an independent sum for each row and stream unit-stride lanes.
    // The FMA order along k is identical to the strided path.
    if let (Some(columns), Some(xs), Some(ys)) =
        (a.as_col_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        for out in ys.as_chunks_mut::<LANES>().0 {
            let mut sums = [T::ZERO; LANES];
            for (col, &v) in columns.chunks_exact(m).zip(xs) {
                let entries = &col[row..row + LANES];
                for i in 0..LANES {
                    let a = if conjugate {
                        entries[i].conj()
                    } else {
                        entries[i]
                    };
                    sums[i] = Arithmetic::mul_add(a, v, sums[i]);
                }
            }
            for (dst, s) in out.iter_mut().zip(sums) {
                store(dst, s)
            }
            row += LANES;
        }
    } else if let (Some(rows), Some(xs), Some(ys)) =
        (a.as_row_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        const ROW_LANES: usize = 4;
        for (out, block) in ys
            .as_chunks_mut::<ROW_LANES>()
            .0
            .iter_mut()
            .zip(rows.chunks_exact(ROW_LANES * k))
        {
            let r0 = &block[0..k];
            let r1 = &block[k..2 * k];
            let r2 = &block[2 * k..3 * k];
            let r3 = &block[3 * k..4 * k];
            let mut sums = [T::ZERO; ROW_LANES];
            for j in 0..k {
                let v = xs[j];
                let entries = [r0[j], r1[j], r2[j], r3[j]];
                for i in 0..ROW_LANES {
                    let a = if conjugate {
                        entries[i].conj()
                    } else {
                        entries[i]
                    };
                    sums[i] = Arithmetic::mul_add(a, v, sums[i]);
                }
            }
            for (dst, s) in out.iter_mut().zip(sums) {
                store(dst, s);
            }
            row += ROW_LANES;
        }
        for (dst, rslice) in ys[row..].iter_mut().zip(rows[row * k..].chunks_exact(k)) {
            let mut sum = T::ZERO;
            for (&entry, &v) in rslice.iter().zip(xs) {
                let a = if conjugate { entry.conj() } else { entry };
                sum = Arithmetic::mul_add(a, v, sum);
            }
            store(dst, sum);
        }
        row = m;
    }
    for i in row..m {
        let mut sum = T::ZERO;
        for j in 0..k {
            let v = if conjugate {
                a[(i, j)].conj()
            } else {
                a[(i, j)]
            };
            sum = Arithmetic::mul_add(v, x[j], sum);
        }
        store(&mut y[i], sum);
    }
    Ok(())
}
