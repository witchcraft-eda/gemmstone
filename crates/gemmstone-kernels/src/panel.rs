//! Allocation-free BLAS-1 and BLAS-2 operations for strided panels.
//!
//! Contiguous paths execute explicit SIMD kernels (`NEON` on `aarch64`, runtime-detected
//! `AVX-512F` and `AVX2 + FMA` on `x86_64`) across all four fields (`f32`, `f64`,
//! `Complex<f32>`, `Complex<f64>`), retaining the exact deterministic `j = 0..k` FMA
//! reduction order for every output lane. General strides use a clean scalar fallback.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
use core::any::TypeId;
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
use gemmstone_core::Complex;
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

    if alpha == T::ZERO || x.is_empty() {
        return Ok(());
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if simd_neon::try_axpy(alpha, x, y, false) {
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if simd_x86_avx512::try_axpy(alpha, x, y, false) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma() && simd_x86::try_axpy(alpha, x, y, false) {
        return Ok(());
    }

    for (out, &v) in y.iter_mut().zip(x) {
        *out = Arithmetic::mul_add(alpha, v, *out);
    }

    Ok(())
}

/// Contiguous `y += alpha * conj(x)`, in working precision.
///
/// Used internally by `ger(..., Conj::Yes)` and `syrk`/`herk` small triangular panels.
#[inline]
pub(crate) fn axpy_conj_contiguous<T: KernelScalar>(
    alpha: T,
    x: &[T],
    y: &mut [T],
) -> Result<(), ShapeError> {
    check_shape((x.len(), 1), (y.len(), 1))?;

    if alpha == T::ZERO || x.is_empty() {
        return Ok(());
    }

    if T::IS_REAL {
        return axpy_contiguous(alpha, x, y);
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if simd_neon::try_axpy(alpha, x, y, true) {
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if simd_x86_avx512::try_axpy(alpha, x, y, true) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma() && simd_x86::try_axpy(alpha, x, y, true) {
        return Ok(());
    }

    for (out, &v) in y.iter_mut().zip(x) {
        *out = Arithmetic::mul_add(alpha, v.conj(), *out);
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
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if simd_neon::try_scal(alpha, slice) {
            return;
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if crate::x86::has_avx512f() {
            if simd_x86_avx512::try_scal(alpha, slice) {
                return;
            }
        } else if crate::x86::has_avx2_fma() && simd_x86::try_scal(alpha, slice) {
            return;
        }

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

    if alpha == T::ZERO || x.is_empty() || y.is_empty() {
        return Ok(());
    }

    // Row-major fast path: stream contiguous SIMD axpy across rows of `a`.
    if a.layout().col_stride() == 1
        && let Some(ys) = y.as_slice()
    {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if crate::x86::has_avx512f()
            && simd_x86_avx512::try_ger_row_major(
                alpha,
                x,
                ys,
                conj_y == crate::Conj::Yes && !T::IS_REAL,
                a.reborrow(),
            )
        {
            return Ok(());
        }

        for (i, &xv) in x.iter().enumerate() {
            let scale = KernelScalar::mul_fast(alpha, xv);
            if scale == T::ZERO {
                continue;
            }
            let mut row_view = a.row_mut(i)?;
            let row = row_view.as_mut_slice().expect("unit col stride");
            if conj_y == crate::Conj::Yes {
                axpy_conj_contiguous(scale, ys, row)?;
            } else {
                axpy_contiguous(scale, ys, row)?;
            }
        }
        return Ok(());
    }

    // Column-major fast path: multi-column AVX-512F update reusing `x` across 4 columns.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if a.layout().row_stride() == 1
        && let Some(xs) = x.as_slice()
        && crate::x86::has_avx512f()
        && simd_x86_avx512::try_ger_col_major(
            alpha,
            xs,
            y,
            conj_y == crate::Conj::Yes && !T::IS_REAL,
            a.reborrow(),
        )
    {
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

    let conjugate = mode == ConjTrans::ConjTrans && !T::IS_REAL;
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
    // The FMA order along `k` is identical to the strided path.
    if let (Some(columns), Some(xs), Some(ys)) =
        (a.as_col_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            row = simd_neon::gemv_col_major(columns, m, k, xs, ys, conjugate, accum, alpha);
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if crate::x86::has_avx512f() {
            row = simd_x86_avx512::gemv_col_major(columns, m, k, xs, ys, conjugate, accum, alpha);
        } else if crate::x86::has_avx2_fma() {
            row = simd_x86::gemv_col_major(columns, m, k, xs, ys, conjugate, accum, alpha);
        }

        if row == 0 {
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
                    store(dst, s);
                }
                row += LANES;
            }
        }
    } else if let (Some(rows), Some(xs), Some(ys)) =
        (a.as_row_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            row = simd_neon::gemv_row_major(rows, m, k, xs, ys, conjugate, accum, alpha);
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if crate::x86::has_avx512f() {
            row = simd_x86_avx512::gemv_row_major(rows, m, k, xs, ys, conjugate, accum, alpha);
        } else if crate::x86::has_avx2_fma() {
            row = simd_x86::gemv_row_major(rows, m, k, xs, ys, conjugate, accum, alpha);
        }

        if row == 0 {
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

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_neon {
    use super::*;
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn prefetch_l1(ptr: *const u8) {
        // SAFETY: `prfm pldl1keep` is a non-faulting architectural cache prefetch hint on AArch64.
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{p}]",
                p = in(reg) ptr,
                options(nostack, preserves_flags, readonly)
            );
        }
    }

    #[inline(always)]
    fn store_lane<T: KernelScalar>(dst: &mut T, sum: T, accum: Accum, alpha: T) {
        let v = if alpha == T::ONE {
            sum
        } else {
            KernelScalar::mul_fast(alpha, sum)
        };
        *dst = if accum == Accum::Replace { v } else { *dst + v };
    }

    #[inline]
    pub(super) fn try_axpy<T: KernelScalar>(alpha: T, x: &[T], y: &mut [T], conj_x: bool) -> bool {
        let n = x.len();
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `T == f64`; `x` and `y` have equal length `n`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let xp = x.as_ptr().cast::<f64>();
                let yp = y.as_mut_ptr().cast::<f64>();
                let mut i = 0usize;

                if n >= 16384 {
                    while i + 8 <= n {
                        if (i & 15) == 0 && i + 64 < n {
                            prefetch_l1(xp.add(i + 64).cast());
                            prefetch_l1(yp.add(i + 64).cast());
                        }
                        let y0 = vld1q_f64(yp.add(i));
                        let y1 = vld1q_f64(yp.add(i + 2));
                        let y2 = vld1q_f64(yp.add(i + 4));
                        let y3 = vld1q_f64(yp.add(i + 6));
                        let x0 = vld1q_f64(xp.add(i));
                        let x1 = vld1q_f64(xp.add(i + 2));
                        let x2 = vld1q_f64(xp.add(i + 4));
                        let x3 = vld1q_f64(xp.add(i + 6));
                        vst1q_f64(yp.add(i), vfmaq_n_f64(y0, x0, a));
                        vst1q_f64(yp.add(i + 2), vfmaq_n_f64(y1, x1, a));
                        vst1q_f64(yp.add(i + 4), vfmaq_n_f64(y2, x2, a));
                        vst1q_f64(yp.add(i + 6), vfmaq_n_f64(y3, x3, a));
                        i += 8;
                    }
                } else {
                    while i + 8 <= n {
                        let y0 = vld1q_f64(yp.add(i));
                        let y1 = vld1q_f64(yp.add(i + 2));
                        let y2 = vld1q_f64(yp.add(i + 4));
                        let y3 = vld1q_f64(yp.add(i + 6));
                        let x0 = vld1q_f64(xp.add(i));
                        let x1 = vld1q_f64(xp.add(i + 2));
                        let x2 = vld1q_f64(xp.add(i + 4));
                        let x3 = vld1q_f64(xp.add(i + 6));
                        vst1q_f64(yp.add(i), vfmaq_n_f64(y0, x0, a));
                        vst1q_f64(yp.add(i + 2), vfmaq_n_f64(y1, x1, a));
                        vst1q_f64(yp.add(i + 4), vfmaq_n_f64(y2, x2, a));
                        vst1q_f64(yp.add(i + 6), vfmaq_n_f64(y3, x3, a));
                        i += 8;
                    }
                }

                while i + 2 <= n {
                    let y0 = vld1q_f64(yp.add(i));
                    let x0 = vld1q_f64(xp.add(i));
                    vst1q_f64(yp.add(i), vfmaq_n_f64(y0, x0, a));
                    i += 2;
                }
                while i < n {
                    *yp.add(i) = (*xp.add(i)).mul_add(a, *yp.add(i));
                    i += 1;
                }
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `T == f32`; `x` and `y` have equal length `n`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let xp = x.as_ptr().cast::<f32>();
                let yp = y.as_mut_ptr().cast::<f32>();
                let mut i = 0usize;

                if n >= 32768 {
                    while i + 16 <= n {
                        if (i & 31) == 0 && i + 128 < n {
                            prefetch_l1(xp.add(i + 128).cast());
                            prefetch_l1(yp.add(i + 128).cast());
                        }
                        let y0 = vld1q_f32(yp.add(i));
                        let y1 = vld1q_f32(yp.add(i + 4));
                        let y2 = vld1q_f32(yp.add(i + 8));
                        let y3 = vld1q_f32(yp.add(i + 12));
                        let x0 = vld1q_f32(xp.add(i));
                        let x1 = vld1q_f32(xp.add(i + 4));
                        let x2 = vld1q_f32(xp.add(i + 8));
                        let x3 = vld1q_f32(xp.add(i + 12));
                        vst1q_f32(yp.add(i), vfmaq_n_f32(y0, x0, a));
                        vst1q_f32(yp.add(i + 4), vfmaq_n_f32(y1, x1, a));
                        vst1q_f32(yp.add(i + 8), vfmaq_n_f32(y2, x2, a));
                        vst1q_f32(yp.add(i + 12), vfmaq_n_f32(y3, x3, a));
                        i += 16;
                    }
                } else {
                    while i + 16 <= n {
                        let y0 = vld1q_f32(yp.add(i));
                        let y1 = vld1q_f32(yp.add(i + 4));
                        let y2 = vld1q_f32(yp.add(i + 8));
                        let y3 = vld1q_f32(yp.add(i + 12));
                        let x0 = vld1q_f32(xp.add(i));
                        let x1 = vld1q_f32(xp.add(i + 4));
                        let x2 = vld1q_f32(xp.add(i + 8));
                        let x3 = vld1q_f32(xp.add(i + 12));
                        vst1q_f32(yp.add(i), vfmaq_n_f32(y0, x0, a));
                        vst1q_f32(yp.add(i + 4), vfmaq_n_f32(y1, x1, a));
                        vst1q_f32(yp.add(i + 8), vfmaq_n_f32(y2, x2, a));
                        vst1q_f32(yp.add(i + 12), vfmaq_n_f32(y3, x3, a));
                        i += 16;
                    }
                }

                while i + 4 <= n {
                    let y0 = vld1q_f32(yp.add(i));
                    let x0 = vld1q_f32(xp.add(i));
                    vst1q_f32(yp.add(i), vfmaq_n_f32(y0, x0, a));
                    i += 4;
                }
                while i < n {
                    *yp.add(i) = (*xp.add(i)).mul_add(a, *yp.add(i));
                    i += 1;
                }
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            const {
                assert!(size_of::<Complex<f64>>() == 16);
                assert!(core::mem::offset_of!(Complex<f64>, re) == 0);
                assert!(core::mem::offset_of!(Complex<f64>, im) == 8);
            }
            // SAFETY: `TypeId` proves `T == Complex<f64>`, layout is `#[repr(C)] [f64; 2]`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let a_re = vdupq_n_f64(a.re);
                let a_im = vdupq_n_f64(a.im);
                let sign = vld1q_f64([-1.0_f64, 1.0].as_ptr());
                let conj_sign = vld1q_f64([1.0_f64, -1.0].as_ptr());
                let xp = x.as_ptr().cast::<f64>();
                let yp = y.as_mut_ptr().cast::<f64>();
                for i in 0..n {
                    let mut xv = vld1q_f64(xp.add(i * 2));
                    if conj_x {
                        xv = vmulq_f64(xv, conj_sign);
                    }
                    let xrot = vmulq_f64(vextq_f64::<1>(xv, xv), sign);
                    let mut yv = vld1q_f64(yp.add(i * 2));
                    yv = vfmaq_f64(yv, a_re, xv);
                    yv = vfmaq_f64(yv, a_im, xrot);
                    vst1q_f64(yp.add(i * 2), yv);
                }
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            const {
                assert!(size_of::<Complex<f32>>() == 8);
                assert!(core::mem::offset_of!(Complex<f32>, re) == 0);
                assert!(core::mem::offset_of!(Complex<f32>, im) == 4);
            }
            // SAFETY: `TypeId` proves `T == Complex<f32>`, layout is `#[repr(C)] [f32; 2]`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let a_re = vdupq_n_f32(a.re);
                let a_im = vdupq_n_f32(a.im);
                let sign = vld1q_f32([-1.0_f32, 1.0, -1.0, 1.0].as_ptr());
                let conj_sign = vld1q_f32([1.0_f32, -1.0, 1.0, -1.0].as_ptr());
                let xp = x.as_ptr().cast::<f32>();
                let yp = y.as_mut_ptr().cast::<f32>();
                let mut i = 0usize;
                while i + 2 <= n {
                    let mut xv = vld1q_f32(xp.add(i * 2));
                    if conj_x {
                        xv = vmulq_f32(xv, conj_sign);
                    }
                    let xrot = vmulq_f32(vrev64q_f32(xv), sign);
                    let mut yv = vld1q_f32(yp.add(i * 2));
                    yv = vfmaq_f32(yv, a_re, xv);
                    yv = vfmaq_f32(yv, a_im, xrot);
                    vst1q_f32(yp.add(i * 2), yv);
                    i += 2;
                }
                if i < n {
                    let xv = x[i];
                    let xv = if conj_x { xv.conj() } else { xv };
                    y[i] = Arithmetic::mul_add(alpha, xv, y[i]);
                }
            }
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn try_scal<T: KernelScalar>(alpha: T, slice: &mut [T]) -> bool {
        let n = slice.len();
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `T == f64`; `slice` has length `n`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let p = slice.as_mut_ptr().cast::<f64>();
                let mut i = 0usize;
                while i + 8 <= n {
                    let v0 = vld1q_f64(p.add(i));
                    let v1 = vld1q_f64(p.add(i + 2));
                    let v2 = vld1q_f64(p.add(i + 4));
                    let v3 = vld1q_f64(p.add(i + 6));
                    vst1q_f64(p.add(i), vmulq_n_f64(v0, a));
                    vst1q_f64(p.add(i + 2), vmulq_n_f64(v1, a));
                    vst1q_f64(p.add(i + 4), vmulq_n_f64(v2, a));
                    vst1q_f64(p.add(i + 6), vmulq_n_f64(v3, a));
                    i += 8;
                }
                while i + 2 <= n {
                    vst1q_f64(p.add(i), vmulq_n_f64(vld1q_f64(p.add(i)), a));
                    i += 2;
                }
                while i < n {
                    *p.add(i) *= a;
                    i += 1;
                }
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `T == f32`; `slice` has length `n`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let p = slice.as_mut_ptr().cast::<f32>();
                let mut i = 0usize;
                while i + 16 <= n {
                    let v0 = vld1q_f32(p.add(i));
                    let v1 = vld1q_f32(p.add(i + 4));
                    let v2 = vld1q_f32(p.add(i + 8));
                    let v3 = vld1q_f32(p.add(i + 12));
                    vst1q_f32(p.add(i), vmulq_n_f32(v0, a));
                    vst1q_f32(p.add(i + 4), vmulq_n_f32(v1, a));
                    vst1q_f32(p.add(i + 8), vmulq_n_f32(v2, a));
                    vst1q_f32(p.add(i + 12), vmulq_n_f32(v3, a));
                    i += 16;
                }
                while i + 4 <= n {
                    vst1q_f32(p.add(i), vmulq_n_f32(vld1q_f32(p.add(i)), a));
                    i += 4;
                }
                while i < n {
                    *p.add(i) *= a;
                    i += 1;
                }
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: `TypeId` proves `T == Complex<f64>`, `#[repr(C)] [f64; 2]`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let a_re = vdupq_n_f64(a.re);
                let a_im = vdupq_n_f64(a.im);
                let sign = vld1q_f64([-1.0_f64, 1.0].as_ptr());
                let p = slice.as_mut_ptr().cast::<f64>();
                for i in 0..n {
                    let xv = vld1q_f64(p.add(i * 2));
                    let xrot = vmulq_f64(vextq_f64::<1>(xv, xv), sign);
                    let out = vfmaq_f64(vmulq_f64(a_re, xv), a_im, xrot);
                    vst1q_f64(p.add(i * 2), out);
                }
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: `TypeId` proves `T == Complex<f32>`, `#[repr(C)] [f32; 2]`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let a_re = vdupq_n_f32(a.re);
                let a_im = vdupq_n_f32(a.im);
                let sign = vld1q_f32([-1.0_f32, 1.0, -1.0, 1.0].as_ptr());
                let p = slice.as_mut_ptr().cast::<f32>();
                let mut i = 0usize;
                while i + 2 <= n {
                    let xv = vld1q_f32(p.add(i * 2));
                    let xrot = vmulq_f32(vrev64q_f32(xv), sign);
                    let out = vfmaq_f32(vmulq_f32(a_re, xv), a_im, xrot);
                    vst1q_f32(p.add(i * 2), out);
                    i += 2;
                }
                if i < n {
                    slice[i] = KernelScalar::mul_fast(alpha, slice[i]);
                }
            }
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_col_major<T: KernelScalar>(
        columns: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> usize {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            let mut row = 0usize;
            // SAFETY: `TypeId` proves `T == f64`; `columns` has `m * k` elements and `ys` has `m`.
            unsafe {
                let cp = columns.as_ptr().cast::<f64>();
                let xp = xs.as_ptr().cast::<f64>();
                let do_prefetch = m >= 64;

                // Full 128-byte Apple Silicon cache-line tile (16 f64 lanes per column).
                while row + 16 <= m {
                    let z = vdupq_n_f64(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    let (mut s4, mut s5, mut s6, mut s7) = (z, z, z, z);

                    for j in 0..k {
                        if do_prefetch && j + 4 < k {
                            prefetch_l1(cp.add((j + 4) * m + row).cast());
                        }
                        let col = cp.add(j * m + row);
                        let xv = *xp.add(j);
                        s0 = vfmaq_n_f64(s0, vld1q_f64(col), xv);
                        s1 = vfmaq_n_f64(s1, vld1q_f64(col.add(2)), xv);
                        s2 = vfmaq_n_f64(s2, vld1q_f64(col.add(4)), xv);
                        s3 = vfmaq_n_f64(s3, vld1q_f64(col.add(6)), xv);
                        s4 = vfmaq_n_f64(s4, vld1q_f64(col.add(8)), xv);
                        s5 = vfmaq_n_f64(s5, vld1q_f64(col.add(10)), xv);
                        s6 = vfmaq_n_f64(s6, vld1q_f64(col.add(12)), xv);
                        s7 = vfmaq_n_f64(s7, vld1q_f64(col.add(14)), xv);
                    }

                    let mut tmp = [0.0_f64; 16];
                    vst1q_f64(tmp.as_mut_ptr(), s0);
                    vst1q_f64(tmp.as_mut_ptr().add(2), s1);
                    vst1q_f64(tmp.as_mut_ptr().add(4), s2);
                    vst1q_f64(tmp.as_mut_ptr().add(6), s3);
                    vst1q_f64(tmp.as_mut_ptr().add(8), s4);
                    vst1q_f64(tmp.as_mut_ptr().add(10), s5);
                    vst1q_f64(tmp.as_mut_ptr().add(12), s6);
                    vst1q_f64(tmp.as_mut_ptr().add(14), s7);

                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f64).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }

                    row += 16;
                }

                while row + 8 <= m {
                    let z = vdupq_n_f64(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    for j in 0..k {
                        let col = cp.add(j * m + row);
                        let xv = *xp.add(j);
                        s0 = vfmaq_n_f64(s0, vld1q_f64(col), xv);
                        s1 = vfmaq_n_f64(s1, vld1q_f64(col.add(2)), xv);
                        s2 = vfmaq_n_f64(s2, vld1q_f64(col.add(4)), xv);
                        s3 = vfmaq_n_f64(s3, vld1q_f64(col.add(6)), xv);
                    }
                    let mut tmp = [0.0_f64; 8];
                    vst1q_f64(tmp.as_mut_ptr(), s0);
                    vst1q_f64(tmp.as_mut_ptr().add(2), s1);
                    vst1q_f64(tmp.as_mut_ptr().add(4), s2);
                    vst1q_f64(tmp.as_mut_ptr().add(6), s3);
                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f64).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }
                    row += 8;
                }
            }
            return row;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            let mut row = 0usize;
            // SAFETY: `TypeId` proves `T == f32`; `columns` has `m * k` elements and `ys` has `m`.
            unsafe {
                let cp = columns.as_ptr().cast::<f32>();
                let xp = xs.as_ptr().cast::<f32>();
                let do_prefetch = m >= 128;

                // Full 128-byte Apple Silicon cache-line tile (32 f32 lanes per column).
                while row + 32 <= m {
                    let z = vdupq_n_f32(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    let (mut s4, mut s5, mut s6, mut s7) = (z, z, z, z);

                    for j in 0..k {
                        if do_prefetch && j + 4 < k {
                            prefetch_l1(cp.add((j + 4) * m + row).cast());
                        }
                        let col = cp.add(j * m + row);
                        let xv = *xp.add(j);
                        s0 = vfmaq_n_f32(s0, vld1q_f32(col), xv);
                        s1 = vfmaq_n_f32(s1, vld1q_f32(col.add(4)), xv);
                        s2 = vfmaq_n_f32(s2, vld1q_f32(col.add(8)), xv);
                        s3 = vfmaq_n_f32(s3, vld1q_f32(col.add(12)), xv);
                        s4 = vfmaq_n_f32(s4, vld1q_f32(col.add(16)), xv);
                        s5 = vfmaq_n_f32(s5, vld1q_f32(col.add(20)), xv);
                        s6 = vfmaq_n_f32(s6, vld1q_f32(col.add(24)), xv);
                        s7 = vfmaq_n_f32(s7, vld1q_f32(col.add(28)), xv);
                    }

                    let mut tmp = [0.0_f32; 32];
                    vst1q_f32(tmp.as_mut_ptr(), s0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), s1);
                    vst1q_f32(tmp.as_mut_ptr().add(8), s2);
                    vst1q_f32(tmp.as_mut_ptr().add(12), s3);
                    vst1q_f32(tmp.as_mut_ptr().add(16), s4);
                    vst1q_f32(tmp.as_mut_ptr().add(20), s5);
                    vst1q_f32(tmp.as_mut_ptr().add(24), s6);
                    vst1q_f32(tmp.as_mut_ptr().add(28), s7);

                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f32).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }

                    row += 32;
                }

                while row + 8 <= m {
                    let z = vdupq_n_f32(0.0);
                    let (mut s0, mut s1) = (z, z);
                    for j in 0..k {
                        let col = cp.add(j * m + row);
                        let xv = *xp.add(j);
                        s0 = vfmaq_n_f32(s0, vld1q_f32(col), xv);
                        s1 = vfmaq_n_f32(s1, vld1q_f32(col.add(4)), xv);
                    }
                    let mut tmp = [0.0_f32; 8];
                    vst1q_f32(tmp.as_mut_ptr(), s0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), s1);
                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f32).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }
                    row += 8;
                }
            }
            return row;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            let mut row = 0usize;
            // SAFETY: `TypeId` proves `T == Complex<f64>`, `#[repr(C)] [f64; 2]`.
            unsafe {
                let cp = columns.as_ptr().cast::<f64>();
                let xp = xs.as_ptr().cast::<Complex<f64>>();
                let sign = vld1q_f64([-1.0_f64, 1.0].as_ptr());
                let conj_sign = vld1q_f64([1.0_f64, -1.0].as_ptr());
                let do_prefetch = m >= 32;

                // Full 128-byte cache-line tile (8 Complex<f64> lanes per column).
                while row + 8 <= m {
                    let z = vdupq_n_f64(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    let (mut s4, mut s5, mut s6, mut s7) = (z, z, z, z);

                    for j in 0..k {
                        if do_prefetch && j + 4 < k {
                            prefetch_l1(cp.add((j + 4) * m * 2 + row * 2).cast());
                        }
                        let col = cp.add((j * m + row) * 2);
                        let xj = *xp.add(j);
                        let xr = vdupq_n_f64(xj.re);
                        let xi = vdupq_n_f64(xj.im);
                        let mut a0 = vld1q_f64(col);
                        let mut a1 = vld1q_f64(col.add(2));
                        let mut a2 = vld1q_f64(col.add(4));
                        let mut a3 = vld1q_f64(col.add(6));
                        let mut a4 = vld1q_f64(col.add(8));
                        let mut a5 = vld1q_f64(col.add(10));
                        let mut a6 = vld1q_f64(col.add(12));
                        let mut a7 = vld1q_f64(col.add(14));

                        if conjugate {
                            a0 = vmulq_f64(a0, conj_sign);
                            a1 = vmulq_f64(a1, conj_sign);
                            a2 = vmulq_f64(a2, conj_sign);
                            a3 = vmulq_f64(a3, conj_sign);
                            a4 = vmulq_f64(a4, conj_sign);
                            a5 = vmulq_f64(a5, conj_sign);
                            a6 = vmulq_f64(a6, conj_sign);
                            a7 = vmulq_f64(a7, conj_sign);
                        }

                        s0 = vfmaq_f64(s0, xr, a0);
                        s1 = vfmaq_f64(s1, xr, a1);
                        s2 = vfmaq_f64(s2, xr, a2);
                        s3 = vfmaq_f64(s3, xr, a3);
                        s4 = vfmaq_f64(s4, xr, a4);
                        s5 = vfmaq_f64(s5, xr, a5);
                        s6 = vfmaq_f64(s6, xr, a6);
                        s7 = vfmaq_f64(s7, xr, a7);

                        s0 = vfmaq_f64(s0, xi, vmulq_f64(vextq_f64::<1>(a0, a0), sign));
                        s1 = vfmaq_f64(s1, xi, vmulq_f64(vextq_f64::<1>(a1, a1), sign));
                        s2 = vfmaq_f64(s2, xi, vmulq_f64(vextq_f64::<1>(a2, a2), sign));
                        s3 = vfmaq_f64(s3, xi, vmulq_f64(vextq_f64::<1>(a3, a3), sign));
                        s4 = vfmaq_f64(s4, xi, vmulq_f64(vextq_f64::<1>(a4, a4), sign));
                        s5 = vfmaq_f64(s5, xi, vmulq_f64(vextq_f64::<1>(a5, a5), sign));
                        s6 = vfmaq_f64(s6, xi, vmulq_f64(vextq_f64::<1>(a6, a6), sign));
                        s7 = vfmaq_f64(s7, xi, vmulq_f64(vextq_f64::<1>(a7, a7), sign));
                    }

                    let mut tmp = [0.0_f64; 16];
                    vst1q_f64(tmp.as_mut_ptr(), s0);
                    vst1q_f64(tmp.as_mut_ptr().add(2), s1);
                    vst1q_f64(tmp.as_mut_ptr().add(4), s2);
                    vst1q_f64(tmp.as_mut_ptr().add(6), s3);
                    vst1q_f64(tmp.as_mut_ptr().add(8), s4);
                    vst1q_f64(tmp.as_mut_ptr().add(10), s5);
                    vst1q_f64(tmp.as_mut_ptr().add(12), s6);
                    vst1q_f64(tmp.as_mut_ptr().add(14), s7);

                    for i in 0..8 {
                        let c = Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]);
                        let tval = *(&c as *const Complex<f64>).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }

                    row += 8;
                }

                while row + 4 <= m {
                    let z = vdupq_n_f64(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    for j in 0..k {
                        let col = cp.add((j * m + row) * 2);
                        let xj = *xp.add(j);
                        let xr = vdupq_n_f64(xj.re);
                        let xi = vdupq_n_f64(xj.im);
                        let mut a0 = vld1q_f64(col);
                        let mut a1 = vld1q_f64(col.add(2));
                        let mut a2 = vld1q_f64(col.add(4));
                        let mut a3 = vld1q_f64(col.add(6));
                        if conjugate {
                            a0 = vmulq_f64(a0, conj_sign);
                            a1 = vmulq_f64(a1, conj_sign);
                            a2 = vmulq_f64(a2, conj_sign);
                            a3 = vmulq_f64(a3, conj_sign);
                        }
                        s0 = vfmaq_f64(s0, xr, a0);
                        s0 = vfmaq_f64(s0, xi, vmulq_f64(vextq_f64::<1>(a0, a0), sign));
                        s1 = vfmaq_f64(s1, xr, a1);
                        s1 = vfmaq_f64(s1, xi, vmulq_f64(vextq_f64::<1>(a1, a1), sign));
                        s2 = vfmaq_f64(s2, xr, a2);
                        s2 = vfmaq_f64(s2, xi, vmulq_f64(vextq_f64::<1>(a2, a2), sign));
                        s3 = vfmaq_f64(s3, xr, a3);
                        s3 = vfmaq_f64(s3, xi, vmulq_f64(vextq_f64::<1>(a3, a3), sign));
                    }
                    let mut tmp = [0.0_f64; 8];
                    vst1q_f64(tmp.as_mut_ptr(), s0);
                    vst1q_f64(tmp.as_mut_ptr().add(2), s1);
                    vst1q_f64(tmp.as_mut_ptr().add(4), s2);
                    vst1q_f64(tmp.as_mut_ptr().add(6), s3);
                    for i in 0..4 {
                        let c = Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]);
                        let tval = *(&c as *const Complex<f64>).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }
                    row += 4;
                }
            }
            return row;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            let mut row = 0usize;
            // SAFETY: `TypeId` proves `T == Complex<f32>`, `#[repr(C)] [f32; 2]`.
            unsafe {
                let cp = columns.as_ptr().cast::<f32>();
                let xp = xs.as_ptr().cast::<Complex<f32>>();
                let sign = vld1q_f32([-1.0_f32, 1.0, -1.0, 1.0].as_ptr());
                let conj_sign = vld1q_f32([1.0_f32, -1.0, 1.0, -1.0].as_ptr());
                let do_prefetch = m >= 64;

                while row + 16 <= m {
                    let z = vdupq_n_f32(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    let (mut s4, mut s5, mut s6, mut s7) = (z, z, z, z);

                    for j in 0..k {
                        if do_prefetch && j + 4 < k {
                            prefetch_l1(cp.add((j + 4) * m * 2 + row * 2).cast());
                        }
                        let col = cp.add((j * m + row) * 2);
                        let xj = *xp.add(j);
                        let xr = vdupq_n_f32(xj.re);
                        let xi = vdupq_n_f32(xj.im);
                        let mut a0 = vld1q_f32(col);
                        let mut a1 = vld1q_f32(col.add(4));
                        let mut a2 = vld1q_f32(col.add(8));
                        let mut a3 = vld1q_f32(col.add(12));
                        let mut a4 = vld1q_f32(col.add(16));
                        let mut a5 = vld1q_f32(col.add(20));
                        let mut a6 = vld1q_f32(col.add(24));
                        let mut a7 = vld1q_f32(col.add(28));

                        if conjugate {
                            a0 = vmulq_f32(a0, conj_sign);
                            a1 = vmulq_f32(a1, conj_sign);
                            a2 = vmulq_f32(a2, conj_sign);
                            a3 = vmulq_f32(a3, conj_sign);
                            a4 = vmulq_f32(a4, conj_sign);
                            a5 = vmulq_f32(a5, conj_sign);
                            a6 = vmulq_f32(a6, conj_sign);
                            a7 = vmulq_f32(a7, conj_sign);
                        }

                        s0 = vfmaq_f32(s0, xr, a0);
                        s1 = vfmaq_f32(s1, xr, a1);
                        s2 = vfmaq_f32(s2, xr, a2);
                        s3 = vfmaq_f32(s3, xr, a3);
                        s4 = vfmaq_f32(s4, xr, a4);
                        s5 = vfmaq_f32(s5, xr, a5);
                        s6 = vfmaq_f32(s6, xr, a6);
                        s7 = vfmaq_f32(s7, xr, a7);

                        s0 = vfmaq_f32(s0, xi, vmulq_f32(vrev64q_f32(a0), sign));
                        s1 = vfmaq_f32(s1, xi, vmulq_f32(vrev64q_f32(a1), sign));
                        s2 = vfmaq_f32(s2, xi, vmulq_f32(vrev64q_f32(a2), sign));
                        s3 = vfmaq_f32(s3, xi, vmulq_f32(vrev64q_f32(a3), sign));
                        s4 = vfmaq_f32(s4, xi, vmulq_f32(vrev64q_f32(a4), sign));
                        s5 = vfmaq_f32(s5, xi, vmulq_f32(vrev64q_f32(a5), sign));
                        s6 = vfmaq_f32(s6, xi, vmulq_f32(vrev64q_f32(a6), sign));
                        s7 = vfmaq_f32(s7, xi, vmulq_f32(vrev64q_f32(a7), sign));
                    }

                    let mut tmp = [0.0_f32; 32];
                    vst1q_f32(tmp.as_mut_ptr(), s0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), s1);
                    vst1q_f32(tmp.as_mut_ptr().add(8), s2);
                    vst1q_f32(tmp.as_mut_ptr().add(12), s3);
                    vst1q_f32(tmp.as_mut_ptr().add(16), s4);
                    vst1q_f32(tmp.as_mut_ptr().add(20), s5);
                    vst1q_f32(tmp.as_mut_ptr().add(24), s6);
                    vst1q_f32(tmp.as_mut_ptr().add(28), s7);

                    for i in 0..16 {
                        let c = Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]);
                        let tval = *(&c as *const Complex<f32>).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }

                    row += 16;
                }

                while row + 4 <= m {
                    let z = vdupq_n_f32(0.0);
                    let (mut s0, mut s1) = (z, z);
                    for j in 0..k {
                        let col = cp.add((j * m + row) * 2);
                        let xj = *xp.add(j);
                        let xr = vdupq_n_f32(xj.re);
                        let xi = vdupq_n_f32(xj.im);
                        let mut a0 = vld1q_f32(col);
                        let mut a1 = vld1q_f32(col.add(4));
                        if conjugate {
                            a0 = vmulq_f32(a0, conj_sign);
                            a1 = vmulq_f32(a1, conj_sign);
                        }
                        s0 = vfmaq_f32(s0, xr, a0);
                        s0 = vfmaq_f32(s0, xi, vmulq_f32(vrev64q_f32(a0), sign));
                        s1 = vfmaq_f32(s1, xr, a1);
                        s1 = vfmaq_f32(s1, xi, vmulq_f32(vrev64q_f32(a1), sign));
                    }
                    let mut tmp = [0.0_f32; 8];
                    vst1q_f32(tmp.as_mut_ptr(), s0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), s1);
                    for i in 0..4 {
                        let c = Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]);
                        let tval = *(&c as *const Complex<f32>).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }
                    row += 4;
                }
            }
            return row;
        }
        0
    }

    /// Row-major SIMD `gemv` using in-register transpose so every output lane keeps the exact
    /// deterministic `j = 0..k` FMA accumulation order.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_row_major<T: KernelScalar>(
        rows: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        _conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> usize {
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            let mut row = 0usize;
            // SAFETY: `TypeId` proves `T == f32`; `rows` has `m * k` elements, `xs` has `k`.
            unsafe {
                let rp = rows.as_ptr().cast::<f32>();
                let xp = xs.as_ptr().cast::<f32>();

                // 16-row panel (4 independent NEON accumulators) hides FMA latency while
                // keeping exact deterministic j = 0..k FMA order per output lane.
                while row + 16 <= m {
                    let base = rp.add(row * k);
                    let mut s0 = vdupq_n_f32(0.0);
                    let mut s1 = vdupq_n_f32(0.0);
                    let mut s2 = vdupq_n_f32(0.0);
                    let mut s3 = vdupq_n_f32(0.0);
                    let mut j = 0usize;

                    while j + 4 <= k {
                        let xv = vld1q_f32(xp.add(j));

                        macro_rules! step_4rows {
                            ($acc:ident, $off:expr) => {{
                                let p0 = base.add($off * k + j);
                                let a0 = vld1q_f32(p0);
                                let a1 = vld1q_f32(p0.add(k));
                                let a2 = vld1q_f32(p0.add(2 * k));
                                let a3 = vld1q_f32(p0.add(3 * k));
                                let ab0 = vreinterpretq_f64_f32(vtrn1q_f32(a0, a1));
                                let ab1 = vreinterpretq_f64_f32(vtrn2q_f32(a0, a1));
                                let cd0 = vreinterpretq_f64_f32(vtrn1q_f32(a2, a3));
                                let cd1 = vreinterpretq_f64_f32(vtrn2q_f32(a2, a3));
                                let c0 = vreinterpretq_f32_f64(vzip1q_f64(ab0, cd0));
                                let c1 = vreinterpretq_f32_f64(vzip1q_f64(ab1, cd1));
                                let c2 = vreinterpretq_f32_f64(vzip2q_f64(ab0, cd0));
                                let c3 = vreinterpretq_f32_f64(vzip2q_f64(ab1, cd1));
                                $acc = vfmaq_laneq_f32::<0>($acc, c0, xv);
                                $acc = vfmaq_laneq_f32::<1>($acc, c1, xv);
                                $acc = vfmaq_laneq_f32::<2>($acc, c2, xv);
                                $acc = vfmaq_laneq_f32::<3>($acc, c3, xv);
                            }};
                        }

                        step_4rows!(s0, 0);
                        step_4rows!(s1, 4);
                        step_4rows!(s2, 8);
                        step_4rows!(s3, 12);

                        j += 4;
                    }

                    let mut tmp = [0.0_f32; 16];
                    vst1q_f32(tmp.as_mut_ptr(), s0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), s1);
                    vst1q_f32(tmp.as_mut_ptr().add(8), s2);
                    vst1q_f32(tmp.as_mut_ptr().add(12), s3);

                    while j < k {
                        let xv = *xp.add(j);
                        for (i, slot) in tmp.iter_mut().enumerate() {
                            *slot = (*base.add(i * k + j)).mul_add(xv, *slot);
                        }
                        j += 1;
                    }

                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f32).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }

                    row += 16;
                }

                while row + 4 <= m {
                    let r0 = rp.add(row * k);
                    let r1 = rp.add((row + 1) * k);
                    let r2 = rp.add((row + 2) * k);
                    let r3 = rp.add((row + 3) * k);
                    let mut sums = vdupq_n_f32(0.0);
                    let mut j = 0usize;
                    while j + 4 <= k {
                        let a0 = vld1q_f32(r0.add(j));
                        let a1 = vld1q_f32(r1.add(j));
                        let a2 = vld1q_f32(r2.add(j));
                        let a3 = vld1q_f32(r3.add(j));
                        let ab0 = vreinterpretq_f64_f32(vtrn1q_f32(a0, a1));
                        let ab1 = vreinterpretq_f64_f32(vtrn2q_f32(a0, a1));
                        let cd0 = vreinterpretq_f64_f32(vtrn1q_f32(a2, a3));
                        let cd1 = vreinterpretq_f64_f32(vtrn2q_f32(a2, a3));
                        let c0 = vreinterpretq_f32_f64(vzip1q_f64(ab0, cd0));
                        let c1 = vreinterpretq_f32_f64(vzip1q_f64(ab1, cd1));
                        let c2 = vreinterpretq_f32_f64(vzip2q_f64(ab0, cd0));
                        let c3 = vreinterpretq_f32_f64(vzip2q_f64(ab1, cd1));
                        let xv = vld1q_f32(xp.add(j));
                        sums = vfmaq_laneq_f32::<0>(sums, c0, xv);
                        sums = vfmaq_laneq_f32::<1>(sums, c1, xv);
                        sums = vfmaq_laneq_f32::<2>(sums, c2, xv);
                        sums = vfmaq_laneq_f32::<3>(sums, c3, xv);
                        j += 4;
                    }
                    let mut tmp = [0.0_f32; 4];
                    vst1q_f32(tmp.as_mut_ptr(), sums);
                    while j < k {
                        let xv = *xp.add(j);
                        tmp[0] = (*r0.add(j)).mul_add(xv, tmp[0]);
                        tmp[1] = (*r1.add(j)).mul_add(xv, tmp[1]);
                        tmp[2] = (*r2.add(j)).mul_add(xv, tmp[2]);
                        tmp[3] = (*r3.add(j)).mul_add(xv, tmp[3]);
                        j += 1;
                    }
                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f32).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }
                    row += 4;
                }
            }
            return row;
        }
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            let mut row = 0usize;
            // SAFETY: `TypeId` proves `T == f64`; `rows` has `m * k` elements, `xs` has `k`.
            unsafe {
                let rp = rows.as_ptr().cast::<f64>();
                let xp = xs.as_ptr().cast::<f64>();

                // 8-row panel (4 independent NEON accumulators) saturates Apple Silicon FMA
                // pipes while keeping exact deterministic j = 0..k FMA order per row.
                while row + 8 <= m {
                    let r0 = rp.add(row * k);
                    let r1 = rp.add((row + 1) * k);
                    let r2 = rp.add((row + 2) * k);
                    let r3 = rp.add((row + 3) * k);
                    let r4 = rp.add((row + 4) * k);
                    let r5 = rp.add((row + 5) * k);
                    let r6 = rp.add((row + 6) * k);
                    let r7 = rp.add((row + 7) * k);
                    let mut s01 = vdupq_n_f64(0.0);
                    let mut s23 = vdupq_n_f64(0.0);
                    let mut s45 = vdupq_n_f64(0.0);
                    let mut s67 = vdupq_n_f64(0.0);
                    let mut j = 0usize;

                    while j + 2 <= k {
                        if (j & 15) == 0 && j + 32 < k {
                            prefetch_l1(r0.add(j + 32).cast());
                            prefetch_l1(r1.add(j + 32).cast());
                            prefetch_l1(r2.add(j + 32).cast());
                            prefetch_l1(r3.add(j + 32).cast());
                            prefetch_l1(r4.add(j + 32).cast());
                            prefetch_l1(r5.add(j + 32).cast());
                            prefetch_l1(r6.add(j + 32).cast());
                            prefetch_l1(r7.add(j + 32).cast());
                        }
                        let a0 = vld1q_f64(r0.add(j));
                        let a1 = vld1q_f64(r1.add(j));
                        let a2 = vld1q_f64(r2.add(j));
                        let a3 = vld1q_f64(r3.add(j));
                        let a4 = vld1q_f64(r4.add(j));
                        let a5 = vld1q_f64(r5.add(j));
                        let a6 = vld1q_f64(r6.add(j));
                        let a7 = vld1q_f64(r7.add(j));
                        let xv = vld1q_f64(xp.add(j));

                        s01 = vfmaq_laneq_f64::<0>(s01, vzip1q_f64(a0, a1), xv);
                        s23 = vfmaq_laneq_f64::<0>(s23, vzip1q_f64(a2, a3), xv);
                        s45 = vfmaq_laneq_f64::<0>(s45, vzip1q_f64(a4, a5), xv);
                        s67 = vfmaq_laneq_f64::<0>(s67, vzip1q_f64(a6, a7), xv);

                        s01 = vfmaq_laneq_f64::<1>(s01, vzip2q_f64(a0, a1), xv);
                        s23 = vfmaq_laneq_f64::<1>(s23, vzip2q_f64(a2, a3), xv);
                        s45 = vfmaq_laneq_f64::<1>(s45, vzip2q_f64(a4, a5), xv);
                        s67 = vfmaq_laneq_f64::<1>(s67, vzip2q_f64(a6, a7), xv);

                        j += 2;
                    }

                    let mut tmp = [0.0_f64; 8];
                    vst1q_f64(tmp.as_mut_ptr(), s01);
                    vst1q_f64(tmp.as_mut_ptr().add(2), s23);
                    vst1q_f64(tmp.as_mut_ptr().add(4), s45);
                    vst1q_f64(tmp.as_mut_ptr().add(6), s67);

                    while j < k {
                        let xv = *xp.add(j);
                        tmp[0] = (*r0.add(j)).mul_add(xv, tmp[0]);
                        tmp[1] = (*r1.add(j)).mul_add(xv, tmp[1]);
                        tmp[2] = (*r2.add(j)).mul_add(xv, tmp[2]);
                        tmp[3] = (*r3.add(j)).mul_add(xv, tmp[3]);
                        tmp[4] = (*r4.add(j)).mul_add(xv, tmp[4]);
                        tmp[5] = (*r5.add(j)).mul_add(xv, tmp[5]);
                        tmp[6] = (*r6.add(j)).mul_add(xv, tmp[6]);
                        tmp[7] = (*r7.add(j)).mul_add(xv, tmp[7]);
                        j += 1;
                    }

                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f64).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }

                    row += 8;
                }

                while row + 4 <= m {
                    let r0 = rp.add(row * k);
                    let r1 = rp.add((row + 1) * k);
                    let r2 = rp.add((row + 2) * k);
                    let r3 = rp.add((row + 3) * k);
                    let mut s01 = vdupq_n_f64(0.0);
                    let mut s23 = vdupq_n_f64(0.0);
                    let mut j = 0usize;
                    while j + 2 <= k {
                        let a0 = vld1q_f64(r0.add(j));
                        let a1 = vld1q_f64(r1.add(j));
                        let a2 = vld1q_f64(r2.add(j));
                        let a3 = vld1q_f64(r3.add(j));
                        let xv = vld1q_f64(xp.add(j));
                        s01 = vfmaq_laneq_f64::<0>(s01, vzip1q_f64(a0, a1), xv);
                        s23 = vfmaq_laneq_f64::<0>(s23, vzip1q_f64(a2, a3), xv);
                        s01 = vfmaq_laneq_f64::<1>(s01, vzip2q_f64(a0, a1), xv);
                        s23 = vfmaq_laneq_f64::<1>(s23, vzip2q_f64(a2, a3), xv);
                        j += 2;
                    }
                    let mut tmp = [0.0_f64; 4];
                    vst1q_f64(tmp.as_mut_ptr(), s01);
                    vst1q_f64(tmp.as_mut_ptr().add(2), s23);
                    while j < k {
                        let xv = *xp.add(j);
                        tmp[0] = (*r0.add(j)).mul_add(xv, tmp[0]);
                        tmp[1] = (*r1.add(j)).mul_add(xv, tmp[1]);
                        tmp[2] = (*r2.add(j)).mul_add(xv, tmp[2]);
                        tmp[3] = (*r3.add(j)).mul_add(xv, tmp[3]);
                        j += 1;
                    }
                    for (i, &val) in tmp.iter().enumerate() {
                        let tval = *(&val as *const f64).cast::<T>();
                        store_lane(&mut ys[row + i], tval, accum, alpha);
                    }
                    row += 4;
                }
            }
            return row;
        }
        0
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_x86 {
    use super::*;
    use core::arch::x86_64::*;

    #[inline(always)]
    fn store_lane<T: KernelScalar>(dst: &mut T, sum: T, accum: Accum, alpha: T) {
        let v = if alpha == T::ONE {
            sum
        } else {
            KernelScalar::mul_fast(alpha, sum)
        };
        *dst = if accum == Accum::Replace { v } else { *dst + v };
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
        let n = x.len();
        // SAFETY: Caller verified AVX2+FMA; `x` and `y` have equal length `n`.
        unsafe {
            let av = _mm256_set1_pd(alpha);
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                let yv = _mm256_loadu_pd(yp.add(i));
                let xv = _mm256_loadu_pd(xp.add(i));
                _mm256_storeu_pd(yp.add(i), _mm256_fmadd_pd(av, xv, yv));
                i += 4;
            }
            while i < n {
                *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len();
        // SAFETY: Caller verified AVX2+FMA; `x` and `y` have equal length `n`.
        unsafe {
            let av = _mm256_set1_ps(alpha);
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                let yv = _mm256_loadu_ps(yp.add(i));
                let xv = _mm256_loadu_ps(xp.add(i));
                _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(av, xv, yv));
                i += 8;
            }
            while i < n {
                *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_c64(
        alpha: Complex<f64>,
        x: &[Complex<f64>],
        y: &mut [Complex<f64>],
        conj: bool,
    ) {
        let n = x.len();
        // SAFETY: Caller verified AVX2+FMA; `Complex<f64>` is `repr(C) [f64; 2]`.
        unsafe {
            let a_re = _mm256_set1_pd(alpha.re);
            let a_im = _mm256_set1_pd(alpha.im);
            let sign = _mm256_loadu_pd([-0.0_f64, 0.0, -0.0, 0.0].as_ptr());
            let conj_mask = _mm256_loadu_pd([0.0_f64, -0.0, 0.0, -0.0].as_ptr());
            let xp = x.as_ptr().cast::<f64>();
            let yp = y.as_mut_ptr().cast::<f64>();
            let mut i = 0usize;
            while i + 2 <= n {
                let mut xv = _mm256_loadu_pd(xp.add(i * 2));
                if conj {
                    xv = _mm256_xor_pd(xv, conj_mask);
                }
                let xrot = _mm256_xor_pd(_mm256_permute_pd::<0b0101>(xv), sign);
                let mut yv = _mm256_loadu_pd(yp.add(i * 2));
                yv = _mm256_fmadd_pd(a_re, xv, yv);
                yv = _mm256_fmadd_pd(a_im, xrot, yv);
                _mm256_storeu_pd(yp.add(i * 2), yv);
                i += 2;
            }
            if i < n {
                let xv = if conj { x[i].conj() } else { x[i] };
                y[i] = Arithmetic::mul_add(alpha, xv, y[i]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_c32(
        alpha: Complex<f32>,
        x: &[Complex<f32>],
        y: &mut [Complex<f32>],
        conj: bool,
    ) {
        let n = x.len();
        // SAFETY: Caller verified AVX2+FMA; `Complex<f32>` is `repr(C) [f32; 2]`.
        unsafe {
            let a_re = _mm256_set1_ps(alpha.re);
            let a_im = _mm256_set1_ps(alpha.im);
            let sign = _mm256_loadu_ps([-0.0_f32, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0].as_ptr());
            let conj_mask =
                _mm256_loadu_ps([0.0_f32, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0].as_ptr());
            let xp = x.as_ptr().cast::<f32>();
            let yp = y.as_mut_ptr().cast::<f32>();
            let mut i = 0usize;
            while i + 4 <= n {
                let mut xv = _mm256_loadu_ps(xp.add(i * 2));
                if conj {
                    xv = _mm256_xor_ps(xv, conj_mask);
                }
                let xrot = _mm256_xor_ps(_mm256_permute_ps::<0xB1>(xv), sign);
                let mut yv = _mm256_loadu_ps(yp.add(i * 2));
                yv = _mm256_fmadd_ps(a_re, xv, yv);
                yv = _mm256_fmadd_ps(a_im, xrot, yv);
                _mm256_storeu_ps(yp.add(i * 2), yv);
                i += 4;
            }
            while i < n {
                let xv = if conj { x[i].conj() } else { x[i] };
                y[i] = Arithmetic::mul_add(alpha, xv, y[i]);
                i += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_axpy<T: KernelScalar>(alpha: T, x: &[T], y: &mut [T], conj_x: bool) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f64>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f64>(), y.len());
                axpy_f64(a, xs, ys);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f32>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f32>(), y.len());
                axpy_f32(a, xs, ys);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<Complex<f64>>(), x.len());
                let ys =
                    core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<Complex<f64>>(), y.len());
                axpy_c64(a, xs, ys, conj_x);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<Complex<f32>>(), x.len());
                let ys =
                    core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<Complex<f32>>(), y.len());
                axpy_c32(a, xs, ys, conj_x);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn scal_f64(alpha: f64, slice: &mut [f64]) {
        let n = slice.len();
        // SAFETY: Caller verified AVX2+FMA; `slice` has length `n`.
        unsafe {
            let av = _mm256_set1_pd(alpha);
            let p = slice.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                _mm256_storeu_pd(p.add(i), _mm256_mul_pd(av, _mm256_loadu_pd(p.add(i))));
                i += 4;
            }
            while i < n {
                *p.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn scal_f32(alpha: f32, slice: &mut [f32]) {
        let n = slice.len();
        // SAFETY: Caller verified AVX2+FMA; `slice` has length `n`.
        unsafe {
            let av = _mm256_set1_ps(alpha);
            let p = slice.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(av, _mm256_loadu_ps(p.add(i))));
                i += 8;
            }
            while i < n {
                *p.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn scal_c64(alpha: Complex<f64>, slice: &mut [Complex<f64>]) {
        let n = slice.len();
        // SAFETY: Caller verified AVX2+FMA; `Complex<f64>` is `repr(C) [f64; 2]`.
        unsafe {
            let a_re = _mm256_set1_pd(alpha.re);
            let a_im = _mm256_set1_pd(alpha.im);
            let p = slice.as_mut_ptr().cast::<f64>();
            let mut i = 0usize;
            while i + 2 <= n {
                let xv = _mm256_loadu_pd(p.add(i * 2));
                let x_p = _mm256_permute_pd::<0b0101>(xv);
                let out = _mm256_fmaddsub_pd(a_re, xv, _mm256_mul_pd(a_im, x_p));
                _mm256_storeu_pd(p.add(i * 2), out);
                i += 2;
            }
            if i < n {
                slice[i] = KernelScalar::mul_fast(alpha, slice[i]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn scal_c32(alpha: Complex<f32>, slice: &mut [Complex<f32>]) {
        let n = slice.len();
        // SAFETY: Caller verified AVX2+FMA; `Complex<f32>` is `repr(C) [f32; 2]`.
        unsafe {
            let a_re = _mm256_set1_ps(alpha.re);
            let a_im = _mm256_set1_ps(alpha.im);
            let p = slice.as_mut_ptr().cast::<f32>();
            let mut i = 0usize;
            while i + 4 <= n {
                let xv = _mm256_loadu_ps(p.add(i * 2));
                let x_p = _mm256_permute_ps::<0xB1>(xv);
                let out = _mm256_fmaddsub_ps(a_re, xv, _mm256_mul_ps(a_im, x_p));
                _mm256_storeu_ps(p.add(i * 2), out);
                i += 4;
            }
            while i < n {
                slice[i] = KernelScalar::mul_fast(alpha, slice[i]);
                i += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_scal<T: KernelScalar>(alpha: T, slice: &mut [T]) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let s =
                    core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f64>(), slice.len());
                scal_f64(a, s);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let s =
                    core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), slice.len());
                scal_f32(a, s);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let s = core::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().cast::<Complex<f64>>(),
                    slice.len(),
                );
                scal_c64(a, s);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let s = core::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().cast::<Complex<f32>>(),
                    slice.len(),
                );
                scal_c32(a, s);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_col_f64(
        columns: &[f64],
        m: usize,
        k: usize,
        xs: &[f64],
        ys: &mut [f64],
        accum: Accum,
        alpha: f64,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified AVX2+FMA; `columns` has `m * k` elements, `ys` has `m`.
        unsafe {
            let cp = columns.as_ptr();
            let xp = xs.as_ptr();
            while row + 8 <= m {
                let z = _mm256_setzero_pd();
                let (mut s0, mut s1) = (z, z);
                for j in 0..k {
                    let col = cp.add(j * m + row);
                    let xv = _mm256_set1_pd(*xp.add(j));
                    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(col), xv, s0);
                    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(col.add(4)), xv, s1);
                }
                let mut tmp = [0.0_f64; 8];
                _mm256_storeu_pd(tmp.as_mut_ptr(), s0);
                _mm256_storeu_pd(tmp.as_mut_ptr().add(4), s1);
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 8;
            }
        }
        row
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_col_f32(
        columns: &[f32],
        m: usize,
        k: usize,
        xs: &[f32],
        ys: &mut [f32],
        accum: Accum,
        alpha: f32,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified AVX2+FMA; `columns` has `m * k` elements, `ys` has `m`.
        unsafe {
            let cp = columns.as_ptr();
            let xp = xs.as_ptr();
            while row + 8 <= m {
                let mut s0 = _mm256_setzero_ps();
                for j in 0..k {
                    let col = cp.add(j * m + row);
                    let xv = _mm256_set1_ps(*xp.add(j));
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(col), xv, s0);
                }
                let mut tmp = [0.0_f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), s0);
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 8;
            }
        }
        row
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_col_c64(
        columns: &[Complex<f64>],
        m: usize,
        k: usize,
        xs: &[Complex<f64>],
        ys: &mut [Complex<f64>],
        conjugate: bool,
        accum: Accum,
        alpha: Complex<f64>,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified AVX2+FMA; `Complex<f64>` is `repr(C) [f64; 2]`.
        unsafe {
            let cp = columns.as_ptr().cast::<f64>();
            let sign = _mm256_loadu_pd([-0.0_f64, 0.0, -0.0, 0.0].as_ptr());
            let conj_mask = _mm256_loadu_pd([0.0_f64, -0.0, 0.0, -0.0].as_ptr());
            while row + 4 <= m {
                let z = _mm256_setzero_pd();
                let (mut s0, mut s1) = (z, z);
                for (j, &xj) in xs.iter().enumerate().take(k) {
                    let col = cp.add((j * m + row) * 2);
                    let xr = _mm256_set1_pd(xj.re);
                    let xi = _mm256_set1_pd(xj.im);
                    let mut a0 = _mm256_loadu_pd(col);
                    let mut a1 = _mm256_loadu_pd(col.add(4));
                    if conjugate {
                        a0 = _mm256_xor_pd(a0, conj_mask);
                        a1 = _mm256_xor_pd(a1, conj_mask);
                    }
                    s0 = _mm256_fmadd_pd(xr, a0, s0);
                    s0 = _mm256_fmadd_pd(
                        xi,
                        _mm256_xor_pd(_mm256_permute_pd::<0b0101>(a0), sign),
                        s0,
                    );
                    s1 = _mm256_fmadd_pd(xr, a1, s1);
                    s1 = _mm256_fmadd_pd(
                        xi,
                        _mm256_xor_pd(_mm256_permute_pd::<0b0101>(a1), sign),
                        s1,
                    );
                }
                let mut tmp = [0.0_f64; 8];
                _mm256_storeu_pd(tmp.as_mut_ptr(), s0);
                _mm256_storeu_pd(tmp.as_mut_ptr().add(4), s1);
                for i in 0..4 {
                    store_lane(
                        &mut ys[row + i],
                        Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]),
                        accum,
                        alpha,
                    );
                }
                row += 4;
            }
        }
        row
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_col_c32(
        columns: &[Complex<f32>],
        m: usize,
        k: usize,
        xs: &[Complex<f32>],
        ys: &mut [Complex<f32>],
        conjugate: bool,
        accum: Accum,
        alpha: Complex<f32>,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified AVX2+FMA; `Complex<f32>` is `repr(C) [f32; 2]`.
        unsafe {
            let cp = columns.as_ptr().cast::<f32>();
            let sign = _mm256_loadu_ps([-0.0_f32, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0].as_ptr());
            let conj_mask =
                _mm256_loadu_ps([0.0_f32, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0].as_ptr());
            while row + 4 <= m {
                let mut s0 = _mm256_setzero_ps();
                for (j, &xj) in xs.iter().enumerate().take(k) {
                    let col = cp.add((j * m + row) * 2);
                    let xr = _mm256_set1_ps(xj.re);
                    let xi = _mm256_set1_ps(xj.im);
                    let mut a0 = _mm256_loadu_ps(col);
                    if conjugate {
                        a0 = _mm256_xor_ps(a0, conj_mask);
                    }
                    s0 = _mm256_fmadd_ps(xr, a0, s0);
                    s0 =
                        _mm256_fmadd_ps(xi, _mm256_xor_ps(_mm256_permute_ps::<0xB1>(a0), sign), s0);
                }
                let mut tmp = [0.0_f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), s0);
                for i in 0..4 {
                    store_lane(
                        &mut ys[row + i],
                        Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]),
                        accum,
                        alpha,
                    );
                }
                row += 4;
            }
        }
        row
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_col_major<T: KernelScalar>(
        columns: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> usize {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let cs = core::slice::from_raw_parts(columns.as_ptr().cast::<f64>(), columns.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f64>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f64>(), ys.len());
                return gemv_col_f64(cs, m, k, xv, yv, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let cs = core::slice::from_raw_parts(columns.as_ptr().cast::<f32>(), columns.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f32>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f32>(), ys.len());
                return gemv_col_f32(cs, m, k, xv, yv, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let cs = core::slice::from_raw_parts(
                    columns.as_ptr().cast::<Complex<f64>>(),
                    columns.len(),
                );
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f64>>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(
                    ys.as_mut_ptr().cast::<Complex<f64>>(),
                    ys.len(),
                );
                return gemv_col_c64(cs, m, k, xv, yv, conjugate, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let cs = core::slice::from_raw_parts(
                    columns.as_ptr().cast::<Complex<f32>>(),
                    columns.len(),
                );
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f32>>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(
                    ys.as_mut_ptr().cast::<Complex<f32>>(),
                    ys.len(),
                );
                return gemv_col_c32(cs, m, k, xv, yv, conjugate, accum, a);
            }
        }
        0
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_row_f64(
        rows: &[f64],
        m: usize,
        k: usize,
        xs: &[f64],
        ys: &mut [f64],
        accum: Accum,
        alpha: f64,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified AVX2+FMA; `rows` has `m * k` elements, `xs` has `k`, `ys` has `m`.
        unsafe {
            let rp = rows.as_ptr();
            let xp = xs.as_ptr();
            while row + 4 <= m {
                let r0 = rp.add(row * k);
                let r1 = rp.add((row + 1) * k);
                let r2 = rp.add((row + 2) * k);
                let r3 = rp.add((row + 3) * k);
                let mut sums = _mm256_setzero_pd();
                let mut j = 0usize;
                while j + 4 <= k {
                    // Transpose 4x4 block in-register to keep exact j = 0..k FMA order.
                    let a0 = _mm256_loadu_pd(r0.add(j));
                    let a1 = _mm256_loadu_pd(r1.add(j));
                    let a2 = _mm256_loadu_pd(r2.add(j));
                    let a3 = _mm256_loadu_pd(r3.add(j));
                    let t0 = _mm256_unpacklo_pd(a0, a1);
                    let t1 = _mm256_unpackhi_pd(a0, a1);
                    let t2 = _mm256_unpacklo_pd(a2, a3);
                    let t3 = _mm256_unpackhi_pd(a2, a3);
                    let c0 = _mm256_permute2f128_pd::<0x20>(t0, t2);
                    let c1 = _mm256_permute2f128_pd::<0x20>(t1, t3);
                    let c2 = _mm256_permute2f128_pd::<0x31>(t0, t2);
                    let c3 = _mm256_permute2f128_pd::<0x31>(t1, t3);
                    sums = _mm256_fmadd_pd(c0, _mm256_set1_pd(*xp.add(j)), sums);
                    sums = _mm256_fmadd_pd(c1, _mm256_set1_pd(*xp.add(j + 1)), sums);
                    sums = _mm256_fmadd_pd(c2, _mm256_set1_pd(*xp.add(j + 2)), sums);
                    sums = _mm256_fmadd_pd(c3, _mm256_set1_pd(*xp.add(j + 3)), sums);
                    j += 4;
                }
                let mut tmp = [0.0_f64; 4];
                _mm256_storeu_pd(tmp.as_mut_ptr(), sums);
                while j < k {
                    let xv = *xp.add(j);
                    tmp[0] = (*r0.add(j)).mul_add(xv, tmp[0]);
                    tmp[1] = (*r1.add(j)).mul_add(xv, tmp[1]);
                    tmp[2] = (*r2.add(j)).mul_add(xv, tmp[2]);
                    tmp[3] = (*r3.add(j)).mul_add(xv, tmp[3]);
                    j += 1;
                }
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 4;
            }
        }
        row
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_row_major<T: KernelScalar>(
        rows: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        _conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> usize {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<f64>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f64>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f64>(), ys.len());
                return gemv_row_f64(rs, m, k, xv, yv, accum, a);
            }
        }
        0
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_x86_avx512 {
    use super::*;
    use crate::x86::{
        transpose_4x4_c64_avx512, transpose_8x8_f64_avx512, transpose_16x16_f32_avx512,
    };
    use core::arch::x86_64::*;

    #[inline(always)]
    fn store_lane<T: KernelScalar>(dst: &mut T, sum: T, accum: Accum, alpha: T) {
        let v = if alpha == T::ONE {
            sum
        } else {
            KernelScalar::mul_fast(alpha, sum)
        };
        *dst = if accum == Accum::Replace { v } else { *dst + v };
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
        let n = x.len();
        // SAFETY: Caller verified `has_avx512f()`; `x` and `y` have equal length `n`.
        unsafe {
            let av = _mm512_set1_pd(alpha);
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut i = 0usize;
            while i + 32 <= n {
                let y0 = _mm512_loadu_pd(yp.add(i));
                let y1 = _mm512_loadu_pd(yp.add(i + 8));
                let y2 = _mm512_loadu_pd(yp.add(i + 16));
                let y3 = _mm512_loadu_pd(yp.add(i + 24));
                let x0 = _mm512_loadu_pd(xp.add(i));
                let x1 = _mm512_loadu_pd(xp.add(i + 8));
                let x2 = _mm512_loadu_pd(xp.add(i + 16));
                let x3 = _mm512_loadu_pd(xp.add(i + 24));
                _mm512_storeu_pd(yp.add(i), _mm512_fmadd_pd(av, x0, y0));
                _mm512_storeu_pd(yp.add(i + 8), _mm512_fmadd_pd(av, x1, y1));
                _mm512_storeu_pd(yp.add(i + 16), _mm512_fmadd_pd(av, x2, y2));
                _mm512_storeu_pd(yp.add(i + 24), _mm512_fmadd_pd(av, x3, y3));
                i += 32;
            }
            while i + 8 <= n {
                let y0 = _mm512_loadu_pd(yp.add(i));
                let x0 = _mm512_loadu_pd(xp.add(i));
                _mm512_storeu_pd(yp.add(i), _mm512_fmadd_pd(av, x0, y0));
                i += 8;
            }
            while i < n {
                *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len();
        // SAFETY: Caller verified `has_avx512f()`; `x` and `y` have equal length `n`.
        unsafe {
            let av = _mm512_set1_ps(alpha);
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut i = 0usize;
            while i + 64 <= n {
                let y0 = _mm512_loadu_ps(yp.add(i));
                let y1 = _mm512_loadu_ps(yp.add(i + 16));
                let y2 = _mm512_loadu_ps(yp.add(i + 32));
                let y3 = _mm512_loadu_ps(yp.add(i + 48));
                let x0 = _mm512_loadu_ps(xp.add(i));
                let x1 = _mm512_loadu_ps(xp.add(i + 16));
                let x2 = _mm512_loadu_ps(xp.add(i + 32));
                let x3 = _mm512_loadu_ps(xp.add(i + 48));
                _mm512_storeu_ps(yp.add(i), _mm512_fmadd_ps(av, x0, y0));
                _mm512_storeu_ps(yp.add(i + 16), _mm512_fmadd_ps(av, x1, y1));
                _mm512_storeu_ps(yp.add(i + 32), _mm512_fmadd_ps(av, x2, y2));
                _mm512_storeu_ps(yp.add(i + 48), _mm512_fmadd_ps(av, x3, y3));
                i += 64;
            }
            while i + 16 <= n {
                let y0 = _mm512_loadu_ps(yp.add(i));
                let x0 = _mm512_loadu_ps(xp.add(i));
                _mm512_storeu_ps(yp.add(i), _mm512_fmadd_ps(av, x0, y0));
                i += 16;
            }
            while i < n {
                *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn axpy_c64(
        alpha: Complex<f64>,
        x: &[Complex<f64>],
        y: &mut [Complex<f64>],
        conj: bool,
    ) {
        let n = x.len();
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f64>` is `repr(C) [f64; 2]`.
        unsafe {
            let a_re = _mm512_set1_pd(alpha.re);
            let a_im = _mm512_set1_pd(alpha.im);
            let conj_mask = _mm512_set_epi64(i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0);
            let xp = x.as_ptr().cast::<f64>();
            let yp = y.as_mut_ptr().cast::<f64>();
            let mut i = 0usize;
            while i + 8 <= n {
                let mut x0 = _mm512_loadu_pd(xp.add(i * 2));
                let mut x1 = _mm512_loadu_pd(xp.add((i + 4) * 2));
                if conj {
                    x0 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(x0), conj_mask));
                    x1 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(x1), conj_mask));
                }
                let x0_p = _mm512_permute_pd::<0x55>(x0);
                let x1_p = _mm512_permute_pd::<0x55>(x1);
                let mut y0 = _mm512_loadu_pd(yp.add(i * 2));
                let mut y1 = _mm512_loadu_pd(yp.add((i + 4) * 2));
                y0 = _mm512_fmaddsub_pd(a_im, x0_p, y0);
                y1 = _mm512_fmaddsub_pd(a_im, x1_p, y1);
                y0 = _mm512_fmaddsub_pd(a_re, x0, y0);
                y1 = _mm512_fmaddsub_pd(a_re, x1, y1);
                _mm512_storeu_pd(yp.add(i * 2), y0);
                _mm512_storeu_pd(yp.add((i + 4) * 2), y1);
                i += 8;
            }
            while i + 4 <= n {
                let mut x0 = _mm512_loadu_pd(xp.add(i * 2));
                if conj {
                    x0 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(x0), conj_mask));
                }
                let x0_p = _mm512_permute_pd::<0x55>(x0);
                let mut y0 = _mm512_loadu_pd(yp.add(i * 2));
                y0 = _mm512_fmaddsub_pd(a_im, x0_p, y0);
                y0 = _mm512_fmaddsub_pd(a_re, x0, y0);
                _mm512_storeu_pd(yp.add(i * 2), y0);
                i += 4;
            }
            while i < n {
                let xv = if conj { x[i].conj() } else { x[i] };
                y[i] = Arithmetic::mul_add(alpha, xv, y[i]);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn axpy_c32(
        alpha: Complex<f32>,
        x: &[Complex<f32>],
        y: &mut [Complex<f32>],
        conj: bool,
    ) {
        let n = x.len();
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f32>` is `repr(C) [f32; 2]`.
        unsafe {
            let a_re = _mm512_set1_ps(alpha.re);
            let a_im = _mm512_set1_ps(alpha.im);
            let conj_mask = _mm512_set_epi32(
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
            );
            let xp = x.as_ptr().cast::<f32>();
            let yp = y.as_mut_ptr().cast::<f32>();
            let mut i = 0usize;
            while i + 16 <= n {
                let mut x0 = _mm512_loadu_ps(xp.add(i * 2));
                let mut x1 = _mm512_loadu_ps(xp.add((i + 8) * 2));
                if conj {
                    x0 = _mm512_castsi512_ps(_mm512_xor_si512(
                        _mm512_castpd_si512(_mm512_castps_pd(x0)),
                        conj_mask,
                    ));
                    x1 = _mm512_castsi512_ps(_mm512_xor_si512(
                        _mm512_castpd_si512(_mm512_castps_pd(x1)),
                        conj_mask,
                    ));
                }
                let x0_p = _mm512_permute_ps::<0xB1>(x0);
                let x1_p = _mm512_permute_ps::<0xB1>(x1);
                let mut y0 = _mm512_loadu_ps(yp.add(i * 2));
                let mut y1 = _mm512_loadu_ps(yp.add((i + 8) * 2));
                y0 = _mm512_fmaddsub_ps(a_im, x0_p, y0);
                y1 = _mm512_fmaddsub_ps(a_im, x1_p, y1);
                y0 = _mm512_fmaddsub_ps(a_re, x0, y0);
                y1 = _mm512_fmaddsub_ps(a_re, x1, y1);
                _mm512_storeu_ps(yp.add(i * 2), y0);
                _mm512_storeu_ps(yp.add((i + 8) * 2), y1);
                i += 16;
            }
            while i + 8 <= n {
                let mut x0 = _mm512_loadu_ps(xp.add(i * 2));
                if conj {
                    x0 = _mm512_castsi512_ps(_mm512_xor_si512(
                        _mm512_castpd_si512(_mm512_castps_pd(x0)),
                        conj_mask,
                    ));
                }
                let x0_p = _mm512_permute_ps::<0xB1>(x0);
                let mut y0 = _mm512_loadu_ps(yp.add(i * 2));
                y0 = _mm512_fmaddsub_ps(a_im, x0_p, y0);
                y0 = _mm512_fmaddsub_ps(a_re, x0, y0);
                _mm512_storeu_ps(yp.add(i * 2), y0);
                i += 8;
            }
            while i < n {
                let xv = if conj { x[i].conj() } else { x[i] };
                y[i] = Arithmetic::mul_add(alpha, xv, y[i]);
                i += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_axpy<T: KernelScalar>(alpha: T, x: &[T], y: &mut [T], conj_x: bool) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f64>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f64>(), y.len());
                axpy_f64(a, xs, ys);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f32>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f32>(), y.len());
                axpy_f32(a, xs, ys);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<Complex<f64>>(), x.len());
                let ys =
                    core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<Complex<f64>>(), y.len());
                axpy_c64(a, xs, ys, conj_x);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<Complex<f32>>(), x.len());
                let ys =
                    core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<Complex<f32>>(), y.len());
                axpy_c32(a, xs, ys, conj_x);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn scal_f64(alpha: f64, slice: &mut [f64]) {
        let n = slice.len();
        // SAFETY: Caller verified `has_avx512f()`; `slice` has length `n`.
        unsafe {
            let av = _mm512_set1_pd(alpha);
            let p = slice.as_mut_ptr();
            let mut i = 0usize;
            while i + 32 <= n {
                _mm512_storeu_pd(p.add(i), _mm512_mul_pd(av, _mm512_loadu_pd(p.add(i))));
                _mm512_storeu_pd(
                    p.add(i + 8),
                    _mm512_mul_pd(av, _mm512_loadu_pd(p.add(i + 8))),
                );
                _mm512_storeu_pd(
                    p.add(i + 16),
                    _mm512_mul_pd(av, _mm512_loadu_pd(p.add(i + 16))),
                );
                _mm512_storeu_pd(
                    p.add(i + 24),
                    _mm512_mul_pd(av, _mm512_loadu_pd(p.add(i + 24))),
                );
                i += 32;
            }
            while i + 8 <= n {
                _mm512_storeu_pd(p.add(i), _mm512_mul_pd(av, _mm512_loadu_pd(p.add(i))));
                i += 8;
            }
            while i < n {
                *p.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn scal_f32(alpha: f32, slice: &mut [f32]) {
        let n = slice.len();
        // SAFETY: Caller verified `has_avx512f()`; `slice` has length `n`.
        unsafe {
            let av = _mm512_set1_ps(alpha);
            let p = slice.as_mut_ptr();
            let mut i = 0usize;
            while i + 64 <= n {
                _mm512_storeu_ps(p.add(i), _mm512_mul_ps(av, _mm512_loadu_ps(p.add(i))));
                _mm512_storeu_ps(
                    p.add(i + 16),
                    _mm512_mul_ps(av, _mm512_loadu_ps(p.add(i + 16))),
                );
                _mm512_storeu_ps(
                    p.add(i + 32),
                    _mm512_mul_ps(av, _mm512_loadu_ps(p.add(i + 32))),
                );
                _mm512_storeu_ps(
                    p.add(i + 48),
                    _mm512_mul_ps(av, _mm512_loadu_ps(p.add(i + 48))),
                );
                i += 64;
            }
            while i + 16 <= n {
                _mm512_storeu_ps(p.add(i), _mm512_mul_ps(av, _mm512_loadu_ps(p.add(i))));
                i += 16;
            }
            while i < n {
                *p.add(i) *= alpha;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn scal_c64(alpha: Complex<f64>, slice: &mut [Complex<f64>]) {
        let n = slice.len();
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f64>` is `repr(C) [f64; 2]`.
        unsafe {
            let a_re = _mm512_set1_pd(alpha.re);
            let a_im = _mm512_set1_pd(alpha.im);
            let p = slice.as_mut_ptr().cast::<f64>();
            let mut i = 0usize;
            while i + 8 <= n {
                let x0 = _mm512_loadu_pd(p.add(i * 2));
                let x1 = _mm512_loadu_pd(p.add((i + 4) * 2));
                let out0 = _mm512_fmaddsub_pd(
                    a_re,
                    x0,
                    _mm512_mul_pd(a_im, _mm512_permute_pd::<0x55>(x0)),
                );
                let out1 = _mm512_fmaddsub_pd(
                    a_re,
                    x1,
                    _mm512_mul_pd(a_im, _mm512_permute_pd::<0x55>(x1)),
                );
                _mm512_storeu_pd(p.add(i * 2), out0);
                _mm512_storeu_pd(p.add((i + 4) * 2), out1);
                i += 8;
            }
            while i + 4 <= n {
                let x0 = _mm512_loadu_pd(p.add(i * 2));
                let out0 = _mm512_fmaddsub_pd(
                    a_re,
                    x0,
                    _mm512_mul_pd(a_im, _mm512_permute_pd::<0x55>(x0)),
                );
                _mm512_storeu_pd(p.add(i * 2), out0);
                i += 4;
            }
            while i < n {
                slice[i] = KernelScalar::mul_fast(alpha, slice[i]);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn scal_c32(alpha: Complex<f32>, slice: &mut [Complex<f32>]) {
        let n = slice.len();
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f32>` is `repr(C) [f32; 2]`.
        unsafe {
            let a_re = _mm512_set1_ps(alpha.re);
            let a_im = _mm512_set1_ps(alpha.im);
            let p = slice.as_mut_ptr().cast::<f32>();
            let mut i = 0usize;
            while i + 16 <= n {
                let x0 = _mm512_loadu_ps(p.add(i * 2));
                let x1 = _mm512_loadu_ps(p.add((i + 8) * 2));
                let out0 = _mm512_fmaddsub_ps(
                    a_re,
                    x0,
                    _mm512_mul_ps(a_im, _mm512_permute_ps::<0xB1>(x0)),
                );
                let out1 = _mm512_fmaddsub_ps(
                    a_re,
                    x1,
                    _mm512_mul_ps(a_im, _mm512_permute_ps::<0xB1>(x1)),
                );
                _mm512_storeu_ps(p.add(i * 2), out0);
                _mm512_storeu_ps(p.add((i + 8) * 2), out1);
                i += 16;
            }
            while i + 8 <= n {
                let x0 = _mm512_loadu_ps(p.add(i * 2));
                let out0 = _mm512_fmaddsub_ps(
                    a_re,
                    x0,
                    _mm512_mul_ps(a_im, _mm512_permute_ps::<0xB1>(x0)),
                );
                _mm512_storeu_ps(p.add(i * 2), out0);
                i += 8;
            }
            while i < n {
                slice[i] = KernelScalar::mul_fast(alpha, slice[i]);
                i += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_scal<T: KernelScalar>(alpha: T, slice: &mut [T]) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let s =
                    core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f64>(), slice.len());
                scal_f64(a, s);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let s =
                    core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), slice.len());
                scal_f32(a, s);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let s = core::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().cast::<Complex<f64>>(),
                    slice.len(),
                );
                scal_c64(a, s);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let s = core::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().cast::<Complex<f32>>(),
                    slice.len(),
                );
                scal_c32(a, s);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn ger4_f64(
        s: [f64; 4],
        vec: &[f64],
        p0: *mut f64,
        p1: *mut f64,
        p2: *mut f64,
        p3: *mut f64,
    ) {
        let len = vec.len();
        // SAFETY: Caller verified `has_avx512f()` and 4 disjoint writable lanes of length `len`.
        unsafe {
            let vp = vec.as_ptr();
            let s0 = _mm512_set1_pd(s[0]);
            let s1 = _mm512_set1_pd(s[1]);
            let s2 = _mm512_set1_pd(s[2]);
            let s3 = _mm512_set1_pd(s[3]);
            let mut j = 0usize;
            while j + 8 <= len {
                let v = _mm512_loadu_pd(vp.add(j));
                _mm512_storeu_pd(
                    p0.add(j),
                    _mm512_fmadd_pd(s0, v, _mm512_loadu_pd(p0.add(j))),
                );
                _mm512_storeu_pd(
                    p1.add(j),
                    _mm512_fmadd_pd(s1, v, _mm512_loadu_pd(p1.add(j))),
                );
                _mm512_storeu_pd(
                    p2.add(j),
                    _mm512_fmadd_pd(s2, v, _mm512_loadu_pd(p2.add(j))),
                );
                _mm512_storeu_pd(
                    p3.add(j),
                    _mm512_fmadd_pd(s3, v, _mm512_loadu_pd(p3.add(j))),
                );
                j += 8;
            }
            while j < len {
                let v = *vp.add(j);
                *p0.add(j) = s[0].mul_add(v, *p0.add(j));
                *p1.add(j) = s[1].mul_add(v, *p1.add(j));
                *p2.add(j) = s[2].mul_add(v, *p2.add(j));
                *p3.add(j) = s[3].mul_add(v, *p3.add(j));
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn ger4_f32(
        s: [f32; 4],
        vec: &[f32],
        p0: *mut f32,
        p1: *mut f32,
        p2: *mut f32,
        p3: *mut f32,
    ) {
        let len = vec.len();
        // SAFETY: Caller verified `has_avx512f()` and 4 disjoint writable lanes of length `len`.
        unsafe {
            let vp = vec.as_ptr();
            let s0 = _mm512_set1_ps(s[0]);
            let s1 = _mm512_set1_ps(s[1]);
            let s2 = _mm512_set1_ps(s[2]);
            let s3 = _mm512_set1_ps(s[3]);
            let mut j = 0usize;
            while j + 16 <= len {
                let v = _mm512_loadu_ps(vp.add(j));
                _mm512_storeu_ps(
                    p0.add(j),
                    _mm512_fmadd_ps(s0, v, _mm512_loadu_ps(p0.add(j))),
                );
                _mm512_storeu_ps(
                    p1.add(j),
                    _mm512_fmadd_ps(s1, v, _mm512_loadu_ps(p1.add(j))),
                );
                _mm512_storeu_ps(
                    p2.add(j),
                    _mm512_fmadd_ps(s2, v, _mm512_loadu_ps(p2.add(j))),
                );
                _mm512_storeu_ps(
                    p3.add(j),
                    _mm512_fmadd_ps(s3, v, _mm512_loadu_ps(p3.add(j))),
                );
                j += 16;
            }
            while j < len {
                let v = *vp.add(j);
                *p0.add(j) = s[0].mul_add(v, *p0.add(j));
                *p1.add(j) = s[1].mul_add(v, *p1.add(j));
                *p2.add(j) = s[2].mul_add(v, *p2.add(j));
                *p3.add(j) = s[3].mul_add(v, *p3.add(j));
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ger4_c64(
        s: [Complex<f64>; 4],
        vec: &[Complex<f64>],
        conj_vec: bool,
        p0: *mut Complex<f64>,
        p1: *mut Complex<f64>,
        p2: *mut Complex<f64>,
        p3: *mut Complex<f64>,
    ) {
        let len = vec.len();
        // SAFETY: Caller verified `has_avx512f()`, `Complex<f64>` is `repr(C) [f64; 2]`, and
        // all 4 destination slices are disjoint and writable for `len` elements.
        unsafe {
            let vp = vec.as_ptr().cast::<f64>();
            let conj_mask = _mm512_set_epi64(i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0);
            let s0r = _mm512_set1_pd(s[0].re);
            let s0i = _mm512_set1_pd(s[0].im);
            let s1r = _mm512_set1_pd(s[1].re);
            let s1i = _mm512_set1_pd(s[1].im);
            let s2r = _mm512_set1_pd(s[2].re);
            let s2i = _mm512_set1_pd(s[2].im);
            let s3r = _mm512_set1_pd(s[3].re);
            let s3i = _mm512_set1_pd(s[3].im);
            let (q0, q1, q2, q3) = (
                p0.cast::<f64>(),
                p1.cast::<f64>(),
                p2.cast::<f64>(),
                p3.cast::<f64>(),
            );
            let mut j = 0usize;
            while j + 4 <= len {
                let mut v = _mm512_loadu_pd(vp.add(j * 2));
                if conj_vec {
                    v = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), conj_mask));
                }
                let vp_rot = _mm512_permute_pd::<0x55>(v);
                macro_rules! upd {
                    ($q:ident, $sr:ident, $si:ident) => {{
                        let cur = _mm512_loadu_pd($q.add(j * 2));
                        let t = _mm512_fmaddsub_pd($si, vp_rot, cur);
                        _mm512_storeu_pd($q.add(j * 2), _mm512_fmaddsub_pd($sr, v, t));
                    }};
                }
                upd!(q0, s0r, s0i);
                upd!(q1, s1r, s1i);
                upd!(q2, s2r, s2i);
                upd!(q3, s3r, s3i);
                j += 4;
            }
            while j < len {
                let v = if conj_vec { vec[j].conj() } else { vec[j] };
                *p0.add(j) = Arithmetic::mul_add(s[0], v, *p0.add(j));
                *p1.add(j) = Arithmetic::mul_add(s[1], v, *p1.add(j));
                *p2.add(j) = Arithmetic::mul_add(s[2], v, *p2.add(j));
                *p3.add(j) = Arithmetic::mul_add(s[3], v, *p3.add(j));
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ger4_c32(
        s: [Complex<f32>; 4],
        vec: &[Complex<f32>],
        conj_vec: bool,
        p0: *mut Complex<f32>,
        p1: *mut Complex<f32>,
        p2: *mut Complex<f32>,
        p3: *mut Complex<f32>,
    ) {
        let len = vec.len();
        // SAFETY: Caller verified `has_avx512f()`, `Complex<f32>` is `repr(C) [f32; 2]`, and
        // all 4 destination slices are disjoint and writable for `len` elements.
        unsafe {
            let vp = vec.as_ptr().cast::<f32>();
            let conj_mask = _mm512_set_epi32(
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
            );
            let s0r = _mm512_set1_ps(s[0].re);
            let s0i = _mm512_set1_ps(s[0].im);
            let s1r = _mm512_set1_ps(s[1].re);
            let s1i = _mm512_set1_ps(s[1].im);
            let s2r = _mm512_set1_ps(s[2].re);
            let s2i = _mm512_set1_ps(s[2].im);
            let s3r = _mm512_set1_ps(s[3].re);
            let s3i = _mm512_set1_ps(s[3].im);
            let (q0, q1, q2, q3) = (
                p0.cast::<f32>(),
                p1.cast::<f32>(),
                p2.cast::<f32>(),
                p3.cast::<f32>(),
            );
            let mut j = 0usize;
            while j + 8 <= len {
                let mut v = _mm512_loadu_ps(vp.add(j * 2));
                if conj_vec {
                    v = _mm512_castsi512_ps(_mm512_xor_si512(
                        _mm512_castpd_si512(_mm512_castps_pd(v)),
                        conj_mask,
                    ));
                }
                let vp_rot = _mm512_permute_ps::<0xB1>(v);
                macro_rules! upd {
                    ($q:ident, $sr:ident, $si:ident) => {{
                        let cur = _mm512_loadu_ps($q.add(j * 2));
                        let t = _mm512_fmaddsub_ps($si, vp_rot, cur);
                        _mm512_storeu_ps($q.add(j * 2), _mm512_fmaddsub_ps($sr, v, t));
                    }};
                }
                upd!(q0, s0r, s0i);
                upd!(q1, s1r, s1i);
                upd!(q2, s2r, s2i);
                upd!(q3, s3r, s3i);
                j += 8;
            }
            while j < len {
                let v = if conj_vec { vec[j].conj() } else { vec[j] };
                *p0.add(j) = Arithmetic::mul_add(s[0], v, *p0.add(j));
                *p1.add(j) = Arithmetic::mul_add(s[1], v, *p1.add(j));
                *p2.add(j) = Arithmetic::mul_add(s[2], v, *p2.add(j));
                *p3.add(j) = Arithmetic::mul_add(s[3], v, *p3.add(j));
                j += 1;
            }
        }
    }

    #[inline]
    unsafe fn dispatch_ger4<T: KernelScalar>(
        scales: [T; 4],
        vec: &[T],
        conj_vec: bool,
        ptrs: [*mut T; 4],
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()` and 4 disjoint writable lanes; `T == f64`.
            unsafe {
                let s = *(&scales as *const [T; 4]).cast::<[f64; 4]>();
                let vs = core::slice::from_raw_parts(vec.as_ptr().cast::<f64>(), vec.len());
                ger4_f64(
                    s,
                    vs,
                    ptrs[0].cast(),
                    ptrs[1].cast(),
                    ptrs[2].cast(),
                    ptrs[3].cast(),
                );
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()` and 4 disjoint writable lanes; `T == f32`.
            unsafe {
                let s = *(&scales as *const [T; 4]).cast::<[f32; 4]>();
                let vs = core::slice::from_raw_parts(vec.as_ptr().cast::<f32>(), vec.len());
                ger4_f32(
                    s,
                    vs,
                    ptrs[0].cast(),
                    ptrs[1].cast(),
                    ptrs[2].cast(),
                    ptrs[3].cast(),
                );
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx512f()` and 4 disjoint writable lanes; `T == Complex<f64>`.
            unsafe {
                let s = *(&scales as *const [T; 4]).cast::<[Complex<f64>; 4]>();
                let vs =
                    core::slice::from_raw_parts(vec.as_ptr().cast::<Complex<f64>>(), vec.len());
                ger4_c64(
                    s,
                    vs,
                    conj_vec,
                    ptrs[0].cast(),
                    ptrs[1].cast(),
                    ptrs[2].cast(),
                    ptrs[3].cast(),
                );
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx512f()` and 4 disjoint writable lanes; `T == Complex<f32>`.
            unsafe {
                let s = *(&scales as *const [T; 4]).cast::<[Complex<f32>; 4]>();
                let vs =
                    core::slice::from_raw_parts(vec.as_ptr().cast::<Complex<f32>>(), vec.len());
                ger4_c32(
                    s,
                    vs,
                    conj_vec,
                    ptrs[0].cast(),
                    ptrs[1].cast(),
                    ptrs[2].cast(),
                    ptrs[3].cast(),
                );
            }
            return true;
        }
        false
    }

    pub(super) fn try_ger_row_major<T: KernelScalar>(
        alpha: T,
        x: VectorView<'_, T>,
        ys: &[T],
        conj_y: bool,
        mut a: MatrixViewMut<'_, T>,
    ) -> bool {
        let m = x.len();
        let rs = a.strides().0;
        let base = a.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= m {
            let s = [
                KernelScalar::mul_fast(alpha, x[i]),
                KernelScalar::mul_fast(alpha, x[i + 1]),
                KernelScalar::mul_fast(alpha, x[i + 2]),
                KernelScalar::mul_fast(alpha, x[i + 3]),
            ];
            if s.contains(&T::ZERO) {
                for (off, &scale) in s.iter().enumerate() {
                    if scale == T::ZERO {
                        continue;
                    }
                    let mut row_view = a.row_mut(i + off).expect("in-bounds row");
                    let row = row_view.as_mut_slice().expect("unit col stride");
                    if conj_y {
                        let _ = axpy_conj_contiguous(scale, ys, row);
                    } else {
                        let _ = axpy_contiguous(scale, ys, row);
                    }
                }
            } else {
                // SAFETY: `MatrixViewMut` guarantees injective non-overlapping rows with `cs == 1`
                // and `i + 4 <= m`; each row pointer is valid for `ys.len()` writable elements.
                let ok = unsafe {
                    let ptrs = [
                        base.offset((i as isize) * rs),
                        base.offset(((i + 1) as isize) * rs),
                        base.offset(((i + 2) as isize) * rs),
                        base.offset(((i + 3) as isize) * rs),
                    ];
                    dispatch_ger4(s, ys, conj_y, ptrs)
                };
                if !ok {
                    return false;
                }
            }
            i += 4;
        }
        while i < m {
            let scale = KernelScalar::mul_fast(alpha, x[i]);
            if scale != T::ZERO {
                let mut row_view = a.row_mut(i).expect("in-bounds row");
                let row = row_view.as_mut_slice().expect("unit col stride");
                if conj_y {
                    let _ = axpy_conj_contiguous(scale, ys, row);
                } else {
                    let _ = axpy_contiguous(scale, ys, row);
                }
            }
            i += 1;
        }
        true
    }

    pub(super) fn try_ger_col_major<T: KernelScalar>(
        alpha: T,
        xs: &[T],
        y: VectorView<'_, T>,
        conj_y: bool,
        mut a: MatrixViewMut<'_, T>,
    ) -> bool {
        let n = y.len();
        let cs = a.strides().1;
        let base = a.as_mut_ptr();
        let mut j = 0usize;
        while j + 4 <= n {
            let yv = |idx: usize| if conj_y { y[idx].conj() } else { y[idx] };
            let s = [
                KernelScalar::mul_fast(alpha, yv(j)),
                KernelScalar::mul_fast(alpha, yv(j + 1)),
                KernelScalar::mul_fast(alpha, yv(j + 2)),
                KernelScalar::mul_fast(alpha, yv(j + 3)),
            ];
            if s.contains(&T::ZERO) {
                for (off, &scale) in s.iter().enumerate() {
                    if scale == T::ZERO {
                        continue;
                    }
                    let mut col_view = a.column_mut(j + off).expect("in-bounds col");
                    let col = col_view.as_mut_slice().expect("unit row stride");
                    let _ = axpy_contiguous(scale, xs, col);
                }
            } else {
                // SAFETY: `MatrixViewMut` guarantees injective non-overlapping columns with `rs == 1`
                // and `j + 4 <= n`; each column pointer is valid for `xs.len()` writable elements.
                let ok = unsafe {
                    let ptrs = [
                        base.offset((j as isize) * cs),
                        base.offset(((j + 1) as isize) * cs),
                        base.offset(((j + 2) as isize) * cs),
                        base.offset(((j + 3) as isize) * cs),
                    ];
                    dispatch_ger4(s, xs, false, ptrs)
                };
                if !ok {
                    return false;
                }
            }
            j += 4;
        }
        while j < n {
            let v = if conj_y { y[j].conj() } else { y[j] };
            let scale = KernelScalar::mul_fast(alpha, v);
            if scale != T::ZERO {
                let mut col_view = a.column_mut(j).expect("in-bounds col");
                let col = col_view.as_mut_slice().expect("unit row stride");
                let _ = axpy_contiguous(scale, xs, col);
            }
            j += 1;
        }
        true
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn gemv_col_f64(
        columns: &[f64],
        m: usize,
        k: usize,
        xs: &[f64],
        ys: &mut [f64],
        accum: Accum,
        alpha: f64,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `columns` has `m * k` elements, `ys` has `m`.
        unsafe {
            let cp = columns.as_ptr();
            let xp = xs.as_ptr();
            while row + 32 <= m {
                let z = _mm512_setzero_pd();
                let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                let mut j = 0usize;
                while j + 1 < k {
                    let col0 = cp.add(j * m + row);
                    let x0 = _mm512_set1_pd(*xp.add(j));
                    s0 = _mm512_fmadd_pd(_mm512_loadu_pd(col0), x0, s0);
                    s1 = _mm512_fmadd_pd(_mm512_loadu_pd(col0.add(8)), x0, s1);
                    s2 = _mm512_fmadd_pd(_mm512_loadu_pd(col0.add(16)), x0, s2);
                    s3 = _mm512_fmadd_pd(_mm512_loadu_pd(col0.add(24)), x0, s3);

                    let col1 = cp.add((j + 1) * m + row);
                    let x1 = _mm512_set1_pd(*xp.add(j + 1));
                    s0 = _mm512_fmadd_pd(_mm512_loadu_pd(col1), x1, s0);
                    s1 = _mm512_fmadd_pd(_mm512_loadu_pd(col1.add(8)), x1, s1);
                    s2 = _mm512_fmadd_pd(_mm512_loadu_pd(col1.add(16)), x1, s2);
                    s3 = _mm512_fmadd_pd(_mm512_loadu_pd(col1.add(24)), x1, s3);
                    j += 2;
                }
                if j < k {
                    let col = cp.add(j * m + row);
                    let xv = _mm512_set1_pd(*xp.add(j));
                    s0 = _mm512_fmadd_pd(_mm512_loadu_pd(col), xv, s0);
                    s1 = _mm512_fmadd_pd(_mm512_loadu_pd(col.add(8)), xv, s1);
                    s2 = _mm512_fmadd_pd(_mm512_loadu_pd(col.add(16)), xv, s2);
                    s3 = _mm512_fmadd_pd(_mm512_loadu_pd(col.add(24)), xv, s3);
                }
                let mut tmp = [0.0_f64; 32];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(8), s1);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(16), s2);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(24), s3);
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 32;
            }
            while row + 8 <= m {
                let mut s0 = _mm512_setzero_pd();
                for j in 0..k {
                    let col = cp.add(j * m + row);
                    let xv = _mm512_set1_pd(*xp.add(j));
                    s0 = _mm512_fmadd_pd(_mm512_loadu_pd(col), xv, s0);
                }
                let mut tmp = [0.0_f64; 8];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 8;
            }
        }
        row
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn gemv_col_f32(
        columns: &[f32],
        m: usize,
        k: usize,
        xs: &[f32],
        ys: &mut [f32],
        accum: Accum,
        alpha: f32,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `columns` has `m * k` elements, `ys` has `m`.
        unsafe {
            let cp = columns.as_ptr();
            let xp = xs.as_ptr();
            while row + 64 <= m {
                let z = _mm512_setzero_ps();
                let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                let mut j = 0usize;
                while j + 1 < k {
                    let col0 = cp.add(j * m + row);
                    let x0 = _mm512_set1_ps(*xp.add(j));
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(col0), x0, s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(col0.add(16)), x0, s1);
                    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(col0.add(32)), x0, s2);
                    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(col0.add(48)), x0, s3);

                    let col1 = cp.add((j + 1) * m + row);
                    let x1 = _mm512_set1_ps(*xp.add(j + 1));
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(col1), x1, s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(col1.add(16)), x1, s1);
                    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(col1.add(32)), x1, s2);
                    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(col1.add(48)), x1, s3);
                    j += 2;
                }
                if j < k {
                    let col = cp.add(j * m + row);
                    let xv = _mm512_set1_ps(*xp.add(j));
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(col), xv, s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(col.add(16)), xv, s1);
                    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(col.add(32)), xv, s2);
                    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(col.add(48)), xv, s3);
                }
                let mut tmp = [0.0_f32; 64];
                _mm512_storeu_ps(tmp.as_mut_ptr(), s0);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), s1);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(32), s2);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(48), s3);
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 64;
            }
            while row + 16 <= m {
                let mut s0 = _mm512_setzero_ps();
                for j in 0..k {
                    let col = cp.add(j * m + row);
                    let xv = _mm512_set1_ps(*xp.add(j));
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(col), xv, s0);
                }
                let mut tmp = [0.0_f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), s0);
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 16;
            }
        }
        row
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_col_c64(
        columns: &[Complex<f64>],
        m: usize,
        k: usize,
        xs: &[Complex<f64>],
        ys: &mut [Complex<f64>],
        conjugate: bool,
        accum: Accum,
        alpha: Complex<f64>,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f64>` is `repr(C) [f64; 2]`.
        unsafe {
            let cp = columns.as_ptr().cast::<f64>();
            let conj_mask = _mm512_set_epi64(i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0);
            while row + 16 <= m {
                let z = _mm512_setzero_pd();
                let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                for (j, &xj) in xs.iter().enumerate().take(k) {
                    let col = cp.add((j * m + row) * 2);
                    let xr = _mm512_set1_pd(xj.re);
                    let xi = _mm512_set1_pd(xj.im);
                    let mut a0 = _mm512_loadu_pd(col);
                    let mut a1 = _mm512_loadu_pd(col.add(8));
                    let mut a2 = _mm512_loadu_pd(col.add(16));
                    let mut a3 = _mm512_loadu_pd(col.add(24));
                    if conjugate {
                        a0 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(a0),
                            conj_mask,
                        ));
                        a1 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(a1),
                            conj_mask,
                        ));
                        a2 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(a2),
                            conj_mask,
                        ));
                        a3 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(a3),
                            conj_mask,
                        ));
                    }
                    s0 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(a0), s0);
                    s1 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(a1), s1);
                    s2 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(a2), s2);
                    s3 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(a3), s3);
                    s0 = _mm512_fmaddsub_pd(xr, a0, s0);
                    s1 = _mm512_fmaddsub_pd(xr, a1, s1);
                    s2 = _mm512_fmaddsub_pd(xr, a2, s2);
                    s3 = _mm512_fmaddsub_pd(xr, a3, s3);
                }
                let mut tmp = [0.0_f64; 32];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(8), s1);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(16), s2);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(24), s3);
                for i in 0..16 {
                    store_lane(
                        &mut ys[row + i],
                        Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]),
                        accum,
                        alpha,
                    );
                }
                row += 16;
            }
            while row + 4 <= m {
                let mut s0 = _mm512_setzero_pd();
                for (j, &xj) in xs.iter().enumerate().take(k) {
                    let col = cp.add((j * m + row) * 2);
                    let xr = _mm512_set1_pd(xj.re);
                    let xi = _mm512_set1_pd(xj.im);
                    let mut a0 = _mm512_loadu_pd(col);
                    if conjugate {
                        a0 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(a0),
                            conj_mask,
                        ));
                    }
                    s0 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(a0), s0);
                    s0 = _mm512_fmaddsub_pd(xr, a0, s0);
                }
                let mut tmp = [0.0_f64; 8];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                for i in 0..4 {
                    store_lane(
                        &mut ys[row + i],
                        Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]),
                        accum,
                        alpha,
                    );
                }
                row += 4;
            }
        }
        row
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_col_c32(
        columns: &[Complex<f32>],
        m: usize,
        k: usize,
        xs: &[Complex<f32>],
        ys: &mut [Complex<f32>],
        conjugate: bool,
        accum: Accum,
        alpha: Complex<f32>,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f32>` is `repr(C) [f32; 2]`.
        unsafe {
            let cp = columns.as_ptr().cast::<f32>();
            let conj_mask = _mm512_set_epi32(
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
            );
            while row + 32 <= m {
                let z = _mm512_setzero_ps();
                let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                for (j, &xj) in xs.iter().enumerate().take(k) {
                    let col = cp.add((j * m + row) * 2);
                    let xr = _mm512_set1_ps(xj.re);
                    let xi = _mm512_set1_ps(xj.im);
                    let mut a0 = _mm512_loadu_ps(col);
                    let mut a1 = _mm512_loadu_ps(col.add(16));
                    let mut a2 = _mm512_loadu_ps(col.add(32));
                    let mut a3 = _mm512_loadu_ps(col.add(48));
                    if conjugate {
                        a0 = _mm512_castsi512_ps(_mm512_xor_si512(
                            _mm512_castpd_si512(_mm512_castps_pd(a0)),
                            conj_mask,
                        ));
                        a1 = _mm512_castsi512_ps(_mm512_xor_si512(
                            _mm512_castpd_si512(_mm512_castps_pd(a1)),
                            conj_mask,
                        ));
                        a2 = _mm512_castsi512_ps(_mm512_xor_si512(
                            _mm512_castpd_si512(_mm512_castps_pd(a2)),
                            conj_mask,
                        ));
                        a3 = _mm512_castsi512_ps(_mm512_xor_si512(
                            _mm512_castpd_si512(_mm512_castps_pd(a3)),
                            conj_mask,
                        ));
                    }
                    s0 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(a0), s0);
                    s1 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(a1), s1);
                    s2 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(a2), s2);
                    s3 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(a3), s3);
                    s0 = _mm512_fmaddsub_ps(xr, a0, s0);
                    s1 = _mm512_fmaddsub_ps(xr, a1, s1);
                    s2 = _mm512_fmaddsub_ps(xr, a2, s2);
                    s3 = _mm512_fmaddsub_ps(xr, a3, s3);
                }
                let mut tmp = [0.0_f32; 64];
                _mm512_storeu_ps(tmp.as_mut_ptr(), s0);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), s1);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(32), s2);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(48), s3);
                for i in 0..32 {
                    store_lane(
                        &mut ys[row + i],
                        Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]),
                        accum,
                        alpha,
                    );
                }
                row += 32;
            }
            while row + 8 <= m {
                let mut s0 = _mm512_setzero_ps();
                for (j, &xj) in xs.iter().enumerate().take(k) {
                    let col = cp.add((j * m + row) * 2);
                    let xr = _mm512_set1_ps(xj.re);
                    let xi = _mm512_set1_ps(xj.im);
                    let mut a0 = _mm512_loadu_ps(col);
                    if conjugate {
                        a0 = _mm512_castsi512_ps(_mm512_xor_si512(
                            _mm512_castpd_si512(_mm512_castps_pd(a0)),
                            conj_mask,
                        ));
                    }
                    s0 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(a0), s0);
                    s0 = _mm512_fmaddsub_ps(xr, a0, s0);
                }
                let mut tmp = [0.0_f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), s0);
                for i in 0..8 {
                    store_lane(
                        &mut ys[row + i],
                        Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]),
                        accum,
                        alpha,
                    );
                }
                row += 8;
            }
        }
        row
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_col_major<T: KernelScalar>(
        columns: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> usize {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let cs = core::slice::from_raw_parts(columns.as_ptr().cast::<f64>(), columns.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f64>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f64>(), ys.len());
                return gemv_col_f64(cs, m, k, xv, yv, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let cs = core::slice::from_raw_parts(columns.as_ptr().cast::<f32>(), columns.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f32>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f32>(), ys.len());
                return gemv_col_f32(cs, m, k, xv, yv, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let cs = core::slice::from_raw_parts(
                    columns.as_ptr().cast::<Complex<f64>>(),
                    columns.len(),
                );
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f64>>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(
                    ys.as_mut_ptr().cast::<Complex<f64>>(),
                    ys.len(),
                );
                return gemv_col_c64(cs, m, k, xv, yv, conjugate, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let cs = core::slice::from_raw_parts(
                    columns.as_ptr().cast::<Complex<f32>>(),
                    columns.len(),
                );
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f32>>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(
                    ys.as_mut_ptr().cast::<Complex<f32>>(),
                    ys.len(),
                );
                return gemv_col_c32(cs, m, k, xv, yv, conjugate, accum, a);
            }
        }
        0
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn gemv_row_f64(
        rows: &[f64],
        m: usize,
        k: usize,
        xs: &[f64],
        ys: &mut [f64],
        accum: Accum,
        alpha: f64,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `rows` has `m * k` elements, `xs` has `k`, `ys` has `m`.
        unsafe {
            let rp = rows.as_ptr();
            let xp = xs.as_ptr();
            while row + 16 <= m {
                let pa: [*const f64; 8] = core::array::from_fn(|t| rp.add((row + t) * k));
                let pb: [*const f64; 8] = core::array::from_fn(|t| rp.add((row + 8 + t) * k));
                let mut s0 = _mm512_setzero_pd();
                let mut s1 = _mm512_setzero_pd();
                let mut j = 0usize;
                while j + 8 <= k {
                    let ca = transpose_8x8_f64_avx512(
                        _mm512_loadu_pd(pa[0].add(j)),
                        _mm512_loadu_pd(pa[1].add(j)),
                        _mm512_loadu_pd(pa[2].add(j)),
                        _mm512_loadu_pd(pa[3].add(j)),
                        _mm512_loadu_pd(pa[4].add(j)),
                        _mm512_loadu_pd(pa[5].add(j)),
                        _mm512_loadu_pd(pa[6].add(j)),
                        _mm512_loadu_pd(pa[7].add(j)),
                    );
                    let cb = transpose_8x8_f64_avx512(
                        _mm512_loadu_pd(pb[0].add(j)),
                        _mm512_loadu_pd(pb[1].add(j)),
                        _mm512_loadu_pd(pb[2].add(j)),
                        _mm512_loadu_pd(pb[3].add(j)),
                        _mm512_loadu_pd(pb[4].add(j)),
                        _mm512_loadu_pd(pb[5].add(j)),
                        _mm512_loadu_pd(pb[6].add(j)),
                        _mm512_loadu_pd(pb[7].add(j)),
                    );
                    for t in 0..8 {
                        let xv = _mm512_set1_pd(*xp.add(j + t));
                        s0 = _mm512_fmadd_pd(ca[t], xv, s0);
                        s1 = _mm512_fmadd_pd(cb[t], xv, s1);
                    }
                    j += 8;
                }
                let mut tmp = [0.0_f64; 16];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(8), s1);
                while j < k {
                    let xv = *xp.add(j);
                    for t in 0..8 {
                        tmp[t] = (*pa[t].add(j)).mul_add(xv, tmp[t]);
                        tmp[8 + t] = (*pb[t].add(j)).mul_add(xv, tmp[8 + t]);
                    }
                    j += 1;
                }
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 16;
            }
            while row + 8 <= m {
                let pa: [*const f64; 8] = core::array::from_fn(|t| rp.add((row + t) * k));
                let mut s0 = _mm512_setzero_pd();
                let mut j = 0usize;
                while j + 8 <= k {
                    let ca = transpose_8x8_f64_avx512(
                        _mm512_loadu_pd(pa[0].add(j)),
                        _mm512_loadu_pd(pa[1].add(j)),
                        _mm512_loadu_pd(pa[2].add(j)),
                        _mm512_loadu_pd(pa[3].add(j)),
                        _mm512_loadu_pd(pa[4].add(j)),
                        _mm512_loadu_pd(pa[5].add(j)),
                        _mm512_loadu_pd(pa[6].add(j)),
                        _mm512_loadu_pd(pa[7].add(j)),
                    );
                    for (t, &col) in ca.iter().enumerate() {
                        s0 = _mm512_fmadd_pd(col, _mm512_set1_pd(*xp.add(j + t)), s0);
                    }
                    j += 8;
                }
                let mut tmp = [0.0_f64; 8];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                while j < k {
                    let xv = *xp.add(j);
                    for t in 0..8 {
                        tmp[t] = (*pa[t].add(j)).mul_add(xv, tmp[t]);
                    }
                    j += 1;
                }
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 8;
            }
        }
        row
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn gemv_row_f32(
        rows: &[f32],
        m: usize,
        k: usize,
        xs: &[f32],
        ys: &mut [f32],
        accum: Accum,
        alpha: f32,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `rows` has `m * k` elements, `xs` has `k`, `ys` has `m`.
        unsafe {
            let rp = rows.as_ptr();
            let xp = xs.as_ptr();
            while row + 16 <= m {
                let pa: [*const f32; 16] = core::array::from_fn(|t| rp.add((row + t) * k));
                let mut sums = _mm512_setzero_ps();
                let mut j = 0usize;
                while j + 16 <= k {
                    let loaded = core::array::from_fn(|t| _mm512_loadu_ps(pa[t].add(j)));
                    let cols = transpose_16x16_f32_avx512(loaded);
                    for (t, &col) in cols.iter().enumerate() {
                        sums = _mm512_fmadd_ps(col, _mm512_set1_ps(*xp.add(j + t)), sums);
                    }
                    j += 16;
                }
                let mut tmp = [0.0_f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), sums);
                while j < k {
                    let xv = *xp.add(j);
                    for t in 0..16 {
                        tmp[t] = (*pa[t].add(j)).mul_add(xv, tmp[t]);
                    }
                    j += 1;
                }
                for (i, &val) in tmp.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 16;
            }
        }
        row
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_row_c64(
        rows: &[Complex<f64>],
        m: usize,
        k: usize,
        xs: &[Complex<f64>],
        ys: &mut [Complex<f64>],
        conjugate: bool,
        accum: Accum,
        alpha: Complex<f64>,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f64>` is `repr(C) [f64; 2]`.
        unsafe {
            let rp = rows.as_ptr().cast::<f64>();
            let conj_mask = _mm512_set_epi64(i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0);
            let k2 = k * 2;
            macro_rules! load_c64 {
                ($ptr:expr) => {{
                    let v = _mm512_loadu_pd($ptr);
                    if conjugate {
                        _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), conj_mask))
                    } else {
                        v
                    }
                }};
            }
            while row + 8 <= m {
                let pa: [*const f64; 4] = core::array::from_fn(|t| rp.add((row + t) * k2));
                let pb: [*const f64; 4] = core::array::from_fn(|t| rp.add((row + 4 + t) * k2));
                let mut s0 = _mm512_setzero_pd();
                let mut s1 = _mm512_setzero_pd();
                let mut j = 0usize;
                while j + 4 <= k {
                    let ca = transpose_4x4_c64_avx512(
                        load_c64!(pa[0].add(j * 2)),
                        load_c64!(pa[1].add(j * 2)),
                        load_c64!(pa[2].add(j * 2)),
                        load_c64!(pa[3].add(j * 2)),
                    );
                    let cb = transpose_4x4_c64_avx512(
                        load_c64!(pb[0].add(j * 2)),
                        load_c64!(pb[1].add(j * 2)),
                        load_c64!(pb[2].add(j * 2)),
                        load_c64!(pb[3].add(j * 2)),
                    );
                    for t in 0..4 {
                        let xj = xs[j + t];
                        let xr = _mm512_set1_pd(xj.re);
                        let xi = _mm512_set1_pd(xj.im);
                        s0 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(ca[t]), s0);
                        s1 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(cb[t]), s1);
                        s0 = _mm512_fmaddsub_pd(xr, ca[t], s0);
                        s1 = _mm512_fmaddsub_pd(xr, cb[t], s1);
                    }
                    j += 4;
                }
                let mut tmp = [0.0_f64; 16];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(8), s1);
                let mut sums: [Complex<f64>; 8] =
                    core::array::from_fn(|i| Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]));
                while j < k {
                    let xj = xs[j];
                    for (t, sum) in sums.iter_mut().enumerate() {
                        let a = rows[(row + t) * k + j];
                        let a = if conjugate { a.conj() } else { a };
                        *sum = Arithmetic::mul_add(a, xj, *sum);
                    }
                    j += 1;
                }
                for (i, &val) in sums.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 8;
            }
            while row + 4 <= m {
                let pa: [*const f64; 4] = core::array::from_fn(|t| rp.add((row + t) * k2));
                let mut s0 = _mm512_setzero_pd();
                let mut j = 0usize;
                while j + 4 <= k {
                    let ca = transpose_4x4_c64_avx512(
                        load_c64!(pa[0].add(j * 2)),
                        load_c64!(pa[1].add(j * 2)),
                        load_c64!(pa[2].add(j * 2)),
                        load_c64!(pa[3].add(j * 2)),
                    );
                    for (t, &col) in ca.iter().enumerate() {
                        let xj = xs[j + t];
                        let xr = _mm512_set1_pd(xj.re);
                        let xi = _mm512_set1_pd(xj.im);
                        s0 = _mm512_fmaddsub_pd(xi, _mm512_permute_pd::<0x55>(col), s0);
                        s0 = _mm512_fmaddsub_pd(xr, col, s0);
                    }
                    j += 4;
                }
                let mut tmp = [0.0_f64; 8];
                _mm512_storeu_pd(tmp.as_mut_ptr(), s0);
                let mut sums: [Complex<f64>; 4] =
                    core::array::from_fn(|i| Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]));
                while j < k {
                    let xj = xs[j];
                    for (t, sum) in sums.iter_mut().enumerate() {
                        let a = rows[(row + t) * k + j];
                        let a = if conjugate { a.conj() } else { a };
                        *sum = Arithmetic::mul_add(a, xj, *sum);
                    }
                    j += 1;
                }
                for (i, &val) in sums.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 4;
            }
        }
        row
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_row_c32(
        rows: &[Complex<f32>],
        m: usize,
        k: usize,
        xs: &[Complex<f32>],
        ys: &mut [Complex<f32>],
        conjugate: bool,
        accum: Accum,
        alpha: Complex<f32>,
    ) -> usize {
        let mut row = 0usize;
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f32>` is `repr(C) [f32; 2]` (64 bits),
        // so `8x8` `Complex<f32>` transpose reuses `transpose_8x8_f64_avx512`.
        unsafe {
            let rp = rows.as_ptr().cast::<f64>();
            let conj_mask = _mm512_set_epi32(
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
                i32::MIN,
                0,
            );
            macro_rules! load_c32 {
                ($ptr:expr) => {{
                    let v = _mm512_loadu_pd($ptr);
                    if conjugate {
                        _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), conj_mask))
                    } else {
                        v
                    }
                }};
            }
            while row + 16 <= m {
                let pa: [*const f64; 8] = core::array::from_fn(|t| rp.add((row + t) * k));
                let pb: [*const f64; 8] = core::array::from_fn(|t| rp.add((row + 8 + t) * k));
                let mut s0 = _mm512_setzero_ps();
                let mut s1 = _mm512_setzero_ps();
                let mut j = 0usize;
                while j + 8 <= k {
                    let ca = transpose_8x8_f64_avx512(
                        load_c32!(pa[0].add(j)),
                        load_c32!(pa[1].add(j)),
                        load_c32!(pa[2].add(j)),
                        load_c32!(pa[3].add(j)),
                        load_c32!(pa[4].add(j)),
                        load_c32!(pa[5].add(j)),
                        load_c32!(pa[6].add(j)),
                        load_c32!(pa[7].add(j)),
                    );
                    let cb = transpose_8x8_f64_avx512(
                        load_c32!(pb[0].add(j)),
                        load_c32!(pb[1].add(j)),
                        load_c32!(pb[2].add(j)),
                        load_c32!(pb[3].add(j)),
                        load_c32!(pb[4].add(j)),
                        load_c32!(pb[5].add(j)),
                        load_c32!(pb[6].add(j)),
                        load_c32!(pb[7].add(j)),
                    );
                    for t in 0..8 {
                        let xj = xs[j + t];
                        let xr = _mm512_set1_ps(xj.re);
                        let xi = _mm512_set1_ps(xj.im);
                        let c0 = _mm512_castpd_ps(ca[t]);
                        let c1 = _mm512_castpd_ps(cb[t]);
                        s0 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(c0), s0);
                        s1 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(c1), s1);
                        s0 = _mm512_fmaddsub_ps(xr, c0, s0);
                        s1 = _mm512_fmaddsub_ps(xr, c1, s1);
                    }
                    j += 8;
                }
                let mut tmp = [0.0_f32; 32];
                _mm512_storeu_ps(tmp.as_mut_ptr(), s0);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), s1);
                let mut sums: [Complex<f32>; 16] =
                    core::array::from_fn(|i| Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]));
                while j < k {
                    let xj = xs[j];
                    for (t, sum) in sums.iter_mut().enumerate() {
                        let a = rows[(row + t) * k + j];
                        let a = if conjugate { a.conj() } else { a };
                        *sum = Arithmetic::mul_add(a, xj, *sum);
                    }
                    j += 1;
                }
                for (i, &val) in sums.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 16;
            }
            while row + 8 <= m {
                let pa: [*const f64; 8] = core::array::from_fn(|t| rp.add((row + t) * k));
                let mut s0 = _mm512_setzero_ps();
                let mut j = 0usize;
                while j + 8 <= k {
                    let ca = transpose_8x8_f64_avx512(
                        load_c32!(pa[0].add(j)),
                        load_c32!(pa[1].add(j)),
                        load_c32!(pa[2].add(j)),
                        load_c32!(pa[3].add(j)),
                        load_c32!(pa[4].add(j)),
                        load_c32!(pa[5].add(j)),
                        load_c32!(pa[6].add(j)),
                        load_c32!(pa[7].add(j)),
                    );
                    for (t, &col) in ca.iter().enumerate() {
                        let xj = xs[j + t];
                        let xr = _mm512_set1_ps(xj.re);
                        let xi = _mm512_set1_ps(xj.im);
                        let c0 = _mm512_castpd_ps(col);
                        s0 = _mm512_fmaddsub_ps(xi, _mm512_permute_ps::<0xB1>(c0), s0);
                        s0 = _mm512_fmaddsub_ps(xr, c0, s0);
                    }
                    j += 8;
                }
                let mut tmp = [0.0_f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), s0);
                let mut sums: [Complex<f32>; 8] =
                    core::array::from_fn(|i| Complex::from_cartesian(tmp[i * 2], tmp[i * 2 + 1]));
                while j < k {
                    let xj = xs[j];
                    for (t, sum) in sums.iter_mut().enumerate() {
                        let a = rows[(row + t) * k + j];
                        let a = if conjugate { a.conj() } else { a };
                        *sum = Arithmetic::mul_add(a, xj, *sum);
                    }
                    j += 1;
                }
                for (i, &val) in sums.iter().enumerate() {
                    store_lane(&mut ys[row + i], val, accum, alpha);
                }
                row += 8;
            }
        }
        row
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_row_major<T: KernelScalar>(
        rows: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> usize {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<f64>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f64>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f64>(), ys.len());
                return gemv_row_f64(rs, m, k, xv, yv, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<f32>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f32>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f32>(), ys.len());
                return gemv_row_f32(rs, m, k, xv, yv, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f64>>();
                let rs =
                    core::slice::from_raw_parts(rows.as_ptr().cast::<Complex<f64>>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f64>>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(
                    ys.as_mut_ptr().cast::<Complex<f64>>(),
                    ys.len(),
                );
                return gemv_row_c64(rs, m, k, xv, yv, conjugate, accum, a);
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let a = *(&alpha as *const T).cast::<Complex<f32>>();
                let rs =
                    core::slice::from_raw_parts(rows.as_ptr().cast::<Complex<f32>>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f32>>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(
                    ys.as_mut_ptr().cast::<Complex<f32>>(),
                    ys.len(),
                );
                return gemv_row_c32(rs, m, k, xv, yv, conjugate, accum, a);
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Conj;
    use gemmstone_core::{Complex32, Complex64};

    #[test]
    fn simd_panel_axpy_scal_ger_gemv_match_scalar_across_all_fields() {
        // Real f64: axpy, scal, row-major & col-major ger, row-major & col-major gemv.
        let (m, k) = (19usize, 17usize);
        let x64: Vec<f64> = (0..k).map(|i| (i as f64) * 0.25 - 1.75).collect();
        let a_col: Vec<f64> = (0..m * k)
            .map(|idx| ((idx * 7 + 3) % 29) as f64 * 0.125 - 1.5)
            .collect();
        let mut a_row = vec![0.0_f64; m * k];
        for r in 0..m {
            for c in 0..k {
                a_row[r * k + c] = a_col[c * m + r];
            }
        }

        let mut y_col = vec![1.5_f64; m];
        let mut y_row = vec![1.5_f64; m];
        gemv(
            MatrixView::from_col_major(&a_col, m, k).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x64),
            VectorViewMut::from_slice(&mut y_col),
            Accum::Add,
            -0.75,
        )
        .unwrap();
        gemv(
            MatrixView::from_row_major(&a_row, m, k).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x64),
            VectorViewMut::from_slice(&mut y_row),
            Accum::Add,
            -0.75,
        )
        .unwrap();
        assert_eq!(y_col, y_row);

        let mut g_col = vec![0.25_f64; m * k];
        let mut g_row = vec![0.25_f64; m * k];
        let xm: Vec<f64> = (0..m).map(|i| (i as f64) * 0.5 - 3.0).collect();
        ger(
            1.25,
            VectorView::from_slice(&xm),
            VectorView::from_slice(&x64),
            Conj::No,
            MatrixViewMut::from_col_major(&mut g_col, m, k).unwrap(),
        )
        .unwrap();
        ger(
            1.25,
            VectorView::from_slice(&xm),
            VectorView::from_slice(&x64),
            Conj::No,
            MatrixViewMut::from_row_major(&mut g_row, m, k).unwrap(),
        )
        .unwrap();
        for r in 0..m {
            for c in 0..k {
                assert_eq!(g_col[c * m + r], g_row[r * k + c]);
            }
        }

        // Complex64 and Complex32: axpy, axpy_conj, scal, ger(Conj::Yes), gemv(ConjTrans).
        let ac64_col: Vec<Complex64> = a_col
            .iter()
            .enumerate()
            .map(|(i, &re)| Complex64::from_cartesian(re, ((i * 5 + 1) % 13) as f64 * 0.25 - 1.25))
            .collect();
        let mut ac64_row = vec![Complex64::new(0.0, 0.0); m * k];
        for r in 0..m {
            for c in 0..k {
                ac64_row[r * k + c] = ac64_col[c * m + r];
            }
        }
        let xc64: Vec<Complex64> = x64
            .iter()
            .enumerate()
            .map(|(i, &re)| Complex64::from_cartesian(re, (i as f64) * -0.125 + 0.5))
            .collect();
        let mut yc_col = vec![Complex64::new(0.5, -0.25); m];
        let mut yc_row = vec![Complex64::new(0.5, -0.25); m];
        let alpha_c = Complex64::new(0.75, -0.5);
        gemv(
            MatrixView::from_col_major(&ac64_col, m, k).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&xc64),
            VectorViewMut::from_slice(&mut yc_col),
            Accum::Add,
            alpha_c,
        )
        .unwrap();
        gemv(
            MatrixView::from_row_major(&ac64_row, m, k).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&xc64),
            VectorViewMut::from_slice(&mut yc_row),
            Accum::Add,
            alpha_c,
        )
        .unwrap();
        for (a, b) in yc_col.iter().zip(&yc_row) {
            assert!((a.re - b.re).abs() <= 1e-12 && (a.im - b.im).abs() <= 1e-12);
        }

        // Complex32 row-major vs col-major ger with Conj::Yes + scal.
        let xm32: Vec<Complex32> = (0..m)
            .map(|i| Complex32::new(i as f32 * 0.25 - 1.0, (i % 5) as f32 * 0.5 - 1.0))
            .collect();
        let yk32: Vec<Complex32> = (0..k)
            .map(|j| Complex32::new(j as f32 * -0.25 + 2.0, (j % 7) as f32 * 0.25 - 0.5))
            .collect();
        let mut g32_col = vec![Complex32::new(1.0, -0.5); m * k];
        let mut g32_row = vec![Complex32::new(1.0, -0.5); m * k];
        let a32 = Complex32::new(-0.5, 1.25);
        ger(
            a32,
            VectorView::from_slice(&xm32),
            VectorView::from_slice(&yk32),
            Conj::Yes,
            MatrixViewMut::from_col_major(&mut g32_col, m, k).unwrap(),
        )
        .unwrap();
        ger(
            a32,
            VectorView::from_slice(&xm32),
            VectorView::from_slice(&yk32),
            Conj::Yes,
            MatrixViewMut::from_row_major(&mut g32_row, m, k).unwrap(),
        )
        .unwrap();
        for r in 0..m {
            for c in 0..k {
                let d = g32_col[c * m + r] - g32_row[r * k + c];
                assert!(d.re.abs() <= 1e-5 && d.im.abs() <= 1e-5);
            }
        }
        let mut sc32 = xm32.clone();
        scal(a32, VectorViewMut::from_slice(&mut sc32));
        for (got, &orig) in sc32.iter().zip(&xm32) {
            let exp = KernelScalar::mul_fast(a32, orig);
            assert!((got.re - exp.re).abs() <= 1e-5 && (got.im - exp.im).abs() <= 1e-5);
        }
    }

    #[test]
    fn blas12_avx512_parity_across_alignments_odd_sizes_nan_inf_and_conjugation() {
        let sizes: &[usize] = if cfg!(miri) {
            &[0, 1, 5, 9]
        } else {
            &[
                0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 73,
            ]
        };

        // 1. axpy + scal across all sub-slice alignments (offsets 0..16) and sizes.
        let alignments: &[usize] = if cfg!(miri) {
            &[0, 1]
        } else {
            &[0, 1, 3, 7, 15]
        };
        for &offset in alignments {
            for &n in sizes {
                // f64
                let x64: Vec<f64> = (0..n + offset).map(|i| (i as f64) * 0.125 - 3.5).collect();
                let mut y64: Vec<f64> = (0..n + offset).map(|i| (i as f64) * -0.25 + 1.0).collect();
                let mut y64_ref = y64.clone();
                let a64 = -1.375_f64;
                axpy(
                    a64,
                    VectorView::from_slice(&x64[offset..offset + n]),
                    VectorViewMut::from_slice(&mut y64[offset..offset + n]),
                )
                .unwrap();
                for i in 0..n {
                    y64_ref[offset + i] = a64.mul_add(x64[offset + i], y64_ref[offset + i]);
                }
                assert_eq!(y64, y64_ref, "f64 axpy mismatch offset={offset} n={n}");

                let mut s64 = x64.clone();
                let mut s64_ref = x64.clone();
                scal(a64, VectorViewMut::from_slice(&mut s64[offset..offset + n]));
                for i in 0..n {
                    s64_ref[offset + i] *= a64;
                }
                assert_eq!(s64, s64_ref, "f64 scal mismatch offset={offset} n={n}");

                // f32
                let x32: Vec<f32> = (0..n + offset).map(|i| (i as f32) * 0.125 - 3.5).collect();
                let mut y32: Vec<f32> = (0..n + offset).map(|i| (i as f32) * -0.25 + 1.0).collect();
                let mut y32_ref = y32.clone();
                let a32 = 1.625_f32;
                axpy(
                    a32,
                    VectorView::from_slice(&x32[offset..offset + n]),
                    VectorViewMut::from_slice(&mut y32[offset..offset + n]),
                )
                .unwrap();
                for i in 0..n {
                    y32_ref[offset + i] = a32.mul_add(x32[offset + i], y32_ref[offset + i]);
                }
                assert_eq!(y32, y32_ref, "f32 axpy mismatch offset={offset} n={n}");

                let mut s32 = x32.clone();
                let mut s32_ref = x32.clone();
                scal(a32, VectorViewMut::from_slice(&mut s32[offset..offset + n]));
                for i in 0..n {
                    s32_ref[offset + i] *= a32;
                }
                assert_eq!(s32, s32_ref, "f32 scal mismatch offset={offset} n={n}");

                // Complex64 (axpy, axpy_conj, scal)
                let xc64: Vec<Complex64> = (0..n + offset)
                    .map(|i| {
                        Complex64::new((i % 19) as f64 * 0.25 - 2.0, (i % 13) as f64 * 0.5 - 3.0)
                    })
                    .collect();
                let ac64 = Complex64::new(0.75, -1.25);
                for conj in [false, true] {
                    let mut yc: Vec<Complex64> = (0..n + offset)
                        .map(|i| Complex64::new((i % 7) as f64 * 0.5, -((i % 5) as f64) * 0.25))
                        .collect();
                    let mut yc_ref = yc.clone();
                    if conj {
                        axpy_conj_contiguous(
                            ac64,
                            &xc64[offset..offset + n],
                            &mut yc[offset..offset + n],
                        )
                        .unwrap();
                    } else {
                        axpy_contiguous(
                            ac64,
                            &xc64[offset..offset + n],
                            &mut yc[offset..offset + n],
                        )
                        .unwrap();
                    }
                    for i in 0..n {
                        let xv = if conj {
                            xc64[offset + i].conj()
                        } else {
                            xc64[offset + i]
                        };
                        yc_ref[offset + i] = Arithmetic::mul_add(ac64, xv, yc_ref[offset + i]);
                    }
                    assert_eq!(
                        yc, yc_ref,
                        "c64 axpy(conj={conj}) mismatch offset={offset} n={n}"
                    );
                }
                let mut sc64 = xc64.clone();
                let mut sc64_ref = xc64.clone();
                scal(
                    ac64,
                    VectorViewMut::from_slice(&mut sc64[offset..offset + n]),
                );
                for i in 0..n {
                    sc64_ref[offset + i] = KernelScalar::mul_fast(ac64, sc64_ref[offset + i]);
                }
                assert_eq!(sc64, sc64_ref, "c64 scal mismatch offset={offset} n={n}");

                // Complex32 (axpy, axpy_conj, scal)
                let xc32: Vec<Complex32> = xc64
                    .iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect();
                let ac32 = Complex32::new(-0.5, 1.25);
                for conj in [false, true] {
                    let mut yc: Vec<Complex32> = (0..n + offset)
                        .map(|i| Complex32::new((i % 7) as f32 * 0.5, -((i % 5) as f32) * 0.25))
                        .collect();
                    let mut yc_ref = yc.clone();
                    if conj {
                        axpy_conj_contiguous(
                            ac32,
                            &xc32[offset..offset + n],
                            &mut yc[offset..offset + n],
                        )
                        .unwrap();
                    } else {
                        axpy_contiguous(
                            ac32,
                            &xc32[offset..offset + n],
                            &mut yc[offset..offset + n],
                        )
                        .unwrap();
                    }
                    for i in 0..n {
                        let xv = if conj {
                            xc32[offset + i].conj()
                        } else {
                            xc32[offset + i]
                        };
                        yc_ref[offset + i] = Arithmetic::mul_add(ac32, xv, yc_ref[offset + i]);
                    }
                    assert_eq!(
                        yc, yc_ref,
                        "c32 axpy(conj={conj}) mismatch offset={offset} n={n}"
                    );
                }
                let mut sc32 = xc32.clone();
                let mut sc32_ref = xc32.clone();
                scal(
                    ac32,
                    VectorViewMut::from_slice(&mut sc32[offset..offset + n]),
                );
                for i in 0..n {
                    sc32_ref[offset + i] = KernelScalar::mul_fast(ac32, sc32_ref[offset + i]);
                }
                assert_eq!(sc32, sc32_ref, "c32 scal mismatch offset={offset} n={n}");
            }
        }

        // 2. gemv (NoTrans, Trans, ConjTrans; col-major vs row-major vs scalar) across odd & large sizes.
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 5), (5, 0), (9, 7)]
        } else {
            &[
                (0, 5),
                (5, 0),
                (1, 1),
                (7, 13),
                (19, 21),
                (37, 35),
                (67, 19),
            ]
        };
        for &(m, n) in shapes {
            let a64_col: Vec<f64> = (0..m * n)
                .map(|i| ((i * 11 + 3) % 37) as f64 * 0.125 - 2.0)
                .collect();
            let mut a64_row = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    a64_row[r * n + c] = a64_col[c * m + r];
                }
            }
            for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let (out_len, in_len) = if mode == ConjTrans::NoTrans {
                    (m, n)
                } else {
                    (n, m)
                };
                let x: Vec<f64> = (0..in_len).map(|i| (i as f64) * 0.25 - 1.5).collect();
                let mut y_col = vec![0.5_f64; out_len];
                let mut y_row = vec![0.5_f64; out_len];
                gemv(
                    MatrixView::from_col_major(&a64_col, m, n).unwrap(),
                    mode,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_col),
                    Accum::Add,
                    -0.75,
                )
                .unwrap();
                gemv(
                    MatrixView::from_row_major(&a64_row, m, n).unwrap(),
                    mode,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_row),
                    Accum::Add,
                    -0.75,
                )
                .unwrap();
                assert_eq!(y_col, y_row, "f64 gemv {mode:?} mismatch for ({m},{n})");

                // Complex64
                let ac_col: Vec<Complex64> = a64_col
                    .iter()
                    .enumerate()
                    .map(|(i, &re)| Complex64::new(re, ((i * 5 + 1) % 23) as f64 * 0.125 - 1.25))
                    .collect();
                let mut ac_row = vec![Complex64::new(0.0, 0.0); m * n];
                for r in 0..m {
                    for c in 0..n {
                        ac_row[r * n + c] = ac_col[c * m + r];
                    }
                }
                let xc: Vec<Complex64> = (0..in_len)
                    .map(|i| Complex64::new(i as f64 * 0.25 - 1.0, -(i as f64) * 0.125 + 0.5))
                    .collect();
                let mut yc_col = vec![Complex64::new(0.25, -0.5); out_len];
                let mut yc_row = vec![Complex64::new(0.25, -0.5); out_len];
                let alpha_c = Complex64::new(0.5, -0.75);
                gemv(
                    MatrixView::from_col_major(&ac_col, m, n).unwrap(),
                    mode,
                    VectorView::from_slice(&xc),
                    VectorViewMut::from_slice(&mut yc_col),
                    Accum::Add,
                    alpha_c,
                )
                .unwrap();
                gemv(
                    MatrixView::from_row_major(&ac_row, m, n).unwrap(),
                    mode,
                    VectorView::from_slice(&xc),
                    VectorViewMut::from_slice(&mut yc_row),
                    Accum::Add,
                    alpha_c,
                )
                .unwrap();
                for (a, b) in yc_col.iter().zip(&yc_row) {
                    assert!(
                        (a.re - b.re).abs() <= 1e-11 && (a.im - b.im).abs() <= 1e-11,
                        "c64 gemv {mode:?} mismatch for ({m},{n}): {a:?} vs {b:?}"
                    );
                }

                // Complex32
                let ac32_col: Vec<Complex32> = ac_col
                    .iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect();
                let ac32_row: Vec<Complex32> = ac_row
                    .iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect();
                let xc32: Vec<Complex32> = xc
                    .iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect();
                let mut yc32_col = vec![Complex32::new(0.25, -0.5); out_len];
                let mut yc32_row = vec![Complex32::new(0.25, -0.5); out_len];
                let alpha_c32 = Complex32::new(0.5, -0.75);
                gemv(
                    MatrixView::from_col_major(&ac32_col, m, n).unwrap(),
                    mode,
                    VectorView::from_slice(&xc32),
                    VectorViewMut::from_slice(&mut yc32_col),
                    Accum::Add,
                    alpha_c32,
                )
                .unwrap();
                gemv(
                    MatrixView::from_row_major(&ac32_row, m, n).unwrap(),
                    mode,
                    VectorView::from_slice(&xc32),
                    VectorViewMut::from_slice(&mut yc32_row),
                    Accum::Add,
                    alpha_c32,
                )
                .unwrap();
                for (a, b) in yc32_col.iter().zip(&yc32_row) {
                    assert!(
                        (a.re - b.re).abs() <= 1e-4 && (a.im - b.im).abs() <= 1e-4,
                        "c32 gemv {mode:?} mismatch for ({m},{n}): {a:?} vs {b:?}"
                    );
                }
            }
        }

        // 3. NaN/Inf edge cases: zero alpha / zero x[i] in ger must NOT poison output with NaN.
        let mut y_nan = vec![1.0_f64; 35];
        let x_nan = vec![f64::NAN; 35];
        axpy(
            0.0,
            VectorView::from_slice(&x_nan),
            VectorViewMut::from_slice(&mut y_nan),
        )
        .unwrap();
        assert!(y_nan.iter().all(|&v| v == 1.0));

        let mut g_mat = vec![2.0_f64; 8 * 17];
        let gx = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 5.0];
        let mut gy = vec![1.0_f64; 17];
        gy[3] = f64::NAN;
        gy[11] = f64::INFINITY;
        ger(
            1.0,
            VectorView::from_slice(&gx),
            VectorView::from_slice(&gy),
            Conj::No,
            MatrixViewMut::from_row_major(&mut g_mat, 8, 17).unwrap(),
        )
        .unwrap();
        // Rows with gx[i] == 0.0 must remain untouched (no NaN poisoning).
        for zero_row in [1usize, 3, 5] {
            for c in 0..17 {
                assert_eq!(g_mat[zero_row * 17 + c], 2.0);
            }
        }
        // Rows with gx[i] != 0.0 must propagate NaN and Inf properly.
        assert!(g_mat[3].is_nan());
        assert!(g_mat[11].is_infinite());

        // Same zero-column check for col-major complex ger with Conj::Yes.
        let mut gc = vec![Complex64::new(3.0, -1.0); 17 * 8];
        let mut gcx = vec![Complex64::new(1.0, 0.5); 17];
        gcx[5] = Complex64::new(f64::NAN, 0.0);
        let gcy = vec![
            Complex64::new(1.0, -2.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(2.0, 1.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 0.5),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.5, -0.5),
            Complex64::new(1.0, 1.0),
        ];
        ger(
            Complex64::new(1.0, 0.0),
            VectorView::from_slice(&gcx),
            VectorView::from_slice(&gcy),
            Conj::Yes,
            MatrixViewMut::from_col_major(&mut gc, 17, 8).unwrap(),
        )
        .unwrap();
        for zero_col in [1usize, 3, 5] {
            for r in 0..17 {
                assert_eq!(gc[zero_col * 17 + r], Complex64::new(3.0, -1.0));
            }
        }
        assert!(gc[5].re.is_nan());
    }
}
