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

/// Elementwise fused multiply-add `dst[i] = a[i].mul_add(b[i], dst[i])` over equal-length
/// `f64` slices using runtime-detected `AVX-512F` / `AVX2 + FMA` SIMD with exact IEEE-754 FMA
/// rounding and zero heap allocations.
#[inline]
pub fn fma_slice_f64(a: &[f64], b: &[f64], dst: &mut [f64]) {
    let n = a.len().min(b.len()).min(dst.len());
    if n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        // SAFETY: `has_avx512f()` verified; `n <= a.len(), b.len(), dst.len()`.
        unsafe {
            simd_x86_avx512::fma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    } else if crate::x86::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified; `n <= a.len(), b.len(), dst.len()`.
        unsafe {
            simd_x86::fma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    }

    for i in 0..n {
        dst[i] = a[i].mul_add(b[i], dst[i]);
    }
}

/// Elementwise fused negative multiply-add `dst[i] = (-a[i]).mul_add(b[i], dst[i])` over
/// equal-length `f64` slices using runtime-detected `AVX-512F` / `AVX2 + FMA` SIMD with exact
/// IEEE-754 FMA rounding and zero heap allocations.
#[inline]
pub fn fnma_slice_f64(a: &[f64], b: &[f64], dst: &mut [f64]) {
    let n = a.len().min(b.len()).min(dst.len());
    if n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        // SAFETY: `has_avx512f()` verified; `n <= a.len(), b.len(), dst.len()`.
        unsafe {
            simd_x86_avx512::fnma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    } else if crate::x86::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified; `n <= a.len(), b.len(), dst.len()`.
        unsafe {
            simd_x86::fnma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    }

    for i in 0..n {
        dst[i] = (-a[i]).mul_add(b[i], dst[i]);
    }
}

/// Elementwise planar complex fused multiply-add `(dr, di) += (ar, ai) * (br, bi)` matching
/// exact scalar FMA ordering using runtime-detected `AVX-512F` / `AVX2 + FMA` SIMD.
#[inline]
pub fn fma_slice_c64_planar(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    dr: &mut [f64],
    di: &mut [f64],
) {
    let n = ar
        .len()
        .min(ai.len())
        .min(br.len())
        .min(bi.len())
        .min(dr.len())
        .min(di.len());
    if n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        // SAFETY: `has_avx512f()` verified; all slices have at least `n` elements.
        unsafe {
            simd_x86_avx512::fma_slice_c64_planar(
                ar.as_ptr(),
                ai.as_ptr(),
                br.as_ptr(),
                bi.as_ptr(),
                dr.as_mut_ptr(),
                di.as_mut_ptr(),
                n,
            );
        }
        return;
    } else if crate::x86::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified; all slices have at least `n` elements.
        unsafe {
            simd_x86::fma_slice_c64_planar(
                ar.as_ptr(),
                ai.as_ptr(),
                br.as_ptr(),
                bi.as_ptr(),
                dr.as_mut_ptr(),
                di.as_mut_ptr(),
                n,
            );
        }
        return;
    }

    for i in 0..n {
        let tr = ar[i].mul_add(br[i], dr[i]);
        dr[i] = (-ai[i]).mul_add(bi[i], tr);
        let ti = ar[i].mul_add(bi[i], di[i]);
        di[i] = ai[i].mul_add(br[i], ti);
    }
}

/// Elementwise planar complex fused negative multiply-add `(dr, di) -= (ar, ai) * (br, bi)`
/// matching exact scalar FMA ordering using runtime-detected `AVX-512F` / `AVX2 + FMA` SIMD.
#[inline]
pub fn fnma_slice_c64_planar(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    dr: &mut [f64],
    di: &mut [f64],
) {
    let n = ar
        .len()
        .min(ai.len())
        .min(br.len())
        .min(bi.len())
        .min(dr.len())
        .min(di.len());
    if n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        // SAFETY: `has_avx512f()` verified; all slices have at least `n` elements.
        unsafe {
            simd_x86_avx512::fnma_slice_c64_planar(
                ar.as_ptr(),
                ai.as_ptr(),
                br.as_ptr(),
                bi.as_ptr(),
                dr.as_mut_ptr(),
                di.as_mut_ptr(),
                n,
                false,
            );
        }
        return;
    } else if crate::x86::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified; all slices have at least `n` elements.
        unsafe {
            simd_x86::fnma_slice_c64_planar(
                ar.as_ptr(),
                ai.as_ptr(),
                br.as_ptr(),
                bi.as_ptr(),
                dr.as_mut_ptr(),
                di.as_mut_ptr(),
                n,
                false,
            );
        }
        return;
    }

    for i in 0..n {
        let tr = (-ar[i]).mul_add(br[i], dr[i]);
        dr[i] = ai[i].mul_add(bi[i], tr);
        let ti = (-ar[i]).mul_add(bi[i], di[i]);
        di[i] = (-ai[i]).mul_add(br[i], ti);
    }
}

/// Elementwise planar complex conjugate fused negative multiply-add
/// `(dr, di) -= conj(ar, ai) * (br, bi)` matching exact scalar FMA ordering.
#[inline]
pub fn fnma_conj_slice_c64_planar(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    dr: &mut [f64],
    di: &mut [f64],
) {
    let n = ar
        .len()
        .min(ai.len())
        .min(br.len())
        .min(bi.len())
        .min(dr.len())
        .min(di.len());
    if n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        // SAFETY: `has_avx512f()` verified; all slices have at least `n` elements.
        unsafe {
            simd_x86_avx512::fnma_slice_c64_planar(
                ar.as_ptr(),
                ai.as_ptr(),
                br.as_ptr(),
                bi.as_ptr(),
                dr.as_mut_ptr(),
                di.as_mut_ptr(),
                n,
                true,
            );
        }
        return;
    } else if crate::x86::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified; all slices have at least `n` elements.
        unsafe {
            simd_x86::fnma_slice_c64_planar(
                ar.as_ptr(),
                ai.as_ptr(),
                br.as_ptr(),
                bi.as_ptr(),
                dr.as_mut_ptr(),
                di.as_mut_ptr(),
                n,
                true,
            );
        }
        return;
    }

    for i in 0..n {
        let tr = (-ar[i]).mul_add(br[i], dr[i]);
        dr[i] = (-ai[i]).mul_add(bi[i], tr);
        let ti = (-ar[i]).mul_add(bi[i], di[i]);
        di[i] = ai[i].mul_add(br[i], ti);
    }
}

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

/// Apply an in-place 2×2 plane rotation to contiguous equal-length slices:
/// `a[i] = c * a[i] + s_ab * b[i]`, `b[i] = c * b[i] + s_ba * a[i]`.
///
/// Uses runtime-dispatched AVX-512F / AVX2+FMA hardware FMA kernels on `x86_64` to avoid scalar
/// `fma@PLT` calls on baseline targets, falling back to a 4-way unrolled portable loop elsewhere.
#[inline]
pub fn rot_pair_contiguous<T: KernelScalar>(
    a: &mut [T],
    b: &mut [T],
    c: T::Real,
    s_ab: T,
    s_ba: T,
) {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    if n == 0 {
        return;
    }
    let a = &mut a[..n];
    let b = &mut b[..n];

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if simd_neon::try_rot_pair(a, b, c, s_ab, s_ba) {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if simd_x86_avx512::try_rot_pair(a, b, c, s_ab, s_ba) {
            return;
        }
    } else if crate::x86::has_avx2_fma() && simd_x86::try_rot_pair(a, b, c, s_ab, s_ba) {
        return;
    }

    let (a_chunks, a_rem) = a.as_chunks_mut::<4>();
    let (b_chunks, b_rem) = b.as_chunks_mut::<4>();

    for (ac, bc) in a_chunks.iter_mut().zip(b_chunks.iter_mut()) {
        let a0 = ac[0];
        let a1 = ac[1];
        let a2 = ac[2];
        let a3 = ac[3];
        let b0 = bc[0];
        let b1 = bc[1];
        let b2 = bc[2];
        let b3 = bc[3];

        ac[0] = Arithmetic::mul_add(s_ab, b0, a0.scale(c));
        ac[1] = Arithmetic::mul_add(s_ab, b1, a1.scale(c));
        ac[2] = Arithmetic::mul_add(s_ab, b2, a2.scale(c));
        ac[3] = Arithmetic::mul_add(s_ab, b3, a3.scale(c));

        bc[0] = Arithmetic::mul_add(s_ba, a0, b0.scale(c));
        bc[1] = Arithmetic::mul_add(s_ba, a1, b1.scale(c));
        bc[2] = Arithmetic::mul_add(s_ba, a2, b2.scale(c));
        bc[3] = Arithmetic::mul_add(s_ba, a3, b3.scale(c));
    }

    for (ai, bi) in a_rem.iter_mut().zip(b_rem.iter_mut()) {
        let av = *ai;
        let bv = *bi;
        *ai = Arithmetic::mul_add(s_ab, bv, av.scale(c));
        *bi = Arithmetic::mul_add(s_ba, av, bv.scale(c));
    }
}

/// Apply 4 sequential plane rotations to four contiguous columns `(a0, a1, a2, a3)` against a
/// single shared vector `b` in exact order `0 -> 1 -> 2 -> 3`, loading and storing `b` once per
/// 4 columns for 4× lower memory traffic with bit-identical FMA ordering.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rot_pair_cols4_contiguous<T: KernelScalar>(
    a0: &mut [T],
    a1: &mut [T],
    a2: &mut [T],
    a3: &mut [T],
    b: &mut [T],
    c: [T::Real; 4],
    s_ab: [T; 4],
    s_ba: [T; 4],
) {
    let n = a0
        .len()
        .min(a1.len())
        .min(a2.len())
        .min(a3.len())
        .min(b.len());
    if n == 0 {
        return;
    }

    let a0 = &mut a0[..n];
    let a1 = &mut a1[..n];
    let a2 = &mut a2[..n];
    let a3 = &mut a3[..n];
    let b = &mut b[..n];

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if simd_neon::try_rot_pair_cols4(a0, a1, a2, a3, b, c, s_ab, s_ba) {
        return;
    }

    for i in 0..n {
        let mut bv = b[i];

        let v0 = a0[i];
        a0[i] = Arithmetic::mul_add(s_ab[0], bv, v0.scale(c[0]));
        bv = Arithmetic::mul_add(s_ba[0], v0, bv.scale(c[0]));

        let v1 = a1[i];
        a1[i] = Arithmetic::mul_add(s_ab[1], bv, v1.scale(c[1]));
        bv = Arithmetic::mul_add(s_ba[1], v1, bv.scale(c[1]));

        let v2 = a2[i];
        a2[i] = Arithmetic::mul_add(s_ab[2], bv, v2.scale(c[2]));
        bv = Arithmetic::mul_add(s_ba[2], v2, bv.scale(c[2]));

        let v3 = a3[i];
        a3[i] = Arithmetic::mul_add(s_ab[3], bv, v3.scale(c[3]));
        b[i] = Arithmetic::mul_add(s_ba[3], v3, bv.scale(c[3]));
    }
}

/// Contiguous Hermitian inner product `sum_i conj(a[i]) * b[i]`.
///
/// Uses runtime-dispatched AVX-512F / AVX2+FMA hardware FMA kernels on `x86_64`.
#[inline]
pub fn dot_conj_contiguous<T: KernelScalar>(a: &[T], b: &[T]) -> T {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    if n == 0 {
        return T::ZERO;
    }
    let a = &a[..n];
    let b = &b[..n];

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if let Some(sum) = simd_x86_avx512::try_dot_conj(a, b) {
            return sum;
        }
    } else if crate::x86::has_avx2_fma()
        && let Some(sum) = simd_x86::try_dot_conj(a, b)
    {
        return sum;
    }

    let mut s0 = T::ZERO;
    let mut s1 = T::ZERO;
    let mut s2 = T::ZERO;
    let mut s3 = T::ZERO;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();

    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 = Arithmetic::mul_add(ac[0].conj(), bc[0], s0);
        s1 = Arithmetic::mul_add(ac[1].conj(), bc[1], s1);
        s2 = Arithmetic::mul_add(ac[2].conj(), bc[2], s2);
        s3 = Arithmetic::mul_add(ac[3].conj(), bc[3], s3);
    }

    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        s0 = Arithmetic::mul_add(av.conj(), bv, s0);
    }

    (s0 + s1) + (s2 + s3)
}

/// Apply a sequence of plane rotations `(cs[k], sn[k])` in lockstep across 4 contiguous upper
/// triangular factor columns `(c0, c1, c2, c3)` and 4 running scalars `y`.
///
/// When `!downdate`: `u' = c_k * u + s_k * y`, `y' = c_k * y - conj(s_k) * u`.
/// When `downdate`: `u' = c_k * u - s_k * y`, `y' = c_k * y + conj(s_k) * u`.
/// Iterates `k = 0..len` when `!reverse`, or `k = (0..len).rev()` when `reverse`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rot_upper_cols4_contiguous<T: KernelScalar>(
    c0: &mut [T],
    c1: &mut [T],
    c2: &mut [T],
    c3: &mut [T],
    cs: &[T::Real],
    sn: &[T],
    y: &mut [T; 4],
    reverse: bool,
    downdate: bool,
) {
    let n = cs
        .len()
        .min(sn.len())
        .min(c0.len())
        .min(c1.len())
        .min(c2.len())
        .min(c3.len());
    if n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx2_fma()
        && simd_x86::try_rot_upper_cols4(
            &mut c0[..n],
            &mut c1[..n],
            &mut c2[..n],
            &mut c3[..n],
            &cs[..n],
            &sn[..n],
            y,
            reverse,
            downdate,
        )
    {
        return;
    }

    let [mut y0, mut y1, mut y2, mut y3] = *y;
    if reverse {
        for k in (0..n).rev() {
            let ck = cs[k];
            let sk = sn[k];
            let s_u = if downdate { -sk } else { sk };
            let s_y = if downdate { sk.conj() } else { -sk.conj() };

            let u0 = c0[k];
            let u1 = c1[k];
            let u2 = c2[k];
            let u3 = c3[k];

            c0[k] = Arithmetic::mul_add(s_u, y0, u0.scale(ck));
            c1[k] = Arithmetic::mul_add(s_u, y1, u1.scale(ck));
            c2[k] = Arithmetic::mul_add(s_u, y2, u2.scale(ck));
            c3[k] = Arithmetic::mul_add(s_u, y3, u3.scale(ck));

            y0 = Arithmetic::mul_add(s_y, u0, y0.scale(ck));
            y1 = Arithmetic::mul_add(s_y, u1, y1.scale(ck));
            y2 = Arithmetic::mul_add(s_y, u2, y2.scale(ck));
            y3 = Arithmetic::mul_add(s_y, u3, y3.scale(ck));
        }
    } else {
        for k in 0..n {
            let ck = cs[k];
            let sk = sn[k];
            let s_u = if downdate { -sk } else { sk };
            let s_y = if downdate { sk.conj() } else { -sk.conj() };

            let u0 = c0[k];
            let u1 = c1[k];
            let u2 = c2[k];
            let u3 = c3[k];

            c0[k] = Arithmetic::mul_add(s_u, y0, u0.scale(ck));
            c1[k] = Arithmetic::mul_add(s_u, y1, u1.scale(ck));
            c2[k] = Arithmetic::mul_add(s_u, y2, u2.scale(ck));
            c3[k] = Arithmetic::mul_add(s_u, y3, u3.scale(ck));

            y0 = Arithmetic::mul_add(s_y, u0, y0.scale(ck));
            y1 = Arithmetic::mul_add(s_y, u1, y1.scale(ck));
            y2 = Arithmetic::mul_add(s_y, u2, y2.scale(ck));
            y3 = Arithmetic::mul_add(s_y, u3, y3.scale(ck));
        }
    }
    *y = [y0, y1, y2, y3];
}

/// High-bandwidth streaming row-major `y <- alpha * op(A) * x (+ y)` for memory-bound iterative
/// solvers (such as `NystromPcg` and Krylov methods).
///
/// Unlike [`gemv`], which transposes tiles in-register to enforce bitwise-identical `j = 0..k`
/// reduction order between row-major and column-major layouts, `gemv_row_streaming` accumulates
/// 4 contiguous rows directly with independent SIMD accumulators (`8` ZMM accumulators on
/// AVX-512F, zero transposes/shuffles) to saturate DRAM bandwidth on `x86_64`.
///
/// `rows` must have length `m * k` in row-major order, `xs` length `k`, and `ys` length `m`.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if slice lengths do not match `(m, k)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemv_row_streaming<T: KernelScalar>(
    rows: &[T],
    m: usize,
    k: usize,
    xs: &[T],
    ys: &mut [T],
    conjugate: bool,
    accum: Accum,
    alpha: T,
) -> Result<(), ShapeError> {
    if rows.len() != m.saturating_mul(k) || xs.len() != k || ys.len() != m {
        return Err(ShapeError::ShapeMismatch {
            expected: (m, k),
            actual: (ys.len(), xs.len()),
        });
    }
    if m == 0 {
        return Ok(());
    }
    if k == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            ys.fill(T::ZERO);
        }
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if simd_x86_avx512::try_gemv_row_streaming(rows, m, k, xs, ys, conjugate, accum, alpha) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma()
        && simd_x86::try_gemv_row_streaming(rows, m, k, xs, ys, conjugate, accum, alpha)
    {
        return Ok(());
    }

    let mat = MatrixView::from_row_major(rows, m, k)?;
    if conjugate && !T::IS_REAL {
        for r in 0..m {
            let sum = dot_conj_contiguous(&rows[r * k..(r + 1) * k], xs);
            let scaled = if alpha == T::ONE {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };
            ys[r] = if accum == Accum::Replace {
                scaled
            } else {
                ys[r] + scaled
            };
        }
        return Ok(());
    }
    gemv(
        mat,
        ConjTrans::NoTrans,
        VectorView::from_slice(xs),
        VectorViewMut::from_slice(ys),
        accum,
        alpha,
    )
}

/// Accumulate the lower-triangle symmetric/Hermitian matrix-vector product over column range
/// `j_start..j_end` of a column-major `n × n` Hermitian matrix `cols` (`K == Kᴴ`):
///
/// For each `j` in `j_start..j_end`:
/// - `y[j] += cols[j * n + j] * x[j]`
/// - For `i` in `(j + 1)..n`: `y[i] += cols[j * n + i] * x[j]` and `y[j] += conj(cols[j * n + i]) * x[i]`.
///
/// Reads only the lower triangle of `K` (halving DRAM bandwidth on large symmetric dense systems)
/// and never accesses `y[..j_start]`. Caller must zero `y[j_start..n]` before accumulating.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if slice lengths or `j_start..j_end` bounds are invalid.
#[inline]
pub fn hemv_lower_col_range<T: KernelScalar>(
    cols: &[T],
    n: usize,
    j_start: usize,
    j_end: usize,
    x: &[T],
    y: &mut [T],
) -> Result<(), ShapeError> {
    if cols.len() != n.saturating_mul(n)
        || x.len() != n
        || y.len() != n
        || j_start > j_end
        || j_end > n
    {
        return Err(ShapeError::ShapeMismatch {
            expected: (n, n),
            actual: (y.len(), x.len()),
        });
    }
    if j_start == j_end {
        return Ok(());
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if simd_neon::try_hemv_lower_col_range(cols, n, j_start, j_end, x, y) {
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if simd_x86_avx512::try_hemv_lower_col_range(cols, n, j_start, j_end, x, y) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma()
        && simd_x86::try_hemv_lower_col_range(cols, n, j_start, j_end, x, y)
    {
        return Ok(());
    }

    for j in j_start..j_end {
        let col = &cols[j * n..(j + 1) * n];
        let xj = x[j];
        let mut dot = Arithmetic::mul_add(col[j], xj, y[j]);
        for i in (j + 1)..n {
            let aij = col[i];
            y[i] = Arithmetic::mul_add(aij, xj, y[i]);
            dot = Arithmetic::mul_add(aij.conj(), x[i], dot);
        }
        y[j] = dot;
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
    let (rs, cs) = a.strides();

    // Keep an independent sum for each row and stream unit-stride lanes.
    // The FMA order along `k` is identical to the strided path.
    if rs == 1
        && (k <= 1 || cs >= m as isize)
        && let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice())
    {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            let lda = if k <= 1 { m } else { cs as usize };
            // SAFETY: `a` has unit row stride, non-negative column stride `lda` (`>= m` when
            // `k > 1`), and shape `(m, k)`, so `a.as_ptr().add(j * lda + r)` is strictly in
            // bounds for all `j < k` and `r < m`.
            row = unsafe {
                simd_neon::gemv_col_major(a.as_ptr(), lda, m, k, xs, ys, conjugate, accum, alpha)
            };
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if let Some(columns) = a.as_col_major_slice() {
            if crate::x86::has_avx512f() {
                row =
                    simd_x86_avx512::gemv_col_major(columns, m, k, xs, ys, conjugate, accum, alpha);
            } else if crate::x86::has_avx2_fma() {
                row = simd_x86::gemv_col_major(columns, m, k, xs, ys, conjugate, accum, alpha);
            }
        }

        if row == 0 {
            if let Some(columns) = a.as_col_major_slice() {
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
            } else {
                for out in ys.as_chunks_mut::<LANES>().0 {
                    let mut sums = [T::ZERO; LANES];
                    for (j, &v) in xs.iter().enumerate() {
                        let col = a
                            .column(j)
                            .expect("col in bounds")
                            .as_slice()
                            .expect("unit rs");
                        let entries = &col[row..row + LANES];
                        for i in 0..LANES {
                            let av = if conjugate {
                                entries[i].conj()
                            } else {
                                entries[i]
                            };
                            sums[i] = Arithmetic::mul_add(av, v, sums[i]);
                        }
                    }
                    for (dst, s) in out.iter_mut().zip(sums) {
                        store(dst, s);
                    }
                    row += LANES;
                }
            }
        }
    } else if cs == 1
        && (m <= 1 || rs >= k as isize)
        && let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice())
    {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            let lda = if m <= 1 { k } else { rs as usize };
            // SAFETY: `a` has unit column stride, non-negative row stride `lda` (`>= k` when
            // `m > 1`), and shape `(m, k)`, so `a.as_ptr().add(r * lda + j)` is strictly in
            // bounds for all `r < m` and `j < k`.
            row = unsafe {
                simd_neon::gemv_row_major(a.as_ptr(), lda, m, k, xs, ys, conjugate, accum, alpha)
            };
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if let Some(rows) = a.as_row_major_slice() {
            if crate::x86::has_avx512f() {
                row = simd_x86_avx512::gemv_row_major(rows, m, k, xs, ys, conjugate, accum, alpha);
            } else if crate::x86::has_avx2_fma() {
                row = simd_x86::gemv_row_major(rows, m, k, xs, ys, conjugate, accum, alpha);
            }
        }

        if row == 0
            && let Some(rows) = a.as_row_major_slice()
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
        }

        for (i, dst) in ys[row..].iter_mut().enumerate() {
            let rslice = a
                .row(row + i)
                .expect("row in bounds")
                .as_slice()
                .expect("unit cs");
            let mut sum = T::ZERO;
            for (&entry, &v) in rslice.iter().zip(xs) {
                let av = if conjugate { entry.conj() } else { entry };
                sum = Arithmetic::mul_add(av, v, sum);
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
    pub(super) unsafe fn gemv_col_major<T: KernelScalar>(
        columns_ptr: *const T,
        lda: usize,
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
            // SAFETY: Caller guarantees `columns_ptr.add(j * lda + r)` is valid for `j < k, r < m`.
            unsafe {
                let cp = columns_ptr.cast::<f64>();
                let xp = xs.as_ptr().cast::<f64>();
                let do_prefetch = m >= 64;

                // Full 128-byte Apple Silicon cache-line tile (16 f64 lanes per column).
                while row + 16 <= m {
                    let z = vdupq_n_f64(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    let (mut s4, mut s5, mut s6, mut s7) = (z, z, z, z);

                    for j in 0..k {
                        if do_prefetch && j + 4 < k {
                            prefetch_l1(cp.add((j + 4) * lda + row).cast());
                        }
                        let col = cp.add(j * lda + row);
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
                        let col = cp.add(j * lda + row);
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
            // SAFETY: Caller guarantees `columns_ptr.add(j * lda + r)` is valid for `j < k, r < m`.
            unsafe {
                let cp = columns_ptr.cast::<f32>();
                let xp = xs.as_ptr().cast::<f32>();
                let do_prefetch = m >= 128;

                // Full 128-byte Apple Silicon cache-line tile (32 f32 lanes per column).
                while row + 32 <= m {
                    let z = vdupq_n_f32(0.0);
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    let (mut s4, mut s5, mut s6, mut s7) = (z, z, z, z);

                    for j in 0..k {
                        if do_prefetch && j + 4 < k {
                            prefetch_l1(cp.add((j + 4) * lda + row).cast());
                        }
                        let col = cp.add(j * lda + row);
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
                        let col = cp.add(j * lda + row);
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
            // SAFETY: Caller guarantees `columns_ptr.add(j * lda + r)` is valid for `j < k, r < m`.
            unsafe {
                let cp = columns_ptr.cast::<f64>();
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
                            prefetch_l1(cp.add((j + 4) * lda * 2 + row * 2).cast());
                        }
                        let col = cp.add((j * lda + row) * 2);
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
                        let col = cp.add((j * lda + row) * 2);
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
            // SAFETY: Caller guarantees `columns_ptr.add(j * lda + r)` is valid for `j < k, r < m`.
            unsafe {
                let cp = columns_ptr.cast::<f32>();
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
                            prefetch_l1(cp.add((j + 4) * lda * 2 + row * 2).cast());
                        }
                        let col = cp.add((j * lda + row) * 2);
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
                        let col = cp.add((j * lda + row) * 2);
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
    pub(super) unsafe fn gemv_row_major<T: KernelScalar>(
        rows_ptr: *const T,
        lda: usize,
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
            // SAFETY: Caller guarantees `rows_ptr.add(r * lda + j)` is valid for `r < m, j < k`.
            unsafe {
                let rp = rows_ptr.cast::<f32>();
                let xp = xs.as_ptr().cast::<f32>();

                // 16-row panel (4 independent NEON accumulators) hides FMA latency while
                // keeping exact deterministic j = 0..k FMA order per output lane.
                while row + 16 <= m {
                    let base = rp.add(row * lda);
                    let mut s0 = vdupq_n_f32(0.0);
                    let mut s1 = vdupq_n_f32(0.0);
                    let mut s2 = vdupq_n_f32(0.0);
                    let mut s3 = vdupq_n_f32(0.0);
                    let mut j = 0usize;

                    while j + 4 <= k {
                        let xv = vld1q_f32(xp.add(j));

                        macro_rules! step_4rows {
                            ($acc:ident, $off:expr) => {{
                                let p0 = base.add($off * lda + j);
                                let a0 = vld1q_f32(p0);
                                let a1 = vld1q_f32(p0.add(lda));
                                let a2 = vld1q_f32(p0.add(2 * lda));
                                let a3 = vld1q_f32(p0.add(3 * lda));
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
                            *slot = (*base.add(i * lda + j)).mul_add(xv, *slot);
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
                    let r0 = rp.add(row * lda);
                    let r1 = rp.add((row + 1) * lda);
                    let r2 = rp.add((row + 2) * lda);
                    let r3 = rp.add((row + 3) * lda);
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
            // SAFETY: Caller guarantees `rows_ptr.add(r * lda + j)` is valid for `r < m, j < k`.
            unsafe {
                let rp = rows_ptr.cast::<f64>();
                let xp = xs.as_ptr().cast::<f64>();

                // 8-row panel (4 independent NEON accumulators) saturates Apple Silicon FMA
                // pipes while keeping exact deterministic j = 0..k FMA order per row.
                while row + 8 <= m {
                    let r0 = rp.add(row * lda);
                    let r1 = rp.add((row + 1) * lda);
                    let r2 = rp.add((row + 2) * lda);
                    let r3 = rp.add((row + 3) * lda);
                    let r4 = rp.add((row + 4) * lda);
                    let r5 = rp.add((row + 5) * lda);
                    let r6 = rp.add((row + 6) * lda);
                    let r7 = rp.add((row + 7) * lda);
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
                    let r0 = rp.add(row * lda);
                    let r1 = rp.add((row + 1) * lda);
                    let r2 = rp.add((row + 2) * lda);
                    let r3 = rp.add((row + 3) * lda);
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

    unsafe fn hemv_lower_col_range_f64(
        cols: &[f64],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[f64],
        y: &mut [f64],
    ) {
        // SAFETY: Caller verified `cols.len() == n * n`, `x.len() == n`, `y.len() == n`,
        // and `j_start <= j_end <= n`.
        unsafe {
            let kp = cols.as_ptr();
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut j = j_start;

            while j + 4 <= j_end {
                let c0 = kp.add(j * n);
                let c1 = kp.add((j + 1) * n);
                let c2 = kp.add((j + 2) * n);
                let c3 = kp.add((j + 3) * n);

                let xj0 = *xp.add(j);
                let xj1 = *xp.add(j + 1);
                let xj2 = *xp.add(j + 2);
                let xj3 = *xp.add(j + 3);

                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut s1 = (*c1.add(j + 1)).mul_add(xj1, *yp.add(j + 1));
                let mut s2 = (*c2.add(j + 2)).mul_add(xj2, *yp.add(j + 2));
                let mut s3 = (*c3.add(j + 3)).mul_add(xj3, *yp.add(j + 3));

                let a10 = *c0.add(j + 1);
                s1 = a10.mul_add(xj0, s1);
                s0 = a10.mul_add(xj1, s0);

                let a20 = *c0.add(j + 2);
                s2 = a20.mul_add(xj0, s2);
                s0 = a20.mul_add(xj2, s0);

                let a21 = *c1.add(j + 2);
                s2 = a21.mul_add(xj1, s2);
                s1 = a21.mul_add(xj2, s1);

                let a30 = *c0.add(j + 3);
                s3 = a30.mul_add(xj0, s3);
                s0 = a30.mul_add(xj3, s0);

                let a31 = *c1.add(j + 3);
                s3 = a31.mul_add(xj1, s3);
                s1 = a31.mul_add(xj3, s1);

                let a32 = *c2.add(j + 3);
                s3 = a32.mul_add(xj2, s3);
                s2 = a32.mul_add(xj3, s2);

                let z = vdupq_n_f64(0.0);
                let (mut d0_lo, mut d1_lo, mut d2_lo, mut d3_lo) = (z, z, z, z);
                let (mut d0_hi, mut d1_hi, mut d2_hi, mut d3_hi) = (z, z, z, z);

                let mut i = j + 4;
                while i + 4 <= n {
                    let xv_lo = vld1q_f64(xp.add(i));
                    let xv_hi = vld1q_f64(xp.add(i + 2));
                    let mut yv_lo = vld1q_f64(yp.add(i));
                    let mut yv_hi = vld1q_f64(yp.add(i + 2));

                    let a0_lo = vld1q_f64(c0.add(i));
                    let a0_hi = vld1q_f64(c0.add(i + 2));
                    let a1_lo = vld1q_f64(c1.add(i));
                    let a1_hi = vld1q_f64(c1.add(i + 2));
                    let a2_lo = vld1q_f64(c2.add(i));
                    let a2_hi = vld1q_f64(c2.add(i + 2));
                    let a3_lo = vld1q_f64(c3.add(i));
                    let a3_hi = vld1q_f64(c3.add(i + 2));

                    yv_lo = vfmaq_n_f64(yv_lo, a0_lo, xj0);
                    yv_hi = vfmaq_n_f64(yv_hi, a0_hi, xj0);
                    d0_lo = vfmaq_f64(d0_lo, a0_lo, xv_lo);
                    d0_hi = vfmaq_f64(d0_hi, a0_hi, xv_hi);

                    yv_lo = vfmaq_n_f64(yv_lo, a1_lo, xj1);
                    yv_hi = vfmaq_n_f64(yv_hi, a1_hi, xj1);
                    d1_lo = vfmaq_f64(d1_lo, a1_lo, xv_lo);
                    d1_hi = vfmaq_f64(d1_hi, a1_hi, xv_hi);

                    yv_lo = vfmaq_n_f64(yv_lo, a2_lo, xj2);
                    yv_hi = vfmaq_n_f64(yv_hi, a2_hi, xj2);
                    d2_lo = vfmaq_f64(d2_lo, a2_lo, xv_lo);
                    d2_hi = vfmaq_f64(d2_hi, a2_hi, xv_hi);

                    yv_lo = vfmaq_n_f64(yv_lo, a3_lo, xj3);
                    yv_hi = vfmaq_n_f64(yv_hi, a3_hi, xj3);
                    d3_lo = vfmaq_f64(d3_lo, a3_lo, xv_lo);
                    d3_hi = vfmaq_f64(d3_hi, a3_hi, xv_hi);

                    vst1q_f64(yp.add(i), yv_lo);
                    vst1q_f64(yp.add(i + 2), yv_hi);
                    i += 4;
                }

                s0 += vaddvq_f64(vaddq_f64(d0_lo, d0_hi));
                s1 += vaddvq_f64(vaddq_f64(d1_lo, d1_hi));
                s2 += vaddvq_f64(vaddq_f64(d2_lo, d2_hi));
                s3 += vaddvq_f64(vaddq_f64(d3_lo, d3_hi));

                while i < n {
                    let xi = *xp.add(i);
                    let mut yi = *yp.add(i);
                    let a0 = *c0.add(i);
                    let a1 = *c1.add(i);
                    let a2 = *c2.add(i);
                    let a3 = *c3.add(i);

                    yi = a0.mul_add(xj0, yi);
                    s0 = a0.mul_add(xi, s0);
                    yi = a1.mul_add(xj1, yi);
                    s1 = a1.mul_add(xi, s1);
                    yi = a2.mul_add(xj2, yi);
                    s2 = a2.mul_add(xi, s2);
                    yi = a3.mul_add(xj3, yi);
                    s3 = a3.mul_add(xi, s3);

                    *yp.add(i) = yi;
                    i += 1;
                }

                *yp.add(j) = s0;
                *yp.add(j + 1) = s1;
                *yp.add(j + 2) = s2;
                *yp.add(j + 3) = s3;
                j += 4;
            }

            while j < j_end {
                let c0 = kp.add(j * n);
                let xj0 = *xp.add(j);
                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut d0 = vdupq_n_f64(0.0);
                let mut i = j + 1;

                while i + 2 <= n {
                    let a0 = vld1q_f64(c0.add(i));
                    let xv = vld1q_f64(xp.add(i));
                    let yv = vld1q_f64(yp.add(i));
                    vst1q_f64(yp.add(i), vfmaq_n_f64(yv, a0, xj0));
                    d0 = vfmaq_f64(d0, a0, xv);
                    i += 2;
                }
                s0 += vaddvq_f64(d0);

                while i < n {
                    let a0 = *c0.add(i);
                    *yp.add(i) = a0.mul_add(xj0, *yp.add(i));
                    s0 = a0.mul_add(*xp.add(i), s0);
                    i += 1;
                }

                *yp.add(j) = s0;
                j += 1;
            }
        }
    }

    unsafe fn hemv_lower_col_range_f32(
        cols: &[f32],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[f32],
        y: &mut [f32],
    ) {
        // SAFETY: Caller verified `cols.len() == n * n`, `x.len() == n`, `y.len() == n`,
        // and `j_start <= j_end <= n`.
        unsafe {
            let kp = cols.as_ptr();
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut j = j_start;

            while j + 4 <= j_end {
                let c0 = kp.add(j * n);
                let c1 = kp.add((j + 1) * n);
                let c2 = kp.add((j + 2) * n);
                let c3 = kp.add((j + 3) * n);

                let xj0 = *xp.add(j);
                let xj1 = *xp.add(j + 1);
                let xj2 = *xp.add(j + 2);
                let xj3 = *xp.add(j + 3);

                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut s1 = (*c1.add(j + 1)).mul_add(xj1, *yp.add(j + 1));
                let mut s2 = (*c2.add(j + 2)).mul_add(xj2, *yp.add(j + 2));
                let mut s3 = (*c3.add(j + 3)).mul_add(xj3, *yp.add(j + 3));

                let a10 = *c0.add(j + 1);
                s1 = a10.mul_add(xj0, s1);
                s0 = a10.mul_add(xj1, s0);

                let a20 = *c0.add(j + 2);
                s2 = a20.mul_add(xj0, s2);
                s0 = a20.mul_add(xj2, s0);

                let a21 = *c1.add(j + 2);
                s2 = a21.mul_add(xj1, s2);
                s1 = a21.mul_add(xj2, s1);

                let a30 = *c0.add(j + 3);
                s3 = a30.mul_add(xj0, s3);
                s0 = a30.mul_add(xj3, s0);

                let a31 = *c1.add(j + 3);
                s3 = a31.mul_add(xj1, s3);
                s1 = a31.mul_add(xj3, s1);

                let a32 = *c2.add(j + 3);
                s3 = a32.mul_add(xj2, s3);
                s2 = a32.mul_add(xj3, s2);

                let z = vdupq_n_f32(0.0);
                let (mut d0_lo, mut d1_lo, mut d2_lo, mut d3_lo) = (z, z, z, z);
                let (mut d0_hi, mut d1_hi, mut d2_hi, mut d3_hi) = (z, z, z, z);

                let mut i = j + 4;
                while i + 8 <= n {
                    let xv_lo = vld1q_f32(xp.add(i));
                    let xv_hi = vld1q_f32(xp.add(i + 4));
                    let mut yv_lo = vld1q_f32(yp.add(i));
                    let mut yv_hi = vld1q_f32(yp.add(i + 4));

                    let a0_lo = vld1q_f32(c0.add(i));
                    let a0_hi = vld1q_f32(c0.add(i + 4));
                    let a1_lo = vld1q_f32(c1.add(i));
                    let a1_hi = vld1q_f32(c1.add(i + 4));
                    let a2_lo = vld1q_f32(c2.add(i));
                    let a2_hi = vld1q_f32(c2.add(i + 4));
                    let a3_lo = vld1q_f32(c3.add(i));
                    let a3_hi = vld1q_f32(c3.add(i + 4));

                    yv_lo = vfmaq_n_f32(yv_lo, a0_lo, xj0);
                    yv_hi = vfmaq_n_f32(yv_hi, a0_hi, xj0);
                    d0_lo = vfmaq_f32(d0_lo, a0_lo, xv_lo);
                    d0_hi = vfmaq_f32(d0_hi, a0_hi, xv_hi);

                    yv_lo = vfmaq_n_f32(yv_lo, a1_lo, xj1);
                    yv_hi = vfmaq_n_f32(yv_hi, a1_hi, xj1);
                    d1_lo = vfmaq_f32(d1_lo, a1_lo, xv_lo);
                    d1_hi = vfmaq_f32(d1_hi, a1_hi, xv_hi);

                    yv_lo = vfmaq_n_f32(yv_lo, a2_lo, xj2);
                    yv_hi = vfmaq_n_f32(yv_hi, a2_hi, xj2);
                    d2_lo = vfmaq_f32(d2_lo, a2_lo, xv_lo);
                    d2_hi = vfmaq_f32(d2_hi, a2_hi, xv_hi);

                    yv_lo = vfmaq_n_f32(yv_lo, a3_lo, xj3);
                    yv_hi = vfmaq_n_f32(yv_hi, a3_hi, xj3);
                    d3_lo = vfmaq_f32(d3_lo, a3_lo, xv_lo);
                    d3_hi = vfmaq_f32(d3_hi, a3_hi, xv_hi);

                    vst1q_f32(yp.add(i), yv_lo);
                    vst1q_f32(yp.add(i + 4), yv_hi);
                    i += 8;
                }

                s0 += vaddvq_f32(vaddq_f32(d0_lo, d0_hi));
                s1 += vaddvq_f32(vaddq_f32(d1_lo, d1_hi));
                s2 += vaddvq_f32(vaddq_f32(d2_lo, d2_hi));
                s3 += vaddvq_f32(vaddq_f32(d3_lo, d3_hi));

                while i < n {
                    let xi = *xp.add(i);
                    let mut yi = *yp.add(i);
                    let a0 = *c0.add(i);
                    let a1 = *c1.add(i);
                    let a2 = *c2.add(i);
                    let a3 = *c3.add(i);

                    yi = a0.mul_add(xj0, yi);
                    s0 = a0.mul_add(xi, s0);
                    yi = a1.mul_add(xj1, yi);
                    s1 = a1.mul_add(xi, s1);
                    yi = a2.mul_add(xj2, yi);
                    s2 = a2.mul_add(xi, s2);
                    yi = a3.mul_add(xj3, yi);
                    s3 = a3.mul_add(xi, s3);

                    *yp.add(i) = yi;
                    i += 1;
                }

                *yp.add(j) = s0;
                *yp.add(j + 1) = s1;
                *yp.add(j + 2) = s2;
                *yp.add(j + 3) = s3;
                j += 4;
            }

            while j < j_end {
                let c0 = kp.add(j * n);
                let xj0 = *xp.add(j);
                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut i = j + 1;

                while i < n {
                    let a0 = *c0.add(i);
                    *yp.add(i) = a0.mul_add(xj0, *yp.add(i));
                    s0 = a0.mul_add(*xp.add(i), s0);
                    i += 1;
                }

                *yp.add(j) = s0;
                j += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_rot_pair<T: KernelScalar>(
        a: &mut [T],
        b: &mut [T],
        c: T::Real,
        s_ab: T,
        s_ba: T,
    ) -> bool {
        let n = a.len();
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `T == f64`; `a` and `b` have equal length `n`.
            unsafe {
                let cv = *(&c as *const T::Real).cast::<f64>();
                let sab = *(&s_ab as *const T).cast::<f64>();
                let sba = *(&s_ba as *const T).cast::<f64>();
                let ap = a.as_mut_ptr().cast::<f64>();
                let bp = b.as_mut_ptr().cast::<f64>();
                let mut i = 0usize;

                while i + 8 <= n {
                    let a0 = vld1q_f64(ap.add(i));
                    let a1 = vld1q_f64(ap.add(i + 2));
                    let a2 = vld1q_f64(ap.add(i + 4));
                    let a3 = vld1q_f64(ap.add(i + 6));
                    let b0 = vld1q_f64(bp.add(i));
                    let b1 = vld1q_f64(bp.add(i + 2));
                    let b2 = vld1q_f64(bp.add(i + 4));
                    let b3 = vld1q_f64(bp.add(i + 6));

                    vst1q_f64(ap.add(i), vfmaq_n_f64(vmulq_n_f64(a0, cv), b0, sab));
                    vst1q_f64(ap.add(i + 2), vfmaq_n_f64(vmulq_n_f64(a1, cv), b1, sab));
                    vst1q_f64(ap.add(i + 4), vfmaq_n_f64(vmulq_n_f64(a2, cv), b2, sab));
                    vst1q_f64(ap.add(i + 6), vfmaq_n_f64(vmulq_n_f64(a3, cv), b3, sab));

                    vst1q_f64(bp.add(i), vfmaq_n_f64(vmulq_n_f64(b0, cv), a0, sba));
                    vst1q_f64(bp.add(i + 2), vfmaq_n_f64(vmulq_n_f64(b1, cv), a1, sba));
                    vst1q_f64(bp.add(i + 4), vfmaq_n_f64(vmulq_n_f64(b2, cv), a2, sba));
                    vst1q_f64(bp.add(i + 6), vfmaq_n_f64(vmulq_n_f64(b3, cv), a3, sba));
                    i += 8;
                }
                while i + 2 <= n {
                    let a0 = vld1q_f64(ap.add(i));
                    let b0 = vld1q_f64(bp.add(i));
                    vst1q_f64(ap.add(i), vfmaq_n_f64(vmulq_n_f64(a0, cv), b0, sab));
                    vst1q_f64(bp.add(i), vfmaq_n_f64(vmulq_n_f64(b0, cv), a0, sba));
                    i += 2;
                }
                while i < n {
                    let av = *ap.add(i);
                    let bv = *bp.add(i);
                    *ap.add(i) = sab.mul_add(bv, av * cv);
                    *bp.add(i) = sba.mul_add(av, bv * cv);
                    i += 1;
                }
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `T == f32`; `a` and `b` have equal length `n`.
            unsafe {
                let cv = *(&c as *const T::Real).cast::<f32>();
                let sab = *(&s_ab as *const T).cast::<f32>();
                let sba = *(&s_ba as *const T).cast::<f32>();
                let ap = a.as_mut_ptr().cast::<f32>();
                let bp = b.as_mut_ptr().cast::<f32>();
                let mut i = 0usize;

                while i + 8 <= n {
                    let a0 = vld1q_f32(ap.add(i));
                    let a1 = vld1q_f32(ap.add(i + 4));
                    let b0 = vld1q_f32(bp.add(i));
                    let b1 = vld1q_f32(bp.add(i + 4));

                    vst1q_f32(ap.add(i), vfmaq_n_f32(vmulq_n_f32(a0, cv), b0, sab));
                    vst1q_f32(ap.add(i + 4), vfmaq_n_f32(vmulq_n_f32(a1, cv), b1, sab));
                    vst1q_f32(bp.add(i), vfmaq_n_f32(vmulq_n_f32(b0, cv), a0, sba));
                    vst1q_f32(bp.add(i + 4), vfmaq_n_f32(vmulq_n_f32(b1, cv), a1, sba));
                    i += 8;
                }
                while i < n {
                    let av = *ap.add(i);
                    let bv = *bp.add(i);
                    *ap.add(i) = sab.mul_add(bv, av * cv);
                    *bp.add(i) = sba.mul_add(av, bv * cv);
                    i += 1;
                }
            }
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn try_rot_pair_cols4<T: KernelScalar>(
        a0: &mut [T],
        a1: &mut [T],
        a2: &mut [T],
        a3: &mut [T],
        b: &mut [T],
        c: [T::Real; 4],
        s_ab: [T; 4],
        s_ba: [T; 4],
    ) -> bool {
        let n = a0.len();
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `T == f64`; all 5 slices have length `n`.
            unsafe {
                let cv = *(&c as *const [T::Real; 4]).cast::<[f64; 4]>();
                let sab = *(&s_ab as *const [T; 4]).cast::<[f64; 4]>();
                let sba = *(&s_ba as *const [T; 4]).cast::<[f64; 4]>();
                let p0 = a0.as_mut_ptr().cast::<f64>();
                let p1 = a1.as_mut_ptr().cast::<f64>();
                let p2 = a2.as_mut_ptr().cast::<f64>();
                let p3 = a3.as_mut_ptr().cast::<f64>();
                let bp = b.as_mut_ptr().cast::<f64>();
                let mut i = 0usize;

                while i + 4 <= n {
                    let mut bv_lo = vld1q_f64(bp.add(i));
                    let mut bv_hi = vld1q_f64(bp.add(i + 2));

                    let v0_lo = vld1q_f64(p0.add(i));
                    let v0_hi = vld1q_f64(p0.add(i + 2));
                    vst1q_f64(
                        p0.add(i),
                        vfmaq_n_f64(vmulq_n_f64(v0_lo, cv[0]), bv_lo, sab[0]),
                    );
                    vst1q_f64(
                        p0.add(i + 2),
                        vfmaq_n_f64(vmulq_n_f64(v0_hi, cv[0]), bv_hi, sab[0]),
                    );
                    bv_lo = vfmaq_n_f64(vmulq_n_f64(bv_lo, cv[0]), v0_lo, sba[0]);
                    bv_hi = vfmaq_n_f64(vmulq_n_f64(bv_hi, cv[0]), v0_hi, sba[0]);

                    let v1_lo = vld1q_f64(p1.add(i));
                    let v1_hi = vld1q_f64(p1.add(i + 2));
                    vst1q_f64(
                        p1.add(i),
                        vfmaq_n_f64(vmulq_n_f64(v1_lo, cv[1]), bv_lo, sab[1]),
                    );
                    vst1q_f64(
                        p1.add(i + 2),
                        vfmaq_n_f64(vmulq_n_f64(v1_hi, cv[1]), bv_hi, sab[1]),
                    );
                    bv_lo = vfmaq_n_f64(vmulq_n_f64(bv_lo, cv[1]), v1_lo, sba[1]);
                    bv_hi = vfmaq_n_f64(vmulq_n_f64(bv_hi, cv[1]), v1_hi, sba[1]);

                    let v2_lo = vld1q_f64(p2.add(i));
                    let v2_hi = vld1q_f64(p2.add(i + 2));
                    vst1q_f64(
                        p2.add(i),
                        vfmaq_n_f64(vmulq_n_f64(v2_lo, cv[2]), bv_lo, sab[2]),
                    );
                    vst1q_f64(
                        p2.add(i + 2),
                        vfmaq_n_f64(vmulq_n_f64(v2_hi, cv[2]), bv_hi, sab[2]),
                    );
                    bv_lo = vfmaq_n_f64(vmulq_n_f64(bv_lo, cv[2]), v2_lo, sba[2]);
                    bv_hi = vfmaq_n_f64(vmulq_n_f64(bv_hi, cv[2]), v2_hi, sba[2]);

                    let v3_lo = vld1q_f64(p3.add(i));
                    let v3_hi = vld1q_f64(p3.add(i + 2));
                    vst1q_f64(
                        p3.add(i),
                        vfmaq_n_f64(vmulq_n_f64(v3_lo, cv[3]), bv_lo, sab[3]),
                    );
                    vst1q_f64(
                        p3.add(i + 2),
                        vfmaq_n_f64(vmulq_n_f64(v3_hi, cv[3]), bv_hi, sab[3]),
                    );
                    bv_lo = vfmaq_n_f64(vmulq_n_f64(bv_lo, cv[3]), v3_lo, sba[3]);
                    bv_hi = vfmaq_n_f64(vmulq_n_f64(bv_hi, cv[3]), v3_hi, sba[3]);

                    vst1q_f64(bp.add(i), bv_lo);
                    vst1q_f64(bp.add(i + 2), bv_hi);
                    i += 4;
                }

                while i < n {
                    let mut bv = *bp.add(i);
                    let v0 = *p0.add(i);
                    *p0.add(i) = sab[0].mul_add(bv, v0 * cv[0]);
                    bv = sba[0].mul_add(v0, bv * cv[0]);

                    let v1 = *p1.add(i);
                    *p1.add(i) = sab[1].mul_add(bv, v1 * cv[1]);
                    bv = sba[1].mul_add(v1, bv * cv[1]);

                    let v2 = *p2.add(i);
                    *p2.add(i) = sab[2].mul_add(bv, v2 * cv[2]);
                    bv = sba[2].mul_add(v2, bv * cv[2]);

                    let v3 = *p3.add(i);
                    *p3.add(i) = sab[3].mul_add(bv, v3 * cv[3]);
                    *bp.add(i) = sba[3].mul_add(v3, bv * cv[3]);
                    i += 1;
                }
            }
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn try_hemv_lower_col_range<T: KernelScalar>(
        cols: &[T],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[T],
        y: &mut [T],
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `T == f64`; caller validated all slice bounds.
            unsafe {
                let cs = core::slice::from_raw_parts(cols.as_ptr().cast::<f64>(), cols.len());
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f64>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f64>(), y.len());
                hemv_lower_col_range_f64(cs, n, j_start, j_end, xs, ys);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `T == f32`; caller validated all slice bounds.
            unsafe {
                let cs = core::slice::from_raw_parts(cols.as_ptr().cast::<f32>(), cols.len());
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f32>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f32>(), y.len());
                hemv_lower_col_range_f32(cs, n, j_start, j_end, xs, ys);
            }
            return true;
        }
        false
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
    pub(super) unsafe fn fma_slice_f64(a: *const f64, b: *const f64, dst: *mut f64, n: usize) {
        // SAFETY: Caller verified AVX2+FMA and valid `n`-element slices.
        unsafe {
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm256_loadu_pd(a.add(i));
                let vb = _mm256_loadu_pd(b.add(i));
                let vd = _mm256_loadu_pd(dst.add(i));
                _mm256_storeu_pd(dst.add(i), _mm256_fmadd_pd(va, vb, vd));
                i += 4;
            }
            while i < n {
                *dst.add(i) = (*a.add(i)).mul_add(*b.add(i), *dst.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fnma_slice_f64(a: *const f64, b: *const f64, dst: *mut f64, n: usize) {
        // SAFETY: Caller verified AVX2+FMA and valid `n`-element slices.
        unsafe {
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm256_loadu_pd(a.add(i));
                let vb = _mm256_loadu_pd(b.add(i));
                let vd = _mm256_loadu_pd(dst.add(i));
                _mm256_storeu_pd(dst.add(i), _mm256_fnmadd_pd(va, vb, vd));
                i += 4;
            }
            while i < n {
                *dst.add(i) = (-(*a.add(i))).mul_add(*b.add(i), *dst.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fma_slice_c64_planar(
        ar: *const f64,
        ai: *const f64,
        br: *const f64,
        bi: *const f64,
        dr: *mut f64,
        di: *mut f64,
        n: usize,
    ) {
        // SAFETY: Caller verified AVX2+FMA and valid `n`-element slices.
        unsafe {
            let mut i = 0usize;
            while i + 4 <= n {
                let var = _mm256_loadu_pd(ar.add(i));
                let vai = _mm256_loadu_pd(ai.add(i));
                let vbr = _mm256_loadu_pd(br.add(i));
                let vbi = _mm256_loadu_pd(bi.add(i));
                let vdr = _mm256_loadu_pd(dr.add(i));
                let vdi = _mm256_loadu_pd(di.add(i));
                let tr = _mm256_fmadd_pd(var, vbr, vdr);
                _mm256_storeu_pd(dr.add(i), _mm256_fnmadd_pd(vai, vbi, tr));
                let ti = _mm256_fmadd_pd(var, vbi, vdi);
                _mm256_storeu_pd(di.add(i), _mm256_fmadd_pd(vai, vbr, ti));
                i += 4;
            }
            while i < n {
                let tr = (*ar.add(i)).mul_add(*br.add(i), *dr.add(i));
                *dr.add(i) = (-(*ai.add(i))).mul_add(*bi.add(i), tr);
                let ti = (*ar.add(i)).mul_add(*bi.add(i), *di.add(i));
                *di.add(i) = (*ai.add(i)).mul_add(*br.add(i), ti);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn fnma_slice_c64_planar(
        ar: *const f64,
        ai: *const f64,
        br: *const f64,
        bi: *const f64,
        dr: *mut f64,
        di: *mut f64,
        n: usize,
        conj_a: bool,
    ) {
        // SAFETY: Caller verified AVX2+FMA and valid `n`-element slices.
        unsafe {
            let mut i = 0usize;
            if conj_a {
                while i + 4 <= n {
                    let var = _mm256_loadu_pd(ar.add(i));
                    let vai = _mm256_loadu_pd(ai.add(i));
                    let vbr = _mm256_loadu_pd(br.add(i));
                    let vbi = _mm256_loadu_pd(bi.add(i));
                    let vdr = _mm256_loadu_pd(dr.add(i));
                    let vdi = _mm256_loadu_pd(di.add(i));
                    let tr = _mm256_fnmadd_pd(var, vbr, vdr);
                    _mm256_storeu_pd(dr.add(i), _mm256_fnmadd_pd(vai, vbi, tr));
                    let ti = _mm256_fnmadd_pd(var, vbi, vdi);
                    _mm256_storeu_pd(di.add(i), _mm256_fmadd_pd(vai, vbr, ti));
                    i += 4;
                }
                while i < n {
                    let tr = (-(*ar.add(i))).mul_add(*br.add(i), *dr.add(i));
                    *dr.add(i) = (-(*ai.add(i))).mul_add(*bi.add(i), tr);
                    let ti = (-(*ar.add(i))).mul_add(*bi.add(i), *di.add(i));
                    *di.add(i) = (*ai.add(i)).mul_add(*br.add(i), ti);
                    i += 1;
                }
            } else {
                while i + 4 <= n {
                    let var = _mm256_loadu_pd(ar.add(i));
                    let vai = _mm256_loadu_pd(ai.add(i));
                    let vbr = _mm256_loadu_pd(br.add(i));
                    let vbi = _mm256_loadu_pd(bi.add(i));
                    let vdr = _mm256_loadu_pd(dr.add(i));
                    let vdi = _mm256_loadu_pd(di.add(i));
                    let tr = _mm256_fnmadd_pd(var, vbr, vdr);
                    _mm256_storeu_pd(dr.add(i), _mm256_fmadd_pd(vai, vbi, tr));
                    let ti = _mm256_fnmadd_pd(var, vbi, vdi);
                    _mm256_storeu_pd(di.add(i), _mm256_fnmadd_pd(vai, vbr, ti));
                    i += 4;
                }
                while i < n {
                    let tr = (-(*ar.add(i))).mul_add(*br.add(i), *dr.add(i));
                    *dr.add(i) = (*ai.add(i)).mul_add(*bi.add(i), tr);
                    let ti = (-(*ar.add(i))).mul_add(*bi.add(i), *di.add(i));
                    *di.add(i) = (-(*ai.add(i))).mul_add(*br.add(i), ti);
                    i += 1;
                }
            }
        }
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

    #[target_feature(enable = "avx2,fma")]
    unsafe fn rot_pair_f64(a: &mut [f64], b: &mut [f64], c: f64, s_ab: f64, s_ba: f64) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `a` and `b` have length >= `n`.
        unsafe {
            let vc = _mm256_set1_pd(c);
            let vs_ab = _mm256_set1_pd(s_ab);
            let vs_ba = _mm256_set1_pd(s_ba);
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                let va0 = _mm256_loadu_pd(pa.add(i));
                let vb0 = _mm256_loadu_pd(pb.add(i));
                let va1 = _mm256_loadu_pd(pa.add(i + 4));
                let vb1 = _mm256_loadu_pd(pb.add(i + 4));
                let na0 = _mm256_fmadd_pd(vs_ab, vb0, _mm256_mul_pd(vc, va0));
                let nb0 = _mm256_fmadd_pd(vs_ba, va0, _mm256_mul_pd(vc, vb0));
                let na1 = _mm256_fmadd_pd(vs_ab, vb1, _mm256_mul_pd(vc, va1));
                let nb1 = _mm256_fmadd_pd(vs_ba, va1, _mm256_mul_pd(vc, vb1));
                _mm256_storeu_pd(pa.add(i), na0);
                _mm256_storeu_pd(pb.add(i), nb0);
                _mm256_storeu_pd(pa.add(i + 4), na1);
                _mm256_storeu_pd(pb.add(i + 4), nb1);
                i += 8;
            }
            while i + 4 <= n {
                let va = _mm256_loadu_pd(pa.add(i));
                let vb = _mm256_loadu_pd(pb.add(i));
                _mm256_storeu_pd(pa.add(i), _mm256_fmadd_pd(vs_ab, vb, _mm256_mul_pd(vc, va)));
                _mm256_storeu_pd(pb.add(i), _mm256_fmadd_pd(vs_ba, va, _mm256_mul_pd(vc, vb)));
                i += 4;
            }
            while i < n {
                let av = *pa.add(i);
                let bv = *pb.add(i);
                *pa.add(i) = s_ab.mul_add(bv, c * av);
                *pb.add(i) = s_ba.mul_add(av, c * bv);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn rot_pair_f32(a: &mut [f32], b: &mut [f32], c: f32, s_ab: f32, s_ba: f32) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `a` and `b` have length >= `n`.
        unsafe {
            let vc = _mm256_set1_ps(c);
            let vs_ab = _mm256_set1_ps(s_ab);
            let vs_ba = _mm256_set1_ps(s_ba);
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let va0 = _mm256_loadu_ps(pa.add(i));
                let vb0 = _mm256_loadu_ps(pb.add(i));
                let va1 = _mm256_loadu_ps(pa.add(i + 8));
                let vb1 = _mm256_loadu_ps(pb.add(i + 8));
                _mm256_storeu_ps(
                    pa.add(i),
                    _mm256_fmadd_ps(vs_ab, vb0, _mm256_mul_ps(vc, va0)),
                );
                _mm256_storeu_ps(
                    pb.add(i),
                    _mm256_fmadd_ps(vs_ba, va0, _mm256_mul_ps(vc, vb0)),
                );
                _mm256_storeu_ps(
                    pa.add(i + 8),
                    _mm256_fmadd_ps(vs_ab, vb1, _mm256_mul_ps(vc, va1)),
                );
                _mm256_storeu_ps(
                    pb.add(i + 8),
                    _mm256_fmadd_ps(vs_ba, va1, _mm256_mul_ps(vc, vb1)),
                );
                i += 16;
            }
            while i + 8 <= n {
                let va = _mm256_loadu_ps(pa.add(i));
                let vb = _mm256_loadu_ps(pb.add(i));
                _mm256_storeu_ps(pa.add(i), _mm256_fmadd_ps(vs_ab, vb, _mm256_mul_ps(vc, va)));
                _mm256_storeu_ps(pb.add(i), _mm256_fmadd_ps(vs_ba, va, _mm256_mul_ps(vc, vb)));
                i += 8;
            }
            while i < n {
                let av = *pa.add(i);
                let bv = *pb.add(i);
                *pa.add(i) = s_ab.mul_add(bv, c * av);
                *pb.add(i) = s_ba.mul_add(av, c * bv);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn rot_pair_c64(
        a: &mut [Complex<f64>],
        b: &mut [Complex<f64>],
        c: f64,
        s_ab: Complex<f64>,
        s_ba: Complex<f64>,
    ) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `Complex<f64>` is `#[repr(C)]` `[f64; 2]`.
        unsafe {
            let vc = _mm256_set1_pd(c);
            let sr_ab = _mm256_set1_pd(s_ab.re);
            let si_ab = _mm256_set_pd(s_ab.im, -s_ab.im, s_ab.im, -s_ab.im);
            let sr_ba = _mm256_set1_pd(s_ba.re);
            let si_ba = _mm256_set_pd(s_ba.im, -s_ba.im, s_ba.im, -s_ba.im);
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 2 <= n {
                let va = _mm256_loadu_pd(pa.add(i).cast::<f64>());
                let vb = _mm256_loadu_pd(pb.add(i).cast::<f64>());
                let vb_sw = _mm256_permute_pd::<0x05>(vb);
                let va_sw = _mm256_permute_pd::<0x05>(va);
                let na = _mm256_fmadd_pd(
                    si_ab,
                    vb_sw,
                    _mm256_fmadd_pd(sr_ab, vb, _mm256_mul_pd(vc, va)),
                );
                let nb = _mm256_fmadd_pd(
                    si_ba,
                    va_sw,
                    _mm256_fmadd_pd(sr_ba, va, _mm256_mul_pd(vc, vb)),
                );
                _mm256_storeu_pd(pa.add(i).cast::<f64>(), na);
                _mm256_storeu_pd(pb.add(i).cast::<f64>(), nb);
                i += 2;
            }
            while i < n {
                let av = *pa.add(i);
                let bv = *pb.add(i);
                let na_re = (-s_ab.im).mul_add(bv.im, s_ab.re.mul_add(bv.re, c * av.re));
                let na_im = s_ab.im.mul_add(bv.re, s_ab.re.mul_add(bv.im, c * av.im));
                let nb_re = (-s_ba.im).mul_add(av.im, s_ba.re.mul_add(av.re, c * bv.re));
                let nb_im = s_ba.im.mul_add(av.re, s_ba.re.mul_add(av.im, c * bv.im));
                *pa.add(i) = Complex::new(na_re, na_im);
                *pb.add(i) = Complex::new(nb_re, nb_im);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn rot_pair_c32(
        a: &mut [Complex<f32>],
        b: &mut [Complex<f32>],
        c: f32,
        s_ab: Complex<f32>,
        s_ba: Complex<f32>,
    ) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `Complex<f32>` is `#[repr(C)]` `[f32; 2]`.
        unsafe {
            let vc = _mm256_set1_ps(c);
            let sr_ab = _mm256_set1_ps(s_ab.re);
            let si_ab = _mm256_set_ps(
                s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im,
            );
            let sr_ba = _mm256_set1_ps(s_ba.re);
            let si_ba = _mm256_set_ps(
                s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im,
            );
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm256_loadu_ps(pa.add(i).cast::<f32>());
                let vb = _mm256_loadu_ps(pb.add(i).cast::<f32>());
                let vb_sw = _mm256_permute_ps::<0xB1>(vb);
                let va_sw = _mm256_permute_ps::<0xB1>(va);
                let na = _mm256_fmadd_ps(
                    si_ab,
                    vb_sw,
                    _mm256_fmadd_ps(sr_ab, vb, _mm256_mul_ps(vc, va)),
                );
                let nb = _mm256_fmadd_ps(
                    si_ba,
                    va_sw,
                    _mm256_fmadd_ps(sr_ba, va, _mm256_mul_ps(vc, vb)),
                );
                _mm256_storeu_ps(pa.add(i).cast::<f32>(), na);
                _mm256_storeu_ps(pb.add(i).cast::<f32>(), nb);
                i += 4;
            }
            while i < n {
                let av = *pa.add(i);
                let bv = *pb.add(i);
                let na_re = (-s_ab.im).mul_add(bv.im, s_ab.re.mul_add(bv.re, c * av.re));
                let na_im = s_ab.im.mul_add(bv.re, s_ab.re.mul_add(bv.im, c * av.im));
                let nb_re = (-s_ba.im).mul_add(av.im, s_ba.re.mul_add(av.re, c * bv.re));
                let nb_im = s_ba.im.mul_add(av.re, s_ba.re.mul_add(av.im, c * bv.im));
                *pa.add(i) = Complex::new(na_re, na_im);
                *pb.add(i) = Complex::new(nb_re, nb_im);
                i += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_rot_pair<T: KernelScalar>(
        a: &mut [T],
        b: &mut [T],
        c: T::Real,
        s_ab: T,
        s_ba: T,
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64` (`T::Real == f64`).
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f64>();
                let sab = *(&s_ab as *const T).cast::<f64>();
                let sba = *(&s_ba as *const T).cast::<f64>();
                let as_ = core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<f64>(), a.len());
                let bs_ = core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<f64>(), b.len());
                rot_pair_f64(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32` (`T::Real == f32`).
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f32>();
                let sab = *(&s_ab as *const T).cast::<f32>();
                let sba = *(&s_ba as *const T).cast::<f32>();
                let as_ = core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<f32>(), a.len());
                let bs_ = core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<f32>(), b.len());
                rot_pair_f32(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f64>();
                let sab = *(&s_ab as *const T).cast::<Complex<f64>>();
                let sba = *(&s_ba as *const T).cast::<Complex<f64>>();
                let as_ =
                    core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Complex<f64>>(), a.len());
                let bs_ =
                    core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Complex<f64>>(), b.len());
                rot_pair_c64(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f32>();
                let sab = *(&s_ab as *const T).cast::<Complex<f32>>();
                let sba = *(&s_ba as *const T).cast::<Complex<f32>>();
                let as_ =
                    core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Complex<f32>>(), a.len());
                let bs_ =
                    core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Complex<f32>>(), b.len());
                rot_pair_c32(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_conj_f64(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `a` and `b` have length >= `n`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s0 = _mm256_setzero_pd();
            let mut s1 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= n {
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0);
                s1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(pa.add(i + 4)),
                    _mm256_loadu_pd(pb.add(i + 4)),
                    s1,
                );
                i += 8;
            }
            while i + 4 <= n {
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0);
                i += 4;
            }
            let sum_v = _mm256_add_pd(s0, s1);
            let mut tmp = [0.0_f64; 4];
            _mm256_storeu_pd(tmp.as_mut_ptr(), sum_v);
            let mut acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
            while i < n {
                acc = (*pa.add(i)).mul_add(*pb.add(i), acc);
                i += 1;
            }
            acc
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_conj_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `a` and `b` have length >= `n`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    s1,
                );
                i += 16;
            }
            while i + 8 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
                i += 8;
            }
            let sum_v = _mm256_add_ps(s0, s1);
            let mut tmp = [0.0_f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), sum_v);
            let mut acc =
                ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
            while i < n {
                acc = (*pa.add(i)).mul_add(*pb.add(i), acc);
                i += 1;
            }
            acc
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_conj_c64(a: &[Complex<f64>], b: &[Complex<f64>]) -> Complex<f64> {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `Complex<f64>` is `#[repr(C)]` `[f64; 2]`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s_re = _mm256_setzero_pd();
            let mut s_im = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 2 <= n {
                let va = _mm256_loadu_pd(pa.add(i).cast::<f64>());
                let vb = _mm256_loadu_pd(pb.add(i).cast::<f64>());
                let vb_sw = _mm256_permute_pd::<0x05>(vb);
                s_re = _mm256_fmadd_pd(va, vb, s_re);
                s_im = _mm256_fmadd_pd(va, vb_sw, s_im);
                i += 2;
            }
            let mut tre = [0.0_f64; 4];
            let mut tim = [0.0_f64; 4];
            _mm256_storeu_pd(tre.as_mut_ptr(), s_re);
            _mm256_storeu_pd(tim.as_mut_ptr(), s_im);
            let mut re = (tre[0] + tre[1]) + (tre[2] + tre[3]);
            let mut im = (tim[0] - tim[1]) + (tim[2] - tim[3]);
            while i < n {
                let av = *pa.add(i);
                let bv = *pb.add(i);
                re = av.im.mul_add(bv.im, av.re.mul_add(bv.re, re));
                im = (-av.im).mul_add(bv.re, av.re.mul_add(bv.im, im));
                i += 1;
            }
            Complex::new(re, im)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_conj_c32(a: &[Complex<f32>], b: &[Complex<f32>]) -> Complex<f32> {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified AVX2+FMA; `Complex<f32>` is `#[repr(C)]` `[f32; 2]`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s_re = _mm256_setzero_ps();
            let mut s_im = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm256_loadu_ps(pa.add(i).cast::<f32>());
                let vb = _mm256_loadu_ps(pb.add(i).cast::<f32>());
                let vb_sw = _mm256_permute_ps::<0xB1>(vb);
                s_re = _mm256_fmadd_ps(va, vb, s_re);
                s_im = _mm256_fmadd_ps(va, vb_sw, s_im);
                i += 4;
            }
            let mut tre = [0.0_f32; 8];
            let mut tim = [0.0_f32; 8];
            _mm256_storeu_ps(tre.as_mut_ptr(), s_re);
            _mm256_storeu_ps(tim.as_mut_ptr(), s_im);
            let mut re =
                ((tre[0] + tre[1]) + (tre[2] + tre[3])) + ((tre[4] + tre[5]) + (tre[6] + tre[7]));
            let mut im =
                ((tim[0] - tim[1]) + (tim[2] - tim[3])) + ((tim[4] - tim[5]) + (tim[6] - tim[7]));
            while i < n {
                let av = *pa.add(i);
                let bv = *pb.add(i);
                re = av.im.mul_add(bv.im, av.re.mul_add(bv.re, re));
                im = (-av.im).mul_add(bv.re, av.re.mul_add(bv.im, im));
                i += 1;
            }
            Complex::new(re, im)
        }
    }

    #[inline]
    pub(super) fn try_dot_conj<T: KernelScalar>(a: &[T], b: &[T]) -> Option<T> {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<f64>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<f64>(), b.len());
                let res = dot_conj_f64(as_, bs_);
                return Some(*(&res as *const f64).cast::<T>());
            }
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<f32>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<f32>(), b.len());
                let res = dot_conj_f32(as_, bs_);
                return Some(*(&res as *const f32).cast::<T>());
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<Complex<f64>>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<Complex<f64>>(), b.len());
                let res = dot_conj_c64(as_, bs_);
                return Some(*(&res as *const Complex<f64>).cast::<T>());
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<Complex<f32>>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<Complex<f32>>(), b.len());
                let res = dot_conj_c32(as_, bs_);
                return Some(*(&res as *const Complex<f32>).cast::<T>());
            }
        }
        None
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rot_upper_cols4_f64(
        c0: &mut [f64],
        c1: &mut [f64],
        c2: &mut [f64],
        c3: &mut [f64],
        cs: &[f64],
        sn: &[f64],
        y: &mut [f64; 4],
        reverse: bool,
        downdate: bool,
    ) {
        let n = cs.len();
        // SAFETY: Caller verified AVX2+FMA; all slices have length >= `n`.
        unsafe {
            let mut vy = _mm256_loadu_pd(y.as_ptr());
            let p0 = c0.as_mut_ptr();
            let p1 = c1.as_mut_ptr();
            let p2 = c2.as_mut_ptr();
            let p3 = c3.as_mut_ptr();
            let pcs = cs.as_ptr();
            let psn = sn.as_ptr();
            macro_rules! step {
                ($k:expr) => {{
                    let k = $k;
                    let ck = _mm256_set1_pd(*pcs.add(k));
                    let sk = _mm256_set1_pd(*psn.add(k));
                    let vu = _mm256_set_pd(*p3.add(k), *p2.add(k), *p1.add(k), *p0.add(k));
                    let (new_u, new_y) = if downdate {
                        (
                            _mm256_fnmadd_pd(sk, vy, _mm256_mul_pd(ck, vu)),
                            _mm256_fmadd_pd(sk, vu, _mm256_mul_pd(ck, vy)),
                        )
                    } else {
                        (
                            _mm256_fmadd_pd(sk, vy, _mm256_mul_pd(ck, vu)),
                            _mm256_fnmadd_pd(sk, vu, _mm256_mul_pd(ck, vy)),
                        )
                    };
                    let mut tmp = [0.0_f64; 4];
                    _mm256_storeu_pd(tmp.as_mut_ptr(), new_u);
                    *p0.add(k) = tmp[0];
                    *p1.add(k) = tmp[1];
                    *p2.add(k) = tmp[2];
                    *p3.add(k) = tmp[3];
                    vy = new_y;
                }};
            }
            if reverse {
                for k in (0..n).rev() {
                    step!(k);
                }
            } else {
                for k in 0..n {
                    step!(k);
                }
            }
            _mm256_storeu_pd(y.as_mut_ptr(), vy);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rot_upper_cols4_f32(
        c0: &mut [f32],
        c1: &mut [f32],
        c2: &mut [f32],
        c3: &mut [f32],
        cs: &[f32],
        sn: &[f32],
        y: &mut [f32; 4],
        reverse: bool,
        downdate: bool,
    ) {
        let n = cs.len();
        // SAFETY: Caller verified AVX2+FMA; all slices have length >= `n`.
        unsafe {
            let mut vy = _mm_loadu_ps(y.as_ptr());
            let p0 = c0.as_mut_ptr();
            let p1 = c1.as_mut_ptr();
            let p2 = c2.as_mut_ptr();
            let p3 = c3.as_mut_ptr();
            let pcs = cs.as_ptr();
            let psn = sn.as_ptr();
            macro_rules! step {
                ($k:expr) => {{
                    let k = $k;
                    let ck = _mm_set1_ps(*pcs.add(k));
                    let sk = _mm_set1_ps(*psn.add(k));
                    let vu = _mm_set_ps(*p3.add(k), *p2.add(k), *p1.add(k), *p0.add(k));
                    let (new_u, new_y) = if downdate {
                        (
                            _mm_fnmadd_ps(sk, vy, _mm_mul_ps(ck, vu)),
                            _mm_fmadd_ps(sk, vu, _mm_mul_ps(ck, vy)),
                        )
                    } else {
                        (
                            _mm_fmadd_ps(sk, vy, _mm_mul_ps(ck, vu)),
                            _mm_fnmadd_ps(sk, vu, _mm_mul_ps(ck, vy)),
                        )
                    };
                    let mut tmp = [0.0_f32; 4];
                    _mm_storeu_ps(tmp.as_mut_ptr(), new_u);
                    *p0.add(k) = tmp[0];
                    *p1.add(k) = tmp[1];
                    *p2.add(k) = tmp[2];
                    *p3.add(k) = tmp[3];
                    vy = new_y;
                }};
            }
            if reverse {
                for k in (0..n).rev() {
                    step!(k);
                }
            } else {
                for k in 0..n {
                    step!(k);
                }
            }
            _mm_storeu_ps(y.as_mut_ptr(), vy);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rot_upper_cols4_c64(
        c0: &mut [Complex<f64>],
        c1: &mut [Complex<f64>],
        c2: &mut [Complex<f64>],
        c3: &mut [Complex<f64>],
        cs: &[f64],
        sn: &[Complex<f64>],
        y: &mut [Complex<f64>; 4],
        reverse: bool,
        downdate: bool,
    ) {
        let n = cs.len();
        // SAFETY: Caller verified AVX2+FMA; `Complex<f64>` is `#[repr(C)]` `[f64; 2]`.
        unsafe {
            let mut vy01 = _mm256_loadu_pd(y.as_ptr().cast::<f64>());
            let mut vy23 = _mm256_loadu_pd(y.as_ptr().add(2).cast::<f64>());
            let p0 = c0.as_mut_ptr();
            let p1 = c1.as_mut_ptr();
            let p2 = c2.as_mut_ptr();
            let p3 = c3.as_mut_ptr();
            let pcs = cs.as_ptr();
            let psn = sn.as_ptr();
            macro_rules! step {
                ($k:expr) => {{
                    let k = $k;
                    let ck = _mm256_set1_pd(*pcs.add(k));
                    let sk = *psn.add(k);
                    let su = if downdate { -sk } else { sk };
                    let sy = if downdate { sk.conj() } else { -sk.conj() };
                    let sur = _mm256_set1_pd(su.re);
                    let sui = _mm256_set_pd(su.im, -su.im, su.im, -su.im);
                    let syr = _mm256_set1_pd(sy.re);
                    let syi = _mm256_set_pd(sy.im, -sy.im, sy.im, -sy.im);
                    let u0 = *p0.add(k);
                    let u1 = *p1.add(k);
                    let u2 = *p2.add(k);
                    let u3 = *p3.add(k);
                    let vu01 = _mm256_set_pd(u1.im, u1.re, u0.im, u0.re);
                    let vu23 = _mm256_set_pd(u3.im, u3.re, u2.im, u2.re);
                    let nu01 = _mm256_fmadd_pd(
                        sui,
                        _mm256_permute_pd::<0x05>(vy01),
                        _mm256_fmadd_pd(sur, vy01, _mm256_mul_pd(ck, vu01)),
                    );
                    let nu23 = _mm256_fmadd_pd(
                        sui,
                        _mm256_permute_pd::<0x05>(vy23),
                        _mm256_fmadd_pd(sur, vy23, _mm256_mul_pd(ck, vu23)),
                    );
                    vy01 = _mm256_fmadd_pd(
                        syi,
                        _mm256_permute_pd::<0x05>(vu01),
                        _mm256_fmadd_pd(syr, vu01, _mm256_mul_pd(ck, vy01)),
                    );
                    vy23 = _mm256_fmadd_pd(
                        syi,
                        _mm256_permute_pd::<0x05>(vu23),
                        _mm256_fmadd_pd(syr, vu23, _mm256_mul_pd(ck, vy23)),
                    );
                    let mut t01 = [0.0_f64; 4];
                    let mut t23 = [0.0_f64; 4];
                    _mm256_storeu_pd(t01.as_mut_ptr(), nu01);
                    _mm256_storeu_pd(t23.as_mut_ptr(), nu23);
                    *p0.add(k) = Complex::new(t01[0], t01[1]);
                    *p1.add(k) = Complex::new(t01[2], t01[3]);
                    *p2.add(k) = Complex::new(t23[0], t23[1]);
                    *p3.add(k) = Complex::new(t23[2], t23[3]);
                }};
            }
            if reverse {
                for k in (0..n).rev() {
                    step!(k);
                }
            } else {
                for k in 0..n {
                    step!(k);
                }
            }
            _mm256_storeu_pd(y.as_mut_ptr().cast::<f64>(), vy01);
            _mm256_storeu_pd(y.as_mut_ptr().add(2).cast::<f64>(), vy23);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rot_upper_cols4_c32(
        c0: &mut [Complex<f32>],
        c1: &mut [Complex<f32>],
        c2: &mut [Complex<f32>],
        c3: &mut [Complex<f32>],
        cs: &[f32],
        sn: &[Complex<f32>],
        y: &mut [Complex<f32>; 4],
        reverse: bool,
        downdate: bool,
    ) {
        let n = cs.len();
        // SAFETY: Caller verified AVX2+FMA; `Complex<f32>` is `#[repr(C)]` `[f32; 2]`.
        unsafe {
            let mut vy = _mm256_loadu_ps(y.as_ptr().cast::<f32>());
            let p0 = c0.as_mut_ptr();
            let p1 = c1.as_mut_ptr();
            let p2 = c2.as_mut_ptr();
            let p3 = c3.as_mut_ptr();
            let pcs = cs.as_ptr();
            let psn = sn.as_ptr();
            macro_rules! step {
                ($k:expr) => {{
                    let k = $k;
                    let ck = _mm256_set1_ps(*pcs.add(k));
                    let sk = *psn.add(k);
                    let su = if downdate { -sk } else { sk };
                    let sy = if downdate { sk.conj() } else { -sk.conj() };
                    let sur = _mm256_set1_ps(su.re);
                    let sui =
                        _mm256_set_ps(su.im, -su.im, su.im, -su.im, su.im, -su.im, su.im, -su.im);
                    let syr = _mm256_set1_ps(sy.re);
                    let syi =
                        _mm256_set_ps(sy.im, -sy.im, sy.im, -sy.im, sy.im, -sy.im, sy.im, -sy.im);
                    let u0 = *p0.add(k);
                    let u1 = *p1.add(k);
                    let u2 = *p2.add(k);
                    let u3 = *p3.add(k);
                    let vu = _mm256_set_ps(u3.im, u3.re, u2.im, u2.re, u1.im, u1.re, u0.im, u0.re);
                    let nu = _mm256_fmadd_ps(
                        sui,
                        _mm256_permute_ps::<0xB1>(vy),
                        _mm256_fmadd_ps(sur, vy, _mm256_mul_ps(ck, vu)),
                    );
                    vy = _mm256_fmadd_ps(
                        syi,
                        _mm256_permute_ps::<0xB1>(vu),
                        _mm256_fmadd_ps(syr, vu, _mm256_mul_ps(ck, vy)),
                    );
                    let mut tmp = [0.0_f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), nu);
                    *p0.add(k) = Complex::new(tmp[0], tmp[1]);
                    *p1.add(k) = Complex::new(tmp[2], tmp[3]);
                    *p2.add(k) = Complex::new(tmp[4], tmp[5]);
                    *p3.add(k) = Complex::new(tmp[6], tmp[7]);
                }};
            }
            if reverse {
                for k in (0..n).rev() {
                    step!(k);
                }
            } else {
                for k in 0..n {
                    step!(k);
                }
            }
            _mm256_storeu_ps(y.as_mut_ptr().cast::<f32>(), vy);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn try_rot_upper_cols4<T: KernelScalar>(
        c0: &mut [T],
        c1: &mut [T],
        c2: &mut [T],
        c3: &mut [T],
        cs: &[T::Real],
        sn: &[T],
        y: &mut [T; 4],
        reverse: bool,
        downdate: bool,
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let s0 = core::slice::from_raw_parts_mut(c0.as_mut_ptr().cast::<f64>(), c0.len());
                let s1 = core::slice::from_raw_parts_mut(c1.as_mut_ptr().cast::<f64>(), c1.len());
                let s2 = core::slice::from_raw_parts_mut(c2.as_mut_ptr().cast::<f64>(), c2.len());
                let s3 = core::slice::from_raw_parts_mut(c3.as_mut_ptr().cast::<f64>(), c3.len());
                let scs = core::slice::from_raw_parts(cs.as_ptr().cast::<f64>(), cs.len());
                let ssn = core::slice::from_raw_parts(sn.as_ptr().cast::<f64>(), sn.len());
                let sy = &mut *(y as *mut [T; 4]).cast::<[f64; 4]>();
                rot_upper_cols4_f64(s0, s1, s2, s3, scs, ssn, sy, reverse, downdate);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
            unsafe {
                let s0 = core::slice::from_raw_parts_mut(c0.as_mut_ptr().cast::<f32>(), c0.len());
                let s1 = core::slice::from_raw_parts_mut(c1.as_mut_ptr().cast::<f32>(), c1.len());
                let s2 = core::slice::from_raw_parts_mut(c2.as_mut_ptr().cast::<f32>(), c2.len());
                let s3 = core::slice::from_raw_parts_mut(c3.as_mut_ptr().cast::<f32>(), c3.len());
                let scs = core::slice::from_raw_parts(cs.as_ptr().cast::<f32>(), cs.len());
                let ssn = core::slice::from_raw_parts(sn.as_ptr().cast::<f32>(), sn.len());
                let sy = &mut *(y as *mut [T; 4]).cast::<[f32; 4]>();
                rot_upper_cols4_f32(s0, s1, s2, s3, scs, ssn, sy, reverse, downdate);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let s0 = core::slice::from_raw_parts_mut(
                    c0.as_mut_ptr().cast::<Complex<f64>>(),
                    c0.len(),
                );
                let s1 = core::slice::from_raw_parts_mut(
                    c1.as_mut_ptr().cast::<Complex<f64>>(),
                    c1.len(),
                );
                let s2 = core::slice::from_raw_parts_mut(
                    c2.as_mut_ptr().cast::<Complex<f64>>(),
                    c2.len(),
                );
                let s3 = core::slice::from_raw_parts_mut(
                    c3.as_mut_ptr().cast::<Complex<f64>>(),
                    c3.len(),
                );
                let scs = core::slice::from_raw_parts(cs.as_ptr().cast::<f64>(), cs.len());
                let ssn = core::slice::from_raw_parts(sn.as_ptr().cast::<Complex<f64>>(), sn.len());
                let sy = &mut *(y as *mut [T; 4]).cast::<[Complex<f64>; 4]>();
                rot_upper_cols4_c64(s0, s1, s2, s3, scs, ssn, sy, reverse, downdate);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let s0 = core::slice::from_raw_parts_mut(
                    c0.as_mut_ptr().cast::<Complex<f32>>(),
                    c0.len(),
                );
                let s1 = core::slice::from_raw_parts_mut(
                    c1.as_mut_ptr().cast::<Complex<f32>>(),
                    c1.len(),
                );
                let s2 = core::slice::from_raw_parts_mut(
                    c2.as_mut_ptr().cast::<Complex<f32>>(),
                    c2.len(),
                );
                let s3 = core::slice::from_raw_parts_mut(
                    c3.as_mut_ptr().cast::<Complex<f32>>(),
                    c3.len(),
                );
                let scs = core::slice::from_raw_parts(cs.as_ptr().cast::<f32>(), cs.len());
                let ssn = core::slice::from_raw_parts(sn.as_ptr().cast::<Complex<f32>>(), sn.len());
                let sy = &mut *(y as *mut [T; 4]).cast::<[Complex<f32>; 4]>();
                rot_upper_cols4_c32(s0, s1, s2, s3, scs, ssn, sy, reverse, downdate);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_row_streaming_f64(
        rows: &[f64],
        m: usize,
        k: usize,
        xs: &[f64],
        ys: &mut [f64],
        accum: Accum,
        alpha: f64,
    ) {
        // SAFETY: Caller verified AVX2+FMA; `rows` has `m * k` elements, `xs` has `k`, `ys` has `m`.
        unsafe {
            let rp = rows.as_ptr();
            let xp = xs.as_ptr();
            let mut row = 0usize;
            while row + 4 <= m {
                let r0 = rp.add(row * k);
                let r1 = rp.add((row + 1) * k);
                let r2 = rp.add((row + 2) * k);
                let r3 = rp.add((row + 3) * k);
                let z = _mm256_setzero_pd();
                let (mut s0a, mut s0b) = (z, z);
                let (mut s1a, mut s1b) = (z, z);
                let (mut s2a, mut s2b) = (z, z);
                let (mut s3a, mut s3b) = (z, z);
                let mut j = 0usize;
                while j + 8 <= k {
                    let x0 = _mm256_loadu_pd(xp.add(j));
                    let x1 = _mm256_loadu_pd(xp.add(j + 4));
                    s0a = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), x0, s0a);
                    s0b = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j + 4)), x1, s0b);
                    s1a = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), x0, s1a);
                    s1b = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j + 4)), x1, s1b);
                    s2a = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), x0, s2a);
                    s2b = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j + 4)), x1, s2b);
                    s3a = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), x0, s3a);
                    s3b = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j + 4)), x1, s3b);
                    j += 8;
                }
                macro_rules! hsum_256d {
                    ($v:expr) => {{
                        let mut t = [0.0_f64; 4];
                        _mm256_storeu_pd(t.as_mut_ptr(), $v);
                        (t[0] + t[1]) + (t[2] + t[3])
                    }};
                }
                let mut v0 = hsum_256d!(_mm256_add_pd(s0a, s0b));
                let mut v1 = hsum_256d!(_mm256_add_pd(s1a, s1b));
                let mut v2 = hsum_256d!(_mm256_add_pd(s2a, s2b));
                let mut v3 = hsum_256d!(_mm256_add_pd(s3a, s3b));
                while j < k {
                    let xv = *xp.add(j);
                    v0 = (*r0.add(j)).mul_add(xv, v0);
                    v1 = (*r1.add(j)).mul_add(xv, v1);
                    v2 = (*r2.add(j)).mul_add(xv, v2);
                    v3 = (*r3.add(j)).mul_add(xv, v3);
                    j += 1;
                }
                store_lane(&mut ys[row], v0, accum, alpha);
                store_lane(&mut ys[row + 1], v1, accum, alpha);
                store_lane(&mut ys[row + 2], v2, accum, alpha);
                store_lane(&mut ys[row + 3], v3, accum, alpha);
                row += 4;
            }
            while row < m {
                let sum = dot_conj_f64(&rows[row * k..(row + 1) * k], xs);
                store_lane(&mut ys[row], sum, accum, alpha);
                row += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_row_streaming_f32(
        rows: &[f32],
        m: usize,
        k: usize,
        xs: &[f32],
        ys: &mut [f32],
        accum: Accum,
        alpha: f32,
    ) {
        // SAFETY: Caller verified AVX2+FMA; `rows` has `m * k` elements, `xs` has `k`, `ys` has `m`.
        unsafe {
            let rp = rows.as_ptr();
            let xp = xs.as_ptr();
            let mut row = 0usize;
            while row + 4 <= m {
                let r0 = rp.add(row * k);
                let r1 = rp.add((row + 1) * k);
                let r2 = rp.add((row + 2) * k);
                let r3 = rp.add((row + 3) * k);
                let z = _mm256_setzero_ps();
                let (mut s0a, mut s0b) = (z, z);
                let (mut s1a, mut s1b) = (z, z);
                let (mut s2a, mut s2b) = (z, z);
                let (mut s3a, mut s3b) = (z, z);
                let mut j = 0usize;
                while j + 16 <= k {
                    let x0 = _mm256_loadu_ps(xp.add(j));
                    let x1 = _mm256_loadu_ps(xp.add(j + 8));
                    s0a = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(j)), x0, s0a);
                    s0b = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(j + 8)), x1, s0b);
                    s1a = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(j)), x0, s1a);
                    s1b = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(j + 8)), x1, s1b);
                    s2a = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(j)), x0, s2a);
                    s2b = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(j + 8)), x1, s2b);
                    s3a = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(j)), x0, s3a);
                    s3b = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(j + 8)), x1, s3b);
                    j += 16;
                }
                macro_rules! hsum_256s {
                    ($v:expr) => {{
                        let mut t = [0.0_f32; 8];
                        _mm256_storeu_ps(t.as_mut_ptr(), $v);
                        ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]))
                    }};
                }
                let mut v0 = hsum_256s!(_mm256_add_ps(s0a, s0b));
                let mut v1 = hsum_256s!(_mm256_add_ps(s1a, s1b));
                let mut v2 = hsum_256s!(_mm256_add_ps(s2a, s2b));
                let mut v3 = hsum_256s!(_mm256_add_ps(s3a, s3b));
                while j < k {
                    let xv = *xp.add(j);
                    v0 = (*r0.add(j)).mul_add(xv, v0);
                    v1 = (*r1.add(j)).mul_add(xv, v1);
                    v2 = (*r2.add(j)).mul_add(xv, v2);
                    v3 = (*r3.add(j)).mul_add(xv, v3);
                    j += 1;
                }
                store_lane(&mut ys[row], v0, accum, alpha);
                store_lane(&mut ys[row + 1], v1, accum, alpha);
                store_lane(&mut ys[row + 2], v2, accum, alpha);
                store_lane(&mut ys[row + 3], v3, accum, alpha);
                row += 4;
            }
            while row < m {
                let sum = dot_conj_f32(&rows[row * k..(row + 1) * k], xs);
                store_lane(&mut ys[row], sum, accum, alpha);
                row += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn try_gemv_row_streaming<T: KernelScalar>(
        rows: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<f64>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f64>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f64>(), ys.len());
                gemv_row_streaming_f64(rs, m, k, xv, yv, accum, a);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<f32>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f32>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f32>(), ys.len());
                gemv_row_streaming_f32(rs, m, k, xv, yv, accum, a);
            }
            return true;
        }
        let _ = conjugate;
        false
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hemv_lower_col_range_f64(
        cols: &[f64],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[f64],
        y: &mut [f64],
    ) {
        // SAFETY: Caller verified AVX2+FMA and valid `(n, j_start..j_end)` bounds.
        unsafe {
            let kp = cols.as_ptr();
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut j = j_start;
            while j + 4 <= j_end {
                let c0 = kp.add(j * n);
                let c1 = kp.add((j + 1) * n);
                let c2 = kp.add((j + 2) * n);
                let c3 = kp.add((j + 3) * n);

                let xj0 = *xp.add(j);
                let xj1 = *xp.add(j + 1);
                let xj2 = *xp.add(j + 2);
                let xj3 = *xp.add(j + 3);

                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut s1 = (*c1.add(j + 1)).mul_add(xj1, *yp.add(j + 1));
                let mut s2 = (*c2.add(j + 2)).mul_add(xj2, *yp.add(j + 2));
                let mut s3 = (*c3.add(j + 3)).mul_add(xj3, *yp.add(j + 3));

                let a10 = *c0.add(j + 1);
                s1 = a10.mul_add(xj0, s1);
                s0 = a10.mul_add(xj1, s0);
                let a20 = *c0.add(j + 2);
                s2 = a20.mul_add(xj0, s2);
                s0 = a20.mul_add(xj2, s0);
                let a21 = *c1.add(j + 2);
                s2 = a21.mul_add(xj1, s2);
                s1 = a21.mul_add(xj2, s1);
                let a30 = *c0.add(j + 3);
                s3 = a30.mul_add(xj0, s3);
                s0 = a30.mul_add(xj3, s0);
                let a31 = *c1.add(j + 3);
                s3 = a31.mul_add(xj1, s3);
                s1 = a31.mul_add(xj3, s1);
                let a32 = *c2.add(j + 3);
                s3 = a32.mul_add(xj2, s3);
                s2 = a32.mul_add(xj3, s2);

                let vx0 = _mm256_set1_pd(xj0);
                let vx1 = _mm256_set1_pd(xj1);
                let vx2 = _mm256_set1_pd(xj2);
                let vx3 = _mm256_set1_pd(xj3);
                let z = _mm256_setzero_pd();
                let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);

                let mut i = j + 4;
                while i + 4 <= n {
                    let xv = _mm256_loadu_pd(xp.add(i));
                    let mut yv = _mm256_loadu_pd(yp.add(i));
                    let a0 = _mm256_loadu_pd(c0.add(i));
                    let a1 = _mm256_loadu_pd(c1.add(i));
                    let a2 = _mm256_loadu_pd(c2.add(i));
                    let a3 = _mm256_loadu_pd(c3.add(i));
                    yv = _mm256_fmadd_pd(a0, vx0, yv);
                    d0 = _mm256_fmadd_pd(a0, xv, d0);
                    yv = _mm256_fmadd_pd(a1, vx1, yv);
                    d1 = _mm256_fmadd_pd(a1, xv, d1);
                    yv = _mm256_fmadd_pd(a2, vx2, yv);
                    d2 = _mm256_fmadd_pd(a2, xv, d2);
                    yv = _mm256_fmadd_pd(a3, vx3, yv);
                    d3 = _mm256_fmadd_pd(a3, xv, d3);
                    _mm256_storeu_pd(yp.add(i), yv);
                    i += 4;
                }
                macro_rules! hsum256d {
                    ($v:expr) => {{
                        let mut t = [0.0_f64; 4];
                        _mm256_storeu_pd(t.as_mut_ptr(), $v);
                        (t[0] + t[1]) + (t[2] + t[3])
                    }};
                }
                s0 += hsum256d!(d0);
                s1 += hsum256d!(d1);
                s2 += hsum256d!(d2);
                s3 += hsum256d!(d3);
                while i < n {
                    let xi = *xp.add(i);
                    let mut yi = *yp.add(i);
                    let a0 = *c0.add(i);
                    let a1 = *c1.add(i);
                    let a2 = *c2.add(i);
                    let a3 = *c3.add(i);
                    yi = a0.mul_add(xj0, yi);
                    s0 = a0.mul_add(xi, s0);
                    yi = a1.mul_add(xj1, yi);
                    s1 = a1.mul_add(xi, s1);
                    yi = a2.mul_add(xj2, yi);
                    s2 = a2.mul_add(xi, s2);
                    yi = a3.mul_add(xj3, yi);
                    s3 = a3.mul_add(xi, s3);
                    *yp.add(i) = yi;
                    i += 1;
                }
                *yp.add(j) = s0;
                *yp.add(j + 1) = s1;
                *yp.add(j + 2) = s2;
                *yp.add(j + 3) = s3;
                j += 4;
            }
            while j < j_end {
                let c0 = kp.add(j * n);
                let xj0 = *xp.add(j);
                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let vx0 = _mm256_set1_pd(xj0);
                let mut d0 = _mm256_setzero_pd();
                let mut i = j + 1;
                while i + 4 <= n {
                    let xv = _mm256_loadu_pd(xp.add(i));
                    let a0 = _mm256_loadu_pd(c0.add(i));
                    let yv = _mm256_fmadd_pd(a0, vx0, _mm256_loadu_pd(yp.add(i)));
                    d0 = _mm256_fmadd_pd(a0, xv, d0);
                    _mm256_storeu_pd(yp.add(i), yv);
                    i += 4;
                }
                let mut t = [0.0_f64; 4];
                _mm256_storeu_pd(t.as_mut_ptr(), d0);
                s0 += (t[0] + t[1]) + (t[2] + t[3]);
                while i < n {
                    let a0 = *c0.add(i);
                    *yp.add(i) = a0.mul_add(xj0, *yp.add(i));
                    s0 = a0.mul_add(*xp.add(i), s0);
                    i += 1;
                }
                *yp.add(j) = s0;
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hemv_lower_col_range_f32(
        cols: &[f32],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[f32],
        y: &mut [f32],
    ) {
        // SAFETY: Caller verified AVX2+FMA and valid `(n, j_start..j_end)` bounds.
        unsafe {
            let kp = cols.as_ptr();
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut j = j_start;
            while j + 4 <= j_end {
                let c0 = kp.add(j * n);
                let c1 = kp.add((j + 1) * n);
                let c2 = kp.add((j + 2) * n);
                let c3 = kp.add((j + 3) * n);
                let xj0 = *xp.add(j);
                let xj1 = *xp.add(j + 1);
                let xj2 = *xp.add(j + 2);
                let xj3 = *xp.add(j + 3);
                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut s1 = (*c1.add(j + 1)).mul_add(xj1, *yp.add(j + 1));
                let mut s2 = (*c2.add(j + 2)).mul_add(xj2, *yp.add(j + 2));
                let mut s3 = (*c3.add(j + 3)).mul_add(xj3, *yp.add(j + 3));
                let a10 = *c0.add(j + 1);
                s1 = a10.mul_add(xj0, s1);
                s0 = a10.mul_add(xj1, s0);
                let a20 = *c0.add(j + 2);
                s2 = a20.mul_add(xj0, s2);
                s0 = a20.mul_add(xj2, s0);
                let a21 = *c1.add(j + 2);
                s2 = a21.mul_add(xj1, s2);
                s1 = a21.mul_add(xj2, s1);
                let a30 = *c0.add(j + 3);
                s3 = a30.mul_add(xj0, s3);
                s0 = a30.mul_add(xj3, s0);
                let a31 = *c1.add(j + 3);
                s3 = a31.mul_add(xj1, s3);
                s1 = a31.mul_add(xj3, s1);
                let a32 = *c2.add(j + 3);
                s3 = a32.mul_add(xj2, s3);
                s2 = a32.mul_add(xj3, s2);
                let vx0 = _mm256_set1_ps(xj0);
                let vx1 = _mm256_set1_ps(xj1);
                let vx2 = _mm256_set1_ps(xj2);
                let vx3 = _mm256_set1_ps(xj3);
                let z = _mm256_setzero_ps();
                let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
                let mut i = j + 4;
                while i + 8 <= n {
                    let xv = _mm256_loadu_ps(xp.add(i));
                    let mut yv = _mm256_loadu_ps(yp.add(i));
                    let a0 = _mm256_loadu_ps(c0.add(i));
                    let a1 = _mm256_loadu_ps(c1.add(i));
                    let a2 = _mm256_loadu_ps(c2.add(i));
                    let a3 = _mm256_loadu_ps(c3.add(i));
                    yv = _mm256_fmadd_ps(a0, vx0, yv);
                    d0 = _mm256_fmadd_ps(a0, xv, d0);
                    yv = _mm256_fmadd_ps(a1, vx1, yv);
                    d1 = _mm256_fmadd_ps(a1, xv, d1);
                    yv = _mm256_fmadd_ps(a2, vx2, yv);
                    d2 = _mm256_fmadd_ps(a2, xv, d2);
                    yv = _mm256_fmadd_ps(a3, vx3, yv);
                    d3 = _mm256_fmadd_ps(a3, xv, d3);
                    _mm256_storeu_ps(yp.add(i), yv);
                    i += 8;
                }
                macro_rules! hsum256s {
                    ($v:expr) => {{
                        let mut t = [0.0_f32; 8];
                        _mm256_storeu_ps(t.as_mut_ptr(), $v);
                        ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]))
                    }};
                }
                s0 += hsum256s!(d0);
                s1 += hsum256s!(d1);
                s2 += hsum256s!(d2);
                s3 += hsum256s!(d3);
                while i < n {
                    let xi = *xp.add(i);
                    let mut yi = *yp.add(i);
                    let a0 = *c0.add(i);
                    let a1 = *c1.add(i);
                    let a2 = *c2.add(i);
                    let a3 = *c3.add(i);
                    yi = a0.mul_add(xj0, yi);
                    s0 = a0.mul_add(xi, s0);
                    yi = a1.mul_add(xj1, yi);
                    s1 = a1.mul_add(xi, s1);
                    yi = a2.mul_add(xj2, yi);
                    s2 = a2.mul_add(xi, s2);
                    yi = a3.mul_add(xj3, yi);
                    s3 = a3.mul_add(xi, s3);
                    *yp.add(i) = yi;
                    i += 1;
                }
                *yp.add(j) = s0;
                *yp.add(j + 1) = s1;
                *yp.add(j + 2) = s2;
                *yp.add(j + 3) = s3;
                j += 4;
            }
            while j < j_end {
                let c0 = kp.add(j * n);
                let xj0 = *xp.add(j);
                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut i = j + 1;
                while i < n {
                    let a0 = *c0.add(i);
                    *yp.add(i) = a0.mul_add(xj0, *yp.add(i));
                    s0 = a0.mul_add(*xp.add(i), s0);
                    i += 1;
                }
                *yp.add(j) = s0;
                j += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_hemv_lower_col_range<T: KernelScalar>(
        cols: &[T],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[T],
        y: &mut [T],
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f64`.
            unsafe {
                let cs = core::slice::from_raw_parts(cols.as_ptr().cast::<f64>(), cols.len());
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f64>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f64>(), y.len());
                hemv_lower_col_range_f64(cs, n, j_start, j_end, xs, ys);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
            unsafe {
                let cs = core::slice::from_raw_parts(cols.as_ptr().cast::<f32>(), cols.len());
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f32>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f32>(), y.len());
                hemv_lower_col_range_f32(cs, n, j_start, j_end, xs, ys);
            }
            return true;
        }
        false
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
    pub(super) unsafe fn fma_slice_f64(a: *const f64, b: *const f64, dst: *mut f64, n: usize) {
        // SAFETY: Caller verified `has_avx512f()` and valid `n`-element slices.
        unsafe {
            if n == 16 {
                let d0 =
                    _mm512_fmadd_pd(_mm512_loadu_pd(a), _mm512_loadu_pd(b), _mm512_loadu_pd(dst));
                let d1 = _mm512_fmadd_pd(
                    _mm512_loadu_pd(a.add(8)),
                    _mm512_loadu_pd(b.add(8)),
                    _mm512_loadu_pd(dst.add(8)),
                );
                _mm512_storeu_pd(dst, d0);
                _mm512_storeu_pd(dst.add(8), d1);
                return;
            }
            let mut i = 0usize;
            while i + 8 <= n {
                let va = _mm512_loadu_pd(a.add(i));
                let vb = _mm512_loadu_pd(b.add(i));
                let vd = _mm512_loadu_pd(dst.add(i));
                _mm512_storeu_pd(dst.add(i), _mm512_fmadd_pd(va, vb, vd));
                i += 8;
            }
            if i < n {
                let mask = ((1u16 << (n - i)) - 1) as u8;
                let va = _mm512_maskz_loadu_pd(mask, a.add(i));
                let vb = _mm512_maskz_loadu_pd(mask, b.add(i));
                let vd = _mm512_maskz_loadu_pd(mask, dst.add(i));
                _mm512_mask_storeu_pd(dst.add(i), mask, _mm512_fmadd_pd(va, vb, vd));
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn fnma_slice_f64(a: *const f64, b: *const f64, dst: *mut f64, n: usize) {
        // SAFETY: Caller verified `has_avx512f()` and valid `n`-element slices.
        unsafe {
            if n == 16 {
                let d0 =
                    _mm512_fnmadd_pd(_mm512_loadu_pd(a), _mm512_loadu_pd(b), _mm512_loadu_pd(dst));
                let d1 = _mm512_fnmadd_pd(
                    _mm512_loadu_pd(a.add(8)),
                    _mm512_loadu_pd(b.add(8)),
                    _mm512_loadu_pd(dst.add(8)),
                );
                _mm512_storeu_pd(dst, d0);
                _mm512_storeu_pd(dst.add(8), d1);
                return;
            }
            let mut i = 0usize;
            while i + 8 <= n {
                let va = _mm512_loadu_pd(a.add(i));
                let vb = _mm512_loadu_pd(b.add(i));
                let vd = _mm512_loadu_pd(dst.add(i));
                _mm512_storeu_pd(dst.add(i), _mm512_fnmadd_pd(va, vb, vd));
                i += 8;
            }
            if i < n {
                let mask = ((1u16 << (n - i)) - 1) as u8;
                let va = _mm512_maskz_loadu_pd(mask, a.add(i));
                let vb = _mm512_maskz_loadu_pd(mask, b.add(i));
                let vd = _mm512_maskz_loadu_pd(mask, dst.add(i));
                _mm512_mask_storeu_pd(dst.add(i), mask, _mm512_fnmadd_pd(va, vb, vd));
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn fma_slice_c64_planar(
        ar: *const f64,
        ai: *const f64,
        br: *const f64,
        bi: *const f64,
        dr: *mut f64,
        di: *mut f64,
        n: usize,
    ) {
        // SAFETY: Caller verified `has_avx512f()` and valid `n`-element slices.
        unsafe {
            let mut i = 0usize;
            while i + 8 <= n {
                let var = _mm512_loadu_pd(ar.add(i));
                let vai = _mm512_loadu_pd(ai.add(i));
                let vbr = _mm512_loadu_pd(br.add(i));
                let vbi = _mm512_loadu_pd(bi.add(i));
                let vdr = _mm512_loadu_pd(dr.add(i));
                let vdi = _mm512_loadu_pd(di.add(i));
                let tr = _mm512_fmadd_pd(var, vbr, vdr);
                _mm512_storeu_pd(dr.add(i), _mm512_fnmadd_pd(vai, vbi, tr));
                let ti = _mm512_fmadd_pd(var, vbi, vdi);
                _mm512_storeu_pd(di.add(i), _mm512_fmadd_pd(vai, vbr, ti));
                i += 8;
            }
            if i < n {
                let mask = ((1u16 << (n - i)) - 1) as u8;
                let var = _mm512_maskz_loadu_pd(mask, ar.add(i));
                let vai = _mm512_maskz_loadu_pd(mask, ai.add(i));
                let vbr = _mm512_maskz_loadu_pd(mask, br.add(i));
                let vbi = _mm512_maskz_loadu_pd(mask, bi.add(i));
                let vdr = _mm512_maskz_loadu_pd(mask, dr.add(i));
                let vdi = _mm512_maskz_loadu_pd(mask, di.add(i));
                let tr = _mm512_fmadd_pd(var, vbr, vdr);
                _mm512_mask_storeu_pd(dr.add(i), mask, _mm512_fnmadd_pd(vai, vbi, tr));
                let ti = _mm512_fmadd_pd(var, vbi, vdi);
                _mm512_mask_storeu_pd(di.add(i), mask, _mm512_fmadd_pd(vai, vbr, ti));
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn fnma_slice_c64_planar(
        ar: *const f64,
        ai: *const f64,
        br: *const f64,
        bi: *const f64,
        dr: *mut f64,
        di: *mut f64,
        n: usize,
        conj_a: bool,
    ) {
        // SAFETY: Caller verified `has_avx512f()` and valid `n`-element slices.
        unsafe {
            let mut i = 0usize;
            if conj_a {
                while i + 8 <= n {
                    let var = _mm512_loadu_pd(ar.add(i));
                    let vai = _mm512_loadu_pd(ai.add(i));
                    let vbr = _mm512_loadu_pd(br.add(i));
                    let vbi = _mm512_loadu_pd(bi.add(i));
                    let vdr = _mm512_loadu_pd(dr.add(i));
                    let vdi = _mm512_loadu_pd(di.add(i));
                    let tr = _mm512_fnmadd_pd(var, vbr, vdr);
                    _mm512_storeu_pd(dr.add(i), _mm512_fnmadd_pd(vai, vbi, tr));
                    let ti = _mm512_fnmadd_pd(var, vbi, vdi);
                    _mm512_storeu_pd(di.add(i), _mm512_fmadd_pd(vai, vbr, ti));
                    i += 8;
                }
                if i < n {
                    let mask = ((1u16 << (n - i)) - 1) as u8;
                    let var = _mm512_maskz_loadu_pd(mask, ar.add(i));
                    let vai = _mm512_maskz_loadu_pd(mask, ai.add(i));
                    let vbr = _mm512_maskz_loadu_pd(mask, br.add(i));
                    let vbi = _mm512_maskz_loadu_pd(mask, bi.add(i));
                    let vdr = _mm512_maskz_loadu_pd(mask, dr.add(i));
                    let vdi = _mm512_maskz_loadu_pd(mask, di.add(i));
                    let tr = _mm512_fnmadd_pd(var, vbr, vdr);
                    _mm512_mask_storeu_pd(dr.add(i), mask, _mm512_fnmadd_pd(vai, vbi, tr));
                    let ti = _mm512_fnmadd_pd(var, vbi, vdi);
                    _mm512_mask_storeu_pd(di.add(i), mask, _mm512_fmadd_pd(vai, vbr, ti));
                }
            } else {
                while i + 8 <= n {
                    let var = _mm512_loadu_pd(ar.add(i));
                    let vai = _mm512_loadu_pd(ai.add(i));
                    let vbr = _mm512_loadu_pd(br.add(i));
                    let vbi = _mm512_loadu_pd(bi.add(i));
                    let vdr = _mm512_loadu_pd(dr.add(i));
                    let vdi = _mm512_loadu_pd(di.add(i));
                    let tr = _mm512_fnmadd_pd(var, vbr, vdr);
                    _mm512_storeu_pd(dr.add(i), _mm512_fmadd_pd(vai, vbi, tr));
                    let ti = _mm512_fnmadd_pd(var, vbi, vdi);
                    _mm512_storeu_pd(di.add(i), _mm512_fnmadd_pd(vai, vbr, ti));
                    i += 8;
                }
                if i < n {
                    let mask = ((1u16 << (n - i)) - 1) as u8;
                    let var = _mm512_maskz_loadu_pd(mask, ar.add(i));
                    let vai = _mm512_maskz_loadu_pd(mask, ai.add(i));
                    let vbr = _mm512_maskz_loadu_pd(mask, br.add(i));
                    let vbi = _mm512_maskz_loadu_pd(mask, bi.add(i));
                    let vdr = _mm512_maskz_loadu_pd(mask, dr.add(i));
                    let vdi = _mm512_maskz_loadu_pd(mask, di.add(i));
                    let tr = _mm512_fnmadd_pd(var, vbr, vdr);
                    _mm512_mask_storeu_pd(dr.add(i), mask, _mm512_fmadd_pd(vai, vbi, tr));
                    let ti = _mm512_fnmadd_pd(var, vbi, vdi);
                    _mm512_mask_storeu_pd(di.add(i), mask, _mm512_fnmadd_pd(vai, vbr, ti));
                }
            }
        }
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

    #[target_feature(enable = "avx512f")]
    unsafe fn rot_pair_f64(a: &mut [f64], b: &mut [f64], c: f64, s_ab: f64, s_ba: f64) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `a` and `b` have length >= `n`.
        unsafe {
            let vc = _mm512_set1_pd(c);
            let vs_ab = _mm512_set1_pd(s_ab);
            let vs_ba = _mm512_set1_pd(s_ba);
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let va0 = _mm512_loadu_pd(pa.add(i));
                let vb0 = _mm512_loadu_pd(pb.add(i));
                let va1 = _mm512_loadu_pd(pa.add(i + 8));
                let vb1 = _mm512_loadu_pd(pb.add(i + 8));
                let na0 = _mm512_fmadd_pd(vs_ab, vb0, _mm512_mul_pd(vc, va0));
                let nb0 = _mm512_fmadd_pd(vs_ba, va0, _mm512_mul_pd(vc, vb0));
                let na1 = _mm512_fmadd_pd(vs_ab, vb1, _mm512_mul_pd(vc, va1));
                let nb1 = _mm512_fmadd_pd(vs_ba, va1, _mm512_mul_pd(vc, vb1));
                _mm512_storeu_pd(pa.add(i), na0);
                _mm512_storeu_pd(pb.add(i), nb0);
                _mm512_storeu_pd(pa.add(i + 8), na1);
                _mm512_storeu_pd(pb.add(i + 8), nb1);
                i += 16;
            }
            while i + 8 <= n {
                let va = _mm512_loadu_pd(pa.add(i));
                let vb = _mm512_loadu_pd(pb.add(i));
                _mm512_storeu_pd(pa.add(i), _mm512_fmadd_pd(vs_ab, vb, _mm512_mul_pd(vc, va)));
                _mm512_storeu_pd(pb.add(i), _mm512_fmadd_pd(vs_ba, va, _mm512_mul_pd(vc, vb)));
                i += 8;
            }
            if i < n {
                let mask = ((1u16 << (n - i)) - 1) as u8;
                let va = _mm512_maskz_loadu_pd(mask, pa.add(i));
                let vb = _mm512_maskz_loadu_pd(mask, pb.add(i));
                _mm512_mask_storeu_pd(
                    pa.add(i),
                    mask,
                    _mm512_fmadd_pd(vs_ab, vb, _mm512_mul_pd(vc, va)),
                );
                _mm512_mask_storeu_pd(
                    pb.add(i),
                    mask,
                    _mm512_fmadd_pd(vs_ba, va, _mm512_mul_pd(vc, vb)),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn rot_pair_f32(a: &mut [f32], b: &mut [f32], c: f32, s_ab: f32, s_ba: f32) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `a` and `b` have length >= `n`.
        unsafe {
            let vc = _mm512_set1_ps(c);
            let vs_ab = _mm512_set1_ps(s_ab);
            let vs_ba = _mm512_set1_ps(s_ba);
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 32 <= n {
                let va0 = _mm512_loadu_ps(pa.add(i));
                let vb0 = _mm512_loadu_ps(pb.add(i));
                let va1 = _mm512_loadu_ps(pa.add(i + 16));
                let vb1 = _mm512_loadu_ps(pb.add(i + 16));
                _mm512_storeu_ps(
                    pa.add(i),
                    _mm512_fmadd_ps(vs_ab, vb0, _mm512_mul_ps(vc, va0)),
                );
                _mm512_storeu_ps(
                    pb.add(i),
                    _mm512_fmadd_ps(vs_ba, va0, _mm512_mul_ps(vc, vb0)),
                );
                _mm512_storeu_ps(
                    pa.add(i + 16),
                    _mm512_fmadd_ps(vs_ab, vb1, _mm512_mul_ps(vc, va1)),
                );
                _mm512_storeu_ps(
                    pb.add(i + 16),
                    _mm512_fmadd_ps(vs_ba, va1, _mm512_mul_ps(vc, vb1)),
                );
                i += 32;
            }
            while i + 16 <= n {
                let va = _mm512_loadu_ps(pa.add(i));
                let vb = _mm512_loadu_ps(pb.add(i));
                _mm512_storeu_ps(pa.add(i), _mm512_fmadd_ps(vs_ab, vb, _mm512_mul_ps(vc, va)));
                _mm512_storeu_ps(pb.add(i), _mm512_fmadd_ps(vs_ba, va, _mm512_mul_ps(vc, vb)));
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                let va = _mm512_maskz_loadu_ps(mask, pa.add(i));
                let vb = _mm512_maskz_loadu_ps(mask, pb.add(i));
                _mm512_mask_storeu_ps(
                    pa.add(i),
                    mask,
                    _mm512_fmadd_ps(vs_ab, vb, _mm512_mul_ps(vc, va)),
                );
                _mm512_mask_storeu_ps(
                    pb.add(i),
                    mask,
                    _mm512_fmadd_ps(vs_ba, va, _mm512_mul_ps(vc, vb)),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn rot_pair_c64(
        a: &mut [Complex<f64>],
        b: &mut [Complex<f64>],
        c: f64,
        s_ab: Complex<f64>,
        s_ba: Complex<f64>,
    ) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f64>` is `#[repr(C)]` `[f64; 2]`.
        unsafe {
            let vc = _mm512_set1_pd(c);
            let sr_ab = _mm512_set1_pd(s_ab.re);
            let si_ab = _mm512_set_pd(
                s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im,
            );
            let sr_ba = _mm512_set1_pd(s_ba.re);
            let si_ba = _mm512_set_pd(
                s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im,
            );
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm512_loadu_pd(pa.add(i).cast::<f64>());
                let vb = _mm512_loadu_pd(pb.add(i).cast::<f64>());
                let vb_sw = _mm512_permute_pd::<0x55>(vb);
                let va_sw = _mm512_permute_pd::<0x55>(va);
                let na = _mm512_fmadd_pd(
                    si_ab,
                    vb_sw,
                    _mm512_fmadd_pd(sr_ab, vb, _mm512_mul_pd(vc, va)),
                );
                let nb = _mm512_fmadd_pd(
                    si_ba,
                    va_sw,
                    _mm512_fmadd_pd(sr_ba, va, _mm512_mul_pd(vc, vb)),
                );
                _mm512_storeu_pd(pa.add(i).cast::<f64>(), na);
                _mm512_storeu_pd(pb.add(i).cast::<f64>(), nb);
                i += 4;
            }
            if i < n {
                let mask = ((1u16 << ((n - i) * 2)) - 1) as u8;
                let va = _mm512_maskz_loadu_pd(mask, pa.add(i).cast::<f64>());
                let vb = _mm512_maskz_loadu_pd(mask, pb.add(i).cast::<f64>());
                let vb_sw = _mm512_permute_pd::<0x55>(vb);
                let va_sw = _mm512_permute_pd::<0x55>(va);
                let na = _mm512_fmadd_pd(
                    si_ab,
                    vb_sw,
                    _mm512_fmadd_pd(sr_ab, vb, _mm512_mul_pd(vc, va)),
                );
                let nb = _mm512_fmadd_pd(
                    si_ba,
                    va_sw,
                    _mm512_fmadd_pd(sr_ba, va, _mm512_mul_pd(vc, vb)),
                );
                _mm512_mask_storeu_pd(pa.add(i).cast::<f64>(), mask, na);
                _mm512_mask_storeu_pd(pb.add(i).cast::<f64>(), mask, nb);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn rot_pair_c32(
        a: &mut [Complex<f32>],
        b: &mut [Complex<f32>],
        c: f32,
        s_ab: Complex<f32>,
        s_ba: Complex<f32>,
    ) {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f32>` is `#[repr(C)]` `[f32; 2]`.
        unsafe {
            let vc = _mm512_set1_ps(c);
            let sr_ab = _mm512_set1_ps(s_ab.re);
            let si_ab = _mm512_set_ps(
                s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im,
                s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im,
            );
            let sr_ba = _mm512_set1_ps(s_ba.re);
            let si_ba = _mm512_set_ps(
                s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im,
                s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im,
            );
            let pa = a.as_mut_ptr();
            let pb = b.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                let va = _mm512_loadu_ps(pa.add(i).cast::<f32>());
                let vb = _mm512_loadu_ps(pb.add(i).cast::<f32>());
                let vb_sw = _mm512_permute_ps::<0xB1>(vb);
                let va_sw = _mm512_permute_ps::<0xB1>(va);
                let na = _mm512_fmadd_ps(
                    si_ab,
                    vb_sw,
                    _mm512_fmadd_ps(sr_ab, vb, _mm512_mul_ps(vc, va)),
                );
                let nb = _mm512_fmadd_ps(
                    si_ba,
                    va_sw,
                    _mm512_fmadd_ps(sr_ba, va, _mm512_mul_ps(vc, vb)),
                );
                _mm512_storeu_ps(pa.add(i).cast::<f32>(), na);
                _mm512_storeu_ps(pb.add(i).cast::<f32>(), nb);
                i += 8;
            }
            if i < n {
                let mask = ((1u32 << ((n - i) * 2)) - 1) as u16;
                let va = _mm512_maskz_loadu_ps(mask, pa.add(i).cast::<f32>());
                let vb = _mm512_maskz_loadu_ps(mask, pb.add(i).cast::<f32>());
                let vb_sw = _mm512_permute_ps::<0xB1>(vb);
                let va_sw = _mm512_permute_ps::<0xB1>(va);
                let na = _mm512_fmadd_ps(
                    si_ab,
                    vb_sw,
                    _mm512_fmadd_ps(sr_ab, vb, _mm512_mul_ps(vc, va)),
                );
                let nb = _mm512_fmadd_ps(
                    si_ba,
                    va_sw,
                    _mm512_fmadd_ps(sr_ba, va, _mm512_mul_ps(vc, vb)),
                );
                _mm512_mask_storeu_ps(pa.add(i).cast::<f32>(), mask, na);
                _mm512_mask_storeu_ps(pb.add(i).cast::<f32>(), mask, nb);
            }
        }
    }

    #[inline]
    pub(super) fn try_rot_pair<T: KernelScalar>(
        a: &mut [T],
        b: &mut [T],
        c: T::Real,
        s_ab: T,
        s_ba: T,
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f64>();
                let sab = *(&s_ab as *const T).cast::<f64>();
                let sba = *(&s_ba as *const T).cast::<f64>();
                let as_ = core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<f64>(), a.len());
                let bs_ = core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<f64>(), b.len());
                rot_pair_f64(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f32>();
                let sab = *(&s_ab as *const T).cast::<f32>();
                let sba = *(&s_ba as *const T).cast::<f32>();
                let as_ = core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<f32>(), a.len());
                let bs_ = core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<f32>(), b.len());
                rot_pair_f32(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f64>();
                let sab = *(&s_ab as *const T).cast::<Complex<f64>>();
                let sba = *(&s_ba as *const T).cast::<Complex<f64>>();
                let as_ =
                    core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Complex<f64>>(), a.len());
                let bs_ =
                    core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Complex<f64>>(), b.len());
                rot_pair_c64(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let c_val = *(&c as *const T::Real).cast::<f32>();
                let sab = *(&s_ab as *const T).cast::<Complex<f32>>();
                let sba = *(&s_ba as *const T).cast::<Complex<f32>>();
                let as_ =
                    core::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Complex<f32>>(), a.len());
                let bs_ =
                    core::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Complex<f32>>(), b.len());
                rot_pair_c32(as_, bs_, c_val, sab, sba);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn dot_conj_f64(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `a` and `b` have length >= `n`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= n {
                s0 = _mm512_fmadd_pd(_mm512_loadu_pd(pa.add(i)), _mm512_loadu_pd(pb.add(i)), s0);
                s1 = _mm512_fmadd_pd(
                    _mm512_loadu_pd(pa.add(i + 8)),
                    _mm512_loadu_pd(pb.add(i + 8)),
                    s1,
                );
                i += 16;
            }
            while i + 8 <= n {
                s0 = _mm512_fmadd_pd(_mm512_loadu_pd(pa.add(i)), _mm512_loadu_pd(pb.add(i)), s0);
                i += 8;
            }
            if i < n {
                let mask = ((1u16 << (n - i)) - 1) as u8;
                s0 = _mm512_fmadd_pd(
                    _mm512_maskz_loadu_pd(mask, pa.add(i)),
                    _mm512_maskz_loadu_pd(mask, pb.add(i)),
                    s0,
                );
            }
            let sum_v = _mm512_add_pd(s0, s1);
            let mut tmp = [0.0_f64; 8];
            _mm512_storeu_pd(tmp.as_mut_ptr(), sum_v);
            ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]))
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn dot_conj_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `a` and `b` have length >= `n`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), s0);
                s1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(pa.add(i + 16)),
                    _mm512_loadu_ps(pb.add(i + 16)),
                    s1,
                );
                i += 32;
            }
            while i + 16 <= n {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), s0);
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                s0 = _mm512_fmadd_ps(
                    _mm512_maskz_loadu_ps(mask, pa.add(i)),
                    _mm512_maskz_loadu_ps(mask, pb.add(i)),
                    s0,
                );
            }
            let sum_v = _mm512_add_ps(s0, s1);
            let mut tmp = [0.0_f32; 16];
            _mm512_storeu_ps(tmp.as_mut_ptr(), sum_v);
            let mut acc = 0.0_f32;
            for v in tmp {
                acc += v;
            }
            acc
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn dot_conj_c64(a: &[Complex<f64>], b: &[Complex<f64>]) -> Complex<f64> {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f64>` is `#[repr(C)]` `[f64; 2]`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s_re = _mm512_setzero_pd();
            let mut s_im = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm512_loadu_pd(pa.add(i).cast::<f64>());
                let vb = _mm512_loadu_pd(pb.add(i).cast::<f64>());
                let vb_sw = _mm512_permute_pd::<0x55>(vb);
                s_re = _mm512_fmadd_pd(va, vb, s_re);
                s_im = _mm512_fmadd_pd(va, vb_sw, s_im);
                i += 4;
            }
            if i < n {
                let mask = ((1u16 << ((n - i) * 2)) - 1) as u8;
                let va = _mm512_maskz_loadu_pd(mask, pa.add(i).cast::<f64>());
                let vb = _mm512_maskz_loadu_pd(mask, pb.add(i).cast::<f64>());
                let vb_sw = _mm512_permute_pd::<0x55>(vb);
                s_re = _mm512_fmadd_pd(va, vb, s_re);
                s_im = _mm512_fmadd_pd(va, vb_sw, s_im);
            }
            let mut tre = [0.0_f64; 8];
            let mut tim = [0.0_f64; 8];
            _mm512_storeu_pd(tre.as_mut_ptr(), s_re);
            _mm512_storeu_pd(tim.as_mut_ptr(), s_im);
            let re =
                ((tre[0] + tre[1]) + (tre[2] + tre[3])) + ((tre[4] + tre[5]) + (tre[6] + tre[7]));
            let im =
                ((tim[0] - tim[1]) + (tim[2] - tim[3])) + ((tim[4] - tim[5]) + (tim[6] - tim[7]));
            Complex::new(re, im)
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn dot_conj_c32(a: &[Complex<f32>], b: &[Complex<f32>]) -> Complex<f32> {
        let n = a.len().min(b.len());
        // SAFETY: Caller verified `has_avx512f()`; `Complex<f32>` is `#[repr(C)]` `[f32; 2]`.
        unsafe {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut s_re = _mm512_setzero_ps();
            let mut s_im = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let va = _mm512_loadu_ps(pa.add(i).cast::<f32>());
                let vb = _mm512_loadu_ps(pb.add(i).cast::<f32>());
                let vb_sw = _mm512_permute_ps::<0xB1>(vb);
                s_re = _mm512_fmadd_ps(va, vb, s_re);
                s_im = _mm512_fmadd_ps(va, vb_sw, s_im);
                i += 8;
            }
            if i < n {
                let mask = ((1u32 << ((n - i) * 2)) - 1) as u16;
                let va = _mm512_maskz_loadu_ps(mask, pa.add(i).cast::<f32>());
                let vb = _mm512_maskz_loadu_ps(mask, pb.add(i).cast::<f32>());
                let vb_sw = _mm512_permute_ps::<0xB1>(vb);
                s_re = _mm512_fmadd_ps(va, vb, s_re);
                s_im = _mm512_fmadd_ps(va, vb_sw, s_im);
            }
            let mut tre = [0.0_f32; 16];
            let mut tim = [0.0_f32; 16];
            _mm512_storeu_ps(tre.as_mut_ptr(), s_re);
            _mm512_storeu_ps(tim.as_mut_ptr(), s_im);
            let mut re = 0.0_f32;
            let mut im = 0.0_f32;
            for k in 0..8 {
                re += tre[2 * k] + tre[2 * k + 1];
                im += tim[2 * k] - tim[2 * k + 1];
            }
            Complex::new(re, im)
        }
    }

    #[inline]
    pub(super) fn try_dot_conj<T: KernelScalar>(a: &[T], b: &[T]) -> Option<T> {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<f64>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<f64>(), b.len());
                let res = dot_conj_f64(as_, bs_);
                return Some(*(&res as *const f64).cast::<T>());
            }
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<f32>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<f32>(), b.len());
                let res = dot_conj_f32(as_, bs_);
                return Some(*(&res as *const f32).cast::<T>());
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f64>`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<Complex<f64>>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<Complex<f64>>(), b.len());
                let res = dot_conj_c64(as_, bs_);
                return Some(*(&res as *const Complex<f64>).cast::<T>());
            }
        }
        if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
            unsafe {
                let as_ = core::slice::from_raw_parts(a.as_ptr().cast::<Complex<f32>>(), a.len());
                let bs_ = core::slice::from_raw_parts(b.as_ptr().cast::<Complex<f32>>(), b.len());
                let res = dot_conj_c32(as_, bs_);
                return Some(*(&res as *const Complex<f32>).cast::<T>());
            }
        }
        None
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_row_streaming_f64(
        rows: &[f64],
        m: usize,
        k: usize,
        xs: &[f64],
        ys: &mut [f64],
        accum: Accum,
        alpha: f64,
    ) {
        // SAFETY: Caller verified `has_avx512f()`; `rows` has `m * k` elements, `xs` has `k`, `ys` has `m`.
        unsafe {
            let rp = rows.as_ptr();
            let xp = xs.as_ptr();
            let mut row = 0usize;
            while row + 4 <= m {
                let r0 = rp.add(row * k);
                let r1 = rp.add((row + 1) * k);
                let r2 = rp.add((row + 2) * k);
                let r3 = rp.add((row + 3) * k);
                let z = _mm512_setzero_pd();
                let (mut s0a, mut s0b) = (z, z);
                let (mut s1a, mut s1b) = (z, z);
                let (mut s2a, mut s2b) = (z, z);
                let (mut s3a, mut s3b) = (z, z);
                let mut j = 0usize;
                while j + 16 <= k {
                    let x0 = _mm512_loadu_pd(xp.add(j));
                    let x1 = _mm512_loadu_pd(xp.add(j + 8));
                    s0a = _mm512_fmadd_pd(_mm512_loadu_pd(r0.add(j)), x0, s0a);
                    s0b = _mm512_fmadd_pd(_mm512_loadu_pd(r0.add(j + 8)), x1, s0b);
                    s1a = _mm512_fmadd_pd(_mm512_loadu_pd(r1.add(j)), x0, s1a);
                    s1b = _mm512_fmadd_pd(_mm512_loadu_pd(r1.add(j + 8)), x1, s1b);
                    s2a = _mm512_fmadd_pd(_mm512_loadu_pd(r2.add(j)), x0, s2a);
                    s2b = _mm512_fmadd_pd(_mm512_loadu_pd(r2.add(j + 8)), x1, s2b);
                    s3a = _mm512_fmadd_pd(_mm512_loadu_pd(r3.add(j)), x0, s3a);
                    s3b = _mm512_fmadd_pd(_mm512_loadu_pd(r3.add(j + 8)), x1, s3b);
                    j += 16;
                }
                while j + 8 <= k {
                    let x0 = _mm512_loadu_pd(xp.add(j));
                    s0a = _mm512_fmadd_pd(_mm512_loadu_pd(r0.add(j)), x0, s0a);
                    s1a = _mm512_fmadd_pd(_mm512_loadu_pd(r1.add(j)), x0, s1a);
                    s2a = _mm512_fmadd_pd(_mm512_loadu_pd(r2.add(j)), x0, s2a);
                    s3a = _mm512_fmadd_pd(_mm512_loadu_pd(r3.add(j)), x0, s3a);
                    j += 8;
                }
                if j < k {
                    let mask = ((1u16 << (k - j)) - 1) as u8;
                    let x0 = _mm512_maskz_loadu_pd(mask, xp.add(j));
                    s0a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, r0.add(j)), x0, s0a);
                    s1a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, r1.add(j)), x0, s1a);
                    s2a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, r2.add(j)), x0, s2a);
                    s3a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, r3.add(j)), x0, s3a);
                }
                macro_rules! hsum_512d {
                    ($v:expr) => {{
                        let mut t = [0.0_f64; 8];
                        _mm512_storeu_pd(t.as_mut_ptr(), $v);
                        ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]))
                    }};
                }
                store_lane(
                    &mut ys[row],
                    hsum_512d!(_mm512_add_pd(s0a, s0b)),
                    accum,
                    alpha,
                );
                store_lane(
                    &mut ys[row + 1],
                    hsum_512d!(_mm512_add_pd(s1a, s1b)),
                    accum,
                    alpha,
                );
                store_lane(
                    &mut ys[row + 2],
                    hsum_512d!(_mm512_add_pd(s2a, s2b)),
                    accum,
                    alpha,
                );
                store_lane(
                    &mut ys[row + 3],
                    hsum_512d!(_mm512_add_pd(s3a, s3b)),
                    accum,
                    alpha,
                );
                row += 4;
            }
            while row < m {
                let sum = dot_conj_f64(&rows[row * k..(row + 1) * k], xs);
                store_lane(&mut ys[row], sum, accum, alpha);
                row += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_row_streaming_f32(
        rows: &[f32],
        m: usize,
        k: usize,
        xs: &[f32],
        ys: &mut [f32],
        accum: Accum,
        alpha: f32,
    ) {
        // SAFETY: Caller verified `has_avx512f()`; `rows` has `m * k` elements, `xs` has `k`, `ys` has `m`.
        unsafe {
            let rp = rows.as_ptr();
            let xp = xs.as_ptr();
            let mut row = 0usize;
            while row + 4 <= m {
                let r0 = rp.add(row * k);
                let r1 = rp.add((row + 1) * k);
                let r2 = rp.add((row + 2) * k);
                let r3 = rp.add((row + 3) * k);
                let z = _mm512_setzero_ps();
                let (mut s0a, mut s0b) = (z, z);
                let (mut s1a, mut s1b) = (z, z);
                let (mut s2a, mut s2b) = (z, z);
                let (mut s3a, mut s3b) = (z, z);
                let mut j = 0usize;
                while j + 32 <= k {
                    let x0 = _mm512_loadu_ps(xp.add(j));
                    let x1 = _mm512_loadu_ps(xp.add(j + 16));
                    s0a = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(j)), x0, s0a);
                    s0b = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(j + 16)), x1, s0b);
                    s1a = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(j)), x0, s1a);
                    s1b = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(j + 16)), x1, s1b);
                    s2a = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(j)), x0, s2a);
                    s2b = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(j + 16)), x1, s2b);
                    s3a = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(j)), x0, s3a);
                    s3b = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(j + 16)), x1, s3b);
                    j += 32;
                }
                while j + 16 <= k {
                    let x0 = _mm512_loadu_ps(xp.add(j));
                    s0a = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(j)), x0, s0a);
                    s1a = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(j)), x0, s1a);
                    s2a = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(j)), x0, s2a);
                    s3a = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(j)), x0, s3a);
                    j += 16;
                }
                if j < k {
                    let mask = ((1u32 << (k - j)) - 1) as u16;
                    let x0 = _mm512_maskz_loadu_ps(mask, xp.add(j));
                    s0a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r0.add(j)), x0, s0a);
                    s1a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r1.add(j)), x0, s1a);
                    s2a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r2.add(j)), x0, s2a);
                    s3a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r3.add(j)), x0, s3a);
                }
                macro_rules! hsum_512s {
                    ($v:expr) => {{
                        let mut t = [0.0_f32; 16];
                        _mm512_storeu_ps(t.as_mut_ptr(), $v);
                        let mut acc = 0.0_f32;
                        for val in t {
                            acc += val;
                        }
                        acc
                    }};
                }
                store_lane(
                    &mut ys[row],
                    hsum_512s!(_mm512_add_ps(s0a, s0b)),
                    accum,
                    alpha,
                );
                store_lane(
                    &mut ys[row + 1],
                    hsum_512s!(_mm512_add_ps(s1a, s1b)),
                    accum,
                    alpha,
                );
                store_lane(
                    &mut ys[row + 2],
                    hsum_512s!(_mm512_add_ps(s2a, s2b)),
                    accum,
                    alpha,
                );
                store_lane(
                    &mut ys[row + 3],
                    hsum_512s!(_mm512_add_ps(s3a, s3b)),
                    accum,
                    alpha,
                );
                row += 4;
            }
            while row < m {
                let sum = dot_conj_f32(&rows[row * k..(row + 1) * k], xs);
                store_lane(&mut ys[row], sum, accum, alpha);
                row += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn try_gemv_row_streaming<T: KernelScalar>(
        rows: &[T],
        m: usize,
        k: usize,
        xs: &[T],
        ys: &mut [T],
        conjugate: bool,
        accum: Accum,
        alpha: T,
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f64>();
                let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<f64>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f64>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f64>(), ys.len());
                gemv_row_streaming_f64(rs, m, k, xv, yv, accum, a);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let a = *(&alpha as *const T).cast::<f32>();
                let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<f32>(), rows.len());
                let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<f32>(), xs.len());
                let yv = core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<f32>(), ys.len());
                gemv_row_streaming_f32(rs, m, k, xv, yv, accum, a);
            }
            return true;
        }
        let _ = conjugate;
        false
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn hemv_lower_col_range_f64(
        cols: &[f64],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[f64],
        y: &mut [f64],
    ) {
        // SAFETY: Caller verified `has_avx512f()` and valid `(n, j_start..j_end)` bounds.
        unsafe {
            let kp = cols.as_ptr();
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut j = j_start;
            while j + 4 <= j_end {
                let c0 = kp.add(j * n);
                let c1 = kp.add((j + 1) * n);
                let c2 = kp.add((j + 2) * n);
                let c3 = kp.add((j + 3) * n);

                let xj0 = *xp.add(j);
                let xj1 = *xp.add(j + 1);
                let xj2 = *xp.add(j + 2);
                let xj3 = *xp.add(j + 3);

                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut s1 = (*c1.add(j + 1)).mul_add(xj1, *yp.add(j + 1));
                let mut s2 = (*c2.add(j + 2)).mul_add(xj2, *yp.add(j + 2));
                let mut s3 = (*c3.add(j + 3)).mul_add(xj3, *yp.add(j + 3));

                let a10 = *c0.add(j + 1);
                s1 = a10.mul_add(xj0, s1);
                s0 = a10.mul_add(xj1, s0);
                let a20 = *c0.add(j + 2);
                s2 = a20.mul_add(xj0, s2);
                s0 = a20.mul_add(xj2, s0);
                let a21 = *c1.add(j + 2);
                s2 = a21.mul_add(xj1, s2);
                s1 = a21.mul_add(xj2, s1);
                let a30 = *c0.add(j + 3);
                s3 = a30.mul_add(xj0, s3);
                s0 = a30.mul_add(xj3, s0);
                let a31 = *c1.add(j + 3);
                s3 = a31.mul_add(xj1, s3);
                s1 = a31.mul_add(xj3, s1);
                let a32 = *c2.add(j + 3);
                s3 = a32.mul_add(xj2, s3);
                s2 = a32.mul_add(xj3, s2);

                let vx0 = _mm512_set1_pd(xj0);
                let vx1 = _mm512_set1_pd(xj1);
                let vx2 = _mm512_set1_pd(xj2);
                let vx3 = _mm512_set1_pd(xj3);
                let z = _mm512_setzero_pd();
                let (mut d0a, mut d0b) = (z, z);
                let (mut d1a, mut d1b) = (z, z);
                let (mut d2a, mut d2b) = (z, z);
                let (mut d3a, mut d3b) = (z, z);

                let mut i = j + 4;
                while i + 16 <= n {
                    let xv0 = _mm512_loadu_pd(xp.add(i));
                    let xv1 = _mm512_loadu_pd(xp.add(i + 8));
                    let mut yv0 = _mm512_loadu_pd(yp.add(i));
                    let mut yv1 = _mm512_loadu_pd(yp.add(i + 8));

                    let a00 = _mm512_loadu_pd(c0.add(i));
                    let a01 = _mm512_loadu_pd(c0.add(i + 8));
                    yv0 = _mm512_fmadd_pd(a00, vx0, yv0);
                    yv1 = _mm512_fmadd_pd(a01, vx0, yv1);
                    d0a = _mm512_fmadd_pd(a00, xv0, d0a);
                    d0b = _mm512_fmadd_pd(a01, xv1, d0b);

                    let a10 = _mm512_loadu_pd(c1.add(i));
                    let a11 = _mm512_loadu_pd(c1.add(i + 8));
                    yv0 = _mm512_fmadd_pd(a10, vx1, yv0);
                    yv1 = _mm512_fmadd_pd(a11, vx1, yv1);
                    d1a = _mm512_fmadd_pd(a10, xv0, d1a);
                    d1b = _mm512_fmadd_pd(a11, xv1, d1b);

                    let a20 = _mm512_loadu_pd(c2.add(i));
                    let a21 = _mm512_loadu_pd(c2.add(i + 8));
                    yv0 = _mm512_fmadd_pd(a20, vx2, yv0);
                    yv1 = _mm512_fmadd_pd(a21, vx2, yv1);
                    d2a = _mm512_fmadd_pd(a20, xv0, d2a);
                    d2b = _mm512_fmadd_pd(a21, xv1, d2b);

                    let a30 = _mm512_loadu_pd(c3.add(i));
                    let a31 = _mm512_loadu_pd(c3.add(i + 8));
                    yv0 = _mm512_fmadd_pd(a30, vx3, yv0);
                    yv1 = _mm512_fmadd_pd(a31, vx3, yv1);
                    d3a = _mm512_fmadd_pd(a30, xv0, d3a);
                    d3b = _mm512_fmadd_pd(a31, xv1, d3b);

                    _mm512_storeu_pd(yp.add(i), yv0);
                    _mm512_storeu_pd(yp.add(i + 8), yv1);
                    i += 16;
                }
                while i + 8 <= n {
                    let xv = _mm512_loadu_pd(xp.add(i));
                    let mut yv = _mm512_loadu_pd(yp.add(i));
                    let a0 = _mm512_loadu_pd(c0.add(i));
                    let a1 = _mm512_loadu_pd(c1.add(i));
                    let a2 = _mm512_loadu_pd(c2.add(i));
                    let a3 = _mm512_loadu_pd(c3.add(i));
                    yv = _mm512_fmadd_pd(a0, vx0, yv);
                    d0a = _mm512_fmadd_pd(a0, xv, d0a);
                    yv = _mm512_fmadd_pd(a1, vx1, yv);
                    d1a = _mm512_fmadd_pd(a1, xv, d1a);
                    yv = _mm512_fmadd_pd(a2, vx2, yv);
                    d2a = _mm512_fmadd_pd(a2, xv, d2a);
                    yv = _mm512_fmadd_pd(a3, vx3, yv);
                    d3a = _mm512_fmadd_pd(a3, xv, d3a);
                    _mm512_storeu_pd(yp.add(i), yv);
                    i += 8;
                }
                if i < n {
                    let mask = ((1u16 << (n - i)) - 1) as u8;
                    let xv = _mm512_maskz_loadu_pd(mask, xp.add(i));
                    let mut yv = _mm512_maskz_loadu_pd(mask, yp.add(i));
                    let a0 = _mm512_maskz_loadu_pd(mask, c0.add(i));
                    let a1 = _mm512_maskz_loadu_pd(mask, c1.add(i));
                    let a2 = _mm512_maskz_loadu_pd(mask, c2.add(i));
                    let a3 = _mm512_maskz_loadu_pd(mask, c3.add(i));
                    yv = _mm512_fmadd_pd(a0, vx0, yv);
                    d0a = _mm512_fmadd_pd(a0, xv, d0a);
                    yv = _mm512_fmadd_pd(a1, vx1, yv);
                    d1a = _mm512_fmadd_pd(a1, xv, d1a);
                    yv = _mm512_fmadd_pd(a2, vx2, yv);
                    d2a = _mm512_fmadd_pd(a2, xv, d2a);
                    yv = _mm512_fmadd_pd(a3, vx3, yv);
                    d3a = _mm512_fmadd_pd(a3, xv, d3a);
                    _mm512_mask_storeu_pd(yp.add(i), mask, yv);
                }
                macro_rules! hsum512d {
                    ($v:expr) => {{
                        let mut t = [0.0_f64; 8];
                        _mm512_storeu_pd(t.as_mut_ptr(), $v);
                        ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]))
                    }};
                }
                *yp.add(j) = s0 + hsum512d!(_mm512_add_pd(d0a, d0b));
                *yp.add(j + 1) = s1 + hsum512d!(_mm512_add_pd(d1a, d1b));
                *yp.add(j + 2) = s2 + hsum512d!(_mm512_add_pd(d2a, d2b));
                *yp.add(j + 3) = s3 + hsum512d!(_mm512_add_pd(d3a, d3b));
                j += 4;
            }
            while j < j_end {
                let c0 = kp.add(j * n);
                let xj0 = *xp.add(j);
                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let vx0 = _mm512_set1_pd(xj0);
                let mut d0 = _mm512_setzero_pd();
                let mut i = j + 1;
                while i + 8 <= n {
                    let xv = _mm512_loadu_pd(xp.add(i));
                    let a0 = _mm512_loadu_pd(c0.add(i));
                    let yv = _mm512_fmadd_pd(a0, vx0, _mm512_loadu_pd(yp.add(i)));
                    d0 = _mm512_fmadd_pd(a0, xv, d0);
                    _mm512_storeu_pd(yp.add(i), yv);
                    i += 8;
                }
                if i < n {
                    let mask = ((1u16 << (n - i)) - 1) as u8;
                    let xv = _mm512_maskz_loadu_pd(mask, xp.add(i));
                    let a0 = _mm512_maskz_loadu_pd(mask, c0.add(i));
                    let yv = _mm512_fmadd_pd(a0, vx0, _mm512_maskz_loadu_pd(mask, yp.add(i)));
                    d0 = _mm512_fmadd_pd(a0, xv, d0);
                    _mm512_mask_storeu_pd(yp.add(i), mask, yv);
                }
                let mut t = [0.0_f64; 8];
                _mm512_storeu_pd(t.as_mut_ptr(), d0);
                s0 += ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
                *yp.add(j) = s0;
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn hemv_lower_col_range_f32(
        cols: &[f32],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[f32],
        y: &mut [f32],
    ) {
        // SAFETY: Caller verified `has_avx512f()` and valid `(n, j_start..j_end)` bounds.
        unsafe {
            let kp = cols.as_ptr();
            let xp = x.as_ptr();
            let yp = y.as_mut_ptr();
            let mut j = j_start;
            while j + 4 <= j_end {
                let c0 = kp.add(j * n);
                let c1 = kp.add((j + 1) * n);
                let c2 = kp.add((j + 2) * n);
                let c3 = kp.add((j + 3) * n);

                let xj0 = *xp.add(j);
                let xj1 = *xp.add(j + 1);
                let xj2 = *xp.add(j + 2);
                let xj3 = *xp.add(j + 3);

                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let mut s1 = (*c1.add(j + 1)).mul_add(xj1, *yp.add(j + 1));
                let mut s2 = (*c2.add(j + 2)).mul_add(xj2, *yp.add(j + 2));
                let mut s3 = (*c3.add(j + 3)).mul_add(xj3, *yp.add(j + 3));

                let a10 = *c0.add(j + 1);
                s1 = a10.mul_add(xj0, s1);
                s0 = a10.mul_add(xj1, s0);
                let a20 = *c0.add(j + 2);
                s2 = a20.mul_add(xj0, s2);
                s0 = a20.mul_add(xj2, s0);
                let a21 = *c1.add(j + 2);
                s2 = a21.mul_add(xj1, s2);
                s1 = a21.mul_add(xj2, s1);
                let a30 = *c0.add(j + 3);
                s3 = a30.mul_add(xj0, s3);
                s0 = a30.mul_add(xj3, s0);
                let a31 = *c1.add(j + 3);
                s3 = a31.mul_add(xj1, s3);
                s1 = a31.mul_add(xj3, s1);
                let a32 = *c2.add(j + 3);
                s3 = a32.mul_add(xj2, s3);
                s2 = a32.mul_add(xj3, s2);

                let vx0 = _mm512_set1_ps(xj0);
                let vx1 = _mm512_set1_ps(xj1);
                let vx2 = _mm512_set1_ps(xj2);
                let vx3 = _mm512_set1_ps(xj3);
                let z = _mm512_setzero_ps();
                let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);

                let mut i = j + 4;
                while i + 16 <= n {
                    let xv = _mm512_loadu_ps(xp.add(i));
                    let mut yv = _mm512_loadu_ps(yp.add(i));
                    let a0 = _mm512_loadu_ps(c0.add(i));
                    let a1 = _mm512_loadu_ps(c1.add(i));
                    let a2 = _mm512_loadu_ps(c2.add(i));
                    let a3 = _mm512_loadu_ps(c3.add(i));
                    yv = _mm512_fmadd_ps(a0, vx0, yv);
                    d0 = _mm512_fmadd_ps(a0, xv, d0);
                    yv = _mm512_fmadd_ps(a1, vx1, yv);
                    d1 = _mm512_fmadd_ps(a1, xv, d1);
                    yv = _mm512_fmadd_ps(a2, vx2, yv);
                    d2 = _mm512_fmadd_ps(a2, xv, d2);
                    yv = _mm512_fmadd_ps(a3, vx3, yv);
                    d3 = _mm512_fmadd_ps(a3, xv, d3);
                    _mm512_storeu_ps(yp.add(i), yv);
                    i += 16;
                }
                if i < n {
                    let mask = ((1u32 << (n - i)) - 1) as u16;
                    let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
                    let mut yv = _mm512_maskz_loadu_ps(mask, yp.add(i));
                    let a0 = _mm512_maskz_loadu_ps(mask, c0.add(i));
                    let a1 = _mm512_maskz_loadu_ps(mask, c1.add(i));
                    let a2 = _mm512_maskz_loadu_ps(mask, c2.add(i));
                    let a3 = _mm512_maskz_loadu_ps(mask, c3.add(i));
                    yv = _mm512_fmadd_ps(a0, vx0, yv);
                    d0 = _mm512_fmadd_ps(a0, xv, d0);
                    yv = _mm512_fmadd_ps(a1, vx1, yv);
                    d1 = _mm512_fmadd_ps(a1, xv, d1);
                    yv = _mm512_fmadd_ps(a2, vx2, yv);
                    d2 = _mm512_fmadd_ps(a2, xv, d2);
                    yv = _mm512_fmadd_ps(a3, vx3, yv);
                    d3 = _mm512_fmadd_ps(a3, xv, d3);
                    _mm512_mask_storeu_ps(yp.add(i), mask, yv);
                }
                macro_rules! hsum512s {
                    ($v:expr) => {{
                        let mut t = [0.0_f32; 16];
                        _mm512_storeu_ps(t.as_mut_ptr(), $v);
                        let mut acc = 0.0_f32;
                        for val in t {
                            acc += val;
                        }
                        acc
                    }};
                }
                *yp.add(j) = s0 + hsum512s!(d0);
                *yp.add(j + 1) = s1 + hsum512s!(d1);
                *yp.add(j + 2) = s2 + hsum512s!(d2);
                *yp.add(j + 3) = s3 + hsum512s!(d3);
                j += 4;
            }
            while j < j_end {
                let c0 = kp.add(j * n);
                let xj0 = *xp.add(j);
                let mut s0 = (*c0.add(j)).mul_add(xj0, *yp.add(j));
                let vx0 = _mm512_set1_ps(xj0);
                let mut d0 = _mm512_setzero_ps();
                let mut i = j + 1;
                while i + 16 <= n {
                    let xv = _mm512_loadu_ps(xp.add(i));
                    let a0 = _mm512_loadu_ps(c0.add(i));
                    let yv = _mm512_fmadd_ps(a0, vx0, _mm512_loadu_ps(yp.add(i)));
                    d0 = _mm512_fmadd_ps(a0, xv, d0);
                    _mm512_storeu_ps(yp.add(i), yv);
                    i += 16;
                }
                if i < n {
                    let mask = ((1u32 << (n - i)) - 1) as u16;
                    let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
                    let a0 = _mm512_maskz_loadu_ps(mask, c0.add(i));
                    let yv = _mm512_fmadd_ps(a0, vx0, _mm512_maskz_loadu_ps(mask, yp.add(i)));
                    d0 = _mm512_fmadd_ps(a0, xv, d0);
                    _mm512_mask_storeu_ps(yp.add(i), mask, yv);
                }
                let mut t = [0.0_f32; 16];
                _mm512_storeu_ps(t.as_mut_ptr(), d0);
                for val in t {
                    s0 += val;
                }
                *yp.add(j) = s0;
                j += 1;
            }
        }
    }

    #[inline]
    pub(super) fn try_hemv_lower_col_range<T: KernelScalar>(
        cols: &[T],
        n: usize,
        j_start: usize,
        j_end: usize,
        x: &[T],
        y: &mut [T],
    ) -> bool {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f64`.
            unsafe {
                let cs = core::slice::from_raw_parts(cols.as_ptr().cast::<f64>(), cols.len());
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f64>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f64>(), y.len());
                hemv_lower_col_range_f64(cs, n, j_start, j_end, xs, ys);
            }
            return true;
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
            unsafe {
                let cs = core::slice::from_raw_parts(cols.as_ptr().cast::<f32>(), cols.len());
                let xs = core::slice::from_raw_parts(x.as_ptr().cast::<f32>(), x.len());
                let ys = core::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<f32>(), y.len());
                hemv_lower_col_range_f32(cs, n, j_start, j_end, xs, ys);
            }
            return true;
        }
        false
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
