//! Allocation-free BLAS-1 and BLAS-2 operations for strided panels.
//!
//! Contiguous paths execute explicit SIMD kernels (`NEON` on `aarch64`, runtime-detected
//! `AVX-512F` and `AVX2 + FMA` on `x86_64`) across all four fields (`f32`, `f64`,
//! `Complex<f32>`, `Complex<f64>`), retaining the exact deterministic `j = 0..k` FMA
//! reduction order for every output lane. General strides use a clean scalar fallback.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_blas1;
#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_blas2;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_avx2_blas1;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_avx2_blas2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_avx512_blas1;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_avx512_gemv;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_avx512_ger_hemv;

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
            x86_avx512_blas1::fma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    } else if crate::x86::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified; `n <= a.len(), b.len(), dst.len()`.
        unsafe {
            x86_avx2_blas1::fma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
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
            x86_avx512_blas1::fnma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    } else if crate::x86::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified; `n <= a.len(), b.len(), dst.len()`.
        unsafe {
            x86_avx2_blas1::fnma_slice_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n);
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
            x86_avx512_blas1::fma_slice_c64_planar(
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
            x86_avx2_blas1::fma_slice_c64_planar(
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
            x86_avx512_blas1::fnma_slice_c64_planar(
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
            x86_avx2_blas1::fnma_slice_c64_planar(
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
            x86_avx512_blas1::fnma_slice_c64_planar(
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
            x86_avx2_blas1::fnma_slice_c64_planar(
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
    if neon_blas1::try_axpy(alpha, x, y, false) {
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if x86_avx512_blas1::try_axpy(alpha, x, y, false) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma() && x86_avx2_blas1::try_axpy(alpha, x, y, false) {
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
    if neon_blas1::try_axpy(alpha, x, y, true) {
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if x86_avx512_blas1::try_axpy(alpha, x, y, true) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma() && x86_avx2_blas1::try_axpy(alpha, x, y, true) {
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
    if neon_blas1::try_rot_pair(a, b, c, s_ab, s_ba) {
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if x86_avx512_blas1::try_rot_pair(a, b, c, s_ab, s_ba) {
            return;
        }
    } else if crate::x86::has_avx2_fma() && x86_avx2_blas1::try_rot_pair(a, b, c, s_ab, s_ba) {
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
    if neon_blas1::try_rot_pair_cols4(a0, a1, a2, a3, b, c, s_ab, s_ba) {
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
        if let Some(sum) = x86_avx512_blas1::try_dot_conj(a, b) {
            return sum;
        }
    } else if crate::x86::has_avx2_fma()
        && let Some(sum) = x86_avx2_blas1::try_dot_conj(a, b)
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
        && x86_avx2_blas1::try_rot_upper_cols4(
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
        if x86_avx512_gemv::try_gemv_row_streaming(rows, m, k, xs, ys, conjugate, accum, alpha) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma()
        && x86_avx2_blas2::try_gemv_row_streaming(rows, m, k, xs, ys, conjugate, accum, alpha)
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
    if neon_blas2::try_hemv_lower_col_range(cols, n, j_start, j_end, x, y) {
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        if x86_avx512_ger_hemv::try_hemv_lower_col_range(cols, n, j_start, j_end, x, y) {
            return Ok(());
        }
    } else if crate::x86::has_avx2_fma()
        && x86_avx2_blas2::try_hemv_lower_col_range(cols, n, j_start, j_end, x, y)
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
        if neon_blas1::try_scal(alpha, slice) {
            return;
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if crate::x86::has_avx512f() {
            if x86_avx512_blas1::try_scal(alpha, slice) {
                return;
            }
        } else if crate::x86::has_avx2_fma() && x86_avx2_blas1::try_scal(alpha, slice) {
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
            && x86_avx512_ger_hemv::try_ger_row_major(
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
        && x86_avx512_ger_hemv::try_ger_col_major(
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
                neon_blas2::gemv_col_major(a.as_ptr(), lda, m, k, xs, ys, conjugate, accum, alpha)
            };
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if let Some(columns) = a.as_col_major_slice() {
            if crate::x86::has_avx512f() {
                row =
                    x86_avx512_gemv::gemv_col_major(columns, m, k, xs, ys, conjugate, accum, alpha);
            } else if crate::x86::has_avx2_fma() {
                row =
                    x86_avx2_blas2::gemv_col_major(columns, m, k, xs, ys, conjugate, accum, alpha);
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
                neon_blas2::gemv_row_major(a.as_ptr(), lda, m, k, xs, ys, conjugate, accum, alpha)
            };
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if let Some(rows) = a.as_row_major_slice() {
            if crate::x86::has_avx512f() {
                row = x86_avx512_gemv::gemv_row_major(rows, m, k, xs, ys, conjugate, accum, alpha);
            } else if crate::x86::has_avx2_fma() {
                row = x86_avx2_blas2::gemv_row_major(rows, m, k, xs, ys, conjugate, accum, alpha);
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
