//! x86_64 AVX-512F rank-one update (`ger`) and lower-triangle `hemv` kernels.

use super::*;
use core::any::TypeId;
use core::arch::x86_64::*;
use gemmstone_core::Complex;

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
            let vs = core::slice::from_raw_parts(vec.as_ptr().cast::<Complex<f64>>(), vec.len());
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
            let vs = core::slice::from_raw_parts(vec.as_ptr().cast::<Complex<f32>>(), vec.len());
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
