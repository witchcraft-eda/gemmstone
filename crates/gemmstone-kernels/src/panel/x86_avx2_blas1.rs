//! x86_64 AVX2 + FMA BLAS-1 panel kernels (`fma_slice`, `axpy`, `scal`, rotations, `dot_conj`).

use super::*;
use core::any::TypeId;
use core::arch::x86_64::*;
use gemmstone_core::Complex;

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
unsafe fn axpy_c64(alpha: Complex<f64>, x: &[Complex<f64>], y: &mut [Complex<f64>], conj: bool) {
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
unsafe fn axpy_c32(alpha: Complex<f32>, x: &[Complex<f32>], y: &mut [Complex<f32>], conj: bool) {
    let n = x.len();
    // SAFETY: Caller verified AVX2+FMA; `Complex<f32>` is `repr(C) [f32; 2]`.
    unsafe {
        let a_re = _mm256_set1_ps(alpha.re);
        let a_im = _mm256_set1_ps(alpha.im);
        let sign = _mm256_loadu_ps([-0.0_f32, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0].as_ptr());
        let conj_mask = _mm256_loadu_ps([0.0_f32, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0].as_ptr());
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
            let s = core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f64>(), slice.len());
            scal_f64(a, s);
        }
        return true;
    }
    if TypeId::of::<T>() == TypeId::of::<f32>() {
        // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == f32`.
        unsafe {
            let a = *(&alpha as *const T).cast::<f32>();
            let s = core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), slice.len());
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
pub(super) unsafe fn dot_conj_f64(a: &[f64], b: &[f64]) -> f64 {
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
pub(super) unsafe fn dot_conj_f32(a: &[f32], b: &[f32]) -> f32 {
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
                let sui = _mm256_set_ps(su.im, -su.im, su.im, -su.im, su.im, -su.im, su.im, -su.im);
                let syr = _mm256_set1_ps(sy.re);
                let syi = _mm256_set_ps(sy.im, -sy.im, sy.im, -sy.im, sy.im, -sy.im, sy.im, -sy.im);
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
            let s0 =
                core::slice::from_raw_parts_mut(c0.as_mut_ptr().cast::<Complex<f64>>(), c0.len());
            let s1 =
                core::slice::from_raw_parts_mut(c1.as_mut_ptr().cast::<Complex<f64>>(), c1.len());
            let s2 =
                core::slice::from_raw_parts_mut(c2.as_mut_ptr().cast::<Complex<f64>>(), c2.len());
            let s3 =
                core::slice::from_raw_parts_mut(c3.as_mut_ptr().cast::<Complex<f64>>(), c3.len());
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
            let s0 =
                core::slice::from_raw_parts_mut(c0.as_mut_ptr().cast::<Complex<f32>>(), c0.len());
            let s1 =
                core::slice::from_raw_parts_mut(c1.as_mut_ptr().cast::<Complex<f32>>(), c1.len());
            let s2 =
                core::slice::from_raw_parts_mut(c2.as_mut_ptr().cast::<Complex<f32>>(), c2.len());
            let s3 =
                core::slice::from_raw_parts_mut(c3.as_mut_ptr().cast::<Complex<f32>>(), c3.len());
            let scs = core::slice::from_raw_parts(cs.as_ptr().cast::<f32>(), cs.len());
            let ssn = core::slice::from_raw_parts(sn.as_ptr().cast::<Complex<f32>>(), sn.len());
            let sy = &mut *(y as *mut [T; 4]).cast::<[Complex<f32>; 4]>();
            rot_upper_cols4_c32(s0, s1, s2, s3, scs, ssn, sy, reverse, downdate);
        }
        return true;
    }
    false
}
