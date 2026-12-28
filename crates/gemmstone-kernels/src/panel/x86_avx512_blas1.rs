//! x86_64 AVX-512F BLAS-1 panel kernels (`fma_slice`, `axpy`, `scal`, `rot_pair`, `dot_conj`).

use super::*;
use core::any::TypeId;
use core::arch::x86_64::*;
use gemmstone_core::Complex;

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fma_slice_f64(a: *const f64, b: *const f64, dst: *mut f64, n: usize) {
    // SAFETY: Caller verified `has_avx512f()` and valid `n`-element slices.
    unsafe {
        if n == 16 {
            let d0 = _mm512_fmadd_pd(_mm512_loadu_pd(a), _mm512_loadu_pd(b), _mm512_loadu_pd(dst));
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
            let d0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a), _mm512_loadu_pd(b), _mm512_loadu_pd(dst));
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
unsafe fn axpy_c64(alpha: Complex<f64>, x: &[Complex<f64>], y: &mut [Complex<f64>], conj: bool) {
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
unsafe fn axpy_c32(alpha: Complex<f32>, x: &[Complex<f32>], y: &mut [Complex<f32>], conj: bool) {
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
            let out0 =
                _mm512_fmaddsub_pd(a_re, x0, _mm512_mul_pd(a_im, _mm512_permute_pd::<0x55>(x0)));
            let out1 =
                _mm512_fmaddsub_pd(a_re, x1, _mm512_mul_pd(a_im, _mm512_permute_pd::<0x55>(x1)));
            _mm512_storeu_pd(p.add(i * 2), out0);
            _mm512_storeu_pd(p.add((i + 4) * 2), out1);
            i += 8;
        }
        while i + 4 <= n {
            let x0 = _mm512_loadu_pd(p.add(i * 2));
            let out0 =
                _mm512_fmaddsub_pd(a_re, x0, _mm512_mul_pd(a_im, _mm512_permute_pd::<0x55>(x0)));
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
            let out0 =
                _mm512_fmaddsub_ps(a_re, x0, _mm512_mul_ps(a_im, _mm512_permute_ps::<0xB1>(x0)));
            let out1 =
                _mm512_fmaddsub_ps(a_re, x1, _mm512_mul_ps(a_im, _mm512_permute_ps::<0xB1>(x1)));
            _mm512_storeu_ps(p.add(i * 2), out0);
            _mm512_storeu_ps(p.add((i + 8) * 2), out1);
            i += 16;
        }
        while i + 8 <= n {
            let x0 = _mm512_loadu_ps(p.add(i * 2));
            let out0 =
                _mm512_fmaddsub_ps(a_re, x0, _mm512_mul_ps(a_im, _mm512_permute_ps::<0xB1>(x0)));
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
            let s = core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f64>(), slice.len());
            scal_f64(a, s);
        }
        return true;
    }
    if TypeId::of::<T>() == TypeId::of::<f32>() {
        // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == f32`.
        unsafe {
            let a = *(&alpha as *const T).cast::<f32>();
            let s = core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), slice.len());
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
            s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im,
            -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im, s_ab.im, -s_ab.im,
        );
        let sr_ba = _mm512_set1_ps(s_ba.re);
        let si_ba = _mm512_set_ps(
            s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im,
            -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im, s_ba.im, -s_ba.im,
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
pub(super) unsafe fn dot_conj_f64(a: &[f64], b: &[f64]) -> f64 {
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
pub(super) unsafe fn dot_conj_f32(a: &[f32], b: &[f32]) -> f32 {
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
        let re = ((tre[0] + tre[1]) + (tre[2] + tre[3])) + ((tre[4] + tre[5]) + (tre[6] + tre[7]));
        let im = ((tim[0] - tim[1]) + (tim[2] - tim[3])) + ((tim[4] - tim[5]) + (tim[6] - tim[7]));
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
