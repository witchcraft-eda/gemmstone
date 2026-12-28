//! x86_64 AVX-512F `gemv` kernels (column-major, row-major, and streaming row-major).

use super::x86_avx512_blas1::{dot_conj_f32, dot_conj_f64};
use super::*;
use crate::x86::{transpose_4x4_c64_avx512, transpose_8x8_f64_avx512, transpose_16x16_f32_avx512};
use core::any::TypeId;
use core::arch::x86_64::*;
use gemmstone_core::Complex;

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
                    a0 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(a0), conj_mask));
                    a1 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(a1), conj_mask));
                    a2 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(a2), conj_mask));
                    a3 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(a3), conj_mask));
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
                    a0 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(a0), conj_mask));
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
            let cs =
                core::slice::from_raw_parts(columns.as_ptr().cast::<Complex<f64>>(), columns.len());
            let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f64>>(), xs.len());
            let yv =
                core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<Complex<f64>>(), ys.len());
            return gemv_col_c64(cs, m, k, xv, yv, conjugate, accum, a);
        }
    }
    if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
        // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
        unsafe {
            let a = *(&alpha as *const T).cast::<Complex<f32>>();
            let cs =
                core::slice::from_raw_parts(columns.as_ptr().cast::<Complex<f32>>(), columns.len());
            let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f32>>(), xs.len());
            let yv =
                core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<Complex<f32>>(), ys.len());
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
            let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<Complex<f64>>(), rows.len());
            let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f64>>(), xs.len());
            let yv =
                core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<Complex<f64>>(), ys.len());
            return gemv_row_c64(rs, m, k, xv, yv, conjugate, accum, a);
        }
    }
    if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
        // SAFETY: Caller verified `has_avx512f()`; `TypeId` proves `T == Complex<f32>`.
        unsafe {
            let a = *(&alpha as *const T).cast::<Complex<f32>>();
            let rs = core::slice::from_raw_parts(rows.as_ptr().cast::<Complex<f32>>(), rows.len());
            let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f32>>(), xs.len());
            let yv =
                core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<Complex<f32>>(), ys.len());
            return gemv_row_c32(rs, m, k, xv, yv, conjugate, accum, a);
        }
    }
    0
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
