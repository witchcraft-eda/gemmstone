//! x86_64 AVX2 + FMA BLAS-2 panel kernels (`gemv`, streaming row `gemv`, `hemv`).

use super::x86_avx2_blas1::{dot_conj_f32, dot_conj_f64};
use super::*;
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
                s0 = _mm256_fmadd_pd(xi, _mm256_xor_pd(_mm256_permute_pd::<0b0101>(a0), sign), s0);
                s1 = _mm256_fmadd_pd(xr, a1, s1);
                s1 = _mm256_fmadd_pd(xi, _mm256_xor_pd(_mm256_permute_pd::<0b0101>(a1), sign), s1);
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
        let conj_mask = _mm256_loadu_ps([0.0_f32, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0].as_ptr());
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
                s0 = _mm256_fmadd_ps(xi, _mm256_xor_ps(_mm256_permute_ps::<0xB1>(a0), sign), s0);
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
            let cs =
                core::slice::from_raw_parts(columns.as_ptr().cast::<Complex<f64>>(), columns.len());
            let xv = core::slice::from_raw_parts(xs.as_ptr().cast::<Complex<f64>>(), xs.len());
            let yv =
                core::slice::from_raw_parts_mut(ys.as_mut_ptr().cast::<Complex<f64>>(), ys.len());
            return gemv_col_c64(cs, m, k, xv, yv, conjugate, accum, a);
        }
    }
    if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
        // SAFETY: Caller verified `has_avx2_fma()`; `TypeId` proves `T == Complex<f32>`.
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
