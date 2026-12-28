//! AArch64 NEON BLAS-2 panel kernels (`gemv`, lower-triangle `hemv`).

use super::neon_blas1::prefetch_l1;
use super::*;
use core::any::TypeId;
use core::arch::aarch64::*;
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
