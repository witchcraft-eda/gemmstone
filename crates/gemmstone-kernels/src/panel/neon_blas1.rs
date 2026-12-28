//! AArch64 NEON BLAS-1 panel kernels (`axpy`, `scal`, plane rotations).

use super::*;
use core::any::TypeId;
use core::arch::aarch64::*;
use gemmstone_core::Complex;

#[inline(always)]
pub(super) unsafe fn prefetch_l1(ptr: *const u8) {
    // SAFETY: `prfm pldl1keep` is a non-faulting architectural cache prefetch hint on AArch64.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, preserves_flags, readonly)
        );
    }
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
