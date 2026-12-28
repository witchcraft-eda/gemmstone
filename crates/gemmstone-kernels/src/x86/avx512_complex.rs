//! `x86_64` `AVX-512F` complex (`Complex<f64>`, `Complex<f32>`) packed microkernels.

use super::{AVX512_C32_MR, AVX512_C32_NR, AVX512_C64_MR, AVX512_C64_NR};

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512f_tail_c64<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f64; AVX512_C64_MR * 2],
    pb: *const [f64; AVX512_C64_NR * 2],
    kc: usize,
    c_ptr: *mut f64,
    c_rs_f64: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f64,
    alpha_im: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmaddsub_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_permute_pd,
        _mm512_set1_pd, _mm512_setzero_pd,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 8`
    // (`nr <= 4` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_pd();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_c64 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm512_loadu_pd(bp);
                let b0_p = _mm512_permute_pd::<0x55>(b0);
                let (b1, b1_p) = if TWO_COLS {
                    let v = _mm512_loadu_pd(bp.add(8));
                    (v, _mm512_permute_pd::<0x55>(v))
                } else {
                    (z, z)
                };
                let mut r = 0usize;
                while r < ROWS {
                    let ai = _mm512_set1_pd(*ap.add(r * 2 + 1));
                    c0[r] = _mm512_fmaddsub_pd(ai, b0_p, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_pd(ai, b1_p, c1[r]);
                    }
                    r += 1;
                }
                let mut r = 0usize;
                while r < ROWS {
                    let ar = _mm512_set1_pd(*ap.add(r * 2));
                    c0[r] = _mm512_fmaddsub_pd(ar, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_pd(ar, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_c64!(k);
            step_tail_c64!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs_f64).cast::<i8>());
        }
        while k < kc {
            step_tail_c64!(k);
            k += 1;
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_pd(alpha_re);
        let ai = _mm512_set1_pd(alpha_im);
        let lanes = nr * 2;
        let (mask0, mask1): (u8, u8) = if lanes <= 8 {
            (((1u16 << lanes) - 1) as u8, 0)
        } else {
            (0xFF, ((1u16 << (lanes - 8)) - 1) as u8)
        };
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f64);
            let s0 = if unit_alpha {
                c0[r]
            } else {
                _mm512_fmaddsub_pd(
                    ar,
                    c0[r],
                    _mm512_mul_pd(ai, _mm512_permute_pd::<0x55>(c0[r])),
                )
            };
            let out0 = if add {
                _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), s0)
            } else {
                s0
            };
            _mm512_mask_storeu_pd(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(8);
                let s1 = if unit_alpha {
                    c1[r]
                } else {
                    _mm512_fmaddsub_pd(
                        ar,
                        c1[r],
                        _mm512_mul_pd(ai, _mm512_permute_pd::<0x55>(c1[r])),
                    )
                };
                let out1 = if add {
                    _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), s1)
                } else {
                    s1
                };
                _mm512_mask_storeu_pd(dst1, mask1, out1);
            }
        }
    }
}

/// Register-blocked 2x K-unrolled `12x8` `Complex<f64>` `AVX-512F` microkernel (`24` `__m512d`
/// accumulators, 4 interleaved `Complex<f64>` values per ZMM register, pure base `avx512f`
/// using `_mm512_fmaddsub_pd` with zero sign-multiply overhead, lean tail dispatch, and fused
/// masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 24]` (12 interleaved `Complex<f64>`s).
/// - `pb` must point to at least `kc` initialized `[f64; 16]` (8 interleaved `Complex<f64>`s).
/// - `1 <= mc <= 12`, `1 <= nr <= 8`, and `c_rs_f64` is the signed row stride in `f64` elements
///   (`2 * c_rs_complex`). Every target `[0..mc, 0..2*nr]` `f64` lane must be valid for writes
///   (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x8_c64(
    pa: *const [f64; AVX512_C64_MR * 2],
    pb: *const [f64; AVX512_C64_NR * 2],
    kc: usize,
    c_ptr: *mut f64,
    c_rs_f64: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f64,
    alpha_im: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmaddsub_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_permute_pd,
        _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable interleaved complex
    // panels `pa`/`pb`, and writable destination rows `[0..mc, 0..2*nr]`.
    unsafe {
        if mc != AVX512_C64_MR || nr != AVX512_C64_NR {
            if nr <= 4 {
                if mc <= 4 {
                    avx512f_tail_c64::<4, false>(
                        pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_c64::<8, false>(
                        pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                avx512f_tail_c64::<12, false>(
                    pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 4 {
                avx512f_tail_c64::<4, true>(
                    pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 8 {
                avx512f_tail_c64::<8, true>(
                    pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
        }

        let z = _mm512_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);
        let (mut c80, mut c81) = (z, z);
        let (mut c90, mut c91) = (z, z);
        let (mut c10_0, mut c10_1) = (z, z);
        let (mut c11_0, mut c11_1) = (z, z);

        // Two consecutive `_mm512_fmaddsub_pd` operations compute exact interleaved complex FMA
        // with 2-ZMM pipelined A broadcasts (24 accum + 4 B + 2 A = 30 <= 32 ZMMs, zero spills).
        macro_rules! c64_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();

                let b0 = _mm512_loadu_pd(bp);
                let b1 = _mm512_loadu_pd(bp.add(8));
                let b0_p = _mm512_permute_pd::<0x55>(b0);
                let b1_p = _mm512_permute_pd::<0x55>(b1);

                let a0i = _mm512_set1_pd(*ap.add(1));
                let a1i = _mm512_set1_pd(*ap.add(3));
                c00 = _mm512_fmaddsub_pd(a0i, b0_p, c00);
                c01 = _mm512_fmaddsub_pd(a0i, b1_p, c01);
                let a2i = _mm512_set1_pd(*ap.add(5));
                c10 = _mm512_fmaddsub_pd(a1i, b0_p, c10);
                c11 = _mm512_fmaddsub_pd(a1i, b1_p, c11);
                let a3i = _mm512_set1_pd(*ap.add(7));
                c20 = _mm512_fmaddsub_pd(a2i, b0_p, c20);
                c21 = _mm512_fmaddsub_pd(a2i, b1_p, c21);
                let a4i = _mm512_set1_pd(*ap.add(9));
                c30 = _mm512_fmaddsub_pd(a3i, b0_p, c30);
                c31 = _mm512_fmaddsub_pd(a3i, b1_p, c31);
                let a5i = _mm512_set1_pd(*ap.add(11));
                c40 = _mm512_fmaddsub_pd(a4i, b0_p, c40);
                c41 = _mm512_fmaddsub_pd(a4i, b1_p, c41);
                let a6i = _mm512_set1_pd(*ap.add(13));
                c50 = _mm512_fmaddsub_pd(a5i, b0_p, c50);
                c51 = _mm512_fmaddsub_pd(a5i, b1_p, c51);
                let a7i = _mm512_set1_pd(*ap.add(15));
                c60 = _mm512_fmaddsub_pd(a6i, b0_p, c60);
                c61 = _mm512_fmaddsub_pd(a6i, b1_p, c61);
                let a8i = _mm512_set1_pd(*ap.add(17));
                c70 = _mm512_fmaddsub_pd(a7i, b0_p, c70);
                c71 = _mm512_fmaddsub_pd(a7i, b1_p, c71);
                let a9i = _mm512_set1_pd(*ap.add(19));
                c80 = _mm512_fmaddsub_pd(a8i, b0_p, c80);
                c81 = _mm512_fmaddsub_pd(a8i, b1_p, c81);
                let a10i = _mm512_set1_pd(*ap.add(21));
                c90 = _mm512_fmaddsub_pd(a9i, b0_p, c90);
                c91 = _mm512_fmaddsub_pd(a9i, b1_p, c91);
                let a11i = _mm512_set1_pd(*ap.add(23));
                c10_0 = _mm512_fmaddsub_pd(a10i, b0_p, c10_0);
                c10_1 = _mm512_fmaddsub_pd(a10i, b1_p, c10_1);
                let a0r = _mm512_set1_pd(*ap);
                c11_0 = _mm512_fmaddsub_pd(a11i, b0_p, c11_0);
                c11_1 = _mm512_fmaddsub_pd(a11i, b1_p, c11_1);

                let a1r = _mm512_set1_pd(*ap.add(2));
                c00 = _mm512_fmaddsub_pd(a0r, b0, c00);
                c01 = _mm512_fmaddsub_pd(a0r, b1, c01);
                let a2r = _mm512_set1_pd(*ap.add(4));
                c10 = _mm512_fmaddsub_pd(a1r, b0, c10);
                c11 = _mm512_fmaddsub_pd(a1r, b1, c11);
                let a3r = _mm512_set1_pd(*ap.add(6));
                c20 = _mm512_fmaddsub_pd(a2r, b0, c20);
                c21 = _mm512_fmaddsub_pd(a2r, b1, c21);
                let a4r = _mm512_set1_pd(*ap.add(8));
                c30 = _mm512_fmaddsub_pd(a3r, b0, c30);
                c31 = _mm512_fmaddsub_pd(a3r, b1, c31);
                let a5r = _mm512_set1_pd(*ap.add(10));
                c40 = _mm512_fmaddsub_pd(a4r, b0, c40);
                c41 = _mm512_fmaddsub_pd(a4r, b1, c41);
                let a6r = _mm512_set1_pd(*ap.add(12));
                c50 = _mm512_fmaddsub_pd(a5r, b0, c50);
                c51 = _mm512_fmaddsub_pd(a5r, b1, c51);
                let a7r = _mm512_set1_pd(*ap.add(14));
                c60 = _mm512_fmaddsub_pd(a6r, b0, c60);
                c61 = _mm512_fmaddsub_pd(a6r, b1, c61);
                let a8r = _mm512_set1_pd(*ap.add(16));
                c70 = _mm512_fmaddsub_pd(a7r, b0, c70);
                c71 = _mm512_fmaddsub_pd(a7r, b1, c71);
                let a9r = _mm512_set1_pd(*ap.add(18));
                c80 = _mm512_fmaddsub_pd(a8r, b0, c80);
                c81 = _mm512_fmaddsub_pd(a8r, b1, c81);
                let a10r = _mm512_set1_pd(*ap.add(20));
                c90 = _mm512_fmaddsub_pd(a9r, b0, c90);
                c91 = _mm512_fmaddsub_pd(a9r, b1, c91);
                let a11r = _mm512_set1_pd(*ap.add(22));
                c10_0 = _mm512_fmaddsub_pd(a10r, b0, c10_0);
                c10_1 = _mm512_fmaddsub_pd(a10r, b1, c10_1);
                c11_0 = _mm512_fmaddsub_pd(a11r, b0, c11_0);
                c11_1 = _mm512_fmaddsub_pd(a11r, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            let pa_pf = pa.add(k + 12).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(256));
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            c64_step!(k);
            c64_step!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f64).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(dst);
            _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
        }
        while k + 1 < kc {
            c64_step!(k);
            c64_step!(k + 1);
            k += 2;
        }
        if k < kc {
            c64_step!(k);
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_pd(alpha_re);
        let ai = _mm512_set1_pd(alpha_im);

        macro_rules! scale_c64 {
            ($v:expr) => {
                if unit_alpha {
                    $v
                } else {
                    _mm512_fmaddsub_pd(ar, $v, _mm512_mul_pd(ai, _mm512_permute_pd::<0x55>($v)))
                }
            };
        }

        if mc == AVX512_C64_MR && nr == AVX512_C64_NR {
            macro_rules! store_full_row {
                ($r:expr, $v0:ident, $v1:ident) => {{
                    let dst = c_ptr.offset(($r as isize) * c_rs_f64);
                    let s0 = scale_c64!($v0);
                    let s1 = scale_c64!($v1);
                    if add {
                        _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), s0));
                        _mm512_storeu_pd(
                            dst.add(8),
                            _mm512_add_pd(_mm512_loadu_pd(dst.add(8)), s1),
                        );
                    } else {
                        _mm512_storeu_pd(dst, s0);
                        _mm512_storeu_pd(dst.add(8), s1);
                    }
                }};
            }

            store_full_row!(0, c00, c01);
            store_full_row!(1, c10, c11);
            store_full_row!(2, c20, c21);
            store_full_row!(3, c30, c31);
            store_full_row!(4, c40, c41);
            store_full_row!(5, c50, c51);
            store_full_row!(6, c60, c61);
            store_full_row!(7, c70, c71);
            store_full_row!(8, c80, c81);
            store_full_row!(9, c90, c91);
            store_full_row!(10, c10_0, c10_1);
            store_full_row!(11, c11_0, c11_1);
        } else {
            let rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
                (c80, c81),
                (c90, c91),
                (c10_0, c10_1),
                (c11_0, c11_1),
            ];
            let lanes = nr * 2;
            let (mask0, mask1): (u8, u8) = if lanes <= 8 {
                (((1u16 << lanes) - 1) as u8, 0)
            } else {
                (0xFF, ((1u16 << (lanes - 8)) - 1) as u8)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs_f64);
                let s0 = scale_c64!(v0);
                let out0 = if add {
                    _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), s0)
                } else {
                    s0
                };
                _mm512_mask_storeu_pd(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(8);
                    let s1 = scale_c64!(v1);
                    let out1 = if add {
                        _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), s1)
                    } else {
                        s1
                    };
                    _mm512_mask_storeu_pd(dst1, mask1, out1);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512f_tail_c32<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f32; AVX512_C32_MR * 2],
    pb: *const [f32; AVX512_C32_NR * 2],
    kc: usize,
    c_ptr: *mut f32,
    c_rs_f32: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f32,
    alpha_im: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmaddsub_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_permute_ps,
        _mm512_set1_ps, _mm512_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 16`
    // (`nr <= 8` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_ps();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_c32 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm512_loadu_ps(bp);
                let b0_p = _mm512_permute_ps::<0xB1>(b0);
                let (b1, b1_p) = if TWO_COLS {
                    let v = _mm512_loadu_ps(bp.add(16));
                    (v, _mm512_permute_ps::<0xB1>(v))
                } else {
                    (z, z)
                };
                let mut r = 0usize;
                while r < ROWS {
                    let ai = _mm512_set1_ps(*ap.add(r * 2 + 1));
                    c0[r] = _mm512_fmaddsub_ps(ai, b0_p, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_ps(ai, b1_p, c1[r]);
                    }
                    r += 1;
                }
                let mut r = 0usize;
                while r < ROWS {
                    let ar = _mm512_set1_ps(*ap.add(r * 2));
                    c0[r] = _mm512_fmaddsub_ps(ar, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_ps(ar, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_c32!(k);
            step_tail_c32!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs_f32).cast::<i8>());
        }
        while k < kc {
            step_tail_c32!(k);
            k += 1;
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_ps(alpha_re);
        let ai = _mm512_set1_ps(alpha_im);
        let lanes = nr * 2;
        let (mask0, mask1): (u16, u16) = if lanes <= 16 {
            (((1u32 << lanes) - 1) as u16, 0)
        } else {
            (0xFFFF, ((1u32 << (lanes - 16)) - 1) as u16)
        };
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f32);
            let s0 = if unit_alpha {
                c0[r]
            } else {
                _mm512_fmaddsub_ps(
                    ar,
                    c0[r],
                    _mm512_mul_ps(ai, _mm512_permute_ps::<0xB1>(c0[r])),
                )
            };
            let out0 = if add {
                _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), s0)
            } else {
                s0
            };
            _mm512_mask_storeu_ps(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(16);
                let s1 = if unit_alpha {
                    c1[r]
                } else {
                    _mm512_fmaddsub_ps(
                        ar,
                        c1[r],
                        _mm512_mul_ps(ai, _mm512_permute_ps::<0xB1>(c1[r])),
                    )
                };
                let out1 = if add {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), s1)
                } else {
                    s1
                };
                _mm512_mask_storeu_ps(dst1, mask1, out1);
            }
        }
    }
}

/// Register-blocked 2x K-unrolled `12x16` `Complex<f32>` `AVX-512F` microkernel (`24` `__m512`
/// accumulators, 8 interleaved `Complex<f32>` values per ZMM register, pure base `avx512f`
/// using `_mm512_fmaddsub_ps` with zero sign-multiply overhead, lean tail dispatch, and fused
/// masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 24]` (12 interleaved `Complex<f32>`s).
/// - `pb` must point to at least `kc` initialized `[f32; 32]` (16 interleaved `Complex<f32>`s).
/// - `1 <= mc <= 12`, `1 <= nr <= 16`, and `c_rs_f32` is the signed row stride in `f32` elements
///   (`2 * c_rs_complex`). Every target `[0..mc, 0..2*nr]` `f32` lane must be valid for writes
///   (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x16_c32(
    pa: *const [f32; AVX512_C32_MR * 2],
    pb: *const [f32; AVX512_C32_NR * 2],
    kc: usize,
    c_ptr: *mut f32,
    c_rs_f32: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f32,
    alpha_im: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmaddsub_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_permute_ps,
        _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable interleaved complex
    // panels `pa`/`pb`, and writable destination rows `[0..mc, 0..2*nr]`.
    unsafe {
        if mc != AVX512_C32_MR || nr != AVX512_C32_NR {
            if nr <= 8 {
                if mc <= 4 {
                    avx512f_tail_c32::<4, false>(
                        pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_c32::<8, false>(
                        pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                avx512f_tail_c32::<12, false>(
                    pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 4 {
                avx512f_tail_c32::<4, true>(
                    pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 8 {
                avx512f_tail_c32::<8, true>(
                    pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
        }

        let z = _mm512_setzero_ps();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);
        let (mut c80, mut c81) = (z, z);
        let (mut c90, mut c91) = (z, z);
        let (mut c10_0, mut c10_1) = (z, z);
        let (mut c11_0, mut c11_1) = (z, z);

        macro_rules! c32_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();

                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                let b0_p = _mm512_permute_ps::<0xB1>(b0);
                let b1_p = _mm512_permute_ps::<0xB1>(b1);

                let a0i = _mm512_set1_ps(*ap.add(1));
                let a1i = _mm512_set1_ps(*ap.add(3));
                c00 = _mm512_fmaddsub_ps(a0i, b0_p, c00);
                c01 = _mm512_fmaddsub_ps(a0i, b1_p, c01);
                let a2i = _mm512_set1_ps(*ap.add(5));
                c10 = _mm512_fmaddsub_ps(a1i, b0_p, c10);
                c11 = _mm512_fmaddsub_ps(a1i, b1_p, c11);
                let a3i = _mm512_set1_ps(*ap.add(7));
                c20 = _mm512_fmaddsub_ps(a2i, b0_p, c20);
                c21 = _mm512_fmaddsub_ps(a2i, b1_p, c21);
                let a4i = _mm512_set1_ps(*ap.add(9));
                c30 = _mm512_fmaddsub_ps(a3i, b0_p, c30);
                c31 = _mm512_fmaddsub_ps(a3i, b1_p, c31);
                let a5i = _mm512_set1_ps(*ap.add(11));
                c40 = _mm512_fmaddsub_ps(a4i, b0_p, c40);
                c41 = _mm512_fmaddsub_ps(a4i, b1_p, c41);
                let a6i = _mm512_set1_ps(*ap.add(13));
                c50 = _mm512_fmaddsub_ps(a5i, b0_p, c50);
                c51 = _mm512_fmaddsub_ps(a5i, b1_p, c51);
                let a7i = _mm512_set1_ps(*ap.add(15));
                c60 = _mm512_fmaddsub_ps(a6i, b0_p, c60);
                c61 = _mm512_fmaddsub_ps(a6i, b1_p, c61);
                let a8i = _mm512_set1_ps(*ap.add(17));
                c70 = _mm512_fmaddsub_ps(a7i, b0_p, c70);
                c71 = _mm512_fmaddsub_ps(a7i, b1_p, c71);
                let a9i = _mm512_set1_ps(*ap.add(19));
                c80 = _mm512_fmaddsub_ps(a8i, b0_p, c80);
                c81 = _mm512_fmaddsub_ps(a8i, b1_p, c81);
                let a10i = _mm512_set1_ps(*ap.add(21));
                c90 = _mm512_fmaddsub_ps(a9i, b0_p, c90);
                c91 = _mm512_fmaddsub_ps(a9i, b1_p, c91);
                let a11i = _mm512_set1_ps(*ap.add(23));
                c10_0 = _mm512_fmaddsub_ps(a10i, b0_p, c10_0);
                c10_1 = _mm512_fmaddsub_ps(a10i, b1_p, c10_1);
                let a0r = _mm512_set1_ps(*ap);
                c11_0 = _mm512_fmaddsub_ps(a11i, b0_p, c11_0);
                c11_1 = _mm512_fmaddsub_ps(a11i, b1_p, c11_1);

                let a1r = _mm512_set1_ps(*ap.add(2));
                c00 = _mm512_fmaddsub_ps(a0r, b0, c00);
                c01 = _mm512_fmaddsub_ps(a0r, b1, c01);
                let a2r = _mm512_set1_ps(*ap.add(4));
                c10 = _mm512_fmaddsub_ps(a1r, b0, c10);
                c11 = _mm512_fmaddsub_ps(a1r, b1, c11);
                let a3r = _mm512_set1_ps(*ap.add(6));
                c20 = _mm512_fmaddsub_ps(a2r, b0, c20);
                c21 = _mm512_fmaddsub_ps(a2r, b1, c21);
                let a4r = _mm512_set1_ps(*ap.add(8));
                c30 = _mm512_fmaddsub_ps(a3r, b0, c30);
                c31 = _mm512_fmaddsub_ps(a3r, b1, c31);
                let a5r = _mm512_set1_ps(*ap.add(10));
                c40 = _mm512_fmaddsub_ps(a4r, b0, c40);
                c41 = _mm512_fmaddsub_ps(a4r, b1, c41);
                let a6r = _mm512_set1_ps(*ap.add(12));
                c50 = _mm512_fmaddsub_ps(a5r, b0, c50);
                c51 = _mm512_fmaddsub_ps(a5r, b1, c51);
                let a7r = _mm512_set1_ps(*ap.add(14));
                c60 = _mm512_fmaddsub_ps(a6r, b0, c60);
                c61 = _mm512_fmaddsub_ps(a6r, b1, c61);
                let a8r = _mm512_set1_ps(*ap.add(16));
                c70 = _mm512_fmaddsub_ps(a7r, b0, c70);
                c71 = _mm512_fmaddsub_ps(a7r, b1, c71);
                let a9r = _mm512_set1_ps(*ap.add(18));
                c80 = _mm512_fmaddsub_ps(a8r, b0, c80);
                c81 = _mm512_fmaddsub_ps(a8r, b1, c81);
                let a10r = _mm512_set1_ps(*ap.add(20));
                c90 = _mm512_fmaddsub_ps(a9r, b0, c90);
                c91 = _mm512_fmaddsub_ps(a9r, b1, c91);
                let a11r = _mm512_set1_ps(*ap.add(22));
                c10_0 = _mm512_fmaddsub_ps(a10r, b0, c10_0);
                c10_1 = _mm512_fmaddsub_ps(a10r, b1, c10_1);
                c11_0 = _mm512_fmaddsub_ps(a11r, b0, c11_0);
                c11_1 = _mm512_fmaddsub_ps(a11r, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            let pa_pf = pa.add(k + 12).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            c32_step!(k);
            c32_step!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f32).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(dst);
            _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
        }
        while k + 1 < kc {
            c32_step!(k);
            c32_step!(k + 1);
            k += 2;
        }
        if k < kc {
            c32_step!(k);
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_ps(alpha_re);
        let ai = _mm512_set1_ps(alpha_im);

        macro_rules! scale_c32 {
            ($v:expr) => {
                if unit_alpha {
                    $v
                } else {
                    _mm512_fmaddsub_ps(ar, $v, _mm512_mul_ps(ai, _mm512_permute_ps::<0xB1>($v)))
                }
            };
        }

        if mc == AVX512_C32_MR && nr == AVX512_C32_NR {
            macro_rules! store_full_row {
                ($r:expr, $v0:ident, $v1:ident) => {{
                    let dst = c_ptr.offset(($r as isize) * c_rs_f32);
                    let s0 = scale_c32!($v0);
                    let s1 = scale_c32!($v1);
                    if add {
                        _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), s0));
                        _mm512_storeu_ps(
                            dst.add(16),
                            _mm512_add_ps(_mm512_loadu_ps(dst.add(16)), s1),
                        );
                    } else {
                        _mm512_storeu_ps(dst, s0);
                        _mm512_storeu_ps(dst.add(16), s1);
                    }
                }};
            }

            store_full_row!(0, c00, c01);
            store_full_row!(1, c10, c11);
            store_full_row!(2, c20, c21);
            store_full_row!(3, c30, c31);
            store_full_row!(4, c40, c41);
            store_full_row!(5, c50, c51);
            store_full_row!(6, c60, c61);
            store_full_row!(7, c70, c71);
            store_full_row!(8, c80, c81);
            store_full_row!(9, c90, c91);
            store_full_row!(10, c10_0, c10_1);
            store_full_row!(11, c11_0, c11_1);
        } else {
            let rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
                (c80, c81),
                (c90, c91),
                (c10_0, c10_1),
                (c11_0, c11_1),
            ];
            let lanes = nr * 2;
            let (mask0, mask1): (u16, u16) = if lanes <= 16 {
                (((1u32 << lanes) - 1) as u16, 0)
            } else {
                (0xFFFF, ((1u32 << (lanes - 16)) - 1) as u16)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs_f32);
                let s0 = scale_c32!(v0);
                let out0 = if add {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), s0)
                } else {
                    s0
                };
                _mm512_mask_storeu_ps(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(16);
                    let s1 = scale_c32!(v1);
                    let out1 = if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), s1)
                    } else {
                        s1
                    };
                    _mm512_mask_storeu_ps(dst1, mask1, out1);
                }
            }
        }
    }
}
