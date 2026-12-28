//! `x86_64` `AVX-512F` (with `AVX-512VL` narrow-tail fast paths) real (`f64`, `f32`) packed microkernels.

use super::{AVX512_F32_MR, AVX512_F32_NR, AVX512_F64_MR, AVX512_F64_NR, has_avx512vl};

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512f_tail_f64<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f64; AVX512_F64_MR],
    pb: *const [f64; AVX512_F64_NR],
    kc: usize,
    c_ptr: *mut f64,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
        _mm512_setzero_pd,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 16`
    // (`nr <= 8` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_pd();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_f64 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm512_loadu_pd(bp);
                let b1 = if TWO_COLS {
                    _mm512_loadu_pd(bp.add(8))
                } else {
                    z
                };
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm512_set1_pd(*ap.add(r));
                    c0[r] = _mm512_fmadd_pd(a, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmadd_pd(a, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_f64!(k);
            step_tail_f64!(k + 1);
            step_tail_f64!(k + 2);
            step_tail_f64!(k + 3);
            k += 4;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs).cast::<i8>());
        }
        while k + 1 < kc {
            step_tail_f64!(k);
            step_tail_f64!(k + 1);
            k += 2;
        }
        if k < kc {
            step_tail_f64!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_pd(alpha);
        let (mask0, mask1): (u8, u8) = if nr <= 8 {
            (((1u16 << nr) - 1) as u8, 0)
        } else {
            (0xFF, ((1u16 << (nr - 8)) - 1) as u8)
        };

        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), c0[r])
                } else {
                    c0[r]
                }
            } else if add {
                _mm512_fmadd_pd(va, c0[r], _mm512_maskz_loadu_pd(mask0, dst))
            } else {
                _mm512_mul_pd(va, c0[r])
            };
            _mm512_mask_storeu_pd(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(8);
                let out1 = if unit_alpha {
                    if add {
                        _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), c1[r])
                    } else {
                        c1[r]
                    }
                } else if add {
                    _mm512_fmadd_pd(va, c1[r], _mm512_maskz_loadu_pd(mask1, dst1))
                } else {
                    _mm512_mul_pd(va, c1[r])
                };
                _mm512_mask_storeu_pd(dst1, mask1, out1);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512vl_tail_f64_y<const ROWS: usize>(
    pa: *const [f64; AVX512_F64_MR],
    pb: *const [f64; AVX512_F64_NR],
    kc: usize,
    c_ptr: *mut f64,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd,
        _mm256_mask_storeu_pd, _mm256_maskz_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_setzero_pd,
    };

    // SAFETY: Caller guarantees `avx512f + avx512vl`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 4`,
    // `kc` readable panels `pa`/`pb`, and writable `c_ptr[0..mc, 0..nr]`.
    unsafe {
        let z = _mm256_setzero_pd();
        let mut c0 = [z; ROWS];

        macro_rules! step_y {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm256_loadu_pd(bp);
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm256_set1_pd(*ap.add(r));
                    c0[r] = _mm256_fmadd_pd(a, b0, c0[r]);
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_y!(k);
            step_y!(k + 1);
            step_y!(k + 2);
            step_y!(k + 3);
            k += 4;
        }
        while k + 1 < kc {
            step_y!(k);
            step_y!(k + 1);
            k += 2;
        }
        if k < kc {
            step_y!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm256_set1_pd(alpha);
        let mask0: u8 = ((1u16 << nr) - 1) as u8;
        for (r, &cv) in c0.iter().enumerate().take(mc) {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm256_add_pd(_mm256_maskz_loadu_pd(mask0, dst), cv)
                } else {
                    cv
                }
            } else if add {
                _mm256_fmadd_pd(va, cv, _mm256_maskz_loadu_pd(mask0, dst))
            } else {
                _mm256_mul_pd(va, cv)
            };
            _mm256_mask_storeu_pd(dst, mask0, out0);
        }
    }
}

/// Register-blocked 4x K-unrolled `12x16` `f64` `AVX-512F` microkernel (`24` `__m512d`
/// accumulators out of 32 ZMM registers, pipelined A-broadcasts, zero register spills,
/// lean tail dispatch for edge panels, and fused masked epilogue).
///
/// Writes directly into a unit-column-stride destination `c_ptr` with signed row stride `c_rs`
/// (in `f64` elements) for `0..mc` rows and `0..nr` columns, applying `alpha` and `add`.
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 12]` rows.
/// - `pb` must point to at least `kc` initialized `[f64; 16]` rows.
/// - `1 <= mc <= 12`, `1 <= nr <= 16`, and for every `0 <= r < mc`, the contiguous slice
///   `c_ptr.offset(r as isize * c_rs)..c_ptr.offset(r as isize * c_rs + nr as isize)` must be
///   valid for writes (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x16_f64(
    pa: *const [f64; AVX512_F64_MR],
    pb: *const [f64; AVX512_F64_NR],
    kc: usize,
    c_ptr: *mut f64,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
        _mm512_setzero_pd, _mm512_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable panels `pa`/`pb`, and
    // valid writable unit-column-stride destination rows `[0..mc, 0..nr]`.
    unsafe {
        if mc != AVX512_F64_MR || nr != AVX512_F64_NR {
            if nr <= 4 && has_avx512vl() {
                if mc == 1 {
                    avx512vl_tail_f64_y::<1>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512vl_tail_f64_y::<2>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512vl_tail_f64_y::<4>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512vl_tail_f64_y::<8>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512vl_tail_f64_y::<12>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if nr <= 8 {
                if mc == 1 {
                    avx512f_tail_f64::<1, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512f_tail_f64::<2, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512f_tail_f64::<4, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_f64::<8, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512f_tail_f64::<12, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 1 {
                avx512f_tail_f64::<1, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 2 {
                avx512f_tail_f64::<2, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 4 {
                avx512f_tail_f64::<4, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 8 {
                avx512f_tail_f64::<8, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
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

        // 3-ZMM sliding broadcast pipeline keeps 24 accum + 2 B + 3 A = 29 <= 32 ZMMs (0 spills)
        // while hiding `vbroadcastsd` load latency even under generic non-native LLVM scheduling.
        macro_rules! f64_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm512_loadu_pd(bp);
                let b1 = _mm512_loadu_pd(bp.add(8));

                let a0 = _mm512_set1_pd(*ap);
                let a1 = _mm512_set1_pd(*ap.add(1));
                let a2 = _mm512_set1_pd(*ap.add(2));
                c00 = _mm512_fmadd_pd(a0, b0, c00);
                c01 = _mm512_fmadd_pd(a0, b1, c01);
                let a3 = _mm512_set1_pd(*ap.add(3));
                c10 = _mm512_fmadd_pd(a1, b0, c10);
                c11 = _mm512_fmadd_pd(a1, b1, c11);
                let a4 = _mm512_set1_pd(*ap.add(4));
                c20 = _mm512_fmadd_pd(a2, b0, c20);
                c21 = _mm512_fmadd_pd(a2, b1, c21);
                let a5 = _mm512_set1_pd(*ap.add(5));
                c30 = _mm512_fmadd_pd(a3, b0, c30);
                c31 = _mm512_fmadd_pd(a3, b1, c31);
                let a6 = _mm512_set1_pd(*ap.add(6));
                c40 = _mm512_fmadd_pd(a4, b0, c40);
                c41 = _mm512_fmadd_pd(a4, b1, c41);
                let a7 = _mm512_set1_pd(*ap.add(7));
                c50 = _mm512_fmadd_pd(a5, b0, c50);
                c51 = _mm512_fmadd_pd(a5, b1, c51);
                let a8 = _mm512_set1_pd(*ap.add(8));
                c60 = _mm512_fmadd_pd(a6, b0, c60);
                c61 = _mm512_fmadd_pd(a6, b1, c61);
                let a9 = _mm512_set1_pd(*ap.add(9));
                c70 = _mm512_fmadd_pd(a7, b0, c70);
                c71 = _mm512_fmadd_pd(a7, b1, c71);
                let a10 = _mm512_set1_pd(*ap.add(10));
                c80 = _mm512_fmadd_pd(a8, b0, c80);
                c81 = _mm512_fmadd_pd(a8, b1, c81);
                let a11 = _mm512_set1_pd(*ap.add(11));
                c90 = _mm512_fmadd_pd(a9, b0, c90);
                c91 = _mm512_fmadd_pd(a9, b1, c91);
                c10_0 = _mm512_fmadd_pd(a10, b0, c10_0);
                c10_1 = _mm512_fmadd_pd(a10, b1, c10_1);
                c11_0 = _mm512_fmadd_pd(a11, b0, c11_0);
                c11_1 = _mm512_fmadd_pd(a11, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(16);
        while k + 3 < kc_pref {
            let pa_pf = pa.add(k + 16).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(256));
            f64_step!(k);
            f64_step!(k + 1);
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 16).cast::<i8>());
            f64_step!(k + 2);
            f64_step!(k + 3);
            k += 4;
        }
        // Warm C rows into L1d ~16 K-steps (~192 cycles) before epilogue stores/updates.
        // Guard against 4K-page/L1d-set aliasing (power-of-2 strides like 512/1024/2048):
        // prefetching all 12 rows into L1d evicts all 12 ways of a 48 KiB L1d set while `pb` is
        // still hot, so use L2-targeted T1 prefetch for 4K-aligned strides.
        if (c_rs.unsigned_abs() & 511) != 0 {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(dst);
                _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
            }
        } else {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst);
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst.add(64));
            }
        }
        while k + 3 < kc {
            f64_step!(k);
            f64_step!(k + 1);
            f64_step!(k + 2);
            f64_step!(k + 3);
            k += 4;
        }
        while k < kc {
            f64_step!(k);
            k += 1;
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_pd(alpha);

        if mc == AVX512_F64_MR && nr == AVX512_F64_NR {
            macro_rules! store_all_full {
                ($body:ident) => {{
                    $body!(0, c00, c01);
                    $body!(1, c10, c11);
                    $body!(2, c20, c21);
                    $body!(3, c30, c31);
                    $body!(4, c40, c41);
                    $body!(5, c50, c51);
                    $body!(6, c60, c61);
                    $body!(7, c70, c71);
                    $body!(8, c80, c81);
                    $body!(9, c90, c91);
                    $body!(10, c10_0, c10_1);
                    $body!(11, c11_0, c11_1);
                }};
            }
            if unit_alpha {
                if add {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), $v0));
                            _mm512_storeu_pd(
                                dst.add(8),
                                _mm512_add_pd(_mm512_loadu_pd(dst.add(8)), $v1),
                            );
                        }};
                    }
                    store_all_full!(st);
                } else {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_pd(dst, $v0);
                            _mm512_storeu_pd(dst.add(8), $v1);
                        }};
                    }
                    store_all_full!(st);
                }
            } else if add {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_pd(dst, _mm512_fmadd_pd(va, $v0, _mm512_loadu_pd(dst)));
                        _mm512_storeu_pd(
                            dst.add(8),
                            _mm512_fmadd_pd(va, $v1, _mm512_loadu_pd(dst.add(8))),
                        );
                    }};
                }
                store_all_full!(st);
            } else {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_pd(dst, _mm512_mul_pd(va, $v0));
                        _mm512_storeu_pd(dst.add(8), _mm512_mul_pd(va, $v1));
                    }};
                }
                store_all_full!(st);
            }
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
            let (mask0, mask1): (u8, u8) = if nr <= 8 {
                (((1u16 << nr) - 1) as u8, 0)
            } else {
                (0xFF, ((1u16 << (nr - 8)) - 1) as u8)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let out0 = if unit_alpha {
                    if add {
                        _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), v0)
                    } else {
                        v0
                    }
                } else if add {
                    _mm512_fmadd_pd(va, v0, _mm512_maskz_loadu_pd(mask0, dst))
                } else {
                    _mm512_mul_pd(va, v0)
                };
                _mm512_mask_storeu_pd(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(8);
                    let out1 = if unit_alpha {
                        if add {
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), v1)
                        } else {
                            v1
                        }
                    } else if add {
                        _mm512_fmadd_pd(va, v1, _mm512_maskz_loadu_pd(mask1, dst1))
                    } else {
                        _mm512_mul_pd(va, v1)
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
unsafe fn avx512f_tail_f32<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f32; AVX512_F32_MR],
    pb: *const [f32; AVX512_F32_NR],
    kc: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 32`
    // (`nr <= 16` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_ps();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_f32 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm512_loadu_ps(bp);
                let b1 = if TWO_COLS {
                    _mm512_loadu_ps(bp.add(16))
                } else {
                    z
                };
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm512_set1_ps(*ap.add(r));
                    c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_f32!(k);
            step_tail_f32!(k + 1);
            step_tail_f32!(k + 2);
            step_tail_f32!(k + 3);
            k += 4;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs).cast::<i8>());
        }
        while k + 1 < kc {
            step_tail_f32!(k);
            step_tail_f32!(k + 1);
            k += 2;
        }
        if k < kc {
            step_tail_f32!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_ps(alpha);
        let (mask0, mask1): (u16, u16) = if nr <= 16 {
            (((1u32 << nr) - 1) as u16, 0)
        } else {
            (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
        };

        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), c0[r])
                } else {
                    c0[r]
                }
            } else if add {
                _mm512_fmadd_ps(va, c0[r], _mm512_maskz_loadu_ps(mask0, dst))
            } else {
                _mm512_mul_ps(va, c0[r])
            };
            _mm512_mask_storeu_ps(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(16);
                let out1 = if unit_alpha {
                    if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), c1[r])
                    } else {
                        c1[r]
                    }
                } else if add {
                    _mm512_fmadd_ps(va, c1[r], _mm512_maskz_loadu_ps(mask1, dst1))
                } else {
                    _mm512_mul_ps(va, c1[r])
                };
                _mm512_mask_storeu_ps(dst1, mask1, out1);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512vl_tail_f32_y<const ROWS: usize>(
    pa: *const [f32; AVX512_F32_MR],
    pb: *const [f32; AVX512_F32_NR],
    kc: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_mask_storeu_ps, _mm256_maskz_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f + avx512vl`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 8`,
    // `kc` readable panels `pa`/`pb`, and writable `c_ptr[0..mc, 0..nr]`.
    unsafe {
        let z = _mm256_setzero_ps();
        let mut c0 = [z; ROWS];

        macro_rules! step_y {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm256_loadu_ps(bp);
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm256_set1_ps(*ap.add(r));
                    c0[r] = _mm256_fmadd_ps(a, b0, c0[r]);
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_y!(k);
            step_y!(k + 1);
            step_y!(k + 2);
            step_y!(k + 3);
            k += 4;
        }
        while k + 1 < kc {
            step_y!(k);
            step_y!(k + 1);
            k += 2;
        }
        if k < kc {
            step_y!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm256_set1_ps(alpha);
        let mask0: u8 = ((1u16 << nr) - 1) as u8;
        for (r, &cv) in c0.iter().enumerate().take(mc) {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm256_add_ps(_mm256_maskz_loadu_ps(mask0, dst), cv)
                } else {
                    cv
                }
            } else if add {
                _mm256_fmadd_ps(va, cv, _mm256_maskz_loadu_ps(mask0, dst))
            } else {
                _mm256_mul_ps(va, cv)
            };
            _mm256_mask_storeu_ps(dst, mask0, out0);
        }
    }
}

/// Register-blocked 4x K-unrolled `12x32` `f32` `AVX-512F` microkernel (`24` `__m512`
/// accumulators out of 32 ZMM registers, pipelined A-broadcasts, zero register spills,
/// lean tail dispatch for edge panels, and fused masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 12]` rows.
/// - `pb` must point to at least `kc` initialized `[f32; 32]` rows.
/// - `1 <= mc <= 12`, `1 <= nr <= 32`, and for every `0 <= r < mc`, the contiguous slice
///   `c_ptr.offset(r as isize * c_rs)..c_ptr.offset(r as isize * c_rs + nr as isize)` must be
///   valid for writes (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x32_f32(
    pa: *const [f32; AVX512_F32_MR],
    pb: *const [f32; AVX512_F32_NR],
    kc: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable panels `pa`/`pb`, and
    // valid writable unit-column-stride destination rows `[0..mc, 0..nr]`.
    unsafe {
        if mc != AVX512_F32_MR || nr != AVX512_F32_NR {
            if nr <= 8 && has_avx512vl() {
                if mc == 1 {
                    avx512vl_tail_f32_y::<1>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512vl_tail_f32_y::<2>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512vl_tail_f32_y::<4>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512vl_tail_f32_y::<8>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512vl_tail_f32_y::<12>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if nr <= 16 {
                if mc == 1 {
                    avx512f_tail_f32::<1, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512f_tail_f32::<2, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512f_tail_f32::<4, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_f32::<8, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512f_tail_f32::<12, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 1 {
                avx512f_tail_f32::<1, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 2 {
                avx512f_tail_f32::<2, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 4 {
                avx512f_tail_f32::<4, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 8 {
                avx512f_tail_f32::<8, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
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

        macro_rules! f32_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));

                let a0 = _mm512_set1_ps(*ap);
                let a1 = _mm512_set1_ps(*ap.add(1));
                let a2 = _mm512_set1_ps(*ap.add(2));
                c00 = _mm512_fmadd_ps(a0, b0, c00);
                c01 = _mm512_fmadd_ps(a0, b1, c01);
                let a3 = _mm512_set1_ps(*ap.add(3));
                c10 = _mm512_fmadd_ps(a1, b0, c10);
                c11 = _mm512_fmadd_ps(a1, b1, c11);
                let a4 = _mm512_set1_ps(*ap.add(4));
                c20 = _mm512_fmadd_ps(a2, b0, c20);
                c21 = _mm512_fmadd_ps(a2, b1, c21);
                let a5 = _mm512_set1_ps(*ap.add(5));
                c30 = _mm512_fmadd_ps(a3, b0, c30);
                c31 = _mm512_fmadd_ps(a3, b1, c31);
                let a6 = _mm512_set1_ps(*ap.add(6));
                c40 = _mm512_fmadd_ps(a4, b0, c40);
                c41 = _mm512_fmadd_ps(a4, b1, c41);
                let a7 = _mm512_set1_ps(*ap.add(7));
                c50 = _mm512_fmadd_ps(a5, b0, c50);
                c51 = _mm512_fmadd_ps(a5, b1, c51);
                let a8 = _mm512_set1_ps(*ap.add(8));
                c60 = _mm512_fmadd_ps(a6, b0, c60);
                c61 = _mm512_fmadd_ps(a6, b1, c61);
                let a9 = _mm512_set1_ps(*ap.add(9));
                c70 = _mm512_fmadd_ps(a7, b0, c70);
                c71 = _mm512_fmadd_ps(a7, b1, c71);
                let a10 = _mm512_set1_ps(*ap.add(10));
                c80 = _mm512_fmadd_ps(a8, b0, c80);
                c81 = _mm512_fmadd_ps(a8, b1, c81);
                let a11 = _mm512_set1_ps(*ap.add(11));
                c90 = _mm512_fmadd_ps(a9, b0, c90);
                c91 = _mm512_fmadd_ps(a9, b1, c91);
                c10_0 = _mm512_fmadd_ps(a10, b0, c10_0);
                c10_1 = _mm512_fmadd_ps(a10, b1, c10_1);
                c11_0 = _mm512_fmadd_ps(a11, b0, c11_0);
                c11_1 = _mm512_fmadd_ps(a11, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(16);
        while k + 3 < kc_pref {
            let pa_pf = pa.add(k + 16).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(64));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            f32_step!(k);
            f32_step!(k + 1);
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 16).cast::<i8>());
            f32_step!(k + 2);
            f32_step!(k + 3);
            k += 4;
        }
        if (c_rs.unsigned_abs() & 1023) != 0 {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(dst);
                _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
            }
        } else {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst);
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst.add(64));
            }
        }
        while k + 3 < kc {
            f32_step!(k);
            f32_step!(k + 1);
            f32_step!(k + 2);
            f32_step!(k + 3);
            k += 4;
        }
        while k < kc {
            f32_step!(k);
            k += 1;
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_ps(alpha);

        if mc == AVX512_F32_MR && nr == AVX512_F32_NR {
            macro_rules! store_all_full {
                ($body:ident) => {{
                    $body!(0, c00, c01);
                    $body!(1, c10, c11);
                    $body!(2, c20, c21);
                    $body!(3, c30, c31);
                    $body!(4, c40, c41);
                    $body!(5, c50, c51);
                    $body!(6, c60, c61);
                    $body!(7, c70, c71);
                    $body!(8, c80, c81);
                    $body!(9, c90, c91);
                    $body!(10, c10_0, c10_1);
                    $body!(11, c11_0, c11_1);
                }};
            }
            if unit_alpha {
                if add {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), $v0));
                            _mm512_storeu_ps(
                                dst.add(16),
                                _mm512_add_ps(_mm512_loadu_ps(dst.add(16)), $v1),
                            );
                        }};
                    }
                    store_all_full!(st);
                } else {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_ps(dst, $v0);
                            _mm512_storeu_ps(dst.add(16), $v1);
                        }};
                    }
                    store_all_full!(st);
                }
            } else if add {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_ps(dst, _mm512_fmadd_ps(va, $v0, _mm512_loadu_ps(dst)));
                        _mm512_storeu_ps(
                            dst.add(16),
                            _mm512_fmadd_ps(va, $v1, _mm512_loadu_ps(dst.add(16))),
                        );
                    }};
                }
                store_all_full!(st);
            } else {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_ps(dst, _mm512_mul_ps(va, $v0));
                        _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(va, $v1));
                    }};
                }
                store_all_full!(st);
            }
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
            let (mask0, mask1): (u16, u16) = if nr <= 16 {
                (((1u32 << nr) - 1) as u16, 0)
            } else {
                (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let out0 = if unit_alpha {
                    if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), v0)
                    } else {
                        v0
                    }
                } else if add {
                    _mm512_fmadd_ps(va, v0, _mm512_maskz_loadu_ps(mask0, dst))
                } else {
                    _mm512_mul_ps(va, v0)
                };
                _mm512_mask_storeu_ps(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(16);
                    let out1 = if unit_alpha {
                        if add {
                            _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), v1)
                        } else {
                            v1
                        }
                    } else if add {
                        _mm512_fmadd_ps(va, v1, _mm512_maskz_loadu_ps(mask1, dst1))
                    } else {
                        _mm512_mul_ps(va, v1)
                    };
                    _mm512_mask_storeu_ps(dst1, mask1, out1);
                }
            }
        }
    }
}
