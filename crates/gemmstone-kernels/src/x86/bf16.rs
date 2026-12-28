//! Native Zen 5 `AVX-512 BF16` (`vdpbf16ps`) hardware `BF16 -> FP32` GEMM.

use super::{AVX512_BF16_MR, AVX512_BF16_NR, has_avx512_bf16, transpose_16x16_f32_avx512};

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[repr(C, align(64))]
struct AlignedBuf<T, const N: usize>([core::mem::MaybeUninit<T>; N]);

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512bf16_tail_f32<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [u32; AVX512_BF16_MR],
    pb: *const [u32; AVX512_BF16_NR],
    kc2: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        __m512bh, _MM_HINT_T0, _mm_prefetch, _mm256_add_ps, _mm256_fmadd_ps, _mm256_mask_storeu_ps,
        _mm256_maskz_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm512_add_ps,
        _mm512_castps512_ps256, _mm512_dpbf16_ps, _mm512_fmadd_ps, _mm512_loadu_si512,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f + avx512bw + avx512vl + avx512bf16`, `1 <= mc <= ROWS <= 12`,
    // `1 <= nr <= 32` (`nr <= 16` when `!TWO_COLS`), `kc2` readable VNNI-2 panels, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_ps();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_bf16_tail {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<i32>();
                let bp = pb.add($idx).cast::<core::arch::x86_64::__m512i>();
                let b0: __m512bh = core::mem::transmute::<core::arch::x86_64::__m512i, __m512bh>(
                    _mm512_loadu_si512(bp),
                );
                let b1: __m512bh = if TWO_COLS {
                    core::mem::transmute::<core::arch::x86_64::__m512i, __m512bh>(
                        _mm512_loadu_si512(bp.add(1)),
                    )
                } else {
                    b0
                };
                let mut r = 0usize;
                while r < ROWS {
                    let a: __m512bh = core::mem::transmute::<core::arch::x86_64::__m512i, __m512bh>(
                        _mm512_set1_epi32(*ap.add(r)),
                    );
                    c0[r] = _mm512_dpbf16_ps(c0[r], a, b0);
                    if TWO_COLS {
                        c1[r] = _mm512_dpbf16_ps(c1[r], a, b1);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc2.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_bf16_tail!(k);
            step_bf16_tail!(k + 1);
            step_bf16_tail!(k + 2);
            step_bf16_tail!(k + 3);
            k += 4;
        }
        while k + 1 < kc2 {
            step_bf16_tail!(k);
            step_bf16_tail!(k + 1);
            k += 2;
        }
        if k < kc2 {
            step_bf16_tail!(k);
        }

        let unit_alpha = alpha == 1.0;
        if !TWO_COLS && nr <= 8 {
            // AVX-512VL 256-bit k-masked store avoids 512-bit split-cacheline overhead on narrow tails.
            let va256 = _mm256_set1_ps(alpha);
            let mask8 = ((1u16 << nr) - 1) as u8;
            for (r, &cv) in c0.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let v0 = _mm512_castps512_ps256(cv);
                let out0 = if unit_alpha {
                    if add {
                        _mm256_add_ps(_mm256_maskz_loadu_ps(mask8, dst), v0)
                    } else {
                        v0
                    }
                } else if add {
                    _mm256_fmadd_ps(va256, v0, _mm256_maskz_loadu_ps(mask8, dst))
                } else {
                    _mm256_mul_ps(va256, v0)
                };
                _mm256_mask_storeu_ps(dst, mask8, out0);
            }
            return;
        }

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

/// Register-blocked 4x K-pair-unrolled (`8` BF16 K-steps/iter) `12x32` `AVX-512 BF16`
/// (`vdpbf16ps`) microkernel (`24` `__m512` `f32` accumulators out of 32 ZMM registers,
/// 3-ZMM sliding A-broadcast pipeline, `0` register spills, lean `ROWS = 1, 2, 4, 8, 12`
/// tail dispatch with `AVX-512VL` `k`-masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f`, `avx512bw`, `avx512vl`, and `avx512bf16`.
/// - `pa` must point to at least `kc2` initialized `[u32; 12]` VNNI-2 BF16 pairs.
/// - `pb` must point to at least `kc2` initialized `[u32; 32]` VNNI-2 BF16 pairs.
/// - `1 <= mc <= 12`, `1 <= nr <= 32`, and `[0..mc, 0..nr]` at `(c_ptr, c_rs, 1)` must be writable
///   (and readable when `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512bf16_12x32_f32(
    pa: *const [u32; AVX512_BF16_MR],
    pb: *const [u32; AVX512_BF16_NR],
    kc2: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        __m512bh, __m512i, _MM_HINT_T0, _MM_HINT_T1, _mm_prefetch, _mm512_add_ps, _mm512_dpbf16_ps,
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_loadu_si512, _mm512_mask_storeu_ps,
        _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512bf16` CPU availability, `kc2` readable VNNI-2 panels
    // `pa`/`pb`, and writable destination rows `[0..mc, 0..nr]`.
    unsafe {
        if mc != AVX512_BF16_MR || nr != AVX512_BF16_NR {
            if nr <= 16 {
                if mc == 1 {
                    avx512bf16_tail_f32::<1, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512bf16_tail_f32::<2, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512bf16_tail_f32::<4, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512bf16_tail_f32::<8, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512bf16_tail_f32::<12, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 1 {
                avx512bf16_tail_f32::<1, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 2 {
                avx512bf16_tail_f32::<2, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 4 {
                avx512bf16_tail_f32::<4, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 8 {
                avx512bf16_tail_f32::<8, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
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

        // 24 ZMM accumulators + 2 B vectors + 3 sliding A-pair broadcasts = 29 <= 32 ZMMs (0 spills!).
        macro_rules! bf16_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<i32>();
                let bp = pb.add($idx).cast::<__m512i>();
                let b0 = core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(bp));
                let b1 = core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(bp.add(1)));

                let a0 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap));
                let a1 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(1)));
                let a2 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(2)));
                c00 = _mm512_dpbf16_ps(c00, a0, b0);
                c01 = _mm512_dpbf16_ps(c01, a0, b1);
                let a3 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(3)));
                c10 = _mm512_dpbf16_ps(c10, a1, b0);
                c11 = _mm512_dpbf16_ps(c11, a1, b1);
                let a4 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(4)));
                c20 = _mm512_dpbf16_ps(c20, a2, b0);
                c21 = _mm512_dpbf16_ps(c21, a2, b1);
                let a5 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(5)));
                c30 = _mm512_dpbf16_ps(c30, a3, b0);
                c31 = _mm512_dpbf16_ps(c31, a3, b1);
                let a6 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(6)));
                c40 = _mm512_dpbf16_ps(c40, a4, b0);
                c41 = _mm512_dpbf16_ps(c41, a4, b1);
                let a7 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(7)));
                c50 = _mm512_dpbf16_ps(c50, a5, b0);
                c51 = _mm512_dpbf16_ps(c51, a5, b1);
                let a8 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(8)));
                c60 = _mm512_dpbf16_ps(c60, a6, b0);
                c61 = _mm512_dpbf16_ps(c61, a6, b1);
                let a9 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(9)));
                c70 = _mm512_dpbf16_ps(c70, a7, b0);
                c71 = _mm512_dpbf16_ps(c71, a7, b1);
                let a10 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(10)));
                c80 = _mm512_dpbf16_ps(c80, a8, b0);
                c81 = _mm512_dpbf16_ps(c81, a8, b1);
                let a11 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(11)));
                c90 = _mm512_dpbf16_ps(c90, a9, b0);
                c91 = _mm512_dpbf16_ps(c91, a9, b1);
                c10_0 = _mm512_dpbf16_ps(c10_0, a10, b0);
                c10_1 = _mm512_dpbf16_ps(c10_1, a10, b1);
                c11_0 = _mm512_dpbf16_ps(c11_0, a11, b0);
                c11_1 = _mm512_dpbf16_ps(c11_1, a11, b1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc2.saturating_sub(16);
        while k + 3 < kc_pref {
            let pa_pf = pa.add(k + 16).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(64));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            bf16_step!(k);
            bf16_step!(k + 1);
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 16).cast::<i8>());
            bf16_step!(k + 2);
            bf16_step!(k + 3);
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
                _mm_prefetch::<_MM_HINT_T1>(dst);
                _mm_prefetch::<_MM_HINT_T1>(dst.add(64));
            }
        }
        while k + 3 < kc2 {
            bf16_step!(k);
            bf16_step!(k + 1);
            bf16_step!(k + 2);
            bf16_step!(k + 3);
            k += 4;
        }
        while k < kc2 {
            bf16_step!(k);
            k += 1;
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_ps(alpha);

        if mc == AVX512_BF16_MR && nr == AVX512_BF16_NR {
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

/// Pack `A[row0..row0+mr, pc..pc+kc]` (`u16` BF16 bits) into VNNI-2 `[kc2][12]` `u32` words
/// (zero-padding unused rows `mr..12` and any odd trailing `k` half-word).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_bf16_a_vnni2(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    row0: usize,
    pc: usize,
    mr: usize,
    kc: usize,
    out: *mut [u32; AVX512_BF16_MR],
) {
    use core::arch::x86_64::{
        _mm256_maskz_loadu_epi16, _mm512_cvtepu16_epi32, _mm512_loadu_ps, _mm512_mask_storeu_epi32,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_or_si512, _mm512_setzero_ps,
        _mm512_slli_epi32,
    };

    let full_pairs = kc / 2;
    let odd_k = (kc & 1) != 0;
    let out_f32 = out.cast::<f32>();

    // SAFETY: Caller guarantees `avx512f + avx512bw + avx512vl`, `1 <= mr <= 12`, `row0 + mr <= a.nrows()`,
    // `pc + kc <= a.ncols()`, and writable `out[0..kc.div_ceil(2)]`.
    unsafe {
        if a_bits.layout().is_non_negative_strides() {
            let (rs, cs) = a_bits.strides();
            let (rs, cs) = (rs as usize, cs as usize);
            let base = a_bits.as_ptr().add(row0 * rs + pc * cs);

            if cs == 1 {
                // Row-major A: pairs `(a[r, 2p], a[r, 2p+1])` are already contiguous `u32` words!
                let z = _mm512_setzero_ps();
                let mut ps = [core::ptr::null::<f32>(); 12];
                for (r, slot) in ps.iter_mut().enumerate().take(mr) {
                    *slot = base.add(r * rs).cast::<f32>();
                }
                let mut p = 0usize;
                while p + 16 <= full_pairs {
                    let mut rows_v = [z; 16];
                    for r in 0..mr {
                        rows_v[r] = _mm512_loadu_ps(ps[r].add(p));
                    }
                    let cols = transpose_16x16_f32_avx512(rows_v);
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_mask_storeu_ps(out_f32.add((p + t) * AVX512_BF16_MR), 0x0FFF, col);
                    }
                    p += 16;
                }
                if p < full_pairs {
                    let rem = full_pairs - p;
                    let mask = ((1u32 << rem) - 1) as u16;
                    let mut rows_v = [z; 16];
                    for r in 0..mr {
                        rows_v[r] = _mm512_maskz_loadu_ps(mask, ps[r].add(p));
                    }
                    let cols = transpose_16x16_f32_avx512(rows_v);
                    for (t, &col) in cols.iter().enumerate().take(rem) {
                        _mm512_mask_storeu_ps(out_f32.add((p + t) * AVX512_BF16_MR), 0x0FFF, col);
                    }
                }
                if odd_k {
                    let last_k = kc - 1;
                    let dst = out.add(full_pairs).cast::<u32>();
                    for r in 0..mr {
                        dst.add(r)
                            .write(u32::from(base.add(r * rs + last_k).read()));
                    }
                    for r in mr..AVX512_BF16_MR {
                        dst.add(r).write(0);
                    }
                }
                return;
            }

            if rs == 1 {
                // Column-major A: interleave `col(2p)` and `col(2p+1)` in 4 AVX-512 ops per K-pair.
                let mr_mask = ((1u32 << mr) - 1) as u16;
                for p in 0..full_pairs {
                    let c0 = base.add((2 * p) * cs).cast::<i16>();
                    let c1 = base.add((2 * p + 1) * cs).cast::<i16>();
                    let lo = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mr_mask, c0));
                    let hi = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mr_mask, c1));
                    let pk = _mm512_or_si512(lo, _mm512_slli_epi32::<16>(hi));
                    _mm512_mask_storeu_epi32(out.add(p).cast::<i32>(), 0x0FFF, pk);
                }
                if odd_k {
                    let c0 = base.add((kc - 1) * cs).cast::<i16>();
                    let lo = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mr_mask, c0));
                    _mm512_mask_storeu_epi32(out.add(full_pairs).cast::<i32>(), 0x0FFF, lo);
                }
                return;
            }
        }

        // General / negative-stride fallback.
        for p in 0..full_pairs {
            let dst = out.add(p).cast::<u32>();
            let k0 = pc + 2 * p;
            let k1 = k0 + 1;
            for r in 0..mr {
                let lo = u32::from(a_bits[(row0 + r, k0)]);
                let hi = u32::from(a_bits[(row0 + r, k1)]);
                dst.add(r).write(lo | (hi << 16));
            }
            for r in mr..AVX512_BF16_MR {
                dst.add(r).write(0);
            }
        }
        if odd_k {
            let dst = out.add(full_pairs).cast::<u32>();
            let k0 = pc + kc - 1;
            for r in 0..mr {
                dst.add(r).write(u32::from(a_bits[(row0 + r, k0)]));
            }
            for r in mr..AVX512_BF16_MR {
                dst.add(r).write(0);
            }
        }
    }
}

/// Pack `B[pc..pc+kc, col0..col0+nr]` (`u16` BF16 bits) into VNNI-2 `[kc2][32]` `u32` words
/// (zero-padding unused columns `nr..32` and any odd trailing `k` half-word).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_bf16_b_vnni2(
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    pc: usize,
    col0: usize,
    kc: usize,
    nr: usize,
    out: *mut [u32; AVX512_BF16_NR],
) {
    use core::arch::x86_64::{
        __m512i, _mm256_maskz_loadu_epi16, _mm512_cvtepu16_epi32, _mm512_loadu_ps,
        _mm512_maskz_loadu_ps, _mm512_or_si512, _mm512_setzero_ps, _mm512_setzero_si512,
        _mm512_slli_epi32, _mm512_storeu_ps, _mm512_storeu_si512,
    };

    let full_pairs = kc / 2;
    let odd_k = (kc & 1) != 0;

    // SAFETY: Caller guarantees `avx512f + avx512bw + avx512vl`, `1 <= nr <= 32`, `pc + kc <= b.nrows()`,
    // `col0 + nr <= b.ncols()`, and writable `out[0..kc.div_ceil(2)]`.
    unsafe {
        if b_bits.layout().is_non_negative_strides() {
            let (rs, cs) = b_bits.strides();
            let (rs, cs) = (rs as usize, cs as usize);
            let base = b_bits.as_ptr().add(pc * rs + col0 * cs);

            if cs == 1 {
                // Row-major B: interleave `row(2p)` and `row(2p+1)` across 32 columns using
                // fault-safe `avx512vl` k-masked 256-bit loads + `vpmovzxwd`.
                let (m0, m1): (u16, u16) = if nr <= 16 {
                    (((1u32 << nr) - 1) as u16, 0)
                } else {
                    (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
                };
                let zero_i = _mm512_setzero_si512();
                for p in 0..full_pairs {
                    let r0 = base.add((2 * p) * rs).cast::<i16>();
                    let r1 = base.add((2 * p + 1) * rs).cast::<i16>();
                    let dst = out.add(p).cast::<__m512i>();
                    let lo0 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m0, r0));
                    let hi0 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m0, r1));
                    _mm512_storeu_si512(dst, _mm512_or_si512(lo0, _mm512_slli_epi32::<16>(hi0)));
                    if m1 != 0 {
                        let lo1 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m1, r0.add(16)));
                        let hi1 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m1, r1.add(16)));
                        _mm512_storeu_si512(
                            dst.add(1),
                            _mm512_or_si512(lo1, _mm512_slli_epi32::<16>(hi1)),
                        );
                    } else {
                        _mm512_storeu_si512(dst.add(1), zero_i);
                    }
                }
                if odd_k {
                    let r0 = base.add((kc - 1) * rs).cast::<i16>();
                    let dst = out.add(full_pairs).cast::<__m512i>();
                    let lo0 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m0, r0));
                    _mm512_storeu_si512(dst, lo0);
                    if m1 != 0 {
                        let lo1 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m1, r0.add(16)));
                        _mm512_storeu_si512(dst.add(1), lo1);
                    } else {
                        _mm512_storeu_si512(dst.add(1), zero_i);
                    }
                }
                return;
            }

            if rs == 1 {
                // Column-major B: pairs `(b[2p, j], b[2p+1, j])` are contiguous `u32` words!
                let z = _mm512_setzero_ps();
                let out_f32 = out.cast::<f32>();
                for half in 0..2usize {
                    let col_off = half * 16;
                    let active = nr.saturating_sub(col_off).min(16);
                    if active == 0 {
                        for p in 0..full_pairs {
                            _mm512_storeu_ps(out_f32.add(p * AVX512_BF16_NR + col_off), z);
                        }
                        continue;
                    }
                    let mut ps = [core::ptr::null::<f32>(); 16];
                    for (j, slot) in ps.iter_mut().enumerate().take(active) {
                        *slot = base.add((col_off + j) * cs).cast::<f32>();
                    }
                    let mut p = 0usize;
                    while p + 16 <= full_pairs {
                        let mut rows_v = [z; 16];
                        for j in 0..active {
                            rows_v[j] = _mm512_loadu_ps(ps[j].add(p));
                        }
                        let cols = transpose_16x16_f32_avx512(rows_v);
                        for (t, &col) in cols.iter().enumerate() {
                            _mm512_storeu_ps(out_f32.add((p + t) * AVX512_BF16_NR + col_off), col);
                        }
                        p += 16;
                    }
                    if p < full_pairs {
                        let rem = full_pairs - p;
                        let mask = ((1u32 << rem) - 1) as u16;
                        let mut rows_v = [z; 16];
                        for j in 0..active {
                            rows_v[j] = _mm512_maskz_loadu_ps(mask, ps[j].add(p));
                        }
                        let cols = transpose_16x16_f32_avx512(rows_v);
                        for (t, &col) in cols.iter().enumerate().take(rem) {
                            _mm512_storeu_ps(out_f32.add((p + t) * AVX512_BF16_NR + col_off), col);
                        }
                    }
                }
                if odd_k {
                    let last_k = kc - 1;
                    let dst = out.add(full_pairs).cast::<u32>();
                    for j in 0..nr {
                        dst.add(j)
                            .write(u32::from(base.add(last_k + j * cs).read()));
                    }
                    for j in nr..AVX512_BF16_NR {
                        dst.add(j).write(0);
                    }
                }
                return;
            }
        }

        // General / negative-stride fallback.
        for p in 0..full_pairs {
            let dst = out.add(p).cast::<u32>();
            let k0 = pc + 2 * p;
            let k1 = k0 + 1;
            for j in 0..nr {
                let lo = u32::from(b_bits[(k0, col0 + j)]);
                let hi = u32::from(b_bits[(k1, col0 + j)]);
                dst.add(j).write(lo | (hi << 16));
            }
            for j in nr..AVX512_BF16_NR {
                dst.add(j).write(0);
            }
        }
        if odd_k {
            let dst = out.add(full_pairs).cast::<u32>();
            let k0 = pc + kc - 1;
            for j in 0..nr {
                dst.add(j).write(u32::from(b_bits[(k0, col0 + j)]));
            }
            for j in nr..AVX512_BF16_NR {
                dst.add(j).write(0);
            }
        }
    }
}

/// Zero-allocation stack-panel BLIS driver for native `AVX-512 BF16` (`vdpbf16ps`) GEMM.
///
/// Uses `220 KiB` of 64-byte-aligned stack scratch (`PA = 60 KiB`, `PB = 160 KiB`, both fitting
/// cleanly inside Zen 5's `1 MiB` L2 cache and safely inside Windows' `1 MiB` thread stack)
/// with `0` heap allocations and unit-column-stride direct `C` epilogue stores.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(never)]
fn gemm_bf16_avx512_serial(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    mut c: gemmstone_core::MatrixViewMut<'_, f32>,
    accum: crate::Accum,
    alpha: f32,
) {
    // Transpose column-major outputs (`rs == 1, cs != 1`) so the hot epilogue writes contiguous rows.
    if c.strides().0 == 1 && c.strides().1 != 1 {
        gemm_bf16_avx512_serial_oriented(
            b_bits.transpose(),
            a_bits.transpose(),
            c.into_transpose(),
            accum,
            alpha,
        );
        return;
    }
    gemm_bf16_avx512_serial_oriented(a_bits, b_bits, c.reborrow(), accum, alpha);
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(never)]
fn gemm_bf16_avx512_serial_oriented(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    mut c: gemmstone_core::MatrixViewMut<'_, f32>,
    accum: crate::Accum,
    alpha: f32,
) {
    use core::mem::MaybeUninit;

    const MR: usize = AVX512_BF16_MR; // 12
    const NR: usize = AVX512_BF16_NR; // 32
    const KC2: usize = 256; // 512 BF16 K-steps -> 32 KiB B micro-panel in 48 KiB L1d (2 K-passes at 1024, 4 at 2048)
    const KC: usize = KC2 * 2;
    const PB_STRIDE_MAX: usize = KC2 + 1; // +128B anti-aliasing offset when kc2 % 32 == 0
    const MC_PANELS: usize = 6; // MC = 72 -> PA = 72 KiB
    const NC_PANELS: usize = 8; // NC = 256 -> PB = 257 KiB (total 329 KiB stack, L2-resident)
    const MC: usize = MC_PANELS * MR;
    const NC: usize = NC_PANELS * NR;

    let (m, k) = a_bits.shape();
    let n = b_bits.ncols();
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    // Small-tile fast path avoids probing 220 KiB of stack for tiny matrices.
    if m <= MR && n <= NR && k <= 64 {
        let mut pa = AlignedBuf::<[u32; MR], 32>([MaybeUninit::uninit(); 32]);
        let mut pb = AlignedBuf::<[u32; NR], 32>([MaybeUninit::uninit(); 32]);
        let kc2 = k.div_ceil(2);
        let (c_rs, c_cs) = c.strides();
        let add = accum == crate::Accum::Add;
        // SAFETY: `has_avx512_bf16()` checked by caller `gemm_bf16_avx512`; `kc2 <= 32`.
        unsafe {
            pack_bf16_a_vnni2(a_bits, 0, 0, m, k, pa.0.as_mut_ptr().cast());
            pack_bf16_b_vnni2(b_bits, 0, 0, k, n, pb.0.as_mut_ptr().cast());
            if c_cs == 1 {
                avx512bf16_12x32_f32(
                    pa.0.as_ptr().cast(),
                    pb.0.as_ptr().cast(),
                    kc2,
                    c.as_mut_ptr(),
                    c_rs,
                    m,
                    n,
                    add,
                    alpha,
                );
            } else {
                let mut tile = [[0.0_f32; NR]; MR];
                avx512bf16_12x32_f32(
                    pa.0.as_ptr().cast(),
                    pb.0.as_ptr().cast(),
                    kc2,
                    tile.as_mut_ptr().cast(),
                    NR as isize,
                    m,
                    n,
                    false,
                    alpha,
                );
                crate::portable::scatter::tile(&mut c, 0, 0, &tile, m, n, add);
            }
        }
        return;
    }

    let mut pa_buf =
        AlignedBuf::<[u32; MR], { MC_PANELS * KC2 }>([MaybeUninit::uninit(); MC_PANELS * KC2]);
    let mut pb_buf = AlignedBuf::<[u32; NR], { NC_PANELS * PB_STRIDE_MAX }>(
        [MaybeUninit::uninit(); NC_PANELS * PB_STRIDE_MAX],
    );

    let (c_rs, c_cs) = c.strides();
    let direct_c = c_cs == 1;

    // Balanced block partitioning keeps edge panels even.
    let n_blocks = n.div_ceil(NC);
    let nc_step = n.div_ceil(n_blocks).next_multiple_of(NR).min(NC);
    let k_blocks = k.div_ceil(KC);
    let kc_step = k.div_ceil(k_blocks).next_multiple_of(2).min(KC);
    let m_blocks = m.div_ceil(MC);
    let mc_step = m.div_ceil(m_blocks).next_multiple_of(MR).min(MC);

    for jc in (0..n).step_by(nc_step) {
        let nc = nc_step.min(n - jc);
        for pc in (0..k).step_by(kc_step) {
            let kc = kc_step.min(k - pc);
            let kc2 = kc.div_ceil(2);
            let pb_stride = kc2 + usize::from((kc2 & 31) == 0);
            let add_output = accum == crate::Accum::Add || pc != 0;

            let n_panels = nc.div_ceil(NR);
            for jp in 0..n_panels {
                let j = jp * NR;
                let nr = NR.min(nc - j);
                // SAFETY: `jp < NC_PANELS`, `pb_stride <= PB_STRIDE_MAX`, `has_avx512_bf16()` checked.
                unsafe {
                    pack_bf16_b_vnni2(
                        b_bits,
                        pc,
                        jc + j,
                        kc,
                        nr,
                        pb_buf.0.as_mut_ptr().add(jp * pb_stride).cast(),
                    );
                }
            }

            for ic in (0..m).step_by(mc_step) {
                let mc = mc_step.min(m - ic);
                let m_panels = mc.div_ceil(MR);
                for ip in 0..m_panels {
                    let i = ip * MR;
                    let mr = MR.min(mc - i);
                    // SAFETY: `ip < MC_PANELS`, `kc2 <= KC2`, `has_avx512_bf16()` checked by caller.
                    unsafe {
                        pack_bf16_a_vnni2(
                            a_bits,
                            ic + i,
                            pc,
                            mr,
                            kc,
                            pa_buf.0.as_mut_ptr().add(ip * kc2).cast(),
                        );
                    }
                }

                for jp in 0..n_panels {
                    let j = jp * NR;
                    let nr = NR.min(nc - j);
                    // SAFETY: `pb_buf[jp * pb_stride..]` initialized above.
                    let pb_ptr =
                        unsafe { pb_buf.0.as_ptr().add(jp * pb_stride).cast::<[u32; NR]>() };

                    for ip in 0..m_panels {
                        let i = ip * MR;
                        let mr = MR.min(mc - i);
                        // SAFETY: `pa_buf[ip * kc2..]` initialized above.
                        let pa_ptr = unsafe { pa_buf.0.as_ptr().add(ip * kc2).cast::<[u32; MR]>() };

                        if direct_c {
                            // SAFETY: `ic + i + mr <= m`, `jc + j + nr <= n`, `c_cs == 1`, and
                            // `c` provides exclusive mutable access to every output cell.
                            unsafe {
                                let c_ptr = c
                                    .as_mut_ptr()
                                    .offset(((ic + i) as isize) * c_rs + ((jc + j) as isize));
                                avx512bf16_12x32_f32(
                                    pa_ptr, pb_ptr, kc2, c_ptr, c_rs, mr, nr, add_output, alpha,
                                );
                            }
                        } else {
                            let mut tile = [[0.0_f32; NR]; MR];
                            // SAFETY: `tile` is a valid contiguous `12 x 32` buffer.
                            unsafe {
                                avx512bf16_12x32_f32(
                                    pa_ptr,
                                    pb_ptr,
                                    kc2,
                                    tile.as_mut_ptr().cast(),
                                    NR as isize,
                                    mr,
                                    nr,
                                    false,
                                    alpha,
                                );
                            }
                            crate::portable::scatter::tile(
                                &mut c,
                                ic + i,
                                jc + j,
                                &tile,
                                mr,
                                nr,
                                add_output,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Safe public-facing entry point for native `x86_64` `AVX-512 BF16` (`vdpbf16ps`) widening GEMM
/// (`u16` BF16 bits × `u16` BF16 bits -> `f32` accumulation) with zero heap allocations and
/// automatic 2D multi-lane parallelism via `exec.fission_for_each`.
///
/// Returns `true` if executed via hardware `vdpbf16ps`, or `false` if unsupported on this host.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn gemm_bf16_avx512(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    c: gemmstone_core::MatrixViewMut<'_, f32>,
    accum: crate::Accum,
    alpha: f32,
    exec: gemmstone_core::Executor<'_>,
) -> bool {
    if !has_avx512_bf16() {
        return false;
    }

    #[cfg(feature = "std")]
    {
        const MAX_TILES: usize = 64;
        type Bf16Tile<'a> = std::sync::Mutex<
            Option<(
                gemmstone_core::MatrixView<'a, u16>,
                gemmstone_core::MatrixView<'a, u16>,
                gemmstone_core::MatrixViewMut<'a, f32>,
            )>,
        >;

        let (m, k) = a_bits.shape();
        let n = b_bits.ncols();
        // Per-core AVX-512 BF16 units scale linearly across all physical cores (do not cap at
        // shared-matrix-unit `max_intra_lanes`, which defaults to 4 for Apple SME2 contention).
        let lanes = exec.lanes().min(MAX_TILES);
        let work = m.saturating_mul(n).saturating_mul(k);
        let min_par = exec.coprocessor_thresholds().intra_min_flops.max(131_072);

        if lanes > 1 && work >= min_par && (m >= 48 || n >= 64) {
            // Over-decompose into 2x-4x dynamic work-stealing tiles on large matrices so SMT
            // sibling scheduling on Linux/WSL2/Windows never stalls a barrier behind one core.
            let target_tiles = if m >= 512 && n >= 512 {
                (lanes * 4).min(MAX_TILES)
            } else if m >= 192 && n >= 192 {
                (lanes * 2).min(MAX_TILES)
            } else {
                lanes
            };

            // Choose balanced 2D `(gm, gn)` grid minimizing packing perimeter `m/gm + n/gn`.
            let col_major_c = c.strides().0 == 1 && c.strides().1 != 1;
            let (mut best_gm, mut best_gn) = (1usize, 1usize);
            let mut best_tiles = 1usize;
            let mut best_perim = usize::MAX;
            for gm in 1..=m.min(target_tiles).max(1) {
                if !target_tiles.is_multiple_of(gm) {
                    continue;
                }
                let gn = (target_tiles / gm).min(n.max(1));
                if gm > 1 && m / gm < 24 {
                    continue;
                }
                if gn > 1 && n / gn < 64 {
                    continue;
                }
                let tiles = gm * gn;
                let perim = m.div_ceil(gm) + n.div_ceil(gn);
                let prefer_tie = perim == best_perim
                    && ((!col_major_c && gm > best_gm) || (col_major_c && gn > best_gn));
                if tiles > best_tiles || (tiles == best_tiles && (perim < best_perim || prefer_tie))
                {
                    best_gm = gm;
                    best_gn = gn;
                    best_tiles = tiles;
                    best_perim = perim;
                }
            }
            if best_tiles == 1 {
                for gm in 1..=m.min(lanes).max(1) {
                    if !lanes.is_multiple_of(gm) {
                        continue;
                    }
                    let gn = (lanes / gm).min(n.max(1));
                    if gm > 1 && m / gm < 12 {
                        continue;
                    }
                    if gn > 1 && n / gn < 32 {
                        continue;
                    }
                    let tiles = gm * gn;
                    let perim = m.div_ceil(gm) + n.div_ceil(gn);
                    let prefer_tie = perim == best_perim
                        && ((!col_major_c && gm > best_gm) || (col_major_c && gn > best_gn));
                    if tiles > best_tiles
                        || (tiles == best_tiles && (perim < best_perim || prefer_tie))
                    {
                        best_gm = gm;
                        best_gn = gn;
                        best_tiles = tiles;
                        best_perim = perim;
                    }
                }
            }
            if best_tiles > 1 {
                let mut row_cuts = [0usize; MAX_TILES + 1];
                let mut col_cuts = [0usize; MAX_TILES + 1];
                let (r_align, c_align) = if col_major_c { (32, 12) } else { (12, 32) };
                let fill_cuts = |dim: usize, parts: usize, align: usize, out: &mut [usize]| {
                    out[0] = 0;
                    out[parts] = dim;
                    let eff = if dim >= parts.saturating_mul(align).saturating_mul(4) {
                        align
                    } else {
                        1
                    };
                    if eff > 1 {
                        let chunks = dim / eff;
                        let base = chunks / parts;
                        let rem = chunks % parts;
                        let mut pos = 0usize;
                        for (i, slot) in out.iter_mut().enumerate().take(parts).skip(1) {
                            pos += (base + usize::from(i <= rem)) * eff;
                            *slot = pos.clamp(i, dim - (parts - i));
                        }
                    } else {
                        let base = dim / parts;
                        let rem = dim % parts;
                        let mut pos = 0usize;
                        for (i, slot) in out.iter_mut().enumerate().take(parts).skip(1) {
                            pos += base + usize::from(i <= rem);
                            *slot = pos;
                        }
                    }
                };
                fill_cuts(m, best_gm, r_align, &mut row_cuts);
                fill_cuts(n, best_gn, c_align, &mut col_cuts);

                let slots: [Bf16Tile<'_>; MAX_TILES] =
                    core::array::from_fn(|_| std::sync::Mutex::new(None));

                let mut rem_a = a_bits;
                let mut rem_c = c;
                for ri in 0..best_gm {
                    let rows = row_cuts[ri + 1] - row_cuts[ri];
                    let (a_row, a_rest) = if ri + 1 == best_gm {
                        (rem_a, rem_a)
                    } else {
                        rem_a.split_at_rows(rows).expect("interior row split")
                    };
                    let (mut c_row, c_rest) = if ri + 1 == best_gm {
                        (
                            rem_c,
                            gemmstone_core::MatrixViewMut::from_row_major(&mut [], 0, 0).unwrap(),
                        )
                    } else {
                        rem_c.split_at_rows(rows).expect("interior row split")
                    };
                    rem_a = a_rest;
                    rem_c = c_rest;

                    let mut rem_b = b_bits;
                    for ci in 0..best_gn {
                        let cols = col_cuts[ci + 1] - col_cuts[ci];
                        let (b_col, b_rest) = if ci + 1 == best_gn {
                            (rem_b, rem_b)
                        } else {
                            rem_b.split_at_columns(cols).expect("interior col split")
                        };
                        let (c_tile, c_col_rest) = if ci + 1 == best_gn {
                            (
                                c_row,
                                gemmstone_core::MatrixViewMut::from_row_major(&mut [], 0, 0)
                                    .unwrap(),
                            )
                        } else {
                            c_row.split_at_columns(cols).expect("interior col split")
                        };
                        rem_b = b_rest;
                        c_row = c_col_rest;

                        *slots[ri * best_gn + ci]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some((a_row, b_col, c_tile));
                    }
                }

                let empty_stack = gemmstone_core::MemStack::new(&mut []);
                exec.fission_for_each(
                    best_tiles,
                    empty_stack,
                    |tile_idx, _sub_exec, _sub_stack| {
                        let (a_t, b_t, c_t) = slots[tile_idx]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                            .expect("unique bf16 tile ownership");
                        gemm_bf16_avx512_serial(a_t, b_t, c_t, accum, alpha);
                    },
                );
                return true;
            }
        }
    }

    let _ = exec;
    gemm_bf16_avx512_serial(a_bits, b_bits, c, accum, alpha);
    true
}
