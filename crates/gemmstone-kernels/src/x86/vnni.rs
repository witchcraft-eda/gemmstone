//! Native Zen 4 / Zen 5 `AVX-512 VNNI` (`vpdpbusd` with exact `+128` signed bias correction)
//! hardware `INT8 × INT8 -> INT32` GEMM (`12x32` 24-ZMM zero-spill microkernel).

use super::{AVX512_VNNI_MR, AVX512_VNNI_NR, has_avx512_vnni};

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[repr(C, align(64))]
struct AlignedBuf<T, const N: usize>([core::mem::MaybeUninit<T>; N]);

/// Register-blocked `12x32` `AVX-512 VNNI` (`vpdpbusd`) signed `i8 × i8 -> i32` microkernel.
///
/// Packs `A` with unsigned bias `a_u8 = (a_i8 as u8) ^ 0x80 = a_i8 + 128` (zero-padded for
/// `k >= kc` with `0u8`, whose matching `b_i8` padding is `0i8`, so padded slots contribute `0`).
/// Subtracts `col_bias[j] = 128 * sum_{k=0..kc} b[k, j]` in the epilogue, yielding bit-exact
/// signed `i8 × i8 -> i32` accumulation with `24` ZMM accumulators and `0` register spills.
///
/// # Safety
/// - CPU must support `avx512f`, `avx512bw`, `avx512vl`, and `avx512vnni`.
/// - `pa` holds `kc4` initialized `[u32; 12]` VNNI-4 biased `u8` quads.
/// - `pb` holds `kc4` initialized `[u32; 32]` VNNI-4 signed `i8` quads.
/// - `col_bias` holds `32` initialized `i32` bias corrections (`128 * sum_k b[k, j]`).
/// - `1 <= mc <= 12`, `1 <= nr <= 32`, and `[0..mc, 0..nr]` at `(c_ptr, c_rs, 1)` is writable
///   (and readable when `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512vnni_12x32_i32(
    pa: *const [u32; AVX512_VNNI_MR],
    pb: *const [u32; AVX512_VNNI_NR],
    col_bias: *const [i32; AVX512_VNNI_NR],
    kc4: usize,
    c_ptr: *mut i32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
) {
    use core::arch::x86_64::{
        __m512i, _MM_HINT_T0, _mm_prefetch, _mm512_add_epi32, _mm512_dpbusd_epi32,
        _mm512_loadu_si512, _mm512_mask_storeu_epi32, _mm512_maskz_loadu_epi32, _mm512_set1_epi32,
        _mm512_setzero_si512, _mm512_storeu_si512, _mm512_sub_epi32,
    };

    // SAFETY: Caller guarantees `avx512vnni` availability and valid buffers for `mc`, `nr`, `kc4`.
    unsafe {
        let z = _mm512_setzero_si512();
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

        macro_rules! vnni_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<i32>();
                let bp = pb.add($idx).cast::<__m512i>();
                let b0 = _mm512_loadu_si512(bp);
                let b1 = _mm512_loadu_si512(bp.add(1));

                let a0 = _mm512_set1_epi32(*ap);
                let a1 = _mm512_set1_epi32(*ap.add(1));
                let a2 = _mm512_set1_epi32(*ap.add(2));
                c00 = _mm512_dpbusd_epi32(c00, a0, b0);
                c01 = _mm512_dpbusd_epi32(c01, a0, b1);
                let a3 = _mm512_set1_epi32(*ap.add(3));
                c10 = _mm512_dpbusd_epi32(c10, a1, b0);
                c11 = _mm512_dpbusd_epi32(c11, a1, b1);
                let a4 = _mm512_set1_epi32(*ap.add(4));
                c20 = _mm512_dpbusd_epi32(c20, a2, b0);
                c21 = _mm512_dpbusd_epi32(c21, a2, b1);
                let a5 = _mm512_set1_epi32(*ap.add(5));
                c30 = _mm512_dpbusd_epi32(c30, a3, b0);
                c31 = _mm512_dpbusd_epi32(c31, a3, b1);
                let a6 = _mm512_set1_epi32(*ap.add(6));
                c40 = _mm512_dpbusd_epi32(c40, a4, b0);
                c41 = _mm512_dpbusd_epi32(c41, a4, b1);
                let a7 = _mm512_set1_epi32(*ap.add(7));
                c50 = _mm512_dpbusd_epi32(c50, a5, b0);
                c51 = _mm512_dpbusd_epi32(c51, a5, b1);
                let a8 = _mm512_set1_epi32(*ap.add(8));
                c60 = _mm512_dpbusd_epi32(c60, a6, b0);
                c61 = _mm512_dpbusd_epi32(c61, a6, b1);
                let a9 = _mm512_set1_epi32(*ap.add(9));
                c70 = _mm512_dpbusd_epi32(c70, a7, b0);
                c71 = _mm512_dpbusd_epi32(c71, a7, b1);
                let a10 = _mm512_set1_epi32(*ap.add(10));
                c80 = _mm512_dpbusd_epi32(c80, a8, b0);
                c81 = _mm512_dpbusd_epi32(c81, a8, b1);
                let a11 = _mm512_set1_epi32(*ap.add(11));
                c90 = _mm512_dpbusd_epi32(c90, a9, b0);
                c91 = _mm512_dpbusd_epi32(c91, a9, b1);
                c10_0 = _mm512_dpbusd_epi32(c10_0, a10, b0);
                c10_1 = _mm512_dpbusd_epi32(c10_1, a10, b1);
                c11_0 = _mm512_dpbusd_epi32(c11_0, a11, b0);
                c11_1 = _mm512_dpbusd_epi32(c11_1, a11, b1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc4.saturating_sub(12);

        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            vnni_step!(k);
            vnni_step!(k + 1);
            vnni_step!(k + 2);
            vnni_step!(k + 3);
            k += 4;
        }

        while k < kc4 {
            vnni_step!(k);
            k += 1;
        }

        let bias_ptr = col_bias.cast::<__m512i>();
        let bias0 = _mm512_loadu_si512(bias_ptr);
        let bias1 = _mm512_loadu_si512(bias_ptr.add(1));

        let rows = [
            (_mm512_sub_epi32(c00, bias0), _mm512_sub_epi32(c01, bias1)),
            (_mm512_sub_epi32(c10, bias0), _mm512_sub_epi32(c11, bias1)),
            (_mm512_sub_epi32(c20, bias0), _mm512_sub_epi32(c21, bias1)),
            (_mm512_sub_epi32(c30, bias0), _mm512_sub_epi32(c31, bias1)),
            (_mm512_sub_epi32(c40, bias0), _mm512_sub_epi32(c41, bias1)),
            (_mm512_sub_epi32(c50, bias0), _mm512_sub_epi32(c51, bias1)),
            (_mm512_sub_epi32(c60, bias0), _mm512_sub_epi32(c61, bias1)),
            (_mm512_sub_epi32(c70, bias0), _mm512_sub_epi32(c71, bias1)),
            (_mm512_sub_epi32(c80, bias0), _mm512_sub_epi32(c81, bias1)),
            (_mm512_sub_epi32(c90, bias0), _mm512_sub_epi32(c91, bias1)),
            (
                _mm512_sub_epi32(c10_0, bias0),
                _mm512_sub_epi32(c10_1, bias1),
            ),
            (
                _mm512_sub_epi32(c11_0, bias0),
                _mm512_sub_epi32(c11_1, bias1),
            ),
        ];

        if mc == AVX512_VNNI_MR && nr == AVX512_VNNI_NR {
            for (r, &(v0, v1)) in rows.iter().enumerate() {
                let dst = c_ptr.offset((r as isize) * c_rs);

                if add {
                    let cur0 = _mm512_loadu_si512(dst.cast::<__m512i>());
                    let cur1 = _mm512_loadu_si512(dst.add(16).cast::<__m512i>());
                    _mm512_storeu_si512(dst.cast::<__m512i>(), _mm512_add_epi32(cur0, v0));
                    _mm512_storeu_si512(dst.add(16).cast::<__m512i>(), _mm512_add_epi32(cur1, v1));
                } else {
                    _mm512_storeu_si512(dst.cast::<__m512i>(), v0);
                    _mm512_storeu_si512(dst.add(16).cast::<__m512i>(), v1);
                }
            }
        } else {
            let (mask0, mask1): (u16, u16) = if nr <= 16 {
                (((1u32 << nr) - 1) as u16, 0)
            } else {
                (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
            };

            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let out0 = if add {
                    _mm512_add_epi32(_mm512_maskz_loadu_epi32(mask0, dst), v0)
                } else {
                    v0
                };
                _mm512_mask_storeu_epi32(dst, mask0, out0);

                if mask1 != 0 {
                    let dst1 = dst.add(16);
                    let out1 = if add {
                        _mm512_add_epi32(_mm512_maskz_loadu_epi32(mask1, dst1), v1)
                    } else {
                        v1
                    };
                    _mm512_mask_storeu_epi32(dst1, mask1, out1);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn pack_i8_a_vnni4(
    a: gemmstone_core::MatrixView<'_, i8>,
    row0: usize,
    pc: usize,
    mr: usize,
    kc: usize,
    out: &mut [core::mem::MaybeUninit<[u32; AVX512_VNNI_MR]>],
) {
    let kc4 = kc.div_ceil(4);

    for p in 0..kc4 {
        let mut word = [0u32; AVX512_VNNI_MR];
        let k0 = pc + 4 * p;
        let rem = (kc - 4 * p).min(4);

        for (r, slot) in word.iter_mut().enumerate().take(mr) {
            let mut bytes = [0u8; 4];

            for (t, dst_b) in bytes.iter_mut().enumerate().take(rem) {
                *dst_b = (a[(row0 + r, k0 + t)] as u8) ^ 0x80;
            }

            *slot = u32::from_le_bytes(bytes);
        }

        out[p].write(word);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn pack_i8_b_vnni4(
    b: gemmstone_core::MatrixView<'_, i8>,
    pc: usize,
    col0: usize,
    kc: usize,
    nr: usize,
    out: &mut [core::mem::MaybeUninit<[u32; AVX512_VNNI_NR]>],
    col_bias: &mut [i32; AVX512_VNNI_NR],
) {
    let kc4 = kc.div_ceil(4);
    col_bias.fill(0);

    for p in 0..kc4 {
        let mut word = [0u32; AVX512_VNNI_NR];
        let k0 = pc + 4 * p;
        let rem = (kc - 4 * p).min(4);

        for j in 0..nr {
            let mut bytes = [0u8; 4];
            let mut sum_j = 0i32;

            for (t, dst_b) in bytes.iter_mut().enumerate().take(rem) {
                let v = b[(k0 + t, col0 + j)];
                *dst_b = v as u8;
                sum_j += i32::from(v);
            }

            word[j] = u32::from_le_bytes(bytes);
            col_bias[j] = col_bias[j].wrapping_add(sum_j << 7);
        }

        out[p].write(word);
    }
}

/// Runtime-dispatched zero-allocation stack-panel `AVX-512 VNNI` `i8 × i8 -> i32` GEMM driver.
///
/// Returns `true` if `AVX-512 VNNI` completed the product, or `false` if unavailable.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn gemm_i8_avx512_vnni(
    a: gemmstone_core::MatrixView<'_, i8>,
    b: gemmstone_core::MatrixView<'_, i8>,
    mut c: gemmstone_core::MatrixViewMut<'_, i32>,
    accum: crate::Accum,
) -> bool {
    if !has_avx512_vnni() {
        return false;
    }

    if c.strides().0 == 1 && c.strides().1 != 1 {
        gemm_i8_avx512_vnni_oriented(b.transpose(), a.transpose(), c.into_transpose(), accum);
        return true;
    }

    gemm_i8_avx512_vnni_oriented(a, b, c.reborrow(), accum);

    true
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn gemm_i8_avx512_vnni_oriented(
    a: gemmstone_core::MatrixView<'_, i8>,
    b: gemmstone_core::MatrixView<'_, i8>,
    mut c: gemmstone_core::MatrixViewMut<'_, i32>,
    accum: crate::Accum,
) {
    use core::mem::MaybeUninit;

    const MR: usize = AVX512_VNNI_MR;
    const NR: usize = AVX512_VNNI_NR;
    const KC4: usize = 128;
    const KC: usize = KC4 * 4;

    let (m, k) = a.shape();
    let n = b.ncols();

    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let mut pa = AlignedBuf::<[u32; MR], KC4>([MaybeUninit::uninit(); KC4]);
    let mut pb = AlignedBuf::<[u32; NR], KC4>([MaybeUninit::uninit(); KC4]);
    let mut col_bias = [0i32; NR];
    let mut tile = [[0i32; NR]; MR];

    let (c_rs, c_cs) = c.strides();
    let direct_c = c_cs == 1;

    for jc in (0..n).step_by(NR) {
        let nr = NR.min(n - jc);

        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            let kc4 = kc.div_ceil(4);
            let add = accum == crate::Accum::Add || pc != 0;

            pack_i8_b_vnni4(b, pc, jc, kc, nr, &mut pb.0[..kc4], &mut col_bias);

            for ic in (0..m).step_by(MR) {
                let mr = MR.min(m - ic);
                pack_i8_a_vnni4(a, ic, pc, mr, kc, &mut pa.0[..kc4]);

                if direct_c {
                    // SAFETY: `has_avx512_vnni()` verified by caller; `pa`, `pb`, `col_bias`
                    // initialized for `kc4`; `(ic, jc)` lies inside `c` with `c_cs == 1`.
                    unsafe {
                        let c_ptr = c.as_mut_ptr().offset((ic as isize) * c_rs + (jc as isize));
                        avx512vnni_12x32_i32(
                            pa.0.as_ptr().cast(),
                            pb.0.as_ptr().cast(),
                            &col_bias,
                            kc4,
                            c_ptr,
                            c_rs,
                            mr,
                            nr,
                            add,
                        );
                    }
                } else {
                    // SAFETY: `tile` is a contiguous `MR × NR` row-major buffer (`rs = NR`).
                    unsafe {
                        avx512vnni_12x32_i32(
                            pa.0.as_ptr().cast(),
                            pb.0.as_ptr().cast(),
                            &col_bias,
                            kc4,
                            tile.as_mut_ptr().cast(),
                            NR as isize,
                            mr,
                            nr,
                            false,
                        );
                    }

                    for (r, row) in tile.iter().enumerate().take(mr) {
                        for (j, &val) in row.iter().enumerate().take(nr) {
                            if add {
                                c[(ic + r, jc + j)] = c[(ic + r, jc + j)].wrapping_add(val);
                            } else {
                                c[(ic + r, jc + j)] = val;
                            }
                        }
                    }
                }
            }
        }
    }
}
