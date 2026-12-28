//! `x86_64` `AVX-512F` in-register transposes and `AVX-512F` / `AVX2` SIMD panel packers.

/// In-register `8x8` `f64` transpose using pure `AVX-512F`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn transpose_8x8_f64_avx512(
    a0: core::arch::x86_64::__m512d,
    a1: core::arch::x86_64::__m512d,
    a2: core::arch::x86_64::__m512d,
    a3: core::arch::x86_64::__m512d,
    a4: core::arch::x86_64::__m512d,
    a5: core::arch::x86_64::__m512d,
    a6: core::arch::x86_64::__m512d,
    a7: core::arch::x86_64::__m512d,
) -> [core::arch::x86_64::__m512d; 8] {
    use core::arch::x86_64::{_mm512_shuffle_f64x2, _mm512_unpackhi_pd, _mm512_unpacklo_pd};

    let t0 = _mm512_unpacklo_pd(a0, a1);
    let t1 = _mm512_unpackhi_pd(a0, a1);
    let t2 = _mm512_unpacklo_pd(a2, a3);
    let t3 = _mm512_unpackhi_pd(a2, a3);
    let t4 = _mm512_unpacklo_pd(a4, a5);
    let t5 = _mm512_unpackhi_pd(a4, a5);
    let t6 = _mm512_unpacklo_pd(a6, a7);
    let t7 = _mm512_unpackhi_pd(a6, a7);

    let u0 = _mm512_shuffle_f64x2::<0x88>(t0, t2);
    let u1 = _mm512_shuffle_f64x2::<0xDD>(t0, t2);
    let u2 = _mm512_shuffle_f64x2::<0x88>(t1, t3);
    let u3 = _mm512_shuffle_f64x2::<0xDD>(t1, t3);
    let u4 = _mm512_shuffle_f64x2::<0x88>(t4, t6);
    let u5 = _mm512_shuffle_f64x2::<0xDD>(t4, t6);
    let u6 = _mm512_shuffle_f64x2::<0x88>(t5, t7);
    let u7 = _mm512_shuffle_f64x2::<0xDD>(t5, t7);

    [
        _mm512_shuffle_f64x2::<0x88>(u0, u4),
        _mm512_shuffle_f64x2::<0x88>(u2, u6),
        _mm512_shuffle_f64x2::<0x88>(u1, u5),
        _mm512_shuffle_f64x2::<0x88>(u3, u7),
        _mm512_shuffle_f64x2::<0xDD>(u0, u4),
        _mm512_shuffle_f64x2::<0xDD>(u2, u6),
        _mm512_shuffle_f64x2::<0xDD>(u1, u5),
        _mm512_shuffle_f64x2::<0xDD>(u3, u7),
    ]
}

/// In-register `4x4` `Complex<f64>` (128-bit lane) transpose using pure `AVX-512F`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn transpose_4x4_c64_avx512(
    r0: core::arch::x86_64::__m512d,
    r1: core::arch::x86_64::__m512d,
    r2: core::arch::x86_64::__m512d,
    r3: core::arch::x86_64::__m512d,
) -> [core::arch::x86_64::__m512d; 4] {
    use core::arch::x86_64::_mm512_shuffle_f64x2;

    let t0 = _mm512_shuffle_f64x2::<0x44>(r0, r1);
    let t1 = _mm512_shuffle_f64x2::<0xEE>(r0, r1);
    let t2 = _mm512_shuffle_f64x2::<0x44>(r2, r3);
    let t3 = _mm512_shuffle_f64x2::<0xEE>(r2, r3);

    [
        _mm512_shuffle_f64x2::<0x88>(t0, t2),
        _mm512_shuffle_f64x2::<0xDD>(t0, t2),
        _mm512_shuffle_f64x2::<0x88>(t1, t3),
        _mm512_shuffle_f64x2::<0xDD>(t1, t3),
    ]
}

/// In-register `16x16` `f32` transpose using pure `AVX-512F`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn transpose_16x16_f32_avx512(
    r: [core::arch::x86_64::__m512; 16],
) -> [core::arch::x86_64::__m512; 16] {
    use core::arch::x86_64::{
        _mm512_castpd_ps, _mm512_castps_pd, _mm512_shuffle_f32x4, _mm512_unpackhi_pd,
        _mm512_unpackhi_ps, _mm512_unpacklo_pd, _mm512_unpacklo_ps,
    };

    macro_rules! group4 {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            let t0 = _mm512_castps_pd(_mm512_unpacklo_ps($a, $b));
            let t1 = _mm512_castps_pd(_mm512_unpackhi_ps($a, $b));
            let t2 = _mm512_castps_pd(_mm512_unpacklo_ps($c, $d));
            let t3 = _mm512_castps_pd(_mm512_unpackhi_ps($c, $d));
            [
                _mm512_castpd_ps(_mm512_unpacklo_pd(t0, t2)),
                _mm512_castpd_ps(_mm512_unpackhi_pd(t0, t2)),
                _mm512_castpd_ps(_mm512_unpacklo_pd(t1, t3)),
                _mm512_castpd_ps(_mm512_unpackhi_pd(t1, t3)),
            ]
        }};
    }

    let g0 = group4!(r[0], r[1], r[2], r[3]);
    let g1 = group4!(r[4], r[5], r[6], r[7]);
    let g2 = group4!(r[8], r[9], r[10], r[11]);
    let g3 = group4!(r[12], r[13], r[14], r[15]);

    macro_rules! combine_quad {
        ($m:expr) => {{
            let v0 = _mm512_shuffle_f32x4::<0x88>(g0[$m], g1[$m]);
            let v1 = _mm512_shuffle_f32x4::<0xDD>(g0[$m], g1[$m]);
            let v2 = _mm512_shuffle_f32x4::<0x88>(g2[$m], g3[$m]);
            let v3 = _mm512_shuffle_f32x4::<0xDD>(g2[$m], g3[$m]);
            (
                _mm512_shuffle_f32x4::<0x88>(v0, v2),
                _mm512_shuffle_f32x4::<0x88>(v1, v3),
                _mm512_shuffle_f32x4::<0xDD>(v0, v2),
                _mm512_shuffle_f32x4::<0xDD>(v1, v3),
            )
        }};
    }

    let (c0, c4, c8, c12) = combine_quad!(0);
    let (c1, c5, c9, c13) = combine_quad!(1);
    let (c2, c6, c10, c14) = combine_quad!(2);
    let (c3, c7, c11, c15) = combine_quad!(3);

    [
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15,
    ]
}

/// Pack a K-major `f64` micro-panel (`inner` rows of `MR` elements) using `AVX-512F`.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[r * rs + k * cs]` for
///   `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR` `f64` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_f64_avx512<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f64,
) {
    use core::arch::x86_64::{
        _mm256_loadu_pd, _mm256_permute2f128_pd, _mm256_storeu_pd, _mm256_unpackhi_pd,
        _mm256_unpacklo_pd, _mm512_loadu_pd, _mm512_mask_loadu_pd, _mm512_mask_storeu_pd,
        _mm512_maskz_loadu_pd, _mm512_set1_pd, _mm512_storeu_pd,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` logical cells, and disjoint writable `out[0..inner*MR]`.
    unsafe {
        if rs == 1 {
            let full_vec = rows / 8;
            let rem_rows = rows - full_vec * 8;
            let rem_mask = if rem_rows > 0 {
                ((1u16 << rem_rows) - 1) as u8
            } else {
                0
            };
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 8 <= rows {
                    _mm512_storeu_pd(dst.add(r), _mm512_loadu_pd(src.add(r)));
                    r += 8;
                }
                if r < MR {
                    let fill = _mm512_set1_pd(src.add(rows - 1).read());
                    if rem_mask != 0 {
                        let v = _mm512_mask_loadu_pd(fill, rem_mask, src.add(r));
                        if r + 8 <= MR {
                            _mm512_storeu_pd(dst.add(r), v);
                            r += 8;
                        } else {
                            let st_mask = ((1u16 << (MR - r)) - 1) as u8;
                            _mm512_mask_storeu_pd(dst.add(r), st_mask, v);
                            r = MR;
                        }
                    }
                    while r + 8 <= MR {
                        _mm512_storeu_pd(dst.add(r), fill);
                        r += 8;
                    }
                    if r < MR {
                        let st_mask = ((1u16 << (MR - r)) - 1) as u8;
                        _mm512_mask_storeu_pd(dst.add(r), st_mask, fill);
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let p4 = source.add((rb + 4).min(rows - 1) * rs);
                let p5 = source.add((rb + 5).min(rows - 1) * rs);
                let p6 = source.add((rb + 6).min(rows - 1) * rs);
                let p7 = source.add((rb + 7).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 8 <= inner {
                    let cols = transpose_8x8_f64_avx512(
                        _mm512_loadu_pd(p0.add(k)),
                        _mm512_loadu_pd(p1.add(k)),
                        _mm512_loadu_pd(p2.add(k)),
                        _mm512_loadu_pd(p3.add(k)),
                        _mm512_loadu_pd(p4.add(k)),
                        _mm512_loadu_pd(p5.add(k)),
                        _mm512_loadu_pd(p6.add(k)),
                        _mm512_loadu_pd(p7.add(k)),
                    );
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_pd(out.add((k + t) * MR + rb), col);
                    }
                    k += 8;
                }
                if k < inner {
                    let k_rem = inner - k;
                    let k_mask = ((1u16 << k_rem) - 1) as u8;
                    let cols = transpose_8x8_f64_avx512(
                        _mm512_maskz_loadu_pd(k_mask, p0.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p1.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p2.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p3.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p4.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p5.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p6.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p7.add(k)),
                    );
                    for (t, &col) in cols.iter().enumerate().take(k_rem) {
                        _mm512_storeu_pd(out.add((k + t) * MR + rb), col);
                    }
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let a0 = _mm256_loadu_pd(p0.add(k));
                    let a1 = _mm256_loadu_pd(p1.add(k));
                    let a2 = _mm256_loadu_pd(p2.add(k));
                    let a3 = _mm256_loadu_pd(p3.add(k));
                    let t0 = _mm256_unpacklo_pd(a0, a1);
                    let t1 = _mm256_unpackhi_pd(a0, a1);
                    let t2 = _mm256_unpacklo_pd(a2, a3);
                    let t3 = _mm256_unpackhi_pd(a2, a3);
                    _mm256_storeu_pd(out.add(k * MR + rb), _mm256_permute2f128_pd::<0x20>(t0, t2));
                    _mm256_storeu_pd(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_pd::<0x20>(t1, t3),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t0, t2),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t1, t3),
                    );
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `f32` micro-panel (`inner` rows of `MR` elements) using `AVX-512F`.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[r * rs + k * cs]` for
///   `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR` `f32` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_f32_avx512<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f32,
) {
    use core::arch::x86_64::{
        _mm_loadu_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
        _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm512_loadu_ps, _mm512_mask_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` logical cells, and disjoint writable `out[0..inner*MR]`.
    unsafe {
        if rs == 1 {
            let full_vec = rows / 16;
            let rem_rows = rows - full_vec * 16;
            let rem_mask = if rem_rows > 0 {
                ((1u32 << rem_rows) - 1) as u16
            } else {
                0
            };
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 16 <= rows {
                    _mm512_storeu_ps(dst.add(r), _mm512_loadu_ps(src.add(r)));
                    r += 16;
                }
                if r < MR {
                    let fill = _mm512_set1_ps(src.add(rows - 1).read());
                    if rem_mask != 0 {
                        let v = _mm512_mask_loadu_ps(fill, rem_mask, src.add(r));
                        if r + 16 <= MR {
                            _mm512_storeu_ps(dst.add(r), v);
                            r += 16;
                        } else {
                            let st_mask = ((1u32 << (MR - r)) - 1) as u16;
                            _mm512_mask_storeu_ps(dst.add(r), st_mask, v);
                            r = MR;
                        }
                    }
                    while r + 16 <= MR {
                        _mm512_storeu_ps(dst.add(r), fill);
                        r += 16;
                    }
                    if r < MR {
                        let st_mask = ((1u32 << (MR - r)) - 1) as u16;
                        _mm512_mask_storeu_ps(dst.add(r), st_mask, fill);
                    }
                }
            }
        } else if MR == 12 {
            // Single-pass 512-bit 16x16 transpose for MR=12 (A micro-panels) using k-masked
            // 12-lane stores (`0x0FFF`) — replaces 8x8 + 4x4 dual passes and scalar K-tails!
            debug_assert_eq!(cs, 1);
            let ps: [*const f32; 12] = core::array::from_fn(|t| source.add(t.min(rows - 1) * rs));
            let z = _mm512_setzero_ps();
            let mut k = 0usize;
            while k + 16 <= inner {
                let loaded = [
                    _mm512_loadu_ps(ps[0].add(k)),
                    _mm512_loadu_ps(ps[1].add(k)),
                    _mm512_loadu_ps(ps[2].add(k)),
                    _mm512_loadu_ps(ps[3].add(k)),
                    _mm512_loadu_ps(ps[4].add(k)),
                    _mm512_loadu_ps(ps[5].add(k)),
                    _mm512_loadu_ps(ps[6].add(k)),
                    _mm512_loadu_ps(ps[7].add(k)),
                    _mm512_loadu_ps(ps[8].add(k)),
                    _mm512_loadu_ps(ps[9].add(k)),
                    _mm512_loadu_ps(ps[10].add(k)),
                    _mm512_loadu_ps(ps[11].add(k)),
                    z,
                    z,
                    z,
                    z,
                ];
                let cols = transpose_16x16_f32_avx512(loaded);
                for (t, &col) in cols.iter().enumerate() {
                    _mm512_mask_storeu_ps(out.add((k + t) * 12), 0x0FFF, col);
                }
                k += 16;
            }
            if k < inner {
                let k_rem = inner - k;
                let k_mask = ((1u32 << k_rem) - 1) as u16;
                let loaded = [
                    _mm512_maskz_loadu_ps(k_mask, ps[0].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[1].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[2].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[3].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[4].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[5].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[6].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[7].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[8].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[9].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[10].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[11].add(k)),
                    z,
                    z,
                    z,
                    z,
                ];
                let cols = transpose_16x16_f32_avx512(loaded);
                for (t, &col) in cols.iter().enumerate().take(k_rem) {
                    _mm512_mask_storeu_ps(out.add((k + t) * 12), 0x0FFF, col);
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 16 <= MR {
                let ps: [*const f32; 16] =
                    core::array::from_fn(|t| source.add((rb + t).min(rows - 1) * rs));
                let mut k = 0usize;
                while k + 16 <= inner {
                    let loaded = core::array::from_fn(|t| _mm512_loadu_ps(ps[t].add(k)));
                    let cols = transpose_16x16_f32_avx512(loaded);
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_ps(out.add((k + t) * MR + rb), col);
                    }
                    k += 16;
                }
                if k < inner {
                    let k_rem = inner - k;
                    let k_mask = ((1u32 << k_rem) - 1) as u16;
                    let loaded =
                        core::array::from_fn(|t| _mm512_maskz_loadu_ps(k_mask, ps[t].add(k)));
                    let cols = transpose_16x16_f32_avx512(loaded);
                    for (t, &col) in cols.iter().enumerate().take(k_rem) {
                        _mm512_storeu_ps(out.add((k + t) * MR + rb), col);
                    }
                }
                rb += 16;
            }
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let p4 = source.add((rb + 4).min(rows - 1) * rs);
                let p5 = source.add((rb + 5).min(rows - 1) * rs);
                let p6 = source.add((rb + 6).min(rows - 1) * rs);
                let p7 = source.add((rb + 7).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 8 <= inner {
                    let r0 = _mm256_loadu_ps(p0.add(k));
                    let r1 = _mm256_loadu_ps(p1.add(k));
                    let r2 = _mm256_loadu_ps(p2.add(k));
                    let r3 = _mm256_loadu_ps(p3.add(k));
                    let r4 = _mm256_loadu_ps(p4.add(k));
                    let r5 = _mm256_loadu_ps(p5.add(k));
                    let r6 = _mm256_loadu_ps(p6.add(k));
                    let r7 = _mm256_loadu_ps(p7.add(k));

                    let t0 = _mm256_unpacklo_ps(r0, r1);
                    let t1 = _mm256_unpackhi_ps(r0, r1);
                    let t2 = _mm256_unpacklo_ps(r2, r3);
                    let t3 = _mm256_unpackhi_ps(r2, r3);
                    let t4 = _mm256_unpacklo_ps(r4, r5);
                    let t5 = _mm256_unpackhi_ps(r4, r5);
                    let t6 = _mm256_unpacklo_ps(r6, r7);
                    let t7 = _mm256_unpackhi_ps(r6, r7);

                    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                    _mm256_storeu_ps(out.add(k * MR + rb), _mm256_permute2f128_ps::<0x20>(u0, u4));
                    _mm256_storeu_ps(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u3, u7),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 4) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u0, u4),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 5) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 6) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 7) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u3, u7),
                    );
                    k += 8;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    dst.add(4).write(p4.add(k).read());
                    dst.add(5).write(p5.add(k).read());
                    dst.add(6).write(p6.add(k).read());
                    dst.add(7).write(p7.add(k).read());
                    k += 1;
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let r0 = _mm_loadu_ps(p0.add(k));
                    let r1 = _mm_loadu_ps(p1.add(k));
                    let r2 = _mm_loadu_ps(p2.add(k));
                    let r3 = _mm_loadu_ps(p3.add(k));
                    let t0 = _mm_unpacklo_ps(r0, r1);
                    let t1 = _mm_unpackhi_ps(r0, r1);
                    let t2 = _mm_unpacklo_ps(r2, r3);
                    let t3 = _mm_unpackhi_ps(r2, r3);
                    _mm_storeu_ps(out.add(k * MR + rb), _mm_shuffle_ps::<0x44>(t0, t2));
                    _mm_storeu_ps(out.add((k + 1) * MR + rb), _mm_shuffle_ps::<0xEE>(t0, t2));
                    _mm_storeu_ps(out.add((k + 2) * MR + rb), _mm_shuffle_ps::<0x44>(t1, t3));
                    _mm_storeu_ps(out.add((k + 3) * MR + rb), _mm_shuffle_ps::<0xEE>(t1, t3));
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `Complex<f64>` micro-panel (`inner` rows of `MR` complex elements = `2*MR` `f64`s)
/// using pure `AVX-512F`, optionally conjugating on the fly.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `source` points to `Complex<f64>` laid out as `[f64; 2]` with complex strides `rs`, `cs`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[(r * rs + k * cs) * 2 .. +2]`
///   for `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR * 2` `f64` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_c64_avx512<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    conj: bool,
    out: *mut f64,
) {
    use core::arch::x86_64::{
        _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_loadu_pd, _mm512_set_epi64,
        _mm512_storeu_pd, _mm512_xor_si512,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` complex cells, and disjoint writable `out[0..inner*MR*2]`.
    unsafe {
        let conj_mask = _mm512_set_epi64(i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0);
        let rs2 = rs * 2;
        let cs2 = cs * 2;
        let mr2 = MR * 2;

        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs2);
                let dst = out.add(k * mr2);
                let mut r = 0usize;
                while r + 4 <= rows {
                    let mut v = _mm512_loadu_pd(src.add(r * 2));
                    if conj {
                        v = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(v),
                            conj_mask,
                        ));
                    }
                    _mm512_storeu_pd(dst.add(r * 2), v);
                    r += 4;
                }
                while r < rows {
                    let re = src.add(r * 2).read();
                    let im = src.add(r * 2 + 1).read();
                    dst.add(r * 2).write(re);
                    dst.add(r * 2 + 1).write(if conj { -im } else { im });
                    r += 1;
                }
                if rows < MR {
                    let last_re = src.add((rows - 1) * 2).read();
                    let last_im = src.add((rows - 1) * 2 + 1).read();
                    let last_im = if conj { -last_im } else { last_im };
                    while r < MR {
                        dst.add(r * 2).write(last_re);
                        dst.add(r * 2 + 1).write(last_im);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs2);
                let p1 = source.add((rb + 1).min(rows - 1) * rs2);
                let p2 = source.add((rb + 2).min(rows - 1) * rs2);
                let p3 = source.add((rb + 3).min(rows - 1) * rs2);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let mut r0 = _mm512_loadu_pd(p0.add(k * 2));
                    let mut r1 = _mm512_loadu_pd(p1.add(k * 2));
                    let mut r2 = _mm512_loadu_pd(p2.add(k * 2));
                    let mut r3 = _mm512_loadu_pd(p3.add(k * 2));
                    if conj {
                        r0 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r0),
                            conj_mask,
                        ));
                        r1 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r1),
                            conj_mask,
                        ));
                        r2 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r2),
                            conj_mask,
                        ));
                        r3 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r3),
                            conj_mask,
                        ));
                    }
                    let cols = transpose_4x4_c64_avx512(r0, r1, r2, r3);
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_pd(out.add((k + t) * mr2 + rb * 2), col);
                    }
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * mr2 + rb * 2);
                    for (t, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                        let re = p.add(k * 2).read();
                        let im = p.add(k * 2 + 1).read();
                        dst.add(t * 2).write(re);
                        dst.add(t * 2 + 1).write(if conj { -im } else { im });
                    }
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs2);
                for k in 0..inner {
                    let re = pr.add(k * 2).read();
                    let im = pr.add(k * 2 + 1).read();
                    let dst = out.add(k * mr2 + rb * 2);
                    dst.write(re);
                    dst.add(1).write(if conj { -im } else { im });
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `Complex<f32>` micro-panel (`inner` rows of `MR` complex elements = `2*MR` `f32`s)
/// using pure `AVX-512F`, optionally conjugating on the fly.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `source` points to `Complex<f32>` laid out as `[f32; 2]` with complex strides `rs`, `cs`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[(r * rs + k * cs) * 2 .. +2]`
///   for `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR * 2` `f32` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_c32_avx512<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    conj: bool,
    out: *mut f32,
) {
    use core::arch::x86_64::{
        _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_ps, _mm256_permute2f128_pd,
        _mm256_set_epi32, _mm256_storeu_ps, _mm256_unpackhi_pd, _mm256_unpacklo_pd, _mm256_xor_ps,
        _mm512_castpd_si512, _mm512_castps_pd, _mm512_castsi512_pd, _mm512_castsi512_ps,
        _mm512_loadu_pd, _mm512_loadu_ps, _mm512_set_epi32, _mm512_storeu_pd, _mm512_storeu_ps,
        _mm512_xor_si512,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` complex cells, and disjoint writable `out[0..inner*MR*2]`.
    unsafe {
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
        let conj_mask_256 = core::arch::x86_64::_mm256_castsi256_ps(_mm256_set_epi32(
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
        ));
        let rs2 = rs * 2;
        let cs2 = cs * 2;
        let mr2 = MR * 2;

        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs2);
                let dst = out.add(k * mr2);
                let mut r = 0usize;
                while r + 8 <= rows {
                    let mut v = _mm512_loadu_ps(src.add(r * 2));
                    if conj {
                        v = _mm512_castsi512_ps(_mm512_xor_si512(
                            _mm512_castpd_si512(_mm512_castps_pd(v)),
                            conj_mask,
                        ));
                    }
                    _mm512_storeu_ps(dst.add(r * 2), v);
                    r += 8;
                }
                if r + 4 <= rows {
                    let mut v = _mm256_loadu_ps(src.add(r * 2));
                    if conj {
                        v = _mm256_xor_ps(v, conj_mask_256);
                    }
                    _mm256_storeu_ps(dst.add(r * 2), v);
                    r += 4;
                }
                while r < rows {
                    let re = src.add(r * 2).read();
                    let im = src.add(r * 2 + 1).read();
                    dst.add(r * 2).write(re);
                    dst.add(r * 2 + 1).write(if conj { -im } else { im });
                    r += 1;
                }
                if rows < MR {
                    let last_re = src.add((rows - 1) * 2).read();
                    let last_im = src.add((rows - 1) * 2 + 1).read();
                    let last_im = if conj { -last_im } else { last_im };
                    while r < MR {
                        dst.add(r * 2).write(last_re);
                        dst.add(r * 2 + 1).write(last_im);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            // Each Complex<f32> is 64 bits, so 8x8 Complex<f32> transpose reuses `transpose_8x8_f64_avx512`.
            let mut rb = 0usize;
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs2);
                let p1 = source.add((rb + 1).min(rows - 1) * rs2);
                let p2 = source.add((rb + 2).min(rows - 1) * rs2);
                let p3 = source.add((rb + 3).min(rows - 1) * rs2);
                let p4 = source.add((rb + 4).min(rows - 1) * rs2);
                let p5 = source.add((rb + 5).min(rows - 1) * rs2);
                let p6 = source.add((rb + 6).min(rows - 1) * rs2);
                let p7 = source.add((rb + 7).min(rows - 1) * rs2);
                let mut k = 0usize;
                while k + 8 <= inner {
                    macro_rules! load_c32_row {
                        ($p:expr) => {{
                            let v = _mm512_loadu_pd($p.add(k * 2).cast::<f64>());
                            if conj {
                                _mm512_castsi512_pd(_mm512_xor_si512(
                                    _mm512_castpd_si512(v),
                                    conj_mask,
                                ))
                            } else {
                                v
                            }
                        }};
                    }
                    let cols = transpose_8x8_f64_avx512(
                        load_c32_row!(p0),
                        load_c32_row!(p1),
                        load_c32_row!(p2),
                        load_c32_row!(p3),
                        load_c32_row!(p4),
                        load_c32_row!(p5),
                        load_c32_row!(p6),
                        load_c32_row!(p7),
                    );
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_pd(out.add((k + t) * mr2 + rb * 2).cast::<f64>(), col);
                    }
                    k += 8;
                }
                while k < inner {
                    let dst = out.add(k * mr2 + rb * 2);
                    for (t, p) in [p0, p1, p2, p3, p4, p5, p6, p7].into_iter().enumerate() {
                        let re = p.add(k * 2).read();
                        let im = p.add(k * 2 + 1).read();
                        dst.add(t * 2).write(re);
                        dst.add(t * 2 + 1).write(if conj { -im } else { im });
                    }
                    k += 1;
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs2);
                let p1 = source.add((rb + 1).min(rows - 1) * rs2);
                let p2 = source.add((rb + 2).min(rows - 1) * rs2);
                let p3 = source.add((rb + 3).min(rows - 1) * rs2);
                let mut k = 0usize;
                while k + 4 <= inner {
                    macro_rules! load_c32_row4 {
                        ($p:expr) => {{
                            let v = _mm256_loadu_ps($p.add(k * 2));
                            _mm256_castps_pd(if conj {
                                _mm256_xor_ps(v, conj_mask_256)
                            } else {
                                v
                            })
                        }};
                    }
                    let a0 = load_c32_row4!(p0);
                    let a1 = load_c32_row4!(p1);
                    let a2 = load_c32_row4!(p2);
                    let a3 = load_c32_row4!(p3);
                    let t0 = _mm256_unpacklo_pd(a0, a1);
                    let t1 = _mm256_unpackhi_pd(a0, a1);
                    let t2 = _mm256_unpacklo_pd(a2, a3);
                    let t3 = _mm256_unpackhi_pd(a2, a3);
                    _mm256_storeu_ps(
                        out.add(k * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t0, t2)),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 1) * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t1, t3)),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 2) * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t0, t2)),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 3) * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t1, t3)),
                    );
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * mr2 + rb * 2);
                    for (t, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                        let re = p.add(k * 2).read();
                        let im = p.add(k * 2 + 1).read();
                        dst.add(t * 2).write(re);
                        dst.add(t * 2 + 1).write(if conj { -im } else { im });
                    }
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs2);
                for k in 0..inner {
                    let re = pr.add(k * 2).read();
                    let im = pr.add(k * 2 + 1).read();
                    let dst = out.add(k * mr2 + rb * 2);
                    dst.write(re);
                    dst.add(1).write(if conj { -im } else { im });
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `f64` micro-panel using `AVX2` (fallback when `AVX-512F` is absent).
///
/// # Safety
/// - The executing CPU must support `avx2`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, readable `[0..rows, 0..inner]`, writable `out`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_f64_avx2<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f64,
) {
    use core::arch::x86_64::{
        _mm256_loadu_pd, _mm256_permute2f128_pd, _mm256_storeu_pd, _mm256_unpackhi_pd,
        _mm256_unpacklo_pd,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx2`, valid non-negative strides, and bounds.
    unsafe {
        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 4 <= rows {
                    _mm256_storeu_pd(dst.add(r), _mm256_loadu_pd(src.add(r)));
                    r += 4;
                }
                while r < rows {
                    dst.add(r).write(src.add(r).read());
                    r += 1;
                }
                if rows < MR {
                    let last = src.add(rows - 1).read();
                    while r < MR {
                        dst.add(r).write(last);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let a0 = _mm256_loadu_pd(p0.add(k));
                    let a1 = _mm256_loadu_pd(p1.add(k));
                    let a2 = _mm256_loadu_pd(p2.add(k));
                    let a3 = _mm256_loadu_pd(p3.add(k));
                    let t0 = _mm256_unpacklo_pd(a0, a1);
                    let t1 = _mm256_unpackhi_pd(a0, a1);
                    let t2 = _mm256_unpacklo_pd(a2, a3);
                    let t3 = _mm256_unpackhi_pd(a2, a3);
                    _mm256_storeu_pd(out.add(k * MR + rb), _mm256_permute2f128_pd::<0x20>(t0, t2));
                    _mm256_storeu_pd(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_pd::<0x20>(t1, t3),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t0, t2),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t1, t3),
                    );
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `f32` micro-panel using `AVX2` (fallback when `AVX-512F` is absent).
///
/// # Safety
/// - The executing CPU must support `avx2`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, readable `[0..rows, 0..inner]`, writable `out`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_f32_avx2<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f32,
) {
    use core::arch::x86_64::{
        _mm_loadu_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
        _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx2`, valid non-negative strides, and bounds.
    unsafe {
        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 8 <= rows {
                    _mm256_storeu_ps(dst.add(r), _mm256_loadu_ps(src.add(r)));
                    r += 8;
                }
                if r + 4 <= rows {
                    _mm_storeu_ps(dst.add(r), _mm_loadu_ps(src.add(r)));
                    r += 4;
                }
                while r < rows {
                    dst.add(r).write(src.add(r).read());
                    r += 1;
                }
                if rows < MR {
                    let last = src.add(rows - 1).read();
                    while r < MR {
                        dst.add(r).write(last);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let p4 = source.add((rb + 4).min(rows - 1) * rs);
                let p5 = source.add((rb + 5).min(rows - 1) * rs);
                let p6 = source.add((rb + 6).min(rows - 1) * rs);
                let p7 = source.add((rb + 7).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 8 <= inner {
                    let r0 = _mm256_loadu_ps(p0.add(k));
                    let r1 = _mm256_loadu_ps(p1.add(k));
                    let r2 = _mm256_loadu_ps(p2.add(k));
                    let r3 = _mm256_loadu_ps(p3.add(k));
                    let r4 = _mm256_loadu_ps(p4.add(k));
                    let r5 = _mm256_loadu_ps(p5.add(k));
                    let r6 = _mm256_loadu_ps(p6.add(k));
                    let r7 = _mm256_loadu_ps(p7.add(k));

                    let t0 = _mm256_unpacklo_ps(r0, r1);
                    let t1 = _mm256_unpackhi_ps(r0, r1);
                    let t2 = _mm256_unpacklo_ps(r2, r3);
                    let t3 = _mm256_unpackhi_ps(r2, r3);
                    let t4 = _mm256_unpacklo_ps(r4, r5);
                    let t5 = _mm256_unpackhi_ps(r4, r5);
                    let t6 = _mm256_unpacklo_ps(r6, r7);
                    let t7 = _mm256_unpackhi_ps(r6, r7);

                    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                    _mm256_storeu_ps(out.add(k * MR + rb), _mm256_permute2f128_ps::<0x20>(u0, u4));
                    _mm256_storeu_ps(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u3, u7),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 4) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u0, u4),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 5) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 6) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 7) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u3, u7),
                    );
                    k += 8;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    dst.add(4).write(p4.add(k).read());
                    dst.add(5).write(p5.add(k).read());
                    dst.add(6).write(p6.add(k).read());
                    dst.add(7).write(p7.add(k).read());
                    k += 1;
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let r0 = _mm_loadu_ps(p0.add(k));
                    let r1 = _mm_loadu_ps(p1.add(k));
                    let r2 = _mm_loadu_ps(p2.add(k));
                    let r3 = _mm_loadu_ps(p3.add(k));
                    let t0 = _mm_unpacklo_ps(r0, r1);
                    let t1 = _mm_unpackhi_ps(r0, r1);
                    let t2 = _mm_unpacklo_ps(r2, r3);
                    let t3 = _mm_unpackhi_ps(r2, r3);
                    _mm_storeu_ps(out.add(k * MR + rb), _mm_shuffle_ps::<0x44>(t0, t2));
                    _mm_storeu_ps(out.add((k + 1) * MR + rb), _mm_shuffle_ps::<0xEE>(t0, t2));
                    _mm_storeu_ps(out.add((k + 2) * MR + rb), _mm_shuffle_ps::<0x44>(t1, t3));
                    _mm_storeu_ps(out.add((k + 3) * MR + rb), _mm_shuffle_ps::<0xEE>(t1, t3));
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}
