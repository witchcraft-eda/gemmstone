//! Runtime-detected `x86_64` `AVX2 + FMA` packed microkernels (`4x8` `f64` and `8x8` `f32`)
//! for `portable::multiply`, with portable tile-packing and indexing invariants verified across
//! all host architectures.
#![deny(unsafe_op_in_unsafe_fn)]

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `f64` (`4` rows × `8` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F64_MR: usize = 4;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `f64` (`2 × __m256d`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F64_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `f32` (`8` rows × `8` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F32_MR: usize = 8;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `f32` (`1 × __m256`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F32_NR: usize = 8;

/// Runtime check for `x86_64` `AVX2` + `FMA` support, cached in a lock-free `AtomicU8`
/// (`0 = unprobed`, `1 = unavailable`, `2 = available`) with zero heap allocation.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let ok = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

/// Register-blocked `4x8` `f64` `AVX2 + FMA` microkernel (`8` `__m256d` accumulators, zero spills).
///
/// Accumulates `C[4x8] = sum_{k=0..kc} pa[k][0..4]^T * pb[k][0..8]` using `_mm256_fmadd_pd`.
///
/// # Safety
/// - The executing CPU must support `avx2` and `fma` (`has_avx2_fma() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 4]` rows.
/// - `pb` must point to at least `kc` initialized `[f64; 8]` rows.
/// - `c` must point to a valid writable `[[f64; 8]; 4]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_fma_4x8_f64(
    pa: *const [f64; AVX2_F64_MR],
    pb: *const [f64; AVX2_F64_NR],
    kc: usize,
    c: *mut [[f64; AVX2_F64_NR]; AVX2_F64_MR],
) {
    use core::arch::x86_64::{
        _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };
    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable `pa` (`[f64; 4]`)
    // and `pb` (`[f64; 8]`) packed panels, and a valid writable `[[f64; 8]; 4]` destination `c`.
    unsafe {
        let z = _mm256_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);

        let mut k = 0usize;
        while k < kc {
            let ap = pa.add(k).cast::<f64>();
            let bp = pb.add(k).cast::<f64>();

            let b0 = _mm256_loadu_pd(bp);
            let b1 = _mm256_loadu_pd(bp.add(4));

            let a0 = _mm256_set1_pd(*ap);
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c01 = _mm256_fmadd_pd(a0, b1, c01);

            let a1 = _mm256_set1_pd(*ap.add(1));
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c11 = _mm256_fmadd_pd(a1, b1, c11);

            let a2 = _mm256_set1_pd(*ap.add(2));
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            c21 = _mm256_fmadd_pd(a2, b1, c21);

            let a3 = _mm256_set1_pd(*ap.add(3));
            c30 = _mm256_fmadd_pd(a3, b0, c30);
            c31 = _mm256_fmadd_pd(a3, b1, c31);

            k += 1;
        }

        let cp = c.cast::<f64>();
        _mm256_storeu_pd(cp, c00);
        _mm256_storeu_pd(cp.add(4), c01);
        _mm256_storeu_pd(cp.add(8), c10);
        _mm256_storeu_pd(cp.add(12), c11);
        _mm256_storeu_pd(cp.add(16), c20);
        _mm256_storeu_pd(cp.add(20), c21);
        _mm256_storeu_pd(cp.add(24), c30);
        _mm256_storeu_pd(cp.add(28), c31);
    }
}

/// Register-blocked `8x8` `f32` `AVX2 + FMA` microkernel (`8` `__m256` accumulators, zero spills).
///
/// Accumulates `C[8x8] = sum_{k=0..kc} pa[k][0..8]^T * pb[k][0..8]` using `_mm256_fmadd_ps`.
///
/// # Safety
/// - The executing CPU must support `avx2` and `fma` (`has_avx2_fma() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 8]` rows.
/// - `pb` must point to at least `kc` initialized `[f32; 8]` rows.
/// - `c` must point to a valid writable `[[f32; 8]; 8]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_fma_8x8_f32(
    pa: *const [f32; AVX2_F32_MR],
    pb: *const [f32; AVX2_F32_NR],
    kc: usize,
    c: *mut [[f32; AVX2_F32_NR]; AVX2_F32_MR],
) {
    use core::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable `pa` (`[f32; 8]`)
    // and `pb` (`[f32; 8]`) packed panels, and a valid writable `[[f32; 8]; 8]` destination `c`.
    unsafe {
        let z = _mm256_setzero_ps();
        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
        let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);

        let mut k = 0usize;
        while k < kc {
            let ap = pa.add(k).cast::<f32>();
            let bp = pb.add(k).cast::<f32>();

            let b = _mm256_loadu_ps(bp);

            c0 = _mm256_fmadd_ps(_mm256_set1_ps(*ap), b, c0);
            c1 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(1)), b, c1);
            c2 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(2)), b, c2);
            c3 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(3)), b, c3);
            c4 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(4)), b, c4);
            c5 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(5)), b, c5);
            c6 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(6)), b, c6);
            c7 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(7)), b, c7);

            k += 1;
        }

        let cp = c.cast::<f32>();
        _mm256_storeu_ps(cp, c0);
        _mm256_storeu_ps(cp.add(8), c1);
        _mm256_storeu_ps(cp.add(16), c2);
        _mm256_storeu_ps(cp.add(24), c3);
        _mm256_storeu_ps(cp.add(32), c4);
        _mm256_storeu_ps(cp.add(40), c5);
        _mm256_storeu_ps(cp.add(48), c6);
        _mm256_storeu_ps(cp.add(56), c7);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Accum, GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options,
        pack_numeric,
        portable::{pb_panel_offset, scatter},
    };
    use gemmstone_core::{
        Complex, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemBuffer,
        MemStack, StackReq,
    };
    use std::mem::MaybeUninit;

    fn scalar_ref_microtile<S: KernelScalar, const MR: usize, const NR: usize>(
        pa: &[[S; MR]],
        pb: &[[S; NR]],
        c: &mut [[S; NR]; MR],
    ) {
        for (a_row, b_row) in pa.iter().zip(pb) {
            for r in 0..MR {
                for col in 0..NR {
                    c[r][col] =
                        gemmstone_core::Arithmetic::mul_add(a_row[r], b_row[col], c[r][col]);
                }
            }
        }
    }

    #[test]
    fn x86_avx2_tile_geometry_and_panel_indexing_invariants() {
        const {
            assert!(AVX2_F64_MR.is_multiple_of(4));
            assert!(AVX2_F64_NR.is_multiple_of(4));
            assert!(AVX2_F32_MR.is_multiple_of(4));
            assert!(AVX2_F32_NR.is_multiple_of(4));
        }

        // Simulate the exact `4x8` (`f64`) and `8x8` (`f32`) packed `pa`/`pb` micro-panel
        // packing, `pb_panel_offset` slicing, and `scatter::tile` loop used on `x86_64`
        // across irregular dimensions, partial edge tiles, and negative strides.
        let (m, k, n) = (11usize, 19usize, 21usize);
        let a_f64: Vec<f64> = (0..m * k)
            .map(|i| ((i * 7 + 3) % 31) as f64 * 0.125 - 1.75)
            .collect();
        let b_f64: Vec<f64> = (0..k * n)
            .map(|i| ((i * 11 + 5) % 29) as f64 * 0.125 - 1.25)
            .collect();

        let av = MatrixView::from_row_major(&a_f64, m, k)
            .unwrap()
            .reverse_rows()
            .reverse_cols();
        let bv = MatrixView::from_row_major(&b_f64, k, n)
            .unwrap()
            .reverse_rows();

        let mut actual = vec![-777.0_f64; m * (n + 3)];
        let mut out = MatrixViewMut::from_strided(&mut actual, m, n, (n + 3) as isize, 1).unwrap();

        const NC: usize = 16;
        const KC: usize = 16;
        let req = StackReq::new_aligned::<[f64; AVX2_F64_MR]>(KC, LANE_ALIGN)
            .and(StackReq::new_aligned::<f64>(KC * NC, LANE_ALIGN));
        let mut buf = MemBuffer::new(req);
        let stack = MemStack::new(&mut buf);
        let (pa_buf, stack) = stack.make_aligned_uninit::<[f64; AVX2_F64_MR]>(KC, LANE_ALIGN);
        let (pb_buf, _) = stack.make_aligned_uninit::<f64>(KC * NC, LANE_ALIGN);

        for jc in (0..n).step_by(NC) {
            let nc = NC.min(n - jc);
            for pc in (0..k).step_by(KC) {
                let kc = KC.min(k - pc);
                let add_out = pc != 0;
                for j in (0..nc).step_by(AVX2_F64_NR) {
                    let start = pb_panel_offset(j, kc);
                    assert!(start + kc * AVX2_F64_NR <= pb_buf.len());
                    // SAFETY: disjoint sub-panel of `kc * AVX2_F64_NR` elements inside `pb_buf`.
                    let panel = unsafe {
                        std::slice::from_raw_parts_mut(
                            pb_buf[start..start + kc * AVX2_F64_NR]
                                .as_mut_ptr()
                                .cast::<MaybeUninit<[f64; AVX2_F64_NR]>>(),
                            kc,
                        )
                    };
                    pack_numeric::left(
                        bv.transpose(),
                        jc + j,
                        pc,
                        AVX2_F64_NR.min(nc - j),
                        kc,
                        panel,
                        |x| x,
                    );
                }
                for ic in (0..m).step_by(AVX2_F64_MR) {
                    let mc = AVX2_F64_MR.min(m - ic);
                    let pa = pack_numeric::left(av, ic, pc, mc, kc, pa_buf, |x| x);
                    for j in (0..nc).step_by(AVX2_F64_NR) {
                        let nr = AVX2_F64_NR.min(nc - j);
                        let start = pb_panel_offset(j, kc);
                        // SAFETY: initialized by the packing loop above.
                        let pb = unsafe {
                            std::slice::from_raw_parts(
                                pb_buf.as_ptr().add(start).cast::<[f64; AVX2_F64_NR]>(),
                                kc,
                            )
                        };
                        let mut c_tile = [[0.0_f64; AVX2_F64_NR]; AVX2_F64_MR];
                        scalar_ref_microtile(pa, pb, &mut c_tile);
                        #[cfg(all(target_arch = "x86_64", not(miri)))]
                        if has_avx2_fma() {
                            let mut c_simd = [[0.0_f64; AVX2_F64_NR]; AVX2_F64_MR];
                            // SAFETY: `has_avx2_fma()` verified CPU features; `pa` and `pb` have length `kc`.
                            unsafe {
                                avx2_fma_4x8_f64(pa.as_ptr(), pb.as_ptr(), kc, &mut c_simd);
                            }
                            assert_eq!(c_simd, c_tile);
                        }
                        scatter::tile(&mut out, ic, jc + j, &c_tile, mc, nr, add_out);
                    }
                }
            }
        }

        for r in 0..m {
            for col in 0..n {
                let mut expected = 0.0_f64;
                for p in 0..k {
                    expected =
                        gemmstone_core::Arithmetic::mul_add(av[(r, p)], bv[(p, col)], expected);
                }
                let got = actual[r * (n + 3) + col];
                assert!(
                    (got - expected).abs() <= 1e-12,
                    "4x8 panel mismatch at ({r}, {col}): got={got} expected={expected}"
                );
            }
            for pad in n..n + 3 {
                assert_eq!(actual[r * (n + 3) + pad], -777.0);
            }
        }

        // Also check `8x8` (`f32`) packed microtile indexing & tail replication.
        let a_f32: Vec<f32> = a_f64.iter().map(|&v| v as f32).collect();
        let b_f32: Vec<f32> = b_f64.iter().map(|&v| v as f32).collect();
        let av32 = MatrixView::from_row_major(&a_f32, m, k).unwrap();
        let bv32 = MatrixView::from_row_major(&b_f32, k, n).unwrap();
        let mut pa32_storage = [MaybeUninit::new([0.0_f32; AVX2_F32_MR]); 19];
        let mut pb32_storage = [MaybeUninit::new([0.0_f32; AVX2_F32_NR]); 19];
        // Partial `3 x 5` tail tile at `(ic = 8, jc = 16)`:
        let pa32 = pack_numeric::left(av32, 8, 0, 3, k, &mut pa32_storage, |x| x);
        let pb32 = pack_numeric::left(bv32.transpose(), 16, 0, 5, k, &mut pb32_storage, |x| x);
        let mut c32_ref = [[0.0_f32; AVX2_F32_NR]; AVX2_F32_MR];
        scalar_ref_microtile(pa32, pb32, &mut c32_ref);
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if has_avx2_fma() {
            let mut c32_simd = [[0.0_f32; AVX2_F32_NR]; AVX2_F32_MR];
            // SAFETY: `has_avx2_fma()` verified CPU features; `pa32` and `pb32` have length `k`.
            unsafe {
                avx2_fma_8x8_f32(pa32.as_ptr(), pb32.as_ptr(), k, &mut c32_simd);
            }
            assert_eq!(c32_simd, c32_ref);
        }
        for r in 0..3 {
            for col in 0..5 {
                let mut expected = 0.0_f32;
                for p in 0..k {
                    expected = gemmstone_core::Arithmetic::mul_add(
                        av32[(8 + r, p)],
                        bv32[(p, 16 + col)],
                        expected,
                    );
                }
                assert!((c32_ref[r][col] - expected).abs() <= 1e-5);
            }
        }
    }

    #[test]
    fn force_scalar_matches_portable_simd_and_auto_across_all_fields() {
        for &(m, k, n) in &[(13usize, 17usize, 19usize), (35, 67, 37)] {
            let a64: Vec<f64> = (0..m * k)
                .map(|i| ((i * 9 + 1) % 23) as f64 * 0.25 - 2.5)
                .collect();
            let b64: Vec<f64> = (0..k * n)
                .map(|i| ((i * 5 + 7) % 19) as f64 * 0.25 - 2.0)
                .collect();
            let mut c_scalar = vec![0.5_f64; m * n];
            let mut c_simd = vec![0.5_f64; m * n];
            let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));

            for &(accum, alpha) in &[(Accum::Replace, 1.5_f64), (Accum::Add, -0.75_f64)] {
                gemm_with_options(
                    MatrixView::from_row_major(&a64, m, k).unwrap(),
                    MatrixView::from_row_major(&b64, k, n).unwrap(),
                    MatrixViewMut::from_row_major(&mut c_scalar, m, n).unwrap(),
                    accum,
                    alpha,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceScalar,
                        ..Default::default()
                    },
                    MemStack::new(&mut buf),
                )
                .unwrap();
                gemm_with_options(
                    MatrixView::from_row_major(&a64, m, k).unwrap(),
                    MatrixView::from_row_major(&b64, k, n).unwrap(),
                    MatrixViewMut::from_row_major(&mut c_simd, m, n).unwrap(),
                    accum,
                    alpha,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForcePortableNeon,
                        ..Default::default()
                    },
                    MemStack::new(&mut buf),
                )
                .unwrap();
                for (x, y) in c_scalar.iter().zip(&c_simd) {
                    assert!(
                        (x - y).abs() <= 1e-12 * (1.0 + x.abs()),
                        "f64 ForceScalar vs ForcePortableNeon mismatch: {x} vs {y}"
                    );
                }
            }

            let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
            let mut c32_scalar = vec![0.25_f32; m * n];
            let mut c32_simd = vec![0.25_f32; m * n];
            let mut buf32 = MemBuffer::new(gemm_scratch_req::<f32>(m, k, n, Executor::Seq));
            gemm_with_options(
                MatrixView::from_row_major(&a32, m, k).unwrap(),
                MatrixView::from_row_major(&b32, k, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c32_scalar, m, n).unwrap(),
                Accum::Add,
                -1.25_f32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceScalar,
                    ..Default::default()
                },
                MemStack::new(&mut buf32),
            )
            .unwrap();
            gemm_with_options(
                MatrixView::from_row_major(&a32, m, k).unwrap(),
                MatrixView::from_row_major(&b32, k, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c32_simd, m, n).unwrap(),
                Accum::Add,
                -1.25_f32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForcePortableNeon,
                    ..Default::default()
                },
                MemStack::new(&mut buf32),
            )
            .unwrap();
            for (x, y) in c32_scalar.iter().zip(&c32_simd) {
                assert!(
                    (x - y).abs() <= 1e-4 * (1.0 + x.abs()),
                    "f32 ForceScalar vs ForcePortableNeon mismatch: {x} vs {y}"
                );
            }

            let ac: Vec<Complex<f64>> = a64
                .iter()
                .enumerate()
                .map(|(i, &re)| Complex::from_cartesian(re, ((i * 3) % 11) as f64 * 0.25 - 1.0))
                .collect();
            let bc: Vec<Complex<f64>> = b64
                .iter()
                .enumerate()
                .map(|(i, &re)| Complex::from_cartesian(re, -(((i * 7) % 13) as f64 * 0.25 - 1.5)))
                .collect();
            let mut cc_scalar = vec![Complex::from_cartesian(0.5, -0.25); m * n];
            let mut cc_auto = vec![Complex::from_cartesian(0.5, -0.25); m * n];
            let mut bufc = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, Executor::Seq));
            let alpha_c = Complex::from_cartesian(0.75, -0.5);
            gemm_with_options(
                MatrixView::from_row_major(&ac, m, k).unwrap(),
                MatrixView::from_row_major(&bc, k, n).unwrap(),
                MatrixViewMut::from_row_major(&mut cc_scalar, m, n).unwrap(),
                Accum::Add,
                alpha_c,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceScalar,
                    ..Default::default()
                },
                MemStack::new(&mut bufc),
            )
            .unwrap();
            gemm_with_options(
                MatrixView::from_row_major(&ac, m, k).unwrap(),
                MatrixView::from_row_major(&bc, k, n).unwrap(),
                MatrixViewMut::from_row_major(&mut cc_auto, m, n).unwrap(),
                Accum::Add,
                alpha_c,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::Auto,
                    ..Default::default()
                },
                MemStack::new(&mut bufc),
            )
            .unwrap();
            for (x, y) in cc_scalar.iter().zip(&cc_auto) {
                assert!(
                    (x.re - y.re).abs() <= 1e-11 * (1.0 + x.re.abs())
                        && (x.im - y.im).abs() <= 1e-11 * (1.0 + x.im.abs()),
                    "Complex<f64> ForceScalar vs Auto mismatch: {x:?} vs {y:?}"
                );
            }
        }
    }
}
