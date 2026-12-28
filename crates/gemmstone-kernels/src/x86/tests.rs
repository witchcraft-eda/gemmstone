use super::*;
use crate::{
    Accum, Conj, GemmBackendPolicy, GemmDispatchOptions, gemm_conj_with_options, gemm_scratch_req,
    gemm_with_options, pack_numeric,
    portable::{pb_panel_offset, scatter},
};
use core::mem::MaybeUninit;
use gemmstone_core::{
    Complex, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut,
    MemBuffer, MemStack, StackReq,
};

fn scalar_ref_microtile<S: KernelScalar, const MR: usize, const NR: usize>(
    pa: &[[S; MR]],
    pb: &[[S; NR]],
    c: &mut [[S; NR]; MR],
) {
    for (a_row, b_row) in pa.iter().zip(pb) {
        for r in 0..MR {
            for col in 0..NR {
                c[r][col] = gemmstone_core::Arithmetic::mul_add(a_row[r], b_row[col], c[r][col]);
            }
        }
    }
}

fn verify_packed_tile_geometry<S: KernelScalar, const MR: usize, const NR: usize>(
    a_vals: &[S],
    b_vals: &[S],
    m: usize,
    k: usize,
    n: usize,
    tol: f64,
) {
    const NC: usize = 32;
    const KC: usize = 16;

    const {
        assert!(NC.is_multiple_of(NR));
    }

    let av = MatrixView::from_row_major(a_vals, m, k)
        .unwrap()
        .reverse_rows()
        .reverse_cols();
    let bv = MatrixView::from_row_major(b_vals, k, n)
        .unwrap()
        .reverse_rows();

    let sentinel = S::from_real(S::Real::from_f64(-777.0));
    let mut actual = vec![sentinel; m * (n + 3)];
    let mut out = MatrixViewMut::from_strided(&mut actual, m, n, (n + 3) as isize, 1).unwrap();

    let req = StackReq::new_aligned::<[S; MR]>(KC, LANE_ALIGN)
        .and(StackReq::new_aligned::<S>(KC * NC, LANE_ALIGN));
    let mut buf = MemBuffer::new(req);
    let stack = MemStack::new(&mut buf);
    let (pa_buf, stack) = stack.make_aligned_uninit::<[S; MR]>(KC, LANE_ALIGN);
    let (pb_buf, _) = stack.make_aligned_uninit::<S>(KC * NC, LANE_ALIGN);

    for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            let add_out = pc != 0;

            for j in (0..nc).step_by(NR) {
                let start = pb_panel_offset(j, kc);
                assert!(start + kc * NR <= pb_buf.len());
                // SAFETY: disjoint sub-panel of `kc * NR` elements inside `pb_buf`.
                let panel = unsafe {
                    core::slice::from_raw_parts_mut(
                        pb_buf[start..start + kc * NR]
                            .as_mut_ptr()
                            .cast::<MaybeUninit<[S; NR]>>(),
                        kc,
                    )
                };
                pack_numeric::left(bv.transpose(), jc + j, pc, NR.min(nc - j), kc, panel, |x| x);
            }

            for ic in (0..m).step_by(MR) {
                let mc = MR.min(m - ic);
                let pa = pack_numeric::left(av, ic, pc, mc, kc, pa_buf, |x| x);
                for j in (0..nc).step_by(NR) {
                    let nr = NR.min(nc - j);
                    let start = pb_panel_offset(j, kc);
                    // SAFETY: initialized by the packing loop above.
                    let pb = unsafe {
                        core::slice::from_raw_parts(
                            pb_buf.as_ptr().add(start).cast::<[S; NR]>(),
                            kc,
                        )
                    };
                    let mut c_tile = [[S::ZERO; NR]; MR];
                    scalar_ref_microtile(pa, pb, &mut c_tile);
                    scatter::tile(&mut out, ic, jc + j, &c_tile, mc, nr, add_out);
                }
            }
        }
    }

    for r in 0..m {
        for col in 0..n {
            let mut expected = S::ZERO;
            for p in 0..k {
                expected = gemmstone_core::Arithmetic::mul_add(av[(r, p)], bv[(p, col)], expected);
            }
            let got = actual[r * (n + 3) + col];
            let diff = got - expected;
            let tol_r = S::Real::from_f64(tol);
            assert!(
                diff.real().abs() <= tol_r && diff.imag().abs() <= tol_r,
                "panel {MR}x{NR} mismatch at ({r}, {col}): got={got:?} expected={expected:?}"
            );
        }
        for pad in n..n + 3 {
            assert_eq!(actual[r * (n + 3) + pad], sentinel);
        }
    }
}

#[test]
fn x86_avx2_and_avx512_tile_geometry_and_panel_indexing_invariants() {
    const {
        assert!(AVX2_F64_NR.is_multiple_of(4));
        assert!(AVX2_F32_MR.is_multiple_of(4));
        assert!(AVX2_F32_NR.is_multiple_of(4));
        assert!(AVX2_C64_MR.is_multiple_of(4));
        assert!(AVX2_C64_NR.is_multiple_of(4));
        assert!(AVX2_C32_MR.is_multiple_of(4));
        assert!(AVX2_C32_NR.is_multiple_of(4));
        assert!(AVX512_F64_MR == 12);
        assert!(AVX512_F64_NR == 16);
        assert!(AVX512_F32_MR == 12);
        assert!(AVX512_F32_NR == 32);
        assert!(AVX512_C64_MR == 12);
        assert!(AVX512_C64_NR == 8);
        assert!(AVX512_C32_MR == 12);
        assert!(AVX512_C32_NR == 16);
        assert!(128usize.is_multiple_of(AVX2_F64_NR));
        assert!(128usize.is_multiple_of(AVX2_F32_NR));
        assert!(128usize.is_multiple_of(AVX2_C64_NR));
        assert!(128usize.is_multiple_of(AVX2_C32_NR));
        assert!(256usize.is_multiple_of(AVX512_F64_NR));
        assert!(256usize.is_multiple_of(AVX512_F32_NR));
        assert!(128usize.is_multiple_of(AVX512_C64_NR));
        assert!(256usize.is_multiple_of(AVX512_C32_NR));
    }

    let (m, k, n) = if cfg!(miri) {
        (9usize, 11usize, 17usize)
    } else {
        (19usize, 21usize, 35usize)
    };
    let a64: Vec<f64> = (0..m * k)
        .map(|i| ((i * 7 + 3) % 31) as f64 * 0.125 - 1.75)
        .collect();
    let b64: Vec<f64> = (0..k * n)
        .map(|i| ((i * 11 + 5) % 29) as f64 * 0.125 - 1.25)
        .collect();
    let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
    let ac64: Vec<Complex<f64>> = a64
        .iter()
        .enumerate()
        .map(|(i, &re)| Complex::from_cartesian(re, ((i * 3 + 1) % 13) as f64 * 0.25 - 1.25))
        .collect();
    let bc64: Vec<Complex<f64>> = b64
        .iter()
        .enumerate()
        .map(|(i, &re)| Complex::from_cartesian(re, -(((i * 5 + 2) % 11) as f64 * 0.25 - 1.0)))
        .collect();
    let ac32: Vec<Complex<f32>> = ac64
        .iter()
        .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
        .collect();
    let bc32: Vec<Complex<f32>> = bc64
        .iter()
        .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
        .collect();

    // Verify all 4 AVX2+FMA tile geometries.
    verify_packed_tile_geometry::<f64, AVX2_F64_MR, AVX2_F64_NR>(&a64, &b64, m, k, n, 1e-12);
    verify_packed_tile_geometry::<f32, AVX2_F32_MR, AVX2_F32_NR>(&a32, &b32, m, k, n, 1e-4);
    verify_packed_tile_geometry::<Complex<f64>, AVX2_C64_MR, AVX2_C64_NR>(
        &ac64, &bc64, m, k, n, 1e-11,
    );
    verify_packed_tile_geometry::<Complex<f32>, AVX2_C32_MR, AVX2_C32_NR>(
        &ac32, &bc32, m, k, n, 1e-4,
    );

    // Verify all 4 AVX-512F 24-ZMM tile geometries.
    verify_packed_tile_geometry::<f64, AVX512_F64_MR, AVX512_F64_NR>(&a64, &b64, m, k, n, 1e-12);
    verify_packed_tile_geometry::<f32, AVX512_F32_MR, AVX512_F32_NR>(&a32, &b32, m, k, n, 1e-4);
    verify_packed_tile_geometry::<Complex<f64>, AVX512_C64_MR, AVX512_C64_NR>(
        &ac64, &bc64, m, k, n, 1e-11,
    );
    verify_packed_tile_geometry::<Complex<f32>, AVX512_C32_MR, AVX512_C32_NR>(
        &ac32, &bc32, m, k, n, 1e-4,
    );
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[test]
fn avx512_and_avx2_packers_match_scalar_bit_for_bit() {
    let data64: Vec<f64> = (0..8192)
        .map(|i| f64::from_bits((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
        .collect();
    let data32: Vec<f32> = (0..8192)
        .map(|i| f32::from_bits((i as u32).wrapping_mul(0x9e37_79b9)))
        .collect();
    let datac64: Vec<Complex<f64>> = (0..4096)
        .map(|i| {
            Complex::from_cartesian(
                ((i * 13 + 7) % 97) as f64 * 0.125 - 6.0,
                ((i * 17 + 3) % 89) as f64 * 0.25 - 11.0,
            )
        })
        .collect();
    let datac32: Vec<Complex<f32>> = datac64
        .iter()
        .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
        .collect();

    if has_avx512f() {
        for src in [
            MatrixView::from_strided(&data64[5..], 40, 25, 29, 1).unwrap(),
            MatrixView::from_strided(&data64[5..], 40, 25, 1, 45).unwrap(),
            MatrixView::from_strided(&data64[5..], 40, 25, 0, 1).unwrap(),
            MatrixView::from_strided(&data64[5..], 40, 25, 1, 0).unwrap(),
        ] {
            let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
            for rows in [1, 3, 8, 11, 12] {
                for inner in [0, 1, 3, 7, 8, 13, 19] {
                    let mut got = [MaybeUninit::<[f64; 12]>::uninit(); 21];
                    let mut exp = [MaybeUninit::<[f64; 12]>::uninit(); 21];
                    // SAFETY: `has_avx512f()` checked; view bounds checked.
                    unsafe {
                        pack_f64_avx512::<12>(
                            src.as_ptr().add(2 * rs + 3 * cs),
                            rs,
                            cs,
                            rows,
                            inner,
                            got.as_mut_ptr().cast(),
                        );
                    }
                    let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |x| x);
                    for k in 0..inner {
                        // SAFETY: `pack_f64_avx512` initialized `got[0..inner]`.
                        let g = unsafe { got[k].assume_init_ref() };
                        for r in 0..12 {
                            assert_eq!(g[r].to_bits(), exp_s[k][r].to_bits());
                        }
                    }
                }
            }
        }

        for src in [
            MatrixView::from_strided(&data32[5..], 40, 25, 29, 1).unwrap(),
            MatrixView::from_strided(&data32[5..], 40, 25, 1, 45).unwrap(),
        ] {
            let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
            for rows in [1, 5, 12, 17, 31, 32] {
                for inner in [0, 1, 4, 9, 16, 21] {
                    let mut got = [MaybeUninit::<[f32; 32]>::uninit(); 23];
                    let mut exp = [MaybeUninit::<[f32; 32]>::uninit(); 23];
                    // SAFETY: `has_avx512f()` checked; view bounds checked.
                    unsafe {
                        pack_f32_avx512::<32>(
                            src.as_ptr().add(2 * rs + 3 * cs),
                            rs,
                            cs,
                            rows,
                            inner,
                            got.as_mut_ptr().cast(),
                        );
                    }
                    let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |x| x);
                    for k in 0..inner {
                        // SAFETY: `pack_f32_avx512` initialized `got[0..inner]`.
                        let g = unsafe { got[k].assume_init_ref() };
                        for r in 0..32 {
                            assert_eq!(g[r].to_bits(), exp_s[k][r].to_bits());
                        }
                    }
                }
            }
        }

        for conj in [false, true] {
            for src in [
                MatrixView::from_strided(&datac64[3..], 24, 19, 23, 1).unwrap(),
                MatrixView::from_strided(&datac64[3..], 24, 19, 1, 29).unwrap(),
            ] {
                let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
                for rows in [1, 3, 4, 7, 11, 12] {
                    for inner in [0, 1, 3, 4, 9] {
                        let mut got = [MaybeUninit::<[Complex<f64>; 12]>::uninit(); 11];
                        let mut exp = [MaybeUninit::<[Complex<f64>; 12]>::uninit(); 11];
                        // SAFETY: `has_avx512f()` checked; `Complex<f64>` is `repr(C) [f64; 2]`.
                        unsafe {
                            pack_c64_avx512::<12>(
                                src.as_ptr().add(2 * rs + 3 * cs).cast::<f64>(),
                                rs,
                                cs,
                                rows,
                                inner,
                                conj,
                                got.as_mut_ptr().cast::<f64>(),
                            );
                        }
                        let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |z| {
                            if conj { z.conj() } else { z }
                        });
                        for k in 0..inner {
                            // SAFETY: `pack_c64_avx512` initialized `got[0..inner]`.
                            let g = unsafe { got[k].assume_init_ref() };
                            for r in 0..12 {
                                assert_eq!(g[r].re.to_bits(), exp_s[k][r].re.to_bits());
                                assert_eq!(g[r].im.to_bits(), exp_s[k][r].im.to_bits());
                            }
                        }
                    }
                }
            }

            for src in [
                MatrixView::from_strided(&datac32[3..], 24, 19, 23, 1).unwrap(),
                MatrixView::from_strided(&datac32[3..], 24, 19, 1, 29).unwrap(),
            ] {
                let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
                for rows in [1, 3, 8, 12, 15, 16] {
                    for inner in [0, 1, 3, 8, 11] {
                        let mut got = [MaybeUninit::<[Complex<f32>; 16]>::uninit(); 13];
                        let mut exp = [MaybeUninit::<[Complex<f32>; 16]>::uninit(); 13];
                        // SAFETY: `has_avx512f()` checked; `Complex<f32>` is `repr(C) [f32; 2]`.
                        unsafe {
                            pack_c32_avx512::<16>(
                                src.as_ptr().add(2 * rs + 3 * cs).cast::<f32>(),
                                rs,
                                cs,
                                rows,
                                inner,
                                conj,
                                got.as_mut_ptr().cast::<f32>(),
                            );
                        }
                        let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |z| {
                            if conj { z.conj() } else { z }
                        });
                        for k in 0..inner {
                            // SAFETY: `pack_c32_avx512` initialized `got[0..inner]`.
                            let g = unsafe { got[k].assume_init_ref() };
                            for r in 0..16 {
                                assert_eq!(g[r].re.to_bits(), exp_s[k][r].re.to_bits());
                                assert_eq!(g[r].im.to_bits(), exp_s[k][r].im.to_bits());
                            }
                        }
                    }
                }
            }
        }
    }

    if has_avx2_fma() {
        for src in [
            MatrixView::from_strided(&data64[5..], 20, 17, 19, 1).unwrap(),
            MatrixView::from_strided(&data64[5..], 20, 17, 1, 23).unwrap(),
        ] {
            let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
            for rows in [1, 4, 5, 6] {
                for inner in [0, 1, 4, 9] {
                    let mut got = [MaybeUninit::<[f64; 6]>::uninit(); 11];
                    let mut exp = [MaybeUninit::<[f64; 6]>::uninit(); 11];
                    // SAFETY: `has_avx2_fma()` checked; view bounds checked.
                    unsafe {
                        pack_f64_avx2::<6>(
                            src.as_ptr().add(rs + cs),
                            rs,
                            cs,
                            rows,
                            inner,
                            got.as_mut_ptr().cast(),
                        );
                    }
                    let exp_s = pack_numeric::left(src, 1, 1, rows, inner, &mut exp, |x| x);
                    for k in 0..inner {
                        // SAFETY: initialized `got[0..inner]`.
                        let g = unsafe { got[k].assume_init_ref() };
                        for r in 0..6 {
                            assert_eq!(g[r].to_bits(), exp_s[k][r].to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn force_scalar_matches_portable_simd_and_auto_across_all_fields() {
    let dims: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(9, 11, 13)]
    } else {
        &[(13, 17, 19), (35, 67, 37)]
    };

    for &(m, k, n) in dims {
        let a64: Vec<f64> = (0..m * k)
            .map(|i| ((i * 9 + 1) % 23) as f64 * 0.25 - 2.5)
            .collect();
        let b64: Vec<f64> = (0..k * n)
            .map(|i| ((i * 5 + 7) % 19) as f64 * 0.25 - 2.0)
            .collect();
        let mut c_scalar = vec![0.5_f64; m * n];
        let mut c_simd = vec![0.5_f64; m * n];
        let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));

        for &(accum, alpha) in &[
            (Accum::Replace, 1.5_f64),
            (Accum::Add, -0.75_f64),
            (Accum::Replace, 0.0_f64),
        ] {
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
                    backend: GemmBackendPolicy::ForceVector,
                    ..Default::default()
                },
                MemStack::new(&mut buf),
            )
            .unwrap();
            for (x, y) in c_scalar.iter().zip(&c_simd) {
                assert!(
                    (x - y).abs() <= 1e-12 * (1.0 + x.abs()),
                    "f64 ForceScalar vs ForceVector mismatch: {x} vs {y}"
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
                backend: GemmBackendPolicy::ForceVector,
                ..Default::default()
            },
            MemStack::new(&mut buf32),
        )
        .unwrap();
        for (x, y) in c32_scalar.iter().zip(&c32_simd) {
            assert!(
                (x - y).abs() <= 1e-4 * (1.0 + x.abs()),
                "f32 ForceScalar vs ForceVector mismatch: {x} vs {y}"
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
        let mut bufc = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, Executor::Seq));
        let alpha_c = Complex::from_cartesian(0.75, -0.5);
        for (conj_l, conj_r) in [
            (Conj::No, Conj::No),
            (Conj::Yes, Conj::No),
            (Conj::No, Conj::Yes),
            (Conj::Yes, Conj::Yes),
        ] {
            let mut cc_scalar = vec![Complex::from_cartesian(0.5, -0.25); m * n];
            let mut cc_vector = vec![Complex::from_cartesian(0.5, -0.25); m * n];
            gemm_conj_with_options(
                MatrixView::from_row_major(&ac, m, k).unwrap(),
                conj_l,
                MatrixView::from_row_major(&bc, k, n).unwrap(),
                conj_r,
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
            gemm_conj_with_options(
                MatrixView::from_row_major(&ac, m, k).unwrap(),
                conj_l,
                MatrixView::from_row_major(&bc, k, n).unwrap(),
                conj_r,
                MatrixViewMut::from_row_major(&mut cc_vector, m, n).unwrap(),
                Accum::Add,
                alpha_c,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceVector,
                    ..Default::default()
                },
                MemStack::new(&mut bufc),
            )
            .unwrap();
            for (x, y) in cc_scalar.iter().zip(&cc_vector) {
                assert!(
                    (x.re - y.re).abs() <= 1e-11 * (1.0 + x.re.abs())
                        && (x.im - y.im).abs() <= 1e-11 * (1.0 + x.im.abs()),
                    "Complex<f64> ({conj_l:?},{conj_r:?}) ForceScalar vs ForceVector mismatch: {x:?} vs {y:?}"
                );
            }
        }

        let ac32: Vec<Complex<f32>> = ac
            .iter()
            .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
            .collect();
        let bc32: Vec<Complex<f32>> = bc
            .iter()
            .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
            .collect();
        let mut bufc32 = MemBuffer::new(gemm_scratch_req::<Complex<f32>>(m, k, n, Executor::Seq));
        let alpha_c32 = Complex::from_cartesian(0.75_f32, -0.5_f32);
        for (conj_l, conj_r) in [
            (Conj::No, Conj::No),
            (Conj::Yes, Conj::No),
            (Conj::No, Conj::Yes),
            (Conj::Yes, Conj::Yes),
        ] {
            let mut cc32_scalar = vec![Complex::from_cartesian(0.25_f32, -0.5_f32); m * n];
            let mut cc32_vector = vec![Complex::from_cartesian(0.25_f32, -0.5_f32); m * n];
            gemm_conj_with_options(
                MatrixView::from_row_major(&ac32, m, k).unwrap(),
                conj_l,
                MatrixView::from_row_major(&bc32, k, n).unwrap(),
                conj_r,
                MatrixViewMut::from_row_major(&mut cc32_scalar, m, n).unwrap(),
                Accum::Add,
                alpha_c32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceScalar,
                    ..Default::default()
                },
                MemStack::new(&mut bufc32),
            )
            .unwrap();
            gemm_conj_with_options(
                MatrixView::from_row_major(&ac32, m, k).unwrap(),
                conj_l,
                MatrixView::from_row_major(&bc32, k, n).unwrap(),
                conj_r,
                MatrixViewMut::from_row_major(&mut cc32_vector, m, n).unwrap(),
                Accum::Add,
                alpha_c32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceVector,
                    ..Default::default()
                },
                MemStack::new(&mut bufc32),
            )
            .unwrap();
            for (x, y) in cc32_scalar.iter().zip(&cc32_vector) {
                assert!(
                    (x.re - y.re).abs() <= 1e-4 * (1.0 + x.re.abs())
                        && (x.im - y.im).abs() <= 1e-4 * (1.0 + x.im.abs()),
                    "Complex<f32> ({conj_l:?},{conj_r:?}) ForceScalar vs ForceVector mismatch: {x:?} vs {y:?}"
                );
            }
        }
    }
}
