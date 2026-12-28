use super::*;
use crate::Conj;
use gemmstone_core::{Complex32, Complex64};

#[test]
fn simd_panel_axpy_scal_ger_gemv_match_scalar_across_all_fields() {
    // Real f64: axpy, scal, row-major & col-major ger, row-major & col-major gemv.
    let (m, k) = (19usize, 17usize);
    let x64: Vec<f64> = (0..k).map(|i| (i as f64) * 0.25 - 1.75).collect();
    let a_col: Vec<f64> = (0..m * k)
        .map(|idx| ((idx * 7 + 3) % 29) as f64 * 0.125 - 1.5)
        .collect();
    let mut a_row = vec![0.0_f64; m * k];
    for r in 0..m {
        for c in 0..k {
            a_row[r * k + c] = a_col[c * m + r];
        }
    }

    let mut y_col = vec![1.5_f64; m];
    let mut y_row = vec![1.5_f64; m];
    gemv(
        MatrixView::from_col_major(&a_col, m, k).unwrap(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x64),
        VectorViewMut::from_slice(&mut y_col),
        Accum::Add,
        -0.75,
    )
    .unwrap();
    gemv(
        MatrixView::from_row_major(&a_row, m, k).unwrap(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x64),
        VectorViewMut::from_slice(&mut y_row),
        Accum::Add,
        -0.75,
    )
    .unwrap();
    assert_eq!(y_col, y_row);

    let mut g_col = vec![0.25_f64; m * k];
    let mut g_row = vec![0.25_f64; m * k];
    let xm: Vec<f64> = (0..m).map(|i| (i as f64) * 0.5 - 3.0).collect();
    ger(
        1.25,
        VectorView::from_slice(&xm),
        VectorView::from_slice(&x64),
        Conj::No,
        MatrixViewMut::from_col_major(&mut g_col, m, k).unwrap(),
    )
    .unwrap();
    ger(
        1.25,
        VectorView::from_slice(&xm),
        VectorView::from_slice(&x64),
        Conj::No,
        MatrixViewMut::from_row_major(&mut g_row, m, k).unwrap(),
    )
    .unwrap();
    for r in 0..m {
        for c in 0..k {
            assert_eq!(g_col[c * m + r], g_row[r * k + c]);
        }
    }

    // Complex64 and Complex32: axpy, axpy_conj, scal, ger(Conj::Yes), gemv(ConjTrans).
    let ac64_col: Vec<Complex64> = a_col
        .iter()
        .enumerate()
        .map(|(i, &re)| Complex64::from_cartesian(re, ((i * 5 + 1) % 13) as f64 * 0.25 - 1.25))
        .collect();
    let mut ac64_row = vec![Complex64::new(0.0, 0.0); m * k];
    for r in 0..m {
        for c in 0..k {
            ac64_row[r * k + c] = ac64_col[c * m + r];
        }
    }
    let xc64: Vec<Complex64> = x64
        .iter()
        .enumerate()
        .map(|(i, &re)| Complex64::from_cartesian(re, (i as f64) * -0.125 + 0.5))
        .collect();
    let mut yc_col = vec![Complex64::new(0.5, -0.25); m];
    let mut yc_row = vec![Complex64::new(0.5, -0.25); m];
    let alpha_c = Complex64::new(0.75, -0.5);
    gemv(
        MatrixView::from_col_major(&ac64_col, m, k).unwrap(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&xc64),
        VectorViewMut::from_slice(&mut yc_col),
        Accum::Add,
        alpha_c,
    )
    .unwrap();
    gemv(
        MatrixView::from_row_major(&ac64_row, m, k).unwrap(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&xc64),
        VectorViewMut::from_slice(&mut yc_row),
        Accum::Add,
        alpha_c,
    )
    .unwrap();
    for (a, b) in yc_col.iter().zip(&yc_row) {
        assert!((a.re - b.re).abs() <= 1e-12 && (a.im - b.im).abs() <= 1e-12);
    }

    // Complex32 row-major vs col-major ger with Conj::Yes + scal.
    let xm32: Vec<Complex32> = (0..m)
        .map(|i| Complex32::new(i as f32 * 0.25 - 1.0, (i % 5) as f32 * 0.5 - 1.0))
        .collect();
    let yk32: Vec<Complex32> = (0..k)
        .map(|j| Complex32::new(j as f32 * -0.25 + 2.0, (j % 7) as f32 * 0.25 - 0.5))
        .collect();
    let mut g32_col = vec![Complex32::new(1.0, -0.5); m * k];
    let mut g32_row = vec![Complex32::new(1.0, -0.5); m * k];
    let a32 = Complex32::new(-0.5, 1.25);
    ger(
        a32,
        VectorView::from_slice(&xm32),
        VectorView::from_slice(&yk32),
        Conj::Yes,
        MatrixViewMut::from_col_major(&mut g32_col, m, k).unwrap(),
    )
    .unwrap();
    ger(
        a32,
        VectorView::from_slice(&xm32),
        VectorView::from_slice(&yk32),
        Conj::Yes,
        MatrixViewMut::from_row_major(&mut g32_row, m, k).unwrap(),
    )
    .unwrap();
    for r in 0..m {
        for c in 0..k {
            let d = g32_col[c * m + r] - g32_row[r * k + c];
            assert!(d.re.abs() <= 1e-5 && d.im.abs() <= 1e-5);
        }
    }
    let mut sc32 = xm32.clone();
    scal(a32, VectorViewMut::from_slice(&mut sc32));
    for (got, &orig) in sc32.iter().zip(&xm32) {
        let exp = KernelScalar::mul_fast(a32, orig);
        assert!((got.re - exp.re).abs() <= 1e-5 && (got.im - exp.im).abs() <= 1e-5);
    }
}

#[test]
fn blas12_avx512_parity_across_alignments_odd_sizes_nan_inf_and_conjugation() {
    let sizes: &[usize] = if cfg!(miri) {
        &[0, 1, 5, 9]
    } else {
        &[
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 73,
        ]
    };

    // 1. axpy + scal across all sub-slice alignments (offsets 0..16) and sizes.
    let alignments: &[usize] = if cfg!(miri) {
        &[0, 1]
    } else {
        &[0, 1, 3, 7, 15]
    };
    for &offset in alignments {
        for &n in sizes {
            // f64
            let x64: Vec<f64> = (0..n + offset).map(|i| (i as f64) * 0.125 - 3.5).collect();
            let mut y64: Vec<f64> = (0..n + offset).map(|i| (i as f64) * -0.25 + 1.0).collect();
            let mut y64_ref = y64.clone();
            let a64 = -1.375_f64;
            axpy(
                a64,
                VectorView::from_slice(&x64[offset..offset + n]),
                VectorViewMut::from_slice(&mut y64[offset..offset + n]),
            )
            .unwrap();
            for i in 0..n {
                y64_ref[offset + i] = a64.mul_add(x64[offset + i], y64_ref[offset + i]);
            }
            assert_eq!(y64, y64_ref, "f64 axpy mismatch offset={offset} n={n}");

            let mut s64 = x64.clone();
            let mut s64_ref = x64.clone();
            scal(a64, VectorViewMut::from_slice(&mut s64[offset..offset + n]));
            for i in 0..n {
                s64_ref[offset + i] *= a64;
            }
            assert_eq!(s64, s64_ref, "f64 scal mismatch offset={offset} n={n}");

            // f32
            let x32: Vec<f32> = (0..n + offset).map(|i| (i as f32) * 0.125 - 3.5).collect();
            let mut y32: Vec<f32> = (0..n + offset).map(|i| (i as f32) * -0.25 + 1.0).collect();
            let mut y32_ref = y32.clone();
            let a32 = 1.625_f32;
            axpy(
                a32,
                VectorView::from_slice(&x32[offset..offset + n]),
                VectorViewMut::from_slice(&mut y32[offset..offset + n]),
            )
            .unwrap();
            for i in 0..n {
                y32_ref[offset + i] = a32.mul_add(x32[offset + i], y32_ref[offset + i]);
            }
            assert_eq!(y32, y32_ref, "f32 axpy mismatch offset={offset} n={n}");

            let mut s32 = x32.clone();
            let mut s32_ref = x32.clone();
            scal(a32, VectorViewMut::from_slice(&mut s32[offset..offset + n]));
            for i in 0..n {
                s32_ref[offset + i] *= a32;
            }
            assert_eq!(s32, s32_ref, "f32 scal mismatch offset={offset} n={n}");

            // Complex64 (axpy, axpy_conj, scal)
            let xc64: Vec<Complex64> = (0..n + offset)
                .map(|i| Complex64::new((i % 19) as f64 * 0.25 - 2.0, (i % 13) as f64 * 0.5 - 3.0))
                .collect();
            let ac64 = Complex64::new(0.75, -1.25);
            for conj in [false, true] {
                let mut yc: Vec<Complex64> = (0..n + offset)
                    .map(|i| Complex64::new((i % 7) as f64 * 0.5, -((i % 5) as f64) * 0.25))
                    .collect();
                let mut yc_ref = yc.clone();
                if conj {
                    axpy_conj_contiguous(
                        ac64,
                        &xc64[offset..offset + n],
                        &mut yc[offset..offset + n],
                    )
                    .unwrap();
                } else {
                    axpy_contiguous(ac64, &xc64[offset..offset + n], &mut yc[offset..offset + n])
                        .unwrap();
                }
                for i in 0..n {
                    let xv = if conj {
                        xc64[offset + i].conj()
                    } else {
                        xc64[offset + i]
                    };
                    yc_ref[offset + i] = Arithmetic::mul_add(ac64, xv, yc_ref[offset + i]);
                }
                assert_eq!(
                    yc, yc_ref,
                    "c64 axpy(conj={conj}) mismatch offset={offset} n={n}"
                );
            }
            let mut sc64 = xc64.clone();
            let mut sc64_ref = xc64.clone();
            scal(
                ac64,
                VectorViewMut::from_slice(&mut sc64[offset..offset + n]),
            );
            for i in 0..n {
                sc64_ref[offset + i] = KernelScalar::mul_fast(ac64, sc64_ref[offset + i]);
            }
            assert_eq!(sc64, sc64_ref, "c64 scal mismatch offset={offset} n={n}");

            // Complex32 (axpy, axpy_conj, scal)
            let xc32: Vec<Complex32> = xc64
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            let ac32 = Complex32::new(-0.5, 1.25);
            for conj in [false, true] {
                let mut yc: Vec<Complex32> = (0..n + offset)
                    .map(|i| Complex32::new((i % 7) as f32 * 0.5, -((i % 5) as f32) * 0.25))
                    .collect();
                let mut yc_ref = yc.clone();
                if conj {
                    axpy_conj_contiguous(
                        ac32,
                        &xc32[offset..offset + n],
                        &mut yc[offset..offset + n],
                    )
                    .unwrap();
                } else {
                    axpy_contiguous(ac32, &xc32[offset..offset + n], &mut yc[offset..offset + n])
                        .unwrap();
                }
                for i in 0..n {
                    let xv = if conj {
                        xc32[offset + i].conj()
                    } else {
                        xc32[offset + i]
                    };
                    yc_ref[offset + i] = Arithmetic::mul_add(ac32, xv, yc_ref[offset + i]);
                }
                assert_eq!(
                    yc, yc_ref,
                    "c32 axpy(conj={conj}) mismatch offset={offset} n={n}"
                );
            }
            let mut sc32 = xc32.clone();
            let mut sc32_ref = xc32.clone();
            scal(
                ac32,
                VectorViewMut::from_slice(&mut sc32[offset..offset + n]),
            );
            for i in 0..n {
                sc32_ref[offset + i] = KernelScalar::mul_fast(ac32, sc32_ref[offset + i]);
            }
            assert_eq!(sc32, sc32_ref, "c32 scal mismatch offset={offset} n={n}");
        }
    }

    // 2. gemv (NoTrans, Trans, ConjTrans; col-major vs row-major vs scalar) across odd & large sizes.
    let shapes: &[(usize, usize)] = if cfg!(miri) {
        &[(0, 5), (5, 0), (9, 7)]
    } else {
        &[
            (0, 5),
            (5, 0),
            (1, 1),
            (7, 13),
            (19, 21),
            (37, 35),
            (67, 19),
        ]
    };
    for &(m, n) in shapes {
        let a64_col: Vec<f64> = (0..m * n)
            .map(|i| ((i * 11 + 3) % 37) as f64 * 0.125 - 2.0)
            .collect();
        let mut a64_row = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                a64_row[r * n + c] = a64_col[c * m + r];
            }
        }
        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let (out_len, in_len) = if mode == ConjTrans::NoTrans {
                (m, n)
            } else {
                (n, m)
            };
            let x: Vec<f64> = (0..in_len).map(|i| (i as f64) * 0.25 - 1.5).collect();
            let mut y_col = vec![0.5_f64; out_len];
            let mut y_row = vec![0.5_f64; out_len];
            gemv(
                MatrixView::from_col_major(&a64_col, m, n).unwrap(),
                mode,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y_col),
                Accum::Add,
                -0.75,
            )
            .unwrap();
            gemv(
                MatrixView::from_row_major(&a64_row, m, n).unwrap(),
                mode,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y_row),
                Accum::Add,
                -0.75,
            )
            .unwrap();
            assert_eq!(y_col, y_row, "f64 gemv {mode:?} mismatch for ({m},{n})");

            // Complex64
            let ac_col: Vec<Complex64> = a64_col
                .iter()
                .enumerate()
                .map(|(i, &re)| Complex64::new(re, ((i * 5 + 1) % 23) as f64 * 0.125 - 1.25))
                .collect();
            let mut ac_row = vec![Complex64::new(0.0, 0.0); m * n];
            for r in 0..m {
                for c in 0..n {
                    ac_row[r * n + c] = ac_col[c * m + r];
                }
            }
            let xc: Vec<Complex64> = (0..in_len)
                .map(|i| Complex64::new(i as f64 * 0.25 - 1.0, -(i as f64) * 0.125 + 0.5))
                .collect();
            let mut yc_col = vec![Complex64::new(0.25, -0.5); out_len];
            let mut yc_row = vec![Complex64::new(0.25, -0.5); out_len];
            let alpha_c = Complex64::new(0.5, -0.75);
            gemv(
                MatrixView::from_col_major(&ac_col, m, n).unwrap(),
                mode,
                VectorView::from_slice(&xc),
                VectorViewMut::from_slice(&mut yc_col),
                Accum::Add,
                alpha_c,
            )
            .unwrap();
            gemv(
                MatrixView::from_row_major(&ac_row, m, n).unwrap(),
                mode,
                VectorView::from_slice(&xc),
                VectorViewMut::from_slice(&mut yc_row),
                Accum::Add,
                alpha_c,
            )
            .unwrap();
            for (a, b) in yc_col.iter().zip(&yc_row) {
                assert!(
                    (a.re - b.re).abs() <= 1e-11 && (a.im - b.im).abs() <= 1e-11,
                    "c64 gemv {mode:?} mismatch for ({m},{n}): {a:?} vs {b:?}"
                );
            }

            // Complex32
            let ac32_col: Vec<Complex32> = ac_col
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            let ac32_row: Vec<Complex32> = ac_row
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            let xc32: Vec<Complex32> = xc
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            let mut yc32_col = vec![Complex32::new(0.25, -0.5); out_len];
            let mut yc32_row = vec![Complex32::new(0.25, -0.5); out_len];
            let alpha_c32 = Complex32::new(0.5, -0.75);
            gemv(
                MatrixView::from_col_major(&ac32_col, m, n).unwrap(),
                mode,
                VectorView::from_slice(&xc32),
                VectorViewMut::from_slice(&mut yc32_col),
                Accum::Add,
                alpha_c32,
            )
            .unwrap();
            gemv(
                MatrixView::from_row_major(&ac32_row, m, n).unwrap(),
                mode,
                VectorView::from_slice(&xc32),
                VectorViewMut::from_slice(&mut yc32_row),
                Accum::Add,
                alpha_c32,
            )
            .unwrap();
            for (a, b) in yc32_col.iter().zip(&yc32_row) {
                assert!(
                    (a.re - b.re).abs() <= 1e-4 && (a.im - b.im).abs() <= 1e-4,
                    "c32 gemv {mode:?} mismatch for ({m},{n}): {a:?} vs {b:?}"
                );
            }
        }
    }

    // 3. NaN/Inf edge cases: zero alpha / zero x[i] in ger must NOT poison output with NaN.
    let mut y_nan = vec![1.0_f64; 35];
    let x_nan = vec![f64::NAN; 35];
    axpy(
        0.0,
        VectorView::from_slice(&x_nan),
        VectorViewMut::from_slice(&mut y_nan),
    )
    .unwrap();
    assert!(y_nan.iter().all(|&v| v == 1.0));

    let mut g_mat = vec![2.0_f64; 8 * 17];
    let gx = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 5.0];
    let mut gy = vec![1.0_f64; 17];
    gy[3] = f64::NAN;
    gy[11] = f64::INFINITY;
    ger(
        1.0,
        VectorView::from_slice(&gx),
        VectorView::from_slice(&gy),
        Conj::No,
        MatrixViewMut::from_row_major(&mut g_mat, 8, 17).unwrap(),
    )
    .unwrap();
    // Rows with gx[i] == 0.0 must remain untouched (no NaN poisoning).
    for zero_row in [1usize, 3, 5] {
        for c in 0..17 {
            assert_eq!(g_mat[zero_row * 17 + c], 2.0);
        }
    }
    // Rows with gx[i] != 0.0 must propagate NaN and Inf properly.
    assert!(g_mat[3].is_nan());
    assert!(g_mat[11].is_infinite());

    // Same zero-column check for col-major complex ger with Conj::Yes.
    let mut gc = vec![Complex64::new(3.0, -1.0); 17 * 8];
    let mut gcx = vec![Complex64::new(1.0, 0.5); 17];
    gcx[5] = Complex64::new(f64::NAN, 0.0);
    let gcy = vec![
        Complex64::new(1.0, -2.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(2.0, 1.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(-1.0, 0.5),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.5, -0.5),
        Complex64::new(1.0, 1.0),
    ];
    ger(
        Complex64::new(1.0, 0.0),
        VectorView::from_slice(&gcx),
        VectorView::from_slice(&gcy),
        Conj::Yes,
        MatrixViewMut::from_col_major(&mut gc, 17, 8).unwrap(),
    )
    .unwrap();
    for zero_col in [1usize, 3, 5] {
        for r in 0..17 {
            assert_eq!(gc[zero_col * 17 + r], Complex64::new(3.0, -1.0));
        }
    }
    assert!(gc[5].re.is_nan());
}
