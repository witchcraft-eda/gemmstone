//! Unit tests for portable GEMM kernels and padding preservation.

use super::*;
use gemmstone_core::MemBuffer;

#[test]
fn mixed_precision_depth_and_column_tails_preserve_padding() {
    let cases: &[(usize, usize)] = if cfg!(miri) {
        &[(129, 7)]
    } else {
        &[(129, 7), (17, 131)]
    };

    for &(k, n) in cases {
        let m = 5;
        let ars = (1isize, (m + 3) as isize);
        let brs = ((2 * (3 * n + 7)) as isize, 3isize);
        let crs = ((2 * (3 * n + 7)) as isize, 3isize);
        let mut a = vec![f64::NAN; (k - 1) * (ars.1 as usize) + m];
        let mut b = vec![f32::NAN; k * (brs.0 as usize)];
        let mut c = vec![-99.0f32; m * (crs.0 as usize)];

        for r in 0..m {
            for p in 0..k {
                a[r * (ars.0 as usize) + p * (ars.1 as usize)] =
                    ((r * 7 + p * 13) % 47) as f64 / 17.0 - 1.0;
            }
        }

        for p in 0..k {
            for j in 0..n {
                b[p * (brs.0 as usize) + j * (brs.1 as usize)] =
                    ((p * 3 + j * 11) % 43) as f32 / 19.0 - 1.0;
            }
        }

        let av = MatrixView::from_strided(&a, m, k, ars.0, ars.1).unwrap();
        let bv = MatrixView::from_strided(&b, k, n, brs.0, brs.1).unwrap();
        let cv = MatrixViewMut::from_strided(&mut c, m, n, crs.0, crs.1).unwrap();
        let mut buf = MemBuffer::new(scratch_req::<f32>(m, k, n));

        multiply(
            av,
            bv,
            cv,
            MultiplyOps {
                map_a: |v| v as f32,
                map_b: |v| v,
                conj_left: false,
                conj_right: false,
                accum: Accum::Replace,
                alpha: 1.0,
                force_scalar: false,
            },
            MemStack::new(&mut buf),
        );

        for r in 0..m {
            for offset in 0..(crs.0 as usize) {
                let actual = c[r * (crs.0 as usize) + offset];

                if offset < n * (crs.1 as usize) && offset.is_multiple_of(crs.1 as usize) {
                    let j = offset / (crs.1 as usize);
                    let mut expected = 0.0;
                    let mut magnitude = 0.0;

                    for p in 0..k {
                        let product = a[r * (ars.0 as usize) + p * (ars.1 as usize)] as f32 as f64
                            * b[p * (brs.0 as usize) + j * (brs.1 as usize)] as f64;
                        expected += product;
                        magnitude += product.abs();
                    }

                    assert!(
                        (actual as f64 - expected).abs()
                            <= 8.0 * f32::EPSILON as f64 * k as f64 * magnitude
                    );
                } else {
                    assert_eq!(actual, -99.0);
                }
            }
        }
    }
}

#[test]
fn force_portable_neon_matches_sme2_across_real_and_complex() {
    use crate::{GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options};
    use gemmstone_core::{Complex, Executor};

    let sizes: &[usize] = if cfg!(miri) {
        &[9usize]
    } else {
        &[17usize, 32, 64, 96]
    };

    for &n in sizes {
        let a: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7 + 3) % 29) as f64 * 0.125 - 1.5)
            .collect();
        let b: Vec<f64> = (0..n * n)
            .map(|i| ((i * 5 + 11) % 23) as f64 * 0.125 - 1.2)
            .collect();
        let mut c_sme = vec![0.25_f64; n * n];
        let mut c_neon = vec![0.25_f64; n * n];
        let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));

        for &(accum, alpha) in &[(Accum::Replace, 1.0_f64), (Accum::Add, -0.75_f64)] {
            gemm_with_options(
                MatrixView::from_row_major(&a, n, n).unwrap(),
                MatrixView::from_row_major(&b, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c_sme, n, n).unwrap(),
                accum,
                alpha,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceSme2,
                    ..Default::default()
                },
                MemStack::new(&mut buf),
            )
            .unwrap();

            gemm_with_options(
                MatrixView::from_row_major(&a, n, n).unwrap(),
                MatrixView::from_row_major(&b, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c_neon, n, n).unwrap(),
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

            for (x, y) in c_sme.iter().zip(&c_neon) {
                assert!(
                    (x - y).abs() <= 1e-11 * (1.0 + x.abs()),
                    "f64 mismatch at n={n}: sme={x} neon={y}"
                );
            }
        }

        let af: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let bf: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let mut cf_sme = vec![0.0_f32; n * n];
        let mut cf_neon = vec![0.0_f32; n * n];
        let mut fbuf = MemBuffer::new(gemm_scratch_req::<f32>(n, n, n, Executor::Seq));

        gemm_with_options(
            MatrixView::from_row_major(&af, n, n).unwrap(),
            MatrixView::from_row_major(&bf, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut cf_sme, n, n).unwrap(),
            Accum::Replace,
            1.25_f32,
            Executor::Seq,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceSme2,
                ..Default::default()
            },
            MemStack::new(&mut fbuf),
        )
        .unwrap();

        gemm_with_options(
            MatrixView::from_row_major(&af, n, n).unwrap(),
            MatrixView::from_row_major(&bf, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut cf_neon, n, n).unwrap(),
            Accum::Replace,
            1.25_f32,
            Executor::Seq,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceVector,
                ..Default::default()
            },
            MemStack::new(&mut fbuf),
        )
        .unwrap();

        for (x, y) in cf_sme.iter().zip(&cf_neon) {
            assert!(
                (x - y).abs() <= 1e-4 * (1.0 + x.abs()),
                "f32 mismatch at n={n}: sme={x} neon={y}"
            );
        }

        let ac: Vec<Complex<f64>> = (0..n * n)
            .map(|i| Complex::from_cartesian(a[i], b[i] * 0.5))
            .collect();
        let bc: Vec<Complex<f64>> = (0..n * n)
            .map(|i| Complex::from_cartesian(b[i], -a[i] * 0.25))
            .collect();
        let mut cc_sme = vec![Complex::from_cartesian(0.0, 0.0); n * n];
        let mut cc_neon = vec![Complex::from_cartesian(0.0, 0.0); n * n];
        let mut cbuf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, n, n, Executor::Seq));

        gemm_with_options(
            MatrixView::from_row_major(&ac, n, n).unwrap(),
            MatrixView::from_row_major(&bc, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut cc_sme, n, n).unwrap(),
            Accum::Replace,
            Complex::from_cartesian(1.0, -0.5),
            Executor::Seq,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceSme2,
                ..Default::default()
            },
            MemStack::new(&mut cbuf),
        )
        .unwrap();

        gemm_with_options(
            MatrixView::from_row_major(&ac, n, n).unwrap(),
            MatrixView::from_row_major(&bc, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut cc_neon, n, n).unwrap(),
            Accum::Replace,
            Complex::from_cartesian(1.0, -0.5),
            Executor::Seq,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceVector,
                ..Default::default()
            },
            MemStack::new(&mut cbuf),
        )
        .unwrap();

        for (x, y) in cc_sme.iter().zip(&cc_neon) {
            assert!(
                (x.re - y.re).abs() <= 1e-11 * (1.0 + x.re.abs())
                    && (x.im - y.im).abs() <= 1e-11 * (1.0 + x.im.abs()),
                "Complex<f64> mismatch at n={n}: sme={x:?} neon={y:?}"
            );
        }
    }
}
