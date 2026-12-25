//! Independent numerical, stride, accumulation, alpha, complex, and parallel checks.
use crate::{
    Accum, Conj, MixedInput, gemm, gemm_conj, gemm_mixed, gemm_mixed_scratch_req, gemm_scratch_req,
    panel::axpy_contiguous,
};
#[cfg(not(miri))]
use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Complex, Executor, KernelScalar, Layout, Magnitude, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, ShapeError, StackReq,
};

#[test]
fn axpy_checks_lengths_even_for_zero_scale() {
    for scale in [0.0_f64, 2.0] {
        let mut y = [7.0];
        let result = axpy_contiguous(scale, &[1.0, 2.0], &mut y);

        assert_eq!(
            result,
            Err(ShapeError::ShapeMismatch {
                expected: (2, 1),
                actual: (1, 1),
            })
        );
        assert_eq!(y, [7.0]);
    }
}

fn layout(rows: usize, cols: usize, kind: usize) -> (isize, isize) {
    match kind % 4 {
        0 => (cols.max(1) as isize, 1),
        1 => (1, (rows + 3) as isize),
        2 => ((cols + 5) as isize, 1),
        _ => ((2 * (3 * cols + 7)) as isize, 3),
    }
}

fn span(rows: usize, cols: usize, (rs, cs): (isize, isize)) -> usize {
    if rows == 0 || cols == 0 {
        0
    } else {
        (rows - 1) * (rs as usize) + (cols - 1) * (cs as usize) + 1
    }
}

macro_rules! precision {
    ($name:ident, $scalar:ty) => {
        #[test]
        fn $name() {
            let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
                &[(3, 0, 5), (5, 9, 7)]
            } else {
                &[
                    (0, 5, 7),
                    (3, 0, 5),
                    (3, 7, 0),
                    (3, 5, 5),
                    (5, 9, 7),
                    (17, 33, 19),
                    (35, 129, 33),
                ]
            };
            let layouts = if cfg!(miri) { 2 } else { 4 };
            for &(m, k, n) in shapes {
                let mut buf = MemBuffer::new(gemm_mixed_scratch_req::<$scalar>(
                    m,
                    k,
                    n,
                    Executor::Seq,
                ));
                for kind in 0..layouts {
                    let ars = layout(m, k, kind);
                    let brs = layout(k, n, kind + 1);
                    let crs = layout(m, n, kind + 2);
                    let mut av = vec![f64::NAN; span(m, k, ars) + 9];
                    let mut bv = vec![f64::NAN; span(k, n, brs) + 9];
                    for r in 0..m {
                        for p in 0..k {
                            av[7 + r * (ars.0 as usize) + p * (ars.1 as usize)] =
                                ((r * 7 + p * 13) % 47) as f64 / 17.0 - 1.0;
                        }
                    }
                    for p in 0..k {
                        for j in 0..n {
                            bv[7 + p * (brs.0 as usize) + j * (brs.1 as usize)] =
                                ((p * 3 + j * 11) % 43) as f64 / 19.0 - 1.0;
                        }
                    }
                    let af: Vec<f32> = av.iter().map(|&v| v as f32).collect();
                    let bf: Vec<f32> = bv.iter().map(|&v| v as f32).collect();
                    for a32 in [false, true] {
                        for b32 in [false, true] {
                            let mut c = vec![123456.0 as $scalar; span(m, n, crs) + 4];
                            for r in 0..m {
                                for j in 0..n {
                                    c[1 + r * (crs.0 as usize) + j * (crs.1 as usize)] =
                                        <$scalar>::NAN;
                                }
                            }
                            let a = if a32 {
                                MixedInput::F32(
                                    MatrixView::from_strided(&af[7..], m, k, ars.0, ars.1).unwrap(),
                                )
                            } else {
                                MixedInput::F64(
                                    MatrixView::from_strided(&av[7..], m, k, ars.0, ars.1).unwrap(),
                                )
                            };
                            let b = if b32 {
                                MixedInput::F32(
                                    MatrixView::from_strided(&bf[7..], k, n, brs.0, brs.1).unwrap(),
                                )
                            } else {
                                MixedInput::F64(
                                    MatrixView::from_strided(&bv[7..], k, n, brs.0, brs.1).unwrap(),
                                )
                            };
                            let cv = MatrixViewMut::from_strided(&mut c[1..], m, n, crs.0, crs.1)
                                .unwrap();
                            gemm_mixed::<$scalar>(
                                a,
                                b,
                                cv,
                                Accum::Replace,
                                1.0,
                                Executor::Seq,
                                MemStack::new(&mut buf),
                            )
                            .unwrap();
                            let mut used = vec![false; c.len()];
                            for r in 0..m {
                                for j in 0..n {
                                    let mut expected = 0.0;
                                    let mut magnitude = 0.0;
                                    for p in 0..k {
                                        let a_val = if a32 {
                                            af[7 + r * (ars.0 as usize) + p * (ars.1 as usize)]
                                                as f64
                                        } else {
                                            av[7 + r * (ars.0 as usize) + p * (ars.1 as usize)]
                                        };
                                        let b_val = if b32 {
                                            bf[7 + p * (brs.0 as usize) + j * (brs.1 as usize)]
                                                as f64
                                        } else {
                                            bv[7 + p * (brs.0 as usize) + j * (brs.1 as usize)]
                                        };
                                        let product =
                                            (a_val as $scalar as f64) * (b_val as $scalar as f64);
                                        expected += product;
                                        magnitude += product.abs();
                                    }
                                    let i = 1 + r * (crs.0 as usize) + j * (crs.1 as usize);
                                    used[i] = true;
                                    let actual = c[i] as f64;
                                    let bound = 8.0
                                        * <$scalar>::EPSILON as f64
                                        * k.max(1) as f64
                                        * magnitude
                                        + 1e-28;
                                    assert!(
                                        (actual - expected).abs() <= bound,
                                        "{m}x{k}x{n} layout {kind} precision {a32}/{b32}, ({r},{j}): {actual} vs {expected}"
                                    );
                                    if k == 0 {
                                        assert_eq!(actual.to_bits(), 0);
                                    }
                                }
                            }
                            for (i, &v) in c.iter().enumerate() {
                                if !used[i] {
                                    assert_eq!(v, 123456.0 as $scalar);
                                }
                            }
                        }
                    }
                }
            }
        }
    };
}
precision!(f32_boundary_layouts_and_precision, f32);
precision!(f64_boundary_layouts_and_precision, f64);

#[test]
fn accum_add_replace_and_non_unit_alpha_across_real_kernels() {
    let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(3, 5, 4), (9, 11, 7)]
    } else {
        &[(3, 5, 4), (17, 33, 19), (65, 67, 35), (140, 200, 70)]
    };
    let layouts = if cfg!(miri) { 2 } else { 4 };
    macro_rules! check_real {
        ($scalar:ty) => {
            let alphas: &[$scalar] = if cfg!(miri) {
                &[0.0 as $scalar, 1.0, -0.375]
            } else {
                &[0.0 as $scalar, 1.0, -1.0, 2.5, -0.375]
            };
            for &(m, k, n) in shapes {
                let mut buf = MemBuffer::new(gemm_scratch_req::<$scalar>(m, k, n, Executor::Seq));
                for kind in 0..layouts {
                    let ars = layout(m, k, kind);
                    let brs = layout(k, n, kind + 1);
                    let crs = layout(m, n, kind + 2);
                    let mut a = vec![<$scalar>::NAN; span(m, k, ars) + 2];
                    let mut b = vec![<$scalar>::NAN; span(k, n, brs) + 2];
                    for r in 0..m {
                        for p in 0..k {
                            a[r * (ars.0 as usize) + p * (ars.1 as usize)] =
                                ((r * 7 + p * 3 + 1) % 23) as $scalar * 0.25 - 2.0;
                        }
                    }
                    for p in 0..k {
                        for j in 0..n {
                            b[p * (brs.0 as usize) + j * (brs.1 as usize)] =
                                ((p * 5 + j * 11 + 1) % 19) as $scalar * 0.25 - 1.5;
                        }
                    }
                    let av = MatrixView::from_strided(&a, m, k, ars.0, ars.1).unwrap();
                    let bv = MatrixView::from_strided(&b, k, n, brs.0, brs.1).unwrap();

                    for &alpha in alphas {
                        for accum in [Accum::Replace, Accum::Add] {
                            let mut c = vec![-99.0 as $scalar; span(m, n, crs) + 2];
                            for r in 0..m {
                                for j in 0..n {
                                    c[r * (crs.0 as usize) + j * (crs.1 as usize)] = 10.0 as $scalar;
                                }
                            }
                            gemm(
                                av,
                                bv,
                                MatrixViewMut::from_strided(&mut c, m, n, crs.0, crs.1).unwrap(),
                                accum,
                                alpha,
                                Executor::Seq,
                                MemStack::new(&mut buf),
                            )
                            .unwrap();

                            let mut used = vec![false; c.len()];
                            for r in 0..m {
                                for j in 0..n {
                                    let mut dot = 0.0f64;
                                    let mut mag = 0.0f64;
                                    for p in 0..k {
                                        let prod = a[r * (ars.0 as usize) + p * (ars.1 as usize)]
                                            as f64
                                            * b[p * (brs.0 as usize) + j * (brs.1 as usize)] as f64;
                                        dot += prod;
                                        mag += prod.abs();
                                    }
                                    let idx = r * (crs.0 as usize) + j * (crs.1 as usize);
                                    used[idx] = true;
                                    let base = if accum == Accum::Add { 10.0 } else { 0.0 };
                                    let expected = base + (alpha as f64) * dot;
                                    let bound = 16.0
                                        * (<$scalar>::EPSILON as f64)
                                        * (k as f64 * (alpha as f64).abs() * mag + base)
                                        + 1e-12;
                                    assert!(
                                        (c[idx] as f64 - expected).abs() <= bound,
                                        "{} layout {kind} {m}x{k}x{n} alpha={alpha} accum={accum:?} ({r},{j}): {} vs {expected}",
                                        stringify!($scalar),
                                        c[idx]
                                    );
                                }
                            }
                            for (idx, &v) in c.iter().enumerate() {
                                if !used[idx] {
                                    assert_eq!(v, -99.0 as $scalar);
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    check_real!(f32);
    check_real!(f64);
}

#[test]
fn negative_stride_views_route_cleanly_and_match_reference() {
    let (m, k, n) = if cfg!(miri) {
        (9, 11, 10)
    } else {
        (35, 33, 34)
    };
    let a_data: Vec<f64> = (0..m * k)
        .map(|i| ((i * 11) % 31) as f64 * 0.125 - 1.0)
        .collect();
    let b_data: Vec<f64> = (0..k * n)
        .map(|i| ((i * 7) % 29) as f64 * 0.125 - 1.0)
        .collect();
    let mut c_data = vec![5.0_f64; m * n];

    let a_rev = MatrixView::from_row_major(&a_data, m, k)
        .unwrap()
        .reverse_rows();
    let b_rev = MatrixView::from_row_major(&b_data, k, n)
        .unwrap()
        .reverse_cols();
    let c_rev = MatrixViewMut::from_row_major(&mut c_data, m, n)
        .unwrap()
        .into_reverse_rows()
        .into_reverse_cols();

    let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));
    gemm(
        a_rev,
        b_rev,
        c_rev,
        Accum::Add,
        -1.0,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let c_check = MatrixView::from_row_major(&c_data, m, n)
        .unwrap()
        .reverse_rows()
        .reverse_cols();
    for r in 0..m {
        for j in 0..n {
            let mut dot = 0.0;
            for p in 0..k {
                dot += a_rev[(r, p)] * b_rev[(p, j)];
            }
            let expected = 5.0 - dot;
            assert!((c_check[(r, j)] - expected).abs() < 1e-11);
        }
    }
}

#[test]
fn complex_f32_and_f64_gemm_small_large_and_negative_strides() {
    let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(3, 4, 5), (9, 11, 10)]
    } else {
        &[(3, 4, 5), (17, 19, 21), (70, 68, 66)]
    };
    macro_rules! check_complex {
        ($real:ty, $tol:expr) => {
            for &(m, k, n) in shapes {
                let a: Vec<Complex<$real>> = (0..m * k)
                    .map(|i| {
                        Complex::from_cartesian(
                            ((i * 7 + 1) % 13) as $real * 0.25 - 1.5,
                            ((i * 5 + 3) % 11) as $real * 0.25 - 1.25,
                        )
                    })
                    .collect();
                let b: Vec<Complex<$real>> = (0..k * n)
                    .map(|i| {
                        Complex::from_cartesian(
                            ((i * 3 + 2) % 17) as $real * 0.25 - 2.0,
                            ((i * 9 + 1) % 13) as $real * 0.25 - 1.5,
                        )
                    })
                    .collect();
                let mut c = vec![Complex::from_cartesian(3.0 as $real, -2.0 as $real); m * n];
                let alpha = Complex::from_cartesian(1.5 as $real, -0.5 as $real);
                let mut buf =
                    MemBuffer::new(gemm_scratch_req::<Complex<$real>>(m, k, n, Executor::Seq));

                let av = MatrixView::from_row_major(&a, m, k).unwrap().reverse_rows();
                let bv = MatrixView::from_row_major(&b, k, n).unwrap();
                gemm(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
                    Accum::Add,
                    alpha,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                for r in 0..m {
                    for j in 0..n {
                        let mut sum = Complex::<$real>::ZERO;
                        for p in 0..k {
                            sum = gemmstone_core::Arithmetic::mul_add(av[(r, p)], bv[(p, j)], sum);
                        }
                        let expected = Complex::from_cartesian(3.0 as $real, -2.0 as $real)
                            + KernelScalar::mul_fast(alpha, sum);
                        let diff = c[r * n + j] - expected;
                        assert!(
                            diff.abs() <= $tol,
                            "complex {m}x{k}x{n} ({r},{j}): {:?} vs {:?}",
                            c[r * n + j],
                            expected
                        );
                    }
                }
            }
        };
    }
    check_complex!(f32, 1e-3);
    check_complex!(f64, 1e-10);
}

#[cfg(not(miri))]
#[test]
fn multi_lane_parallel_gemm_matches_serial() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();
    let (m, k, n) = (100, 64, 96);
    let a: Vec<f64> = (0..m * k)
        .map(|i| ((i * 13) % 37) as f64 * 0.125 - 2.0)
        .collect();
    let b: Vec<f64> = (0..k * n)
        .map(|i| ((i * 7) % 29) as f64 * 0.125 - 1.5)
        .collect();
    let mut c_seq = vec![1.0_f64; m * n];
    let mut c_par = vec![1.0_f64; m * n];

    let av = MatrixView::from_row_major(&a, m, k).unwrap();
    let bv = MatrixView::from_row_major(&b, k, n).unwrap();

    let mut buf_seq = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));
    let mut buf_par = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, exec));

    gemm(
        av,
        bv,
        MatrixViewMut::from_row_major(&mut c_seq, m, n).unwrap(),
        Accum::Add,
        -1.0,
        Executor::Seq,
        MemStack::new(&mut buf_seq),
    )
    .unwrap();
    gemm(
        av,
        bv,
        MatrixViewMut::from_row_major(&mut c_par, m, n).unwrap(),
        Accum::Add,
        -1.0,
        exec,
        MemStack::new(&mut buf_par),
    )
    .unwrap();

    for (i, (&s, &p)) in c_seq.iter().zip(&c_par).enumerate() {
        assert!((s - p).abs() < 1e-11, "idx {i}: {s} vs {p}");
    }
}

#[test]
fn narrowing_happens_before_arithmetic_and_empty_products_skip_pointers() {
    let a = [1e100f64];
    let b = [1e-100f64];
    let mut c = [0.0f32];
    let mut buf = MemBuffer::new(gemm_mixed_scratch_req::<f32>(1, 1, 1, Executor::Seq));
    gemm_mixed::<f32>(
        MixedInput::F64(MatrixView::from_row_major(&a, 1, 1).unwrap()),
        MixedInput::F64(MatrixView::from_row_major(&b, 1, 1).unwrap()),
        MatrixViewMut::from_row_major(&mut c, 1, 1).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(c[0].is_nan());

    for (rows, cols) in [(0, 3), (3, 0)] {
        let a_empty = MatrixView::<f32>::from_row_major(&[], rows, 0).unwrap();
        let b_empty = MatrixView::<f64>::from_row_major(&[], 0, cols).unwrap();
        let c_empty = MatrixViewMut::<f64>::from_row_major(&mut [], rows, cols).unwrap();
        gemm_mixed::<f64>(
            MixedInput::F32(a_empty),
            MixedInput::F64(b_empty),
            c_empty,
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    }
}

#[test]
fn broadcast_inputs_and_split_siblings_preserve_holes() {
    let a = [2.0f32, -99.0, 3.0, -99.0, 4.0];
    let b = [5.0f64];
    let mut c = [f64::NAN; 12];
    let av = MatrixView::from_strided(&a, 4, 3, 0, 2).unwrap();
    let bv = MatrixView::from_strided(&b, 3, 3, 0, 0).unwrap();
    let cv = MatrixViewMut::from_row_major(&mut c, 4, 3).unwrap();
    let mut buf = MemBuffer::new(gemm_mixed_scratch_req::<f64>(4, 3, 3, Executor::Seq));
    gemm_mixed::<f64>(
        MixedInput::F32(av),
        MixedInput::F64(bv),
        cv,
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(c, [45.0; 12]);

    // Overlapping bounding spans with disjoint logical cells:
    let mut storage = vec![-99.0f64; 48];
    for r in 0..4 {
        for p in 0..3 {
            storage[r * 12 + p] = (r + p + 1) as f64;
        }
    }
    let rhs = [1.0; 9];
    let (left_half, right_half) =
        MatrixViewMut::from_layout(&mut storage, Layout::strided(4, 6, 12, 1).unwrap())
            .unwrap()
            .split_at_columns(3)
            .unwrap();
    let left_view = left_half.as_view();
    let shared_row = left_view.row(0).unwrap().as_slice().unwrap();
    gemm(
        left_view,
        MatrixView::from_row_major(&rhs, 3, 3).unwrap(),
        right_half,
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(shared_row, &[1.0, 2.0, 3.0]);
    for r in 0..4 {
        for j in 3..6 {
            assert_eq!(storage[r * 12 + j], (3 * r + 6) as f64);
        }
        assert!(storage[r * 12 + 6..r * 12 + 12].iter().all(|&v| v == -99.0));
    }
}

#[cfg(not(miri))]
#[test]
fn complex_gemm_conj_unit_and_neg_unit_alpha_and_multi_tile_exceeding_128() {
    let pool = ThreadPool::new(2);
    let exec = pool.executor();
    macro_rules! check {
        ($real:ty, $tol:expr) => {
            for &(m, k, n) in &[(5, 6, 7), (36, 40, 38), (140, 136, 134)] {
                let a: Vec<Complex<$real>> = (0..m * k)
                    .map(|i| {
                        Complex::from_cartesian(
                            ((i * 7 + 1) % 11) as $real * 0.25 - 1.25,
                            ((i * 5 + 3) % 9) as $real * 0.25 - 1.0,
                        )
                    })
                    .collect();
                let b: Vec<Complex<$real>> = (0..k * n)
                    .map(|i| {
                        Complex::from_cartesian(
                            ((i * 3 + 2) % 13) as $real * 0.25 - 1.5,
                            ((i * 9 + 1) % 7) as $real * 0.25 - 0.75,
                        )
                    })
                    .collect();
                let av = MatrixView::from_row_major(&a, m, k).unwrap();
                let bv = MatrixView::from_row_major(&b, k, n).unwrap();
                let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<$real>>(m, k, n, exec));
                for (cl, cr, accum, alpha) in [
                    (Conj::No, Conj::No, Accum::Replace, Complex::from_cartesian(1.0 as $real, 0.0)),
                    (Conj::Yes, Conj::No, Accum::Add, Complex::from_cartesian(-1.0 as $real, 0.0)),
                    (Conj::No, Conj::Yes, Accum::Add, Complex::from_cartesian(-1.0 as $real, 0.0)),
                    (Conj::Yes, Conj::Yes, Accum::Replace, Complex::from_cartesian(-1.0 as $real, 0.0)),
                ] {
                    let seed = Complex::from_cartesian(2.5 as $real, -1.25 as $real);
                    let mut c = vec![seed; m * n];
                    gemm_conj(
                        av,
                        cl,
                        bv,
                        cr,
                        MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
                        accum,
                        alpha,
                        exec,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();
                    // Spot-check edges & interior cells against exact scalar formula
                    for r in [0, m / 2, m - 1] {
                        for j in [0, n / 2, n - 1] {
                            let mut sum = Complex::<$real>::ZERO;
                            for p in 0..k {
                                let lv = if cl == Conj::Yes { av[(r, p)].conj() } else { av[(r, p)] };
                                let rv = if cr == Conj::Yes { bv[(p, j)].conj() } else { bv[(p, j)] };
                                sum = gemmstone_core::Arithmetic::mul_add(lv, rv, sum);
                            }
                            let expected = if accum == Accum::Add {
                                seed + KernelScalar::mul_fast(alpha, sum)
                            } else {
                                KernelScalar::mul_fast(alpha, sum)
                            };
                            let diff = c[r * n + j] - expected;
                            assert!(
                                diff.abs() <= $tol,
                                "gemm_conj {m}x{k}x{n} ({cl:?},{cr:?},{accum:?},{alpha:?}) at ({r},{j}): {:?} vs {:?}",
                                c[r * n + j],
                                expected
                            );
                        }
                    }
                }
            }
        };
    }
    check!(f32, 2e-2);
    check!(f64, 1e-10);
}

#[cfg(not(miri))]
#[test]
fn column_split_parallel_gemm_and_degenerate_shape_checks() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();
    // n > m triggers column split in parallel_gemm
    let (m, k, n) = (48, 64, 160);
    let a: Vec<f64> = (0..m * k)
        .map(|i| ((i * 11) % 31) as f64 * 0.125 - 1.5)
        .collect();
    let b: Vec<f64> = (0..k * n)
        .map(|i| ((i * 5) % 23) as f64 * 0.125 - 1.0)
        .collect();
    let mut c_seq = vec![0.5_f64; m * n];
    let mut c_par = vec![0.5_f64; m * n];
    let mut buf_seq = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));
    let mut buf_par = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, exec));
    gemm(
        MatrixView::from_row_major(&a, m, k).unwrap(),
        MatrixView::from_row_major(&b, k, n).unwrap(),
        MatrixViewMut::from_row_major(&mut c_seq, m, n).unwrap(),
        Accum::Add,
        -1.0,
        Executor::Seq,
        MemStack::new(&mut buf_seq),
    )
    .unwrap();
    gemm(
        MatrixView::from_row_major(&a, m, k).unwrap(),
        MatrixView::from_row_major(&b, k, n).unwrap(),
        MatrixViewMut::from_row_major(&mut c_par, m, n).unwrap(),
        Accum::Add,
        -1.0,
        exec,
        MemStack::new(&mut buf_par),
    )
    .unwrap();
    for (i, (&s, &p)) in c_seq.iter().zip(&c_par).enumerate() {
        assert!((s - p).abs() < 1e-11, "col-split idx {i}: {s} vs {p}");
    }

    // k == 0 Replace zeroes output, Add preserves output; mismatched shapes return ShapeError
    let mut c0 = vec![7.0_f64; 6];
    let mut b0 = MemBuffer::new(StackReq::EMPTY);
    gemm(
        MatrixView::from_row_major(&[], 2, 0).unwrap(),
        MatrixView::from_row_major(&[], 0, 3).unwrap(),
        MatrixViewMut::from_row_major(&mut c0, 2, 3).unwrap(),
        Accum::Add,
        1.0,
        Executor::Seq,
        MemStack::new(&mut b0),
    )
    .unwrap();
    assert_eq!(c0, vec![7.0; 6]);
    gemm(
        MatrixView::from_row_major(&[], 2, 0).unwrap(),
        MatrixView::from_row_major(&[], 0, 3).unwrap(),
        MatrixViewMut::from_row_major(&mut c0, 2, 3).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut b0),
    )
    .unwrap();
    assert_eq!(c0, vec![0.0; 6]);

    assert!(
        gemm(
            MatrixView::from_row_major(&[1.0_f64; 6], 2, 3).unwrap(),
            MatrixView::from_row_major(&[1.0_f64; 8], 2, 4).unwrap(),
            MatrixViewMut::from_row_major(&mut c0, 2, 3).unwrap(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut b0),
        )
        .is_err()
    );
}

#[cfg(not(miri))]
#[test]
fn gemm_256_on_work_scheduler_completes_under_cancelled_ambient_context() {
    use cauldrun_scheduler::{
        CancelToken, JobPriority, SchedulerPolicy, WorkScheduler, with_ambient_context,
    };
    use core::sync::atomic::AtomicBool;
    use std::sync::Arc;

    let (m, k, n) = (256usize, 256usize, 256usize);
    let a: Vec<f64> = (0..m * k)
        .map(|i| ((i * 17 + 3) % 31) as f64 * 0.05 - 0.75)
        .collect();
    let b: Vec<f64> = (0..k * n)
        .map(|i| ((i * 13 + 7) % 29) as f64 * 0.05 - 0.70)
        .collect();
    let mut c_ref = vec![0.0_f64; m * n];
    let mut buf_ref = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));
    gemm(
        MatrixView::from_row_major(&a, m, k).unwrap(),
        MatrixView::from_row_major(&b, k, n).unwrap(),
        MatrixViewMut::from_row_major(&mut c_ref, m, n).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut buf_ref),
    )
    .unwrap();

    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = 8;
    policy.efficiency_lanes = 0;
    let scheduler = WorkScheduler::with_policy(policy);
    let token = CancelToken::flag(Arc::new(AtomicBool::new(true)));

    let mut c_scheduler = vec![-999.0_f64; m * n];
    with_ambient_context(JobPriority::Interactive, token, || {
        let exec = scheduler.fast_executor();
        assert_eq!(exec.lanes(), 8);
        let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, exec));
        gemm(
            MatrixView::from_row_major(&a, m, k).unwrap(),
            MatrixView::from_row_major(&b, k, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c_scheduler, m, n).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
    });

    for (idx, (&got, &exp)) in c_scheduler.iter().zip(&c_ref).enumerate() {
        assert!(
            (got - exp).abs() < 1e-11,
            "256x256x256 scheduler GEMM mismatch at {idx}: {got} vs {exp}"
        );
    }
}

#[test]
fn gemm_field_slice_overflow_protection_and_gemm_shape() {
    use crate::{
        GemmShape, gemm_field_scratch_req_with_shape, gemm_field_slice, gemm_field_slice_with_shape,
    };
    use gemmstone_core::ShapeError;

    let mut empty_c: [f64; 0] = [];
    let mut b0 = MemBuffer::new(StackReq::EMPTY);
    let err = gemm_field_slice::<f64>(
        &[],
        &[],
        &mut empty_c,
        usize::MAX,
        2,
        1,
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut b0),
    )
    .unwrap_err();
    assert_eq!(
        err,
        ShapeError::DimensionOverflow {
            rows: usize::MAX,
            cols: 2
        }
    );

    let shape = GemmShape::mnk(2, 3, 4);
    assert_eq!((shape.m, shape.n, shape.k), (2, 3, 4));
    let a = [
        1.0_f64, 2.0, 3.0, 4.0, //
        5.0, 6.0, 7.0, 8.0,
    ];
    let b = [
        1.0_f64, 0.0, 2.0, //
        0.0, 1.0, -1.0, //
        2.0, 1.0, 0.0, //
        -1.0, 2.0, 1.0,
    ];
    let mut c = [0.0_f64; 6];
    let mut buf = MemBuffer::new(gemm_field_scratch_req_with_shape::<f64>(
        shape,
        Executor::Seq,
    ));
    gemm_field_slice_with_shape(
        &a,
        &b,
        &mut c,
        shape,
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    // Row 0: [1+0+6-4, 0+2+3+8, 2-2+0+4] = [3, 13, 4]
    // Row 1: [5+0+14-8, 0+6+7+16, 10-6+0+8] = [11, 29, 12]
    assert_eq!(c, [3.0, 13.0, 4.0, 11.0, 29.0, 12.0]);
}

#[test]
fn generic_field_bound_dispatches_gemm_and_gemm_conj_directly_without_gemm_scalar() {
    fn run_for_any_field<T: gemmstone_core::KernelScalar>(
        a: &[T],
        b: &[T],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<T> {
        let mut c = vec![T::ZERO; m * n];
        let req = crate::gemm_scratch_req::<T>(m, k, n, Executor::Seq);
        let mut buf = MemBuffer::new(req);
        gemm(
            MatrixView::from_row_major(a, m, k).unwrap(),
            MatrixView::from_row_major(b, k, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        gemm_conj(
            MatrixView::from_row_major(a, m, k).unwrap(),
            Conj::Yes,
            MatrixView::from_row_major(b, k, n).unwrap(),
            Conj::No,
            MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
            Accum::Add,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        c
    }

    let a_r = [2.0_f64, -1.0, 3.0, 4.0];
    let b_r = [1.0_f64, 5.0, -2.0, 0.5];
    let out_r = run_for_any_field(&a_r, &b_r, 2, 2, 2);
    // Real conj is identity, so Replace + Add doubles A * B = [[4, 9.5], [-5, 17]].
    assert_eq!(out_r, vec![8.0, 19.0, -10.0, 34.0]);

    let a_c = [Complex::new(1.0_f32, 2.0), Complex::new(3.0, -1.0)];
    let b_c = [Complex::new(2.0_f32, 0.0), Complex::new(0.0, 1.0)];
    let out_c = run_for_any_field(&a_c, &b_c, 1, 2, 1);
    // A*B = (2+4i) + (1+3i) = 3+7i; conj(A)*B = (2-4i) + (-1+3i) = 1-1i; sum = 4+6i
    assert_eq!(out_c, vec![Complex::new(4.0, 6.0)]);
}

#[test]
fn scaled_products_within_range_agree_across_layouts_and_backends() {
    use crate::{GemmBackendPolicy, GemmDispatchOptions, gemm_with_options};
    use GemmBackendPolicy::{Auto, ForceScalar, ForceSme2, ForceVector};

    // Both scaling orders stay in range even though large / small would overflow.
    let large = 2.0_f64.powi(600);
    let small = 2.0_f64.powi(-600);
    for (m, k, n) in [(8, 1, 1), (9, 1, 1), (16, 16, 16)] {
        let mut scratch = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));
        for stride in [1, 2] {
            for (x, y, alpha, expected) in [
                (large, small, 2.0, 2.0),
                (small, large, -0.5, -0.5),
                (0.25, 2.0, large, large * 0.5),
                (2.0, 0.25, small, small * 0.5),
            ] {
                let mut a = vec![0.0; m * k * stride];
                for row in a.chunks_exact_mut(k * stride) {
                    row[0] = x;
                }
                let b = vec![y; k * n];
                let left =
                    MatrixView::from_strided(&a, m, k, (k * stride) as isize, stride as isize)
                        .unwrap();
                let right = MatrixView::from_row_major(&b, k, n).unwrap();
                for backend in [Auto, ForceScalar, ForceVector, ForceSme2] {
                    let mut out = vec![f64::NAN; m * n];
                    gemm_with_options(
                        left,
                        right,
                        MatrixViewMut::from_row_major(&mut out, m, n).unwrap(),
                        Accum::Replace,
                        alpha,
                        Executor::Seq,
                        GemmDispatchOptions {
                            backend,
                            ..Default::default()
                        },
                        MemStack::new(&mut scratch),
                    )
                    .unwrap();
                    if cfg!(miri) {
                        // Miri intentionally perturbs `fma` by a few ULPs to catch non-portable exactness.
                        let tol = 32.0 * f64::EPSILON * expected.abs().max(1.0);
                        assert!(
                            out.iter().all(|&v| (v - expected).abs() <= tol),
                            "{backend:?}: {out:?} vs {expected}"
                        );
                    } else {
                        assert!(out.iter().all(|&v| v == expected), "{backend:?}: {out:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn tiny_scalar_gemm_scales_the_working_precision_dot() {
    // The tiny scalar kernel scales after the dot. Other kernels may scale
    // an operand first and have different intermediate range behavior.
    let large = 2.0_f32.powi(80);
    let small = 2.0_f32.powi(-80);
    for (x, alpha, expected) in [(large, small, f32::INFINITY), (small, large, 0.0)] {
        let input = [x];
        let operand = MatrixView::from_row_major(&input, 1, 1).unwrap();
        let mut out = [f32::NAN];
        gemm(
            operand,
            operand,
            MatrixViewMut::from_row_major(&mut out, 1, 1).unwrap(),
            Accum::Replace,
            alpha,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        assert_eq!(out, [expected]);
    }
}

#[test]
fn mixed_and_conjugated_gemm_apply_alpha_once_with_empty_scratch() {
    let a = [3.0; 9];
    let mut out = [2.0; 9];
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    gemm_mixed(
        MixedInput::F64(MatrixView::from_row_major(&a, 9, 1).unwrap()),
        MixedInput::F32(MatrixView::from_row_major(&[0.25], 1, 1).unwrap()),
        MatrixViewMut::from_row_major(&mut out, 9, 1).unwrap(),
        Accum::Add,
        2.0_f64,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(out, [3.5; 9]);

    let x = Complex::new(3.0_f32, 4.0);
    let mut out = [Complex::default(); 9];
    gemm_conj(
        MatrixView::from_row_major(&[x; 9], 9, 1).unwrap(),
        Conj::Yes,
        MatrixView::from_row_major(&[Complex::new(0.25, 0.0)], 1, 1).unwrap(),
        Conj::No,
        MatrixViewMut::from_row_major(&mut out, 9, 1).unwrap(),
        Accum::Replace,
        Complex::new(2.0, 1.0),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(out, [Complex::new(2.5, -1.25); 9]);
}

#[test]
fn zero_scale_and_empty_depth_skip_nonfinite_arithmetic() {
    for (depth, alpha) in [(2, 0.0_f64), (0, f64::INFINITY)] {
        let input = [f64::NAN; 2];
        for (accum, expected) in [(Accum::Replace, 0.0), (Accum::Add, 3.0)] {
            let mut out = [3.0];
            gemm(
                MatrixView::from_row_major(&input[..depth], 1, depth).unwrap(),
                MatrixView::from_row_major(&input[..depth], depth, 1).unwrap(),
                MatrixViewMut::from_row_major(&mut out, 1, 1).unwrap(),
                accum,
                alpha,
                Executor::Seq,
                MemStack::new(&mut []),
            )
            .unwrap();
            assert_eq!(out, [expected]);
        }
    }
}

#[cfg(not(miri))]
#[test]
fn uneven_lane_splits_cover_every_mixed_output_once() {
    let pool = ThreadPool::new(3);
    let exec = pool.executor();

    for (m, k, n) in [(129, 97, 81), (81, 97, 129)] {
        let a: Vec<_> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<_> = (0..k * n).map(|i| (i % 11) as f64 - 5.0).collect();
        let mut c = vec![2.0_f64; m * n];
        let mut buf = MemBuffer::new(gemm_mixed_scratch_req::<f64>(m, k, n, exec));

        gemm_mixed(
            MixedInput::F32(MatrixView::from_row_major(&a, m, k).unwrap()),
            MixedInput::F64(MatrixView::from_col_major(&b, k, n).unwrap()),
            MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
            Accum::Add,
            -0.5,
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();

        for i in 0..m {
            for j in 0..n {
                let dot: f64 = (0..k).map(|p| f64::from(a[i * k + p]) * b[j * k + p]).sum();
                assert_eq!(c[i * n + j], 2.0 - 0.5 * dot);
            }
        }
    }
}

#[test]
fn trsm_single_rhs_col_major_above_block_matches_below_block_on_subnormals() {
    use crate::{trsm, trsm_scratch_req};
    use gemmstone_core::{ConjTrans, Diag, OpSide, Side};

    // Exercise `m = 70 > TRSM_BLOCK (64)` single-RHS col-major TRSM across all four
    // `(Side, ConjTrans)` arms with a diagonal `4.0` and a small RHS near `MIN_POSITIVE`
    // so `x[j] / 4.0` produces a non-zero subnormal, matching `m <= 64` reciprocal handling.
    let m = 70usize;
    let mut a = vec![0.0_f64; m * m];
    for i in 0..m {
        a[i * m + i] = 4.0;
    }
    let a_view = MatrixView::from_col_major(&a, m, m).unwrap();
    let req = trsm_scratch_req::<f64>(OpSide::Left, m, 1, Executor::Seq);
    let mut buf = MemBuffer::new(req);

    for (side, trans) in [
        (Side::Lower, ConjTrans::NoTrans),
        (Side::Upper, ConjTrans::NoTrans),
        (Side::Upper, ConjTrans::Trans),
        (Side::Lower, ConjTrans::ConjTrans),
    ] {
        let mut b = vec![f64::MIN_POSITIVE; m];
        b[0] = 8.0;
        let b_view = MatrixViewMut::from_col_major(&mut b, m, 1).unwrap();
        trsm(
            OpSide::Left,
            side,
            Diag::NonUnit,
            trans,
            a_view,
            b_view,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert_eq!(b[0], 2.0);
        assert!(b[1..].iter().all(|&v| v.is_finite() && v > 0.0));
    }
}
