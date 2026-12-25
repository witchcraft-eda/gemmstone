//! Regression tests for range handling and pattern ownership.
use gemmstone_core::StructureError;
use gemmstone_sparse::{
    Accum, Complex, CompressedMat, ConjTrans, Coo, KernelScalar, MatrixView, MatrixViewMut,
    VectorView, VectorViewMut, spmm, spmv, spmv_real_complex,
};

fn both_orders<T: KernelScalar>(a: Coo<T, u32>) -> [CompressedMat<T, u32>; 2] {
    [
        a.clone().compile_csr().unwrap().0,
        a.compile_csc().unwrap().0,
    ]
}

#[test]
fn stamps_reject_foreign_patterns_before_modifying_values() {
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(1, 0, 2.0);
    coo.push(0, 1, 1.0);
    let (a, map) = coo.clone().compile_csc().unwrap();
    let (csr, _) = coo.compile_csr().unwrap();
    let slot = map.slot(0);
    let mut copy = a.clone();
    copy.try_stamp(slot, 3.0).unwrap();
    assert_eq!(copy.to_dense()[(1, 0)], 5.0);

    // Same compressed arrays, different shape. The minor dimension is not
    // encoded in either the lane pointers or the minor indices.
    let mut taller = Coo::<f64, u32>::new(3, 2);
    taller.push(1, 0, 2.0);
    taller.push(0, 1, 1.0);
    let mut other = Coo::<f64, u32>::new(2, 2);
    other.push(0, 0, 2.0);
    other.push(1, 1, 1.0);
    for mut bad in [
        csr,
        a.into_transpose(),
        taller.compile_csc().unwrap().0,
        other.compile_csc().unwrap().0,
    ] {
        let before = bad.clone();
        assert_eq!(
            bad.try_stamp(slot, 100.0),
            Err(StructureError::ForeignStampSlot)
        );
        assert_eq!(bad, before);
    }
}

#[test]
#[should_panic(expected = "slot belongs to a different sparse pattern")]
fn infallible_stamp_rejects_transposed_slots() {
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(1, 0, 2.0);
    let (a, map) = coo.compile_csc().unwrap();
    a.into_transpose().stamp(map.slot(0), 1.0);
}

#[test]
fn duplicate_compilation_retains_residuals_and_original_triplet_offsets() {
    let mut a = Coo::<f64, u32>::new(2, 2);
    a.push(0, 0, 1e16);
    a.push(1, 1, f64::MAX);
    a.push(0, 0, 1.0);
    a.push(1, 1, f64::MAX);
    a.push(0, 0, -1e16);
    a.push(1, 1, -f64::MAX);
    for (mat, map) in [a.clone().compile_csr().unwrap(), a.compile_csc().unwrap()] {
        assert_eq!(mat.values(), &[1.0, f64::MAX]);
        for i in 0..6 {
            assert_eq!(map.slot(i), map.slot(i % 2));
        }
    }

    let mut z = Coo::<Complex<f32>, u32>::new(1, 1);
    let c = Complex::from_cartesian;
    for v in [c(1e20, 1e20), c(1.0, -2.0), c(-1e20, -1e20)] {
        z.push(0, 0, v);
    }
    assert_eq!(z.compile_csr().unwrap().0.values(), &[c(1.0, -2.0)]);
}

#[test]
fn spmv_preserves_range_and_scales_even_empty_rows() {
    let mut a = Coo::new(130, 2);
    a.push(0, 0, 0.25_f64);
    a.push(128, 0, 0.25);
    a.push(129, 0, -0.25);
    a.push(129, 1, 0.25);
    let input = [1e308, 99.0, 1e308];
    let x = VectorView::from_strided(&input, 2, 2).unwrap();
    for mat in both_orders(a) {
        for accum in [Accum::Add, Accum::Replace] {
            for alpha in [2.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                let mut out = [3.0; 260];
                let y = VectorViewMut::from_strided(&mut out, 130, 2).unwrap();
                spmv(mat.as_view(), ConjTrans::NoTrans, x, y, accum, alpha).unwrap();
                assert!(out.iter().skip(1).step_by(2).all(|&v| v == 3.0));
                if alpha.is_finite() {
                    let untouched = if accum == Accum::Add { 3.0 } else { 0.0 };
                    assert_eq!((out[0], out[256]), (5e307, 5e307));
                    assert_eq!((out[2], out[258]), (untouched, untouched));
                } else {
                    if alpha.is_nan() {
                        assert!(out[0].is_nan() && out[256].is_nan());
                    } else {
                        assert_eq!((out[0], out[256]), (alpha, alpha));
                    }
                    assert!(out[2].is_nan() && out[258].is_nan());
                }
            }
        }
    }
}

#[test]
fn spmm_avoids_premature_scaling_for_all_dense_layouts() {
    for (v, x, alpha, expected) in [
        (1e308_f64, 0.25, 2.0, 5e307),
        (0.25, 1e308, 2.0, 5e307),
        (1e-200, 1e200, 1e-200, 1e-200),
        (1e200, 1e-200, 1e-200, 1e-200),
        (1e-200, 1e-200, 1e200, 1e-200),
        (1e200, 1e200, 1e-200, 1e200),
    ] {
        let mut a = Coo::new(1, 2);
        a.push(0, 0, v);
        for mat in both_orders(a) {
            for (rs, cs) in [(2, 1), (1, 2), (5, 2)] {
                let mut buf = [0.0; 8];
                let mut out = MatrixViewMut::from_strided(&mut buf, 2, 2, rs, cs).unwrap();
                let input = [x, -x];
                spmm(
                    mat.as_view(),
                    ConjTrans::Trans,
                    MatrixView::from_row_major(&input, 1, 2).unwrap(),
                    out.reborrow(),
                    Accum::Replace,
                    alpha,
                )
                .unwrap();
                assert!((out[(0, 0)] / expected - 1.0).abs() <= 2.0 * f64::EPSILON);
                assert_eq!(out[(0, 1)], -out[(0, 0)]);
                assert_eq!(out[(1, 0)], 0.0);
            }
        }
    }
}

#[test]
fn complex_and_mixed_spmv_preserve_phase_and_finite_results() {
    let c = Complex::<f32>::from_cartesian;
    let input = [c(f32::MAX, 0.0)];
    let x = VectorView::from_slice(&input);
    let alpha = c(0.0, 2.0);
    let trans = ConjTrans::ConjTrans;
    let mut a = Coo::new(1, 2);
    a.push(0, 0, c(0.0, 0.25));
    for mat in both_orders(a) {
        let mut y = [c(1.0, 3.0); 2];
        spmv(
            mat.as_view(),
            trans,
            x,
            VectorViewMut::from_slice(&mut y),
            Accum::Add,
            alpha,
        )
        .unwrap();
        assert_eq!(y, [c(f32::MAX * 0.5, 3.0), c(1.0, 3.0)]);
    }
    let mut r = Coo::new(1, 2);
    r.push(0, 0, 0.25);
    for mat in both_orders(r) {
        let mut y = [c(1.0, 3.0); 2];
        spmv_real_complex(
            mat.as_view(),
            trans,
            x,
            VectorViewMut::from_slice(&mut y),
            Accum::Add,
            alpha,
        )
        .unwrap();
        assert_eq!(y, [c(1.0, f32::MAX * 0.5), c(1.0, 3.0)]);
        spmv_real_complex(
            mat.as_view(),
            trans,
            x,
            VectorViewMut::from_slice(&mut y),
            Accum::Add,
            c(f32::INFINITY, 0.0),
        )
        .unwrap();
        assert_eq!(y[0], c(f32::INFINITY, f32::MAX * 0.5));
        assert!(y[1].re.is_nan() && y[1].im.is_nan());
    }
}

#[test]
fn spmm_add_applies_infinity_to_the_completed_dot_for_each_rhs() {
    let mut a = Coo::new(2, 2);
    a.push(0, 0, 1.0_f64);
    a.push(0, 1, -1.0);
    for mat in both_orders(a) {
        for (rs, cs) in [(2, 1), (1, 2)] {
            let mut out = [3.0; 4];
            let mut y = MatrixViewMut::from_strided(&mut out, 2, 2, rs, cs).unwrap();
            spmm(
                mat.as_view(),
                ConjTrans::NoTrans,
                MatrixView::from_row_major(&[2.0, 1.0, 1.0, 1.0], 2, 2).unwrap(),
                y.reborrow(),
                Accum::Add,
                f64::INFINITY,
            )
            .unwrap();
            assert_eq!(y[(0, 0)], f64::INFINITY);
            assert!(y[(0, 1)].is_nan());
            assert!(y[(1, 0)].is_nan() && y[(1, 1)].is_nan());
        }
    }
}

#[test]
fn scaled_reduction_protects_the_whole_row_in_sparse_and_dense_operators() {
    use gemmstone_sparse::{Executor, LinOp, MemStack};
    for (n, v, alpha, expected) in [
        (8, 6e153_f64, 0.25, 7.2e307),
        (4, 2.0_f64.powi(-500), 2.0_f64.powi(-76), f64::from_bits(1)),
    ] {
        let values = vec![v; n];
        let mut a = Coo::new(1, n);
        for col in 0..n {
            a.push(0, col, v);
        }
        let dense = MatrixView::from_row_major(&values, 1, n).unwrap();
        let [csr, csc] = both_orders(a);
        for op in [&dense as &dyn LinOp<f64>, &csr, &csc] {
            let mut out = [0.0];
            op.apply(
                VectorView::from_slice(&values),
                VectorViewMut::from_slice(&mut out),
                Accum::Replace,
                alpha,
                Executor::Seq,
                MemStack::new(&mut []),
            )
            .unwrap();
            assert!((out[0] / expected - 1.0).abs() <= f64::EPSILON, "{out:?}");
        }
    }
}

#[test]
fn cached_bounds_invalidate_on_mutation_and_preserve_extended_range() {
    use gemmstone_sparse::{Executor, MemStack, spmv_with_executor};

    let mut coo = Coo::<f64, u32>::new(1, 4);
    for col in 0..4 {
        coo.push(0, col, 1.0);
    }
    let (mut mat, map) = coo.compile_csr().unwrap();
    let x = [6e153_f64; 4];
    let mut y = [0.0_f64; 1];

    // Warm the cached bounds with ordinary values in [1.0, 1.0].
    spmv_with_executor(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&[1.0; 4]),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        0.25,
        Executor::Seq,
    )
    .unwrap();
    assert_eq!(y[0], 1.0);

    // Mutating via `values_mut` must invalidate cached bounds so extreme values trigger
    // extended-range accumulation instead of overflowing to infinity.
    mat.values_mut().fill(6e153_f64);
    spmv_with_executor(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        0.25,
        Executor::Seq,
    )
    .unwrap();
    let expected = 3.6e307_f64;
    assert!(
        (y[0] / expected - 1.0).abs() <= f64::EPSILON,
        "got {:?}, expected {expected:?}",
        y[0]
    );

    // Same check for `PatternValues` mutated via `try_stamp`.
    let mut pv = mat.pattern().filled(1.0_f64);
    spmv_with_executor(
        pv.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&[1.0; 4]),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        0.25,
        Executor::Seq,
    )
    .unwrap();
    assert_eq!(y[0], 1.0);

    for k in 0..4 {
        pv.try_stamp(map.slot(k), 6e153_f64 - 1.0).unwrap();
    }
    spmv_with_executor(
        pv.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        0.25,
        Executor::Seq,
    )
    .unwrap();
    assert!(
        (y[0] / expected - 1.0).abs() <= f64::EPSILON,
        "PatternValues got {:?}, expected {expected:?}",
        y[0]
    );
    let _ = MemStack::new(&mut []);
}
