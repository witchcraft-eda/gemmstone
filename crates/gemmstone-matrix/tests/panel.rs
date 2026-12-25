//! Integration tests for strided panel BLAS-1 and BLAS-2 kernels (`axpy`, `scal`, `ger`, `gemv`).

use gemmstone_core::{Accum, Complex64, ConjTrans, VectorView, VectorViewMut};
use gemmstone_kernels::{Conj, axpy, gemv, ger, scal};
use gemmstone_matrix::{Mat, mat};

#[test]
fn packed_and_strided_gemv_have_identical_reduction_order() {
    for m in [0, 1, 7, 8, 15, 16, 19, 129] {
        let a = Mat::from_fn(m, 17, |i, j| ((i * 13 + j * 3) as f32).sin());
        let b = Mat::from_fn_row_major(m, 17, |i, j| a[(i, j)]);
        let x = std::array::from_fn::<_, 17, _>(|i| (i as f32).cos());
        let run = |a: &Mat<f32>| {
            let mut y = vec![2.; m];
            gemv(
                a.view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Add,
                0.5,
            )
            .unwrap();
            y
        };
        let y = run(&a);
        assert_eq!(y, run(&b));
        for (i, &v) in y.iter().enumerate() {
            let sum = (0..17).fold(0.0, |s, j| a[(i, j)].mul_add(x[j], s));
            assert_eq!(v, 2. + sum * 0.5);
        }

        // Transpose of column-major hits the row-major fast path; verify bit-identical match.
        let mut yt_col = vec![1.0_f32; 17];
        let mut yt_row = vec![1.0_f32; 17];
        let xm: Vec<f32> = (0..m).map(|i| (i as f32).sin()).collect();
        gemv(
            a.view(),
            ConjTrans::Trans,
            VectorView::from_slice(&xm),
            VectorViewMut::from_slice(&mut yt_col),
            Accum::Add,
            0.25,
        )
        .unwrap();
        gemv(
            b.view(),
            ConjTrans::Trans,
            VectorView::from_slice(&xm),
            VectorViewMut::from_slice(&mut yt_row),
            Accum::Add,
            0.25,
        )
        .unwrap();
        assert_eq!(yt_col, yt_row);
    }
}
#[test]
fn updates_and_implicit_conjugation() {
    let c = Complex64::from_cartesian;
    let mut a = Mat::zeros(9, 3);
    let x = [c(2., 1.); 9];
    let y = [c(1., 2.); 3];
    ger(
        c(1., 0.),
        VectorView::from_slice(&x),
        VectorView::from_slice(&y),
        Conj::Yes,
        a.view_mut(),
    )
    .unwrap();
    assert_eq!(a[(8, 2)], c(4., -3.));
    let mut z = [c(0., 0.); 3];
    gemv(
        a.view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut z),
        Accum::Replace,
        c(1., 0.),
    )
    .unwrap();
    assert_eq!(z, [c(45., 90.); 3]);
    let mut b = mat![[1., 2., 3.], [4., 5., 6.]];
    scal(2., b.view_mut().row_mut(1).unwrap());
    axpy(
        -1.,
        VectorView::from_slice(&[1., 2., 3.]),
        b.view_mut().row_mut(1).unwrap(),
    )
    .unwrap();
    assert_eq!(b, mat![[1., 2., 3.], [7., 8., 9.]]);
    assert!(
        axpy(
            2.,
            VectorView::from_slice(&[1.]),
            b.view_mut().row_mut(1).unwrap()
        )
        .is_err()
    );
}
