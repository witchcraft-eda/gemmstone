//! Integration tests for storage orders, padded layouts, adjoints, triangular solves, and
//! structured matrix views.

use gemmstone_core::{
    Accum, Complex64, ConjTrans, Diag, Executor::Seq, LinOp, MemBuffer, MemStack, Scratch, Side,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_matrix::{Mat, mat};

#[test]
fn explicit_storage_orders_and_padded_layouts() {
    let mut m = mat![[1, 2, 3], [4, 5, 6]];
    assert_eq!(m.as_col_major_slice().unwrap(), [1, 4, 2, 5, 3, 6]);
    assert!(m.as_row_major_slice().is_none());
    m.as_col_major_slice_mut().unwrap()[2] = 8;
    let r = Mat::from_row_major_vec(2, 3, vec![1, 8, 3, 4, 5, 6]).unwrap();
    assert_eq!(r, m);
    assert_eq!(
        Mat::from_col_major_vec(2, 3, vec![1, 4, 8, 5, 3, 6]).unwrap(),
        m
    );
    assert!(
        Mat::<f64>::zeros_col_major_padded(2, 3, 4)
            .unwrap()
            .as_col_major_slice()
            .is_none()
    );
    assert!(
        Mat::<f64>::zeros_padded(3, 2, 3)
            .unwrap()
            .as_row_major_slice()
            .is_none()
    );
    m.resize_and_copy_from(r.view());
    assert_eq!(m.as_col_major_slice().unwrap(), [1, 4, 8, 5, 3, 6]);
}

#[test]
fn adjoint_multiplies_without_materializing_the_input() {
    let c = Complex64::from_cartesian;
    let a = mat![
        [c(1., 2.), c(3., 1.), c(-1., 0.)],
        [c(1., 0.), c(2., -3.), c(4., 0.)]
    ];
    assert_eq!(a.adjoint().adjoint().to_owned(), a);
    let gram = &a * a.adjoint();
    assert_eq!(gram[(0, 0)], c(16., 0.));
    assert_eq!(gram[(0, 1)], c(-0., 13.));
    assert_eq!(gram.self_adjoint(Side::Lower).unwrap().to_owned(), gram);
    assert!(a.triangular(Side::Upper, Diag::Unit).is_err());
}

#[test]
fn implicit_triangle_and_diagonal_ignore_nan() {
    let a = mat![[f64::NAN, f64::NAN], [2., f64::NAN]];
    let mut b = mat![[2.], [7.]];
    let lower = a.triangular(Side::Lower, Diag::Unit).unwrap();
    assert_eq!(lower.get(0, 0), Some(1.));
    assert_eq!(lower.get(0, 1), Some(0.));
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    lower
        .solve_in_place(
            b.view_mut(),
            ConjTrans::NoTrans,
            Seq,
            Scratch::Growable(&mut buf),
        )
        .unwrap();
    assert_eq!(b, mat![[2.], [3.]]);

    // Right-side triangular solve X * L = B.
    #[cfg(feature = "kernels")]
    {
        let mut rhs_right = mat![[5.0_f64, 2.0]];
        lower
            .solve_right_in_place(
                rhs_right.view_mut(),
                ConjTrans::NoTrans,
                Seq,
                Scratch::Growable(&mut buf),
            )
            .unwrap();
        assert_eq!(rhs_right, mat![[1.0_f64, 2.0]]);
    }

    // TriangularView, SelfAdjointView, and OpView implement LinOp.
    let mut y = [0.0_f64; 2];
    let mut stack_buf = MemBuffer::new(StackReq::EMPTY);
    lower
        .apply(
            VectorView::from_slice(&[2.0, 3.0]),
            VectorViewMut::from_slice(&mut y),
            Accum::Replace,
            1.0,
            Seq,
            MemStack::new(&mut stack_buf),
        )
        .unwrap();
    assert_eq!(y, [2.0, 7.0]);

    let c = Complex64::new;
    let h = mat![
        [c(3.0, 99.0), c(f64::NAN, f64::NAN)],
        [c(1.0, 2.0), c(4.0, -99.0)]
    ];
    let sa = h.self_adjoint(Side::Lower).unwrap();
    let mut yh = [c(0.0, 0.0); 2];
    sa.apply(
        VectorView::from_slice(&[c(1.0, 0.0), c(0.0, 1.0)]),
        VectorViewMut::from_slice(&mut yh),
        Accum::Replace,
        c(1.0, 0.0),
        Seq,
        MemStack::new(&mut stack_buf),
    )
    .unwrap();
    // H = [[3, 1-2i], [1+2i, 4]] -> H * [1, i]^T = [3 + (1-2i)i, (1+2i) + 4i] = [5+i, 1+6i]
    assert_eq!(yh, [c(5.0, 1.0), c(1.0, 6.0)]);

    let adj = h.adjoint();
    let mut ya = [c(0.0, 0.0); 2];
    let b2 = mat![[c(1.0, 1.0), c(2.0, -1.0)], [c(0.0, 3.0), c(4.0, 0.0)]];
    b2.adjoint()
        .apply(
            VectorView::from_slice(&[c(1.0, 0.0), c(0.0, 1.0)]),
            VectorViewMut::from_slice(&mut ya),
            Accum::Replace,
            c(1.0, 0.0),
            Seq,
            MemStack::new(&mut stack_buf),
        )
        .unwrap();
    let expected = b2.adjoint() * &gemmstone_matrix::col![c(1.0, 0.0), c(0.0, 1.0)];
    assert_eq!(ya, [expected[0], expected[1]]);
    let _ = adj;
}
