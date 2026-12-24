use gemmstone_core::{
    Complex64, ConjTrans, Diag, Executor::Seq, MemBuffer, Scratch, Side, StackReq,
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
}
