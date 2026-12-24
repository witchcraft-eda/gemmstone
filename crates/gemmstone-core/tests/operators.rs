use gemmstone_core::{
    Accum, ConjTrans, Executor, LinOp, MatrixView, MatrixViewMut, MemBuffer, MemStack, Scratch,
    SolveError, StackReq, VectorView, VectorViewMut,
};

#[test]
fn operator_applies_scale_before_rounding_the_product() {
    let a = MatrixView::from_row_major(&[f64::MAX], 1, 1).unwrap();
    let mut y = [0.0];
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    a.apply(
        VectorView::from_slice(&[2.0]),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        0.5,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(y, [f64::MAX]);
}

#[test]
fn transpose_accepts_multiple_right_hand_sides() {
    let a = MatrixView::from_row_major(&[2.0_f64, 3.0], 1, 2).unwrap();
    let x = MatrixView::from_row_major(&[5., 7.], 1, 2).unwrap();
    let mut y = [1.; 4];
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    a.apply_block(
        ConjTrans::Trans,
        x,
        MatrixViewMut::from_row_major(&mut y, 2, 2).unwrap(),
        Accum::Add,
        1.,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(y, [11., 15., 16., 22.]);
}

#[test]
fn fixed_and_growable_scratch_have_explicit_capacity_behavior() {
    let req = StackReq::new::<f64>(128);
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    assert!(matches!(
        Scratch::Fixed(MemStack::new(&mut buf)).try_as_stack(req),
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert!(
        Scratch::Growable(&mut buf)
            .try_as_stack(req)
            .unwrap()
            .can_hold(req)
    );
    assert!(
        Scratch::Fixed(MemStack::new(&mut buf))
            .try_as_stack(req)
            .is_ok()
    );
}
