//! Integration tests for linear operators, preconditioners, combinators, and scratch policies.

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
    let Err(err) = Scratch::Fixed(MemStack::new(&mut buf)).try_as_stack(req) else {
        panic!("expected fixed scratch overflow error");
    };
    assert!(matches!(
        SolveError::from(err),
        SolveError::InsufficientScratch { .. }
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

#[test]
fn closure_and_algebraic_linop_combinators_match_matrix_identities() {
    use gemmstone_core::{
        Block2x2Op, Complex64, ComposedOp, FnLinOp, Magnitude, ScaledOp, ShiftedOp, SumOp,
        TransposeOp,
    };

    let exec = Executor::Seq;

    // 1. FnLinOp (Replace/Add/scale) + with_adjoint on a rectangular 2x3 operator.
    let f_op = FnLinOp::<f64, _>::new(2, 3, |x, mut y| {
        y[0] = x[0] + 2.0 * x[1] - x[2];
        y[1] = 3.0 * x[0] + x[2];
        Ok(())
    })
    .with_adjoint(|x, mut y| {
        y[0] = x[0] + 3.0 * x[1];
        y[1] = 2.0 * x[0];
        y[2] = -x[0] + x[1];
        Ok(())
    });

    let mut buf = MemBuffer::new(f_op.apply_scratch_req(exec));
    let mut y = [10.0, 20.0];
    f_op.apply(
        VectorView::from_slice(&[1.0, 2.0, 3.0]),
        VectorViewMut::from_slice(&mut y),
        Accum::Add,
        0.5,
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    // A*x = [2, 6]; y = [10, 20] + 0.5*[2, 6] = [11, 23]
    assert_eq!(y, [11.0, 23.0]);

    let mut yt = [0.0; 3];
    f_op.apply_trans(
        ConjTrans::Trans,
        VectorView::from_slice(&[2.0, 4.0]),
        VectorViewMut::from_slice(&mut yt),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(yt, [14.0, 4.0, 2.0]);

    // 2. ShiftedOp (A - sigma I), ScaledOp, SumOp, ComposedOp, TransposeOp on complex 2x2 matrices.
    let z = Complex64::new;
    let a_data = [z(2.0, 1.0), z(0.0, -1.0), z(1.0, 0.0), z(3.0, -2.0)];
    let b_data = [z(1.0, 0.0), z(2.0, 1.0), z(-1.0, 1.0), z(0.0, 1.0)];
    let a = MatrixView::from_row_major(&a_data, 2, 2).unwrap();
    let b = MatrixView::from_row_major(&b_data, 2, 2).unwrap();

    let shifted = ShiftedOp::try_sub_shift(a, z(1.0, 2.0)).unwrap();
    let scaled = ScaledOp::new(z(2.0, -1.0), shifted);
    let sum = SumOp::try_weighted(scaled, z(0.5, 0.5), b).unwrap();
    let comp = ComposedOp::try_new(sum, TransposeOp::adjoint(b)).unwrap();

    let mut cbuf = MemBuffer::new(comp.apply_scratch_req(exec));
    let x = [z(1.0, -1.0), z(2.0, 3.0)];
    let mut y_comp = [z(0.0, 0.0); 2];
    comp.apply_trans(
        ConjTrans::ConjTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y_comp),
        Accum::Replace,
        z(1.0, 0.0),
        exec,
        MemStack::new(&mut cbuf),
    )
    .unwrap();

    // Verify adjoint identity: <comp * u, v> == <u, comp^H * v>
    let u = [z(-1.0, 2.0), z(0.5, -1.5)];
    let mut comp_u = [z(0.0, 0.0); 2];
    comp.apply(
        VectorView::from_slice(&u),
        VectorViewMut::from_slice(&mut comp_u),
        Accum::Replace,
        z(1.0, 0.0),
        exec,
        MemStack::new(&mut cbuf),
    )
    .unwrap();
    let lhs = comp_u[0].conj() * x[0] + comp_u[1].conj() * x[1];
    let rhs = u[0].conj() * y_comp[0] + u[1].conj() * y_comp[1];
    assert!((lhs - rhs).abs() < 1e-12);

    // 3. Block2x2Op [[A, B], [C, D]] forward & adjoint.
    let blk_a = MatrixView::from_row_major(&[2.0_f64, 1.0, 0.0, 3.0], 2, 2).unwrap();
    let blk_b = MatrixView::from_row_major(&[1.0_f64, -1.0], 2, 1).unwrap();
    let blk_c = MatrixView::from_row_major(&[4.0_f64, 2.0], 1, 2).unwrap();
    let blk_d = MatrixView::from_row_major(&[5.0_f64], 1, 1).unwrap();
    let blk = Block2x2Op::try_new(blk_a, blk_b, blk_c, blk_d).unwrap();
    assert_eq!((blk.nrows(), blk.ncols()), (3, 3));

    let mut bbuf = MemBuffer::new(blk.apply_scratch_req(exec));
    let mut by = [0.0_f64; 3];
    blk.apply(
        VectorView::from_slice(&[1.0, 2.0, 3.0]),
        VectorViewMut::from_slice(&mut by),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut bbuf),
    )
    .unwrap();
    assert_eq!(by, [7.0, 3.0, 23.0]);

    let mut byt = [0.0_f64; 3];
    blk.apply_trans(
        ConjTrans::Trans,
        VectorView::from_slice(&[1.0, 2.0, 3.0]),
        VectorViewMut::from_slice(&mut byt),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut bbuf),
    )
    .unwrap();
    assert_eq!(byt, [14.0, 13.0, 14.0]);

    // Dimension mismatches rejected cleanly at construction.
    assert!(matches!(
        ShiftedOp::try_new(blk_b, 1.0),
        Err(SolveError::NonSquare)
    ));
    assert!(matches!(
        ComposedOp::try_new(blk_b, blk_a),
        Err(SolveError::DimensionMismatch { .. })
    ));
}

#[test]
fn preconditioner_closure_and_combinators_apply_and_check_scratch() {
    use gemmstone_core::{
        AdditivePreconditioner, CompositePreconditioner, FnPreconditioner, Preconditioner,
        ScaledPreconditioner,
    };

    let exec = Executor::Seq;
    let p1 = FnPreconditioner::symmetric(2, |r, mut z| {
        z[0] = 0.5 * r[0];
        z[1] = 0.25 * r[1];
        Ok(())
    });
    let p2 = FnPreconditioner::new(2, |r, mut z| {
        z[0] = r[0] + r[1];
        z[1] = 2.0 * r[1];
        Ok(())
    });

    let add = AdditivePreconditioner::try_new(&p1, &p2).unwrap();
    let comp = CompositePreconditioner::try_new(&p1, &p2).unwrap();
    let scaled = ScaledPreconditioner::new(2.0, &comp);

    let mut buf = MemBuffer::new(
        add.apply_scratch_req(exec)
            .or(scaled.apply_scratch_req(exec)),
    );
    let r = [4.0_f64, 8.0];
    let mut z_add = [0.0; 2];
    add.apply(
        VectorView::from_slice(&r),
        VectorViewMut::from_slice(&mut z_add),
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    // p1(r) = [2, 2], p2(r) = [12, 16] => [14, 18]
    assert_eq!(z_add, [14.0, 18.0]);

    let mut z_comp = [0.0; 2];
    scaled
        .apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z_comp),
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
    // p1(r) = [2, 2], p2([2, 2]) = [4, 4], *2 = [8, 8]
    assert_eq!(z_comp, [8.0, 8.0]);

    // Undersized scratch fails cleanly without panicking.
    let mut empty = MemBuffer::new(StackReq::EMPTY);
    let err = add
        .apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z_add),
            exec,
            MemStack::new(&mut empty),
        )
        .unwrap_err();
    assert!(matches!(err, SolveError::InsufficientScratch { .. }));
}
