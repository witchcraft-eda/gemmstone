use gemmstone_core::{Complex64, Executor, MemBuffer, MemStack, Scratch, SolveError, StackReq};
use gemmstone_matrix::{Mat, ShapeError, col, mat};

#[test]
fn elementwise_operators_share_the_checked_arithmetic() {
    let a = mat![[1.0, 3.0]];
    let b = mat![[2.0, 1.0]];
    assert_eq!(a.try_add(&b).unwrap(), &a + &b);
    assert_eq!(a.try_sub(&b).unwrap(), a.clone() - b);

    let x = col![1.0, 3.0];
    let y = col![2.0, 1.0];
    assert_eq!(x.try_add(&y).unwrap(), &x + y.clone());
    assert_eq!(x.try_sub(&y).unwrap(), x.clone() - &y);

    assert_eq!(
        a.try_add(&mat![[1.0], [3.0]]),
        Err(ShapeError::ShapeMismatch {
            expected: (1, 2),
            actual: (2, 1),
        })
    );
    assert_eq!(
        x.try_sub(&col![1.0]),
        Err(ShapeError::ShapeMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
}

#[test]
fn adjoint_product_overwrites_padded_output_with_fixed_scratch() {
    let z = Complex64::new;
    let a = mat![[z(1., 2.), z(3., -4.)]];
    let mut out = Mat::zeros_padded(2, 2, 5).unwrap();
    out.view_mut().fill(z(f64::NAN, 1.));

    let lhs = a.adjoint();
    let exec = Executor::Seq;
    let mut buf = MemBuffer::new(lhs.mul_scratch_req(2, exec));
    lhs.try_mul_into(
        a.view().into(),
        out.view_mut(),
        exec,
        MemStack::new(&mut buf).into(),
    )
    .unwrap();

    assert_eq!(
        out,
        mat![[z(5., 0.), z(-5., -10.)], [z(-5., 10.), z(25., 0.)]]
    );
}

#[test]
fn empty_inner_dimension_clears_previous_results() {
    let a = Mat::<f64>::zeros(2, 0);
    let b = Mat::zeros(0, 3);
    let mut out = Mat::from_fn(2, 3, |_, _| f64::NAN);

    a.try_mul_into(
        b.view(),
        out.view_mut(),
        Executor::Seq,
        Scratch::Fixed(MemStack::new(&mut [])),
    )
    .unwrap();

    assert_eq!(out, Mat::zeros(2, 3));
}

#[test]
fn invalid_product_preserves_output_and_does_not_grow_scratch() {
    let a = mat![[1., 2.]];
    let b = mat![[3.], [4.]];
    let mut out = mat![[9., 8.]];
    let mut buf = MemBuffer::new(StackReq::EMPTY);

    for rhs in [&a, &b] {
        let result = a.try_mul_into(rhs.view(), out.view_mut(), Executor::Seq, (&mut buf).into());
        assert!(matches!(
            result,
            Err(SolveError::Shape(ShapeError::ShapeMismatch { .. }))
        ));
        assert_eq!(out, mat![[9., 8.]]);
        assert!(buf.is_empty());
    }
}

#[cfg(feature = "kernels")]
#[test]
fn short_fixed_scratch_does_not_touch_output_and_growable_scratch_is_reused() {
    let a = Mat::<f64>::identity(64);
    let mut out = Mat::from_fn(64, 64, |_, _| 3.0);
    let exec = Executor::Seq;
    let mut buf = MemBuffer::new(StackReq::EMPTY);

    let result = a.try_mul_into(
        a.view(),
        out.view_mut(),
        exec,
        MemStack::new(&mut buf).into(),
    );
    assert!(matches!(
        result,
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert!(out.view().iter().all(|&x| x == 3.0));

    a.try_mul_into(a.view(), out.view_mut(), exec, (&mut buf).into())
        .unwrap();
    let ptr = buf.as_ptr();
    a.try_mul_into(a.view(), out.view_mut(), exec, (&mut buf).into())
        .unwrap();
    assert_eq!(buf.as_ptr(), ptr);
    assert_eq!(out, a);
}
