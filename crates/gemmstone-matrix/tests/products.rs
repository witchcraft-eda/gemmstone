//! Integration tests for matrix and column arithmetic operators, products, block assembly, norms,
//! and scratch handling.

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
        assert!(matches!(result, Err(SolveError::DimensionMismatch { .. })));
        assert_eq!(out, mat![[9., 8.]]);
        assert!(buf.is_empty());
    }
}

#[cfg(feature = "kernels")]
#[test]
fn short_fixed_scratch_does_not_touch_output_and_growable_scratch_is_reused() {
    use gemmstone_core::{Accum, ConjTrans, LinOp};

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

    // LinOp::apply_block rejects short fixed stacks instead of silently degrading.
    let mut empty = MemBuffer::new(StackReq::EMPTY);
    let err = a
        .apply_block(
            ConjTrans::NoTrans,
            a.view(),
            out.view_mut(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut empty),
        )
        .unwrap_err();
    assert!(matches!(err, SolveError::InsufficientScratch { .. }));
}

#[test]
fn mat_and_col_ergonomics_assign_mixed_complex_and_overflow_safe_scale() {
    use gemmstone_matrix::Col;

    let mut m: Mat<f64> = Mat::from([[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(m.get(1, 0), Some(&3.0));
    *m.get_mut(0, 1).unwrap() = 5.0;
    assert_eq!(m.row(0).unwrap()[1], 5.0);
    assert_eq!(m.column(1).unwrap()[1], 4.0);
    assert_eq!(m.diagonal()[1], 4.0);
    assert_eq!(m.slice(0..1, 0..2).unwrap()[(0, 1)], 5.0);

    m += Mat::ones(2, 2);
    m -= &Mat::try_identity(2).unwrap();
    m *= 2.0;
    m /= 2.0;
    assert_eq!(m, mat![[1.0, 6.0], [4.0, 4.0]]);
    assert_eq!(Mat::from_diag(&[2.0, 3.0]), mat![[2.0, 0.0], [0.0, 3.0]]);
    assert_eq!(
        Mat::from_col_major_slice(2, 2, &[1.0, 3.0, 2.0, 4.0]).unwrap(),
        Mat::from_row_major_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap()
    );

    let mut v = Col::from(&[2.0_f64, 4.0][..]);
    v += Col::ones(2);
    v -= &col![1.0, 1.0];
    v *= 3.0;
    v /= 3.0;
    assert_eq!(v, col![2.0, 4.0]);
    assert_eq!(v.get(1), Some(&4.0));
    v.fill(5.0);
    assert_eq!(v, col![5.0, 5.0]);

    // Transpose view and OpView * vector
    let a = mat![[1.0_f64, 2.0], [3.0, 4.0], [5.0, 6.0]];
    assert_eq!(a.transpose_view() * &col![1.0, 2.0, 3.0], col![22.0, 28.0]);
    assert_eq!(
        a.transpose_view() * col![1.0, 2.0, 3.0].view(),
        col![22.0, 28.0]
    );

    // Mixed real * complex scalar ops and overflow-safe complex scaling.
    let mut zm = mat![[Complex64::new(2.0, -4.0)]];
    assert_eq!(0.5_f64 * &zm, mat![[Complex64::new(1.0, -2.0)]]);
    zm *= 0.5_f64;
    zm /= 0.5_f64;
    assert_eq!(zm, mat![[Complex64::new(2.0, -4.0)]]);

    let mut zv = col![Complex64::new(2.0, -4.0)];
    assert_eq!(0.5_f64 * &zv, col![Complex64::new(1.0, -2.0)]);
    zv *= 0.5_f64;
    zv /= 0.5_f64;
    assert_eq!(zv, col![Complex64::new(2.0, -4.0)]);

    // Overflow-safe complex scaling at 1e200 * 1e-100 must remain finite.
    let big = mat![[Complex64::new(1e200, 1e200)]];
    let scaled = &big * Complex64::new(1e-100, 1e-100);
    assert!(scaled[(0, 0)].re.is_finite() && scaled[(0, 0)].im.is_finite());
}

#[test]
fn mat_and_col_block_assembly_kron_outer_and_norms() {
    let a = mat![[1.0_f64, -2.0], [3.0, -4.0]];
    let b = mat![[5.0_f64], [6.0]];
    let c = mat![[7.0_f64, 8.0]];
    let d = mat![[9.0_f64]];

    // hstack / vstack / from_blocks
    let h = Mat::hstack(&[a.view(), b.view()]).unwrap();
    assert_eq!(h, mat![[1.0, -2.0, 5.0], [3.0, -4.0, 6.0]]);

    let v = Mat::vstack(&[a.view(), c.view()]).unwrap();
    assert_eq!(v, mat![[1.0, -2.0], [3.0, -4.0], [7.0, 8.0]]);

    let grid = Mat::from_blocks(&[&[a.view(), b.view()], &[c.view(), d.view()]]).unwrap();
    assert_eq!(
        grid,
        mat![[1.0, -2.0, 5.0], [3.0, -4.0, 6.0], [7.0, 8.0, 9.0]]
    );

    assert!(matches!(
        Mat::hstack(&[a.view(), c.view()]),
        Err(ShapeError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        Mat::vstack(&[a.view(), b.view()]),
        Err(ShapeError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        Mat::from_blocks(&[&[a.view(), b.view()], &[c.view(), a.view()]]),
        Err(ShapeError::ShapeMismatch { .. })
    ));

    // Norms on Mat and Col
    assert_eq!(a.norm_1(), 6.0);
    assert_eq!(a.norm_inf(), 7.0);
    assert_eq!(a.norm_max(), 4.0);

    let x = col![1.0_f64, -3.0, 2.0];
    assert_eq!(x.norm_1(), 6.0);
    assert_eq!(x.norm_inf(), 3.0);

    // Kronecker product A (2x2) ⊗ I_2 (2x2)
    let id2 = Mat::<f64>::identity(2);
    let kr = Mat::kron(a.view(), id2.view()).unwrap();
    assert_eq!(
        kr,
        mat![
            [1.0, 0.0, -2.0, 0.0],
            [0.0, 1.0, 0.0, -2.0],
            [3.0, 0.0, -4.0, 0.0],
            [0.0, 3.0, 0.0, -4.0]
        ]
    );

    // Complex outer (Hermitian vs unconjugated) and bilinear dot_unconj
    let z = Complex64::new;
    let u = col![z(1.0, 2.0), z(0.0, -1.0)];
    let w = col![z(3.0, -1.0), z(2.0, 4.0)];

    let out_h = u.outer(w.view()).unwrap();
    assert_eq!(out_h[(0, 0)], u[0] * w[0].conj());
    assert_eq!(out_h[(1, 1)], u[1] * w[1].conj());

    let out_t = u.outer_unconj(w.view()).unwrap();
    assert_eq!(out_t[(0, 0)], u[0] * w[0]);
    assert_eq!(out_t[(1, 1)], u[1] * w[1]);

    let d_u = u.dot_unconj(w.view()).unwrap();
    assert_eq!(d_u, u[0] * w[0] + u[1] * w[1]);
}
