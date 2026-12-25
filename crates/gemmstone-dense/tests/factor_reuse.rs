//! Integration tests for reusable dense factorization workspaces, error recovery, and empty inputs.

use gemmstone_dense::{Executor::Seq, *};

fn scratch() -> MemBuffer {
    MemBuffer::new(StackReq::EMPTY)
}

#[test]
fn empty_success_is_a_real_factor() {
    let a = Mat::<f64>::empty();
    let mut ws = LuWorkspace::new();
    let f = ws
        .factor_with(
            a.view(),
            gemmstone_dense::LuOptions::default().equilibrate(false),
            (Seq, &mut scratch()),
        )
        .unwrap();
    assert_eq!(f.determinant(), 1.);
    assert_eq!(f.solve(a.view()).unwrap().shape(), (0, 0));
}

#[test]
fn lu_rejects_bad_inputs_and_recovers() {
    let eye = Mat::<f64>::identity(2);
    let rhs = mat![[1.], [0.]];
    let mut ws = LuWorkspace::new();
    let mut buf = scratch();
    let f = ws
        .factor_with(
            eye.view(),
            gemmstone_dense::LuOptions::default().equilibrate(false),
            (Seq, &mut buf),
        )
        .unwrap();
    assert_eq!(f.solve(rhs.view()).unwrap(), rhs);
    let rect = ws
        .factor_with(
            rhs.view(),
            gemmstone_dense::LuOptions::default().equilibrate(false),
            (Seq, &mut buf),
        )
        .unwrap();
    assert_eq!(rect.shape(), (2, 1));
    assert_eq!(rect.solve(rhs.view()).unwrap_err(), SolveError::NonSquare);
    let bad = mat![[1e-20, 1.], [1e-20, 2.]];
    assert_eq!(
        ws.factor_with(
            bad.view(),
            gemmstone_dense::LuOptions::default().equilibrate(false),
            (Seq, &mut buf),
        )
        .unwrap_err(),
        SolveError::singular(0)
    );
    assert!(ws.current().is_none());
    let f = ws
        .factor_with(
            eye.view(),
            gemmstone_dense::LuOptions::default(),
            (Seq, &mut buf),
        )
        .unwrap();
    assert!(f.equilibration().is_some());
    assert_eq!(f.solve(rhs.view()).unwrap(), rhs);
    let large = Mat::<f64>::identity(160);
    assert!(matches!(
        ws.factor_with(
            large.view(),
            gemmstone_dense::LuOptions::default().equilibrate(false),
            (Seq, MemStack::new(&mut [])),
        ),
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert_eq!(
        ws.factor_with(
            large.view(),
            gemmstone_dense::LuOptions::default().equilibrate(false),
            (Seq, &mut buf),
        )
        .unwrap()
        .determinant(),
        1.
    );
}

#[test]
fn cholesky_rejects_both_triangle_failures_and_recovers() {
    let mut ws = CholeskyWorkspace::new();
    let mut b = scratch();
    for side in [Side::Lower, Side::Upper] {
        let eye = Mat::<f64>::identity(2);
        let rhs = mat![[1.], [0.]];
        ws.factor(eye.view(), side, (Seq, &mut b)).unwrap();
        assert_eq!(
            ws.factor(rhs.view(), side, (Seq, &mut b)).unwrap_err(),
            SolveError::NonSquare
        );
        let indefinite = mat![[1., 2.], [2., 1.]];
        assert_eq!(
            ws.factor(indefinite.view(), side, (Seq, &mut b))
                .unwrap_err(),
            SolveError::not_positive_definite(1)
        );
        assert!(ws.current().is_none());
        let f = ws.factor(eye.view(), side, (Seq, &mut b)).unwrap();
        assert_eq!(f.solve(rhs.view()).unwrap(), rhs);
    }
}

#[test]
fn mixed_lu_equilibration_failure_recovers() {
    let eye = Mat::<f64>::identity(2);
    let mut ws = MixedLuWorkspace::new();
    let mut b = scratch();
    ws.factor(eye.view(), 0, (Seq, &mut b)).unwrap();
    let zero_row = mat![[1e200, 0.], [0., 0.]];
    assert_eq!(
        ws.factor(zero_row.view(), 0, (Seq, &mut b)).unwrap_err(),
        SolveError::singular(1)
    );
    let f = ws.factor(eye.view(), 0, (Seq, &mut b)).unwrap();
    let mut sol = [5., 6.];
    assert!(
        f.solve_with_original(
            eye.view(),
            VectorView::from_slice(&[1., 0.]),
            VectorViewMut::from_slice(&mut sol),
            MixedLuOptions::default(),
            Seq,
            &mut b,
        )
        .unwrap()
        .converged
    );
    assert_eq!(sol, [1., 0.]);
}

#[test]
fn qr_rejects_partial_reflectors_and_recovers() {
    let eye = Mat::<f64>::identity(2);
    let mut b = scratch();
    let mut qr = QrWorkspace::new();
    let mut cpqr = ColPivQrWorkspace::new();
    let wide = Mat::zeros(1, 2);
    let qr_wide = qr.factor(wide.view(), (Seq, &mut b)).unwrap();
    assert_eq!(qr_wide.shape(), (1, 2));
    assert!(qr_wide.solve(Mat::zeros(1, 1).view()).is_err());
    let overflow = mat![[f64::MAX, 1.], [f64::MAX, 0.]];
    assert_eq!(
        qr.factor(overflow.view(), (Seq, &mut b)).unwrap_err(),
        SolveError::OutOfRange
    );
    assert_eq!(
        cpqr.factor(overflow.view(), (Seq, &mut b)).unwrap_err(),
        SolveError::OutOfRange
    );
    assert_eq!(
        qr.factor(eye.view(), (Seq, &mut b))
            .unwrap()
            .solve(eye.view())
            .unwrap(),
        eye
    );
    assert_eq!(
        cpqr.factor(eye.view(), (Seq, &mut b))
            .unwrap()
            .solve(eye.view())
            .unwrap(),
        eye
    );
}

#[test]
fn svd_rejects_invalid_values_and_recovers() {
    let mut ws = SvdWorkspace::new();
    let mut b = scratch();
    let eye = Mat::<f64>::identity(2);
    let nan = mat![[f64::NAN, 0.], [0., 1.]];
    ws.compute(eye.view(), SvdJob::Thin, (Seq, &mut b)).unwrap();
    assert_eq!(
        ws.compute_values(nan.view(), (Seq, &mut b)).unwrap_err(),
        SolveError::NonFinite
    );
    assert!(ws.current().is_none() && ws.current_values().is_none());
    let overflow = mat![[f64::MAX, 1.], [f64::MAX, 0.]];
    assert_eq!(
        ws.compute(overflow.view(), SvdJob::Thin, (Seq, &mut b))
            .unwrap_err(),
        SolveError::OutOfRange
    );
    assert_eq!(
        ws.compute(eye.view(), SvdJob::Thin, (Seq, &mut b))
            .unwrap()
            .solve(eye.view())
            .unwrap(),
        eye
    );
}

#[test]
fn spectral_updates_reject_partial_decompositions() {
    let eye = Mat::<f64>::identity(2);
    let bad = mat![[1e200, 0.], [1., 1e-200]];
    let mut qz = GeneralizedSchurWorkspace::new();
    let mut eig = HermitianEigenWorkspace::new();
    let mut schur = SchurWorkspace::new();
    let mut b = scratch();
    assert_eq!(
        qz.compute(eye.view(), bad.view(), (Seq, &mut b))
            .unwrap_err(),
        SolveError::OutOfRange
    );
    assert_eq!(
        eig.compute(bad.view(), Side::Lower, (Seq, &mut b))
            .unwrap_err(),
        SolveError::OutOfRange
    );
    assert_eq!(
        schur.compute(bad.view(), (Seq, &mut b)).unwrap_err(),
        SolveError::OutOfRange
    );
    let diagonal = mat![[1e200, 0.], [0., 1e-200]];
    let qz = qz
        .compute(diagonal.view(), diagonal.view(), (Seq, &mut b))
        .unwrap();
    let eig = eig
        .compute(diagonal.view(), Side::Lower, (Seq, &mut b))
        .unwrap();
    let schur = schur.compute(diagonal.view(), (Seq, &mut b)).unwrap();
    assert_eq!(qz.finite_eigenvalues(0.).len(), 2);
    assert_eq!(eig.eigenvalues(), &[1e-200, 1e200]);
    assert_eq!(schur.eigenvalues()[1].re, 1e-200);
}

#[test]
fn public_lu_solve_checks_scratch_before_touching_rhs() {
    use gemmstone_dense::{ConjTrans, Executor, Lu, Mat, MemStack, SolveError, VectorViewMut};
    let lu = Lu::new(Mat::<f64>::identity(2).view()).unwrap();
    let mut rhs = [1., 2.];
    let err = lu
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        SolveError::InsufficientScratch {
            available_bytes: 0,
            ..
        }
    ));
    assert_eq!(rhs, [1., 2.]);
}

#[test]
fn malformed_reflectors_leave_the_target_untouched() {
    let mut a = mat![[1.0_f64, 2.0], [3.0, 4.0]];
    let original = a.clone();

    for tail in [&[][..], &[1.0, 2.0][..]] {
        let expected = SolveError::DimensionMismatch {
            expected: (1, 1),
            actual: (tail.len(), 1),
        };
        let v = VectorView::from_slice(tail);

        assert_eq!(
            householder::apply_householder_left(v, 1.0, a.view_mut(), &mut []),
            Err(expected.clone())
        );
        assert_eq!(
            householder::apply_householder_right(v, 1.0, a.view_mut()),
            Err(expected)
        );
        assert_eq!(a, original);
    }

    assert!(householder::householder_column(a.view_mut(), 0, usize::MAX).is_err());
    assert!(householder::householder_row_conj(a.view_mut(), usize::MAX, 0).is_err());
    assert_eq!(a, original);
}

#[test]
fn wy_rejects_small_inputs_before_clearing_output() {
    let panel = Mat::<f64>::identity(2);
    let mut buffer = [7.0; 4];

    for (width, coefficients, capacity) in [(3, 2, 4), (2, 1, 4), (2, 2, 3)] {
        let result = householder::build_wy_t(
            panel.view(),
            &[1., 1.][..coefficients],
            &mut buffer[..capacity],
            width,
        );

        assert!(matches!(result, Err(SolveError::DimensionMismatch { .. })));
        assert_eq!(buffer, [7.0; 4]);
    }
}

#[test]
fn short_wy_scratch_does_not_modify_the_target() {
    let a = mat![[1.0_f64], [0.0]];
    let mut b = mat![[3.0_f64], [2.0]];
    let result = householder::apply_wy_block_left(
        a.view(),
        &[2.0],
        b.view_mut(),
        false,
        Seq,
        MemStack::new(&mut []),
    );
    assert!(matches!(
        result,
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert_eq!((b[(0, 0)], b[(1, 0)]), (3.0, 2.0));
}

#[test]
fn automatic_workspace_respects_options_and_recovers() {
    let a = mat![[2.0_f64, 0.0], [1.0, 3.0]];
    let mut ws = LuWorkspace::new();
    let mut ctx = SolveWorkspace::seq();
    let options = LuOptions::default().equilibrate(false).pivot_tolerance(0.0);
    assert!(
        ws.factor_with(a.view(), options, &mut ctx)
            .unwrap()
            .equilibration()
            .is_none()
    );
    assert!(
        ws.factor_with(a.view(), options.pivot_tolerance(-1.0), &mut ctx)
            .is_err()
    );

    let factor = ws.factor(a.view(), &mut ctx).unwrap();
    assert!(factor.equilibration().is_some());
    assert_eq!(factor.solve(a.view()).unwrap(), Mat::identity(2));
}
