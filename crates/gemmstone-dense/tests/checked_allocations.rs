//! Large logical shapes backed by at most one element exercise failure paths
//! without depending on the machine's available memory.
use gemmstone_dense::{
    Cholesky, ColPivQr, Equilibration, Executor, Lu, Mat, MatrixView, MemBuffer, PivotedLdlt, Qr,
    ShapeError, Side, SolveError, StackReq, Svd, SvdJob,
};

const TOO_MANY: usize = isize::MAX as usize / size_of::<usize>() + 1;

fn check_solve_errors(rhs: MatrixView<'_, f64>, expected: SolveError) {
    let a = Mat::identity(1);
    let a = a.view();
    let qr = Qr::new(a).unwrap();
    let mut scratch = MemBuffer::new(StackReq::EMPTY);

    for result in [
        Lu::new(a).unwrap().solve(rhs),
        Cholesky::new(a, Side::Lower).unwrap().solve(rhs),
        PivotedLdlt::new(a, Side::Lower).unwrap().solve(rhs),
        qr.solve(rhs),
        qr.solve_least_squares(rhs, Executor::Seq, &mut scratch),
        ColPivQr::new(a).unwrap().solve(rhs),
        Svd::new(a, SvdJob::Thin).unwrap().solve(rhs),
    ] {
        assert_eq!(result.unwrap_err(), expected);
    }

    assert!(scratch.is_empty());
}

#[test]
fn malformed_rhs_is_rejected_before_output_or_scratch_allocation() {
    let rhs = MatrixView::from_col_major(&[], 0, TOO_MANY).unwrap();
    check_solve_errors(
        rhs,
        SolveError::DimensionMismatch {
            expected: (1, TOO_MANY),
            actual: (0, TOO_MANY),
        },
    );
}

#[test]
fn broadcast_rhs_reports_unallocatable_solution() {
    let rhs = MatrixView::from_strided(&[1.0], 1, TOO_MANY, 0, 0).unwrap();
    check_solve_errors(
        rhs,
        ShapeError::AllocationFailed { elements: TOO_MANY }.into(),
    );
}

#[test]
fn empty_matrices_still_check_factor_and_scaling_storage() {
    let a = MatrixView::<f64>::from_col_major(&[], 0, TOO_MANY).unwrap();

    assert!(matches!(
        Svd::new(a, SvdJob::Full),
        Err(SolveError::Shape(_))
    ));
    assert!(matches!(ColPivQr::new(a), Err(SolveError::Shape(_))));
    assert!(matches!(
        Equilibration::compute(a),
        Err(SolveError::Shape(_))
    ));
}

#[test]
fn empty_solves_preserve_the_number_of_rhs_columns() {
    let a = Mat::<f64>::empty();
    let rhs = MatrixView::from_col_major(&[], 0, TOO_MANY).unwrap();

    for result in [
        Lu::new(a.view()).unwrap().solve(rhs),
        Cholesky::new(a.view(), Side::Lower).unwrap().solve(rhs),
        PivotedLdlt::new(a.view(), Side::Lower).unwrap().solve(rhs),
        Qr::new(a.view()).unwrap().solve(rhs),
        ColPivQr::new(a.view()).unwrap().solve(rhs),
        Svd::new(a.view(), SvdJob::Thin).unwrap().solve(rhs),
    ] {
        assert_eq!(result.unwrap().shape(), rhs.shape());
    }
}

#[test]
fn pivot_errors_refer_to_input_coordinates_across_panels_and_swaps() {
    // The failed pivot is in the second 64-column panel.
    let mut a = Mat::<f64>::identity(80);
    a[(71, 71)] = 0.0;
    let mut buffer = MemBuffer::new(StackReq::EMPTY);
    let error = Lu::factor_with_scratch(
        a.view(),
        gemmstone_dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        &mut buffer,
    )
    .unwrap_err();
    assert_eq!(error, SolveError::singular(71));

    for side in [Side::Lower, Side::Upper] {
        assert_eq!(
            Cholesky::new(a.view(), side).unwrap_err(),
            SolveError::not_positive_definite(71)
        );
    }

    // The second diagonal moves to the front, leaving original index 0 last.
    let a = MatrixView::from_row_major(&[0., 0., 0., 2.], 2, 2).unwrap();
    assert_eq!(
        PivotedLdlt::new(a, Side::Lower).unwrap_err(),
        SolveError::singular(0)
    );
}

#[test]
fn nonsquare_inputs_are_rejected_before_sizing_fixed_scratch() {
    use gemmstone_dense::{GeneralizedSchur, HermitianEigen, MemStack, Schur};

    let a = MatrixView::<f64>::from_col_major(&[], TOO_MANY, 0).unwrap();
    let exec = Executor::Seq;
    let mut buffer = MemBuffer::new(StackReq::EMPTY);
    let stack = MemStack::new(&mut buffer);

    for error in [
        Cholesky::factor(a, Side::Lower, exec, &mut *stack).unwrap_err(),
        Schur::compute(a, exec, &mut *stack).unwrap_err(),
        GeneralizedSchur::compute(a, a, exec, &mut *stack).unwrap_err(),
        HermitianEigen::compute(a, Side::Lower, exec, &mut *stack).unwrap_err(),
        gemmstone_dense::expm(a).unwrap_err(),
    ] {
        assert_eq!(error, SolveError::NonSquare);
    }
    let small_rect = MatrixView::from_row_major(&[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    let rect_lu = Lu::factor_with_scratch(
        small_rect,
        gemmstone_dense::LuOptions::default().equilibrate(false),
        exec,
        &mut *stack,
    )
    .unwrap();
    assert_eq!(rect_lu.shape(), small_rect.shape());
    assert_eq!(
        rect_lu
            .solve(Mat::<f64>::zeros(small_rect.nrows(), 1).view())
            .unwrap_err(),
        SolveError::NonSquare
    );
}

#[test]
fn wide_qr_factors_succeed_and_least_squares_rejects_before_sizing_scratch() {
    use gemmstone_dense::QrWorkspace;

    let wide = MatrixView::from_row_major(&[1.0, 2.0], 1, 2).unwrap();
    let mut buffer = MemBuffer::new(StackReq::EMPTY);
    let expected = SolveError::DimensionMismatch {
        expected: (2, 2),
        actual: (1, 2),
    };
    let qr = Qr::new(wide).unwrap();
    assert_eq!(qr.shape(), (1, 2));
    assert_eq!(qr.tau().len(), 1);
    assert_eq!(
        qr.solve(Mat::<f64>::zeros(1, 1).view()).unwrap_err(),
        expected
    );
    let mut ws = QrWorkspace::new();
    let qr_ws = ws.factor(wide, (Executor::Seq, &mut buffer)).unwrap();
    assert_eq!(qr_ws.shape(), (1, 2));
}

#[test]
fn lu_rejects_invalid_tolerances_before_sizing_scratch() {
    use gemmstone_dense::{LuWorkspace, MemStack};

    let a = Mat::<f64>::identity(80);
    let mut buffer = MemBuffer::new(StackReq::EMPTY);
    let mut ws = LuWorkspace::new();
    let exec = Executor::Seq;
    for tol in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let expected = SolveError::InvalidOption {
            name: "pivot_tol",
            requirement: "finite and nonnegative",
        };
        assert_eq!(
            Lu::factor_with_scratch(
                a.view(),
                gemmstone_dense::LuOptions::default()
                    .equilibrate(false)
                    .pivot_tolerance(tol),
                exec,
                &mut buffer
            )
            .unwrap_err(),
            expected
        );
        assert_eq!(
            ws.factor_with(
                a.view(),
                gemmstone_dense::LuOptions::default().pivot_tolerance(tol),
                (exec, MemStack::new(&mut buffer)),
            )
            .unwrap_err(),
            expected
        );
        assert!(buffer.is_empty());
    }

    let tiny = MatrixView::from_row_major(&[1., 0., 0., 1e-30], 2, 2).unwrap();
    ws.factor_with(
        tiny,
        gemmstone_dense::LuOptions::default()
            .equilibrate(false)
            .pivot_tolerance(0.),
        (exec, &mut buffer),
    )
    .unwrap();
}

#[test]
fn unpivoted_qr_reports_independent_columns_after_a_failed_pivot() {
    use gemmstone_dense::{Complex, VectorView};

    let a = MatrixView::from_row_major(&[0., 1., 0., 0.], 2, 2).unwrap();
    let qr = Qr::new(a).unwrap();
    let err = qr.solve_vec(VectorView::from_slice(&[1., 2.])).unwrap_err();
    assert_eq!(err, SolveError::rank_deficient(1, 2));

    let mut a = Mat::<Complex<f64>>::zeros(5, 4);
    a[(0, 0)] = Complex::new(1., 0.);
    a[(1, 2)] = Complex::new(0., 2.);
    a[(1, 3)] = Complex::new(0., 4.);
    let rhs = Mat::<Complex<f64>>::zeros(5, 1);
    let err = Qr::new(a.view()).unwrap().solve(rhs.view()).unwrap_err();
    assert_eq!(err, SolveError::rank_deficient(2, 4));

    // The trailing subproblem must still use the original matrix scale.
    let mut a = Mat::<f64>::zeros(3, 3);
    a[(0, 0)] = 1.;
    a[(1, 1)] = 1e-21;
    a[(2, 2)] = 1e-20;
    let mut rhs = Mat::identity(3);
    let mut buffer = MemBuffer::new(StackReq::EMPTY);
    let err = Qr::new(a.view())
        .unwrap()
        .solve_least_squares_in_place(rhs.view_mut(), Executor::Seq, &mut buffer)
        .unwrap_err();
    assert_eq!(err, SolveError::rank_deficient(1, 3));
    assert_eq!(rhs, Mat::identity(3));
}

#[test]
fn qr_rank_diagnostics_respect_fixed_scratch_and_preserve_rhs() {
    use gemmstone_dense::MemStack;

    let mut a = Mat::<f64>::zeros(4, 4);
    a[(0, 1)] = 1.;
    a[(1, 2)] = 1.;
    a[(1, 3)] = 2.;
    let qr = Qr::new(a.view()).unwrap();
    let mut rhs = Mat::identity(4);
    let exec = Executor::Seq;
    let mut empty = MemBuffer::new(StackReq::EMPTY);

    let err = qr
        .solve_least_squares_in_place(rhs.view_mut(), exec, MemStack::new(&mut empty))
        .unwrap_err();
    assert!(matches!(err, SolveError::InsufficientScratch { .. }));
    assert_eq!(rhs, Mat::identity(4));

    let req = Qr::<f64>::solve_scratch_req(4, 4, 4, exec).or(Qr::<f64>::rank_scratch_req(4, exec));
    let mut buffer = MemBuffer::new(req);
    let err = qr
        .solve_least_squares_in_place(rhs.view_mut(), exec, MemStack::new(&mut buffer))
        .unwrap_err();
    assert_eq!(err, SolveError::rank_deficient(2, 4));
    assert_eq!(rhs, Mat::identity(4));
}

#[test]
fn invalid_rtol_and_backward_tol_return_invalid_option_before_scratch() {
    use gemmstone_dense::{
        ColPivQr, MemStack, MixedLu, MixedLuOptions, Svd, SvdJob, VectorView, VectorViewMut,
    };

    let a = MatrixView::from_row_major(&[2.0_f64, 1.0, 0.0, 3.0], 2, 2).unwrap();
    let rhs = MatrixView::from_row_major(&[4.0_f64, 6.0], 2, 1).unwrap();
    let mut sol = Mat::<f64>::zeros(2, 1);
    let cpqr = ColPivQr::new(a).unwrap();
    let svd = Svd::new(a, SvdJob::Thin).unwrap();
    let mixed = MixedLu::new(a).unwrap();
    let mut empty = MemBuffer::new(StackReq::EMPTY);

    for bad in [-1e-6_f64, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let expected_rtol = SolveError::InvalidOption {
            name: "rtol",
            requirement: "finite and nonnegative",
        };
        assert_eq!(
            cpqr.solve_least_squares_into(
                rhs,
                sol.view_mut(),
                Some(bad),
                Executor::Seq,
                MemStack::new(&mut empty),
            )
            .unwrap_err(),
            expected_rtol
        );
        assert_eq!(
            svd.solve_min_norm_into(
                rhs,
                sol.view_mut(),
                Some(bad),
                Executor::Seq,
                MemStack::new(&mut empty),
            )
            .unwrap_err(),
            expected_rtol
        );
        assert_eq!(
            svd.solve_min_norm(rhs, Some(bad)).unwrap_err(),
            expected_rtol
        );

        let mut x = [0.0_f64; 2];
        let opts = MixedLuOptions {
            backward_tol: Some(bad),
            ..MixedLuOptions::default()
        };
        assert_eq!(
            mixed
                .solve_with_original(
                    a,
                    VectorView::from_slice(&[4.0, 6.0]),
                    VectorViewMut::from_slice(&mut x),
                    opts,
                    Executor::Seq,
                    MemStack::new(&mut empty),
                )
                .unwrap_err(),
            SolveError::InvalidOption {
                name: "backward_tol",
                requirement: "finite and nonnegative",
            }
        );
    }
}

#[test]
fn dense_transpose_solves_and_schur_eigenvalues() {
    use gemmstone_dense::{ConjTrans, Lu, PivotedLdlt, Schur, Side, VectorView};

    let a = MatrixView::from_row_major(&[2.0_f64, 3.0, 0.0, 4.0], 2, 2).unwrap();
    let lu = Lu::new(a).unwrap();
    // A^T = [[2, 0], [3, 4]], A^T * [1, 2]^T = [2, 11]^T
    let x = lu
        .solve_vec_trans(ConjTrans::Trans, VectorView::from_slice(&[2.0, 11.0]))
        .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-13 && (x[1] - 2.0).abs() < 1e-13);

    let xm = lu
        .solve_trans(
            ConjTrans::Trans,
            MatrixView::from_row_major(&[2.0, 4.0, 11.0, 14.0], 2, 2).unwrap(),
        )
        .unwrap();
    assert!((xm[(0, 0)] - 1.0).abs() < 1e-13 && (xm[(1, 0)] - 2.0).abs() < 1e-13);
    assert!((xm[(0, 1)] - 2.0).abs() < 1e-13 && (xm[(1, 1)] - 2.0).abs() < 1e-13);

    let s = MatrixView::from_row_major(&[2.0_f64, 0.0, 0.0, -4.0], 2, 2).unwrap();
    let ldlt = PivotedLdlt::new(s, Side::Lower).unwrap();
    let xl = ldlt.solve_vec(VectorView::from_slice(&[6.0, 8.0])).unwrap();
    assert!((xl[0] - 3.0).abs() < 1e-13 && (xl[1] + 2.0).abs() < 1e-13);

    let schur = Schur::new(a).unwrap();
    let eigs = schur.eigenvalues();
    assert_eq!(eigs, schur.eigenvalues());
    assert_eq!(eigs.len(), 2);
}
