use crate::common::{deterministic_val, hpd_matrix, max_abs_diff};
use cauldrun_scheduler::ThreadPool;
use gemmstone_dense::{
    Cholesky, Complex, ConjTrans, Diag, Executor, Lu, Mat, MemBuffer, MemStack, OpSide, Qr,
    RefinementStatus, Side, SolveError, VectorView, VectorViewMut, solve_least_squares_raw, trsm,
    trsm_scratch_req, validate_backward_error,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

/// Ported numerical edge-case tests from `units/tests/solver_range.rs` and `units/src/solver.rs`.
macro_rules! solver_range_suite {
    ($mod_name:ident, $f:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn independent_large_coordinate_cannot_hide_an_inaccurate_solve() {
                let u = <$f>::from_bits(1);
                let large = <$f>::MAX / 4.0;
                let a = Mat::from_row_major_vec(
                    3,
                    3,
                    vec![1.0 as $f, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.5, 0.75],
                )
                .unwrap();
                let rhs_vals = [large, u, 2.0 * u];
                let mut buf = MemBuffer::new(
                    Lu::<$f>::factor_scratch_req(3, Executor::Seq)
                        .or(Lu::<$f>::solve_scratch_req_for(3, 1, Executor::Seq)),
                );

                let lu = Lu::factor_with_scratch(
                    a.view(),
                    gemmstone_dense::LuOptions::default(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                let mut sol = rhs_vals;
                let checked = lu
                    .solve_vec_in_place(
                        VectorViewMut::from_slice(&mut sol),
                        ConjTrans::NoTrans,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .and_then(|()| {
                        validate_backward_error(
                            a.view(),
                            VectorView::from_slice(&rhs_vals),
                            VectorView::from_slice(&sol),
                        )
                    });

                match checked {
                    Ok(_) => assert_eq!(sol, [large, -2.0 * u, 4.0 * u]),
                    Err(err) => assert!(matches!(
                        err,
                        SolveError::Inaccurate | SolveError::OutOfRange
                    )),
                }

                // Identity solve preserves exact subnormal + huge coordinates.
                let id = Mat::<$f>::identity(3);
                let lu_id = Lu::factor_with_scratch(
                    id.view(),
                    gemmstone_dense::LuOptions::default(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                let mut id_sol = rhs_vals;

                lu_id
                    .solve_vec_in_place(
                        VectorViewMut::from_slice(&mut id_sol),
                        ConjTrans::NoTrans,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                assert_eq!(id_sol, rhs_vals);
            }

            #[test]
            fn residuals_retain_independent_row_scales_and_unrepresentable_products() {
                let u = <$f>::from_bits(1);
                let large = <$f>::MAX * 0.75;
                let a = Mat::from_row_major_vec(2, 2, vec![1.0 as $f, 0.0, 0.0, u]).unwrap();

                assert!(
                    validate_backward_error(
                        a.view(),
                        VectorView::from_slice(&[large, u]),
                        VectorView::from_slice(&[large, 1.0]),
                    )
                    .is_ok()
                );
                assert_eq!(
                    validate_backward_error(
                        a.view(),
                        VectorView::from_slice(&[large, u]),
                        VectorView::from_slice(&[large, 2.0]),
                    )
                    .unwrap_err(),
                    SolveError::Inaccurate
                );
                assert_eq!(
                    validate_backward_error(
                        a.view(),
                        VectorView::from_slice(&[large, u]),
                        VectorView::from_slice(&[large, 0.0]),
                    )
                    .unwrap_err(),
                    SolveError::Inaccurate
                );

                // Unrepresentable intermediate product large * 4.0 cancels with large * (-4.0).
                let row_a = Mat::from_row_major_vec(1, 2, vec![large, large]).unwrap();

                assert!(
                    validate_backward_error(
                        row_a.view(),
                        VectorView::from_slice(&[0.0]),
                        VectorView::from_slice(&[4.0, -4.0]),
                    )
                    .is_ok()
                );
                assert_eq!(
                    validate_backward_error(
                        row_a.view(),
                        VectorView::from_slice(&[0.0]),
                        VectorView::from_slice(&[4.0, -3.0]),
                    )
                    .unwrap_err(),
                    SolveError::Inaccurate
                );
            }

            #[test]
            fn singular_nonfinite_and_normalized_rhs_retry() {
                let mut buf = MemBuffer::new(
                    Lu::<$f>::factor_scratch_req(2, Executor::Seq)
                        .or(Lu::<$f>::solve_scratch_req_for(2, 1, Executor::Seq)),
                );

                // Singular matrix
                let sing = Mat::from_row_major_vec(2, 2, vec![1.0 as $f, 2.0, 2.0, 4.0]).unwrap();
                assert_eq!(
                    Lu::factor_with_scratch(
                        sing.view(),
                        gemmstone_dense::LuOptions::default(),
                        Executor::Seq,
                        MemStack::new(&mut buf)
                    )
                    .unwrap_err(),
                    SolveError::singular(1)
                );

                // Non-finite matrix
                let nan_mat =
                    Mat::from_row_major_vec(2, 2, vec![1.0 as $f, <$f>::NAN, 0.0, 1.0]).unwrap();
                assert_eq!(
                    Lu::factor_with_scratch(
                        nan_mat.view(),
                        gemmstone_dense::LuOptions::default(),
                        Executor::Seq,
                        MemStack::new(&mut buf)
                    )
                    .unwrap_err(),
                    SolveError::NonFinite
                );

                // Normalized-RHS retry for a representable solution near subnormal range.
                let small = <$f>::MIN_POSITIVE * 4.0;
                let a = Mat::from_row_major_vec(2, 2, vec![small, small, small, -small]).unwrap();
                let mut x = [2.0 * small, 0.0 as $f];
                let lu = Lu::factor_with_scratch(
                    a.view(),
                    gemmstone_dense::LuOptions::default(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                lu.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut x),
                    ConjTrans::NoTrans,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                assert_eq!(x, [1.0 as $f, 1.0 as $f]);
            }
        }
    };
}

solver_range_suite!(range_f32, f32);
solver_range_suite!(range_f64, f64);

#[test]
fn iterative_refinement_improves_ill_conditioned_system() {
    // 5x5 Hilbert matrix in f32 (cond ~ 4.8e5) and 8x8 Hilbert in f64 (cond ~ 1.5e10):
    // iterative refinement with ScaledSum extended-range residual tightens backward error.
    let n = 5;
    let a = Mat::from_fn(n, n, |r, c| 1.0_f32 / ((r + c + 1) as f32));
    let x_true: Vec<f32> = (1..=n).map(|i| i as f32).collect();
    let mut b = vec![0.0_f32; n];

    for r in 0..n {
        let mut s = 0.0_f64;

        for c in 0..n {
            s += (a[(r, c)] as f64) * (x_true[c] as f64);
        }

        b[r] = s as f32;
    }

    let req = Lu::<f32>::factor_scratch_req(n, Executor::Seq)
        .or(Lu::<f32>::solve_scratch_req_for(n, 1, Executor::Seq))
        .or(Lu::<f32>::refine_scratch_req(n, Executor::Seq));
    let mut buf = MemBuffer::new(req);

    let lu = Lu::factor_with_scratch(
        a.view(),
        gemmstone_dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x = b.clone();
    lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    // Perturb solution slightly so refinement definitely has work to do and must improve it.
    for v in &mut x {
        *v *= 1.0 + 1e-4_f32;
    }

    let report = lu
        .refine_in_place(
            a.view(),
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            10,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    assert!(report.final_backward_error < report.initial_backward_error);
    assert!(report.final_backward_error <= 1e-6_f32);
    assert!(matches!(
        report.status,
        RefinementStatus::Converged | RefinementStatus::Stagnated
    ));

    // Also test 8x8 Hilbert in f64 (cond ~ 1.5e10).
    let n64 = 8;
    let a64 = Mat::from_fn(n64, n64, |r, c| 1.0_f64 / ((r + c + 1) as f64));
    let x_true64: Vec<f64> = (1..=n64).map(|i| i as f64).collect();
    let mut b64 = vec![0.0_f64; n64];

    for r in 0..n64 {
        for c in 0..n64 {
            b64[r] += a64[(r, c)] * x_true64[c];
        }
    }

    let req64 = Lu::<f64>::factor_scratch_req(n64, Executor::Seq)
        .or(Lu::<f64>::solve_scratch_req_for(n64, 1, Executor::Seq))
        .or(Lu::<f64>::refine_scratch_req(n64, Executor::Seq));
    let mut buf64 = MemBuffer::new(req64);
    let lu64 = Lu::factor_with_scratch(
        a64.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf64),
    )
    .unwrap();
    let mut x64 = b64.clone();

    lu64.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x64),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf64),
    )
    .unwrap();

    for v in &mut x64 {
        *v *= 1.0 + 1e-8_f64;
    }

    let report64 = lu64
        .refine_in_place(
            a64.view(),
            VectorView::from_slice(&b64),
            VectorViewMut::from_slice(&mut x64),
            10,
            Executor::Seq,
            MemStack::new(&mut buf64),
        )
        .unwrap();

    assert!(report64.final_backward_error < report64.initial_backward_error);
    assert!(report64.final_backward_error <= 1e-14_f64);
}

#[test]
fn parallel_thread_pool_blocked_lu_cholesky_qr() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();
    let n = 130;
    let a = hpd_matrix::<f64>(n);
    let x_true = Mat::from_fn(n, 4, |r, c| deterministic_val::<f64>(r * 31 + c * 7 + 1));
    let mut b = Mat::<f64>::zeros(n, 4);

    let req = Lu::<f64>::factor_scratch_req(n, exec)
        .or(Lu::<f64>::solve_scratch_req_for(n, 4, exec))
        .or(Cholesky::<f64>::factor_scratch_req(n, exec))
        .or(Cholesky::<f64>::solve_scratch_req_for(n, 4, exec))
        .or(Qr::<f64>::factor_scratch_req(n, n, exec))
        .or(Qr::<f64>::solve_scratch_req(n, n, 4, exec))
        .or(gemm_scratch_req::<f64>(n, n, 4, exec));
    let mut buf = MemBuffer::new(req);

    gemm(
        a.view(),
        x_true.view(),
        b.view_mut(),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let lu = Lu::factor_with_scratch(
        a.view(),
        gemmstone_dense::LuOptions::default(),
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x_lu = b.clone();
    lu.solve_in_place(
        x_lu.view_mut(),
        ConjTrans::NoTrans,
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(max_abs_diff(x_lu.view(), x_true.view()) < 1e-10);

    let chol = Cholesky::factor(a.view(), Side::Lower, exec, MemStack::new(&mut buf)).unwrap();
    let mut x_ch = b.clone();
    chol.solve_in_place(x_ch.view_mut(), exec, MemStack::new(&mut buf))
        .unwrap();
    assert!(max_abs_diff(x_ch.view(), x_true.view()) < 1e-10);

    let qr = Qr::factor(a.view(), exec, MemStack::new(&mut buf)).unwrap();
    let mut x_qr = b.clone();
    qr.solve_least_squares_in_place(x_qr.view_mut(), exec, MemStack::new(&mut buf))
        .unwrap();
    assert!(max_abs_diff(x_qr.view(), x_true.view()) < 1e-10);
}

#[test]
fn extreme_scaling_recovery_overflow_underflow_and_non_hermitian_cholesky() {
    let mut buf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(2, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(2, 1, Executor::Seq))
            .or(Lu::<f32>::factor_scratch_req(2, Executor::Seq))
            .or(Lu::<f32>::solve_scratch_req_for(2, 1, Executor::Seq)),
    );

    // 1. Recover representable solution after RHS equilibration underflow (f64 & f32).
    let a64 = Mat::from_row_major_vec(2, 2, vec![1e200_f64, 1e-100, 1e200, -1e-100]).unwrap();
    let lu64 = Lu::factor_with_scratch(
        a64.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x64 = [1e-200_f64, -1e-200];

    lu64.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x64),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert_eq!(x64[0], 0.0);
    assert!((x64[1] / 1e-100 - 1.0).abs() < 1e-14);

    let a32 = Mat::from_row_major_vec(2, 2, vec![1e20_f32, 1e-10, 1e20, -1e-10]).unwrap();
    let lu32 = Lu::factor_with_scratch(
        a32.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x32 = [1e-30_f32, -1e-30];

    lu32.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x32),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert_eq!(x32[0], 0.0);
    assert!((x32[1] / 1e-20 - 1.0).abs() < 1e-6);

    // 2. Unrepresentable scaling reports OutOfRange instead of silent zero.
    let bad = Mat::from_row_major_vec(2, 2, vec![1e200_f64, 1e-200, 1e200, -1e-200]).unwrap();
    assert_eq!(
        Lu::factor_with_scratch(
            bad.view(),
            gemmstone_dense::LuOptions::default(),
            Executor::Seq,
            MemStack::new(&mut buf)
        )
        .unwrap_err(),
        SolveError::OutOfRange
    );

    let diag = Mat::from_row_major_vec(2, 2, vec![1e200_f64, 0.0, 0.0, 1.0]).unwrap();
    let lu_diag = Lu::factor_with_scratch(
        diag.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut rhs_oob = [1e-200_f64, 1.0];
    assert_eq!(
        lu_diag
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs_oob),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap_err(),
        SolveError::OutOfRange
    );

    // 3. Normalized-RHS retry avoids overflow for a representable solution.
    let a_ovf = Mat::from_row_major_vec(2, 2, vec![0.1_f64, 0.1, 0.1, -0.1]).unwrap();
    let lu_ovf = Lu::factor_with_scratch(
        a_ovf.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x_ovf = [2e307_f64, 0.0];

    lu_ovf
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_ovf),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    assert!((x_ovf[0] / 1e308 - 1.0).abs() < 1e-14);
    assert!((x_ovf[1] / 1e308 - 1.0).abs() < 1e-14);

    // 4. Negligible elimination/substitution products may underflow harmlessly.
    let a_tiny = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 1e-200, 1e-200, 1.0]).unwrap();
    let lu_tiny = Lu::factor_with_scratch(
        a_tiny.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    for rhs in [[1.0_f64, 1.0], [1e-200, 1e-200]] {
        let mut sol = rhs;

        lu_tiny
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut sol),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();

        validate_backward_error(
            a_tiny.view(),
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&sol),
        )
        .unwrap();
    }

    // 5. Complex non-Hermitian diagonal rejected by Cholesky.
    let mut non_herm = Mat::<Complex<f64>>::identity(3);
    non_herm[(1, 1)] = Complex::from_cartesian(4.0, 1.0);
    let mut cbuf = MemBuffer::new(Cholesky::<Complex<f64>>::factor_scratch_req(
        3,
        Executor::Seq,
    ));

    for side in [Side::Lower, Side::Upper] {
        assert_eq!(
            Cholesky::factor(
                non_herm.view(),
                side,
                Executor::Seq,
                MemStack::new(&mut cbuf),
            )
            .unwrap_err(),
            SolveError::NotHermitian
        );
    }

    // 6. QR handles subnormal columns (`1.0 / scale` overflows to Inf!) and harmless reflector underflow.
    let u = f64::MIN_POSITIVE * 0.25;
    assert!((1.0_f64 / u).is_infinite());

    let a_sub = Mat::from_row_major_vec(2, 2, vec![u, 0.0, u, u]).unwrap();
    let mut qbuf = MemBuffer::new(
        Qr::<f64>::factor_scratch_req(2, 2, Executor::Seq).or(Qr::<f64>::solve_scratch_req(
            2,
            2,
            1,
            Executor::Seq,
        )),
    );
    let qr_sub = Qr::factor(a_sub.view(), Executor::Seq, MemStack::new(&mut qbuf)).unwrap();
    let mut rhs_sub = Mat::from_row_major_vec(2, 1, vec![u, 2.0 * u]).unwrap();

    qr_sub
        .solve_least_squares_in_place(rhs_sub.view_mut(), Executor::Seq, MemStack::new(&mut qbuf))
        .unwrap();

    assert!((rhs_sub[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((rhs_sub[(1, 0)] - 1.0).abs() < 1e-12);

    let a_wide = Mat::from_row_major_vec(2, 2, vec![1e200_f64, 1e-200, 1e-200, 1e200]).unwrap();
    let qr_wide = Qr::factor(a_wide.view(), Executor::Seq, MemStack::new(&mut qbuf)).unwrap();
    let mut rhs_wide = Mat::from_row_major_vec(2, 1, vec![1e200_f64, 2e200]).unwrap();

    qr_wide
        .solve_least_squares_in_place(rhs_wide.view_mut(), Executor::Seq, MemStack::new(&mut qbuf))
        .unwrap();

    assert!((rhs_wide[(0, 0)] - 1.0).abs() < 1e-14);
    assert!((rhs_wide[(1, 0)] - 2.0).abs() < 1e-14);
}

#[test]
fn extreme_off_diagonal_underflow_equilibration_lu_and_cholesky_succeed() {
    let a = Mat::from_row_major_vec(2, 2, vec![1e200_f64, 1e-200, 1e-200, 1e200]).unwrap();
    let mut buf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(2, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(2, 1, Executor::Seq))
            .or(Cholesky::<f64>::factor_scratch_req(2, Executor::Seq))
            .or(Cholesky::<f64>::solve_scratch_req_for(2, 1, Executor::Seq)),
    );

    let lu = Lu::factor_with_scratch(
        a.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x_lu = [1e200_f64, 2e200_f64];

    lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x_lu),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!((x_lu[0] - 1.0).abs() < 1e-14 && (x_lu[1] - 2.0).abs() < 1e-14);

    let chol = Cholesky::factor(
        a.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x_ch = [1e200_f64, 2e200_f64];

    chol.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x_ch),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!((x_ch[0] - 1.0).abs() < 1e-14 && (x_ch[1] - 2.0).abs() < 1e-14);
}

#[test]
fn damped_ruiz_sweep0_and_qr_trsm_nonfinite_validation() {
    // 1. Sweep-0 damped sqrt-Ruiz on A = [[1e-220, 1e110], [1e-110, 2e220]].
    let a_skew =
        Mat::from_row_major_vec(2, 2, vec![1.0e-220_f64, 1.0e110, 1.0e-110, 2.0e220]).unwrap();
    let mut buf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(2, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(2, 1, Executor::Seq))
            .or(Qr::<f64>::factor_scratch_req(3, 2, Executor::Seq))
            .or(Qr::<f64>::solve_scratch_req(3, 2, 1, Executor::Seq))
            .or(trsm_scratch_req::<f64>(OpSide::Left, 3, 1, Executor::Seq)),
    );

    let lu = Lu::factor_with_scratch(
        a_skew.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("damped Ruiz LU factorization must succeed without sweep-0 underflow");
    let mut x = [2.0e-55_f64, 1.0e55];

    lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!((x[0] / 3.0e165 - 1.0).abs() < 1e-14, "x={x:?}");
    assert!((x[1] / (-1.0e-165) - 1.0).abs() < 1e-14, "x={x:?}");

    // 2. Qr rejects NaN/Inf in rhs even when n == 0 (m > 0, nrhs > 0) or tau == 0 (identity Q).
    let a_empty_cols = Mat::<f64>::zeros(3, 0);
    let qr_zero_n =
        Qr::factor(a_empty_cols.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();

    for bad in [f64::NAN, f64::INFINITY] {
        let mut rhs_bad = Mat::from_row_major_vec(3, 1, vec![1.0, bad, 2.0]).unwrap();

        assert_eq!(
            qr_zero_n.apply_q_in_place(rhs_bad.view_mut(), Executor::Seq, MemStack::new(&mut buf)),
            Err(SolveError::NonFinite)
        );
        assert_eq!(
            qr_zero_n.apply_q_conj_trans_in_place(
                rhs_bad.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf)
            ),
            Err(SolveError::NonFinite)
        );
        assert_eq!(
            qr_zero_n.solve_least_squares_in_place(
                rhs_bad.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf)
            ),
            Err(SolveError::NonFinite)
        );
    }

    // Identity reflectors (tau == [0.0; 2]) still reject NaN/Inf in rhs.
    let id_3x2 = Mat::from_fn(3, 2, |r, c| if r == c { 1.0_f64 } else { 0.0 });
    let qr_id = Qr::factor(id_3x2.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();

    let mut rhs_nan = Mat::from_row_major_vec(3, 1, vec![1.0, 2.0, f64::NAN]).unwrap();
    assert_eq!(
        qr_id.apply_q_in_place(rhs_nan.view_mut(), Executor::Seq, MemStack::new(&mut buf)),
        Err(SolveError::NonFinite)
    );

    let mut rhs_inf = Mat::from_row_major_vec(3, 1, vec![1.0, f64::NEG_INFINITY, 2.0]).unwrap();
    assert_eq!(
        solve_least_squares_raw(
            id_3x2.view(),
            &[0.0, 0.0],
            rhs_inf.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        Err(SolveError::NonFinite)
    );

    // 3. trsm rejects NaN/Inf in b even with Diag::Unit on I_3, and rejects off-diagonal NaN
    //    in the active triangle while ignoring opposite-triangle and Diag::Unit diagonal NaNs.
    let mut a_unit = Mat::<f64>::identity(3);
    a_unit[(0, 0)] = f64::NAN; // ignored under Diag::Unit
    a_unit[(0, 2)] = f64::NAN; // ignored under Side::Lower
    let mut b_ok = Mat::from_row_major_vec(3, 1, vec![1.0, 2.0, 3.0]).unwrap();

    trsm(
        OpSide::Left,
        Side::Lower,
        Diag::Unit,
        ConjTrans::NoTrans,
        a_unit.view(),
        b_ok.view_mut(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("Diag::Unit + Side::Lower must ignore diagonal and strict-upper NaNs");

    let mut b_nan = Mat::from_row_major_vec(3, 1, vec![1.0, f64::NAN, 3.0]).unwrap();
    assert_eq!(
        trsm(
            OpSide::Left,
            Side::Lower,
            Diag::Unit,
            ConjTrans::NoTrans,
            Mat::<f64>::identity(3).view(),
            b_nan.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        Err(SolveError::NonFinite)
    );

    let mut a_active_nan = Mat::<f64>::identity(3);
    a_active_nan[(2, 0)] = f64::NAN; // active strict-lower entry
    let mut b_zero = Mat::<f64>::zeros(3, 1); // even with b == 0, active triangle NaN must fail
    assert_eq!(
        trsm(
            OpSide::Left,
            Side::Lower,
            Diag::Unit,
            ConjTrans::NoTrans,
            a_active_nan.view(),
            b_zero.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        Err(SolveError::NonFinite)
    );
}
