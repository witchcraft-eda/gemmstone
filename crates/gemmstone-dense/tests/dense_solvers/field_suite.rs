use crate::common::{
    deterministic_val, hpd_matrix, max_abs, max_abs_diff, op_apply, well_conditioned_matrix,
};
use gemmstone_core::{Arithmetic as _, Conjugate as _, Magnitude as _};
use gemmstone_dense::{
    Cholesky, Complex, ConjTrans, Diag, Executor, Float, Lu, Mat, MemBuffer, MemStack, One, OpSide,
    Qr, Side, SolveError, Zero, componentwise_backward_error, solve_least_squares_raw,
    solve_with_cholesky_in_place, solve_with_factors_in_place, trsm, trsm_scratch_req,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

macro_rules! field_suite {
    ($mod_name:ident, $ty:ty, $tol:expr) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn trsm_all_variants_small_and_blocked() {
                for &k in &[0usize, 1, 7, 65, 96] {
                    let nrhs = 5;
                    let a_nonunit = well_conditioned_matrix::<$ty>(k);
                    let a_unit = Mat::from_fn(k, k, |r, c| {
                        let scale = 0.5 / (k.max(1) as f64);
                        let raw = deterministic_val::<$ty>(r * 131 + c * 17 + 5);
                        raw.scale(<$ty as gemmstone_core::Magnitude>::Real::from_f64(scale))
                    });
                    let mut buf = MemBuffer::new(
                        trsm_scratch_req::<$ty>(OpSide::Left, k, nrhs, Executor::Seq).or(
                            trsm_scratch_req::<$ty>(OpSide::Right, nrhs, k, Executor::Seq),
                        ),
                    );

                    for side in [Side::Lower, Side::Upper] {
                        for diag in [Diag::NonUnit, Diag::Unit] {
                            let a_full = match diag {
                                Diag::NonUnit => &a_nonunit,
                                Diag::Unit => &a_unit,
                            };

                            for trans in
                                [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans]
                            {
                                // Left: op(Tri(A)) * X = B
                                let x_true = Mat::from_fn(k, nrhs, |r, c| {
                                    deterministic_val::<$ty>(r * 19 + c * 41 + 1)
                                });
                                let mut b = Mat::<$ty>::zeros(k, nrhs);

                                for r in 0..k {
                                    for j in 0..nrhs {
                                        let mut s = <$ty>::ZERO;

                                        for p in 0..k {
                                            let a_rp = match (side, trans) {
                                                (Side::Lower, ConjTrans::NoTrans) => {
                                                    if p > r {
                                                        <$ty>::ZERO
                                                    } else if p == r && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        a_full[(r, p)]
                                                    }
                                                }
                                                (Side::Upper, ConjTrans::NoTrans) => {
                                                    if p < r {
                                                        <$ty>::ZERO
                                                    } else if p == r && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        a_full[(r, p)]
                                                    }
                                                }
                                                (
                                                    Side::Lower,
                                                    ConjTrans::Trans | ConjTrans::ConjTrans,
                                                ) => {
                                                    if p < r {
                                                        <$ty>::ZERO
                                                    } else if p == r && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        op_apply(a_full.view(), trans, r, p)
                                                    }
                                                }
                                                (
                                                    Side::Upper,
                                                    ConjTrans::Trans | ConjTrans::ConjTrans,
                                                ) => {
                                                    if p > r {
                                                        <$ty>::ZERO
                                                    } else if p == r && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        op_apply(a_full.view(), trans, r, p)
                                                    }
                                                }
                                            };
                                            s = gemmstone_core::Arithmetic::mul_add(
                                                a_rp,
                                                x_true[(p, j)],
                                                s,
                                            );
                                        }

                                        b[(r, j)] = s;
                                    }
                                }

                                trsm(
                                    OpSide::Left,
                                    side,
                                    diag,
                                    trans,
                                    a_full.view(),
                                    b.view_mut(),
                                    Executor::Seq,
                                    MemStack::new(&mut buf),
                                )
                                .unwrap();

                                let err = max_abs_diff(b.view(), x_true.view());
                                assert!(
                                    err <= $tol * (k.max(1) as f64),
                                    "Left trsm {side:?}/{diag:?}/{trans:?} k={k}: err={err}"
                                );

                                // Right: X * op(Tri(A)) = B
                                let x_true_r = Mat::from_fn(nrhs, k, |r, c| {
                                    deterministic_val::<$ty>(r * 23 + c * 59 + 2)
                                });
                                let mut br = Mat::<$ty>::zeros(nrhs, k);

                                for r in 0..nrhs {
                                    for j in 0..k {
                                        let mut s = <$ty>::ZERO;

                                        for p in 0..k {
                                            let a_pj = match (side, trans) {
                                                (Side::Lower, ConjTrans::NoTrans) => {
                                                    if j > p {
                                                        <$ty>::ZERO
                                                    } else if j == p && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        a_full[(p, j)]
                                                    }
                                                }
                                                (Side::Upper, ConjTrans::NoTrans) => {
                                                    if j < p {
                                                        <$ty>::ZERO
                                                    } else if j == p && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        a_full[(p, j)]
                                                    }
                                                }
                                                (
                                                    Side::Lower,
                                                    ConjTrans::Trans | ConjTrans::ConjTrans,
                                                ) => {
                                                    if j < p {
                                                        <$ty>::ZERO
                                                    } else if j == p && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        op_apply(a_full.view(), trans, p, j)
                                                    }
                                                }
                                                (
                                                    Side::Upper,
                                                    ConjTrans::Trans | ConjTrans::ConjTrans,
                                                ) => {
                                                    if j > p {
                                                        <$ty>::ZERO
                                                    } else if j == p && diag == Diag::Unit {
                                                        <$ty>::ONE
                                                    } else {
                                                        op_apply(a_full.view(), trans, p, j)
                                                    }
                                                }
                                            };
                                            s = gemmstone_core::Arithmetic::mul_add(
                                                x_true_r[(r, p)],
                                                a_pj,
                                                s,
                                            );
                                        }

                                        br[(r, j)] = s;
                                    }
                                }

                                trsm(
                                    OpSide::Right,
                                    side,
                                    diag,
                                    trans,
                                    a_full.view(),
                                    br.view_mut(),
                                    Executor::Seq,
                                    MemStack::new(&mut buf),
                                )
                                .unwrap();

                                let err = max_abs_diff(br.view(), x_true_r.view());
                                assert!(
                                    err <= $tol * (k.max(1) as f64),
                                    "Right trsm {side:?}/{diag:?}/{trans:?} k={k}: err={err}"
                                );
                            }
                        }
                    }
                }
            }

            #[test]
            fn lu_blocked_unblocked_odd_sizes_trans_and_multi_rhs() {
                for &n in &[0usize, 1, 2, 7, 31, 32, 65, 130, 257] {
                    // Use non-diagonally-dominant system with pivoting required!
                    let a = Mat::from_fn(n, n, |r, c| {
                        let base = deterministic_val::<$ty>(r * 101 + c * 37 + 9);

                        // Permute strong diagonal so partial pivoting MUST swap rows.
                        if n > 0 && ((r + 3) % n) == c {
                            base + <$ty as gemmstone_core::Arithmetic>::from_real(
                                <$ty as gemmstone_core::Magnitude>::Real::from_f64(
                                    (n as f64) * 0.5 + 3.0,
                                ),
                            )
                        } else {
                            base
                        }
                    });

                    let nrhs = 3;
                    let x_true = Mat::from_fn(n, nrhs, |r, c| {
                        deterministic_val::<$ty>(r * 13 + c * 71 + 4)
                    });

                    let req = Lu::<$ty>::factor_scratch_req(n, Executor::Seq)
                        .or(Lu::<$ty>::solve_scratch_req_for(n, nrhs, Executor::Seq))
                        .or(gemm_scratch_req::<$ty>(n, n, nrhs, Executor::Seq));
                    let mut buf = MemBuffer::new(req);

                    for equilibrate in [false, true] {
                        let lu = Lu::factor_with_scratch(
                            a.view(),
                            gemmstone_dense::LuOptions::default().equilibrate(equilibrate),
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();

                        for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                            let mut b = Mat::<$ty>::zeros(n, nrhs);

                            if trans == ConjTrans::NoTrans {
                                gemm(
                                    a.view(),
                                    x_true.view(),
                                    b.view_mut(),
                                    Accum::Replace,
                                    <$ty>::ONE,
                                    Executor::Seq,
                                    MemStack::new(&mut buf),
                                )
                                .unwrap();
                            } else {
                                for r in 0..n {
                                    for j in 0..nrhs {
                                        let mut s = <$ty>::ZERO;

                                        for p in 0..n {
                                            s = gemmstone_core::Arithmetic::mul_add(
                                                op_apply(a.view(), trans, r, p),
                                                x_true[(p, j)],
                                                s,
                                            );
                                        }

                                        b[(r, j)] = s;
                                    }
                                }
                            }

                            let b_orig = b.clone();
                            lu.solve_in_place(
                                b.view_mut(),
                                trans,
                                Executor::Seq,
                                MemStack::new(&mut buf),
                            )
                            .unwrap();

                            let err = max_abs_diff(b.view(), x_true.view());
                            let scale = max_abs(x_true.view()).max(1.0);
                            assert!(
                                err <= $tol * (n.max(1) as f64) * scale,
                                "LU n={n} eq={equilibrate} trans={trans:?}: err={err}"
                            );

                            if trans == ConjTrans::NoTrans && n > 0 {
                                let omega = componentwise_backward_error(
                                    a.view(),
                                    b_orig.view().column(0).unwrap(),
                                    b.view().column(0).unwrap(),
                                )
                                .unwrap();
                                assert!(
                                    omega.to_f64() <= $tol * (n as f64),
                                    "LU backward error n={n} eq={equilibrate}: {omega:?}"
                                );
                            }
                        }
                    }
                }
            }

            #[test]
            fn cholesky_lower_and_upper_preserve_opposite_triangle_and_reject_indefinite() {
                for &n in &[0usize, 1, 2, 7, 31, 32, 65, 130] {
                    let a = hpd_matrix::<$ty>(n);
                    let nrhs = 3;
                    let x_true = Mat::from_fn(n, nrhs, |r, c| {
                        deterministic_val::<$ty>(r * 17 + c * 43 + 11)
                    });
                    let mut b = Mat::<$ty>::zeros(n, nrhs);
                    let req = Cholesky::<$ty>::factor_scratch_req(n, Executor::Seq)
                        .or(Cholesky::<$ty>::solve_scratch_req_for(
                            n,
                            nrhs,
                            Executor::Seq,
                        ))
                        .or(gemm_scratch_req::<$ty>(n, n, nrhs, Executor::Seq));
                    let mut buf = MemBuffer::new(req);

                    gemm(
                        a.view(),
                        x_true.view(),
                        b.view_mut(),
                        Accum::Replace,
                        <$ty>::ONE,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    for side in [Side::Lower, Side::Upper] {
                        // Poison opposite triangle with sentinel and verify factor_in_place never touches it.
                        let sentinel = <$ty as gemmstone_core::Arithmetic>::from_real(
                            <$ty as gemmstone_core::Magnitude>::Real::from_f64(-999.0),
                        );
                        let mut work = a.clone();

                        for r in 0..n {
                            for c in 0..n {
                                let untouched = match side {
                                    Side::Lower => c > r,
                                    Side::Upper => r > c,
                                };

                                if untouched {
                                    work[(r, c)] = sentinel;
                                }
                            }
                        }

                        Cholesky::factor_in_place(
                            work.view_mut(),
                            side,
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();

                        for r in 0..n {
                            for c in 0..n {
                                let untouched = match side {
                                    Side::Lower => c > r,
                                    Side::Upper => r > c,
                                };

                                if untouched {
                                    assert_eq!(work[(r, c)], sentinel);
                                }
                            }
                        }

                        let mut sol = b.clone();
                        solve_with_cholesky_in_place(
                            work.view(),
                            side,
                            sol.view_mut(),
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();

                        let err = max_abs_diff(sol.view(), x_true.view());
                        let scale = max_abs(x_true.view()).max(1.0);
                        assert!(
                            err <= $tol * (n.max(1) as f64) * scale,
                            "Cholesky {side:?} n={n}: err={err}"
                        );
                    }
                }

                // Indefinite matrix must return NotPositiveDefinite for both sides.
                let mut indef = Mat::<$ty>::identity(4);
                indef[(2, 2)] = -<$ty>::ONE;
                let mut buf = MemBuffer::new(Cholesky::<$ty>::factor_scratch_req(4, Executor::Seq));

                for side in [Side::Lower, Side::Upper] {
                    assert_eq!(
                        Cholesky::factor(
                            indef.view(),
                            side,
                            Executor::Seq,
                            MemStack::new(&mut buf)
                        )
                        .unwrap_err(),
                        SolveError::not_positive_definite(2)
                    );
                }
            }

            #[test]
            fn qr_square_and_overdetermined_odd_sizes_and_blocked() {
                for &(m, n) in &[
                    (0usize, 0usize),
                    (1, 1),
                    (2, 2),
                    (7, 4),
                    (31, 17),
                    (32, 32),
                    (65, 65),
                    (130, 75),
                    (257, 130),
                ] {
                    let a = Mat::from_fn(m, n, |r, c| {
                        let base = deterministic_val::<$ty>(r * 67 + c * 23 + 7);

                        if r == c {
                            base + <$ty as gemmstone_core::Arithmetic>::from_real(
                                <$ty as gemmstone_core::Magnitude>::Real::from_f64(
                                    (m as f64) * 0.5 + 3.0,
                                ),
                            )
                        } else {
                            base
                        }
                    });
                    let nrhs = 3;
                    let req = Qr::<$ty>::factor_scratch_req(m, n, Executor::Seq)
                        .or(Qr::<$ty>::solve_scratch_req(m, n, nrhs, Executor::Seq))
                        .or(gemm_scratch_req::<$ty>(m, n, nrhs, Executor::Seq));
                    let mut buf = MemBuffer::new(req);

                    let qr = Qr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();

                    // Exact consistent system: b = A * x_true
                    let x_true = Mat::from_fn(n, nrhs, |r, c| {
                        deterministic_val::<$ty>(r * 19 + c * 31 + 5)
                    });
                    let mut b = Mat::<$ty>::zeros(m, nrhs);

                    gemm(
                        a.view(),
                        x_true.view(),
                        b.view_mut(),
                        Accum::Replace,
                        <$ty>::ONE,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    qr.solve_least_squares_in_place(
                        b.view_mut(),
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    let x_got = b.view().slice(0..n, 0..nrhs).unwrap();
                    let err = max_abs_diff(x_got, x_true.view());
                    let scale = max_abs(x_true.view()).max(1.0);
                    assert!(
                        err <= $tol * (m.max(1) as f64) * scale,
                        "QR consistent {m}x{n}: err={err}"
                    );

                    // Overdetermined inconsistent system: check normal equations A^H (A x - b) ≈ 0!
                    if m > n && n > 0 {
                        let b_inconsistent =
                            Mat::from_fn(m, 1, |r, _| deterministic_val::<$ty>(r * 41 + 19));
                        let mut rhs = b_inconsistent.clone();

                        qr.solve_least_squares_in_place(
                            rhs.view_mut(),
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();

                        let x_ls = rhs.view().slice(0..n, 0..1).unwrap();
                        let mut res = vec![<$ty>::ZERO; m];

                        for i in 0..m {
                            let mut s = -b_inconsistent[(i, 0)];

                            for j in 0..n {
                                s = gemmstone_core::Arithmetic::mul_add(a[(i, j)], x_ls[(j, 0)], s);
                            }

                            res[i] = s;
                        }

                        let mut max_orth = 0.0_f64;

                        for j in 0..n {
                            let mut s = <$ty>::ZERO;

                            for i in 0..m {
                                s = gemmstone_core::Arithmetic::mul_add(
                                    a[(i, j)].conj(),
                                    res[i],
                                    s,
                                );
                            }

                            max_orth = max_orth.max(s.abs().to_f64());
                        }

                        let norm_a = max_abs(a.view()).max(1.0);
                        let norm_b = max_abs(b_inconsistent.view()).max(1.0);
                        assert!(
                            max_orth <= $tol * (m as f64) * norm_a * norm_b,
                            "QR normal orthogonality {m}x{n}: {max_orth}"
                        );
                    }

                    // Verify apply_q_in_place and apply_q_conj_trans_in_place invert each other
                    // and reconstruct Q * R == A (tests blocked and unblocked Q application).
                    if m > 0 && n > 0 {
                        let probe = Mat::from_fn(m, 2, |r, c| {
                            deterministic_val::<$ty>(r * 53 + c * 29 + 3)
                        });
                        let mut rt = probe.clone();

                        qr.apply_q_conj_trans_in_place(
                            rt.view_mut(),
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();
                        qr.apply_q_in_place(rt.view_mut(), Executor::Seq, MemStack::new(&mut buf))
                            .unwrap();

                        assert!(
                            max_abs_diff(rt.view(), probe.view())
                                <= $tol * (m as f64) * max_abs(probe.view()).max(1.0),
                            "QR Q*Q^H*B != B for {m}x{n}"
                        );

                        // Extract upper triangular R into m x n matrix, apply Q -> must recover A.
                        let mut qr_recon = Mat::from_fn(m, n, |r, c| {
                            if r <= c {
                                qr.factors()[(r, c)]
                            } else {
                                <$ty>::ZERO
                            }
                        });
                        let mut q_buf =
                            MemBuffer::new(Qr::<$ty>::solve_scratch_req(m, n, n, Executor::Seq));

                        qr.apply_q_in_place(
                            qr_recon.view_mut(),
                            Executor::Seq,
                            MemStack::new(&mut q_buf),
                        )
                        .unwrap();

                        assert!(
                            max_abs_diff(qr_recon.view(), a.view())
                                <= $tol * (m as f64) * max_abs(a.view()).max(1.0),
                            "QR Q*R != A for {m}x{n}"
                        );
                    }
                }

                // Rank-deficient matrix must return RankDeficient on least squares solve.
                let rank_def = Mat::from_row_major_vec(
                    3,
                    2,
                    vec![
                        <$ty>::ONE,
                        <$ty>::ONE,
                        <$ty as gemmstone_core::Arithmetic>::from_real(
                            <$ty as gemmstone_core::Magnitude>::Real::from_f64(2.0),
                        ),
                        <$ty as gemmstone_core::Arithmetic>::from_real(
                            <$ty as gemmstone_core::Magnitude>::Real::from_f64(2.0),
                        ),
                        <$ty as gemmstone_core::Arithmetic>::from_real(
                            <$ty as gemmstone_core::Magnitude>::Real::from_f64(3.0),
                        ),
                        <$ty as gemmstone_core::Arithmetic>::from_real(
                            <$ty as gemmstone_core::Magnitude>::Real::from_f64(3.0),
                        ),
                    ],
                )
                .unwrap();
                let mut buf = MemBuffer::new(
                    Qr::<$ty>::factor_scratch_req(3, 2, Executor::Seq)
                        .or(Qr::<$ty>::solve_scratch_req(3, 2, 1, Executor::Seq)),
                );

                let qr =
                    Qr::factor(rank_def.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
                let mut rhs = Mat::from_row_major_vec(3, 1, vec![<$ty>::ONE; 3]).unwrap();

                assert_eq!(
                    qr.solve_least_squares_in_place(
                        rhs.view_mut(),
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap_err(),
                    SolveError::rank_deficient(1, 2)
                );
            }

            #[test]
            fn non_standard_strides_col_major_padded_transposed_and_negative() {
                let n = 70;
                let a = hpd_matrix::<$ty>(n);
                let x_true = Mat::from_fn(n, 2, |r, c| deterministic_val::<$ty>(r * 11 + c * 5));
                let mut b = Mat::<$ty>::zeros(n, 2);
                let req = Lu::<$ty>::factor_scratch_req(n, Executor::Seq)
                    .or(Lu::<$ty>::solve_scratch_req_for(n, 2, Executor::Seq))
                    .or(Cholesky::<$ty>::factor_scratch_req(n, Executor::Seq))
                    .or(Cholesky::<$ty>::solve_scratch_req_for(n, 2, Executor::Seq))
                    .or(Qr::<$ty>::factor_scratch_req(n, n, Executor::Seq))
                    .or(Qr::<$ty>::solve_scratch_req(n, n, 2, Executor::Seq))
                    .or(gemm_scratch_req::<$ty>(n, n, 2, Executor::Seq));
                let mut buf = MemBuffer::new(req);

                gemm(
                    a.view(),
                    x_true.view(),
                    b.view_mut(),
                    Accum::Replace,
                    <$ty>::ONE,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                // 1. Padded column-major + negative-stride reversed views for LU in-place.
                let mut col_mat = Mat::<$ty>::zeros_col_major_padded(n, n, n + 7).unwrap();
                col_mat
                    .view_mut()
                    .into_reverse_rows()
                    .into_reverse_cols()
                    .copy_from(a.view())
                    .unwrap();
                let mut perm = vec![0usize; n];

                Lu::factor_in_place(
                    col_mat.view_mut().into_reverse_rows().into_reverse_cols(),
                    &mut perm,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                let mut rhs_padded = Mat::<$ty>::zeros_padded(n, 2, 5).unwrap();
                rhs_padded
                    .view_mut()
                    .into_reverse_rows()
                    .copy_from(b.view())
                    .unwrap();

                solve_with_factors_in_place(
                    col_mat.view().reverse_rows().reverse_cols(),
                    &perm,
                    None,
                    rhs_padded.view_mut().into_reverse_rows(),
                    ConjTrans::NoTrans,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                assert!(
                    max_abs_diff(rhs_padded.view().reverse_rows(), x_true.view())
                        <= $tol * (n as f64) * max_abs(x_true.view()).max(1.0)
                );

                // 2. Transposed negative-stride view for Cholesky in-place.
                let mut chol_mat = Mat::<$ty>::zeros_padded(n, n, n + 5).unwrap();
                chol_mat
                    .view_mut()
                    .into_transpose()
                    .into_reverse_rows()
                    .copy_from(a.view())
                    .unwrap();

                Cholesky::factor_in_place(
                    chol_mat.view_mut().into_transpose().into_reverse_rows(),
                    Side::Lower,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                let mut sol_c = b.clone();
                solve_with_cholesky_in_place(
                    chol_mat.view().transpose().reverse_rows(),
                    Side::Lower,
                    sol_c.view_mut(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                assert!(
                    max_abs_diff(sol_c.view(), x_true.view())
                        <= $tol * (n as f64) * max_abs(x_true.view()).max(1.0)
                );

                // 3. Column-major negative-stride view for QR in-place.
                let mut qr_mat = Mat::<$ty>::zeros_col_major(n, n);
                qr_mat
                    .view_mut()
                    .into_reverse_cols()
                    .copy_from(a.view())
                    .unwrap();
                let mut tau = vec![<$ty>::ZERO; n];

                Qr::factor_in_place(
                    qr_mat.view_mut().into_reverse_cols(),
                    &mut tau,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                let mut sol_q = b.clone();
                solve_least_squares_raw(
                    qr_mat.view().reverse_cols(),
                    &tau,
                    sol_q.view_mut(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                assert!(
                    max_abs_diff(sol_q.view(), x_true.view())
                        <= $tol * (n as f64) * max_abs(x_true.view()).max(1.0)
                );

                // Also verify blocked (full MemStack) matches unblocked (empty MemStack) for LU, Cholesky, QR.
                {
                    let mut unblk_lu = a.clone();
                    let mut unblk_perm = vec![0usize; n];
                    Lu::factor_in_place(
                        unblk_lu.view_mut(),
                        &mut unblk_perm,
                        Executor::Seq,
                        MemStack::new(&mut []),
                    )
                    .unwrap();

                    let mut blk_lu = a.clone();
                    let mut blk_perm = vec![0usize; n];
                    Lu::factor_in_place(
                        blk_lu.view_mut(),
                        &mut blk_perm,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    assert_eq!(unblk_perm, blk_perm);
                    assert!(
                        max_abs_diff(unblk_lu.view(), blk_lu.view())
                            <= $tol * (n as f64) * max_abs(a.view()).max(1.0)
                    );

                    let mut unblk_ch = a.clone();
                    Cholesky::factor_in_place(
                        unblk_ch.view_mut(),
                        Side::Lower,
                        Executor::Seq,
                        MemStack::new(&mut []),
                    )
                    .unwrap();

                    let mut blk_ch = a.clone();
                    Cholesky::factor_in_place(
                        blk_ch.view_mut(),
                        Side::Lower,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    assert!(
                        max_abs_diff(unblk_ch.view(), blk_ch.view())
                            <= $tol * (n as f64) * max_abs(a.view()).max(1.0)
                    );

                    let mut unblk_qr = a.clone();
                    let mut unblk_tau = vec![<$ty>::ZERO; n];
                    Qr::factor_in_place(
                        unblk_qr.view_mut(),
                        &mut unblk_tau,
                        Executor::Seq,
                        MemStack::new(&mut []),
                    )
                    .unwrap();

                    let mut blk_qr = a.clone();
                    let mut blk_tau = vec![<$ty>::ZERO; n];
                    Qr::factor_in_place(
                        blk_qr.view_mut(),
                        &mut blk_tau,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    assert!(
                        max_abs_diff(unblk_qr.view(), blk_qr.view())
                            <= $tol * (n as f64) * max_abs(a.view()).max(1.0)
                    );
                }
            }
        }
    };
}

field_suite!(dense_f32, f32, 1e-4);
field_suite!(dense_f64, f64, 1e-11);
field_suite!(dense_c32, Complex<f32>, 1e-4);
field_suite!(dense_c64, Complex<f64>, 1e-11);
