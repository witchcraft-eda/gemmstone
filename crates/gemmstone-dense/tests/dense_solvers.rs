//! Comprehensive dense solver verification across `f32`, `f64`, `Complex<f32>`, `Complex<f64>`:
//! - All 12 `trsm` variants (Left/Right × Lower/Upper × NoTrans/Trans/ConjTrans × Unit/NonUnit)
//! - Blocked vs unblocked LU, Cholesky (Lower/Upper), and Householder QR across odd sizes
//!   (0, 1, 2, 7, 31, 32, 65, 130, 257) and non-standard strides (row/col/padded/transposed/negative)
//! - Ported `solver_range` numerical edge cases (subnormal grid, `MAX/4` + `from_bits(1)`,
//!   singular, non-finite, ill-conditioned, normalized-RHS retry, iterative refinement)
use cauldrun_scheduler::ThreadPool;
use gemmstone_core::Arithmetic as _;
use gemmstone_core::Conjugate;
use gemmstone_core::Magnitude;
use gemmstone_dense::{
    Cholesky, Complex, ConjTrans, Diag, Executor, Float, HermitianEigen, KernelScalar, Lu, Mat,
    MatrixView, MemBuffer, MemStack, One, OpSide, Qr, RefinementStatus, Schur, Side, SolveError,
    VectorView, VectorViewMut, Zero, componentwise_backward_error, solve_least_squares_raw,
    solve_with_cholesky_in_place, solve_with_factors_in_place, trsm, trsm_scratch_req,
    validate_backward_error,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

trait TestField: KernelScalar {
    fn from_re_im(re: f64, im: f64) -> Self;
}
impl TestField for f32 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re as f32
    }
}
impl TestField for f64 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
}
impl TestField for Complex<f32> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re as f32, im as f32)
    }
}
impl TestField for Complex<f64> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re, im)
    }
}

fn deterministic_val<T: TestField>(seed: usize) -> T {
    let re = (((seed.wrapping_mul(37) + 13) % 97) as f64 / 48.0) - 1.0;
    let im = (((seed.wrapping_mul(53) + 7) % 89) as f64 / 44.0) - 1.0;
    T::from_re_im(re, im)
}

fn well_conditioned_matrix<T: TestField>(n: usize) -> Mat<T> {
    let diag_boost = (n as f64) * 1.5 + 2.0;
    Mat::from_fn(n, n, |r, c| {
        let base = deterministic_val::<T>(r * 131 + c * 17 + 5);
        if r == c {
            base + T::from_real(T::Real::from_f64(diag_boost))
        } else {
            base
        }
    })
}

fn hpd_matrix<T: TestField>(n: usize) -> Mat<T> {
    // Build A = M^H * M + n * I (strictly Hermitian positive definite).
    let m = Mat::from_fn(n, n, |r, c| deterministic_val::<T>(r * 73 + c * 29 + 3));
    let mut a = Mat::<T>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut sum = T::ZERO;
            for k in 0..n {
                sum = gemmstone_core::Arithmetic::mul_add(m[(k, i)].conj(), m[(k, j)], sum);
            }
            if i == j {
                sum = T::from_real(sum.real() + T::Real::from_f64(n as f64 + 2.0));
            }
            a[(i, j)] = sum;
        }
    }
    a
}

fn op_apply<T: KernelScalar>(a: MatrixView<'_, T>, trans: ConjTrans, r: usize, c: usize) -> T {
    match trans {
        ConjTrans::NoTrans => a[(r, c)],
        ConjTrans::Trans => a[(c, r)],
        ConjTrans::ConjTrans => a[(c, r)].conj(),
    }
}

fn max_abs_diff<T: KernelScalar>(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut worst = 0.0_f64;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let d = (a[(r, c)] - b[(r, c)]).abs().to_f64();
            if d > worst {
                worst = d;
            }
        }
    }
    worst
}

fn max_abs<T: KernelScalar>(a: MatrixView<'_, T>) -> f64 {
    let mut worst = 0.0_f64;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let v = a[(r, c)].abs().to_f64();
            if v > worst {
                worst = v;
            }
        }
    }
    worst
}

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
                        // Compute r = A * x_ls - b_inconsistent
                        let mut res = vec![<$ty>::ZERO; m];
                        for i in 0..m {
                            let mut s = -b_inconsistent[(i, 0)];
                            for j in 0..n {
                                s = gemmstone_core::Arithmetic::mul_add(a[(i, j)], x_ls[(j, 0)], s);
                            }
                            res[i] = s;
                        }
                        // Verify A^H * r ≈ 0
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

                // Normalized-RHS retry: A = diag(tiny, tiny), b = [tiny, 2*tiny] -> x = [1, 2]
                // Equilibrated RHS = b / row_scale = [1, 2] (fine), OR A = diag(tiny, 1), b = [tiny*tiny_ok, ...]
                // Better test: A = diag(0.25 * MIN_POSITIVE, 0.25 * MIN_POSITIVE), b = [MAX / 2, MAX / 4] -> overflows
                // Whereas A = diag(1e-20, 1e-20), b = [1e-20, 2e-20] -> exact [1, 2],
                // And A = [[1, 1], [1, -1]] * 1e-20, b = [MAX * 0.5, 0.0] -> equilibrated b/1e-20 overflows without RHS normalization,
                // wait solution itself would be ~MAX/1e-20 (unrepresentable).
                // For a representable solution where equilibrated RHS overflows:
                // Row 0 has row_scale = small, col 0 has col_scale = 1, wait:
                // A = [[small, 0], [0, 1]], b = [small * (MAX/2), 1] -> x = [MAX/2, 1], equilibrated RHS is [MAX/2, 1].
                // Now take A = [[small, small], [small, -small]] where small = 2^-30 (f32) or 2^-200 (f64):
                // Actually take A = [[1.0, 0.0], [0.0, small]] and b = [small * small_ok, ...]:
                // Exact test from units/tests/matrices.rs:
                // rhs_normalization_avoids_overflow_for_a_representable_solution:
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
fn sym_eigen_f64_f32_sides_repeated_and_extreme_scales() {
    let mut seed = 0x51A1_E16E_0001_u64;
    let mut next_f64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    for n in [0usize, 1, 2, 3, 7, 16, 40] {
        let mut a = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = next_f64();
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
        }
        let mut lower_only = a.clone();
        let mut upper_only = a.clone();
        for i in 0..n {
            for j in (i + 1)..n {
                lower_only[(i, j)] = f64::NAN;
                upper_only[(j, i)] = f64::NAN;
            }
        }
        let mut buf = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(n, Executor::Seq));
        for (src, side) in [
            (lower_only.view(), Side::Lower),
            (upper_only.view(), Side::Upper),
        ] {
            let eig =
                HermitianEigen::compute(src, side, Executor::Seq, MemStack::new(&mut buf)).unwrap();
            let vals = eig.eigenvalues();
            let q = eig.eigenvectors();
            assert_eq!(vals.len(), n);
            for w in vals.windows(2) {
                assert!(w[0] <= w[1] + 1e-12, "unsorted eigenvalues: {w:?}");
            }
            let mut max_orth = 0.0_f64;
            let mut max_rec = 0.0_f64;
            let mut a_norm = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    a_norm = a_norm.max(a[(i, j)].abs());
                    let mut qtq = 0.0;
                    let mut rec = 0.0;
                    for k in 0..n {
                        qtq += q[(k, i)] * q[(k, j)];
                        rec += q[(i, k)] * vals[k] * q[(j, k)];
                    }
                    let id = if i == j { 1.0 } else { 0.0 };
                    max_orth = max_orth.max((qtq - id).abs());
                    max_rec = max_rec.max((rec - a[(i, j)]).abs());
                }
            }
            assert!(max_orth < 1e-12, "n={n} side={side:?} orth={max_orth}");
            assert!(
                max_rec <= 1e-11 * a_norm.max(1.0),
                "n={n} side={side:?} rec={max_rec}"
            );
        }
    }

    for scale in [f64::MIN_POSITIVE * 0.25, 1e-200, 1e200] {
        let a = Mat::from_row_major_vec(
            3,
            3,
            vec![
                2.0 * scale,
                -scale,
                0.0,
                -scale,
                2.0 * scale,
                -scale,
                0.0,
                -scale,
                2.0 * scale,
            ],
        )
        .unwrap();
        let mut buf = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(3, Executor::Seq));
        let eig = HermitianEigen::compute(
            a.view(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let expected = [
            (2.0 - std::f64::consts::SQRT_2) * scale,
            2.0 * scale,
            (2.0 + std::f64::consts::SQRT_2) * scale,
        ];
        for (got, exp) in eig.eigenvalues().iter().zip(expected) {
            assert!((got - exp).abs() <= 1e-11 * scale.abs());
        }
    }

    let a32 = Mat::from_row_major_vec(
        3,
        3,
        vec![4.0_f32, 1.0, -2.0, 1.0, 3.0, 0.5, -2.0, 0.5, 5.0],
    )
    .unwrap();
    let mut buf32 = MemBuffer::new(HermitianEigen::<f32>::compute_scratch_req(3, Executor::Seq));
    let eig32 = HermitianEigen::compute(
        a32.view(),
        Side::Upper,
        Executor::Seq,
        MemStack::new(&mut buf32),
    )
    .unwrap();
    let q32 = eig32.eigenvectors();
    for i in 0..3 {
        for j in 0..3 {
            let mut rec = 0.0_f32;
            for k in 0..3 {
                rec += q32[(i, k)] * eig32.eigenvalues()[k] * q32[(j, k)];
            }
            assert!((rec - a32[(i, j)]).abs() < 1e-5);
        }
    }
}

#[test]
fn real_schur_handles_cyclic_skew_companion_random_and_extreme_scales() {
    let verify_schur = |a: &Mat<f64>, label: &str| -> Vec<Complex<f64>> {
        let n = a.nrows();
        let mut buf = MemBuffer::new(Schur::<f64>::compute_scratch_req(n, Executor::Seq));
        let schur = Schur::compute(a.view(), Executor::Seq, MemStack::new(&mut buf))
            .unwrap_or_else(|e| panic!("{label}: Schur failed: {e:?}"));
        let q = schur.q();
        let t = schur.t();

        for i in 0..n {
            for j in 0..n {
                if i > j + 1 {
                    assert_eq!(
                        t[(i, j)],
                        0.0,
                        "{label}: non-zero below subdiagonal at ({i},{j})"
                    );
                }
            }
        }
        for i in 1..n.saturating_sub(1) {
            assert!(
                !(t[(i, i - 1)] != 0.0 && t[(i + 1, i)] != 0.0),
                "{label}: adjacent nonzero subdiagonals at {i}"
            );
        }

        let mut a_norm = 0.0_f64;
        let mut max_orth = 0.0_f64;
        let mut max_rec = 0.0_f64;
        let mut qt = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a_norm = a_norm.max(a[(i, j)].abs());
                let mut sum_qt = 0.0;
                let mut sum_orth = 0.0;
                for k in 0..n {
                    sum_qt += q[(i, k)] * t[(k, j)];
                    sum_orth += q[(k, i)] * q[(k, j)];
                }
                qt[(i, j)] = sum_qt;
                max_orth = max_orth.max((sum_orth - if i == j { 1.0 } else { 0.0 }).abs());
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut rec = 0.0;
                for k in 0..n {
                    rec += qt[(i, k)] * q[(j, k)];
                }
                max_rec = max_rec.max((rec - a[(i, j)]).abs());
            }
        }
        assert!(max_orth < 1e-11, "{label}: orth={max_orth}");
        assert!(
            max_rec <= 1e-10 * a_norm.max(1.0),
            "{label}: rec={max_rec} (norm={a_norm})"
        );
        schur.eigenvalues()
    };

    // 1. 5x5 cyclic permutation matrix (exceptional shifts; 5th roots of unity).
    let mut cyc = Mat::<f64>::zeros(5, 5);
    for i in 0..5 {
        cyc[((i + 1) % 5, i)] = 1.0;
    }
    let eigs_cyc = verify_schur(&cyc, "cyclic_5x5");
    assert_eq!(eigs_cyc.len(), 5);
    for z in &eigs_cyc {
        let z2 = *z * *z;
        let z5 = z2 * z2 * *z;
        assert!((z5 - Complex::from_cartesian(1.0, 0.0)).abs() < 1e-11);
    }

    // 2. Skew-symmetric 4x4 (purely imaginary complex conjugate pairs).
    let skew = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0, 2.0, -1.0, 0.5, -2.0, 0.0, 3.0, -0.25, 1.0, -3.0, 0.0, 1.5, -0.5, 0.25, -1.5, 0.0,
        ],
    )
    .unwrap();
    let eigs_skew = verify_schur(&skew, "skew_4x4");
    for z in &eigs_skew {
        assert!(
            z.real().abs() < 1e-12,
            "skew eig has nonzero real part: {z:?}"
        );
    }

    // 3. Companion matrix with exact known roots: 1, 2, -1±2i.
    let comp = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0, 0.0, 0.0, -10.0, 1.0, 0.0, 0.0, 11.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0,
        ],
    )
    .unwrap();
    let mut eigs_comp = verify_schur(&comp, "companion_4x4");
    eigs_comp.sort_by(|a, b| {
        a.real()
            .total_cmp(&b.real())
            .then(a.imag().total_cmp(&b.imag()))
    });
    let expected = [
        Complex::from_cartesian(-1.0, -2.0),
        Complex::from_cartesian(-1.0, 2.0),
        Complex::from_cartesian(1.0, 0.0),
        Complex::from_cartesian(2.0, 0.0),
    ];
    for (got, exp) in eigs_comp.iter().zip(expected) {
        assert!((*got - exp).abs() < 1e-11, "got {got:?} vs {exp:?}");
    }

    // 4. Defective Jordan block (repeated eigenvalue 3).
    let jordan = Mat::from_row_major_vec(
        4,
        4,
        vec![
            3.0, 1.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 3.0,
        ],
    )
    .unwrap();
    let eigs_j = verify_schur(&jordan, "jordan_4x4");
    for z in &eigs_j {
        assert!((*z - Complex::from_cartesian(3.0, 0.0)).abs() < 1e-12);
    }

    // 5. Random general unsymmetric matrices up to n=32 and extreme scales 1e-180 / 1e180.
    let mut seed = 0x5C40_0007_u64;
    let mut next_f64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    for n in [0usize, 1, 2, 3, 8, 20, 32] {
        let mut a = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] = next_f64();
            }
        }
        verify_schur(&a, &format!("random_{n}"));
    }
    for scale in [1e-180_f64, 1e180_f64] {
        let mut scaled = comp.clone();
        for i in 0..4 {
            for j in 0..4 {
                scaled[(i, j)] *= scale;
            }
        }
        verify_schur(&scaled, &format!("scaled_{scale:e}"));
    }

    // 6. f32 Schur decomposition.
    let comp32 = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0_f32, 0.0, 0.0, -10.0, 1.0, 0.0, 0.0, 11.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0,
        ],
    )
    .unwrap();
    let mut buf32 = MemBuffer::new(Schur::<f32>::compute_scratch_req(4, Executor::Seq));
    let schur32 = Schur::compute(comp32.view(), Executor::Seq, MemStack::new(&mut buf32)).unwrap();
    let mut e32 = schur32.eigenvalues();
    e32.sort_by(|a, b| {
        a.real()
            .total_cmp(&b.real())
            .then(a.imag().total_cmp(&b.imag()))
    });
    assert!((e32[0].real() + 1.0).abs() < 1e-4 && (e32[0].imag() + 2.0).abs() < 1e-4);
    assert!((e32[3].real() - 2.0).abs() < 1e-4);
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
fn blocked_complex_hpd_ill_conditioned_cholesky_and_non_hermitian_rejection() {
    let n = 80;
    // Build complex HPD A = B^H * B + diag(d) with condition number ~ 1e10.
    let mut seed = 0xC010_5EED_u64;
    let mut next_f64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut b = Mat::<Complex<f64>>::zeros(n, n);
    for i in 0..n {
        let scale = if i < 16 { 1.0 } else { 1e-5 };
        for j in 0..n {
            b[(i, j)] = Complex::from_cartesian(next_f64() * scale, next_f64() * scale);
        }
    }
    let mut a = Mat::<Complex<f64>>::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = Complex::ZERO;
            for k in 0..n {
                sum = gemmstone_core::Arithmetic::mul_add(b[(k, i)].conj(), b[(k, j)], sum);
            }
            if i == j {
                a[(i, i)] = Complex::from_cartesian(sum.real() + 1e-10, 0.0);
            } else {
                a[(i, j)] = sum;
                a[(j, i)] = sum.conj();
            }
        }
    }

    let req = Cholesky::<Complex<f64>>::factor_scratch_req(n, Executor::Seq).or(
        Cholesky::<Complex<f64>>::solve_scratch_req_for(n, 2, Executor::Seq),
    );
    let mut buf = MemBuffer::new(req);

    for side in [Side::Lower, Side::Upper] {
        let chol =
            Cholesky::factor(a.view(), side, Executor::Seq, MemStack::new(&mut buf)).unwrap();
        let x_true: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::from_cartesian(((i % 7) as f64) - 3.0, ((i % 5) as f64) * 0.5))
            .collect();
        let mut rhs = vec![Complex::ZERO; n];
        for i in 0..n {
            for j in 0..n {
                rhs[i] = gemmstone_core::Arithmetic::mul_add(a[(i, j)], x_true[j], rhs[i]);
            }
        }
        let orig_rhs = rhs.clone();
        chol.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let berr = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&orig_rhs),
            VectorView::from_slice(&rhs),
        )
        .unwrap();
        assert!(berr < 1e-12, "side {side:?} backward error {berr:e}");
    }

    // Non-Hermitian diagonal must still be rejected upfront.
    let mut bad = a;
    bad[(n - 1, n - 1)] = Complex::from_cartesian(bad[(n - 1, n - 1)].real(), 0.25);
    assert_eq!(
        Cholesky::factor(
            bad.view(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut buf)
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );
}

#[test]
fn odd_k_trsm_scratch_and_blocked_overflow_detection() {
    for &n in &[65usize, 129] {
        let mut u = Mat::<Complex<f64>>::zeros(n, n);
        for i in 0..n {
            u[(i, i)] = Complex::from_cartesian(2.5, -0.3);
            for j in (i + 1)..n {
                u[(i, j)] = Complex::from_cartesian(
                    0.01 / ((j - i + 1) as f64),
                    -0.005 / ((j - i + 1) as f64),
                );
            }
        }
        let nrhs = 3;
        let x_true = Mat::from_fn(n, nrhs, |r, c| {
            Complex::from_cartesian((r as f64) * 0.1 + (c as f64), -((r % 4) as f64) * 0.2)
        });
        let mut b = Mat::<Complex<f64>>::zeros(n, nrhs);
        for i in 0..n {
            for j in 0..nrhs {
                let mut sum = Complex::ZERO;
                for k in i..n {
                    sum = gemmstone_core::Arithmetic::mul_add(u[(i, k)], x_true[(k, j)], sum);
                }
                b[(i, j)] = sum;
            }
        }
        // Backward Left Upper NoTrans exercises the (half, rest, nrhs) odd-k split.
        let req = trsm_scratch_req::<Complex<f64>>(OpSide::Left, n, nrhs, Executor::Seq);
        let mut buf = MemBuffer::new(req);
        trsm(
            OpSide::Left,
            Side::Upper,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            u.view(),
            b.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let mut max_err = 0.0_f64;
        for i in 0..n {
            for j in 0..nrhs {
                max_err = max_err.max((b[(i, j)] - x_true[(i, j)]).abs());
            }
        }
        assert!(max_err < 1e-11, "odd-k={n} backward trsm err={max_err:e}");
    }

    // Blocked Diag::Unit TRSM overflow must report OutOfRange instead of Ok with Inf/NaN.
    let n = 66;
    let mut l = Mat::<f64>::identity(n);
    l[(40, 0)] = 1e200;
    let mut b = Mat::<f64>::zeros(n, 2);
    b[(0, 0)] = 1e200;
    let req = trsm_scratch_req::<f64>(OpSide::Left, n, 2, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    assert_eq!(
        trsm(
            OpSide::Left,
            Side::Lower,
            Diag::Unit,
            ConjTrans::NoTrans,
            l.view(),
            b.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap_err(),
        SolveError::OutOfRange
    );
}

#[test]
fn householder_qr_near_max_avoids_reflector_overflow() {
    let big = f64::MAX * 0.75;
    let a = Mat::from_row_major_vec(2, 2, vec![big, 0.0, big * 0.1, big * 0.5]).unwrap();
    let mut buf = MemBuffer::new(Qr::<f64>::factor_scratch_req(2, 2, Executor::Seq));
    let qr = Qr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
    let r00 = qr.factors()[(0, 0)].abs();
    let expected = (1.0_f64).hypot(0.1) * big;
    assert!((r00 - expected).abs() / expected < 1e-14);
}

#[test]
fn sym_eigen_graded_tridiagonal_preserves_small_eigenvalue() {
    // Graded matrix with 20 orders of magnitude between eigenvalues:
    // global `tst1` deflation prematurely drops e[0]=1e-6; local geometric-mean deflation preserves it.
    let a = Mat::from_row_major_vec(
        3,
        3,
        vec![1e10_f64, 1e-6, 0.0, 1e-6, 1e-10, 1e-12, 0.0, 1e-12, 2e-10],
    )
    .unwrap();
    let mut buf = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(3, Executor::Seq));
    let eig = HermitianEigen::compute(
        a.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let vals = eig.eigenvalues();
    assert!((vals[2] - 1e10).abs() / 1e10 < 1e-14);
    assert!((vals[0] - 1e-10).abs() / 1e-10 < 1e-3, "got {vals:?}");
    assert!((vals[1] - 2e-10).abs() / 2e-10 < 1e-3, "got {vals:?}");
}

#[test]
fn real_schur_standardizes_near_coincident_real_2x2_and_trans_refinement() {
    // 2x2 block with same-sign b, c and tiny discriminant b*c << 4*eps*scale^2 MUST triangularize.
    let a = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 1e-10, 1e-10, 1.0]).unwrap();
    let mut buf = MemBuffer::new(Schur::<f64>::compute_scratch_req(2, Executor::Seq));
    let schur = Schur::compute(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
    assert_eq!(
        schur.t()[(1, 0)],
        0.0,
        "expected canonical triangular 2x2: {:?}",
        schur.t()
    );

    // Complex transpose & conjugate-transpose iterative refinement.
    let n = 4;
    let cmat = Mat::from_fn(n, n, |r, c| {
        let base = 1.0_f32 / ((r + c + 1) as f32);
        Complex::from_cartesian(
            base,
            if r == c {
                0.05
            } else {
                0.01 * ((r as f32) - (c as f32))
            },
        )
    });
    let x_true: Vec<Complex<f32>> = (0..n)
        .map(|i| Complex::from_cartesian((i + 1) as f32, -0.5 * (i as f32)))
        .collect();
    let req = Lu::<Complex<f32>>::factor_scratch_req(n, Executor::Seq)
        .or(Lu::<Complex<f32>>::solve_scratch_req_for(
            n,
            1,
            Executor::Seq,
        ))
        .or(Lu::<Complex<f32>>::refine_scratch_req(n, Executor::Seq));
    let mut rbuf = MemBuffer::new(req);
    let lu = Lu::factor_with_scratch(
        cmat.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut rbuf),
    )
    .unwrap();
    for trans in [ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut b = vec![Complex::ZERO; n];
        for i in 0..n {
            for j in 0..n {
                let aij = match trans {
                    ConjTrans::Trans => cmat[(j, i)],
                    ConjTrans::ConjTrans => cmat[(j, i)].conj(),
                    ConjTrans::NoTrans => unreachable!(),
                };
                b[i] = gemmstone_core::Arithmetic::mul_add(aij, x_true[j], b[i]);
            }
        }
        let mut x = b.clone();
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut x),
            trans,
            Executor::Seq,
            MemStack::new(&mut rbuf),
        )
        .unwrap();
        let rep = lu
            .refine_with_trans_in_place(
                cmat.view(),
                trans,
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                5,
                Executor::Seq,
                MemStack::new(&mut rbuf),
            )
            .unwrap();
        assert!(
            rep.final_backward_error <= rep.initial_backward_error
                && rep.final_backward_error < 1e-6,
            "trans {trans:?} refine report: {rep:?}"
        );
    }
}

#[test]
fn damped_ruiz_sweep0_and_qr_trsm_nonfinite_validation() {
    use gemmstone_dense::{Diag, OpSide, solve_least_squares_raw, trsm, trsm_scratch_req};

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
