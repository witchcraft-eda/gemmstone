//! Comprehensive numerical tests for column-pivoted rank-revealing QR (`ColPivQr<T>`)
//! and Hager–Higham 1-norm reciprocal condition estimation (`estimate_rcond_1`) across
//! `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`.
use gemmstone_core::Magnitude;

use gemmstone_core::{One, Zero};
use gemmstone_dense::{
    Cholesky, ColPivQr, Complex, ConjTrans, Elementary, Executor, Float, GemmScalar, KernelScalar,
    Lu, Mat, MatrixView, MemBuffer, MemStack, Side, SolveError, estimate_rcond_1_with,
    matrix_hermitian_norm_1, matrix_norm_1, rcond_estimate_scratch_req,
    solve_col_piv_qr_least_squares_raw,
};

fn frob_norm<T: KernelScalar>(a: MatrixView<'_, T>) -> T::Real {
    let (m, n) = a.shape();
    let mut scale = T::Real::ZERO;
    for i in 0..m {
        for j in 0..n {
            let v = a[(i, j)].abs();
            if v > scale {
                scale = v;
            }
        }
    }
    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }
    let st = T::from_real(scale);
    let mut sum = T::Real::ZERO;
    for i in 0..m {
        for j in 0..n {
            let s = KernelScalar::div_fast(a[(i, j)], st);
            sum += s.abs_sq();
        }
    }
    scale * sum.sqrt()
}

fn mat_mul_naive<T: KernelScalar>(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Mat<T> {
    let (m, k) = a.shape();
    let (kb, n) = b.shape();
    assert_eq!(k, kb);
    Mat::from_fn(m, n, |r, c| {
        let mut s = T::ZERO;
        for l in 0..k {
            s = gemmstone_core::Arithmetic::mul_add(a[(r, l)], b[(l, c)], s);
        }
        s
    })
}

fn mat_conj_trans<T: KernelScalar>(a: MatrixView<'_, T>) -> Mat<T> {
    let (m, n) = a.shape();
    Mat::from_fn(n, m, |r, c| a[(c, r)].conj())
}

trait TestScalar: GemmScalar {
    fn sample(r: usize, c: usize, salt: usize) -> Self;
    fn tol() -> Self::Real;
}

impl TestScalar for f32 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 17 + c * 31 + salt * 13) % 37) as f32 - 18.0;
        let h2 = ((r * 7 + c * 23 + salt * 5) % 19) as f32 - 9.0;
        h * 0.125 + h2 * 0.03
    }
    fn tol() -> f32 {
        2e-4
    }
}

impl TestScalar for f64 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 17 + c * 31 + salt * 13) % 37) as f64 - 18.0;
        let h2 = ((r * 7 + c * 23 + salt * 5) % 19) as f64 - 9.0;
        h * 0.125 + h2 * 0.03
    }
    fn tol() -> f64 {
        1e-11
    }
}

impl TestScalar for Complex<f32> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(
            f32::sample(r, c, salt),
            f32::sample(c + 3, r + 5, salt + 11),
        )
    }
    fn tol() -> f32 {
        3e-4
    }
}

impl TestScalar for Complex<f64> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(
            f64::sample(r, c, salt),
            f64::sample(c + 3, r + 5, salt + 11),
        )
    }
    fn tol() -> f64 {
        2e-11
    }
}

fn check_col_piv_qr_all_aspects<T: TestScalar>() {
    // Cover tall (m > n), square (m == n), wide (m < n), and sizes > QR_BLOCK (64).
    let shapes = [
        (0, 0),
        (4, 0),
        (0, 5),
        (1, 1),
        (1, 4),
        (4, 1),
        (11, 7),
        (9, 9),
        (7, 13),
        (75, 68),
        (68, 76),
    ];

    for (idx, &(m, n)) in shapes.iter().enumerate() {
        let a = Mat::from_fn(m, n, |r, c| {
            let base = T::sample(r, c, idx + 1);
            if r == c {
                base + T::from_real(T::Real::from_f64(3.0))
            } else {
                base
            }
        });

        let req = ColPivQr::<T>::factor_scratch_req(m, n, Executor::Seq)
            .or(ColPivQr::<T>::apply_q_scratch_req(
                m,
                n,
                m.max(3),
                Executor::Seq,
            ))
            .or(ColPivQr::<T>::solve_scratch_req(m, n, 3, Executor::Seq));
        let mut buf = MemBuffer::new(req);

        let qr = ColPivQr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
        assert_eq!(qr.shape(), (m, n));
        assert_eq!(qr.col_perm().len(), n);

        // Verify col_perm is a valid bijection of 0..n.
        let mut seen = vec![false; n];
        for &p in qr.col_perm() {
            assert!(p < n && !seen[p]);
            seen[p] = true;
        }

        if m == 0 || n == 0 {
            assert_eq!(qr.rank(), 0);
            let b_empty = Mat::<T>::zeros(m, 2);
            let mut x_empty = Mat::from_fn(n, 2, |_, _| T::ONE);
            let r = qr
                .solve_least_squares_in_place(
                    b_empty.view(),
                    x_empty.view_mut(),
                    None,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            assert_eq!(r, 0);
            for i in 0..n {
                for j in 0..2 {
                    assert_eq!(x_empty[(i, j)], T::ZERO);
                }
            }
            continue;
        }

        let k_max = m.min(n);
        assert_eq!(qr.rank(), k_max);

        // Verify R diagonal magnitudes are monotonically non-increasing.
        let r_mat = qr.r();
        for i in 0..k_max.saturating_sub(1) {
            let cur = r_mat[(i, i)].abs();
            let nxt = r_mat[(i + 1, i + 1)].abs();
            assert!(
                cur + T::tol() * cur.max(T::Real::ONE) >= nxt,
                "R diagonal non-monotonic at {i}: {cur:?} < {nxt:?}"
            );
        }

        // Verify Q is unitary and Q_thin * R == A * P.
        let q_full = qr.q_full(Executor::Seq, MemStack::new(&mut buf)).unwrap();
        let q_h = mat_conj_trans(q_full.view());
        let qhq = mat_mul_naive(q_h.view(), q_full.view());
        let mut id_err = Mat::<T>::identity(m);
        for i in 0..m {
            for j in 0..m {
                id_err[(i, j)] = qhq[(i, j)] - id_err[(i, j)];
            }
        }
        assert!(
            frob_norm(id_err.view()) < T::tol(),
            "Q unitarity residual too large for ({m}, {n})"
        );

        let q_thin = qr.q_thin(Executor::Seq, MemStack::new(&mut buf)).unwrap();
        let qr_prod = mat_mul_naive(q_thin.view(), r_mat.view());
        let ap = Mat::from_fn(m, n, |r, c| a[(r, qr.col_perm()[c])]);
        let diff = Mat::from_fn(m, n, |r, c| qr_prod[(r, c)] - ap[(r, c)]);
        let rel_err = KernelScalar::div_fast(
            frob_norm(diff.view()),
            frob_norm(a.view()).max(T::Real::ONE),
        );
        assert!(
            rel_err < T::tol(),
            "factorization residual ||Q*R - A*P||/||A|| = {rel_err:?} for ({m}, {n})"
        );

        // Least-squares / underdetermined solve check with 3 RHS columns.
        let b = Mat::from_fn(m, 3, |r, c| T::sample(r + 2, c + 7, idx + 19));
        let mut x = Mat::<T>::zeros(n, 3);
        let used_rank = qr
            .solve_least_squares_in_place(
                b.view(),
                x.view_mut(),
                None,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
        assert_eq!(used_rank, k_max);

        let ax = mat_mul_naive(a.view(), x.view());
        let res = Mat::from_fn(m, 3, |r, c| ax[(r, c)] - b[(r, c)]);
        if m <= n {
            // Underdetermined / square full-row-rank: A * X == B directly!
            let rel_b = KernelScalar::div_fast(
                frob_norm(res.view()),
                frob_norm(b.view()).max(T::Real::ONE),
            );
            assert!(rel_b < T::tol(), "underdetermined residual {rel_b:?}");
        } else {
            // Overdetermined full-column-rank: normal residual A^H * (A * X - B) == 0!
            let a_h = mat_conj_trans(a.view());
            let normal_res = mat_mul_naive(a_h.view(), res.view());
            let scale = frob_norm(a.view()) * frob_norm(b.view());
            let rel_nr =
                KernelScalar::div_fast(frob_norm(normal_res.view()), scale.max(T::Real::ONE));
            assert!(rel_nr < T::tol(), "normal equation residual {rel_nr:?}");
        }
    }
}

fn check_col_piv_qr_rank_deficient<T: TestScalar>() {
    // Construct a 12 x 10 matrix of exact rank 4 via outer product U(12 x 4) * V(4 x 10),
    // and also a 8 x 14 wide matrix of exact rank 3.
    for &(m, n, true_rank) in &[(12usize, 10usize, 4usize), (8, 14, 3)] {
        let u = Mat::from_fn(m, true_rank, |r, k| {
            T::sample(r + 1, k + 2, 3)
                + if r == k {
                    T::from_real(T::Real::from_f64(2.5))
                } else {
                    T::ZERO
                }
        });
        let v = Mat::from_fn(true_rank, n, |k, c| {
            T::sample(k + 5, c + 1, 7)
                + if k == c {
                    T::from_real(T::Real::from_f64(2.0))
                } else {
                    T::ZERO
                }
        });
        let a = mat_mul_naive(u.view(), v.view());

        let req = ColPivQr::<T>::factor_scratch_req(m, n, Executor::Seq)
            .or(ColPivQr::<T>::solve_scratch_req(m, n, 2, Executor::Seq));
        let mut buf = MemBuffer::new(req);

        let qr = ColPivQr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
        let rtol = T::tol();
        assert_eq!(qr.numerical_rank(rtol), true_rank);

        let b = Mat::from_fn(m, 2, |r, c| T::sample(r + 3, c + 9, 29));
        let mut x = Mat::<T>::zeros(n, 2);
        let used_rank = qr
            .solve_least_squares_in_place(
                b.view(),
                x.view_mut(),
                Some(rtol),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
        assert_eq!(used_rank, true_rank);

        // Basic solution has at most `true_rank` nonzero rows, and satisfies A^H * (A * X - B) == 0.
        let mut nnz_rows = 0usize;
        for i in 0..n {
            if x[(i, 0)] != T::ZERO || x[(i, 1)] != T::ZERO {
                nnz_rows += 1;
            }
        }
        assert!(nnz_rows <= true_rank);

        let ax = mat_mul_naive(a.view(), x.view());
        let res = Mat::from_fn(m, 2, |r, c| ax[(r, c)] - b[(r, c)]);
        let a_h = mat_conj_trans(a.view());
        let normal_res = mat_mul_naive(a_h.view(), res.view());
        let denom = frob_norm(a.view()) * frob_norm(b.view());
        let rel = KernelScalar::div_fast(frob_norm(normal_res.view()), denom.max(T::Real::ONE));
        assert!(
            rel < T::tol() * T::Real::from_f64(10.0),
            "rank-deficient normal residual {rel:?} for ({m}, {n}) rank {true_rank}"
        );
    }
}

#[test]
fn col_piv_qr_f32_f64_c32_c64_rectangular_and_rank_deficient() {
    check_col_piv_qr_all_aspects::<f32>();
    check_col_piv_qr_all_aspects::<f64>();
    check_col_piv_qr_all_aspects::<Complex<f32>>();
    check_col_piv_qr_all_aspects::<Complex<f64>>();

    check_col_piv_qr_rank_deficient::<f32>();
    check_col_piv_qr_rank_deficient::<f64>();
    check_col_piv_qr_rank_deficient::<Complex<f32>>();
    check_col_piv_qr_rank_deficient::<Complex<f64>>();
}

#[test]
fn col_piv_qr_norm_downdate_cancellation_recomputation_and_strided_views() {
    // Column 0 has norm 2.0 along e_0.
    // Column 1 has [1.0, 1e-10, 1e-10]^T: in IEEE-754 f64, sqrt(1 + 2e-20) == 1.0,
    // so after eliminating row 0 (|R_{0,1}| = 1.0), naive downdating computes
    // 1 - (1.0 / 1.0)^2 = 0.0 and mistakes column 1's remaining norm (1.414e-10) for 0!
    // Column 2 has [0.0, 5e-11, 5e-11]^T (norm 7.071e-11 < 1.414e-10).
    // With tol3z = sqrt(EPSILON) cancellation recomputation, column 1 MUST be pivoted
    // ahead of column 2 (`col_perm == [0, 1, 2]`).
    let a = Mat::from_row_major_vec(
        3,
        3,
        vec![
            2.0_f64, 1.0, 0.0, //
            0.0, 1.0e-10, 5.0e-11, //
            0.0, 1.0e-10, -5.0e-11, //
        ],
    )
    .unwrap();
    let mut buf = MemBuffer::new(
        ColPivQr::<f64>::factor_scratch_req(3, 3, Executor::Seq)
            .or(ColPivQr::<f64>::solve_scratch_req(3, 3, 1, Executor::Seq)),
    );
    let qr = ColPivQr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
    assert_eq!(
        qr.col_perm(),
        &[0, 1, 2],
        "cancellation recomputation failed to pivot column 1 ahead of column 2"
    );
    assert_eq!(qr.numerical_rank(1e-14), 3);
    assert_eq!(qr.numerical_rank(1e-8), 1);

    // Verify zero matrix and subnormal-scaled matrix (`1e-305`) rank detection & raw in-place path.
    let zero_mat = Mat::<f64>::zeros(5, 4);
    let qr_zero =
        ColPivQr::factor(zero_mat.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
    assert_eq!(qr_zero.rank(), 0);
    assert_eq!(qr_zero.numerical_rank(0.0), 0);

    let tiny = 1.0e-305_f64;
    let mut col_major = Mat::<f64>::zeros_col_major_padded(4, 3, 7).unwrap();
    // Rank-2 matrix at subnormal-adjacent scale `1e-305`: col 2 = col 0 + col 1.
    for r in 0..4 {
        let c0 = ((r + 1) as f64) * tiny;
        let c1 = (((r * 3 + 2) % 5 + 1) as f64) * tiny;
        col_major[(r, 0)] = c0;
        col_major[(r, 1)] = c1;
        col_major[(r, 2)] = c0 + c1;
    }
    let mut tau = [0.0_f64; 3];
    let mut perm = [0usize; 3];
    let mut fbuf = MemBuffer::new(
        ColPivQr::<f64>::factor_scratch_req(4, 3, Executor::Seq)
            .or(ColPivQr::<f64>::solve_scratch_req(4, 3, 1, Executor::Seq)),
    );
    let mut work = col_major.clone();
    ColPivQr::factor_in_place(
        work.view_mut(),
        &mut tau,
        &mut perm,
        Executor::Seq,
        MemStack::new(&mut fbuf),
    )
    .unwrap();
    let b = Mat::from_fn(4, 1, |r, _| col_major[(r, 0)] * 2.0 - col_major[(r, 1)]);
    let mut sol = Mat::<f64>::zeros(3, 1);
    let rank = solve_col_piv_qr_least_squares_raw(
        work.view(),
        &tau,
        &perm,
        b.view(),
        sol.view_mut(),
        Some(1e-10),
        Executor::Seq,
        MemStack::new(&mut fbuf),
    )
    .unwrap();
    assert_eq!(rank, 2);
    let ax = mat_mul_naive(col_major.view(), sol.view());
    for r in 0..4 {
        assert!((ax[(r, 0)] - b[(r, 0)]).abs() <= 1e-12 * tiny * 10.0);
    }
}

fn exact_rcond_1_via_lu<T: TestScalar>(a: MatrixView<'_, T>) -> T::Real {
    let n = a.nrows();
    if n == 0 {
        return T::Real::ONE;
    }
    let anorm = matrix_norm_1(a).unwrap();
    if anorm == T::Real::ZERO {
        return T::Real::ZERO;
    }
    let mut buf = MemBuffer::new(
        Lu::<T>::factor_scratch_req(n, Executor::Seq).or(Lu::<T>::solve_scratch_req(
            n,
            n,
            Executor::Seq,
        )),
    );
    let lu = Lu::factor_with_scratch(
        a,
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut inv = Mat::<T>::identity(n);
    lu.solve_in_place(
        inv.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let ainv_norm = matrix_norm_1(inv.view()).unwrap();
    KernelScalar::div_fast(T::Real::ONE, anorm * ainv_norm)
}

fn check_rcond_all_types<T: TestScalar>() {
    // 1. Identity, diagonal with 1e5 spread, general unsymmetric, and SPD/HPD matrices.
    let id = Mat::<T>::identity(6);
    let mut buf = MemBuffer::new(
        Lu::<T>::factor_scratch_req(12, Executor::Seq)
            .or(Lu::<T>::rcond_scratch_req(12, Executor::Seq))
            .or(Cholesky::<T>::factor_scratch_req(12, Executor::Seq))
            .or(Cholesky::<T>::rcond_scratch_req(12, Executor::Seq)),
    );
    let lu_id = Lu::factor_with_scratch(
        id.view(),
        gemmstone_dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let rc_id = lu_id
        .estimate_rcond_1(
            matrix_norm_1(id.view()).unwrap(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    assert!((rc_id - T::Real::ONE).abs() <= T::tol());

    // Diagonal spread 1 .. 10^4 => kappa_1 = 10^4 => rcond_1 = 10^-4.
    let diag = Mat::from_fn(5, 5, |r, c| {
        if r == c {
            let v = [1.0, 10.0, 100.0, 1_000.0, 10_000.0][r];
            T::from_real(T::Real::from_f64(v))
        } else {
            T::ZERO
        }
    });
    for eq in [false, true] {
        let lu_d = Lu::factor_with_scratch(
            diag.view(),
            gemmstone_dense::LuOptions::default().equilibrate(eq),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let rc_d = lu_d
            .estimate_rcond_1(
                matrix_norm_1(diag.view()).unwrap(),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
        let expected = T::Real::from_f64(1e-4);
        assert!(
            KernelScalar::div_fast((rc_d - expected).abs(), expected) < T::Real::from_f64(1e-3),
            "diagonal rcond mismatch (eq={eq}): got {rc_d:?}, expected {expected:?}"
        );
    }

    // General unsymmetric & ill-conditioned Cauchy/Hilbert-like matrix (n = 7).
    let n = 7;
    let g_mat = Mat::from_fn(n, n, |r, c| {
        let base = T::from_real(T::Real::from_f64(1.0 / ((r + c + 1) as f64)));
        if r == c {
            base + T::from_real(T::Real::from_f64(0.02))
        } else {
            base + T::sample(r, c, 5).scale(T::Real::from_f64(0.01))
        }
    });
    let exact_gen = exact_rcond_1_via_lu(g_mat.view());
    let anorm_gen = matrix_norm_1(g_mat.view()).unwrap();
    for eq in [false, true] {
        let lu_g = Lu::factor_with_scratch(
            g_mat.view(),
            gemmstone_dense::LuOptions::default().equilibrate(eq),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let est_g = lu_g
            .estimate_rcond_1(anorm_gen, Executor::Seq, MemStack::new(&mut buf))
            .unwrap();
        let ratio = est_g / exact_gen;
        // Higham 1-norm estimator satisfies est <= ||A^{-1}||_1 => rcond_est >= rcond_exact,
        // and accurately tracks the true 1-norm within a small constant factor (typically exact!).
        assert!(
            ratio >= T::Real::from_f64(0.95) && ratio <= T::Real::from_f64(2.5),
            "unsymmetric rcond ratio {ratio:?} (est={est_g:?}, exact={exact_gen:?}, eq={eq})"
        );
    }

    // SPD / HPD matrix `M = B^H * B + 0.05 * I` tested via Cholesky (Lower and Upper).
    let b = Mat::from_fn(8, 8, |r, c| T::sample(r + 1, c + 3, 17));
    let bh = mat_conj_trans(b.view());
    let mut hpd = mat_mul_naive(bh.view(), b.view());
    for i in 0..8 {
        hpd[(i, i)] = T::from_real(hpd[(i, i)].real() + T::Real::from_f64(0.05));
    }
    let exact_hpd = exact_rcond_1_via_lu(hpd.view());
    let full_norm = matrix_norm_1(hpd.view()).unwrap();

    for side in [Side::Lower, Side::Upper] {
        // Poison opposite triangle to verify matrix_hermitian_norm_1 & Cholesky only read `side`.
        let mut tri_only = hpd.clone();
        for i in 0..8 {
            for j in 0..8 {
                let poison = match side {
                    Side::Lower => i < j,
                    Side::Upper => i > j,
                };
                if poison {
                    tri_only[(i, j)] = T::from_real(T::Real::from_f64(999_999.0));
                }
            }
        }
        let h_norm = matrix_hermitian_norm_1(tri_only.view(), side).unwrap();
        assert!((h_norm - full_norm).abs() <= T::tol() * full_norm);

        let chol = Cholesky::factor(
            tri_only.view(),
            side,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let est_chol = chol
            .estimate_rcond_1(h_norm, Executor::Seq, MemStack::new(&mut buf))
            .unwrap();
        let ratio = est_chol / exact_hpd;
        assert!(
            ratio >= T::Real::from_f64(0.95) && ratio <= T::Real::from_f64(2.5),
            "Cholesky ({side:?}) rcond ratio {ratio:?} (est={est_chol:?}, exact={exact_hpd:?})"
        );
    }
}

#[test]
fn hager_higham_rcond_1_accuracy_solve_budget_and_edge_cases() {
    check_rcond_all_types::<f32>();
    check_rcond_all_types::<f64>();
    check_rcond_all_types::<Complex<f32>>();
    check_rcond_all_types::<Complex<f64>>();

    // Higham's 3x3 cancellation matrix where B = A^{-1} = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]]:
    // x = [1/3, 1/3, 1/3]^T gives ||B x||_1 = 1 even though ||B||_1 = 3.
    // A = B^{-1} = [[0, -0.5, -0.5], [-0.5, 0, -0.5], [-0.5, -0.5, 0]] (||A||_1 = 1, ||A^{-1}||_1 = 3 => rcond = 1/3).
    let a_cancel = Mat::from_row_major_vec(
        3,
        3,
        vec![
            0.0_f64, -0.5, -0.5, //
            -0.5, 0.0, -0.5, //
            -0.5, -0.5, 0.0, //
        ],
    )
    .unwrap();
    let mut buf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(3, Executor::Seq)
            .or(Lu::<f64>::rcond_scratch_req(3, Executor::Seq)),
    );
    let lu_cancel = Lu::factor_with_scratch(
        a_cancel.view(),
        gemmstone_dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let rc_cancel = lu_cancel
        .estimate_rcond_1(
            matrix_norm_1(a_cancel.view()).unwrap(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    assert!(
        (rc_cancel - (1.0 / 3.0)).abs() < 1e-14,
        "Higham 3x3 cancellation matrix must find exact rcond = 1/3, got {rc_cancel}"
    );

    // Explicit solve-budget audit: verify <= 5 NoTrans and <= 5 ConjTrans solves across 30 matrices.
    for trial in 0..30usize {
        let n = 2 + (trial % 15);
        let mat = Mat::from_fn(n, n, |r, c| {
            let v = Complex::<f64>::sample(r, c, trial + 1);
            if r == c {
                v + Complex::from_cartesian(2.5, 0.1)
            } else {
                v
            }
        });
        let anorm = matrix_norm_1(mat.view()).unwrap();
        let mut sbuf = MemBuffer::new(Lu::<Complex<f64>>::factor_scratch_req(n, Executor::Seq).or(
            rcond_estimate_scratch_req::<Complex<f64>>(
                n,
                Lu::<Complex<f64>>::solve_scratch_req(n, 1, Executor::Seq),
            ),
        ));
        let lu = Lu::factor_with_scratch(
            mat.view(),
            gemmstone_dense::LuOptions::default(),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();
        let mut no_trans_count = 0usize;
        let mut conj_trans_count = 0usize;
        let rc =
            estimate_rcond_1_with(n, anorm, MemStack::new(&mut sbuf), |trans, v, sub_stack| {
                match trans {
                    ConjTrans::NoTrans => no_trans_count += 1,
                    ConjTrans::ConjTrans | ConjTrans::Trans => conj_trans_count += 1,
                }
                lu.solve_vec_in_place(v, trans, Executor::Seq, sub_stack)
            })
            .unwrap();
        assert!(rc > 0.0 && rc <= 1.0);
        assert!(
            no_trans_count <= 5 && conj_trans_count <= 5,
            "exceeded 5-solve budget on trial {trial}: no_trans={no_trans_count}, conj_trans={conj_trans_count}"
        );
    }

    // Edge cases: 0x0, 1x1, a_norm_1 == 0, negative/NaN a_norm_1, and extreme scale 1e250.
    let empty = Mat::<f64>::zeros(0, 0);
    let lu0 = Lu::factor_with_scratch(
        empty.view(),
        gemmstone_dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(
        lu0.estimate_rcond_1(0.0, Executor::Seq, MemStack::new(&mut []))
            .unwrap(),
        1.0
    );

    let one = Mat::from_row_major_vec(1, 1, vec![4.0_f64]).unwrap();
    let lu1 = Lu::factor_with_scratch(
        one.view(),
        gemmstone_dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(
        lu1.estimate_rcond_1(4.0, Executor::Seq, MemStack::new(&mut buf))
            .unwrap(),
        1.0
    );
    assert_eq!(
        lu1.estimate_rcond_1(0.0, Executor::Seq, MemStack::new(&mut buf))
            .unwrap(),
        0.0
    );
    assert!(matches!(
        lu1.estimate_rcond_1(-1.0, Executor::Seq, MemStack::new(&mut buf)),
        Err(SolveError::InvalidOption {
            name: "a_norm_1",
            ..
        })
    ));
    assert_eq!(
        lu1.estimate_rcond_1(f64::NAN, Executor::Seq, MemStack::new(&mut buf)),
        Err(SolveError::NonFinite)
    );

    // Extreme scaling: A = 1e250 * diag(1, 10) => ||A||_1 = 1e251, ||A^{-1}||_1 = 1e-250,
    // naive product 1e251 * 1e-250 = 10 -> rcond = 0.1 (must not overflow!).
    let huge = Mat::from_row_major_vec(2, 2, vec![1.0e250_f64, 0.0, 0.0, 1.0e251]).unwrap();
    let lu_huge = Lu::factor_with_scratch(
        huge.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let rc_huge = lu_huge
        .estimate_rcond_1(
            matrix_norm_1(huge.view()).unwrap(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    assert!((rc_huge - 0.1).abs() < 1e-14, "got {rc_huge}");
}

#[test]
fn zero_rank_tolerance_keeps_every_nonzero_pivot() {
    let a = Mat::from_fn(2, 2, |i, j| if i == j { [1e200f64, 1e-200][i] } else { 0. });
    let mut m = MemBuffer::new(ColPivQr::<f64>::factor_scratch_req(2, 2, Executor::Seq));
    let qr = ColPivQr::factor(a.view(), Executor::Seq, MemStack::new(&mut m)).unwrap();
    assert_eq!(qr.numerical_rank(0.), 2);
    assert_eq!(qr.numerical_rank(f64::EPSILON), 1);
}

#[test]
fn col_piv_qr_kahan_matrix_unblocked_and_blocked_rank_revealing_accuracy() {
    // Classic Kahan matrix `K_n(c, s) = diag(1, s, s^2, ..., s^{n-1}) * U(c)` (`c^2 + s^2 = 1`),
    // plus rank-deficient Kahan matrix (last `drop_k` columns made exact linear combinations of
    // leading columns), tested across BOTH unblocked (`n = 20`) and blocked `DLAQPS` (`n = 72`)!
    let c = 0.28_f64;
    let s = (1.0 - c * c).sqrt(); // 0.96

    for &(n, drop_k) in &[(20usize, 4usize), (72usize, 8usize)] {
        let mut s_pows = vec![1.0_f64; n];
        for i in 1..n {
            s_pows[i] = s_pows[i - 1] * s;
        }
        let kahan_full = Mat::from_fn(n, n, |r, col| {
            if r > col {
                0.0
            } else if r == col {
                s_pows[r]
            } else {
                -c * s_pows[r]
            }
        });

        let mut buf = MemBuffer::new(
            ColPivQr::<f64>::factor_scratch_req(n, n, Executor::Seq)
                .or(ColPivQr::<f64>::apply_q_scratch_req(n, n, n, Executor::Seq))
                .or(ColPivQr::<f64>::solve_scratch_req(n, n, 2, Executor::Seq)),
        );
        let qr_full =
            ColPivQr::factor(kahan_full.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
        assert_eq!(qr_full.numerical_rank(1e-12), n);

        let q_mat = qr_full
            .q_full(Executor::Seq, MemStack::new(&mut buf))
            .unwrap();
        let r_mat = qr_full.r();
        let qr_prod = mat_mul_naive(q_mat.view(), r_mat.view());
        let ap = Mat::from_fn(n, n, |r, col| kahan_full[(r, qr_full.col_perm()[col])]);
        let diff = Mat::from_fn(n, n, |r, col| qr_prod[(r, col)] - ap[(r, col)]);
        let rel_err = frob_norm(diff.view()) / frob_norm(kahan_full.view());
        assert!(
            rel_err < 1e-13,
            "Kahan n={n} ||Q*R - A*P||_F / ||A||_F = {rel_err:e}"
        );

        // Rank-deficient Kahan matrix of exact rank `n - drop_k`:
        let true_rank = n - drop_k;
        let mut kahan_def = kahan_full.clone();
        for col in true_rank..n {
            let c0 = col % true_rank;
            let c1 = (col * 3 + 1) % true_rank;
            for r in 0..n {
                kahan_def[(r, col)] = 0.75 * kahan_full[(r, c0)] - 0.5 * kahan_full[(r, c1)];
            }
        }
        let qr_def =
            ColPivQr::factor(kahan_def.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
        assert_eq!(
            qr_def.numerical_rank(1e-11),
            true_rank,
            "rank-deficient Kahan n={n} expected rank {true_rank}, got {}",
            qr_def.numerical_rank(1e-11)
        );
    }
}
