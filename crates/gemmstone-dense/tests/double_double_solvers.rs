//! Comprehensive high-condition-number integration tests for `~105`-bit [`DoubleDouble`] dense
//! solvers (`DdLu`, `DdCholesky`, `DdQr`, `DdSvd`, and `DdSchur`).

use gemmstone_dense::double_double::{
    DdCholesky, DdLu, DdQr, DdSchur, DdSvd, DoubleDouble, dd_frobenius_norm, dd_from_i64,
    dd_hilbert, dd_mat_from_f64, dd_mat_to_f64, dd_matmul, dd_matmul_trans, dd_max_abs_diff,
    dd_rational,
};
use gemmstone_dense::{Mat, NumericError, One, Side, SolveError, Zero};

fn dd_eye(n: usize) -> Mat<DoubleDouble> {
    Mat::from_fn(n, n, |r, c| {
        if r == c {
            DoubleDouble::ONE
        } else {
            DoubleDouble::ZERO
        }
    })
}

fn dd_sub(a: &Mat<DoubleDouble>, b: &Mat<DoubleDouble>) -> Mat<DoubleDouble> {
    assert_eq!(a.shape(), b.shape());

    Mat::from_fn(a.nrows(), a.ncols(), |r, c| a[(r, c)] - b[(r, c)])
}

fn dd_rel_frob_err(a: &Mat<DoubleDouble>, b: &Mat<DoubleDouble>) -> DoubleDouble {
    let diff = dd_sub(a, b);
    let denom = dd_frobenius_norm(b.view());

    if denom.is_zero() {
        dd_frobenius_norm(diff.view())
    } else {
        dd_frobenius_norm(diff.view()) / denom
    }
}

fn dd_orthogonality_err(q: gemmstone_dense::MatrixView<'_, DoubleDouble>) -> DoubleDouble {
    let qtq = dd_matmul_trans(q, true, q, false).expect("Q^T Q dimensions match");
    let eye = dd_eye(q.ncols());

    dd_frobenius_norm(dd_sub(&qtq, &eye).view())
}

fn dd_vec_norm_2(v: &[DoubleDouble]) -> DoubleDouble {
    let mut sum_sq = DoubleDouble::ZERO;

    for &x in v {
        sum_sq += x * x;
    }

    sum_sq.sqrt()
}

fn dd_mat_vec_mul(a: &Mat<DoubleDouble>, x: &[DoubleDouble]) -> Vec<DoubleDouble> {
    let (m, n) = a.shape();
    assert_eq!(n, x.len());

    let mut out = vec![DoubleDouble::ZERO; m];

    for (r, slot) in out.iter_mut().enumerate() {
        let mut acc = DoubleDouble::ZERO;

        for (c, &xc) in x.iter().enumerate() {
            acc += a[(r, c)] * xc;
        }

        *slot = acc;
    }

    out
}

fn dd_col_mat(v: &[DoubleDouble]) -> Mat<DoubleDouble> {
    Mat::from_fn(v.len(), 1, |r, _| v[r])
}

/// Evaluate characteristic polynomial `p(lambda) = det(lambda I - T)` and its derivative
/// `p'(lambda)` for a symmetric tridiagonal matrix with diagonal `diag` and off-diagonal `off`.
fn sym_tridiag_charpoly(
    diag: &[DoubleDouble],
    off: &[DoubleDouble],
    lambda: DoubleDouble,
) -> (DoubleDouble, DoubleDouble) {
    let mut p_prev = DoubleDouble::ZERO;
    let mut p_curr = DoubleDouble::ONE;
    let mut dp_prev = DoubleDouble::ZERO;
    let mut dp_curr = DoubleDouble::ZERO;

    for i in 0..diag.len() {
        let diff = lambda - diag[i];
        let off_sq = if i > 0 {
            off[i - 1] * off[i - 1]
        } else {
            DoubleDouble::ZERO
        };

        let p_next = diff * p_curr - off_sq * p_prev;
        let dp_next = p_curr + diff * dp_curr - off_sq * dp_prev;

        p_prev = p_curr;
        p_curr = p_next;
        dp_prev = dp_curr;
        dp_curr = dp_next;
    }

    (p_curr, dp_curr)
}

/// Compute the largest eigenvalue of a symmetric tridiagonal matrix to full `~105`-bit accuracy
/// via Sturm-bracketed bisection followed by Newton–Raphson polishing in `DoubleDouble`.
fn sym_tridiag_largest_eig_dd(diag: &[DoubleDouble], off: &[DoubleDouble]) -> DoubleDouble {
    // Gershgorin upper bound strictly exceeds the largest eigenvalue.
    let mut hi = DoubleDouble::from(12.0);
    let mut lo = DoubleDouble::from(10.5);

    // Confirm sign change on [lo, hi] (for W_21^+ top eigenvalues live near 10.746).
    let (p_lo, _) = sym_tridiag_charpoly(diag, off, lo);
    let (p_hi, _) = sym_tridiag_charpoly(diag, off, hi);
    assert!(p_lo < DoubleDouble::ZERO && p_hi > DoubleDouble::ZERO);

    for _ in 0..40 {
        let mid = (lo + hi).halved();
        let (p_mid, _) = sym_tridiag_charpoly(diag, off, mid);

        if p_mid > DoubleDouble::ZERO {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let mut x = (lo + hi).halved();

    for _ in 0..12 {
        let (p, dp) = sym_tridiag_charpoly(diag, off, x);

        if p.is_zero() {
            break;
        }

        let step = p / dp;
        x -= step;

        if step.abs() < DoubleDouble::from(1.0e-31) * x.abs() {
            break;
        }
    }

    x
}

/// Build an `n × n` orthonormal matrix deterministically from a non-trivial integer seed using
/// `DdQr`.
fn dd_deterministic_orthogonal(n: usize, seed: i64) -> Mat<DoubleDouble> {
    let raw = Mat::from_fn(n, n, |r, c| {
        let num = ((r as i64 + 1) * (c as i64 + 3) + seed * (r as i64 - c as i64 + 2)) % 19 - 9;
        let base = dd_from_i64(num) / dd_from_i64((r + c + 2) as i64);

        if r == c {
            base + DoubleDouble::from(4.0)
        } else {
            base
        }
    });

    let qr = DdQr::factor(raw.view()).expect("seed matrix QR succeeds");

    Mat::from_view(qr.q())
}

#[test]
fn dd_helpers_and_exact_rationals() {
    let big = (1_i64 << 60) + 123_456_789_i64;
    let dd_big = dd_from_i64(big);
    let dd_big_plus_one = dd_from_i64(big + 1);

    assert_eq!(dd_big_plus_one - dd_big, DoubleDouble::ONE);
    assert_eq!(
        dd_from_i64(i64::MIN) + dd_from_i64(i64::MAX),
        -DoubleDouble::ONE
    );

    let third = dd_rational(1, 3);
    let residual = (third * dd_from_i64(3) - DoubleDouble::ONE).abs();

    assert!(
        residual.rounded() < 1.0e-31,
        "1/3 * 3 residual = {residual:e}"
    );

    let a_f64 = Mat::from_rows([[1.5_f64, -2.25], [3.0, 4.5], [-0.5, 2.0]]);
    let b_f64 = Mat::from_rows([[2.0_f64, 1.0, -1.0], [0.5, -3.0, 4.0]]);
    let a_dd = dd_mat_from_f64(a_f64.view());
    let b_dd = dd_mat_from_f64(b_f64.view());

    assert_eq!(dd_mat_to_f64(a_dd.view()), a_f64);

    let ab = dd_matmul(a_dd.view(), b_dd.view()).expect("AB dimensions match");
    let at_bt =
        dd_matmul_trans(b_dd.view(), true, a_dd.view(), true).expect("B^T A^T dimensions match");
    let ab_t = ab.transpose();

    assert!(
        dd_max_abs_diff(ab_t.view(), at_bt.view())
            .expect("same shape")
            .is_zero()
    );

    let extreme_hi = Mat::from_rows([[DoubleDouble::ONE.shifted(800), DoubleDouble::ZERO]]);
    let extreme_lo = Mat::from_rows([[DoubleDouble::ONE.shifted(-800), DoubleDouble::ZERO]]);

    assert_eq!(
        dd_frobenius_norm(extreme_hi.view()),
        DoubleDouble::ONE.shifted(800)
    );
    assert_eq!(
        dd_frobenius_norm(extreme_lo.view()),
        DoubleDouble::ONE.shifted(-800)
    );
}

#[test]
fn dd_lu_solves_hilbert_16_and_18_plus_transpose_and_inverse() {
    // Hilbert H_16: kappa ~ 4.7e22 (f64 LU fails completely by n = 13).
    let n16 = 16usize;
    let h16 = dd_hilbert(n16);
    let x16_true: Vec<DoubleDouble> = (1..=n16).map(|k| dd_from_i64(k as i64)).collect();
    let b16_vec = dd_mat_vec_mul(&h16, &x16_true);
    let b16_mat = dd_col_mat(&b16_vec);

    let lu16 = DdLu::factor(h16.view()).expect("H_16 LU succeeds in DoubleDouble");
    let x16_mat = lu16.solve(b16_mat.view()).expect("H_16 LU solve succeeds");
    let x16_vec = lu16.solve_vec(&b16_vec).expect("H_16 solve_vec succeeds");

    let x16_diff: Vec<DoubleDouble> = (0..n16).map(|i| x16_vec[i] - x16_true[i]).collect();
    let fwd_err_16 = dd_vec_norm_2(&x16_diff) / dd_vec_norm_2(&x16_true);
    let r16_vec: Vec<DoubleDouble> = dd_mat_vec_mul(&h16, &x16_vec)
        .iter()
        .zip(&b16_vec)
        .map(|(&ax, &b)| ax - b)
        .collect();
    let bwd_err_16 =
        dd_vec_norm_2(&r16_vec) / (dd_frobenius_norm(h16.view()) * dd_vec_norm_2(&x16_vec));

    assert!(
        fwd_err_16.rounded() < 1.0e-8,
        "H_16 LU forward error too large: {fwd_err_16:e}"
    );
    assert!(
        bwd_err_16.rounded() < 1.0e-30,
        "H_16 LU backward residual too large: {bwd_err_16:e}"
    );

    for i in 0..n16 {
        assert!((x16_mat[(i, 0)] - x16_vec[i]).abs().rounded() < 1.0e-31);
    }

    // Hilbert H_18: kappa ~ 1.0e26!
    let n18 = 18usize;
    let h18 = dd_hilbert(n18);
    let x18_true: Vec<DoubleDouble> = (1..=n18).map(|k| dd_from_i64(k as i64)).collect();
    let b18_vec = dd_mat_vec_mul(&h18, &x18_true);

    let lu18 = DdLu::factor(h18.view()).expect("H_18 LU succeeds in DoubleDouble");
    let x18_vec = lu18.solve_vec(&b18_vec).expect("H_18 solve_vec succeeds");

    let x18_diff: Vec<DoubleDouble> = (0..n18).map(|i| x18_vec[i] - x18_true[i]).collect();
    let fwd_err_18 = dd_vec_norm_2(&x18_diff) / dd_vec_norm_2(&x18_true);
    let r18_vec: Vec<DoubleDouble> = dd_mat_vec_mul(&h18, &x18_vec)
        .iter()
        .zip(&b18_vec)
        .map(|(&ax, &b)| ax - b)
        .collect();
    let bwd_err_18 =
        dd_vec_norm_2(&r18_vec) / (dd_frobenius_norm(h18.view()) * dd_vec_norm_2(&x18_vec));

    assert!(
        fwd_err_18.rounded() < 1.0e-4,
        "H_18 LU forward error too large: {fwd_err_18:e}"
    );
    assert!(
        bwd_err_18.rounded() < 1.0e-30,
        "H_18 LU backward residual too large: {bwd_err_18:e}"
    );
    println!(
        "[DdLu] H_16: fwd={:.3e} bwd={:.3e} | H_18: fwd={:.3e} bwd={:.3e}",
        fwd_err_16.rounded(),
        bwd_err_16.rounded(),
        fwd_err_18.rounded(),
        bwd_err_18.rounded(),
    );

    // Hilbert H_8 inverse has exact integer entries! Verify max deviation from nearest integer < 1e-21.
    let h8 = dd_hilbert(8);
    let lu8 = DdLu::factor(h8.view()).expect("H_8 LU succeeds");
    let h8_inv = lu8.inverse().expect("H_8 inverse succeeds");
    let mut max_int_err = DoubleDouble::ZERO;

    for r in 0..8 {
        for c in 0..8 {
            let v = h8_inv[(r, c)];
            let nearest = dd_from_i64(v.rounded().round() as i64);
            let denom = if nearest.abs() >= DoubleDouble::ONE {
                nearest.abs()
            } else {
                DoubleDouble::ONE
            };
            let err = (v - nearest).abs() / denom;

            if err > max_int_err {
                max_int_err = err;
            }
        }
    }

    assert!(
        max_int_err.rounded() < 1.0e-20,
        "H_8 inverse relative deviation from exact integers = {max_int_err:e}"
    );

    // Non-symmetric matrix testing pivoting, solve_trans, inverse, and determinant.
    let a = Mat::from_rows([
        [
            DoubleDouble::ZERO,
            dd_rational(1, 3),
            dd_rational(2, 5),
            dd_rational(-1, 7),
        ],
        [
            dd_rational(3, 2),
            dd_rational(-1, 4),
            dd_rational(5, 6),
            dd_rational(2, 3),
        ],
        [
            dd_rational(-2, 7),
            dd_rational(4, 3),
            dd_rational(-3, 5),
            dd_rational(1, 2),
        ],
        [
            dd_rational(1, 5),
            dd_rational(2, 9),
            dd_rational(7, 4),
            dd_rational(-5, 3),
        ],
    ]);
    let rhs = Mat::from_rows([
        [dd_rational(1, 2), dd_rational(-3, 4)],
        [dd_rational(5, 3), dd_rational(1, 7)],
        [dd_rational(-2, 5), dd_rational(4, 9)],
        [dd_rational(7, 6), dd_rational(-1, 3)],
    ]);

    let lu = DdLu::factor(a.view()).expect("non-symmetric LU succeeds");
    assert_eq!(lu.nrows(), 4);
    assert_eq!(lu.pivots().len(), 4);
    assert_ne!(lu.pivots()[0], 0);

    let x_t = lu.solve_trans(rhs.view()).expect("solve_trans succeeds");
    let at_x = dd_matmul_trans(a.view(), true, x_t.view(), false).expect("A^T X");
    let trans_err = dd_rel_frob_err(&at_x, &rhs);

    assert!(
        trans_err.rounded() < 1.0e-30,
        "solve_trans residual = {trans_err:e}"
    );

    let inv = lu.inverse().expect("inverse succeeds");
    let prod = dd_matmul(a.view(), inv.view()).expect("A * A^-1");
    let inv_err = dd_frobenius_norm(dd_sub(&prod, &dd_eye(4)).view());

    assert!(inv_err.rounded() < 1.0e-30, "inverse error = {inv_err:e}");

    // det(A) * det(A^-1) == 1 to ~31 digits.
    let lu_inv = DdLu::factor(inv.view()).expect("LU of inverse succeeds");
    let det_prod = (lu.determinant() * lu_inv.determinant() - DoubleDouble::ONE).abs();

    assert!(
        det_prod.rounded() < 1.0e-30,
        "det(A)*det(A^-1) - 1 = {det_prod:e}"
    );
}

#[test]
fn dd_cholesky_factors_and_solves_hilbert_16_and_18() {
    // Hilbert H_16: f64 Cholesky fails with NotPositiveDefinite at n = 13!
    let n16 = 16usize;
    let h16 = dd_hilbert(n16);
    let x16_true: Vec<DoubleDouble> = (1..=n16).map(|k| dd_from_i64(k as i64)).collect();
    let b16_vec = dd_mat_vec_mul(&h16, &x16_true);
    let b16_mat = dd_col_mat(&b16_vec);

    for side in [Side::Lower, Side::Upper] {
        let chol = DdCholesky::factor(h16.view(), side).expect("H_16 Cholesky succeeds");
        assert_eq!(chol.nrows(), n16);

        let recon = match side {
            Side::Lower => dd_matmul_trans(chol.factor_matrix(), false, chol.factor_matrix(), true)
                .expect("L L^T"),
            Side::Upper => dd_matmul_trans(chol.factor_matrix(), true, chol.factor_matrix(), false)
                .expect("U^T U"),
        };
        let fac_err = dd_rel_frob_err(&recon, &h16);

        assert!(
            fac_err.rounded() < 1.0e-30,
            "H_16 Cholesky ({side:?}) factor error = {fac_err:e}"
        );

        let x_mat = chol.solve(b16_mat.view()).expect("Cholesky solve");
        let x_vec = chol.solve_vec(&b16_vec).expect("Cholesky solve_vec");

        let x_diff: Vec<DoubleDouble> = (0..n16).map(|i| x_vec[i] - x16_true[i]).collect();
        let fwd_err = dd_vec_norm_2(&x_diff) / dd_vec_norm_2(&x16_true);
        let r_vec: Vec<DoubleDouble> = dd_mat_vec_mul(&h16, &x_vec)
            .iter()
            .zip(&b16_vec)
            .map(|(&ax, &b)| ax - b)
            .collect();
        let bwd_err =
            dd_vec_norm_2(&r_vec) / (dd_frobenius_norm(h16.view()) * dd_vec_norm_2(&x_vec));

        assert!(
            fwd_err.rounded() < 1.0e-8,
            "H_16 Cholesky ({side:?}) forward error = {fwd_err:e}"
        );
        assert!(
            bwd_err.rounded() < 1.0e-30,
            "H_16 Cholesky ({side:?}) backward residual = {bwd_err:e}"
        );
        println!(
            "[DdCholesky] H_16 ({side:?}): fac={:.3e} bwd={:.3e} fwd={:.3e}",
            fac_err.rounded(),
            bwd_err.rounded(),
            fwd_err.rounded(),
        );

        for i in 0..n16 {
            assert!((x_mat[(i, 0)] - x_vec[i]).abs().rounded() < 1.0e-31);
        }
    }

    // Hilbert H_18 (kappa ~ 1e26) Cholesky.
    let n18 = 18usize;
    let h18 = dd_hilbert(n18);
    let x18_true: Vec<DoubleDouble> = (1..=n18).map(|k| dd_from_i64(k as i64)).collect();
    let b18_vec = dd_mat_vec_mul(&h18, &x18_true);

    let chol18 = DdCholesky::factor(h18.view(), Side::Lower).expect("H_18 Cholesky succeeds");
    let recon18 = dd_matmul_trans(chol18.factor_matrix(), false, chol18.factor_matrix(), true)
        .expect("L L^T");
    let fac_err_18 = dd_rel_frob_err(&recon18, &h18);
    let x18_vec = chol18.solve_vec(&b18_vec).expect("H_18 Cholesky solve");
    let x18_diff: Vec<DoubleDouble> = (0..n18).map(|i| x18_vec[i] - x18_true[i]).collect();
    let fwd_err_18 = dd_vec_norm_2(&x18_diff) / dd_vec_norm_2(&x18_true);
    let r18_vec: Vec<DoubleDouble> = dd_mat_vec_mul(&h18, &x18_vec)
        .iter()
        .zip(&b18_vec)
        .map(|(&ax, &b)| ax - b)
        .collect();
    let bwd_err_18 =
        dd_vec_norm_2(&r18_vec) / (dd_frobenius_norm(h18.view()) * dd_vec_norm_2(&x18_vec));

    assert!(
        fac_err_18.rounded() < 1.0e-30,
        "H_18 Cholesky factor error = {fac_err_18:e}"
    );
    assert!(
        bwd_err_18.rounded() < 1.0e-30,
        "H_18 Cholesky backward residual = {bwd_err_18:e}"
    );
    assert!(
        fwd_err_18.rounded() < 1.0e-4,
        "H_18 Cholesky forward error = {fwd_err_18:e}"
    );
    println!(
        "[DdCholesky] H_18: fac={:.3e} bwd={:.3e} fwd={:.3e}",
        fac_err_18.rounded(),
        bwd_err_18.rounded(),
        fwd_err_18.rounded(),
    );

    // Non-positive-definite detection & opposite-triangle ignoring.
    let mut bad_spd = Mat::from_rows([
        [DoubleDouble::from(2.0), DoubleDouble::from(3.0)],
        [DoubleDouble::from(3.0), DoubleDouble::from(1.0)],
    ]);

    assert_eq!(
        DdCholesky::factor(bad_spd.view(), Side::Lower).unwrap_err(),
        SolveError::not_positive_definite(1)
    );
    assert_eq!(
        DdCholesky::factor(bad_spd.view(), Side::Upper).unwrap_err(),
        SolveError::not_positive_definite(1)
    );

    // Poison upper triangle with NaN; Side::Lower must ignore it.
    bad_spd[(0, 0)] = DoubleDouble::from(4.0);
    bad_spd[(1, 0)] = DoubleDouble::from(2.0);
    bad_spd[(1, 1)] = DoubleDouble::from(5.0);
    bad_spd[(0, 1)] = DoubleDouble::from(f64::NAN);

    let ok_lower = DdCholesky::factor(bad_spd.view(), Side::Lower)
        .expect("Side::Lower ignores upper triangle");
    assert_eq!(ok_lower.factor_matrix()[(0, 1)], DoubleDouble::ZERO);
}

#[test]
fn dd_qr_tall_vandermonde_and_wide_thin_q() {
    // Tall Vandermonde 20 x 12 on closely spaced nodes t_i = 1 + i / 50 (kappa ~ 1e16..1e17).
    let m = 20usize;
    let n = 12usize;
    let vandermonde = Mat::from_fn(m, n, |i, j| {
        let t = DoubleDouble::ONE + dd_rational(i as i64, 50);
        t.powi(j as i32)
    });

    let svd_check = DdSvd::compute(vandermonde.view()).expect("Vandermonde SVD");
    let kappa = svd_check.cond_2();

    assert!(
        kappa.rounded() > 1.0e15,
        "expected ill-conditioned Vandermonde kappa > 1e15, got {kappa:e}"
    );

    let qr = DdQr::factor(vandermonde.view()).expect("Vandermonde QR succeeds");
    assert_eq!(qr.nrows(), m);
    assert_eq!(qr.ncols(), n);
    assert_eq!(qr.q().shape(), (m, n));
    assert_eq!(qr.r().shape(), (n, n));

    let ortho_err = dd_orthogonality_err(qr.q());
    let recon = dd_matmul(qr.q(), qr.r()).expect("Q R");
    let recon_err = dd_rel_frob_err(&recon, &vandermonde);

    assert!(
        ortho_err.rounded() < 1.0e-30,
        "QR orthogonality error = {ortho_err:e}"
    );
    assert!(
        recon_err.rounded() < 1.0e-30,
        "QR reconstruction error = {recon_err:e}"
    );

    for i in 1..n {
        for j in 0..i {
            assert!(qr.r()[(i, j)].is_zero(), "R must be upper triangular");
        }
    }

    let x_true: Vec<DoubleDouble> = (0..n)
        .map(|k| {
            let sign = if k % 2 == 0 { 1 } else { -1 };
            dd_from_i64(sign * (k as i64 + 1))
        })
        .collect();
    let rhs = dd_col_mat(&dd_mat_vec_mul(&vandermonde, &x_true));

    let x_sol = qr
        .solve_least_squares(rhs.view())
        .expect("QR least squares succeeds");
    let x_diff: Vec<DoubleDouble> = (0..n).map(|i| x_sol[(i, 0)] - x_true[i]).collect();
    let ls_fwd_err = dd_vec_norm_2(&x_diff) / dd_vec_norm_2(&x_true);

    assert!(
        ls_fwd_err.rounded() < 1.0e-13,
        "Vandermonde LS recovery error = {ls_fwd_err:e} (kappa = {kappa:e})"
    );
    println!(
        "[DdQr] Vandermonde 20x12 (kappa={:.3e}): ortho={:.3e} recon={:.3e} ls_fwd={:.3e}",
        kappa.rounded(),
        ortho_err.rounded(),
        recon_err.rounded(),
        ls_fwd_err.rounded(),
    );

    // Wide matrix 8 x 14: thin Q (8 x 8), upper-trapezoidal R (8 x 14).
    let wide = Mat::from_fn(8, 14, |i, j| {
        dd_rational((i * 3 + j + 1) as i64, (i + j + 2) as i64)
    });
    let qr_wide = DdQr::factor(wide.view()).expect("wide QR succeeds");

    assert_eq!(qr_wide.q().shape(), (8, 8));
    assert_eq!(qr_wide.r().shape(), (8, 14));

    let wide_ortho = dd_orthogonality_err(qr_wide.q());
    let wide_recon = dd_matmul(qr_wide.q(), qr_wide.r()).expect("wide Q R");
    let wide_err = dd_rel_frob_err(&wide_recon, &wide);

    assert!(wide_ortho.rounded() < 1.0e-30);
    assert!(wide_err.rounded() < 1.0e-30);

    let wide_rhs = dd_col_mat(&[DoubleDouble::ONE; 8]);
    assert!(matches!(
        qr_wide.solve_least_squares(wide_rhs.view()),
        Err(SolveError::DimensionMismatch { .. })
    ));
}

#[test]
fn dd_svd_hilbert_16_rectangular_ill_conditioned_and_min_norm() {
    // 1. Hilbert H_16 (kappa ~ 4.7e22).
    let n16 = 16usize;
    let h16 = dd_hilbert(n16);
    let svd16 = DdSvd::compute(h16.view()).expect("H_16 SVD succeeds");

    let recon16 = svd16.reconstruct();
    let recon_err_16 = dd_rel_frob_err(&recon16, &h16);
    let u_ortho_16 = dd_orthogonality_err(svd16.u());
    let v_mat_16 = Mat::from_view(svd16.vt()).transpose();
    let v_ortho_16 = dd_orthogonality_err(v_mat_16.view());
    let cond16 = svd16.cond_2();

    assert!(
        recon_err_16.rounded() < 1.0e-29,
        "H_16 SVD reconstruction error = {recon_err_16:e}"
    );
    assert!(
        u_ortho_16.rounded() < 1.0e-29,
        "H_16 SVD U orthogonality = {u_ortho_16:e}"
    );
    assert!(
        v_ortho_16.rounded() < 1.0e-29,
        "H_16 SVD V orthogonality = {v_ortho_16:e}"
    );
    assert!(
        cond16.rounded() > 1.0e22 && cond16.rounded() < 1.0e23,
        "H_16 cond_2 unexpected: {cond16:e}"
    );

    for pair in svd16.singular_values().windows(2) {
        assert!(pair[0] >= pair[1] && pair[1] > DoubleDouble::ZERO);
    }

    println!(
        "[DdSvd] H_16: cond_2={:.3e} recon={:.3e} u_ortho={:.3e} v_ortho={:.3e}",
        cond16.rounded(),
        recon_err_16.rounded(),
        u_ortho_16.rounded(),
        v_ortho_16.rounded(),
    );

    // 1b. Hilbert H_18 (kappa ~ 1.0e26).
    let h18 = dd_hilbert(18);
    let svd18 = DdSvd::compute(h18.view()).expect("H_18 SVD succeeds");
    let recon_err_18 = dd_rel_frob_err(&svd18.reconstruct(), &h18);
    let u_ortho_18 = dd_orthogonality_err(svd18.u());
    let v_ortho_18 = dd_orthogonality_err(Mat::from_view(svd18.vt()).transpose().view());
    let cond18 = svd18.cond_2();

    assert!(
        recon_err_18.rounded() < 1.0e-29,
        "H_18 SVD reconstruction error = {recon_err_18:e}"
    );
    assert!(u_ortho_18.rounded() < 1.0e-29);
    assert!(v_ortho_18.rounded() < 1.0e-29);
    assert!(
        cond18.rounded() > 1.0e25 && cond18.rounded() < 2.0e26,
        "H_18 cond_2 unexpected: {cond18:e}"
    );
    println!(
        "[DdSvd] H_18: cond_2={:.3e} recon={:.3e} u_ortho={:.3e} v_ortho={:.3e}",
        cond18.rounded(),
        recon_err_18.rounded(),
        u_ortho_18.rounded(),
        v_ortho_18.rounded(),
    );

    // 2. Rectangular 16 x 10 matrix with exact geometric singular values spanning [1, 1e-20].
    let m = 16usize;
    let n = 10usize;
    let u_full = dd_deterministic_orthogonal(m, 7);
    let u_true = Mat::from_fn(m, n, |r, c| u_full[(r, c)]);
    let v_true = dd_deterministic_orthogonal(n, 13);
    let ten = DoubleDouble::from(10.0);
    let sigma_true: Vec<DoubleDouble> = (0..n)
        .map(|k| {
            // 10^(-20 * k / (n - 1)) in exact DoubleDouble using exp/ln.
            let exp_val = dd_rational(-20 * k as i64, (n - 1) as i64) * ten.ln();
            exp_val.exp()
        })
        .collect();

    let a_rect = Mat::from_fn(m, n, |r, c| {
        let mut acc = DoubleDouble::ZERO;

        for (p, &sig) in sigma_true.iter().enumerate() {
            acc += (u_true[(r, p)] * sig) * v_true[(c, p)];
        }

        acc
    });

    let svd_rect = DdSvd::compute(a_rect.view()).expect("16x10 SVD succeeds");
    let recon_rect = svd_rect.reconstruct();
    let recon_err_rect = dd_rel_frob_err(&recon_rect, &a_rect);
    let u_ortho_rect = dd_orthogonality_err(svd_rect.u());
    let v_rect = Mat::from_view(svd_rect.vt()).transpose();
    let v_ortho_rect = dd_orthogonality_err(v_rect.view());

    assert!(
        recon_err_rect.rounded() < 1.0e-29,
        "16x10 SVD reconstruction error = {recon_err_rect:e}"
    );
    assert!(
        u_ortho_rect.rounded() < 1.0e-29,
        "16x10 SVD U orthogonality = {u_ortho_rect:e}"
    );
    assert!(
        v_ortho_rect.rounded() < 1.0e-29,
        "16x10 SVD V orthogonality = {v_ortho_rect:e}"
    );
    assert!(
        svd_rect.cond_2().rounded() > 9.9e19 && svd_rect.cond_2().rounded() < 1.01e20,
        "16x10 cond_2 unexpected: {:e}",
        svd_rect.cond_2()
    );

    // Every single singular value — even sigma_min = 1e-20 — is accurate to > 10 digits!
    for (i, (&got, &want)) in svd_rect
        .singular_values()
        .iter()
        .zip(&sigma_true)
        .enumerate()
    {
        let rel = (got - want).abs() / want;

        assert!(
            rel.rounded() < 1.0e-10,
            "singular value {i} relative error = {rel:e} (got {got:e}, want {want:e})"
        );
    }

    // 3. Wide 10 x 16 transpose symmetry + underdetermined minimum-norm solve.
    let a_wide = a_rect.transpose();
    let svd_wide = DdSvd::compute(a_wide.view()).expect("10x16 wide SVD succeeds");
    let wide_err = dd_rel_frob_err(&svd_wide.reconstruct(), &a_wide);
    let wide_u_ortho = dd_orthogonality_err(svd_wide.u());
    let wide_v_ortho = dd_orthogonality_err(Mat::from_view(svd_wide.vt()).transpose().view());

    assert!(wide_err.rounded() < 1.0e-29);
    assert!(wide_u_ortho.rounded() < 1.0e-29);
    assert!(wide_v_ortho.rounded() < 1.0e-29);
    assert!(svd_wide.cond_2().rounded() > 9.9e19);

    // Exact minimum-norm solution lies in row space of a_wide (= range of u_true).
    let coeffs: Vec<DoubleDouble> = (1..=n).map(|k| dd_from_i64(k as i64)).collect();
    let x_min_true = dd_mat_vec_mul(&u_true, &coeffs);
    let rhs_wide = dd_col_mat(&dd_mat_vec_mul(&a_wide, &x_min_true));
    let x_min_sol = svd_wide
        .solve_min_norm(rhs_wide.view(), None)
        .expect("wide solve_min_norm succeeds");
    let min_diff: Vec<DoubleDouble> = (0..m).map(|i| x_min_sol[(i, 0)] - x_min_true[i]).collect();
    let min_err = dd_vec_norm_2(&min_diff) / dd_vec_norm_2(&x_min_true);

    assert!(
        min_err.rounded() < 1.0e-10,
        "wide min-norm solution error = {min_err:e}"
    );

    // 4. Rank-deficient 6 x 5 matrix (exact rank 3).
    let u_rd = dd_deterministic_orthogonal(6, 3);
    let v_rd = dd_deterministic_orthogonal(5, 5);
    let rank3_sig = [
        DoubleDouble::from(5.0),
        DoubleDouble::from(2.0),
        DoubleDouble::from(0.5),
        DoubleDouble::ZERO,
        DoubleDouble::ZERO,
    ];
    let a_rd = Mat::from_fn(6, 5, |r, c| {
        let mut acc = DoubleDouble::ZERO;

        for (p, &s) in rank3_sig.iter().enumerate() {
            acc += (u_rd[(r, p)] * s) * v_rd[(c, p)];
        }

        acc
    });

    let svd_rd = DdSvd::compute(a_rd.view()).expect("rank-deficient SVD succeeds");
    assert!(dd_rel_frob_err(&svd_rd.reconstruct(), &a_rd).rounded() < 1.0e-30);
    assert!(dd_orthogonality_err(svd_rd.u()).rounded() < 1.0e-30);
    assert!(
        dd_orthogonality_err(Mat::from_view(svd_rd.vt()).transpose().view()).rounded() < 1.0e-30
    );
    assert!(svd_rd.singular_values()[3].rounded() < 1.0e-30);
    assert!(svd_rd.singular_values()[4].rounded() < 1.0e-30);

    println!(
        "[DdSvd] 16x10: cond_2={:.3e} recon={:.3e} u_ortho={:.3e} v_ortho={:.3e} | wide_min_norm={:.3e}",
        svd_rect.cond_2().rounded(),
        recon_err_rect.rounded(),
        u_ortho_rect.rounded(),
        v_ortho_rect.rounded(),
        min_err.rounded(),
    );

    // 5. Repeated singular values and extreme scaling (2^500 and 2^-500).
    let repeated_sig = [
        DoubleDouble::from(3.0),
        DoubleDouble::from(3.0),
        DoubleDouble::from(3.0),
        DoubleDouble::from(1.0),
        DoubleDouble::from(1.0),
    ];
    let a_rep = Mat::from_fn(5, 5, |r, c| {
        let mut acc = DoubleDouble::ZERO;

        for (p, &s) in repeated_sig.iter().enumerate() {
            acc += (v_rd[(r, p)] * s) * v_rd[(c, p)];
        }

        acc
    });
    let svd_rep = DdSvd::compute(a_rep.view()).expect("repeated-sigma SVD succeeds");
    assert!(dd_rel_frob_err(&svd_rep.reconstruct(), &a_rep).rounded() < 1.0e-30);

    for (got, want) in svd_rep.singular_values().iter().zip(&repeated_sig) {
        assert!((*got - *want).abs().rounded() < 1.0e-30);
    }

    for shift in [500_i32, -500_i32] {
        let a_scaled = Mat::from_fn(5, 5, |r, c| a_rep[(r, c)].shifted(shift));
        let svd_sc = DdSvd::compute(a_scaled.view()).expect("extreme-scale SVD succeeds");
        assert!(dd_rel_frob_err(&svd_sc.reconstruct(), &a_scaled).rounded() < 1.0e-30);
        assert!(
            ((svd_sc.singular_values()[0] - DoubleDouble::from(3.0).shifted(shift)).abs()
                / DoubleDouble::from(3.0).shifted(shift))
            .rounded()
                < 1.0e-30
        );
    }
}

#[test]
fn dd_schur_wilkinson_w21_companion_and_hilbert_14() {
    // 1. Wilkinson W_21^+ symmetric tridiagonal matrix:
    //    diag = [10, 9, ..., 1, 0, 1, ..., 9, 10], sub/superdiag = 1.
    let n21 = 21usize;
    let w21 = Mat::from_fn(n21, n21, |r, c| {
        if r == c {
            let d = (10_isize - r as isize).unsigned_abs() as i64;
            dd_from_i64(d)
        } else if r.abs_diff(c) == 1 {
            DoubleDouble::ONE
        } else {
            DoubleDouble::ZERO
        }
    });

    let schur_w21 = DdSchur::compute(w21.view()).expect("W_21^+ Schur succeeds");
    assert_eq!(schur_w21.nrows(), n21);

    let recon_w21 = schur_w21.reconstruct();
    let recon_err_w21 = dd_rel_frob_err(&recon_w21, &w21);
    let ortho_err_w21 = dd_orthogonality_err(schur_w21.q());

    assert!(
        recon_err_w21.rounded() < 1.0e-29,
        "W_21^+ Schur reconstruction error = {recon_err_w21:e}"
    );
    assert!(
        ortho_err_w21.rounded() < 1.0e-29,
        "W_21^+ Schur orthogonality error = {ortho_err_w21:e}"
    );

    let eigs_w21 = schur_w21.eigenvalues();
    assert_eq!(eigs_w21.len(), n21);

    for &(re, im) in &eigs_w21 {
        assert!(
            im.is_zero(),
            "symmetric W_21^+ eigenvalue must be real, got ({re}, {im})"
        );
    }

    let mut sorted_re: Vec<DoubleDouble> = eigs_w21.iter().map(|&(re, _)| re).collect();
    sorted_re.sort_by(|a, b| b.partial_cmp(a).unwrap());

    // Exact 105-bit reference top eigenvalues via bisymmetric decomposition of W_21^+:
    // T_even (11x11): diag [10..=0], off [1, ..., 1, sqrt(2)] -> lambda_21
    // T_odd  (10x10): diag [10..=1], off [1, ..., 1]          -> lambda_20
    let diag_even: Vec<DoubleDouble> = (0..=10).rev().map(dd_from_i64).collect();
    let mut off_even = vec![DoubleDouble::ONE; 10];
    off_even[9] = DoubleDouble::from(2.0).sqrt();
    let lambda21_ref = sym_tridiag_largest_eig_dd(&diag_even, &off_even);

    let diag_odd: Vec<DoubleDouble> = (1..=10).rev().map(dd_from_i64).collect();
    let off_odd = vec![DoubleDouble::ONE; 9];
    let lambda20_ref = sym_tridiag_largest_eig_dd(&diag_odd, &off_odd);

    let gap_ref = lambda21_ref - lambda20_ref;
    let gap_got = sorted_re[0] - sorted_re[1];

    let err_21 = (sorted_re[0] - lambda21_ref).abs() / lambda21_ref.abs();
    let err_20 = (sorted_re[1] - lambda20_ref).abs() / lambda20_ref.abs();
    let gap_rel_err = (gap_got - gap_ref).abs() / gap_ref.abs();

    assert!(
        gap_ref.rounded() > 7.15e-14 && gap_ref.rounded() < 7.17e-14,
        "unexpected W_21^+ reference gap: {gap_ref:e}"
    );
    assert!(
        err_21.rounded() < 1.0e-28,
        "W_21^+ lambda_21 relative error = {err_21:e} (expected < 1e-28)"
    );
    assert!(
        err_20.rounded() < 1.0e-28,
        "W_21^+ lambda_20 relative error = {err_20:e} (expected < 1e-28)"
    );
    assert!(
        gap_rel_err.rounded() < 1.0e-14,
        "W_21^+ top-pair separation relative error = {gap_rel_err:e} (got {gap_got:e}, ref {gap_ref:e})"
    );
    println!(
        "[DdSchur] W_21^+: lambda_21={:.31} lambda_20={:.31} gap={:.18e} (err_21={:.3e}, err_20={:.3e}, gap_rel_err={:.3e}, recon={:.3e}, ortho={:.3e})",
        sorted_re[0],
        sorted_re[1],
        gap_got,
        err_21.rounded(),
        err_20.rounded(),
        gap_rel_err.rounded(),
        recon_err_w21.rounded(),
        ortho_err_w21.rounded(),
    );

    // 2. Non-normal companion matrix with exact complex conjugate pairs and close real roots:
    //    p(z) = (z^2 - 2z + 5)(z^2 + 4z + 13)(z^2 - 0.5z + 1.0625)(z - 1)(z - (1 + 1e-10))
    //    Roots: 1 ± 2i, -2 ± 3i, 0.25 ± 1i, 1, 1 + 1e-10.
    let eps10 = dd_rational(1, 10_000_000_000);
    let r_close = DoubleDouble::ONE + eps10;
    let factors: Vec<Vec<DoubleDouble>> = vec![
        vec![
            DoubleDouble::from(5.0),
            DoubleDouble::from(-2.0),
            DoubleDouble::ONE,
        ],
        vec![
            DoubleDouble::from(13.0),
            DoubleDouble::from(4.0),
            DoubleDouble::ONE,
        ],
        vec![dd_rational(17, 16), dd_rational(-1, 2), DoubleDouble::ONE],
        vec![-DoubleDouble::ONE, DoubleDouble::ONE],
        vec![-r_close, DoubleDouble::ONE],
    ];

    let mut poly = vec![DoubleDouble::ONE];

    for fac in &factors {
        let mut next = vec![DoubleDouble::ZERO; poly.len() + fac.len() - 1];

        for (i, &pi) in poly.iter().enumerate() {
            for (j, &fj) in fac.iter().enumerate() {
                next[i + j] += pi * fj;
            }
        }

        poly = next;
    }

    let deg = poly.len() - 1;
    assert_eq!(deg, 8);

    // Companion matrix C with characteristic polynomial poly(z).
    let companion = Mat::from_fn(deg, deg, |r, c| {
        if c == deg - 1 {
            -poly[r]
        } else if r == c + 1 {
            DoubleDouble::ONE
        } else {
            DoubleDouble::ZERO
        }
    });

    let schur_comp = DdSchur::compute(companion.view()).expect("companion Schur succeeds");
    let recon_comp = schur_comp.reconstruct();
    let recon_err_comp = dd_rel_frob_err(&recon_comp, &companion);
    let ortho_err_comp = dd_orthogonality_err(schur_comp.q());

    assert!(
        recon_err_comp.rounded() < 1.0e-29,
        "companion Schur reconstruction error = {recon_err_comp:e}"
    );
    assert!(
        ortho_err_comp.rounded() < 1.0e-29,
        "companion Schur orthogonality error = {ortho_err_comp:e}"
    );

    // Verify canonical 2x2 blocks in T.
    let t = schur_comp.t();
    let mut idx = 0usize;
    let mut complex_block_count = 0usize;

    while idx < deg {
        if idx + 1 < deg && !t[(idx + 1, idx)].is_zero() {
            assert_eq!(t[(idx, idx)], t[(idx + 1, idx + 1)]);
            assert!(t[(idx, idx + 1)] * t[(idx + 1, idx)] < DoubleDouble::ZERO);
            complex_block_count += 1;
            idx += 2;
        } else {
            idx += 1;
        }
    }

    assert_eq!(complex_block_count, 3, "expected 3 complex conjugate pairs");

    let expected_roots = [
        (DoubleDouble::ONE, DoubleDouble::from(2.0)),
        (DoubleDouble::ONE, DoubleDouble::from(-2.0)),
        (DoubleDouble::from(-2.0), DoubleDouble::from(3.0)),
        (DoubleDouble::from(-2.0), DoubleDouble::from(-3.0)),
        (dd_rational(1, 4), DoubleDouble::ONE),
        (dd_rational(1, 4), -DoubleDouble::ONE),
        (DoubleDouble::ONE, DoubleDouble::ZERO),
        (r_close, DoubleDouble::ZERO),
    ];

    let computed_roots = schur_comp.eigenvalues();
    assert_eq!(computed_roots.len(), deg);

    for &(er, ei) in &expected_roots {
        let best = computed_roots
            .iter()
            .map(|&(cr, ci)| (cr - er).hypot(ci - ei))
            .fold(DoubleDouble::from(f64::INFINITY), |a, b| {
                if a <= b { a } else { b }
            });

        assert!(
            best.rounded() < 1.0e-18,
            "missing companion root ({er}, {ei}); closest dist = {best:e}"
        );
    }

    // 3. Hilbert H_14 (kappa ~ 2.5e19).
    let n14 = 14usize;
    let h14 = dd_hilbert(n14);
    let schur_h14 = DdSchur::compute(h14.view()).expect("H_14 Schur succeeds");
    let recon_h14 = schur_h14.reconstruct();
    let recon_err_h14 = dd_rel_frob_err(&recon_h14, &h14);
    let ortho_err_h14 = dd_orthogonality_err(schur_h14.q());

    assert!(
        recon_err_h14.rounded() < 1.0e-29,
        "H_14 Schur reconstruction error = {recon_err_h14:e}"
    );
    assert!(
        ortho_err_h14.rounded() < 1.0e-29,
        "H_14 Schur orthogonality error = {ortho_err_h14:e}"
    );

    let eigs_h14 = schur_h14.eigenvalues();
    let mut trace_eigs = DoubleDouble::ZERO;
    let mut trace_h14 = DoubleDouble::ZERO;

    for i in 0..n14 {
        assert!(eigs_h14[i].1.is_zero());
        assert!(eigs_h14[i].0 > DoubleDouble::ZERO);
        trace_eigs += eigs_h14[i].0;
        trace_h14 += h14[(i, i)];
    }

    assert!(
        ((trace_eigs - trace_h14).abs() / trace_h14).rounded() < 1.0e-30,
        "H_14 trace mismatch"
    );

    // Cross-check all 14 eigenvalues of SPD H_14 against DdSvd singular values.
    let mut schur_sorted: Vec<DoubleDouble> = eigs_h14.iter().map(|&(re, _)| re).collect();
    schur_sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let svd_h14 = DdSvd::compute(h14.view()).expect("H_14 SVD succeeds");

    for (i, (&eig, &sig)) in schur_sorted
        .iter()
        .zip(svd_h14.singular_values())
        .enumerate()
    {
        let rel = (eig - sig).abs() / sig;

        assert!(
            rel.rounded() < 1.0e-10,
            "H_14 Schur vs SVD eigenvalue {i} mismatch: rel={rel:e} (eig={eig:e}, sig={sig:e})"
        );
    }

    println!(
        "[DdSchur] companion: recon={:.3e} ortho={:.3e} | H_14: recon={:.3e} ortho={:.3e} min_eig={:.3e}",
        recon_err_comp.rounded(),
        ortho_err_comp.rounded(),
        recon_err_h14.rounded(),
        ortho_err_h14.rounded(),
        schur_sorted[n14 - 1].rounded(),
    );
}

#[test]
fn dd_edge_cases_and_error_paths() {
    // 0 x 0 empty matrices.
    let empty = Mat::<DoubleDouble>::empty();
    let lu0 = DdLu::factor(empty.view()).expect("0x0 LU");
    assert_eq!(lu0.nrows(), 0);
    assert_eq!(lu0.determinant(), DoubleDouble::ONE);
    assert_eq!(lu0.solve_vec(&[]).expect("0x0 solve_vec").len(), 0);

    let chol0 = DdCholesky::factor(empty.view(), Side::Lower).expect("0x0 Cholesky");
    assert_eq!(chol0.nrows(), 0);

    let qr0 = DdQr::factor(empty.view()).expect("0x0 QR");
    assert_eq!(qr0.nrows(), 0);
    assert_eq!(qr0.ncols(), 0);

    let svd0 = DdSvd::compute(empty.view()).expect("0x0 SVD");
    assert!(svd0.singular_values().is_empty());
    assert_eq!(svd0.cond_2(), DoubleDouble::ONE);

    let schur0 = DdSchur::compute(empty.view()).expect("0x0 Schur");
    assert_eq!(schur0.nrows(), 0);
    assert!(schur0.eigenvalues().is_empty());

    // 1 x 1 matrices.
    let one_mat = Mat::from_rows([[dd_rational(7, 3)]]);
    let lu1 = DdLu::factor(one_mat.view()).expect("1x1 LU");
    assert_eq!(lu1.determinant(), dd_rational(7, 3));

    let chol1 = DdCholesky::factor(one_mat.view(), Side::Lower).expect("1x1 Cholesky");
    assert!(
        (chol1.factor_matrix()[(0, 0)] - dd_rational(7, 3).sqrt())
            .abs()
            .rounded()
            < 1.0e-31
    );

    let svd1 = DdSvd::compute(one_mat.view()).expect("1x1 SVD");
    assert!(
        (svd1.singular_values()[0] - dd_rational(7, 3))
            .abs()
            .rounded()
            < 1.0e-31
    );

    let schur1 = DdSchur::compute(one_mat.view()).expect("1x1 Schur");
    assert_eq!(
        schur1.eigenvalues(),
        vec![(dd_rational(7, 3), DoubleDouble::ZERO)]
    );

    // Error paths: non-square, singular, non-finite, invalid rcond.
    let rect = Mat::from_rows([[DoubleDouble::ONE, DoubleDouble::ZERO]]);
    assert_eq!(
        DdLu::factor(rect.view()).unwrap_err(),
        SolveError::NonSquare
    );
    assert_eq!(
        DdCholesky::factor(rect.view(), Side::Lower).unwrap_err(),
        SolveError::NonSquare
    );
    assert_eq!(
        DdSchur::compute(rect.view()).unwrap_err(),
        SolveError::NonSquare
    );

    let singular = Mat::from_rows([
        [DoubleDouble::ONE, DoubleDouble::from(2.0)],
        [DoubleDouble::from(2.0), DoubleDouble::from(4.0)],
    ]);
    assert!(matches!(
        DdLu::factor(singular.view()),
        Err(SolveError::Numeric(NumericError::Singular { pivot: 1 }))
    ));

    let nan_mat = Mat::from_rows([[DoubleDouble::from(f64::NAN)]]);
    assert_eq!(
        DdLu::factor(nan_mat.view()).unwrap_err(),
        SolveError::NonFinite
    );
    assert_eq!(
        DdQr::factor(nan_mat.view()).unwrap_err(),
        SolveError::NonFinite
    );
    assert_eq!(
        DdSvd::compute(nan_mat.view()).unwrap_err(),
        SolveError::NonFinite
    );
    assert_eq!(
        DdSchur::compute(nan_mat.view()).unwrap_err(),
        SolveError::NonFinite
    );

    assert!(matches!(
        svd1.solve_min_norm(one_mat.view(), Some(-DoubleDouble::ONE)),
        Err(SolveError::InvalidOption { name: "rcond", .. })
    ));
}
