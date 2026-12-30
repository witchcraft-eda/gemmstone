//! Integration tests for pivoted Cholesky, PSD projection, generalized Hermitian eigensolves,
//! pre-equilibrated LU, and adaptive least squares.

use gemmstone_core::{Complex, Equilibration, Executor, Magnitude, SolveError};
use gemmstone_dense::{
    Col, GeneralizedHermitianEigen, HermitianEigen, LeastSquares, LeastSquaresMethod,
    LeastSquaresOptions, Lu, LuWorkspace, Mat, MemBuffer, PivotedCholesky, Side, SolveWorkspace,
    StackReq,
};

#[test]
fn pivoted_cholesky_reveals_low_rank_real_and_complex_psd_factors() {
    // Rank-2 real PSD matrix of size 5x5: A = F * F^T.
    let f = Mat::from_row_major_vec(
        5,
        2,
        vec![
            1.0_f64, 0.5, //
            -2.0, 1.0, //
            0.5, -1.5, //
            3.0, 0.25, //
            -1.0, -2.0, //
        ],
    )
    .unwrap();
    let mut a = Mat::<f64>::zeros(5, 5);
    for i in 0..5 {
        for j in 0..5 {
            a[(i, j)] = f[(i, 0)] * f[(j, 0)] + f[(i, 1)] * f[(j, 1)];
        }
    }

    for side in [Side::Lower, Side::Upper] {
        let pchol = PivotedCholesky::new(a.view(), side).expect("pivoted cholesky");
        assert_eq!(pchol.nrows(), 5);
        assert_eq!(pchol.rank(), 2);
        let g = pchol.factor_unpermuted();
        assert_eq!(g.shape(), (5, 2));
        let rec = pchol.reconstruct();
        for i in 0..5 {
            for j in 0..5 {
                assert!(
                    (rec[(i, j)] - a[(i, j)]).abs() < 1e-12,
                    "reconstruction error at ({i}, {j}): {} vs {}",
                    rec[(i, j)],
                    a[(i, j)]
                );
            }
        }
    }

    // Complex rank-2 Hermitian PSD matrix (4x4).
    let c = Complex::from_cartesian;
    let fc = Mat::from_row_major_vec(
        4,
        2,
        vec![
            c(1.0, 0.5),
            c(-0.5, 1.0),
            c(0.0, -2.0),
            c(1.5, 0.25),
            c(-1.0, 1.0),
            c(0.25, -0.75),
            c(2.0, -0.5),
            c(-1.0, -1.0),
        ],
    )
    .unwrap();
    let mut ac = Mat::<Complex<f64>>::zeros(4, 4);
    for i in 0..4 {
        for j in 0..4 {
            ac[(i, j)] = fc[(i, 0)] * fc[(j, 0)].conj() + fc[(i, 1)] * fc[(j, 1)].conj();
        }
    }
    let pchol_c = PivotedCholesky::new(ac.view(), Side::Lower).expect("complex pivoted cholesky");
    assert_eq!(pchol_c.rank(), 2);
    let rec_c = pchol_c.reconstruct();
    for i in 0..4 {
        for j in 0..4 {
            assert!((rec_c[(i, j)] - ac[(i, j)]).abs() < 1e-12);
        }
    }

    // Strongly indefinite matrix must be rejected.
    let indef = Mat::from_row_major_vec(2, 2, vec![2.0_f64, 0.0, 0.0, -1.0]).unwrap();
    let err = PivotedCholesky::new(indef.view(), Side::Lower).unwrap_err();
    assert!(matches!(err, SolveError::Numeric(_)));
}

#[test]
fn generalized_hermitian_eigen_solves_real_and_complex_definite_pencils() {
    // Real 4x4 symmetric A and SPD B.
    let a = Mat::from_row_major_vec(
        4,
        4,
        vec![
            2.0_f64, -1.0, 0.5, 0.0, //
            -1.0, 3.0, -0.5, 1.0, //
            0.5, -0.5, 1.5, -0.25, //
            0.0, 1.0, -0.25, 4.0, //
        ],
    )
    .unwrap();
    let b = Mat::from_row_major_vec(
        4,
        4,
        vec![
            4.0_f64, 0.5, -0.25, 0.0, //
            0.5, 3.0, 0.5, -0.25, //
            -0.25, 0.5, 2.5, 0.5, //
            0.0, -0.25, 0.5, 3.5, //
        ],
    )
    .unwrap();

    for side in [Side::Lower, Side::Upper] {
        let ge = GeneralizedHermitianEigen::new(a.view(), b.view(), side).unwrap();
        let vals = ge.eigenvalues();
        let v = ge.eigenvectors();
        assert_eq!(vals.len(), 4);
        assert!(vals.windows(2).all(|w| w[0] <= w[1]));

        // Check `A V == B V Λ` and `Vᵀ B V == I`.
        for j in 0..4 {
            for i in 0..4 {
                let av: f64 = (0..4).map(|k| a[(i, k)] * v[(k, j)]).sum();
                let bv: f64 = (0..4).map(|k| b[(i, k)] * v[(k, j)]).sum();
                assert!((av - vals[j] * bv).abs() < 1e-12);
            }
            for i in 0..4 {
                let mut vt_b_v = 0.0;
                for p in 0..4 {
                    for q in 0..4 {
                        vt_b_v += v[(p, i)] * b[(p, q)] * v[(q, j)];
                    }
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((vt_b_v - want).abs() < 1e-12);
            }
        }
    }

    // Complex 3x3 Hermitian A and HPD B.
    let c = Complex::from_cartesian;
    let ac = Mat::from_row_major_vec(
        3,
        3,
        vec![
            c(2.0, 0.0),
            c(0.5, -1.0),
            c(-0.25, 0.5),
            c(0.5, 1.0),
            c(-1.0, 0.0),
            c(0.75, -0.25),
            c(-0.25, -0.5),
            c(0.75, 0.25),
            c(3.0, 0.0),
        ],
    )
    .unwrap();
    let bc = Mat::from_row_major_vec(
        3,
        3,
        vec![
            c(4.0, 0.0),
            c(0.5, 0.5),
            c(-0.25, 0.25),
            c(0.5, -0.5),
            c(3.5, 0.0),
            c(0.25, -0.5),
            c(-0.25, -0.25),
            c(0.25, 0.5),
            c(3.0, 0.0),
        ],
    )
    .unwrap();

    let gec = GeneralizedHermitianEigen::new(ac.view(), bc.view(), Side::Upper).unwrap();
    let vals_c = gec.eigenvalues();
    let vc = gec.eigenvectors();
    for j in 0..3 {
        for i in 0..3 {
            let mut av = c(0.0, 0.0);
            let mut bv = c(0.0, 0.0);
            for k in 0..3 {
                av += ac[(i, k)] * vc[(k, j)];
                bv += bc[(i, k)] * vc[(k, j)];
            }
            assert!((av - bv * c(vals_c[j], 0.0)).abs() < 1e-12);
        }
        for i in 0..3 {
            let mut vh_b_v = c(0.0, 0.0);
            for p in 0..3 {
                for q in 0..3 {
                    vh_b_v += vc[(p, i)].conj() * bc[(p, q)] * vc[(q, j)];
                }
            }
            let want = if i == j { c(1.0, 0.0) } else { c(0.0, 0.0) };
            assert!((vh_b_v - want).abs() < 1e-12);
        }
    }
}

#[test]
fn hermitian_eigen_project_psd_clamps_negative_eigenvalues_preserving_symmetry() {
    let a = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0_f64, 2.0, 0.5, //
            2.0, -1.0, 1.0, //
            0.5, 1.0, 2.0, //
        ],
    )
    .unwrap();
    let orig_eig = HermitianEigen::new(a.view(), Side::Lower).unwrap();
    assert!(orig_eig.eigenvalues()[0] < -1.0);

    let min_eig = 1e-4_f64;
    let psd = HermitianEigen::project_psd(a.view(), Side::Lower, min_eig).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(psd[(i, j)], psd[(j, i)]);
        }
    }
    let projected_eig = HermitianEigen::new(psd.view(), Side::Lower).unwrap();
    for (&lam_orig, &lam_proj) in orig_eig
        .eigenvalues()
        .iter()
        .zip(projected_eig.eigenvalues())
    {
        let expected = lam_orig.max(min_eig);
        assert!(
            (lam_proj - expected).abs() < 1e-12,
            "projected eigenvalue mismatch: got {lam_proj}, want {expected}"
        );
    }
}

#[test]
fn lu_inverse_and_caller_supplied_pre_equilibration() {
    let a = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1e-9_f64, 2e-9, -1e-9, //
            3.0, -1.0, 2.0, //
            1e9, 4e9, 5e9, //
        ],
    )
    .unwrap();

    // Caller supplies domain-known row/column scales (bridging `ScaleDescriptor`).
    let eq = Equilibration::from_scales(vec![1e-9, 1.0, 1e9], vec![1.0, 1.0, 1.0]).unwrap();
    let mut ws = LuWorkspace::<f64>::new();
    let mut ctx = SolveWorkspace::seq();
    let lu = ws
        .factor_with_equilibration(a.view(), &eq, None, &mut ctx)
        .unwrap();
    assert_eq!(lu.equilibration(), Some(&eq));

    let inv = lu.inverse().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let prod: f64 = (0..3).map(|k| a[(i, k)] * inv[(k, j)]).sum();
            let scale: f64 = (0..3)
                .map(|k| a[(i, k)].abs() * inv[(k, j)].abs())
                .sum::<f64>()
                .max(1.0);
            let want = if i == j { 1.0 } else { 0.0 };
            assert!(
                (prod - want).abs() <= 1e-14 * scale,
                "A * A^-1 backward error at ({i}, {j}): {prod} vs {want} (scale {scale:e})"
            );
        }
    }

    // Zero-alloc `inverse_into` parity check.
    let mut inv2 = Mat::<f64>::zeros(3, 3);
    let mut buf = MemBuffer::new(lu.inverse_scratch_req(Executor::Seq).or(StackReq::EMPTY));
    lu.inverse_into(inv2.view_mut(), Executor::Seq, &mut buf)
        .unwrap();
    assert_eq!(inv, inv2);

    // Owned `Lu::factor_with_equilibration` rejects invalid scales.
    let bad_eq = Equilibration {
        row_scales: vec![1.0, 0.0, 1.0],
        col_scales: vec![1.0, 1.0, 1.0],
    };
    let err = Lu::factor_with_equilibration(a.view(), &bad_eq, None, Executor::Seq, &mut buf)
        .unwrap_err();
    assert!(matches!(err, SolveError::InvalidOption { .. }));
}

#[test]
fn least_squares_solve_auto_selects_qr_for_well_conditioned_and_svd_for_rank_deficient() {
    // 1. Overdetermined well-conditioned 4x2 -> chooses ColPivQr.
    let a_full = Mat::from_row_major_vec(
        4,
        2,
        vec![
            1.0_f64, 0.0, //
            0.0, 1.0, //
            1.0, 1.0, //
            1.0, -1.0, //
        ],
    )
    .unwrap();
    let b_full = Col::from_slice(&[1.0_f64, 2.0, 3.0, -1.0]);
    let (x_full, rep_full) =
        LeastSquares::solve_vec_auto(a_full.view(), b_full.view(), LeastSquaresOptions::default())
            .unwrap();
    assert_eq!(rep_full.method, LeastSquaresMethod::ColPivQr);
    assert_eq!(rep_full.rank, 2);
    assert!((x_full[0] - 1.0).abs() < 1e-13);
    assert!((x_full[1] - 2.0).abs() < 1e-13);

    // 2. Rank-deficient 4x3 (col 2 == col 0 + col 1) -> solves directly via COD (zero SVD fallback)!
    let a_def = Mat::from_row_major_vec(
        4,
        3,
        vec![
            1.0_f64, 0.0, 1.0, //
            0.0, 1.0, 1.0, //
            1.0, 1.0, 2.0, //
            1.0, -1.0, 0.0, //
        ],
    )
    .unwrap();
    let (x_def, rep_def) =
        LeastSquares::solve_vec_auto(a_def.view(), b_full.view(), LeastSquaresOptions::default())
            .unwrap();
    assert_eq!(rep_def.method, LeastSquaresMethod::CompleteOrthogonal);
    assert_eq!(rep_def.rank, 2);
    // Verify `A x == b` AND `x` is orthogonal to the nullspace vector `[1, 1, -1]`.
    for i in 0..4 {
        let ax: f64 = (0..3).map(|j| a_def[(i, j)] * x_def[j]).sum();
        assert!((ax - b_full[i]).abs() < 1e-12);
    }
    let null_dot = x_def[0] + x_def[1] - x_def[2];
    assert!(
        null_dot.abs() < 1e-12,
        "minimum-norm solution must be orthogonal to nullspace, got dot={null_dot}"
    );

    // 3. Underdetermined 2x4 -> routes directly to Complete Orthogonal Decomposition!
    let a_under = Mat::from_row_major_vec(
        2,
        4,
        vec![
            1.0_f64, 1.0, 1.0, 1.0, //
            1.0, -1.0, 1.0, -1.0, //
        ],
    )
    .unwrap();
    let b_under = Col::from_slice(&[4.0_f64, 0.0]);
    let (x_under, rep_under) = LeastSquares::solve_vec_auto(
        a_under.view(),
        b_under.view(),
        LeastSquaresOptions::default(),
    )
    .unwrap();
    assert_eq!(rep_under.method, LeastSquaresMethod::CompleteOrthogonal);
    assert_eq!(rep_under.rank, 2);
    for i in 0..4 {
        assert!((x_under[i] - 1.0).abs() < 1e-12);
    }

    // 4. Severely ill-conditioned 2x2 (`rcond ~ 1e-10 < sqrt(eps)`) -> falls back to Svd!
    let a_ill = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 1e-10]).unwrap();
    let b_ill = Col::from_slice(&[2.0_f64, 3e-10]);
    let (x_ill, rep_ill) =
        LeastSquares::solve_vec_auto(a_ill.view(), b_ill.view(), LeastSquaresOptions::default())
            .unwrap();
    assert_eq!(rep_ill.method, LeastSquaresMethod::Svd);
    assert_eq!(rep_ill.rank, 2);
    assert!((x_ill[0] - 2.0).abs() < 1e-12);
    assert!((x_ill[1] - 3.0).abs() < 1e-5);
}
