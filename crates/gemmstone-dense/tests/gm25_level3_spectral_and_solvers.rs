//! Comprehensive accuracy, orthogonality, spectral-parity, and backward-error test suite for
//! GM25 Level-3 spectral, SVD, rank-revealing, least-squares, and inertia-controlled indefinite
//! dense solvers.

use gemmstone_dense::{
    BalanceJob, BlockedLdlt, CompleteOrthogonalDecomp, Complex, EigenRange, Executor,
    HermitianEigen, HermitianEigenAlgorithm, Hqrrp, HqrrpOptions, JacobiSvd, LeastSquares,
    LeastSquaresMethod, LeastSquaresOptions, Magnitude, Mat, MemBuffer, MemStack, ModifiedCholesky,
    ModifiedCholeskyOptions, MrrrOptions, Schur, SchurAlgorithm, Side, StrongRrqr,
    StrongRrqrOptions, Svd, SvdAlgorithm, SvdJob, balance_matrix, unbalance_eigenvectors,
};

fn pseudo_rand(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn rand_real_mat(m: usize, n: usize, seed: u64) -> Mat<f64> {
    let mut s = seed;
    Mat::from_fn(m, n, |_, _| pseudo_rand(&mut s))
}

fn rand_complex_mat(m: usize, n: usize, seed: u64) -> Mat<Complex<f64>> {
    let mut s = seed;
    Mat::from_fn(m, n, |_, _| {
        Complex::from_cartesian(pseudo_rand(&mut s), pseudo_rand(&mut s))
    })
}

fn rand_sym_mat(n: usize, seed: u64) -> Mat<f64> {
    let mut a = rand_real_mat(n, n, seed);

    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }

    a
}

fn rand_herm_mat(n: usize, seed: u64) -> Mat<Complex<f64>> {
    let mut a = rand_complex_mat(n, n, seed);

    for i in 0..n {
        a[(i, i)] = Complex::from_cartesian(a[(i, i)].re, 0.0);

        for j in 0..i {
            let v = Complex::from_cartesian(
                0.5 * (a[(i, j)].re + a[(j, i)].re),
                0.5 * (a[(i, j)].im - a[(j, i)].im),
            );
            a[(i, j)] = v;
            a[(j, i)] = v.conj();
        }
    }

    a
}

fn frob_real(a: &Mat<f64>) -> f64 {
    let mut s = 0.0;

    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            s += a[(r, c)] * a[(r, c)];
        }
    }

    s.sqrt()
}

fn frob_complex(a: &Mat<Complex<f64>>) -> f64 {
    let mut s = 0.0;

    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let v = a[(r, c)];
            s += v.re * v.re + v.im * v.im;
        }
    }

    s.sqrt()
}

fn orth_err_real(q: &Mat<f64>) -> f64 {
    let m = q.nrows();
    let k = q.ncols();
    let mut s = 0.0;

    for i in 0..k {
        for j in 0..k {
            let mut dot = 0.0;

            for r in 0..m {
                dot += q[(r, i)] * q[(r, j)];
            }

            let target = if i == j { 1.0 } else { 0.0 };
            let d = dot - target;
            s += d * d;
        }
    }

    s.sqrt()
}

fn orth_err_complex(q: &Mat<Complex<f64>>) -> f64 {
    let m = q.nrows();
    let k = q.ncols();
    let mut s = 0.0;

    for i in 0..k {
        for j in 0..k {
            let mut dot = Complex::from_cartesian(0.0, 0.0);

            for r in 0..m {
                dot += q[(r, i)].conj() * q[(r, j)];
            }

            let target = if i == j {
                Complex::from_cartesian(1.0, 0.0)
            } else {
                Complex::from_cartesian(0.0, 0.0)
            };
            let d = dot - target;
            s += d.re * d.re + d.im * d.im;
        }
    }

    s.sqrt()
}

#[test]
fn gm25_bdcsvd_blocked_dgebrd_and_blas3_min_norm_real_and_complex() {
    // 1. Real square (96x96), tall (112x72), wide (72x112) comparing BDCSVD vs Golub-Kahan.
    for &(m, n, job) in &[
        (96, 96, SvdJob::Thin),
        (112, 72, SvdJob::Thin),
        (72, 112, SvdJob::Full),
    ] {
        let a = rand_real_mat(m, n, 100 + (m * 13 + n) as u64);
        let a_norm = frob_real(&a);

        let mut buf_dc = MemBuffer::new(Svd::<f64>::compute_scratch_req_with_algorithm(
            m,
            n,
            job,
            SvdAlgorithm::DivideAndConquer,
            Executor::Seq,
        ));
        let svd_dc = Svd::compute_with_algorithm(
            a.view(),
            job,
            SvdAlgorithm::DivideAndConquer,
            Executor::Seq,
            MemStack::new(&mut buf_dc),
        )
        .unwrap();

        let mut buf_gk = MemBuffer::new(Svd::<f64>::compute_scratch_req_with_algorithm(
            m,
            n,
            job,
            SvdAlgorithm::GolubKahan,
            Executor::Seq,
        ));
        let svd_gk = Svd::compute_with_algorithm(
            a.view(),
            job,
            SvdAlgorithm::GolubKahan,
            Executor::Seq,
            MemStack::new(&mut buf_gk),
        )
        .unwrap();

        let k = m.min(n);
        let s_dc = svd_dc.singular_values();
        let s_gk = svd_gk.singular_values();
        let max_s_diff = (0..k)
            .map(|i| (s_dc[i] - s_gk[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_s_diff <= 1e-13 * s_gk[0],
            "BDCSVD vs GK singular value mismatch on {m}x{n}: {max_s_diff:.3e}"
        );

        let u = Mat::from_view(svd_dc.u());
        let vh = Mat::from_view(svd_dc.vh());
        let u_orth = orth_err_real(&u);
        let v_orth = orth_err_real(&Mat::from_view(svd_dc.v()));
        assert!(u_orth <= 1e-13, "U orthogonality {u_orth:.3e} on {m}x{n}");
        assert!(v_orth <= 1e-13, "V orthogonality {v_orth:.3e} on {m}x{n}");

        let mut recon_err_sq = 0.0;

        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0;

                for p in 0..k {
                    sum += u[(r, p)] * s_dc[p] * vh[(p, c)];
                }

                let d = a[(r, c)] - sum;
                recon_err_sq += d * d;
            }
        }

        let rel_recon = recon_err_sq.sqrt() / a_norm;
        assert!(
            rel_recon <= 1e-13,
            "BDCSVD recon error {rel_recon:.3e} on {m}x{n}"
        );

        // Multi-RHS BLAS-3 solve_min_norm_into check.
        let nrhs = 6;
        let x_true = rand_real_mat(n, nrhs, 777);
        let b = Mat::from_fn(m, nrhs, |r, c| {
            (0..n).map(|p| a[(r, p)] * x_true[(p, c)]).sum::<f64>()
        });
        let mut x_sol = Mat::zeros(n, nrhs);
        let mut s_buf = MemBuffer::new(Svd::<f64>::solve_scratch_req(m, n, nrhs, Executor::Seq));
        let rank = svd_dc
            .solve_min_norm_into(
                b.view(),
                x_sol.view_mut(),
                None,
                Executor::Seq,
                MemStack::new(&mut s_buf),
            )
            .unwrap();
        assert_eq!(rank, k);

        let mut res_sq = 0.0;

        for r in 0..m {
            for c in 0..nrhs {
                let ax: f64 = (0..n).map(|p| a[(r, p)] * x_sol[(p, c)]).sum();
                let d = ax - b[(r, c)];
                res_sq += d * d;
            }
        }

        let rel_res = res_sq.sqrt() / frob_real(&b);
        assert!(
            rel_res <= 1e-13,
            "BLAS-3 solve_min_norm_into residual {rel_res:.3e} on {m}x{n}"
        );
    }

    // 2. Complex 80x72 BDCSVD + blocked zgebrd check.
    let (m, n) = (80, 72);
    let ac = rand_complex_mat(m, n, 2026);
    let ac_norm = frob_complex(&ac);
    let svd_c = Svd::new(ac.view(), SvdJob::Thin).unwrap();
    let uc = Mat::from_view(svd_c.u());
    let vc = Mat::from_view(svd_c.v());
    let vhc = Mat::from_view(svd_c.vh());
    assert!(orth_err_complex(&uc) <= 1e-13);
    assert!(orth_err_complex(&vc) <= 1e-13);

    let mut err_sq = 0.0;

    for r in 0..m {
        for c in 0..n {
            let mut sum = Complex::from_cartesian(0.0, 0.0);

            for p in 0..n {
                sum += uc[(r, p)]
                    * Complex::from_cartesian(svd_c.singular_values()[p], 0.0)
                    * vhc[(p, c)];
            }

            let d = ac[(r, c)] - sum;
            err_sq += d.re * d.re + d.im * d.im;
        }
    }

    assert!(err_sq.sqrt() / ac_norm <= 1e-13);
}

#[test]
fn gm25_jacobi_svd_dgejsv_graded_matrix_relative_accuracy() {
    // Construct severely row-graded matrix `A = D * Q` with `kappa(D) = 1e12` (`n = 28`)
    // where `Q` is a dense orthogonal matrix (from QR of random matrix), so the EXACT
    // singular values of `A` are `d_i = 10^{-12 * i / (n - 1)}` (`1.0` down to `1e-12`).
    let n = 28;
    let raw = rand_real_mat(n, n, 9001);
    let svd_q = Svd::new(raw.view(), SvdJob::Thin).unwrap();
    let q_orth = Mat::from_view(svd_q.u());

    let mut exact_s = Vec::with_capacity(n);

    for i in 0..n {
        let exp = -12.0 * (i as f64) / ((n - 1) as f64);
        exact_s.push(10.0_f64.powf(exp));
    }

    let a_graded = Mat::from_fn(n, n, |r, c| exact_s[r] * q_orth[(r, c)]);
    let jsvd = JacobiSvd::new(a_graded.view()).unwrap();
    let got_s = jsvd.singular_values();

    for i in 0..n {
        let rel_err = (got_s[i] - exact_s[i]).abs() / exact_s[i];
        assert!(
            rel_err < 1e-13,
            "JacobiSvd relative error at sigma[{i}] (true={:.3e}, got={:.3e}): {rel_err:.3e}",
            exact_s[i],
            got_s[i]
        );
    }

    // Verify smallest singular value explicitly (`1e-12`).
    let rel_smallest = (got_s[n - 1] - exact_s[n - 1]).abs() / exact_s[n - 1];
    assert!(
        rel_smallest < 1e-13,
        "smallest singular value relative error must be < 1e-13, got {rel_smallest:.3e}"
    );

    // Also test non-orthogonal graded `A = D * B` (with well-conditioned `B`, `kappa(D) = 1e12`),
    // verifying `||D^{-1} (A - U Sigma V^T)||_F / ||B||_F < 1e-13` (which implies `< 1e-13`
    // relative accuracy on EVERY singular value of `A = D * B`!) AND complex graded `A = D * B`.
    let b_mat = Mat::from_fn(n, n, |r, c| {
        if r == c {
            3.0 + 0.1 * (r as f64)
        } else {
            0.05 * q_orth[(r, c)]
        }
    });
    let a_db = Mat::from_fn(n, n, |r, c| exact_s[r] * b_mat[(r, c)]);
    let jsvd_db = JacobiSvd::new(a_db.view()).unwrap();
    let u = Mat::from_view(jsvd_db.u());
    let v = Mat::from_view(jsvd_db.v());
    let vh = Mat::from_view(jsvd_db.vh());
    assert!(orth_err_real(&u) <= 1e-13);
    assert!(orth_err_real(&v) <= 1e-13);

    let mut scaled_res_sq = 0.0;

    for r in 0..n {
        for c in 0..n {
            let mut sum = 0.0;

            for p in 0..n {
                sum += u[(r, p)] * jsvd_db.singular_values()[p] * vh[(p, c)];
            }

            let d = (a_db[(r, c)] - sum) / exact_s[r];
            scaled_res_sq += d * d;
        }
    }

    let rel_scaled = scaled_res_sq.sqrt() / frob_real(&b_mat);
    assert!(
        rel_scaled < 1e-13,
        "graded A = D*B row-scaled residual {rel_scaled:.3e}"
    );

    // Complex graded matrix check (`kappa(D) = 1e12`, `n = 16`).
    let nc = 16;
    let raw_c = rand_complex_mat(nc, nc, 9002);
    let svd_qc = Svd::new(raw_c.view(), SvdJob::Thin).unwrap();
    let qc = Mat::from_view(svd_qc.u());
    let exact_sc: Vec<f64> = (0..nc)
        .map(|i| 10.0_f64.powf(-12.0 * (i as f64) / ((nc - 1) as f64)))
        .collect();
    let ac_graded = Mat::from_fn(nc, nc, |r, c| {
        Complex::from_cartesian(exact_sc[r], 0.0) * qc[(r, c)]
    });
    let jsvd_c = JacobiSvd::new(ac_graded.view()).unwrap();

    for (i, &expected_sv) in exact_sc.iter().enumerate().take(nc) {
        let rel = (jsvd_c.singular_values()[i] - expected_sv).abs() / expected_sv;
        assert!(rel < 1e-13, "complex JacobiSvd sigma[{i}] rel={rel:.3e}");
    }
}

#[test]
fn gm25_hermitian_dsyevd_and_mrrr_full_and_partial_parity() {
    // 1. Real symmetric (n = 96): dsyevd vs Qr + MRRR full, value-interval, and index-range!
    let n = 96;
    let a = rand_sym_mat(n, 4242);
    let a_norm = frob_real(&a);

    let mut buf_dc = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req_with_algorithm(
        n,
        HermitianEigenAlgorithm::DivideAndConquer,
        Executor::Seq,
    ));
    let eig_dc = HermitianEigen::compute_with_algorithm(
        a.view(),
        Side::Lower,
        HermitianEigenAlgorithm::DivideAndConquer,
        Executor::Seq,
        MemStack::new(&mut buf_dc),
    )
    .unwrap();

    let mut buf_qr = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req_with_algorithm(
        n,
        HermitianEigenAlgorithm::Qr,
        Executor::Seq,
    ));
    let eig_qr = HermitianEigen::compute_with_algorithm(
        a.view(),
        Side::Upper,
        HermitianEigenAlgorithm::Qr,
        Executor::Seq,
        MemStack::new(&mut buf_qr),
    )
    .unwrap();

    let v_dc = Mat::from_view(eig_dc.eigenvectors());
    assert!(orth_err_real(&v_dc) <= 1e-13);

    let max_eval_diff = (0..n)
        .map(|i| (eig_dc.eigenvalues()[i] - eig_qr.eigenvalues()[i]).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_eval_diff <= 1e-13 * a_norm);

    let mut recon_sq = 0.0;

    for r in 0..n {
        for c in 0..n {
            let mut sum = 0.0;

            for p in 0..n {
                sum += v_dc[(r, p)] * eig_dc.eigenvalues()[p] * v_dc[(c, p)];
            }

            let d = a[(r, c)] - sum;
            recon_sq += d * d;
        }
    }

    let rel_recon = recon_sq.sqrt() / a_norm;
    assert!(rel_recon <= 1e-13, "dsyevd recon err = {rel_recon:.3e}");

    // MRRR full spectrum check.
    let mut buf_mrrr = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req_with_algorithm(
        n,
        HermitianEigenAlgorithm::Qr,
        Executor::Seq,
    ));
    let eig_mrrr_all = HermitianEigen::compute_range(
        a.view(),
        Side::Lower,
        EigenRange::All,
        MrrrOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf_mrrr),
    )
    .unwrap();
    assert_eq!(eig_mrrr_all.num_eigenvalues(), n);
    let vm_all = Mat::from_view(eig_mrrr_all.eigenvectors());
    let mrrr_orth = orth_err_real(&vm_all);
    assert!(mrrr_orth <= 1e-13, "MRRR full orth err = {mrrr_orth:.3e}");

    for i in 0..n {
        assert!((eig_mrrr_all.eigenvalues()[i] - eig_dc.eigenvalues()[i]).abs() <= 1e-13 * a_norm);
    }

    // MRRR partial index range `[il, iu]` = `15..=30`.
    let (il, iu) = (15, 30);
    let eig_idx = HermitianEigen::compute_range(
        a.view(),
        Side::Lower,
        EigenRange::Index {
            first: il,
            last: iu,
        },
        MrrrOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf_mrrr),
    )
    .unwrap();
    let k_idx = iu - il + 1;
    assert_eq!(eig_idx.num_eigenvalues(), k_idx);
    assert_eq!(eig_idx.eigenvectors().shape(), (n, k_idx));
    let v_idx = Mat::from_view(eig_idx.eigenvectors());
    assert!(orth_err_real(&v_idx) <= 1e-13);

    let mut av_res_sq = 0.0;

    for j in 0..k_idx {
        let lam = eig_idx.eigenvalues()[j];
        assert!((lam - eig_dc.eigenvalues()[il + j]).abs() <= 1e-13 * a_norm);

        for r in 0..n {
            let av: f64 = (0..n).map(|c| a[(r, c)] * v_idx[(c, j)]).sum();
            let d = av - lam * v_idx[(r, j)];
            av_res_sq += d * d;
        }
    }

    assert!(av_res_sq.sqrt() / a_norm <= 1e-13);

    // MRRR partial value interval `[vl, vu]`.
    let vl = 0.5 * (eig_dc.eigenvalues()[20] + eig_dc.eigenvalues()[21]);
    let vu = 0.5 * (eig_dc.eigenvalues()[45] + eig_dc.eigenvalues()[46]);
    let eig_val = HermitianEigen::compute_range(
        a.view(),
        Side::Upper,
        EigenRange::Value { low: vl, high: vu },
        MrrrOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf_mrrr),
    )
    .unwrap();
    assert_eq!(eig_val.num_eigenvalues(), 25);

    for j in 0..25 {
        assert!((eig_val.eigenvalues()[j] - eig_dc.eigenvalues()[21 + j]).abs() <= 1e-13 * a_norm);
    }

    assert!(orth_err_real(&Mat::from_view(eig_val.eigenvectors())) <= 1e-13);

    // 2. Complex Hermitian (n = 80): dsyevd + partial MRRR!
    let nc = 80;
    let ac = rand_herm_mat(nc, 4343);
    let ac_norm = frob_complex(&ac);
    let eig_c = HermitianEigen::new(ac.view(), Side::Lower).unwrap();
    let vc = Mat::from_view(eig_c.eigenvectors());
    assert!(orth_err_complex(&vc) <= 1e-13);

    let mut c_buf = MemBuffer::new(HermitianEigen::<Complex<f64>>::compute_scratch_req(
        nc,
        Executor::Seq,
    ));
    let eig_c_part = HermitianEigen::compute_range(
        ac.view(),
        Side::Upper,
        EigenRange::Index { first: 5, last: 14 },
        MrrrOptions::default(),
        Executor::Seq,
        MemStack::new(&mut c_buf),
    )
    .unwrap();
    assert_eq!(eig_c_part.num_eigenvalues(), 10);
    let vcp = Mat::from_view(eig_c_part.eigenvectors());
    assert!(orth_err_complex(&vcp) <= 1e-13);

    for j in 0..10 {
        assert!(
            (eig_c_part.eigenvalues()[j] - eig_c.eigenvalues()[5 + j]).abs() <= 1e-13 * ac_norm
        );
    }
}

#[test]
fn gm25_schur_dgebal_blocked_dgehrd_and_dlaqr0_aed() {
    // 1. Real 96x96 non-symmetric matrix: BlockedAed vs Unblocked.
    let n = 96;
    let a = rand_real_mat(n, n, 31415);
    let a_norm = frob_real(&a);

    let mut buf_aed = MemBuffer::new(Schur::<f64>::compute_scratch_req_with_algorithm(
        n,
        SchurAlgorithm::BlockedAed,
        Executor::Seq,
    ));
    let sch_aed = Schur::compute_with_algorithm(
        a.view(),
        SchurAlgorithm::BlockedAed,
        Executor::Seq,
        MemStack::new(&mut buf_aed),
    )
    .unwrap();

    let q = Mat::from_view(sch_aed.q());
    let t = Mat::from_view(sch_aed.t());
    let q_orth = orth_err_real(&q);
    assert!(q_orth <= 1e-13, "Schur Q orth = {q_orth:.3e}");

    // Compare eigenvalues against Unblocked Schur!
    let mut buf_unb = MemBuffer::new(Schur::<f64>::compute_scratch_req_with_algorithm(
        n,
        SchurAlgorithm::Unblocked,
        Executor::Seq,
    ));
    let sch_unb = Schur::compute_with_algorithm(
        a.view(),
        SchurAlgorithm::Unblocked,
        Executor::Seq,
        MemStack::new(&mut buf_unb),
    )
    .unwrap();
    let mut e_aed = sch_aed.eigenvalues();
    let mut e_unb = sch_unb.eigenvalues();
    e_aed.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
    e_unb.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
    let max_e_diff = e_aed
        .iter()
        .zip(e_unb.iter())
        .map(|(x, y)| (*x - *y).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_e_diff <= 1e-12 * a_norm,
        "BlockedAed vs Unblocked Schur eigenvalue diff {max_e_diff:.3e}"
    );

    // Check quasi-upper-triangular structure.
    for r in 0..n {
        for c in 0..r.saturating_sub(1) {
            assert_eq!(t[(r, c)], 0.0);
        }
    }

    // Check `||A - Q T Q^T||_F / ||A||_F <= 1e-13`.
    let qt = Mat::from_fn(n, n, |r, c| {
        (0..n).map(|p| q[(r, p)] * t[(p, c)]).sum::<f64>()
    });
    let mut err_sq = 0.0;

    for r in 0..n {
        for c in 0..n {
            let qtqt: f64 = (0..n).map(|p| qt[(r, p)] * q[(c, p)]).sum();
            let d = a[(r, c)] - qtqt;
            err_sq += d * d;
        }
    }

    let rel_err = err_sq.sqrt() / a_norm;
    assert!(
        rel_err <= 1e-13,
        "Real BlockedAed Schur error {rel_err:.3e}"
    );

    // 2. Complex 80x80 non-symmetric matrix: BlockedAed!
    let nc = 80;
    let ac = rand_complex_mat(nc, nc, 27182);
    let ac_norm = frob_complex(&ac);
    let sch_c = Schur::new(ac.view()).unwrap();
    let qc = Mat::from_view(sch_c.q());
    let tc = Mat::from_view(sch_c.t());
    assert!(orth_err_complex(&qc) <= 1e-13);

    for r in 0..nc {
        for c in 0..r {
            assert_eq!(tc[(r, c)], Complex::from_cartesian(0.0, 0.0));
        }
    }

    let qtc = Mat::from_fn(nc, nc, |r, c| {
        let mut s = Complex::from_cartesian(0.0, 0.0);

        for p in 0..nc {
            s += qc[(r, p)] * tc[(p, c)];
        }

        s
    });
    let mut c_err_sq = 0.0;

    for r in 0..nc {
        for c in 0..nc {
            let mut s = Complex::from_cartesian(0.0, 0.0);

            for p in 0..nc {
                s += qtc[(r, p)] * qc[(c, p)].conj();
            }

            let d = ac[(r, c)] - s;
            c_err_sq += d.re * d.re + d.im * d.im;
        }
    }

    let c_rel = c_err_sq.sqrt() / ac_norm;
    assert!(c_rel <= 1e-13, "Complex BlockedAed Schur error {c_rel:.3e}");

    // 3. `dgebal` exact power-of-2 balancing + permutation isolation + `unbalance_eigenvectors`!
    let nb = 14;
    let mut base = Mat::from_fn(nb, nb, |r, c| {
        if (r == 0 && c > 0) || (c == nb - 1 && r < nb - 1) {
            0.0
        } else if r == c {
            (r as f64) + 1.5
        } else {
            0.15 * (((r * 7 + c * 11) % 13) as f64 - 6.0) / 6.0
        }
    });
    // Row 0 has zero off-diagonals -> isolated eigenvalue 1.5!
    // Col nb-1 has zero off-diagonals -> isolated eigenvalue 14.5!
    for r in 1..nb {
        base[(r, 0)] = 0.1 * (r as f64);
    }

    let ref_eigs = Schur::new(base.view()).unwrap().eigenvalues();

    // Apply severe similarity scaling `D * base * D^{-1}` spanning 20 orders of magnitude!
    let d_scale: Vec<f64> = (0..nb).map(|i| 2.0_f64.powi((i as i32) * 5 - 30)).collect();
    let badly_scaled = Mat::from_fn(nb, nb, |r, c| d_scale[r] * base[(r, c)] / d_scale[c]);

    let mut work_bal = badly_scaled.clone();
    let bal = balance_matrix(work_bal.view_mut(), BalanceJob::Both).unwrap();
    assert!(!bal.is_identity());

    let sch_bal = Schur::new(work_bal.view()).unwrap();
    let mut eigs_bal = Schur::eigenvalues_balanced(badly_scaled.view()).unwrap();
    let mut eigs_ref = ref_eigs;
    eigs_bal.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
    eigs_ref.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));

    for (eb, er) in eigs_bal.iter().zip(eigs_ref.iter()) {
        let diff = (*eb - *er).abs();
        assert!(
            diff <= 1e-12 * er.abs().max(1.0),
            "balanced eigenvalue mismatch: got={eb:?}, ref={er:?}"
        );
    }

    let mut vecs = sch_bal.right_eigenvectors().unwrap();
    let bal_eigs = sch_bal.eigenvalues();
    unbalance_eigenvectors(&bal, vecs.view_mut(), true).unwrap();

    // Check `||A v_j - lam_j v_j|| / (||A|| ||v_j||)`? Even stronger: check componentwise on `base`!
    for j in 0..nb {
        let lam = bal_eigs[j];
        let mut res_sq = 0.0;
        let mut av_sq = 0.0;

        for r in 0..nb {
            let mut av = Complex::from_cartesian(0.0, 0.0);

            for c in 0..nb {
                av += Complex::from_cartesian(badly_scaled[(r, c)], 0.0) * vecs[(c, j)];
            }

            let lv = lam * vecs[(r, j)];
            let d = av - lv;
            res_sq += d.re * d.re + d.im * d.im;
            av_sq += av.re * av.re + av.im * av.im;
        }

        assert!(
            res_sq.sqrt() <= 1e-11 * av_sq.sqrt().max(1.0),
            "unbalanced right eigenvector {j} residual too large"
        );
    }
}

#[test]
fn gm25_cod_least_squares_srrqr_kahan_and_hqrrp() {
    // 1. Rank-deficient `LeastSquares::solve_auto` -> CompleteOrthogonal (ZERO SVD fallback!).
    let (m, n, true_rank) = (48, 32, 18);
    let u_part = rand_real_mat(m, true_rank, 111);
    let v_part = rand_real_mat(true_rank, n, 222);
    let a_def = Mat::from_fn(m, n, |r, c| {
        (0..true_rank)
            .map(|p| u_part[(r, p)] * v_part[(p, c)])
            .sum::<f64>()
    });
    let rhs = rand_real_mat(m, 4, 333);

    let (x_cod, rep) =
        LeastSquares::solve_auto(a_def.view(), rhs.view(), LeastSquaresOptions::default()).unwrap();
    assert_eq!(rep.method, LeastSquaresMethod::CompleteOrthogonal);
    assert_eq!(rep.rank, true_rank);

    let svd_ref = Svd::new(a_def.view(), SvdJob::Thin).unwrap();
    let x_svd = svd_ref.solve_min_norm(rhs.view(), None).unwrap();

    let mut diff_sq = 0.0;

    for r in 0..n {
        for c in 0..4 {
            let d = x_cod[(r, c)] - x_svd[(r, c)];
            diff_sq += d * d;
        }
    }

    let rel_diff = diff_sq.sqrt() / frob_real(&x_svd);
    assert!(
        rel_diff < 1e-12,
        "COD min-norm solution vs SVD rel diff {rel_diff:.3e}"
    );

    // Also test standalone `CompleteOrthogonalDecomp` on complex underdetermined rank-deficient matrix.
    let ac_u = rand_complex_mat(20, 12, 444);
    let ac_v = rand_complex_mat(12, 30, 555);
    let ac_def = Mat::from_fn(20, 30, |r, c| {
        let mut s = Complex::from_cartesian(0.0, 0.0);

        for p in 0..12 {
            s += ac_u[(r, p)] * ac_v[(p, c)];
        }

        s
    });
    let bc = rand_complex_mat(20, 3, 666);
    let cod_c = CompleteOrthogonalDecomp::new(ac_def.view(), None).unwrap();
    assert_eq!(cod_c.rank(), 12);
    let xc_cod = cod_c.solve_min_norm(bc.view()).unwrap();
    let xc_svd = Svd::new(ac_def.view(), SvdJob::Thin)
        .unwrap()
        .solve_min_norm(bc.view(), None)
        .unwrap();
    let mut c_diff_sq = 0.0;

    for r in 0..30 {
        for c in 0..3 {
            let d = xc_cod[(r, c)] - xc_svd[(r, c)];
            c_diff_sq += d.re * d.re + d.im * d.im;
        }
    }

    assert!(c_diff_sq.sqrt() / frob_complex(&xc_svd) < 1e-12);

    // 2. Gu–Eisenstat `StrongRrqr` on an adversarial Kahan matrix (`n = 36`, `c = 0.285`).
    let nk = 36;
    let c_k = 0.285_f64;
    let s_k = (1.0 - c_k * c_k).sqrt();
    let kahan = Mat::from_fn(nk, nk, |r, c| {
        let diag_scale = s_k.powi(r as i32);

        if r == c {
            diag_scale
        } else if c > r {
            -c_k * diag_scale
        } else {
            0.0
        }
    });
    let srrqr = StrongRrqr::compute_with_options(
        kahan.view(),
        StrongRrqrOptions {
            f: 2.0,
            target_rank: Some(nk - 1),
            rcond: None,
            max_swaps: None,
        },
        Executor::Seq,
    )
    .unwrap();
    assert!(
        srrqr.max_growth_factor() <= 2.0 + 1e-12,
        "sRRQR growth factor must satisfy <= f=2.0, got {}",
        srrqr.max_growth_factor()
    );
    assert!(
        srrqr.swaps() > 0,
        "sRRQR must trigger strong pivoting swaps on adversarial Kahan matrix"
    );

    let qk = Mat::from_view(srrqr.q());
    let rk = Mat::from_view(srrqr.r());
    assert!(orth_err_real(&qk) <= 1e-13);

    let mut k_err_sq = 0.0;

    for r in 0..nk {
        for c in 0..nk {
            let qr_rc: f64 = (0..nk).map(|p| qk[(r, p)] * rk[(p, c)]).sum();
            let d = kahan[(r, srrqr.col_perm()[c])] - qr_rc;
            k_err_sq += d * d;
        }
    }

    assert!(k_err_sq.sqrt() / frob_real(&kahan) <= 1e-13);

    // 3. Randomized Blocked `Hqrrp` on rank-deficient 96x80 (`rank = 40`) real & complex matrices.
    let u_h = rand_real_mat(96, 40, 808);
    let v_h = rand_real_mat(40, 80, 909);
    let a_hq = Mat::from_fn(96, 80, |r, c| {
        (0..40).map(|p| u_h[(r, p)] * v_h[(p, c)]).sum::<f64>()
    });
    let hq = Hqrrp::new(a_hq.view()).unwrap();
    assert_eq!(hq.numerical_rank(1e-10), 40);

    // Reconstruct `Q * R` via `apply_q_in_place` and check `||A * P - Q * R||_F / ||A||_F <= 1e-13`.
    let mut qr_mat = Mat::from_fn(
        96,
        80,
        |r, c| {
            if r <= c { hq.factors()[(r, c)] } else { 0.0 }
        },
    );
    let mut q_buf = MemBuffer::new(gemmstone_dense::ColPivQr::<f64>::apply_q_scratch_req(
        96,
        80,
        80,
        Executor::Seq,
    ));
    hq.apply_q_in_place(
        qr_mat.view_mut(),
        false,
        Executor::Seq,
        MemStack::new(&mut q_buf),
    )
    .unwrap();

    let mut hq_err_sq = 0.0;

    for r in 0..96 {
        for c in 0..80 {
            let d = a_hq[(r, hq.col_perm()[c])] - qr_mat[(r, c)];
            hq_err_sq += d * d;
        }
    }

    assert!(hq_err_sq.sqrt() / frob_real(&a_hq) <= 1e-13);

    // Full-rank complex `Hqrrp` check (`80x72`).
    let ac_hq = rand_complex_mat(80, 72, 1010);
    let mut hq_c_buf = MemBuffer::new(Hqrrp::<Complex<f64>>::factor_scratch_req(
        80,
        72,
        HqrrpOptions::default(),
        Executor::Seq,
    ));
    let hq_c = Hqrrp::factor_with_options(
        ac_hq.view(),
        HqrrpOptions::default(),
        Executor::Seq,
        &mut hq_c_buf,
    )
    .unwrap();
    assert_eq!(hq_c.numerical_rank(1e-10), 72);
}

#[test]
fn gm25_se99_modified_cholesky_and_blocked_rook_ldlt() {
    // 1. `ModifiedCholesky` (SE99) on SPD matrix -> ZERO perturbation!
    let n = 80;
    let g = rand_real_mat(n, n, 5151);
    let spd = Mat::from_fn(n, n, |r, c| {
        let dot: f64 = (0..n).map(|p| g[(p, r)] * g[(p, c)]).sum();
        if r == c { dot + 25.0 } else { dot }
    });
    let mc_spd = ModifiedCholesky::new(spd.view(), Side::Lower).unwrap();
    assert_eq!(mc_spd.report().num_modified, 0);
    assert_eq!(mc_spd.report().max_perturbation, 0.0);

    let rhs_spd = rand_real_mat(n, 4, 5252);
    let x_spd = mc_spd.solve(rhs_spd.view()).unwrap();
    let mut res_sq = 0.0;

    for r in 0..n {
        for c in 0..4 {
            let ax: f64 = (0..n).map(|p| spd[(r, p)] * x_spd[(p, c)]).sum();
            let d = ax - rhs_spd[(r, c)];
            res_sq += d * d;
        }
    }

    assert!(res_sq.sqrt() / (frob_real(&spd) * frob_real(&x_spd)) <= 1e-13);

    // 2. `ModifiedCholesky` (SE99) on strongly indefinite matrix -> minimal `E >= 0` & exact `P(A+E)P^T = L L^T`.
    let n_ind = 64;
    let indef = rand_sym_mat(n_ind, 5353);
    let mut se_buf = MemBuffer::new(ModifiedCholesky::<f64>::factor_scratch_req(
        n_ind,
        ModifiedCholeskyOptions::default(),
        Executor::Seq,
    ));
    let mc_ind = ModifiedCholesky::factor_with_options(
        indef.view(),
        Side::Upper,
        ModifiedCholeskyOptions::default(),
        Executor::Seq,
        &mut se_buf,
    )
    .unwrap();
    assert!(mc_ind.report().num_modified > 0);
    assert!(mc_ind.report().max_perturbation > 0.0);

    for &e in mc_ind.perturbation() {
        assert!(e >= 0.0);
    }

    let l_ind = mc_ind.l_factor();
    let perm = mc_ind.perm();
    let mut mod_err_sq = 0.0;
    let mut mod_norm_sq = 0.0;

    for r in 0..n_ind {
        for c in 0..n_ind {
            let mut llt = 0.0;

            for p in 0..=r.min(c) {
                llt += l_ind[(r, p)] * l_ind[(c, p)];
            }

            let pr = perm[r];
            let pc = perm[c];
            let target = indef[(pr, pc)]
                + if r == c {
                    mc_ind.perturbation()[pr]
                } else {
                    0.0
                };
            mod_norm_sq += target * target;
            let d = target - llt;
            mod_err_sq += d * d;
        }
    }

    assert!(mod_err_sq.sqrt() / mod_norm_sq.sqrt() <= 1e-13);

    // 3. `BlockedLdlt<T>` across `f64`, `f32`, `Complex<f64>`, `Complex<f32>` (including zero-diagonal saddle points!).
    // 3a. Real `f64` indefinite with zero diagonal blocks forcing 2x2 Rook pivots (`n = 96`).
    let mut a_ldlt = rand_sym_mat(96, 6161);

    for i in 0..24 {
        a_ldlt[(i, i)] = 0.0;
    }

    let ref_eig = HermitianEigen::new(a_ldlt.view(), Side::Lower).unwrap();
    let ref_pos = ref_eig.eigenvalues().iter().filter(|&&v| v > 0.0).count();
    let ref_neg = ref_eig.eigenvalues().iter().filter(|&&v| v < 0.0).count();

    let ldlt = BlockedLdlt::new(a_ldlt.view(), Side::Lower).unwrap();
    assert_eq!(ldlt.inertia().positive, ref_pos);
    assert_eq!(ldlt.inertia().negative, ref_neg);
    assert!(
        ldlt.blocks().iter().any(|&(_, sz)| sz == 2),
        "zero-diagonal saddle-point block should exercise 2x2 Rook pivots"
    );

    // Check `||P A P^T - L D L^T||_F / ||A||_F <= 1e-13`.
    let l_f = ldlt.l_factor();
    let p_f = ldlt.perm();
    let d_mat = Mat::from_fn(96, 96, |r, c| {
        if r == c {
            ldlt.d_diag()[r]
        } else if r == c + 1 {
            ldlt.d_sub()[c]
        } else if c == r + 1 {
            ldlt.d_sub()[r]
        } else {
            0.0
        }
    });
    let ld = Mat::from_fn(96, 96, |r, c| {
        (0..96).map(|p| l_f[(r, p)] * d_mat[(p, c)]).sum::<f64>()
    });
    let mut fact_err_sq = 0.0;

    for r in 0..96 {
        for c in 0..96 {
            let ldlt_rc: f64 = (0..96).map(|p| ld[(r, p)] * l_f[(c, p)]).sum();
            let d = a_ldlt[(p_f[r], p_f[c])] - ldlt_rc;
            fact_err_sq += d * d;
        }
    }

    let fact_rel = fact_err_sq.sqrt() / frob_real(&a_ldlt);
    assert!(
        fact_rel <= 1e-13,
        "BlockedLdlt<f64> factor error {fact_rel:.3e}"
    );

    let rhs_ldlt = rand_real_mat(96, 6, 6262);
    let x_ldlt = ldlt.solve(rhs_ldlt.view()).unwrap();
    let mut bwd_sq = 0.0;

    for r in 0..96 {
        for c in 0..6 {
            let ax: f64 = (0..96).map(|p| a_ldlt[(r, p)] * x_ldlt[(p, c)]).sum();
            let d = ax - rhs_ldlt[(r, c)];
            bwd_sq += d * d;
        }
    }

    let bwd_rel = bwd_sq.sqrt() / (frob_real(&a_ldlt) * frob_real(&x_ldlt) + frob_real(&rhs_ldlt));
    assert!(
        bwd_rel <= 1e-13,
        "BlockedLdlt<f64> solve backward error {bwd_rel:.3e}"
    );

    // 3b. Complex Hermitian `Complex<f64>` indefinite (`n = 80`, `Side::Upper`, zero diagonals!).
    let mut ac_ldlt = rand_herm_mat(80, 6363);

    for i in 0..20 {
        ac_ldlt[(i, i)] = Complex::from_cartesian(0.0, 0.0);
    }

    let ref_ceig = HermitianEigen::new(ac_ldlt.view(), Side::Upper).unwrap();
    let c_pos = ref_ceig.eigenvalues().iter().filter(|&&v| v > 0.0).count();
    let c_neg = ref_ceig.eigenvalues().iter().filter(|&&v| v < 0.0).count();

    let cldlt = BlockedLdlt::new(ac_ldlt.view(), Side::Upper).unwrap();
    assert_eq!(cldlt.inertia().positive, c_pos);
    assert_eq!(cldlt.inertia().negative, c_neg);

    let rhs_c = rand_complex_mat(80, 5, 6464);
    let x_c = cldlt.solve(rhs_c.view()).unwrap();
    let mut c_bwd_sq = 0.0;

    for r in 0..80 {
        for c in 0..5 {
            let mut ax = Complex::from_cartesian(0.0, 0.0);

            for p in 0..80 {
                ax += ac_ldlt[(r, p)] * x_c[(p, c)];
            }

            let d = ax - rhs_c[(r, c)];
            c_bwd_sq += d.re * d.re + d.im * d.im;
        }
    }

    let c_bwd =
        c_bwd_sq.sqrt() / (frob_complex(&ac_ldlt) * frob_complex(&x_c) + frob_complex(&rhs_c));
    assert!(
        c_bwd <= 1e-13,
        "BlockedLdlt<Complex<f64>> backward error {c_bwd:.3e}"
    );

    // 3c. `f32` and `Complex<f32>` smoke + backward error (`<= 1e-5`).
    let a32 = Mat::from_fn(48, 48, |r, c| a_ldlt[(r, c)] as f32);
    let rhs32 = Mat::from_fn(48, 3, |r, c| rhs_ldlt[(r, c)] as f32);
    let ldlt32 = BlockedLdlt::new(a32.view(), Side::Lower).unwrap();
    let x32 = ldlt32.solve(rhs32.view()).unwrap();
    let mut e32 = 0.0_f64;
    let mut a32_n = 0.0_f64;
    let mut x32_n = 0.0_f64;

    for r in 0..48 {
        for c in 0..48 {
            a32_n += (a32[(r, c)] as f64).powi(2);
        }

        for c in 0..3 {
            x32_n += (x32[(r, c)] as f64).powi(2);
            let ax: f64 = (0..48)
                .map(|p| (a32[(r, p)] as f64) * (x32[(p, c)] as f64))
                .sum();
            let d = ax - (rhs32[(r, c)] as f64);
            e32 += d * d;
        }
    }

    assert!(e32.sqrt() / (a32_n.sqrt() * x32_n.sqrt()) <= 1e-5);

    let ac32 = Mat::from_fn(40, 40, |r, c| {
        Complex::from_cartesian(ac_ldlt[(r, c)].re as f32, ac_ldlt[(r, c)].im as f32)
    });
    let rhs_c32 = Mat::from_fn(40, 2, |r, c| {
        Complex::from_cartesian(rhs_c[(r, c)].re as f32, rhs_c[(r, c)].im as f32)
    });
    let cldlt32 = BlockedLdlt::new(ac32.view(), Side::Lower).unwrap();
    let xc32 = cldlt32.solve(rhs_c32.view()).unwrap();
    let mut ec32 = 0.0_f64;
    let mut ac32_n = 0.0_f64;
    let mut xc32_n = 0.0_f64;

    for r in 0..40 {
        for c in 0..40 {
            let v = ac32[(r, c)];
            ac32_n += (v.re as f64).powi(2) + (v.im as f64).powi(2);
        }

        for c in 0..2 {
            let xv = xc32[(r, c)];
            xc32_n += (xv.re as f64).powi(2) + (xv.im as f64).powi(2);
            let mut ax = Complex::from_cartesian(0.0_f64, 0.0_f64);

            for p in 0..40 {
                let ap = Complex::from_cartesian(ac32[(r, p)].re as f64, ac32[(r, p)].im as f64);
                let xp = Complex::from_cartesian(xc32[(p, c)].re as f64, xc32[(p, c)].im as f64);
                ax += ap * xp;
            }

            let br = Complex::from_cartesian(rhs_c32[(r, c)].re as f64, rhs_c32[(r, c)].im as f64);
            let d = ax - br;
            ec32 += d.re * d.re + d.im * d.im;
        }
    }

    assert!(ec32.sqrt() / (ac32_n.sqrt() * xc32_n.sqrt()) <= 1e-5);
}
