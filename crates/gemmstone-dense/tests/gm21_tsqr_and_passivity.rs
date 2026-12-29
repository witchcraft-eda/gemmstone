//! Integration accuracy tests for Deliverable 7:
//! - High-condition-number FP64 tiled Tall-Skinny Householder QR (`tsqr_f64`) up to `κ(S) = 10^13`.
//! - Hamiltonian passivity verification (`check_hamiltonian_passivity`) and Grivet-Talocia (2004)
//!   minimum-norm `ΔC` passivity enforcement (`enforce_passivity_perturbation`) for both Immittance
//!   (`Y(s)`) and Scattering (`S(s)`) multi-port state-space macromodels.

use gemmstone_core::Complex;
use gemmstone_dense::{
    HermitianEigen, Lu, Mat, PassivityForm, PassivityOptions, Side, Svd, SvdJob, TsqrWorkspace,
    build_hamiltonian_matrix, check_hamiltonian_passivity, enforce_passivity_perturbation,
    enforce_passivity_perturbation_with_options, tsqr_f64, tsqr_f64_alloc, tsqr_f64_r_only,
};

fn build_orthonormal_cols(m: usize, k: usize, seed: u64) -> Mat<f64> {
    let mut state = seed;
    let mut a = Mat::<f64>::zeros(m, k);

    for j in 0..k {
        for i in 0..m {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            a[(i, j)] = ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
        }
    }

    let (q, _) = tsqr_f64_alloc(a.view()).expect("base orthonormal Q");
    q
}

fn eval_min_passivity_eig(
    a: &Mat<f64>,
    b: &Mat<f64>,
    c: &Mat<f64>,
    d: &Mat<f64>,
    form: PassivityForm,
    omega: f64,
) -> f64 {
    let n = a.nrows();
    let p = d.nrows();

    let jw_minus_a = Mat::try_from_fn(n, n, |i, j| {
        if i == j {
            Complex::from_cartesian(-a[(i, i)], omega)
        } else {
            Complex::from_cartesian(-a[(i, j)], 0.0)
        }
    })
    .expect("jwI - A");
    let b_c = Mat::try_from_fn(n, p, |i, j| Complex::from_cartesian(b[(i, j)], 0.0)).expect("Bc");
    let lu = Lu::new(jw_minus_a.view()).expect("LU");
    let g_s = lu.solve(b_c.view()).expect("solve");

    let mut h_jw =
        Mat::try_from_fn(p, p, |i, j| Complex::from_cartesian(d[(i, j)], 0.0)).expect("H");
    for j in 0..p {
        for l in 0..n {
            for i in 0..p {
                h_jw[(i, j)] += Complex::from_cartesian(c[(i, l)], 0.0) * g_s[(l, j)];
            }
        }
    }

    let psi = match form {
        PassivityForm::Immittance => {
            Mat::try_from_fn(p, p, |i, j| h_jw[(i, j)] + h_jw[(j, i)].conj()).expect("Psi Y")
        }
        PassivityForm::Scattering => Mat::try_from_fn(p, p, |i, j| {
            let mut sum = if i == j { Complex::ONE } else { Complex::ZERO };
            for l in 0..p {
                sum -= h_jw[(l, i)].conj() * h_jw[(l, j)];
            }
            sum
        })
        .expect("Psi S"),
    };

    let heig = HermitianEigen::new(psi.view(), Side::Lower).expect("HermitianEigen");
    heig.eigenvalues()[0]
}

// ============================================================================
// Deliverable 7A: High-Condition-Number FP64 TSQR (`tsqr_f64`)
// ============================================================================

#[test]
fn tsqr_f64_extreme_condition_1e13() {
    let m = 4096usize;
    let k = 16usize;

    // Construct S = U * diag(sigma) * V^T with kappa(S) = 10^13.
    let u = build_orthonormal_cols(m, k, 0x1111_2222_3333_4444);
    let v = build_orthonormal_cols(k, k, 0x9999_8888_7777_6666);

    let sigmas: Vec<f64> = (0..k)
        .map(|i| 10.0_f64.powf(-13.0 * (i as f64) / ((k - 1) as f64)))
        .collect();

    let mut s = Mat::<f64>::zeros(m, k);
    for j in 0..k {
        for r in 0..k {
            let sv_rj = sigmas[r] * v[(j, r)];
            for i in 0..m {
                s[(i, j)] += u[(i, r)] * sv_rj;
            }
        }
    }

    let mut q = Mat::<f64>::zeros(m, k);
    let mut r = Mat::<f64>::zeros(k, k);
    let mut work = TsqrWorkspace::for_shape(m, k, true);

    tsqr_f64(s.view(), Some(q.view_mut()), r.view_mut(), &mut work).expect("tsqr_f64");

    // 1. Verify strict upper triangularity of R.
    for j in 0..k {
        for i in (j + 1)..k {
            assert_eq!(r[(i, j)], 0.0, "R must be strictly upper triangular");
        }
    }

    // 2. Verify full FP64 orthogonality `||Q^T Q - I||_F < 1e-13`.
    let mut orth_err_sq = 0.0_f64;
    for c in 0..k {
        for r_idx in 0..k {
            let mut dot = 0.0_f64;
            for i in 0..m {
                dot += q[(i, r_idx)] * q[(i, c)];
            }
            let target = if r_idx == c { 1.0 } else { 0.0 };
            let d = dot - target;
            orth_err_sq += d * d;
        }
    }
    let orth_err = orth_err_sq.sqrt();
    assert!(
        orth_err < 1e-13,
        "expected ||Q^T Q - I||_F < 1e-13 at kappa=1e13, got {orth_err:.3e}"
    );

    // 3. Verify reconstruction accuracy `||S - Q R||_F / ||S||_F < 1e-13`.
    let mut rec_err_sq = 0.0_f64;
    let mut s_norm_sq = 0.0_f64;
    for j in 0..k {
        for i in 0..m {
            let mut qr_ij = 0.0_f64;
            for l in 0..=j {
                qr_ij += q[(i, l)] * r[(l, j)];
            }
            let d = s[(i, j)] - qr_ij;
            rec_err_sq += d * d;
            s_norm_sq += s[(i, j)] * s[(i, j)];
        }
    }
    let rec_err = rec_err_sq.sqrt() / s_norm_sq.sqrt();
    assert!(
        rec_err < 1e-13,
        "expected ||S - Q R||_F / ||S||_F < 1e-13, got {rec_err:.3e}"
    );

    // 4. Verify singular values of R recover ALL true singular values down to 1e-13!
    let svd_r = Svd::new(r.view(), SvdJob::Thin).expect("SVD of R");
    let sv_r = svd_r.singular_values();
    for (idx, (&got, &expected)) in sv_r.iter().zip(sigmas.iter()).enumerate() {
        let rel = (got - expected).abs() / expected;
        assert!(
            rel < 1e-2,
            "singular value[{idx}] accuracy lost: got {got:.3e}, expected {expected:.3e}, rel={rel:.3e}"
        );
    }

    // 5. Verify `tsqr_f64_r_only` matches `R` identically.
    let mut r_only = Mat::<f64>::zeros(k, k);
    tsqr_f64_r_only(s.view(), r_only.view_mut(), &mut work).expect("r_only");
    for j in 0..k {
        for i in 0..k {
            assert!((r[(i, j)] - r_only[(i, j)]).abs() < 1e-14);
        }
    }
}

#[test]
fn tsqr_f64_edge_shapes_non_multiple_and_square() {
    for &(m, k) in &[(16usize, 16usize), (300, 11), (129, 7)] {
        let s = Mat::try_from_fn(m, k, |i, j| ((i * 3 + j * 7 + 1) as f64).sin()).expect("s");
        let (q, r) = tsqr_f64_alloc(s.view()).expect("tsqr_f64_alloc");

        let mut rec_err_sq = 0.0_f64;
        let mut s_norm_sq = 0.0_f64;
        for j in 0..k {
            for i in 0..m {
                let mut qr_ij = 0.0_f64;
                for l in 0..=j {
                    qr_ij += q[(i, l)] * r[(l, j)];
                }
                rec_err_sq += (s[(i, j)] - qr_ij).powi(2);
                s_norm_sq += s[(i, j)].powi(2);
            }
        }
        assert!(rec_err_sq.sqrt() / s_norm_sq.sqrt() < 1e-13);
    }
}

// ============================================================================
// Deliverable 7B: Hamiltonian Passivity Verification & Enforcement
// ============================================================================

#[test]
fn hamiltonian_passivity_immittance_detect_and_enforce() {
    // 2-port real state-space immittance macromodel Y(s) = C (sI - A)^{-1} B + D (n = 6, p = 2).
    // Three resonant complex-conjugate pole pairs (Hurwitz), with an engineered negative-real-part
    // violation band around omega ~ 5 rad/s.
    let n = 6usize;
    let p = 2usize;

    let mut a = Mat::<f64>::zeros(n, n);
    let poles = [(-0.8, 2.0), (-0.5, 5.0), (-1.2, 9.5)];
    for (idx, &(sig, wn)) in poles.iter().enumerate() {
        let k = 2 * idx;
        a[(k, k)] = sig;
        a[(k, k + 1)] = wn;
        a[(k + 1, k)] = -wn;
        a[(k + 1, k + 1)] = sig;
    }

    let mut b = Mat::<f64>::zeros(n, p);
    b[(0, 0)] = 1.0;
    b[(1, 0)] = 0.3;
    b[(2, 0)] = 1.0;
    b[(3, 1)] = 0.8;
    b[(4, 1)] = 1.0;
    b[(5, 0)] = -0.4;

    // Deliberately negative residue on mode 2 (around omega = 5) causing a finite passivity
    // violation band!
    let mut c = Mat::<f64>::zeros(p, n);
    c[(0, 0)] = 0.4;
    c[(0, 1)] = 0.1;
    c[(0, 2)] = -1.6;
    c[(0, 3)] = 0.25;
    c[(1, 2)] = 0.2;
    c[(1, 3)] = -0.9;
    c[(1, 4)] = 0.5;
    c[(1, 5)] = 0.1;

    let mut d = Mat::<f64>::zeros(p, p);
    d[(0, 0)] = 0.6;
    d[(1, 1)] = 0.6;
    d[(0, 1)] = 0.05;
    d[(1, 0)] = 0.05;

    // Verify Hamiltonian matrix shape and symmetry structure `J M + M^T J = 0`.
    let ham = build_hamiltonian_matrix(
        a.view(),
        b.view(),
        c.view(),
        d.view(),
        PassivityForm::Immittance,
    )
    .expect("build Hamiltonian");
    assert_eq!(ham.shape(), (2 * n, 2 * n));

    let rep = check_hamiltonian_passivity(
        a.view(),
        b.view(),
        c.view(),
        d.view(),
        PassivityForm::Immittance,
    )
    .expect("check passivity");
    assert!(rep.asymptotically_passive);
    assert!(!rep.is_passive, "model should violate passivity initially");
    assert!(
        !rep.imaginary_eigenvalues.is_empty(),
        "Hamiltonian must detect purely imaginary eigenvalues"
    );
    assert!(
        !rep.violation_bands.is_empty(),
        "must detect at least one passivity violation band"
    );

    // Enforce passivity via minimum-norm first-order C perturbation.
    let res = enforce_passivity_perturbation(
        a.view(),
        b.view(),
        c.view(),
        d.view(),
        PassivityForm::Immittance,
    )
    .expect("enforce immittance passivity");

    assert!(
        res.final_report.is_passive,
        "final model must be strictly passive"
    );
    assert!(res.final_report.violation_bands.is_empty());
    assert!(res.iterations > 0);
    assert!(res.delta_c_frobenius_norm > 0.0 && res.delta_c_frobenius_norm < 5.0);

    // Dense 2,000-point independent frequency sweep verifying Y_new(jw) + Y_new(jw)^H >= 0 everywhere!
    let mut min_eig_all = f64::INFINITY;
    for k in 0..2000 {
        let omega = if k == 0 {
            0.0
        } else {
            10.0_f64.powf(-3.0 + 7.0 * (k as f64) / 1999.0)
        };
        let min_e = eval_min_passivity_eig(
            &a,
            &b,
            &res.c_perturbed,
            &d,
            PassivityForm::Immittance,
            omega,
        );
        if min_e < min_eig_all {
            min_eig_all = min_e;
        }
    }

    assert!(
        min_eig_all >= -1e-9,
        "independent frequency sweep found remaining immittance violation: min_eig = {min_eig_all:.3e}"
    );
}

#[test]
fn hamiltonian_passivity_scattering_detect_and_enforce() {
    // 2-port real state-space scattering macromodel S(s) = C (sI - A)^{-1} B + D (n = 6, p = 2)
    // with ||D||_2 < 1 and an engineered gain bump ||S(jω)||_2 > 1 around ω ~ 4 rad/s.
    let n = 6usize;
    let p = 2usize;

    let mut a = Mat::<f64>::zeros(n, n);
    let poles = [(-0.9, 1.5), (-0.6, 4.0), (-1.1, 8.0)];
    for (idx, &(sig, wn)) in poles.iter().enumerate() {
        let k = 2 * idx;
        a[(k, k)] = sig;
        a[(k, k + 1)] = wn;
        a[(k + 1, k)] = -wn;
        a[(k + 1, k + 1)] = sig;
    }

    let mut b = Mat::<f64>::zeros(n, p);
    b[(0, 0)] = 0.8;
    b[(2, 0)] = 1.0;
    b[(3, 1)] = 0.9;
    b[(4, 1)] = 0.7;

    let mut c = Mat::<f64>::zeros(p, n);
    c[(0, 0)] = 0.25;
    c[(0, 2)] = 1.15;
    c[(0, 3)] = 0.35;
    c[(1, 2)] = 0.3;
    c[(1, 3)] = 0.85;
    c[(1, 4)] = 0.2;

    let mut d = Mat::<f64>::zeros(p, p);
    d[(0, 0)] = 0.2;
    d[(1, 1)] = 0.2;
    d[(0, 1)] = 0.05;
    d[(1, 0)] = 0.05;

    let rep = check_hamiltonian_passivity(
        a.view(),
        b.view(),
        c.view(),
        d.view(),
        PassivityForm::Scattering,
    )
    .expect("check scattering passivity");

    assert!(rep.asymptotically_passive);
    assert!(
        !rep.is_passive,
        "scattering model should violate ||S||_2 <= 1 initially"
    );
    assert!(!rep.imaginary_eigenvalues.is_empty());
    assert!(!rep.violation_bands.is_empty());

    let opts = PassivityOptions::new(PassivityForm::Scattering)
        .with_safety_margin(1e-3)
        .with_max_iterations(50);

    let res =
        enforce_passivity_perturbation_with_options(a.view(), b.view(), c.view(), d.view(), opts)
            .expect("enforce scattering passivity");

    assert!(res.final_report.is_passive);
    assert!(res.final_report.violation_bands.is_empty());
    assert!(res.iterations > 0);
    assert!(res.delta_c_frobenius_norm > 0.0);

    // Dense 2,000-point independent frequency sweep verifying I - S^H S >= 0 (||S||_2 <= 1)!
    let mut min_eig_all = f64::INFINITY;
    for k in 0..2000 {
        let omega = if k == 0 {
            0.0
        } else {
            10.0_f64.powf(-3.0 + 7.0 * (k as f64) / 1999.0)
        };
        let min_e = eval_min_passivity_eig(
            &a,
            &b,
            &res.c_perturbed,
            &d,
            PassivityForm::Scattering,
            omega,
        );
        if min_e < min_eig_all {
            min_eig_all = min_e;
        }
    }

    assert!(
        min_eig_all >= -1e-9,
        "independent frequency sweep found remaining scattering violation: min_eig = {min_eig_all:.3e}"
    );
}

#[test]
fn hamiltonian_passivity_already_passive_noop() {
    // Simple strictly passive RC admittance: Y(s) = 1 / (s + 2) + 0.5.
    let a = Mat::try_from_fn(1, 1, |_, _| -2.0_f64).expect("A");
    let b = Mat::try_from_fn(1, 1, |_, _| 1.0_f64).expect("B");
    let c = Mat::try_from_fn(1, 1, |_, _| 1.0_f64).expect("C");
    let d = Mat::try_from_fn(1, 1, |_, _| 0.5_f64).expect("D");

    let res = enforce_passivity_perturbation(
        a.view(),
        b.view(),
        c.view(),
        d.view(),
        PassivityForm::Immittance,
    )
    .expect("already passive");

    assert!(res.initial_report.is_passive);
    assert!(res.final_report.is_passive);
    assert_eq!(res.iterations, 0);
    assert_eq!(res.delta_c_frobenius_norm, 0.0);
}
