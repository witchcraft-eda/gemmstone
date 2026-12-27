//! Verification of Carson–Higham 3-precision GMRES-IR for `MixedLu` (`Fp32`/`Fp16`/`Bf16`) and
//! Higham–Pranesh Cholesky-GMRES-IR for `MixedCholesky` (`Fp32`/`Fp16`/`Bf16`) across `f64` and
//! `Complex<f64>`, conditioned matrices (`n = 64..256`), `Side::Lower`/`Side::Upper`, reusable
//! workspaces, and transparent `FP64` fallback on extreme conditioning (`kappa ~ 1e12`).

use gemmstone_dense::{
    Complex, Executor, Mat, MemBuffer, MemStack, MixedCholesky, MixedCholeskyMode,
    MixedCholeskyOptions, MixedCholeskyWorkspace, MixedFactorPrecision, MixedLu, MixedLuOptions,
    MixedLuWorkspace, MixedSolveMode, NumericError, Side, SolveError, VectorView, VectorViewMut,
    componentwise_backward_error,
};

/// Build a real Householder-rotated matrix `Q * diag(s_k) * Q^T` with exact condition number
/// `kappa` (symmetric positive definite; also well-suited for general nonsymmetric perturbation).
fn build_real_spd_conditioned(n: usize, kappa: f64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut v: Vec<f64> = (0..n)
        .map(|i| (((i * 11 + 5) % 19) as f64 - 9.0) * 0.25 + 0.1)
        .collect();
    let vnorm = v.iter().map(|x| x * x).sum::<f64>().sqrt();

    for x in &mut v {
        *x /= vnorm;
    }

    // Second Householder vector for richer mixing so Q is not rank-1 plus I.
    let mut w: Vec<f64> = (0..n)
        .map(|i| (((i * 17 + 7) % 23) as f64 - 11.0) * 0.2 - 0.05)
        .collect();
    let wnorm = w.iter().map(|x| x * x).sum::<f64>().sqrt();

    for x in &mut w {
        *x /= wnorm;
    }

    let mut q = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let h1_ij = (if i == j { 1.0 } else { 0.0 }) - 2.0 * v[i] * v[j];
            q[(i, j)] = h1_ij;
        }
    }

    // Apply second Householder reflection on the right: Q = H1 * H2.
    for i in 0..n {
        let mut dot = 0.0_f64;

        for j in 0..n {
            dot += q[(i, j)] * w[j];
        }

        for j in 0..n {
            q[(i, j)] -= 2.0 * dot * w[j];
        }
    }

    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0_f64;

            for k in 0..n {
                let s_k = kappa.powf(-(k as f64) / ((n - 1).max(1) as f64));
                sum += q[(i, k)] * s_k * q[(j, k)];
            }

            a[(i, j)] = sum;
            a[(j, i)] = sum;
        }
    }

    let x_true: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.125 * (((i * 7 + 1) % 13) as f64 - 6.0))
        .collect();
    let mut b = vec![0.0_f64; n];

    for i in 0..n {
        let mut s = 0.0_f64;

        for j in 0..n {
            s += a[(i, j)] * x_true[j];
        }

        b[i] = s;
    }

    (a, b, x_true)
}

/// Build a real nonsymmetric conditioned matrix `D_r * (Q1 * diag(s_k) * Q2^T) * D_c` with
/// geometric singular values spanning `[1/kappa, 1]` and optional row/column dynamic-range skew.
fn build_real_nonsym_conditioned(
    n: usize,
    kappa: f64,
    skew_decades: f64,
) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut u_vec: Vec<f64> = (0..n)
        .map(|i| (((i * 13 + 3) % 17) as f64 - 8.0) + 0.15)
        .collect();
    let unorm = u_vec.iter().map(|x| x * x).sum::<f64>().sqrt();

    for x in &mut u_vec {
        *x /= unorm;
    }

    let mut v_vec: Vec<f64> = (0..n)
        .map(|i| (((i * 7 + 9) % 19) as f64 - 9.0) - 0.1)
        .collect();
    let vnorm = v_vec.iter().map(|x| x * x).sum::<f64>().sqrt();

    for x in &mut v_vec {
        *x /= vnorm;
    }

    let dr: Vec<f64> = (0..n)
        .map(|i| {
            if skew_decades == 0.0 {
                1.0
            } else {
                10.0_f64.powf(-0.5 * skew_decades + skew_decades * ((i % 11) as f64 / 10.0))
            }
        })
        .collect();
    let dc: Vec<f64> = (0..n)
        .map(|j| {
            if skew_decades == 0.0 {
                1.0
            } else {
                10.0_f64.powf(-0.25 * skew_decades + 0.5 * skew_decades * ((j % 7) as f64 / 6.0))
            }
        })
        .collect();

    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0_f64;

            for k in 0..n {
                let s_k = kappa.powf(-(k as f64) / ((n - 1).max(1) as f64));
                let q1_ik = (if i == k { 1.0 } else { 0.0 }) - 2.0 * u_vec[i] * u_vec[k];
                let q2_jk = (if j == k { 1.0 } else { 0.0 }) - 2.0 * v_vec[j] * v_vec[k];
                sum += q1_ik * s_k * q2_jk;
            }

            a[(i, j)] = dr[i] * sum * dc[j];
        }
    }

    let x_true: Vec<f64> = (0..n)
        .map(|j| (0.8 + 0.1 * ((j % 9) as f64 - 4.0)) / dc[j])
        .collect();
    let mut b = vec![0.0_f64; n];

    for i in 0..n {
        let mut s = 0.0_f64;

        for j in 0..n {
            s += a[(i, j)] * x_true[j];
        }

        b[i] = s;
    }

    (a, b, x_true)
}

type ComplexSystem = (Mat<Complex<f64>>, Vec<Complex<f64>>, Vec<Complex<f64>>);

/// Build a complex Hermitian positive definite matrix `U * diag(s_k) * U^H` with exact condition
/// number `kappa` and optional symmetric diagonal scaling spanning `skew_decades` orders.
fn build_complex_hpd_conditioned(n: usize, kappa: f64, skew_decades: f64) -> ComplexSystem {
    let mut v: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            Complex::from_cartesian(
                (((i * 7 + 3) % 15) as f64 - 7.0) * 0.25 + 0.1,
                (((i * 11 + 5) % 13) as f64 - 6.0) * 0.25 - 0.05,
            )
        })
        .collect();
    let vnorm = v
        .iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt();

    for z in &mut v {
        z.re /= vnorm;
        z.im /= vnorm;
    }

    let d: Vec<f64> = (0..n)
        .map(|i| {
            if skew_decades == 0.0 {
                1.0
            } else {
                10.0_f64.powf(-0.5 * skew_decades + skew_decades * ((i % 9) as f64 / 8.0))
            }
        })
        .collect();

    let mut a = Mat::<Complex<f64>>::zeros(n, n);

    for i in 0..n {
        for j in 0..=i {
            let mut sum = Complex::from_cartesian(0.0, 0.0);

            for k in 0..n {
                let s_k = kappa.powf(-(k as f64) / ((n - 1).max(1) as f64));
                let u_ik = Complex::from_cartesian(if i == k { 1.0 } else { 0.0 }, 0.0)
                    - v[i] * v[k].conj() * Complex::from_cartesian(2.0, 0.0);
                let u_jk = Complex::from_cartesian(if j == k { 1.0 } else { 0.0 }, 0.0)
                    - v[j] * v[k].conj() * Complex::from_cartesian(2.0, 0.0);
                sum += u_ik * Complex::from_cartesian(s_k, 0.0) * u_jk.conj();
            }

            let scaled = sum * Complex::from_cartesian(d[i] * d[j], 0.0);

            if i == j {
                a[(i, i)] = Complex::from_cartesian(scaled.re, 0.0);
            } else {
                a[(i, j)] = scaled;
                a[(j, i)] = scaled.conj();
            }
        }
    }

    let x_true: Vec<Complex<f64>> = (0..n)
        .map(|j| {
            Complex::from_cartesian(
                (0.7 + 0.08 * ((j % 7) as f64 - 3.0)) / d[j],
                (-0.4 + 0.06 * ((j % 9) as f64 - 4.0)) / d[j],
            )
        })
        .collect();
    let mut b = vec![Complex::from_cartesian(0.0, 0.0); n];

    for i in 0..n {
        let mut s = Complex::from_cartesian(0.0, 0.0);

        for j in 0..n {
            s += a[(i, j)] * x_true[j];
        }

        b[i] = s;
    }

    (a, b, x_true)
}

#[test]
fn mixed_lu_real_fp32_fp16_bf16_gmres_ir_and_fp64_fallback() {
    // Well and moderately conditioned matrices: FP16 and BF16 MUST converge via low-precision IR
    // or GMRES-IR without falling back to FP64.
    let cases = [
        (MixedFactorPrecision::Fp16, 64usize, 1e2_f64, 8.0),
        (MixedFactorPrecision::Fp16, 128, 1e3, 8.0),
        (MixedFactorPrecision::Fp16, 256, 1e3, 6.0),
        (MixedFactorPrecision::Fp16, 128, 1e4, 0.0),
        (MixedFactorPrecision::Bf16, 64, 1e2, 8.0),
        (MixedFactorPrecision::Bf16, 128, 1e3, 8.0),
        (MixedFactorPrecision::Bf16, 256, 1e2, 6.0),
        (MixedFactorPrecision::Fp32, 128, 1e8, 0.0),
    ];

    for &(precision, n, kappa, skew) in &cases {
        let (a, b, _x_true) = build_real_nonsym_conditioned(n, kappa, skew);
        let opts = MixedLuOptions::default()
            .factor_precision(precision)
            .force_mixed(true);
        let mut x = vec![0.0_f64; n];
        let mut buf = MemBuffer::new(MixedLu::<f64>::scratch_req_with_options(
            n,
            opts,
            Executor::Seq,
        ));

        let rep = MixedLu::solve_equilibrated_with_options(
            a.view(),
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("MixedLu solve must succeed");

        let tol = 64.0 * (n as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(
            rep.converged,
            "precision={precision:?} n={n} kappa={kappa:e}"
        );
        assert!(
            omega <= tol,
            "precision={precision:?} n={n} kappa={kappa:e}: omega={omega:e} > tol={tol:e}"
        );

        match precision {
            MixedFactorPrecision::Fp16 => assert!(
                matches!(
                    rep.mode,
                    MixedSolveMode::Fp16IterativeRefinement | MixedSolveMode::Fp16FgmresIr
                ),
                "expected FP16 IR/GMRES-IR on n={n} kappa={kappa:e}, got {:?}",
                rep.mode
            ),
            MixedFactorPrecision::Bf16 => assert!(
                matches!(
                    rep.mode,
                    MixedSolveMode::Bf16IterativeRefinement | MixedSolveMode::Bf16FgmresIr
                ),
                "expected BF16 IR/GMRES-IR on n={n} kappa={kappa:e}, got {:?}",
                rep.mode
            ),
            MixedFactorPrecision::Fp32 => assert!(
                matches!(
                    rep.mode,
                    MixedSolveMode::Fp32IterativeRefinement | MixedSolveMode::Fp32FgmresIr
                ),
                "expected FP32 IR/GMRES-IR on n={n} kappa={kappa:e}, got {:?}",
                rep.mode
            ),
        }
    }

    // Extreme conditioning kappa = 1e12 must cleanly fall back to FP64 direct and certify O(n eps).
    for precision in [
        MixedFactorPrecision::Fp32,
        MixedFactorPrecision::Fp16,
        MixedFactorPrecision::Bf16,
    ] {
        let n = 64usize;
        let (a, b, _x_true) = build_real_nonsym_conditioned(n, 1e12, 0.0);
        let opts = MixedLuOptions::default()
            .factor_precision(precision)
            .force_mixed(true);
        let mut x = vec![0.0_f64; n];
        let mut buf = MemBuffer::new(MixedLu::<f64>::scratch_req_with_options(
            n,
            opts,
            Executor::Seq,
        ));

        let rep = MixedLu::solve_equilibrated_with_options(
            a.view(),
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("kappa=1e12 must cleanly fall back to FP64");

        let tol = 64.0 * (n as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(rep.converged);
        assert_eq!(rep.mode, MixedSolveMode::Fp64Direct);
        assert!(omega <= tol, "fallback omega={omega:e} > tol={tol:e}");
    }
}

#[test]
fn mixed_lu_complex_fp32_fp16_bf16_gmres_ir_and_workspace_reuse() {
    let n = 128usize;
    let mut ws = MixedLuWorkspace::<Complex<f64>>::new();

    for &(precision, kappa) in &[
        (MixedFactorPrecision::Fp16, 1e3_f64),
        (MixedFactorPrecision::Bf16, 5e2_f64),
        (MixedFactorPrecision::Fp32, 1e7_f64),
    ] {
        // Slightly perturb an HPD matrix into a general complex nonsymmetric matrix.
        let (mut a, _, x_true) = build_complex_hpd_conditioned(n, kappa, 4.0);

        for i in 0..n {
            let j = (i + 1) % n;
            let diag_re = a[(i, i)].re;
            a[(i, j)] += Complex::from_cartesian(0.0, 0.02 * diag_re);
        }

        let mut b = vec![Complex::from_cartesian(0.0, 0.0); n];

        for i in 0..n {
            let mut s = Complex::from_cartesian(0.0, 0.0);

            for j in 0..n {
                s += a[(i, j)] * x_true[j];
            }

            b[i] = s;
        }

        let opts = MixedLuOptions::default()
            .factor_precision(precision)
            .force_mixed(true);
        let mut buf = MemBuffer::new(MixedLu::<Complex<f64>>::scratch_req_with_options(
            n,
            opts,
            Executor::Seq,
        ));
        let factor = ws
            .factor_with_options(a.view(), opts, (Executor::Seq, MemStack::new(&mut buf)))
            .expect("complex MixedLu workspace factor must succeed");
        assert_eq!(factor.factor_precision(), precision);

        let mut x = vec![Complex::from_cartesian(0.0, 0.0); n];
        let rep = factor
            .solve_with_original(
                a.view(),
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                opts,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .expect("complex MixedLu solve must converge");

        let tol = 64.0 * (n as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(rep.converged);
        assert_ne!(rep.mode, MixedSolveMode::Fp64Direct);
        assert!(
            omega <= tol,
            "complex precision={precision:?}: omega={omega:e} > tol={tol:e}"
        );
    }
}

#[test]
fn mixed_cholesky_real_and_complex_fp32_fp16_bf16_gmres_ir_both_sides() {
    let real_cases = [
        (MixedFactorPrecision::Fp16, Side::Lower, 64usize, 1e2_f64),
        (MixedFactorPrecision::Fp16, Side::Upper, 128, 1e3),
        (MixedFactorPrecision::Fp16, Side::Lower, 256, 1e3),
        (MixedFactorPrecision::Fp16, Side::Lower, 128, 1e4),
        (MixedFactorPrecision::Bf16, Side::Lower, 64, 1e2),
        (MixedFactorPrecision::Bf16, Side::Upper, 128, 1e3),
        (MixedFactorPrecision::Bf16, Side::Lower, 256, 5e2),
        (MixedFactorPrecision::Fp32, Side::Lower, 128, 1e7),
    ];

    for &(precision, side, n, kappa) in &real_cases {
        let (a_full, b, _x_true) = build_real_spd_conditioned(n, kappa);

        // Poison the unused opposite triangle with NaN to verify MixedCholesky reads ONLY `side`.
        let mut a_tri = a_full.clone();

        for i in 0..n {
            for j in 0..n {
                let unused = match side {
                    Side::Lower => j > i,
                    Side::Upper => i > j,
                };

                if unused {
                    a_tri[(i, j)] = f64::NAN;
                }
            }
        }

        let opts = MixedCholeskyOptions::default()
            .factor_precision(precision)
            .force_mixed(true);
        let mut x = vec![0.0_f64; n];
        let mut buf = MemBuffer::new(MixedCholesky::<f64>::scratch_req_with_options(
            n,
            opts,
            Executor::Seq,
        ));

        let rep = MixedCholesky::solve_equilibrated_with_options(
            a_tri.view(),
            side,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("MixedCholesky real solve must succeed");

        let tol = 64.0 * (n as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a_full.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(rep.converged);
        assert!(
            omega <= tol,
            "real MixedCholesky precision={precision:?} side={side:?} n={n} kappa={kappa:e}: omega={omega:e} > tol={tol:e}"
        );

        match precision {
            MixedFactorPrecision::Fp16 => assert!(
                matches!(
                    rep.mode,
                    MixedCholeskyMode::Fp16IterativeRefinement | MixedCholeskyMode::Fp16FgmresIr
                ),
                "expected FP16 Cholesky IR/GMRES-IR on n={n} kappa={kappa:e}, got {:?}",
                rep.mode
            ),
            MixedFactorPrecision::Bf16 => assert!(
                matches!(
                    rep.mode,
                    MixedCholeskyMode::Bf16IterativeRefinement | MixedCholeskyMode::Bf16FgmresIr
                ),
                "expected BF16 Cholesky IR/GMRES-IR on n={n} kappa={kappa:e}, got {:?}",
                rep.mode
            ),
            MixedFactorPrecision::Fp32 => assert!(
                matches!(
                    rep.mode,
                    MixedCholeskyMode::Fp32IterativeRefinement | MixedCholeskyMode::Fp32FgmresIr
                ),
                "expected FP32 Cholesky IR/GMRES-IR on n={n} kappa={kappa:e}, got {:?}",
                rep.mode
            ),
        }
    }

    // Complex HPD with strong symmetric diagonal scaling + workspace reuse across Fp32/Fp16/Bf16.
    let mut ws = MixedCholeskyWorkspace::<Complex<f64>>::new();

    for &(precision, side, n, kappa, skew) in &[
        (
            MixedFactorPrecision::Fp16,
            Side::Lower,
            128usize,
            1e3_f64,
            10.0,
        ),
        (MixedFactorPrecision::Bf16, Side::Upper, 128, 5e2, 10.0),
        (MixedFactorPrecision::Fp32, Side::Lower, 128, 1e7, 10.0),
    ] {
        let (a_full, b, _x_true) = build_complex_hpd_conditioned(n, kappa, skew);
        let opts = MixedCholeskyOptions::default()
            .factor_precision(precision)
            .force_mixed(true);
        let mut buf = MemBuffer::new(MixedCholesky::<Complex<f64>>::scratch_req_with_options(
            n,
            opts,
            Executor::Seq,
        ));

        let factor = ws
            .factor_with_options(
                a_full.view(),
                side,
                opts,
                (Executor::Seq, MemStack::new(&mut buf)),
            )
            .expect("complex MixedCholesky workspace factor must succeed");
        assert_eq!(factor.factor_precision(), precision);
        assert_eq!(factor.side(), side);

        let mut x = vec![Complex::from_cartesian(0.0, 0.0); n];
        let rep = factor
            .solve_with_original(
                a_full.view(),
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                opts,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .expect("complex MixedCholesky solve must converge");

        let tol = 64.0 * (n as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a_full.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(rep.converged);
        assert_ne!(rep.mode, MixedCholeskyMode::Fp64Direct);
        assert!(
            omega <= tol,
            "complex MixedCholesky precision={precision:?}: omega={omega:e} > tol={tol:e}"
        );
    }
}

#[test]
fn mixed_cholesky_fallback_on_extreme_kappa_and_rejects_indefinite() {
    // Extreme kappa = 1e12 HPD falls back transparently to FP64 Cholesky and certifies O(n eps).
    let n = 64usize;
    let (a, b, _x_true) = build_real_spd_conditioned(n, 1e12);

    for precision in [
        MixedFactorPrecision::Fp32,
        MixedFactorPrecision::Fp16,
        MixedFactorPrecision::Bf16,
    ] {
        let opts = MixedCholeskyOptions::default()
            .factor_precision(precision)
            .force_mixed(true);
        let mut x = vec![0.0_f64; n];
        let mut buf = MemBuffer::new(MixedCholesky::<f64>::scratch_req_with_options(
            n,
            opts,
            Executor::Seq,
        ));

        let rep = MixedCholesky::solve_equilibrated_with_options(
            a.view(),
            Side::Lower,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("kappa=1e12 HPD must succeed via FP64 fallback");

        let tol = 64.0 * (n as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(rep.converged);
        assert_eq!(rep.mode, MixedCholeskyMode::Fp64Direct);
        assert!(omega <= tol, "fallback omega={omega:e} > tol={tol:e}");
    }

    // Indefinite matrix must be rejected with NotPositiveDefinite (never silently shifted into a
    // bogus solve).
    let indef = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 2.0, 2.0, 1.0]).unwrap();
    let mut x = [0.0_f64; 2];
    let opts = MixedCholeskyOptions::default()
        .factor_precision(MixedFactorPrecision::Bf16)
        .force_mixed(true);
    let mut buf = MemBuffer::new(MixedCholesky::<f64>::scratch_req_with_options(
        2,
        opts,
        Executor::Seq,
    ));

    let err = MixedCholesky::solve_equilibrated_with_options(
        indef.view(),
        Side::Lower,
        VectorView::from_slice(&[1.0, 1.0]),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect_err("indefinite matrix must fail");

    assert!(
        matches!(
            err,
            SolveError::Numeric(NumericError::NotPositiveDefinite { .. })
        ),
        "expected NotPositiveDefinite, got {err:?}"
    );
}

#[test]
fn mixed_cholesky_diagonal_shift_and_edge_sizes() {
    // Near-singular in BF16 (kappa = 2e3 -> lambda_min = 5e-4 < u_bf16 = 3.9e-3) triggers
    // Higham–Pranesh positive diagonal shift mu > 0 while GMRES-IR still converges in BF16.
    let n = 64usize;
    let (a, b, _x_true) = build_real_spd_conditioned(n, 2e3);
    let opts = MixedCholeskyOptions::default()
        .factor_precision(MixedFactorPrecision::Bf16)
        .max_fgmres_steps(32)
        .force_mixed(true);
    let mut x = vec![0.0_f64; n];
    let mut buf = MemBuffer::new(MixedCholesky::<f64>::scratch_req_with_options(
        n,
        opts,
        Executor::Seq,
    ));

    let rep = MixedCholesky::solve_equilibrated_with_options(
        a.view(),
        Side::Lower,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("shifted BF16 Cholesky-GMRES-IR must succeed");

    let tol = 64.0 * (n as f64) * f64::EPSILON;
    let omega = componentwise_backward_error(
        a.view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x),
    )
    .unwrap();

    assert!(rep.converged);
    assert!(omega <= tol, "omega={omega:e} > tol={tol:e}");
    assert!(
        matches!(
            rep.mode,
            MixedCholeskyMode::Bf16IterativeRefinement | MixedCholeskyMode::Bf16FgmresIr
        ),
        "expected BF16 Cholesky-GMRES-IR convergence, got {:?}",
        rep.mode
    );

    // Convenience constructor `MixedCholesky::new` + 0x0 and 1x1 edge sizes.
    let a1 = Mat::from_row_major_vec(1, 1, vec![4.0_f64]).unwrap();
    let mc1 = MixedCholesky::new(a1.view(), Side::Upper).unwrap();
    assert_eq!(mc1.nrows(), 1);
    assert_eq!(mc1.side(), Side::Upper);
    assert_eq!(mc1.diagonal_shift(), 0.0);

    let mut x1 = [0.0_f64; 1];
    let mut buf1 = MemBuffer::new(MixedCholesky::<f64>::scratch_req(1, Executor::Seq));
    let rep1 = mc1
        .solve_with_original(
            a1.view(),
            VectorView::from_slice(&[10.0]),
            VectorViewMut::from_slice(&mut x1),
            MixedCholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut buf1),
        )
        .unwrap();
    assert!(rep1.converged);
    assert!((x1[0] - 2.5).abs() < 1e-15);

    let a0 = Mat::<f64>::zeros(0, 0);
    let mc0 = MixedCholesky::new(a0.view(), Side::Lower).unwrap();
    assert_eq!(mc0.nrows(), 0);
    let mut x0: [f64; 0] = [];
    let mut buf0 = MemBuffer::new(MixedCholesky::<f64>::scratch_req(0, Executor::Seq));
    let rep0 = mc0
        .solve_with_original(
            a0.view(),
            VectorView::from_slice(&[]),
            VectorViewMut::from_slice(&mut x0),
            MixedCholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut buf0),
        )
        .unwrap();
    assert!(rep0.converged);
}

#[test]
fn mixed_lu_full_width_schur_large_real_and_complex() {
    // Real n = 320 (trailing Schur width rem = 256 > old 128 tile) exercising direct full-width
    // `gemm_lowprec_to_f32(..., Accum::Add)` and BLAS-2 `gemv` inner Arnoldi in FP16 and BF16.
    let n_real = 320usize;
    let mut a_real = Mat::<f64>::zeros(n_real, n_real);

    for j in 0..n_real {
        let mut col_sum = 0.0_f64;

        for i in 0..n_real {
            if i == j {
                continue;
            }

            let sgn = if ((i * 17 + j * 13) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            let v = sgn * 0.15 / (1.0 + i.abs_diff(j) as f64);
            a_real[(i, j)] = v;
            col_sum += v.abs();
        }

        let scale = 1.0 + 40.0 * (j as f64 / (n_real - 1) as f64);
        a_real[(j, j)] = (col_sum + 0.35) * scale;
    }

    let x_true_real: Vec<f64> = (0..n_real)
        .map(|i| 1.0 + 0.1 * ((i % 11) as f64 - 5.0))
        .collect();
    let mut b_real = vec![0.0_f64; n_real];

    for i in 0..n_real {
        let mut s = 0.0_f64;

        for j in 0..n_real {
            s += a_real[(i, j)] * x_true_real[j];
        }

        b_real[i] = s;
    }

    for precision in [MixedFactorPrecision::Fp16, MixedFactorPrecision::Bf16] {
        let opts = MixedLuOptions::default()
            .factor_precision(precision)
            .max_ir_steps(0)
            .force_mixed(true);
        let mut x = vec![0.0_f64; n_real];
        let mut buf = MemBuffer::new(MixedLu::<f64>::scratch_req_with_options(
            n_real,
            opts,
            Executor::Seq,
        ));

        let rep = MixedLu::solve_equilibrated_with_options(
            a_real.view(),
            VectorView::from_slice(&b_real),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("large real MixedLu lowprec solve must succeed");

        let tol = 64.0 * (n_real as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a_real.view(),
            VectorView::from_slice(&b_real),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(rep.converged);
        assert!(rep.fgmres_iterations > 0);
        assert_ne!(rep.mode, MixedSolveMode::Fp64Direct);
        assert!(
            omega <= tol,
            "real n={n_real} {precision:?}: omega={omega:e} > tol={tol:e}"
        );
    }

    // Complex n = 288 (trailing Schur width rem = 224 > old 128 tile) exercising 256-wide
    // column-major complex Schur updates and BLAS-2 `gemv` inner Arnoldi.
    let n_cplx = 288usize;
    let mut a_cplx = Mat::<Complex<f64>>::zeros(n_cplx, n_cplx);

    for j in 0..n_cplx {
        let mut col_sum = 0.0_f64;

        for i in 0..n_cplx {
            if i == j {
                continue;
            }

            let re = if ((i ^ j) & 1) == 0 { 0.12 } else { -0.12 } / (1.0 + i.abs_diff(j) as f64);
            let im = if ((i + j) & 2) == 0 { 0.09 } else { -0.09 } / (1.0 + i.abs_diff(j) as f64);
            a_cplx[(i, j)] = Complex::from_cartesian(re, im);
            col_sum += re.hypot(im);
        }

        let scale = 1.0 + 25.0 * (j as f64 / (n_cplx - 1) as f64);
        a_cplx[(j, j)] = Complex::from_cartesian((col_sum + 0.4) * scale, 0.25 * scale);
    }

    let x_true_cplx: Vec<Complex<f64>> = (0..n_cplx)
        .map(|i| {
            Complex::from_cartesian(
                0.8 + 0.05 * ((i % 9) as f64 - 4.0),
                -0.3 + 0.04 * ((i % 7) as f64 - 3.0),
            )
        })
        .collect();
    let mut b_cplx = vec![Complex::from_cartesian(0.0, 0.0); n_cplx];

    for i in 0..n_cplx {
        let mut s = Complex::from_cartesian(0.0, 0.0);

        for j in 0..n_cplx {
            s += a_cplx[(i, j)] * x_true_cplx[j];
        }

        b_cplx[i] = s;
    }

    for precision in [MixedFactorPrecision::Fp16, MixedFactorPrecision::Bf16] {
        let opts = MixedLuOptions::default()
            .factor_precision(precision)
            .max_ir_steps(0)
            .force_mixed(true);
        let mut x = vec![Complex::from_cartesian(0.0, 0.0); n_cplx];
        let mut buf = MemBuffer::new(MixedLu::<Complex<f64>>::scratch_req_with_options(
            n_cplx,
            opts,
            Executor::Seq,
        ));

        let rep = MixedLu::solve_equilibrated_with_options(
            a_cplx.view(),
            VectorView::from_slice(&b_cplx),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("large complex MixedLu lowprec solve must succeed");

        let tol = 64.0 * (n_cplx as f64) * f64::EPSILON;
        let omega = componentwise_backward_error(
            a_cplx.view(),
            VectorView::from_slice(&b_cplx),
            VectorView::from_slice(&x),
        )
        .unwrap();

        assert!(rep.converged);
        assert!(rep.fgmres_iterations > 0);
        assert_ne!(rep.mode, MixedSolveMode::Fp64Direct);
        assert!(
            omega <= tol,
            "complex n={n_cplx} {precision:?}: omega={omega:e} > tol={tol:e}"
        );
    }
}
