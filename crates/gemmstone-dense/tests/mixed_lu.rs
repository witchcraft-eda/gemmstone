//! Verification of Ruiz-equilibrated `FP32`-inner / `FP64`-outer `MixedLu<f64>` and
//! `MixedLu<Complex<f64>>` under extreme MNA row/column dynamic-range skew,
//! high condition number `FGMRES-IR` escalation (`kappa ~ 1e8`), automatic `FP64` fallback,
//! and near-underflow / extreme-skew numerical edge cases.

use gemmstone_dense::{
    Complex, Executor, Mat, MemBuffer, MemStack, MixedLu, MixedLuOptions, MixedSolveMode,
    SolveError, VectorView, VectorViewMut, componentwise_backward_error,
};

fn build_extreme_mna_real(n: usize) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    // 14 orders of magnitude dynamic range: GMIN (1e-12) next to C/dt (1e2).
    let mut a = Mat::<f64>::zeros(n, n);
    let mut dr = vec![1.0_f64; n];
    let mut dc = vec![1.0_f64; n];
    for i in 0..n {
        let er = -12.0 + 14.0 * ((i % 15) as f64 / 14.0);
        let ec = -4.0 + 6.0 * ((i % 7) as f64 / 6.0);
        dr[i] = 10.0_f64.powf(er);
        dc[i] = 10.0_f64.powf(ec);
    }
    for i in 0..n {
        let mut rsum = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let sgn = if ((i * 19 + j * 13) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            let v = sgn * 0.2 / (1.0 + i.abs_diff(j) as f64 * 0.6);
            rsum += v.abs();
            a[(i, j)] = dr[i] * v * dc[j];
        }
        a[(i, i)] = dr[i] * (rsum + 2.5) * dc[i];
    }
    let x_true: Vec<f64> = (0..n)
        .map(|j| (0.75 + 0.1 * ((j % 11) as f64 - 5.0)) / dc[j])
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

#[test]
fn mixed_lu_real_extreme_mna_1e12_to_1e2_skew_reaches_fp64_machine_precision() {
    let n = 128;
    let (a, b, x_true) = build_extreme_mna_real(n);
    let mut x = vec![0.0_f64; n];
    let mut buf = MemBuffer::new(MixedLu::<f64>::scratch_req(n, Executor::Seq));
    let opts = MixedLuOptions {
        force_mixed: true,
        ..MixedLuOptions::default()
    };
    let rep = MixedLu::solve_equilibrated_with_options(
        a.view(),
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("MixedLu real solve should succeed");

    assert!(rep.converged);
    assert_ne!(
        rep.mode,
        MixedSolveMode::Fp64Direct,
        "well-equilibrated 1e-12..1e2 MNA matrix should converge via FP32 IR / GMRES-IR"
    );
    let omega = componentwise_backward_error(
        a.view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x),
    )
    .unwrap();
    assert!(omega < 1e-13, "backward error {omega:e} exceeds 1e-13");
    let max_rel = x
        .iter()
        .zip(&x_true)
        .map(|(xi, xt)| (xi - xt).abs() / xt.abs().max(1e-30))
        .fold(0.0_f64, f64::max);
    assert!(max_rel < 1e-12, "solution error {max_rel:e} exceeds 1e-12");
}

#[test]
fn mixed_lu_complex_extreme_skew_reaches_fp64_machine_precision() {
    let n = 96;
    let mut a = Mat::<Complex<f64>>::zeros(n, n);
    let mut dr = vec![1.0_f64; n];
    let mut dc = vec![1.0_f64; n];
    for i in 0..n {
        dr[i] = 10.0_f64.powf(-12.0 + 14.0 * ((i % 13) as f64 / 12.0));
        dc[i] = 10.0_f64.powf(-3.0 + 5.0 * ((i % 7) as f64 / 6.0));
    }
    for i in 0..n {
        let mut rsum = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let re =
                if ((i ^ j) & 1) == 0 { 0.15 } else { -0.15 } / (1.0 + i.abs_diff(j) as f64 * 0.5);
            let im =
                if ((i + j) & 2) == 0 { 0.12 } else { -0.12 } / (1.0 + i.abs_diff(j) as f64 * 0.5);
            rsum += re.hypot(im);
            a[(i, j)] = Complex::from_cartesian(dr[i] * re * dc[j], dr[i] * im * dc[j]);
        }
        a[(i, i)] = Complex::from_cartesian(
            dr[i] * (rsum + 2.4) * dc[i],
            dr[i] * 0.3 * (rsum + 2.4) * dc[i],
        );
    }
    let x_true: Vec<Complex<f64>> = (0..n)
        .map(|j| {
            Complex::from_cartesian(
                (0.5 + 0.04 * (j % 9) as f64) / dc[j],
                (-0.3 + 0.05 * (j % 7) as f64) / dc[j],
            )
        })
        .collect();
    let mut b = vec![Complex::from_cartesian(0.0, 0.0); n];
    for i in 0..n {
        let mut acc = Complex::from_cartesian(0.0, 0.0);
        for j in 0..n {
            acc += a[(i, j)] * x_true[j];
        }
        b[i] = acc;
    }

    let mut x = vec![Complex::from_cartesian(0.0, 0.0); n];
    let mut buf = MemBuffer::new(MixedLu::<Complex<f64>>::scratch_req(n, Executor::Seq));
    let opts = MixedLuOptions {
        force_mixed: true,
        ..MixedLuOptions::default()
    };
    let rep = MixedLu::solve_equilibrated_with_options(
        a.view(),
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("MixedLu complex solve should succeed");

    assert!(rep.converged);
    assert_ne!(rep.mode, MixedSolveMode::Fp64Direct);
    let omega = componentwise_backward_error(
        a.view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x),
    )
    .unwrap();
    assert!(
        omega < 1e-13,
        "complex backward error {omega:e} exceeds 1e-13"
    );
}

#[test]
fn mixed_lu_gmres_ir_and_fp64_fallback_handle_ill_conditioned_matrices() {
    for &(kappa, expect_fallback) in &[(1e8_f64, false), (1e12_f64, true)] {
        let n = 48usize;
        let mut v: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 13) as f64 - 6.0).collect();
        let vnorm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= vnorm;
        }
        let mut q = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                q[(i, j)] = (if i == j { 1.0 } else { 0.0 }) - 2.0 * v[i] * v[j];
            }
        }
        let mut a = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0_f64;
                for k in 0..n {
                    let s_k = kappa.powf(-(k as f64) / ((n - 1) as f64));
                    sum += q[(i, k)] * s_k * q[(j, k)];
                }
                a[(i, j)] = sum;
            }
        }
        let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.05 * (i as f64)).collect();
        let mut b = vec![0.0_f64; n];
        for i in 0..n {
            let mut s = 0.0_f64;
            for j in 0..n {
                s += a[(i, j)] * x_true[j];
            }
            b[i] = s;
        }

        let mut x = vec![0.0_f64; n];
        let mut buf = MemBuffer::new(MixedLu::<f64>::scratch_req(n, Executor::Seq));
        let opts = MixedLuOptions {
            force_mixed: true,
            ..MixedLuOptions::default()
        };
        let rep = MixedLu::solve_equilibrated_with_options(
            a.view(),
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("ill-conditioned MixedLu must converge via GMRES-IR or FP64 fallback");

        assert!(rep.converged);
        let omega = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();
        assert!(
            omega <= 64.0 * (n as f64) * f64::EPSILON,
            "kappa={kappa:e}: backward error {omega:e} exceeded FP64 bound (mode={:?})",
            rep.mode
        );
        if expect_fallback {
            assert_eq!(rep.mode, MixedSolveMode::Fp64Direct);
        }
    }
}

#[test]
fn mixed_lu_enforces_the_requested_error_on_both_paths() {
    let a = Mat::from_fn(2, 2, |i, j| [[3.0f64, 1.], [1., 2.]][i][j]);
    let mut m = MemBuffer::new(MixedLu::<f64>::scratch_req(2, Executor::Seq));
    let mut x = [0.; 2];
    let rhs = VectorView::from_slice(&[1., 1.]);
    let lu = MixedLu::factor(a.view(), 0, Executor::Seq, MemStack::new(&mut m)).unwrap();
    let opts = MixedLuOptions {
        backward_tol: Some(1e-12),
        max_ir_steps: 0,
        max_fgmres_steps: 0,
        force_mixed: true,
        ..Default::default()
    };
    assert_eq!(
        lu.solve_with_original(
            a.view(),
            rhs,
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut m)
        ),
        Err(SolveError::Inaccurate)
    );
    let report = MixedLu::solve_equilibrated_with_options(
        a.view(),
        rhs,
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut m),
    )
    .unwrap();
    assert!(report.converged);
    assert_eq!(report.mode, MixedSolveMode::Fp64Direct);
    assert!(report.backward_error <= 1e-12);
    let tight = MixedLuOptions {
        backward_tol: Some(1e-20),
        ..opts
    };
    assert_eq!(
        MixedLu::solve_equilibrated_with_options(
            a.view(),
            rhs,
            VectorViewMut::from_slice(&mut x),
            tight,
            Executor::Seq,
            MemStack::new(&mut m)
        ),
        Err(SolveError::Inaccurate)
    );
}

#[test]
fn mixed_lu_rejects_unrepresentable_solution() {
    let a = Mat::from_fn(1, 1, |_, _| 1e200_f64);
    let mut m = MemBuffer::new(MixedLu::<f64>::scratch_req(1, Executor::Seq));
    let result = MixedLu::solve_equilibrated(
        a.view(),
        VectorView::from_slice(&[3e-124]),
        VectorViewMut::from_slice(&mut [0.]),
        Executor::Seq,
        MemStack::new(&mut m),
    );
    // The FP64 solve detects component loss during unscaling, before
    // iterative refinement could report a failed backward-error target.
    assert_eq!(result, Err(SolveError::OutOfRange));

    // A subnormal answer can still be exactly representable.
    let a = Mat::from_fn(1, 1, |_, _| 2.0_f64.powi(800));
    let mut x = [0.];
    let report = MixedLu::solve_equilibrated(
        a.view(),
        VectorView::from_slice(&[2.0_f64.powi(-274)]),
        VectorViewMut::from_slice(&mut x),
        Executor::Seq,
        MemStack::new(&mut m),
    )
    .unwrap();
    assert!(report.converged);
    assert_eq!(x, [f64::from_bits(1)]);
}

#[test]
fn mixed_lu_preserves_rhs_rows_beyond_a_single_fp32_scale() {
    type C = Complex<f64>;
    let a = Mat::from_fn(4, 4, |i, j| if i == j { C::ONE } else { C::ZERO });
    let rhs = [
        C::new(0.0, 2.0_f64.powi(-600)),
        C::from(2.0_f64.powi(600)),
        C::ZERO,
        C::new(0.0, -1.0),
    ];
    let mut x = [C::ZERO; 4];
    let mut buf = MemBuffer::new(MixedLu::<C>::scratch_req(4, Executor::Seq));
    let lu = MixedLu::factor(a.view(), 5, Executor::Seq, MemStack::new(&mut buf)).unwrap();
    // The preconditioner alone must recover all rows in the identity solve.
    let opts = MixedLuOptions {
        max_ir_steps: 0,
        max_fgmres_steps: 0,
        ..MixedLuOptions::default()
    };
    lu.solve_with_original(
        a.view(),
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(x, rhs);
}

#[test]
fn mixed_lu_precond_tiny_row_scales_avoid_zero_times_inf_nan() {
    let opts = MixedLuOptions {
        force_mixed: true,
        ..MixedLuOptions::default()
    };

    // Case 1: eq.row_scales[0] ~ 1e-305 with r_in[0] == 0.0 at IR step >= 1 while r_scale ~ 1e-8.
    let a1 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0e-305_f64,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0 / 3.0,
            0.0,
            1.0 / 3.0,
            1.0,
        ],
    )
    .unwrap();
    let b1 = [1.0e-305_f64, 1.0, 1.0];
    let mut x1 = [0.0_f64; 3];
    let mut buf1 = MemBuffer::new(MixedLu::<f64>::scratch_req(3, Executor::Seq));
    let mlu1 = MixedLu::factor(a1.view(), 5, Executor::Seq, MemStack::new(&mut buf1)).unwrap();
    let rep1 = mlu1
        .solve_with_original(
            a1.view(),
            VectorView::from_slice(&b1),
            VectorViewMut::from_slice(&mut x1),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf1),
        )
        .expect("tiny row scale IR must not produce 0 * Inf = NaN");
    assert!(rep1.converged);
    assert!(x1.iter().all(|v| v.is_finite()));
    assert!((x1[0] - 1.0).abs() < 1e-13, "x1={x1:?}");
    assert!((x1[1] - 0.75).abs() < 1e-13, "x1={x1:?}");
    assert!((x1[2] - 0.75).abs() < 1e-13, "x1={x1:?}");

    // Case 2: A = [[1e-200, 1e-200], [0, 1]], b = [0, 1e-150].
    let a2 = Mat::from_row_major_vec(2, 2, vec![1.0e-200_f64, 1.0e-200, 0.0, 1.0]).unwrap();
    let b2 = [0.0_f64, 1.0e-150];
    let mut x2 = [0.0_f64; 2];
    let mut buf2 = MemBuffer::new(MixedLu::<f64>::scratch_req(2, Executor::Seq));
    let mlu2 = MixedLu::factor(a2.view(), 5, Executor::Seq, MemStack::new(&mut buf2)).unwrap();
    let rep2 = mlu2
        .solve_with_original(
            a2.view(),
            VectorView::from_slice(&b2),
            VectorViewMut::from_slice(&mut x2),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf2),
        )
        .expect("upper triangular extreme scale solve must succeed");
    assert!(rep2.converged);
    assert!((x2[0] - (-1.0e-150)).abs() / 1.0e-150 < 1e-13, "x2={x2:?}");
    assert!((x2[1] - 1.0e-150).abs() / 1.0e-150 < 1e-13, "x2={x2:?}");

    // Case 3: Col 0 anchored at O(1) by row 1 (`[1e-305, 0, 0; 1, 1, 1/3; 0, 1/3, 1]`) so
    // eq.row_scales[0] stays ~1e-305 while col_scales ~1, and b3 = [1e-305, 2.0, 1.0]
    // (solution [1.0, 0.75, 0.75]) exercises eq.row_scales[0] ~ 1e-305 with r_in[0] == 0 at IR step >= 1.
    let a3 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0e-305_f64,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0 / 3.0,
            0.0,
            1.0 / 3.0,
            1.0,
        ],
    )
    .unwrap();
    let b3 = [1.0e-305_f64, 2.0, 1.0];
    let mut x3 = [0.0_f64; 3];
    let mut buf3 = MemBuffer::new(MixedLu::<f64>::scratch_req(3, Executor::Seq));
    let mlu3 = MixedLu::factor(a3.view(), 10, Executor::Seq, MemStack::new(&mut buf3)).unwrap();
    assert!(
        mlu3.equilibration().row_scales[0] < 1.0e-300,
        "expected row_scales[0] ~ 1e-305, got {:e}",
        mlu3.equilibration().row_scales[0]
    );
    let rep3 = mlu3
        .solve_with_original(
            a3.view(),
            VectorView::from_slice(&b3),
            VectorViewMut::from_slice(&mut x3),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf3),
        )
        .expect("eq.row_scales[0] ~ 1e-305 IR must succeed without NaN");
    assert!(rep3.converged);
    assert!((x3[0] - 1.0).abs() < 1e-13, "x3={x3:?}");
    assert!((x3[1] - 0.75).abs() < 1e-13, "x3={x3:?}");
    assert!((x3[2] - 0.75).abs() < 1e-13, "x3={x3:?}");
}

#[test]
fn mixed_lu_damped_ruiz_handles_coupled_extreme_skew_and_reports_out_of_range_on_underflow() {
    // Under damped sqrt-Ruiz, A = [[1e-220, 1e110], [1e-110, 2e220]] equilibrates cleanly to
    // [[1, 1], [1, 2]] (kappa_2 ~= 5.83) instead of flushing column 0 to 0.0 on sweep 0.
    let a = Mat::from_row_major_vec(2, 2, vec![1.0e-220_f64, 1.0e110, 1.0e-110, 2.0e220]).unwrap();
    let b = [2.0e-55_f64, 1.0e55];
    let mut x = [0.0_f64; 2];
    let mut buf = MemBuffer::new(MixedLu::<f64>::scratch_req(2, Executor::Seq));
    let mlu = MixedLu::factor(a.view(), 10, Executor::Seq, MemStack::new(&mut buf))
        .expect("MixedLu::factor must not flush column 0 under damped Ruiz");
    let opts = MixedLuOptions {
        force_mixed: true,
        ..MixedLuOptions::default()
    };
    let rep = mlu
        .solve_with_original(
            a.view(),
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("MixedLu solve on [[1e-220, 1e110], [1e-110, 2e220]] must converge");
    assert!(rep.converged);
    assert!((x[0] / 3.0e165 - 1.0).abs() < 1e-13, "x={x:?}");
    assert!((x[1] / (-1.0e-165) - 1.0).abs() < 1e-13, "x={x:?}");

    // Genuinely un-equilibratable skew that flushes non-zero entries to 0.0 must report OutOfRange,
    // never Singular.
    let bad =
        Mat::from_row_major_vec(2, 2, vec![1.0e200_f64, 1.0e-200, 1.0e200, -1.0e-200]).unwrap();
    let err = MixedLu::factor(bad.view(), 10, Executor::Seq, MemStack::new(&mut buf))
        .expect_err("expected OutOfRange on unrepresentable 400-decade skew");
    assert_eq!(err, SolveError::OutOfRange);
}
