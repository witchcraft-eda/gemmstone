//! Integration tests for Krylov plans, workspace reuse, flexible CG, mixed-precision
//! preconditioning, and stopping norms.

use gemmstone_core::{
    Complex, Executor, IdentityPreconditioner, MatrixView, MemBuffer, MemStack, Preconditioner,
    SolveError, SolveWorkspace, StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{
    Cg, Fgmres, FlexibleCg, Gmres, IterativeOptions, IterativeOutcome, KrylovError, KrylovMethod,
    MixedPrecisionPreconditioner, NonConvergence, StoppingNorm, TerminationReason, norm_inf,
};

#[test]
fn prepared_gmres_reuses_a_fixed_buffer_and_accepts_a_warm_start() {
    let a = MatrixView::from_row_major(&[4.0_f64, 1., 1., 3.], 2, 2).unwrap();
    let precond = IdentityPreconditioner::new(2);
    let b = VectorView::from_slice(&[5., 4.]);
    let plan = Gmres::new()
        .restart(2)
        .rtol(1e-10)
        .prepare(&a, &precond)
        .unwrap();
    let exec = Executor::Seq;
    let mut buffer = MemBuffer::new(plan.scratch_req(exec));
    let mut x = [0.; 2];

    for expected in [2, 0] {
        let outcome = plan
            .solve_in_place(
                b,
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut buffer),
            )
            .unwrap();
        assert_eq!(outcome.iterations(), expected);
        outcome.ensure_converged().unwrap();
        assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-10));
    }
}

#[test]
fn keeping_an_incomplete_iterate_is_explicit() {
    let a = MatrixView::from_row_major(&[2.0_f64], 1, 1).unwrap();
    let precond = IdentityPreconditioner::new(1);
    let plan = Cg::new().max_iterations(0).prepare(&a, &precond).unwrap();
    let b = VectorView::from_slice(&[4.]);

    assert!(matches!(
        plan.solve(b),
        Err(KrylovError::NotConverged(NonConvergence {
            reason: TerminationReason::MaxIterations,
            iterations: 0,
            ..
        }))
    ));
    let (x, outcome) = plan.solve_with_outcome(b).unwrap();
    assert_eq!(x.as_slice(), [0.]);
    assert_eq!(
        outcome.ensure_converged().unwrap_err().reason,
        TerminationReason::MaxIterations
    );
}

#[test]
fn invalid_options_and_dimensions_precede_scratch_or_output_allocation() {
    let a = MatrixView::from_row_major(&[2.0_f64], 1, 1).unwrap();
    let precond = IdentityPreconditioner::new(1);
    for (result, expected) in [
        (Gmres::new().restart(0).prepare(&a, &precond), "restart"),
        (Fgmres::new().restart(0).prepare(&a, &precond), "restart"),
        (Cg::new().rtol(-1.).prepare(&a, &precond), "rtol"),
        (Cg::new().atol(f64::NAN).prepare(&a, &precond), "atol"),
    ] {
        assert!(matches!(result, Err(SolveError::InvalidOption { name, .. }) if name == expected));
    }

    let huge = isize::MAX as usize / size_of::<f64>() + 1;
    let rhs = VectorView::from_strided(&[1.0], huge, 0).unwrap();
    assert!(matches!(
        Cg::solve(&a, &precond, rhs, IterativeOptions::default()),
        Err(KrylovError::Solve(SolveError::DimensionMismatch { .. }))
    ));

    let plan = Cg::new().prepare(&a, &precond).unwrap();
    let mut buffer = MemBuffer::new(StackReq::EMPTY);
    let mut x = [42.];
    let mut solve = |b| {
        plan.solve_in_place(
            b,
            VectorViewMut::from_slice(&mut x),
            Executor::Seq,
            MemStack::new(&mut buffer),
        )
    };
    assert!(matches!(
        solve(rhs),
        Err(SolveError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        solve(VectorView::from_slice(&[1.])),
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert_eq!(x, [42.]);
}

#[derive(Default)]
struct CountingIdentity(std::cell::Cell<usize>);

impl Preconditioner<f64> for CountingIdentity {
    fn dim(&self) -> usize {
        2
    }

    fn apply(
        &self,
        r: VectorView<'_, f64>,
        z: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.0.set(self.0.get() + 1);
        IdentityPreconditioner::new(2).apply(r, z, exec, stack)
    }
}

#[test]
fn zero_budget_only_checks_the_initial_residual() {
    let a = MatrixView::from_row_major(&[1., 0., 0., 2.], 2, 2).unwrap();
    let b = VectorView::from_slice(&[1., 2.]);
    let precond = CountingIdentity::default();
    let exec = Executor::Seq;
    let options = IterativeOptions {
        max_iterations: 0,
        ..Default::default()
    };

    for method in [
        KrylovMethod::Cg,
        KrylovMethod::FlexibleCg,
        KrylovMethod::Minres,
        KrylovMethod::BiCgStab,
        KrylovMethod::Gmres,
        KrylovMethod::Fgmres,
    ] {
        let plan = method.prepare(&a, &precond, options).unwrap();
        let mut buf = MemBuffer::new(plan.scratch_req(exec));

        for initial in [0., 1.] {
            let mut x = [initial; 2];
            let outcome = plan
                .solve_in_place(
                    b,
                    VectorViewMut::from_slice(&mut x),
                    exec,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            assert_eq!(outcome.iterations(), 0);
            assert_eq!(x, [initial; 2]);
            if initial == 1. {
                outcome.ensure_converged().unwrap();
            } else {
                assert_eq!(
                    outcome.ensure_converged().unwrap_err().reason,
                    TerminationReason::MaxIterations
                );
            }
            assert_eq!(precond.0.get(), 0, "{method:?}");
        }
    }

    let mut buf = MemBuffer::new(KrylovMethod::Fgmres.scratch_req(&a, &precond, options, exec));
    let mut x = [1.; 2];
    let outcome = Fgmres::solve_with_fn(
        &a,
        StackReq::new::<f64>(1024),
        |_, _, _, _| unreachable!(),
        b,
        VectorViewMut::from_slice(&mut x),
        options,
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    outcome.ensure_converged().unwrap();

    let mut fcg_buf =
        MemBuffer::new(KrylovMethod::FlexibleCg.scratch_req(&a, &precond, options, exec));
    let mut x_fcg = [1.; 2];
    let outcome_fcg = FlexibleCg::solve_with_fn(
        &a,
        StackReq::new::<f64>(1024),
        |_, _, _, _| unreachable!(),
        b,
        VectorViewMut::from_slice(&mut x_fcg),
        options,
        exec,
        MemStack::new(&mut fcg_buf),
    )
    .unwrap();
    outcome_fcg.ensure_converged().unwrap();
}

#[test]
fn cg_does_not_precondition_after_the_final_step() {
    let a = MatrixView::from_row_major(&[1., 0., 0., 2.], 2, 2).unwrap();
    let precond = CountingIdentity::default();
    let plan = Cg::new().max_iterations(1).prepare(&a, &precond).unwrap();
    let (_, outcome) = plan
        .solve_with_outcome(VectorView::from_slice(&[1., 2.]))
        .unwrap();

    assert_eq!(
        outcome.ensure_converged().unwrap_err().reason,
        TerminationReason::MaxIterations
    );
    assert_eq!(precond.0.get(), 1);
}

#[test]
fn restarted_methods_size_and_use_only_the_available_steps() {
    let a = MatrixView::from_row_major(&[1., 0., 0., 2.], 2, 2).unwrap();
    let precond = IdentityPreconditioner::new(2);
    let b = VectorView::from_slice(&[1., 2.]);
    let exec = Executor::Seq;
    let options = IterativeOptions {
        max_iterations: 1,
        restart: 1000,
        ..Default::default()
    };
    let single = IterativeOptions {
        restart: 1,
        ..options
    };

    for method in [KrylovMethod::Gmres, KrylovMethod::Fgmres] {
        let plan = method.prepare(&a, &precond, options).unwrap();
        let req = method.scratch_req(&a, &precond, single, exec);
        assert_eq!(plan.scratch_req(exec).size_bytes(), req.size_bytes());

        let mut x = [0.; 2];
        let mut buf = MemBuffer::new(req);
        let outcome = plan
            .solve_in_place(
                b,
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
        assert_eq!(outcome.iterations(), 1);
    }
}

#[test]
fn flexible_cg_converges_with_variable_preconditioner_for_real_spd_and_complex_hpd() {
    struct DiagF32(Vec<f32>);
    impl Preconditioner<Complex<f32>> for DiagF32 {
        fn dim(&self) -> usize {
            self.0.len()
        }
        fn apply(
            &self,
            r: VectorView<'_, Complex<f32>>,
            mut z: VectorViewMut<'_, Complex<f32>>,
            _: Executor<'_>,
            _: &mut MemStack,
        ) -> Result<(), SolveError> {
            for i in 0..self.0.len() {
                z[i] = Complex::from_cartesian(r[i].re / self.0[i], r[i].im / self.0[i]);
            }
            Ok(())
        }
    }

    // 1. Real SPD 6x6 tridiagonal system with oscillating variable preconditioner (0.8 / 1.25).
    let n = 6usize;
    let mut a_data = vec![0.0_f64; n * n];
    for i in 0..n {
        a_data[i * n + i] = 4.0 + (i as f64) * 0.5;
        if i + 1 < n {
            a_data[i * n + (i + 1)] = -1.0;
            a_data[(i + 1) * n + i] = -1.0;
        }
    }
    let a = MatrixView::from_row_major(&a_data, n, n).unwrap();
    let x_true = [1.0, -2.0, 0.5, 3.0, -1.5, 2.25];
    let mut b = [0.0_f64; 6];
    for i in 0..n {
        for j in 0..n {
            b[i] += a_data[i * n + j] * x_true[j];
        }
    }

    let mut x = [0.0_f64; 6];
    let mut calls = 0usize;
    let opts = IterativeOptions::default()
        .with_max_iterations(100)
        .with_rtol(1e-13);
    let mut buf = MemBuffer::new(FlexibleCg::scratch_req_with_parts::<f64>(
        n,
        StackReq::EMPTY,
        StackReq::EMPTY,
    ));
    let out = FlexibleCg::solve_with_fn(
        &a,
        StackReq::EMPTY,
        |r, mut z, _, _| {
            calls += 1;
            let damp = if calls.is_multiple_of(2) { 0.8 } else { 1.25 };
            for i in 0..n {
                z[i] = damp * r[i] / a_data[i * n + i];
            }
            Ok(())
        },
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    out.ensure_converged().unwrap();
    assert!(calls >= 1);
    for i in 0..n {
        assert!((x[i] - x_true[i]).abs() < 1e-11, "i={i}");
    }

    // 2. Complex HPD 4x4 system solved through MixedPrecisionPreconditioner + FlexibleCg.
    let cn = 4usize;
    let c = Complex::from_cartesian;
    let mut h_data = vec![c(0.0_f64, 0.0); cn * cn];
    let mut diag32 = vec![0.0_f32; cn];
    for i in 0..cn {
        let d = 5.0 + i as f64;
        h_data[i * cn + i] = c(d, 0.0);
        diag32[i] = d as f32;
        if i + 1 < cn {
            let off = c(-0.8, 0.45);
            h_data[i * cn + (i + 1)] = off;
            h_data[(i + 1) * cn + i] = c(off.re, -off.im);
        }
    }
    let h = MatrixView::from_row_major(&h_data, cn, cn).unwrap();
    let x_true_c = [c(1.0, -0.5), c(-0.75, 1.25), c(2.0, 0.25), c(-1.5, -0.8)];
    let mut b_c = [c(0.0, 0.0); 4];
    for i in 0..cn {
        for j in 0..cn {
            b_c[i] += h_data[i * cn + j] * x_true_c[j];
        }
    }

    let mp = MixedPrecisionPreconditioner::new(DiagF32(diag32));
    let plan = FlexibleCg::new()
        .max_iterations(100)
        .rtol(1e-13)
        .prepare(&h, &mp)
        .unwrap();
    let mut x_c = [c(0.0, 0.0); 4];
    let mut ws = SolveWorkspace::seq();
    let out_c = plan
        .solve_with_context(
            VectorView::from_slice(&b_c),
            VectorViewMut::from_slice(&mut x_c),
            &mut ws,
        )
        .unwrap();
    out_c.ensure_converged().unwrap();
    for i in 0..cn {
        let diff = x_c[i] - x_true_c[i];
        assert!(diff.re.hypot(diff.im) < 1e-11, "i={i}");
    }

    // 3. Indefinite operator and indefinite preconditioner both report NotPositiveDefinite.
    let indef = MatrixView::from_row_major(&[2.0_f64, 0.0, 0.0, -3.0], 2, 2).unwrap();
    let id2 = IdentityPreconditioner::new(2);
    let (_, out_indef) = FlexibleCg::new()
        .prepare(&indef, &id2)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&[1.0, 1.0]))
        .unwrap();
    assert!(matches!(
        out_indef,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NotPositiveDefinite,
            ..
        }
    ));

    let spd2 = MatrixView::from_row_major(&[4.0_f64, 0.0, 0.0, 4.0], 2, 2).unwrap();
    let mut x2 = [0.0; 2];
    let mut b2 = MemBuffer::new(StackReq::EMPTY);
    let out_bad_pre = FlexibleCg::solve_with_fn(
        &spd2,
        StackReq::EMPTY,
        |r, mut z, _, _| {
            z[0] = -r[0];
            z[1] = -r[1];
            Ok(())
        },
        VectorView::from_slice(&[1.0, 1.0]),
        VectorViewMut::from_slice(&mut x2),
        IterativeOptions::default(),
        Executor::Seq,
        &mut b2,
    )
    .unwrap();
    assert!(matches!(
        out_bad_pre,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NotPositiveDefinite,
            iterations: 0,
            ..
        }
    ));
}

#[test]
fn mixed_precision_preconditioner_handles_extreme_scaling_and_validation() {
    #[derive(Debug)]
    struct InvDiag32(Vec<f32>);
    impl Preconditioner<f32> for InvDiag32 {
        fn dim(&self) -> usize {
            self.0.len()
        }
        fn apply(
            &self,
            r: VectorView<'_, f32>,
            mut z: VectorViewMut<'_, f32>,
            _: Executor<'_>,
            _: &mut MemStack,
        ) -> Result<(), SolveError> {
            for i in 0..self.0.len() {
                z[i] = r[i] * self.0[i];
            }
            Ok(())
        }
    }

    // Validation errors at construction time.
    assert!(matches!(
        MixedPrecisionPreconditioner::with_diagonal_scaling(InvDiag32(vec![1.0; 2]), vec![1.0]),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1)
        })
    ));
    assert!(matches!(
        MixedPrecisionPreconditioner::with_diagonal_scaling(
            InvDiag32(vec![1.0; 2]),
            vec![1.0, f64::NAN]
        ),
        Err(SolveError::NonFinite)
    ));
    assert_eq!(
        MixedPrecisionPreconditioner::with_diagonal_scaling(
            InvDiag32(vec![1.0; 2]),
            vec![1.0, 0.0]
        )
        .unwrap_err(),
        SolveError::not_positive_definite(1)
    );

    // Extreme dynamic range (1e-200 tiny residual and 1e200 * 1e200 overflow-guarded scaling).
    let scale_tiny = [1e-6_f64, 1e6];
    let mp_tiny = MixedPrecisionPreconditioner::with_diagonal_scaling(
        InvDiag32(vec![1.0, 1.0]),
        &scale_tiny[..],
    )
    .unwrap();
    let mut scratch = MemBuffer::new(<MixedPrecisionPreconditioner<_, _> as Preconditioner<
        f64,
    >>::apply_scratch_req(&mp_tiny, Executor::Seq));
    let r_tiny = [2e-200_f64, 3e-212];
    let mut z_tiny = [0.0_f64; 2];
    mp_tiny
        .apply(
            VectorView::from_slice(&r_tiny),
            VectorViewMut::from_slice(&mut z_tiny),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    // Exact result: D^{-1/2} * I * D^{-1/2} * r = [r0 * 1e-12, r1 * 1e12] = [2e-212, 3e-200].
    assert!((z_tiny[0] - 2e-212).abs() <= 1e-6 * 2e-212);
    assert!((z_tiny[1] - 3e-200).abs() <= 1e-6 * 3e-200);

    // Overflow-guarded path: |r[0]| * d[0] = 1e200 * 1e150 > f64::MAX, while
    // physical output z[0] = 1e200 * 1e150 * 1e150 overflows and z[1] stays finite
    // when scaled down by d[1] = 1e-200.
    let scale_huge = [1e150_f64, 1e-150];
    let mp_huge = MixedPrecisionPreconditioner::with_diagonal_scaling(
        InvDiag32(vec![0.5, 0.5]),
        &scale_huge[..],
    )
    .unwrap();
    let r_huge = [1e200_f64, 4e200];
    let mut z_huge = [0.0_f64; 2];
    mp_huge
        .apply(
            VectorView::from_slice(&r_huge),
            VectorViewMut::from_slice(&mut z_huge),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    // Entry 0 genuinely overflows f64 (> 1e308), entry 1 underflows in normalized f32 (1e-300 relative)
    // but must not panic or produce NaN from the intermediate overflow!
    assert!(!z_huge[0].is_nan());
    assert!(z_huge[1].is_finite());

    // End-to-end equilibrated solve on 10^-12..10^+2 skewed SPD matrix via FlexibleCg.
    let a =
        MatrixView::from_row_major(&[1e-12_f64, 0.0, 0.0, 0.0, 1.0, 0.25, 0.0, 0.25, 1e2], 3, 3)
            .unwrap();
    let inv_sqrt_d = [1e6_f64, 1.0, 0.1];
    let mp = MixedPrecisionPreconditioner::with_diagonal_scaling(
        InvDiag32(vec![1.0, 1.0, 1.0]),
        inv_sqrt_d.to_vec(),
    )
    .unwrap();
    let x_exact = [3e6_f64, -2.0, 0.05];
    let b_exact = [
        1e-12 * x_exact[0],
        1.0 * x_exact[1] + 0.25 * x_exact[2],
        0.25 * x_exact[1] + 1e2 * x_exact[2],
    ];
    let x = FlexibleCg::new()
        .rtol(1e-14)
        .prepare(&a, &mp)
        .unwrap()
        .solve(VectorView::from_slice(&b_exact))
        .unwrap();
    for i in 0..3 {
        let rel = (x[i] - x_exact[i]).abs() / x_exact[i].abs();
        assert!(
            rel < 1e-10,
            "i={i}: got {}, want {}, rel={rel:e}",
            x[i],
            x_exact[i]
        );
    }
}

#[test]
fn stopping_norm_linf_works_across_all_methods_and_differs_from_l2() {
    // 1. Distinguish LInf from L2 on residual r = [1, 1, 1, 1]: ||r||_inf = 1.0, ||r||_2 = 2.0.
    // With max_iterations = 0, rtol = 0, atol = 1.5:
    // - LInf must converge (1.0 <= 1.5)
    // - L2 must NOT converge (2.0 > 1.5)
    let id_mat = MatrixView::from_row_major(
        &[
            1.0_f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        4,
        4,
    )
    .unwrap();
    let precond = IdentityPreconditioner::new(4);
    let b = VectorView::from_slice(&[1.0_f64, 1.0, 1.0, 1.0]);
    assert_eq!(norm_inf(&[1.0_f64, -3.0, 2.0]), 3.0);
    assert!(norm_inf(&[f64::INFINITY, f64::NAN]).is_nan());

    for method in [
        KrylovMethod::Cg,
        KrylovMethod::FlexibleCg,
        KrylovMethod::Minres,
        KrylovMethod::BiCgStab,
        KrylovMethod::Gmres,
        KrylovMethod::Fgmres,
    ] {
        let opts_linf = IterativeOptions::default()
            .with_max_iterations(0)
            .with_rtol(0.0)
            .with_atol(1.5)
            .with_norm(StoppingNorm::LInf);
        let opts_l2 = opts_linf.with_norm(StoppingNorm::L2);

        let (_, out_inf) = method
            .prepare(&id_mat, &precond, opts_linf)
            .unwrap()
            .solve_with_outcome(b)
            .unwrap();
        assert_eq!(
            out_inf,
            IterativeOutcome::Converged {
                iterations: 0,
                residual: 1.0
            },
            "{method:?} LInf"
        );

        let (_, out_l2) = method
            .prepare(&id_mat, &precond, opts_l2)
            .unwrap()
            .solve_with_outcome(b)
            .unwrap();
        assert_eq!(
            out_l2,
            IterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                last_residual: 2.0
            },
            "{method:?} L2"
        );
    }

    // 2. Full convergence under StoppingNorm::LInf across all 6 methods on a 4x4 SPD system.
    let spd = MatrixView::from_row_major(
        &[
            4.0_f64, -1.0, 0.0, 0.0, -1.0, 4.0, -1.0, 0.0, 0.0, -1.0, 4.0, -1.0, 0.0, 0.0, -1.0,
            4.0,
        ],
        4,
        4,
    )
    .unwrap();
    let rhs = [3.0_f64, 2.0, 2.0, 3.0];
    let opts = IterativeOptions::default()
        .with_max_iterations(50)
        .with_rtol(1e-12)
        .with_restart(4)
        .with_norm(StoppingNorm::LInf);
    for method in [
        KrylovMethod::Cg,
        KrylovMethod::FlexibleCg,
        KrylovMethod::Minres,
        KrylovMethod::BiCgStab,
        KrylovMethod::Gmres,
        KrylovMethod::Fgmres,
    ] {
        let (x, out) = method
            .prepare(&spd, &precond, opts)
            .unwrap()
            .solve_with_outcome(VectorView::from_slice(&rhs))
            .unwrap();
        out.ensure_converged().unwrap();
        assert!(out.residual() <= 1e-12 * 3.0, "{method:?}: {out:?}");
        for i in 0..4 {
            assert!((x[i] - 1.0).abs() < 1e-11, "{method:?} i={i}");
        }
    }

    // 3. Unified Fgmres::scratch_req matches Gmres::scratch_req signature.
    let req = Fgmres::scratch_req(&spd, &precond, 4, Executor::Seq);
    assert!(req.size_bytes() >= Gmres::scratch_req(&spd, &precond, 4, Executor::Seq).size_bytes());
}
