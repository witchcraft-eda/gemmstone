use gemmstone_core::{
    Executor, IdentityPreconditioner, MatrixView, MemBuffer, MemStack, Preconditioner, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{
    Cg, Fgmres, Gmres, IterativeOptions, KrylovError, KrylovMethod, NonConvergence,
    TerminationReason,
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
