//! Integration tests for sparse solver workspaces, scratch preflight, cooperative cancellation,
//! pattern validation, and option checking.

use gemmstone_core::StructureError;
use gemmstone_sparse::Factorization;
use gemmstone_sparse::{Coo, RefactorStatus, SolveError, SparseLuWorkspace};

#[test]
fn plan_owns_pattern_and_invalidates_only_failed_numeric_updates() {
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 2.);
    coo.push(1, 1, 4.);
    let (a, _) = coo.compile_csc().unwrap();
    let mut plan = SparseLuWorkspace::analyze(a.pattern()).unwrap();
    let mut ctx = gemmstone_sparse::SolveWorkspace::seq();
    let mut x = [-1.; 2];
    let b = [6., 8.];
    let mut other = plan.fork::<f32>();
    assert!(std::ptr::eq(plan.symbolic(), other.symbolic()));
    let pattern = a.pattern().clone();
    other
        .factor(pattern.filled(2.).as_view(), &mut ctx)
        .unwrap();
    let f = plan.factor(a.as_view(), &mut ctx).unwrap();
    assert_eq!(f.status(), None);
    drop(a);
    assert!(f.solve_into(&[1.], &mut x).is_err());
    assert_eq!(x, [-1.; 2]);
    f.solve_into(&b, &mut x).unwrap();
    assert_eq!(x, [3., 2.]);
    assert!(pattern.bind(vec![3.]).is_err());
    assert_eq!(
        plan.factor(pattern.bind(vec![3., 2.]).unwrap().as_view(), &mut ctx)
            .unwrap()
            .status(),
        Some(RefactorStatus::Reused)
    );
    assert!(
        plan.factor(pattern.bind(vec![0., 2.]).unwrap().as_view(), &mut ctx)
            .is_err()
    );
    assert_eq!(x, [3., 2.]);
    let f = plan
        .factor(pattern.bind(vec![3., 2.]).unwrap().as_view(), &mut ctx)
        .unwrap();
    assert_eq!(f.status(), Some(RefactorStatus::Repivoted));
    f.solve_into(&b, &mut x).unwrap();
    assert_eq!(x, [2., 4.]);
}

#[test]
fn shared_plan_preflights_workspace_and_solves_transposed_blocks() {
    use gemmstone_sparse::{
        ConjTrans, Executor, MatrixViewMut, MemBuffer, MemStack, Scratch, StackReq,
    };
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 2.);
    coo.push(1, 0, 1.);
    coo.push(1, 1, 4.);
    let (a, _) = coo.compile_csc().unwrap();
    let mut plan = SparseLuWorkspace::analyze(a.pattern()).unwrap();
    let mut factor_buf = MemBuffer::new(StackReq::EMPTY);
    let factor = plan.factor(a.as_view(), &mut factor_buf).unwrap();
    let mut rhs = [4., 7., 8., 12.];
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let solve = |rhs: &mut [f64], scratch| {
        factor.solve_with_scratch(
            MatrixViewMut::from_row_major(rhs, 2, 2).unwrap(),
            ConjTrans::Trans,
            Executor::Seq,
            scratch,
        )
    };
    assert!(matches!(
        solve(&mut rhs, Scratch::Fixed(MemStack::new(&mut buf))),
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert_eq!(rhs, [4., 7., 8., 12.]);
    factor
        .solve_with_scratch(
            MatrixViewMut::from_row_major(&mut rhs, 2, 2).unwrap(),
            ConjTrans::Trans,
            Executor::Seq,
            Scratch::Growable(&mut buf),
        )
        .unwrap();
    assert_eq!(rhs, [1., 2., 2., 3.]);
}

#[test]
fn cancelled_scheduler_leaves_the_right_hand_side_untouched() {
    use cauldrun_scheduler::{
        CancelToken, JobPriority, SchedulerPolicy, WorkScheduler, with_ambient_context,
    };
    use gemmstone_sparse::{ConjTrans, MatrixViewMut, MemBuffer, Scratch, StackReq};
    use std::sync::{Arc, atomic::AtomicBool};
    let mut coo = Coo::<f64, u32>::new(1, 1);
    coo.push(0, 0, 2.);
    let (a, _) = coo.compile_csc().unwrap();
    let mut plan = SparseLuWorkspace::analyze(a.pattern()).unwrap();
    let mut factor_buf = MemBuffer::new(StackReq::EMPTY);
    let factor = plan.factor(a.as_view(), &mut factor_buf).unwrap();
    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = 2;
    policy.efficiency_lanes = 0;
    let scheduler = WorkScheduler::with_policy(policy);
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let mut rhs = [4.];
    let token = CancelToken::flag(Arc::new(AtomicBool::new(true)));
    with_ambient_context(JobPriority::Interactive, token, || {
        use gemmstone_core::{
            Accum, IdentityPreconditioner, LinOp, MatrixView, MemStack, Preconditioner, VectorView,
            VectorViewMut,
        };

        let exec = scheduler.fast_executor();
        assert!(matches!(
            gemmstone_sparse::SymbolicCholesky::analyze_matrix(
                a.as_view(),
                Default::default(),
                exec,
                MemStack::new(&mut buf)
            ),
            Err(SolveError::Cancelled)
        ));

        let dense = MatrixView::from_col_major(&[2.], 1, 1).unwrap();
        let x = VectorView::from_slice(&[1.]);
        let mut y = [17.];
        for op in [&dense as &dyn LinOp<f64>, &a] {
            assert_eq!(
                op.apply(
                    x,
                    VectorViewMut::from_slice(&mut y),
                    Accum::Replace,
                    1.,
                    exec,
                    MemStack::new(&mut buf)
                ),
                Err(SolveError::Cancelled)
            );
            assert_eq!(y, [17.]);
        }
        assert_eq!(
            IdentityPreconditioner::new(1).apply(
                x,
                VectorViewMut::from_slice(&mut y),
                exec,
                MemStack::new(&mut buf)
            ),
            Err(SolveError::Cancelled)
        );
        assert_eq!(y, [17.]);
        assert_eq!(
            factor.solve_with_scratch(
                MatrixViewMut::from_row_major(&mut rhs, 1, 1).unwrap(),
                ConjTrans::NoTrans,
                scheduler.fast_executor(),
                Scratch::Growable(&mut buf)
            ),
            Err(SolveError::Cancelled)
        );
    });
    assert_eq!(rhs, [4.]);
    factor
        .solve_slice_in_place(
            &mut rhs,
            gemmstone_core::Executor::Seq,
            &mut gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY),
        )
        .unwrap();
    assert_eq!(rhs, [2.]);
}

#[test]
fn weighted_factor_checks_fixed_scratch_before_touching_pivots() {
    use gemmstone_sparse::{Executor, LuOptions, MemBuffer, MemStack, compressed_norm_1};
    let mut coo = Coo::<f64, u32>::new(2, 2);
    for (i, j, v) in [(0, 0, 4.), (1, 0, 2.), (0, 1, 1.), (1, 1, 3.)] {
        coo.push(i, j, v);
    }
    let (a, _) = coo.compile_csc().unwrap();
    let mut ws = SparseLuWorkspace::analyze_matrix(a.as_view(), LuOptions::default()).unwrap();
    let exec = Executor::Seq;
    let req = ws
        .factor_scratch_req(exec)
        .or(ws.symbolic().rcond_scratch_req::<f64>(exec));
    let mut buf = MemBuffer::new(req);
    let fac = ws
        .factor(a.as_view(), (exec, MemStack::new(&mut buf)))
        .unwrap();
    assert!(
        fac.estimate_rcond_1(
            compressed_norm_1(a.as_view()).unwrap(),
            exec,
            MemStack::new(&mut buf)
        )
        .unwrap()
            > 0.
    );
    assert!(matches!(
        ws.factor(
            a.pattern().filled(0.).as_view(),
            (exec, MemStack::new(&mut [])),
        ),
        Err(SolveError::InsufficientScratch { .. })
    ));
    let fac = ws
        .factor(a.as_view(), (exec, MemStack::new(&mut buf)))
        .unwrap();
    assert_eq!(fac.status(), Some(RefactorStatus::Reused));
    let mut x = [5., 5.];
    fac.solve_slice_in_place(
        &mut x,
        gemmstone_core::Executor::Seq,
        &mut gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY),
    )
    .unwrap();
    assert_eq!(x, [1., 1.]);
}

#[test]
fn cancellation_during_numeric_update_requires_a_fresh_factorization() {
    use gemmstone_core::{Executor, MemStack, ParallelBackend};

    #[derive(Debug)]
    struct CancelAfter(std::sync::atomic::AtomicUsize);

    impl ParallelBackend for CancelAfter {
        fn lanes(&self) -> usize {
            1
        }
        fn is_cancelled(&self) -> bool {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 5
        }
        fn fission_part(&self, _: usize, _: usize) -> Option<&dyn ParallelBackend> {
            None
        }

        fn fission_for_each(
            &self,
            n: usize,
            stack: &mut MemStack,
            f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
        ) {
            for i in 0..n {
                f(i, Executor::Seq, stack);
            }
        }

        fn join_raw(
            &self,
            stack: &mut MemStack,
            left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
            right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        ) {
            left(Executor::Seq, stack);
            right(Executor::Seq, stack);
        }
    }

    let n = 512;
    let mut coo = Coo::<f64>::new(n, n);
    for i in 0..n {
        coo.push(i, i, 4.);
        if i > 0 {
            coo.push(i, i - 1, -1.);
            coo.push(i - 1, i, -1.);
        }
    }
    let (a, _) = coo.compile_csc().unwrap();
    let mut ws = SparseLuWorkspace::analyze(a.pattern()).unwrap();
    let mut buf = gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY);
    ws.factor(a.as_view(), &mut buf).unwrap();
    let backend = CancelAfter(0.into());
    assert!(matches!(
        ws.factor(a.as_view(), (Executor::Backend(&backend), &mut buf)),
        Err(SolveError::Cancelled)
    ));
    let f = ws.factor(a.as_view(), &mut buf).unwrap();
    assert_eq!(f.status(), Some(RefactorStatus::Repivoted));
    let mut rhs = vec![2.; n];
    rhs[0] = 3.;
    rhs[n - 1] = 3.;
    f.solve_slice_in_place(
        &mut rhs,
        gemmstone_core::Executor::Seq,
        &mut gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY),
    )
    .unwrap();
    assert!(rhs.iter().all(|v| (v - 1.).abs() < 1e-12));
}

#[test]
fn same_nnz_different_coordinates_cannot_change_the_system() {
    fn matrix(flip: usize) -> gemmstone_sparse::CompressedMat<f64> {
        let mut a = Coo::new(2, 2);
        a.push(flip, 0, 2.);
        a.push(1 - flip, 1, 4.);
        a.compile_csc().unwrap().0
    }
    let diagonal = matrix(0);
    let other = matrix(1);
    let equivalent = matrix(0);
    let mut ws = SparseLuWorkspace::analyze(diagonal.pattern()).unwrap();
    let mut ctx = gemmstone_sparse::SolveWorkspace::seq();
    let mut kron = gemmstone_sparse::KronWorkspace::analyze(diagonal.pattern(), &[1]).unwrap();
    assert_eq!(diagonal.values(), other.values());
    ws.factor(equivalent.as_view(), &mut ctx).unwrap();
    assert!(matches!(
        ws.factor(other.as_view(), &mut ctx),
        Err(SolveError::Structure(StructureError::PatternMismatch))
    ));
    assert!(matches!(
        kron.condense(other.as_view()),
        Err(SolveError::Structure(StructureError::PatternMismatch))
    ));
    let mut solution = [0.; 2];
    ws.current()
        .unwrap()
        .solve_into(&[4., 2.], &mut solution)
        .unwrap();
    assert_eq!(solution, [2., 0.5]);
    assert!(kron.condense(equivalent.as_view()).is_ok());
}

#[test]
fn lane_limits_preserve_cancellation_for_factorization() {
    use cauldrun_scheduler::{
        CancelToken, JobPriority, SchedulerPolicy, WorkScheduler, with_ambient_context,
        with_lane_cap,
    };
    use std::sync::{Arc, atomic::AtomicBool};
    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = 2;
    policy.efficiency_lanes = 0;
    let scheduler = WorkScheduler::with_policy(policy);
    let mut coo = Coo::<f64>::new(1, 1);
    coo.push(0, 0, 1.);
    let (a, _) = coo.compile_csc().unwrap();
    let mut ws = SparseLuWorkspace::analyze(a.pattern()).unwrap();
    let mut buf = gemmstone_sparse::MemBuffer::new(gemmstone_sparse::StackReq::EMPTY);
    with_ambient_context(
        JobPriority::Interactive,
        CancelToken::flag(Arc::new(AtomicBool::new(true))),
        || {
            for cap in [1, 2] {
                with_lane_cap(cap, || {
                    for exec in [scheduler.fast_executor(), scheduler.efficiency_executor()] {
                        assert!(matches!(
                            ws.factor(a.as_view(), (exec, &mut buf)),
                            Err(SolveError::Cancelled)
                        ));
                        assert!(exec.fission(2).all(|child| child.is_cancelled()));
                    }
                });
            }
        },
    );
}

#[test]
fn symbolic_analysis_respects_fixed_and_growable_scratch() {
    use gemmstone_sparse::{
        Executor::Seq, LuOptions, MemBuffer, MemStack, StackReq, SymbolicLu,
        max_product_transversal_with_scratch,
    };

    let mut coo = Coo::<f64>::new(2, 2);
    coo.push(0, 0, 4.0);
    coo.push(1, 1, 2.0);
    let (a, _) = coo.compile_csc().unwrap();
    let opts = LuOptions::default();
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    assert!(matches!(
        SymbolicLu::analyze(a.pattern(), opts.symbolic, Seq, MemStack::new(&mut buf)),
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert!(matches!(
        SymbolicLu::analyze_matrix(a.as_view(), opts.symbolic, Seq, MemStack::new(&mut buf)),
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert!(matches!(
        max_product_transversal_with_scratch(a.as_view(), MemStack::new(&mut buf)),
        Err(SolveError::InsufficientScratch { .. })
    ));
    SymbolicLu::analyze_matrix(a.as_view(), opts.symbolic, Seq, &mut buf).unwrap();
    SymbolicLu::analyze_matrix(a.as_view(), opts.symbolic, Seq, MemStack::new(&mut buf)).unwrap();
}

#[test]
fn diagnostics_check_only_the_scratch_needed_for_the_storage_order() {
    use gemmstone_sparse::{
        MemBuffer, MemStack, StackReq, VectorView, compressed_hermitian_norm_1_with_scratch,
        compressed_norm_1_with_scratch, sparse_componentwise_backward_error_with_scratch,
    };

    let mut coo = Coo::<f64>::new(2, 2);
    coo.push(0, 0, 4.0);
    coo.push(1, 1, 2.0);
    let (a, _) = coo.compile_csc().unwrap();
    let csc = a.as_view();
    let csr = csc.transpose();
    let v = VectorView::from_slice(&[1., 1.]);
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let fixed = MemStack::new(&mut buf);
    assert_eq!(
        compressed_norm_1_with_scratch(csc, &mut *fixed).unwrap(),
        4.
    );
    for result in [
        compressed_norm_1_with_scratch(csr, &mut *fixed),
        compressed_hermitian_norm_1_with_scratch(csc, &mut *fixed),
        sparse_componentwise_backward_error_with_scratch(csc, v, v, &mut *fixed),
    ] {
        assert!(matches!(
            result,
            Err(SolveError::InsufficientScratch { .. })
        ));
    }
    let reference = sparse_componentwise_backward_error_with_scratch(csr, v, v, fixed).unwrap();
    assert_eq!(
        sparse_componentwise_backward_error_with_scratch(csc, v, v, &mut buf).unwrap(),
        reference
    );
}

#[test]
fn direct_solves_reject_unallocatable_broadcast_outputs() {
    use gemmstone_sparse::{MatrixView, ShapeError, SparseCholesky, SparseLdlt, SparseLu};

    let mut coo = Coo::<f64, u32>::new(1, 1);
    coo.push(0, 0, 2.);
    let (a, _) = coo.compile_csc().unwrap();
    let elements = isize::MAX as usize / size_of::<f64>() + 1;
    let rhs = MatrixView::from_strided(&[1.0], 1, elements, 0, 0).unwrap();

    for result in [
        SparseLu::new(a.as_view()).unwrap().solve(rhs),
        SparseCholesky::new(a.as_view()).unwrap().solve(rhs),
        SparseLdlt::new(a.as_view()).unwrap().solve(rhs),
    ] {
        assert_eq!(
            result.unwrap_err(),
            ShapeError::AllocationFailed { elements }.into()
        );
    }
}

#[test]
fn symbolic_lu_accepts_only_valid_numeric_policies() {
    use gemmstone_sparse::{NumericLuOptions, SymbolicLu};

    let mut coo = Coo::<f64, u32>::new(1, 1);
    coo.push(0, 0, 2.);
    let (a, _) = coo.compile_csc().unwrap();
    let symbolic = SymbolicLu::new(a.pattern()).unwrap();
    let defaults = NumericLuOptions::default();

    for (options, expected) in [
        (
            NumericLuOptions {
                pivot_tolerance: 0.,
                ..defaults
            },
            "pivot_tolerance",
        ),
        (
            NumericLuOptions {
                pivot_tolerance: f64::NAN,
                ..defaults
            },
            "pivot_tolerance",
        ),
        (
            NumericLuOptions {
                refactor_pivot_tolerance: 1.1,
                ..defaults
            },
            "refactor_pivot_tolerance",
        ),
        (
            NumericLuOptions {
                min_pivot_abs: -1.,
                ..defaults
            },
            "min_pivot_abs",
        ),
    ] {
        assert!(matches!(
            symbolic.workspace::<f64>(options),
            Err(SolveError::InvalidOption {name, ..}) if name == expected
        ));
    }
    let mut workspace = symbolic.workspace(defaults).unwrap();
    let mut ctx = gemmstone_sparse::SolveWorkspace::seq();
    workspace.factor(a.as_view(), &mut ctx).unwrap();
}

#[test]
fn symmetric_sparse_workspaces_match_lu_parity_and_ilu_option_validation() {
    use gemmstone_sparse::{
        CholeskyOptions, DirectWorkspace, Executor::Seq, Ilu0Preconditioner, IlutOptions,
        IlutPreconditioner, SolveWorkspace, SparseCholeskyWorkspace, SparseLdltWorkspace,
    };

    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 2.0);
    coo.push(0, 1, 1.0);
    coo.push(1, 0, 1.0);
    coo.push(1, 1, 0.0);
    let (saddle, _) = coo.compile_csc().unwrap();

    let mut ldlt_ws =
        SparseLdltWorkspace::analyze_matrix(saddle.as_view(), CholeskyOptions::default()).unwrap();
    assert!(ldlt_ws.current().is_none());
    let ldlt_f32 = ldlt_ws.fork::<f32>();
    assert_eq!(ldlt_f32.symbolic().nrows(), 2);
    let mut ctx = SolveWorkspace::seq();
    let factor = ldlt_ws.factor(saddle.as_view(), &mut ctx).unwrap();
    let mut x = [0.0; 2];
    ctx.solve_into(factor, &[3.0, 1.0], &mut x).unwrap();
    assert!((x[0] - 1.0).abs() < 1e-13 && (x[1] - 1.0).abs() < 1e-13);
    assert!(ldlt_ws.current().is_some());

    // Forked workspace solves independently in f32 via DirectWorkspace::into_solver.
    let mut saddle32 = Coo::<f32, u32>::new(2, 2);
    saddle32.push(0, 0, 2.0);
    saddle32.push(0, 1, 1.0);
    saddle32.push(1, 0, 1.0);
    saddle32.push(1, 1, 0.0);
    let (saddle32, _) = saddle32.compile_csc().unwrap();
    let mut x32 = [0.0_f32; 2];
    ldlt_f32
        .into_solver(Seq)
        .factor_and_solve_into(saddle32.as_view(), &[3.0, 1.0], &mut x32)
        .unwrap();
    assert!((x32[0] - 1.0).abs() < 1e-5 && (x32[1] - 1.0).abs() < 1e-5);

    // SparseCholeskyWorkspace invalidates current() on failed numeric update.
    let mut spd = Coo::<f64, u32>::new(2, 2);
    spd.push(0, 0, 4.0);
    spd.push(1, 1, 4.0);
    let (spd, _) = spd.compile_csc().unwrap();
    let mut chol_ws = SparseCholeskyWorkspace::analyze(spd.pattern()).unwrap();
    chol_ws.factor(spd.as_view(), &mut ctx).unwrap();
    assert!(chol_ws.current().is_some());
    assert!(
        chol_ws
            .factor(spd.pattern().filled(-1.0).as_view(), &mut ctx)
            .is_err()
    );
    assert!(chol_ws.current().is_none());

    // ILU0 / ILUT negative or non-finite shift/drop tolerances return InvalidOption.
    for bad in [-0.1_f64, f64::NAN, f64::INFINITY] {
        assert_eq!(
            Ilu0Preconditioner::factor_with_diag_shift(spd.as_view(), bad).unwrap_err(),
            SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            }
        );
        assert_eq!(
            IlutPreconditioner::factor(
                spd.as_view(),
                IlutOptions {
                    drop_tol: bad,
                    ..IlutOptions::default()
                },
            )
            .unwrap_err(),
            SolveError::InvalidOption {
                name: "drop_tol",
                requirement: "finite and nonnegative",
            }
        );
        assert_eq!(
            IlutPreconditioner::factor(
                spd.as_view(),
                IlutOptions {
                    diag_shift: bad,
                    ..IlutOptions::default()
                },
            )
            .unwrap_err(),
            SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            }
        );
    }
}
