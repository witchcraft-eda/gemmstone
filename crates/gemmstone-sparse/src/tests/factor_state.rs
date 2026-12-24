//! Sparse numeric state, plan ownership and mixed precision range regressions.
use crate::{Executor::Seq, *};
use gemmstone_krylov::IterativeOptions;

fn csc(n: usize, extra: &[(usize, usize, f64)]) -> CompressedMat<f64> {
    let mut a = Coo::new(n, n);
    for i in 0..n {
        a.push(i, i, 2.0);
    }
    for &(r, c, v) in extra {
        a.push(r, c, v);
    }
    a.compile_csc().unwrap().0
}

#[test]
fn lu_rejects_lost_pivot_quotients_for_blocks_and_batched_rhs() {
    let options = LuOptions::default();
    for mut a in [csc(1, &[]), csc(2, &[(0, 1, -1.), (1, 0, 1.)])] {
        let n = a.nrows();
        a.values_mut()[0] = 1e300;
        *a.values_mut().last_mut().unwrap() = 1e300;
        let mut mem = MemBuffer::new(SymbolicLu::<usize>::analyze_scratch_req(n, Seq));
        let plan = SymbolicLu::analyze(a.pattern(), options.symbolic, Seq, MemStack::new(&mut mem))
            .unwrap();
        let mut mem = MemBuffer::new(plan.factor_scratch_req::<f64>(Seq));
        let lu = NumericLu::factor(
            a.as_view(),
            &plan,
            options.numeric,
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
        for nrhs in [1, 8] {
            let mut mem = MemBuffer::new(plan.solve_scratch_req::<f64>(nrhs, Seq));
            for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let mut rhs = vec![1e-24; n * nrhs];
                let result = lu.solve_in_place(
                    &plan,
                    MatrixViewMut::from_row_major(&mut rhs, n, nrhs).unwrap(),
                    mode,
                    Seq,
                    MemStack::new(&mut mem),
                );
                assert_eq!(result, Err(SolveError::OutOfRange));
                assert!(rhs.iter().all(|&b| b == 1e-24));
            }
        }
    }
}

fn natural(a: &CompressedMat<f64>) -> SymbolicCholesky {
    SymbolicCholesky::analyze(
        a.pattern(),
        CholeskyOptions {
            ordering: Ordering::Natural,
        },
        Seq,
        MemStack::new(&mut []),
    )
    .unwrap()
}

fn pcg_check(b: f64) {
    let mut a = csc(1, &[]);
    a.values_mut()[0] = 1.;
    let mut x = [0.];
    let outcome = MixedPcg::solve(
        a.as_view(),
        VectorView::from_slice(&[b]),
        VectorViewMut::from_slice(&mut x),
        MixedPcgPreconditioner::Jacobi,
        IterativeOptions::default(),
    )
    .unwrap();
    assert!(
        outcome.is_converged() && outcome.residual().is_finite() && (x[0] / b - 1.).abs() < 1e-8,
        "observed b={b:e}, x={x:?}, {outcome:?}"
    );
}
#[test]
fn pcg_huge() {
    pcg_check(1e200)
}
#[test]
fn pcg_tiny() {
    pcg_check(1e-200);
    pcg_check(f64::from_bits(1))
}

macro_rules! check_symmetric {
    ($failed:ident, $wrong:ident, $solver:ident) => {
        #[test]
        fn $failed() {
            let mut a = csc(2, &[]);
            let plan = natural(&a);
            let mut mem = MemBuffer::new(
                plan.factor_scratch_req::<f64>(Seq)
                    .or(plan.solve_scratch_req::<f64>(1, Seq)),
            );
            let mut lu = $solver::factor(a.as_view(), &plan, Seq, MemStack::new(&mut mem)).unwrap();
            a.values_mut().copy_from_slice(&[4., 0.]);
            assert!(
                lu.refactor(a.as_view(), &plan, Seq, MemStack::new(&mut mem))
                    .is_err()
            );
            let mut x = [2.; 2];
            let solved = lu.solve_vec_in_place(
                &plan,
                VectorViewMut::from_slice(&mut x),
                Seq,
                MemStack::new(&mut mem),
            );
            assert_eq!(solved, Err(SolveError::InvalidFactorization));
            assert!(!lu.is_valid());
            assert_eq!(x, [2., 2.]);
            assert_eq!(
                lu.estimate_rcond_1(&plan, 2., Seq, MemStack::new(&mut [])),
                Err(SolveError::InvalidFactorization)
            );
            a.values_mut()[1] = 2.;
            lu.refactor(a.as_view(), &plan.clone(), Seq, MemStack::new(&mut mem))
                .unwrap();
            assert!(lu.is_valid());
            lu.solve_vec_in_place(
                &plan,
                VectorViewMut::from_slice(&mut x),
                Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
            assert!((x[0] - 0.5).abs() < 1e-12 && (x[1] - 1.).abs() < 1e-12);
        }
        #[test]
        fn $wrong() {
            let a = csc(3, &[(0, 1, 1.)]);
            let b = csc(3, &[(0, 2, 1.)]);
            let plan = natural(&a);
            let other = natural(&b);
            assert_eq!(plan.l_nnz(), other.l_nnz());
            let mut mem = MemBuffer::new(
                plan.factor_scratch_req::<f64>(Seq)
                    .or(other.solve_scratch_req::<f64>(1, Seq)),
            );
            let mut lu = $solver::factor(a.as_view(), &plan, Seq, MemStack::new(&mut mem)).unwrap();
            let mut x = [3., 3., 2.];
            let solved = lu.solve_vec_in_place(
                &other,
                VectorViewMut::from_slice(&mut x),
                Seq,
                MemStack::new(&mut mem),
            );
            assert_eq!(solved, Err(SolveError::SymbolicMismatch));
            assert_eq!(x, [3., 3., 2.]);
            assert_eq!(
                lu.refactor(b.as_view(), &other, Seq, MemStack::new(&mut mem)),
                Err(SolveError::SymbolicMismatch)
            );
            lu.solve_vec_in_place(
                &plan.clone(),
                VectorViewMut::from_slice(&mut x),
                Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
            assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
        }
    };
}
check_symmetric!(cholesky_failed_refactor, cholesky_wrong_plan, RawCholesky);
check_symmetric!(ldlt_failed_refactor, ldlt_wrong_plan, RawLdlt);

#[test]
fn cholesky_rejects_conflicting_triangles() {
    let a = csc(2, &[(0, 1, 1.), (1, 0, 9.)]);
    let sym = natural(&a);
    let mut mem = MemBuffer::new(sym.factor_scratch_req::<f64>(Seq));
    let fact = RawCholesky::factor(a.as_view(), &sym, Seq, MemStack::new(&mut mem));
    assert!(matches!(fact, Err(SolveError::NotHermitian)));
    let good = csc(2, &[(0, 1, 1.), (1, 0, 1.)]);
    let mut ldlt = RawLdlt::factor(good.as_view(), &sym, Seq, MemStack::new(&mut mem)).unwrap();
    assert_eq!(
        ldlt.refactor(a.as_view(), &sym, Seq, MemStack::new(&mut mem)),
        Err(SolveError::NotHermitian)
    );
    assert!(ldlt.is_valid() && ldlt.is_positive_definite());
}

#[test]
fn symmetric_ordering_reports_effective_policy() {
    let a = csc(3, &[]);
    let plan = SymbolicCholesky::analyze(
        a.pattern(),
        CholeskyOptions {
            ordering: Ordering::Colamd,
        },
        Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(plan.ordering(), Ordering::Amd);
}

#[test]
fn ilu0_failed_refactor() {
    let mut a = csc(2, &[]);
    let mut ws = Ilu0Preconditioner::factor(a.as_view())
        .unwrap()
        .into_workspace();
    a.values_mut().copy_from_slice(&[4., 0.]);
    let mut mem = MemBuffer::new(Ilu0Preconditioner::<f64>::refactor_scratch_req(2));
    assert!(ws.factor(a.as_view(), MemStack::new(&mut mem)).is_err());
    let mut x = [0.; 2];
    a.values_mut()[1] = 2.;
    let lu = ws.factor(a.as_view(), MemStack::new(&mut mem)).unwrap();
    lu.apply(
        VectorView::from_slice(&[2., 2.]),
        VectorViewMut::from_slice(&mut x),
        Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(x, [0.5, 1.]);
}
