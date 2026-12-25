//! Integration tests for `MixedPcg` and `PreparedMixedPcg` preconditioner reuse, diagnostics,
//! and matrix validation.

use gemmstone_krylov::{IterativeOptions, IterativeOutcome, TerminationReason};
use gemmstone_sparse::{
    Coo, MixedPcg, MixedPcgPreconditioner::*, SolveError, VectorView, VectorViewMut,
};

#[test]
fn rejected_outcome_retains_the_original_diagnostics() {
    let outcome = IterativeOutcome::NotConverged {
        reason: TerminationReason::MaxIterations,
        iterations: 1,
        last_residual: 0.25_f64,
    };
    let error = outcome.ensure_converged().unwrap_err();
    assert_eq!(error.iterations, 1);
    assert_eq!(error.reason, TerminationReason::MaxIterations);
    assert_eq!(error.last_residual, 0.25);
    let _: Box<dyn std::error::Error> = error.into();
}

#[test]
fn reused_preconditioners_handle_exact_starts_and_changed_right_hand_sides() {
    let mut coo = Coo::<f64>::new(2, 2);
    for (i, j, a) in [(0, 0, 4.), (1, 1, 3.), (1, 0, -1.), (0, 1, -1.)] {
        coo.push(i, j, a);
    }
    let (a, _) = coo.compile_csc().unwrap();
    for kind in [Jacobi, Ic0, Amg] {
        let mut plan = MixedPcg::prepare(a.as_view(), kind).unwrap();
        for (rhs, exact) in [([2., 5.], [1., 2.]), ([7., 1.], [2., 1.])] {
            let mut x = exact;
            for start in [exact, [0.; 2]] {
                x.copy_from_slice(&start);
                let result = plan
                    .solve(
                        VectorView::from_slice(&rhs),
                        VectorViewMut::from_slice(&mut x),
                        IterativeOptions::default(),
                    )
                    .unwrap();
                result.ensure_converged().unwrap();
                assert_eq!(result.iterations() == 0, start == exact);
                assert!((x[0] - exact[0]).abs() < 1e-7 && (x[1] - exact[1]).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn lazy_setup_still_validates_matrix_before_accepting_zero_residual() {
    for (a, err) in [
        (0., SolveError::not_positive_definite(0)),
        (f64::NAN, SolveError::NonFinite),
    ] {
        let mut coo = Coo::<f64>::new(1, 1);
        coo.push(0, 0, a);
        let (mat, _) = coo.compile_csc().unwrap();
        assert_eq!(
            MixedPcg::solve(
                mat.as_view(),
                VectorView::from_slice(&[0.]),
                VectorViewMut::from_slice(&mut [0.]),
                Jacobi,
                IterativeOptions::default()
            ),
            Err(err)
        );
    }
}
