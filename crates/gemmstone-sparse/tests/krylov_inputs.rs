//! Validate inputs even when the initial residual is already zero.
use gemmstone_krylov::{
    BiCgStab, Cg, Fgmres, FlexibleCg, Gmres, IterativeOptions, IterativeOutcome, KrylovMethod,
    TerminationReason,
};
use gemmstone_sparse::{
    Coo, Executor::Seq, IdentityPreconditioner, LinOp, MemBuffer, MemStack, SolveError, VectorView,
    VectorViewMut,
};

#[test]
fn an_empty_column_cannot_hide_a_nonfinite_guess() {
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 1.);
    let (a, _) = coo.compile_csc().unwrap();
    let id = IdentityPreconditioner::new(2);
    let opts = IterativeOptions::default();
    let mut mem = MemBuffer::new(
        Gmres::scratch_req(&a, &id, opts.restart, Seq)
            .or(BiCgStab::scratch_req(&a, &id, Seq))
            .or(Cg::scratch_req(&a, &id, Seq))
            .or(FlexibleCg::scratch_req(&a, &id, Seq))
            .or(Fgmres::scratch_req(&a, &id, opts.restart, Seq)),
    );
    for method in [
        KrylovMethod::Gmres,
        KrylovMethod::BiCgStab,
        KrylovMethod::Cg,
        KrylovMethod::FlexibleCg,
        KrylovMethod::Fgmres,
    ] {
        let mut x = [1., f64::NAN];
        let out = method
            .prepare(&a, &id, opts)
            .unwrap()
            .solve_in_place(
                VectorView::from_slice(&[1., 0.]),
                VectorViewMut::from_slice(&mut x),
                Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        assert!(matches!(
            out,
            IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                ..
            }
        ));
    }
}

#[test]
fn fgmres_checks_both_views_and_preconditioner() {
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 1.);
    coo.push(1, 1, 1.);
    let (a, _) = coo.compile_csc().unwrap();
    let opts = IterativeOptions::default();
    let mut mem = MemBuffer::new(Fgmres::scratch_req(
        &a,
        &IdentityPreconditioner::new(2),
        opts.restart,
        Seq,
    ));
    for (dim, b_len, x_len) in [(1, 2, 2), (2, 1, 2), (2, 2, 1)] {
        let mut x = [1., 0.];
        let result = Fgmres::solve_in_place(
            &a,
            &IdentityPreconditioner::new(dim),
            VectorView::from_slice(&[1., 0.][..b_len]),
            VectorViewMut::from_slice(&mut x[..x_len]),
            opts,
            Seq,
            MemStack::new(&mut mem),
        );
        assert!(matches!(
            result,
            Err(SolveError::DimensionMismatch {
                expected: (2, 1),
                actual: (1, 1)
            })
        ));
    }
}

#[test]
fn crossed_exponents_do_not_trigger_false_preconditioner_rejection() {
    use gemmstone_krylov::Minres;
    use gemmstone_sparse::{Accum, Executor, Preconditioner};

    // A matrix-free SPD operator D², and its exact inverse D⁻². The diagonal
    // of D² exceeds double precision in both directions. Every application
    // here has representable inputs, intermediate vectors and outputs.
    struct Diagonal([f64; 4]);
    impl LinOp<f64> for Diagonal {
        fn nrows(&self) -> usize {
            4
        }
        fn ncols(&self) -> usize {
            4
        }
        fn apply(
            &self,
            x: VectorView<'_, f64>,
            mut y: VectorViewMut<'_, f64>,
            accum: Accum,
            alpha: f64,
            _: Executor<'_>,
            _: &mut MemStack,
        ) -> Result<(), gemmstone_core::SolveError> {
            if accum == Accum::Replace {
                y.fill(0.0);
            }
            for (i, &d) in self.0.iter().enumerate() {
                y[i] += alpha * (x[i] * d * d);
            }
            Ok(())
        }
    }
    impl Preconditioner<f64> for Diagonal {
        fn dim(&self) -> usize {
            4
        }
        fn apply(
            &self,
            r: VectorView<'_, f64>,
            mut z: VectorViewMut<'_, f64>,
            _: Executor<'_>,
            _: &mut MemStack,
        ) -> Result<(), gemmstone_core::SolveError> {
            for (i, &d) in self.0.iter().enumerate() {
                z[i] = r[i] / d / d;
            }
            Ok(())
        }
    }
    let large = 2.0_f64.powi(600);
    let small = 2.0_f64.powi(-600);
    let a = Diagonal([large, small, large, small]);
    let mut scratch = MemBuffer::new(
        Cg::scratch_req(&a, &a, Seq)
            .or(FlexibleCg::scratch_req(&a, &a, Seq))
            .or(Minres::scratch_req(&a, &a, Seq)),
    );
    for method in [
        KrylovMethod::Cg,
        KrylovMethod::FlexibleCg,
        KrylovMethod::Minres,
    ] {
        let mut x = [0.0; 4];
        let out = method
            .prepare(&a, &a, IterativeOptions::default())
            .unwrap()
            .solve_in_place(
                VectorView::from_slice(&a.0),
                VectorViewMut::from_slice(&mut x),
                Seq,
                MemStack::new(&mut scratch),
            )
            .unwrap();
        assert!(out.is_converged(), "{out:?}");
        assert_eq!(out.iterations(), 1);
        assert_eq!(x, [small, large, small, large]);
    }
}
