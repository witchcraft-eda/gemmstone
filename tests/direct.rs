//! Integration tests verifying dense and sparse direct factorizations,
//! shared checked solves and preconditioning, scratch-overflow preservation,
//! prepared `SolveWorkspace` validation, and sparse transpose solves.

#![cfg(all(feature = "dense", feature = "sparse"))]
use gemmstone::sparse::{SparseCholeskyWorkspace, SparseLdltWorkspace, SymbolicCholesky};
use gemmstone::{
    Cholesky, ConjTrans, Coo, Executor::Seq, Factorization, Lu, Mat, MemBuffer, MemStack,
    Preconditioner, Scratch, Side, SolveError, SparseLuWorkspace, StackReq, mat,
};

fn verify(f: &impl Factorization<f64>) {
    let mut b = MemBuffer::new(StackReq::EMPTY);
    let rhs = mat![[4., 6.], [6., 12.]];
    let mut x = Mat::zeros(2, 2);
    let mut scratch = Scratch::Growable(&mut b);
    f.as_preconditioner()
        .apply_block(
            ConjTrans::ConjTrans,
            rhs.view(),
            x.view_mut(),
            Seq,
            scratch.try_as_stack(f.solve_scratch_req(2, Seq)).unwrap(),
        )
        .unwrap();
    let expected = mat![[2., 3.], [2., 4.]];
    for r in 0..2 {
        for c in 0..2 {
            assert!((expected[(r, c)] - x[(r, c)]).abs() < 1e-12);
        }
    }
    if f.solve_scratch_req(2, Seq).size_bytes() > 0 {
        let mut y = rhs.clone();
        assert!(matches!(
            f.solve_with_scratch(
                y.view_mut(),
                ConjTrans::NoTrans,
                Seq,
                Scratch::Fixed(MemStack::new(&mut []))
            ),
            Err(SolveError::InsufficientScratch { .. })
        ));
        assert_eq!(y, rhs);
    }
}
#[test]
fn direct_factors_share_checked_solves_and_preconditioning() {
    let a = mat![[2., 0.], [0., 3.]];
    verify(&Lu::new(a.view()).unwrap());
    verify(&Cholesky::new(a.view(), Side::Lower).unwrap());
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 2.);
    coo.push(1, 1, 3.);
    let (a, _) = coo.compile_csc().unwrap();
    let mut b = MemBuffer::new(StackReq::EMPTY);
    let mut lu = SparseLuWorkspace::analyze(a.pattern()).unwrap();
    verify(lu.factor(a.as_view(), &mut b).unwrap());
    let sym = SymbolicCholesky::new(a.pattern()).unwrap();
    verify(
        SparseCholeskyWorkspace::new(&sym)
            .factor(a.as_view(), (Seq, &mut b))
            .unwrap(),
    );
    verify(
        SparseLdltWorkspace::new(&sym)
            .factor(a.as_view(), (Seq, &mut b))
            .unwrap(),
    );

    // SparseLdlt::new handles zero-diagonal saddle-point / MNA systems automatically.
    let mut saddle = Coo::<f64, u32>::new(2, 2);
    saddle.push(0, 0, 2.0);
    saddle.push(0, 1, 1.0);
    saddle.push(1, 0, 1.0);
    saddle.push(1, 1, 0.0);
    let (saddle, _) = saddle.compile_csc().unwrap();
    let ldlt = gemmstone::sparse::SparseLdlt::new(saddle.as_view()).unwrap();
    let x = ldlt
        .solve_vec(gemmstone::VectorView::from_slice(&[3.0, 1.0]))
        .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-13 && (x[1] - 1.0).abs() < 1e-13);
}

#[test]
fn prepared_solves_check_storage_before_modifying_the_destination() {
    use gemmstone::DirectWorkspace;

    let a = mat![[2.0_f64, 0.0], [0.0, 4.0]];
    let mut solver = gemmstone::LuWorkspace::new().into_solver(Seq);
    let mut output = [0.; 2];
    solver
        .factor_and_solve_into(a.view(), &[6., 8.], &mut output)
        .unwrap();
    assert_eq!(output, [3., 2.]);
    let (mut ws, mut ctx) = solver.into_parts();
    let factor = ws.factor(a.view(), &mut ctx).unwrap();
    let req = factor.solve_scratch_req(1, Seq);
    let mut solve = gemmstone::SolveWorkspace::prepared(Seq, req).unwrap();
    solve.solve_into(factor, &[2., 4.], &mut output).unwrap();
    assert_eq!(output, [1., 1.]);
    let mut short = gemmstone::SolveWorkspace::prepared(Seq, StackReq::EMPTY).unwrap();
    if req.size_bytes() != 0 {
        assert!(matches!(
            short.solve_into(factor, &[6., 8.], &mut output),
            Err(SolveError::InsufficientScratch { .. })
        ));
        assert_eq!(output, [1., 1.]);
    }

    // Verify sparse transpose convenience solves match A^T * x = b.
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 2.0);
    coo.push(0, 1, 3.0);
    coo.push(1, 1, 4.0);
    let (sp, _) = coo.compile_csc().unwrap();
    let slu = gemmstone::SparseLu::new(sp.as_view()).unwrap();
    let x = slu
        .solve_vec_trans(
            ConjTrans::Trans,
            gemmstone::VectorView::from_slice(&[2.0, 11.0]),
        )
        .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-13 && (x[1] - 2.0).abs() < 1e-13);
    let xm = slu
        .solve_trans(ConjTrans::Trans, mat![[2.0], [11.0]].view())
        .unwrap();
    assert!((xm[(0, 0)] - 1.0).abs() < 1e-13 && (xm[(1, 0)] - 2.0).abs() < 1e-13);
}
