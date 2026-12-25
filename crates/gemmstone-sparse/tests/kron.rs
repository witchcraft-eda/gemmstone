//! Integration tests for `KronWorkspace` Schur complement condensation, RHS reduction, and
//! interior solution recovery.

use gemmstone_dense::{Col, Lu};
use gemmstone_sparse::{Coo, KronWorkspace, SolveError};
#[test]
fn nonsymmetric_condensation_and_recovery_match_full_lu() {
    let mut coo = Coo::<f64, u32>::new(4, 4);
    for (i, row) in [
        [7., 1., -2., 0.],
        [2., 6., 0., 1.],
        [0., -3., 5., 1.],
        [3., 1., 2., 8.],
    ]
    .iter()
    .enumerate()
    {
        for (j, &v) in row.iter().enumerate() {
            if v != 0. {
                coo.push(i, j, v);
            }
        }
    }
    let (a, _) = coo.compile_csc().unwrap();
    let full = Lu::new(a.as_view().to_dense().view()).unwrap();
    let mut ws = KronWorkspace::analyze(a.pattern(), &[3, 1]).unwrap();
    let mut k = ws.condense(a.as_view()).unwrap();
    let reduced = Lu::new(k.schur()).unwrap();
    for b in [[1., 2., 3., 4.], [0., 4., 1., -2.]] {
        let mut r = [0.; 2];
        k.reduce_rhs(&b, &mut r).unwrap();
        let x = reduced.solve_vec(Col::from_vec(r.to_vec()).view()).unwrap();
        let mut out = [0.; 4];
        k.recover(&b, x.as_slice(), &mut out).unwrap();
        let expected = full.solve_vec(Col::from_vec(b.to_vec()).view()).unwrap();
        for i in 0..4 {
            assert!((expected[i] - out[i]).abs() < 1e-13)
        }
    }
    assert!(a.pattern().bind(Vec::<f64>::new()).is_err());
    assert!(ws.condense(a.pattern().filled(0.).as_view()).is_err());
    assert!(ws.condense(a.as_view()).is_ok());
    assert!(KronWorkspace::<f64, _>::analyze(a.pattern(), &[1, 1]).is_err());
    assert!(KronWorkspace::<f64, _>::analyze(a.pattern(), &[4]).is_err());
}

#[test]
fn ports_only_and_interior_only() {
    let mut a = Coo::<f64>::new(2, 2);
    a.push(0, 0, 2.);
    a.push(1, 1, 3.);
    let (a, _) = a.compile_csc().unwrap();
    let mut ws = KronWorkspace::analyze(a.pattern(), &[1, 0]).unwrap();
    let mut k = ws.condense(a.as_view()).unwrap();
    assert_eq!(k.schur()[(0, 0)], 3.);
    let mut out = [0.; 2];
    k.reduce_rhs(&[2., 3.], &mut out).unwrap();
    assert_eq!(out, [3., 2.]);
    let mut ws = KronWorkspace::analyze(a.pattern(), &[]).unwrap();
    let mut k = ws.condense(a.as_view()).unwrap();
    k.recover(&[2., 3.], &[], &mut out).unwrap();
    assert_eq!(out, [1., 1.]);
    assert!(matches!(
        ws.condense(a.pattern().filled(f64::NAN).as_view()),
        Err(SolveError::NonFinite)
    ));
}
