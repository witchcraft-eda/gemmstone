use crate::{Major, SolveError};
use gemmstone_core::NumericError;

use super::SparseQr;

#[test]
fn empty_rows_do_not_require_storage_or_change_rank() {
    let pattern =
        crate::CompressedPattern::new(Major::Col, isize::MAX as usize, 1, vec![0usize, 1], vec![0])
            .unwrap();
    let a = pattern.filled(1.0);
    SparseQr::new(a.as_view()).unwrap();
}

#[test]
fn invalid_rhs_preserves_output() {
    let pattern =
        crate::CompressedPattern::new(Major::Col, 3, 1, vec![0usize, 1], vec![1]).unwrap();
    let a = pattern.filled(2.0);
    let qr = SparseQr::new(a.as_view()).unwrap();
    let mut x = [42.0];
    assert!(matches!(
        qr.solve_into(&[1., 4., f64::NAN], &mut x),
        Err(SolveError::NonFinite)
    ));
    assert_eq!(x, [42.0]);

    assert_eq!(qr.solve_into(&[3., 4., 4.], &mut x).unwrap(), 5.);
    assert_eq!(x, [2.]);
}

#[test]
fn inconsistent_constraints_and_repeated_rhs() {
    let mut c = crate::Coo::<f64>::new(3, 2);

    for (i, j) in [(0, 0), (1, 1), (2, 0), (2, 1)] {
        c.push(i, j, 1.0);
    }

    let matrix = c.compile_csc().unwrap().0;
    let f = SparseQr::new(matrix.as_view()).unwrap();
    let mut x = [0.0; 2];
    let residual = f.solve_into(&[1.0, 2.0, 6.0], &mut x).unwrap();
    assert!((residual - 3.0_f64.sqrt()).abs() < 1e-14);
    assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
    assert!(f.solve_into(&[2.0, 3.0, 5.0], &mut x).unwrap() < 1e-14);
    assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);

    let mut c = crate::Coo::<f64>::new(2, 2);

    for i in 0..2 {
        for j in 0..2 {
            c.push(i, j, 1.0);
        }
    }

    assert!(matches!(
        SparseQr::new(c.compile_csc().unwrap().0.as_view()),
        Err(SolveError::Numeric(NumericError::RankDeficient {
            rank: 1,
            expected: 2
        }))
    ));
}

#[test]
fn sparse_qr_rejects_silent_solution_underflow_with_out_of_range() {
    let mut c = crate::Coo::<f64>::new(2, 2);
    c.push(0, 0, 1e200);
    c.push(1, 1, 1.0);
    let matrix = c.compile_csc().unwrap().0;
    let qr = SparseQr::new(matrix.as_view()).unwrap();
    let mut x = [0.0_f64; 2];
    assert_eq!(
        qr.solve_into(&[1e-200, 1.0], &mut x),
        Err(SolveError::OutOfRange)
    );
}

#[test]
fn colamd_sparse_qr_solves_overdetermined_arrowhead_mesh_accurately() {
    let n = 40usize;
    let m = 2 * n;
    let mut coo = crate::Coo::<f64, u32>::new(m, n);

    for i in 0..n {
        coo.push(i, i, 3.0 + (i % 5) as f64);

        if i > 0 {
            coo.push(i, 0, 0.5);
            coo.push(n + i, i, 1.0);
            coo.push(n + i, i - 1, -0.25);
        } else {
            coo.push(n, 0, 2.0);
        }
    }

    let (mat, _) = coo.compile_csr().unwrap();
    let qr = SparseQr::new(mat.as_view()).unwrap();
    assert_eq!(qr.nrows(), m);
    assert_eq!(qr.ncols(), n);
    assert!(
        qr.r_nnz() < 200,
        "expected COLAMD to prevent dense arrowhead fill, got r_nnz={}",
        qr.r_nnz()
    );

    let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i as f64)).collect();
    let mut b = vec![0.0_f64; m];
    crate::spmv(
        mat.as_view(),
        gemmstone_core::ConjTrans::NoTrans,
        gemmstone_core::VectorView::from_slice(&x_true),
        gemmstone_core::VectorViewMut::from_slice(&mut b),
        gemmstone_core::Accum::Replace,
        1.0,
    )
    .unwrap();

    let mut x = vec![0.0_f64; n];
    let res = qr.solve_into(&b, &mut x).unwrap();
    assert!(res < 1e-12, "exact RHS residual={res:e}");

    for i in 0..n {
        assert!((x[i] - x_true[i]).abs() < 1e-12, "i={i}");
    }
}
