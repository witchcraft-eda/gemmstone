//! Integration tests validating raw LU and pivoted QR factor metadata before mutating outputs.

use gemmstone_core::{Executor::Seq, MatrixViewMut, MemBuffer, MemStack};
use gemmstone_dense::{ConjTrans, Equilibration, Lu, Mat, SolveError, solve_with_factors_in_place};

fn raw_lu_solve(perm: &[usize]) {
    let factors = Mat::<f64>::identity(2);
    let mut x = [2., 3.];
    let mut mem = MemBuffer::new(Lu::<f64>::solve_scratch_req_for(2, 1, Seq));
    let result = solve_with_factors_in_place(
        factors.view(),
        perm,
        None,
        MatrixViewMut::from_row_major(&mut x, 2, 1).unwrap(),
        ConjTrans::NoTrans,
        Seq,
        MemStack::new(&mut mem),
    );
    assert_eq!(x, [2., 3.]);
    assert_eq!(result, Err(SolveError::InvalidFactorization));
}
#[test]
fn lu_duplicate_perm() {
    raw_lu_solve(&[0, 0])
}
#[test]
fn lu_out_of_bounds_perm() {
    raw_lu_solve(&[0, 2])
}

#[test]
fn lu_short_equilibration() {
    let factors = Mat::<f64>::identity(2);
    let mut x = [2., 3.];
    let mut mem = MemBuffer::new(Lu::<f64>::solve_scratch_req_for(2, 1, Seq));
    let eq = Equilibration {
        row_scales: vec![1.],
        col_scales: vec![1.; 2],
    };
    let result = solve_with_factors_in_place(
        factors.view(),
        &[0, 1],
        Some(&eq),
        MatrixViewMut::from_row_major(&mut x, 2, 1).unwrap(),
        ConjTrans::NoTrans,
        Seq,
        MemStack::new(&mut mem),
    );
    assert_eq!(x, [2., 3.]);
    assert!(matches!(result, Err(SolveError::DimensionMismatch { .. })));
}

#[test]
fn raw_pivoted_qr_validates_metadata_before_writing() {
    use gemmstone_dense::{ColPivQr, solve_col_piv_qr_least_squares_raw};
    let rhs = Mat::from_fn(2, 1, |i, _| [2., 3.][i]);
    let mut mem = MemBuffer::new(ColPivQr::<f64>::solve_scratch_req(2, 2, 1, Seq));
    let check = |diag: [f64; 2], tau: [f64; 2], perm: [usize; 2], error, mem: &mut MemBuffer| {
        let a = Mat::from_fn(2, 2, |i, j| if i == j { diag[i] } else { 0. });
        let mut x = [4., 5.];
        let result = solve_col_piv_qr_least_squares_raw(
            a.view(),
            &tau,
            &perm,
            rhs.view(),
            MatrixViewMut::from_row_major(&mut x, 2, 1).unwrap(),
            None,
            Seq,
            MemStack::new(mem),
        );
        assert_eq!(result, Err(error));
        assert_eq!(x, [4., 5.]);
    };
    for diag in [[1., 1.], [1., 0.], [0., 0.]] {
        for perm in [[0, 0], [0, 2], [0, usize::MAX]] {
            check(
                diag,
                [0.; 2],
                perm,
                SolveError::InvalidFactorization,
                &mut mem,
            );
        }
    }
    for diag in [[f64::NAN, 1.], [f64::NAN; 2], [1., f64::INFINITY]] {
        check(diag, [0.; 2], [0, 1], SolveError::NonFinite, &mut mem);
    }
    check(
        [0.; 2],
        [0., f64::NAN],
        [0, 1],
        SolveError::NonFinite,
        &mut mem,
    );
}

#[test]
fn col_piv_qr_prefix_rank_stops_at_first_subthreshold_pivot() {
    use gemmstone_dense::{ColPivQr, solve_col_piv_qr_least_squares_raw};

    // Non-monotone R diagonals [10.0, 0.0, 5.0] and [10.0, 1e-15, 5.0]:
    // prefix rank must stop at 1 so R_{11} never includes the zero/subthreshold pivot at index 1.
    for mid in [0.0_f64, 1.0e-15] {
        let mut factors = Mat::<f64>::zeros(3, 3);
        factors[(0, 0)] = 10.0;
        factors[(0, 1)] = 2.0;
        factors[(1, 1)] = mid;
        factors[(2, 2)] = 5.0;
        let tau = [0.0_f64; 3]; // Q = I
        let perm = [2usize, 0, 1];
        let rhs = Mat::from_row_major_vec(3, 1, vec![20.0_f64, 1.0, 5.0]).unwrap();
        let mut sol = Mat::<f64>::zeros(3, 1);
        let mut mem = MemBuffer::new(ColPivQr::<f64>::solve_scratch_req(3, 3, 1, Seq));

        let rank = solve_col_piv_qr_least_squares_raw(
            factors.view(),
            &tau,
            &perm,
            rhs.view(),
            sol.view_mut(),
            Some(1.0e-12),
            Seq,
            MemStack::new(&mut mem),
        )
        .expect("prefix rank truncation should exclude index 1 zero/tiny pivot");

        assert_eq!(rank, 1);
        // Basic rank-1 solution scatters Y_1[0] = 20.0 / 10.0 = 2.0 to perm[0] = 2.
        assert_eq!(sol[(0, 0)], 0.0);
        assert_eq!(sol[(1, 0)], 0.0);
        assert!((sol[(2, 0)] - 2.0).abs() < 1e-14);
    }

    // Wrong col_perm length returns DimensionMismatch.
    let factors = Mat::<f64>::identity(3);
    let rhs = Mat::<f64>::zeros(3, 1);
    let mut sol = Mat::<f64>::zeros(3, 1);
    let mut mem = MemBuffer::new(ColPivQr::<f64>::solve_scratch_req(3, 3, 1, Seq));
    assert!(matches!(
        solve_col_piv_qr_least_squares_raw(
            factors.view(),
            &[0.0; 3],
            &[0, 1],
            rhs.view(),
            sol.view_mut(),
            None,
            Seq,
            MemStack::new(&mut mem),
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));
}
