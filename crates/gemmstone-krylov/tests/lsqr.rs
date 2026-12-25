//! Tests for rectangular matrix-free `Lsqr` and `Lsmr` least-squares solvers.

use gemmstone_core::{
    Accum, Complex64, ConjTrans, Executor, FnLinOp, LinOp, MatrixView, MemBuffer, MemStack,
    VectorView, VectorViewMut,
};
use gemmstone_krylov::{Lsmr, Lsqr, LsqrOptions, LsqrStopReason, norm2};
use gemmstone_matrix::Mat;

fn dense_matvec<T: gemmstone_core::KernelScalar>(
    a: MatrixView<'_, T>,
    trans: ConjTrans,
    x: &[T],
) -> Vec<T> {
    let (out_len, _) = a.shape_for(trans);
    let mut y = vec![T::ZERO; out_len];
    let mut buf = MemBuffer::new(a.apply_block_scratch_req(trans, 1, Executor::Seq));

    a.apply_trans(
        trans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        T::ONE,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    y
}

#[test]
fn lsqr_and_lsmr_solve_overdetermined_incompatible_real_least_squares() {
    let m = 24usize;
    let n = 8usize;
    let a = Mat::from_fn(m, n, |i, j| {
        let t = (i as f64 + 1.0) / (m as f64);
        t.powi(j as i32) + if i % n == j { 1.5 } else { 0.0 }
    });
    let b: Vec<f64> = (0..m).map(|i| (i as f64 * 0.37).sin() + 0.5).collect();

    let opts = LsqrOptions::<f64>::default()
        .with_tol(1e-12)
        .with_max_iterations(200);

    let (x_lsqr, out_lsqr) =
        Lsqr::solve_with_outcome(&a.view(), VectorView::from_slice(&b), opts, Executor::Seq)
            .unwrap();
    let (x_lsmr, out_lsmr) =
        Lsmr::solve_with_outcome(&a.view(), VectorView::from_slice(&b), opts, Executor::Seq)
            .unwrap();

    assert!(out_lsqr.is_converged());
    assert!(out_lsmr.is_converged());
    assert_eq!(out_lsqr.reason, LsqrStopReason::LeastSquares);
    assert_eq!(out_lsmr.reason, LsqrStopReason::LeastSquares);

    for (x, out) in [(&x_lsqr, out_lsqr), (&x_lsmr, out_lsmr)] {
        let ax = dense_matvec(a.view(), ConjTrans::NoTrans, x.as_slice());
        let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
        let at_r = dense_matvec(a.view(), ConjTrans::ConjTrans, &r);

        let true_r_norm = norm2(&r);
        let true_ar_norm = norm2(&at_r);

        assert!((true_r_norm - out.r_norm).abs() < 1e-10 * true_r_norm.max(1.0));
        assert!(true_ar_norm < 1e-10 * out.a_norm * true_r_norm);
    }

    let diff: Vec<f64> = x_lsqr
        .as_slice()
        .iter()
        .zip(x_lsmr.as_slice())
        .map(|(u, v)| u - v)
        .collect();
    assert!(norm2(&diff) < 1e-10);
}

#[test]
fn lsqr_and_lsmr_find_minimum_norm_solution_for_underdetermined_system() {
    let m = 5usize;
    let n = 14usize;
    let a = Mat::from_fn(m, n, |i, j| {
        if i == j {
            3.0
        } else {
            ((i * 7 + j * 3) as f64 * 0.4).cos() * 0.25
        }
    });
    let b: Vec<f64> = (0..m).map(|i| (i + 1) as f64 * 1.25 - 2.0).collect();

    let opts = LsqrOptions::<f64>::default()
        .with_tol(1e-12)
        .with_max_iterations(200);

    let (x_lsqr, out_lsqr) =
        Lsqr::solve_with_outcome(&a.view(), VectorView::from_slice(&b), opts, Executor::Seq)
            .unwrap();
    let (x_lsmr, out_lsmr) =
        Lsmr::solve_with_outcome(&a.view(), VectorView::from_slice(&b), opts, Executor::Seq)
            .unwrap();

    assert!(out_lsqr.is_converged());
    assert!(out_lsmr.is_converged());

    // Minimum-norm solution lies in range(A^T), so x = A^T y and ||A x - b|| ~ 0,
    // and both solvers must match each other to high precision.
    for x in [&x_lsqr, &x_lsmr] {
        let ax = dense_matvec(a.view(), ConjTrans::NoTrans, x.as_slice());
        let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
        assert!(norm2(&r) < 1e-11 * norm2(&b));
    }

    let diff: Vec<f64> = x_lsqr
        .as_slice()
        .iter()
        .zip(x_lsmr.as_slice())
        .map(|(u, v)| u - v)
        .collect();
    assert!(norm2(&diff) < 1e-10 * norm2(x_lsqr.as_slice()));
}

#[test]
fn lsqr_and_lsmr_tikhonov_damping_and_complex_matrix_free_operator() {
    let m = 12usize;
    let n = 6usize;
    let a = Mat::from_fn(m, n, |i, j| {
        let re = if i == j {
            2.5
        } else {
            ((i + 2 * j) as f64 * 0.5).sin() * 0.4
        };
        let im = ((3 * i + j) as f64 * 0.3).cos() * 0.35;
        Complex64::new(re, im)
    });
    let b: Vec<Complex64> = (0..m)
        .map(|i| Complex64::new((i as f64 * 0.7).cos(), (i as f64 * 0.4).sin()))
        .collect();

    let a_fwd = a.clone();
    let a_adj = a.clone();
    let op = FnLinOp::new(m, n, move |x, mut y| {
        for r in 0..m {
            let mut sum = Complex64::new(0.0, 0.0);
            for c in 0..n {
                sum += a_fwd[(r, c)] * x[c];
            }
            y[r] = sum;
        }
        Ok(())
    })
    .with_adjoint(move |x, mut y| {
        for c in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for r in 0..m {
                sum += a_adj[(r, c)].conj() * x[r];
            }
            y[c] = sum;
        }
        Ok(())
    });

    let damp = 0.75_f64;
    let opts = LsqrOptions::<f64>::default()
        .with_tol(1e-12)
        .with_damp(damp)
        .with_max_iterations(200);

    let (x_lsqr, out_lsqr) =
        Lsqr::solve_with_outcome(&op, VectorView::from_slice(&b), opts, Executor::Seq).unwrap();
    let (x_lsmr, out_lsmr) =
        Lsmr::solve_with_outcome(&op, VectorView::from_slice(&b), opts, Executor::Seq).unwrap();

    assert!(out_lsqr.is_converged());
    assert!(out_lsmr.is_converged());

    // Normal equations of damped complex least-squares: Aᴴ (b - A x) - λ² x == 0.
    for (x, out) in [(&x_lsqr, out_lsqr), (&x_lsmr, out_lsmr)] {
        let ax = dense_matvec(a.view(), ConjTrans::NoTrans, x.as_slice());
        let r: Vec<Complex64> = b.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect();
        let ah_r = dense_matvec(a.view(), ConjTrans::ConjTrans, &r);
        let normal_res: Vec<Complex64> = ah_r
            .iter()
            .zip(x.as_slice())
            .map(|(&gi, &xi)| gi - xi * Complex64::new(damp * damp, 0.0))
            .collect();

        let aug_r_norm = norm2(&r).hypot(damp * norm2(x.as_slice()));
        assert!((aug_r_norm - out.r_norm).abs() < 1e-10 * aug_r_norm.max(1.0));
        assert!(norm2(&normal_res) < 1e-10 * out.a_norm * aug_r_norm);
        assert!(out.ar_norm.abs() < 1e-9 * out.a_norm * aug_r_norm);
    }
}

#[test]
fn lsqr_and_lsmr_handle_zero_rhs_and_rank_deficient_system() {
    let m = 8usize;
    let n = 6usize;
    // Rank-2 matrix: sum of two outer products.
    let a = Mat::from_fn(m, n, |i, j| {
        let u1 = (i + 1) as f64;
        let v1 = (j + 1) as f64;
        let u2 = ((i as f64) * 0.5).sin();
        let v2 = ((j as f64) * 0.7).cos();
        u1 * v1 + u2 * v2
    });

    let zero_b = vec![0.0_f64; m];
    let opts = LsqrOptions::<f64>::default().with_tol(1e-12);

    let (x0, out0) = Lsqr::solve_with_outcome(
        &a.view(),
        VectorView::from_slice(&zero_b),
        opts,
        Executor::Seq,
    )
    .unwrap();
    assert!(out0.is_converged());
    assert_eq!(out0.reason, LsqrStopReason::ZeroRhs);
    assert_eq!(norm2(x0.as_slice()), 0.0);

    let (x0_lsmr, out0_lsmr) = Lsmr::solve_with_outcome(
        &a.view(),
        VectorView::from_slice(&zero_b),
        opts,
        Executor::Seq,
    )
    .unwrap();
    assert!(out0_lsmr.is_converged());
    assert_eq!(out0_lsmr.reason, LsqrStopReason::ZeroRhs);
    assert_eq!(norm2(x0_lsmr.as_slice()), 0.0);

    // Compatible RHS in column space of rank-2 A.
    let x_seed = vec![1.0_f64, -2.0, 0.5, 1.5, -0.5, 2.0];
    let b = dense_matvec(a.view(), ConjTrans::NoTrans, &x_seed);

    let x_lsqr = Lsqr::solve(&a.view(), VectorView::from_slice(&b), opts, Executor::Seq).unwrap();
    let x_lsmr = Lsmr::solve(&a.view(), VectorView::from_slice(&b), opts, Executor::Seq).unwrap();

    for x in [&x_lsqr, &x_lsmr] {
        let ax = dense_matvec(a.view(), ConjTrans::NoTrans, x.as_slice());
        let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
        assert!(norm2(&r) < 1e-10 * norm2(&b));
        // Minimum-norm solution must have norm <= seed norm.
        assert!(norm2(x.as_slice()) <= norm2(&x_seed) + 1e-10);
    }
}
