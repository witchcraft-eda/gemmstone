//! Integration tests for `SpdSolver` method dispatch and `Coo` Dirichlet/eliminated system
//! compilation.

use gemmstone_core::{Accum, Complex, ConjTrans, Magnitude, SolveError, VectorView, VectorViewMut};
use gemmstone_krylov::StoppingNorm;
use gemmstone_sparse::{CompressedMat, Coo, SpdMethod, SpdSolver, SpdSolverOptions, spmv};

fn build_2d_poisson_grid(nx: usize, ny: usize) -> (CompressedMat<f64, u32>, Vec<f64>) {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, 5 * n);
    let mut rhs = vec![0.0_f64; n];
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = 1.0e-2;
            if x > 0 {
                coo.push(u, u - 1, -1.0);
                diag += 1.0;
            }
            if x + 1 < nx {
                coo.push(u, u + 1, -1.0);
                diag += 1.0;
            }
            if y > 0 {
                coo.push(u, u - nx, -1.0);
                diag += 1.0;
            }
            if y + 1 < ny {
                coo.push(u, u + nx, -1.0);
                diag += 1.0;
            }
            coo.push(u, u, diag);
            rhs[u] = ((u as f64) * 0.13).sin() + 0.5;
        }
    }
    (coo.compile_csr().unwrap().0, rhs)
}

fn rel_inf_residual(mat: &CompressedMat<f64, u32>, rhs: &[f64], x: &[f64]) -> f64 {
    let n = rhs.len();
    let mut ax = vec![0.0_f64; n];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let r_inf = rhs
        .iter()
        .zip(&ax)
        .map(|(b, y)| (b - y).abs())
        .fold(0.0_f64, f64::max);
    let b_inf = rhs
        .iter()
        .map(|b| b.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    r_inf / b_inf
}

#[test]
fn coo_compile_eliminated_and_dirichlet_match_exact_reduced_system() {
    // 5-node 1D resistor chain with endpoints 0 (V=1.8) and 4 (V=0.0) pinned as Dirichlet nodes,
    // and duplicate triplets verifying compensated accumulation.
    let mut coo = Coo::<f64, u32>::new(5, 5);
    let edges = [
        (0, 1, 2.0),
        (1, 2, 3.0),
        (2, 3, 4.0),
        (3, 4, 5.0),
        (1, 3, 1.5),
    ];
    for (u, v, g) in edges {
        // Split each conductance across two duplicate triplets to exercise summation.
        coo.push(u, u, 0.4 * g);
        coo.push(u, u, 0.6 * g);
        coo.push(v, v, g);
        coo.push(u, v, -0.25 * g);
        coo.push(u, v, -0.75 * g);
        coo.push(v, u, -g);
    }

    let eliminated = [true, false, false, false, true];
    let known = [1.8, 0.0, 0.0, 0.0, 0.2];
    let rhs = [0.0, -0.1, -0.25, -0.05, 0.0];

    let sys_csr = coo
        .clone()
        .compile_dirichlet_csr(&eliminated, &known, &rhs)
        .unwrap();
    let sys_csc = coo
        .clone()
        .compile_dirichlet_csc(&eliminated, &known, &rhs)
        .unwrap();
    let (elim_csr, elim_free) = coo.compile_eliminated_csr(&eliminated).unwrap();

    assert_eq!(sys_csr.free_to_orig, vec![1, 2, 3]);
    assert_eq!(sys_csc.free_to_orig, vec![1, 2, 3]);
    assert_eq!(elim_free, vec![1, 2, 3]);
    assert_eq!(sys_csr.matrix.shape(), (3, 3));
    assert_eq!(sys_csc.matrix.shape(), (3, 3));
    assert_eq!(sys_csr.matrix.values(), elim_csr.values());
    assert_eq!(sys_csr.rhs, sys_csc.rhs);

    let mut solver =
        SpdSolver::prepare(sys_csr.matrix.as_view(), SpdSolverOptions::default()).unwrap();
    let (x_free, report) = solver.solve(&sys_csr.rhs).unwrap();
    report.ensure_converged().unwrap();

    let x_full = sys_csr.scatter_solution(&x_free, &known).unwrap();

    // Verify exact KCL residual on every free node against the unreduced system.
    let mut full_res = rhs;
    for (u, v, g) in edges {
        full_res[u] -= g * (x_full[u] - x_full[v]);
        full_res[v] -= g * (x_full[v] - x_full[u]);
    }
    for &orig in &sys_csr.free_to_orig {
        assert!(
            full_res[orig].abs() < 1e-13,
            "free node {orig} residual too large: {}",
            full_res[orig]
        );
    }
}

#[test]
fn coo_compile_eliminated_handles_empty_complex_and_error_cases() {
    // All eliminated -> empty 0x0 matrix.
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 2.0);
    coo.push(1, 1, 3.0);
    let empty = coo
        .compile_dirichlet_csr(&[true, true], &[1.0, 2.0], &[3.0, 4.0])
        .unwrap();
    assert_eq!(empty.matrix.shape(), (0, 0));
    assert!(empty.rhs.is_empty());
    assert!(empty.free_to_orig.is_empty());

    // Complex Dirichlet shift check.
    let c = Complex::from_cartesian;
    let mut ccoo = Coo::<Complex<f64>, u32>::new(2, 2);
    ccoo.push(0, 0, c(2.0, 1.0));
    ccoo.push(0, 1, c(0.5, -1.0));
    ccoo.push(1, 0, c(0.5, 1.0));
    ccoo.push(1, 1, c(4.0, 0.0));
    let csys = ccoo
        .compile_dirichlet_csc(
            &[false, true],
            &[c(0.0, 0.0), c(2.0, 3.0)],
            &[c(10.0, -2.0), c(0.0, 0.0)],
        )
        .unwrap();
    assert_eq!(csys.free_to_orig, vec![0]);
    assert_eq!(csys.matrix.values(), &[c(2.0, 1.0)]);
    let expected_rhs = c(10.0, -2.0) - c(0.5, -1.0) * c(2.0, 3.0);
    assert!((csys.rhs[0] - expected_rhs).abs() < 1e-14);

    // Non-square & dimension mismatches rejected cleanly.
    let rect = Coo::<f64, u32>::new(2, 3);
    assert_eq!(
        rect.compile_eliminated_csr(&[false, false]).unwrap_err(),
        SolveError::NonSquare
    );
    let sq = Coo::<f64, u32>::new(2, 2);
    assert!(matches!(
        sq.clone().compile_eliminated_csr(&[false]).unwrap_err(),
        SolveError::DimensionMismatch { .. }
    ));
    assert!(matches!(
        sq.clone()
            .compile_dirichlet_csr(&[false, false], &[1.0], &[1.0, 2.0])
            .unwrap_err(),
        SolveError::DimensionMismatch { .. }
    ));
    assert!(matches!(
        sq.compile_dirichlet_csr(&[false, false], &[1.0, 2.0], &[1.0])
            .unwrap_err(),
        SolveError::DimensionMismatch { .. }
    ));
}

#[test]
fn spd_solver_dispatches_all_methods_with_l2_and_linf_norms() {
    let (mat_csr, rhs) = build_2d_poisson_grid(16, 16); // n = 256
    let mat_csc = mat_csr.as_view().to_csc().unwrap();

    // Direct Cholesky reference.
    let mut chol_solver = SpdSolver::prepare(
        mat_csr.as_view(),
        SpdSolverOptions::default().with_method(SpdMethod::Cholesky),
    )
    .unwrap();
    assert_eq!(chol_solver.method(), SpdMethod::Cholesky);
    let (x_ref, rep_ref) = chol_solver.solve(&rhs).unwrap();
    assert!(rep_ref.is_converged());
    assert_eq!(rep_ref.iterations(), 1);
    assert!(rel_inf_residual(&mat_csr, &rhs, &x_ref) < 1e-13);

    // Explicit methods + Auto threshold selection across both CSR and CSC and LInf norm.
    let cases = [
        (
            SpdSolverOptions::default()
                .with_direct_max_dim(300)
                .with_amg_min_dim(500),
            SpdMethod::Cholesky,
        ),
        (
            SpdSolverOptions::default()
                .with_direct_max_dim(100)
                .with_amg_min_dim(500)
                .with_rtol(1e-11)
                .with_norm(StoppingNorm::LInf),
            SpdMethod::MixedPcgIc0,
        ),
        (
            SpdSolverOptions::default()
                .with_direct_max_dim(100)
                .with_amg_min_dim(200)
                .with_rtol(1e-11)
                .with_norm(StoppingNorm::LInf),
            SpdMethod::MixedPcgAmg,
        ),
        (
            SpdSolverOptions::default()
                .with_method(SpdMethod::CgIc0)
                .with_rtol(1e-11)
                .with_norm(StoppingNorm::L2),
            SpdMethod::CgIc0,
        ),
    ];

    for (opts, expected_method) in cases {
        for view in [mat_csr.as_view(), mat_csc.as_view()] {
            let mut solver = SpdSolver::prepare(view, opts).unwrap();
            assert_eq!(solver.method(), expected_method);
            let (x, report) = solver.solve(&rhs).unwrap();
            report.ensure_converged().unwrap();
            let err = rel_inf_residual(&mat_csr, &rhs, &x);
            assert!(
                err <= 1e-10,
                "method {expected_method:?} exceeded tolerance: rel_inf={err:.3e}"
            );
            // Reuse prepared solver on a second RHS.
            let rhs2: Vec<f64> = rhs.iter().map(|v| -0.5 * v + 1.0).collect();
            let (x2, report2) = solver.solve(&rhs2).unwrap();
            report2.ensure_converged().unwrap();
            assert!(rel_inf_residual(&mat_csr, &rhs2, &x2) <= 1e-10);
        }
    }
}

#[test]
fn spd_solver_handles_empty_and_rejects_indefinite_matrices() {
    let empty = Coo::<f64, u32>::new(0, 0).compile_csr().unwrap().0;
    for method in [
        SpdMethod::Auto,
        SpdMethod::Cholesky,
        SpdMethod::CgIc0,
        SpdMethod::MixedPcgIc0,
        SpdMethod::MixedPcgAmg,
    ] {
        let mut solver = SpdSolver::prepare(
            empty.as_view(),
            SpdSolverOptions::default().with_method(method),
        )
        .unwrap();
        let (x, rep) = solver.solve(&[]).unwrap();
        assert!(x.is_empty());
        assert!(rep.is_converged());
    }

    let mut bad = Coo::<f64, u32>::new(2, 2);
    bad.push(0, 0, -2.0);
    bad.push(1, 1, 3.0);
    let (bad_mat, _) = bad.compile_csr().unwrap();
    for method in [
        SpdMethod::Cholesky,
        SpdMethod::MixedPcgIc0,
        SpdMethod::MixedPcgAmg,
    ] {
        let err = SpdSolver::prepare(
            bad_mat.as_view(),
            SpdSolverOptions::default().with_method(method),
        )
        .unwrap_err();
        assert!(
            matches!(err, SolveError::Numeric(_)),
            "expected SPD rejection for {method:?}, got {err:?}"
        );
    }
}
