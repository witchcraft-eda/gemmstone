//! Rigorous oracle verification tests for sparse Rump `verifylss` / Krawczyk linear enclosures.
#![forbid(unsafe_code)]

use gemmstone_sparse::verified::{
    VerifiedSparseOptions, verify_sparse_linear_system, verify_sparse_linear_system_with_options,
};
use gemmstone_sparse::{CompressedMat, Coo, SolveError};

fn build_2d_poisson_csc(grid_m: usize) -> CompressedMat<f64> {
    let n = grid_m * grid_m;
    let mut coo = Coo::<f64>::new(n, n);

    for r in 0..grid_m {
        for c in 0..grid_m {
            let idx = r * grid_m + c;
            coo.push(idx, idx, 4.0);

            if r > 0 {
                coo.push(idx, (r - 1) * grid_m + c, -1.0);
            }

            if r + 1 < grid_m {
                coo.push(idx, (r + 1) * grid_m + c, -1.0);
            }

            if c > 0 {
                coo.push(idx, r * grid_m + (c - 1), -1.0);
            }

            if c + 1 < grid_m {
                coo.push(idx, r * grid_m + (c + 1), -1.0);
            }
        }
    }

    coo.compile_csc().expect("valid 2D Poisson CSC").0
}

fn exact_spmv_from_int(a: &CompressedMat<f64>, x_int: &[i64]) -> Vec<f64> {
    let n = a.nrows();
    let mut b_acc = vec![0.0_f64; n];

    for (r, c, &val) in a.as_view().iter() {
        // Every entry in our test matrices is an exact dyadic/integer so integer-scaled products are exact.
        b_acc[r] += val * (x_int[c] as f64);
    }

    b_acc
}

#[test]
fn sparse_2d_poisson_laplacian_n36_and_n64() {
    for &grid_m in &[6usize, 8] {
        // Arrange: 2D Poisson Laplacian of size n = grid_m^2 with exact integer solution.
        let n = grid_m * grid_m;
        let a_csc = build_2d_poisson_csc(grid_m);
        let x_int: Vec<i64> = (0..n).map(|i| ((i as i64 * 7) % 19) - 9).collect();
        let x_exact: Vec<f64> = x_int.iter().map(|&v| v as f64).collect();
        let b = exact_spmv_from_int(&a_csc, &x_int);

        // Act: verify in CSC storage.
        let sol_csc = verify_sparse_linear_system(a_csc.as_view(), &b)
            .unwrap_or_else(|e| panic!("sparse verify failed on Poisson n={n} CSC: {e:?}"));

        // Assert
        assert!(
            sol_csc.contains_point(&x_exact),
            "Poisson n={n} CSC enclosure missed exact integer truth"
        );
        assert!(sol_csc.contraction_norm_inf < 1e-11);
        assert!(sol_csc.max_radius < 1e-12);
        assert!(sol_csc.max_width() < 1e-11);

        // Also verify CSR input path produces certified enclosures containing exact truth.
        let a_csr = a_csc.as_view().to_csr().unwrap();
        let sol_csr = verify_sparse_linear_system(a_csr.as_view(), &b)
            .unwrap_or_else(|e| panic!("sparse verify failed on Poisson n={n} CSR: {e:?}"));
        assert!(sol_csr.contains_point(&x_exact));
        assert!(sol_csr.max_radius < 1e-12);
    }
}

#[test]
fn sparse_circuit_mna_network_n50() {
    // Arrange: 40-node resistor/VCCS network + 10 voltage sources = 50x50 asymmetric saddle-point MNA.
    let num_nodes = 40usize;
    let num_vs = 10usize;
    let n = num_nodes + num_vs;
    let mut coo = Coo::<f64>::new(n, n);

    // Grounded conductances and series ladder resistors (exact integer/dyadic values).
    for i in 0..num_nodes {
        let mut diag_g = if i % 4 == 0 { 2.0 } else { 1.0 };

        if i > 0 {
            diag_g += 2.0;
            coo.push(i, i - 1, -2.0);
        }

        if i + 1 < num_nodes {
            diag_g += 2.0;
            coo.push(i, i + 1, -2.0);
        }

        // Cross-couplings across the ladder for realistic circuit sparsity.
        if i + 5 < num_nodes {
            diag_g += 1.0;
            coo.push(i, i + 5, -1.0);
            coo.push(i + 5, i, -1.0);
        }

        if i >= 5 {
            diag_g += 1.0;
        }

        coo.push(i, i, diag_g);
    }

    // Voltage-controlled current sources (asymmetric transconductance gm = 0.5).
    for k in 0..8usize {
        let ctrl = k * 4 + 1;
        let out = k * 4 + 3;
        coo.push(out, ctrl, 0.5);
        coo.push(out, ctrl + 1, -0.5);
    }

    // Ideal voltage sources stamped as B / B^T with exact 0 diagonal block.
    for s in 0..num_vs {
        let branch = num_nodes + s;
        let pos_node = s * 4;
        coo.push(pos_node, branch, 1.0);
        coo.push(branch, pos_node, 1.0);

        if s > 0 {
            let neg_node = s * 4 - 2;
            coo.push(neg_node, branch, -1.0);
            coo.push(branch, neg_node, -1.0);
        }
    }

    let a = coo.compile_csc().expect("valid MNA CSC").0;

    // Exact integer voltages and branch currents (even integers so 0.5 * x is also exact integer!).
    let x_int: Vec<i64> = (0..n).map(|i| 2 * (((i as i64 * 5) % 13) - 6)).collect();
    let x_exact: Vec<f64> = x_int.iter().map(|&v| v as f64).collect();
    let b = exact_spmv_from_int(&a, &x_int);

    // Act
    let sol = verify_sparse_linear_system(a.as_view(), &b)
        .expect("verify_sparse_linear_system must certify 50x50 asymmetric MNA network");

    // Assert
    assert!(
        sol.contains_point(&x_exact),
        "MNA n=50 enclosure missed exact solution"
    );
    assert!(sol.contraction_norm_inf < 1e-11);
    assert!(sol.max_radius < 1e-11);
}

#[test]
fn sparse_ill_conditioned_biharmonic_banded_system() {
    // Arrange: 1D biharmonic pentadiagonal operator A = D2^T D2 (n = 30, kappa ~ O(n^4) ~ 10^6),
    // stored with u32 sparse indices to verify generic SparseIndex support.
    let n = 30usize;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        let diag = if i == 0 || i == n - 1 { 5.0 } else { 6.0 };
        coo.push(i, i, diag);

        if i >= 1 {
            coo.push(i, i - 1, -4.0);
        }

        if i + 1 < n {
            coo.push(i, i + 1, -4.0);
        }

        if i >= 2 {
            coo.push(i, i - 2, 1.0);
        }

        if i + 2 < n {
            coo.push(i, i + 2, 1.0);
        }
    }

    let a = coo.compile_csc().expect("valid biharmonic CSC<u32>").0;
    let x_int: Vec<i64> = (0..n).map(|i| (i as i64) - 15).collect();
    let x_exact: Vec<f64> = x_int.iter().map(|&v| v as f64).collect();

    let mut b = vec![0.0_f64; n];

    for (r, c, &val) in a.as_view().iter() {
        b[r] += val * (x_int[c] as f64);
    }

    // Act
    let sol = verify_sparse_linear_system(a.as_view(), &b)
        .expect("verify_sparse_linear_system must certify ill-conditioned biharmonic system");

    // Assert
    assert!(
        sol.contains_point(&x_exact),
        "biharmonic enclosure missed exact integer solution"
    );
    assert!(sol.contraction_norm_inf < 1e-6);
    assert!(sol.max_relative_radius < 1e-10);
}

#[test]
fn singular_and_invalid_sparse_systems_rejected() {
    // Arrange: ungrounded 2D Neumann graph Laplacian (all-ones nullspace => exactly singular).
    let n = 16usize;
    let mut coo = Coo::<f64>::new(n, n);

    for r in 0..4usize {
        for c in 0..4usize {
            let idx = r * 4 + c;
            let mut deg = 0.0_f64;

            if r > 0 {
                coo.push(idx, (r - 1) * 4 + c, -1.0);
                deg += 1.0;
            }

            if r + 1 < 4 {
                coo.push(idx, (r + 1) * 4 + c, -1.0);
                deg += 1.0;
            }

            if c > 0 {
                coo.push(idx, r * 4 + (c - 1), -1.0);
                deg += 1.0;
            }

            if c + 1 < 4 {
                coo.push(idx, r * 4 + (c + 1), -1.0);
                deg += 1.0;
            }

            coo.push(idx, idx, deg);
        }
    }

    let singular = coo.compile_csc().unwrap().0;
    let b = vec![1.0_f64; n];

    // Act & Assert
    assert!(
        verify_sparse_linear_system(singular.as_view(), &b).is_err(),
        "singular Neumann Laplacian must return Err"
    );

    // Non-square, dimension mismatch, non-finite, and invalid options.
    let mut rect_coo = Coo::<f64>::new(2, 3);
    rect_coo.push(0, 0, 1.0);
    rect_coo.push(1, 1, 1.0);
    let rect = rect_coo.compile_csc().unwrap().0;
    assert_eq!(
        verify_sparse_linear_system(rect.as_view(), &[1.0, 2.0]),
        Err(SolveError::NonSquare)
    );

    let mut eye_coo = Coo::<f64>::new(3, 3);
    eye_coo.push(0, 0, 1.0);
    eye_coo.push(1, 1, 1.0);
    eye_coo.push(2, 2, 1.0);
    let eye = eye_coo.compile_csc().unwrap().0;

    assert!(matches!(
        verify_sparse_linear_system(eye.as_view(), &[1.0, 2.0]),
        Err(SolveError::DimensionMismatch { .. })
    ));

    assert_eq!(
        verify_sparse_linear_system(eye.as_view(), &[1.0, f64::NAN, 3.0]),
        Err(SolveError::NonFinite)
    );

    let bad_opts = VerifiedSparseOptions {
        inflation_eps: 0.0,
        ..VerifiedSparseOptions::default()
    };
    assert!(matches!(
        verify_sparse_linear_system_with_options(eye.as_view(), &[1.0, 2.0, 3.0], bad_opts),
        Err(SolveError::InvalidOption { .. })
    ));
}
