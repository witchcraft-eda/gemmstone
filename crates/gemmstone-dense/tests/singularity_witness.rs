//! Integration tests for dense [`SingularityWitness`] localization across real and complex
//! scalars, floating circuit subnetworks, ideal voltage-source loops, and structural singularities.
#![forbid(unsafe_code)]

use gemmstone_dense::singularity::{
    SingularityOptions, diagnose_singularity, diagnose_singularity_with_options,
};
use gemmstone_dense::{
    Complex, Executor, Float, KernelScalar, Lu, Magnitude, Mat, NumericError, SolveError,
};

fn vec_norm2<T: KernelScalar>(v: &[T]) -> f64 {
    let mut sum = 0.0_f64;

    for &x in v {
        let a = Magnitude::abs(x).to_f64();
        sum += a * a;
    }

    sum.sqrt()
}

fn check_rank1_deficient_generic<T: KernelScalar>(tol_res: f64, tol_align: f64) {
    // Build an unsymmetric 16x16 matrix A = B - (B v_true) (u_true^H B) / (u_true^H B v_true)
    // so that A * v_true = 0 and A^H * u_true = 0 with distinct sparse supports.
    let n = 16;
    let mut b = Mat::<T>::zeros(n, n);

    for i in 0..n {
        let diag_re = 4.0 + 0.25 * (i as f64);
        let diag_im = if T::IS_REAL {
            0.0
        } else {
            0.6 - 0.05 * (i as f64)
        };
        b[(i, i)] = T::from_real_imag(T::Real::from_f64(diag_re), T::Real::from_f64(diag_im));

        if i + 1 < n {
            b[(i, i + 1)] = T::from_real_imag(
                T::Real::from_f64(-0.45),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.2 }),
            );
            b[(i + 1, i)] = T::from_real_imag(
                T::Real::from_f64(-0.3),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.15 }),
            );
        }
    }

    // Distinct right support {2, 5, 11} and left support {4, 9, 13}.
    let mut v_true = vec![T::ZERO; n];
    v_true[2] = T::from_real_imag(
        T::Real::from_f64(1.0),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.5 }),
    );
    v_true[5] = T::from_real_imag(
        T::Real::from_f64(-0.8),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.4 }),
    );
    v_true[11] = T::from_real_imag(
        T::Real::from_f64(0.9),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.3 }),
    );

    let mut u_true = vec![T::ZERO; n];
    u_true[4] = T::from_real_imag(
        T::Real::from_f64(0.9),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.4 }),
    );
    u_true[9] = T::from_real_imag(
        T::Real::from_f64(1.0),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.3 }),
    );
    u_true[13] = T::from_real_imag(
        T::Real::from_f64(-0.7),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.6 }),
    );

    // Ensure u_true^H B v_true != 0 by coupling index 4 -> 2 cleanly.
    b[(4, 2)] += T::from_real(T::Real::from_f64(2.5));

    let mut bv = vec![T::ZERO; n];
    let mut uh_b = vec![T::ZERO; n];

    for i in 0..n {
        let mut s = T::ZERO;
        for j in 0..n {
            s += b[(i, j)] * v_true[j];
        }
        bv[i] = s;
    }

    for j in 0..n {
        let mut s = T::ZERO;
        for i in 0..n {
            s += u_true[i].conj() * b[(i, j)];
        }
        uh_b[j] = s;
    }

    let mut denom = T::ZERO;
    for i in 0..n {
        denom += u_true[i].conj() * bv[i];
    }

    let mut a = Mat::<T>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = b[(i, j)] - KernelScalar::div_fast(bv[i] * uh_b[j], denom);
        }
    }

    let witness = diagnose_singularity(a.view(), None).expect("singularity diagnosis succeeds");

    assert!(!witness.structurally_singular);
    assert!(
        (vec_norm2(&witness.right_nullspace) - 1.0).abs() < tol_align,
        "right nullspace should be unit-norm"
    );
    assert!(
        (vec_norm2(&witness.left_nullspace) - 1.0).abs() < tol_align,
        "left nullspace should be unit-norm"
    );
    assert!(
        witness.right_residual_ratio.to_f64() < tol_res,
        "right residual ratio too large: {}",
        witness.right_residual_ratio.to_f64()
    );
    assert!(
        witness.left_residual_ratio.to_f64() < tol_res,
        "left residual ratio too large: {}",
        witness.left_residual_ratio.to_f64()
    );

    let mut cols = witness.offending_columns(T::Real::from_f64(0.1));
    cols.sort_unstable();
    assert_eq!(cols, vec![2, 5, 11]);

    let mut rows = witness.offending_rows(T::Real::from_f64(0.1));
    rows.sort_unstable();
    assert_eq!(rows, vec![4, 9, 13]);
}

#[test]
fn exact_rank1_singular_all_four_scalar_types() {
    check_rank1_deficient_generic::<f32>(1e-5, 1e-4);
    check_rank1_deficient_generic::<f64>(1e-12, 1e-10);
    check_rank1_deficient_generic::<Complex<f32>>(1e-5, 1e-4);
    check_rank1_deficient_generic::<Complex<f64>>(1e-12, 1e-10);
}

#[test]
fn dense_mna_floating_three_node_subnetwork_localization() {
    let n = 32;
    let floating = [19usize, 20, 21];
    let mut a = Mat::<f64>::zeros(n, n);

    let stamp_res = |mat: &mut Mat<f64>, i: usize, j: usize, g: f64| {
        mat[(i, i)] += g;
        mat[(j, j)] += g;
        mat[(i, j)] -= g;
        mat[(j, i)] -= g;
    };

    // Grounded 29-node resistive chain/ladder excluding {19, 20, 21}.
    let grounded: Vec<usize> = (0..n).filter(|i| !floating.contains(i)).collect();
    for (idx, &node) in grounded.iter().enumerate() {
        a[(node, node)] += 0.25 + 0.02 * ((idx % 5) as f64);

        if idx + 1 < grounded.len() {
            stamp_res(&mut a, node, grounded[idx + 1], 1.5);
        }

        if idx + 4 < grounded.len() {
            stamp_res(&mut a, node, grounded[idx + 4], 0.5);
        }
    }

    // Disconnected 3-node floating island {19, 20, 21}: zero DC path to ground.
    stamp_res(&mut a, 19, 20, 2.0);
    stamp_res(&mut a, 20, 21, 1.0);
    stamp_res(&mut a, 21, 19, 0.5);

    let lu_err = Lu::new(a.view()).expect_err("floating island must fail dense LU");
    let failing_pivot = match lu_err {
        SolveError::Numeric(NumericError::Singular { pivot }) => Some(pivot),
        other => panic!("expected Singular error, got {other:?}"),
    };

    let witness = diagnose_singularity(a.view(), failing_pivot).expect("diagnosis succeeds");

    assert!(!witness.structurally_singular);
    assert!(
        witness.right_residual_ratio < 1e-12,
        "right residual = {}",
        witness.right_residual_ratio
    );
    assert!(
        witness.left_residual_ratio < 1e-12,
        "left residual = {}",
        witness.left_residual_ratio
    );

    let mut off_cols = witness.offending_columns(0.1);
    off_cols.sort_unstable();
    assert_eq!(off_cols, vec![19, 20, 21]);

    let mut off_rows = witness.offending_rows(0.1);
    off_rows.sort_unstable();
    assert_eq!(off_rows, vec![19, 20, 21]);

    for &node in &floating {
        let expected_mag = 1.0 / (3.0_f64).sqrt();
        assert!(
            (witness.right_nullspace[node].abs() - expected_mag).abs() < 1e-9,
            "node {node}: got {}",
            witness.right_nullspace[node]
        );
    }

    for &node in &grounded {
        assert!(
            witness.right_nullspace[node].abs() < 1e-9,
            "grounded node {node} leaked into nullspace: {}",
            witness.right_nullspace[node]
        );
    }
}

#[test]
fn dense_mna_parallel_ideal_voltage_source_kcl_loop() {
    // 12 grounded voltage nodes + 3 ideal voltage source branch currents:
    // - branch 12: valid source between node 0 and ground
    // - branch 13 & branch 14: conflicting parallel ideal voltage sources between nodes (3, 7)
    let n_nodes = 12;
    let n = n_nodes + 3;
    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n_nodes {
        a[(i, i)] += 0.5;
        if i + 1 < n_nodes {
            a[(i, i)] += 1.0;
            a[(i + 1, i + 1)] += 1.0;
            a[(i, i + 1)] -= 1.0;
            a[(i + 1, i)] -= 1.0;
        }
    }

    // Valid voltage source V0 at branch 12 (node 0 -> ground).
    a[(0, 12)] = 1.0;
    a[(12, 0)] = 1.0;

    // Parallel conflicting voltage sources V1 (branch 13) and V2 (branch 14) between nodes 3 and 7.
    for branch in [13usize, 14] {
        a[(3, branch)] = 1.0;
        a[(7, branch)] = -1.0;
        a[(branch, 3)] = 1.0;
        a[(branch, 7)] = -1.0;
    }

    let witness = diagnose_singularity(a.view(), None).expect("diagnosis succeeds");

    assert!(witness.right_residual_ratio < 1e-12);
    assert!(witness.left_residual_ratio < 1e-12);

    let mut cols = witness.offending_columns(0.1);
    cols.sort_unstable();
    assert_eq!(cols, vec![13, 14]);

    let mut rows = witness.offending_rows(0.1);
    rows.sort_unstable();
    assert_eq!(rows, vec![13, 14]);

    assert_eq!(witness.top_columns.len(), 2);
    assert_eq!(witness.top_rows.len(), 2);
    assert!(witness.top_columns[0].relative_magnitude > 0.99);
    assert!(witness.top_columns[1].relative_magnitude > 0.99);
}

#[test]
fn dense_structural_zero_row_col_and_zero_matrix() {
    // 1. Both exact zero column (col 4 only) and exact zero row (row 2 only).
    let n = 6;
    let mut a = Mat::<f64>::identity(n);
    a[(0, 2)] = 1.0;
    a[(4, 0)] = 1.0;
    for r in 0..n {
        a[(r, 4)] = 0.0;
    }
    for c in 0..n {
        a[(2, c)] = 0.0;
    }

    let w_both = diagnose_singularity(a.view(), None).expect("diagnosis succeeds");

    assert!(w_both.structurally_singular);
    assert_eq!(w_both.right_residual_ratio, 0.0);
    assert_eq!(w_both.left_residual_ratio, 0.0);
    assert_eq!(w_both.offending_columns(0.5), vec![4]);
    assert_eq!(w_both.offending_rows(0.5), vec![2]);

    // 2. Zero column only (col 1 is zero, all rows nonzero because col 0 spans rows 0 and 1).
    let mut b = Mat::<f64>::zeros(3, 3);
    b[(0, 0)] = 1.0;
    b[(1, 0)] = 2.0;
    b[(2, 2)] = 3.0;

    let w_col_only = diagnose_singularity(b.view(), None).expect("diagnosis succeeds");

    assert!(w_col_only.structurally_singular);
    assert_eq!(w_col_only.right_residual_ratio, 0.0);
    assert_eq!(w_col_only.offending_columns(0.5), vec![1]);
    assert!(w_col_only.left_residual_ratio < 1e-12);

    let mut left_rows = w_col_only.offending_rows(0.1);
    left_rows.sort_unstable();
    assert_eq!(left_rows, vec![0, 1]);

    // 3. Exact zero matrix honors requested failing_pivot.
    let z = Mat::<Complex<f64>>::zeros(4, 4);
    let w_zero = diagnose_singularity(z.view(), Some(2)).expect("zero matrix diagnosis");

    assert!(w_zero.structurally_singular);
    assert_eq!(w_zero.failing_pivot, 2);
    assert_eq!(w_zero.right_residual_ratio, 0.0);
    assert_eq!(w_zero.left_residual_ratio, 0.0);
    assert_eq!(w_zero.right_nullspace[2], Complex::new(1.0, 0.0));
    assert_eq!(w_zero.left_nullspace[2], Complex::new(1.0, 0.0));
}

#[test]
fn dense_defective_jordan_block_and_error_validation() {
    // Similarity-transformed 4x4 Jordan nilpotent block (no zero row/col, defective eigenvalue 0).
    let mut j = Mat::<f64>::zeros(4, 4);
    j[(0, 1)] = 1.0;
    j[(1, 2)] = 1.0;
    j[(2, 3)] = 1.0;

    // Orthogonal rotation Q (4x4 Hadamard / 2).
    let h_vals = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    let mut a = Mat::<f64>::zeros(4, 4);

    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0;
            for p in 0..4 {
                for q in 0..4 {
                    sum += h_vals[r][p] * j[(p, q)] * h_vals[c][q];
                }
            }
            a[(r, c)] = sum;
        }
    }

    let witness = diagnose_singularity_with_options(
        a.view(),
        None,
        SingularityOptions {
            inverse_iterations: 2,
            ..SingularityOptions::default()
        },
        Executor::Seq,
    )
    .expect("defective Jordan block diagnosis succeeds");

    assert!(
        witness.right_residual_ratio < 1e-10,
        "defective right residual = {}",
        witness.right_residual_ratio
    );
    assert!(
        witness.left_residual_ratio < 1e-10,
        "defective left residual = {}",
        witness.left_residual_ratio
    );

    // Input validation checks.
    let rect = Mat::<f64>::zeros(3, 4);
    assert_eq!(
        diagnose_singularity(rect.view(), None),
        Err(SolveError::NonSquare)
    );

    let empty = Mat::<f64>::zeros(0, 0);
    assert!(matches!(
        diagnose_singularity(empty.view(), None),
        Err(SolveError::DimensionMismatch { .. })
    ));

    let mut bad = Mat::<f64>::identity(3);
    bad[(1, 1)] = f64::NAN;
    assert_eq!(
        diagnose_singularity(bad.view(), None),
        Err(SolveError::NonFinite)
    );

    let eye = Mat::<f64>::identity(3);
    assert!(matches!(
        diagnose_singularity(eye.view(), Some(3)),
        Err(SolveError::InvalidOption {
            name: "failing_pivot",
            ..
        })
    ));
    assert!(matches!(
        diagnose_singularity_with_options(
            eye.view(),
            None,
            SingularityOptions {
                inverse_iterations: 0,
                ..SingularityOptions::default()
            },
            Executor::Seq,
        ),
        Err(SolveError::InvalidOption {
            name: "inverse_iterations",
            ..
        })
    ));
}
