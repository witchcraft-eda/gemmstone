//! Reusable `DirectWorkspace` + `LinearSolver` workflows for repeated dense and sparse solves,
//! plus Schur eigenvectors, invariant-subspace reordering, and continuous Lyapunov equations.
//!
//! Run with `cargo run --example workspaces_and_linear_solver`.

use gemmstone::dense::{LuWorkspace, Schur, solve_lyapunov};
use gemmstone::{Coo, LinearSolver, Mat, SparseLuWorkspace};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Single-object reusable dense `LinearSolver` wrapping `LuWorkspace`.
    let mut dense_solver = LinearSolver::seq(LuWorkspace::<f64>::new());
    let mut x_dense = [0.0_f64; 4];

    for step in 0..3 {
        let shift = 4.0 + 0.5 * step as f64;
        let a = Mat::from_fn(4, 4, |i, j| {
            if i == j {
                shift
            } else if i.abs_diff(j) == 1 {
                -1.0
            } else {
                0.0
            }
        });
        let b = [1.0, 2.0, 3.0, 4.0];

        dense_solver.factor(a.view())?;
        dense_solver.solve_into(&b, &mut x_dense)?;
        println!("dense step={step} shift={shift:.1} x={x_dense:.5?}");
    }

    // 2. Single-object reusable sparse `LinearSolver` wrapping `SparseLuWorkspace`.
    let n = 8usize;
    let mut coo = Coo::<f64, u32>::new(n, n);
    let mut diag_entries = Vec::with_capacity(n);
    for i in 0..n {
        let idx = coo.push(i, i, 5.0);
        diag_entries.push(idx);
        if i + 1 < n {
            coo.push(i, i + 1, -1.0);
            coo.push(i + 1, i, -1.0);
        }
    }
    let (mut mat, stamp_map) = coo.compile_csc()?;
    let diag_slots: Vec<_> = diag_entries.iter().map(|&t| stamp_map.slot(t)).collect();
    let base = mat.values().to_vec();

    let sparse_ws = SparseLuWorkspace::<f64, u32>::analyze(mat.pattern())?;
    let mut sparse_solver = LinearSolver::seq(sparse_ws);
    let rhs: Vec<f64> = (1..=n).map(|k| k as f64).collect();
    let mut x_sparse = vec![0.0_f64; n];

    for step in 0..3 {
        mat.values_mut().copy_from_slice(&base);
        for &slot in &diag_slots {
            mat.try_stamp(slot, 0.25 * step as f64)?;
        }

        sparse_solver.factor(mat.as_view())?;
        sparse_solver.solve_into(&rhs, &mut x_sparse)?;
        println!(
            "sparse step={step} x[0]={:.5} x[last]={:.5}",
            x_sparse[0],
            x_sparse[n - 1]
        );
    }

    // 3. Real Schur reordering (move stable Re(lambda) < 0 eigenvalues first) & Lyapunov solve.
    let mut a_sys = Mat::zeros(3, 3);
    a_sys[(0, 0)] = -2.0;
    a_sys[(0, 1)] = 3.0;
    a_sys[(1, 0)] = -3.0;
    a_sys[(1, 1)] = -2.0;
    a_sys[(2, 2)] = -5.0;
    a_sys[(0, 2)] = 0.5;

    let schur = Schur::new(a_sys.view())?;
    let (reordered, selected) = schur.reorder(|lam| lam.re < -3.0)?;
    let right_vecs = reordered.right_eigenvectors()?;
    println!(
        "reordered Schur: moved {selected} mode(s) with Re(lambda) < -3; V shape={:?}",
        right_vecs.shape()
    );

    let q = Mat::identity(3);
    let x_lyap = solve_lyapunov(a_sys.view(), q.view())?;
    println!(
        "Lyapunov A X + X A^T = I solved: trace(X)={:.6}",
        x_lyap[(0, 0)] + x_lyap[(1, 1)] + x_lyap[(2, 2)]
    );

    Ok(())
}
