//! Matrix-free linear operator combinators (`FnLinOp`, `ShiftedOp`), rectangular least-squares
//! (`Lsmr`), and multi-eigenpair Krylov eigensolvers (`thick_restart_lanczos` and
//! `implicitly_restarted_arnoldi`).
//!
//! Run with `cargo run --example matrix_free_krylov_and_eig`.

use gemmstone::iterative::{
    EigenWhich, Lsmr, LsqrOptions, SparseEigenOptions, implicitly_restarted_arnoldi,
    thick_restart_lanczos,
};
use gemmstone::{Executor, FnLinOp, ShiftedOp, VectorView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Matrix-free 1D Dirichlet Laplacian (`FnLinOp::symmetric`) + Thick-Restart Lanczos.
    let n = 40usize;
    let laplacian = FnLinOp::<f64, _>::symmetric(n, move |x, mut y| {
        for i in 0..n {
            let mut val = 2.0 * x[i];
            if i > 0 {
                val -= x[i - 1];
            }
            if i + 1 < n {
                val -= x[i + 1];
            }
            y[i] = val;
        }
        Ok(())
    });

    let sym_opts = SparseEigenOptions::<f64>::new(3)
        .with_ncv(14)
        .with_which(EigenWhich::SmallestAlgebraic)
        .with_tol(1e-10);
    let sym_res = thick_restart_lanczos(&laplacian, None, sym_opts, Executor::Seq)?;
    assert!(sym_res.all_converged());
    println!(
        "Thick-Restart Lanczos (smallest 3 of 1D Laplacian, restarts={}): {:.6?}",
        sym_res.restarts, sym_res.eigenvalues
    );

    // 2. Compose `ShiftedOp` (A + 1.5 I) and extract largest-real modes with restarted Arnoldi.
    let convection = FnLinOp::<f64, _>::square(n, move |x, mut y| {
        for i in 0..n {
            let mut val = 2.0 * x[i];
            if i > 0 {
                val -= 1.2 * x[i - 1];
            }
            if i + 1 < n {
                val -= 0.8 * x[i + 1];
            }
            y[i] = val;
        }
        Ok(())
    });
    let shifted = ShiftedOp::try_new(&convection, 1.5)?;
    let unsym_opts = SparseEigenOptions::<f64>::new(2)
        .with_ncv(12)
        .with_which(EigenWhich::LargestReal)
        .with_tol(1e-10);
    let unsym_res = implicitly_restarted_arnoldi(&shifted, None, unsym_opts, Executor::Seq)?;
    assert!(unsym_res.all_converged());
    println!(
        "Krylov-Schur Arnoldi (largest 2 of shifted convection-diffusion): {:?}",
        unsym_res.eigenvalues
    );

    // 3. Matrix-free rectangular least-squares `min ||A x - b||_2^2 + damp^2 ||x||_2^2` via `Lsmr`.
    let (m_rows, n_cols) = (20usize, 6usize);
    let rect_op = FnLinOp::<f64, _>::new(m_rows, n_cols, move |x, mut y| {
        for r in 0..m_rows {
            let t = (r + 1) as f64 / m_rows as f64;
            let mut acc = 0.0;
            let mut pow = 1.0;
            for c in 0..n_cols {
                acc += pow * x[c];
                pow *= t;
            }
            y[r] = acc;
        }
        Ok(())
    })
    .with_adjoint(move |u, mut v| {
        for c in 0..n_cols {
            let mut acc = 0.0;
            for r in 0..m_rows {
                let t = (r + 1) as f64 / m_rows as f64;
                acc += t.powi(c as i32) * u[r];
            }
            v[c] = acc;
        }
        Ok(())
    });

    let rhs: Vec<f64> = (0..m_rows)
        .map(|r| {
            let t = (r + 1) as f64 / m_rows as f64;
            (2.0 * t).sin() + 0.5
        })
        .collect();
    let lsmr_opts = LsqrOptions::<f64>::default()
        .with_tol(1e-11)
        .with_damp(1e-2);
    let (coeffs, out) = Lsmr::solve_with_outcome(
        &rect_op,
        VectorView::from_slice(&rhs),
        lsmr_opts,
        Executor::Seq,
    )?;
    out.ensure_converged()?;
    println!(
        "LSMR damped polynomial fit converged in {} iters: r_norm={:.4e} coeffs={:.4?}",
        out.iterations,
        out.r_norm,
        coeffs.as_slice()
    );

    Ok(())
}
