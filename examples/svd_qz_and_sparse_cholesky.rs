//! Dense and sparse circuit numerics
//!
//! 1. Check passivity of a complex two-port scattering matrix with
//!    [`gemmstone::SingularValues::spectral_norm`] and recover a minimum-norm
//!    least-squares solution with [`Svd::solve_min_norm`].
//! 2. Use [`ColPivQr`] to determine the rank of a rational fitting matrix.
//! 3. Use [`Qz`] to recover finite RC poles from a descriptor system
//!    `(G + s C) x = 0` with a singular capacitance matrix.
//! 4. Factor a power-grid conductance matrix with [`SparseCholesky`].
//! 5. Solve a nonsymmetric system using [`Gmres`] and [`Ilu0Preconditioner`].
//!
//! Run the example with Cargo.
//! ```sh
//! cargo run -p gemmstone --example svd_qz_and_sparse_cholesky
//! ```

use gemmstone::dense::{ColPivQr, Mat, Qz, Svd, SvdJob};
use gemmstone::iterative::{Gmres, IterativeOptions};
use gemmstone::sparse::{
    CholeskyOptions, Coo, Ilu0Preconditioner, Ordering, SparseCholesky, SymbolicCholesky,
    sparse_componentwise_backward_error,
};
use gemmstone::{Complex, Executor, MemBuffer, MemStack, VectorView, VectorViewMut};

/// 1. Certify 2-port scattering matrix passivity (`||S||_2 <= 1`) and solve a rank-deficient
///    minimum-norm linear system via `Svd`.
fn run_svd_passivity_and_min_norm() -> Result<(f64, Mat<f64>), Box<dyn std::error::Error>> {
    // Symmetric T-pad 6 dB attenuator scattering matrix: S11 = S22 = 0, S21 = S12 = 0.5 * e^{-j pi/6}
    let phase = Complex::from_cartesian(0.5 * 3.0_f64.sqrt() * 0.5, -0.25);
    let s_mat = Mat::from_fn(2, 2, |r, c| {
        if r == c {
            Complex::from_cartesian(0.05, -0.02)
        } else {
            phase
        }
    });
    let mut svd_buf = MemBuffer::new(
        gemmstone::SingularValues::<Complex<f64>>::compute_scratch_req(2, 2, Executor::Seq),
    );
    let svd_s = gemmstone::SingularValues::compute(
        s_mat.view(),
        Executor::Seq,
        MemStack::new(&mut svd_buf),
    )?;
    let sigma_max = svd_s.spectral_norm();
    assert!(
        sigma_max <= 1.0,
        "passive 2-port must satisfy sigma_max <= 1, got {sigma_max}"
    );

    // Rank-2 system in 3 unknowns (column 2 = column 0 + column 1):
    //   x0 + x1 + 2*x2 = 6,  x0 - x1 + 0*x2 = 0  => minimum-norm solution x = [1, 1, 2]^T
    let a = Mat::<f64>::from_fn(3, 3, |r, c| match (r, c) {
        (0, 0) => 1.0,
        (0, 1) => 1.0,
        (0, 2) => 2.0,
        (1, 0) => 1.0,
        (1, 1) => -1.0,
        (1, 2) => 0.0,
        (2, 0) => 2.0,
        (2, 1) => 0.0,
        (2, 2) => 2.0,
        _ => unreachable!(),
    });
    let b = Mat::<f64>::from_fn(3, 1, |r, _| [6.0, 0.0, 6.0][r]);
    let mut buf = MemBuffer::new(Svd::<f64>::compute_scratch_req(
        3,
        3,
        SvdJob::Thin,
        Executor::Seq,
    ));
    let svd = Svd::compute(
        a.view(),
        SvdJob::Thin,
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;
    assert_eq!(svd.rank(), 2);
    let x_min = svd.solve_min_norm(b.view(), Some(1e-12))?;
    assert!((x_min[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((x_min[(1, 0)] - 1.0).abs() < 1e-12);
    assert!((x_min[(2, 0)] - 2.0).abs() < 1e-12);

    Ok((sigma_max, x_min))
}

/// 2. Rank-revealing column-pivoted QR least-squares on an overdetermined basis with a
///    redundant column.
fn run_col_piv_qr_least_squares() -> Result<(usize, [f64; 3]), Box<dyn std::error::Error>> {
    // 5 frequency samples, 3 basis columns where col 2 == 0.5 * col 0 + 0.5 * col 1
    let m = 5usize;
    let n = 3usize;
    let grid = [1.0_f64, 2.0, 4.0, 8.0, 16.0];
    let a = Mat::from_fn(m, n, |i, j| {
        let s = grid[i];
        let c0 = 1.0 / (s + 1.0);
        let c1 = 1.0 / (s + 10.0);
        match j {
            0 => c0,
            1 => c1,
            2 => 0.5 * (c0 + c1),
            _ => unreachable!(),
        }
    });
    let rhs = Mat::from_fn(m, 1, |i, _| {
        let s = grid[i];
        3.0 / (s + 1.0) - 2.0 / (s + 10.0)
    });

    let req = ColPivQr::<f64>::factor_scratch_req(m, n, Executor::Seq)
        .or(ColPivQr::<f64>::solve_scratch_req(m, n, 1, Executor::Seq));
    let mut buf = MemBuffer::new(req);
    let qr = ColPivQr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf))?;
    let mut sol = Mat::<f64>::zeros(n, 1);
    let rank = qr.solve_least_squares_into(
        rhs.view(),
        sol.view_mut(),
        Some(1e-12),
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;
    assert_eq!(rank, 2);

    // Reconstruct fitted samples and verify machine-precision residual
    for i in 0..m {
        let fit = a[(i, 0)] * sol[(0, 0)] + a[(i, 1)] * sol[(1, 0)] + a[(i, 2)] * sol[(2, 0)];
        assert!((fit - rhs[(i, 0)]).abs() < 1e-13);
    }

    Ok((rank, [sol[(0, 0)], sol[(1, 0)], sol[(2, 0)]]))
}

/// 3. Descriptor MNA circuit pencil `(-G, C)` with singular capacitance matrix `C`:
///    - Node 0: algebraic resistive divider node (`C_00 = 0`, infinite generalized eigenvalue `beta = 0`)
///    - Node 1: `R1 = 1 kOhm`, `C1 = 1 nF` (`pole_1 = -1 / (R_eq1 * C1)`)
///    - Node 2: decoupled stage `R2 = 10 kOhm`, `C2 = 10 pF` (`pole_2 = -1e7 rad/s`)
fn run_qz_singular_circuit_pencil() -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let g0 = 1e-3_f64; // 1 kOhm to ground
    let g01 = 1e-3_f64; // 1 kOhm coupling node 0 <-> node 1
    let g2 = 1e-4_f64; // 10 kOhm at node 2
    let c1 = 1e-9_f64; // 1 nF at node 1
    let c2 = 10e-12_f64; // 10 pF at node 2

    // G * x + s * C * x = 0  <=>  (-G) * x = s * C * x
    let mut neg_g = Mat::<f64>::zeros(3, 3);
    neg_g[(0, 0)] = -(g0 + g01);
    neg_g[(0, 1)] = g01;
    neg_g[(1, 0)] = g01;
    neg_g[(1, 1)] = -g01;
    neg_g[(2, 2)] = -g2;

    let mut c_mat = Mat::<f64>::zeros(3, 3);
    // Row/col 0 of C is identically zero (singular algebraic node!)
    c_mat[(1, 1)] = c1;
    c_mat[(2, 2)] = c2;

    let mut buf = MemBuffer::new(Qz::<f64>::compute_scratch_req(3, Executor::Seq));
    let qz = Qz::compute(
        neg_g.view(),
        c_mat.view(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;

    let mut finite_poles: Vec<f64> = qz
        .finite_eigenvalues(1e-12)
        .into_iter()
        .map(|lam| lam.re)
        .collect();
    finite_poles.sort_by(|a, b| b.partial_cmp(a).unwrap());

    // Node 0 eliminates algebraically: R_eq1 = 1/g0 + 1/g01 = 2 kOhm => p1 = -1 / (2e3 * 1e-9) = -5e5 rad/s
    // Node 2 has p2 = -g2 / c2 = -1e-4 / 1e-11 = -1e7 rad/s
    assert_eq!(finite_poles.len(), 2);
    assert!(((finite_poles[0] - (-5.0e5)) / 5.0e5).abs() < 1e-12);
    assert!(((finite_poles[1] - (-1.0e7)) / 1.0e7).abs() < 1e-12);
    Ok(finite_poles)
}

/// 4. Direct SPD `SparseCholesky` on a 3x3 2D resistive power-grid mesh (`9` free nodes).
fn run_sparse_cholesky_ir_drop() -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let side = 3usize;
    let n = side * side;
    let g_seg = 2.0_f64; // 0.5 Ohm per segment
    let g_pad = 10.0_f64; // Pad tether at corner (0, 0)

    let mut coo = Coo::<f64, u32>::new(n, n);
    coo.push(0, 0, g_pad);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                let v = r * side + (c + 1);
                coo.push(u, u, g_seg);
                coo.push(v, v, g_seg);
                coo.push(u, v, -g_seg);
                coo.push(v, u, -g_seg);
            }
            if r + 1 < side {
                let v = (r + 1) * side + c;
                coo.push(u, u, g_seg);
                coo.push(v, v, g_seg);
                coo.push(u, v, -g_seg);
                coo.push(v, u, -g_seg);
            }
        }
    }
    let (mat, _) = coo.compile_csc()?;

    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(
        n,
        Executor::Seq,
    ));
    let sym = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        Executor::Seq,
        MemStack::new(&mut abuf),
    )?;
    let mut sbuf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let chol =
        SparseCholesky::factor(mat.as_view(), &sym, Executor::Seq, MemStack::new(&mut sbuf))?;

    // Uniform 10 mA current sink at every grid node (`delta_v = v_ref - v_node` drop > 0)
    let rhs = vec![0.01_f64; n];
    let mut dv = rhs.clone();
    chol.solve_vec_in_place(
        VectorViewMut::from_slice(&mut dv),
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )?;
    let berr = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&dv),
    )?;
    assert!(berr < 1e-15);
    assert!(dv[n - 1] > dv[0]);
    Ok((dv[n - 1], berr))
}

/// 5. Right-preconditioned `Gmres` + `Ilu0Preconditioner` on a nonsymmetric active-feedback matrix.
fn run_gmres_ilu0() -> Result<(usize, f64), Box<dyn std::error::Error>> {
    let n = 12usize;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for i in 0..n {
        coo.push(i, i, 4.0);
        if i > 0 {
            coo.push(i, i - 1, -1.2); // asymmetric forward transconductance
        }
        if i + 1 < n {
            coo.push(i, i + 1, -0.8);
        }
    }
    // Global feedback tap from output node `n - 1` back to input node `0`
    coo.push(0, n - 1, 0.75);
    let (mat, _) = coo.compile_csr()?;

    let ilu0 = Ilu0Preconditioner::factor(mat.as_view())?;
    let opts = IterativeOptions {
        max_iterations: 50,
        rtol: 1e-13,
        atol: 0.0,
        restart: 12,
        ..IterativeOptions::default()
    };
    let mut rhs = vec![0.0_f64; n];
    rhs[0] = 1.0;
    let mut x = vec![0.0_f64; n];

    let mut scratch = MemBuffer::new(Gmres::scratch_req(
        &mat.as_view(),
        &ilu0,
        opts.restart,
        Executor::Seq,
    ));
    let outcome = Gmres::solve_in_place(
        &mat.as_view(),
        &ilu0,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut scratch),
    )?;
    assert!(outcome.is_converged());
    let berr = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&x),
    )?;
    assert!(berr < 1e-13);
    Ok((outcome.iterations(), berr))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (sigma_max, x_min) = run_svd_passivity_and_min_norm()?;
    println!(
        "SVD: 2-port ||S||_2 = {sigma_max:.6} (passive <= 1), min-norm x = [{:.3}, {:.3}, {:.3}]",
        x_min[(0, 0)],
        x_min[(1, 0)],
        x_min[(2, 0)]
    );

    let (rank, coeffs) = run_col_piv_qr_least_squares()?;
    println!(
        "ColPivQr: detected rank = {rank}/3, coeffs = [{:.4}, {:.4}, {:.4}]",
        coeffs[0], coeffs[1], coeffs[2]
    );

    let poles = run_qz_singular_circuit_pencil()?;
    println!(
        "QZ descriptor pencil: finite poles = {:?} rad/s (1 infinite algebraic mode deflated)",
        poles
    );

    let (max_drop, chol_berr) = run_sparse_cholesky_ir_drop()?;
    println!(
        "SparseCholesky 3x3 grid: worst-corner dV = {:.4} mV, backward error = {chol_berr:.2e}",
        max_drop * 1e3
    );

    let (iters, gmres_berr) = run_gmres_ilu0()?;
    println!("GMRES + ILU(0): converged in {iters} iterations, backward error = {gmres_berr:.2e}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_dense_and_sparse_numerics_stages_verify_cleanly() {
        main().unwrap();
    }
}
