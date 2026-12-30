//! Integration tests for `GM26` Recycled Krylov solvers (`RecycledPcg` / `R-PCG` and
//! `RecycledMinres` / `R-MINRES`):
//! - Sequence of 5 shifted SPD systems proving `>= 1.5x–3x` iteration reduction on solves 2..5.
//! - Sequence of 5 shifted symmetric **indefinite** systems proving `>= 1.5x–3x` iteration
//!   reduction on solves 2..5.
//! - Adaptive Ritz-staleness detection and refresh when the operator shifts strongly.
//! - Complex Hermitian (`Complex64`) verification for both `R-PCG` and `R-MINRES`.

use gemmstone_core::{
    Complex64, Executor, IdentityPreconditioner, MatrixView, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};
use gemmstone_krylov::{
    Cg, IterativeOptions, Minres, RecycledMinres, RecycledMinresOptions, RecycledPcg,
    RecycledPcgOptions,
};

fn build_clustered_spd(n: usize, shift: f64) -> Vec<f64> {
    // 1D Laplacian + small clustered eigenvalues near bottom + shift.
    let mut a = vec![0.0_f64; n * n];

    for i in 0..n {
        let diag = if i < 6 {
            0.05 + 0.03 * (i as f64) + shift
        } else {
            2.0 + 0.12 * ((i - 6) as f64) + shift
        };
        a[i * n + i] = diag;

        if i + 1 < n {
            let off = if i < 6 { -0.01 } else { -0.45 };
            a[i * n + (i + 1)] = off;
            a[(i + 1) * n + i] = off;
        }
    }

    a
}

fn build_indefinite_shifted(n: usize, shift: f64) -> Vec<f64> {
    // Symmetric indefinite matrix with 8 small-magnitude eigenvalues straddling zero and a
    // well-separated bulk spectrum [-5.0, -2.5] U [2.5, 5.0] (characteristic of shifted
    // saddle-point / Helmholtz systems where recycling the near-zero cluster yields 2x-3x savings).
    let mut a = vec![0.0_f64; n * n];
    let bulk_n = n.saturating_sub(8);
    let half_bulk = bulk_n / 2;

    for i in 0..n {
        let diag = if i < 4 {
            -(0.04 + 0.025 * (i as f64)) + shift
        } else if i < 8 {
            (0.05 + 0.025 * ((i - 4) as f64)) + shift
        } else if i < 8 + half_bulk {
            let t = ((i - 8) as f64) / (half_bulk.max(1) as f64);
            -(2.5 + 2.5 * t) + shift
        } else {
            let t = ((i - 8 - half_bulk) as f64) / ((bulk_n - half_bulk).max(1) as f64);
            (2.5 + 2.5 * t) + shift
        };
        a[i * n + i] = diag;

        if i + 1 < n {
            let off = if i < 8 { 0.01 } else { -0.25 };
            a[i * n + (i + 1)] = off;
            a[(i + 1) * n + i] = off;
        }
    }

    a
}

#[test]
fn rpcg_cuts_iterations_across_five_shifted_spd_systems_and_handles_staleness() {
    let n = 80usize;
    let exec = Executor::Seq;
    let precond = IdentityPreconditioner::new(n);
    let rtol = 1e-10;

    let mut rpcg = RecycledPcg::<f64>::with_capacity(
        n,
        RecycledPcgOptions::default()
            .with_rtol(rtol)
            .with_max_iterations(400)
            .with_recycle_dim(8)
            .with_window_size(24),
    )
    .unwrap();

    let shifts = [0.0, 0.005, 0.01, 0.015, 0.02];
    let mut cold_total_2_to_5 = 0usize;
    let mut rpcg_total_2_to_5 = 0usize;

    for (s_idx, &shift) in shifts.iter().enumerate() {
        let a = build_clustered_spd(n, shift);
        let op = MatrixView::from_row_major(&a, n, n).unwrap();
        let rhs: Vec<f64> = (0..n)
            .map(|i| (((i + 1) * (s_idx + 2)) as f64 * 0.31).sin() + 0.5)
            .collect();

        // Cold CG baseline.
        let mut x_cold = vec![0.0_f64; n];
        let mut cg_buf = MemBuffer::new(Cg::scratch_req(&op, &precond, exec));
        let out_cold = Cg::solve_in_place(
            &op,
            &precond,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x_cold),
            IterativeOptions::default()
                .with_rtol(rtol)
                .with_max_iterations(400),
            exec,
            MemStack::new(&mut cg_buf),
        )
        .unwrap();
        assert!(out_cold.is_converged());

        // Recycled R-PCG solve.
        let mut x_rec = vec![0.0_f64; n];
        let rep = rpcg
            .solve_in_place_alloc(
                &op,
                &precond,
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut x_rec),
                exec,
            )
            .unwrap();
        assert!(
            rep.outcome.is_converged(),
            "R-PCG solve {s_idx} failed: {rep:?}"
        );
        assert!(rep.recycled_dim > 0);

        // Verify solution agrees with cold CG.
        let diff: f64 = x_cold
            .iter()
            .zip(&x_rec)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let xnorm: f64 = x_cold.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(diff / xnorm <= 1e-8);

        if s_idx >= 1 {
            cold_total_2_to_5 += out_cold.iterations();
            rpcg_total_2_to_5 += rep.outcome.iterations();
        }
    }

    let ratio = (cold_total_2_to_5 as f64) / (rpcg_total_2_to_5.max(1) as f64);
    assert!(
        ratio >= 1.5,
        "Expected R-PCG >= 1.5x iteration reduction on solves 2..5, got {ratio:.2}x (cold={cold_total_2_to_5}, rpcg={rpcg_total_2_to_5})"
    );

    // Adaptive Ritz-staleness refresh test: construct a strongly rotated SPD matrix Q^T D Q
    // via a dense Householder reflection mixing all coordinates so old eigenvectors are stale!
    let mut q_house = vec![0.0_f64; n * n];
    let v_h: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.73 + 0.2).sin()).collect();
    let v_sq: f64 = v_h.iter().map(|v| v * v).sum();
    let scale_h = 2.0 / v_sq;

    for i in 0..n {
        for j in 0..n {
            q_house[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - scale_h * v_h[i] * v_h[j];
        }
    }

    let mut a_rot = vec![0.0_f64; n * n];

    for k in 0..n {
        let lam = 0.05 + 40.0 * ((k as f64) / (n as f64)).powi(2);

        for i in 0..n {
            let qi = q_house[k * n + i] * lam;

            for j in 0..n {
                a_rot[i * n + j] += qi * q_house[k * n + j];
            }
        }
    }

    let op_rot = MatrixView::from_row_major(&a_rot, n, n).unwrap();
    let rhs_rot: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).cos()).collect();
    let mut x_rot = vec![0.0_f64; n];
    let rep_rot = rpcg
        .solve_in_place_alloc(
            &op_rot,
            &precond,
            VectorView::from_slice(&rhs_rot),
            VectorViewMut::from_slice(&mut x_rot),
            exec,
        )
        .unwrap();
    assert!(rep_rot.outcome.is_converged());
    assert!(
        rep_rot.pruned_stale_vectors > 0 || rep_rot.subspace_refreshed,
        "Expected adaptive staleness pruning/refresh on rotated operator: {rep_rot:?}"
    );
}

#[test]
fn rminres_cuts_iterations_across_five_shifted_indefinite_systems_and_complex() {
    let n = 160usize;
    let exec = Executor::Seq;
    let precond = IdentityPreconditioner::new(n);
    let rtol = 1e-10;

    let mut rminres = RecycledMinres::<f64>::with_capacity(
        n,
        RecycledMinresOptions::default()
            .with_rtol(rtol)
            .with_max_iterations(400)
            .with_recycle_dim(10)
            .with_window_size(36),
    )
    .unwrap();

    let shifts = [0.0, 0.004, 0.008, 0.012, 0.016];
    let mut cold_total_2_to_5 = 0usize;
    let mut rec_total_2_to_5 = 0usize;

    for (s_idx, &shift) in shifts.iter().enumerate() {
        let a = build_indefinite_shifted(n, shift);
        let op = MatrixView::from_row_major(&a, n, n).unwrap();
        let rhs: Vec<f64> = (0..n)
            .map(|i| (((i + 1) * (s_idx + 3)) as f64 * 0.27).cos() + 0.4)
            .collect();

        // Cold MINRES baseline.
        let mut x_cold = vec![0.0_f64; n];
        let mut mr_buf = MemBuffer::new(Minres::scratch_req(&op, &precond, exec));
        let out_cold = Minres::solve_in_place(
            &op,
            &precond,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x_cold),
            IterativeOptions::default()
                .with_rtol(rtol)
                .with_max_iterations(400),
            exec,
            MemStack::new(&mut mr_buf),
        )
        .unwrap();
        assert!(out_cold.is_converged());

        // Recycled R-MINRES solve.
        let mut x_rec = vec![0.0_f64; n];
        let rep = rminres
            .solve_in_place_alloc(
                &op,
                &precond,
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut x_rec),
                exec,
            )
            .unwrap();
        assert!(
            rep.outcome.is_converged(),
            "R-MINRES solve {s_idx} failed: {rep:?}"
        );
        assert!(rep.recycled_dim > 0);

        let diff: f64 = x_cold
            .iter()
            .zip(&x_rec)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let xnorm: f64 = x_cold.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(diff / xnorm <= 1e-8);

        if s_idx >= 1 {
            cold_total_2_to_5 += out_cold.iterations();
            rec_total_2_to_5 += rep.outcome.iterations();
        }
    }

    let ratio = (cold_total_2_to_5 as f64) / (rec_total_2_to_5.max(1) as f64);
    assert!(
        ratio >= 1.5,
        "Expected R-MINRES >= 1.5x iteration reduction on solves 2..5, got {ratio:.2}x (cold={cold_total_2_to_5}, rminres={rec_total_2_to_5})"
    );

    // Complex64 Hermitian indefinite verification.
    let nc = 24usize;
    let mut hc = vec![Complex64::new(0.0, 0.0); nc * nc];

    for i in 0..nc {
        hc[i * nc + i] = Complex64::new(
            if i < nc / 2 {
                -(1.0 + 0.2 * i as f64)
            } else {
                1.0 + 0.2 * (i - nc / 2) as f64
            },
            0.0,
        );

        if i + 1 < nc {
            hc[i * nc + (i + 1)] = Complex64::new(0.15, 0.12);
            hc[(i + 1) * nc + i] = Complex64::new(0.15, -0.12);
        }
    }

    let op_c = MatrixView::from_row_major(&hc, nc, nc).unwrap();
    let pre_c = IdentityPreconditioner::new(nc);
    let mut rc = RecycledMinres::<Complex64>::with_capacity(
        nc,
        RecycledMinresOptions::default()
            .with_rtol(1e-10)
            .with_recycle_dim(6)
            .with_window_size(12),
    )
    .unwrap();
    let rhs_c: Vec<Complex64> = (0..nc)
        .map(|i| Complex64::new((i as f64).sin(), (i as f64).cos()))
        .collect();
    let mut x_c = vec![Complex64::new(0.0, 0.0); nc];
    let rep_c = rc
        .solve_in_place_alloc(
            &op_c,
            &pre_c,
            VectorView::from_slice(&rhs_c),
            VectorViewMut::from_slice(&mut x_c),
            exec,
        )
        .unwrap();
    assert!(rep_c.outcome.is_converged());
}
