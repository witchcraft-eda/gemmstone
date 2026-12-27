//! Sprint GM14 Track B integration tests:
//! - Strengthened sparse indefinite Bunch–Kaufman `SparseLdlt` on large zero-diagonal KKT systems
//! - `SparseSaddleSystem` matrix-free `LinOp<T>` (`NoTrans`, `Trans`, `ConjTrans`, parallel)
//! - `SparseKktSolver` direct solver (`factor`, zero-alloc pattern-reusing `refactor`, `solve_split`,
//!   `inertia`, `num_2x2_pivots`, `Factorization`, `Preconditioner`) across `f32`/`f64`/`Complex32`/`Complex64`
//! - `KktBlockDiagPreconditioner` + `Minres`, `KktBlockTriangularPreconditioner` + `Gmres`/`Fgmres`,
//!   and `KktConstraintPreconditioner` + `Gmres`.
#![forbid(unsafe_code)]

use std::time::Instant;

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Accum, Complex32, Complex64, ConjTrans, Executor, Factorization, IdentityPreconditioner, LinOp,
    Magnitude, MatrixViewMut, MemBuffer, MemStack, Preconditioner, SolveError, VectorView,
    VectorViewMut,
};
use gemmstone_krylov::{Fgmres, Gmres, Minres, norm2};
use gemmstone_sparse::kkt::{
    KktBlockDiagPreconditioner, KktBlockTriangularPreconditioner, KktConstraintPreconditioner,
    KktPreconditionerOptions, SparseKktOptions, SparseKktSolver, SparseSaddleSystem,
};
use gemmstone_sparse::{
    CompressedMat, Coo, Ordering, SparseLdlt, SymbolicCholesky,
    sparse_componentwise_backward_error_trans, spmv,
};

/// Build a well-posed 2D bubble-enriched staggered Stokes saddle-point KKT system
/// with `n = 3 * nx * ny` primal velocity DOFs (`u`, `v`, and cell bubble `b`),
/// `m = nx * ny` pressure Lagrange multipliers, and exact zero compliance `C = None`.
///
/// The primal viscous block `H` is strictly SPD (coupled 2D 5-point Laplacians with Dirichlet
/// walls) and the discrete divergence `J` has guaranteed full row rank `m`, yielding exact
/// theoretical inertia `(n, m, 0)`.
fn build_stokes_2d_system(
    nx: usize,
    ny: usize,
    viscosity: f64,
    div_scale: f64,
) -> SparseSaddleSystem<f64> {
    let m = nx * ny;
    let n = 3 * m;

    let mut h_coo = Coo::<f64>::with_capacity(n, n, 7 * n);

    // 3 coupled 2D velocity fields: u in [0..m), v in [m..2m), bubble b in [2m..3m).
    for field in 0..3usize {
        let base = field * m;
        let field_diag_boost = match field {
            0 => 0.15,
            1 => 0.2,
            _ => 1.5,
        };

        for py in 0..ny {
            for px in 0..nx {
                let idx = base + py * nx + px;
                let diag = viscosity * (4.0 + field_diag_boost);
                h_coo.push(idx, idx, diag);

                if px + 1 < nx {
                    let right = idx + 1;
                    h_coo.push(idx, right, -viscosity);
                    h_coo.push(right, idx, -viscosity);
                }

                if py + 1 < ny {
                    let up = idx + nx;
                    h_coo.push(idx, up, -viscosity);
                    h_coo.push(up, idx, -viscosity);
                }
            }
        }
    }

    // Weak symmetric viscous coupling between (u, v) and local bubble velocity b.
    let couple = -0.1 * viscosity;
    for cell in 0..m {
        let u = cell;
        let v = m + cell;
        let b = 2 * m + cell;

        h_coo.push(u, b, couple);
        h_coo.push(b, u, couple);
        h_coo.push(v, b, couple);
        h_coo.push(b, v, couple);
    }

    // Discrete 2D divergence J (m x n) with open outflow on east/north boundaries
    // so J has provably full row rank m and O(1) inf-sup stability.
    let mut j_coo = Coo::<f64>::with_capacity(m, n, 6 * m);
    for py in 0..ny {
        for px in 0..nx {
            let p = py * nx + px;
            let u_e = p;
            let v_n = m + p;
            let b_c = 2 * m + p;

            j_coo.push(p, u_e, div_scale);
            if px > 0 {
                j_coo.push(p, u_e - 1, -div_scale);
            }

            j_coo.push(p, v_n, div_scale);
            if py > 0 {
                j_coo.push(p, v_n - nx, -div_scale);
            }

            j_coo.push(p, b_c, 0.5 * div_scale);
        }
    }

    let (h, _) = h_coo.compile_csc().unwrap();
    let (j, _) = j_coo.compile_csc().unwrap();

    SparseSaddleSystem::new(h, j, None).unwrap()
}

/// Build an SPD-Hessian KKT system (`n = 400`, `m = 120`, `C = None`) with a graded-stiffness
/// 2D SPD Hessian `H` (`20 × 20` grid with spatially varying diagonal `s_i ∈ [1, 120]`, yielding
/// `κ(H) > 500` so unpreconditioned MINRES needs `> 200` iterations) and sparse full-row-rank
/// local constraint Jacobian `J`.
fn build_spd_kkt_400_120() -> SparseSaddleSystem<f64> {
    let gx = 20usize;
    let gy = 20usize;
    let n = gx * gy;
    let m = 120usize;

    let scale_at = |u: usize| -> f64 {
        let t = (u as f64) / (n as f64);
        1.0 + 120.0 * t * t
    };

    let mut h_coo = Coo::<f64>::with_capacity(n, n, 5 * n);
    for y in 0..gy {
        for x in 0..gx {
            let u = y * gx + x;
            let su = scale_at(u);
            h_coo.push(u, u, 6.0 * su);

            if x + 1 < gx {
                let v = u + 1;
                let w = -0.65 * (su * scale_at(v)).sqrt();
                h_coo.push(u, v, w);
                h_coo.push(v, u, w);
            }

            if y + 1 < gy {
                let v = u + gx;
                let w = -0.65 * (su * scale_at(v)).sqrt();
                h_coo.push(u, v, w);
                h_coo.push(v, u, w);
            }
        }
    }

    // 12 x 10 coarse constraint cells covering the 20 x 20 mesh with disjoint primary anchors
    // plus neighbor coupling so J has full row rank 120 and sparse S_hat = J diag(H)^{-1} J^T.
    let mut j_coo = Coo::<f64>::with_capacity(m, n, 4 * m);
    for cy in 0..10usize {
        for cx in 0..12usize {
            let row = cy * 12 + cx;
            let py = cy * 2;
            let px = (cx * 20) / 12;
            let u0 = py * gx + px;
            let u1 = py * gx + (px + 1).min(gx - 1);
            let u2 = (py + 1) * gx + px;

            j_coo.push(row, u0, 1.0);
            if u1 != u0 {
                j_coo.push(row, u1, 0.5);
            }
            if u2 != u0 {
                j_coo.push(row, u2, -0.5);
            }
        }
    }

    let (h, _) = h_coo.compile_csc().unwrap();
    let (j, _) = j_coo.compile_csc().unwrap();

    SparseSaddleSystem::new(h, j, None).unwrap()
}

fn rel_residual_f64(sys: &SparseSaddleSystem<f64>, x: &[f64], b: &[f64]) -> f64 {
    let mut r = b.to_vec();
    let mut buf = MemBuffer::new(sys.apply_scratch_req(Executor::Seq));

    sys.apply(
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut r),
        Accum::Add,
        -1.0,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let bn = norm2(b);
    if bn == 0.0 { norm2(&r) } else { norm2(&r) / bn }
}

fn hermitian_dot(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    a.iter()
        .zip(b)
        .fold(Complex64::new(0.0, 0.0), |acc, (&x, &y)| acc + x.conj() * y)
}

#[test]
fn stokes_2d_zero_diagonal_kkt_direct_solver_and_refactor_parity() {
    // 2D Stokes saddle-point system: n = 600 primal velocities, m = 200 pressures, C = 0!
    let sys = build_stokes_2d_system(20, 10, 1.25, 1.0);
    assert_eq!(sys.primal_dim(), 600);
    assert_eq!(sys.dual_dim(), 200);
    assert_eq!(sys.dim(), 800);

    let t0 = Instant::now();
    let mut solver =
        SparseKktSolver::factor(&sys, SparseKktOptions::default(), Executor::Seq).unwrap();
    let factor_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert!(
        solver.num_2x2_pivots() > 0,
        "expected 2x2 Bunch–Kaufman pivots on zero-diagonal 2D Stokes KKT"
    );
    assert_eq!(solver.inertia(), (600, 200, 0));

    let k_csc = sys.assemble_csc().unwrap();
    let total = sys.dim();
    let f: Vec<f64> = (0..600).map(|i| ((i as f64) * 0.17).sin() + 0.25).collect();
    let g: Vec<f64> = (0..200).map(|i| ((i as f64) * 0.31).cos() - 0.1).collect();
    let mut rhs = Vec::with_capacity(total);
    rhs.extend_from_slice(&f);
    rhs.extend_from_slice(&g);

    // 1. Ergonomic solve_split matches full assembled system to < 1e-13 backward error.
    let (x_p, lam) = solver.solve_split(&f, &g).unwrap();
    assert_eq!(x_p.len(), 600);
    assert_eq!(lam.len(), 200);

    let mut sol_split = Vec::with_capacity(total);
    sol_split.extend_from_slice(&x_p);
    sol_split.extend_from_slice(&lam);

    let berr_split = sparse_componentwise_backward_error_trans(
        k_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&sol_split),
    )
    .unwrap();
    assert!(
        berr_split < 1e-13,
        "Stokes solve_split backward error too high: {berr_split:e}"
    );

    // 2. Verify NoTrans, Trans, and ConjTrans solves via solve_in_place and Preconditioner.
    let mut sbuf = MemBuffer::new(solver.solve_scratch_req(1, Executor::Seq));
    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x = rhs.clone();
        solver
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                mode,
                Executor::Seq,
                MemStack::new(&mut sbuf),
            )
            .unwrap();

        let berr = sparse_componentwise_backward_error_trans(
            k_csc.as_view(),
            mode,
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&x),
        )
        .unwrap();
        assert!(
            berr < 1e-13,
            "Stokes {mode:?} backward error too high: {berr:e}"
        );
    }

    // 3. Refactor with updated viscosity and divergence scaling: verify parity against fresh factor!
    let sys2 = build_stokes_2d_system(20, 10, 2.75, 1.4);
    let t_ref = Instant::now();
    solver.refactor(&sys2, Executor::Seq).unwrap();
    let refactor_ms = t_ref.elapsed().as_secs_f64() * 1e3;

    let fresh = SparseKktSolver::factor(&sys2, SparseKktOptions::default(), Executor::Seq).unwrap();
    assert_eq!(solver.inertia(), (600, 200, 0));
    assert_eq!(fresh.inertia(), (600, 200, 0));

    let x_ref = solver.solve(&rhs).unwrap();
    let x_fresh = fresh.solve(&rhs).unwrap();

    let k2_csc = sys2.assemble_csc().unwrap();
    let berr_ref = sparse_componentwise_backward_error_trans(
        k2_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&x_ref),
    )
    .unwrap();
    assert!(
        berr_ref < 1e-13,
        "Stokes refactor backward error too high: {berr_ref:e}"
    );

    let max_diff = x_ref
        .iter()
        .zip(&x_fresh)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let x_norm = norm2(&x_fresh);
    assert!(
        max_diff / x_norm < 1e-12,
        "refactor vs fresh factor drift: rel={:e}",
        max_diff / x_norm
    );

    eprintln!(
        "[GM14 Stokes 600+200] factor={factor_ms:.2}ms refactor={refactor_ms:.2}ms 2x2_pivots={} berr={berr_split:.2e}",
        solver.num_2x2_pivots()
    );
}

#[test]
fn large_zero_diagonal_kkt_1200_sparse_ldlt_and_kkt_solver() {
    // Larger zero-diagonal saddle-point KKT (n = 900 primal + m = 300 dual = 1,200, C = 0)
    // verifying both `SparseKktSolver` and direct `SparseLdlt` scale cleanly without dense fallback.
    let sys = build_stokes_2d_system(20, 15, 1.5, 1.0);
    assert_eq!(sys.primal_dim(), 900);
    assert_eq!(sys.dual_dim(), 300);
    assert_eq!(sys.dim(), 1200);

    let k_csc = sys.assemble_csc().unwrap();
    let rhs: Vec<f64> = (0..1200).map(|i| ((i as f64) * 0.11).cos() + 0.3).collect();

    // Test direct `SparseLdlt` with `SymbolicCholesky::analyze_indefinite`.
    let t0 = Instant::now();
    let sym = SymbolicCholesky::analyze_indefinite(
        k_csc.pattern(),
        gemmstone_sparse::CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut buf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut ldlt = SparseLdlt::factor(
        k_csc.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let ldlt_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert_eq!(ldlt.inertia(), (900, 300, 0));
    assert!(ldlt.num_2x2_pivots() > 0);

    let mut x = rhs.clone();
    ldlt.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let berr = sparse_componentwise_backward_error_trans(
        k_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&x),
    )
    .unwrap();
    assert!(
        berr < 1e-13,
        "1200x1200 SparseLdlt backward error: {berr:e}"
    );

    // Refactor `SparseLdlt` in place reusing the cached BK pattern.
    let sys2 = build_stokes_2d_system(20, 15, 2.2, 0.9);
    let k2_csc = sys2.assemble_csc().unwrap();
    let t_ref = Instant::now();
    ldlt.refactor_in_place(k2_csc.as_view(), Executor::Seq, &mut buf)
        .unwrap();
    let ldlt_ref_ms = t_ref.elapsed().as_secs_f64() * 1e3;

    assert_eq!(ldlt.inertia(), (900, 300, 0));
    let mut x2 = rhs.clone();
    ldlt.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x2),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let berr2 = sparse_componentwise_backward_error_trans(
        k2_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&x2),
    )
    .unwrap();
    assert!(
        berr2 < 1e-13,
        "1200x1200 SparseLdlt refactor backward error: {berr2:e}"
    );

    eprintln!(
        "[GM14 SparseLdlt 900+300] factor={ldlt_ms:.2}ms refactor={ldlt_ref_ms:.2}ms 2x2_pivots={} berr={berr:.2e}",
        ldlt.num_2x2_pivots()
    );
}

#[test]
fn interior_point_analog_sizing_kkt_refactor_across_five_barrier_steps() {
    // Analog circuit transistor sizing interior-point KKT system:
    // n = 160 primal sizing/bias variables with sparse Hessian + varying log-barrier diagonal
    // D_bar(mu) = mu * diag(1 / s_i^2), plus m = 48 linear equality constraints (gain, bandwidth,
    // headroom, current-mirror matching), exact zero C = 0!
    let n = 160usize;
    let m = 48usize;

    let build_ipm_step = |step: usize, mu: f64| -> SparseSaddleSystem<f64> {
        let mut h_coo = Coo::<f64>::with_capacity(n, n, 4 * n);
        for i in 0..n {
            // Smooth base Hessian + barrier term varying across orders of magnitude.
            let slack = 0.2 + 0.8 * (((i * 7 + step * 3) % 19) as f64 / 19.0);
            let barrier = mu / (slack * slack);
            let base_diag = 2.5 + 0.5 * ((i % 5) as f64);
            h_coo.push(i, i, base_diag + barrier);

            if i + 1 < n {
                h_coo.push(i, i + 1, -0.4);
                h_coo.push(i + 1, i, -0.4);
            }
            if i + 8 < n {
                h_coo.push(i, i + 8, -0.2);
                h_coo.push(i + 8, i, -0.2);
            }
        }

        let mut j_coo = Coo::<f64>::with_capacity(m, n, 4 * m);
        for c in 0..m {
            let p0 = c * 3;
            let p1 = p0 + 1;
            let p2 = (p0 + 2).min(n - 1);
            let p3 = (p0 + 17) % n;

            j_coo.push(c, p0, 1.0);
            j_coo.push(c, p1, -0.75);
            j_coo.push(c, p2, 0.5);
            if p3 != p0 && p3 != p1 && p3 != p2 {
                j_coo.push(c, p3, 0.25);
            }
        }

        let (h, _) = h_coo.compile_csc().unwrap();
        let (j, _) = j_coo.compile_csc().unwrap();
        SparseSaddleSystem::new(h, j, None).unwrap()
    };

    let barrier_mus = [1e1, 1e0, 1e-1, 1e-2, 1e-4, 1e-6];
    let f: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin()).collect();
    let g: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.41).cos()).collect();
    let mut rhs = Vec::with_capacity(n + m);
    rhs.extend_from_slice(&f);
    rhs.extend_from_slice(&g);

    let sys0 = build_ipm_step(0, barrier_mus[0]);
    let mut solver =
        SparseKktSolver::factor(&sys0, SparseKktOptions::default(), Executor::Seq).unwrap();

    // Factor step 0 and then refactor across 5 interior-point barrier reductions!
    for (step, &mu) in barrier_mus.iter().enumerate() {
        let sys_k = build_ipm_step(step, mu);
        if step > 0 {
            solver.refactor(&sys_k, Executor::Seq).unwrap();
        }

        assert_eq!(
            solver.inertia(),
            (n, m, 0),
            "wrong inertia at IPM step {step} (mu={mu:e})"
        );

        let (x_p, lam) = solver.solve_split(&f, &g).unwrap();
        let mut sol = Vec::with_capacity(n + m);
        sol.extend_from_slice(&x_p);
        sol.extend_from_slice(&lam);

        let k_csc = sys_k.assemble_csc().unwrap();
        let berr = sparse_componentwise_backward_error_trans(
            k_csc.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&sol),
        )
        .unwrap();
        assert!(
            berr < 1e-12,
            "IPM step {step} (mu={mu:e}) backward error={berr:e}"
        );

        // Verify exact linearized equality constraint satisfaction J * x_p == g.
        let mut jx = vec![0.0; m];
        spmv(
            sys_k.j().as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_p),
            VectorViewMut::from_slice(&mut jx),
            Accum::Replace,
            1.0,
        )
        .unwrap();
        let constr_err: f64 = jx
            .iter()
            .zip(&g)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            constr_err < 1e-12,
            "IPM step {step} constraint residual={constr_err:e}"
        );
    }
}

#[test]
fn complex_hermitian_and_f32_kkt_systems_across_all_transpose_modes() {
    // 1. Complex64 Hermitian indefinite KKT with genuinely complex H, J, and C (so K^T != K!).
    let n = 48usize;
    let m = 16usize;

    let mut h_coo = Coo::<Complex64>::with_capacity(n, n, 4 * n);
    for i in 0..n {
        // Mixed positive and negative primal diagonals (genuinely indefinite H!).
        let d = if i % 7 == 0 { -2.5 } else { 4.5 };
        h_coo.push(i, i, Complex64::new(d, 0.0));

        if i + 1 < n {
            let v = Complex64::new(-0.75, 0.35);
            h_coo.push(i, i + 1, v);
            h_coo.push(i + 1, i, v.conj());
        }
        if i + 6 < n {
            let v = Complex64::new(-0.25, -0.2);
            h_coo.push(i, i + 6, v);
            h_coo.push(i + 6, i, v.conj());
        }
    }

    let mut j_coo = Coo::<Complex64>::with_capacity(m, n, 4 * m);
    for c in 0..m {
        let p0 = c * 3;
        let p1 = p0 + 1;
        let p2 = p0 + 2;
        j_coo.push(c, p0, Complex64::new(1.0, 0.4));
        j_coo.push(c, p1, Complex64::new(-0.6, 0.5));
        j_coo.push(c, p2, Complex64::new(0.3, -0.7));
    }

    // Zero C for exact saddle-point test!
    let (h_c64, _) = h_coo.compile_csc().unwrap();
    let (j_c64, _) = j_coo.compile_csc().unwrap();
    let sys_c64 = SparseSaddleSystem::new(h_c64, j_c64, None).unwrap();

    let solver_c64 =
        SparseKktSolver::factor(&sys_c64, SparseKktOptions::default(), Executor::Seq).unwrap();
    assert!(solver_c64.num_2x2_pivots() > 0);
    let (pos, neg, zero) = solver_c64.inertia();
    assert_eq!(zero, 0);
    assert_eq!(pos + neg, n + m);

    let k_c64 = sys_c64.assemble_csc().unwrap();
    let rhs_c64: Vec<Complex64> = (0..(n + m))
        .map(|i| Complex64::new(((i as f64) * 0.3).sin(), ((i as f64) * 0.5).cos()))
        .collect();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let sol = match mode {
            ConjTrans::NoTrans => solver_c64.solve(&rhs_c64).unwrap(),
            ConjTrans::Trans => solver_c64.solve_trans(&rhs_c64).unwrap(),
            ConjTrans::ConjTrans => solver_c64.solve_conj_trans(&rhs_c64).unwrap(),
        };

        let berr = sparse_componentwise_backward_error_trans(
            k_c64.as_view(),
            mode,
            VectorView::from_slice(&rhs_c64),
            VectorView::from_slice(&sol),
        )
        .unwrap();
        assert!(
            berr < 1e-13,
            "Complex64 KKT {mode:?} backward error={berr:e}"
        );
    }

    // Verify Trans != NoTrans on complex KKT (confirms conjugation is genuinely exercised!).
    let sol_nt = solver_c64.solve(&rhs_c64).unwrap();
    let sol_tr = solver_c64.solve_trans(&rhs_c64).unwrap();
    let diff_nt_tr: f64 = sol_nt
        .iter()
        .zip(&sol_tr)
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0, f64::max);
    assert!(diff_nt_tr > 1e-3, "expected K^T != K on complex KKT");

    // 2. Single-precision real `f32` KKT system with `u32` indices.
    let mut h_f32_coo = Coo::<f32, u32>::new(24, 24);
    for i in 0..24 {
        h_f32_coo.push(i, i, 5.0_f32);
        if i + 1 < 24 {
            h_f32_coo.push(i, i + 1, -1.0_f32);
            h_f32_coo.push(i + 1, i, -1.0_f32);
        }
    }
    let mut j_f32_coo = Coo::<f32, u32>::new(8, 24);
    for c in 0..8 {
        j_f32_coo.push(c, c * 3, 1.0_f32);
        j_f32_coo.push(c, c * 3 + 1, -0.5_f32);
        j_f32_coo.push(c, c * 3 + 2, 0.25_f32);
    }
    let (h_f32, _) = h_f32_coo.compile_csc().unwrap();
    let (j_f32, _) = j_f32_coo.compile_csc().unwrap();
    let sys_f32 = SparseSaddleSystem::new(h_f32, j_f32, None).unwrap();

    let solver_f32 =
        SparseKktSolver::factor(&sys_f32, SparseKktOptions::default(), Executor::Seq).unwrap();
    assert_eq!(solver_f32.inertia(), (24, 8, 0));

    let rhs_f32: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.2).sin() + 0.5).collect();
    let sol_f32 = solver_f32.solve(&rhs_f32).unwrap();
    let k_f32 = sys_f32.assemble_csc().unwrap();
    let berr_f32 = sparse_componentwise_backward_error_trans(
        k_f32.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs_f32),
        VectorView::from_slice(&sol_f32),
    )
    .unwrap();
    assert!(berr_f32 < 1e-5, "f32 KKT backward error={berr_f32:e}");

    // 3. Single-precision complex `Complex32` KKT system with nonzero Hermitian C.
    let mut h_c32_coo = Coo::<Complex32>::new(20, 20);
    for i in 0..20 {
        h_c32_coo.push(i, i, Complex32::new(4.0, 0.0));
        if i + 1 < 20 {
            let v = Complex32::new(-0.5, 0.25);
            h_c32_coo.push(i, i + 1, v);
            h_c32_coo.push(i + 1, i, v.conj());
        }
    }
    let mut j_c32_coo = Coo::<Complex32>::new(6, 20);
    for c in 0..6 {
        j_c32_coo.push(c, c * 3, Complex32::new(1.0, -0.3));
        j_c32_coo.push(c, c * 3 + 1, Complex32::new(0.4, 0.6));
    }
    let mut c_c32_coo = Coo::<Complex32>::new(6, 6);
    for c in 0..6 {
        c_c32_coo.push(c, c, Complex32::new(0.1, 0.0));
    }

    let (h_c32, _) = h_c32_coo.compile_csr().unwrap();
    let (j_c32, _) = j_c32_coo.compile_csr().unwrap();
    let (c_c32, _) = c_c32_coo.compile_csr().unwrap();
    let sys_c32 = SparseSaddleSystem::new(h_c32, j_c32, Some(c_c32)).unwrap();

    let solver_c32 =
        SparseKktSolver::factor(&sys_c32, SparseKktOptions::default(), Executor::Seq).unwrap();
    assert_eq!(solver_c32.inertia(), (20, 6, 0));

    let rhs_c32: Vec<Complex32> = (0..26)
        .map(|i| Complex32::new(((i as f32) * 0.4).cos(), ((i as f32) * 0.3).sin()))
        .collect();
    let k_c32 = sys_c32.assemble_csc().unwrap();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let sol = match mode {
            ConjTrans::NoTrans => solver_c32.solve(&rhs_c32).unwrap(),
            ConjTrans::Trans => solver_c32.solve_trans(&rhs_c32).unwrap(),
            ConjTrans::ConjTrans => solver_c32.solve_conj_trans(&rhs_c32).unwrap(),
        };
        let berr = sparse_componentwise_backward_error_trans(
            k_c32.as_view(),
            mode,
            VectorView::from_slice(&rhs_c32),
            VectorView::from_slice(&sol),
        )
        .unwrap();
        assert!(
            berr < 1e-5,
            "Complex32 KKT {mode:?} backward error={berr:e}"
        );
    }
}

#[test]
fn matrix_free_saddle_system_linop_matches_assembled_csc_spmv_real_and_complex() {
    // Complex Hermitian system with CSR inputs, non-trivial C, and non-unit complex alpha.
    let n = 40usize;
    let m = 15usize;
    let total = n + m;

    let mut h_coo = Coo::<Complex64>::new(n, n);
    for i in 0..n {
        h_coo.push(i, i, Complex64::new(3.5 + (i % 4) as f64, 0.0));
        if i + 1 < n {
            let v = Complex64::new(-0.8, 0.45);
            h_coo.push(i, i + 1, v);
            h_coo.push(i + 1, i, v.conj());
        }
        if i + 5 < n {
            let v = Complex64::new(0.2, -0.3);
            h_coo.push(i, i + 5, v);
            h_coo.push(i + 5, i, v.conj());
        }
    }

    let mut j_coo = Coo::<Complex64>::new(m, n);
    for c in 0..m {
        j_coo.push(c, (c * 2) % n, Complex64::new(1.1, -0.6));
        j_coo.push(c, (c * 2 + 3) % n, Complex64::new(-0.4, 0.8));
        j_coo.push(c, (c * 3 + 7) % n, Complex64::new(0.25, 0.15));
    }

    let mut c_coo = Coo::<Complex64>::new(m, m);
    for c in 0..m {
        c_coo.push(c, c, Complex64::new(0.6, 0.0));
        if c + 1 < m {
            let v = Complex64::new(-0.1, 0.07);
            c_coo.push(c, c + 1, v);
            c_coo.push(c + 1, c, v.conj());
        }
    }

    let (h_csr, _) = h_coo.compile_csr().unwrap();
    let (j_csr, _) = j_coo.compile_csr().unwrap();
    let (c_csr, _) = c_coo.compile_csr().unwrap();

    let sys = SparseSaddleSystem::new(h_csr, j_csr, Some(c_csr)).unwrap();
    let k_csc = sys.assemble_csc().unwrap();

    let x: Vec<Complex64> = (0..total)
        .map(|i| Complex64::new(((i as f64) * 0.27).sin(), ((i as f64) * 0.19).cos()))
        .collect();
    let y_init: Vec<Complex64> = (0..total)
        .map(|i| {
            Complex64::new(
                0.5 * ((i as f64) * 0.13).cos(),
                -0.3 * ((i as f64) * 0.21).sin(),
            )
        })
        .collect();

    let pool = ThreadPool::new(2);
    let exec_par = Executor::from_backend(&pool);

    for exec in [Executor::Seq, exec_par] {
        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            for (accum, alpha) in [
                (Accum::Replace, Complex64::new(1.0, 0.0)),
                (Accum::Add, Complex64::new(-1.3, 0.7)),
            ] {
                let mut y_mf = y_init.clone();
                let mut y_csc = y_init.clone();

                let mut buf = MemBuffer::new(sys.apply_scratch_req(exec));
                sys.apply_trans(
                    mode,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_mf),
                    accum,
                    alpha,
                    exec,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                spmv(
                    k_csc.as_view(),
                    mode,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_csc),
                    accum,
                    alpha,
                )
                .unwrap();

                let max_err: f64 = y_mf
                    .iter()
                    .zip(&y_csc)
                    .map(|(a, b)| (*a - *b).abs())
                    .fold(0.0, f64::max);
                assert!(
                    max_err < 1e-14,
                    "matrix-free LinOp mismatch (mode={mode:?}, accum={accum:?}): {max_err:e}"
                );
            }
        }
    }

    // Verify regularized assembly adds +primal_reg * I_n and -dual_reg * I_m accurately.
    let reg_k = sys.assemble_regularized_csc(0.25, 0.5).unwrap();
    for i in 0..n {
        let orig = *k_csc.get(i, i).unwrap();
        let reg = *reg_k.get(i, i).unwrap();
        assert!((reg - (orig + Complex64::new(0.25, 0.0))).abs() < 1e-15);
    }
    for j in 0..m {
        let idx = n + j;
        let orig = *k_csc.get(idx, idx).unwrap();
        let reg = *reg_k.get(idx, idx).unwrap();
        assert!((reg - (orig - Complex64::new(0.5, 0.0))).abs() < 1e-15);
    }
}

#[test]
fn kkt_block_diag_preconditioner_accelerates_minres_on_spd_and_indefinite_h() {
    let sys = build_spd_kkt_400_120();
    let total = sys.dim();
    let rhs: Vec<f64> = (0..total)
        .map(|i| ((i as f64) * 0.13).sin() + 0.5 * ((i as f64) * 0.07).cos())
        .collect();

    // 1. Unpreconditioned MINRES needs > 200 iterations to reach 1e-10.
    let (_, unp_out) = Minres::new::<f64>()
        .rtol(1e-10)
        .max_iterations(200)
        .prepare(&sys, &IdentityPreconditioner::new(total))
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&rhs))
        .unwrap();
    assert!(
        !unp_out.is_converged() || unp_out.iterations() > 200,
        "expected unpreconditioned MINRES to need > 200 iters (got {:?})",
        unp_out
    );

    // 2. Murphy–Golub–Wathen HPD block-diagonal preconditioner + MINRES converges in < 35 iters!
    let precond = KktBlockDiagPreconditioner::new(&sys).unwrap();
    assert_eq!(precond.primal_dim(), 400);
    assert_eq!(precond.dual_dim(), 120);
    assert_eq!(precond.h_shift_applied(), 0.0);

    let (x_sol, out) = Minres::new::<f64>()
        .rtol(1e-10)
        .max_iterations(100)
        .prepare(&sys, &precond)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&rhs))
        .unwrap();
    assert!(out.is_converged(), "MINRES did not converge: {out:?}");
    assert!(
        out.iterations() < 35,
        "expected KktBlockDiagPreconditioner + MINRES < 35 iters, got {}",
        out.iterations()
    );

    let rel_res = rel_residual_f64(&sys, x_sol.as_slice(), &rhs);
    assert!(rel_res < 1e-10, "MINRES true residual={rel_res:e}");

    eprintln!(
        "[GM14 KktBlockDiag + Minres 400+120] iters={} rel_res={rel_res:.2e} (unpreconditioned > 200)",
        out.iterations()
    );

    // 3. Indefinite H automatically receives a positive diagonal shift so P_diag stays HPD
    //    and MINRES still converges cleanly!
    let mut h_indef_coo = Coo::<f64>::new(24, 24);
    for i in 0..24 {
        let d = if i < 4 { -0.5 } else { 4.0 };
        h_indef_coo.push(i, i, d);
        if i + 1 < 24 {
            h_indef_coo.push(i, i + 1, -0.5);
            h_indef_coo.push(i + 1, i, -0.5);
        }
    }
    let mut j_indef_coo = Coo::<f64>::new(8, 24);
    for c in 0..8 {
        j_indef_coo.push(c, c * 3, 1.0);
        j_indef_coo.push(c, c * 3 + 1, -0.5);
    }
    let (hi, _) = h_indef_coo.compile_csc().unwrap();
    let (ji, _) = j_indef_coo.compile_csc().unwrap();
    let sys_indef = SparseSaddleSystem::new(hi, ji, None).unwrap();

    let precond_indef = KktBlockDiagPreconditioner::new(&sys_indef).unwrap();
    assert!(
        precond_indef.h_shift_applied() > 0.0,
        "expected automatic positive shift on indefinite H"
    );

    let rhs_i: Vec<f64> = (0..32).map(|i| ((i as f64) * 0.2).cos()).collect();
    let (_, out_i) = Minres::new::<f64>()
        .rtol(1e-10)
        .max_iterations(64)
        .prepare(&sys_indef, &precond_indef)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&rhs_i))
        .unwrap();
    assert!(
        out_i.is_converged(),
        "MINRES on indefinite-H KKT failed: {out_i:?}"
    );
}

#[test]
fn kkt_block_triangular_preconditioner_gmres_fgmres_and_complex_adjoint() {
    let sys = build_spd_kkt_400_120();
    let total = sys.dim();
    let rhs: Vec<f64> = (0..total)
        .map(|i| ((i as f64) * 0.13).sin() + 0.5 * ((i as f64) * 0.07).cos())
        .collect();

    let precond = KktBlockTriangularPreconditioner::new(&sys).unwrap();

    // 1. GMRES converges to < 1e-10 in < 20 iterations!
    let (x_gmres, out_gmres) = Gmres::new::<f64>()
        .rtol(1e-10)
        .restart(30)
        .max_iterations(60)
        .prepare(&sys, &precond)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&rhs))
        .unwrap();
    assert!(
        out_gmres.is_converged(),
        "GMRES did not converge: {out_gmres:?}"
    );
    assert!(
        out_gmres.iterations() < 20,
        "expected KktBlockTriangular + GMRES < 20 iters, got {}",
        out_gmres.iterations()
    );

    let rel_res = rel_residual_f64(&sys, x_gmres.as_slice(), &rhs);
    assert!(rel_res < 1e-10, "GMRES true residual={rel_res:e}");

    // 2. FGMRES also converges rapidly!
    let (_, out_fgmres) = Fgmres::new::<f64>()
        .rtol(1e-10)
        .restart(30)
        .max_iterations(60)
        .prepare(&sys, &precond)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&rhs))
        .unwrap();
    assert!(out_fgmres.is_converged() && out_fgmres.iterations() < 20);

    eprintln!(
        "[GM14 KktBlockTriangular + Gmres 400+120] iters={} rel_res={rel_res:.2e}",
        out_gmres.iterations()
    );

    // 3. Exact Trans and ConjTrans adjoint verification on a Complex64 Hermitian KKT system!
    let nc = 24usize;
    let mc = 8usize;
    let tc = nc + mc;

    let mut h_coo = Coo::<Complex64>::new(nc, nc);
    for i in 0..nc {
        h_coo.push(i, i, Complex64::new(5.0, 0.0));
        if i + 1 < nc {
            let v = Complex64::new(-0.7, 0.4);
            h_coo.push(i, i + 1, v);
            h_coo.push(i + 1, i, v.conj());
        }
    }
    let mut j_coo = Coo::<Complex64>::new(mc, nc);
    for c in 0..mc {
        j_coo.push(c, c * 3, Complex64::new(1.0, 0.5));
        j_coo.push(c, c * 3 + 1, Complex64::new(-0.4, 0.7));
        j_coo.push(c, c * 3 + 2, Complex64::new(0.3, -0.2));
    }

    let (hc, _) = h_coo.compile_csc().unwrap();
    let (jc, _) = j_coo.compile_csc().unwrap();
    let sys_c = SparseSaddleSystem::new(hc, jc, None).unwrap();
    let tri_c = KktBlockTriangularPreconditioner::new(&sys_c).unwrap();

    let u: Vec<Complex64> = (0..tc)
        .map(|i| Complex64::new(((i as f64) * 0.37).sin(), ((i as f64) * 0.29).cos()))
        .collect();
    let v: Vec<Complex64> = (0..tc)
        .map(|i| Complex64::new(((i as f64) * 0.51).cos(), -((i as f64) * 0.17).sin()))
        .collect();

    let mut p_inv_v = vec![Complex64::new(0.0, 0.0); tc];
    let mut ph_inv_u = vec![Complex64::new(0.0, 0.0); tc];
    let mut pt_inv_u = vec![Complex64::new(0.0, 0.0); tc];
    let mut buf = MemBuffer::new(tri_c.apply_scratch_req(Executor::Seq));

    tri_c
        .apply_trans(
            ConjTrans::NoTrans,
            VectorView::from_slice(&v),
            VectorViewMut::from_slice(&mut p_inv_v),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    tri_c
        .apply_trans(
            ConjTrans::ConjTrans,
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut ph_inv_u),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    tri_c
        .apply_trans(
            ConjTrans::Trans,
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut pt_inv_u),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    // Check Hermitian adjoint: <u, P^{-1} v> == <P^{-H} u, v>.
    let lhs_h = hermitian_dot(&u, &p_inv_v);
    let rhs_h = hermitian_dot(&ph_inv_u, &v);
    assert!(
        (lhs_h - rhs_h).abs() < 1e-13 * lhs_h.abs().max(1.0),
        "ConjTrans adjoint mismatch: lhs={lhs_h:?}, rhs={rhs_h:?}"
    );

    // Check bilinear transpose: u^T (P^{-1} v) == (P^{-T} u)^T v.
    let lhs_t: Complex64 = u
        .iter()
        .zip(&p_inv_v)
        .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b);
    let rhs_t: Complex64 = pt_inv_u
        .iter()
        .zip(&v)
        .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b);
    assert!(
        (lhs_t - rhs_t).abs() < 1e-13 * lhs_t.abs().max(1.0),
        "Trans bilinear mismatch: lhs={lhs_t:?}, rhs={rhs_t:?}"
    );
}

#[test]
fn kkt_constraint_preconditioner_gmres_and_one_iter_exact_diagonal_h() {
    // 1. General SPD-Hessian KKT (n = 400, m = 120): converges to < 1e-10 in < 25 iterations!
    let sys_opt = build_spd_kkt_400_120();
    let total = sys_opt.dim();
    let rhs: Vec<f64> = (0..total)
        .map(|i| ((i as f64) * 0.13).sin() + 0.5 * ((i as f64) * 0.07).cos())
        .collect();

    let precond = KktConstraintPreconditioner::new(&sys_opt).unwrap();
    assert_eq!(precond.primal_dim(), 400);
    assert_eq!(precond.dual_dim(), 120);
    assert_eq!(precond.inertia(), (400, 120, 0));

    let (x_gmres, out) = Gmres::new::<f64>()
        .rtol(1e-10)
        .restart(30)
        .max_iterations(60)
        .prepare(&sys_opt, &precond)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&rhs))
        .unwrap();
    assert!(
        out.is_converged(),
        "Constraint preconditioner + GMRES failed: {out:?}"
    );
    assert!(
        out.iterations() < 25,
        "expected KktConstraintPreconditioner + GMRES < 25 iters, got {}",
        out.iterations()
    );

    let rel_res = rel_residual_f64(&sys_opt, x_gmres.as_slice(), &rhs);
    assert!(rel_res < 1e-10, "GMRES true residual={rel_res:e}");

    eprintln!(
        "[GM14 KktConstraint + Gmres 400+120] iters={} rel_res={rel_res:.2e} 2x2_pivots={}",
        out.iterations(),
        precond.num_2x2_pivots()
    );

    // 2. Diagonal-H KKT system: P_C == K exactly -> GMRES MUST converge in EXACTLY 1 iteration
    //    with exact constraint satisfaction ||J x - g|| < 1e-13!
    let nd = 120usize;
    let md = 40usize;
    let mut hd_coo = Coo::<f64>::new(nd, nd);
    for i in 0..nd {
        hd_coo.push(i, i, 1.5 + 0.25 * (i % 7) as f64);
    }
    let mut jd_coo = Coo::<f64>::new(md, nd);
    for c in 0..md {
        jd_coo.push(c, c * 3, 1.0);
        jd_coo.push(c, c * 3 + 1, -0.6);
        jd_coo.push(c, c * 3 + 2, 0.4);
    }
    let (hd, _) = hd_coo.compile_csc().unwrap();
    let (jd, _) = jd_coo.compile_csc().unwrap();
    let sys_diag = SparseSaddleSystem::new(hd, jd, None).unwrap();

    let precond_diag = KktConstraintPreconditioner::new(&sys_diag).unwrap();
    let f_d: Vec<f64> = (0..nd).map(|i| ((i as f64) * 0.29).sin()).collect();
    let g_d: Vec<f64> = (0..md).map(|i| ((i as f64) * 0.43).cos()).collect();
    let mut rhs_d = Vec::with_capacity(nd + md);
    rhs_d.extend_from_slice(&f_d);
    rhs_d.extend_from_slice(&g_d);

    let (x_diag, out_diag) = Gmres::new::<f64>()
        .rtol(1e-13)
        .restart(10)
        .max_iterations(10)
        .prepare(&sys_diag, &precond_diag)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(&rhs_d))
        .unwrap();
    assert!(out_diag.is_converged());
    assert_eq!(
        out_diag.iterations(),
        1,
        "expected diagonal-H KKT + KktConstraintPreconditioner to converge in 1 GMRES iter, got {}",
        out_diag.iterations()
    );

    let mut jx = vec![0.0; md];
    spmv(
        sys_diag.j().as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_diag.as_slice()[..nd]),
        VectorViewMut::from_slice(&mut jx),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let constr_err: f64 = jx
        .iter()
        .zip(&g_d)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        constr_err < 1e-13,
        "exact constraint residual violated: {constr_err:e}"
    );

    // 3. Verify Complex64 Trans & ConjTrans on KktConstraintPreconditioner.
    let mut hc_coo = Coo::<Complex64>::new(12, 12);
    for i in 0..12 {
        hc_coo.push(i, i, Complex64::new(3.0 + i as f64 * 0.2, 0.0));
        if i + 1 < 12 {
            let v = Complex64::new(-0.3, 0.2);
            hc_coo.push(i, i + 1, v);
            hc_coo.push(i + 1, i, v.conj());
        }
    }
    let mut jc_coo = Coo::<Complex64>::new(4, 12);
    for c in 0..4 {
        jc_coo.push(c, c * 3, Complex64::new(1.0, 0.4));
        jc_coo.push(c, c * 3 + 1, Complex64::new(-0.5, 0.3));
    }
    let (hc, _) = hc_coo.compile_csc().unwrap();
    let (jc, _) = jc_coo.compile_csc().unwrap();
    let sys_c = SparseSaddleSystem::new(hc, jc, None).unwrap();
    let precond_c = KktConstraintPreconditioner::build(
        &sys_c,
        KktPreconditionerOptions::default().with_ordering(Ordering::NestedDissection),
        Executor::Seq,
    )
    .unwrap();

    let u: Vec<Complex64> = (0..16)
        .map(|i| Complex64::new(((i as f64) * 0.4).sin(), ((i as f64) * 0.3).cos()))
        .collect();
    let v: Vec<Complex64> = (0..16)
        .map(|i| Complex64::new(((i as f64) * 0.7).cos(), ((i as f64) * 0.2).sin()))
        .collect();
    let mut pv = vec![Complex64::new(0.0, 0.0); 16];
    let mut phu = vec![Complex64::new(0.0, 0.0); 16];
    let mut ptu = vec![Complex64::new(0.0, 0.0); 16];
    let mut buf = MemBuffer::new(precond_c.apply_scratch_req(Executor::Seq));

    precond_c
        .apply_trans(
            ConjTrans::NoTrans,
            VectorView::from_slice(&v),
            VectorViewMut::from_slice(&mut pv),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    precond_c
        .apply_trans(
            ConjTrans::ConjTrans,
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut phu),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    precond_c
        .apply_trans(
            ConjTrans::Trans,
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut ptu),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    let lhs_h = hermitian_dot(&u, &pv);
    let rhs_h = hermitian_dot(&phu, &v);
    assert!((lhs_h - rhs_h).abs() < 1e-13 * lhs_h.abs().max(1.0));

    let lhs_t: Complex64 = u
        .iter()
        .zip(&pv)
        .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b);
    let rhs_t: Complex64 = ptu
        .iter()
        .zip(&v)
        .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b);
    assert!((lhs_t - rhs_t).abs() < 1e-13 * lhs_t.abs().max(1.0));
}

#[test]
fn kkt_validation_and_multi_rhs_factorization_trait() {
    // Reject non-square H, mismatched J columns, non-Hermitian H, and negative regularization.
    let mut rect = Coo::<f64>::new(2, 3);
    rect.push(0, 0, 1.0);
    let (h_rect, _) = rect.compile_csc().unwrap();
    let (j_ok, _) = Coo::<f64>::new(1, 2).compile_csc().unwrap();
    assert_eq!(
        SparseSaddleSystem::new(h_rect, j_ok, None).unwrap_err(),
        SolveError::NonSquare
    );

    let mut nonsym = Coo::<f64>::new(2, 2);
    nonsym.push(0, 0, 2.0);
    nonsym.push(1, 1, 2.0);
    nonsym.push(0, 1, 1.0);
    nonsym.push(1, 0, 3.0);
    let (h_ns, _) = nonsym.compile_csc().unwrap();
    let (j2, _) = Coo::<f64>::new(1, 2).compile_csc().unwrap();
    assert_eq!(
        SparseSaddleSystem::new(h_ns, j2, None).unwrap_err(),
        SolveError::NotHermitian
    );

    // Multi-RHS solve through `Factorization<f64>` and `Preconditioner<f64>` on `SparseKktSolver`.
    let sys = build_stokes_2d_system(6, 4, 1.0, 1.0);
    assert!(
        SparseKktSolver::factor(
            &sys,
            SparseKktOptions::default().with_primal_regularization(-1.0),
            Executor::Seq,
        )
        .is_err()
    );

    let solver = SparseKktSolver::factor(&sys, SparseKktOptions::default(), Executor::Seq).unwrap();
    let n = solver.dim();
    let mut rhs_mat = vec![0.0_f64; n * 3];
    for c in 0..3 {
        for r in 0..n {
            rhs_mat[c * n + r] = ((r * 3 + c * 7) as f64 * 0.2).sin();
        }
    }

    let mut x_mat = rhs_mat.clone();
    let mut buf = MemBuffer::new(Factorization::solve_scratch_req(&solver, 3, Executor::Seq));
    Factorization::solve_with_scratch(
        &solver,
        MatrixViewMut::from_col_major(&mut x_mat, n, 3).unwrap(),
        ConjTrans::NoTrans,
        Executor::Seq,
        (&mut buf).into(),
    )
    .unwrap();

    let k_csc = sys.assemble_csc().unwrap();
    for c in 0..3 {
        let b_col = &rhs_mat[c * n..(c + 1) * n];
        let x_col = &x_mat[c * n..(c + 1) * n];
        let berr = sparse_componentwise_backward_error_trans(
            k_csc.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(b_col),
            VectorView::from_slice(x_col),
        )
        .unwrap();
        assert!(berr < 1e-13, "multi-RHS col {c} backward error={berr:e}");
    }

    // Confirm `SparseKktSolver` works directly as a `Preconditioner<f64>` (1-iter GMRES!).
    let rhs_1 = &rhs_mat[..n];
    let (_, out) = Gmres::new::<f64>()
        .rtol(1e-13)
        .restart(5)
        .max_iterations(5)
        .prepare(&sys, &solver)
        .unwrap()
        .solve_with_outcome(VectorView::from_slice(rhs_1))
        .unwrap();
    assert!(out.is_converged() && out.iterations() == 1);

    // Ensure CompressedMat import isn't unused (verify single-triangle H normalization!).
    let mut h_lower = Coo::<f64>::new(2, 2);
    h_lower.push(0, 0, 3.0);
    h_lower.push(1, 0, -0.5);
    h_lower.push(1, 1, 2.0);
    let (h_tri, _) = h_lower.compile_csc().unwrap();
    let mut j_1 = Coo::<f64>::new(1, 2);
    j_1.push(0, 0, 1.0);
    j_1.push(0, 1, 1.0);
    let (j_mat, _) = j_1.compile_csc().unwrap();
    let sys_tri = SparseSaddleSystem::new(h_tri, j_mat, None).unwrap();
    let h_full: &CompressedMat<f64> = sys_tri.h();
    assert_eq!(h_full.get(0, 1), Some(&-0.5));
}

#[test]
fn sparse_ldlt_zero_diag_kkt_precheck_preserves_hermiticity_and_singularity_errors() {
    // 1. Complex zero-diagonal KKT system with a non-Hermitian imaginary diagonal on another row
    //    must still report `SolveError::NotHermitian`.
    let mut coo_nh = Coo::<Complex64>::new(4, 4);
    coo_nh.push(0, 0, Complex64::new(3.0, 0.5));
    coo_nh.push(1, 1, Complex64::new(2.0, 0.0));
    coo_nh.push(2, 2, Complex64::new(4.0, 0.0));
    // Row/col 3 has zero diagonal and off-diagonal couplings (KKT signature).
    coo_nh.push(3, 0, Complex64::new(1.0, 0.2));
    coo_nh.push(0, 3, Complex64::new(1.0, -0.2));
    coo_nh.push(3, 1, Complex64::new(-0.5, 0.1));
    coo_nh.push(1, 3, Complex64::new(-0.5, -0.1));
    let (mat_nh, _) = coo_nh.compile_csc().unwrap();

    let err_nh = SparseLdlt::new(mat_nh.as_view()).unwrap_err();
    assert_eq!(err_nh, SolveError::NotHermitian);

    // 2. Truly singular matrix with an isolated zero row/col must report `Singular`.
    let mut coo_iso = Coo::<f64>::new(3, 3);
    coo_iso.push(0, 0, 2.0);
    coo_iso.push(1, 1, 3.0);
    let (mat_iso, _) = coo_iso.compile_csc().unwrap();

    let err_iso = SparseLdlt::new(mat_iso.as_view()).unwrap_err();
    assert!(
        matches!(
            err_iso,
            SolveError::Numeric(gemmstone_core::NumericError::Singular { .. })
        ),
        "expected Singular for isolated zero row/col, got {err_iso:?}"
    );

    // 3. Rank-deficient zero-diagonal KKT matrix (duplicate constraint rows) must report `Singular`.
    let mut coo_dep = Coo::<f64>::new(4, 4);
    coo_dep.push(0, 0, 4.0);
    coo_dep.push(1, 1, 5.0);
    for d in [2usize, 3] {
        coo_dep.push(d, 0, 1.0);
        coo_dep.push(0, d, 1.0);
        coo_dep.push(d, 1, -1.0);
        coo_dep.push(1, d, -1.0);
    }
    let (mat_dep, _) = coo_dep.compile_csc().unwrap();

    let err_dep = SparseLdlt::new(mat_dep.as_view()).unwrap_err();
    assert!(
        matches!(
            err_dep,
            SolveError::Numeric(gemmstone_core::NumericError::Singular { .. })
        ),
        "expected Singular for rank-deficient KKT, got {err_dep:?}"
    );

    // 4. Forced-supernodal symbolic on a zero-diagonal Stokes KKT system bypasses the static
    //    supernodal pass immediately via the pre-check and solves to < 1e-13 backward error.
    let sys = build_stokes_2d_system(10, 8, 1.25, 1.0);
    let k_csc = sys.assemble_csc().unwrap();
    let sym_sn = SymbolicCholesky::analyze_with_supernodal(
        k_csc.pattern(),
        gemmstone_sparse::CholeskyOptions::default(),
        Some(true),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert!(sym_sn.uses_supernodal());

    let mut buf = MemBuffer::new(
        sym_sn
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_sn.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let ldlt = SparseLdlt::factor(
        k_csc.as_view(),
        &sym_sn,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert_eq!(ldlt.inertia(), (sys.primal_dim(), sys.dual_dim(), 0));
    assert!(ldlt.num_2x2_pivots() > 0);

    let rhs: Vec<f64> = (0..sys.dim())
        .map(|i| ((i as f64) * 0.19).sin() + 0.1)
        .collect();
    let mut x = rhs.clone();
    ldlt.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let berr = sparse_componentwise_backward_error_trans(
        k_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&x),
    )
    .unwrap();
    assert!(
        berr < 1e-13,
        "forced-supernodal KKT pre-check backward error={berr:e}"
    );
}

#[test]
fn multifrontal_bk_large_stokes_40x40_and_3d_complex_helmholtz_14x14x14() {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    // 1. Large 40x40 2D bubble-enriched Stokes KKT system:
    //    n_p = 4,800 primal velocities + m = 1,600 pressures = 6,400 unknowns, C = 0!
    let sys = build_stokes_2d_system(40, 40, 1.25, 1.0);
    assert_eq!(sys.primal_dim(), 4800);
    assert_eq!(sys.dual_dim(), 1600);
    assert_eq!(sys.dim(), 6400);

    let k_csc = sys.assemble_csc().unwrap();
    let total = sys.dim();
    let rhs: Vec<f64> = (0..total)
        .map(|i| ((i as f64) * 0.17).sin() + 0.25 * ((i as f64) * 0.09).cos())
        .collect();

    let sym = SymbolicCholesky::analyze_indefinite(
        k_csc.pattern(),
        gemmstone_sparse::CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();

    let mut buf_seq = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut buf_par = MemBuffer::new(
        sym.factor_scratch_req::<f64>(par_exec)
            .or(sym.solve_scratch_req::<f64>(1, par_exec)),
    );

    let t_seq = Instant::now();
    let mut ldlt_seq = SparseLdlt::factor(
        k_csc.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut buf_seq),
    )
    .unwrap();
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1e3;

    let t_par = Instant::now();
    let ldlt_par =
        SparseLdlt::factor(k_csc.as_view(), &sym, par_exec, MemStack::new(&mut buf_par)).unwrap();
    let par_ms = t_par.elapsed().as_secs_f64() * 1e3;

    assert_eq!(ldlt_seq.inertia(), (4800, 1600, 0));
    assert_eq!(ldlt_par.inertia(), (4800, 1600, 0));
    assert!(
        ldlt_seq.num_2x2_pivots() > 500,
        "expected > 500 2x2 BK pivots on 40x40 Stokes, got {}",
        ldlt_seq.num_2x2_pivots()
    );
    assert_eq!(ldlt_seq.num_2x2_pivots(), ldlt_par.num_2x2_pivots());

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x_seq = rhs.clone();
        let mut x_par = rhs.clone();

        ldlt_seq
            .solve_vec_trans_in_place(
                VectorViewMut::from_slice(&mut x_seq),
                mode,
                Executor::Seq,
                MemStack::new(&mut buf_seq),
            )
            .unwrap();
        ldlt_par
            .solve_vec_trans_in_place(
                VectorViewMut::from_slice(&mut x_par),
                mode,
                par_exec,
                MemStack::new(&mut buf_par),
            )
            .unwrap();

        let berr_seq = sparse_componentwise_backward_error_trans(
            k_csc.as_view(),
            mode,
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&x_seq),
        )
        .unwrap();
        let berr_par = sparse_componentwise_backward_error_trans(
            k_csc.as_view(),
            mode,
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&x_par),
        )
        .unwrap();
        assert!(
            berr_seq < 1e-13,
            "40x40 Stokes seq {mode:?} berr={berr_seq:e}"
        );
        assert!(
            berr_par < 1e-13,
            "40x40 Stokes par {mode:?} berr={berr_par:e}"
        );

        let diff = x_seq
            .iter()
            .zip(&x_par)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / norm2(&x_seq);
        assert!(
            diff < 1e-13,
            "40x40 Stokes {mode:?} seq vs 4-thread parity drift={diff:e}"
        );
    }

    // Warm pattern-reusing refactor on updated 40x40 Stokes values.
    let sys2 = build_stokes_2d_system(40, 40, 2.35, 1.2);
    let k2_csc = sys2.assemble_csc().unwrap();
    let t_ref = Instant::now();
    ldlt_seq
        .refactor_in_place(k2_csc.as_view(), Executor::Seq, &mut buf_seq)
        .unwrap();
    let ref_ms = t_ref.elapsed().as_secs_f64() * 1e3;

    assert_eq!(ldlt_seq.inertia(), (4800, 1600, 0));

    let mut x_ref = rhs.clone();
    ldlt_seq
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_ref),
            Executor::Seq,
            MemStack::new(&mut buf_seq),
        )
        .unwrap();
    let berr_ref = sparse_componentwise_backward_error_trans(
        k2_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&x_ref),
    )
    .unwrap();
    assert!(berr_ref < 1e-13, "40x40 Stokes refactor berr={berr_ref:e}");

    // Also verify SparseKktSolver end-to-end with 4-thread Executor on 40x40 Stokes.
    let t_kkt = Instant::now();
    let kkt_par = SparseKktSolver::factor(&sys, SparseKktOptions::default(), par_exec).unwrap();
    let kkt_par_ms = t_kkt.elapsed().as_secs_f64() * 1e3;
    assert_eq!(kkt_par.inertia(), (4800, 1600, 0));
    assert!(kkt_par.num_2x2_pivots() > 500);

    eprintln!(
        "[Wave2A Stokes 40x40 n=6400] seq={seq_ms:.2}ms par4={par_ms:.2}ms kkt_par4={kkt_par_ms:.2}ms refactor={ref_ms:.2}ms 2x2={} nnz_L={} berr_ref={berr_ref:.2e}",
        ldlt_seq.num_2x2_pivots(),
        ldlt_seq.nnz_l(),
    );

    // 2. Large 3D 14x14x14 Complex64 Hermitian indefinite Helmholtz (n = 2,744) with genuinely
    //    complex couplings and zero diagonals forcing multifrontal 2x2 Hermitian BK pivots.
    let side = 14usize;
    let nh = side * side * side;
    let mut h_coo = Coo::<Complex64>::with_capacity(nh, nh, 7 * nh);

    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let u = (z * side + y) * side + x;
                if !u.is_multiple_of(3) {
                    let d = if u.is_multiple_of(2) { 1.75 } else { -1.35 };
                    h_coo.push(u, u, Complex64::new(d, 0.0));
                }
                if x + 1 < side {
                    let g = Complex64::new(-1.0, 0.25);
                    h_coo.push(u, u + 1, g);
                    h_coo.push(u + 1, u, g.conj());
                }
                if y + 1 < side {
                    let g = Complex64::new(-1.0, -0.2);
                    h_coo.push(u, u + side, g);
                    h_coo.push(u + side, u, g.conj());
                }
                if z + 1 < side {
                    let g = Complex64::new(-1.0, 0.15);
                    h_coo.push(u, u + side * side, g);
                    h_coo.push(u + side * side, u, g.conj());
                }
            }
        }
    }

    let (h_csc, _) = h_coo.compile_csc().unwrap();
    let sym_h = SymbolicCholesky::analyze_indefinite(
        h_csc.pattern(),
        gemmstone_sparse::CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();

    let mut hbuf_seq = MemBuffer::new(
        sym_h
            .factor_scratch_req::<Complex64>(Executor::Seq)
            .or(sym_h.solve_scratch_req::<Complex64>(1, Executor::Seq)),
    );
    let mut hbuf_par = MemBuffer::new(
        sym_h
            .factor_scratch_req::<Complex64>(par_exec)
            .or(sym_h.solve_scratch_req::<Complex64>(1, par_exec)),
    );

    let th_seq = Instant::now();
    let ldlt_h_seq = SparseLdlt::factor(
        h_csc.as_view(),
        &sym_h,
        Executor::Seq,
        MemStack::new(&mut hbuf_seq),
    )
    .unwrap();
    let h_seq_ms = th_seq.elapsed().as_secs_f64() * 1e3;

    let th_par = Instant::now();
    let ldlt_h_par = SparseLdlt::factor(
        h_csc.as_view(),
        &sym_h,
        par_exec,
        MemStack::new(&mut hbuf_par),
    )
    .unwrap();
    let h_par_ms = th_par.elapsed().as_secs_f64() * 1e3;

    let (pos_h, neg_h, zero_h) = ldlt_h_seq.inertia();
    assert_eq!(zero_h, 0);
    assert_eq!(pos_h + neg_h, nh);
    assert!(pos_h > 500 && neg_h > 500);
    assert_eq!(ldlt_h_seq.inertia(), ldlt_h_par.inertia());
    assert!(ldlt_h_seq.num_2x2_pivots() > 100);
    assert_eq!(ldlt_h_seq.num_2x2_pivots(), ldlt_h_par.num_2x2_pivots());

    let rhs_h: Vec<Complex64> = (0..nh)
        .map(|i| Complex64::new(((i as f64) * 0.23).sin(), ((i as f64) * 0.37).cos()))
        .collect();

    let mut sol_nt = Vec::new();
    let mut sol_tr = Vec::new();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x_seq = rhs_h.clone();
        let mut x_par = rhs_h.clone();

        ldlt_h_seq
            .solve_vec_trans_in_place(
                VectorViewMut::from_slice(&mut x_seq),
                mode,
                Executor::Seq,
                MemStack::new(&mut hbuf_seq),
            )
            .unwrap();
        ldlt_h_par
            .solve_vec_trans_in_place(
                VectorViewMut::from_slice(&mut x_par),
                mode,
                par_exec,
                MemStack::new(&mut hbuf_par),
            )
            .unwrap();

        let mut r_seq = rhs_h.clone();
        spmv(
            h_csc.as_view(),
            mode,
            VectorView::from_slice(&x_seq),
            VectorViewMut::from_slice(&mut r_seq),
            Accum::Add,
            Complex64::new(-1.0, 0.0),
        )
        .unwrap();
        let mut r_par = rhs_h.clone();
        spmv(
            h_csc.as_view(),
            mode,
            VectorView::from_slice(&x_par),
            VectorViewMut::from_slice(&mut r_par),
            Accum::Add,
            Complex64::new(-1.0, 0.0),
        )
        .unwrap();

        let h_frob = h_csc
            .values()
            .iter()
            .map(|v| v.abs_sq())
            .sum::<f64>()
            .sqrt();
        let b_norm = rhs_h.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();
        let x_seq_norm = x_seq.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();
        let x_par_norm = x_par.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();
        let r_seq_norm = r_seq.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();
        let r_par_norm = r_par.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();

        let scaled_res_seq = r_seq_norm / (h_frob * x_seq_norm + b_norm);
        let scaled_res_par = r_par_norm / (h_frob * x_par_norm + b_norm);
        assert!(
            scaled_res_seq < 1e-13,
            "3D Helmholtz 14x14x14 seq {mode:?} scaled_res={scaled_res_seq:e}"
        );
        assert!(
            scaled_res_par < 1e-13,
            "3D Helmholtz 14x14x14 par {mode:?} scaled_res={scaled_res_par:e}"
        );

        let berr_seq = sparse_componentwise_backward_error_trans(
            h_csc.as_view(),
            mode,
            VectorView::from_slice(&rhs_h),
            VectorView::from_slice(&x_seq),
        )
        .unwrap();
        let berr_par = sparse_componentwise_backward_error_trans(
            h_csc.as_view(),
            mode,
            VectorView::from_slice(&rhs_h),
            VectorView::from_slice(&x_par),
        )
        .unwrap();
        assert!(
            berr_seq < 1e-12,
            "3D Helmholtz 14x14x14 seq {mode:?} berr={berr_seq:e}"
        );
        assert!(
            berr_par < 1e-12,
            "3D Helmholtz 14x14x14 par {mode:?} berr={berr_par:e}"
        );

        let diff = x_seq
            .iter()
            .zip(&x_par)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0_f64, f64::max)
            / x_seq_norm;
        assert!(
            diff < 1e-13,
            "3D Helmholtz 14x14x14 {mode:?} seq vs 4-thread parity drift={diff:e}"
        );

        if mode == ConjTrans::NoTrans {
            sol_nt = x_seq;
        } else if mode == ConjTrans::Trans {
            sol_tr = x_seq;
        }
    }

    let diff_nt_tr = sol_nt
        .iter()
        .zip(&sol_tr)
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        diff_nt_tr > 1e-3,
        "expected H^T != H on genuinely complex 3D Helmholtz"
    );

    eprintln!(
        "[Wave2A 3D C64 Helmholtz 14x14x14 n={nh}] seq={h_seq_ms:.2}ms par4={h_par_ms:.2}ms inertia=({pos_h},{neg_h},{zero_h}) 2x2={} nnz_L={}",
        ldlt_h_seq.num_2x2_pivots(),
        ldlt_h_seq.nnz_l(),
    );

    // 3. Also verify large partitioned `SparseLdlt::new` (default API) and rank-deficient
    //    singularity + non-Hermitian rejection on `n >= 64` multifrontal BK path.
    let sys_12 = build_stokes_2d_system(12, 12, 1.5, 1.0);
    let k_12 = sys_12.assemble_csc().unwrap();
    let ldlt_default = SparseLdlt::new(k_12.as_view()).unwrap();
    assert_eq!(
        ldlt_default.inertia(),
        (sys_12.primal_dim(), sys_12.dual_dim(), 0)
    );
    assert!(ldlt_default.num_2x2_pivots() > 0);

    let rhs_12: Vec<f64> = (0..sys_12.dim())
        .map(|i| ((i as f64) * 0.21).cos())
        .collect();
    let sol_12 = ldlt_default
        .solve_vec(VectorView::from_slice(&rhs_12))
        .unwrap();
    let berr_12 = sparse_componentwise_backward_error_trans(
        k_12.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs_12),
        VectorView::from_slice(sol_12.as_slice()),
    )
    .unwrap();
    assert!(
        berr_12 < 1e-13,
        "default SparseLdlt::new on 12x12 Stokes berr={berr_12:e}"
    );

    // Rank-deficient n = 96 KKT (two identical constraint rows) must return Singular.
    let mut sing_coo = Coo::<f64>::new(96, 96);
    for i in 0..72 {
        sing_coo.push(i, i, 4.0);
        if i + 1 < 72 {
            sing_coo.push(i, i + 1, -0.5);
            sing_coo.push(i + 1, i, -0.5);
        }
        if i + 8 < 72 {
            sing_coo.push(i, i + 8, -0.25);
            sing_coo.push(i + 8, i, -0.25);
        }
    }
    for c in 0..24 {
        let row = 72 + c;
        // Constraint 23 duplicates constraint 0 -> exact rank deficiency.
        let p = if c == 23 { 0 } else { c * 3 };
        sing_coo.push(row, p, 1.0);
        sing_coo.push(p, row, 1.0);
        sing_coo.push(row, p + 1, -0.5);
        sing_coo.push(p + 1, row, -0.5);
    }
    let (sing_mat, _) = sing_coo.compile_csc().unwrap();
    let sym_sing = SymbolicCholesky::analyze_indefinite(
        sing_mat.pattern(),
        gemmstone_sparse::CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut sing_buf = MemBuffer::new(sym_sing.factor_scratch_req::<f64>(Executor::Seq));
    let sing_err = SparseLdlt::factor(
        sing_mat.as_view(),
        &sym_sing,
        Executor::Seq,
        MemStack::new(&mut sing_buf),
    )
    .unwrap_err();
    assert!(
        matches!(
            sing_err,
            SolveError::Numeric(gemmstone_core::NumericError::Singular { .. })
        ),
        "expected Singular on rank-deficient n=96 KKT, got {sing_err:?}"
    );

    // 4. Verify single-precision `f32` (`10×10` Stokes, n = 400) and `Complex32` (`6×6×6` 3D
    //    indefinite Helmholtz, n = 216) on the multifrontal BK path under 4-thread Executor.
    let mut k32_coo = Coo::<f32, u32>::new(k_12.nrows(), k_12.ncols());
    for col in 0..k_12.ncols() {
        let (rows, vals) = k_12.as_view().lane(col);
        for (&r, &v) in rows.iter().zip(vals) {
            k32_coo.push(r, col, v as f32);
        }
    }
    let (k_f32, _) = k32_coo.compile_csc().unwrap();
    let sym_f32 = SymbolicCholesky::analyze_indefinite(
        k_f32.pattern(),
        gemmstone_sparse::CholeskyOptions::default(),
        par_exec,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut buf_f32 = MemBuffer::new(
        sym_f32
            .factor_scratch_req::<f32>(par_exec)
            .or(sym_f32.solve_scratch_req::<f32>(1, par_exec)),
    );
    let ldlt_f32 = SparseLdlt::factor(
        k_f32.as_view(),
        &sym_f32,
        par_exec,
        MemStack::new(&mut buf_f32),
    )
    .unwrap();
    assert_eq!(
        ldlt_f32.inertia(),
        (sys_12.primal_dim(), sys_12.dual_dim(), 0)
    );
    assert!(ldlt_f32.num_2x2_pivots() > 0);

    let rhs_f32: Vec<f32> = (0..k_f32.nrows())
        .map(|i| ((i as f32) * 0.19).sin() + 0.2)
        .collect();
    let mut x_f32 = rhs_f32.clone();
    ldlt_f32
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_f32),
            par_exec,
            MemStack::new(&mut buf_f32),
        )
        .unwrap();
    let berr_f32 = sparse_componentwise_backward_error_trans(
        k_f32.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&rhs_f32),
        VectorView::from_slice(&x_f32),
    )
    .unwrap();
    assert!(
        berr_f32 < 1e-5,
        "f32 multifrontal BK Stokes backward error={berr_f32:e}"
    );

    let side_c32 = 6usize;
    let nc32 = side_c32 * side_c32 * side_c32;
    let mut c32_coo = Coo::<Complex32, u32>::with_capacity(nc32, nc32, 7 * nc32);
    for z in 0..side_c32 {
        for y in 0..side_c32 {
            for x in 0..side_c32 {
                let u = (z * side_c32 + y) * side_c32 + x;
                if !u.is_multiple_of(3) {
                    let d = if u.is_multiple_of(2) {
                        2.0_f32
                    } else {
                        -1.5_f32
                    };
                    c32_coo.push(u, u, Complex32::new(d, 0.0));
                }
                if x + 1 < side_c32 {
                    let g = Complex32::new(-1.0, 0.2);
                    c32_coo.push(u, u + 1, g);
                    c32_coo.push(u + 1, u, g.conj());
                }
                if y + 1 < side_c32 {
                    let g = Complex32::new(-1.0, -0.15);
                    c32_coo.push(u, u + side_c32, g);
                    c32_coo.push(u + side_c32, u, g.conj());
                }
                if z + 1 < side_c32 {
                    let g = Complex32::new(-1.0, 0.1);
                    c32_coo.push(u, u + side_c32 * side_c32, g);
                    c32_coo.push(u + side_c32 * side_c32, u, g.conj());
                }
            }
        }
    }
    let (h_c32, _) = c32_coo.compile_csc().unwrap();
    let sym_c32 = SymbolicCholesky::analyze_indefinite(
        h_c32.pattern(),
        gemmstone_sparse::CholeskyOptions::default(),
        par_exec,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut buf_c32 = MemBuffer::new(
        sym_c32
            .factor_scratch_req::<Complex32>(par_exec)
            .or(sym_c32.solve_scratch_req::<Complex32>(1, par_exec)),
    );
    let ldlt_c32 = SparseLdlt::factor(
        h_c32.as_view(),
        &sym_c32,
        par_exec,
        MemStack::new(&mut buf_c32),
    )
    .unwrap();
    let (pc32, nc32_neg, zc32) = ldlt_c32.inertia();
    assert_eq!(zc32, 0);
    assert_eq!(pc32 + nc32_neg, nc32);
    assert!(ldlt_c32.num_2x2_pivots() > 0);

    let rhs_c32: Vec<Complex32> = (0..nc32)
        .map(|i| Complex32::new(((i as f32) * 0.27).sin(), ((i as f32) * 0.31).cos()))
        .collect();
    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x_c32 = rhs_c32.clone();
        ldlt_c32
            .solve_vec_trans_in_place(
                VectorViewMut::from_slice(&mut x_c32),
                mode,
                par_exec,
                MemStack::new(&mut buf_c32),
            )
            .unwrap();
        let berr_c32 = sparse_componentwise_backward_error_trans(
            h_c32.as_view(),
            mode,
            VectorView::from_slice(&rhs_c32),
            VectorView::from_slice(&x_c32),
        )
        .unwrap();
        assert!(
            berr_c32 < 2e-5,
            "Complex32 multifrontal BK 3D Helmholtz {mode:?} berr={berr_c32:e}"
        );
    }
}
