use super::*;

#[test]
fn supernodal_cholesky_ldlt_and_sparse_qr_zero_heap_allocations() {
    use gemmstone_sparse::{SparseQrWorkspace, SymbolicSparseQr};

    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;

    // 1. 3D 4x4x4 Laplacian SPD mesh (`n = 64`) that triggers supernodal Cholesky & LDL^T.
    let (nx, ny, nz) = (4usize, 4usize, 4usize);
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 7);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let r = idx(x, y, z);
                coo.push(r, r, 6.25);
                if x > 0 {
                    coo.push(r, idx(x - 1, y, z), -1.0);
                }
                if x + 1 < nx {
                    coo.push(r, idx(x + 1, y, z), -1.0);
                }
                if y > 0 {
                    coo.push(r, idx(x, y - 1, z), -1.0);
                }
                if y + 1 < ny {
                    coo.push(r, idx(x, y + 1, z), -1.0);
                }
                if z > 0 {
                    coo.push(r, idx(x, y, z - 1), -1.0);
                }
                if z + 1 < nz {
                    coo.push(r, idx(x, y, z + 1), -1.0);
                }
            }
        }
    }
    let (spd_mat, _) = coo.compile_csc().unwrap();
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let sym = SymbolicCholesky::analyze(
        spd_mat.pattern(),
        CholeskyOptions::default(),
        exec,
        MemStack::new(&mut abuf),
    )
    .unwrap();
    assert!(
        sym.uses_supernodal(),
        "expected supernodal dispatch on 4x4x4 3D mesh (avg_w={:.2})",
        sym.avg_supernode_width()
    );

    let req = sym
        .factor_scratch_req::<f64>(exec)
        .or(sym.refactor_scratch_req::<f64>(exec))
        .or(sym.solve_scratch_req::<f64>(1, exec));
    let mut sbuf = MemBuffer::new(req);

    let mut chol =
        SparseCholesky::factor(spd_mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)).unwrap();
    let mut ldlt =
        SparseLdlt::factor(spd_mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)).unwrap();
    assert!(chol.uses_supernodal());
    assert!(ldlt.uses_supernodal());

    // 2. Overdetermined rectangular `30 x 10` matrix for warm `SparseQrWorkspace`.
    let (m_qr, n_qr) = (30usize, 10usize);
    let mut qr_coo = Coo::<f64, u32>::with_capacity(m_qr, n_qr, m_qr * 3);
    for r in 0..m_qr {
        let c0 = r % n_qr;
        let c1 = (r + 3) % n_qr;
        qr_coo.push(r, c0, 3.0 + (r as f64) * 0.1);
        qr_coo.push(r, c1, -0.75);
    }
    let (qr_mat, _) = qr_coo.compile_csc().unwrap();
    let qr_sym = SymbolicSparseQr::analyze(qr_mat.pattern()).unwrap();
    let mut qr_ws = SparseQrWorkspace::<f64>::new();
    qr_ws
        .factor_with_symbolic(qr_mat.as_view(), &qr_sym)
        .unwrap();

    let mut rhs = vec![1.0_f64; n];

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for _ in 0..3 {
        chol = chol
            .refactor(spd_mat.as_view(), exec, MemStack::new(&mut sbuf))
            .unwrap();
        rhs.fill(1.0);
        chol.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            exec,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

        ldlt = ldlt
            .refactor(spd_mat.as_view(), exec, MemStack::new(&mut sbuf))
            .unwrap();
        rhs.fill(1.0);
        ldlt.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            exec,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

        let qr_fac = qr_ws
            .factor_with_symbolic(qr_mat.as_view(), &qr_sym)
            .unwrap();
        assert!(qr_fac.is_full_rank());
    }
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "supernodal SparseCholesky/SparseLdlt refactor+solve or warm SparseQrWorkspace allocated on heap"
    );
    assert!(rhs.iter().all(|v| v.is_finite()));
}

#[test]
fn ams_preconditioner_and_cg_zero_heap_allocations() {
    use gemmstone_sparse::{
        Accum, AmgOptions, AmsCycle, AmsOptions, AmsPreconditioner, Preconditioner, spmv,
    };
    use std::f64::consts::PI;

    const PAIRS: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;

    // Build a genuine 3D 5x5x5 lowest-order Nédélec hexahedral curl-curl + mass FEM system
    // `A = K_curl + beta * M` (540 edges, 216 nodes) so multi-level auxiliary AMG is active.
    let n_grid = 5usize;
    let beta = 1e-3_f64;
    let h = 1.0 / (n_grid as f64);
    let np = n_grid + 1;
    let n_nodes = np * np * np;
    let nx_edges = n_grid * np * np;
    let ny_edges = np * n_grid * np;
    let nz_edges = np * np * n_grid;
    let n_edges = nx_edges + ny_edges + nz_edges;

    let node_id = |i: usize, j: usize, k: usize| (k * np + j) * np + i;
    let x_edge_id = |i: usize, j: usize, k: usize| (k * np + j) * n_grid + i;
    let y_edge_id = |i: usize, j: usize, k: usize| nx_edges + (k * n_grid + j) * np + i;
    let z_edge_id = |i: usize, j: usize, k: usize| nx_edges + ny_edges + (k * np + j) * np + i;

    let mut node_coords = vec![[0.0_f64; 3]; n_nodes];
    for k in 0..np {
        for j in 0..np {
            for i in 0..np {
                node_coords[node_id(i, j, k)] = [i as f64 * h, j as f64 * h, k as f64 * h];
            }
        }
    }

    // Exact 12x12 Nédélec hex element curl-curl stiffness + mass matrices via 2x2x2 Gauss rule.
    let hat = |a: usize, t: f64| if a == 0 { 1.0 - t } else { t };
    let dhat = |a: usize| if a == 0 { -1.0 } else { 1.0 };
    let shift = 0.5 / 3.0_f64.sqrt();
    let gp = [0.5 - shift, 0.5 + shift];
    let w_cell = h * h * h / 8.0;
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;

    let mut ae = [[0.0_f64; 12]; 12];
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let mut val = [[0.0_f64; 3]; 12];
                let mut curl = [[0.0_f64; 3]; 12];

                for (idx, &(b, c)) in PAIRS.iter().enumerate() {
                    let (fb, fc, dfb, dfc) = (hat(b, eta), hat(c, zeta), dhat(b), dhat(c));
                    val[idx] = [inv_h * fb * fc, 0.0, 0.0];
                    curl[idx] = [0.0, inv_h2 * fb * dfc, -inv_h2 * dfb * fc];
                }
                for (idx, &(a, c)) in PAIRS.iter().enumerate() {
                    let (fa, fc, dfa, dfc) = (hat(a, xi), hat(c, zeta), dhat(a), dhat(c));
                    val[4 + idx] = [0.0, inv_h * fa * fc, 0.0];
                    curl[4 + idx] = [-inv_h2 * fa * dfc, 0.0, inv_h2 * dfa * fc];
                }
                for (idx, &(a, b)) in PAIRS.iter().enumerate() {
                    let (fa, fb, dfa, dfb) = (hat(a, xi), hat(b, eta), dhat(a), dhat(b));
                    val[8 + idx] = [0.0, 0.0, inv_h * fa * fb];
                    curl[8 + idx] = [inv_h2 * fa * dfb, -inv_h2 * dfa * fb, 0.0];
                }

                for r in 0..12 {
                    for s in 0..12 {
                        let cdot = curl[r][0] * curl[s][0]
                            + curl[r][1] * curl[s][1]
                            + curl[r][2] * curl[s][2];
                        let vdot =
                            val[r][0] * val[s][0] + val[r][1] * val[s][1] + val[r][2] * val[s][2];
                        ae[r][s] += w_cell * (cdot + beta * vdot);
                    }
                }
            }
        }
    }

    let mut a_coo = Coo::<f64, usize>::new(n_edges, n_edges);
    for cz in 0..n_grid {
        for cy in 0..n_grid {
            for cx in 0..n_grid {
                let local = [
                    x_edge_id(cx, cy, cz),
                    x_edge_id(cx, cy + 1, cz),
                    x_edge_id(cx, cy, cz + 1),
                    x_edge_id(cx, cy + 1, cz + 1),
                    y_edge_id(cx, cy, cz),
                    y_edge_id(cx + 1, cy, cz),
                    y_edge_id(cx, cy, cz + 1),
                    y_edge_id(cx + 1, cy, cz + 1),
                    z_edge_id(cx, cy, cz),
                    z_edge_id(cx + 1, cy, cz),
                    z_edge_id(cx, cy + 1, cz),
                    z_edge_id(cx + 1, cy + 1, cz),
                ];

                for r in 0..12 {
                    for s in 0..12 {
                        if ae[r][s] != 0.0 {
                            a_coo.push(local[r], local[s], ae[r][s]);
                        }
                    }
                }
            }
        }
    }

    let mut g_coo = Coo::<f64, usize>::new(n_edges, n_nodes);
    for k in 0..np {
        for j in 0..np {
            for i in 0..n_grid {
                let e = x_edge_id(i, j, k);
                g_coo.push(e, node_id(i, j, k), -1.0);
                g_coo.push(e, node_id(i + 1, j, k), 1.0);
            }
        }
    }
    for k in 0..np {
        for j in 0..n_grid {
            for i in 0..np {
                let e = y_edge_id(i, j, k);
                g_coo.push(e, node_id(i, j, k), -1.0);
                g_coo.push(e, node_id(i, j + 1, k), 1.0);
            }
        }
    }
    for k in 0..n_grid {
        for j in 0..np {
            for i in 0..np {
                let e = z_edge_id(i, j, k);
                g_coo.push(e, node_id(i, j, k), -1.0);
                g_coo.push(e, node_id(i, j, k + 1), 1.0);
            }
        }
    }

    let (a_mat, _) = a_coo.compile_csr().unwrap();
    let (grad, _) = g_coo.compile_csr().unwrap();

    // Force multi-level auxiliary AMG hierarchies (`levels > 1`) for potential and all 3 vector
    // subspaces by capping direct coarse size at 16 (216 nodal unknowns -> multi-level V-cycles).
    let amg_opts = AmgOptions::default().with_max_coarse_size(16);
    let opts_mul = AmsOptions::default()
        .with_cycle(AmsCycle::SymmetricMultiplicative)
        .with_direct_coarse_limit(16)
        .with_amg_options(amg_opts);
    let opts_add = AmsOptions::default()
        .with_cycle(AmsCycle::Additive)
        .with_direct_coarse_limit(16)
        .with_amg_options(amg_opts);

    let ams_mul =
        AmsPreconditioner::build(a_mat.as_view(), grad.as_view(), &node_coords, opts_mul).unwrap();
    let ams_add =
        AmsPreconditioner::build(a_mat.as_view(), grad.as_view(), &node_coords, opts_add).unwrap();

    for (label, ams) in [
        ("SymmetricMultiplicative", &ams_mul),
        ("Additive", &ams_add),
    ] {
        let stats = ams.stats();
        assert!(
            stats.has_potential_subspace && stats.potential_amg_levels > 1,
            "{label}: expected multi-level scalar potential AMG, got {stats:?}"
        );
        assert!(
            stats.vector_amg_levels.iter().all(|&l| l > 1),
            "{label}: expected multi-level vector Poisson AMG on all axes, got {stats:?}"
        );
    }

    // Build a smooth manufactured right-hand side containing both curl and gradient modes.
    let x_true: Vec<f64> = (0..n_edges)
        .map(|e| (PI * (e as f64) / (n_edges as f64)).sin() + 0.25 * ((e % 17) as f64 * 0.3).cos())
        .collect();
    let mut rhs = vec![0.0_f64; n_edges];
    spmv(
        a_mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut rhs),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let cg_opts = IterativeOptions::<f64>::default()
        .with_max_iterations(120)
        .with_rtol(1e-10)
        .with_atol(0.0);

    // Single pre-sized MemBuffer covering both AMS cycles and full Cg::solve_in_place.
    let req = ams_mul
        .apply_scratch_req(exec)
        .or(ams_add.apply_scratch_req(exec))
        .or(Cg::scratch_req(&a_mat, &ams_mul, exec))
        .or(Cg::scratch_req(&a_mat, &ams_add, exec));
    let mut mem = MemBuffer::new(req);

    let mut z_out = vec![0.0_f64; n_edges];
    let mut x_mul = vec![0.0_f64; n_edges];
    let mut x_add = vec![0.0_f64; n_edges];

    // Warm up once before enabling allocation tracking.
    ams_mul
        .apply(
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut z_out),
            exec,
            MemStack::new(&mut mem),
        )
        .unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    // 1. Standalone AmsPreconditioner::apply and apply_trans (SymmetricMultiplicative and Additive).
    for _ in 0..3 {
        ams_mul
            .apply(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_out),
                exec,
                MemStack::new(&mut mem),
            )
            .unwrap();
        ams_add
            .apply(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_out),
                exec,
                MemStack::new(&mut mem),
            )
            .unwrap();
        for mode in [ConjTrans::Trans, ConjTrans::ConjTrans] {
            ams_mul
                .apply_trans(
                    mode,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut z_out),
                    exec,
                    MemStack::new(&mut mem),
                )
                .unwrap();
            ams_add
                .apply_trans(
                    mode,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut z_out),
                    exec,
                    MemStack::new(&mut mem),
                )
                .unwrap();
        }
    }

    // 2. Full Cg::solve_in_place with multi-level AmsPreconditioner (both cycles).
    x_mul.fill(0.0);
    let out_mul = Cg::solve_in_place(
        &a_mat,
        &ams_mul,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_mul),
        cg_opts,
        exec,
        MemStack::new(&mut mem),
    )
    .unwrap();

    x_add.fill(0.0);
    let out_add = Cg::solve_in_place(
        &a_mat,
        &ams_add,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_add),
        cg_opts,
        exec,
        MemStack::new(&mut mem),
    )
    .unwrap();

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "AmsPreconditioner::apply or Cg::solve_in_place with AMS allocated on heap!"
    );
    assert!(
        out_mul.is_converged() && out_add.is_converged(),
        "AMS-preconditioned CG did not converge: mul={out_mul:?}, add={out_add:?}"
    );
    assert!(x_mul.iter().all(|v| v.is_finite()) && x_add.iter().all(|v| v.is_finite()));
}

#[test]
fn sparse_complex_symmetric_ldlt_warm_solve_and_refactor_zero_heap_allocations() {
    use gemmstone_sparse::{
        Accum, ComplexSymmetricOptions, Magnitude, SparseComplexSymmetricLdlt,
        SparseComplexSymmetricLdltWorkspace, SymbolicComplexSymmetric, spmv,
    };

    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;

    // 1. 3D 6x6x6 reciprocal RF RLC admittance mesh (`n = 216`, `Y = Yᵀ ≠ Yᴴ`, supernodal).
    let (nx, ny, nz) = (6usize, 6usize, 6usize);
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

    let build_rf_mesh = |freq_hz: f64| -> gemmstone_sparse::CompressedMat<Complex<f64>, u32> {
        let omega = 2.0 * std::f64::consts::PI * freq_hz;
        let mut diag = vec![Complex::from_cartesian(0.0_f64, 0.0_f64); n];
        let mut coo = Coo::<Complex<f64>, u32>::with_capacity(n, n, n * 7);

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = idx(x, y, z);
                    let g_sh = 2.0e-2 + 1.5e-3 * (((x + 3 * y + 5 * z) % 7) as f64);
                    let c_sh = (0.35 + 0.04 * (((x * 2 + y + z) % 5) as f64)) * 1e-10;
                    let l_sh = (9.0 + 0.6 * (((x + y * 2 + z * 3) % 6) as f64)) * 1e-9;
                    diag[u] += Complex::from_cartesian(g_sh, omega * c_sh - 1.0 / (omega * l_sh));

                    let mut add_edge = |v: usize, axis: usize| {
                        let g_br = 0.06 + 0.015 * ((axis + ((x + y + z) % 4)) as f64);
                        let c_br = (0.22 + 0.03 * (((x * 3 + y + z + axis) % 5) as f64)) * 1e-10;
                        let l_br = (4.8 + 0.3 * (((x + y * 5 + z + axis) % 5) as f64)) * 1e-9;
                        let y_br =
                            Complex::from_cartesian(g_br, omega * c_br - 1.0 / (omega * l_br));
                        diag[u] += y_br;
                        diag[v] += y_br;
                        coo.push(u, v, -y_br);
                        coo.push(v, u, -y_br);
                    };

                    if x + 1 < nx {
                        add_edge(idx(x + 1, y, z), 0);
                    }
                    if y + 1 < ny {
                        add_edge(idx(x, y + 1, z), 1);
                    }
                    if z + 1 < nz {
                        add_edge(idx(x, y, z + 1), 2);
                    }
                }
            }
        }

        for (i, &d) in diag.iter().enumerate() {
            coo.push(i, i, d);
        }

        coo.compile_csc().unwrap().0
    };

    let y_f1 = build_rf_mesh(1.0e9);
    let y_f2 = build_rf_mesh(1.5e9);
    let csym_opts = ComplexSymmetricOptions::default();

    let sym =
        SymbolicComplexSymmetric::analyze(y_f1.pattern(), csym_opts, exec, MemStack::new(&mut []))
            .unwrap();

    // 2. Zero-diagonal resonant complex-symmetric matrix (`n_bk = 24`) triggering 2x2 BK pivots.
    let n_bk = 24usize;
    let mut bk_coo = Coo::<Complex<f64>, u32>::new(n_bk, n_bk);
    for i in (0..n_bk).step_by(2) {
        let e = Complex::from_cartesian(1.2 + 0.05 * (i as f64), 0.9 - 0.02 * (i as f64));
        bk_coo.push(i, i + 1, e);
        bk_coo.push(i + 1, i, e);
        if i + 2 < n_bk {
            let c = Complex::from_cartesian(0.25, -0.35);
            bk_coo.push(i + 1, i + 2, c);
            bk_coo.push(i + 2, i + 1, c);
        }
    }
    let (y_bk, _) = bk_coo.compile_csc().unwrap();
    let sym_bk =
        SymbolicComplexSymmetric::analyze(y_bk.pattern(), csym_opts, exec, MemStack::new(&mut []))
            .unwrap();

    let nrhs = 3usize;
    let req = sym
        .factor_scratch_req::<f64>(exec)
        .or(sym.refactor_scratch_req::<f64>(exec))
        .or(sym.solve_scratch_req::<f64>(nrhs, exec))
        .or(sym_bk.factor_scratch_req::<f64>(exec))
        .or(sym_bk.solve_scratch_req::<f64>(nrhs, exec));
    let mut mem = MemBuffer::new(req);

    let mut fac = SparseComplexSymmetricLdlt::factor(
        y_f1.as_view(),
        &sym,
        csym_opts,
        exec,
        MemStack::new(&mut mem),
    )
    .unwrap();
    assert!(fac.uses_supernodal());

    let mut ws = SparseComplexSymmetricLdltWorkspace::<f64, u32>::new(&sym, csym_opts);
    ws.factor(y_f1.as_view(), (exec, MemStack::new(&mut mem)))
        .unwrap();

    let fac_bk = SparseComplexSymmetricLdlt::factor(
        y_bk.as_view(),
        &sym_bk,
        csym_opts,
        exec,
        MemStack::new(&mut mem),
    )
    .unwrap();
    assert!(
        fac_bk.num_2x2_pivots() > 0,
        "expected 2x2 complex-symmetric pivots on zero-diagonal system"
    );

    let rhs_mat_orig: Vec<Complex<f64>> = (0..n * nrhs)
        .map(|k| Complex::from_cartesian(((k % 19) as f64) * 0.25 - 2.0, ((k % 13) as f64) * 0.2))
        .collect();
    let rhs_vec_orig: Vec<Complex<f64>> = (0..n)
        .map(|k| Complex::from_cartesian((k % 11) as f64 * 0.3 - 1.0, (k % 7) as f64 * 0.25))
        .collect();
    let rhs_bk_mat_orig: Vec<Complex<f64>> = (0..n_bk * nrhs)
        .map(|k| Complex::from_cartesian((k % 17) as f64 * 0.2 - 1.5, (k % 9) as f64 * 0.3))
        .collect();
    let rhs_bk_vec_orig: Vec<Complex<f64>> = (0..n_bk)
        .map(|k| Complex::from_cartesian((k % 13) as f64 * 0.25 - 1.0, (k % 5) as f64 * 0.4))
        .collect();

    let mut rhs_mat = rhs_mat_orig.clone();
    let mut rhs_vec = rhs_vec_orig.clone();
    let mut rhs_bk_mat = rhs_bk_mat_orig.clone();
    let mut rhs_bk_vec = rhs_bk_vec_orig.clone();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..3 {
        // Warm static supernodal refactor + workspace refactor.
        fac.refactor(
            y_f2.as_view(),
            &sym,
            csym_opts,
            exec,
            MemStack::new(&mut mem),
        )
        .unwrap();
        let ws_fac = ws
            .factor(y_f2.as_view(), (exec, MemStack::new(&mut mem)))
            .unwrap();

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            rhs_mat.copy_from_slice(&rhs_mat_orig);
            fac.solve_in_place(
                MatrixViewMut::from_row_major(&mut rhs_mat, n, nrhs).unwrap(),
                mode,
                exec,
                MemStack::new(&mut mem),
            )
            .unwrap();

            rhs_vec.copy_from_slice(&rhs_vec_orig);
            ws_fac
                .solve_vec_in_place(
                    VectorViewMut::from_slice(&mut rhs_vec),
                    mode,
                    exec,
                    MemStack::new(&mut mem),
                )
                .unwrap();

            rhs_bk_mat.copy_from_slice(&rhs_bk_mat_orig);
            fac_bk
                .solve_in_place(
                    MatrixViewMut::from_row_major(&mut rhs_bk_mat, n_bk, nrhs).unwrap(),
                    mode,
                    exec,
                    MemStack::new(&mut mem),
                )
                .unwrap();

            rhs_bk_vec.copy_from_slice(&rhs_bk_vec_orig);
            fac_bk
                .solve_vec_in_place(
                    VectorViewMut::from_slice(&mut rhs_bk_vec),
                    mode,
                    exec,
                    MemStack::new(&mut mem),
                )
                .unwrap();
        }
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "warm SparseComplexSymmetricLdlt refactor or solve_in_place allocated on heap!"
    );

    // Verify last solve (`ConjTrans`) residuals on both supernodal and 2x2 BK factors.
    let mut check = vec![Complex::from_cartesian(0.0, 0.0); n];
    spmv(
        y_f2.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&rhs_vec),
        VectorViewMut::from_slice(&mut check),
        Accum::Replace,
        Complex::from_cartesian(1.0, 0.0),
    )
    .unwrap();
    let max_err = check
        .iter()
        .zip(&rhs_vec_orig)
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1e-11,
        "supernodal csym residual too high: {max_err:e}"
    );

    let mut check_bk = vec![Complex::from_cartesian(0.0, 0.0); n_bk];
    spmv(
        y_bk.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&rhs_bk_vec),
        VectorViewMut::from_slice(&mut check_bk),
        Accum::Replace,
        Complex::from_cartesian(1.0, 0.0),
    )
    .unwrap();
    let max_err_bk = check_bk
        .iter()
        .zip(&rhs_bk_vec_orig)
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err_bk < 1e-11,
        "2x2 BK csym residual too high: {max_err_bk:e}"
    );
}

#[test]
fn sparse_indefinite_kkt_ldlt_and_preconditioners_zero_heap_allocations() {
    use gemmstone_sparse::{
        KktBlockDiagPreconditioner, KktBlockTriangularPreconditioner, KktConstraintPreconditioner,
        Preconditioner, SparseKktOptions, SparseKktSolver, SparseSaddleSystem,
    };

    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;

    // Build a genuine 2D bubble-enriched staggered Stokes KKT saddle-point system
    // (`n = 144` primal, `m = 48` dual, `total = 192`, `C = None`) guaranteeing 2x2 BK pivots.
    let build_stokes = |viscosity: f64| -> SparseSaddleSystem<f64> {
        let (nx, ny) = (8usize, 6usize);
        let m = nx * ny;
        let n = 3 * m;
        let mut h_coo = Coo::<f64>::with_capacity(n, n, 7 * n);

        for field in 0..3usize {
            let base = field * m;
            let boost = match field {
                0 => 0.15,
                1 => 0.2,
                _ => 1.5,
            };

            for py in 0..ny {
                for px in 0..nx {
                    let i = base + py * nx + px;
                    h_coo.push(i, i, viscosity * (4.0 + boost));
                    if px + 1 < nx {
                        h_coo.push(i, i + 1, -viscosity);
                        h_coo.push(i + 1, i, -viscosity);
                    }
                    if py + 1 < ny {
                        h_coo.push(i, i + nx, -viscosity);
                        h_coo.push(i + nx, i, -viscosity);
                    }
                }
            }
        }

        let couple = -0.1 * viscosity;
        for cell in 0..m {
            let (u, v, b) = (cell, m + cell, 2 * m + cell);
            h_coo.push(u, b, couple);
            h_coo.push(b, u, couple);
            h_coo.push(v, b, couple);
            h_coo.push(b, v, couple);
        }

        let mut j_coo = Coo::<f64>::with_capacity(m, n, 6 * m);
        for py in 0..ny {
            for px in 0..nx {
                let p = py * nx + px;
                j_coo.push(p, p, 1.0);
                if px > 0 {
                    j_coo.push(p, p - 1, -1.0);
                }
                j_coo.push(p, m + p, 1.0);
                if py > 0 {
                    j_coo.push(p, m + p - nx, -1.0);
                }
                j_coo.push(p, 2 * m + p, 0.5);
            }
        }

        let (h, _) = h_coo.compile_csc().unwrap();
        let (j, _) = j_coo.compile_csc().unwrap();
        SparseSaddleSystem::new(h, j, None).unwrap()
    };

    let sys1 = build_stokes(1.25);
    let sys2 = build_stokes(2.10);
    let k1 = sys1.assemble_csc().unwrap();
    let k2 = sys2.assemble_csc().unwrap();
    let total = sys1.dim();
    let nrhs = 3usize;

    // Direct indefinite `SparseLdlt` with 2x2 Bunch–Kaufman pivots.
    let sym = SymbolicCholesky::analyze_indefinite(
        k1.pattern(),
        CholeskyOptions::default(),
        exec,
        MemStack::new(&mut []),
    )
    .unwrap();

    let mut ldlt_buf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(exec)
            .or(sym.refactor_scratch_req::<f64>(exec))
            .or(sym.solve_scratch_req::<f64>(nrhs, exec)),
    );
    let mut ldlt =
        SparseLdlt::factor(k1.as_view(), &sym, exec, MemStack::new(&mut ldlt_buf)).unwrap();
    assert!(
        ldlt.num_2x2_pivots() > 0,
        "expected 2x2 Bunch–Kaufman pivots on zero-diagonal Stokes KKT"
    );
    assert_eq!(ldlt.inertia(), (sys1.primal_dim(), sys1.dual_dim(), 0));

    // Direct `SparseKktSolver` + all 3 iterative KKT preconditioners.
    let mut kkt_solver = SparseKktSolver::factor(&sys1, SparseKktOptions::default(), exec).unwrap();
    assert!(kkt_solver.num_2x2_pivots() > 0);

    let pre_diag = KktBlockDiagPreconditioner::new(&sys1).unwrap();
    let pre_tri = KktBlockTriangularPreconditioner::new(&sys1).unwrap();
    let pre_con = KktConstraintPreconditioner::new(&sys1).unwrap();
    assert_eq!(pre_con.inertia(), (sys1.primal_dim(), sys1.dual_dim(), 0));

    let opts_it = IterativeOptions::<f64>::default()
        .with_max_iterations(80)
        .with_rtol(1e-10)
        .with_atol(0.0)
        .with_restart(30);

    let mut pre_buf = MemBuffer::new(
        kkt_solver
            .solve_scratch_req(nrhs, exec)
            .or(pre_diag.apply_scratch_req(exec))
            .or(pre_tri.apply_scratch_req(exec))
            .or(pre_con.apply_scratch_req(exec))
            .or(Minres::scratch_req(&sys1, &pre_diag, exec))
            .or(Gmres::scratch_req(&sys1, &pre_tri, opts_it.restart, exec))
            .or(Gmres::scratch_req(&sys1, &pre_con, opts_it.restart, exec)),
    );

    let rhs_vec_orig: Vec<f64> = (0..total)
        .map(|i| ((i as f64) * 0.17).sin() + 0.25 * ((i as f64) * 0.09).cos())
        .collect();
    let rhs_mat_orig: Vec<f64> = (0..total * nrhs)
        .map(|i| ((i as f64) * 0.13).cos() - 0.15)
        .collect();

    let mut rhs_vec = rhs_vec_orig.clone();
    let mut rhs_mat = rhs_mat_orig.clone();
    let mut z_out = vec![0.0_f64; total];
    let mut x_minres = vec![0.0_f64; total];
    let mut x_gmres_tri = vec![0.0_f64; total];
    let mut x_gmres_con = vec![0.0_f64; total];

    // Warm up once before enabling allocation tracking.
    ldlt.refactor_in_place(k1.as_view(), exec, MemStack::new(&mut ldlt_buf))
        .unwrap();
    kkt_solver.refactor(&sys1, exec).unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    // 1. Indefinite SparseLdlt (with 2x2 BK pivots) warm refactor + multi-RHS/vector solve.
    for _ in 0..3 {
        ldlt.refactor_in_place(k2.as_view(), exec, MemStack::new(&mut ldlt_buf))
            .unwrap();

        rhs_mat.copy_from_slice(&rhs_mat_orig);
        ldlt.solve_in_place(
            MatrixViewMut::from_row_major(&mut rhs_mat, total, nrhs).unwrap(),
            exec,
            MemStack::new(&mut ldlt_buf),
        )
        .unwrap();

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            rhs_vec.copy_from_slice(&rhs_vec_orig);
            ldlt.solve_vec_trans_in_place(
                VectorViewMut::from_slice(&mut rhs_vec),
                mode,
                exec,
                MemStack::new(&mut ldlt_buf),
            )
            .unwrap();
        }
    }

    // 2. SparseKktSolver warm refactor + solve_in_place + Preconditioner::apply.
    kkt_solver.refactor(&sys2, exec).unwrap();
    rhs_mat.copy_from_slice(&rhs_mat_orig);
    kkt_solver
        .solve_in_place(
            MatrixViewMut::from_row_major(&mut rhs_mat, total, nrhs).unwrap(),
            ConjTrans::NoTrans,
            exec,
            MemStack::new(&mut pre_buf),
        )
        .unwrap();
    kkt_solver
        .apply(
            VectorView::from_slice(&rhs_vec_orig),
            VectorViewMut::from_slice(&mut z_out),
            exec,
            MemStack::new(&mut pre_buf),
        )
        .unwrap();

    // 3. KktBlockDiagPreconditioner / KktBlockTriangularPreconditioner / KktConstraintPreconditioner
    //    apply + apply_trans across NoTrans, Trans, ConjTrans.
    pre_diag
        .apply(
            VectorView::from_slice(&rhs_vec_orig),
            VectorViewMut::from_slice(&mut z_out),
            exec,
            MemStack::new(&mut pre_buf),
        )
        .unwrap();
    pre_tri
        .apply(
            VectorView::from_slice(&rhs_vec_orig),
            VectorViewMut::from_slice(&mut z_out),
            exec,
            MemStack::new(&mut pre_buf),
        )
        .unwrap();
    pre_con
        .apply(
            VectorView::from_slice(&rhs_vec_orig),
            VectorViewMut::from_slice(&mut z_out),
            exec,
            MemStack::new(&mut pre_buf),
        )
        .unwrap();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        pre_diag
            .apply_trans(
                mode,
                VectorView::from_slice(&rhs_vec_orig),
                VectorViewMut::from_slice(&mut z_out),
                exec,
                MemStack::new(&mut pre_buf),
            )
            .unwrap();

        pre_tri
            .apply_trans(
                mode,
                VectorView::from_slice(&rhs_vec_orig),
                VectorViewMut::from_slice(&mut z_out),
                exec,
                MemStack::new(&mut pre_buf),
            )
            .unwrap();

        pre_con
            .apply_trans(
                mode,
                VectorView::from_slice(&rhs_vec_orig),
                VectorViewMut::from_slice(&mut z_out),
                exec,
                MemStack::new(&mut pre_buf),
            )
            .unwrap();
    }

    // 4. Full preconditioned Minres & Gmres solves on matrix-free SparseSaddleSystem.
    x_minres.fill(0.0);
    let o_minres = Minres::solve_in_place(
        &sys1,
        &pre_diag,
        VectorView::from_slice(&rhs_vec_orig),
        VectorViewMut::from_slice(&mut x_minres),
        opts_it,
        exec,
        MemStack::new(&mut pre_buf),
    )
    .unwrap();

    x_gmres_tri.fill(0.0);
    let o_tri = Gmres::solve_in_place(
        &sys1,
        &pre_tri,
        VectorView::from_slice(&rhs_vec_orig),
        VectorViewMut::from_slice(&mut x_gmres_tri),
        opts_it,
        exec,
        MemStack::new(&mut pre_buf),
    )
    .unwrap();

    x_gmres_con.fill(0.0);
    let o_con = Gmres::solve_in_place(
        &sys1,
        &pre_con,
        VectorView::from_slice(&rhs_vec_orig),
        VectorViewMut::from_slice(&mut x_gmres_con),
        opts_it,
        exec,
        MemStack::new(&mut pre_buf),
    )
    .unwrap();

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "Indefinite KKT SparseLdlt or KKT preconditioners/Krylov allocated on heap!"
    );
    assert!(
        o_minres.is_converged() && o_tri.is_converged() && o_con.is_converged(),
        "KKT Krylov solves did not converge: minres={o_minres:?}, tri={o_tri:?}, con={o_con:?}"
    );
    assert!(rhs_vec.iter().all(|v| v.is_finite()));
}
