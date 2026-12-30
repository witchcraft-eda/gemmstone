//! Wave 3 (`GM26` + `GM27`) release benchmark suite measuring:
//! - `GM26`: `BlockSaAmgPreconditioner` (CPU + Metal GPU) on 3D elasticity, `FieldSplit`
//!   (`DiagSchur`/`AmgSchur`/`Lsc`/`Pcd`/`Bfbt`), `GeneoRas` & `Bddc` on a `10^6`-contrast PDE,
//!   `R-PCG`/`R-MINRES` iteration savings across 5 shifted systems, and `Blendenpik`/`LSRN` on
//!   tall-skinny `200,000 × 128` least squares vs unpreconditioned LSQR & dense QR.
//! - `GM27`: 3D `1/r` `H2Matrix` linear `O(N)` build/RAM/matvec scaling at `N = 8,192 -> 32,768
//!   -> 131,072` DOFs (`<= 1e-8` sampled exact row error) + 3D BEM Krylov solve, and
//!   `tt_rand_round` / `randomized_st_hosvd` / parallel contractions vs deterministic serial
//!   baselines.

use cauldrun_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
use gemmstone::dense::{Mat, Qr};
use gemmstone::iterative::{
    Cg, FlexibleCg, Gmres, IterativeOptions, Lsqr, LsqrOptions, Minres, RecycledMinres,
    RecycledMinresOptions, RecycledPcg, RecycledPcgOptions,
};
use gemmstone::lowrank::{
    BlendenpikSolver, DeterministicRng, H2Matrix, H2Options, H2PrecondKind, H2PrecondOptions,
    H2Preconditioner, KrylovLsMethod, LsrnSolver, SketchKind, SketchLsOptions,
};
use gemmstone::metal::MetalBlockSaAmgPreconditioner;
use gemmstone::sparse::{
    AmgOptions, BcsrMat, BddcMode, BddcOptions, BddcPreconditioner, BlockSaAmgOptions,
    BlockSaAmgPreconditioner, BlockSaSmoother, CompressedMat, Coo, FieldSolverKind, FieldSplitMode,
    FieldSplitOptions, FieldSplitPreconditioner, FieldSplitSpec, GeneoMode, GeneoRasOptions,
    GeneoRasPreconditioner, PcdOperators, RasOptions, RasPartitioner, RasPreconditioner,
    SchurApprox, SchurFactorType, rigid_body_modes_3d,
};
use gemmstone::tensor::{
    RandomizedTuckerOptions, Tensor, TensorContractWorkspace, TensorTrain, TtOptions,
    TtRandRoundOptions, TtSketchKind, contract_into, mode_product_into, randomized_st_hosvd,
    st_hosvd, tt_rand_round,
};
use gemmstone::{
    Accum, ConjTrans, Executor, IdentityPreconditioner, MatrixView, MemBuffer, MemStack, Scratch,
    VectorView, VectorViewMut,
};
use std::time::Instant;

fn build_3d_elasticity(
    nx: usize,
    ny: usize,
    nz: usize,
    nu: f64,
) -> (BcsrMat<f64, usize, usize>, Vec<[f64; 3]>) {
    let n_nodes = nx * ny * nz;
    let n = n_nodes * 3;
    let mut coords = Vec::with_capacity(n_nodes);
    let idx = |i: usize, j: usize, k: usize| -> usize { (k * ny + j) * nx + i };

    let hx = 1.0 / ((nx - 1).max(1) as f64);
    let hy = 1.0 / ((ny - 1).max(1) as f64);
    let hz = 1.0 / ((nz - 1).max(1) as f64);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                coords.push([i as f64 * hx, j as f64 * hy, k as f64 * hz]);
            }
        }
    }

    let young = 1.0;
    let lambda = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = young / (2.0 * (1.0 + nu));
    let c11 = lambda + 2.0 * mu;
    let c12 = lambda;
    let c44 = mu;
    let mut coo = Coo::<f64, usize>::new(n, n);

    let mut add_spring = |a: usize, b: usize, dir: [f64; 3], k_n: f64, k_t: f64| {
        let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let d = [dir[0] / norm, dir[1] / norm, dir[2] / norm];
        let mut ke = [[0.0_f64; 3]; 3];

        for r in 0..3 {
            for c in 0..3 {
                let delta = if r == c { 1.0 } else { 0.0 };
                ke[r][c] = k_n * d[r] * d[c] + k_t * (delta - d[r] * d[c]);
            }
        }

        for (r, row) in ke.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                coo.push(a * 3 + r, a * 3 + c, v);
                coo.push(b * 3 + r, b * 3 + c, v);
                coo.push(a * 3 + r, b * 3 + c, -v);
                coo.push(b * 3 + r, a * 3 + c, -v);
            }
        }
    };

    let k_axial = c11;
    let k_diag = 0.35 * (c12 + c44);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let u = idx(i, j, k);

                if i + 1 < nx {
                    add_spring(u, idx(i + 1, j, k), [hx, 0.0, 0.0], k_axial, 0.25 * c44);
                }

                if j + 1 < ny {
                    add_spring(u, idx(i, j + 1, k), [0.0, hy, 0.0], k_axial, 0.25 * c44);
                }

                if k + 1 < nz {
                    add_spring(u, idx(i, j, k + 1), [0.0, 0.0, hz], k_axial, 0.25 * c44);
                }

                if i + 1 < nx && j + 1 < ny {
                    add_spring(u, idx(i + 1, j + 1, k), [hx, hy, 0.0], k_diag, 0.0);
                    add_spring(
                        idx(i + 1, j, k),
                        idx(i, j + 1, k),
                        [-hx, hy, 0.0],
                        k_diag,
                        0.0,
                    );
                }

                if i + 1 < nx && k + 1 < nz {
                    add_spring(u, idx(i + 1, j, k + 1), [hx, 0.0, hz], k_diag, 0.0);
                    add_spring(
                        idx(i + 1, j, k),
                        idx(i, j, k + 1),
                        [-hx, 0.0, hz],
                        k_diag,
                        0.0,
                    );
                }

                if j + 1 < ny && k + 1 < nz {
                    add_spring(u, idx(i, j + 1, k + 1), [0.0, hy, hz], k_diag, 0.0);
                    add_spring(
                        idx(i, j + 1, k),
                        idx(i, j, k + 1),
                        [0.0, -hy, hz],
                        k_diag,
                        0.0,
                    );
                }
            }
        }
    }

    for k in 0..nz {
        for j in 0..ny {
            let u = idx(0, j, k);

            for d in 0..3 {
                coo.push(u * 3 + d, u * 3 + d, 2.0 * k_axial);
            }
        }
    }

    let csr = coo.compile_csr().unwrap().0;
    let bcsr = BcsrMat::<f64, usize, usize>::from_compressed(csr.as_view(), 3, 3).unwrap();

    (bcsr, coords)
}

fn build_2d_oseen(
    side: usize,
    viscosity: f64,
    wind: (f64, f64),
) -> (CompressedMat<f64, usize>, usize, usize, PcdOperators<f64>) {
    let n_cells = side * side;
    let n_v = 2 * n_cells;
    let n_p = n_cells;
    let n = n_v + n_p;
    let h = 1.0 / (side as f64);
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let cell = |i: usize, j: usize| -> usize { j * side + i };

    let mut coo = Coo::<f64, usize>::new(n, n);
    let mut mp_coo = Coo::<f64, usize>::new(n_p, n_p);
    let mut fp_coo = Coo::<f64, usize>::new(n_p, n_p);
    let mut ap_coo = Coo::<f64, usize>::new(n_p, n_p);

    for comp in 0..2 {
        let base = comp * n_cells;

        for j in 0..side {
            for i in 0..side {
                let u = base + cell(i, j);
                let mut diag = 4.0 * viscosity * inv_h2 + (wind.0.abs() + wind.1.abs()) * inv_h;

                if i > 0 {
                    coo.push(
                        u,
                        base + cell(i - 1, j),
                        -viscosity * inv_h2 - wind.0.max(0.0) * inv_h,
                    );
                } else {
                    diag += viscosity * inv_h2;
                }

                if i + 1 < side {
                    coo.push(
                        u,
                        base + cell(i + 1, j),
                        -viscosity * inv_h2 - (-wind.0).max(0.0) * inv_h,
                    );
                } else {
                    diag += viscosity * inv_h2;
                }

                if j > 0 {
                    coo.push(
                        u,
                        base + cell(i, j - 1),
                        -viscosity * inv_h2 - wind.1.max(0.0) * inv_h,
                    );
                } else {
                    diag += viscosity * inv_h2;
                }

                if j + 1 < side {
                    coo.push(
                        u,
                        base + cell(i, j + 1),
                        -viscosity * inv_h2 - (-wind.1).max(0.0) * inv_h,
                    );
                } else {
                    diag += viscosity * inv_h2;
                }

                coo.push(u, u, diag);
            }
        }
    }

    let stab_beta = 0.1 * h * h / viscosity;

    for j in 0..side {
        for i in 0..side {
            let p_idx = cell(i, j);
            let p_row = n_v + p_idx;
            let ux_c = cell(i, j);
            let uy_c = n_cells + cell(i, j);

            if i + 1 < side {
                let ux_r = cell(i + 1, j);
                coo.push(p_row, ux_r, inv_h);
                coo.push(ux_r, p_row, inv_h);
            }

            coo.push(p_row, ux_c, -inv_h);
            coo.push(ux_c, p_row, -inv_h);

            if j + 1 < side {
                let uy_t = n_cells + cell(i, j + 1);
                coo.push(p_row, uy_t, inv_h);
                coo.push(uy_t, p_row, inv_h);
            }

            coo.push(p_row, uy_c, -inv_h);
            coo.push(uy_c, p_row, -inv_h);

            let mut c_diag = 1e-2 / viscosity;
            let mut ap_diag = 0.0;
            let mut fp_diag = (wind.0.abs() + wind.1.abs()) * inv_h;

            for (ni, nj, dir_w) in [
                (i.wrapping_sub(1), j, wind.0.max(0.0)),
                (i + 1, j, (-wind.0).max(0.0)),
                (i, j.wrapping_sub(1), wind.1.max(0.0)),
                (i, j + 1, (-wind.1).max(0.0)),
            ] {
                if ni < side && nj < side {
                    let nb = cell(ni, nj);
                    c_diag += stab_beta * inv_h2;
                    coo.push(p_row, n_v + nb, stab_beta * inv_h2);
                    ap_diag += inv_h2;
                    ap_coo.push(p_idx, nb, -inv_h2);
                    fp_diag += viscosity * inv_h2;
                    fp_coo.push(p_idx, nb, -viscosity * inv_h2 - dir_w * inv_h);
                } else {
                    ap_diag += inv_h2;
                    fp_diag += viscosity * inv_h2;
                }
            }

            coo.push(p_row, p_row, -c_diag);
            mp_coo.push(p_idx, p_idx, 1.0 / viscosity);
            ap_coo.push(p_idx, p_idx, ap_diag);
            fp_coo.push(p_idx, p_idx, fp_diag);
        }
    }

    let mat = coo.compile_csr().unwrap().0;
    let mp = mp_coo.compile_csr().unwrap().0;
    let fp = fp_coo.compile_csr().unwrap().0;
    let ap = ap_coo.compile_csr().unwrap().0;
    let pcd = PcdOperators::new(mp, fp, ap)
        .with_laplacian_solver(FieldSolverKind::Amg(AmgOptions::default()))
        .with_mass_solver(FieldSolverKind::Jacobi);

    (mat, n_v, n_p, pcd)
}

fn build_2d_high_contrast(side: usize, contrast: f64) -> CompressedMat<f64, usize> {
    let n = side * side;
    let mut coo = Coo::<f64, usize>::new(n, n);
    let idx = |i: usize, j: usize| -> usize { j * side + i };
    let coeff = |i: usize, j: usize| -> f64 {
        if j % 5 == 2 || (i % 7 == 3 && j > 1 && j + 2 < side) {
            contrast
        } else {
            1.0
        }
    };

    for j in 0..side {
        for i in 0..side {
            let u = idx(i, j);
            let cu = coeff(i, j);
            let mut diag = 0.0;

            for (ni, nj) in [
                (i.wrapping_sub(1), j),
                (i + 1, j),
                (i, j.wrapping_sub(1)),
                (i, j + 1),
            ] {
                if ni < side && nj < side {
                    let v = idx(ni, nj);
                    let cv = coeff(ni, nj);
                    let k_edge = (2.0 * cu * cv) / (cu + cv);
                    coo.push(u, v, -k_edge);
                    diag += k_edge;
                } else if i == 0 {
                    diag += cu;
                }
            }

            coo.push(u, u, diag);
        }
    }

    coo.compile_csr().unwrap().0
}

fn bench_gm26(exec: Executor<'_>) {
    println!("\n=== GM26: Multi-Physics Convergence Suite ===");

    // 1. Block SA-AMG on 3D elasticity (CPU Seq, Par, and Metal GPU).
    println!("\n[GM26.1] Block SA-AMG (3D Vector Elasticity, 3 DOFs/node + 6 rigid-body modes):");

    for &side in &[8usize, 12, 16] {
        let (a, coords) = build_3d_elasticity(side, side, side, 0.30);
        let ns = rigid_body_modes_3d::<f64>(&coords).unwrap();
        let n = a.nrows();
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();

        let opts = BlockSaAmgOptions::default()
            .with_smoother(BlockSaSmoother::Chebyshev {
                degree: 2,
                lower_ratio: 0.08,
            })
            .with_max_coarse_size(128);

        let t0 = Instant::now();
        let amg =
            BlockSaAmgPreconditioner::build_with_near_nullspace(&a, ns.view(), opts, exec).unwrap();
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut x = vec![0.0_f64; n];
        let mut buf = MemBuffer::new(Cg::scratch_req(&a, &amg, exec));
        let t1 = Instant::now();
        let out = Cg::solve_in_place(
            &a,
            &amg,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x),
            IterativeOptions::default()
                .with_rtol(1e-8)
                .with_max_iterations(100),
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let cpu_ms = t1.elapsed().as_secs_f64() * 1e3;

        // Mixed-precision FP64 FlexibleCg + FP32 Metal GPU Block SA-AMG V-cycle (rtol=1e-8).
        let m_amg =
            MetalBlockSaAmgPreconditioner::build_from_f64(&a, Some(ns.view()), opts, 64, exec)
                .unwrap();
        let mut x_m = vec![0.0_f64; n];
        let mut m_buf = MemBuffer::new(FlexibleCg::scratch_req(&a, &m_amg, exec));
        let t2 = Instant::now();
        let out_m = FlexibleCg::solve_in_place(
            &a,
            &m_amg,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x_m),
            IterativeOptions::default()
                .with_rtol(1e-8)
                .with_max_iterations(100),
            exec,
            MemStack::new(&mut m_buf),
        )
        .unwrap();
        let metal_ms = t2.elapsed().as_secs_f64() * 1e3;

        println!(
            "  {side}x{side}x{side} (N={n:5}, lvls={}): CPU setup={setup_ms:6.2}ms, PCG {:2} iters ({cpu_ms:6.2}ms) | Metal FP32-AMG+FP64-FCG(gpu={}): {:2} iters ({metal_ms:6.2}ms, ok={})",
            amg.num_levels(),
            out.iterations(),
            m_amg.is_using_metal(),
            out_m.iterations(),
            out_m.is_converged(),
        );
    }

    // 2. FieldSplit Schur Preconditioners on 2D Oseen saddle-point problem.
    println!("\n[GM26.2] FieldSplit Schur Preconditioners (2D Oseen, Re=20, 20x20 -> N=1200):");
    let (oseen, n_v, n_p, pcd) = build_2d_oseen(20, 0.05, (1.0, 0.5));
    let n_os = n_v + n_p;
    let spec = FieldSplitSpec::from_block_sizes(&[n_v, n_p]).unwrap();
    let rhs_os: Vec<f64> = (0..n_os).map(|i| ((i as f64) * 0.23).sin() + 0.1).collect();

    for (label, approx, use_pcd) in [
        ("DiagSchur", SchurApprox::DiagSchur, false),
        ("AmgSchur", SchurApprox::AmgSchur, false),
        ("Lsc", SchurApprox::Lsc, false),
        ("Bfbt", SchurApprox::Bfbt, false),
        ("Pcd", SchurApprox::Pcd, true),
    ] {
        let mut opts = FieldSplitOptions::<f64>::default()
            .with_mode(FieldSplitMode::Schur {
                factor_type: SchurFactorType::Full,
                approx,
            })
            .with_field_solvers(vec![
                FieldSolverKind::Amg(AmgOptions::default()),
                FieldSolverKind::Amg(AmgOptions::default()),
            ]);

        if use_pcd {
            opts = opts.with_pcd(pcd.clone());
        }
        let t0 = Instant::now();
        let fs =
            FieldSplitPreconditioner::build(oseen.as_view(), spec.clone(), opts, exec).unwrap();
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut x = vec![0.0_f64; n_os];
        let mut buf = MemBuffer::new(Gmres::scratch_req(&oseen, &fs, 40, exec));
        let t1 = Instant::now();
        let out = Gmres::solve_in_place(
            &oseen,
            &fs,
            VectorView::from_slice(&rhs_os),
            VectorViewMut::from_slice(&mut x),
            IterativeOptions::default()
                .with_rtol(1e-9)
                .with_max_iterations(120)
                .with_restart(40),
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let solve_ms = t1.elapsed().as_secs_f64() * 1e3;

        println!(
            "  {label:10}: setup={setup_ms:6.2}ms, GMRES={:2} iters ({solve_ms:6.2}ms, ok={})",
            out.iterations(),
            out.is_converged()
        );
    }

    // 3. GenEO-RAS & BDDC on 10^6 high-contrast heterogeneous diffusion PDE.
    println!(
        "\n[GM26.3] High-Contrast 10^6 Heterogeneous Diffusion (40x40 -> N=1600, 16 subdomains):"
    );
    let a_hc = build_2d_high_contrast(40, 1e6);
    let n_hc = a_hc.nrows();
    let rhs_hc: Vec<f64> = (0..n_hc).map(|i| ((i as f64) * 0.19).cos() + 0.5).collect();

    let ras1 = RasPreconditioner::setup(
        a_hc.as_view(),
        RasOptions::default()
            .with_num_subdomains(16)
            .with_overlap(1)
            .with_partitioner(RasPartitioner::MultilevelKway),
        exec,
    )
    .unwrap();
    let mut x = vec![0.0_f64; n_hc];
    let mut buf = MemBuffer::new(Gmres::scratch_req(&a_hc, &ras1, 50, exec));
    let t0 = Instant::now();
    let out_ras1 = Gmres::solve_in_place(
        &a_hc,
        &ras1,
        VectorView::from_slice(&rhs_hc),
        VectorViewMut::from_slice(&mut x),
        IterativeOptions::default()
            .with_rtol(1e-9)
            .with_max_iterations(150)
            .with_restart(50),
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    println!(
        "  1-level RAS (MultilevelKway):  GMRES {:3} iters (ok={}, {:6.2}ms)",
        out_ras1.iterations(),
        out_ras1.is_converged(),
        t0.elapsed().as_secs_f64() * 1e3
    );

    let t0 = Instant::now();
    let geneo = GeneoRasPreconditioner::setup(
        a_hc.as_view(),
        GeneoRasOptions::default()
            .with_num_subdomains(16)
            .with_overlap(2)
            .with_eig_threshold(0.50)
            .with_max_modes_per_subdomain(12)
            .with_mode(GeneoMode::HybridSymmetric),
        exec,
    )
    .unwrap();
    let g_setup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut x_g = vec![0.0_f64; n_hc];
    let mut buf_g = MemBuffer::new(Cg::scratch_req(&a_hc, &geneo, exec));
    let t1 = Instant::now();
    let out_g = Cg::solve_in_place(
        &a_hc,
        &geneo,
        VectorView::from_slice(&rhs_hc),
        VectorViewMut::from_slice(&mut x_g),
        IterativeOptions::default()
            .with_rtol(1e-9)
            .with_max_iterations(100),
        exec,
        MemStack::new(&mut buf_g),
    )
    .unwrap();
    println!(
        "  2-level GenEO-RAS (coarse={:3}): PCG   {:3} iters (ok={}, setup={g_setup_ms:6.2}ms, solve={:6.2}ms)",
        geneo.coarse_dim(),
        out_g.iterations(),
        out_g.is_converged(),
        t1.elapsed().as_secs_f64() * 1e3
    );

    let t0 = Instant::now();
    let bddc = BddcPreconditioner::from_matrix(
        a_hc.as_view(),
        BddcOptions::default()
            .with_num_subdomains(16)
            .with_mode(BddcMode::Hybrid)
            .with_stiffness_scaling(true)
            .with_enable_edge_averages(true),
        exec,
    )
    .unwrap();
    let b_setup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut x_b = vec![0.0_f64; n_hc];
    let mut buf_b = MemBuffer::new(Cg::scratch_req(&a_hc, &bddc, exec));
    let t1 = Instant::now();
    let out_b = Cg::solve_in_place(
        &a_hc,
        &bddc,
        VectorView::from_slice(&rhs_hc),
        VectorViewMut::from_slice(&mut x_b),
        IterativeOptions::default()
            .with_rtol(1e-9)
            .with_max_iterations(100),
        exec,
        MemStack::new(&mut buf_b),
    )
    .unwrap();
    println!(
        "  BDDC Hybrid (primal={:3}):       PCG   {:3} iters (ok={}, setup={b_setup_ms:6.2}ms, solve={:6.2}ms)",
        bddc.num_primal_dofs(),
        out_b.iterations(),
        out_b.is_converged(),
        t1.elapsed().as_secs_f64() * 1e3
    );

    // 4. R-PCG & R-MINRES across 5 shifted linear systems.
    println!("\n[GM26.4] Recycled Krylov (R-PCG & R-MINRES across 5 shifted systems):");
    let n_r = 160usize;
    let pre_id = IdentityPreconditioner::new(n_r);
    let mut rpcg = RecycledPcg::<f64>::with_capacity(
        n_r,
        RecycledPcgOptions::default()
            .with_rtol(1e-10)
            .with_max_iterations(400)
            .with_recycle_dim(10)
            .with_window_size(32),
    )
    .unwrap();
    let mut cold_cg_25 = 0usize;
    let mut rec_cg_25 = 0usize;

    for s_idx in 0..5usize {
        let shift = 0.004 * (s_idx as f64);
        let mut mat = vec![0.0_f64; n_r * n_r];

        for i in 0..n_r {
            mat[i * n_r + i] = if i < 8 {
                0.03 + 0.02 * (i as f64) + shift
            } else {
                2.5 + 2.5 * ((i - 8) as f64) / ((n_r - 8) as f64) + shift
            };

            if i + 1 < n_r {
                let off = if i < 8 { -0.008 } else { -0.35 };
                mat[i * n_r + i + 1] = off;
                mat[(i + 1) * n_r + i] = off;
            }
        }

        let op = MatrixView::from_row_major(&mat, n_r, n_r).unwrap();
        let rhs: Vec<f64> = (0..n_r)
            .map(|i| (((i + 1) * (s_idx + 2)) as f64 * 0.31).sin() + 0.5)
            .collect();
        let mut xc = vec![0.0_f64; n_r];
        let mut buf_c = MemBuffer::new(Cg::scratch_req(&op, &pre_id, Executor::Seq));
        let out_c = Cg::solve_in_place(
            &op,
            &pre_id,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut xc),
            IterativeOptions::default()
                .with_rtol(1e-10)
                .with_max_iterations(400),
            Executor::Seq,
            MemStack::new(&mut buf_c),
        )
        .unwrap();
        let mut xr = vec![0.0_f64; n_r];
        let rep = rpcg
            .solve_in_place_alloc(
                &op,
                &pre_id,
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut xr),
                Executor::Seq,
            )
            .unwrap();

        if s_idx >= 1 {
            cold_cg_25 += out_c.iterations();
            rec_cg_25 += rep.outcome.iterations();
        }
    }

    println!(
        "  R-PCG    (solves 2..5): cold={cold_cg_25:3} iters -> recycled={rec_cg_25:3} iters ({:.2}x reduction)",
        (cold_cg_25 as f64) / (rec_cg_25.max(1) as f64)
    );

    let mut rminres = RecycledMinres::<f64>::with_capacity(
        n_r,
        RecycledMinresOptions::default()
            .with_rtol(1e-10)
            .with_max_iterations(400)
            .with_recycle_dim(10)
            .with_window_size(36),
    )
    .unwrap();
    let mut cold_mr_25 = 0usize;
    let mut rec_mr_25 = 0usize;

    for s_idx in 0..5usize {
        let shift = 0.004 * (s_idx as f64);
        let mut mat = vec![0.0_f64; n_r * n_r];
        let half_b = (n_r - 8) / 2;

        for i in 0..n_r {
            mat[i * n_r + i] = if i < 4 {
                -(0.04 + 0.025 * (i as f64)) + shift
            } else if i < 8 {
                (0.05 + 0.025 * ((i - 4) as f64)) + shift
            } else if i < 8 + half_b {
                -(2.5 + 2.5 * ((i - 8) as f64) / (half_b as f64)) + shift
            } else {
                (2.5 + 2.5 * ((i - 8 - half_b) as f64) / ((n_r - 8 - half_b) as f64)) + shift
            };

            if i + 1 < n_r {
                let off = if i < 8 { 0.01 } else { -0.25 };
                mat[i * n_r + i + 1] = off;
                mat[(i + 1) * n_r + i] = off;
            }
        }

        let op = MatrixView::from_row_major(&mat, n_r, n_r).unwrap();
        let rhs: Vec<f64> = (0..n_r)
            .map(|i| (((i + 1) * (s_idx + 3)) as f64 * 0.27).cos() + 0.4)
            .collect();
        let mut xc = vec![0.0_f64; n_r];
        let mut buf_c = MemBuffer::new(Minres::scratch_req(&op, &pre_id, Executor::Seq));
        let out_c = Minres::solve_in_place(
            &op,
            &pre_id,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut xc),
            IterativeOptions::default()
                .with_rtol(1e-10)
                .with_max_iterations(400),
            Executor::Seq,
            MemStack::new(&mut buf_c),
        )
        .unwrap();
        let mut xr = vec![0.0_f64; n_r];
        let rep = rminres
            .solve_in_place_alloc(
                &op,
                &pre_id,
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut xr),
                Executor::Seq,
            )
            .unwrap();

        if s_idx >= 1 {
            cold_mr_25 += out_c.iterations();
            rec_mr_25 += rep.outcome.iterations();
        }
    }

    println!(
        "  R-MINRES (solves 2..5): cold={cold_mr_25:3} iters -> recycled={rec_mr_25:3} iters ({:.2}x reduction)",
        (cold_mr_25 as f64) / (rec_mr_25.max(1) as f64)
    );

    // 5. Blendenpik / LSRN on tall-skinny 200,000 x 128 ill-conditioned least squares!
    println!("\n[GM26.5] Blendenpik & LSRN Tall-Skinny Least Squares (200,000 x 128, cond ~ 1e6):");
    let m_ls = 200_000usize;
    let n_ls = 128usize;
    let mut rng = DeterministicRng::new(0x5EED_2626);
    let mut a_ls = Mat::<f64>::zeros(m_ls, n_ls);

    for j in 0..n_ls {
        let col_scale = (-(j as f64) / ((n_ls - 1) as f64) * (1e6_f64).ln()).exp();

        for i in 0..m_ls {
            a_ls[(i, j)] = rng.next_normal_f64() * col_scale;
        }
    }

    let x_true: Vec<f64> = (0..n_ls).map(|j| ((j as f64) * 0.37).sin() + 0.5).collect();
    let mut b_ls = vec![0.0_f64; m_ls];

    for j in 0..n_ls {
        let xj = x_true[j];

        for i in 0..m_ls {
            b_ls[i] += a_ls[(i, j)] * xj;
        }
    }

    for bi in &mut b_ls {
        *bi += 0.05 * rng.next_normal_f64();
    }

    // Dense Householder QR baseline.
    let mut qr_buf = MemBuffer::new(Qr::<f64>::solve_scratch_req(m_ls, n_ls, 1, exec));
    let t0 = Instant::now();
    let qr = Qr::new(a_ls.view()).unwrap();
    let _x_qr = qr
        .solve_least_squares(
            MatrixView::from_col_major(&b_ls, m_ls, 1).unwrap(),
            exec,
            Scratch::Growable(&mut qr_buf),
        )
        .unwrap();
    let qr_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Unpreconditioned LSQR baseline (capped at 400 iters so benchmark stays snappy).
    let a_view = a_ls.view();
    let mut x_lsqr = vec![0.0_f64; n_ls];
    let mut lsqr_buf = MemBuffer::new(Lsqr::scratch_req(&a_view, exec));
    let t0 = Instant::now();
    let out_lsqr = Lsqr::solve_in_place(
        &a_view,
        VectorView::from_slice(&b_ls),
        VectorViewMut::from_slice(&mut x_lsqr),
        LsqrOptions::<f64>::default()
            .with_tol(1e-12)
            .with_max_iterations(300),
        exec,
        MemStack::new(&mut lsqr_buf),
    )
    .unwrap();
    let lsqr_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Blendenpik (CountSketch + LSMR, SRHT + LSMR) and LSRN (Gaussian + LSMR).
    for (label, sketch, is_lsrn) in [
        ("Blendenpik CountSketch", SketchKind::CountSketch, false),
        ("Blendenpik SRHT", SketchKind::Srht, false),
        ("LSRN Gaussian+SVD", SketchKind::Gaussian, true),
    ] {
        let t0 = Instant::now();
        let (_x, rep) = if is_lsrn {
            LsrnSolver::solve(
                a_ls.view(),
                VectorView::from_slice(&b_ls),
                SketchLsOptions::<f64>::lsrn().with_tol(1e-12),
                exec,
            )
            .unwrap()
        } else {
            BlendenpikSolver::solve(
                a_ls.view(),
                VectorView::from_slice(&b_ls),
                SketchLsOptions::<f64>::blendenpik()
                    .with_sketch(sketch)
                    .with_krylov(KrylovLsMethod::Lsmr)
                    .with_tol(1e-12),
                exec,
            )
            .unwrap()
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "  {label:24}: {:6.1}ms ({:2} iters, norm_res={:.2e}) | {:.2}x vs Dense QR, {:.2}x vs LSQR",
            ms,
            rep.outcome.iterations,
            rep.normal_eq_rel_residual,
            qr_ms / ms,
            lsqr_ms / ms,
        );
    }

    println!(
        "  Dense Householder QR    : {qr_ms:6.1}ms | Unprecond LSQR: {lsqr_ms:6.1}ms ({} iters, ok={})",
        out_lsqr.iterations,
        out_lsqr.is_converged()
    );
}

fn fibonacci_sphere_3d(n: usize) -> Vec<[f64; 3]> {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * (i as f64) + 1.0) / (n as f64);
            let rho = (1.0 - z * z).max(0.0).sqrt();
            let phi = golden_angle * (i as f64);
            [rho * phi.cos(), rho * phi.sin(), z]
        })
        .collect()
}

fn bench_gm27(exec: Executor<'_>) {
    println!("\n=== GM27: Strong-Admissibility O(N) H2-Matrices & Randomized/Parallel Tensors ===");

    // 1. 3D 1/r H2Matrix true linear O(N) scaling up to 131,072 DOFs!
    println!(
        "\n[GM27.1] 3D 1/r H2Matrix Linear O(N) Build / RAM / Matvec Scaling (up to 131,072 DOFs):"
    );

    for &n in &[8_192usize, 32_768, 131_072] {
        let pts = fibonacci_sphere_3d(n);
        let h_panel = (4.0 * std::f64::consts::PI / (n as f64)).sqrt();
        let diag_val = 2.0 / h_panel;
        let kernel = |a: &[f64; 3], b: &[f64; 3]| -> f64 {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            let r2 = dx * dx + dy * dy + dz * dz;

            if r2 < 1e-24 {
                diag_val
            } else {
                1.0 / r2.sqrt()
            }
        };

        let opts = H2Options::default()
            .with_leaf_size(32)
            .with_eta(1.0)
            .with_tol(1e-8)
            .with_max_rank(64);

        let t0 = Instant::now();
        let h2 = H2Matrix::<f64>::from_kernel_proxy_3d(&pts, kernel, opts, exec).unwrap();
        let build_ms = t0.elapsed().as_secs_f64() * 1e3;
        let stats = h2.stats();

        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() + 0.25).collect();
        let mut y = vec![0.0_f64; n];
        let mut ws = h2.create_workspace();

        // Warm-up + measure Seq and Par matvec.
        h2.apply_into(
            ConjTrans::NoTrans,
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut y),
            Accum::Replace,
            1.0,
            &mut ws,
            exec,
        )
        .unwrap();

        let t_seq = Instant::now();
        h2.apply_into(
            ConjTrans::NoTrans,
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut y),
            Accum::Replace,
            1.0,
            &mut ws,
            Executor::Seq,
        )
        .unwrap();
        let seq_ms = t_seq.elapsed().as_secs_f64() * 1e3;

        let t_par = Instant::now();

        for _ in 0..5 {
            h2.apply_into(
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                &mut ws,
                exec,
            )
            .unwrap();
        }

        let par_ms = (t_par.elapsed().as_secs_f64() * 1e3) / 5.0;

        // Verify sampled-row exact direct O(N) relative error.
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;

        for k in 0..16usize {
            let row = (k * n) / 16;
            let pr = &pts[row];
            let mut exact = 0.0_f64;

            for (c, pc) in pts.iter().enumerate() {
                exact += kernel(pr, pc) * x[c];
            }

            let d = y[row] - exact;
            err_sq += d * d;
            ref_sq += exact * exact;
        }

        let rel_err = (err_sq / ref_sq).sqrt();
        let ram_mb = (stats.estimated_bytes as f64) / (1024.0 * 1024.0);
        let kb_per_dof = (stats.estimated_bytes as f64) / (1024.0 * n as f64);

        println!(
            "  N={n:6}: build={build_ms:7.1}ms | RAM={ram_mb:6.1}MB ({kb_per_dof:5.2} KB/DOF, avg_r={:4.1}) | matvec: 1T={seq_ms:6.2}ms -> {}T={par_ms:6.2}ms ({:.2}x) | rel_err={rel_err:.2e}",
            stats.avg_rank,
            exec.lanes(),
            seq_ms / par_ms,
        );
    }

    // 2. 3D BEM Krylov solve with H2Preconditioner at N = 4,096.
    println!("\n[GM27.2] 3D BEM System (Slender Ellipsoid 1:1:5, N=4096) Preconditioned CG:");
    let n_bem = 4096usize;
    let pts_bem: Vec<[f64; 3]> = fibonacci_sphere_3d(n_bem)
        .into_iter()
        .map(|p| [p[0], p[1], 5.0 * p[2]])
        .collect();
    let area = 4.0 * std::f64::consts::PI * 3.2 / (n_bem as f64);
    let diag_b = 2.0 * (std::f64::consts::PI / area).sqrt();
    let h2_bem = H2Matrix::<f64>::from_kernel_proxy_3d(
        &pts_bem,
        |a, b| {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            let r2 = dx * dx + dy * dy + dz * dz;

            if r2 < 1e-24 {
                diag_b * area
            } else {
                area / r2.sqrt()
            }
        },
        H2Options::default().with_leaf_size(32).with_tol(1e-8),
        exec,
    )
    .unwrap();
    let rhs_bem: Vec<f64> = pts_bem
        .iter()
        .enumerate()
        .map(|(i, p)| 1.0 + 0.7 * p[0] - 0.5 * p[1] * p[2] + 0.25 * ((i as f64) * 0.13).sin())
        .collect();
    let cg_opts = IterativeOptions::default()
        .with_rtol(1e-8)
        .with_max_iterations(150);

    let id = IdentityPreconditioner::new(n_bem);
    let mut x_id = vec![0.0_f64; n_bem];
    let mut b_id = MemBuffer::new(Cg::scratch_req(&h2_bem, &id, exec));
    let t0 = Instant::now();
    let out_id = Cg::solve_in_place(
        &h2_bem,
        &id,
        VectorView::from_slice(&rhs_bem),
        VectorViewMut::from_slice(&mut x_id),
        cg_opts,
        exec,
        MemStack::new(&mut b_id),
    )
    .unwrap();
    let id_ms = t0.elapsed().as_secs_f64() * 1e3;

    let pre_2l = H2Preconditioner::build(
        &h2_bem,
        H2PrecondOptions::default().with_kind(H2PrecondKind::TwoLevelHierarchical {
            max_coarse_dim: 64,
            coarse_shift: 0.0,
        }),
        exec,
    )
    .unwrap();
    let mut x_2l = vec![0.0_f64; n_bem];
    let mut b_2l = MemBuffer::new(Cg::scratch_req(&h2_bem, &pre_2l, exec));
    let t1 = Instant::now();
    let out_2l = Cg::solve_in_place(
        &h2_bem,
        &pre_2l,
        VectorView::from_slice(&rhs_bem),
        VectorViewMut::from_slice(&mut x_2l),
        cg_opts,
        exec,
        MemStack::new(&mut b_2l),
    )
    .unwrap();
    let p2l_ms = t1.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Unprecond CG: {:2} iters ({id_ms:6.2}ms) | H2 TwoLevelHierarchical(nc={}): {:2} iters ({p2l_ms:6.2}ms)",
        out_id.iterations(),
        pre_2l.coarse_dim(),
        out_2l.iterations()
    );

    // 3. Randomized TT-Rounding (`tt_rand_round`) vs deterministic `TensorTrain::round`.
    println!(
        "\n[GM27.3] Randomized TT-Rounding vs Deterministic TT-SVD Rounding (d=8, n=24, r_in=96 -> r_out=8):"
    );
    let d_tt = 8usize;
    let n_tt = 24usize;
    let base_cores: Vec<Tensor<f64>> = (0..d_tt)
        .map(|k| {
            let rl = if k == 0 { 1 } else { 8 };
            let rr = if k + 1 == d_tt { 1 } else { 8 };
            Tensor::from_fn(&[rl, n_tt, rr], |idx| {
                let a = idx[0] as f64;
                let i = idx[1] as f64;
                let b = idx[2] as f64;
                ((k as f64 + 1.0) * 0.21 * (i + 1.0) + 0.37 * a - 0.19 * b).sin()
                    / ((1.0 + 0.25 * (a + b)) * (n_tt as f64).sqrt())
            })
        })
        .collect();
    let base_tt = TensorTrain::from_cores(base_cores).unwrap();
    let mut sum_tt = base_tt.scale(1.0);

    for m in 1..12usize {
        sum_tt = sum_tt.add(&base_tt.scale(1.0 / ((m + 1) as f64))).unwrap();
    }

    let t0 = Instant::now();
    let det_tt = sum_tt
        .round(TtOptions::default().with_tolerance(1e-11))
        .unwrap();
    let det_tt_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let rnd_tt = tt_rand_round(
        &sum_tt,
        TtRandRoundOptions::default()
            .with_max_rank(8)
            .with_tolerance(1e-11)
            .with_oversampling(8)
            .with_sketch(TtSketchKind::Rademacher),
        exec,
    )
    .unwrap();
    let rnd_tt_ms = t1.elapsed().as_secs_f64() * 1e3;

    let diff_tt = det_tt.add(&rnd_tt.scale(-1.0)).unwrap();
    let tt_err = diff_tt.frobenius_norm().unwrap() / det_tt.frobenius_norm().unwrap();
    println!(
        "  Deterministic TT-round: {det_tt_ms:7.2}ms | tt_rand_round: {rnd_tt_ms:6.2}ms ({:.2}x speedup, rel_err={tt_err:.2e}, ranks={:?})",
        det_tt_ms / rnd_tt_ms,
        rnd_tt.internal_ranks()
    );

    // 4. Randomized ST-HOSVD vs Deterministic ST-HOSVD.
    println!(
        "\n[GM27.4] Randomized ST-HOSVD vs Deterministic ST-HOSVD (128x128x128, multilinear rank (10,10,10)):"
    );
    let core_g = Tensor::from_fn(&[10, 10, 10], |idx| {
        let a = (idx[0] + 1) as f64;
        let b = (idx[1] + 1) as f64;
        let c = (idx[2] + 1) as f64;
        (a * b * 0.41).sin() + (b * c * 0.37).cos() + 1.0 / (1.0 + a + b + c)
    });
    let f0 = Mat::from_fn(128, 10, |r, c| (((r + 1) * (c + 1)) as f64 * 0.09).cos());
    let f1 = Mat::from_fn(128, 10, |r, c| (((r + 1) * (c + 1)) as f64 * 0.11).sin());
    let f2 = Mat::from_fn(128, 10, |r, c| (((r + 1) * (c + 1)) as f64 * 0.07).cos());
    let big_t = core_g
        .multi_mode_product(&[f0.view(), f1.view(), f2.view()])
        .unwrap();

    let t0 = Instant::now();
    let det_tk = st_hosvd(
        &big_t,
        gemmstone::tensor::TuckerOptions::default().with_ranks(vec![10, 10, 10]),
    )
    .unwrap();
    let det_tk_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let rnd_tk = randomized_st_hosvd(
        &big_t,
        RandomizedTuckerOptions::default()
            .with_ranks(vec![10, 10, 10])
            .with_oversampling(8)
            .with_power_iters(1),
        exec,
    )
    .unwrap();
    let rnd_tk_ms = t1.elapsed().as_secs_f64() * 1e3;

    let tk_err = big_t
        .relative_error(&rnd_tk.reconstruct().unwrap())
        .unwrap();
    let _ = det_tk;
    println!(
        "  Deterministic ST-HOSVD: {det_tk_ms:7.2}ms | randomized_st_hosvd: {rnd_tk_ms:6.2}ms ({:.2}x speedup, rel_err={tk_err:.2e})",
        det_tk_ms / rnd_tk_ms
    );

    // 5. Parallel Tensor Contraction & Mode Product vs Serial Baseline.
    println!("\n[GM27.5] Parallel Tensor Contraction & Zero-Alloc Slab Mode Product:");
    let ta = Tensor::from_fn(&[64, 48, 32, 24], |idx| {
        ((idx[0] + idx[2]) as f64 * 0.1).sin()
    });
    let tb = Tensor::from_fn(&[24, 64, 48, 32], |idx| {
        ((idx[1] + idx[3]) as f64 * 0.1).cos()
    });
    let mut tc = Tensor::zeros(&[64, 32, 64, 32]);
    let mut ws_seq = TensorContractWorkspace::for_contraction(
        ta.shape(),
        &[1, 3],
        tb.shape(),
        &[2, 0],
        Executor::Seq,
    )
    .unwrap();
    let mut ws_par =
        TensorContractWorkspace::for_contraction(ta.shape(), &[1, 3], tb.shape(), &[2, 0], exec)
            .unwrap();

    contract_into(&ta, &[1, 3], &tb, &[2, 0], &mut tc, &mut ws_par, exec).unwrap();

    let t0 = Instant::now();
    contract_into(
        &ta,
        &[1, 3],
        &tb,
        &[2, 0],
        &mut tc,
        &mut ws_seq,
        Executor::Seq,
    )
    .unwrap();
    let c_seq_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();

    for _ in 0..3 {
        contract_into(&ta, &[1, 3], &tb, &[2, 0], &mut tc, &mut ws_par, exec).unwrap();
    }

    let c_par_ms = (t1.elapsed().as_secs_f64() * 1e3) / 3.0;

    let fac_m = Mat::from_fn(32, 128, |r, c| ((r + c) as f64 * 0.05).cos());
    let t0 = Instant::now();
    let _y_old = big_t.mode_product(1, fac_m.view()).unwrap();
    let mp_old_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut y_new = Tensor::zeros(&[128, 32, 128]);
    let mut ws_mp = TensorContractWorkspace::for_mode_product(big_t.shape(), 1, 32, exec).unwrap();
    mode_product_into(&big_t, 1, fac_m.view(), &mut y_new, &mut ws_mp, exec).unwrap();
    let t1 = Instant::now();

    for _ in 0..5 {
        mode_product_into(&big_t, 1, fac_m.view(), &mut y_new, &mut ws_mp, exec).unwrap();
    }

    let mp_new_ms = (t1.elapsed().as_secs_f64() * 1e3) / 5.0;

    println!(
        "  contract_into ([64,48,32,24] x [24,64,48,32], axes [1,3]x[2,0]): 1T={c_seq_ms:6.2}ms -> {}T={c_par_ms:6.2}ms ({:.2}x)",
        exec.lanes(),
        c_seq_ms / c_par_ms
    );
    println!(
        "  mode_product (128^3, mode 1 -> 32): serial unfold+GEMM+fold={mp_old_ms:6.2}ms -> slab-batched par zero-alloc={mp_new_ms:6.2}ms ({:.2}x)",
        mp_old_ms / mp_new_ms
    );
}

fn main() {
    let topo = HardwareTopology::detect();
    let policy = SchedulerPolicy::from_hardware(topo);
    let sched = WorkScheduler::with_policy(policy);
    let exec = sched.fast_executor();

    println!(
        "Host: {} (fast_cores={}, lanes={})",
        topo.cpu_brand,
        topo.fast_cores,
        exec.lanes()
    );
    bench_gm26(exec);
    bench_gm27(exec);
}
