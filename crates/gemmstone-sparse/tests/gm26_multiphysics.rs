//! Integration tests for `GM26` Multi-Physics Convergence Suite in `gemmstone-sparse`:
//! - 3D linear elasticity `BlockSaAmgPreconditioner` (3 DOFs/node + 6 rigid-body modes)
//! - General `k × k` `FieldSplitPreconditioner` (Stokes/Oseen `DiagSchur`, `AmgSchur`, `Lsc`,
//!   `Bfbt`, `Pcd`, plus 3-field coupled systems)
//! - High-contrast (`10^6` coefficient jump) 2D/3D elliptic `GeneoRasPreconditioner` and
//!   `BddcPreconditioner` (both algebraic `from_matrix` and FEM `from_subdomains` 2D/3D elasticity)
//! - Multilevel `k`-way `RasPreconditioner`

use gemmstone_core::{
    Accum, ConjTrans, Executor, IdentityPreconditioner, MemBuffer, MemStack, Preconditioner,
    VectorView, VectorViewMut,
};
use gemmstone_krylov::{Cg, Gmres, IterativeOptions, Minres};
use gemmstone_sparse::{
    AmgOptions, BcsrMat, BddcMode, BddcOptions, BddcPreconditioner, BddcSubdomain, BlockSaAmgCycle,
    BlockSaAmgOptions, BlockSaAmgPreconditioner, BlockSaSmoother, CholeskyOptions, CompressedMat,
    Coo, FieldSolverKind, FieldSplitMode, FieldSplitOptions, FieldSplitPreconditioner,
    FieldSplitSpec, Ilu0Options, JacobiPreconditioner, LuOptions, PcdOperators, RasOptions,
    RasPartitioner, RasPreconditioner, SchurApprox, SchurFactorType, rigid_body_modes_3d, spmv,
};

#[cfg(feature = "dense")]
use gemmstone_sparse::{GeneoMode, GeneoRasOptions, GeneoRasPreconditioner};

/// Assemble a 3D structured hexahedral-like 3-DOF/node linear elasticity operator (SPD with
/// Dirichlet clamping on the `x = 0` face so the problem has 6 near-nullspace rigid-body modes
/// in the interior and strong coupling across `(u_x, u_y, u_z)`).
fn build_3d_elasticity(
    nx: usize,
    ny: usize,
    nz: usize,
    nu: f64,
) -> (BcsrMat<f64, usize, usize>, Vec<[f64; 3]>) {
    let n_nodes = nx * ny * nz;
    let n = n_nodes * 3;
    let mut coords = Vec::with_capacity(n_nodes);

    let hx = 1.0 / (nx as f64);
    let hy = 1.0 / (ny as f64);
    let hz = 1.0 / (nz as f64);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                coords.push([
                    (i as f64 + 0.5) * hx,
                    (j as f64 + 0.5) * hy,
                    (k as f64 + 0.5) * hz,
                ]);
            }
        }
    }

    // Lamé parameters with E = 1.0.
    let e_mod = 1.0;
    let mu = e_mod / (2.0 * (1.0 + nu));
    let lam = (e_mod * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let c11 = lam + 2.0 * mu;
    let c44 = mu;
    let c12 = lam;

    let idx = |i: usize, j: usize, k: usize| -> usize { (k * ny + j) * nx + i };

    // Assemble symmetric spring-network + shear-coupled elasticity stencil over 3D grid elements
    // (guaranteed SPD with exact rigid-body translation & rotation near-nullspace on interior!).
    let mut coo = Coo::<f64, usize>::new(n, n);

    let mut add_spring = |a: usize, b: usize, dir: [f64; 3], k_n: f64, k_t: f64| {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let d = [dir[0] / len, dir[1] / len, dir[2] / len];

        // 3x3 edge stiffness: K_e = k_n (d d^T) + k_t (I - d d^T)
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

    // Axial + face-diagonal springs across every 2x2x2 hex cell (exact 6 rigid-body modes in
    // nullspace of every interior cell because every spring acts along the inter-node vector d!).
    let k_axial = c11;
    let k_diag = 0.35 * (c12 + c44);
    let k_shear = 0.25 * c44;

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let u = idx(i, j, k);

                if i + 1 < nx {
                    add_spring(u, idx(i + 1, j, k), [hx, 0.0, 0.0], k_axial, k_shear);
                }

                if j + 1 < ny {
                    add_spring(u, idx(i, j + 1, k), [0.0, hy, 0.0], k_axial, k_shear);
                }

                if k + 1 < nz {
                    add_spring(u, idx(i, j, k + 1), [0.0, 0.0, hz], k_axial, k_shear);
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

    // Clamp the x = 0 face (cantilever beam Dirichlet BC).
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

fn solve_pcg_bcsr<P: Preconditioner<f64>>(
    a: &BcsrMat<f64, usize, usize>,
    precond: &P,
    rhs: &[f64],
    rtol: f64,
    max_iters: usize,
) -> (usize, f64) {
    let n = a.nrows();
    let mut x = vec![0.0_f64; n];
    let opts = IterativeOptions::default()
        .with_rtol(rtol)
        .with_max_iterations(max_iters);
    let mut buf = MemBuffer::new(Cg::scratch_req(a, precond, Executor::Seq));
    let out = Cg::solve_in_place(
        a,
        precond,
        VectorView::from_slice(rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!(out.is_converged(), "PCG did not converge: {out:?}");

    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    (out.iterations(), out.residual() / b_norm)
}

fn solve_pcg_csr<P: Preconditioner<f64>>(
    a: &CompressedMat<f64, usize>,
    precond: &P,
    rhs: &[f64],
    rtol: f64,
    max_iters: usize,
) -> (usize, f64) {
    let n = a.nrows();
    let mut x = vec![0.0_f64; n];
    let opts = IterativeOptions::default()
        .with_rtol(rtol)
        .with_max_iterations(max_iters);
    let mut buf = MemBuffer::new(Cg::scratch_req(a, precond, Executor::Seq));
    let out = Cg::solve_in_place(
        a,
        precond,
        VectorView::from_slice(rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    (out.iterations(), out.residual() / b_norm)
}

fn solve_gmres_csr<P: Preconditioner<f64>>(
    a: &CompressedMat<f64, usize>,
    precond: &P,
    rhs: &[f64],
    rtol: f64,
    max_iters: usize,
    restart: usize,
) -> (bool, usize, f64) {
    let n = a.nrows();
    let mut x = vec![0.0_f64; n];
    let opts = IterativeOptions::default()
        .with_rtol(rtol)
        .with_max_iterations(max_iters)
        .with_restart(restart);
    let mut buf = MemBuffer::new(Gmres::scratch_req(a, precond, restart, Executor::Seq));
    let out = Gmres::solve_in_place(
        a,
        precond,
        VectorView::from_slice(rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    (out.is_converged(), out.iterations(), out.residual())
}

/// Build a 2D stabilized MAC-grid Stokes/Oseen saddle-point system `[F, B^T; B, -C]` along with
/// exact pressure mass `M_p`, pressure convection-diffusion `F_p`, and pressure Laplacian `A_p`
/// for verifying `DiagSchur`, `AmgSchur`, `Lsc`, `Bfbt`, and `Pcd`.
fn build_2d_oseen_stokes(
    side: usize,
    viscosity: f64,
    wind: (f64, f64),
) -> (CompressedMat<f64, usize>, usize, usize, PcdOperators<f64>) {
    let n_cells = side * side;
    let n_v = 2 * n_cells;
    let n_p = n_cells;
    let n = n_v + n_p;
    let h = 1.0 / (side as f64);
    let inv_h2 = 1.0 / (h * h);
    let inv_h = 1.0 / h;

    let mut coo = Coo::<f64, usize>::new(n, n);
    let mut mp_coo = Coo::<f64, usize>::new(n_p, n_p);
    let mut fp_coo = Coo::<f64, usize>::new(n_p, n_p);
    let mut ap_coo = Coo::<f64, usize>::new(n_p, n_p);

    let cell = |i: usize, j: usize| -> usize { j * side + i };

    // Velocity block F = blkdiag(F_u, F_v): diffusion + upwind convection + Dirichlet BC on ∂Ω.
    for comp in 0..2 {
        let base = comp * n_cells;

        for j in 0..side {
            for i in 0..side {
                let u = base + cell(i, j);
                let mut diag = 4.0 * viscosity * inv_h2;

                // Upwind convection term w · ∇u
                let wx = wind.0;
                let wy = wind.1;
                diag += (wx.abs() + wy.abs()) * inv_h;

                if i > 0 {
                    let v = -viscosity * inv_h2 - wx.max(0.0) * inv_h;
                    coo.push(u, base + cell(i - 1, j), v);
                } else {
                    diag += viscosity * inv_h2;
                }

                if i + 1 < side {
                    let v = -viscosity * inv_h2 - (-wx).max(0.0) * inv_h;
                    coo.push(u, base + cell(i + 1, j), v);
                } else {
                    diag += viscosity * inv_h2;
                }

                if j > 0 {
                    let v = -viscosity * inv_h2 - wy.max(0.0) * inv_h;
                    coo.push(u, base + cell(i, j - 1), v);
                } else {
                    diag += viscosity * inv_h2;
                }

                if j + 1 < side {
                    let v = -viscosity * inv_h2 - (-wy).max(0.0) * inv_h;
                    coo.push(u, base + cell(i, j + 1), v);
                } else {
                    diag += viscosity * inv_h2;
                }

                coo.push(u, u, diag);
            }
        }
    }

    // Divergence B and gradient B^T + pressure stabilization C (Brezzzi-Pitkaranta h^2 Laplacian).
    let stab_beta = 0.1 * h * h / viscosity;

    for j in 0..side {
        for i in 0..side {
            let p_idx = cell(i, j);
            let p_row = n_v + p_idx;

            // Divergence of u_x and u_y at cell (i, j)
            let ux_c = cell(i, j);
            let uy_c = n_cells + cell(i, j);

            if i + 1 < side {
                let ux_r = cell(i + 1, j);
                coo.push(p_row, ux_r, inv_h);
                coo.push(ux_r, p_row, inv_h);
                coo.push(p_row, ux_c, -inv_h);
                coo.push(ux_c, p_row, -inv_h);
            } else {
                coo.push(p_row, ux_c, -inv_h);
                coo.push(ux_c, p_row, -inv_h);
            }

            if j + 1 < side {
                let uy_t = n_cells + cell(i, j + 1);
                coo.push(p_row, uy_t, inv_h);
                coo.push(uy_t, p_row, inv_h);
                coo.push(p_row, uy_c, -inv_h);
                coo.push(uy_c, p_row, -inv_h);
            } else {
                coo.push(p_row, uy_c, -inv_h);
                coo.push(uy_c, p_row, -inv_h);
            }

            // Stabilization block -C (small positive definite C on pressure to fix checkerboard & constant mode)
            let mut c_diag = 1e-2 / viscosity;
            let mut ap_diag = 0.0;
            let mut fp_diag = 0.0;

            let wx = wind.0;
            let wy = wind.1;
            fp_diag += (wx.abs() + wy.abs()) * inv_h;

            for (ni, nj, dir_w) in [
                (i.wrapping_sub(1), j, wx.max(0.0)),
                (i + 1, j, (-wx).max(0.0)),
                (i, j.wrapping_sub(1), wy.max(0.0)),
                (i, j + 1, (-wy).max(0.0)),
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

/// Build a 2D heterogeneous high-contrast diffusion matrix with horizontal high-permeability
/// channels (`k = contrast`, e.g., `1e6`) spanning the entire domain so they cross multiple
/// subdomain overlaps!
fn build_2d_high_contrast_diffusion(side: usize, contrast: f64) -> CompressedMat<f64, usize> {
    let n = side * side;
    let mut coo = Coo::<f64, usize>::new(n, n);
    let idx = |i: usize, j: usize| -> usize { j * side + i };

    // Assign high-contrast horizontal channels at rows j ≡ 2 (mod 5) and a vertical bridge.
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
                    // Harmonic-mean transmissibility (exact TPFA finite-volume discretization of
                    // -div(k(x) grad u) across heterogeneous 10^6 channel boundaries).
                    let cv = coeff(ni, nj);
                    let k_edge = (2.0 * cu * cv) / (cu + cv);
                    coo.push(u, v, -k_edge);
                    diag += k_edge;
                } else if i == 0 {
                    // Homogeneous Dirichlet BC on left boundary only (Neumann on top/bottom/right),
                    // so 10^6 horizontal channels span multiple floating subdomains end-to-end!
                    diag += cu;
                }
            }

            coo.push(u, u, diag);
        }
    }

    coo.compile_csr().unwrap().0
}

#[test]
fn block_sa_amg_3d_elasticity_mesh_independent_convergence() {
    let mut iters_by_mesh = Vec::new();

    for &side in &[5usize, 7] {
        let (a, coords) = build_3d_elasticity(side, side, side, 0.30);
        let ns = rigid_body_modes_3d::<f64>(&coords).unwrap();
        let n = a.nrows();
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();

        let opts_cheb = BlockSaAmgOptions::default()
            .with_smoother(BlockSaSmoother::Chebyshev {
                degree: 2,
                lower_ratio: 0.08,
            })
            .with_max_coarse_size(96);
        let amg_cheb = BlockSaAmgPreconditioner::build_with_near_nullspace(
            &a,
            ns.view(),
            opts_cheb,
            Executor::Seq,
        )
        .unwrap();

        assert!(amg_cheb.num_levels() >= 2);
        assert!(amg_cheb.has_direct_coarse_solver());

        let (iters_cheb, res_cheb) = solve_pcg_bcsr(&a, &amg_cheb, &rhs, 1e-10, 100);
        assert!(res_cheb <= 1e-9);
        assert!(
            iters_cheb <= 25,
            "3D elasticity Block SA-AMG (side={side}) took too many iters: {iters_cheb}"
        );
        iters_by_mesh.push(iters_cheb);

        // Also test L1-Jacobi smoother + W-cycle on the smaller mesh.
        if side == 5 {
            let opts_l1_w = BlockSaAmgOptions::default()
                .with_smoother(BlockSaSmoother::L1Jacobi {
                    sweeps: 2,
                    damping: 1.0,
                })
                .with_cycle(BlockSaAmgCycle::WCycle)
                .with_max_coarse_size(64);
            let amg_l1_w = BlockSaAmgPreconditioner::build_with_near_nullspace(
                &a,
                ns.view(),
                opts_l1_w,
                Executor::Seq,
            )
            .unwrap();
            let (iters_w, res_w) = solve_pcg_bcsr(&a, &amg_l1_w, &rhs, 1e-10, 100);
            assert!(res_w <= 1e-9);
            assert!(iters_w <= 30, "L1-Jacobi W-cycle iters: {iters_w}");

            // Verify f32 specialization compiles and converges cleanly too.
            let vals32: Vec<f32> = a.values().iter().map(|&v| v as f32).collect();
            let a32 = BcsrMat::from_parts(
                a.nrows(),
                a.ncols(),
                3,
                3,
                a.block_ptrs().to_vec(),
                a.block_col_idx().to_vec(),
                vals32,
            )
            .unwrap();
            let ns32 = rigid_body_modes_3d::<f32>(&coords).unwrap();
            let amg32 = BlockSaAmgPreconditioner::build_with_near_nullspace(
                &a32,
                ns32.view(),
                opts_cheb,
                Executor::Seq,
            )
            .unwrap();
            let rhs32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
            let mut x32 = vec![0.0_f32; n];
            let mut buf32 = MemBuffer::new(Cg::scratch_req(&a32, &amg32, Executor::Seq));
            let out32 = Cg::solve_in_place(
                &a32,
                &amg32,
                VectorView::from_slice(&rhs32),
                VectorViewMut::from_slice(&mut x32),
                IterativeOptions::<f32>::default()
                    .with_rtol(1e-5)
                    .with_max_iterations(60),
                Executor::Seq,
                MemStack::new(&mut buf32),
            )
            .unwrap();
            assert!(out32.is_converged(), "f32 Block SA-AMG failed: {out32:?}");
        }
    }

    // Mesh-independent O(1) iteration growth check from 5^3 to 7^3 (nearly 3x more DOFs).
    assert!(
        iters_by_mesh[1] <= iters_by_mesh[0] + 6,
        "Expected mesh-independent iterations across 5^3 -> 7^3, got {:?}",
        iters_by_mesh
    );
}

#[test]
fn field_split_stokes_oseen_schur_approximations_and_3x3_multiphysics() {
    // 1. Stokes (wind = 0): verify DiagSchur, AmgSchur, Lsc, Bfbt with Full Symmetric-LDU & Diag (MINRES).
    let (stokes, n_v, n_p, _pcd_s) = build_2d_oseen_stokes(8, 1.0, (0.0, 0.0));
    let n = n_v + n_p;
    let spec = FieldSplitSpec::from_block_sizes(&[n_v, n_p]).unwrap();
    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).cos()).collect();

    for (label, approx, schur_solver) in [
        (
            "DiagSchur+Cholesky",
            SchurApprox::DiagSchur,
            FieldSolverKind::SparseCholesky(CholeskyOptions::default()),
        ),
        (
            "AmgSchur",
            SchurApprox::AmgSchur,
            FieldSolverKind::Amg(AmgOptions::default()),
        ),
        (
            "Lsc+AMG",
            SchurApprox::Lsc,
            FieldSolverKind::Amg(AmgOptions::default()),
        ),
        (
            "Bfbt+Cholesky",
            SchurApprox::Bfbt,
            FieldSolverKind::SparseCholesky(CholeskyOptions::default()),
        ),
    ] {
        let opts = FieldSplitOptions::<f64>::default()
            .with_mode(FieldSplitMode::Schur {
                factor_type: SchurFactorType::Full,
                approx,
            })
            .with_field_solvers(vec![
                FieldSolverKind::Amg(AmgOptions::default()),
                schur_solver,
            ])
            .with_schur_solver(schur_solver);

        let precond =
            FieldSplitPreconditioner::build(stokes.as_view(), spec.clone(), opts, Executor::Seq)
                .unwrap();

        let (ok, iters, res) = solve_gmres_csr(&stokes, &precond, &rhs, 1e-9, 120, 40);
        assert!(
            ok,
            "FieldSplit {label} failed to converge (iters={iters}, res={res})"
        );
        assert!(
            iters <= 50,
            "FieldSplit {label} took too many GMRES iterations: {iters}"
        );
    }

    // Also test symmetric SPD Diag-Schur with MINRES on symmetric Stokes using exact FP64 BlockSaAmg.
    let diag_opts = FieldSplitOptions::<f64>::default()
        .with_mode(FieldSplitMode::Schur {
            factor_type: SchurFactorType::Diag,
            approx: SchurApprox::AmgSchur,
        })
        .with_field_solvers(vec![
            FieldSolverKind::BlockSaAmg {
                block_size: 1,
                options: BlockSaAmgOptions::default(),
            },
            FieldSolverKind::BlockSaAmg {
                block_size: 1,
                options: BlockSaAmgOptions::default(),
            },
        ])
        .with_schur_solver(FieldSolverKind::BlockSaAmg {
            block_size: 1,
            options: BlockSaAmgOptions::default(),
        })
        .with_positive_diag_schur(true);
    let diag_precond =
        FieldSplitPreconditioner::build(stokes.as_view(), spec.clone(), diag_opts, Executor::Seq)
            .unwrap();
    let mut x_min = vec![0.0_f64; n];
    let mut buf = MemBuffer::new(Minres::scratch_req(&stokes, &diag_precond, Executor::Seq));
    let out_min = Minres::solve_in_place(
        &stokes,
        &diag_precond,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_min),
        IterativeOptions::default()
            .with_rtol(1e-8)
            .with_max_iterations(120),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(
        out_min.is_converged(),
        "MINRES + FieldSplit Diag AmgSchur failed: {out_min:?}"
    );

    // 2. Oseen (convection-dominated wind = (1.0, 0.5), viscosity = 0.05): verify PCD!
    let (oseen, n_v2, n_p2, pcd) = build_2d_oseen_stokes(8, 0.05, (1.0, 0.5));
    let spec2 = FieldSplitSpec::from_block_sizes(&[n_v2, n_p2]).unwrap();
    let pcd_opts = FieldSplitOptions::<f64>::default()
        .with_mode(FieldSplitMode::Schur {
            factor_type: SchurFactorType::Upper,
            approx: SchurApprox::Pcd,
        })
        .with_field_solvers(vec![
            FieldSolverKind::SparseLu(LuOptions::default()),
            FieldSolverKind::Jacobi,
        ])
        .with_pcd(pcd);
    let pcd_precond =
        FieldSplitPreconditioner::build(oseen.as_view(), spec2, pcd_opts, Executor::Seq).unwrap();
    let (ok_pcd, iters_pcd, _) = solve_gmres_csr(&oseen, &pcd_precond, &rhs, 1e-8, 120, 40);
    assert!(ok_pcd, "FieldSplit PCD failed to converge");
    assert!(
        iters_pcd <= 60,
        "FieldSplit PCD took too many iters: {iters_pcd}"
    );

    // 3. General 3×3 coupled multi-physics system (Additive, Multiplicative, Full Symmetric-LDU Schur)
    //    with heterogeneous inner solvers + custom boxed preconditioner!
    let (n0, n1, n2) = (32usize, 24usize, 16usize);
    let n3 = n0 + n1 + n2;
    let mut coo3 = Coo::<f64, usize>::new(n3, n3);

    for i in 0..n3 {
        coo3.push(i, i, 6.0);

        if i + 1 < n3 {
            coo3.push(i, i + 1, -0.4);
            coo3.push(i + 1, i, -0.4);
        }
    }

    // Off-diagonal physics couplings between fields 0-1, 1-2, and 0-2.
    for i in 0..n1 {
        coo3.push(i, n0 + i, 0.35);
        coo3.push(n0 + i, i, 0.35);
    }

    for i in 0..n2 {
        coo3.push(n0 + i, n0 + n1 + i, -0.3);
        coo3.push(n0 + n1 + i, n0 + i, -0.3);
        coo3.push(i, n0 + n1 + i, 0.2);
        coo3.push(n0 + n1 + i, i, 0.2);
    }

    let mat3 = coo3.compile_csr().unwrap().0;
    let spec3 = FieldSplitSpec::from_block_sizes(&[n0, n1, n2]).unwrap();
    let rhs3: Vec<f64> = (0..n3).map(|i| (i as f64 + 1.0).sin()).collect();

    for mode in [
        FieldSplitMode::Additive,
        FieldSplitMode::Multiplicative,
        FieldSplitMode::SymmetricMultiplicative,
        FieldSplitMode::Schur {
            factor_type: SchurFactorType::Full,
            approx: SchurApprox::DiagSchur,
        },
    ] {
        let opts3 = FieldSplitOptions::<f64>::default()
            .with_mode(mode)
            .with_field_solvers(vec![
                FieldSolverKind::Ilu0(Ilu0Options::default()),
                FieldSolverKind::SparseCholesky(CholeskyOptions::default()),
                FieldSolverKind::SparseLu(LuOptions::default()),
            ])
            .with_custom_field_solver(0, Box::new(IdentityPreconditioner::new(n0)));

        let fs3 =
            FieldSplitPreconditioner::build(mat3.as_view(), spec3.clone(), opts3, Executor::Seq)
                .unwrap();
        let (ok, iters, _) = solve_gmres_csr(&mat3, &fs3, &rhs3, 1e-11, 80, 30);
        assert!(
            ok,
            "3x3 FieldSplit {mode:?} failed to converge (iters={iters})"
        );
        assert!(iters <= 25, "3x3 FieldSplit {mode:?} took {iters} iters");
    }
}

#[test]
fn ras_multilevel_kway_and_bddc_high_contrast_1e6_convergence() {
    let side = 28usize;
    let a = build_2d_high_contrast_diffusion(side, 1e6);
    let n = a.nrows();
    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() + 1.0).collect();

    // 1. Verify upgraded RasPreconditioner with MultilevelKway partitioner works cleanly
    //    (and stalls on 16 subdomains with 10^6 high-contrast channels without a coarse space).
    let ras_ml = RasPreconditioner::setup(
        a.as_view(),
        RasOptions::default()
            .with_num_subdomains(16)
            .with_overlap(1)
            .with_partitioner(RasPartitioner::MultilevelKway),
        Executor::Seq,
    )
    .unwrap();
    let (ok_ras, iters_ras, _) = solve_gmres_csr(&a, &ras_ml, &rhs, 1e-10, 80, 40);

    // 2. Verify statically-condensed BDDC Hybrid (true Schur-complement BDDC) via algebraic
    //    `from_matrix` conquers 10^6 high-contrast channels in O(1) PCG iterations where 1-level
    //    RAS stalls!
    let bddc_hyb = BddcPreconditioner::from_matrix(
        a.as_view(),
        BddcOptions::default()
            .with_num_subdomains(16)
            .with_mode(BddcMode::Hybrid)
            .with_stiffness_scaling(true)
            .with_enable_edge_averages(true),
        Executor::Seq,
    )
    .unwrap();
    let (iters_bddc_hyb, res_bddc_hyb) = solve_pcg_csr(&a, &bddc_hyb, &rhs, 1e-9, 100);
    assert!(
        res_bddc_hyb <= 1e-8 && iters_bddc_hyb <= 28,
        "BDDC Hybrid on 1e6 contrast took {iters_bddc_hyb} iters (res={res_bddc_hyb}, 1-level RAS ok={ok_ras} iters={iters_ras})"
    );
    assert!(
        !ok_ras || iters_bddc_hyb * 2 <= iters_ras,
        "Expected BDDC Hybrid ({iters_bddc_hyb}) to strongly beat 1-level RAS ({iters_ras}, ok={ok_ras})"
    );

    // Also verify uncondensed BDDC Additive converges cleanly on the same 10^6 problem.
    let bddc_add = BddcPreconditioner::from_matrix(
        a.as_view(),
        BddcOptions::default()
            .with_num_subdomains(16)
            .with_mode(BddcMode::Additive)
            .with_stiffness_scaling(true)
            .with_enable_edge_averages(true),
        Executor::Seq,
    )
    .unwrap();
    let (iters_bddc_add, res_bddc_add) = solve_pcg_csr(&a, &bddc_add, &rhs, 1e-9, 120);
    assert!(
        res_bddc_add <= 1e-8 && iters_bddc_add <= 60,
        "BDDC Additive on 1e6 contrast took {iters_bddc_add} iters (res={res_bddc_add}, BDDC Hybrid took {iters_bddc_hyb})"
    );
}

#[cfg(feature = "dense")]
#[test]
fn geneo_ras_conquers_1e6_high_contrast_where_1level_ras_stalls() {
    let side = 28usize;
    let a = build_2d_high_contrast_diffusion(side, 1e6);
    let n = a.nrows();
    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos() + 0.5).collect();

    // 1-level RAS without coarse space on 16 subdomains with 10^6 high-contrast channels.
    let ras1 = RasPreconditioner::setup(
        a.as_view(),
        RasOptions::default()
            .with_num_subdomains(16)
            .with_overlap(1)
            .with_partitioner(RasPartitioner::MultilevelKway),
        Executor::Seq,
    )
    .unwrap();
    let (ok_1lvl, iters_1lvl, _) = solve_gmres_csr(&a, &ras1, &rhs, 1e-10, 80, 40);

    // 2-level GenEO-RAS (HybridSymmetric for PCG, AdditiveSymmetric for PCG, RestrictedAdditive for GMRES).
    let geneo_hyb = GeneoRasPreconditioner::setup(
        a.as_view(),
        GeneoRasOptions::default()
            .with_num_subdomains(16)
            .with_overlap(2)
            .with_eig_threshold(0.50)
            .with_max_modes_per_subdomain(12)
            .with_mode(GeneoMode::HybridSymmetric),
        Executor::Seq,
    )
    .unwrap();
    assert!(geneo_hyb.coarse_dim() >= geneo_hyb.num_subdomains());
    let (iters_hyb, res_hyb) = solve_pcg_csr(&a, &geneo_hyb, &rhs, 1e-9, 80);
    assert!(
        res_hyb <= 1e-8 && iters_hyb <= 25,
        "GenEO HybridSymmetric took {iters_hyb} iters (res={res_hyb})"
    );

    let geneo_add = GeneoRasPreconditioner::setup(
        a.as_view(),
        GeneoRasOptions::default()
            .with_num_subdomains(16)
            .with_overlap(2)
            .with_eig_threshold(0.50)
            .with_max_modes_per_subdomain(12)
            .with_mode(GeneoMode::AdditiveSymmetric),
        Executor::Seq,
    )
    .unwrap();
    let (iters_add, res_add) = solve_pcg_csr(&a, &geneo_add, &rhs, 1e-9, 80);
    assert!(
        res_add <= 1e-8 && iters_add <= 35,
        "GenEO AdditiveSymmetric took {iters_add} iters (res={res_add})"
    );

    let geneo_ras = GeneoRasPreconditioner::setup(
        a.as_view(),
        GeneoRasOptions::default()
            .with_num_subdomains(16)
            .with_overlap(2)
            .with_eig_threshold(0.50)
            .with_max_modes_per_subdomain(12)
            .with_mode(GeneoMode::RestrictedAdditive),
        Executor::Seq,
    )
    .unwrap();
    let (ok_gras, iters_gras, res_gras) = solve_gmres_csr(&a, &geneo_ras, &rhs, 1e-10, 80, 40);
    assert!(
        ok_gras && res_gras <= 1e-8 && iters_gras <= 22,
        "GenEO RestrictedAdditive took {iters_gras} iters (res={res_gras})"
    );

    // 2-level GenEO must dramatically outperform 1-level RAS on 10^6 high-contrast channels.
    assert!(
        !ok_1lvl || iters_gras * 2 <= iters_1lvl,
        "Expected GenEO-RAS ({iters_gras}) to strongly beat 1-level RAS ({iters_1lvl}, converged={ok_1lvl})"
    );
}

#[test]
fn bddc_from_subdomains_2d_elasticity() {
    // Assemble a 2×2 grid of non-overlapping 2D linear elasticity subdomains (4x4 elements per
    // subdomain -> 9x9 global nodes, 162 DOFs, 2 DOFs/node) with exact FEM Neumann stiffness K^(s).
    let sub_elems = 4usize;
    let n_sub_x = 2usize;
    let n_sub_y = 2usize;
    let nx = n_sub_x * sub_elems + 1;
    let ny = n_sub_y * sub_elems + 1;
    let n_dof = nx * ny * 2;
    let node_id = |ix: usize, iy: usize| -> usize { iy * nx + ix };

    let mut global_coo = Coo::<f64, usize>::new(n_dof, n_dof);
    let mut subdomains = Vec::new();

    for sy in 0..n_sub_y {
        for sx in 0..n_sub_x {
            let x0 = sx * sub_elems;
            let y0 = sy * sub_elems;
            let mut local_to_global = Vec::new();
            let mut g2l = std::collections::BTreeMap::new();

            for ly in 0..=sub_elems {
                for lx in 0..=sub_elems {
                    let g_node = node_id(x0 + lx, y0 + ly);

                    for d in 0..2 {
                        let g_dof = g_node * 2 + d;
                        let loc = local_to_global.len();
                        local_to_global.push(g_dof);
                        g2l.insert(g_dof, loc);
                    }
                }
            }

            let ns = local_to_global.len();
            let mut sub_coo = Coo::<f64, usize>::new(ns, ns);

            // High contrast between subdomains (E = 1.0 vs E = 1e4)!
            let e_mod = if (sx + sy) % 2 == 0 { 1.0 } else { 1e4 };
            let k_ax = e_mod * 1.4;
            let k_sh = e_mod * 0.4;
            let k_dg = e_mod * 0.5;

            let mut stamp_spring = |n1: usize, n2: usize, dx: f64, dy: f64, kn: f64, kt: f64| {
                let len = dx.hypot(dy);
                let ux = dx / len;
                let uy = dy / len;
                let ke = [
                    [kn * ux * ux + kt * uy * uy, (kn - kt) * ux * uy],
                    [(kn - kt) * ux * uy, kn * uy * uy + kt * ux * ux],
                ];

                for (r, row) in ke.iter().enumerate() {
                    for (c, &v) in row.iter().enumerate() {
                        let ga = n1 * 2 + r;
                        let gb = n2 * 2 + c;
                        let ga_c = n1 * 2 + c;
                        let gb_r = n2 * 2 + r;

                        global_coo.push(ga, ga_c, v);
                        global_coo.push(gb_r, gb, v);
                        global_coo.push(ga, gb, -v);
                        global_coo.push(gb_r, ga_c, -v);

                        let la = g2l[&ga];
                        let lb = g2l[&gb];
                        let la_c = g2l[&ga_c];
                        let lb_r = g2l[&gb_r];

                        sub_coo.push(la, la_c, v);
                        sub_coo.push(lb_r, lb, v);
                        sub_coo.push(la, lb, -v);
                        sub_coo.push(lb_r, la_c, -v);
                    }
                }
            };

            for ly in 0..sub_elems {
                for lx in 0..sub_elems {
                    let n00 = node_id(x0 + lx, y0 + ly);
                    let n10 = node_id(x0 + lx + 1, y0 + ly);
                    let n01 = node_id(x0 + lx, y0 + ly + 1);
                    let n11 = node_id(x0 + lx + 1, y0 + ly + 1);

                    // Four edges (half-weight on shared interior edges? Each element owns its own
                    // full 4-node Q1 truss/frame so summing over disjoint elements is exact!).
                    stamp_spring(n00, n10, 1.0, 0.0, 0.5 * k_ax, 0.5 * k_sh);
                    stamp_spring(n01, n11, 1.0, 0.0, 0.5 * k_ax, 0.5 * k_sh);
                    stamp_spring(n00, n01, 0.0, 1.0, 0.5 * k_ax, 0.5 * k_sh);
                    stamp_spring(n10, n11, 0.0, 1.0, 0.5 * k_ax, 0.5 * k_sh);
                    stamp_spring(n00, n11, 1.0, 1.0, k_dg, 0.0);
                    stamp_spring(n10, n01, -1.0, 1.0, k_dg, 0.0);
                }
            }

            // Clamp left boundary x = 0 (Dirichlet BC).
            if sx == 0 {
                for ly in 0..=sub_elems {
                    let gn = node_id(0, y0 + ly);

                    for d in 0..2 {
                        let gd = gn * 2 + d;
                        let ld = g2l[&gd];
                        global_coo.push(gd, gd, 4.0 * k_ax);
                        sub_coo.push(ld, ld, 4.0 * k_ax);
                    }
                }
            }

            subdomains.push(BddcSubdomain {
                local_to_global,
                matrix: sub_coo.compile_csr().unwrap().0,
            });
        }
    }

    let k_global = global_coo.compile_csr().unwrap().0;
    let bddc = BddcPreconditioner::from_subdomains(
        n_dof,
        &subdomains,
        BddcOptions::default()
            .with_block_size(2)
            .with_min_primal_per_component(2)
            .with_stiffness_scaling(true)
            .with_enable_edge_averages(true)
            .with_mode(BddcMode::Hybrid),
        Executor::Seq,
    )
    .unwrap();

    let rhs: Vec<f64> = (0..n_dof).map(|i| ((i as f64) * 0.41).sin()).collect();
    let (iters_bddc, res_bddc) = solve_pcg_csr(&k_global, &bddc, &rhs, 1e-10, 80);
    let jac = JacobiPreconditioner::from_compressed(k_global.as_view()).unwrap();
    let (iters_jac, _) = solve_pcg_csr(&k_global, &jac, &rhs, 1e-10, 400);

    // Also verify true residual via SpMV.
    let mut x = vec![0.0_f64; n_dof];
    let mut buf = MemBuffer::new(Cg::scratch_req(&k_global, &bddc, Executor::Seq));
    let out = Cg::solve_in_place(
        &k_global,
        &bddc,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        IterativeOptions::default()
            .with_rtol(1e-10)
            .with_max_iterations(80),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(out.is_converged());

    let mut ax = vec![0.0_f64; n_dof];
    spmv(
        k_global.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let diff: f64 = ax
        .iter()
        .zip(&rhs)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let bn: f64 = rhs.iter().map(|b| b * b).sum::<f64>().sqrt();
    assert!(diff / bn <= 1e-9);
    assert!(
        res_bddc <= 1e-9 && iters_bddc <= 25 && iters_bddc < iters_jac,
        "2D high-contrast elasticity BDDC took {iters_bddc} iters vs Jacobi {iters_jac}"
    );
}
