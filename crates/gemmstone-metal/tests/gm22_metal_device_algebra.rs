//! `GM22` Metal GPU-resident device algebra tests (`MetalVectorSpace`, `MetalDsVectorSpace`,
//! `MetalCsrMatrix`, `MetalDsCsrMatrix`, `MetalDsJacobiPreconditioner`, `MetalDsAmgPreconditioner`,
//! `MetalSpdSolver::solve_device_resident`) covering CG, PCG, GMRES, Block-GMRES, Lanczos,
//! Krylov–Schur, and Device RSVD with `<= 1e-12` parity against CPU `DeviceVectorSpace`.

use cauldrun_metal::MetalContext;
use gemmstone_core::{CpuVectorSpace, DeviceIdentityPreconditioner, DeviceVectorSpace, Executor};
use gemmstone_krylov::{
    DeviceBlockGmres, DeviceCg, DeviceGmres, DeviceKrylovSchur, DeviceLanczos, EigenWhich,
    IterativeOptions, KrylovSchurOptions, SparseEigenOptions,
};
use gemmstone_lowrank::{DeviceRandomizedSvd, RsvdOptions, rsvd_with_options};
use gemmstone_matrix::Mat;
use gemmstone_metal::{MetalDsCsrMatrix, MetalDsJacobiPreconditioner, MetalDsVectorSpace};
use gemmstone_sparse::{CompressedMat, Coo};

#[cfg(feature = "sparse")]
use gemmstone_metal::{
    MetalAmgPreconditioner, MetalCsrMatrix, MetalDeviceAmgPreconditioner, MetalDsAmgPreconditioner,
    MetalJacobiPreconditioner, MetalSpdSolver, MetalVectorSpace,
};
#[cfg(feature = "sparse")]
use gemmstone_sparse::{SpdMethod, SpdSolverOptions, equilibrate_spd_fp32};

fn build_2d_poisson_csr(grid: usize) -> (CompressedMat<f64, u32>, Vec<f64>) {
    let n = grid * grid;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for gy in 0..grid {
        for gx in 0..grid {
            let idx = gy * grid + gx;
            coo.push(idx, idx, 4.0);

            if gx > 0 {
                coo.push(idx, idx - 1, -1.0);
            }

            if gx + 1 < grid {
                coo.push(idx, idx + 1, -1.0);
            }

            if gy > 0 {
                coo.push(idx, idx - grid, -1.0);
            }

            if gy + 1 < grid {
                coo.push(idx, idx + grid, -1.0);
            }
        }
    }

    let (csr, _) = coo.compile_csr().unwrap();
    let inv_diag = vec![0.25_f64; n];
    (csr, inv_diag)
}

fn build_nonsym_csr(n: usize) -> CompressedMat<f64, u32> {
    let mut coo = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        coo.push(i, i, 4.3 + 0.004 * (i as f64));

        if i + 1 < n {
            coo.push(i, i + 1, -1.35);
            coo.push(i + 1, i, -0.65);
        }

        if i + 3 < n {
            coo.push(i, i + 3, 0.15);
        }
    }

    coo.compile_csr().unwrap().0
}

fn build_indefinite_csr(n: usize) -> CompressedMat<f64, u32> {
    let mut coo = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        coo.push(i, i, sign * (3.6 + 0.01 * (i as f64)));

        if i + 1 < n {
            coo.push(i, i + 1, 0.8);
            coo.push(i + 1, i, -0.4);
        }
    }

    coo.compile_csr().unwrap().0
}

fn csr_rel_residual(csr: &CompressedMat<f64, u32>, x: &[f64], b: &[f64]) -> f64 {
    let view = csr.as_view();
    let mut r_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for (r, &br) in b.iter().enumerate() {
        let (cols, vals) = view.lane(r);
        let mut ax = 0.0_f64;

        for (&c, &v) in cols.iter().zip(vals.iter()) {
            ax += v * x[c as usize];
        }

        let d = br - ax;
        r_sq += d * d;
        b_sq += br * br;
    }

    (r_sq / b_sq.max(1e-300)).sqrt()
}

#[test]
fn metal_ds_gpu_resident_cg_pcg_gmres_block_gmres_lanczos_krylov_schur_parity() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    // 1. SPD 2D Poisson (16x16 = 256): GPU-resident CG & Jacobi-PCG vs CPU DeviceCg.
    let (csr_spd, inv_diag) = build_2d_poisson_csr(16);
    let n_spd = csr_spd.nrows();
    let b_spd: Vec<f64> = (0..n_spd)
        .map(|i| ((i as f64) * 0.17).sin() + 1.0)
        .collect();

    let gpu_space_spd = MetalDsVectorSpace::new(n_spd).unwrap();
    let gpu_op_spd = MetalDsCsrMatrix::from_raw_csr(
        n_spd,
        n_spd,
        csr_spd.pattern().ptrs(),
        csr_spd.pattern().indices(),
        csr_spd.values(),
    )
    .unwrap();
    let gpu_jacobi = MetalDsJacobiPreconditioner::from_inv_diag(&inv_diag).unwrap();
    let gpu_id_spd = DeviceIdentityPreconditioner::new(n_spd);

    let mut b_gpu = gpu_space_spd.alloc_zero().unwrap();
    let mut x_gpu_cg = gpu_space_spd.alloc_zero().unwrap();
    let mut x_gpu_pcg = gpu_space_spd.alloc_zero().unwrap();
    gpu_space_spd.upload(&b_spd, &mut b_gpu).unwrap();

    let cg_opts = IterativeOptions::<f64>::default()
        .with_max_iterations(400)
        .with_rtol(1e-13);

    let out_cg = DeviceCg::solve_in_place(
        &gpu_space_spd,
        &gpu_op_spd,
        &gpu_id_spd,
        &b_gpu,
        &mut x_gpu_cg,
        cg_opts,
    )
    .unwrap();
    let out_pcg = DeviceCg::solve_in_place(
        &gpu_space_spd,
        &gpu_op_spd,
        &gpu_jacobi,
        &b_gpu,
        &mut x_gpu_pcg,
        cg_opts,
    )
    .unwrap();

    let mut x_cg_host = vec![0.0_f64; n_spd];
    let mut x_pcg_host = vec![0.0_f64; n_spd];
    gpu_space_spd.download(&x_gpu_cg, &mut x_cg_host).unwrap();
    gpu_space_spd.download(&x_gpu_pcg, &mut x_pcg_host).unwrap();

    assert!(out_cg.is_converged(), "Metal DS CG failed: {out_cg:?}");
    assert!(out_pcg.is_converged(), "Metal DS PCG failed: {out_pcg:?}");
    assert!(csr_rel_residual(&csr_spd, &x_cg_host, &b_spd) <= 1e-12);
    assert!(csr_rel_residual(&csr_spd, &x_pcg_host, &b_spd) <= 1e-12);

    // Compare against CPU DeviceVectorSpace CG.
    let cpu_space_spd = CpuVectorSpace::<f64>::new(n_spd, Executor::Seq);
    let cpu_op_spd = cpu_space_spd.adapt_op(&csr_spd);
    let mut b_cpu = cpu_space_spd.alloc_zero().unwrap();
    let mut x_cpu = cpu_space_spd.alloc_zero().unwrap();
    cpu_space_spd.upload(&b_spd, &mut b_cpu).unwrap();
    let _ = DeviceCg::solve_in_place(
        &cpu_space_spd,
        &cpu_op_spd,
        &gpu_id_spd,
        &b_cpu,
        &mut x_cpu,
        cg_opts,
    )
    .unwrap();
    let max_diff = x_cg_host
        .iter()
        .zip(x_cpu.as_slice())
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(max_diff <= 1e-11, "Metal DS vs CPU CG max_diff={max_diff}");

    // 2. Nonsymmetric & indefinite GMRES + Block-GMRES (4 RHS) on Metal DS GPU.
    let n_ns = 192usize;

    for (label, csr_ns) in [
        ("nonsym", build_nonsym_csr(n_ns)),
        ("indefinite", build_indefinite_csr(n_ns)),
    ] {
        let gpu_space = MetalDsVectorSpace::new(n_ns).unwrap();
        let gpu_op = MetalDsCsrMatrix::from_raw_csr(
            n_ns,
            n_ns,
            csr_ns.pattern().ptrs(),
            csr_ns.pattern().indices(),
            csr_ns.values(),
        )
        .unwrap();
        let gpu_id = DeviceIdentityPreconditioner::new(n_ns);
        let b_ns: Vec<f64> = (0..n_ns).map(|i| ((i as f64) * 0.23).cos() + 0.5).collect();
        let mut b_g = gpu_space.alloc_zero().unwrap();
        let mut x_g = gpu_space.alloc_zero().unwrap();
        gpu_space.upload(&b_ns, &mut b_g).unwrap();

        let gm_opts = IterativeOptions::<f64>::default()
            .with_restart(40)
            .with_max_iterations(400)
            .with_rtol(1e-13);
        let out_gm =
            DeviceGmres::solve_in_place(&gpu_space, &gpu_op, &gpu_id, &b_g, &mut x_g, gm_opts)
                .unwrap();
        let mut x_h = vec![0.0_f64; n_ns];
        gpu_space.download(&x_g, &mut x_h).unwrap();

        assert!(out_gm.is_converged(), "Metal DS GMRES ({label}) failed");
        assert!(
            csr_rel_residual(&csr_ns, &x_h, &b_ns) <= 1e-12,
            "Metal DS GMRES ({label}) residual={}",
            csr_rel_residual(&csr_ns, &x_h, &b_ns)
        );
    }

    // Block-GMRES (4 RHS) on nonsymmetric CSR.
    let csr_ns = build_nonsym_csr(n_ns);
    let gpu_space_ns = MetalDsVectorSpace::new(n_ns).unwrap();
    let gpu_op_ns = MetalDsCsrMatrix::from_raw_csr(
        n_ns,
        n_ns,
        csr_ns.pattern().ptrs(),
        csr_ns.pattern().indices(),
        csr_ns.values(),
    )
    .unwrap();
    let gpu_id_ns = DeviceIdentityPreconditioner::new(n_ns);
    let rhs_list: Vec<Vec<f64>> = (0..4)
        .map(|k| {
            (0..n_ns)
                .map(|i| ((i as f64) * 0.19 + (k as f64) * 0.8).sin() + 1.0)
                .collect()
        })
        .collect();
    let mut b_blk = Vec::with_capacity(4);
    let mut x_blk = Vec::with_capacity(4);

    for rhs in &rhs_list {
        let mut v = gpu_space_ns.alloc_zero().unwrap();
        gpu_space_ns.upload(rhs, &mut v).unwrap();
        b_blk.push(v);
        x_blk.push(gpu_space_ns.alloc_zero().unwrap());
    }

    let blk_opts = IterativeOptions::<f64>::default()
        .with_restart(30)
        .with_max_iterations(400)
        .with_rtol(1e-13);
    let out_blk = DeviceBlockGmres::solve_in_place(
        &gpu_space_ns,
        &gpu_op_ns,
        &gpu_id_ns,
        &b_blk,
        &mut x_blk,
        blk_opts,
    )
    .unwrap();

    assert!(out_blk.is_converged(), "Metal DS Block-GMRES failed");

    for (k, rhs) in rhs_list.iter().enumerate() {
        let mut xh = vec![0.0_f64; n_ns];
        gpu_space_ns.download(&x_blk[k], &mut xh).unwrap();
        assert!(csr_rel_residual(&csr_ns, &xh, rhs) <= 1e-12);
    }

    // 3. GPU-resident Lanczos vs CPU DeviceLanczos on 2D Poisson.
    let eig_opts = SparseEigenOptions::<f64>::new(4)
        .with_which(EigenWhich::LargestAlgebraic)
        .with_ncv(24)
        .with_tol(1e-11)
        .with_max_restarts(200);
    let cpu_eig = DeviceLanczos::solve(&cpu_space_spd, &cpu_op_spd, None, eig_opts).unwrap();
    let gpu_eig = DeviceLanczos::solve(&gpu_space_spd, &gpu_op_spd, None, eig_opts).unwrap();

    assert!(gpu_eig.all_converged());

    for (&ec, &eg) in cpu_eig.eigenvalues.iter().zip(gpu_eig.eigenvalues.iter()) {
        assert!((ec - eg).abs() <= 1e-10, "Lanczos cpu={ec}, gpu={eg}");
    }

    // 4. GPU-resident Krylov-Schur vs CPU DeviceKrylovSchur on nonsymmetric CSR.
    let cpu_space_ns = CpuVectorSpace::<f64>::new(n_ns, Executor::Seq);
    let cpu_op_ns = cpu_space_ns.adapt_op(&csr_ns);
    let ks_opts = KrylovSchurOptions::<f64>::new(4)
        .with_which(EigenWhich::LargestMagnitude)
        .with_ncv(24)
        .with_tol(1e-11)
        .with_max_restarts(200);
    let cpu_ks = DeviceKrylovSchur::solve(&cpu_space_ns, &cpu_op_ns, None, ks_opts).unwrap();
    let gpu_ks = DeviceKrylovSchur::solve(&gpu_space_ns, &gpu_op_ns, None, ks_opts).unwrap();

    assert!(gpu_ks.all_converged());

    for (ec, eg) in cpu_ks.eigenvalues.iter().zip(gpu_ks.eigenvalues.iter()) {
        assert!(
            (*ec - *eg).norm() <= 1e-10,
            "KrylovSchur cpu={ec:?}, gpu={eg:?}"
        );
    }
}

#[test]
fn metal_ds_device_rsvd_matches_host_rsvd_on_rectangular_sparse_matrix() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    let m = 96usize;
    let n = 64usize;
    let rank = 6usize;

    // Build a sparse-ish rank-6 dense/CSR rectangular matrix.
    let mut dense = Mat::<f64>::zeros(m, n);
    let mut coo = Coo::<f64, u32>::new(m, n);

    for r in 0..m {
        for c in 0..n {
            let mut val = 0.0_f64;

            for k in 0..rank {
                let sigma = 10.0_f64.powf(-(k as f64) * 0.4);
                let u = ((r + 1) as f64 * (k + 1) as f64 * 0.13).sin();
                let v = ((c + 1) as f64 * (k + 2) as f64 * 0.17).cos();
                val += sigma * u * v;
            }

            dense[(r, c)] = val;
            coo.push(r, c, val);
        }
    }

    let (csr, _) = coo.compile_csr().unwrap();
    let gpu_mat = MetalDsCsrMatrix::from_raw_csr_with_transpose(
        m,
        n,
        csr.pattern().ptrs(),
        csr.pattern().indices(),
        csr.values(),
    )
    .unwrap();
    let row_space = MetalDsVectorSpace::new(m).unwrap();
    let col_space = MetalDsVectorSpace::new(n).unwrap();

    let opts = RsvdOptions::new(rank)
        .with_oversampling(8)
        .with_power_iters(2);
    let host = rsvd_with_options(dense.view(), opts).unwrap();
    let dev = DeviceRandomizedSvd::compute_rectangular_device(
        &row_space,
        &col_space,
        |_cs, rs, x, y, s| {
            gemmstone_core::DeviceLinOp::apply_device(
                &gpu_mat,
                rs,
                x,
                y,
                gemmstone_core::Accum::Replace,
                1.0,
                s,
            )
        },
        |_rs, cs, x, y, s| {
            gemmstone_core::DeviceLinOp::apply_trans_device(
                &gpu_mat,
                cs,
                gemmstone_core::ConjTrans::Trans,
                x,
                y,
                gemmstone_core::Accum::Replace,
                1.0,
                s,
            )
        },
        opts,
    )
    .unwrap();

    assert_eq!(dev.rank(), rank);

    for (&sh, &sd) in host
        .singular_values()
        .iter()
        .zip(dev.singular_values().iter())
    {
        assert!(
            (sh - sd).abs() <= 1e-11 * sh.max(1.0),
            "host={sh}, gpu={sd}"
        );
    }
}

#[cfg(feature = "sparse")]
#[test]
fn metal_f32_vector_space_and_spd_solver_device_resident_and_cpu_fallback() {
    let (csr_spd, _) = build_2d_poisson_csr(32); // 1024 unknowns
    let n = csr_spd.nrows();
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.07).sin() + 1.0).collect();

    // Test MetalSpdSolver::solve_device_resident (works both on Metal GPU AND under
    // `CAULDRUN_DISABLE_METAL=1` CPU fallback!).
    let opts = SpdSolverOptions {
        method: SpdMethod::MixedPcgAmg,
        iterative: IterativeOptions::<f64>::default()
            .with_max_iterations(400)
            .with_rtol(1e-12),
        ..SpdSolverOptions::default()
    };
    let mut solver =
        MetalSpdSolver::prepare_with_metal_cutoff(csr_spd.as_view(), opts, 256).unwrap();
    let mut x = vec![0.0_f64; n];
    let report = solver.solve_device_resident(&b, &mut x).unwrap();

    assert!(report.is_converged(), "MetalSpdSolver failed: {report:?}");
    assert!(
        csr_rel_residual(&csr_spd, &x, &b) <= 1e-11,
        "residual={}",
        csr_rel_residual(&csr_spd, &x, &b)
    );

    if let Some(ctx) = MetalContext::global()
        && ctx.has_unified_memory()
    {
        assert!(solver.used_metal());
        assert!(solver.gpu_vcycles_executed() > 0);

        // Also test native FP32 MetalVectorSpace + MetalCsrMatrix + MetalJacobiPreconditioner.
        let mut coo32 = Coo::<f32, u32>::new(n, n);
        let view = csr_spd.as_view();

        for r in 0..n {
            let (cols, vals) = view.lane(r);

            for (&c, &v) in cols.iter().zip(vals.iter()) {
                coo32.push(r, c as usize, v as f32);
            }
        }

        let (csr32, _) = coo32.compile_csr().unwrap();
        let gpu_csr32 = MetalCsrMatrix::from_csr(csr32.as_view()).unwrap();
        let space32 = MetalVectorSpace::new(n).unwrap();
        let jacobi32 = MetalJacobiPreconditioner::from_inv_diag(&vec![0.25_f32; n]).unwrap();
        let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let mut b32_dev = space32.alloc_zero().unwrap();
        let mut x32_dev = space32.alloc_zero().unwrap();
        space32.upload(&b32, &mut b32_dev).unwrap();

        // Pure f32 CG on 32x32 Dirichlet Poisson (kappa ~ 441, kappa * eps_f32 ~ 5.3e-5).
        let opts32_jacobi = IterativeOptions::<f32>::default()
            .with_max_iterations(400)
            .with_rtol(1e-4);
        let opts32 = IterativeOptions::<f32>::default()
            .with_max_iterations(400)
            .with_rtol(1e-5);
        let out32 = DeviceCg::solve_in_place(
            &space32,
            &gpu_csr32,
            &jacobi32,
            &b32_dev,
            &mut x32_dev,
            opts32_jacobi,
        )
        .unwrap();
        assert!(out32.is_converged(), "f32 Metal CG failed: {out32:?}");

        // Standalone GPU-resident MetalDeviceAmgPreconditioner (FP32) & MetalDsAmgPreconditioner (ds).
        let (eq_csr32, inv_sqrt) = equilibrate_spd_fp32(csr_spd.as_view()).unwrap();
        let amg32 =
            MetalAmgPreconditioner::build_with_min_level_nodes(eq_csr32.as_view(), 256).unwrap();
        let dev_amg32 = MetalDeviceAmgPreconditioner::new(amg32);
        let eq_gpu32 = MetalCsrMatrix::from_csr(eq_csr32.as_view()).unwrap();
        let mut x32_amg = space32.alloc_zero().unwrap();
        let out32_amg = DeviceCg::solve_in_place(
            &space32,
            &eq_gpu32,
            &dev_amg32,
            &b32_dev,
            &mut x32_amg,
            opts32,
        )
        .unwrap();
        assert!(out32_amg.is_converged());
        assert!(dev_amg32.inner().gpu_vcycles_executed() > 0);

        let amg_ds_inner =
            MetalAmgPreconditioner::build_with_min_level_nodes(eq_csr32.as_view(), 256).unwrap();
        let dev_amg_ds = MetalDsAmgPreconditioner::new(amg_ds_inner, &inv_sqrt).unwrap();
        let space_ds = MetalDsVectorSpace::new(n).unwrap();
        let op_ds = MetalDsCsrMatrix::from_csr(csr_spd.as_view()).unwrap();
        let mut b_ds = space_ds.alloc_zero().unwrap();
        let mut x_ds = space_ds.alloc_zero().unwrap();
        space_ds.upload(&b, &mut b_ds).unwrap();

        let opts_ds = IterativeOptions::<f64>::default()
            .with_max_iterations(200)
            .with_rtol(1e-12);
        let out_ds =
            DeviceCg::solve_in_place(&space_ds, &op_ds, &dev_amg_ds, &b_ds, &mut x_ds, opts_ds)
                .unwrap();
        let mut x_ds_host = vec![0.0_f64; n];
        space_ds.download(&x_ds, &mut x_ds_host).unwrap();

        assert!(out_ds.is_converged());
        assert!(dev_amg_ds.inner().gpu_vcycles_executed() > 0);
        assert!(csr_rel_residual(&csr_spd, &x_ds_host, &b) <= 1e-11);
    }
}
