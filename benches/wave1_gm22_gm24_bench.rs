//! Wave 1 (`GM22` + `GM24`) release benchmark suite covering:
//! - `GM22`: Metal GPU-resident PCG/GMRES vs host-roundtrip, and CPU `p-CG` / `p-GMRES` /
//!   `CA-GMRES` vs classic `CG` / `GMRES` on `N = 102,400`.
//! - `GM24`: `BcsrMat` (`3x3` / `4x4`) vs CSR SpMV, `SellCSigmaMat` (CPU + Metal GPU) vs CSR SpMV,
//!   Merge-Path skewed power-law SpMV vs uniform row-split, packed row-major micro-panel SpMM vs
//!   column-gather SpMV, and Morton `TileMat` dynamic critical-path DAG `tile_cholesky` /
//!   `tile_qr` / `tile_calu` single-thread vs multi-thread scaling on `n = 1024` and `n = 2048`.

use cauldrun_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
use gemmstone::dense::{
    HermitianDiagPolicy, Mat, TileCaluFactors, TileCaluWorkspace, TileCholeskyWorkspace, TileMat,
    TileQrFactors, TileQrWorkspace, tile_calu_in_place, tile_cholesky_in_place, tile_qr_in_place,
};
use gemmstone::iterative::{
    CaBasisKind, CaGmres, CaGmresOptions, Cg, DeviceCg, DeviceGmres, Gmres, IterativeOptions,
    PipelinedCg, PipelinedCgOptions, PipelinedGmres, PipelinedGmresOptions,
};
use gemmstone::metal::{
    MetalDsCsrMatrix, MetalDsJacobiPreconditioner, MetalDsSellCSigmaMatrix, MetalDsVectorSpace,
};
use gemmstone::sparse::{
    BcsrMat, CompressedMat, Coo, SellCSigmaMat, SpmmWorkspace, spmm_with_workspace, spmv,
    spmv_with_executor,
};
use gemmstone::{
    Accum, ConjTrans, DeviceIdentityPreconditioner, DeviceLinOp, DeviceVectorSpace, Executor,
    FnLinOp, IdentityPreconditioner, MemBuffer, MemStack, Side, SolveError, VectorView,
    VectorViewMut,
};
use std::sync::Mutex;
use std::time::Instant;

fn median_ms(mut times: Vec<f64>) -> f64 {
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn build_2d_poisson(side: usize, diag_shift: f64, conv: f64) -> CompressedMat<f64, usize> {
    let n = side * side;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for gy in 0..side {
        for gx in 0..side {
            let u = gy * side + gx;
            coo.push(u, u, 4.0 + diag_shift);

            if gx > 0 {
                coo.push(u, u - 1, -1.0 - conv);
            }

            if gx + 1 < side {
                coo.push(u, u + 1, -1.0 + conv);
            }

            if gy > 0 {
                coo.push(u, u - side, -1.0 - 0.5 * conv);
            }

            if gy + 1 < side {
                coo.push(u, u + side, -1.0 + 0.5 * conv);
            }
        }
    }

    coo.compile_csr().unwrap().0
}

fn build_block_2d_pde(side: usize, bdim: usize) -> CompressedMat<f64, usize> {
    let nodes = side * side;
    let n = nodes * bdim;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for gy in 0..side {
        for gx in 0..side {
            let u = gy * side + gx;

            for r in 0..bdim {
                for c in 0..bdim {
                    let v = if r == c { 10.0 } else { 0.25 };
                    coo.push(u * bdim + r, u * bdim + c, v);
                }
            }

            for opt_v in [
                (gx > 0).then(|| u - 1),
                (gx + 1 < side).then(|| u + 1),
                (gy > 0).then(|| u - side),
                (gy + 1 < side).then(|| u + side),
            ]
            .into_iter()
            .flatten()
            {
                for r in 0..bdim {
                    for c in 0..bdim {
                        coo.push(u * bdim + r, opt_v * bdim + c, -0.35 / ((r + c + 1) as f64));
                    }
                }
            }
        }
    }

    coo.compile_csr().unwrap().0
}

fn csr_rel_res(a: &CompressedMat<f64, usize>, x: &[f64], b: &[f64]) -> f64 {
    let mut ax = vec![0.0_f64; a.nrows()];
    spmv(
        a.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let num: f64 = ax
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|b| b * b).sum::<f64>().sqrt();
    num / den.max(1.0)
}

/// Baseline uniform row-count parallel CSR SpMV (`rows / lanes`) to compare against Merge-Path.
fn spmv_uniform_row_split(
    a: &CompressedMat<f64, usize>,
    x: &[f64],
    y: &mut [f64],
    exec: Executor<'_>,
) {
    fn recurse(
        ptrs: &[usize],
        cols: &[usize],
        vals: &[f64],
        x: &[f64],
        row_base: usize,
        y_sub: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) {
        if exec.lanes() <= 1 || y_sub.len() <= 64 {
            for (rel, dst) in y_sub.iter_mut().enumerate() {
                let r = row_base + rel;
                let s = ptrs[r];
                let e = ptrs[r + 1];
                let mut sum = 0.0_f64;

                for (&c, &v) in cols[s..e].iter().zip(&vals[s..e]) {
                    sum = v.mul_add(x[c], sum);
                }

                *dst = sum;
            }

            return;
        }

        let mid = y_sub.len() / 2;
        let (y_lo, y_hi) = y_sub.split_at_mut(mid);
        exec.join(
            stack,
            |e, s| recurse(ptrs, cols, vals, x, row_base, y_lo, e, s),
            |e, s| recurse(ptrs, cols, vals, x, row_base + mid, y_hi, e, s),
        );
    }

    let v = a.as_view();
    recurse(
        v.ptrs(),
        v.indices(),
        v.values(),
        x,
        0,
        y,
        exec,
        MemStack::new(&mut []),
    );
}

fn bench_gm22(exec: Executor<'_>) {
    println!("=== GM22 Benchmarks (N = 102,400) ===");
    let side = 320usize;
    let n = side * side;
    let csr_spd = build_2d_poisson(side, 0.05, 0.0);
    let csr_nonsym = build_2d_poisson(side, 0.12, 0.35);
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.031).sin() + 1.0).collect();

    // 1. CPU CG vs PipelinedCg (p-CG) on SPD N = 102,400.
    let cg_opts = IterativeOptions::<f64>::default()
        .with_max_iterations(400)
        .with_rtol(1e-12);
    let pcg_opts = PipelinedCgOptions::<f64>::default()
        .with_max_iterations(400)
        .with_rtol(1e-12);
    let id = IdentityPreconditioner::new(n);

    let mut x_cg = vec![0.0_f64; n];
    let mut cg_buf = MemBuffer::new(Cg::scratch_req::<f64, _, _>(&csr_spd, &id, exec));
    let mut t_cg = Vec::new();
    let mut it_cg = 0usize;

    for trial in 0..4 {
        x_cg.fill(0.0);
        let t0 = Instant::now();
        let out = Cg::solve_in_place(
            &csr_spd,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_cg),
            cg_opts,
            exec,
            MemStack::new(cg_buf.as_mut()),
        )
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        it_cg = out.iterations();

        if trial > 0 {
            t_cg.push(dt);
        }
    }

    let mut x_pcg = vec![0.0_f64; n];
    let mut pcg_buf = MemBuffer::new(PipelinedCg::scratch_req::<f64, _, _>(&csr_spd, &id, exec));
    let mut t_pcg = Vec::new();
    let mut it_pcg = 0usize;

    for trial in 0..4 {
        x_pcg.fill(0.0);
        let t0 = Instant::now();
        let out = PipelinedCg::solve_in_place(
            &csr_spd,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_pcg),
            pcg_opts,
            exec,
            MemStack::new(pcg_buf.as_mut()),
        )
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        it_pcg = out.iterations();

        if trial > 0 {
            t_pcg.push(dt);
        }
    }

    println!(
        "  CPU CG (N={n}, {} lanes):    {:7.2} ms  ({it_cg} iters, res={:.2e})",
        exec.lanes(),
        median_ms(t_cg),
        csr_rel_res(&csr_spd, &x_cg, &b)
    );
    println!(
        "  CPU p-CG (N={n}, {} lanes):  {:7.2} ms  ({it_pcg} iters, res={:.2e})",
        exec.lanes(),
        median_ms(t_pcg),
        csr_rel_res(&csr_spd, &x_pcg, &b)
    );

    // 2. CPU GMRES vs p-GMRES vs s-step CA-GMRES on nonsymmetric N = 102,400.
    let g_opts = IterativeOptions::<f64>::default()
        .with_restart(40)
        .with_max_iterations(400)
        .with_rtol(1e-12);
    let pg_opts = PipelinedGmresOptions::<f64>::default()
        .with_restart(40)
        .with_max_iterations(400)
        .with_rtol(1e-12);
    let ca_opts = CaGmresOptions::<f64>::default()
        .with_step_size(4)
        .with_basis(CaBasisKind::Monomial)
        .with_restart(40)
        .with_max_iterations(400)
        .with_rtol(1e-12);

    let mut x_g = vec![0.0_f64; n];
    let mut g_buf = MemBuffer::new(Gmres::scratch_req::<f64, _, _>(&csr_nonsym, &id, 40, exec));
    let mut t_g = Vec::new();
    let mut it_g = 0usize;

    for trial in 0..3 {
        x_g.fill(0.0);
        let t0 = Instant::now();
        let out = Gmres::solve_in_place(
            &csr_nonsym,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_g),
            g_opts,
            exec,
            MemStack::new(g_buf.as_mut()),
        )
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        it_g = out.iterations();

        if trial > 0 {
            t_g.push(dt);
        }
    }

    let mut x_pg = vec![0.0_f64; n];
    let mut pg_buf = MemBuffer::new(PipelinedGmres::scratch_req::<f64, _, _>(
        &csr_nonsym,
        &id,
        40,
        exec,
    ));
    let mut t_pg = Vec::new();
    let mut it_pg = 0usize;

    for trial in 0..3 {
        x_pg.fill(0.0);
        let t0 = Instant::now();
        let out = PipelinedGmres::solve_in_place(
            &csr_nonsym,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_pg),
            pg_opts,
            exec,
            MemStack::new(pg_buf.as_mut()),
        )
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        it_pg = out.iterations();

        if trial > 0 {
            t_pg.push(dt);
        }
    }

    let mut x_ca = vec![0.0_f64; n];
    let mut ca_buf = MemBuffer::new(CaGmres::scratch_req::<f64, _, _>(
        &csr_nonsym,
        &id,
        40,
        4,
        exec,
    ));
    let mut t_ca = Vec::new();
    let mut it_ca = 0usize;

    for trial in 0..3 {
        x_ca.fill(0.0);
        let t0 = Instant::now();
        let out = CaGmres::solve_in_place(
            &csr_nonsym,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_ca),
            ca_opts,
            exec,
            MemStack::new(ca_buf.as_mut()),
        )
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        it_ca = out.iterations();

        if trial > 0 {
            t_ca.push(dt);
        }
    }

    println!(
        "  CPU GMRES (N={n}, {} lanes):    {:7.2} ms  ({it_g} iters, res={:.2e})",
        exec.lanes(),
        median_ms(t_g),
        csr_rel_res(&csr_nonsym, &x_g, &b)
    );
    println!(
        "  CPU p-GMRES (N={n}, {} lanes):  {:7.2} ms  ({it_pg} iters, res={:.2e})",
        exec.lanes(),
        median_ms(t_pg),
        csr_rel_res(&csr_nonsym, &x_pg, &b)
    );
    println!(
        "  CPU CA-GMRES(s=4) (N={n}):      {:7.2} ms  ({it_ca} iters, res={:.2e})",
        median_ms(t_ca),
        csr_rel_res(&csr_nonsym, &x_ca, &b)
    );

    // 3. Metal GPU-Resident PCG & GMRES vs Host-Roundtrip on N = 102,400.
    let metal_setup = (
        MetalDsVectorSpace::new(n),
        MetalDsCsrMatrix::from_csr(csr_spd.as_view()),
        MetalDsCsrMatrix::from_csr(csr_nonsym.as_view()),
    );
    if let (Ok(space), Ok(m_spd), Ok(m_ns)) = metal_setup {
        let inv_diag = vec![1.0 / 4.05_f64; n];
        let m_jacobi = MetalDsJacobiPreconditioner::from_inv_diag(&inv_diag).unwrap();
        let mut db = space.alloc_zero().unwrap();
        let mut dx = space.alloc_zero().unwrap();
        space.upload(&b, &mut db).unwrap();

        let mut t_gpu_pcg = Vec::new();
        let mut it_gpu_pcg = 0usize;

        for trial in 0..4 {
            space.zero(&mut dx).unwrap();
            let t0 = Instant::now();
            let out =
                DeviceCg::solve_in_place(&space, &m_spd, &m_jacobi, &db, &mut dx, cg_opts).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            it_gpu_pcg = out.iterations();

            if trial > 0 {
                t_gpu_pcg.push(dt);
            }
        }

        let mut x_gpu_pcg = vec![0.0_f64; n];
        space.download(&dx, &mut x_gpu_pcg).unwrap();

        // Host-roundtrip baseline: CPU CG invoking Metal SpMV via host upload/download every iter.
        let rt_state_spd = Mutex::new((
            space.alloc_zero().unwrap(),
            space.alloc_zero().unwrap(),
            space.alloc_scratch().unwrap(),
        ));
        let rt_op_spd = FnLinOp::new(
            n,
            n,
            |x_v: VectorView<'_, f64>, mut y_v: VectorViewMut<'_, f64>| {
                let xs = x_v.as_slice().ok_or(SolveError::UnsupportedOperation)?;
                let ys = y_v.as_mut_slice().ok_or(SolveError::UnsupportedOperation)?;
                let mut guard = rt_state_spd.lock().unwrap();
                let (ref mut dx_tmp, ref mut dy_tmp, ref mut sc) = *guard;
                space.upload(xs, dx_tmp)?;
                m_spd.apply_device(&space, dx_tmp, dy_tmp, Accum::Replace, 1.0, sc)?;
                space.download(dy_tmp, ys)
            },
        );
        let mut x_rt = vec![0.0_f64; n];
        let mut rt_buf = MemBuffer::new(Cg::scratch_req::<f64, _, _>(&rt_op_spd, &id, exec));
        let mut t_rt_pcg = Vec::new();
        let mut it_rt_pcg = 0usize;

        for trial in 0..3 {
            x_rt.fill(0.0);
            let t0 = Instant::now();
            let out = Cg::solve_in_place(
                &rt_op_spd,
                &id,
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x_rt),
                cg_opts,
                exec,
                MemStack::new(rt_buf.as_mut()),
            )
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            it_rt_pcg = out.iterations();

            if trial > 0 {
                t_rt_pcg.push(dt);
            }
        }

        let gpu_pcg_ms = median_ms(t_gpu_pcg);
        let rt_pcg_ms = median_ms(t_rt_pcg);
        println!(
            "  Metal GPU-resident PCG (N={n}): {:7.2} ms  ({it_gpu_pcg} iters, res={:.2e}) vs Host-roundtrip {:7.2} ms ({it_rt_pcg} iters) -> {:.2}x speedup",
            gpu_pcg_ms,
            csr_rel_res(&csr_spd, &x_gpu_pcg, &b),
            rt_pcg_ms,
            rt_pcg_ms / gpu_pcg_ms
        );

        // Metal GPU-resident GMRES vs Host-roundtrip GMRES.
        let id_dev = DeviceIdentityPreconditioner::new(n);
        let mut t_gpu_gmres = Vec::new();
        let mut it_gpu_gmres = 0usize;

        for trial in 0..3 {
            space.zero(&mut dx).unwrap();
            let t0 = Instant::now();
            let out =
                DeviceGmres::solve_in_place(&space, &m_ns, &id_dev, &db, &mut dx, g_opts).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            it_gpu_gmres = out.iterations();

            if trial > 0 {
                t_gpu_gmres.push(dt);
            }
        }

        let mut x_gpu_g = vec![0.0_f64; n];
        space.download(&dx, &mut x_gpu_g).unwrap();

        let rt_state_ns = Mutex::new((
            space.alloc_zero().unwrap(),
            space.alloc_zero().unwrap(),
            space.alloc_scratch().unwrap(),
        ));
        let rt_op_ns = FnLinOp::new(
            n,
            n,
            |x_v: VectorView<'_, f64>, mut y_v: VectorViewMut<'_, f64>| {
                let xs = x_v.as_slice().ok_or(SolveError::UnsupportedOperation)?;
                let ys = y_v.as_mut_slice().ok_or(SolveError::UnsupportedOperation)?;
                let mut guard = rt_state_ns.lock().unwrap();
                let (ref mut dx_tmp, ref mut dy_tmp, ref mut sc) = *guard;
                space.upload(xs, dx_tmp)?;
                m_ns.apply_device(&space, dx_tmp, dy_tmp, Accum::Replace, 1.0, sc)?;
                space.download(dy_tmp, ys)
            },
        );
        let mut x_rt_g = vec![0.0_f64; n];
        let mut rt_gbuf = MemBuffer::new(Gmres::scratch_req::<f64, _, _>(&rt_op_ns, &id, 40, exec));
        let mut t_rt_g = Vec::new();

        for trial in 0..3 {
            x_rt_g.fill(0.0);
            let t0 = Instant::now();
            let _ = Gmres::solve_in_place(
                &rt_op_ns,
                &id,
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x_rt_g),
                g_opts,
                exec,
                MemStack::new(rt_gbuf.as_mut()),
            )
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial > 0 {
                t_rt_g.push(dt);
            }
        }

        let gpu_g_ms = median_ms(t_gpu_gmres);
        let rt_g_ms = median_ms(t_rt_g);
        println!(
            "  Metal GPU-resident GMRES:       {:7.2} ms  ({it_gpu_gmres} iters, res={:.2e}) vs Host-roundtrip {:7.2} ms -> {:.2}x speedup",
            gpu_g_ms,
            csr_rel_res(&csr_nonsym, &x_gpu_g, &b),
            rt_g_ms,
            rt_g_ms / gpu_g_ms
        );
    } else {
        println!(
            "  [Metal skipped: space={:?}, spd={:?}, ns={:?}]",
            MetalDsVectorSpace::new(n).err(),
            MetalDsCsrMatrix::from_csr(csr_spd.as_view()).err(),
            MetalDsCsrMatrix::from_csr(csr_nonsym.as_view()).err(),
        );
    }
}

fn bench_gm24(exec: Executor<'_>) {
    println!("\n=== GM24 Benchmarks ===");

    // 1. BcsrMat (3x3 and 4x4) vs CSR SpMV.
    for &(bdim, side) in &[(3usize, 180usize), (4usize, 160usize)] {
        let csr = build_block_2d_pde(side, bdim);
        let n = csr.nrows();
        let bcsr: BcsrMat<f64, u64, u32> =
            BcsrMat::from_compressed(csr.as_view(), bdim, bdim).unwrap();
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.017).sin()).collect();
        let mut y = vec![0.0_f64; n];

        let mut t_csr = Vec::new();
        let mut t_bcsr = Vec::new();

        for trial in 0..8 {
            let t0 = Instant::now();
            spmv_with_executor(
                csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial >= 2 {
                t_csr.push(dt);
            }

            let t0 = Instant::now();
            bcsr.spmv_with_executor(
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial >= 2 {
                t_bcsr.push(dt);
            }
        }

        let csr_ms = median_ms(t_csr);
        let bcsr_ms = median_ms(t_bcsr);
        println!(
            "  BcsrMat {bdim}x{bdim} (N={n}, nnz={}): CSR {:6.3} ms vs BCSR {:6.3} ms -> {:.2}x speedup",
            csr.nnz(),
            csr_ms,
            bcsr_ms,
            csr_ms / bcsr_ms
        );
    }

    // 2. SellCSigmaMat (CPU C=8 & Metal GPU C=32) vs CSR SpMV on N = 102,400.
    {
        let side = 320usize;
        let n = side * side;
        let csr = build_2d_poisson(side, 0.05, 0.0);
        let sell8: SellCSigmaMat<f64, u32> =
            SellCSigmaMat::from_compressed(csr.as_view(), 8, 256).unwrap();
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.019).sin()).collect();
        let mut y = vec![0.0_f64; n];

        let mut t_csr = Vec::new();
        let mut t_sell = Vec::new();

        for trial in 0..10 {
            let t0 = Instant::now();
            spmv_with_executor(
                csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial >= 2 {
                t_csr.push(dt);
            }

            let t0 = Instant::now();
            sell8
                .spmv_permuted_with_executor(
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y),
                    Accum::Replace,
                    1.0,
                    exec,
                )
                .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial >= 2 {
                t_sell.push(dt);
            }
        }

        let csr_ms = median_ms(t_csr);
        let sell_ms = median_ms(t_sell);
        println!(
            "  SellCSigmaMat CPU (C=8, N={n}): CSR {:6.3} ms vs SELL-8-256 {:6.3} ms ({:.2}x)",
            csr_ms,
            sell_ms,
            csr_ms / sell_ms
        );

        let sell32: SellCSigmaMat<f64, u32> =
            SellCSigmaMat::from_compressed(csr.as_view(), 32, 256).unwrap();

        if let (Ok(space), Ok(m_csr), Ok(m_sell)) = (
            MetalDsVectorSpace::new(n),
            MetalDsCsrMatrix::from_csr(csr.as_view()),
            MetalDsSellCSigmaMatrix::from_sell_c_sigma(&sell32),
        ) {
            let mut dx = space.alloc_zero().unwrap();
            let mut dy = space.alloc_zero().unwrap();
            let mut dev_sc = space.alloc_scratch().unwrap();
            space.upload(&x, &mut dx).unwrap();
            let mut t_mcsr = Vec::new();
            let mut t_msell = Vec::new();

            for trial in 0..10 {
                let t0 = Instant::now();
                m_csr
                    .apply_device(&space, &dx, &mut dy, Accum::Replace, 1.0, &mut dev_sc)
                    .unwrap();
                let dt = t0.elapsed().as_secs_f64() * 1e3;

                if trial >= 2 {
                    t_mcsr.push(dt);
                }

                let t0 = Instant::now();
                m_sell
                    .apply_device(&space, &dx, &mut dy, Accum::Replace, 1.0, &mut dev_sc)
                    .unwrap();
                let dt = t0.elapsed().as_secs_f64() * 1e3;

                if trial >= 2 {
                    t_msell.push(dt);
                }
            }

            let mcsr_ms = median_ms(t_mcsr);
            let msell_ms = median_ms(t_msell);
            println!(
                "  SellCSigmaMat Metal GPU (C=32): Metal CSR {:6.3} ms vs Metal SELL-32 {:6.3} ms ({:.2}x)",
                mcsr_ms,
                msell_ms,
                mcsr_ms / msell_ms
            );
        }
    }

    // 3. Merge-Path skewed power-law / circuit hub CSR SpMV vs uniform row-split.
    {
        let n = 100_000usize;
        let mut coo = Coo::<f64, usize>::new(n, n);

        // 16 dense power-law / SPICE power-rail hub rows at the top of the matrix (`100k` nnz
        // each = 1.6M hub nonzeros all landing in row-partition 0 for naive row-splitting!).
        for hub in 0..16 {
            for c in 0..n {
                coo.push(hub, c, 0.01);
            }
        }

        for r in 16..n {
            coo.push(r, r, 4.0);
            coo.push(r, (r * 3 + 1) % n, -0.5);
            coo.push(r, (r * 7 + 5) % n, 0.25);
            coo.push(r, r % 16, -0.1);
        }

        let csr = coo.compile_csr().unwrap().0;
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.013).sin()).collect();
        let mut y = vec![0.0_f64; n];

        let mut t_row = Vec::new();
        let mut t_mp = Vec::new();

        for trial in 0..10 {
            let t0 = Instant::now();
            spmv_uniform_row_split(&csr, &x, &mut y, exec);
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial >= 2 {
                t_row.push(dt);
            }

            let t0 = Instant::now();
            spmv_with_executor(
                csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial >= 2 {
                t_mp.push(dt);
            }
        }

        let row_ms = median_ms(t_row);
        let mp_ms = median_ms(t_mp);
        println!(
            "  Skewed Hub CSR SpMV (N={n}, nnz={}): Row-split {:6.3} ms vs Merge-Path {:6.3} ms -> {:.2}x speedup",
            csr.nnz(),
            row_ms,
            mp_ms,
            row_ms / mp_ms
        );
    }

    // 4. Packed row-major micro-panel SpMM vs column-by-column SpMV (N = 40,000, NRHS = 16, 32).
    {
        let side = 200usize;
        let n = side * side;
        let csr = build_2d_poisson(side, 0.05, 0.0);
        let mut ws = SpmmWorkspace::<f64>::new();

        for &nrhs in &[16usize, 32usize] {
            let mut bx = Mat::try_zeros(n, nrhs).unwrap();
            let mut by = Mat::try_zeros(n, nrhs).unwrap();

            for c in 0..nrhs {
                for r in 0..n {
                    bx[(r, c)] = ((r + c * 7) as f64 * 0.01).sin();
                }
            }

            let mut t_col = Vec::new();
            let mut t_packed = Vec::new();

            for trial in 0..6 {
                let t0 = Instant::now();

                for c in 0..nrhs {
                    let xv = bx.view().column(c).unwrap();
                    let yv = by.view_mut().into_column(c).unwrap();
                    spmv_with_executor(
                        csr.as_view(),
                        ConjTrans::NoTrans,
                        xv,
                        yv,
                        Accum::Replace,
                        1.0,
                        exec,
                    )
                    .unwrap();
                }

                let dt = t0.elapsed().as_secs_f64() * 1e3;

                if trial >= 1 {
                    t_col.push(dt);
                }

                let t0 = Instant::now();
                spmm_with_workspace(
                    csr.as_view(),
                    ConjTrans::NoTrans,
                    bx.view(),
                    by.view_mut(),
                    Accum::Replace,
                    1.0,
                    exec,
                    &mut ws,
                )
                .unwrap();
                let dt = t0.elapsed().as_secs_f64() * 1e3;

                if trial >= 1 {
                    t_packed.push(dt);
                }
            }

            let col_ms = median_ms(t_col);
            let packed_ms = median_ms(t_packed);
            println!(
                "  Packed SpMM (N={n}, NRHS={nrhs}): Col-SpMV {:6.2} ms vs Packed {:6.2} ms -> {:.2}x speedup",
                col_ms,
                packed_ms,
                col_ms / packed_ms
            );
        }
    }

    // 5. Morton TileMat Dynamic Critical-Path DAG Cholesky / QR / CALU (n = 1024, 2048).
    for &n in &[1024usize, 2048usize] {
        let nb = 128usize;
        let mut a_spd = Mat::try_zeros(n, n).unwrap();
        let mut a_gen = Mat::try_zeros(n, n).unwrap();

        for j in 0..n {
            for i in 0..n {
                let off = (((i * 3 + j * 5) as f64) * 0.013).sin() * 0.05;
                a_spd[(i, j)] = if i == j { (n as f64) * 0.6 + 10.0 } else { off };
                a_gen[(i, j)] = if i == j {
                    8.0
                } else {
                    (((i * 7 + j * 11) as f64) * 0.017).cos() * 0.15
                };
            }
        }

        for j in 0..n {
            for i in (j + 1)..n {
                let s = 0.5 * (a_spd[(i, j)] + a_spd[(j, i)]);
                a_spd[(i, j)] = s;
                a_spd[(j, i)] = s;
            }
        }

        // Cholesky DAG: Seq vs Par
        let mut chol_tiles = TileMat::try_zeros(n, n, nb, nb).unwrap();
        let mut chol_ws = TileCholeskyWorkspace::<f64>::new();
        chol_ws.prepare(n, nb, 0, exec).unwrap();

        chol_tiles.copy_from_view(a_spd.view()).unwrap();
        let t0 = Instant::now();
        tile_cholesky_in_place(
            &mut chol_tiles,
            Side::Lower,
            HermitianDiagPolicy::Strict,
            Executor::Seq,
            &mut chol_ws,
        )
        .unwrap();
        let chol_seq_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut t_chol_par = Vec::new();

        for trial in 0..3 {
            chol_tiles.copy_from_view(a_spd.view()).unwrap();
            let t0 = Instant::now();
            tile_cholesky_in_place(
                &mut chol_tiles,
                Side::Lower,
                HermitianDiagPolicy::Strict,
                exec,
                &mut chol_ws,
            )
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial > 0 {
                t_chol_par.push(dt);
            }
        }

        let chol_par_ms = median_ms(t_chol_par);
        let chol_gflops = ((n as f64).powi(3) / 3.0) / (chol_par_ms * 1e6);

        // QR DAG: Seq vs Par
        let mut qr_fac = TileQrFactors::<f64>::try_alloc(n, n, nb).unwrap();
        let mut qr_ws = TileQrWorkspace::<f64>::new();
        qr_ws.prepare(n, n, nb, 0, exec).unwrap();

        qr_fac.copy_from_view(a_gen.view()).unwrap();
        let t0 = Instant::now();
        tile_qr_in_place(&mut qr_fac, Executor::Seq, &mut qr_ws).unwrap();
        let qr_seq_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut t_qr_par = Vec::new();

        for trial in 0..3 {
            qr_fac.copy_from_view(a_gen.view()).unwrap();
            let t0 = Instant::now();
            tile_qr_in_place(&mut qr_fac, exec, &mut qr_ws).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial > 0 {
                t_qr_par.push(dt);
            }
        }

        let qr_par_ms = median_ms(t_qr_par);
        let qr_gflops = ((4.0 / 3.0) * (n as f64).powi(3)) / (qr_par_ms * 1e6);

        // CALU DAG: Seq vs Par
        let mut calu_fac = TileCaluFactors::<f64>::try_alloc(n, nb).unwrap();
        let mut calu_ws = TileCaluWorkspace::<f64>::new();
        calu_ws.prepare(n, nb, 0, exec).unwrap();

        calu_fac.copy_from_view(a_gen.view()).unwrap();
        let t0 = Instant::now();
        tile_calu_in_place(&mut calu_fac, Executor::Seq, &mut calu_ws).unwrap();
        let calu_seq_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut t_calu_par = Vec::new();

        for trial in 0..3 {
            calu_fac.copy_from_view(a_gen.view()).unwrap();
            let t0 = Instant::now();
            tile_calu_in_place(&mut calu_fac, exec, &mut calu_ws).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;

            if trial > 0 {
                t_calu_par.push(dt);
            }
        }

        let calu_par_ms = median_ms(t_calu_par);
        let calu_gflops = ((2.0 / 3.0) * (n as f64).powi(3)) / (calu_par_ms * 1e6);

        println!("  TileMat DAG (n={n}, nb={nb}, {} lanes):", exec.lanes());
        println!(
            "    tile_cholesky: 1T {:7.2} ms -> {}T {:7.2} ms  ({:.2}x, {:.1} GFLOP/s)",
            chol_seq_ms,
            exec.lanes(),
            chol_par_ms,
            chol_seq_ms / chol_par_ms,
            chol_gflops
        );
        println!(
            "    tile_qr:       1T {:7.2} ms -> {}T {:7.2} ms  ({:.2}x, {:.1} GFLOP/s)",
            qr_seq_ms,
            exec.lanes(),
            qr_par_ms,
            qr_seq_ms / qr_par_ms,
            qr_gflops
        );
        println!(
            "    tile_calu:     1T {:7.2} ms -> {}T {:7.2} ms  ({:.2}x, {:.1} GFLOP/s)",
            calu_seq_ms,
            exec.lanes(),
            calu_par_ms,
            calu_seq_ms / calu_par_ms,
            calu_gflops
        );
    }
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
    bench_gm22(exec);
    bench_gm24(exec);
}
