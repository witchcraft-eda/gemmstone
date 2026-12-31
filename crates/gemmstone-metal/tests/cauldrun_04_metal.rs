//! Live Apple Silicon Metal integration tests for `cauldrun 0.4.0` primitives wired into
//! `gemmstone-metal`, verified under `MTL_DEBUG_LAYER=1`:
//! - `CR32` dual command queues (`JobPriority::Interactive` vs `JobPriority::Batch` /
//!   `MetalQueueKind`),
//! - `MetalComputeGraph::execute_repeat` (`MetalChebyshevSmootherGraph` and
//!   `MetalStaticSupernodalExecutor::factor_repeat_into_f64`),
//! - Hardware GPU timestamp & roofline telemetry (`ComputeDispatchReceipt::hardware_gpu_elapsed_ns`,
//!   `RooflineRecorder::record_gpu_receipt`).

use std::sync::{Arc, OnceLock};

use cauldrun_metal::MetalContext;
use cauldrun_scheduler::{HardwareUnit, RooflineConfig, RooflineRecorder};
use gemmstone_core::{DeviceIdentityPreconditioner, DeviceVectorSpace};
use gemmstone_krylov::{DeviceCg, IterativeOptions};
use gemmstone_matrix::Mat;
use gemmstone_metal::{
    JobPriority, MetalChebyshevSmootherGraph, MetalDsCsrMatrix, MetalDsJacobiPreconditioner,
    MetalDsVectorSpace, MetalFrontalOffload, MetalFrontalOptions, MetalFrontalPrecision,
    MetalQueueKind,
};
use gemmstone_sparse::{CompressedMat, Coo};

#[cfg(feature = "sparse")]
use gemmstone_core::{Executor, MemBuffer, MemStack};
#[cfg(feature = "sparse")]
use gemmstone_metal::{
    BatchedSparseLuOptions, MetalBatchedSparseLu, MetalStaticSupernodalExecutor,
};
#[cfg(feature = "sparse")]
use gemmstone_sparse::{
    CholeskyOptions, Ordering, SparseCholesky, StaticScheduleOptions, StaticSupernodalSchedule,
    SymbolicCholesky,
};

fn build_2d_poisson_csr_f64(grid: usize) -> (CompressedMat<f64, u32>, Vec<f64>) {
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

    let (csr, _) = coo.compile_csr().expect("2D Poisson CSR");
    let inv_diag = vec![0.25_f64; n];

    (csr, inv_diag)
}

fn cpu_chebyshev_smooth_reference(
    csr: (&[u32], &[u32], &[f32]),
    inv_diag: &[f32],
    rhs: &[f32],
    x: &mut [f32],
    omegas: (f32, f32),
    sweeps: usize,
) {
    let (row_ptr, col_idx, values) = csr;
    let (omega0, omega1) = omegas;
    let n = inv_diag.len();
    let mut tmp = vec![0.0_f32; n];

    for _ in 0..sweeps {
        for r in 0..n {
            let s = row_ptr[r] as usize;
            let e = row_ptr[r + 1] as usize;
            let mut ax = 0.0_f32;

            for k in s..e {
                ax = values[k].mul_add(x[col_idx[k] as usize], ax);
            }

            tmp[r] = x[r] + omega0 * inv_diag[r] * (rhs[r] - ax);
        }

        for r in 0..n {
            let s = row_ptr[r] as usize;
            let e = row_ptr[r + 1] as usize;
            let mut ax = 0.0_f32;

            for k in s..e {
                ax = values[k].mul_add(tmp[col_idx[k] as usize], ax);
            }

            x[r] = tmp[r] + omega1 * inv_diag[r] * (rhs[r] - ax);
        }
    }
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
fn chebyshev_smoother_graph_execute_repeat_priority_and_roofline() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    let (csr_f64, inv_diag_f64) = build_2d_poisson_csr_f64(32);
    let n = csr_f64.nrows();
    let row_ptr = csr_f64.pattern().ptrs();
    let col_idx = csr_f64.pattern().indices();
    let values: Vec<f32> = csr_f64.values().iter().map(|&v| v as f32).collect();
    let inv_diag: Vec<f32> = inv_diag_f64.iter().map(|&v| v as f32).collect();
    let omega0 = 0.52_f32;
    let omega1 = 0.78_f32;

    let rhs: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.13).sin() + 0.5 * ((i as f32) * 0.07).cos())
        .collect();
    let x0: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).cos() * 0.25).collect();

    let rec = Arc::new(RooflineRecorder::new(RooflineConfig::for_host_defaults()));
    let mut graph =
        MetalChebyshevSmootherGraph::compile(row_ptr, col_idx, &values, &inv_diag, omega0, omega1)
            .expect("compile MetalChebyshevSmootherGraph")
            .with_priority(JobPriority::Interactive)
            .with_roofline_recorder(Arc::clone(&rec));

    assert_eq!(graph.dim(), n);
    assert_eq!(graph.nnz(), values.len());
    assert_eq!(graph.queue_kind(), MetalQueueKind::Interactive);
    assert!(
        graph.uses_indirect_command_buffer(),
        "expected hardware MTLIndirectCommandBuffer for parameter-buffer smoother graph"
    );

    let sweeps = 8usize;
    let mut x_cpu = x0.clone();
    cpu_chebyshev_smooth_reference(
        (row_ptr, col_idx, &values),
        &inv_diag,
        &rhs,
        &mut x_cpu,
        (omega0, omega1),
        sweeps,
    );

    // 1. Replay on Interactive queue.
    let mut x_interactive = x0.clone();
    let r_inter = graph
        .smooth_repeat(&rhs, &mut x_interactive, sweeps)
        .expect("interactive smooth_repeat");

    let max_diff_inter = x_interactive
        .iter()
        .zip(x_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_inter < 1e-4,
        "Interactive execute_repeat smoother parity failed: max_diff={max_diff_inter:e}"
    );

    // 2. Switch to Batch queue and verify identical numerical result.
    graph.set_priority(Some(JobPriority::Batch));
    assert_eq!(graph.queue_kind(), MetalQueueKind::Batch);

    let mut x_batch = x0.clone();
    let r_batch = graph
        .smooth_repeat(&rhs, &mut x_batch, sweeps)
        .expect("batch smooth_repeat");

    assert_eq!(
        x_interactive, x_batch,
        "Interactive and Batch Metal queues should produce bit-identical results"
    );

    // 3. Verify zero-sweep fast path and roofline telemetry.
    let r_zero = graph
        .smooth_repeat(&rhs, &mut x_batch, 0)
        .expect("zero-sweep smooth_repeat");
    assert_eq!(r_zero.wall_elapsed_us, 0);

    if r_inter.gpu_end_s > r_inter.gpu_start_s {
        assert!(r_inter.hardware_gpu_elapsed_ns().is_some());
    }

    if r_batch.gpu_end_s > r_batch.gpu_start_s {
        assert!(r_batch.hardware_gpu_elapsed_ns().is_some());
    }

    let report = rec.report();
    assert_eq!(report.sample_count, 2);
    assert!(report.total_flops > 0);
    assert!(report.total_bytes_moved > 0);
    assert!(report.total_elapsed_ns > 0);
    assert!(
        report
            .samples
            .iter()
            .all(|m| m.sample.hardware_unit == HardwareUnit::Gpu
                && m.sample.kernel_name == "metal_chebyshev_smooth_icb_repeat")
    );
}

#[test]
fn device_algebra_priority_queues_and_roofline_telemetry() {
    static TEST_ROOFLINE: OnceLock<RooflineRecorder> = OnceLock::new();

    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    let rec =
        TEST_ROOFLINE.get_or_init(|| RooflineRecorder::new(RooflineConfig::for_host_defaults()));
    rec.clear();

    let (csr, inv_diag) = build_2d_poisson_csr_f64(16);
    let n = csr.nrows();
    let b_host: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() + 1.0).collect();

    let op = MetalDsCsrMatrix::from_raw_csr(
        n,
        n,
        csr.pattern().ptrs(),
        csr.pattern().indices(),
        csr.values(),
    )
    .expect("MetalDsCsrMatrix");
    let jacobi = MetalDsJacobiPreconditioner::from_inv_diag(&inv_diag).expect("Jacobi");
    let id = DeviceIdentityPreconditioner::new(n);

    let cg_opts = IterativeOptions::<f64>::default()
        .with_max_iterations(400)
        .with_rtol(1e-13);

    for (prio, expected_queue) in [
        (JobPriority::Interactive, MetalQueueKind::Interactive),
        (JobPriority::Batch, MetalQueueKind::Batch),
    ] {
        let space = MetalDsVectorSpace::new(n)
            .expect("MetalDsVectorSpace")
            .with_priority(prio)
            .with_roofline_recorder(rec);

        assert_eq!(space.priority(), Some(prio));
        assert_eq!(space.queue_kind(), expected_queue);
        assert!(space.roofline_recorder().is_some());

        let mut b_dev = space.alloc_zero().expect("b_dev");
        let mut x_cg = space.alloc_zero().expect("x_cg");
        let mut x_pcg = space.alloc_zero().expect("x_pcg");
        space.upload(&b_host, &mut b_dev).expect("upload b");

        let out_cg = DeviceCg::solve_in_place(&space, &op, &id, &b_dev, &mut x_cg, cg_opts)
            .expect("DeviceCg");
        let out_pcg = DeviceCg::solve_in_place(&space, &op, &jacobi, &b_dev, &mut x_pcg, cg_opts)
            .expect("DevicePcg");

        out_cg
            .ensure_converged()
            .expect("CG did not converge on priority queue");
        out_pcg
            .ensure_converged()
            .expect("PCG did not converge on priority queue");

        let mut x_host = vec![0.0_f64; n];
        space.download(&x_cg, &mut x_host).expect("download x_cg");
        let rel_cg = csr_rel_residual(&csr, &x_host, &b_host);
        assert!(rel_cg <= 1e-12, "CG residual {rel_cg:e} on {prio:?}");

        space.download(&x_pcg, &mut x_host).expect("download x_pcg");
        let rel_pcg = csr_rel_residual(&csr, &x_host, &b_host);
        assert!(rel_pcg <= 1e-12, "PCG residual {rel_pcg:e} on {prio:?}");
    }

    let report = rec.report();
    assert!(report.sample_count > 10);
    assert!(report.total_flops > 0);
    assert!(report.total_bytes_moved > 0);
    assert!(
        report
            .samples
            .iter()
            .all(|m| m.sample.hardware_unit == HardwareUnit::Gpu)
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_csr_spmv_dot_ds")
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_jacobi_dot_ds")
    );
}

#[test]
fn frontal_offload_priority_and_gpu_hardware_ns_roofline() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    let n = 128usize;
    let rec = Arc::new(RooflineRecorder::new(RooflineConfig::for_host_defaults()));
    let mut frontal = MetalFrontalOffload::new(
        MetalFrontalOptions::default()
            .with_min_front_dim(64)
            .with_panel_width(32)
            .with_precision(MetalFrontalPrecision::DoubleSingle)
            .with_priority(JobPriority::Interactive),
    )
    .expect("MetalFrontalOffload")
    .with_roofline_recorder(Arc::clone(&rec));

    assert!(frontal.is_using_metal());
    assert_eq!(frontal.queue_kind(), MetalQueueKind::Interactive);

    // 1. Standalone GEMM on Interactive queue.
    let a = Mat::from_fn(n, 64, |r, c| ((r * 7 + c * 3) as f64 * 0.01).sin());
    let b = Mat::from_fn(64, n, |r, c| ((r * 5 + c * 11) as f64 * 0.01).cos());
    let mut c = Mat::<f64>::zeros(n, n);

    let st_gemm = frontal
        .frontal_gemm(1.0, a.view(), b.view(), 0.0, c.view_mut())
        .expect("frontal_gemm");
    assert!(st_gemm.used_gpu);
    assert_eq!(st_gemm.gpu_dispatches, 1);

    // 2. UMA-resident blocked Cholesky on Interactive queue.
    let mut spd = Mat::from_fn(n, n, |r, c| {
        if r == c {
            (n as f64) + 5.0
        } else {
            ((r.min(c) * 13 + r.max(c) * 7) as f64 * 0.03).cos() * 0.25
        }
    });
    let st_potrf = frontal
        .potrf_lower_in_place(spd.view_mut())
        .expect("potrf_lower_in_place");
    assert!(st_potrf.used_gpu);
    assert!(st_potrf.gpu_dispatches >= 2);

    // 3. Switch to Batch queue and run UMA-resident blocked LU.
    frontal.set_priority(Some(JobPriority::Batch));
    assert_eq!(frontal.queue_kind(), MetalQueueKind::Batch);

    let mut general_mat = Mat::from_fn(n, n, |r, c| {
        let base = ((r * 17 + c * 5) as f64 * 0.02).sin() * 0.3;

        if r == c {
            base + (n as f64) * 0.5 + 4.0
        } else {
            base
        }
    });
    let mut piv = vec![0usize; n];
    let st_lu = frontal
        .lu_in_place(general_mat.view_mut(), &mut piv)
        .expect("lu_in_place");
    assert!(st_lu.used_gpu);
    assert!(st_lu.gpu_dispatches >= 1);

    let report = rec.report();
    assert!(report.sample_count >= 3);
    assert!(report.total_flops > 0);
    assert!(report.total_bytes_moved > 0);
    assert!(
        report
            .samples
            .iter()
            .all(|m| m.sample.hardware_unit == HardwareUnit::Gpu)
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_frontal_gemm")
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_frontal_potrf_panel_ds")
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_frontal_lu_schur_ds")
    );
}

#[cfg(feature = "sparse")]
fn build_3d_spd_csc(nx: usize, ny: usize, nz: usize, diag_shift: f64) -> CompressedMat<f64, u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                coo.push(u, u, diag_shift + 0.03 * ((u % 9) as f64));

                if x + 1 < nx {
                    coo.push(u, u + 1, -1.0);
                    coo.push(u + 1, u, -1.0);
                }

                if y + 1 < ny {
                    coo.push(u, u + nx, -1.0);
                    coo.push(u + nx, u, -1.0);
                }

                if z + 1 < nz {
                    coo.push(u, u + stride_z, -1.0);
                    coo.push(u + stride_z, u, -1.0);
                }
            }
        }
    }

    coo.compile_csc().expect("valid 3D SPD CSC").0
}

#[cfg(feature = "sparse")]
#[test]
fn supernodal_icb_execute_repeat_priority_and_roofline() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    let mat = build_3d_spd_csc(8, 8, 6, 7.5);
    let n = mat.nrows();
    let sym = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::MultilevelNd,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("SymbolicCholesky");

    let schedule = StaticSupernodalSchedule::plan(
        &sym,
        StaticScheduleOptions::default()
            .with_num_lanes(4)
            .with_row_tile_size(32),
    )
    .expect("StaticSupernodalSchedule");

    let rec = Arc::new(RooflineRecorder::new(RooflineConfig::for_host_defaults()));
    let mut exec =
        MetalStaticSupernodalExecutor::compile(&sym, schedule, MetalFrontalPrecision::DoubleSingle)
            .expect("compile ICB executor")
            .with_priority(JobPriority::Interactive)
            .with_roofline_recorder(Arc::clone(&rec));

    assert!(exec.is_using_metal());
    assert!(exec.uses_indirect_command_buffer());
    assert_eq!(exec.queue_kind(), MetalQueueKind::Interactive);

    let mut panels_inter = vec![0.0_f64; exec.total_panel_elems()];
    let (rep_inter, receipt_inter) = exec
        .factor_repeat_into_f64(mat.values(), 5, &mut panels_inter)
        .expect("interactive factor_repeat_into_f64");
    assert!(rep_inter.used_gpu);
    assert!(rep_inter.used_icb);

    if receipt_inter.gpu_end_s > receipt_inter.gpu_start_s {
        assert_eq!(
            rep_inter.gpu_hardware_ns,
            receipt_inter.hardware_gpu_elapsed_ns()
        );
        assert!(rep_inter.gpu_hardware_ns.is_some());
    }

    exec.set_priority(Some(JobPriority::Batch));
    assert_eq!(exec.queue_kind(), MetalQueueKind::Batch);

    let mut panels_batch = vec![0.0_f64; exec.total_panel_elems()];
    let (rep_batch, receipt_batch) = exec
        .factor_repeat_into_f64(mat.values(), 3, &mut panels_batch)
        .expect("batch factor_repeat_into_f64");
    assert!(rep_batch.used_gpu);
    assert!(rep_batch.used_icb);

    if receipt_batch.gpu_end_s > receipt_batch.gpu_start_s {
        assert_eq!(
            rep_batch.gpu_hardware_ns,
            receipt_batch.hardware_gpu_elapsed_ns()
        );
        assert!(rep_batch.gpu_hardware_ns.is_some());
    }

    assert_eq!(
        panels_inter, panels_batch,
        "Interactive and Batch ICB execute_repeat should produce bit-identical factors"
    );

    // Verify numeric solve parity against CPU SparseCholesky.
    let rhs: Vec<f64> = (0..n)
        .map(|i| ((i * 19) as f64 * 0.07).sin() + 0.3)
        .collect();
    let mut x = rhs.clone();
    let mut work = vec![0.0_f64; n];
    exec.solve_vec_with_panels_f64(&panels_batch, &mut x, &mut work)
        .expect("solve with ICB panels");

    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let ref_chol = SparseCholesky::factor(mat.as_view(), &sym, Executor::Seq, &mut fbuf)
        .expect("ref SparseCholesky");
    let rhs_mat = gemmstone_sparse::Mat::from_fn(n, 1, |r, _| rhs[r]);
    let ref_sol = ref_chol.solve(rhs_mat.view()).expect("ref solve");

    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for i in 0..n {
        let d = x[i] - ref_sol[(i, 0)];
        diff_sq += d * d;
        ref_sq += ref_sol[(i, 0)] * ref_sol[(i, 0)];
    }

    let rel = diff_sq.sqrt() / ref_sq.sqrt();
    assert!(rel < 1e-11, "ICB execute_repeat solve diff {rel:e}");

    let report = rec.report();
    assert_eq!(report.sample_count, 2);
    assert!(report.total_flops > 0);
    assert!(report.total_bytes_moved > 0);
    assert!(
        report
            .samples
            .iter()
            .all(|m| m.sample.hardware_unit == HardwareUnit::Gpu
                && m.sample.kernel_name == "metal_supernodal_icb_repeat")
    );
}

#[cfg(feature = "sparse")]
#[test]
fn batched_sparse_lu_priority_and_gpu_hardware_ns_roofline() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    let (sample, _) = build_2d_poisson_csr_f64(8);
    let n = sample.nrows();
    let nnz = sample.nnz();
    let batch = 96usize;

    let rec = Arc::new(RooflineRecorder::new(RooflineConfig::for_host_defaults()));
    let opts = BatchedSparseLuOptions::default_real()
        .with_chunk_size(32)
        .with_max_batch_size(batch)
        .with_priority(JobPriority::Batch);
    let mut engine = MetalBatchedSparseLu::prepare_real(sample.as_view(), opts)
        .expect("prepare MetalBatchedSparseLu")
        .with_roofline_recorder(Arc::clone(&rec));

    assert!(engine.is_using_gpu());
    assert_eq!(engine.queue_kind(), MetalQueueKind::Batch);

    let mut values_batch = Vec::with_capacity(batch * nnz);
    let mut rhs_batch = Vec::with_capacity(batch * n);

    for lane in 0..batch {
        let scale = 1.0 + 0.003 * (lane as f64);

        for &v in sample.values() {
            values_batch.push(v * scale);
        }

        for r in 0..n {
            rhs_batch.push(((lane * 13 + r * 7) as f64 * 0.05).sin() + 0.5);
        }
    }

    let mut x_stream = vec![0.0_f64; batch * n];
    let rep_stream = engine
        .factor_and_solve_contiguous_f64(batch, 1, &values_batch, &rhs_batch, &mut x_stream)
        .expect("stream batched sparse LU");

    assert!(rep_stream.used_gpu);
    assert_eq!(rep_stream.converged_lanes, batch);
    assert!(rep_stream.max_backward_error <= 1e-12);
    assert!(rep_stream.gpu_flights_submitted >= 3);

    // Switch to Interactive queue for two-stage VRAM factor + solve.
    engine.set_priority(Some(JobPriority::Interactive));
    assert_eq!(engine.queue_kind(), MetalQueueKind::Interactive);

    let rep_fac = engine
        .factor_vram_f64(batch, &values_batch)
        .expect("factor_vram_f64");
    assert!(rep_fac.used_gpu);
    assert_eq!(rep_fac.converged_lanes, batch);

    let mut x_vram = vec![0.0_f64; batch * n];
    let rep_sol = engine
        .solve_vram_f64(1, &rhs_batch, &mut x_vram)
        .expect("solve_vram_f64");
    assert!(rep_sol.used_gpu);
    assert_eq!(rep_sol.converged_lanes, batch);
    assert!(rep_sol.max_backward_error <= 1e-12);

    let report = rec.report();
    assert!(report.sample_count >= 5);
    assert!(report.total_flops > 0);
    assert!(report.total_bytes_moved > 0);
    assert!(
        report
            .samples
            .iter()
            .all(|m| m.sample.hardware_unit == HardwareUnit::Gpu)
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_batched_sparse_lu_f64")
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_batched_sparse_lu_factor_f64")
    );
    assert!(
        report
            .kernels
            .iter()
            .any(|k| k.kernel_name == "metal_batched_sparse_lu_solve_f64")
    );
}
