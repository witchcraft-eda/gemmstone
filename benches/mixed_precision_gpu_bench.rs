//! Production Mixed-Precision (`FP32 -> FP64`), Metal Unified-Memory AMG/SpMV, and
//! Batched Taped Sparse LU Benchmark Suite:
//!   cargo bench -p gemmstone --bench mixed_precision_gpu_bench --features metal
//!
//! Benchmarks production gemmstone engines (zero hand-rolled shaders or duplicate math):
//!   1. `MixedLu` (`FP32 -> FP64` Ruiz-equilibrated IR + GMRES-IR) vs `FP64` `Lu` (`f64` & `Complex<f64>`).
//!   2. `MetalCsrMatrix` (`MetalCoreKernels`) Unified-Memory SpMV vs CPU `spmv`.
//!   3. `MetalSpdSolver` (Unified-Memory Metal AMG + FP64 MixedPcg) vs CPU `SpdSolver`.
//!   4. `BatchRefactorTape` (CPU 8-wide SoA SIMD via `WorkScheduler`) vs `BatchedTapedLu`
//!      (Metal GPU `Fp32` & `DoubleSingle` ~48-bit).
#![forbid(unsafe_code)]

use cauldrun_metal::MetalContext;
use cauldrun_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
use gemmstone::dense::{Lu, LuOptions, Mat, MixedLu, MixedLuOptions, componentwise_backward_error};
use gemmstone::execution::AccelPolicy;
use gemmstone::metal::{BatchedTapedLu, BatchedTapedPrecision, MetalCsrMatrix, MetalSpdSolver};
use gemmstone::sparse::{
    BatchRefactorTape, CompressedMat, Coo, DEFAULT_TAPE_MIN_PIVOT, SpdMethod, SpdSolver,
    SpdSolverOptions, equilibrate_spd_fp32, spmv,
};
use gemmstone::{
    Accum, Complex64, ConjTrans, Executor, MemBuffer, MemStack, VectorView, VectorViewMut,
};
use std::hint::black_box;
use std::time::Instant;

fn median_ms(mut samples: Vec<f64>) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn build_skewed_real_matrix(n: usize) -> (Mat<f64>, Vec<f64>) {
    let mut a = Mat::<f64>::zeros(n, n);
    let r_scale: Vec<f64> = (0..n)
        .map(|i| 10.0_f64.powf(-8.0 + 10.0 * ((i % 13) as f64 / 12.0)))
        .collect();
    let c_scale: Vec<f64> = (0..n)
        .map(|i| 10.0_f64.powf(-3.0 + 5.0 * ((i % 7) as f64 / 6.0)))
        .collect();

    let mut x_true = vec![0.0_f64; n];
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let sgn = if ((i.wrapping_mul(31) ^ j.wrapping_mul(17)) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            let v = sgn * 0.25 / (1.0 + i.abs_diff(j) as f64 * 0.5);
            row_sum += v.abs();
            a[(i, j)] = r_scale[i] * v * c_scale[j];
        }
        let diag = (row_sum + 2.0) * if (i & 3) == 0 { -1.0 } else { 1.0 };
        a[(i, i)] = r_scale[i] * diag * c_scale[i];
        x_true[i] = 0.5 + ((i % 19) as f64 - 9.0) * 0.07;
    }
    let mut b = vec![0.0_f64; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            acc += a[(i, j)] * x_true[j];
        }
        b[i] = acc;
    }
    (a, b)
}

fn build_skewed_complex_matrix(n: usize) -> (Mat<Complex64>, Vec<Complex64>) {
    let mut a = Mat::<Complex64>::zeros(n, n);
    let r_scale: Vec<f64> = (0..n)
        .map(|i| 10.0_f64.powf(-6.0 + 8.0 * ((i % 11) as f64 / 10.0)))
        .collect();
    let c_scale: Vec<f64> = (0..n)
        .map(|i| 10.0_f64.powf(-2.0 + 4.0 * ((i % 7) as f64 / 6.0)))
        .collect();

    let mut x_true = vec![Complex64::new(0.0, 0.0); n];
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let sgn = if ((i.wrapping_mul(19) ^ j.wrapping_mul(13)) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            let re = sgn * 0.2 / (1.0 + i.abs_diff(j) as f64 * 0.5);
            let im = -sgn * 0.15 / (1.0 + i.abs_diff(j) as f64 * 0.75);
            row_sum += (re * re + im * im).sqrt();
            a[(i, j)] = Complex64::new(re * r_scale[i] * c_scale[j], im * r_scale[i] * c_scale[j]);
        }
        let diag_r = (row_sum + 2.5) * if (i & 1) == 0 { 1.0 } else { -1.0 };
        let diag_i = 0.75 * if (i & 2) == 0 { 1.0 } else { -1.0 };
        a[(i, i)] = Complex64::new(
            diag_r * r_scale[i] * c_scale[i],
            diag_i * r_scale[i] * c_scale[i],
        );
        x_true[i] = Complex64::new(0.5 + (i % 7) as f64 * 0.1, -0.3 + (i % 5) as f64 * 0.15);
    }
    let mut b = vec![Complex64::new(0.0, 0.0); n];
    for i in 0..n {
        let mut acc = Complex64::new(0.0, 0.0);
        for j in 0..n {
            acc += a[(i, j)] * x_true[j];
        }
        b[i] = acc;
    }
    (a, b)
}

fn build_2d_skewed_spd_grid(nx: usize, ny: usize) -> (CompressedMat<f64, u32>, Vec<f64>) {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 5);
    let mut rhs = vec![0.0_f64; n];
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = 1e-10;
            if x % 16 == 0 && y % 16 == 0 {
                diag += 1e2;
                rhs[u] += 1e2;
            } else {
                rhs[u] -= 1e-4 * (1.0 + 0.5 * ((x * 7 + y * 13) % 11) as f64 / 10.0);
            }
            if x + 1 < nx {
                let g = if y % 4 == 0 { 25.0 } else { 2.5 };
                diag += g;
                coo.push(u, u + 1, -g);
                coo.push(u + 1, u, -g);
            }
            if x > 0 {
                diag += if y % 4 == 0 { 25.0 } else { 2.5 };
            }
            if y + 1 < ny {
                let g = if x % 4 == 0 { 20.0 } else { 1.8 };
                diag += g;
                coo.push(u, u + nx, -g);
                coo.push(u + nx, u, -g);
            }
            if y > 0 {
                diag += if x % 4 == 0 { 20.0 } else { 1.8 };
            }
            coo.push(u, u, diag);
        }
    }
    (coo.compile_csr().expect("compile 2D CSR").0, rhs)
}

fn build_batch_sparse_system(n: usize, pert: f64) -> CompressedMat<f64, u32> {
    let mut coo = Coo::<f64, u32>::new(n, n);
    for i in 0..n {
        coo.push(i, i, 4.5 + 0.1 * i as f64 + pert * (1.0 + 0.2 * i as f64));
        if i + 1 < n {
            coo.push(i, i + 1, -1.1 + 0.04 * pert);
            coo.push(i + 1, i, -0.8 - 0.02 * pert);
        }
    }
    if n >= 8 {
        coo.push(0, n - 1, 0.35);
        coo.push(n - 1, 0, -0.45);
        coo.push(1, n - 2, -0.25 + 0.03 * pert);
    }
    coo.compile_csc().expect("compile batch CSC").0
}

fn bench_mixed_lu(exec: Executor<'_>) {
    println!("=== 1. Production MixedLu (FP32->FP64 IR/GMRES-IR) vs Full FP64 Lu ===");
    let mixed_opts = MixedLuOptions {
        force_mixed: true,
        ..MixedLuOptions::default()
    };

    println!("  [f64]");
    for &n in &[64usize, 128, 256, 512] {
        let (a, b) = build_skewed_real_matrix(n);
        let reps = if n <= 128 {
            7
        } else if n <= 256 {
            5
        } else {
            3
        };
        let mut x64 = vec![0.0_f64; n];
        let mut xm = vec![0.0_f64; n];
        let mut buf64 = MemBuffer::new(
            Lu::<f64>::factor_scratch_req(n, exec).or(Lu::<f64>::solve_scratch_req_for(n, 1, exec)),
        );
        let mut bufm = MemBuffer::new(MixedLu::<f64>::scratch_req_with_options(
            n, mixed_opts, exec,
        ));

        let mut s64 = Vec::with_capacity(reps);
        let mut sm = Vec::with_capacity(reps);
        let mut last_rep = None;
        for rep in 0..=reps {
            let t0 = Instant::now();
            let lu = Lu::factor_with_scratch(
                a.view(),
                LuOptions::default(),
                exec,
                MemStack::new(&mut buf64),
            )
            .expect("fp64 lu");
            x64.copy_from_slice(&b);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x64),
                ConjTrans::NoTrans,
                exec,
                MemStack::new(&mut buf64),
            )
            .expect("fp64 solve");
            let d64 = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let report = MixedLu::solve_equilibrated_with_options(
                a.view(),
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut xm),
                mixed_opts,
                exec,
                MemStack::new(&mut bufm),
            )
            .expect("mixed lu");
            let dm = t1.elapsed().as_secs_f64() * 1e3;

            if rep > 0 {
                s64.push(d64);
                sm.push(dm);
                last_rep = Some(report);
            }
            let _ = black_box(x64[0] + xm[0]);
        }
        let berr64 = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x64),
        )
        .expect("berr64");
        let rep = last_rep.expect("report");
        let m64 = median_ms(s64);
        let mm = median_ms(sm);
        println!(
            "    N={n:3}: FP64={m64:6.2}ms (berr={berr64:.1e}) | Mixed={mm:6.2}ms ({:?}, ir={}, fgmres={}, berr={:.1e}) | speedup={:.2}x",
            rep.mode,
            rep.ir_iterations,
            rep.fgmres_iterations,
            rep.backward_error,
            m64 / mm.max(1e-6),
        );
    }

    println!("  [Complex<f64>]");
    for &n in &[64usize, 128, 256] {
        let (a, b) = build_skewed_complex_matrix(n);
        let reps = if n <= 128 { 5 } else { 3 };
        let mut x64 = vec![Complex64::new(0.0, 0.0); n];
        let mut xm = vec![Complex64::new(0.0, 0.0); n];
        let mut buf64 = MemBuffer::new(
            Lu::<Complex64>::factor_scratch_req(n, exec)
                .or(Lu::<Complex64>::solve_scratch_req_for(n, 1, exec)),
        );
        let mut bufm = MemBuffer::new(MixedLu::<Complex64>::scratch_req_with_options(
            n, mixed_opts, exec,
        ));

        let mut s64 = Vec::with_capacity(reps);
        let mut sm = Vec::with_capacity(reps);
        let mut last_rep = None;
        for rep in 0..=reps {
            let t0 = Instant::now();
            let lu = Lu::factor_with_scratch(
                a.view(),
                LuOptions::default(),
                exec,
                MemStack::new(&mut buf64),
            )
            .expect("c64 lu");
            x64.copy_from_slice(&b);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x64),
                ConjTrans::NoTrans,
                exec,
                MemStack::new(&mut buf64),
            )
            .expect("c64 solve");
            let d64 = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let report = MixedLu::solve_equilibrated_with_options(
                a.view(),
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut xm),
                mixed_opts,
                exec,
                MemStack::new(&mut bufm),
            )
            .expect("mixed c64 lu");
            let dm = t1.elapsed().as_secs_f64() * 1e3;

            if rep > 0 {
                s64.push(d64);
                sm.push(dm);
                last_rep = Some(report);
            }
            let _ = black_box(x64[0] + xm[0]);
        }
        let rep = last_rep.expect("report");
        let m64 = median_ms(s64);
        let mm = median_ms(sm);
        println!(
            "    N={n:3}: FP64={m64:6.2}ms | Mixed={mm:6.2}ms ({:?}, ir={}, fgmres={}, berr={:.1e}) | speedup={:.2}x",
            rep.mode,
            rep.ir_iterations,
            rep.fgmres_iterations,
            rep.backward_error,
            m64 / mm.max(1e-6),
        );
    }
}

fn bench_metal_spmv_and_amg(exec: Executor<'_>) {
    println!("\n=== 2. Metal Unified-Memory SpMV & MetalSpdSolver (AMG + MixedPcg) vs CPU ===");
    let has_metal = MetalContext::is_available();
    println!("  Metal available: {has_metal}");

    for &(nx, ny) in &[(64usize, 64usize), (128, 128)] {
        let (mat, rhs) = build_2d_skewed_spd_grid(nx, ny);
        let n = mat.nrows();
        let (csr32, _inv_sqrt) = equilibrate_spd_fp32(mat.as_view()).expect("equilibrate");
        let x32 = vec![1.0_f32; n];
        let mut y32 = vec![0.0_f32; n];

        let t0 = Instant::now();
        for _ in 0..20 {
            spmv(
                csr32.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x32),
                VectorViewMut::from_slice(&mut y32),
                Accum::Replace,
                1.0,
            )
            .expect("cpu spmv");
            black_box(y32[0]);
        }
        let cpu_spmv_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

        let gpu_spmv_str = if let (Some(ctx), Ok(mcsr)) = (
            MetalContext::global(),
            MetalCsrMatrix::from_csr(csr32.as_view()),
        ) {
            let x_buf = ctx.upload_shared(&x32).expect("upload x");
            let mut y_buf = ctx.alloc_shared::<f32>(n).expect("alloc y");
            mcsr.spmv_buffers(&x_buf, &mut y_buf, 1.0, 0.0)
                .expect("warmup gpu spmv");
            let tg = Instant::now();
            for _ in 0..20 {
                mcsr.spmv_buffers(&x_buf, &mut y_buf, 1.0, 0.0)
                    .expect("gpu spmv");
            }
            let us = tg.elapsed().as_secs_f64() * 1e6 / 20.0;
            black_box(y_buf.as_slice::<f32>(n)[0]);
            format!("{us:7.1} us ({:.2}x)", cpu_spmv_us / us.max(1e-6))
        } else {
            "unavailable (CPU fallback)".to_string()
        };

        // Production SpdSolver (CPU AMG) vs MetalSpdSolver (GPU AMG)
        let spd_opts = SpdSolverOptions::default()
            .with_method(SpdMethod::MixedPcgAmg)
            .with_rtol(1e-10)
            .with_max_iterations(200);
        let mut cpu_solver = SpdSolver::prepare(mat.as_view(), spd_opts).expect("cpu spd");
        let mut x_cpu = vec![0.0_f64; n];
        let tc = Instant::now();
        let rep_cpu = cpu_solver
            .solve_with_executor(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut x_cpu),
                exec,
            )
            .expect("cpu spd solve");
        let cpu_ms = tc.elapsed().as_secs_f64() * 1e3;

        let mut metal_solver =
            MetalSpdSolver::prepare_with_metal_cutoff(mat.as_view(), spd_opts, 1024)
                .expect("metal spd");
        let mut x_gpu = vec![0.0_f64; n];
        let tg = Instant::now();
        let rep_gpu = metal_solver
            .solve_with_executor(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut x_gpu),
                exec,
            )
            .expect("metal spd solve");
        let gpu_ms = tg.elapsed().as_secs_f64() * 1e3;

        println!("  Grid {nx}x{ny} (n={n}): SpMV CPU={cpu_spmv_us:6.1}us | Metal={gpu_spmv_str}");
        println!(
            "    AMG-PCG: CPU={cpu_ms:6.2}ms (iters={}) | MetalSpdSolver={gpu_ms:6.2}ms (used_metal={}, gpu_levels={}, iters={})",
            rep_cpu.iterations(),
            metal_solver.used_metal(),
            metal_solver.num_gpu_levels(),
            rep_gpu.iterations(),
        );
    }
}

fn bench_batched_taped_lu() {
    println!(
        "\n=== 3. Production BatchRefactorTape (CPU 8-wide SoA) vs BatchedTapedLu (Metal FP32 / DS) ==="
    );
    let n = 32usize;
    let nominal = build_batch_sparse_system(n, 0.0);
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view()).expect("compile tape");
    let pattern_slots = tape
        .map_pattern_slots(nominal.pattern())
        .expect("map pattern slots");
    let gpu_lu = BatchedTapedLu::new(tape.clone());
    println!(
        "  n={n}, tape_slots={}, metal_active={}",
        tape.num_slots(),
        gpu_lu.is_using_metal()
    );

    for &batch_size in &[64usize, 256, 1024] {
        let stride = batch_size;
        let mut base_slots = vec![0.0_f64; tape.num_slots() * stride];
        let mut base_rhs = vec![0.0_f64; n * stride];
        let mut mats = Vec::with_capacity(batch_size);
        for lane in 0..batch_size {
            let pert = 0.01 * ((lane % 31) as f64 - 15.0) / 15.0;
            mats.push(build_batch_sparse_system(n, pert));
            for r in 0..n {
                base_rhs[r * stride + lane] = 1.0 + 0.05 * ((r + lane) % 7) as f64;
            }
        }
        let val_refs: Vec<&[f64]> = mats.iter().map(|m| m.values()).collect();
        tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut base_slots, stride)
            .expect("scatter");

        let mut ok_lanes = vec![false; batch_size];

        // CPU 8-wide SoA SIMD path
        let mut slots_cpu = base_slots.clone();
        let mut rhs_cpu = base_rhs.clone();
        let t_cpu = Instant::now();
        tape.factor_and_solve_pivoted_soa(
            &mut slots_cpu,
            &mut rhs_cpu,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_lanes,
        )
        .expect("cpu tape");
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

        // Metal FP32 path (or transparent CPU fallback)
        let mut slots_f32 = base_slots.clone();
        let mut rhs_f32 = base_rhs.clone();
        let t_f32 = Instant::now();
        let rep_f32 = gpu_lu
            .factor_and_solve_pivoted_f64(
                &mut slots_f32,
                &mut rhs_f32,
                batch_size,
                stride,
                BatchedTapedPrecision::Fp32,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_lanes,
            )
            .expect("metal f32 tape");
        let f32_ms = t_f32.elapsed().as_secs_f64() * 1e3;

        // Metal Double-Single (~48-bit) path
        let mut slots_ds = base_slots.clone();
        let mut rhs_ds = base_rhs.clone();
        let t_ds = Instant::now();
        let rep_ds = gpu_lu
            .factor_and_solve_pivoted_f64(
                &mut slots_ds,
                &mut rhs_ds,
                batch_size,
                stride,
                BatchedTapedPrecision::DoubleSingle,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_lanes,
            )
            .expect("metal ds tape");
        let ds_ms = t_ds.elapsed().as_secs_f64() * 1e3;

        black_box(rhs_cpu[0] + rhs_f32[0] + rhs_ds[0]);
        println!(
            "  B={batch_size:4}: CPU_SoA={cpu_ms:6.2}ms | Metal_FP32={f32_ms:6.2}ms (gpu={}, ok={}) | Metal_DS={ds_ms:6.2}ms (gpu={}, ok={})",
            rep_f32.used_metal, rep_f32.stable_lanes, rep_ds.used_metal, rep_ds.stable_lanes
        );
    }
}

fn main() {
    let topo = HardwareTopology::detect();
    let sched_policy = SchedulerPolicy::default_for_host();
    let accel_policy = AccelPolicy::default_for_host();
    let sched = WorkScheduler::with_policy(sched_policy.clone());

    println!("=== Gemmstone Mixed-Precision & Metal GPU Benchmark Suite ===");
    println!(
        "Host: {} (fast_cores={}, sme_f64={})",
        topo.cpu_brand,
        topo.fast_cores,
        topo.supports_sme_f64()
    );
    println!("SchedulerPolicy: {}", sched_policy.summary_line());
    println!("AccelPolicy:     {accel_policy}");
    println!();

    bench_mixed_lu(sched.fast_executor());
    bench_metal_spmv_and_amg(sched.fast_executor());
    bench_batched_taped_lu();
}
