//! Production Scheduler, SME2 Governor, and Hardware Arbiter Benchmark Suite:
//!   cargo bench -p gemmstone --bench scheduler_sme2_bench
//!
//! Benchmarks production `gemmstone::execution` (`WorkScheduler`, `Sme2Governor`,
//! `HardwareArbiter`) together with `gemm_with_options` and `SparseLuWorkspace`:
//!   1. Independent-matrix SME2 vs NEON vs Auto GEMM throughput across 1..=`fast_lanes`
//!      concurrent `WorkScheduler` lanes (`f64` and `Complex<f64>`).
//!   2. Single-matrix parallel GEMM (`WorkScheduler::fast_executor` vs `Executor::Seq`).
//!   3. `WorkScheduler` interactive vs batch dispatch latency (`us/dispatch`) with and without
//!      an active `HardwareArbiter` interactive lease.
//!   4. Parallel sparse LU refactor + solve sweep via `WorkScheduler::par_try_map_lanes_or_serial`
//!      and `SparseLuWorkspace`.
#![forbid(unsafe_code)]

use gemmstone::execution::{
    DispatchOptions, HardwareTopology, JobPriority, SchedulerPolicy, WorkScheduler,
};
use gemmstone::kernels::{
    Accum, GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options,
};
use gemmstone::sparse::{CompressedMat, Coo, LuOptions, Ordering, SparseLuWorkspace, SymbolicLu};
use gemmstone::{
    Complex64, ConjTrans, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, SolveWorkspace,
    VectorViewMut,
};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn percentile_us(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_us.len() - 1) as f64 * p).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)]
}

fn build_staged_sparse_matrix(stages: usize, w: usize, h: usize) -> CompressedMat<f64, u32> {
    let per = w * h;
    let stage_sz = per + 1;
    let singletons = stages * 4;
    let n = stages * stage_sz + singletons;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for s in 0..stages {
        let base = s * stage_sz;
        for r in 0..h {
            for c in 0..w {
                let u = base + r * w + c;
                coo.push(u, u, 0.05 + ((u * 7) % 11) as f64 * 0.01);
                if c + 1 < w {
                    let v = u + 1;
                    coo.push(u, u, 1.0);
                    coo.push(v, v, 1.0);
                    coo.push(u, v, -1.0);
                    coo.push(v, u, -1.0);
                }
                if r + 1 < h {
                    let v = u + w;
                    coo.push(u, u, 0.8);
                    coo.push(v, v, 0.8);
                    coo.push(u, v, -0.8);
                    coo.push(v, u, -0.8);
                    coo.push(v, u, 0.25);
                }
            }
        }
        let br = base + per;
        coo.push(base, br, 1.0);
        coo.push(br, base, 1.0);
        if s > 0 {
            coo.push(base + 1, (s - 1) * stage_sz + (per - 1), -0.35);
        }
    }
    let sbase = stages * stage_sz;
    for k in 0..singletons {
        let idx = sbase + k;
        coo.push(idx, idx, 2.5);
        coo.push((k % stages) * stage_sz + (k % per), idx, -0.1);
    }
    coo.compile_csc().expect("compile staged CSC").0
}

fn bench_concurrent_gemm_f64(
    sched: &WorkScheduler,
    lanes: usize,
    n: usize,
    policy: GemmBackendPolicy,
    iters: usize,
) -> f64 {
    let a = vec![0.5_f64; n * n];
    let b = vec![0.25_f64; n * n];
    let av = MatrixView::from_row_major(&a, n, n).expect("a view");
    let bv = MatrixView::from_row_major(&b, n, n).expect("b view");
    let req = gemm_scratch_req::<f64>(n, n, n, Executor::Seq);
    let opts = GemmDispatchOptions {
        backend: policy,
        min_parallel_flops: None,
        max_parallel_lanes: Some(1),
    };
    let dispatch = DispatchOptions::interactive().with_max_lanes(lanes);

    // Warmup
    let _ = sched.par_try_map_lanes_or_serial(
        lanes,
        dispatch.clone(),
        || Ok::<(Vec<f64>, MemBuffer), ()>((vec![0.0_f64; n * n], MemBuffer::new(req))),
        || (),
        |_, (c, buf), _| {
            gemm_with_options(
                av,
                bv,
                MatrixViewMut::from_row_major(c, n, n).expect("c view"),
                Accum::Replace,
                1.0,
                Executor::Seq,
                opts,
                MemStack::new(buf),
            )
            .expect("gemm");
            Ok(black_box(c[0]))
        },
    );

    let t0 = Instant::now();
    let total_tasks = lanes * iters;
    let out = sched
        .par_try_map_lanes_or_serial(
            total_tasks,
            dispatch,
            || Ok::<(Vec<f64>, MemBuffer), ()>((vec![0.0_f64; n * n], MemBuffer::new(req))),
            || (),
            |_, (c, buf), _| {
                let _permit = if policy == GemmBackendPolicy::Auto {
                    sched
                        .sme2_governor()
                        .try_acquire_for(JobPriority::Interactive)
                } else {
                    None
                };
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(c, n, n).expect("c view"),
                    Accum::Replace,
                    1.0,
                    Executor::Seq,
                    opts,
                    MemStack::new(buf),
                )
                .expect("gemm");
                Ok(black_box(c[0]))
            },
        )
        .expect("concurrent f64 gemm");
    black_box(out);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let flops = 2.0 * (n as f64).powi(3) * (total_tasks as f64);
    flops / (elapsed_s * 1e9)
}

fn bench_concurrent_gemm_c64(
    sched: &WorkScheduler,
    lanes: usize,
    n: usize,
    policy: GemmBackendPolicy,
    iters: usize,
) -> f64 {
    let a = vec![Complex64::new(0.5, -0.25); n * n];
    let b = vec![Complex64::new(0.25, 0.125); n * n];
    let av = MatrixView::from_row_major(&a, n, n).expect("a view");
    let bv = MatrixView::from_row_major(&b, n, n).expect("b view");
    let req = gemm_scratch_req::<Complex64>(n, n, n, Executor::Seq);
    let opts = GemmDispatchOptions {
        backend: policy,
        min_parallel_flops: None,
        max_parallel_lanes: Some(1),
    };
    let dispatch = DispatchOptions::interactive().with_max_lanes(lanes);

    let t0 = Instant::now();
    let total_tasks = lanes * iters;
    let out = sched
        .par_try_map_lanes_or_serial(
            total_tasks,
            dispatch,
            || {
                Ok::<(Vec<Complex64>, MemBuffer), ()>((
                    vec![Complex64::new(0.0, 0.0); n * n],
                    MemBuffer::new(req),
                ))
            },
            || (),
            |_, (c, buf), _| {
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(c, n, n).expect("c view"),
                    Accum::Replace,
                    Complex64::new(1.0, 0.0),
                    Executor::Seq,
                    opts,
                    MemStack::new(buf),
                )
                .expect("cgemm");
                Ok(black_box(c[0]))
            },
        )
        .expect("concurrent c64 gemm");
    black_box(out);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let flops = 8.0 * (n as f64).powi(3) * (total_tasks as f64);
    flops / (elapsed_s * 1e9)
}

fn bench_single_matrix_parallel_gemm(sched: &WorkScheduler) {
    println!("\n=== 2. Single-Matrix Parallel GEMM (WorkScheduler::fast_executor vs Seq) ===");
    let par = sched.fast_executor();
    for &n in &[64usize, 128, 256, 512] {
        let a = vec![0.5_f64; n * n];
        let b = vec![0.25_f64; n * n];
        let mut c = vec![0.0_f64; n * n];
        let av = MatrixView::from_row_major(&a, n, n).expect("a");
        let bv = MatrixView::from_row_major(&b, n, n).expect("b");
        let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, par));
        let reps = if n <= 128 {
            40
        } else if n <= 256 {
            12
        } else {
            4
        };
        let seq_opts = GemmDispatchOptions::default();
        let par_opts = GemmDispatchOptions {
            backend: GemmBackendPolicy::Auto,
            min_parallel_flops: Some(65_536),
            max_parallel_lanes: None,
        };

        let t_seq = {
            let t0 = Instant::now();
            for _ in 0..reps {
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, n, n).expect("c"),
                    Accum::Replace,
                    1.0,
                    Executor::Seq,
                    seq_opts,
                    MemStack::new(&mut buf),
                )
                .expect("seq gemm");
                black_box(c[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / reps as f64
        };

        let t_par = {
            let t0 = Instant::now();
            for _ in 0..reps {
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, n, n).expect("c"),
                    Accum::Replace,
                    1.0,
                    par,
                    par_opts,
                    MemStack::new(&mut buf),
                )
                .expect("par gemm");
                black_box(c[0]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / reps as f64
        };

        let flops = 2.0 * (n as f64).powi(3);
        println!(
            "  N={n:3}: Seq={:7.1} us ({:5.1} GF/s) | Par({} lanes)={:7.1} us ({:5.1} GF/s) | speedup={:.2}x",
            t_seq,
            flops / (t_seq * 1e3),
            par.lanes(),
            t_par,
            flops / (t_par * 1e3),
            t_seq / t_par.max(1e-6),
        );
    }
}

fn bench_dispatch_latency_and_arbiter(sched: &WorkScheduler) {
    println!("\n=== 3. WorkScheduler Dispatch Latency & HardwareArbiter Interactive Lease ===");
    let n = 64usize;
    let mut data = vec![0usize; n];
    for (label, opts, hold_lease) in [
        (
            "Interactive (no lease)",
            DispatchOptions::interactive(),
            false,
        ),
        ("Batch (no lease)", DispatchOptions::batch(100), false),
        (
            "Batch (interactive lease active)",
            DispatchOptions::batch(100),
            true,
        ),
    ] {
        let _guard = hold_lease.then(|| {
            sched
                .arbiter()
                .acquire_interactive_lease("bench-ui", Duration::from_secs(5))
        });
        let mut samples = Vec::with_capacity(200);
        for iter in 0..200usize {
            let t0 = Instant::now();
            sched
                .par_chunks_mut(&mut data, 8, opts.clone(), |base, chunk, _| {
                    for (k, v) in chunk.iter_mut().enumerate() {
                        *v = base + k + iter;
                    }
                })
                .expect("par_chunks_mut");
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        black_box(&data);
        samples.sort_by(|a, b| a.total_cmp(b));
        println!(
            "  {label:<34}: p50={:5.2} us | p99={:5.2} us | mode={:?}",
            percentile_us(&samples, 0.50),
            percentile_us(&samples, 0.99),
            sched.arbiter().mode(),
        );
    }
}

fn bench_sparse_lu_sweep(sched: &WorkScheduler) {
    println!(
        "\n=== 4. Parallel SparseLuWorkspace Refactor+Solve Sweep (par_try_map_lanes_or_serial) ==="
    );
    let mat = build_staged_sparse_matrix(8, 10, 10); // ~840 nodes
    let n = mat.nrows();
    let lu_opts = LuOptions::new(Ordering::Amd, true);
    let mut abuf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(n, Executor::Seq));
    let sym = SymbolicLu::analyze(
        mat.pattern(),
        lu_opts.symbolic,
        Executor::Seq,
        MemStack::new(&mut abuf),
    )
    .expect("symbolic lu");
    let solve_req = sym
        .factor_scratch_req::<f64>(Executor::Seq)
        .or(sym.refactor_scratch_req::<f64>(Executor::Seq))
        .or(sym.solve_scratch_req::<f64>(1, Executor::Seq));
    let n_sweeps = 64usize;

    let mut base_ms = 0.0_f64;
    let fast = sched.policy().fast_lanes.max(1);
    for &lanes in &[1usize, 2.min(fast), 4.min(fast), fast] {
        let dispatch = DispatchOptions::interactive().with_max_lanes(lanes);
        let t0 = Instant::now();
        let checksums = sched
            .par_try_map_lanes_or_serial(
                n_sweeps,
                dispatch,
                || {
                    let ws =
                        SparseLuWorkspace::<f64, u32>::from_symbolic(sym.clone(), lu_opts.numeric)
                            .expect("sparse lu workspace");
                    let ctx = SolveWorkspace::prepared(Executor::Seq, solve_req).expect("ctx");
                    let work_mat = mat.clone();
                    let rhs = vec![1.0_f64; n];
                    Ok::<_, ()>((ws, ctx, work_mat, rhs))
                },
                || (),
                |sweep_idx, (ws, ctx, work_mat, rhs), _| {
                    let scale = 1.0 + 1e-3 * ((sweep_idx % 17) as f64 - 8.0);
                    for (dst, &src) in work_mat.values_mut().iter_mut().zip(mat.values()) {
                        *dst = src * scale;
                    }
                    let lu = ws.factor(work_mat.as_view(), &mut *ctx).expect("factor");
                    rhs.fill(1.0);
                    ctx.solve_vec_in_place(lu, VectorViewMut::from_slice(rhs), ConjTrans::NoTrans)
                        .expect("solve");
                    Ok(rhs[0])
                },
            )
            .expect("sparse lu sweep");
        black_box(&checksums);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if lanes == 1 {
            base_ms = ms;
        }
        println!(
            "  n={n} nnz={} sweeps={n_sweeps} lanes={lanes:2}: {:6.2} ms ({:5.2} us/solve, speedup={:.2}x)",
            mat.nnz(),
            ms,
            ms * 1e3 / n_sweeps as f64,
            base_ms / ms.max(1e-6),
        );
    }
}

fn main() {
    let topo = HardwareTopology::detect();
    let policy = SchedulerPolicy::default_for_host();
    let sched = WorkScheduler::with_policy(policy.clone());
    println!("=== Gemmstone Production Scheduler & SME2 Benchmark Suite ===");
    println!(
        "Host: {} (total_cpus={}, fast_cores={}, super_cores={}, sme_f64={})",
        topo.cpu_brand,
        topo.total_cpus,
        topo.fast_cores,
        topo.super_cores,
        topo.supports_sme_f64()
    );
    println!("Policy: {}", policy.summary_line());

    println!(
        "\n=== 1. Concurrent Independent-Matrix GEMM Throughput (WorkScheduler + Sme2Governor) ==="
    );
    let fast = policy.fast_lanes.max(1);
    let mut lane_sweep: Vec<usize> = vec![1, 2, 4, fast]
        .into_iter()
        .filter(|&l| l <= fast)
        .collect();
    lane_sweep.sort_unstable();
    lane_sweep.dedup();

    for &n in &[64usize, 128, 256] {
        let iters = if n <= 64 {
            24
        } else if n <= 128 {
            10
        } else {
            4
        };
        println!("  -- f64 N={n} --");
        for &lanes in &lane_sweep {
            let sme =
                bench_concurrent_gemm_f64(&sched, lanes, n, GemmBackendPolicy::ForceSme2, iters);
            let neon = bench_concurrent_gemm_f64(
                &sched,
                lanes,
                n,
                GemmBackendPolicy::ForcePortableNeon,
                iters,
            );
            let auto = bench_concurrent_gemm_f64(&sched, lanes, n, GemmBackendPolicy::Auto, iters);
            println!(
                "    lanes={lanes:2}: SME2={sme:6.1} GF/s | NEON={neon:6.1} GF/s | Auto(governed)={auto:6.1} GF/s"
            );
        }
    }

    for &n in &[64usize, 128] {
        let iters = if n <= 64 { 12 } else { 4 };
        println!("  -- Complex<f64> N={n} --");
        for &lanes in &lane_sweep {
            let sme =
                bench_concurrent_gemm_c64(&sched, lanes, n, GemmBackendPolicy::ForceSme2, iters);
            let neon = bench_concurrent_gemm_c64(
                &sched,
                lanes,
                n,
                GemmBackendPolicy::ForcePortableNeon,
                iters,
            );
            println!("    lanes={lanes:2}: SME2={sme:6.1} GF/s | NEON={neon:6.1} GF/s");
        }
    }

    bench_single_matrix_parallel_gemm(&sched);
    bench_dispatch_latency_and_arbiter(&sched);
    bench_sparse_lu_sweep(&sched);
    println!("\nSme2Governor stats: {:?}", sched.sme2_governor().stats());
}
