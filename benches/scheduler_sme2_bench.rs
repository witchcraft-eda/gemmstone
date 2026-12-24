//! Empirical Hardware Characterization & SME2 Contention Benchmark Suite:
//!   cargo bench -p gemmstone --bench scheduler_sme2_bench
//!
//! Measures directly on host silicon:
//!   1A. Independent-matrix SME2 vs NEON concurrency & saturation curve (threads 1..12, N=32..512)
//!       plus hybrid K-SME2 + (F-K)-NEON spillover throughput
//!   1B. Single-matrix `parallel_gemm` split crossover (`intra_gemm_min_flops*`, `max_intra_gemm_lanes*`)
//!   2.  `SME2 || Scalar/NEON` heterogeneous execution overlap (BSIM rational-exp + sparse LU refactor)
//!   3.  3-tier core scaling (`Super` vs `Super+Perf` vs `All`) under Static Chunks vs Dynamic Queue
//!       across Regime A (tight <100us), Regime B (medium 1-15ms .ac), and Regime C (skewed 45-corner PVT)
//!   4.  `std::thread::scope` spawn/join tax vs persistent worker wakeup (`us/dispatch`)

use gemmstone::execution::{
    HardwareTopology, SchedulerPolicy, ThreadPool, ThreadQos, recommended_performance_lanes,
    set_current_thread_qos,
};
use gemmstone::kernels::{
    Accum, GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options,
};
use gemmstone::sparse::{CompressedMat, Coo, LuOptions, Ordering, SparseLu, SymbolicLu};
use gemmstone::{
    Complex, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, StackReq, VectorViewMut,
};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AOrd};
use std::sync::{Arc, Barrier, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn percentile_us(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_us.len() - 1) as f64 * p).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)]
}

/// Build the same multi-stage circuit CSC matrix as `gemmstone_bench.rs` for apples-to-apples timing.
fn build_circuit_netlist(stages: usize, w: usize, h: usize) -> CompressedMat<f64, u32> {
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
    coo.compile_csc().unwrap().0
}

/// Synthetic BSIM4/BSIM-CMG compact-model transistor evaluation kernel (~150-250 ns per instance):
/// smooth log/exp/sqrt/rational surface-potential + velocity-saturation + Cgg/Cgd/Cgs charge eval.
#[inline(never)]
fn eval_synthetic_bsim(idx: usize, vgs_in: f64, vds_in: f64, vbs_in: f64) -> [f64; 6] {
    let w = 1.0e-6 * (1.0 + (idx % 7) as f64 * 0.25);
    let l = 65.0e-9 * (1.0 + (idx % 3) as f64 * 0.5);
    let vt0 = 0.38 + (idx % 11) as f64 * 0.004;
    let vth_base = vt0 + 0.14 * ((0.7 - vbs_in).max(0.05).sqrt() - 0.7_f64.sqrt());
    let n_vt = 1.32 * 0.02585;
    let dibl = 0.045 * (vds_in / (l * 1e6)).tanh();
    let vth = vth_base - dibl;
    let x = (vgs_in - vth) / (2.0 * n_vt);
    // Smooth subthreshold-to-strong-inversion log(1 + exp(x))
    let soft = if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    };
    let vgsteff = 2.0 * n_vt * soft;
    let mu_eff = 0.032 / (1.0 + 0.65 * vgsteff + 0.12 * vgsteff * vgsteff);
    let cox = 0.0185;
    let abulk = 1.0 + 0.18 / (1.0 + 1.5 * (0.7 - vbs_in).max(0.05).sqrt());
    let esat = 2.0 * 9.5e4 / mu_eff;
    let vdsat = (esat * l * (vgsteff + 2.0 * n_vt)) / (abulk * esat * l + vgsteff + 2.0 * n_vt);
    let delta = 0.015;
    let diff = vdsat - vds_in;
    let vdseff = vdsat - 0.5 * (diff + (diff * diff + 4.0 * delta * vdsat).sqrt());
    let beta = mu_eff * cox * (w / l);
    let denom = (1.0 + vdseff / (esat * l)) * (1.0 + 0.04 * beta * 120.0 * vgsteff);
    let clm = 1.0 + 0.08 * ((vds_in - vdseff).max(0.0) / (0.25 + vdsat)).ln_1p();
    let ids = beta * (vgsteff - 0.5 * abulk * vdseff) * vdseff / denom * clm;
    let gm = beta * vdseff / denom * clm * (1.0 / (1.0 + (-x).exp()));
    let gds = beta * (vgsteff - abulk * vdseff).max(1e-6) / denom * 0.08;
    let gmb = gm * 0.14 / (2.0 * (0.7 - vbs_in).max(0.05).sqrt());
    let qg =
        cox * w * l * (vgsteff - 0.5 * abulk * vdseff + 0.12 * vdseff * vdseff / (vgsteff + 0.05));
    let qd = -0.4 * qg * (1.0 - 0.25 * vdseff / (vdsat + 1e-3));
    [ids, gm, gds, gmb, qg, qd]
}

struct GemmBenchResult {
    agg_gflops: f64,
    median_us: f64,
    p99_us: f64,
}

fn run_independent_gemm_f64(
    threads: usize,
    n: usize,
    backend_for_tid: impl Fn(usize) -> GemmBackendPolicy + Sync,
    fast_cores: usize,
    min_duration: Duration,
) -> GemmBenchResult {
    let barrier = Arc::new(Barrier::new(threads));
    let done = Arc::new(AtomicBool::new(false));
    let total_ops = Arc::new(AtomicUsize::new(0));
    let start_ns = Arc::new(AtomicU64::new(0));
    let t_origin = Instant::now();

    let per_thread_lats: Vec<Vec<f64>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let bar = Arc::clone(&barrier);
            let done_ref = Arc::clone(&done);
            let ops_ref = Arc::clone(&total_ops);
            let start_ref = Arc::clone(&start_ns);
            let policy = backend_for_tid(tid);
            handles.push(s.spawn(move || {
                set_current_thread_qos(if tid < fast_cores {
                    ThreadQos::UserInitiated
                } else {
                    ThreadQos::Utility
                });
                let mut a = vec![0.0_f64; n * n];
                let mut b = vec![0.0_f64; n * n];
                let mut c = vec![0.0_f64; n * n];
                for i in 0..n * n {
                    a[i] = ((i + tid * 17) % 31) as f64 * 0.03125 - 0.5;
                    b[i] = ((i * 3 + tid * 13) % 29) as f64 * 0.03125 - 0.5;
                }
                let av = MatrixView::from_row_major(&a, n, n).unwrap();
                let bv = MatrixView::from_row_major(&b, n, n).unwrap();
                let mut scratch = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));
                let opts = GemmDispatchOptions {
                    backend: policy,
                    min_parallel_flops: None,
                    max_parallel_lanes: None,
                };

                // Warmup
                for _ in 0..2 {
                    gemm_with_options(
                        av,
                        bv,
                        MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                        Accum::Replace,
                        1.0,
                        Executor::Seq,
                        opts,
                        MemStack::new(&mut scratch),
                    )
                    .unwrap();
                }

                bar.wait();
                if tid == 0 {
                    start_ref.store(t_origin.elapsed().as_nanos() as u64, AOrd::Release);
                }
                bar.wait();

                let t_local_start = Instant::now();
                let mut lats = Vec::with_capacity(256);
                let mut local_ops = 0usize;
                loop {
                    let t0 = Instant::now();
                    gemm_with_options(
                        av,
                        bv,
                        MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                        Accum::Replace,
                        1.0,
                        Executor::Seq,
                        opts,
                        MemStack::new(&mut scratch),
                    )
                    .unwrap();
                    black_box(c[0]);
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    if lats.len() < 4096 {
                        lats.push(us);
                    }
                    local_ops += 1;
                    if tid == 0 && local_ops >= 4 && t_local_start.elapsed() >= min_duration {
                        done_ref.store(true, AOrd::Release);
                        break;
                    }
                    if tid != 0 && done_ref.load(AOrd::Acquire) && local_ops >= 2 {
                        break;
                    }
                }
                ops_ref.fetch_add(local_ops, AOrd::Relaxed);
                bar.wait();
                lats
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let elapsed_s =
        (t_origin.elapsed().as_nanos() as u64 - start_ns.load(AOrd::Acquire)) as f64 * 1e-9;
    let ops = total_ops.load(AOrd::Relaxed) as f64;
    let flops_per_op = 2.0 * (n as f64).powi(3);
    let agg_gflops = (ops * flops_per_op) / (elapsed_s * 1e9);

    let mut all_lats: Vec<f64> = per_thread_lats.into_iter().flatten().collect();
    all_lats.sort_by(|a, b| a.total_cmp(b));
    GemmBenchResult {
        agg_gflops,
        median_us: percentile_us(&all_lats, 0.50),
        p99_us: percentile_us(&all_lats, 0.99),
    }
}

fn run_independent_gemm_c64(
    threads: usize,
    n: usize,
    backend_for_tid: impl Fn(usize) -> GemmBackendPolicy + Sync,
    fast_cores: usize,
    min_duration: Duration,
) -> GemmBenchResult {
    let barrier = Arc::new(Barrier::new(threads));
    let done = Arc::new(AtomicBool::new(false));
    let total_ops = Arc::new(AtomicUsize::new(0));
    let start_ns = Arc::new(AtomicU64::new(0));
    let t_origin = Instant::now();

    let per_thread_lats: Vec<Vec<f64>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let bar = Arc::clone(&barrier);
            let done_ref = Arc::clone(&done);
            let ops_ref = Arc::clone(&total_ops);
            let start_ref = Arc::clone(&start_ns);
            let policy = backend_for_tid(tid);
            handles.push(s.spawn(move || {
                set_current_thread_qos(if tid < fast_cores {
                    ThreadQos::UserInitiated
                } else {
                    ThreadQos::Utility
                });
                let mut a = vec![Complex::from_cartesian(0.0_f64, 0.0); n * n];
                let mut b = vec![Complex::from_cartesian(0.0_f64, 0.0); n * n];
                let mut c = vec![Complex::from_cartesian(0.0_f64, 0.0); n * n];
                for i in 0..n * n {
                    a[i] = Complex::from_cartesian(
                        ((i + tid * 17) % 31) as f64 * 0.03125 - 0.5,
                        ((i + tid * 7) % 19) as f64 * 0.03125 - 0.25,
                    );
                    b[i] = Complex::from_cartesian(
                        ((i * 3 + tid * 13) % 29) as f64 * 0.03125 - 0.5,
                        ((i * 5 + tid * 11) % 23) as f64 * 0.03125 - 0.25,
                    );
                }
                let av = MatrixView::from_row_major(&a, n, n).unwrap();
                let bv = MatrixView::from_row_major(&b, n, n).unwrap();
                let mut scratch =
                    MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, n, n, Executor::Seq));
                let opts = GemmDispatchOptions {
                    backend: policy,
                    min_parallel_flops: None,
                    max_parallel_lanes: None,
                };
                let one = Complex::from_cartesian(1.0_f64, 0.0);

                // Warmup
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                    Accum::Replace,
                    one,
                    Executor::Seq,
                    opts,
                    MemStack::new(&mut scratch),
                )
                .unwrap();

                bar.wait();
                if tid == 0 {
                    start_ref.store(t_origin.elapsed().as_nanos() as u64, AOrd::Release);
                }
                bar.wait();

                let t_local_start = Instant::now();
                let mut lats = Vec::with_capacity(256);
                let mut local_ops = 0usize;
                loop {
                    let t0 = Instant::now();
                    gemm_with_options(
                        av,
                        bv,
                        MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                        Accum::Replace,
                        one,
                        Executor::Seq,
                        opts,
                        MemStack::new(&mut scratch),
                    )
                    .unwrap();
                    black_box(c[0].re);
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    if lats.len() < 4096 {
                        lats.push(us);
                    }
                    local_ops += 1;
                    if tid == 0 && local_ops >= 3 && t_local_start.elapsed() >= min_duration {
                        done_ref.store(true, AOrd::Release);
                        break;
                    }
                    if tid != 0 && done_ref.load(AOrd::Acquire) && local_ops >= 1 {
                        break;
                    }
                }
                ops_ref.fetch_add(local_ops, AOrd::Relaxed);
                bar.wait();
                lats
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let elapsed_s =
        (t_origin.elapsed().as_nanos() as u64 - start_ns.load(AOrd::Acquire)) as f64 * 1e-9;
    let ops = total_ops.load(AOrd::Relaxed) as f64;
    let flops_per_op = 8.0 * (n as f64).powi(3);
    let agg_gflops = (ops * flops_per_op) / (elapsed_s * 1e9);

    let mut all_lats: Vec<f64> = per_thread_lats.into_iter().flatten().collect();
    all_lats.sort_by(|a, b| a.total_cmp(b));
    GemmBenchResult {
        agg_gflops,
        median_us: percentile_us(&all_lats, 0.50),
        p99_us: percentile_us(&all_lats, 0.99),
    }
}

fn bench_single_matrix_parallel_gemm(fast_cores: usize) {
    println!(
        "\n=== Benchmark 1B: Single-Matrix parallel_gemm Split Crossover (f64 & Complex<f64>) ==="
    );
    let dims = [32usize, 48, 64, 96, 128, 192, 256, 512];
    let lane_counts: Vec<usize> = [1, 2, 3, 4, 6]
        .into_iter()
        .filter(|&l| l <= fast_cores.max(6))
        .collect();

    println!("  [f64 ForceSme2] median latency (us) & GFLOP/s:");
    for &n in &dims {
        let a = vec![0.5_f64; n * n];
        let b = vec![0.25_f64; n * n];
        let mut c = vec![0.0_f64; n * n];
        let av = MatrixView::from_row_major(&a, n, n).unwrap();
        let bv = MatrixView::from_row_major(&b, n, n).unwrap();
        let mut line = format!("    N={n:3} (N^3={:9}):", n * n * n);
        let mut base_us = 0.0;
        for &lanes in &lane_counts {
            let pool = ThreadPool::new(lanes);
            let exec = pool.executor();
            let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, exec));
            let opts = GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceSme2,
                min_parallel_flops: Some(0),
                max_parallel_lanes: Some(lanes),
            };
            // Warmup
            for _ in 0..3 {
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                    Accum::Replace,
                    1.0,
                    exec,
                    opts,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            }
            let repeats = if n <= 64 {
                80
            } else if n <= 192 {
                30
            } else {
                12
            };
            let mut samples = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let t0 = Instant::now();
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                    Accum::Replace,
                    1.0,
                    exec,
                    opts,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                black_box(c[0]);
                samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            samples.sort_by(|x, y| x.total_cmp(y));
            let med = percentile_us(&samples, 0.50);
            if lanes == 1 {
                base_us = med;
            }
            let gf = (2.0 * (n as f64).powi(3)) / (med * 1e3);
            line.push_str(&format!(
                "  L{lanes}={med:6.1}us ({gf:5.1}GF {:.2}x)",
                base_us / med
            ));
        }
        println!("{line}");
    }

    println!("  [Complex<f64> ForceSme2] median latency (us) & GFLOP/s:");
    for &n in &[32usize, 64, 128, 256, 512] {
        let a = vec![Complex::from_cartesian(0.5_f64, -0.25); n * n];
        let b = vec![Complex::from_cartesian(0.25_f64, 0.5); n * n];
        let mut c = vec![Complex::from_cartesian(0.0_f64, 0.0); n * n];
        let av = MatrixView::from_row_major(&a, n, n).unwrap();
        let bv = MatrixView::from_row_major(&b, n, n).unwrap();
        let one = Complex::from_cartesian(1.0_f64, 0.0);
        let mut line = format!("    N={n:3}:");
        let mut base_us = 0.0;
        for &lanes in &lane_counts {
            let pool = ThreadPool::new(lanes);
            let exec = pool.executor();
            let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, n, n, exec));
            let opts = GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceSme2,
                min_parallel_flops: Some(0),
                max_parallel_lanes: Some(lanes),
            };
            for _ in 0..2 {
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                    Accum::Replace,
                    one,
                    exec,
                    opts,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            }
            let repeats = if n <= 128 { 20 } else { 8 };
            let mut samples = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let t0 = Instant::now();
                gemm_with_options(
                    av,
                    bv,
                    MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                    Accum::Replace,
                    one,
                    exec,
                    opts,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                black_box(c[0].re);
                samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            samples.sort_by(|x, y| x.total_cmp(y));
            let med = percentile_us(&samples, 0.50);
            if lanes == 1 {
                base_us = med;
            }
            let gf = (8.0 * (n as f64).powi(3)) / (med * 1e3);
            line.push_str(&format!(
                "  L{lanes}={med:7.1}us ({gf:5.1}GF {:.2}x)",
                base_us / med
            ));
        }
        println!("{line}");
    }
}

fn bench_sme2_scalar_overlap(fast_cores: usize, total_cpus: usize) {
    println!("\n=== Benchmark 2: SME2 || Scalar/NEON Heterogeneous Overlap ===");
    let mat_1k = Arc::new(build_circuit_netlist(8, 11, 11));
    let opts_lu = LuOptions::new(Ordering::Amd, true);
    let sym_1k = Arc::new(SymbolicLu::with_options(mat_1k.pattern(), opts_lu.symbolic).unwrap());

    let mat_5k = Arc::new(build_circuit_netlist(24, 14, 14));
    let sym_5k = Arc::new(SymbolicLu::with_options(mat_5k.pattern(), opts_lu.symbolic).unwrap());

    let window = Duration::from_millis(250);
    for &gemm_n in &[256usize, 512] {
        println!("  --- SME2 GEMM {gemm_n}x{gemm_n} || BSIM+Sparse-LU-Refactor (1k & 5k) ---");
        // Baseline SME2 alone for K = 1, 2, 4
        let mut sme_base = [0.0_f64; 5];
        for &k in &[1usize, 2, 4] {
            let r = run_independent_gemm_f64(
                k,
                gemm_n,
                |_| GemmBackendPolicy::ForceSme2,
                fast_cores,
                Duration::from_millis(180),
            );
            sme_base[k] = r.agg_gflops;
        }

        for &(k_sme, m_scalar) in &[
            (0usize, 2usize),
            (0, 4),
            (0, 5),
            (0, 10.min(total_cpus)),
            (1, 0),
            (1, 2),
            (1, 4),
            (1, 5),
            (1, 10.min(total_cpus.saturating_sub(1))),
            (2, 0),
            (2, 2),
            (2, 4),
            (2, 10.min(total_cpus.saturating_sub(2))),
            (4, 0),
            (4, 2),
            (4, 4),
            (4, 8.min(total_cpus.saturating_sub(4))),
        ] {
            let total_t = k_sme + m_scalar;
            if total_t == 0 || total_t > total_cpus {
                continue;
            }
            let barrier = Arc::new(Barrier::new(total_t));
            let stop = Arc::new(AtomicBool::new(false));
            let sme_ops = Arc::new(AtomicUsize::new(0));
            let bsim_evals = Arc::new(AtomicUsize::new(0));
            let refactors_1k = Arc::new(AtomicUsize::new(0));
            let refactors_5k = Arc::new(AtomicUsize::new(0));
            let t0 = Instant::now();
            let start_ns = Arc::new(AtomicU64::new(0));

            thread::scope(|s| {
                // Spawn SME2 streams
                for tid in 0..k_sme {
                    let bar = Arc::clone(&barrier);
                    let stop_r = Arc::clone(&stop);
                    let ops_r = Arc::clone(&sme_ops);
                    let start_r = Arc::clone(&start_ns);
                    s.spawn(move || {
                        set_current_thread_qos(ThreadQos::UserInitiated);
                        let a = vec![0.5_f64; gemm_n * gemm_n];
                        let b = vec![0.25_f64; gemm_n * gemm_n];
                        let mut c = vec![0.0_f64; gemm_n * gemm_n];
                        let av = MatrixView::from_row_major(&a, gemm_n, gemm_n).unwrap();
                        let bv = MatrixView::from_row_major(&b, gemm_n, gemm_n).unwrap();
                        let mut scratch = MemBuffer::new(gemm_scratch_req::<f64>(
                            gemm_n,
                            gemm_n,
                            gemm_n,
                            Executor::Seq,
                        ));
                        let gopts = GemmDispatchOptions {
                            backend: GemmBackendPolicy::ForceSme2,
                            min_parallel_flops: None,
                            max_parallel_lanes: None,
                        };
                        // Warmup
                        gemm_with_options(
                            av,
                            bv,
                            MatrixViewMut::from_row_major(&mut c, gemm_n, gemm_n).unwrap(),
                            Accum::Replace,
                            1.0,
                            Executor::Seq,
                            gopts,
                            MemStack::new(&mut scratch),
                        )
                        .unwrap();
                        bar.wait();
                        if tid == 0 {
                            start_r.store(t0.elapsed().as_nanos() as u64, AOrd::Release);
                        }
                        bar.wait();
                        let tw = Instant::now();
                        let mut count = 0usize;
                        while !stop_r.load(AOrd::Acquire) {
                            gemm_with_options(
                                av,
                                bv,
                                MatrixViewMut::from_row_major(&mut c, gemm_n, gemm_n).unwrap(),
                                Accum::Replace,
                                1.0,
                                Executor::Seq,
                                gopts,
                                MemStack::new(&mut scratch),
                            )
                            .unwrap();
                            black_box(c[0]);
                            count += 1;
                            if tid == 0 && tw.elapsed() >= window {
                                stop_r.store(true, AOrd::Release);
                            }
                        }
                        ops_r.fetch_add(count, AOrd::Relaxed);
                        bar.wait();
                    });
                }

                // Spawn scalar/NEON BSIM + sparse LU refactor workers
                for sid in 0..m_scalar {
                    let bar = Arc::clone(&barrier);
                    let stop_r = Arc::clone(&stop);
                    let bsim_r = Arc::clone(&bsim_evals);
                    let r1k_r = Arc::clone(&refactors_1k);
                    let r5k_r = Arc::clone(&refactors_5k);
                    let start_r = Arc::clone(&start_ns);
                    let m1 = Arc::clone(&mat_1k);
                    let s1 = Arc::clone(&sym_1k);
                    let m5 = Arc::clone(&mat_5k);
                    let s5 = Arc::clone(&sym_5k);
                    let is_master = k_sme == 0 && sid == 0;
                    let qos = if k_sme + sid < fast_cores {
                        ThreadQos::UserInitiated
                    } else {
                        ThreadQos::Utility
                    };
                    s.spawn(move || {
                        set_current_thread_qos(qos);
                        let mut buf1 =
                            MemBuffer::new(s1.refactor_scratch_req::<f64>(Executor::Seq));
                        let mut lu1 = SparseLu::factor(
                            m1.as_view(),
                            &s1,
                            opts_lu.numeric,
                            Executor::Seq,
                            MemStack::new(&mut buf1),
                        )
                        .unwrap()
                        .into_workspace();
                        let mut buf5 =
                            MemBuffer::new(s5.refactor_scratch_req::<f64>(Executor::Seq));
                        let mut lu5 = SparseLu::factor(
                            m5.as_view(),
                            &s5,
                            opts_lu.numeric,
                            Executor::Seq,
                            MemStack::new(&mut buf5),
                        )
                        .unwrap()
                        .into_workspace();

                        bar.wait();
                        if is_master {
                            start_r.store(t0.elapsed().as_nanos() as u64, AOrd::Release);
                        }
                        bar.wait();

                        let tw = Instant::now();
                        let mut local_bsim = 0usize;
                        let mut local_1k = 0usize;
                        let mut local_5k = 0usize;
                        let mut acc = 0.0_f64;
                        let mut iter = 0usize;
                        while !stop_r.load(AOrd::Acquire) {
                            // Mix of 256 BSIM evaluations + 1x 1k sparse refactor (+ occasional 5k)
                            for d in 0..256 {
                                let out = eval_synthetic_bsim(
                                    d + sid * 31,
                                    0.55 + (d % 13) as f64 * 0.04,
                                    0.9 + (d % 7) as f64 * 0.05,
                                    -0.1,
                                );
                                acc += out[0] + out[4];
                            }
                            local_bsim += 256;
                            lu1.factor_with_scratch(
                                m1.as_view(),
                                Executor::Seq,
                                MemStack::new(&mut buf1),
                            )
                            .unwrap();
                            local_1k += 1;
                            if iter.is_multiple_of(4) {
                                lu5.factor_with_scratch(
                                    m5.as_view(),
                                    Executor::Seq,
                                    MemStack::new(&mut buf5),
                                )
                                .unwrap();
                                local_5k += 1;
                            }
                            iter += 1;
                            if is_master && tw.elapsed() >= window {
                                stop_r.store(true, AOrd::Release);
                            }
                        }
                        black_box(acc);
                        bsim_r.fetch_add(local_bsim, AOrd::Relaxed);
                        r1k_r.fetch_add(local_1k, AOrd::Relaxed);
                        r5k_r.fetch_add(local_5k, AOrd::Relaxed);
                        bar.wait();
                    });
                }
            });

            let elapsed_s =
                (t0.elapsed().as_nanos() as u64 - start_ns.load(AOrd::Acquire)) as f64 * 1e-9;
            let gf = (sme_ops.load(AOrd::Relaxed) as f64 * 2.0 * (gemm_n as f64).powi(3))
                / (elapsed_s * 1e9);
            let retention = if k_sme > 0 && sme_base[k_sme] > 0.0 {
                100.0 * gf / sme_base[k_sme]
            } else {
                0.0
            };
            let bsim_kps = (bsim_evals.load(AOrd::Relaxed) as f64) / (elapsed_s * 1e3);
            let r1k_s = (refactors_1k.load(AOrd::Relaxed) as f64) / elapsed_s;
            let r5k_s = (refactors_5k.load(AOrd::Relaxed) as f64) / elapsed_s;
            println!(
                "    K_sme={k_sme}, M_scalar={m_scalar:2}: SME2={gf:6.1} GF/s ({retention:5.1}% ret) | BSIM={bsim_kps:7.1}k/s | LU1k={r1k_s:6.1}/s | LU5k={r5k_s:5.1}/s"
            );
        }
    }
}

/// Lightweight persistent atomic-queue pool specifically for Benchmark 3 & 4 comparisons
/// (with explicit per-lane QoS assignment to test Super vs Super+Perf vs All-12).
struct PersistentBenchPool {
    state: Arc<BenchPoolState>,
    handles: Vec<thread::JoinHandle<()>>,
    lanes: usize,
}

type BenchJob = (unsafe fn(*const (), usize, usize), *const ());
type LuLane<T> = Mutex<(
    gemmstone::sparse::SparseLuWorkspace<T, u32>,
    MemBuffer,
    Vec<T>,
)>;

struct BenchPoolState {
    epoch: AtomicU64,
    next_item: AtomicUsize,
    total_items: AtomicUsize,
    dynamic: AtomicBool,
    active_workers: AtomicUsize,
    shutdown: AtomicBool,
    job_fn: Mutex<Option<BenchJob>>,
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
    done_mu: Mutex<usize>,
    done_cv: Condvar,
}

unsafe impl Send for BenchPoolState {}
unsafe impl Sync for BenchPoolState {}

impl PersistentBenchPool {
    fn new(fast_lanes: usize, eff_lanes: usize) -> Self {
        let total = (fast_lanes + eff_lanes).max(1);
        let bg = total - 1;
        let state = Arc::new(BenchPoolState {
            epoch: AtomicU64::new(0),
            next_item: AtomicUsize::new(0),
            total_items: AtomicUsize::new(0),
            dynamic: AtomicBool::new(true),
            active_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job_fn: Mutex::new(None),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(0),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(bg);
        for wid in 1..total {
            let st = Arc::clone(&state);
            let qos = if wid < fast_lanes {
                ThreadQos::UserInitiated
            } else {
                ThreadQos::Utility
            };
            handles.push(thread::spawn(move || {
                set_current_thread_qos(qos);
                let mut seen_epoch = 0u64;
                loop {
                    // Short spin before Condvar park (typical low-latency worker loop)
                    let mut spun = 0u32;
                    let cur = loop {
                        let e = st.epoch.load(AOrd::Acquire);
                        if e != seen_epoch || st.shutdown.load(AOrd::Acquire) {
                            break e;
                        }
                        if spun < 400 {
                            std::hint::spin_loop();
                            spun += 1;
                        } else {
                            let mut g = st.wake_mu.lock().unwrap();
                            while *g == seen_epoch && !st.shutdown.load(AOrd::Acquire) {
                                g = st.wake_cv.wait(g).unwrap();
                            }
                            break st.epoch.load(AOrd::Acquire);
                        }
                    };
                    if st.shutdown.load(AOrd::Acquire) {
                        break;
                    }
                    seen_epoch = cur;
                    let (func, arg) = st.job_fn.lock().unwrap().unwrap();
                    let n = st.total_items.load(AOrd::Relaxed);
                    if st.dynamic.load(AOrd::Relaxed) {
                        loop {
                            let idx = st.next_item.fetch_add(1, AOrd::Relaxed);
                            if idx >= n {
                                break;
                            }
                            unsafe { func(arg, wid, idx) };
                        }
                    } else {
                        let chunk = n.div_ceil(total);
                        let start = (wid * chunk).min(n);
                        let end = (start + chunk).min(n);
                        for idx in start..end {
                            unsafe { func(arg, wid, idx) };
                        }
                    }
                    let rem = st.active_workers.fetch_sub(1, AOrd::AcqRel);
                    if rem == 1 {
                        let mut dg = st.done_mu.lock().unwrap();
                        *dg += 1;
                        st.done_cv.notify_one();
                    }
                }
            }));
        }
        Self {
            state,
            handles,
            lanes: total,
        }
    }

    fn run<F: Fn(usize, usize) + Sync>(&self, n: usize, dynamic: bool, f: F) {
        if self.lanes == 1 {
            for i in 0..n {
                f(0, i);
            }
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(arg: *const (), wid: usize, idx: usize) {
            let f = unsafe { &*arg.cast::<F>() };
            f(wid, idx);
        }
        let bg = self.lanes - 1;
        let done_before = *self.state.done_mu.lock().unwrap();
        *self.state.job_fn.lock().unwrap() = Some((trampoline::<F>, (&f as *const F).cast()));
        self.state.total_items.store(n, AOrd::Relaxed);
        self.state.next_item.store(0, AOrd::Relaxed);
        self.state.dynamic.store(dynamic, AOrd::Relaxed);
        self.state.active_workers.store(bg, AOrd::Release);

        let next_ep = self.state.epoch.fetch_add(1, AOrd::AcqRel) + 1;
        {
            let mut wg = self.state.wake_mu.lock().unwrap();
            *wg = next_ep;
            self.state.wake_cv.notify_all();
        }

        // Calling thread executes lane 0
        if dynamic {
            loop {
                let idx = self.state.next_item.fetch_add(1, AOrd::Relaxed);
                if idx >= n {
                    break;
                }
                f(0, idx);
            }
        } else {
            let chunk = n.div_ceil(self.lanes);
            let end = chunk.min(n);
            for idx in 0..end {
                f(0, idx);
            }
        }

        // Wait for background workers
        let mut spin = 0u32;
        while self.state.active_workers.load(AOrd::Acquire) > 0 {
            if spin < 400 {
                std::hint::spin_loop();
                spin += 1;
            } else {
                let mut dg = self.state.done_mu.lock().unwrap();
                while *dg == done_before && self.state.active_workers.load(AOrd::Acquire) > 0 {
                    dg = self.state.done_cv.wait(dg).unwrap();
                }
                break;
            }
        }
    }
}

impl Drop for PersistentBenchPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, AOrd::Release);
        {
            let mut wg = self.state.wake_mu.lock().unwrap();
            *wg = wg.wrapping_add(1);
            self.state.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn bench_three_tier_scaling(topo: &HardwareTopology) {
    println!("\n=== Benchmark 3: 3-Tier Core Scaling & Static Chunks vs Dynamic Atomic Queue ===");
    let super_n = topo.super_cores.max(1);
    let fast_n = topo.fast_cores.max(1);
    let eff_n = topo.efficiency_cores;

    let configs: Vec<(&str, usize, usize)> = if eff_n > 0 && topo.super_cores > 0 {
        vec![
            ("Serial (1)", 1, 0),
            ("Super-only", super_n, 0),
            ("Super+Perf", fast_n, 0),
            ("All (Fast+Eff)", fast_n, eff_n),
        ]
    } else if eff_n > 0 {
        vec![
            ("Serial (1)", 1, 0),
            ("Fast-only", fast_n, 0),
            ("All (Fast+Eff)", fast_n, eff_n),
        ]
    } else {
        vec![("Serial (1)", 1, 0), ("All", fast_n, 0)]
    };

    let pools: Vec<(&str, PersistentBenchPool)> = configs
        .iter()
        .map(|&(name, f, e)| (name, PersistentBenchPool::new(f, e)))
        .collect();

    // Regime A1: Tight <100us device-kernel barriers (32, 64, 256, 1024 BSIM evals)
    println!(
        "  [Regime A1] Tight device-eval barrier (BSIM4 synthetic kernel, median us over 200 iters):"
    );
    for &n_dev in &[32usize, 64, 256, 1024] {
        let mut out_buf = vec![0.0_f64; n_dev];
        let out_ptr = out_buf.as_mut_ptr() as usize;
        let mut row = format!("    devices={n_dev:4}:");
        for (name, pool) in &pools {
            for &(mode, dyn_q) in &[("stat", false), ("dyn", true)] {
                if pool.lanes == 1 && dyn_q {
                    continue;
                }
                // Warmup
                for _ in 0..10 {
                    pool.run(n_dev, dyn_q, |_, i| {
                        let r = eval_synthetic_bsim(i, 0.72, 1.1, -0.05);
                        unsafe { *(out_ptr as *mut f64).add(i) = r[0] + r[1] };
                    });
                }
                let mut lats = Vec::with_capacity(200);
                for _ in 0..200 {
                    let t0 = Instant::now();
                    pool.run(n_dev, dyn_q, |_, i| {
                        let r = eval_synthetic_bsim(i, 0.72, 1.1, -0.05);
                        unsafe { *(out_ptr as *mut f64).add(i) = r[0] + r[1] };
                    });
                    lats.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                black_box(out_buf[0]);
                lats.sort_by(|a, b| a.total_cmp(b));
                let med = percentile_us(&lats, 0.50);
                if pool.lanes == 1 {
                    row.push_str(&format!("  {name}={med:5.1}us"));
                } else {
                    row.push_str(&format!("  {name}({mode})={med:5.1}us"));
                }
            }
        }
        println!("{row}");
    }

    // Regime A2: Tight BTF diagonal block LU refactors (8 independent 120-node blocks)
    println!(
        "  [Regime A2] Tight BTF block sparse LU refactors (8 blocks x 125 nodes, median us):"
    );
    let block_mat = build_circuit_netlist(1, 11, 11);
    let opts_block = LuOptions::new(Ordering::Amd, false);
    let block_sym = SymbolicLu::with_options(block_mat.pattern(), opts_block.symbolic).unwrap();
    let n_blocks = 8usize;
    let block_lus: Vec<Mutex<(gemmstone::sparse::SparseLuWorkspace<f64, u32>, MemBuffer)>> = (0
        ..n_blocks)
        .map(|_| {
            let mut buf = MemBuffer::new(block_sym.refactor_scratch_req::<f64>(Executor::Seq));
            let lu = SparseLu::factor(
                block_mat.as_view(),
                &block_sym,
                opts_block.numeric,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            Mutex::new((lu.into_workspace(), buf))
        })
        .collect();
    {
        let mut row = String::from("    8x125-node BTF:");
        for (name, pool) in &pools {
            for &(mode, dyn_q) in &[("stat", false), ("dyn", true)] {
                if pool.lanes == 1 && dyn_q {
                    continue;
                }
                let mut lats = Vec::with_capacity(80);
                for _ in 0..80 {
                    let t0 = Instant::now();
                    pool.run(n_blocks, dyn_q, |_, b| {
                        let mut g = block_lus[b].lock().unwrap();
                        let (lu, buf) = &mut *g;
                        lu.factor_with_scratch(
                            block_mat.as_view(),
                            Executor::Seq,
                            MemStack::new(buf),
                        )
                        .unwrap();
                    });
                    lats.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                lats.sort_by(|a, b| a.total_cmp(b));
                let med = percentile_us(&lats, 0.50);
                if pool.lanes == 1 {
                    row.push_str(&format!("  {name}={med:5.1}us"));
                } else {
                    row.push_str(&format!("  {name}({mode})={med:5.1}us"));
                }
            }
        }
        println!("{row}");
    }

    // Regime B: Medium 64-frequency complex .ac sweep (1k-node circuit)
    println!("  [Regime B] Medium 64-frequency complex .ac sweep (1k-node circuit, median ms):");
    let base_ac = build_circuit_netlist(8, 11, 11);
    let dim_ac = base_ac.nrows();
    let opts_ac = LuOptions::new(Ordering::Amd, true);
    let sym_ac = SymbolicLu::with_options(base_ac.pattern(), opts_ac.symbolic).unwrap();
    let n_freqs = 64usize;
    let freqs: Vec<CompressedMat<Complex<f64>, u32>> = (0..n_freqs)
        .map(|fi| {
            let omega_c = 1e-6 * ((fi + 1) as f64);
            let mut vals = Vec::with_capacity(base_ac.nnz());
            for col in 0..dim_ac {
                let (rows, rvals) = base_ac.as_view().lane(col);
                for (&r, &g) in rows.iter().zip(rvals) {
                    vals.push(Complex::from_cartesian(
                        g,
                        if (r as usize) == col { omega_c } else { 0.0 },
                    ));
                }
            }
            CompressedMat::from_pattern_and_values(base_ac.pattern().clone(), vals).unwrap()
        })
        .collect();
    {
        let mut base_ms = 0.0;
        for (name, pool) in &pools {
            let per_lane_state: Vec<LuLane<Complex<f64>>> = (0..pool.lanes)
                .map(|_| {
                    let req = sym_ac
                        .refactor_scratch_req::<Complex<f64>>(Executor::Seq)
                        .or(sym_ac.solve_scratch_req::<Complex<f64>>(1, Executor::Seq));
                    let mut buf = MemBuffer::new(req);
                    let lu = SparseLu::factor(
                        freqs[0].as_view(),
                        &sym_ac,
                        opts_ac.numeric,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();
                    Mutex::new((
                        lu.into_workspace(),
                        buf,
                        vec![Complex::from_cartesian(1.0, 0.0); dim_ac],
                    ))
                })
                .collect();
            for &(mode, dyn_q) in &[("static", false), ("dynamic", true)] {
                if pool.lanes == 1 && dyn_q {
                    continue;
                }
                let mut lats = Vec::with_capacity(5);
                for _ in 0..5 {
                    let t0 = Instant::now();
                    pool.run(n_freqs, dyn_q, |wid, fi| {
                        let mut g = per_lane_state[wid].lock().unwrap();
                        let (lu, buf, rhs) = &mut *g;
                        lu.factor_with_scratch(
                            freqs[fi].as_view(),
                            Executor::Seq,
                            MemStack::new(buf),
                        )
                        .unwrap();
                        rhs.fill(Complex::from_cartesian(1.0, 0.0));
                        lu.current()
                            .unwrap()
                            .solve_vec_in_place(
                                VectorViewMut::from_slice(rhs),
                                gemmstone::sparse::ConjTrans::NoTrans,
                                Executor::Seq,
                                MemStack::new(buf),
                            )
                            .unwrap();
                        black_box(rhs[0].re);
                    });
                    lats.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                lats.sort_by(|a, b| a.total_cmp(b));
                let med = percentile_us(&lats, 0.50);
                if pool.lanes == 1 {
                    base_ms = med;
                }
                println!(
                    "    {name:15} ({mode:7}, lanes={:2}): {med:6.2} ms (speedup={:.2}x)",
                    pool.lanes,
                    base_ms / med
                );
            }
        }
    }

    // Regime C: Skewed 45-corner PVT batch with realistic 1x..6x Newton-iteration weight skew
    println!("  [Regime C] Skewed 45-corner PVT batch (1x..6x Newton skew, median ms):");
    let weights: Vec<usize> = (0..45)
        .map(|i| match i % 9 {
            8 => 6, // SS -40C homotopy corner
            7 => 4, // Slow corner
            5 | 6 => 2,
            _ => 1, // TT/FF fast corner
        })
        .collect();
    {
        let mut base_ms = 0.0;
        for (name, pool) in &pools {
            let per_lane_state: Vec<LuLane<f64>> = (0..pool.lanes)
                .map(|_| {
                    let req = sym_ac
                        .refactor_scratch_req::<f64>(Executor::Seq)
                        .or(sym_ac.solve_scratch_req::<f64>(1, Executor::Seq));
                    let mut buf = MemBuffer::new(req);
                    let lu = SparseLu::factor(
                        base_ac.as_view(),
                        &sym_ac,
                        opts_ac.numeric,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();
                    Mutex::new((lu.into_workspace(), buf, vec![1.0_f64; dim_ac]))
                })
                .collect();
            for &(mode, dyn_q) in &[("static", false), ("dynamic", true)] {
                if pool.lanes == 1 && dyn_q {
                    continue;
                }
                let mut lats = Vec::with_capacity(5);
                for _ in 0..5 {
                    let t0 = Instant::now();
                    pool.run(weights.len(), dyn_q, |wid, ci| {
                        let newton_iters = weights[ci] * 6;
                        let mut g = per_lane_state[wid].lock().unwrap();
                        let (lu, buf, rhs) = &mut *g;
                        let mut acc = 0.0_f64;
                        for it in 0..newton_iters {
                            for d in 0..128 {
                                acc += eval_synthetic_bsim(d + ci * 13 + it, 0.65, 1.2, -0.1)[0];
                            }
                            lu.factor_with_scratch(
                                base_ac.as_view(),
                                Executor::Seq,
                                MemStack::new(buf),
                            )
                            .unwrap();
                            rhs.fill(1.0 + acc * 1e-6);
                            lu.current()
                                .unwrap()
                                .solve_vec_in_place(
                                    VectorViewMut::from_slice(rhs),
                                    gemmstone::sparse::ConjTrans::NoTrans,
                                    Executor::Seq,
                                    MemStack::new(buf),
                                )
                                .unwrap();
                        }
                        black_box(rhs[0] + acc);
                    });
                    lats.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                lats.sort_by(|a, b| a.total_cmp(b));
                let med = percentile_us(&lats, 0.50);
                if pool.lanes == 1 {
                    base_ms = med;
                }
                println!(
                    "    {name:15} ({mode:7}, lanes={:2}): {med:6.2} ms (speedup={:.2}x)",
                    pool.lanes,
                    base_ms / med
                );
            }
        }
    }
}

fn bench_spawn_vs_wakeup(fast_cores: usize, total_cpus: usize) {
    println!(
        "\n=== Benchmark 4: std::thread::scope Spawn Tax vs Persistent Worker Wakeup (1,000 dispatches) ==="
    );
    let iters = 1_000usize;
    let thread_counts: Vec<usize> = [2, fast_cores, total_cpus]
        .into_iter()
        .filter(|&t| t >= 2 && t <= total_cpus)
        .collect();

    for &t in &thread_counts {
        // 1. std::thread::scope
        let acc = AtomicUsize::new(0);
        let t0 = Instant::now();
        for round in 0..iters {
            thread::scope(|s| {
                for tid in 0..t {
                    let a = &acc;
                    s.spawn(move || {
                        a.fetch_add(round ^ tid, AOrd::Relaxed);
                    });
                }
            });
        }
        let scope_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // 2. Existing ThreadPool (Condvar binary-tree fission)
        let tp = ThreadPool::new(t);
        let exec = tp.executor();
        let mut buf = MemBuffer::new(exec.fission_scratch_req(StackReq::new::<u64>(8)));
        let t1 = Instant::now();
        for round in 0..iters {
            exec.fission_for_each(t, MemStack::new(&mut buf), |tid, _, _| {
                acc.fetch_add(round ^ tid, AOrd::Relaxed);
            });
        }
        let condvar_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // 3. Persistent spin-then-park atomic queue pool
        let fast_part = t.min(fast_cores);
        let eff_part = t.saturating_sub(fast_part);
        let pp = PersistentBenchPool::new(fast_part, eff_part);
        let t2 = Instant::now();
        for round in 0..iters {
            pp.run(t, true, |_, tid| {
                acc.fetch_add(round ^ tid, AOrd::Relaxed);
            });
        }
        let persistent_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
        black_box(acc.load(AOrd::Relaxed));

        println!(
            "  threads={t:2}: std::thread::scope={scope_us:6.1} us | ThreadPool(Condvar)={condvar_us:5.1} us | PersistentSpinPark={persistent_us:4.1} us (speedup={:.1}x vs scope)",
            scope_us / persistent_us.max(0.01)
        );
    }
}

fn main() {
    let topo = HardwareTopology::detect();
    let policy = SchedulerPolicy::from_hardware(topo);
    println!("=============================================================================");
    println!("Empirical Silicon Characterization & SME2 Contention Benchmark Suite");
    println!("=============================================================================");
    println!("Topology: {}", topo.summary_line());
    println!(
        "  recommended_performance_lanes() = {} (super={}, perf={}, eff={})",
        recommended_performance_lanes(),
        topo.super_cores,
        topo.performance_cores,
        topo.efficiency_cores
    );
    for lvl in &topo.perf_levels {
        println!(
            "  perflevel{}: name={:?} kind={:?} phys={} log={} cpus_per_l2={} L2={:.1}MB L1D={}KB L1I={}KB",
            lvl.index,
            lvl.name,
            lvl.kind,
            lvl.physical_cpus,
            lvl.logical_cpus,
            lvl.cpus_per_l2,
            lvl.l2_cache_bytes as f64 / (1024.0 * 1024.0),
            lvl.l1d_cache_bytes / 1024,
            lvl.l1i_cache_bytes / 1024,
        );
    }
    println!("Active SchedulerPolicy: {}", policy.summary_line());

    let fast_cores = topo.fast_cores.max(1);
    let total_cpus = topo.total_cpus.max(1);

    // Benchmark 1A: Independent-matrix SME2 vs NEON saturation curve
    println!(
        "\n=== Benchmark 1A: Independent-Matrix SME2 vs NEON Concurrency & Saturation Curve ==="
    );
    let thread_sweep: Vec<usize> = [1, 2, 3, 4, 6, 8, 12]
        .into_iter()
        .filter(|&t| t <= total_cpus)
        .collect();
    let dims = [32usize, 48, 64, 96, 128, 192, 256, 512];

    println!("  [f64] Aggregate GFLOP/s (median_us / p99_us) — ForceSme2 vs ForcePortableNeon:");
    for &n in &dims {
        let win = if n <= 96 {
            Duration::from_millis(80)
        } else if n <= 256 {
            Duration::from_millis(120)
        } else {
            Duration::from_millis(180)
        };
        println!(
            "  -- N = {n} (f64, 2*N^3 = {:.2e} FLOPs) --",
            2.0 * (n as f64).powi(3)
        );
        for &t in &thread_sweep {
            let sme =
                run_independent_gemm_f64(t, n, |_| GemmBackendPolicy::ForceSme2, fast_cores, win);
            let neon = run_independent_gemm_f64(
                t,
                n,
                |_| GemmBackendPolicy::ForcePortableNeon,
                fast_cores,
                win,
            );
            let auto = run_independent_gemm_f64(t, n, |_| GemmBackendPolicy::Auto, fast_cores, win);
            println!(
                "    T={t:2}: SME2={:6.1} GF/s (med={:7.1}us p99={:7.1}us) | NEON={:6.1} GF/s (med={:7.1}us p99={:7.1}us) | Auto={:6.1} GF/s",
                sme.agg_gflops,
                sme.median_us,
                sme.p99_us,
                neon.agg_gflops,
                neon.median_us,
                neon.p99_us,
                auto.agg_gflops,
            );
        }
    }

    // Hybrid SME2 + NEON spillover sweep at fast_cores (e.g. 6 threads)
    println!(
        "\n  [f64 Hybrid SME2+NEON Spillover @ T={fast_cores} fast cores] K SME2 + (T-K) NEON aggregate GFLOP/s:"
    );
    for &n in &dims {
        let win = if n <= 128 {
            Duration::from_millis(100)
        } else {
            Duration::from_millis(160)
        };
        let mut line = format!("    N={n:3}:");
        for k in 0..=fast_cores {
            if k > 4 && k < fast_cores {
                continue;
            }
            let r = run_independent_gemm_f64(
                fast_cores,
                n,
                |tid| {
                    if tid < k {
                        GemmBackendPolicy::ForceSme2
                    } else {
                        GemmBackendPolicy::ForcePortableNeon
                    }
                },
                fast_cores,
                win,
            );
            line.push_str(&format!(
                "  [{k}S+{}N]={:6.1}GF",
                fast_cores - k,
                r.agg_gflops
            ));
        }
        println!("{line}");
    }

    println!("\n  [Complex<f64>] Aggregate GFLOP/s — ForceSme2 vs ForcePortableNeon:");
    for &n in &[32usize, 64, 128, 256, 512] {
        let win = if n <= 128 {
            Duration::from_millis(90)
        } else {
            Duration::from_millis(180)
        };
        println!(
            "  -- N = {n} (Complex<f64>, 8*N^3 = {:.2e} FLOPs) --",
            8.0 * (n as f64).powi(3)
        );
        for &t in &thread_sweep {
            let sme =
                run_independent_gemm_c64(t, n, |_| GemmBackendPolicy::ForceSme2, fast_cores, win);
            let neon = run_independent_gemm_c64(
                t,
                n,
                |_| GemmBackendPolicy::ForcePortableNeon,
                fast_cores,
                win,
            );
            println!(
                "    T={t:2}: SME2={:6.1} GF/s (med={:8.1}us p99={:8.1}us) | NEON={:6.1} GF/s (med={:8.1}us p99={:8.1}us)",
                sme.agg_gflops,
                sme.median_us,
                sme.p99_us,
                neon.agg_gflops,
                neon.median_us,
                neon.p99_us,
            );
        }
    }

    // Benchmark 1B: Single-matrix parallel_gemm split crossover
    bench_single_matrix_parallel_gemm(fast_cores);

    // Benchmark 2: SME2 || Scalar/NEON overlap
    bench_sme2_scalar_overlap(fast_cores, total_cpus);

    // Benchmark 3: 3-tier core scaling & static vs dynamic queue
    bench_three_tier_scaling(topo);

    // Benchmark 4: std::thread::scope vs persistent wakeup
    bench_spawn_vs_wakeup(fast_cores, total_cpus);
}
