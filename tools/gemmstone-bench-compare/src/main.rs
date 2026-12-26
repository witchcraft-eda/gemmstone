//! Reproducible cross-architecture benchmark runner for `gemmstone`.
//!
//! Benchmarks `gemm`, `dense`, `sparse`, `krylov`, and `metal` workloads with warmup,
//! median timings, throughput/speedup summaries, numerical backward-error/residual checks,
//! Markdown stdout tables, and optional machine-readable JSON output (`--json`).
#![forbid(unsafe_code)]

use cauldrun_metal::MetalContext;
use cauldrun_scheduler::{HardwareTopology, ThreadPool};
use gemmstone::dense::{
    Cholesky, CholeskyWorkspace, ExpmWorkspace, Lq, LqWorkspace, Lu, LuOptions as DenseLuOptions,
    LuWorkspace, Qr, QrWorkspace, Qz, Svd, SvdJob, SvdWorkspace, componentwise_backward_error,
};
use gemmstone::iterative::{BlockGmres, Gmres, IterativeOptions};
use gemmstone::kernels::{
    Accum, GemmBackendPolicy, GemmDispatchOptions, gemm, gemm_scratch_req, gemm_with_options,
};
use gemmstone::metal::{
    BatchedDenseComplexPrecision, BatchedDensePrecision, BatchedTapedComplexPrecision,
    BatchedTapedLu, BatchedTapedPrecision, MetalBatchedDenseLu,
};
use gemmstone::sparse::{
    BatchRefactorTape, CholeskyOptions, CompressedMat, Coo, DEFAULT_TAPE_MIN_PIVOT,
    Ilu0Preconditioner, LuOptions as SparseLuOptions, Ordering, SparseCholeskyWorkspace, SparseLu,
    SparseLuWorkspace, SparseQrWorkspace, SymbolicCholesky, SymbolicLu, SymbolicSparseQr,
    read_matrix_market_csc, sparse_componentwise_backward_error, spmm, spmv,
};
use gemmstone::{
    Arithmetic, Complex32, Complex64, ConjTrans, Executor, Float, KernelReal, KernelScalar,
    Magnitude, Mat, MatrixView, MatrixViewMut, MemBuffer, MemStack, Side, VectorView,
    VectorViewMut,
};
use serde::Serialize;
use std::fs;
use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuiteSelection {
    All,
    Gemm,
    Dense,
    Sparse,
    Krylov,
    Metal,
}

impl SuiteSelection {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "all" => Ok(Self::All),
            "gemm" => Ok(Self::Gemm),
            "dense" => Ok(Self::Dense),
            "sparse" => Ok(Self::Sparse),
            "krylov" => Ok(Self::Krylov),
            "metal" => Ok(Self::Metal),
            other => Err(format!(
                "invalid --suite value `{other}` (expected one of: all, gemm, dense, sparse, krylov, metal)"
            )),
        }
    }

    fn includes(self, target: Self) -> bool {
        self == Self::All || self == target
    }
}

#[derive(Clone, Debug)]
struct CliArgs {
    suite: SuiteSelection,
    quick: bool,
    threads: usize,
    json_path: Option<PathBuf>,
    suitesparse_dir: Option<PathBuf>,
    show_help: bool,
}

#[derive(Clone, Debug, Serialize)]
struct HostInfo {
    os: String,
    arch: String,
    cpu_brand: String,
    total_cpus: usize,
    physical_cores: usize,
    fast_cores: usize,
    efficiency_cores: usize,
    threads_used: usize,
    quick: bool,
    simd_features: Vec<String>,
    supports_sme: bool,
    supports_sme2: bool,
    supports_sme_f64: bool,
    metal_available: bool,
    metal_device: Option<String>,
    blas_ref_backend: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
struct GemmRow {
    scalar: String,
    n: usize,
    backend: String,
    threads: usize,
    median_ms: f64,
    gflops: f64,
    rel_error: f64,
}

#[derive(Clone, Debug, Serialize)]
struct DenseRow {
    op: String,
    scalar: String,
    n: usize,
    threads: usize,
    median_ms: f64,
    gflops: Option<f64>,
    error_metric: String,
    error_value: f64,
}

#[derive(Clone, Debug, Serialize)]
struct SparseLuRow {
    case_name: String,
    nrows: usize,
    nnz_a: usize,
    nnz_lu: usize,
    analyze_ms: f64,
    factor_ms: f64,
    refactor_ms: f64,
    solve_ms: f64,
    backward_error: f64,
}

#[derive(Clone, Debug, Serialize)]
struct SparseCholeskyRow {
    case_name: String,
    nrows: usize,
    nnz_a: usize,
    nnz_l: usize,
    num_supernodes: usize,
    avg_supernode_width: f64,
    max_supernode_width: usize,
    simplicial_factor_ms: f64,
    supernodal_factor_ms: f64,
    factor_speedup: f64,
    simplicial_solve_ms: f64,
    supernodal_solve_ms: f64,
    simplicial_backward_error: f64,
    supernodal_backward_error: f64,
}

#[derive(Clone, Debug, Serialize)]
struct SparseQrRow {
    case_name: String,
    nrows: usize,
    ncols: usize,
    nnz_a: usize,
    nnz_r: usize,
    num_fronts: usize,
    num_reflectors: usize,
    analyze_ms: f64,
    factor_ms: f64,
    solve_ms: f64,
    rel_residual: f64,
    rel_sol_error: f64,
}

#[derive(Clone, Debug, Serialize)]
struct KrylovRow {
    case_name: String,
    nrows: usize,
    nnz_a: usize,
    nrhs: usize,
    gmres_8x_ms: f64,
    gmres_total_iters: usize,
    gmres_max_rel_res: f64,
    block_gmres_ms: f64,
    block_gmres_iters: usize,
    block_gmres_deflated: usize,
    block_gmres_max_rel_res: f64,
    speedup: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MetalDenseLuRow {
    scalar: String,
    precision: String,
    batch_size: usize,
    n: usize,
    nrhs: usize,
    mode: String,
    used_metal: bool,
    stable_lanes: usize,
    median_ms: f64,
    max_rel_residual: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MetalTapedLuRow {
    scalar: String,
    precision: String,
    batch_size: usize,
    n: usize,
    nrhs: usize,
    tape_slots: usize,
    mode: String,
    used_metal: bool,
    stable_lanes: usize,
    refined_lanes: usize,
    fallback_lanes: usize,
    median_ms: f64,
    max_rel_residual: f64,
}

#[derive(Clone, Debug, Serialize)]
struct BenchmarkReport {
    host: HostInfo,
    gemm: Vec<GemmRow>,
    dense: Vec<DenseRow>,
    sparse_lu: Vec<SparseLuRow>,
    sparse_cholesky: Vec<SparseCholeskyRow>,
    sparse_qr: Vec<SparseQrRow>,
    krylov: Vec<KrylovRow>,
    metal_dense_lu: Vec<MetalDenseLuRow>,
    metal_taped_lu: Vec<MetalTapedLuRow>,
}

fn print_usage() {
    println!(
        "\
gemmstone-bench-compare — Reproducible cross-architecture benchmark runner

USAGE:
    gemmstone-bench-compare [OPTIONS]

OPTIONS:
    --suite <SUITE>            Suite to run: all | gemm | dense | sparse | krylov | metal
                               (default: all)
    --quick                    Use smaller dimensions and fewer repetitions for smoke runs
    --threads <N>              Worker thread count for parallel benchmarks
                               (default: available fast CPUs capped at 8, fallback 4)
    --json <PATH>              Write machine-readable JSON results to PATH
    --suitesparse-dir <PATH>   Optional SuiteSparse root (or bcsstk16 path) to include
                               bcsstk16 (4884x4884) in supernodal vs simplicial SparseCholesky
    -h, --help                 Show this help message"
    );
}

fn default_threads(topo: &HardwareTopology) -> usize {
    let available = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(1, 8);

    if topo.fast_cores > 0 {
        topo.fast_cores.clamp(1, 8)
    } else {
        available
    }
}

fn parse_cli(topo: &HardwareTopology) -> Result<CliArgs, String> {
    let mut suite = SuiteSelection::All;
    let mut quick = false;
    let mut threads = default_threads(topo);
    let mut json_path = None;
    let mut suitesparse_dir = None;
    let mut show_help = false;

    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            show_help = true;
            continue;
        }

        if arg == "--quick" {
            quick = true;
            continue;
        }

        if let Some(val) = arg.strip_prefix("--suite=") {
            suite = SuiteSelection::parse(val)?;
            continue;
        }

        if arg == "--suite" {
            let val = args
                .next()
                .ok_or_else(|| "missing value after --suite".to_string())?;
            suite = SuiteSelection::parse(&val)?;
            continue;
        }

        if let Some(val) = arg.strip_prefix("--threads=") {
            threads = parse_positive_usize("--threads", val)?;
            continue;
        }

        if arg == "--threads" {
            let val = args
                .next()
                .ok_or_else(|| "missing value after --threads".to_string())?;
            threads = parse_positive_usize("--threads", &val)?;
            continue;
        }

        if let Some(val) = arg.strip_prefix("--json=") {
            json_path = Some(PathBuf::from(val));
            continue;
        }

        if arg == "--json" {
            let val = args
                .next()
                .ok_or_else(|| "missing path after --json".to_string())?;
            json_path = Some(PathBuf::from(val));
            continue;
        }

        if let Some(val) = arg.strip_prefix("--suitesparse-dir=") {
            suitesparse_dir = Some(PathBuf::from(val));
            continue;
        }

        if arg == "--suitesparse-dir" {
            let val = args
                .next()
                .ok_or_else(|| "missing path after --suitesparse-dir".to_string())?;
            suitesparse_dir = Some(PathBuf::from(val));
            continue;
        }

        return Err(format!("unknown argument `{arg}` (pass --help for usage)"));
    }

    Ok(CliArgs {
        suite,
        quick,
        threads,
        json_path,
        suitesparse_dir,
        show_help,
    })
}

fn parse_positive_usize(flag: &str, raw: &str) -> Result<usize, String> {
    let parsed = raw
        .parse::<usize>()
        .map_err(|e| format!("invalid integer for {flag} `{raw}`: {e}"))?;

    if parsed == 0 {
        return Err(format!("{flag} must be >= 1"));
    }

    Ok(parsed)
}

fn detect_simd_features(topo: &HardwareTopology) -> Vec<String> {
    let mut feats = Vec::new();

    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(target_feature = "neon") {
            feats.push("NEON".to_string());
        }
        if topo.has_sve {
            feats.push("SVE".to_string());
        }
        if topo.has_sme {
            feats.push("SME".to_string());
        }
        if topo.has_sme2 {
            feats.push("SME2".to_string());
        }
        if topo.has_sme_f64 {
            feats.push("SME_F64".to_string());
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let _ = topo;

        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("AVX-512F".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            feats.push("AVX2+FMA".to_string());
        } else if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("AVX2".to_string());
        } else if std::arch::is_x86_feature_detected!("sse4.2") {
            feats.push("SSE4.2".to_string());
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = topo;
    }

    if feats.is_empty() {
        feats.push("Scalar".to_string());
    }

    feats
}

fn measure_median_ms(
    warmup: usize,
    reps: usize,
    mut f: impl FnMut() -> Result<(), String>,
) -> Result<f64, String> {
    for _ in 0..warmup {
        f()?;
    }

    let count = reps.max(1);
    let mut samples = Vec::with_capacity(count);

    for _ in 0..count {
        let start = Instant::now();
        f()?;
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }

    samples.sort_by(f64::total_cmp);

    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) {
        Ok(0.5 * (samples[mid - 1] + samples[mid]))
    } else {
        Ok(samples[mid])
    }
}

fn format_mode(used_metal: bool) -> &'static str {
    if used_metal {
        "Metal GPU"
    } else {
        "CPU fallback"
    }
}

// ============================================================================
// Suite 1: GEMM
// ============================================================================

fn build_gemm_inputs<T: KernelScalar>(n: usize) -> (Vec<T>, Vec<T>) {
    let total = n * n;
    let mut a = Vec::with_capacity(total);
    let mut b = Vec::with_capacity(total);

    for r in 0..n {
        for c in 0..n {
            let a_re =
                (((r * 17 + c * 31) % 23) as f64 - 11.0) * 0.04 + if r == c { 1.25 } else { 0.0 };
            let a_im = if T::IS_REAL {
                0.0
            } else {
                (((r * 13 + c * 7) % 19) as f64 - 9.0) * 0.03
            };
            let b_re =
                (((r * 29 + c * 11) % 19) as f64 - 9.0) * 0.04 + if r == c { 1.10 } else { 0.0 };
            let b_im = if T::IS_REAL {
                0.0
            } else {
                (((r * 5 + c * 23) % 17) as f64 - 8.0) * 0.03
            };

            a.push(T::from_real_imag(
                T::Real::from_f64(a_re),
                T::Real::from_f64(a_im),
            ));
            b.push(T::from_real_imag(
                T::Real::from_f64(b_re),
                T::Real::from_f64(b_im),
            ));
        }
    }

    (a, b)
}

/// Deterministic `O(n^2)` Freivalds verification: `||C v - A (B v)||_2 / ||A (B v)||_2`,
/// evaluated in `Complex64` precision across all four kernel scalar types.
fn verify_gemm_freivalds<T: KernelScalar>(n: usize, a: &[T], b: &[T], c: &[T]) -> f64 {
    let mut v = Vec::with_capacity(n);

    for j in 0..n {
        let re = 0.75 + (((j * 7 + 3) % 13) as f64 - 6.0) * 0.09;
        let im = if T::IS_REAL {
            0.0
        } else {
            (((j * 5 + 1) % 11) as f64 - 5.0) * 0.08
        };
        v.push(Complex64::new(re, im));
    }

    let to_c64 = |x: T| Complex64::new(x.real().to_f64(), x.imag().to_f64());

    let mut bv = vec![Complex64::new(0.0, 0.0); n];

    for (i, slot) in bv.iter_mut().enumerate() {
        let row = &b[i * n..(i + 1) * n];
        let mut sum = Complex64::new(0.0, 0.0);

        for (j, &val) in row.iter().enumerate() {
            sum = Arithmetic::mul_add(to_c64(val), v[j], sum);
        }

        *slot = sum;
    }

    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        let c_row = &c[i * n..(i + 1) * n];
        let mut abv_i = Complex64::new(0.0, 0.0);
        let mut cv_i = Complex64::new(0.0, 0.0);

        for j in 0..n {
            abv_i = Arithmetic::mul_add(to_c64(a_row[j]), bv[j], abv_i);
            cv_i = Arithmetic::mul_add(to_c64(c_row[j]), v[j], cv_i);
        }

        let d = cv_i - abv_i;
        diff_sq += d.re * d.re + d.im * d.im;
        ref_sq += abv_i.re * abv_i.re + abv_i.im * abv_i.im;
    }

    diff_sq.sqrt() / ref_sq.sqrt().max(f64::MIN_POSITIVE)
}

type BlasGemmFn<T> = fn(usize, usize, usize, &[T], &[T], &mut [T]) -> Result<bool, String>;

struct GemmCaseConfig<'a, T: KernelScalar> {
    scalar_name: &'a str,
    n: usize,
    flops: f64,
    tol: f64,
    a: &'a [T],
    b: &'a [T],
    av: MatrixView<'a, T>,
    bv: MatrixView<'a, T>,
}

fn run_gemmstone_case<T: KernelScalar>(
    cfg: &GemmCaseConfig<'_, T>,
    label: String,
    exec: Executor<'_>,
    run_threads: usize,
    opts: GemmDispatchOptions,
    run_reps: usize,
    c: &mut [T],
) -> Result<GemmRow, String> {
    let n = cfg.n;
    let mut buf = MemBuffer::new(gemm_scratch_req::<T>(n, n, n, exec));

    let median_ms = measure_median_ms(1, run_reps, || {
        let cv = MatrixViewMut::from_row_major(c, n, n).map_err(|e| format!("gemm C view: {e}"))?;
        gemm_with_options(
            cfg.av,
            cfg.bv,
            cv,
            Accum::Replace,
            T::ONE,
            exec,
            opts,
            MemStack::new(&mut buf),
        )
        .map_err(|e| format!("gemm {} {label} N={n}: {e}", cfg.scalar_name))?;
        black_box(&*c);
        Ok(())
    })?;

    let rel_error = verify_gemm_freivalds(n, cfg.a, cfg.b, c);
    if !rel_error.is_finite() || rel_error > cfg.tol {
        return Err(format!(
            "GEMM verification failed for {} {label} N={n}: rel_error={rel_error:.3e} > {:.1e}",
            cfg.scalar_name, cfg.tol
        ));
    }

    let gflops = cfg.flops / (median_ms.max(1e-9) * 1e6);

    Ok(GemmRow {
        scalar: cfg.scalar_name.to_string(),
        n,
        backend: label,
        threads: run_threads,
        median_ms,
        gflops,
        rel_error,
    })
}

fn bench_gemm_scalar<T: KernelScalar>(
    scalar_name: &str,
    flops_factor: f64,
    sizes: &[usize],
    quick: bool,
    pool: &ThreadPool,
    blas_fn: BlasGemmFn<T>,
    out_rows: &mut Vec<GemmRow>,
) -> Result<(), String> {
    let threads = pool.lanes().max(1);
    let tol = if T::Real::IS_F32 { 1e-4 } else { 1e-11 };

    for &n in sizes {
        let (a, b) = build_gemm_inputs::<T>(n);
        let mut c = vec![T::ZERO; n * n];
        let av = MatrixView::from_row_major(&a, n, n)
            .map_err(|e| format!("gemm {scalar_name} A view: {e}"))?;
        let bv = MatrixView::from_row_major(&b, n, n)
            .map_err(|e| format!("gemm {scalar_name} B view: {e}"))?;
        let flops = flops_factor * (n as f64).powi(3);
        let reps = if quick {
            if n <= 128 { 5 } else { 3 }
        } else if n <= 128 {
            9
        } else if n <= 256 {
            5
        } else {
            3
        };

        let cfg = GemmCaseConfig {
            scalar_name,
            n,
            flops,
            tol,
            a: &a,
            b: &b,
            av,
            bv,
        };

        out_rows.push(run_gemmstone_case(
            &cfg,
            "Auto (1T)".to_string(),
            Executor::Seq,
            1,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::Auto,
                min_parallel_flops: None,
                max_parallel_lanes: Some(1),
            },
            reps,
            &mut c,
        )?);

        if threads > 1 {
            out_rows.push(run_gemmstone_case(
                &cfg,
                format!("Auto ({threads}T)"),
                pool.executor(),
                threads,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::Auto,
                    min_parallel_flops: Some(65_536),
                    max_parallel_lanes: Some(threads),
                },
                reps,
                &mut c,
            )?);
        }

        out_rows.push(run_gemmstone_case(
            &cfg,
            "ForceVector (1T)".to_string(),
            Executor::Seq,
            1,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceVector,
                min_parallel_flops: None,
                max_parallel_lanes: Some(1),
            },
            reps,
            &mut c,
        )?);

        if n <= 128 {
            out_rows.push(run_gemmstone_case(
                &cfg,
                "ForceScalar (1T)".to_string(),
                Executor::Seq,
                1,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceScalar,
                    min_parallel_flops: None,
                    max_parallel_lanes: Some(1),
                },
                reps.min(3),
                &mut c,
            )?);
        }

        if let Some(blas_label) = blas_ref::backend_name() {
            let median_ms = measure_median_ms(1, reps, || {
                let ran = blas_fn(n, n, n, &a, &b, &mut c)?;
                if !ran {
                    return Err("platform BLAS reported unavailable unexpectedly".to_string());
                }
                black_box(&c);
                Ok(())
            })?;

            let rel_error = verify_gemm_freivalds(n, &a, &b, &c);
            if !rel_error.is_finite() || rel_error > tol {
                return Err(format!(
                    "BLAS verification failed for {scalar_name} {blas_label} N={n}: rel_error={rel_error:.3e} > {tol:.1e}"
                ));
            }

            let gflops = flops / (median_ms.max(1e-9) * 1e6);
            out_rows.push(GemmRow {
                scalar: scalar_name.to_string(),
                n,
                backend: blas_label.to_string(),
                threads: 0,
                median_ms,
                gflops,
                rel_error,
            });
        }
    }

    Ok(())
}

fn run_gemm_suite(quick: bool, pool: &ThreadPool) -> Result<Vec<GemmRow>, String> {
    let sizes: &[usize] = if quick { &[128, 256] } else { &[128, 256, 512] };
    let mut rows = Vec::new();

    bench_gemm_scalar::<f32>(
        "f32",
        2.0,
        sizes,
        quick,
        pool,
        blas_ref::gemm_f32,
        &mut rows,
    )?;
    bench_gemm_scalar::<f64>(
        "f64",
        2.0,
        sizes,
        quick,
        pool,
        blas_ref::gemm_f64,
        &mut rows,
    )?;
    bench_gemm_scalar::<Complex32>(
        "Complex32",
        8.0,
        sizes,
        quick,
        pool,
        blas_ref::gemm_c32,
        &mut rows,
    )?;
    bench_gemm_scalar::<Complex64>(
        "Complex64",
        8.0,
        sizes,
        quick,
        pool,
        blas_ref::gemm_c64,
        &mut rows,
    )?;

    Ok(rows)
}

// ============================================================================
// Suite 2: Dense Decompositions & Matrix Exponential
// ============================================================================

type DenseBenchFixtures = (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>, Vec<f64>);

fn build_dense_test_matrices(n: usize) -> DenseBenchFixtures {
    let diag_bias = 2.0 * (n as f64).sqrt() + 4.0;

    let a = Mat::from_fn(n, n, |r, c| {
        if r == c {
            diag_bias + ((r * 7) % 13) as f64 * 0.15
        } else {
            let base = (((r * 17 + c * 31) % 23) as f64 - 11.0) * 0.03;
            let asym = if r < c { 0.02 } else { -0.01 };
            base + asym
        }
    });

    let a_spd = Mat::from_fn(n, n, |r, c| {
        if r == c {
            diag_bias * 1.5 + ((r * 5) % 11) as f64 * 0.2
        } else {
            0.5 * (a[(r, c)] + a[(c, r)])
        }
    });

    let b_pencil = Mat::from_fn(n, n, |r, c| {
        if r == c {
            3.5 + (r % 9) as f64 * 0.25
        } else {
            0.04 / (1.0 + r.abs_diff(c) as f64)
        }
    });

    let norm_a = a.norm_1().max(1.0);
    let a_exp = a.scale(1.5 / norm_a);

    let x_true: Vec<f64> = (0..n)
        .map(|i| 0.75 + (((i * 11 + 3) % 17) as f64 - 8.0) * 0.08)
        .collect();

    (a, a_spd, b_pencil, a_exp, x_true)
}

fn dense_matvec(a: MatrixView<'_, f64>, x: &[f64]) -> Vec<f64> {
    let n = a.nrows();
    let mut b = vec![0.0_f64; n];

    for (r, slot) in b.iter_mut().enumerate() {
        let mut sum = 0.0_f64;

        for (c, &xv) in x.iter().enumerate() {
            sum = a[(r, c)].mul_add(xv, sum);
        }

        *slot = sum;
    }

    b
}

fn rel_frob_diff(a: MatrixView<'_, f64>, b: MatrixView<'_, f64>) -> f64 {
    let (m, n) = a.shape();
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for r in 0..m {
        for c in 0..n {
            let av = a[(r, c)];
            let d = av - b[(r, c)];
            diff_sq += d * d;
            ref_sq += av * av;
        }
    }

    diff_sq.sqrt() / ref_sq.sqrt().max(f64::MIN_POSITIVE)
}

fn run_dense_suite(quick: bool, pool: &ThreadPool) -> Result<Vec<DenseRow>, String> {
    let sizes: &[usize] = if quick { &[64, 128] } else { &[128, 256] };
    let exec = pool.executor();
    let threads = pool.lanes().max(1);
    let fast_reps = if quick { 3 } else { 5 };
    let spectral_reps = if quick { 2 } else { 3 };
    let mut rows = Vec::new();

    for &n in sizes {
        let (a, a_spd, b_pencil, a_exp, x_true) = build_dense_test_matrices(n);
        let b = dense_matvec(a.view(), &x_true);
        let b_spd = dense_matvec(a_spd.view(), &x_true);
        let n3 = (n as f64).powi(3);

        // 1. Lu
        {
            let mut ws = LuWorkspace::<f64>::new();
            let mut buf = MemBuffer::new(
                Lu::<f64>::factor_scratch_req(n, exec)
                    .or(Lu::<f64>::solve_scratch_req_for(n, 1, exec)),
            );
            let opts = DenseLuOptions::default();

            let median_ms = measure_median_ms(1, fast_reps, || {
                let lu = ws
                    .factor_with(a.view(), opts, (exec, MemStack::new(&mut buf)))
                    .map_err(|e| format!("dense Lu N={n}: {e}"))?;
                black_box(lu.nrows());
                Ok(())
            })?;

            let lu = ws
                .current()
                .ok_or_else(|| "missing Lu factor".to_string())?;
            let mut x = b.clone();
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                ConjTrans::NoTrans,
                exec,
                MemStack::new(&mut buf),
            )
            .map_err(|e| format!("dense Lu solve N={n}: {e}"))?;

            let berr = componentwise_backward_error(
                a.view(),
                VectorView::from_slice(&b),
                VectorView::from_slice(&x),
            )
            .map_err(|e| format!("dense Lu berr N={n}: {e}"))?;

            if !berr.is_finite() || berr > 1e-12 {
                return Err(format!(
                    "dense Lu N={n} backward error too high: {berr:.3e}"
                ));
            }

            rows.push(DenseRow {
                op: "Lu".to_string(),
                scalar: "f64".to_string(),
                n,
                threads,
                median_ms,
                gflops: Some((2.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
                error_metric: "berr".to_string(),
                error_value: berr,
            });
        }

        // 2. Cholesky
        {
            let mut ws = CholeskyWorkspace::<f64>::new();
            let mut buf = MemBuffer::new(
                Cholesky::<f64>::factor_scratch_req(n, exec)
                    .or(Cholesky::<f64>::solve_scratch_req_for(n, 1, exec)),
            );

            let median_ms = measure_median_ms(1, fast_reps, || {
                let chol = ws
                    .factor(a_spd.view(), Side::Lower, (exec, MemStack::new(&mut buf)))
                    .map_err(|e| format!("dense Cholesky N={n}: {e}"))?;
                black_box(chol.nrows());
                Ok(())
            })?;

            let chol = ws
                .current()
                .ok_or_else(|| "missing Cholesky factor".to_string())?;
            let mut x = b_spd.clone();
            chol.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut buf),
            )
            .map_err(|e| format!("dense Cholesky solve N={n}: {e}"))?;

            let berr = componentwise_backward_error(
                a_spd.view(),
                VectorView::from_slice(&b_spd),
                VectorView::from_slice(&x),
            )
            .map_err(|e| format!("dense Cholesky berr N={n}: {e}"))?;

            if !berr.is_finite() || berr > 1e-12 {
                return Err(format!(
                    "dense Cholesky N={n} backward error too high: {berr:.3e}"
                ));
            }

            rows.push(DenseRow {
                op: "Cholesky".to_string(),
                scalar: "f64".to_string(),
                n,
                threads,
                median_ms,
                gflops: Some((1.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
                error_metric: "berr".to_string(),
                error_value: berr,
            });
        }

        // 3. Qr
        {
            let mut ws = QrWorkspace::<f64>::new();
            let mut buf = MemBuffer::new(
                Qr::<f64>::factor_scratch_req(n, n, exec)
                    .or(Qr::<f64>::solve_scratch_req(n, n, 1, exec)),
            );

            let median_ms = measure_median_ms(1, fast_reps, || {
                let qr = ws
                    .factor(a.view(), (exec, MemStack::new(&mut buf)))
                    .map_err(|e| format!("dense Qr N={n}: {e}"))?;
                black_box(qr.nrows());
                Ok(())
            })?;

            let qr = ws
                .current()
                .ok_or_else(|| "missing Qr factor".to_string())?;
            let rhs_view = MatrixView::from_col_major(&b, n, 1)
                .map_err(|e| format!("dense Qr rhs view: {e}"))?;
            let mut sol = Mat::<f64>::zeros(n, 1);
            qr.solve_least_squares_into(rhs_view, sol.view_mut(), exec, MemStack::new(&mut buf))
                .map_err(|e| format!("dense Qr solve N={n}: {e}"))?;

            let x: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
            let berr = componentwise_backward_error(
                a.view(),
                VectorView::from_slice(&b),
                VectorView::from_slice(&x),
            )
            .map_err(|e| format!("dense Qr berr N={n}: {e}"))?;

            if !berr.is_finite() || berr > 1e-12 {
                return Err(format!(
                    "dense Qr N={n} backward error too high: {berr:.3e}"
                ));
            }

            rows.push(DenseRow {
                op: "Qr".to_string(),
                scalar: "f64".to_string(),
                n,
                threads,
                median_ms,
                gflops: Some((4.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
                error_metric: "berr".to_string(),
                error_value: berr,
            });
        }

        // 4. Lq
        {
            let mut ws = LqWorkspace::<f64>::new();
            let mut buf = MemBuffer::new(
                Lq::<f64>::factor_scratch_req(n, n, exec)
                    .or(Lq::<f64>::solve_scratch_req(n, n, 1, exec)),
            );

            let median_ms = measure_median_ms(1, fast_reps, || {
                let lq = ws
                    .factor(a.view(), (exec, MemStack::new(&mut buf)))
                    .map_err(|e| format!("dense Lq N={n}: {e}"))?;
                black_box(lq.nrows());
                Ok(())
            })?;

            let lq = ws
                .current()
                .ok_or_else(|| "missing Lq factor".to_string())?;
            let rhs_view = MatrixView::from_col_major(&b, n, 1)
                .map_err(|e| format!("dense Lq rhs view: {e}"))?;
            let mut sol = Mat::<f64>::zeros(n, 1);
            lq.solve_min_norm_into(rhs_view, sol.view_mut(), exec, MemStack::new(&mut buf))
                .map_err(|e| format!("dense Lq solve N={n}: {e}"))?;

            let x: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
            let berr = componentwise_backward_error(
                a.view(),
                VectorView::from_slice(&b),
                VectorView::from_slice(&x),
            )
            .map_err(|e| format!("dense Lq berr N={n}: {e}"))?;

            if !berr.is_finite() || berr > 1e-12 {
                return Err(format!(
                    "dense Lq N={n} backward error too high: {berr:.3e}"
                ));
            }

            rows.push(DenseRow {
                op: "Lq".to_string(),
                scalar: "f64".to_string(),
                n,
                threads,
                median_ms,
                gflops: Some((4.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
                error_metric: "berr".to_string(),
                error_value: berr,
            });
        }

        // 5. Svd (thin)
        {
            let mut ws = SvdWorkspace::<f64>::new();
            let mut buf = MemBuffer::new(Svd::<f64>::compute_scratch_req(n, n, SvdJob::Thin, exec));

            let median_ms = measure_median_ms(1, spectral_reps, || {
                let svd = ws
                    .compute(a.view(), SvdJob::Thin, (exec, MemStack::new(&mut buf)))
                    .map_err(|e| format!("dense Svd N={n}: {e}"))?;
                black_box(svd.singular_values().first().copied());
                Ok(())
            })?;

            let svd = ws
                .current()
                .ok_or_else(|| "missing Svd factor".to_string())?;
            let u = svd.u();
            let vh = svd.vh();
            let sigma = svd.singular_values();
            let u_sigma = Mat::from_fn(n, n, |r, c| u[(r, c)] * sigma[c]);
            let mut recon = Mat::<f64>::zeros(n, n);
            let mut gbuf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));

            gemm(
                u_sigma.view(),
                vh,
                recon.view_mut(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut gbuf),
            )
            .map_err(|e| format!("dense Svd recon gemm N={n}: {e}"))?;

            let recon_err = rel_frob_diff(a.view(), recon.view());
            if !recon_err.is_finite() || recon_err > 1e-12 {
                return Err(format!(
                    "dense Svd N={n} reconstruction error too high: {recon_err:.3e}"
                ));
            }

            rows.push(DenseRow {
                op: "Svd (thin)".to_string(),
                scalar: "f64".to_string(),
                n,
                threads,
                median_ms,
                gflops: None,
                error_metric: "rel_recon".to_string(),
                error_value: recon_err,
            });
        }

        // 6. Qz
        {
            let mut buf = MemBuffer::new(Qz::<f64>::compute_scratch_req(n, exec));
            let mut last_qz = None;

            let median_ms = measure_median_ms(1, spectral_reps, || {
                let qz = Qz::compute(a.view(), b_pencil.view(), exec, MemStack::new(&mut buf))
                    .map_err(|e| format!("dense Qz N={n}: {e}"))?;
                black_box(qz.eigenvalues().len());
                last_qz = Some(qz);
                Ok(())
            })?;

            let qz = last_qz.ok_or_else(|| "missing Qz factor".to_string())?;
            let mut tmp = Mat::<f64>::zeros(n, n);
            let mut recon_a = Mat::<f64>::zeros(n, n);
            let mut recon_b = Mat::<f64>::zeros(n, n);
            let mut gbuf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));
            let zt = qz.z().transpose();

            gemm(
                qz.q(),
                qz.s(),
                tmp.view_mut(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut gbuf),
            )
            .map_err(|e| format!("dense Qz Q*S gemm N={n}: {e}"))?;
            gemm(
                tmp.view(),
                zt,
                recon_a.view_mut(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut gbuf),
            )
            .map_err(|e| format!("dense Qz Q*S*Z^T gemm N={n}: {e}"))?;

            gemm(
                qz.q(),
                qz.t(),
                tmp.view_mut(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut gbuf),
            )
            .map_err(|e| format!("dense Qz Q*T gemm N={n}: {e}"))?;
            gemm(
                tmp.view(),
                zt,
                recon_b.view_mut(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut gbuf),
            )
            .map_err(|e| format!("dense Qz Q*T*Z^T gemm N={n}: {e}"))?;

            let err_a = rel_frob_diff(a.view(), recon_a.view());
            let err_b = rel_frob_diff(b_pencil.view(), recon_b.view());
            let qz_err = err_a.max(err_b);

            if !qz_err.is_finite() || qz_err > 1e-11 {
                return Err(format!(
                    "dense Qz N={n} reconstruction error too high: {qz_err:.3e}"
                ));
            }

            rows.push(DenseRow {
                op: "Qz".to_string(),
                scalar: "f64".to_string(),
                n,
                threads,
                median_ms,
                gflops: None,
                error_metric: "rel_recon".to_string(),
                error_value: qz_err,
            });
        }

        // 7. expm
        {
            let mut ws = ExpmWorkspace::<f64>::new();
            let mut out = Mat::<f64>::zeros(n, n);
            let mut buf = MemBuffer::new(ExpmWorkspace::<f64>::compute_scratch_req(n, exec));

            let median_ms = measure_median_ms(1, fast_reps, || {
                ws.compute_into(
                    a_exp.view(),
                    out.view_mut(),
                    (exec, MemStack::new(&mut buf)),
                )
                .map_err(|e| format!("dense expm N={n}: {e}"))?;
                black_box(out[(0, 0)]);
                Ok(())
            })?;

            let neg_a = a_exp.scale(-1.0);
            let mut out_neg = Mat::<f64>::zeros(n, n);
            ws.compute_into(
                neg_a.view(),
                out_neg.view_mut(),
                (exec, MemStack::new(&mut buf)),
            )
            .map_err(|e| format!("dense expm(-A) N={n}: {e}"))?;

            let mut prod = Mat::<f64>::zeros(n, n);
            let mut gbuf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));
            gemm(
                out.view(),
                out_neg.view(),
                prod.view_mut(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut gbuf),
            )
            .map_err(|e| format!("dense expm verify gemm N={n}: {e}"))?;

            let eye = Mat::<f64>::identity(n);
            let expm_err = rel_frob_diff(eye.view(), prod.view());

            if !expm_err.is_finite() || expm_err > 1e-12 {
                return Err(format!(
                    "dense expm N={n} exp(A)*exp(-A)=I error too high: {expm_err:.3e}"
                ));
            }

            rows.push(DenseRow {
                op: "expm".to_string(),
                scalar: "f64".to_string(),
                n,
                threads,
                median_ms,
                gflops: None,
                error_metric: "inv_err".to_string(),
                error_value: expm_err,
            });
        }
    }

    Ok(rows)
}

// ============================================================================
// Suite 3: Sparse (SparseLu, SparseCholesky Supernodal vs Simplicial, SparseQr)
// ============================================================================

fn build_2d_circuit_stencil(nx: usize, ny: usize) -> Result<CompressedMat<f64, u32>, String> {
    let dim = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(dim, dim, dim * 9);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = if x == 0 || y == 0 { 0.5 } else { 0.04 };

            for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }

                    let nx_i = x as isize + dx;
                    let ny_i = y as isize + dy;

                    if nx_i >= 0 && nx_i < nx as isize && ny_i >= 0 && ny_i < ny as isize {
                        let v = (ny_i as usize) * nx + (nx_i as usize);
                        let g = if dx == 0 || dy == 0 { 1.0 } else { 0.25 };
                        let asym = if dx > 0 { 0.08 } else { 0.0 };
                        coo.push(u, v, -(g + asym));
                        diag += g + 0.5 * asym;
                    }
                }
            }

            coo.push(u, u, diag);
        }
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile 2D circuit stencil CSC: {e}"))?;

    Ok(mat)
}

fn build_3d_laplacian_spd(
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<CompressedMat<f64, u32>, String> {
    let dim = nx * ny * nz;
    let mut coo = Coo::<f64, u32>::with_capacity(dim, dim, dim * 7);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = (z * ny + y) * nx + x;
                let mut diag = 0.05_f64;

                if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z == 0 || z + 1 == nz {
                    diag += 1.0;
                }

                if x > 0 {
                    coo.push(u, u - 1, -1.0);
                    diag += 1.0;
                }
                if x + 1 < nx {
                    coo.push(u, u + 1, -1.0);
                    diag += 1.0;
                }
                if y > 0 {
                    coo.push(u, u - nx, -1.0);
                    diag += 1.0;
                }
                if y + 1 < ny {
                    coo.push(u, u + nx, -1.0);
                    diag += 1.0;
                }
                if z > 0 {
                    coo.push(u, u - nx * ny, -1.0);
                    diag += 1.0;
                }
                if z + 1 < nz {
                    coo.push(u, u + nx * ny, -1.0);
                    diag += 1.0;
                }

                coo.push(u, u, diag);
            }
        }
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile 3D Laplacian CSC: {e}"))?;

    Ok(mat)
}

fn load_bcsstk16(path_hint: &Path) -> Result<CompressedMat<f64, u32>, String> {
    let candidates = if path_hint.is_file() {
        vec![path_hint.to_path_buf()]
    } else {
        vec![
            path_hint.join("CXSparse/Matrix/bcsstk16"),
            path_hint.join("bcsstk16"),
            path_hint.join("bcsstk16.mtx"),
            path_hint.join("CXSparse/Matrix/bcsstk16.mtx"),
        ]
    };

    let found = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!(
                "could not find bcsstk16 under `{}` (checked CXSparse/Matrix/bcsstk16 and bcsstk16.mtx)",
                path_hint.display()
            )
        })?;

    let text = fs::read_to_string(&found)
        .map_err(|e| format!("failed reading `{}`: {e}", found.display()))?;
    let first_line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| format!("empty matrix file `{}`", found.display()))?
        .trim();

    if first_line.starts_with("%%MatrixMarket") {
        let (mat, _header) = read_matrix_market_csc::<f64, u32, _>(Cursor::new(text.as_bytes()))
            .map_err(|e| format!("failed parsing MatrixMarket `{}`: {e}", found.display()))?;
        return Ok(mat);
    }

    // CXSparse 0-based triplet format (`row col val`), typically lower-triangle-only for SPD.
    let mut triplets = Vec::new();
    let mut nrows = 0usize;
    let mut ncols = 0usize;
    let mut has_lower = false;
    let mut has_upper = false;

    for (line_idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }

        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 3 {
            return Err(format!(
                "malformed triplet on line {} of `{}`",
                line_idx + 1,
                found.display()
            ));
        }

        let r = parts[0]
            .parse::<usize>()
            .map_err(|e| format!("bad row on line {}: {e}", line_idx + 1))?;
        let c = parts[1]
            .parse::<usize>()
            .map_err(|e| format!("bad col on line {}: {e}", line_idx + 1))?;
        let v = parts[2]
            .parse::<f64>()
            .map_err(|e| format!("bad val on line {}: {e}", line_idx + 1))?;

        nrows = nrows.max(r + 1);
        ncols = ncols.max(c + 1);

        if r > c {
            has_lower = true;
        } else if r < c {
            has_upper = true;
        }

        triplets.push((r, c, v));
    }

    if nrows != ncols || nrows == 0 {
        return Err(format!(
            "expected non-empty square bcsstk16 matrix, got {nrows}x{ncols}"
        ));
    }

    if has_lower && !has_upper {
        let orig_len = triplets.len();
        triplets.reserve(orig_len);

        for idx in 0..orig_len {
            let (r, c, v) = triplets[idx];
            if r > c {
                triplets.push((c, r, v));
            }
        }
    }

    let mut coo = Coo::<f64, u32>::with_capacity(nrows, ncols, triplets.len());
    for (r, c, v) in triplets {
        coo.try_push(r, c, v)
            .map_err(|e| format!("invalid bcsstk16 triplet ({r}, {c}): {e}"))?;
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile bcsstk16 CSC: {e}"))?;

    Ok(mat)
}

fn build_overdetermined_2d_mesh_qr(
    nx: usize,
    ny: usize,
) -> Result<CompressedMat<f64, u32>, String> {
    let ncols = nx * ny;
    let nrows = ncols * 4;
    let mut coo = Coo::<f64, u32>::with_capacity(nrows, ncols, ncols * 10);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;

            // Block 0 (rows 0..ncols): nodal anchor + local smoothing (guarantees full column rank).
            let r0 = u;
            coo.push(r0, u, 2.5 + ((u * 7) % 11) as f64 * 0.05);
            if x + 1 < nx {
                coo.push(r0, u + 1, -0.35);
            }
            if y + 1 < ny {
                coo.push(r0, u + nx, -0.30);
            }

            // Block 1 (rows ncols..2*ncols): x-direction finite difference.
            let r1 = ncols + u;
            if x + 1 < nx {
                coo.push(r1, u, -1.0);
                coo.push(r1, u + 1, 1.0);
            } else {
                coo.push(r1, u, 1.2);
                if x > 0 {
                    coo.push(r1, u - 1, -0.4);
                }
            }

            // Block 2 (rows 2*ncols..3*ncols): y-direction finite difference.
            let r2 = 2 * ncols + u;
            if y + 1 < ny {
                coo.push(r2, u, -1.0);
                coo.push(r2, u + nx, 1.0);
            } else {
                coo.push(r2, u, 1.2);
                if y > 0 {
                    coo.push(r2, u - nx, -0.4);
                }
            }

            // Block 3 (rows 3*ncols..4*ncols): coupled 2D cell observation.
            let r3 = 3 * ncols + u;
            coo.push(r3, u, 0.75);
            if x + 1 < nx {
                coo.push(r3, u + 1, 0.35);
            }
            if y + 1 < ny {
                coo.push(r3, u + nx, -0.25);
            }
            if x + 1 < nx && y + 1 < ny {
                coo.push(r3, u + nx + 1, 0.20);
            }
        }
    }

    let (mat, _) = coo
        .compile_csr()
        .map_err(|e| format!("compile overdetermined 2D mesh CSR: {e}"))?;

    Ok(mat)
}

fn bench_sparse_lu_cases(quick: bool, exec: Executor<'_>) -> Result<Vec<SparseLuRow>, String> {
    let grids: &[(usize, usize)] = if quick {
        &[(40, 40)]
    } else {
        &[(40, 40), (60, 60)]
    };
    let reps = if quick { 3 } else { 5 };
    let solve_reps = if quick { 7 } else { 15 };
    let mut rows = Vec::new();

    for &(nx, ny) in grids {
        let mat = build_2d_circuit_stencil(nx, ny)?;
        let dim = mat.nrows();
        let x_true: Vec<f64> = (0..dim)
            .map(|i| 1.0 + (((i * 13 + 5) % 19) as f64 - 9.0) * 0.07)
            .collect();
        let mut b = vec![0.0_f64; dim];

        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_true),
            VectorViewMut::from_slice(&mut b),
            Accum::Replace,
            1.0,
        )
        .map_err(|e| format!("SparseLu rhs spmv: {e}"))?;

        let opts = SparseLuOptions::new(Ordering::Amd, true);
        let mut abuf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(dim, exec));
        let t_sym = Instant::now();
        let sym = SymbolicLu::analyze(mat.pattern(), opts.symbolic, exec, MemStack::new(&mut abuf))
            .map_err(|e| format!("SymbolicLu::analyze {nx}x{ny}: {e}"))?;
        let analyze_ms = t_sym.elapsed().as_secs_f64() * 1e3;

        let req = sym
            .factor_scratch_req::<f64>(exec)
            .or(sym.refactor_scratch_req::<f64>(exec))
            .or(sym.solve_scratch_req::<f64>(1, exec));
        let mut buf = MemBuffer::new(req);

        let mut nnz_lu = 0usize;
        let factor_ms = measure_median_ms(1, reps, || {
            let lu = SparseLu::factor(
                mat.as_view(),
                &sym,
                opts.numeric,
                exec,
                MemStack::new(&mut buf),
            )
            .map_err(|e| format!("SparseLu::factor {nx}x{ny}: {e}"))?;
            nnz_lu = lu.l_nnz() + lu.u_nnz();
            black_box(nnz_lu);
            Ok(())
        })?;

        // Build a 0.5% perturbed numeric copy sharing the exact same CSC pattern for refactor.
        let mut mat_pert = mat.clone();
        for (idx, val) in mat_pert.values_mut().iter_mut().enumerate() {
            let factor = 1.0 + 0.005 * (((idx % 7) as f64 - 3.0) / 3.0);
            *val *= factor;
        }

        let mut ws = SparseLuWorkspace::<f64, u32>::from_symbolic(sym.clone(), opts.numeric)
            .map_err(|e| format!("SparseLuWorkspace::from_symbolic: {e}"))?;
        ws.factor(mat.as_view(), (exec, MemStack::new(&mut buf)))
            .map_err(|e| format!("SparseLuWorkspace initial factor: {e}"))?;

        let mut toggle = false;
        let refactor_ms = measure_median_ms(1, reps, || {
            toggle = !toggle;
            let view = if toggle {
                mat_pert.as_view()
            } else {
                mat.as_view()
            };
            let lu = ws
                .factor(view, (exec, MemStack::new(&mut buf)))
                .map_err(|e| format!("SparseLuWorkspace refactor {nx}x{ny}: {e}"))?;
            black_box(lu.l_nnz());
            Ok(())
        })?;

        // Restore unperturbed factor for solve timing and backward-error verification.
        ws.factor(mat.as_view(), (exec, MemStack::new(&mut buf)))
            .map_err(|e| format!("SparseLuWorkspace restore: {e}"))?;
        let lu = ws
            .current()
            .ok_or_else(|| "missing SparseLu factor".to_string())?;
        let mut x = vec![0.0_f64; dim];

        let solve_ms = measure_median_ms(2, solve_reps, || {
            x.copy_from_slice(&b);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                ConjTrans::NoTrans,
                exec,
                MemStack::new(&mut buf),
            )
            .map_err(|e| format!("SparseLu solve {nx}x{ny}: {e}"))?;
            black_box(x[0]);
            Ok(())
        })?;

        let backward_error = sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .map_err(|e| format!("SparseLu berr {nx}x{ny}: {e}"))?;

        if !backward_error.is_finite() || backward_error > 1e-12 {
            return Err(format!(
                "SparseLu {nx}x{ny} backward error too high: {backward_error:.3e}"
            ));
        }

        rows.push(SparseLuRow {
            case_name: format!("2D {nx}x{ny} circuit stencil"),
            nrows: dim,
            nnz_a: mat.nnz(),
            nnz_lu,
            analyze_ms,
            factor_ms,
            refactor_ms,
            solve_ms,
            backward_error,
        });
    }

    Ok(rows)
}

fn bench_sparse_cholesky_case(
    case_name: String,
    mat: &CompressedMat<f64, u32>,
    quick: bool,
    exec: Executor<'_>,
) -> Result<SparseCholeskyRow, String> {
    let dim = mat.nrows();
    let reps = if quick { 3 } else { 5 };
    let solve_reps = if quick { 5 } else { 11 };

    let x_true: Vec<f64> = (0..dim)
        .map(|i| 1.0 + (((i * 11 + 7) % 17) as f64 - 8.0) * 0.06)
        .collect();
    let mut b = vec![0.0_f64; dim];

    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .map_err(|e| format!("SparseCholesky rhs spmv ({case_name}): {e}"))?;

    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(dim, exec));
    let sym_auto = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    )
    .map_err(|e| format!("SymbolicCholesky::analyze ({case_name}): {e}"))?;

    // Derive supernodal and forced-simplicial plans from the exact same AMD+etree analysis.
    let sym_super = sym_auto.with_supernodal(true);
    let sym_simp = sym_auto.with_supernodal(false);

    if !sym_super.uses_supernodal() || sym_simp.uses_supernodal() {
        return Err(format!(
            "SparseCholesky supernodal toggle mismatch for {case_name}"
        ));
    }

    let num_supernodes = sym_super.num_supernodes();
    let avg_supernode_width = sym_super.avg_supernode_width();
    let max_supernode_width = sym_super.max_supernode_width();
    let nnz_l = sym_super.l_nnz();

    // 1. Forced-simplicial benchmark
    let mut ws_simp = SparseCholeskyWorkspace::<f64, u32>::from_symbolic(sym_simp.clone());
    let mut buf_simp = MemBuffer::new(
        sym_simp
            .factor_scratch_req::<f64>(exec)
            .or(sym_simp.solve_scratch_req::<f64>(1, exec)),
    );

    let simplicial_factor_ms = measure_median_ms(1, reps, || {
        let chol = ws_simp
            .factor(mat.as_view(), (exec, MemStack::new(&mut buf_simp)))
            .map_err(|e| format!("SparseCholesky simplicial factor ({case_name}): {e}"))?;
        black_box(chol.nnz_l());
        Ok(())
    })?;

    let chol_simp = ws_simp
        .current()
        .ok_or_else(|| "missing simplicial SparseCholesky factor".to_string())?;
    let mut x_simp = vec![0.0_f64; dim];

    let simplicial_solve_ms = measure_median_ms(2, solve_reps, || {
        x_simp.copy_from_slice(&b);
        chol_simp
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x_simp),
                exec,
                MemStack::new(&mut buf_simp),
            )
            .map_err(|e| format!("SparseCholesky simplicial solve ({case_name}): {e}"))?;
        black_box(x_simp[0]);
        Ok(())
    })?;

    let simplicial_backward_error = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x_simp),
    )
    .map_err(|e| format!("SparseCholesky simplicial berr ({case_name}): {e}"))?;

    if !simplicial_backward_error.is_finite() || simplicial_backward_error >= 1e-12 {
        return Err(format!(
            "SparseCholesky simplicial ({case_name}) backward error {simplicial_backward_error:.3e} >= 1e-12"
        ));
    }

    // 2. Supernodal BLAS-3 benchmark
    let mut ws_super = SparseCholeskyWorkspace::<f64, u32>::from_symbolic(sym_super.clone());
    let mut buf_super = MemBuffer::new(
        sym_super
            .factor_scratch_req::<f64>(exec)
            .or(sym_super.solve_scratch_req::<f64>(1, exec)),
    );

    let supernodal_factor_ms = measure_median_ms(1, reps, || {
        let chol = ws_super
            .factor(mat.as_view(), (exec, MemStack::new(&mut buf_super)))
            .map_err(|e| format!("SparseCholesky supernodal factor ({case_name}): {e}"))?;
        black_box(chol.nnz_l());
        Ok(())
    })?;

    let chol_super = ws_super
        .current()
        .ok_or_else(|| "missing supernodal SparseCholesky factor".to_string())?;
    let mut x_super = vec![0.0_f64; dim];

    let supernodal_solve_ms = measure_median_ms(2, solve_reps, || {
        x_super.copy_from_slice(&b);
        chol_super
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x_super),
                exec,
                MemStack::new(&mut buf_super),
            )
            .map_err(|e| format!("SparseCholesky supernodal solve ({case_name}): {e}"))?;
        black_box(x_super[0]);
        Ok(())
    })?;

    let supernodal_backward_error = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x_super),
    )
    .map_err(|e| format!("SparseCholesky supernodal berr ({case_name}): {e}"))?;

    if !supernodal_backward_error.is_finite() || supernodal_backward_error >= 1e-12 {
        return Err(format!(
            "SparseCholesky supernodal ({case_name}) backward error {supernodal_backward_error:.3e} >= 1e-12"
        ));
    }

    let factor_speedup = simplicial_factor_ms / supernodal_factor_ms.max(1e-9);

    Ok(SparseCholeskyRow {
        case_name,
        nrows: dim,
        nnz_a: mat.nnz(),
        nnz_l,
        num_supernodes,
        avg_supernode_width,
        max_supernode_width,
        simplicial_factor_ms,
        supernodal_factor_ms,
        factor_speedup,
        simplicial_solve_ms,
        supernodal_solve_ms,
        simplicial_backward_error,
        supernodal_backward_error,
    })
}

fn bench_sparse_cholesky_cases(
    quick: bool,
    exec: Executor<'_>,
    suitesparse_dir: Option<&Path>,
) -> Result<Vec<SparseCholeskyRow>, String> {
    let mut rows = Vec::new();

    let mesh12 = build_3d_laplacian_spd(12, 12, 12)?;
    rows.push(bench_sparse_cholesky_case(
        "3D 12x12x12 Laplacian".to_string(),
        &mesh12,
        quick,
        exec,
    )?);

    if !quick {
        let mesh16 = build_3d_laplacian_spd(16, 16, 16)?;
        rows.push(bench_sparse_cholesky_case(
            "3D 16x16x16 Laplacian".to_string(),
            &mesh16,
            quick,
            exec,
        )?);
    }

    if let Some(dir) = suitesparse_dir {
        let bcsstk16 = load_bcsstk16(dir)?;
        rows.push(bench_sparse_cholesky_case(
            "SuiteSparse bcsstk16".to_string(),
            &bcsstk16,
            quick,
            exec,
        )?);
    }

    Ok(rows)
}

fn bench_sparse_qr_cases(quick: bool) -> Result<Vec<SparseQrRow>, String> {
    let (nx, ny) = (20usize, 20usize);
    let mat = build_overdetermined_2d_mesh_qr(nx, ny)?;
    let (nrows, ncols) = (mat.nrows(), mat.ncols());
    let reps = if quick { 3 } else { 5 };
    let solve_reps = if quick { 5 } else { 11 };

    let x_true: Vec<f64> = (0..ncols)
        .map(|i| 0.8 + (((i * 7 + 3) % 13) as f64 - 6.0) * 0.09)
        .collect();
    let mut rhs = vec![0.0_f64; nrows];

    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut rhs),
        Accum::Replace,
        1.0,
    )
    .map_err(|e| format!("SparseQr rhs spmv: {e}"))?;

    let rhs_norm = rhs
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let x_true_norm = x_true
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);

    let t_sym = Instant::now();
    let sym = SymbolicSparseQr::analyze(mat.pattern())
        .map_err(|e| format!("SymbolicSparseQr::analyze: {e}"))?;
    let analyze_ms = t_sym.elapsed().as_secs_f64() * 1e3;

    let mut ws = SparseQrWorkspace::<f64>::new();

    let factor_ms = measure_median_ms(1, reps, || {
        let qr = ws
            .factor_with_symbolic(mat.as_view(), &sym)
            .map_err(|e| format!("SparseQrWorkspace::factor_with_symbolic: {e}"))?;
        black_box(qr.r_nnz());
        Ok(())
    })?;

    let qr = ws
        .current()
        .ok_or_else(|| "missing SparseQr factor".to_string())?;
    if !qr.is_full_rank() {
        return Err(format!(
            "SparseQr expected full rank {ncols}, got {}",
            qr.rank()
        ));
    }

    let mut x = vec![0.0_f64; ncols];
    let mut last_res_norm = 0.0_f64;

    let solve_ms = measure_median_ms(2, solve_reps, || {
        last_res_norm = qr
            .solve_into(&rhs, &mut x)
            .map_err(|e| format!("SparseQr::solve_into: {e}"))?;
        black_box(x[0]);
        Ok(())
    })?;

    let rel_residual = last_res_norm / rhs_norm;
    let sol_diff_norm = x
        .iter()
        .zip(&x_true)
        .map(|(&xi, &ti)| (xi - ti) * (xi - ti))
        .sum::<f64>()
        .sqrt();
    let rel_sol_error = sol_diff_norm / x_true_norm;

    if !rel_residual.is_finite()
        || rel_residual > 1e-12
        || !rel_sol_error.is_finite()
        || rel_sol_error > 1e-12
    {
        return Err(format!(
            "SparseQr verification failed: rel_res={rel_residual:.3e}, rel_sol_err={rel_sol_error:.3e}"
        ));
    }

    Ok(vec![SparseQrRow {
        case_name: format!("2D mesh overdetermined {nrows}x{ncols}"),
        nrows,
        ncols,
        nnz_a: mat.nnz(),
        nnz_r: qr.r_nnz(),
        num_fronts: sym.num_fronts(),
        num_reflectors: qr.num_reflectors(),
        analyze_ms,
        factor_ms,
        solve_ms,
        rel_residual,
        rel_sol_error,
    }])
}

// ============================================================================
// Suite 4: Krylov (BlockGmres vs 8x Single-RHS Gmres)
// ============================================================================

fn build_2d_convection_diffusion_csr(
    nx: usize,
    ny: usize,
) -> Result<CompressedMat<f64, u32>, String> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 5);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = 0.25_f64;

            // Diffusion + upwind convection (strictly diagonally dominant, non-symmetric).
            if x > 0 {
                coo.push(u, u - 1, -1.4);
                diag += 1.4;
            } else {
                diag += 1.0;
            }
            if x + 1 < nx {
                coo.push(u, u + 1, -0.7);
                diag += 1.0;
            } else {
                diag += 1.0;
            }
            if y > 0 {
                coo.push(u, u - nx, -1.3);
                diag += 1.3;
            } else {
                diag += 1.0;
            }
            if y + 1 < ny {
                coo.push(u, u + nx, -0.75);
                diag += 1.0;
            } else {
                diag += 1.0;
            }

            coo.push(u, u, diag);
        }
    }

    let (csr, _) = coo
        .compile_csr()
        .map_err(|e| format!("compile 2D convection-diffusion CSR: {e}"))?;

    Ok(csr)
}

fn max_col_rel_residual(
    csr: &CompressedMat<f64, u32>,
    x: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
) -> Result<f64, String> {
    let (n, nrhs) = b.shape();
    let mut resid = Mat::<f64>::from_fn(n, nrhs, |r, c| b[(r, c)]);

    spmm(
        csr.as_view(),
        ConjTrans::NoTrans,
        x,
        resid.view_mut(),
        Accum::Add,
        -1.0,
    )
    .map_err(|e| format!("Krylov residual spmm: {e}"))?;

    let mut max_rel = 0.0_f64;

    for c in 0..nrhs {
        let mut r_sq = 0.0_f64;
        let mut b_sq = 0.0_f64;

        for r in 0..n {
            let rv = resid[(r, c)];
            let bv = b[(r, c)];
            r_sq += rv * rv;
            b_sq += bv * bv;
        }

        let rel = r_sq.sqrt() / b_sq.sqrt().max(f64::MIN_POSITIVE);
        if rel > max_rel {
            max_rel = rel;
        }
    }

    Ok(max_rel)
}

fn run_krylov_suite(quick: bool, exec: Executor<'_>) -> Result<Vec<KrylovRow>, String> {
    let (nx, ny) = if quick { (30, 30) } else { (40, 40) };
    let nrhs = 8usize;
    let reps = if quick { 3 } else { 5 };
    let csr = build_2d_convection_diffusion_csr(nx, ny)?;
    let n = csr.nrows();

    let precond = Ilu0Preconditioner::factor(csr.as_view())
        .map_err(|e| format!("Ilu0Preconditioner::factor: {e}"))?;

    // 8 linearly independent spatial modes as ground-truth RHS columns.
    let x_true = Mat::from_fn(n, nrhs, |idx, col| {
        let x = idx % nx;
        let y = idx / nx;
        let kx = (col + 1) as f64 * std::f64::consts::PI / (nx as f64 + 1.0);
        let ky = (col + 2) as f64 * std::f64::consts::PI / (ny as f64 + 1.0);
        let wave = (kx * (x as f64 + 1.0)).sin() * (ky * (y as f64 + 1.0)).cos();
        let bias = (((idx * (col + 3) + 5) % 19) as f64 - 9.0) * 0.03;
        wave + bias
    });

    let mut b_mat = Mat::<f64>::zeros(n, nrhs);
    spmm(
        csr.as_view(),
        ConjTrans::NoTrans,
        x_true.view(),
        b_mat.view_mut(),
        Accum::Replace,
        1.0,
    )
    .map_err(|e| format!("Krylov RHS spmm: {e}"))?;

    let b_cols: Vec<Vec<f64>> = (0..nrhs)
        .map(|c| (0..n).map(|r| b_mat[(r, c)]).collect())
        .collect();

    // 1. 8x single-RHS Gmres
    let single_opts = IterativeOptions::<f64>::default()
        .with_rtol(1e-10)
        .with_restart(30)
        .with_max_iterations(400);
    let mut sbuf = MemBuffer::new(Gmres::scratch_req(
        &csr,
        &precond,
        single_opts.restart,
        exec,
    ));
    let mut x_single = Mat::<f64>::zeros(n, nrhs);
    let mut x_col = vec![0.0_f64; n];
    let mut gmres_total_iters = 0usize;

    let gmres_8x_ms = measure_median_ms(1, reps, || {
        gmres_total_iters = 0;

        for (c, rhs_col) in b_cols.iter().enumerate() {
            x_col.fill(0.0);
            let outcome = Gmres::solve_in_place(
                &csr,
                &precond,
                VectorView::from_slice(rhs_col),
                VectorViewMut::from_slice(&mut x_col),
                single_opts,
                exec,
                MemStack::new(&mut sbuf),
            )
            .map_err(|e| format!("Gmres col {c}: {e}"))?;

            if !outcome.is_converged() {
                return Err(format!("Gmres col {c} failed to converge: {outcome:?}"));
            }

            gmres_total_iters += outcome.iterations();
            for (r, &val) in x_col.iter().enumerate() {
                x_single[(r, c)] = val;
            }
        }

        black_box(x_single[(0, 0)]);
        Ok(())
    })?;

    let gmres_max_rel_res = max_col_rel_residual(&csr, x_single.view(), b_mat.view())?;
    if !gmres_max_rel_res.is_finite() || gmres_max_rel_res > 1e-9 {
        return Err(format!(
            "8x Gmres residual too high: {gmres_max_rel_res:.3e}"
        ));
    }

    // 2. BlockGmres (nrhs = 8)
    let block_opts = IterativeOptions::<f64>::default()
        .with_rtol(1e-10)
        .with_restart(20)
        .with_max_iterations(200);
    let mut bbuf = MemBuffer::new(BlockGmres::scratch_req(
        &csr,
        &precond,
        nrhs,
        block_opts.restart,
        exec,
    ));
    let mut x_block = Mat::<f64>::zeros(n, nrhs);
    let mut block_gmres_iters = 0usize;
    let mut block_gmres_deflated = 0usize;

    let block_gmres_ms = measure_median_ms(1, reps, || {
        x_block.resize_zeros(n, nrhs);
        let outcome = BlockGmres::solve_in_place(
            &csr,
            &precond,
            b_mat.view(),
            x_block.view_mut(),
            block_opts,
            exec,
            MemStack::new(&mut bbuf),
        )
        .map_err(|e| format!("BlockGmres: {e}"))?;

        if !outcome.is_converged() {
            return Err(format!("BlockGmres failed to converge: {outcome:?}"));
        }

        block_gmres_iters = outcome.iterations();
        block_gmres_deflated = outcome.deflated_columns();
        black_box(x_block[(0, 0)]);
        Ok(())
    })?;

    let block_gmres_max_rel_res = max_col_rel_residual(&csr, x_block.view(), b_mat.view())?;
    if !block_gmres_max_rel_res.is_finite() || block_gmres_max_rel_res > 1e-9 {
        return Err(format!(
            "BlockGmres residual too high: {block_gmres_max_rel_res:.3e}"
        ));
    }

    let speedup = gmres_8x_ms / block_gmres_ms.max(1e-9);

    Ok(vec![KrylovRow {
        case_name: format!("2D {nx}x{ny} convection-diffusion (ILU0)"),
        nrows: n,
        nnz_a: csr.nnz(),
        nrhs,
        gmres_8x_ms,
        gmres_total_iters,
        gmres_max_rel_res,
        block_gmres_ms,
        block_gmres_iters,
        block_gmres_deflated,
        block_gmres_max_rel_res,
        speedup,
    }])
}

// ============================================================================
// Suite 5: Metal Batched Dense LU & Batched Taped Sparse LU
// ============================================================================

fn build_batched_dense_real(batch: usize, n: usize, nrhs: usize) -> (Vec<f64>, Vec<f64>) {
    let nn = n * n;
    let nr = n * nrhs;
    let mut mats = vec![0.0_f64; batch * nn];
    let mut rhs = vec![0.0_f64; batch * nr];

    for lane in 0..batch {
        let pert = 0.02 * ((lane % 17) as f64 - 8.0) / 8.0;
        let a_lane = &mut mats[lane * nn..(lane + 1) * nn];

        for r in 0..n {
            for c in 0..n {
                a_lane[r * n + c] = if r == c {
                    6.0 + (r % 7) as f64 * 0.25 + pert * (1.0 + 0.03 * r as f64)
                } else {
                    (((r * 13 + c * 19 + lane) % 17) as f64 - 8.0) * 0.025
                };
            }
        }

        let b_lane = &mut rhs[lane * nr..(lane + 1) * nr];
        for col in 0..nrhs {
            let x_col: Vec<f64> = (0..n)
                .map(|r| 0.5 + (((r + col * 3 + lane) % 11) as f64 - 5.0) * 0.1)
                .collect();

            for r in 0..n {
                let mut sum = 0.0_f64;
                for (c, &xv) in x_col.iter().enumerate() {
                    sum = a_lane[r * n + c].mul_add(xv, sum);
                }
                b_lane[col * n + r] = sum;
            }
        }
    }

    (mats, rhs)
}

fn build_batched_dense_complex(
    batch: usize,
    n: usize,
    nrhs: usize,
) -> (Vec<Complex64>, Vec<Complex64>) {
    let nn = n * n;
    let nr = n * nrhs;
    let mut mats = vec![Complex64::new(0.0, 0.0); batch * nn];
    let mut rhs = vec![Complex64::new(0.0, 0.0); batch * nr];

    for lane in 0..batch {
        let pert = 0.02 * ((lane % 17) as f64 - 8.0) / 8.0;
        let a_lane = &mut mats[lane * nn..(lane + 1) * nn];

        for r in 0..n {
            for c in 0..n {
                a_lane[r * n + c] = if r == c {
                    Complex64::new(
                        6.0 + (r % 7) as f64 * 0.25 + pert,
                        0.4 + 0.03 * (lane % 13) as f64,
                    )
                } else {
                    let re = (((r * 13 + c * 19 + lane) % 17) as f64 - 8.0) * 0.02;
                    let im = (((r * 7 + c * 11 + lane) % 13) as f64 - 6.0) * 0.015;
                    Complex64::new(re, im)
                };
            }
        }

        let b_lane = &mut rhs[lane * nr..(lane + 1) * nr];
        for col in 0..nrhs {
            let x_col: Vec<Complex64> = (0..n)
                .map(|r| {
                    Complex64::new(
                        0.6 + (((r + col * 3 + lane) % 11) as f64 - 5.0) * 0.08,
                        -0.2 + (((r * 5 + col + lane) % 9) as f64 - 4.0) * 0.07,
                    )
                })
                .collect();

            for r in 0..n {
                let mut sum = Complex64::new(0.0, 0.0);
                for (c, &xv) in x_col.iter().enumerate() {
                    sum = Arithmetic::mul_add(a_lane[r * n + c], xv, sum);
                }
                b_lane[col * n + r] = sum;
            }
        }
    }

    (mats, rhs)
}

fn max_batch_dense_rel_residual<T: KernelScalar<Real = f64>>(
    batch: usize,
    n: usize,
    nrhs: usize,
    mats: &[T],
    rhs: &[T],
    sol: &[T],
) -> f64 {
    let nn = n * n;
    let nr = n * nrhs;
    let mut worst = 0.0_f64;

    for lane in 0..batch {
        let a_lane = &mats[lane * nn..(lane + 1) * nn];
        let b_lane = &rhs[lane * nr..(lane + 1) * nr];
        let x_lane = &sol[lane * nr..(lane + 1) * nr];

        let mut a_inf = 0.0_f64;
        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for c in 0..n {
                row_sum += a_lane[r * n + c].abs();
            }
            if row_sum > a_inf {
                a_inf = row_sum;
            }
        }

        for col in 0..nrhs {
            let mut r_inf = 0.0_f64;
            let mut x_inf = 0.0_f64;
            let mut b_inf = 0.0_f64;

            for r in 0..n {
                let mut ax = T::ZERO;
                for c in 0..n {
                    ax = Arithmetic::mul_add(a_lane[r * n + c], x_lane[col * n + c], ax);
                }

                let bv = b_lane[col * n + r];
                let xv = x_lane[col * n + r];
                r_inf = r_inf.max((ax - bv).abs());
                x_inf = x_inf.max(xv.abs());
                b_inf = b_inf.max(bv.abs());
            }

            let denom = (a_inf * x_inf + b_inf).max(f64::MIN_POSITIVE);
            let rel = r_inf / denom;
            if rel > worst {
                worst = rel;
            }
        }
    }

    worst
}

fn build_taped_sparse_real(n: usize, pert: f64) -> Result<CompressedMat<f64, u32>, String> {
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 4 + 8);

    for i in 0..n {
        coo.push(
            i,
            i,
            4.5 + 0.08 * (i as f64) + pert * (1.0 + 0.15 * (i as f64)),
        );
        if i + 1 < n {
            coo.push(i, i + 1, -1.05 + 0.03 * pert);
            coo.push(i + 1, i, -0.85 - 0.02 * pert);
        }
    }

    if n >= 8 {
        coo.push(0, n - 1, 0.30);
        coo.push(n - 1, 0, -0.35);
        coo.push(1, n - 2, -0.22 + 0.02 * pert);
        coo.push(n - 2, 1, 0.18 - 0.02 * pert);
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile taped sparse CSC: {e}"))?;

    Ok(mat)
}

fn max_batch_sparse_rel_residual<T: KernelScalar<Real = f64>>(
    mats: &[CompressedMat<T, u32>],
    nrhs: usize,
    rhs_orig: &[T],
    sol_batch: &[T],
) -> Result<f64, String> {
    let batch = mats.len();
    let n = mats[0].nrows();
    let nr = n * nrhs;
    let mut ax = vec![T::ZERO; n];
    let mut worst = 0.0_f64;

    for (lane, mat) in mats.iter().enumerate().take(batch) {
        let mut a_inf = 0.0_f64;
        for c in 0..n {
            let (_rows, vals) = mat.as_view().lane(c);
            let col_sum: f64 = vals.iter().copied().map(Magnitude::abs).sum();
            if col_sum > a_inf {
                a_inf = col_sum;
            }
        }

        for col in 0..nrhs {
            let offset = lane * nr + col * n;
            let x_slice = &sol_batch[offset..offset + n];
            let b_slice = &rhs_orig[offset..offset + n];

            spmv(
                mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(x_slice),
                VectorViewMut::from_slice(&mut ax),
                Accum::Replace,
                T::ONE,
            )
            .map_err(|e| format!("batched sparse residual spmv: {e}"))?;

            let mut r_inf = 0.0_f64;
            let mut x_inf = 0.0_f64;
            let mut b_inf = 0.0_f64;

            for i in 0..n {
                r_inf = r_inf.max((ax[i] - b_slice[i]).abs());
                x_inf = x_inf.max(x_slice[i].abs());
                b_inf = b_inf.max(b_slice[i].abs());
            }

            let denom = (a_inf * x_inf + b_inf).max(f64::MIN_POSITIVE);
            let rel = r_inf / denom;
            if rel > worst {
                worst = rel;
            }
        }
    }

    Ok(worst)
}

fn run_metal_suite(quick: bool) -> Result<(Vec<MetalDenseLuRow>, Vec<MetalTapedLuRow>), String> {
    let batch = 64usize;
    let n = 32usize;
    let dense_nrhs = 4usize;
    let reps = if quick { 3 } else { 7 };

    // ------------------------------------------------------------------------
    // 5a. MetalBatchedDenseLu (batch = 64, N = 32, nrhs = 4)
    // ------------------------------------------------------------------------
    let mut dense_rows = Vec::new();
    let dense_engine = MetalBatchedDenseLu::new();
    let (mats_f64, rhs_f64) = build_batched_dense_real(batch, n, dense_nrhs);
    let (mats_c64, rhs_c64) = build_batched_dense_complex(batch, n, dense_nrhs);
    let mut ok_lanes = vec![false; batch];

    for (prec_name, prec, tol) in [
        ("Fp32", BatchedDensePrecision::Fp32, 1e-4),
        ("DoubleSingle", BatchedDensePrecision::DoubleSingle, 1e-11),
    ] {
        let mut rhs_work = vec![0.0_f64; rhs_f64.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_f64);
            let rep = dense_engine
                .factor_and_solve_f64(
                    n,
                    dense_nrhs,
                    batch,
                    &mats_f64,
                    &mut rhs_work,
                    prec,
                    1e-12,
                    &mut ok_lanes,
                )
                .map_err(|e| format!("MetalBatchedDenseLu f64 {prec_name}: {e}"))?;
            black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep = last_report.ok_or_else(|| "missing MetalBatchedDenseLu report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "MetalBatchedDenseLu f64 {prec_name}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual =
            max_batch_dense_rel_residual(batch, n, dense_nrhs, &mats_f64, &rhs_f64, &rhs_work);
        if !max_rel_residual.is_finite() || max_rel_residual > tol {
            return Err(format!(
                "MetalBatchedDenseLu f64 {prec_name} residual {max_rel_residual:.3e} > {tol:.1e}"
            ));
        }

        dense_rows.push(MetalDenseLuRow {
            scalar: "f64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs: dense_nrhs,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    for (prec_name, prec) in [
        ("Complex32", BatchedDenseComplexPrecision::Complex32),
        (
            "DoubleSingleComplex",
            BatchedDenseComplexPrecision::DoubleSingleComplex,
        ),
    ] {
        let mut rhs_work = vec![Complex64::new(0.0, 0.0); rhs_c64.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_c64);
            let rep = dense_engine
                .solve_batch_complex_with_precision(
                    n,
                    dense_nrhs,
                    batch,
                    &mats_c64,
                    &mut rhs_work,
                    prec,
                    1e-12,
                    &mut ok_lanes,
                )
                .map_err(|e| format!("MetalBatchedDenseLu Complex64 {prec_name}: {e}"))?;
            let _ = black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep =
            last_report.ok_or_else(|| "missing MetalBatchedDenseLu complex report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "MetalBatchedDenseLu Complex64 {prec_name}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual =
            max_batch_dense_rel_residual(batch, n, dense_nrhs, &mats_c64, &rhs_c64, &rhs_work);
        if !max_rel_residual.is_finite() || max_rel_residual > 1e-11 {
            return Err(format!(
                "MetalBatchedDenseLu Complex64 {prec_name} residual {max_rel_residual:.3e} > 1e-11"
            ));
        }

        dense_rows.push(MetalDenseLuRow {
            scalar: "Complex64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs: dense_nrhs,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    // ------------------------------------------------------------------------
    // 5b. BatchedTapedLu (batch = 64, N = 32, single- & multi-RHS real & complex)
    // ------------------------------------------------------------------------
    let mut taped_rows = Vec::new();
    let nominal = build_taped_sparse_real(n, 0.0)?;
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view())
        .map_err(|e| format!("BatchRefactorTape::compile_from_sparse: {e}"))?;
    let pattern_slots = tape
        .map_pattern_slots(nominal.pattern())
        .map_err(|e| format!("BatchRefactorTape::map_pattern_slots: {e}"))?;
    let tape_slots = tape.num_slots();
    let stride = batch;

    let mut real_mats = Vec::with_capacity(batch);
    let mut complex_mats = Vec::with_capacity(batch);

    for lane in 0..batch {
        let pert = 0.015 * ((lane % 23) as f64 - 11.0) / 11.0;
        let rmat = build_taped_sparse_real(n, pert)?;
        let omega = 0.12 + 0.015 * (lane as f64);
        let mut cvals = Vec::with_capacity(rmat.nnz());

        for col in 0..n {
            let (row_idxs, col_vals) = rmat.as_view().lane(col);
            for (&r_u32, &g) in row_idxs.iter().zip(col_vals) {
                let im = if (r_u32 as usize) == col {
                    omega
                } else {
                    0.04 * g
                };
                cvals.push(Complex64::new(g, im));
            }
        }

        let cmat = CompressedMat::from_pattern_and_values(rmat.pattern().clone(), cvals)
            .map_err(|e| format!("build complex taped sparse matrix: {e}"))?;
        real_mats.push(rmat);
        complex_mats.push(cmat);
    }

    let mut slots_real = vec![0.0_f64; tape_slots * stride];
    let real_val_refs: Vec<&[f64]> = real_mats.iter().map(CompressedMat::values).collect();
    tape.scatter_compressed_batch(&pattern_slots, &real_val_refs, &mut slots_real, stride)
        .map_err(|e| format!("scatter real taped batch: {e}"))?;

    let mut slots_re = vec![0.0_f64; tape_slots * stride];
    let mut slots_im = vec![0.0_f64; tape_slots * stride];
    let complex_val_refs: Vec<&[Complex64]> =
        complex_mats.iter().map(CompressedMat::values).collect();
    tape.scatter_compressed_batch_complex(
        &pattern_slots,
        &complex_val_refs,
        &mut slots_re,
        &mut slots_im,
        stride,
    )
    .map_err(|e| format!("scatter complex taped batch: {e}"))?;

    let taped_lu = BatchedTapedLu::new(tape);

    for (nrhs, prec_name, prec) in [
        (1usize, "Fp32", BatchedTapedPrecision::Fp32),
        (1usize, "DoubleSingle", BatchedTapedPrecision::DoubleSingle),
        (4usize, "DoubleSingle", BatchedTapedPrecision::DoubleSingle),
    ] {
        let mut rhs_orig = vec![0.0_f64; batch * nrhs * n];
        let mut b_tmp = vec![0.0_f64; n];

        for (lane, mat) in real_mats.iter().enumerate() {
            for col in 0..nrhs {
                let x_true: Vec<f64> = (0..n)
                    .map(|i| 0.7 + (((i + col * 5 + lane) % 13) as f64 - 6.0) * 0.08)
                    .collect();
                spmv(
                    mat.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&x_true),
                    VectorViewMut::from_slice(&mut b_tmp),
                    Accum::Replace,
                    1.0,
                )
                .map_err(|e| format!("taped real RHS spmv: {e}"))?;
                let off = (lane * nrhs + col) * n;
                rhs_orig[off..off + n].copy_from_slice(&b_tmp);
            }
        }

        let mut rhs_work = vec![0.0_f64; rhs_orig.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_orig);
            let rep = taped_lu
                .solve_batch_multi_rhs(
                    &slots_real,
                    &mut rhs_work,
                    batch,
                    stride,
                    nrhs,
                    prec,
                    DEFAULT_TAPE_MIN_PIVOT,
                    &mut ok_lanes,
                )
                .map_err(|e| format!("BatchedTapedLu f64 {prec_name} nrhs={nrhs}: {e}"))?;
            black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep = last_report.ok_or_else(|| "missing BatchedTapedLu real report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "BatchedTapedLu f64 {prec_name} nrhs={nrhs}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual =
            max_batch_sparse_rel_residual(&real_mats, nrhs, &rhs_orig, &rhs_work)?;
        if !max_rel_residual.is_finite() || max_rel_residual > 1e-11 {
            return Err(format!(
                "BatchedTapedLu f64 {prec_name} nrhs={nrhs} residual {max_rel_residual:.3e} > 1e-11"
            ));
        }

        taped_rows.push(MetalTapedLuRow {
            scalar: "f64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs,
            tape_slots,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            refined_lanes: rep.refined_lanes,
            fallback_lanes: rep.fallback_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    for (nrhs, prec_name, prec) in [
        (1usize, "Complex32", BatchedTapedComplexPrecision::Complex32),
        (
            1usize,
            "DoubleSingleComplex",
            BatchedTapedComplexPrecision::DoubleSingleComplex,
        ),
        (
            4usize,
            "DoubleSingleComplex",
            BatchedTapedComplexPrecision::DoubleSingleComplex,
        ),
    ] {
        let mut rhs_orig = vec![Complex64::new(0.0, 0.0); batch * nrhs * n];
        let mut b_tmp = vec![Complex64::new(0.0, 0.0); n];

        for (lane, mat) in complex_mats.iter().enumerate() {
            for col in 0..nrhs {
                let x_true: Vec<Complex64> = (0..n)
                    .map(|i| {
                        Complex64::new(
                            0.7 + (((i + col * 5 + lane) % 13) as f64 - 6.0) * 0.08,
                            -0.25 + (((i * 3 + col + lane) % 11) as f64 - 5.0) * 0.06,
                        )
                    })
                    .collect();
                spmv(
                    mat.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&x_true),
                    VectorViewMut::from_slice(&mut b_tmp),
                    Accum::Replace,
                    Complex64::new(1.0, 0.0),
                )
                .map_err(|e| format!("taped complex RHS spmv: {e}"))?;
                let off = (lane * nrhs + col) * n;
                rhs_orig[off..off + n].copy_from_slice(&b_tmp);
            }
        }

        let mut rhs_work = vec![Complex64::new(0.0, 0.0); rhs_orig.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_orig);
            let rep = if nrhs == 1 {
                taped_lu.solve_batch_complex(
                    &slots_re,
                    &slots_im,
                    &mut rhs_work,
                    batch,
                    stride,
                    prec,
                    DEFAULT_TAPE_MIN_PIVOT,
                    &mut ok_lanes,
                )
            } else {
                taped_lu.solve_batch_complex_multi_rhs(
                    &slots_re,
                    &slots_im,
                    &mut rhs_work,
                    batch,
                    stride,
                    nrhs,
                    prec,
                    DEFAULT_TAPE_MIN_PIVOT,
                    &mut ok_lanes,
                )
            }
            .map_err(|e| format!("BatchedTapedLu Complex64 {prec_name} nrhs={nrhs}: {e}"))?;
            let _ = black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep = last_report.ok_or_else(|| "missing BatchedTapedLu complex report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "BatchedTapedLu Complex64 {prec_name} nrhs={nrhs}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual =
            max_batch_sparse_rel_residual(&complex_mats, nrhs, &rhs_orig, &rhs_work)?;
        if !max_rel_residual.is_finite() || max_rel_residual > 1e-11 {
            return Err(format!(
                "BatchedTapedLu Complex64 {prec_name} nrhs={nrhs} residual {max_rel_residual:.3e} > 1e-11"
            ));
        }

        taped_rows.push(MetalTapedLuRow {
            scalar: "Complex64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs,
            tape_slots,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            refined_lanes: rep.refined_lanes,
            fallback_lanes: rep.fallback_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    Ok((dense_rows, taped_rows))
}

// ============================================================================
// Markdown Report Printing
// ============================================================================

fn print_host_header(host: &HostInfo) {
    let simd = host.simd_features.join(", ");
    let metal = host.metal_device.as_deref().map_or_else(
        || "unavailable (CPU fallback)".to_string(),
        |d| format!("available ({d})"),
    );
    let blas = host
        .blas_ref_backend
        .as_deref()
        .unwrap_or("disabled (enable --features accelerate or --features openblas)");

    println!("# Gemmstone Cross-Architecture Benchmark Report");
    println!();
    println!("| Field | Value |");
    println!("| --- | --- |");
    println!("| Platform | `{}/{}` |", host.os, host.arch);
    println!("| CPU | {} |", host.cpu_brand);
    println!(
        "| Cores | {} logical / {} physical ({} fast, {} eff) |",
        host.total_cpus, host.physical_cores, host.fast_cores, host.efficiency_cores
    );
    println!("| SIMD / Matrix ISA | `{simd}` |");
    println!("| Metal GPU | {metal} |");
    println!("| Reference BLAS | {blas} |");
    println!(
        "| Benchmark Config | `threads={}`, `quick={}` |",
        host.threads_used, host.quick
    );
    println!();
}

fn print_gemm_table(rows: &[GemmRow]) {
    if rows.is_empty() {
        return;
    }

    println!("## 1. GEMM Throughput");
    println!();
    println!("| Scalar | N | Backend | Median (ms) | GFLOP/s | Rel Error |");
    println!("| --- | ---: | --- | ---: | ---: | ---: |");

    for r in rows {
        println!(
            "| `{}` | {} | {} | {:.3} | {:.2} | {:.2e} |",
            r.scalar, r.n, r.backend, r.median_ms, r.gflops, r.rel_error
        );
    }

    println!();
}

fn print_dense_table(rows: &[DenseRow]) {
    if rows.is_empty() {
        return;
    }

    println!("## 2. Dense Factorizations & `expm` (`f64`)");
    println!();
    println!("| Op | N | Threads | Median (ms) | GFLOP/s | Metric | Error |");
    println!("| --- | ---: | ---: | ---: | ---: | --- | ---: |");

    for r in rows {
        let gflops = r
            .gflops
            .map_or_else(|| "-".to_string(), |g| format!("{g:.2}"));
        println!(
            "| `{}` | {} | {} | {:.3} | {} | `{}` | {:.2e} |",
            r.op, r.n, r.threads, r.median_ms, gflops, r.error_metric, r.error_value
        );
    }

    println!();
}

fn print_sparse_tables(
    lu_rows: &[SparseLuRow],
    chol_rows: &[SparseCholeskyRow],
    qr_rows: &[SparseQrRow],
) {
    if !lu_rows.is_empty() {
        println!("## 3a. Sparse LU (`factor` / zero-alloc `refactor` / `solve`)");
        println!();
        println!(
            "| Case | N | nnz(A) | nnz(L+U) | Analyze (ms) | Factor (ms) | Refactor (ms) | Solve (ms) | Backward Err |"
        );
        println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

        for r in lu_rows {
            println!(
                "| {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2e} |",
                r.case_name,
                r.nrows,
                r.nnz_a,
                r.nnz_lu,
                r.analyze_ms,
                r.factor_ms,
                r.refactor_ms,
                r.solve_ms,
                r.backward_error
            );
        }

        println!();
    }

    if !chol_rows.is_empty() {
        println!("## 3b. Sparse Cholesky (Supernodal BLAS-3 vs Forced Simplicial)");
        println!();
        println!(
            "| Case | N | nnz(L) | Snodes (avg/max w) | Simplicial (ms) | Supernodal (ms) | Speedup | Solve Simp/Super (ms) | Berr Simp/Super |"
        );
        println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

        for r in chol_rows {
            println!(
                "| {} | {} | {} | {} ({:.1}/{}) | {:.3} | {:.3} | {:.2}x | {:.3} / {:.3} | {:.1e} / {:.1e} |",
                r.case_name,
                r.nrows,
                r.nnz_l,
                r.num_supernodes,
                r.avg_supernode_width,
                r.max_supernode_width,
                r.simplicial_factor_ms,
                r.supernodal_factor_ms,
                r.factor_speedup,
                r.simplicial_solve_ms,
                r.supernodal_solve_ms,
                r.simplicial_backward_error,
                r.supernodal_backward_error
            );
        }

        println!();
    }

    if !qr_rows.is_empty() {
        println!("## 3c. Blocked Householder Sparse QR");
        println!();
        println!(
            "| Case | Shape | nnz(A) | nnz(R) | Fronts | Analyze (ms) | Factor (ms) | Solve (ms) | Rel Residual | Rel Sol Err |"
        );
        println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

        for r in qr_rows {
            println!(
                "| {} | {}x{} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.2e} | {:.2e} |",
                r.case_name,
                r.nrows,
                r.ncols,
                r.nnz_a,
                r.nnz_r,
                r.num_fronts,
                r.analyze_ms,
                r.factor_ms,
                r.solve_ms,
                r.rel_residual,
                r.rel_sol_error
            );
        }

        println!();
    }
}

fn print_krylov_table(rows: &[KrylovRow]) {
    if rows.is_empty() {
        return;
    }

    println!("## 4. Krylov (`BlockGmres` vs `8x Gmres`)");
    println!();
    println!(
        "| Case | N | nrhs | 8x Gmres (ms / iters) | BlockGmres (ms / iters) | Speedup | Max Rel Res (8x / Block) |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");

    for r in rows {
        println!(
            "| {} | {} | {} | {:.3} ({}) | {:.3} ({}) | {:.2}x | {:.2e} / {:.2e} |",
            r.case_name,
            r.nrows,
            r.nrhs,
            r.gmres_8x_ms,
            r.gmres_total_iters,
            r.block_gmres_ms,
            r.block_gmres_iters,
            r.speedup,
            r.gmres_max_rel_res,
            r.block_gmres_max_rel_res
        );
    }

    println!();
}

fn print_metal_tables(dense_rows: &[MetalDenseLuRow], taped_rows: &[MetalTapedLuRow]) {
    if !dense_rows.is_empty() {
        println!("## 5a. `MetalBatchedDenseLu` (GPU vs CPU Fallback)");
        println!();
        println!(
            "| Scalar | Precision | Batch x N (nrhs) | Mode | Stable | Median (ms) | Max Rel Res |"
        );
        println!("| --- | --- | --- | --- | ---: | ---: | ---: |");

        for r in dense_rows {
            println!(
                "| `{}` | `{}` | {} x {} ({}) | {} | {}/{} | {:.3} | {:.2e} |",
                r.scalar,
                r.precision,
                r.batch_size,
                r.n,
                r.nrhs,
                r.mode,
                r.stable_lanes,
                r.batch_size,
                r.median_ms,
                r.max_rel_residual
            );
        }

        println!();
    }

    if !taped_rows.is_empty() {
        println!("## 5b. `BatchedTapedLu` (Single- & Multi-RHS Real & Complex)");
        println!();
        println!(
            "| Scalar | Precision | Batch x N (nrhs) | Slots | Mode | Stable (IR/FB) | Median (ms) | Max Rel Res |"
        );
        println!("| --- | --- | --- | ---: | --- | --- | ---: | ---: |");

        for r in taped_rows {
            println!(
                "| `{}` | `{}` | {} x {} ({}) | {} | {} | {}/{} ({}/{}) | {:.3} | {:.2e} |",
                r.scalar,
                r.precision,
                r.batch_size,
                r.n,
                r.nrhs,
                r.tape_slots,
                r.mode,
                r.stable_lanes,
                r.batch_size,
                r.refined_lanes,
                r.fallback_lanes,
                r.median_ms,
                r.max_rel_residual
            );
        }

        println!();
    }
}

fn run() -> Result<(), String> {
    let topo = HardwareTopology::detect();
    let cli = parse_cli(topo)?;

    if cli.show_help {
        print_usage();
        return Ok(());
    }

    let pool = ThreadPool::new(cli.threads);
    let metal_device = MetalContext::global().map(|ctx| ctx.device_name().to_string());

    let host = HostInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_brand: topo.cpu_brand.clone(),
        total_cpus: topo.total_cpus,
        physical_cores: topo.physical_cores,
        fast_cores: topo.fast_cores,
        efficiency_cores: topo.efficiency_cores,
        threads_used: pool.lanes().max(1),
        quick: cli.quick,
        simd_features: detect_simd_features(topo),
        supports_sme: topo.has_sme,
        supports_sme2: topo.has_sme2,
        supports_sme_f64: topo.supports_sme_f64(),
        metal_available: metal_device.is_some(),
        metal_device,
        blas_ref_backend: blas_ref::backend_name().map(str::to_string),
    };

    print_host_header(&host);

    let mut report = BenchmarkReport {
        host,
        gemm: Vec::new(),
        dense: Vec::new(),
        sparse_lu: Vec::new(),
        sparse_cholesky: Vec::new(),
        sparse_qr: Vec::new(),
        krylov: Vec::new(),
        metal_dense_lu: Vec::new(),
        metal_taped_lu: Vec::new(),
    };

    if cli.suite.includes(SuiteSelection::Gemm) {
        report.gemm = run_gemm_suite(cli.quick, &pool)?;
        print_gemm_table(&report.gemm);
    }

    if cli.suite.includes(SuiteSelection::Dense) {
        report.dense = run_dense_suite(cli.quick, &pool)?;
        print_dense_table(&report.dense);
    }

    if cli.suite.includes(SuiteSelection::Sparse) {
        let exec = pool.executor();
        report.sparse_lu = bench_sparse_lu_cases(cli.quick, exec)?;
        report.sparse_cholesky =
            bench_sparse_cholesky_cases(cli.quick, exec, cli.suitesparse_dir.as_deref())?;
        report.sparse_qr = bench_sparse_qr_cases(cli.quick)?;
        print_sparse_tables(
            &report.sparse_lu,
            &report.sparse_cholesky,
            &report.sparse_qr,
        );
    }

    if cli.suite.includes(SuiteSelection::Krylov) {
        report.krylov = run_krylov_suite(cli.quick, pool.executor())?;
        print_krylov_table(&report.krylov);
    }

    if cli.suite.includes(SuiteSelection::Metal) {
        let (dense_rows, taped_rows) = run_metal_suite(cli.quick)?;
        report.metal_dense_lu = dense_rows;
        report.metal_taped_lu = taped_rows;
        print_metal_tables(&report.metal_dense_lu, &report.metal_taped_lu);
    }

    if let Some(json_path) = &cli.json_path {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create parent directory `{}`: {e}",
                    parent.display()
                )
            })?;
        }

        let payload = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize benchmark JSON: {e}"))?;
        fs::write(json_path, format!("{payload}\n"))
            .map_err(|e| format!("failed to write JSON to `{}`: {e}", json_path.display()))?;
        println!(
            "Wrote machine-readable JSON report to `{}`.",
            json_path.display()
        );
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
