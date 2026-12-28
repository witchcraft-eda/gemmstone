//! Reproducible cross-architecture benchmark runner for `gemmstone`.
//!
//! Benchmarks `gemm`, `dense`, `sparse`, `krylov`, and `metal` workloads with warmup,
//! median timings, throughput/speedup summaries, numerical backward-error/residual checks,
//! Markdown stdout tables, and optional machine-readable JSON output (`--json`).
#![forbid(unsafe_code)]

mod dense;
mod gemm;
mod krylov;
mod metal;
mod report;
mod sparse;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use cauldrun_metal::MetalContext;
use cauldrun_scheduler::{HardwareTopology, ThreadPool};

use report::{
    BenchmarkReport, HostInfo, print_dense_table, print_gemm_table, print_host_header,
    print_krylov_table, print_metal_tables, print_sparse_tables, write_json_report,
};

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

fn parse_positive_usize(flag: &str, raw: &str) -> Result<usize, String> {
    let parsed = raw
        .parse::<usize>()
        .map_err(|e| format!("invalid integer for {flag} `{raw}`: {e}"))?;

    if parsed == 0 {
        return Err(format!("{flag} must be >= 1"));
    }

    Ok(parsed)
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

pub(crate) fn measure_median_ms(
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
        report.gemm = gemm::run_gemm_suite(cli.quick, &pool)?;
        print_gemm_table(&report.gemm);
    }

    if cli.suite.includes(SuiteSelection::Dense) {
        report.dense = dense::run_dense_suite(cli.quick, &pool)?;
        print_dense_table(&report.dense);
    }

    if cli.suite.includes(SuiteSelection::Sparse) {
        let exec = pool.executor();
        report.sparse_lu = sparse::bench_sparse_lu_cases(cli.quick, exec)?;
        report.sparse_cholesky =
            sparse::bench_sparse_cholesky_cases(cli.quick, exec, cli.suitesparse_dir.as_deref())?;
        report.sparse_qr = sparse::bench_sparse_qr_cases(cli.quick)?;
        print_sparse_tables(
            &report.sparse_lu,
            &report.sparse_cholesky,
            &report.sparse_qr,
        );
    }

    if cli.suite.includes(SuiteSelection::Krylov) {
        report.krylov = krylov::run_krylov_suite(cli.quick, pool.executor())?;
        print_krylov_table(&report.krylov);
    }

    if cli.suite.includes(SuiteSelection::Metal) {
        let (dense_rows, taped_rows) = metal::run_metal_suite(cli.quick)?;
        report.metal_dense_lu = dense_rows;
        report.metal_taped_lu = taped_rows;
        print_metal_tables(&report.metal_dense_lu, &report.metal_taped_lu);
    }

    if let Some(json_path) = &cli.json_path {
        write_json_report(&report, json_path)?;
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
