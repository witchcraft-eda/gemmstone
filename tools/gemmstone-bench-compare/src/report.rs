//! Benchmark report schema, Markdown table rendering, and JSON serialization.

use std::fs;
use std::path::Path;

use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct HostInfo {
    pub(crate) os: String,
    pub(crate) arch: String,
    pub(crate) cpu_brand: String,
    pub(crate) total_cpus: usize,
    pub(crate) physical_cores: usize,
    pub(crate) fast_cores: usize,
    pub(crate) efficiency_cores: usize,
    pub(crate) threads_used: usize,
    pub(crate) quick: bool,
    pub(crate) simd_features: Vec<String>,
    pub(crate) supports_sme: bool,
    pub(crate) supports_sme2: bool,
    pub(crate) supports_sme_f64: bool,
    pub(crate) metal_available: bool,
    pub(crate) metal_device: Option<String>,
    pub(crate) blas_ref_backend: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct GemmRow {
    pub(crate) scalar: String,
    pub(crate) n: usize,
    pub(crate) backend: String,
    pub(crate) threads: usize,
    pub(crate) median_ms: f64,
    pub(crate) gflops: f64,
    pub(crate) rel_error: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DenseRow {
    pub(crate) op: String,
    pub(crate) scalar: String,
    pub(crate) n: usize,
    pub(crate) threads: usize,
    pub(crate) median_ms: f64,
    pub(crate) gflops: Option<f64>,
    pub(crate) error_metric: String,
    pub(crate) error_value: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SparseLuRow {
    pub(crate) case_name: String,
    pub(crate) nrows: usize,
    pub(crate) nnz_a: usize,
    pub(crate) nnz_lu: usize,
    pub(crate) analyze_ms: f64,
    pub(crate) factor_ms: f64,
    pub(crate) refactor_ms: f64,
    pub(crate) solve_ms: f64,
    pub(crate) backward_error: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SparseCholeskyRow {
    pub(crate) case_name: String,
    pub(crate) nrows: usize,
    pub(crate) nnz_a: usize,
    pub(crate) nnz_l: usize,
    pub(crate) num_supernodes: usize,
    pub(crate) avg_supernode_width: f64,
    pub(crate) max_supernode_width: usize,
    pub(crate) simplicial_factor_ms: f64,
    pub(crate) supernodal_factor_ms: f64,
    pub(crate) factor_speedup: f64,
    pub(crate) simplicial_solve_ms: f64,
    pub(crate) supernodal_solve_ms: f64,
    pub(crate) simplicial_backward_error: f64,
    pub(crate) supernodal_backward_error: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SparseQrRow {
    pub(crate) case_name: String,
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    pub(crate) nnz_a: usize,
    pub(crate) nnz_r: usize,
    pub(crate) num_fronts: usize,
    pub(crate) num_reflectors: usize,
    pub(crate) analyze_ms: f64,
    pub(crate) factor_ms: f64,
    pub(crate) solve_ms: f64,
    pub(crate) rel_residual: f64,
    pub(crate) rel_sol_error: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct KrylovRow {
    pub(crate) case_name: String,
    pub(crate) nrows: usize,
    pub(crate) nnz_a: usize,
    pub(crate) nrhs: usize,
    pub(crate) gmres_8x_ms: f64,
    pub(crate) gmres_total_iters: usize,
    pub(crate) gmres_max_rel_res: f64,
    pub(crate) block_gmres_ms: f64,
    pub(crate) block_gmres_iters: usize,
    pub(crate) block_gmres_deflated: usize,
    pub(crate) block_gmres_max_rel_res: f64,
    pub(crate) speedup: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct MetalDenseLuRow {
    pub(crate) scalar: String,
    pub(crate) precision: String,
    pub(crate) batch_size: usize,
    pub(crate) n: usize,
    pub(crate) nrhs: usize,
    pub(crate) mode: String,
    pub(crate) used_metal: bool,
    pub(crate) stable_lanes: usize,
    pub(crate) median_ms: f64,
    pub(crate) max_rel_residual: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct MetalTapedLuRow {
    pub(crate) scalar: String,
    pub(crate) precision: String,
    pub(crate) batch_size: usize,
    pub(crate) n: usize,
    pub(crate) nrhs: usize,
    pub(crate) tape_slots: usize,
    pub(crate) mode: String,
    pub(crate) used_metal: bool,
    pub(crate) stable_lanes: usize,
    pub(crate) refined_lanes: usize,
    pub(crate) fallback_lanes: usize,
    pub(crate) median_ms: f64,
    pub(crate) max_rel_residual: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct BenchmarkReport {
    pub(crate) host: HostInfo,
    pub(crate) gemm: Vec<GemmRow>,
    pub(crate) dense: Vec<DenseRow>,
    pub(crate) sparse_lu: Vec<SparseLuRow>,
    pub(crate) sparse_cholesky: Vec<SparseCholeskyRow>,
    pub(crate) sparse_qr: Vec<SparseQrRow>,
    pub(crate) krylov: Vec<KrylovRow>,
    pub(crate) metal_dense_lu: Vec<MetalDenseLuRow>,
    pub(crate) metal_taped_lu: Vec<MetalTapedLuRow>,
}

pub(crate) fn print_host_header(host: &HostInfo) {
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

pub(crate) fn print_gemm_table(rows: &[GemmRow]) {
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

pub(crate) fn print_dense_table(rows: &[DenseRow]) {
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

pub(crate) fn print_sparse_tables(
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

pub(crate) fn print_krylov_table(rows: &[KrylovRow]) {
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

pub(crate) fn print_metal_tables(dense_rows: &[MetalDenseLuRow], taped_rows: &[MetalTapedLuRow]) {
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

pub(crate) fn write_json_report(report: &BenchmarkReport, json_path: &Path) -> Result<(), String> {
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

    let payload = serde_json::to_string_pretty(report)
        .map_err(|e| format!("failed to serialize benchmark JSON: {e}"))?;

    fs::write(json_path, format!("{payload}\n"))
        .map_err(|e| format!("failed to write JSON to `{}`: {e}", json_path.display()))?;

    println!(
        "Wrote machine-readable JSON report to `{}`.",
        json_path.display()
    );

    Ok(())
}
