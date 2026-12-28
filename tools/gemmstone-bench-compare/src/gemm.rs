//! Suite 1: GEMM throughput benchmarks across scalar types, dispatch policies, and reference BLAS.

use std::hint::black_box;

use cauldrun_scheduler::ThreadPool;
use gemmstone::kernels::{
    Accum, GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options,
};
use gemmstone::{
    Arithmetic, Complex32, Complex64, Executor, Float, KernelReal, KernelScalar, MatrixView,
    MatrixViewMut, MemBuffer, MemStack,
};

use crate::measure_median_ms;
use crate::report::GemmRow;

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

struct GemmRunSpec<'a> {
    label: String,
    exec: Executor<'a>,
    threads: usize,
    opts: GemmDispatchOptions,
    reps: usize,
}

#[derive(Clone, Copy)]
struct GemmBenchContext<'a> {
    sizes: &'a [usize],
    quick: bool,
    pool: &'a ThreadPool,
}

#[derive(Clone, Copy)]
struct GemmScalarSpec<T: KernelScalar> {
    name: &'static str,
    flops_factor: f64,
    blas_fn: BlasGemmFn<T>,
}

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

fn run_gemmstone_case<T: KernelScalar>(
    cfg: &GemmCaseConfig<'_, T>,
    spec: GemmRunSpec<'_>,
    c: &mut [T],
) -> Result<GemmRow, String> {
    let n = cfg.n;
    let mut buf = MemBuffer::new(gemm_scratch_req::<T>(n, n, n, spec.exec));

    let median_ms = measure_median_ms(1, spec.reps, || {
        let cv = MatrixViewMut::from_row_major(c, n, n).map_err(|e| format!("gemm C view: {e}"))?;

        gemm_with_options(
            cfg.av,
            cfg.bv,
            cv,
            Accum::Replace,
            T::ONE,
            spec.exec,
            spec.opts,
            MemStack::new(&mut buf),
        )
        .map_err(|e| format!("gemm {} {} N={n}: {e}", cfg.scalar_name, spec.label))?;

        black_box(&*c);
        Ok(())
    })?;

    let rel_error = verify_gemm_freivalds(n, cfg.a, cfg.b, c);
    if !rel_error.is_finite() || rel_error > cfg.tol {
        return Err(format!(
            "GEMM verification failed for {} {} N={n}: rel_error={rel_error:.3e} > {:.1e}",
            cfg.scalar_name, spec.label, cfg.tol
        ));
    }

    let gflops = cfg.flops / (median_ms.max(1e-9) * 1e6);

    Ok(GemmRow {
        scalar: cfg.scalar_name.to_string(),
        n,
        backend: spec.label,
        threads: spec.threads,
        median_ms,
        gflops,
        rel_error,
    })
}

fn bench_gemm_scalar<T: KernelScalar>(
    ctx: GemmBenchContext<'_>,
    spec: GemmScalarSpec<T>,
    out_rows: &mut Vec<GemmRow>,
) -> Result<(), String> {
    let threads = ctx.pool.lanes().max(1);
    let tol = if T::Real::IS_F32 { 1e-4 } else { 1e-11 };

    for &n in ctx.sizes {
        let (a, b) = build_gemm_inputs::<T>(n);
        let mut c = vec![T::ZERO; n * n];
        let av = MatrixView::from_row_major(&a, n, n)
            .map_err(|e| format!("gemm {} A view: {e}", spec.name))?;
        let bv = MatrixView::from_row_major(&b, n, n)
            .map_err(|e| format!("gemm {} B view: {e}", spec.name))?;
        let flops = spec.flops_factor * (n as f64).powi(3);
        let reps = if ctx.quick {
            if n <= 128 { 5 } else { 3 }
        } else if n <= 128 {
            9
        } else if n <= 256 {
            5
        } else {
            3
        };

        let cfg = GemmCaseConfig {
            scalar_name: spec.name,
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
            GemmRunSpec {
                label: "Auto (1T)".to_string(),
                exec: Executor::Seq,
                threads: 1,
                opts: GemmDispatchOptions {
                    backend: GemmBackendPolicy::Auto,
                    min_parallel_flops: None,
                    max_parallel_lanes: Some(1),
                },
                reps,
            },
            &mut c,
        )?);

        if threads > 1 {
            out_rows.push(run_gemmstone_case(
                &cfg,
                GemmRunSpec {
                    label: format!("Auto ({threads}T)"),
                    exec: ctx.pool.executor(),
                    threads,
                    opts: GemmDispatchOptions {
                        backend: GemmBackendPolicy::Auto,
                        min_parallel_flops: Some(65_536),
                        max_parallel_lanes: Some(threads),
                    },
                    reps,
                },
                &mut c,
            )?);
        }

        out_rows.push(run_gemmstone_case(
            &cfg,
            GemmRunSpec {
                label: "ForceVector (1T)".to_string(),
                exec: Executor::Seq,
                threads: 1,
                opts: GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceVector,
                    min_parallel_flops: None,
                    max_parallel_lanes: Some(1),
                },
                reps,
            },
            &mut c,
        )?);

        if n <= 128 {
            out_rows.push(run_gemmstone_case(
                &cfg,
                GemmRunSpec {
                    label: "ForceScalar (1T)".to_string(),
                    exec: Executor::Seq,
                    threads: 1,
                    opts: GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceScalar,
                        min_parallel_flops: None,
                        max_parallel_lanes: Some(1),
                    },
                    reps: reps.min(3),
                },
                &mut c,
            )?);
        }

        if let Some(blas_label) = blas_ref::backend_name() {
            let median_ms = measure_median_ms(1, reps, || {
                let ran = (spec.blas_fn)(n, n, n, &a, &b, &mut c)?;
                if !ran {
                    return Err("platform BLAS reported unavailable unexpectedly".to_string());
                }

                black_box(&c);
                Ok(())
            })?;

            let rel_error = verify_gemm_freivalds(n, &a, &b, &c);
            if !rel_error.is_finite() || rel_error > tol {
                return Err(format!(
                    "BLAS verification failed for {} {blas_label} N={n}: rel_error={rel_error:.3e} > {tol:.1e}",
                    spec.name
                ));
            }

            let gflops = flops / (median_ms.max(1e-9) * 1e6);

            out_rows.push(GemmRow {
                scalar: spec.name.to_string(),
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

pub(crate) fn run_gemm_suite(quick: bool, pool: &ThreadPool) -> Result<Vec<GemmRow>, String> {
    let sizes: &[usize] = if quick { &[128, 256] } else { &[128, 256, 512] };
    let ctx = GemmBenchContext { sizes, quick, pool };
    let mut rows = Vec::new();

    bench_gemm_scalar::<f32>(
        ctx,
        GemmScalarSpec {
            name: "f32",
            flops_factor: 2.0,
            blas_fn: blas_ref::gemm_f32,
        },
        &mut rows,
    )?;
    bench_gemm_scalar::<f64>(
        ctx,
        GemmScalarSpec {
            name: "f64",
            flops_factor: 2.0,
            blas_fn: blas_ref::gemm_f64,
        },
        &mut rows,
    )?;
    bench_gemm_scalar::<Complex32>(
        ctx,
        GemmScalarSpec {
            name: "Complex32",
            flops_factor: 8.0,
            blas_fn: blas_ref::gemm_c32,
        },
        &mut rows,
    )?;
    bench_gemm_scalar::<Complex64>(
        ctx,
        GemmScalarSpec {
            name: "Complex64",
            flops_factor: 8.0,
            blas_fn: blas_ref::gemm_c64,
        },
        &mut rows,
    )?;

    Ok(rows)
}
