//! Empirical Crossover Benchmark Suite (`FP32` SME2, Supernode Width, `SoA` SIMD,
//! and Unified-Memory `Metal` GPU):
//!   cargo bench -p gemmstone --bench mixed_precision_gpu_bench --features metal
//!
//! Measures directly on host Apple Silicon:
//!   1. SME2 `f32` vs `f64` GEMM + Ruiz-equilibrated `FP32 -> FP64` dense LU refinement
//!      across `N ∈ {64, 128, 192, 256, 384, 512, 1024, 2048}` (real & complex) -> `mixed_prec_*_min_dim*`
//!   2. Metal Unified-Memory (`MTLResourceStorageModeShared`, `16 KiB` aligned):
//!      - Empty command buffer commit+wait floor (`us`)
//!      - 2D 5-pt / 3D 7-pt power-grid CSR SpMV + 20-iter Jacobi-PCG (`N = 1k..1M`) vs 6-lane FastPool -> `metal_spmv_min_rows*`
//!      - Lockstep SoA nonlinear batch + 32x32 taped LU (`B = 32..4096`) in Metal `FP32` & `float2` DS + 1-step CPU `FP64` polish vs 6-lane FastPool -> `batch_min_trials*`
//!   3. Supernode width `W ∈ {4..64}` frontal `SME2` vs scalar scatter -> `supernode_min_cols*`,
//!      and `AoS` scalar vs 4-wide `SoA` vectorized `f64x4` rational-`exp`/`ln` physics -> `simd_min_items*`.

use gemmstone::dense::{ConjTrans, Equilibration, Lu, Mat, componentwise_backward_error};
use gemmstone::execution::{
    AccelPolicy, DispatchOptions, HardwareTopology, SchedulerPolicy, WorkScheduler,
};
use gemmstone::kernels::{
    Accum, GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options,
};
use gemmstone::metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MtlSize,
};
use gemmstone::{
    Complex, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, VectorView, VectorViewMut,
};
use std::hint::black_box;
use std::time::Instant;

fn median_f64(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn percentile_f64(mut v: Vec<f64>, p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() - 1) as f64 * p).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn build_skewed_real_matrix(n: usize) -> (Mat<f64>, Vec<f64>) {
    // Realistic MNA dynamic range: row scales 1e-8..1e2, col scales 1e-3..1e2,
    // well-conditioned after Ruiz equilibration (kappa_hat ~ 10..50).
    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = vec![0.0_f64; n];
    let mut r_scale = vec![1.0_f64; n];
    let mut c_scale = vec![1.0_f64; n];
    for i in 0..n {
        let exp_r = -8.0 + 10.0 * ((i % 13) as f64 / 12.0);
        let exp_c = -3.0 + 5.0 * ((i % 7) as f64 / 6.0);
        r_scale[i] = 10.0_f64.powf(exp_r);
        c_scale[i] = 10.0_f64.powf(exp_c);
    }
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            // Smooth dense coupling decaying with distance (like BEM / HB block)
            let dist = i.abs_diff(j) as f64;
            let sgn = if ((i.wrapping_mul(31) ^ j.wrapping_mul(17)) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            let v = sgn * 0.25 / (1.0 + dist * 0.5);
            row_sum += v.abs();
            a[(i, j)] = r_scale[i] * v * c_scale[j];
        }
        let diag = (row_sum + 2.0) * if (i & 3) == 0 { -1.0 } else { 1.0 };
        a[(i, i)] = r_scale[i] * diag * c_scale[i];
        let x_true = 0.5 + ((i % 19) as f64 - 9.0) * 0.07;
        b[i] = x_true;
    }
    // b = A * x_true
    let x_true = b.clone();
    for i in 0..n {
        let mut acc = 0.0_f64;
        for j in 0..n {
            acc += a[(i, j)] * x_true[j];
        }
        b[i] = acc;
    }
    (a, b)
}

fn build_skewed_complex_matrix(n: usize) -> (Mat<Complex<f64>>, Vec<Complex<f64>>) {
    let mut a = Mat::<Complex<f64>>::zeros(n, n);
    let mut r_scale = vec![1.0_f64; n];
    let mut c_scale = vec![1.0_f64; n];
    for i in 0..n {
        r_scale[i] = 10.0_f64.powf(-7.0 + 9.0 * ((i % 11) as f64 / 10.0));
        c_scale[i] = 10.0_f64.powf(-3.0 + 5.0 * ((i % 7) as f64 / 6.0));
    }
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let dist = i.abs_diff(j) as f64;
            let re = if ((i ^ j) & 1) == 0 { 0.18 } else { -0.18 } / (1.0 + dist * 0.5);
            let im = if ((i + j) & 2) == 0 { 0.14 } else { -0.14 } / (1.0 + dist * 0.5);
            row_sum += (re * re + im * im).sqrt();
            a[(i, j)] =
                Complex::from_cartesian(r_scale[i] * re * c_scale[j], r_scale[i] * im * c_scale[j]);
        }
        let d = row_sum + 2.2;
        a[(i, i)] = Complex::from_cartesian(
            r_scale[i] * d * c_scale[i],
            r_scale[i] * 0.35 * d * c_scale[i],
        );
    }
    let mut b = vec![Complex::from_cartesian(0.0, 0.0); n];
    for i in 0..n {
        let mut acc = Complex::from_cartesian(0.0, 0.0);
        for j in 0..n {
            let xj = Complex::from_cartesian(
                0.4 + ((j % 13) as f64 - 6.0) * 0.05,
                -0.2 + ((j % 7) as f64 - 3.0) * 0.04,
            );
            acc += a[(i, j)] * xj;
        }
        b[i] = acc;
    }
    (a, b)
}

/// Equilibrated FP32 factor + FP64 iterative refinement prototype for empirical crossover measurement.
fn solve_mixed_lu_real(
    a: &Mat<f64>,
    b: &[f64],
    scratch32: &mut MemBuffer,
    a32_buf: &mut [f32],
    inv_col: &mut [f64],
    delta32: &mut [f32],
    x64: &mut [f64],
) -> usize {
    let n = b.len();
    let eq = Equilibration::compute(a.view()).expect("equilibrate");
    for j in 0..n {
        inv_col[j] = 1.0 / eq.col_scales[j];
    }

    // Demote equilibrated A_hat = D_r^{-1} A D_c^{-1} to f32
    for (i, &scale) in eq.row_scales.iter().enumerate() {
        let inv_r = 1.0 / scale;
        let row_off = i * n;

        let dst = &mut a32_buf[row_off..row_off + n];
        for j in 0..n {
            dst[j] = (a[(i, j)] * inv_r * inv_col[j]) as f32;
        }
    }
    let a32_view = MatrixView::from_row_major(a32_buf, n, n).unwrap();
    let lu32 = Lu::factor_with_scratch(
        a32_view,
        gemmstone::dense::LuOptions::default()
            .equilibrate(false)
            .pivot_tolerance(0.0),
        Executor::Seq,
        MemStack::new(scratch32),
    )
    .expect("f32 LU factor");

    // Initial solve in f32 on scaled RHS b_hat = D_r^{-1} b
    for i in 0..n {
        delta32[i] = (b[i] / eq.row_scales[i]) as f32;
    }
    lu32.solve_vec_in_place(
        VectorViewMut::from_slice(delta32),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(scratch32),
    )
    .expect("f32 LU solve");
    for j in 0..n {
        x64[j] = (delta32[j] as f64) * inv_col[j];
    }

    // Fast FP64 iterative refinement (up to 4 steps; stops once rel residual <= 16*n*eps)
    let mut iters = 0usize;
    let target = 16.0 * (n as f64) * f64::EPSILON;
    for step in 1..=4 {
        iters = step;
        let mut max_rel = 0.0_f64;
        for i in 0..n {
            let mut sum = 0.0_f64;
            let mut mag = b[i].abs();
            for j in 0..n {
                let aij = a[(i, j)];
                let xj = x64[j];
                sum = aij.mul_add(xj, sum);
                mag = aij.abs().mul_add(xj.abs(), mag);
            }
            let ri = b[i] - sum;
            if mag > 0.0 {
                max_rel = max_rel.max(ri.abs() / mag);
            }
            delta32[i] = (ri / eq.row_scales[i]) as f32;
        }
        if max_rel <= target {
            break;
        }
        lu32.solve_vec_in_place(
            VectorViewMut::from_slice(delta32),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(scratch32),
        )
        .expect("f32 refine solve");
        for j in 0..n {
            x64[j] += (delta32[j] as f64) * inv_col[j];
        }
    }
    iters
}

fn solve_mixed_lu_complex(
    a: &Mat<Complex<f64>>,
    b: &[Complex<f64>],
    scratch32: &mut MemBuffer,
    a32_buf: &mut [Complex<f32>],
    inv_col: &mut [f64],
    delta32: &mut [Complex<f32>],
    x64: &mut [Complex<f64>],
) -> usize {
    let n = b.len();
    let eq = Equilibration::compute(a.view()).expect("complex equilibrate");
    for j in 0..n {
        inv_col[j] = 1.0 / eq.col_scales[j];
    }

    for (i, &scale) in eq.row_scales.iter().enumerate() {
        let inv_r = 1.0 / scale;
        let row_off = i * n;

        let dst = &mut a32_buf[row_off..row_off + n];
        for j in 0..n {
            let z = a[(i, j)];
            let s = inv_r * inv_col[j];
            dst[j] = Complex::from_cartesian((z.re * s) as f32, (z.im * s) as f32);
        }
    }
    let a32_view = MatrixView::from_row_major(a32_buf, n, n).unwrap();
    let lu32 = Lu::factor_with_scratch(
        a32_view,
        gemmstone::dense::LuOptions::default()
            .equilibrate(false)
            .pivot_tolerance(0.0),
        Executor::Seq,
        MemStack::new(scratch32),
    )
    .expect("c32 LU factor");

    for i in 0..n {
        let inv_r = 1.0 / eq.row_scales[i];
        delta32[i] = Complex::from_cartesian((b[i].re * inv_r) as f32, (b[i].im * inv_r) as f32);
    }
    lu32.solve_vec_in_place(
        VectorViewMut::from_slice(delta32),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(scratch32),
    )
    .expect("c32 LU solve");
    for j in 0..n {
        let ic = inv_col[j];
        x64[j] = Complex::from_cartesian((delta32[j].re as f64) * ic, (delta32[j].im as f64) * ic);
    }

    let mut iters = 0usize;
    let target = 16.0 * (n as f64) * f64::EPSILON;
    for step in 1..=4 {
        iters = step;
        let mut max_rel = 0.0_f64;
        for i in 0..n {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            let mut mag = b[i].re.abs() + b[i].im.abs();
            for j in 0..n {
                let aij = a[(i, j)];
                let xj = x64[j];
                sum_re = aij.re.mul_add(xj.re, sum_re) - aij.im * xj.im;
                sum_im = aij.re.mul_add(xj.im, sum_im) + aij.im * xj.re;
                mag += (aij.re.abs() + aij.im.abs()) * (xj.re.abs() + xj.im.abs());
            }
            let r_re = b[i].re - sum_re;
            let r_im = b[i].im - sum_im;
            if mag > 0.0 {
                max_rel = max_rel.max((r_re.abs() + r_im.abs()) / mag);
            }
            let inv_r = 1.0 / eq.row_scales[i];
            delta32[i] = Complex::from_cartesian((r_re * inv_r) as f32, (r_im * inv_r) as f32);
        }
        if max_rel <= target {
            break;
        }
        lu32.solve_vec_in_place(
            VectorViewMut::from_slice(delta32),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(scratch32),
        )
        .expect("c32 refine solve");
        for j in 0..n {
            let ic = inv_col[j];
            x64[j] = Complex::from_cartesian(
                x64[j].re + (delta32[j].re as f64) * ic,
                x64[j].im + (delta32[j].im as f64) * ic,
            );
        }
    }
    iters
}

fn bench_experiment_1() -> (usize, usize) {
    println!("## Experiment 1: SME2 `f32` vs `f64` GEMM & Equilibrated `FP32 -> FP64` Dense LU");
    println!();
    println!("### 1A. Float `f32` vs `f64` SME2 GEMM & Equilibrated Dense LU Refinement");
    println!(
        "| `N` | `SME2 f32` (GF/s) | `SME2 f64` (GF/s) | `f32/f64` GEMM | `FP64` LU (`µs`) | `FP32->FP64` LU (`µs`) | Speedup | Iters | `FP64` Backward Err |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

    let mut real_cutoff = 256usize;
    let mut found_real = false;

    for &n in &[64usize, 128, 192, 256, 384, 512, 1024, 2048] {
        // GEMM f32 vs f64 (single-stream ForceSme2)
        let a32: Vec<f32> = (0..n * n)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let b32: Vec<f32> = (0..n * n)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let mut c32 = vec![0.0_f32; n * n];
        let a64: Vec<f64> = a32.iter().map(|&v| v as f64).collect();
        let b64: Vec<f64> = b32.iter().map(|&v| v as f64).collect();
        let mut c64 = vec![0.0_f64; n * n];

        let req32 = gemm_scratch_req::<f32>(n, n, n, Executor::Seq);
        let req64 = gemm_scratch_req::<f64>(n, n, n, Executor::Seq);
        let mut buf32 = MemBuffer::new(req32);
        let mut buf64 = MemBuffer::new(req64);
        let opts = GemmDispatchOptions {
            backend: GemmBackendPolicy::ForceSme2,
            ..Default::default()
        };

        let gemm_reps = if n <= 256 {
            15
        } else if n <= 512 {
            7
        } else if n <= 1024 {
            3
        } else {
            2
        };

        // Warmup
        gemm_with_options(
            MatrixView::from_row_major(&a32, n, n).unwrap(),
            MatrixView::from_row_major(&b32, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c32, n, n).unwrap(),
            Accum::Replace,
            1.0_f32,
            Executor::Seq,
            opts,
            MemStack::new(&mut buf32),
        )
        .unwrap();
        gemm_with_options(
            MatrixView::from_row_major(&a64, n, n).unwrap(),
            MatrixView::from_row_major(&b64, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c64, n, n).unwrap(),
            Accum::Replace,
            1.0_f64,
            Executor::Seq,
            opts,
            MemStack::new(&mut buf64),
        )
        .unwrap();

        let mut g32_samples = Vec::with_capacity(gemm_reps);
        let mut g64_samples = Vec::with_capacity(gemm_reps);
        for _ in 0..gemm_reps {
            let t0 = Instant::now();
            gemm_with_options(
                MatrixView::from_row_major(&a32, n, n).unwrap(),
                MatrixView::from_row_major(&b32, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c32, n, n).unwrap(),
                Accum::Replace,
                1.0_f32,
                Executor::Seq,
                opts,
                MemStack::new(&mut buf32),
            )
            .unwrap();
            g32_samples.push(t0.elapsed().as_secs_f64());
            black_box(c32[0]);

            let t1 = Instant::now();
            gemm_with_options(
                MatrixView::from_row_major(&a64, n, n).unwrap(),
                MatrixView::from_row_major(&b64, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c64, n, n).unwrap(),
                Accum::Replace,
                1.0_f64,
                Executor::Seq,
                opts,
                MemStack::new(&mut buf64),
            )
            .unwrap();
            g64_samples.push(t1.elapsed().as_secs_f64());
            black_box(c64[0]);
        }
        let flops = 2.0 * (n as f64).powi(3);
        let gf32 = flops / (median_f64(g32_samples) * 1e9);
        let gf64 = flops / (median_f64(g64_samples) * 1e9);

        // Equilibrated FP64 LU vs Mixed FP32->FP64 LU
        let (mat, rhs) = build_skewed_real_matrix(n);
        let lu64_req = Lu::<f64>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(n, 1, Executor::Seq));
        let lu32_req = Lu::<f32>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<f32>::solve_scratch_req_for(n, 1, Executor::Seq));
        let mut s64 = MemBuffer::new(lu64_req);
        let mut s32 = MemBuffer::new(lu32_req);
        let mut a32_lu = vec![0.0_f32; n * n];
        let mut inv_col = vec![0.0_f64; n];
        let mut delta32 = vec![0.0_f32; n];
        let mut x64 = vec![0.0_f64; n];

        let lu_reps = if n <= 256 {
            9
        } else if n <= 512 {
            5
        } else if n <= 1024 {
            3
        } else {
            2
        };

        // Warmup
        {
            let lu = Lu::factor_with_scratch(
                mat.view(),
                gemmstone::dense::LuOptions::default().pivot_tolerance(0.0),
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            let mut x = rhs.clone();
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            let _ = solve_mixed_lu_real(
                &mat,
                &rhs,
                &mut s32,
                &mut a32_lu,
                &mut inv_col,
                &mut delta32,
                &mut x64,
            );
        }

        let mut t64_us = Vec::with_capacity(lu_reps);
        let mut tmix_us = Vec::with_capacity(lu_reps);
        let mut last_iters = 0usize;
        for _ in 0..lu_reps {
            let t0 = Instant::now();
            let lu = Lu::factor_with_scratch(
                mat.view(),
                gemmstone::dense::LuOptions::default().pivot_tolerance(0.0),
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            let mut x = rhs.clone();
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            t64_us.push(t0.elapsed().as_secs_f64() * 1e6);
            black_box(x[0]);

            let t1 = Instant::now();
            let it = solve_mixed_lu_real(
                &mat,
                &rhs,
                &mut s32,
                &mut a32_lu,
                &mut inv_col,
                &mut delta32,
                &mut x64,
            );
            tmix_us.push(t1.elapsed().as_secs_f64() * 1e6);
            last_iters = it;
            black_box(x64[0]);
        }
        // Verify FP64 componentwise backward error outside the timed loop!
        let last_omega = componentwise_backward_error(
            mat.view(),
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&x64),
        )
        .unwrap_or(1.0);

        let m64 = median_f64(t64_us);
        let mmix = median_f64(tmix_us);
        let speedup = m64 / mmix;
        if !found_real && speedup >= 1.15 && last_omega <= 1e-13 {
            real_cutoff = n;
            found_real = true;
        }
        println!(
            "| `{n}` | `{gf32:.1}` | `{gf64:.1}` | `{:.2}×` | `{m64:.1}` | `{mmix:.1}` | `{speedup:.2}×` | `{last_iters}` | `{last_omega:.2e}` |",
            gf32 / gf64
        );
    }

    println!();
    println!("### 1B. Complex `Complex<f32>` vs `Complex<f64>` Equilibrated Dense LU Refinement");
    println!(
        "| `N` | `Complex<f64>` LU (`µs`) | `Complex<f32>->f64` LU (`µs`) | Speedup | Iters | `FP64` Backward Err |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: | ---: |");

    let mut complex_cutoff = 192usize;
    let mut found_complex = false;

    for &n in &[64usize, 128, 192, 256, 384, 512, 1024] {
        let (mat, rhs) = build_skewed_complex_matrix(n);
        let lu64_req = Lu::<Complex<f64>>::factor_scratch_req(n, Executor::Seq).or(
            Lu::<Complex<f64>>::solve_scratch_req_for(n, 1, Executor::Seq),
        );
        let lu32_req = Lu::<Complex<f32>>::factor_scratch_req(n, Executor::Seq).or(
            Lu::<Complex<f32>>::solve_scratch_req_for(n, 1, Executor::Seq),
        );
        let mut s64 = MemBuffer::new(lu64_req);
        let mut s32 = MemBuffer::new(lu32_req);
        let mut a32_lu = vec![Complex::from_cartesian(0.0_f32, 0.0_f32); n * n];
        let mut inv_col = vec![0.0_f64; n];
        let mut delta32 = vec![Complex::from_cartesian(0.0_f32, 0.0_f32); n];
        let mut x64 = vec![Complex::from_cartesian(0.0_f64, 0.0_f64); n];

        let reps = if n <= 192 {
            7
        } else if n <= 512 {
            3
        } else {
            2
        };

        // Warmup
        {
            let lu = Lu::factor_with_scratch(
                mat.view(),
                gemmstone::dense::LuOptions::default().pivot_tolerance(0.0),
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            let mut x = rhs.clone();
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            let _ = solve_mixed_lu_complex(
                &mat,
                &rhs,
                &mut s32,
                &mut a32_lu,
                &mut inv_col,
                &mut delta32,
                &mut x64,
            );
        }

        let mut t64_us = Vec::with_capacity(reps);
        let mut tmix_us = Vec::with_capacity(reps);
        let mut last_iters = 0usize;
        for _ in 0..reps {
            let t0 = Instant::now();
            let lu = Lu::factor_with_scratch(
                mat.view(),
                gemmstone::dense::LuOptions::default().pivot_tolerance(0.0),
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            let mut x = rhs.clone();
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut s64),
            )
            .unwrap();
            t64_us.push(t0.elapsed().as_secs_f64() * 1e6);
            let _ = black_box(x[0]);

            let t1 = Instant::now();
            let it = solve_mixed_lu_complex(
                &mat,
                &rhs,
                &mut s32,
                &mut a32_lu,
                &mut inv_col,
                &mut delta32,
                &mut x64,
            );
            tmix_us.push(t1.elapsed().as_secs_f64() * 1e6);
            last_iters = it;
            let _ = black_box(x64[0]);
        }
        let last_omega = componentwise_backward_error(
            mat.view(),
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&x64),
        )
        .unwrap_or(1.0);

        let m64 = median_f64(t64_us);
        let mmix = median_f64(tmix_us);
        let speedup = m64 / mmix;
        if !found_complex && speedup >= 1.15 && last_omega <= 1e-13 {
            complex_cutoff = n;
            found_complex = true;
        }
        println!(
            "| `{n}` | `{m64:.1}` | `{mmix:.1}` | `{speedup:.2}×` | `{last_iters}` | `{last_omega:.2e}` |"
        );
    }
    println!();
    (real_cutoff, complex_cutoff)
}

type GridCsr = (Vec<u32>, Vec<u32>, Vec<f32>, Vec<f64>, Vec<f32>, Vec<f64>);

/// Build a 2D 5-point SPD power-grid CSR matrix (`nx * ny` nodes, Dirichlet pads on edges).
fn build_2d_grid_csr(nx: usize, ny: usize) -> GridCsr {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(n * 5);
    let mut val32 = Vec::with_capacity(n * 5);
    let mut val64 = Vec::with_capacity(n * 5);
    let mut inv_diag = Vec::with_capacity(n);
    let mut rhs64 = Vec::with_capacity(n);

    row_ptr.push(0u32);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = 0.0_f64;
            // Weak leak / pad conductance on border nodes for SPD
            if x == 0 || y == 0 || x + 1 == nx || y + 1 == ny {
                diag += 0.25;
            } else {
                diag += 1e-4;
            }
            if y > 0 {
                col_idx.push((u - nx) as u32);
                val32.push(-1.0_f32);
                val64.push(-1.0_f64);
                diag += 1.0;
            }
            if x > 0 {
                col_idx.push((u - 1) as u32);
                val32.push(-1.2_f32);
                val64.push(-1.2_f64);
                diag += 1.2;
            }
            let diag_pos = col_idx.len();
            col_idx.push(u as u32);
            val32.push(0.0_f32);
            val64.push(0.0_f64);
            if x + 1 < nx {
                col_idx.push((u + 1) as u32);
                val32.push(-1.2_f32);
                val64.push(-1.2_f64);
                diag += 1.2;
            }
            if y + 1 < ny {
                col_idx.push((u + nx) as u32);
                val32.push(-1.0_f32);
                val64.push(-1.0_f64);
                diag += 1.0;
            }
            val32[diag_pos] = diag as f32;
            val64[diag_pos] = diag;
            inv_diag.push((1.0 / diag) as f32);
            rhs64.push(if ((x + y) & 3) == 0 { 1e-3 } else { 2e-4 });
            row_ptr.push(col_idx.len() as u32);
        }
    }
    (row_ptr, col_idx, val32, val64, inv_diag, rhs64)
}

const RAIL_MSL: &str = r#"
#include <metal_stdlib>

kernel void csr_spmv_f32(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float* vals [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& nrows [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= nrows) return;
    uint start = row_ptr[gid];
    uint end = row_ptr[gid + 1];
    float sum = 0.0f;
    for (uint k = start; k < end; ++k) {
        sum = metal::fma(vals[k], x[col_idx[k]], sum);
    }
    y[gid] = sum;
}

kernel void jacobi_step_f32(
    device const float* rhs [[buffer(0)]],
    device const float* ax [[buffer(1)]],
    device const float* inv_diag [[buffer(2)]],
    device float* x_in [[buffer(3)]],
    device float* x_out [[buffer(4)]],
    constant uint& nrows [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= nrows) return;
    float r = rhs[gid] - ax[gid];
    x_out[gid] = metal::fma(0.8f * inv_diag[gid], r, x_in[gid]);
}
"#;

const BATCH_SOA_MSL: &str = r#"
#include <metal_stdlib>

// Knuth TwoSum + Dekker-FMA TwoProd double-single (`float2(hi, lo)`, ~48-bit mantissa)
static inline float2 ds_add(float2 a, float2 b) {
    float s = a.x + b.x;
    float v = s - a.x;
    float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;
    float hi = s + e;
    float lo = e - (hi - s);
    return float2(hi, lo);
}

static inline float2 ds_sub(float2 a, float2 b) {
    return ds_add(a, float2(-b.x, -b.y));
}

static inline float2 ds_mul(float2 a, float2 b) {
    float p = a.x * b.x;
    float err = metal::fma(a.x, b.x, -p);
    err = metal::fma(a.x, b.y, err);
    err = metal::fma(a.y, b.x, err);
    float hi = p + err;
    float lo = err - (hi - p);
    return float2(hi, lo);
}

static inline float2 ds_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = ds_sub(a, ds_mul(float2(q1, 0.0f), b));
    float q2 = r.x / b.x;
    float hi = q1 + q2;
    float lo = q2 - (hi - q1);
    return float2(hi, lo);
}

// Lockstep SoA 32-node nonlinear toy-BSIM chain + branchless tridiagonal/banded taped LU in FP32
kernel void batch_soa_newton_f32(
    device const float* vdd_soa [[buffer(0)]],
    device const float* vth_soa [[buffer(1)]],
    device const float* beta_soa [[buffer(2)]],
    device float* x_soa [[buffer(3)]],
    constant uint& batch_size [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= batch_size) return;
    constexpr uint N = 32;
    float vdd = vdd_soa[tid];
    float vth0 = vth_soa[tid];
    float beta0 = beta_soa[tid];

    float x[N];
    for (uint i = 0; i < N; ++i) {
        x[i] = x_soa[i * batch_size + tid];
    }

    float diag[N];
    float sub[N];
    float sup[N];
    float rhs[N];

    for (uint iter = 0; iter < 5; ++iter) {
        for (uint i = 0; i < N; ++i) {
            diag[i] = 1e-4f;
            sub[i] = 0.0f;
            sup[i] = 0.0f;
            rhs[i] = 0.0f;
        }
        // 32 coupled nonlinear MOSFET + resistor stages in lockstep
        for (uint i = 0; i < N; ++i) {
            float v_node = x[i];
            float v_prev = (i == 0) ? vdd : x[i - 1];
            float v_next = (i + 1 < N) ? x[i + 1] : 0.0f;
            float g_ser = 0.002f;
            float i_ser_l = g_ser * (v_node - v_prev);
            float i_ser_r = g_ser * (v_node - v_next);

            // Smooth subthreshold + saturation MOSFET drain current to ground
            float vgs = 0.55f * vdd + 0.15f * v_prev - 0.1f * float(i & 3);
            float vth = vth0 + 0.004f * float(i & 7);
            float nvt = 0.036f;
            float u = metal::clamp((vgs - vth) / nvt, -30.0f, 30.0f);
            float eu = metal::exp(u);
            float vov = nvt * metal::log(1.0f + eu);
            float vds = metal::max(v_node, 0.0f);
            float tanh_arg = metal::clamp(vds / (0.15f + 0.5f * vov), 0.0f, 12.0f);
            float e2 = metal::exp(-2.0f * tanh_arg);
            float th = (1.0f - e2) / (1.0f + e2);
            float sech2 = 1.0f - th * th;
            float beta = beta0 * (1.0f + 0.05f * float(i & 3));
            float id = beta * vov * vov * th * (1.0f + 0.06f * vds);
            float gds = beta * vov * vov * (
                sech2 / (0.15f + 0.5f * vov) * (1.0f + 0.06f * vds) + 0.06f * th
            );

            float f = i_ser_l + i_ser_r + id;
            diag[i] += 2.0f * g_ser + gds;
            if (i > 0) sub[i] -= g_ser;
            if (i + 1 < N) sup[i] -= g_ser;
            rhs[i] = -f;
        }
        // Branchless taped Thomas/LU solve (zero divergence across all threads)
        for (uint i = 1; i < N; ++i) {
            float m = sub[i] / diag[i - 1];
            diag[i] = metal::fma(-m, sup[i - 1], diag[i]);
            rhs[i] = metal::fma(-m, rhs[i - 1], rhs[i]);
        }
        float dx = rhs[N - 1] / diag[N - 1];
        x[N - 1] = metal::clamp(x[N - 1] + dx, 0.0f, vdd);
        for (int i = int(N) - 2; i >= 0; --i) {
            dx = (rhs[i] - sup[i] * dx) / diag[i];
            x[i] = metal::clamp(x[i] + dx, 0.0f, vdd);
        }
    }

    for (uint i = 0; i < N; ++i) {
        x_soa[i * batch_size + tid] = x[i];
    }
}

// Lockstep SoA 32-node nonlinear solver using `float2` double-single (~48-bit) taped LU
kernel void batch_soa_newton_ds(
    device const float* vdd_soa [[buffer(0)]],
    device const float* vth_soa [[buffer(1)]],
    device const float* beta_soa [[buffer(2)]],
    device float* x_hi_soa [[buffer(3)]],
    device float* x_lo_soa [[buffer(4)]],
    constant uint& batch_size [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= batch_size) return;
    constexpr uint N = 32;
    float2 vdd = float2(vdd_soa[tid], 0.0f);
    float vth0 = vth_soa[tid];
    float beta0 = beta_soa[tid];

    float2 x[N];
    for (uint i = 0; i < N; ++i) {
        x[i] = float2(x_hi_soa[i * batch_size + tid], x_lo_soa[i * batch_size + tid]);
    }

    float2 diag[N];
    float2 sub[N];
    float2 sup[N];
    float2 rhs[N];
    float2 g_ser = float2(0.002f, 0.0f);

    for (uint iter = 0; iter < 5; ++iter) {
        for (uint i = 0; i < N; ++i) {
            diag[i] = float2(1e-4f, 0.0f);
            sub[i] = float2(0.0f, 0.0f);
            sup[i] = float2(0.0f, 0.0f);
            rhs[i] = float2(0.0f, 0.0f);
        }
        for (uint i = 0; i < N; ++i) {
            float2 vn = x[i];
            float2 vp = (i == 0) ? vdd : x[i - 1];
            float2 vx = (i + 1 < N) ? x[i + 1] : float2(0.0f, 0.0f);
            float2 i_l = ds_mul(g_ser, ds_sub(vn, vp));
            float2 i_r = ds_mul(g_ser, ds_sub(vn, vx));

            float vgs = 0.55f * vdd.x + 0.15f * vp.x - 0.1f * float(i & 3);
            float vth = vth0 + 0.004f * float(i & 7);
            float nvt = 0.036f;
            float u = metal::clamp((vgs - vth) / nvt, -30.0f, 30.0f);
            float vov = nvt * metal::log(1.0f + metal::exp(u));
            float vds = metal::max(vn.x, 0.0f);
            float inv_vsat = 1.0f / (0.15f + 0.5f * vov);
            float e2 = metal::exp(-2.0f * metal::clamp(vds * inv_vsat, 0.0f, 12.0f));
            float th = (1.0f - e2) / (1.0f + e2);
            float sech2 = 1.0f - th * th;
            float beta = beta0 * (1.0f + 0.05f * float(i & 3));
            float id = beta * vov * vov * th * (1.0f + 0.06f * vds);
            float gds = beta * vov * vov * (sech2 * inv_vsat * (1.0f + 0.06f * vds) + 0.06f * th);

            float2 f = ds_add(ds_add(i_l, i_r), float2(id, 0.0f));
            diag[i] = ds_add(diag[i], float2(2.0f * 0.002f + gds, 0.0f));
            if (i > 0) sub[i] = ds_sub(sub[i], g_ser);
            if (i + 1 < N) sup[i] = ds_sub(sup[i], g_ser);
            rhs[i] = float2(-f.x, -f.y);
        }
        for (uint i = 1; i < N; ++i) {
            float2 m = ds_div(sub[i], diag[i - 1]);
            diag[i] = ds_sub(diag[i], ds_mul(m, sup[i - 1]));
            rhs[i] = ds_sub(rhs[i], ds_mul(m, rhs[i - 1]));
        }
        float2 dx = ds_div(rhs[N - 1], diag[N - 1]);
        float2 xn = ds_add(x[N - 1], dx);
        if (xn.x < 0.0f) xn = float2(0.0f, 0.0f);
        if (xn.x > vdd.x) xn = vdd;
        x[N - 1] = xn;
        for (int i = int(N) - 2; i >= 0; --i) {
            dx = ds_div(ds_sub(rhs[i], ds_mul(sup[i], dx)), diag[i]);
            float2 xi = ds_add(x[i], dx);
            if (xi.x < 0.0f) xi = float2(0.0f, 0.0f);
            if (xi.x > vdd.x) xi = vdd;
            x[i] = xi;
        }
    }

    for (uint i = 0; i < N; ++i) {
        x_hi_soa[i * batch_size + tid] = x[i].x;
        x_lo_soa[i * batch_size + tid] = x[i].y;
    }
}
"#;

/// Reference CPU FP64 step matching the Metal batch kernel (for 1-step FP64 polish + CPU baseline).
fn batch_cpu_fp64_solve_trial(
    vdd: f64,
    vth0: f64,
    beta0: f64,
    x: &mut [f64; 32],
    iters: usize,
) -> f64 {
    const N: usize = 32;
    let g_ser = 0.002_f64;
    let mut diag = [0.0_f64; N];
    let mut sub = [0.0_f64; N];
    let mut sup = [0.0_f64; N];
    let mut rhs = [0.0_f64; N];
    let mut max_res = 0.0_f64;
    for _ in 0..iters {
        max_res = 0.0;
        for i in 0..N {
            let v_node = x[i];
            let v_prev = if i == 0 { vdd } else { x[i - 1] };
            let v_next = if i + 1 < N { x[i + 1] } else { 0.0 };
            let i_ser_l = g_ser * (v_node - v_prev);
            let i_ser_r = g_ser * (v_node - v_next);

            let vgs = 0.55 * vdd + 0.15 * v_prev - 0.1 * ((i & 3) as f64);
            let vth = vth0 + 0.004 * ((i & 7) as f64);
            let nvt = 0.036_f64;
            let u = ((vgs - vth) / nvt).clamp(-30.0, 30.0);
            let vov = nvt * (1.0 + u.exp()).ln();
            let vds = v_node.max(0.0);
            let inv_vsat = 1.0 / (0.15 + 0.5 * vov);
            let th = (vds * inv_vsat).clamp(0.0, 12.0).tanh();
            let sech2 = 1.0 - th * th;
            let beta = beta0 * (1.0 + 0.05 * ((i & 3) as f64));
            let id = beta * vov * vov * th * (1.0 + 0.06 * vds);
            let gds = beta * vov * vov * (sech2 * inv_vsat * (1.0 + 0.06 * vds) + 0.06 * th);

            let f = i_ser_l + i_ser_r + id;
            max_res = max_res.max(f.abs());
            diag[i] = 1e-4 + 2.0 * g_ser + gds;
            sub[i] = if i > 0 { -g_ser } else { 0.0 };
            sup[i] = if i + 1 < N { -g_ser } else { 0.0 };
            rhs[i] = -f;
        }
        for i in 1..N {
            let m = sub[i] / diag[i - 1];
            diag[i] -= m * sup[i - 1];
            rhs[i] -= m * rhs[i - 1];
        }
        let mut dx = rhs[N - 1] / diag[N - 1];
        x[N - 1] = (x[N - 1] + dx).clamp(0.0, vdd);
        for i in (0..N - 1).rev() {
            dx = (rhs[i] - sup[i] * dx) / diag[i];
            x[i] = (x[i] + dx).clamp(0.0, vdd);
        }
    }
    max_res
}

fn bench_experiment_2() -> (u32, usize, usize) {
    println!(
        "## Experiment 2: Unified-Memory `Metal` GPU Dispatch Floor, Rail Mesh & Lockstep `SoA` Batch Crossovers"
    );
    println!();
    let Some(ctx) = MetalContext::global() else {
        println!(
            "*(Metal unavailable or disabled via `EDA_DISABLE_METAL=1`; skipping GPU measurements.)*"
        );
        return (0, usize::MAX, usize::MAX);
    };

    // 2A: Empty command buffer floor
    for _ in 0..10 {
        ctx.dispatch_empty_noop().unwrap();
    }
    let mut noop_us = Vec::with_capacity(200);
    for _ in 0..200 {
        let t0 = Instant::now();
        ctx.dispatch_empty_noop().unwrap();
        noop_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let floor_med = median_f64(noop_us.clone());
    let floor_p95 = percentile_f64(noop_us.clone(), 0.95);
    let floor_min = noop_us.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "### 2A. Empty `MTLCommandBuffer` Commit+Wait Floor (`200` Dispatches)\n\
         - **Device:** `{}` (`hasUnifiedMemory = {}`, `recommendedMaxWorkingSetSize = {:.2} GiB`)\n\
         - **Latency:** median **`{floor_med:.1} µs`**, min `{floor_min:.1} µs`, p95 `{floor_p95:.1} µs`\n",
        ctx.device_name(),
        ctx.has_unified_memory(),
        (ctx.recommended_max_working_set_size() as f64) / (1024.0 * 1024.0 * 1024.0)
    );

    // 2B: Power-grid 2D 5-point CSR SpMV + 20-iter damped Jacobi smoother
    let p_spmv = ctx
        .get_or_compile_pipeline("bench_csr_spmv_f32", RAIL_MSL, "csr_spmv_f32")
        .expect("compile csr_spmv_f32");
    let p_jac = ctx
        .get_or_compile_pipeline("bench_jacobi_step_f32", RAIL_MSL, "jacobi_step_f32")
        .expect("compile jacobi_step_f32");

    println!(
        "### 2B. Power-Grid 2D 5-Point Mesh (`20` Batched SpMV+Jacobi Iterations): `Metal` UMA `FP32` vs `6`-Lane `FastPool` CPU"
    );
    println!(
        "| Grid (`N` nodes) | `nnz` | CPU `FastPool` `FP64` (`ms`) | CPU `FastPool` `FP32` (`ms`) | `Metal` UMA `FP32` (`ms`) | `Metal` vs CPU `FP64` | `Metal` vs CPU `FP32` | Max Rel Diff |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

    let scheduler = WorkScheduler::global();
    let mut rail_cutoff = 65_536usize;
    let mut found_rail = false;

    for &(nx, ny) in &[
        (32usize, 32usize),
        (64, 64),
        (128, 128),
        (256, 256),
        (512, 512),
        (1024, 1024),
    ] {
        let n = nx * ny;
        let (row_ptr, col_idx, val32, val64, inv_diag, rhs64) = build_2d_grid_csr(nx, ny);
        let nnz = col_idx.len();
        let rhs32: Vec<f32> = rhs64.iter().map(|&v| v as f32).collect();
        let inv_diag64: Vec<f64> = inv_diag.iter().map(|&v| v as f64).collect();
        let iters = 20usize;

        // Allocate 16 KiB-aligned SharedMetalBuffers once
        let mut b_rp = ctx.alloc_shared::<u32>(n + 1).unwrap();
        let mut b_ci = ctx.alloc_shared::<u32>(nnz).unwrap();
        let mut b_v32 = ctx.alloc_shared::<f32>(nnz).unwrap();
        let mut b_rhs = ctx.alloc_shared::<f32>(n).unwrap();
        let mut b_invd = ctx.alloc_shared::<f32>(n).unwrap();
        let b_x0 = ctx.alloc_shared::<f32>(n).unwrap();
        let b_x1 = ctx.alloc_shared::<f32>(n).unwrap();
        let b_ax = ctx.alloc_shared::<f32>(n).unwrap();
        b_rp.as_mut_slice::<u32>(n + 1).copy_from_slice(&row_ptr);
        b_ci.as_mut_slice::<u32>(nnz).copy_from_slice(&col_idx);
        b_v32.as_mut_slice::<f32>(nnz).copy_from_slice(&val32);
        b_rhs.as_mut_slice::<f32>(n).copy_from_slice(&rhs32);
        b_invd.as_mut_slice::<f32>(n).copy_from_slice(&inv_diag);

        let n_u32 = n as u32;
        let tg = MtlSize::new_1d(p_spmv.recommended_1d_threadgroup(n));
        let grid = MtlSize::new_1d(n);

        let reps = if n <= 16_384 {
            9
        } else if n <= 262_144 {
            5
        } else {
            3
        };

        // CPU FastPool FP64
        let mut x64_a = vec![0.0_f64; n];
        let mut x64_b = vec![0.0_f64; n];
        let mut t_cpu64 = Vec::with_capacity(reps);
        let chunk = (n / 6).max(256);
        for rep in 0..=reps {
            x64_a.fill(0.0);
            let t0 = Instant::now();
            for _ in 0..iters {
                let nchunks = n.div_ceil(chunk);
                let rp = &row_ptr;
                let ci = &col_idx;
                let v64 = &val64;
                let xa = &x64_a;
                let r64 = &rhs64;
                let id64 = &inv_diag64;
                let xb_ptr = x64_b.as_mut_ptr() as usize;
                let _ = scheduler.par_for_each_with_options(
                    nchunks,
                    DispatchOptions::interactive(),
                    |c_idx, _| {
                        let lo = c_idx * chunk;
                        let hi = (lo + chunk).min(n);
                        for i in lo..hi {
                            let s = rp[i] as usize;
                            let e = rp[i + 1] as usize;
                            let mut acc = 0.0_f64;
                            for k in s..e {
                                acc = v64[k].mul_add(xa[ci[k] as usize], acc);
                            }
                            let next = (0.8 * id64[i]).mul_add(r64[i] - acc, xa[i]);
                            // SAFETY: Disjoint index `i` per chunk.
                            unsafe { *(xb_ptr as *mut f64).add(i) = next };
                        }
                    },
                );
                std::mem::swap(&mut x64_a, &mut x64_b);
            }
            if rep > 0 {
                t_cpu64.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }

        // CPU FastPool FP32
        let mut x32_a = vec![0.0_f32; n];
        let mut x32_b = vec![0.0_f32; n];
        let mut t_cpu32 = Vec::with_capacity(reps);
        for rep in 0..=reps {
            x32_a.fill(0.0);
            let t0 = Instant::now();
            for _ in 0..iters {
                let nchunks = n.div_ceil(chunk);
                let rp = &row_ptr;
                let ci = &col_idx;
                let v32 = &val32;
                let xa = &x32_a;
                let r32 = &rhs32;
                let id32 = &inv_diag;
                let xb_ptr = x32_b.as_mut_ptr() as usize;
                let _ = scheduler.par_for_each_with_options(
                    nchunks,
                    DispatchOptions::interactive(),
                    |c_idx, _| {
                        let lo = c_idx * chunk;
                        let hi = (lo + chunk).min(n);
                        for i in lo..hi {
                            let s = rp[i] as usize;
                            let e = rp[i + 1] as usize;
                            let mut acc = 0.0_f32;
                            for k in s..e {
                                acc = v32[k].mul_add(xa[ci[k] as usize], acc);
                            }
                            let next = (0.8 * id32[i]).mul_add(r32[i] - acc, xa[i]);
                            // SAFETY: Disjoint index `i` per chunk.
                            unsafe { *(xb_ptr as *mut f32).add(i) = next };
                        }
                    },
                );
                std::mem::swap(&mut x32_a, &mut x32_b);
            }
            if rep > 0 {
                t_cpu32.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }

        // Metal UMA FP32 (all 20 iterations encoded into ONE command buffer -> 1 dispatch!)
        let mut t_mtl = Vec::with_capacity(reps);
        let bytes_n = [MetalBytesBinding::from_pod(5, &n_u32)];
        let spmv_b0 = [
            MetalBufferBinding::new(0, &b_rp),
            MetalBufferBinding::new(1, &b_ci),
            MetalBufferBinding::new(2, &b_v32),
            MetalBufferBinding::new(3, &b_x0),
            MetalBufferBinding::new(4, &b_ax),
        ];
        let jac_b0 = [
            MetalBufferBinding::new(0, &b_rhs),
            MetalBufferBinding::new(1, &b_ax),
            MetalBufferBinding::new(2, &b_invd),
            MetalBufferBinding::new(3, &b_x0),
            MetalBufferBinding::new(4, &b_x1),
        ];
        let spmv_b1 = [
            MetalBufferBinding::new(0, &b_rp),
            MetalBufferBinding::new(1, &b_ci),
            MetalBufferBinding::new(2, &b_v32),
            MetalBufferBinding::new(3, &b_x1),
            MetalBufferBinding::new(4, &b_ax),
        ];
        let jac_b1 = [
            MetalBufferBinding::new(0, &b_rhs),
            MetalBufferBinding::new(1, &b_ax),
            MetalBufferBinding::new(2, &b_invd),
            MetalBufferBinding::new(3, &b_x1),
            MetalBufferBinding::new(4, &b_x0),
        ];
        let mut passes = Vec::with_capacity(iters * 2);
        for it in 0..iters {
            let even = (it & 1) == 0;
            passes.push(MetalDispatchSpec {
                pipeline: &p_spmv,
                buffers: if even { &spmv_b0 } else { &spmv_b1 },
                bytes: &bytes_n,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid,
                threadgroup: tg,
            });
            passes.push(MetalDispatchSpec {
                pipeline: &p_jac,
                buffers: if even { &jac_b0 } else { &jac_b1 },
                bytes: &bytes_n,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid,
                threadgroup: tg,
            });
        }
        // Re-zero x0 directly in Unified Memory before each run
        for rep in 0..=reps {
            // Note: `passes` borrows `&b_x0`, so we run after zeroing on fresh ptr or swap.
            // Zero via raw slice before execute_batch (GPU is idle here!).
            unsafe {
                std::ptr::write_bytes(b_x0.as_ptr() as *mut u8, 0, n * std::mem::size_of::<f32>());
                std::ptr::write_bytes(b_x1.as_ptr() as *mut u8, 0, n * std::mem::size_of::<f32>());
            }
            let t0 = Instant::now();
            // SAFETY: The benchmark owns the generated CSR and n-element work vectors until completion.
            unsafe { ctx.execute_batch(&passes) }.expect("metal rail batch");
            if rep > 0 {
                t_mtl.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        let mtl_out = b_x0.as_slice::<f32>(n);
        let mut max_rel = 0.0_f64;
        let max_ref = x64_a.iter().map(|v| v.abs()).fold(1e-30_f64, f64::max);
        for i in 0..n {
            max_rel = max_rel.max((mtl_out[i] as f64 - x64_a[i]).abs() / max_ref);
        }

        let m64 = median_f64(t_cpu64);
        let m32 = median_f64(t_cpu32);
        let mmtl = median_f64(t_mtl);
        if !found_rail && mmtl < m64 && mmtl < m32 {
            rail_cutoff = n;
            found_rail = true;
        }
        println!(
            "| `{nx}×{ny}` (`{n}`) | `{nnz}` | `{m64:.3}` | `{m32:.3}` | `{mmtl:.3}` | `{:.2}×` | `{:.2}×` | `{max_rel:.2e}` |",
            m64 / mmtl,
            m32 / mmtl
        );
    }
    println!();

    // 2C: Batched Lockstep SoA Nonlinear Toy-BSIM + 32x32 Taped-LU
    let p_batch_f32 = ctx
        .get_or_compile_pipeline("bench_batch_f32", BATCH_SOA_MSL, "batch_soa_newton_f32")
        .expect("compile batch_soa_newton_f32");
    let p_batch_ds = ctx
        .get_or_compile_pipeline("bench_batch_ds", BATCH_SOA_MSL, "batch_soa_newton_ds")
        .expect("compile batch_soa_newton_ds");

    println!(
        "### 2C. Lockstep `SoA` Batch Nonlinear Toy-BSIM + `32×32` Taped-LU (`5` Newton Iters): `Metal` vs `6`-Lane `FastPool` CPU"
    );
    println!(
        "| Batch `B` | CPU `FastPool` `FP64` (`ms`) | `Metal` `FP32` (`ms`) | `Metal` `float2` DS (`ms`) | `Metal` DS + `1` CPU `FP64` Polish (`ms`) | Speedup (`FP32` / `DS+Polish`) | Max Diff vs CPU `FP64` |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

    let mut batch_cutoff = 512usize;
    let mut found_batch = false;

    for &b_sz in &[32usize, 64, 128, 256, 512, 1024, 2048, 4096] {
        let mut b_vdd = ctx.alloc_shared::<f32>(b_sz).unwrap();
        let mut b_vth = ctx.alloc_shared::<f32>(b_sz).unwrap();
        let mut b_beta = ctx.alloc_shared::<f32>(b_sz).unwrap();
        let mut b_x32 = ctx.alloc_shared::<f32>(32 * b_sz).unwrap();
        let mut b_xhi = ctx.alloc_shared::<f32>(32 * b_sz).unwrap();
        let mut b_xlo = ctx.alloc_shared::<f32>(32 * b_sz).unwrap();

        let vdd_s = b_vdd.as_mut_slice::<f32>(b_sz);
        let vth_s = b_vth.as_mut_slice::<f32>(b_sz);
        let beta_s = b_beta.as_mut_slice::<f32>(b_sz);
        for t in 0..b_sz {
            vdd_s[t] = 1.15 + 0.15 * ((t % 17) as f32 / 16.0);
            vth_s[t] = 0.34 + 0.08 * ((t % 13) as f32 / 12.0);
            beta_s[t] = 1.2e-3 + 0.6e-3 * ((t % 11) as f32 / 10.0);
        }

        let reps = if b_sz <= 512 { 9 } else { 5 };
        let b_u32 = b_sz as u32;

        // CPU FastPool FP64 baseline (5 full Newton iters)
        let mut cpu_out = vec![[0.5_f64; 32]; b_sz];
        let mut t_cpu = Vec::with_capacity(reps);
        for rep in 0..=reps {
            cpu_out.fill([0.5_f64; 32]);
            let t0 = Instant::now();
            let vdds = b_vdd.as_slice::<f32>(b_sz);
            let vths = b_vth.as_slice::<f32>(b_sz);
            let betas = b_beta.as_slice::<f32>(b_sz);
            let out_ptr = cpu_out.as_mut_ptr() as usize;
            let b_chunks = b_sz.div_ceil(16);
            let _ = scheduler.par_for_each_with_options(
                b_chunks,
                DispatchOptions::interactive(),
                |c_idx, _| {
                    let lo = c_idx * 16;
                    let hi = (lo + 16).min(b_sz);
                    for t in lo..hi {
                        // SAFETY: Disjoint index `t`.
                        let slot = unsafe { &mut *(out_ptr as *mut [f64; 32]).add(t) };
                        batch_cpu_fp64_solve_trial(
                            vdds[t] as f64,
                            vths[t] as f64,
                            betas[t] as f64,
                            slot,
                            5,
                        );
                    }
                },
            );
            if rep > 0 {
                t_cpu.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }

        // Metal FP32
        let mut t_f32 = Vec::with_capacity(reps);
        for rep in 0..=reps {
            b_x32.as_mut_slice::<f32>(32 * b_sz).fill(0.5_f32);
            let t0 = Instant::now();
            // SAFETY: Each trial has private output slots for all 32 unknowns, with no live CPU views.
            unsafe {
                ctx.dispatch_1d(
                    &p_batch_f32,
                    &[
                        MetalBufferBinding::new(0, &b_vdd),
                        MetalBufferBinding::new(1, &b_vth),
                        MetalBufferBinding::new(2, &b_beta),
                        MetalBufferBinding::new(3, &b_x32),
                    ],
                    &[MetalBytesBinding::from_pod(4, &b_u32)],
                    b_sz,
                    0,
                )
            }
            .unwrap();
            if rep > 0 {
                t_f32.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }

        // Metal float2 DS + 1-step CPU FP64 polish
        let mut t_ds = Vec::with_capacity(reps);
        let mut t_ds_pol = Vec::with_capacity(reps);
        let mut polished = vec![[0.0_f64; 32]; b_sz];
        for rep in 0..=reps {
            b_xhi.as_mut_slice::<f32>(32 * b_sz).fill(0.5_f32);
            b_xlo.as_mut_slice::<f32>(32 * b_sz).fill(0.0_f32);
            let t0 = Instant::now();
            // SAFETY: Each trial has private output slots for all 32 unknowns, with no live CPU views.
            unsafe {
                ctx.dispatch_1d(
                    &p_batch_ds,
                    &[
                        MetalBufferBinding::new(0, &b_vdd),
                        MetalBufferBinding::new(1, &b_vth),
                        MetalBufferBinding::new(2, &b_beta),
                        MetalBufferBinding::new(3, &b_xhi),
                        MetalBufferBinding::new(4, &b_xlo),
                    ],
                    &[MetalBytesBinding::from_pod(5, &b_u32)],
                    b_sz,
                    0,
                )
            }
            .unwrap();
            let dt_gpu = t0.elapsed().as_secs_f64() * 1e3;

            // 1-step CPU FP64 polish directly reading Unified Memory `b_xhi` + `b_xlo`
            let vdds = b_vdd.as_slice::<f32>(b_sz);
            let vths = b_vth.as_slice::<f32>(b_sz);
            let betas = b_beta.as_slice::<f32>(b_sz);
            let xhi = b_xhi.as_slice::<f32>(32 * b_sz);
            let xlo = b_xlo.as_slice::<f32>(32 * b_sz);
            let pol_ptr = polished.as_mut_ptr() as usize;
            let b_chunks = b_sz.div_ceil(16);
            let _ = scheduler.par_for_each_with_options(
                b_chunks,
                DispatchOptions::interactive(),
                |c_idx, _| {
                    let lo = c_idx * 16;
                    let hi = (lo + 16).min(b_sz);
                    for t in lo..hi {
                        // SAFETY: Disjoint index `t`.
                        let slot = unsafe { &mut *(pol_ptr as *mut [f64; 32]).add(t) };
                        for i in 0..32 {
                            slot[i] = xhi[i * b_sz + t] as f64 + xlo[i * b_sz + t] as f64;
                        }
                        batch_cpu_fp64_solve_trial(
                            vdds[t] as f64,
                            vths[t] as f64,
                            betas[t] as f64,
                            slot,
                            1,
                        );
                    }
                },
            );
            let dt_tot = t0.elapsed().as_secs_f64() * 1e3;
            if rep > 0 {
                t_ds.push(dt_gpu);
                t_ds_pol.push(dt_tot);
            }
        }

        let mut max_diff = 0.0_f64;
        for t in 0..b_sz {
            for i in 0..32 {
                max_diff = max_diff.max((polished[t][i] - cpu_out[t][i]).abs());
            }
        }
        let mcpu = median_f64(t_cpu);
        let mf32 = median_f64(t_f32);
        let mds = median_f64(t_ds);
        let mpol = median_f64(t_ds_pol);
        if !found_batch && mpol < mcpu {
            batch_cutoff = b_sz;
            found_batch = true;
        }
        println!(
            "| `{b_sz}` | `{mcpu:.3}` | `{mf32:.3}` | `{mds:.3}` | `{mpol:.3}` | `{:.2}×` / `{:.2}×` | `{max_diff:.2e}` |",
            mcpu / mf32,
            mcpu / mpol
        );
    }
    println!();
    (floor_med.round() as u32, rail_cutoff, batch_cutoff)
}

/// Evaluate 4 MOSFETs end-to-end in `aarch64` NEON `float64x2_t` registers (zero stack round-trips).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_mos_soa_neon4(
    vgs: &[f64],
    vds: &[f64],
    vbs: &[f64],
    vt0: &[f64],
    beta: &[f64],
    id_out: &mut [f64],
    gm_out: &mut [f64],
    gds_out: &mut [f64],
    i: usize,
) {
    use std::arch::aarch64::*;
    #[inline(always)]
    unsafe fn exp_x2(v: float64x2_t) -> float64x2_t {
        unsafe {
            let xc = vminq_f64(vmaxq_f64(v, vdupq_n_f64(-700.0)), vdupq_n_f64(700.0));
            let kf = vrndnq_f64(vmulq_f64(xc, vdupq_n_f64(std::f64::consts::LOG2_E)));
            let k = vcvtq_s64_f64(kf);
            let r = vfmaq_f64(xc, kf, vdupq_n_f64(-0.6931471803691238));
            let r = vfmaq_f64(r, kf, vdupq_n_f64(-1.9082149292705877e-10));
            let mut p = vdupq_n_f64(2.505210838544172e-08);
            p = vfmaq_f64(vdupq_n_f64(2.755731922398589e-07), r, p);
            p = vfmaq_f64(vdupq_n_f64(2.7557319223985893e-06), r, p);
            p = vfmaq_f64(vdupq_n_f64(2.48015873015873e-05), r, p);
            p = vfmaq_f64(vdupq_n_f64(0.0001984126984126984), r, p);
            p = vfmaq_f64(vdupq_n_f64(0.001388888888888889), r, p);
            p = vfmaq_f64(vdupq_n_f64(0.008333333333333333), r, p);
            p = vfmaq_f64(vdupq_n_f64(0.041666666666666664), r, p);
            p = vfmaq_f64(vdupq_n_f64(0.16666666666666666), r, p);
            p = vfmaq_f64(vdupq_n_f64(0.5), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0), r, p);
            let scale = vreinterpretq_f64_s64(vshlq_n_s64::<52>(vaddq_s64(k, vdupq_n_s64(1023))));
            vmulq_f64(p, scale)
        }
    }
    #[inline(always)]
    unsafe fn ln_x2(v: float64x2_t) -> float64x2_t {
        unsafe {
            let bits = vreinterpretq_u64_f64(v);
            let e0 = vsubq_s64(
                vreinterpretq_s64_u64(vshrq_n_u64::<52>(bits)),
                vdupq_n_s64(1023),
            );
            let m0 = vreinterpretq_f64_u64(vorrq_u64(
                vandq_u64(bits, vdupq_n_u64(0x000f_ffff_ffff_ffff)),
                vdupq_n_u64(1023u64 << 52),
            ));
            let gt = vcgtq_f64(m0, vdupq_n_f64(std::f64::consts::SQRT_2));
            let m = vbslq_f64(gt, vmulq_f64(m0, vdupq_n_f64(0.5)), m0);
            let e = vbslq_s64(gt, vaddq_s64(e0, vdupq_n_s64(1)), e0);
            let one = vdupq_n_f64(1.0);
            let s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
            let s2 = vmulq_f64(s, s);
            let mut poly = vdupq_n_f64(1.0 / 15.0);
            poly = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), s2, poly);
            poly = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), s2, poly);
            poly = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), s2, poly);
            poly = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), s2, poly);
            poly = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), s2, poly);
            poly = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), s2, poly);
            poly = vfmaq_f64(one, s2, poly);
            vfmaq_f64(
                vmulq_f64(vmulq_f64(vdupq_n_f64(2.0), s), poly),
                vcvtq_f64_s64(e),
                vdupq_n_f64(std::f64::consts::LN_2),
            )
        }
    }
    #[inline(always)]
    unsafe fn eval_pair(
        vgs_v: float64x2_t,
        vds_v: float64x2_t,
        vbs_v: float64x2_t,
        vt0_v: float64x2_t,
        beta_v: float64x2_t,
    ) -> (float64x2_t, float64x2_t, float64x2_t) {
        unsafe {
            let nvt = vdupq_n_f64(1.32 * 0.02585);
            let inv_nvt = vdupq_n_f64(1.0 / (1.32 * 0.02585));
            let one = vdupq_n_f64(1.0);
            let phi_s = vmaxq_f64(vsubq_f64(vdupq_n_f64(0.7), vbs_v), vdupq_n_f64(0.05));
            let vth = vfmaq_f64(
                vt0_v,
                vdupq_n_f64(0.14),
                vsubq_f64(vsqrtq_f64(phi_s), vdupq_n_f64(0.7_f64.sqrt())),
            );
            let u = vminq_f64(
                vmaxq_f64(
                    vmulq_f64(vsubq_f64(vgs_v, vth), inv_nvt),
                    vdupq_n_f64(-35.0),
                ),
                vdupq_n_f64(35.0),
            );
            let eu = exp_x2(u);
            let one_p_eu = vaddq_f64(one, eu);
            let vov = vmulq_f64(nvt, ln_x2(one_p_eu));
            let dvov = vdivq_f64(eu, one_p_eu);
            let vsat = vfmaq_f64(vdupq_n_f64(0.18), vdupq_n_f64(0.55), vov);
            let a = vminq_f64(
                vmaxq_f64(vdivq_f64(vds_v, vsat), vdupq_n_f64(0.0)),
                vdupq_n_f64(20.0),
            );
            let e2 = exp_x2(vmulq_f64(vdupq_n_f64(-2.0), a));
            let th = vdivq_f64(vsubq_f64(one, e2), vaddq_f64(one, e2));
            let sech2 = vfmsq_f64(one, th, th);
            let lam = vfmaq_f64(one, vdupq_n_f64(0.05), vds_v);
            let bv = vmulq_f64(beta_v, vov);
            let bv2 = vmulq_f64(bv, vov);
            let th_lam = vmulq_f64(th, lam);
            let id = vmulq_f64(bv2, th_lam);
            let gm = vmulq_f64(vmulq_f64(vdupq_n_f64(2.0), bv), vmulq_f64(dvov, th_lam));
            let gds = vmulq_f64(
                bv2,
                vfmaq_f64(
                    vmulq_f64(vdupq_n_f64(0.05), th),
                    vdivq_f64(sech2, vsat),
                    lam,
                ),
            );
            (id, gm, gds)
        }
    }
    unsafe {
        let (id0, gm0, gds0) = eval_pair(
            vld1q_f64(vgs.as_ptr().add(i)),
            vld1q_f64(vds.as_ptr().add(i)),
            vld1q_f64(vbs.as_ptr().add(i)),
            vld1q_f64(vt0.as_ptr().add(i)),
            vld1q_f64(beta.as_ptr().add(i)),
        );
        let (id1, gm1, gds1) = eval_pair(
            vld1q_f64(vgs.as_ptr().add(i + 2)),
            vld1q_f64(vds.as_ptr().add(i + 2)),
            vld1q_f64(vbs.as_ptr().add(i + 2)),
            vld1q_f64(vt0.as_ptr().add(i + 2)),
            vld1q_f64(beta.as_ptr().add(i + 2)),
        );
        vst1q_f64(id_out.as_mut_ptr().add(i), id0);
        vst1q_f64(id_out.as_mut_ptr().add(i + 2), id1);
        vst1q_f64(gm_out.as_mut_ptr().add(i), gm0);
        vst1q_f64(gm_out.as_mut_ptr().add(i + 2), gm1);
        vst1q_f64(gds_out.as_mut_ptr().add(i), gds0);
        vst1q_f64(gds_out.as_mut_ptr().add(i + 2), gds1);
    }
}

fn bench_experiment_3() -> (usize, usize) {
    println!(
        "## Experiment 3: Supernode Frontal `SME2` Width & `SoA` `f64x4` SIMD Transistor Physics Calibration"
    );
    println!();
    println!(
        "### 3A. Supernode Frontal Update `F(128×128) -= L_21(128×W) · U_12(W×128)` (`SME2` vs Scalar Scatter)"
    );
    println!(
        "| Supernode Width `W` | Scalar Scatter (`µs`) | Frontal `SME2` GEMM (`µs`) | Speedup (`SME2 / Scalar`) |"
    );
    println!("| ---: | ---: | ---: | ---: |");

    let h = 128usize;
    let mut supernode_cutoff = 16usize;
    let mut found_sn = false;
    let opts = GemmDispatchOptions {
        backend: GemmBackendPolicy::ForceSme2,
        ..Default::default()
    };

    for &w in &[4usize, 8, 12, 16, 24, 32, 64] {
        let l21: Vec<f64> = (0..h * w).map(|i| ((i % 19) as f64 - 9.0) * 0.03).collect();
        let u12: Vec<f64> = (0..w * h).map(|i| ((i % 17) as f64 - 8.0) * 0.03).collect();
        let mut f_sc = vec![0.0_f64; h * h];
        let mut f_sm = vec![0.0_f64; h * h];
        let req = gemm_scratch_req::<f64>(h, w, h, Executor::Seq);
        let mut buf = MemBuffer::new(req);

        let reps = 25usize;
        let mut t_sc = Vec::with_capacity(reps);
        let mut t_sm = Vec::with_capacity(reps);
        for rep in 0..=reps {
            let t0 = Instant::now();
            // Scalar column-by-column Gilbert-Peierls scatter-update
            for k in 0..w {
                for j in 0..h {
                    let ukj = u12[k * h + j];
                    if ukj != 0.0 {
                        for i in 0..h {
                            f_sc[i * h + j] -= l21[i * w + k] * ukj;
                        }
                    }
                }
            }
            let d_sc = t0.elapsed().as_secs_f64() * 1e6;
            black_box(f_sc[0]);

            let t1 = Instant::now();
            gemm_with_options(
                MatrixView::from_row_major(&l21, h, w).unwrap(),
                MatrixView::from_row_major(&u12, w, h).unwrap(),
                MatrixViewMut::from_row_major(&mut f_sm, h, h).unwrap(),
                Accum::Add,
                -1.0_f64,
                Executor::Seq,
                opts,
                MemStack::new(&mut buf),
            )
            .unwrap();
            let d_sm = t1.elapsed().as_secs_f64() * 1e6;
            black_box(f_sm[0]);

            if rep > 0 {
                t_sc.push(d_sc);
                t_sm.push(d_sm);
            }
        }
        let msc = median_f64(t_sc);
        let msm = median_f64(t_sm);
        let sp = msc / msm;
        if !found_sn && sp >= 1.25 {
            supernode_cutoff = w;
            found_sn = true;
        }
        println!("| `{w}` | `{msc:.2}` | `{msm:.2}` | `{sp:.2}×` |");
    }

    println!();
    println!(
        "### 3B. `AoS` Scalar vs `4`-Wide `SoA` `f64x4` Rational-`exp`/`ln` Transistor Physics"
    );
    println!(
        "| Devices `D` | `AoS` Scalar (`ns/dev`) | `SoA` `f64x4` (`ns/dev`) | Speedup | Max Rel Diff |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: |");

    let mut soa_cutoff = 16usize;
    let mut found_soa = false;

    for &d in &[8usize, 16, 32, 64, 128, 256, 1024] {
        #[derive(Clone, Copy)]
        struct AosMos {
            vgs: f64,
            vds: f64,
            vbs: f64,
            vt0: f64,
            beta: f64,
            id: f64,
            gm: f64,
            gds: f64,
        }
        let mut aos: Vec<AosMos> = (0..d)
            .map(|i| AosMos {
                vgs: 0.45 + 0.55 * ((i % 19) as f64 / 18.0),
                vds: 0.10 + 0.90 * ((i % 17) as f64 / 16.0),
                vbs: -0.2 * ((i % 5) as f64 / 4.0),
                vt0: 0.38 + 0.04 * ((i % 11) as f64 / 10.0),
                beta: 1.5e-3 * (1.0 + 0.2 * ((i % 7) as f64)),
                id: 0.0,
                gm: 0.0,
                gds: 0.0,
            })
            .collect();

        let vgs_s: Vec<f64> = aos.iter().map(|m| m.vgs).collect();
        let vds_s: Vec<f64> = aos.iter().map(|m| m.vds).collect();
        let vbs_s: Vec<f64> = aos.iter().map(|m| m.vbs).collect();
        let vt0_s: Vec<f64> = aos.iter().map(|m| m.vt0).collect();
        let beta_s: Vec<f64> = aos.iter().map(|m| m.beta).collect();
        let mut id_s = vec![0.0_f64; d];
        let mut gm_s = vec![0.0_f64; d];
        let mut gds_s = vec![0.0_f64; d];

        let inner_loops = (65_536 / d).max(64);
        let reps = 11usize;
        let mut t_aos = Vec::with_capacity(reps);
        let mut t_soa = Vec::with_capacity(reps);
        let nvt = 1.32 * 0.02585_f64;
        let inv_nvt = 1.0 / nvt;

        for rep in 0..=reps {
            let t0 = Instant::now();
            for _ in 0..inner_loops {
                for m in &mut aos {
                    let vth = m.vt0 + 0.14 * ((0.7 - m.vbs).max(0.05).sqrt() - 0.7_f64.sqrt());
                    let u = ((m.vgs - vth) * inv_nvt).clamp(-35.0, 35.0);
                    let eu = u.exp();
                    let vov = nvt * (1.0 + eu).ln();
                    let dvov = eu / (1.0 + eu);
                    let vsat = 0.18 + 0.55 * vov;
                    let a = (m.vds / vsat).clamp(0.0, 20.0);
                    let e2 = (-2.0 * a).exp();
                    let th = (1.0 - e2) / (1.0 + e2);
                    let sech2 = 1.0 - th * th;
                    let lam = 1.0 + 0.05 * m.vds;
                    m.id = m.beta * vov * vov * th * lam;
                    m.gm = m.beta * 2.0 * vov * dvov * th * lam;
                    m.gds = m.beta * vov * vov * (sech2 / vsat * lam + 0.05 * th);
                }
                black_box(aos[0].id);
            }
            let d_aos = t0.elapsed().as_secs_f64() * 1e9 / ((inner_loops * d) as f64);

            let t1 = Instant::now();
            for _ in 0..inner_loops {
                let mut i = 0;
                while i + 4 <= d {
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: NEON is mandatory on `aarch64` and `i + 4 <= d`.
                    unsafe {
                        eval_mos_soa_neon4(
                            &vgs_s, &vds_s, &vbs_s, &vt0_s, &beta_s, &mut id_s, &mut gm_s,
                            &mut gds_s, i,
                        );
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for k in 0..4 {
                        let vth = vt0_s[i + k]
                            + 0.14 * ((0.7 - vbs_s[i + k]).max(0.05).sqrt() - 0.7_f64.sqrt());
                        let u = ((vgs_s[i + k] - vth) * inv_nvt).clamp(-35.0, 35.0);
                        let eu = u.exp();
                        let vov = nvt * (1.0 + eu).ln();
                        let dvov = eu / (1.0 + eu);
                        let vsat = 0.18 + 0.55 * vov;
                        let a = (vds_s[i + k] / vsat).clamp(0.0, 20.0);
                        let e2 = (-2.0 * a).exp();
                        let th = (1.0 - e2) / (1.0 + e2);
                        let sech2 = 1.0 - th * th;
                        let lam = 1.0 + 0.05 * vds_s[i + k];
                        id_s[i + k] = beta_s[i + k] * vov * vov * th * lam;
                        gm_s[i + k] = beta_s[i + k] * 2.0 * vov * dvov * th * lam;
                        gds_s[i + k] = beta_s[i + k] * vov * vov * (sech2 / vsat * lam + 0.05 * th);
                    }
                    i += 4;
                }
                black_box(id_s[0]);
            }
            let d_soa = t1.elapsed().as_secs_f64() * 1e9 / ((inner_loops * d) as f64);

            if rep > 0 {
                t_aos.push(d_aos);
                t_soa.push(d_soa);
            }
        }

        let mut max_rel = 0.0_f64;
        for i in 0..d {
            let denom = aos[i].id.abs().max(1e-30);
            max_rel = max_rel.max((id_s[i] - aos[i].id).abs() / denom);
        }
        let maos = median_f64(t_aos);
        let msoa = median_f64(t_soa);
        let sp = maos / msoa;
        if !found_soa && sp >= 1.2 {
            soa_cutoff = d;
            found_soa = true;
        }
        println!("| `{d}` | `{maos:.1}` | `{msoa:.1}` | `{sp:.2}×` | `{max_rel:.2e}` |");
    }
    println!();
    (supernode_cutoff, soa_cutoff)
}

fn main() {
    let t_start = Instant::now();
    let topo = HardwareTopology::detect();
    let scheduler_policy = SchedulerPolicy::default_for_host();
    let accel_pol = AccelPolicy::default_for_host();
    println!(
        "# Empirical Mixed-Precision `FP32`, Supernode, `SoA` SIMD & Unified-Memory `Metal` Calibration"
    );
    println!();
    println!(
        "- **Host CPU:** `{}` (`fast_cores = {}`, `super_cores = {}`, `efficiency_cores = {}`, `SME2_F64 = {}`)",
        topo.cpu_brand,
        topo.fast_cores,
        topo.super_cores,
        topo.efficiency_cores,
        topo.supports_sme_f64()
    );
    println!("- **SchedulerPolicy:** `{scheduler_policy}`");
    println!("- **Pre-Calibration AccelPolicy:** `{accel_pol}`");
    println!();

    let (real_min, complex_min) = bench_experiment_1();
    let (floor_us, rail_min, batch_min) = bench_experiment_2();
    let (sn_min, soa_min) = bench_experiment_3();

    println!("## Derived `AccelPolicy` & Local Benchmark Crossover Thresholds");
    println!("- `mixed_prec_real_min_dim*` = `{real_min}`");
    println!("- `mixed_prec_complex_min_dim*` = `{complex_min}`");
    println!("- `supernode_min_cols*` = `{sn_min}`");
    println!("- `metal_spmv_min_rows*` = `{rail_min}`");
    println!("- `metal_dispatch_floor_us*` = `{floor_us}`");
    println!("- `local_simd_min_items*` = `{soa_min}`");
    println!("- `local_metal_batch_min_trials*` = `{batch_min}`");
    println!(
        "\n*Total benchmark runtime: {:.2} s*",
        t_start.elapsed().as_secs_f64()
    );
}
