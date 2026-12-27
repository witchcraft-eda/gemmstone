//! Comprehensive AMD HIP (`gfx1201`) vs Zen 5 CPU benchmark suite for `gemmstone-hip`.
//!
//! Run with:
//! `cargo bench -p gemmstone-hip --bench hip_solvers_bench --all-features`
#![allow(missing_docs)]

use std::hint::black_box;
use std::time::Instant;

use gemmstone_core::{
    Accum, Complex64, ConjTrans, Executor, MemBuffer, MemStack, VectorView, VectorViewMut,
};
use gemmstone_dense::{Lu, LuOptions, LuWorkspace};
use gemmstone_hip::{
    HipAmgPreconditioner, HipBatchedDenseLu, HipBatchedSparseLu, HipBatchedSparseLuOptions,
    HipBatchedSparsePrecision, HipBatchedTapedLu, HipContext, HipCsrMatrix, HipGpuPrecision,
    HipSpdSolver, HipWmmaGemm, HipWmmaGmresIr, HipWmmaGmresIrOptions, HipWmmaGmresIrWorkspace,
    HipWmmaPrecision,
};
use gemmstone_matrix::Mat;
use gemmstone_sparse::{
    AmgOptions, AmgPreconditioner, BatchRefactorTape, CompressedMat, Coo, SpdMethod, SpdSolver,
    SpdSolverOptions, equilibrate_spd_fp32, spmv,
};

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn median_f64(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn build_2d_poisson_csr(nx: usize, ny: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 5);
    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            coo.push(row, row, 4.0);
            if ix > 0 {
                coo.push(row, row - 1, -1.0);
            }
            if ix + 1 < nx {
                coo.push(row, row + 1, -1.0);
            }
            if iy > 0 {
                coo.push(row, row - nx, -1.0);
            }
            if iy + 1 < ny {
                coo.push(row, row + nx, -1.0);
            }
        }
    }
    coo.compile_csr().expect("poisson csr").0
}

/// Power-law / circuit hub-and-spoke CSR matrix mixing dense power-rail/clock hubs
/// (256..4096 nnz/row) with sparse leaf rows (3..7 nnz/row) to stress CSR-Adaptive SpMV.
fn build_skewed_circuit_csr(n: usize) -> CompressedMat<f32, u32> {
    let mut coo = Coo::<f32, u32>::with_capacity(n, n, n * 16);
    let mut seed = 0x9E37_79B9_1357_2468_u64;
    for r in 0..n {
        coo.push(r, r, 10.0);
        if r % 256 == 0 {
            // Very long hub row (~2048 entries: power bus / substrate node)
            let span = 2048usize.min(n);
            let step = (n / span).max(1);
            let mut col = (r * 7) % step;
            let mut count = 0usize;
            while col < n && count < span {
                if col != r {
                    coo.push(r, col, (lcg_next(&mut seed) * 0.01) as f32);
                    count += 1;
                }
                col += step;
            }
        } else if r % 32 == 0 {
            // Medium bus row (~128 entries)
            for j in 1..=128usize {
                let c = (r + j * 17) % n;
                if c != r {
                    coo.push(r, c, (lcg_next(&mut seed) * 0.05) as f32);
                }
            }
        } else {
            // Short sparse leaf row (4 neighbors)
            for &off in &[1usize, 5, 19, 97] {
                let c = (r + off) % n;
                if c != r {
                    coo.push(r, c, (lcg_next(&mut seed) * 0.2) as f32);
                }
            }
        }
    }
    coo.compile_csr().expect("skewed csr").0
}

fn cpu_lu_solve_real_batch(n: usize, matrices: &[f64], rhs: &mut [f64], batch: usize) {
    let nn = n * n;
    let mut a = vec![0.0_f64; nn];
    for b in 0..batch {
        a.copy_from_slice(&matrices[b * nn..(b + 1) * nn]);
        let x = &mut rhs[b * n..(b + 1) * n];
        for k in 0..n {
            let mut p = k;
            let mut mv = a[k * n + k].abs();
            for r in (k + 1)..n {
                let v = a[r * n + k].abs();
                if v > mv {
                    mv = v;
                    p = r;
                }
            }
            if p != k {
                for c in 0..n {
                    a.swap(k * n + c, p * n + c);
                }
                x.swap(k, p);
            }
            let inv = 1.0 / a[k * n + k];
            for r in (k + 1)..n {
                let m = a[r * n + k] * inv;
                a[r * n + k] = m;
                for c in (k + 1)..n {
                    a[r * n + c] = (-m).mul_add(a[k * n + c], a[r * n + c]);
                }
                x[r] = (-m).mul_add(x[k], x[r]);
            }
        }
        for k in (0..n).rev() {
            let mut s = x[k];
            for c in (k + 1)..n {
                s = (-a[k * n + c]).mul_add(x[c], s);
            }
            x[k] = s / a[k * n + k];
        }
    }
}

fn cpu_lu_solve_complex_batch(
    n: usize,
    matrices: &[Complex64],
    rhs: &mut [Complex64],
    batch: usize,
) {
    let nn = n * n;
    let mut a = vec![Complex64::new(0.0, 0.0); nn];
    for b in 0..batch {
        a.copy_from_slice(&matrices[b * nn..(b + 1) * nn]);
        let x = &mut rhs[b * n..(b + 1) * n];
        for k in 0..n {
            let mut p = k;
            let mut mv = a[k * n + k].re.hypot(a[k * n + k].im);
            for r in (k + 1)..n {
                let v = a[r * n + k].re.hypot(a[r * n + k].im);
                if v > mv {
                    mv = v;
                    p = r;
                }
            }
            if p != k {
                for c in 0..n {
                    a.swap(k * n + c, p * n + c);
                }
                x.swap(k, p);
            }
            let pv = a[k * n + k];
            for r in (k + 1)..n {
                let m = a[r * n + k] / pv;
                a[r * n + k] = m;
                for c in (k + 1)..n {
                    let ukc = a[k * n + c];
                    a[r * n + c] -= m * ukc;
                }
                let xk = x[k];
                x[r] -= m * xk;
            }
        }
        for k in (0..n).rev() {
            let mut s = x[k];
            for c in (k + 1)..n {
                s -= a[k * n + c] * x[c];
            }
            x[k] = s / a[k * n + k];
        }
    }
}

fn cpu_taped_complex_batch(
    tape: &BatchRefactorTape,
    slots: &mut [Complex64],
    rhs: &mut [Complex64],
    batch: usize,
) {
    let n = tape.nrows();
    let diag = tape.diag_slots();
    let div_ptr = tape.div_ptr();
    let div_ops = tape.div_ops();
    let fma_ptr = tape.fma_ptr();
    let fma_ops = tape.fma_ops();
    let fwd_ops = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();
    for lane in 0..batch {
        for k in 0..n {
            let piv = slots[diag[k] as usize * batch + lane];
            for op in &div_ops[div_ptr[k] as usize..div_ptr[k + 1] as usize] {
                slots[op.dst_slot as usize * batch + lane] /= piv;
            }
            for op in &fma_ops[fma_ptr[k] as usize..fma_ptr[k + 1] as usize] {
                let lv = slots[op.l_slot as usize * batch + lane];
                let uv = slots[op.u_slot as usize * batch + lane];
                slots[op.dst_slot as usize * batch + lane] -= lv * uv;
            }
        }
        for op in fwd_ops {
            let lv = slots[op.slot as usize * batch + lane];
            let sv = rhs[op.src_row as usize * batch + lane];
            rhs[op.dst_row as usize * batch + lane] -= lv * sv;
        }
        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = rhs[k * batch + lane];
            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = slots[op.slot as usize * batch + lane];
                let xv = rhs[op.src_row as usize * batch + lane];
                sum -= uv * xv;
            }
            let d = slots[diag[k] as usize * batch + lane];
            rhs[k * batch + lane] = sum / d;
        }
    }
}

fn bench_batched_dense_lu() {
    println!("\n=== 1. HipBatchedDenseLu vs Zen 5 CPU ===");
    let mut seed = 0x55AA_1234_5678_9ABC_u64;
    for &(b, n) in &[(1024usize, 16usize), (2048, 16), (1024, 32), (2048, 32)] {
        let mut mats_r = vec![0.0_f64; b * n * n];
        let mut rhs_r = vec![0.0_f64; b * n];
        for bi in 0..b {
            for r in 0..n {
                for c in 0..n {
                    let mut v = lcg_next(&mut seed) * 0.1;
                    if r == c {
                        v += 6.0 + 0.0005 * (bi as f64);
                    }
                    mats_r[bi * n * n + r * n + c] = v;
                }
                rhs_r[bi * n + r] = lcg_next(&mut seed);
            }
        }

        // CPU real reference
        let mut x_cpu = rhs_r.clone();
        cpu_lu_solve_real_batch(n, &mats_r, &mut x_cpu, b);
        let mut cpu_times = Vec::new();
        for _ in 0..3 {
            x_cpu.copy_from_slice(&rhs_r);
            let t0 = Instant::now();
            cpu_lu_solve_real_batch(n, &mats_r, &mut x_cpu, b);
            cpu_times.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(&x_cpu);
        }
        let cpu_ms = median_f64(cpu_times);

        // GPU real DoubleSingle + FP64 polish & Fp32 + FP64 polish
        for prec in [HipGpuPrecision::Fp32, HipGpuPrecision::DoubleSingle] {
            let solver = HipBatchedDenseLu::new(prec)
                .with_chunk_size(256)
                .with_polish_steps(2);
            let mut x = rhs_r.clone();
            let mut ok = vec![false; b];
            let _ = solver
                .solve_real_batch(n, &mats_r, &mut x, &mut ok)
                .unwrap();
            let mut walls = Vec::new();
            let mut gpu_ms_last = 0.0;
            let mut berr_last = 0.0;
            for _ in 0..3 {
                x.copy_from_slice(&rhs_r);
                let t0 = Instant::now();
                let rep = solver
                    .solve_real_batch(n, &mats_r, &mut x, &mut ok)
                    .unwrap();
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
                gpu_ms_last = f64::from(rep.gpu_ms.unwrap_or(0.0));
                berr_last = rep.max_backward_error;
            }
            let wall_ms = median_f64(walls);
            println!(
                "DenseLU real B={b:4} N={n:2} {prec:?}: wall={wall_ms:7.2} ms (gpu={gpu_ms_last:6.3} ms), cpu={cpu_ms:7.2} ms, speedup={:.2}x, berr={berr_last:.2e}",
                cpu_ms / wall_ms
            );
        }

        // Complex batch
        let mut mats_c = vec![Complex64::new(0.0, 0.0); b * n * n];
        let mut rhs_c = vec![Complex64::new(0.0, 0.0); b * n];
        for bi in 0..b {
            for r in 0..n {
                for c in 0..n {
                    let mut re = lcg_next(&mut seed) * 0.1;
                    let im = lcg_next(&mut seed) * 0.1;
                    if r == c {
                        re += 6.0 + 0.0005 * (bi as f64);
                    }
                    mats_c[bi * n * n + r * n + c] = Complex64::new(re, im);
                }
                rhs_c[bi * n + r] = Complex64::new(lcg_next(&mut seed), lcg_next(&mut seed));
            }
        }
        let mut xc_cpu = rhs_c.clone();
        cpu_lu_solve_complex_batch(n, &mats_c, &mut xc_cpu, b);
        let mut cpu_ctimes = Vec::new();
        for _ in 0..3 {
            xc_cpu.copy_from_slice(&rhs_c);
            let t0 = Instant::now();
            cpu_lu_solve_complex_batch(n, &mats_c, &mut xc_cpu, b);
            cpu_ctimes.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(&xc_cpu);
        }
        let cpu_cms = median_f64(cpu_ctimes);

        for prec in [HipGpuPrecision::Fp32, HipGpuPrecision::DoubleSingle] {
            let solver = HipBatchedDenseLu::new(prec)
                .with_chunk_size(256)
                .with_polish_steps(2);
            let mut x = rhs_c.clone();
            let mut ok = vec![false; b];
            let _ = solver
                .solve_complex_batch(n, &mats_c, &mut x, &mut ok)
                .unwrap();
            let mut walls = Vec::new();
            let mut gpu_ms_last = 0.0;
            let mut berr_last = 0.0;
            for _ in 0..3 {
                x.copy_from_slice(&rhs_c);
                let t0 = Instant::now();
                let rep = solver
                    .solve_complex_batch(n, &mats_c, &mut x, &mut ok)
                    .unwrap();
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
                gpu_ms_last = f64::from(rep.gpu_ms.unwrap_or(0.0));
                berr_last = rep.max_backward_error;
            }
            let wall_ms = median_f64(walls);
            println!(
                "DenseLU cplx B={b:4} N={n:2} {prec:?}: wall={wall_ms:7.2} ms (gpu={gpu_ms_last:6.3} ms), cpu={cpu_cms:7.2} ms, speedup={:.2}x, berr={berr_last:.2e}",
                cpu_cms / wall_ms
            );
        }

        // VRAM-resident HipBatchedDenseWorkspace repeated solve (zero H2D/D2H, HipGraphExec)
        for prec in [HipGpuPrecision::Fp32, HipGpuPrecision::DoubleSingle] {
            let solver = HipBatchedDenseLu::new(prec).with_polish_steps(0);
            if let Ok(mut ws) = solver.create_real_workspace(n, b) {
                ws.upload_real_aos(&mats_r, &rhs_r, b).unwrap();
                let _ = solver.solve_device_resident(&mut ws, b).unwrap();
                let reps = 10usize;
                let t0 = Instant::now();
                for _ in 0..reps {
                    let _ = solver.solve_device_resident(&mut ws, b).unwrap();
                }
                let vram_ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                println!(
                    "DenseLU VRAM real B={b:4} N={n:2} {prec:?} (graph={}): vram={vram_ms:6.3} ms, cpu={cpu_ms:7.2} ms, speedup={:.2}x",
                    ws.is_using_hip_graph(),
                    cpu_ms / vram_ms
                );
            }
            if let Ok(mut ws) = solver.create_complex_workspace(n, b) {
                ws.upload_complex_aos(&mats_c, &rhs_c, b).unwrap();
                let _ = solver.solve_device_resident(&mut ws, b).unwrap();
                let reps = 10usize;
                let t0 = Instant::now();
                for _ in 0..reps {
                    let _ = solver.solve_device_resident(&mut ws, b).unwrap();
                }
                let vram_ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                println!(
                    "DenseLU VRAM cplx B={b:4} N={n:2} {prec:?} (graph={}): vram={vram_ms:6.3} ms, cpu={cpu_cms:7.2} ms, speedup={:.2}x",
                    ws.is_using_hip_graph(),
                    cpu_cms / vram_ms
                );
            }
        }
    }
}

fn bench_batched_taped_lu() {
    println!("\n=== 2. HipBatchedTapedLu vs Zen 5 CPU (6x6 Poisson N=36) ===");
    let mut seed = 0x1122_3344_5566_7788_u64;
    let csr_tape = build_2d_poisson_csr(6, 6);
    let tape = BatchRefactorTape::compile_from_sparse(csr_tape.as_view()).unwrap();
    let taped_gpu = HipBatchedTapedLu::new(tape.clone());
    let n = tape.nrows();
    let ns = tape.num_slots();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();

    for &b in &[2048usize, 4096usize] {
        let mut slots_base = vec![0.0_f64; ns * b];
        let mut rhs_base = vec![0.0_f64; n * b];
        for r in 0..n {
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let c = col_idx[s] as usize;
                let base_val = if r == c { 6.0 } else { -0.45 };
                for lane in 0..b {
                    slots_base[s * b + lane] = base_val + 0.05 * lcg_next(&mut seed);
                }
            }
            for lane in 0..b {
                rhs_base[r * b + lane] = lcg_next(&mut seed);
            }
        }

        // CPU real reference
        let mut ok_cpu = vec![false; b];
        let mut s_cpu = slots_base.clone();
        let mut r_cpu = rhs_base.clone();
        let _ = tape
            .factor_and_solve_pivoted_soa(&mut s_cpu, &mut r_cpu, b, b, 1e-18, &mut ok_cpu)
            .unwrap();
        let mut cpu_times = Vec::new();
        for _ in 0..5 {
            s_cpu.copy_from_slice(&slots_base);
            r_cpu.copy_from_slice(&rhs_base);
            let t0 = Instant::now();
            let _ = tape
                .factor_and_solve_pivoted_soa(&mut s_cpu, &mut r_cpu, b, b, 1e-18, &mut ok_cpu)
                .unwrap();
            cpu_times.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(&r_cpu);
        }
        let cpu_ms = median_f64(cpu_times);

        for &(prec, polish) in &[
            (HipGpuPrecision::DoubleSingle, 0usize),
            (HipGpuPrecision::Fp32, 2usize),
            (HipGpuPrecision::DoubleSingle, 2usize),
        ] {
            let mut s = slots_base.clone();
            let mut r = rhs_base.clone();
            let mut ok = vec![false; b];
            let _ = taped_gpu
                .factor_and_solve_pivoted_f64(&mut s, &mut r, b, b, prec, 1e-18, polish, &mut ok)
                .unwrap();
            let mut walls = Vec::new();
            let mut gpu_ms_last = 0.0;
            let mut berr_last = None;
            for _ in 0..5 {
                s.copy_from_slice(&slots_base);
                r.copy_from_slice(&rhs_base);
                let t0 = Instant::now();
                let rep = taped_gpu
                    .factor_and_solve_pivoted_f64(
                        &mut s, &mut r, b, b, prec, 1e-18, polish, &mut ok,
                    )
                    .unwrap();
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
                gpu_ms_last = f64::from(rep.gpu_ms.unwrap_or(0.0));
                berr_last = rep.max_backward_error;
            }
            let wall_ms = median_f64(walls);
            println!(
                "TapedLU real B={b:4} N={n} slots={ns} {prec:?} pol={polish}: wall={wall_ms:7.2} ms (gpu={gpu_ms_last:6.3} ms), cpu={cpu_ms:7.2} ms, speedup={:.2}x, berr={berr_last:?}",
                cpu_ms / wall_ms
            );
        }

        // Complex taped LU
        let mut cs_base = vec![Complex64::new(0.0, 0.0); ns * b];
        let mut cr_base = vec![Complex64::new(0.0, 0.0); n * b];
        for i in 0..slots_base.len() {
            cs_base[i] = Complex64::new(slots_base[i], 0.15 * lcg_next(&mut seed));
        }
        for i in 0..rhs_base.len() {
            cr_base[i] = Complex64::new(rhs_base[i], lcg_next(&mut seed));
        }
        let mut cs_cpu = cs_base.clone();
        let mut cr_cpu = cr_base.clone();
        cpu_taped_complex_batch(&tape, &mut cs_cpu, &mut cr_cpu, b);
        let mut cpu_ctimes = Vec::new();
        for _ in 0..3 {
            cs_cpu.copy_from_slice(&cs_base);
            cr_cpu.copy_from_slice(&cr_base);
            let t0 = Instant::now();
            cpu_taped_complex_batch(&tape, &mut cs_cpu, &mut cr_cpu, b);
            cpu_ctimes.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(&cr_cpu);
        }
        let cpu_cms = median_f64(cpu_ctimes);

        for &(prec, polish) in &[
            (HipGpuPrecision::DoubleSingle, 0usize),
            (HipGpuPrecision::Fp32, 2usize),
            (HipGpuPrecision::DoubleSingle, 2usize),
        ] {
            let mut cs = cs_base.clone();
            let mut cr = cr_base.clone();
            let mut ok = vec![false; b];
            let _ = taped_gpu
                .factor_and_solve_pivoted_c64(&mut cs, &mut cr, b, b, prec, 1e-18, polish, &mut ok)
                .unwrap();
            let mut walls = Vec::new();
            let mut gpu_ms_last = 0.0;
            let mut berr_last = None;
            for _ in 0..3 {
                cs.copy_from_slice(&cs_base);
                cr.copy_from_slice(&cr_base);
                let t0 = Instant::now();
                let rep = taped_gpu
                    .factor_and_solve_pivoted_c64(
                        &mut cs, &mut cr, b, b, prec, 1e-18, polish, &mut ok,
                    )
                    .unwrap();
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
                gpu_ms_last = f64::from(rep.gpu_ms.unwrap_or(0.0));
                berr_last = rep.max_backward_error;
            }
            let wall_ms = median_f64(walls);
            println!(
                "TapedLU cplx B={b:4} N={n} slots={ns} {prec:?} pol={polish}: wall={wall_ms:7.2} ms (gpu={gpu_ms_last:6.3} ms), cpu={cpu_cms:7.2} ms, speedup={:.2}x, berr={berr_last:?}",
                cpu_cms / wall_ms
            );
        }

        // VRAM-resident HipBatchedTapedWorkspace (Monte Carlo / Newton repeated solve in VRAM)
        for prec in [HipGpuPrecision::Fp32, HipGpuPrecision::DoubleSingle] {
            if let Ok(mut ws) = taped_gpu.create_real_workspace(b, prec) {
                ws.upload_slots_f64(&slots_base, b, b).unwrap();
                ws.upload_rhs_f64(&rhs_base, b, b).unwrap();
                let _ = taped_gpu
                    .factor_and_solve_device_resident(&mut ws, b, 1e-18)
                    .unwrap();
                let reps = 20usize;
                let t0 = Instant::now();
                for _ in 0..reps {
                    let _ = taped_gpu
                        .factor_and_solve_device_resident(&mut ws, b, 1e-18)
                        .unwrap();
                }
                let vram_ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                let _ = taped_gpu.solve_device_resident(&mut ws, b, 1e-18).unwrap();
                let t1 = Instant::now();
                for _ in 0..reps {
                    let _ = taped_gpu.solve_device_resident(&mut ws, b, 1e-18).unwrap();
                }
                let solve_only_ms = t1.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                println!(
                    "TapedLU VRAM real B={b:4} N={n} slots={ns} {prec:?} (graph={}): factor+solve={vram_ms:6.3} ms (solve_only={solve_only_ms:6.3} ms), cpu={cpu_ms:7.2} ms, speedup={:.2}x",
                    ws.is_using_hip_graph(),
                    cpu_ms / vram_ms
                );
            }
            if let Ok(mut ws) = taped_gpu.create_complex_workspace(b, prec) {
                ws.upload_slots_c64(&cs_base, b, b).unwrap();
                ws.upload_rhs_c64(&cr_base, b, b).unwrap();
                let _ = taped_gpu
                    .factor_and_solve_device_resident(&mut ws, b, 1e-18)
                    .unwrap();
                let reps = 20usize;
                let t0 = Instant::now();
                for _ in 0..reps {
                    let _ = taped_gpu
                        .factor_and_solve_device_resident(&mut ws, b, 1e-18)
                        .unwrap();
                }
                let vram_ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                println!(
                    "TapedLU VRAM cplx B={b:4} N={n} slots={ns} {prec:?} (graph={}): factor+solve={vram_ms:6.3} ms, cpu={cpu_cms:7.2} ms, speedup={:.2}x",
                    ws.is_using_hip_graph(),
                    cpu_cms / vram_ms
                );
            }
        }
    }
}

fn bench_csr_spmv() {
    println!("\n=== 3. CSR SpMV (Device-Resident & Host Slices) vs Zen 5 CPU ===");
    let ctx = HipContext::global();
    let cases: Vec<(&str, CompressedMat<f32, u32>)> = vec![
        ("Poisson 128x128 (N=16384)", {
            let c64 = build_2d_poisson_csr(128, 128);
            equilibrate_spd_fp32(c64.as_view()).unwrap().0
        }),
        ("Poisson 256x256 (N=65536)", {
            let c64 = build_2d_poisson_csr(256, 256);
            equilibrate_spd_fp32(c64.as_view()).unwrap().0
        }),
        (
            "Skewed Circuit (N=32768, hubs up to 2048 nnz)",
            build_skewed_circuit_csr(32_768),
        ),
    ];

    for (label, mat) in &cases {
        let n = mat.nrows();
        let nnz = mat.nnz();
        let x: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
        let mut y_cpu = vec![0.0_f32; n];

        // CPU SpMV
        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut y_cpu),
            Accum::Replace,
            1.0_f32,
        )
        .unwrap();
        let iters = 50usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            spmv(
                mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y_cpu),
                Accum::Replace,
                1.0_f32,
            )
            .unwrap();
            black_box(&y_cpu);
        }
        let cpu_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        if let Some(ctx) = ctx {
            let hip_csr = HipCsrMatrix::from_csr(mat.as_view()).unwrap();
            let dev_x = ctx.upload_device(&x).unwrap();
            let mut dev_y = ctx.alloc_device::<f32>(n).unwrap();
            // Warmup
            for _ in 0..5 {
                hip_csr.spmv_buffers(&dev_x, &mut dev_y, 1.0, 0.0).unwrap();
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                hip_csr.spmv_buffers(&dev_x, &mut dev_y, 1.0, 0.0).unwrap();
            }
            let gpu_dev_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let mut y_gpu = vec![0.0_f32; n];
            for _ in 0..5 {
                hip_csr.spmv_slices(&x, &mut y_gpu, 1.0, 0.0).unwrap();
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                hip_csr.spmv_slices(&x, &mut y_gpu, 1.0, 0.0).unwrap();
                black_box(&y_gpu);
            }
            let gpu_host_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Effective CSR bytes read+written: values (4*nnz) + col_idx (4*nnz) + row_ptr (4*(n+1)) + x (4*n) + y (4*n)
            let bytes = (nnz * 8 + n * 12) as f64;
            let bw_gbps = bytes / (gpu_dev_us * 1e-6) / 1e9;
            println!(
                "SpMV {label} nnz={nnz:7}: gpu_dev={gpu_dev_us:7.1} us ({bw_gbps:6.1} GB/s), gpu_host={gpu_host_us:7.1} us, cpu={cpu_us:7.1} us, dev_speedup={:.2}x",
                cpu_us / gpu_dev_us
            );
        } else {
            println!("SpMV {label} nnz={nnz:7}: cpu={cpu_us:7.1} us (HIP unavailable)");
        }
    }
}

fn bench_amg_and_spd() {
    println!("\n=== 4. HipAmgPreconditioner & HipSpdSolver vs Zen 5 CPU ===");
    for &(nx, ny) in &[(128usize, 128usize), (256, 256)] {
        let csr64 = build_2d_poisson_csr(nx, ny);
        let n = csr64.nrows();
        let rhs64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.013).sin() + 0.5).collect();
        let (csr32, _) = equilibrate_spd_fp32(csr64.as_view()).unwrap();
        let r32: Vec<f32> = rhs64.iter().map(|&v| v as f32).collect();
        let mut z32 = vec![0.0_f32; n];

        // CPU AMG V-cycle per-call us
        let cpu_amg =
            AmgPreconditioner::build_with_options(csr32.as_view(), AmgOptions::default()).unwrap();
        let mut cpu_scratch = MemBuffer::new(cpu_amg.cycle_scratch_req(0, Executor::Seq));
        for _ in 0..3 {
            cpu_amg
                .apply_slices(&r32, &mut z32, (Executor::Seq, &mut cpu_scratch))
                .unwrap();
        }
        let v_iters = 20usize;
        let t0 = Instant::now();
        for _ in 0..v_iters {
            cpu_amg
                .apply_slices(&r32, &mut z32, (Executor::Seq, &mut cpu_scratch))
                .unwrap();
            black_box(&z32);
        }
        let cpu_vcycle_us = t0.elapsed().as_secs_f64() * 1e6 / (v_iters as f64);

        // GPU AMG V-cycle per-call us
        let mut hip_amg =
            HipAmgPreconditioner::build_with_min_level_nodes(csr32.as_view(), 1024).unwrap();
        for _ in 0..3 {
            hip_amg.try_apply(&r32, &mut z32).unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..v_iters {
            hip_amg.try_apply(&r32, &mut z32).unwrap();
            black_box(&z32);
        }
        let gpu_vcycle_us = t0.elapsed().as_secs_f64() * 1e6 / (v_iters as f64);
        println!(
            "AMG V-cycle {nx}x{ny} (N={n:5}, gpu_lvls={}): gpu={gpu_vcycle_us:7.1} us, cpu={cpu_vcycle_us:7.1} us, speedup={:.2}x",
            hip_amg.num_gpu_levels(),
            cpu_vcycle_us / gpu_vcycle_us
        );

        // Full SPD solve (CPU SpdSolver vs HipSpdSolver)
        let mut opts = SpdSolverOptions {
            method: SpdMethod::MixedPcgAmg,
            ..Default::default()
        };
        opts.iterative.rtol = 1e-10;

        let t0 = Instant::now();
        let mut cpu_spd = SpdSolver::prepare(csr64.as_view(), opts).unwrap();
        let cpu_prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let (_xc, cpu_rep) = cpu_spd.solve(&rhs64).unwrap();
        let cpu_solve_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let mut hip_spd =
            HipSpdSolver::prepare_with_hip_cutoff(csr64.as_view(), opts, 1024).unwrap();
        let hip_prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let (_xg, hip_rep) = hip_spd.solve(&rhs64).unwrap();
        let hip_solve_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "SpdSolver   {nx}x{ny} (N={n:5}, graph={}): gpu_solve={hip_solve_ms:7.2} ms (prep={hip_prep_ms:5.1} ms, vcycles={}), cpu_solve={cpu_solve_ms:7.2} ms (prep={cpu_prep_ms:5.1} ms, out={:?}), speedup={:.2}x (hip_out={:?})",
            hip_spd.is_using_hip_graph(),
            hip_spd.gpu_vcycles_executed(),
            cpu_rep.outcome,
            cpu_solve_ms / hip_solve_ms,
            hip_rep.outcome
        );

        // Multi-level AMG hierarchy (strength_threshold = 0.2 -> 3..4 GPU levels captured into HipGraph!)
        let ml_amg_opts = AmgOptions::default().with_strength_threshold(0.2);
        let cpu_ml = AmgPreconditioner::build_with_options(csr32.as_view(), ml_amg_opts).unwrap();
        let mut cpu_ml_scratch = MemBuffer::new(cpu_ml.cycle_scratch_req(0, Executor::Seq));
        for _ in 0..3 {
            cpu_ml
                .apply_slices(&r32, &mut z32, (Executor::Seq, &mut cpu_ml_scratch))
                .unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..v_iters {
            cpu_ml
                .apply_slices(&r32, &mut z32, (Executor::Seq, &mut cpu_ml_scratch))
                .unwrap();
            black_box(&z32);
        }
        let cpu_ml_us = t0.elapsed().as_secs_f64() * 1e6 / (v_iters as f64);

        let mut hip_ml =
            HipAmgPreconditioner::build_with_options(csr32.as_view(), ml_amg_opts, 512).unwrap();
        for _ in 0..3 {
            hip_ml.try_apply(&r32, &mut z32).unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..v_iters {
            hip_ml.try_apply(&r32, &mut z32).unwrap();
            black_box(&z32);
        }
        let gpu_ml_us = t0.elapsed().as_secs_f64() * 1e6 / (v_iters as f64);

        let mut ml_opts = SpdSolverOptions {
            method: SpdMethod::MixedPcgAmg,
            amg: ml_amg_opts,
            ..Default::default()
        };
        ml_opts.iterative.rtol = 1e-10;
        let mut cpu_ml_spd = SpdSolver::prepare(csr64.as_view(), ml_opts).unwrap();
        let t0 = Instant::now();
        let (_xc2, cpu_ml_rep) = cpu_ml_spd.solve(&rhs64).unwrap();
        let cpu_ml_solve_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut hip_ml_spd =
            HipSpdSolver::prepare_with_hip_cutoff(csr64.as_view(), ml_opts, 512).unwrap();
        let t0 = Instant::now();
        let (_xg2, hip_ml_rep) = hip_ml_spd.solve(&rhs64).unwrap();
        let hip_ml_solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "AMG-ML(0.2) {nx}x{ny} (N={n:5}, gpu_lvls={}, graph={}): vcycle gpu={gpu_ml_us:6.1} us vs cpu={cpu_ml_us:6.1} us ({:.2}x) | solve gpu={hip_ml_solve_ms:6.2} ms (vc={}) vs cpu={cpu_ml_solve_ms:6.2} ms ({:.2}x) [cpu={:?}, hip={:?}]",
            hip_ml.num_gpu_levels(),
            hip_ml.is_using_hip_graph(),
            cpu_ml_us / gpu_ml_us,
            hip_ml_spd.gpu_vcycles_executed(),
            cpu_ml_solve_ms / hip_ml_solve_ms,
            cpu_ml_rep.outcome,
            hip_ml_rep.outcome
        );
    }
}

fn bench_wmma_and_gmres_ir() {
    println!("\n=== 5. RDNA 4 HipWmmaGemm & HipWmmaGmresIr vs Zen 5 CPU FP64 LU ===");
    for &m in &[1024usize, 2048usize, 4096usize] {
        let a: Vec<f32> = (0..m * m)
            .map(|i| (((i * 7 + 3) % 9) as f32 - 4.0) * 0.125)
            .collect();
        let b: Vec<f32> = (0..m * m)
            .map(|i| (((i * 11 + 5) % 9) as f32 - 4.0) * 0.125)
            .collect();
        let mut c = vec![0.0_f32; m * m];
        let flops = 2.0 * (m as f64).powi(3);
        for prec in [
            HipWmmaPrecision::Fp16,
            HipWmmaPrecision::Bf16,
            HipWmmaPrecision::Fp8E4m3,
        ] {
            let (mut gpu_ms, mut wall_ms, mut tflops) = (0.0, 0.0, 0.0);
            if m <= 2048 {
                let _ =
                    HipWmmaGemm::gemm_row_major(m, m, m, &a, &b, &mut c, 1.0, 0.0, prec).unwrap();
                let mut gpu_samples = Vec::new();
                let mut wall_samples = Vec::new();
                for _ in 0..5 {
                    let t0 = Instant::now();
                    let gm = HipWmmaGemm::gemm_row_major(m, m, m, &a, &b, &mut c, 1.0, 0.0, prec)
                        .unwrap()
                        .unwrap_or(0.0) as f64;
                    wall_samples.push(t0.elapsed().as_secs_f64() * 1e3);
                    gpu_samples.push(gm);
                }
                gpu_ms = median_f64(gpu_samples);
                wall_ms = median_f64(wall_samples);
                tflops = if gpu_ms > 0.0 {
                    flops / (gpu_ms * 1e-3) / 1e12
                } else {
                    0.0
                };
            }

            // Measure honest sustained device-resident WMMA TFLOP/s over back-to-back launches!
            let mut dev_tflops_wall = 0.0;
            let mut dev_ms_wall = 0.0;
            let mut packed_tflops = 0.0;
            let mut packed_ms = 0.0;
            let packed_tag = if prec == HipWmmaPrecision::Fp8E4m3 {
                "packed8"
            } else {
                "packed16"
            };
            if let Some(ctx) = HipContext::global() {
                let dev_a = ctx.upload_device(&a).unwrap();
                let dev_b = ctx.upload_device(&b).unwrap();
                let mut dev_c = ctx.alloc_device::<f32>(m * m).unwrap();
                let fl = ctx.create_flight().unwrap();
                let _ =
                    HipWmmaGemm::gemm_buffers(m, m, m, &dev_a, &dev_b, &mut dev_c, 1.0, 0.0, prec)
                        .unwrap();
                let reps = if m >= 4096 { 10usize } else { 20usize };
                let t0 = Instant::now();
                for _ in 0..reps {
                    // SAFETY: Buffers are alive until `fl.synchronize()` below.
                    unsafe {
                        HipWmmaGemm::enqueue_gemm_buffers(
                            &fl, m, m, m, &dev_a, m, &dev_b, m, &mut dev_c, m, 1.0, 0.0, prec,
                        )
                        .unwrap();
                    }
                }
                fl.synchronize().unwrap();
                dev_ms_wall = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                dev_tflops_wall = flops / (dev_ms_wall * 1e-3) / 1e12;

                if prec == HipWmmaPrecision::Fp8E4m3 {
                    let mut dev_a8 = ctx.alloc_device::<u8>(m * m).unwrap();
                    let mut dev_b8 = ctx.alloc_device::<u8>(m * m).unwrap();
                    HipWmmaGemm::pack_f32_to_fp8_buffer(&fl, &dev_a, &mut dev_a8, m * m).unwrap();
                    HipWmmaGemm::pack_f32_to_fp8_buffer(&fl, &dev_b, &mut dev_b8, m * m).unwrap();
                    // SAFETY: Buffers live through `fl.synchronize()`.
                    unsafe {
                        HipWmmaGemm::enqueue_gemm_packed_u8_buffers(
                            &fl, m, m, m, &dev_a8, m, &dev_b8, m, &mut dev_c, m, 1.0, 0.0,
                        )
                        .unwrap();
                    }
                    fl.synchronize().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..reps {
                        // SAFETY: Buffers live through `fl.synchronize()`.
                        unsafe {
                            HipWmmaGemm::enqueue_gemm_packed_u8_buffers(
                                &fl, m, m, m, &dev_a8, m, &dev_b8, m, &mut dev_c, m, 1.0, 0.0,
                            )
                            .unwrap();
                        }
                    }
                    fl.synchronize().unwrap();
                    packed_ms = t1.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                    packed_tflops = flops / (packed_ms * 1e-3) / 1e12;
                } else {
                    // Native packed 16-bit (u16) WMMA TFLOP/s
                    let mut dev_a16 = ctx.alloc_device::<u16>(m * m).unwrap();
                    let mut dev_b16 = ctx.alloc_device::<u16>(m * m).unwrap();
                    HipWmmaGemm::pack_f32_buffer(&fl, &dev_a, &mut dev_a16, m * m, prec).unwrap();
                    HipWmmaGemm::pack_f32_buffer(&fl, &dev_b, &mut dev_b16, m * m, prec).unwrap();
                    // SAFETY: Buffers live through `fl.synchronize()`.
                    unsafe {
                        HipWmmaGemm::enqueue_gemm_packed_buffers(
                            &fl, m, m, m, &dev_a16, m, &dev_b16, m, &mut dev_c, m, 1.0, 0.0, prec,
                        )
                        .unwrap();
                    }
                    fl.synchronize().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..reps {
                        // SAFETY: Buffers live through `fl.synchronize()`.
                        unsafe {
                            HipWmmaGemm::enqueue_gemm_packed_buffers(
                                &fl, m, m, m, &dev_a16, m, &dev_b16, m, &mut dev_c, m, 1.0, 0.0,
                                prec,
                            )
                            .unwrap();
                        }
                    }
                    fl.synchronize().unwrap();
                    packed_ms = t1.elapsed().as_secs_f64() * 1e3 / (reps as f64);
                    packed_tflops = flops / (packed_ms * 1e-3) / 1e12;
                }
            }
            println!(
                "WmmaGemm {prec:?} {m:4}x{m:4}x{m:4}: f32_in={dev_ms_wall:6.3} ms ({dev_tflops_wall:6.2} TF/s), {packed_tag}={packed_ms:6.3} ms ({packed_tflops:6.2} TF/s), host_wall={wall_ms:6.2} ms (evt={gpu_ms:6.3} ms / {tflops:6.2} TF)"
            );
        }
    }

    let mut seed = 0xCAFE_FACE_9988_7766_u64;
    for &n in &[512usize, 1024usize] {
        let mut a = Mat::<f64>::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                a[(r, c)] = lcg_next(&mut seed) * 0.05;
            }
            let row_scale = 10.0_f64.powf(-2.0 + 4.0 * (r as f64) / (n as f64));
            a[(r, r)] += 8.0;
            for c in 0..n {
                a[(r, c)] *= row_scale;
            }
        }
        let b: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();

        // Zen 5 CPU FP64 LU reference
        let mut lu_ws = LuWorkspace::new();
        let req = Lu::<f64>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(n, 1, Executor::Seq));
        let mut mem = MemBuffer::new(req);
        // warmup
        {
            let lu = lu_ws
                .factor_with(a.view(), LuOptions::default(), (Executor::Seq, &mut mem))
                .unwrap();
            let mut xm = Mat::from_fn(n, 1, |i, _| b[i]);
            lu.solve_in_place(
                xm.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        }
        let mut cpu_times = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let lu = lu_ws
                .factor_with(a.view(), LuOptions::default(), (Executor::Seq, &mut mem))
                .unwrap();
            let mut xm = Mat::from_fn(n, 1, |i, _| b[i]);
            lu.solve_in_place(
                xm.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
            cpu_times.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(&xm);
        }
        let cpu_ms = median_f64(cpu_times);

        let mut wmma_ws = HipWmmaGmresIrWorkspace::with_capacity(n, 20);
        let mut x_ws = vec![0.0_f64; n];

        for prec in [
            HipWmmaPrecision::Fp16,
            HipWmmaPrecision::Bf16,
            HipWmmaPrecision::Fp8E4m3,
        ] {
            let opts = HipWmmaGmresIrOptions {
                wmma_precision: prec,
                block_size: 64,
                ..Default::default()
            };
            let _ = HipWmmaGmresIr::solve(a.view(), &b, opts).unwrap();
            let mut walls = Vec::new();
            let mut last_rep = None;
            for _ in 0..3 {
                let t0 = Instant::now();
                let (_x, rep) = HipWmmaGmresIr::solve(a.view(), &b, opts).unwrap();
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
                last_rep = Some(rep);
            }
            let wall_ms = median_f64(walls);
            let rep = last_rep.unwrap();
            println!(
                "WmmaGmresIr {prec:?} N={n:4}: wall={wall_ms:7.2} ms, cpu_lu64={cpu_ms:7.2} ms, speedup={:.2}x, mode={:?}, ir={}, gmres={}, berr={:.2e}",
                cpu_ms / wall_ms,
                rep.mode,
                rep.ir_iterations,
                rep.gmres_iterations,
                rep.backward_error
            );

            // Warm zero-alloc workspace + cached HipGraphExec replay (`solve_into`)!
            let _ =
                HipWmmaGmresIr::solve_into(a.view(), &b, &mut x_ws, opts, &mut wmma_ws).unwrap();
            let mut ws_walls = Vec::new();
            let mut ws_rep = None;
            for _ in 0..5 {
                let t0 = Instant::now();
                let r = HipWmmaGmresIr::solve_into(a.view(), &b, &mut x_ws, opts, &mut wmma_ws)
                    .unwrap();
                ws_walls.push(t0.elapsed().as_secs_f64() * 1e3);
                ws_rep = Some(r);
            }
            let ws_ms = median_f64(ws_walls);
            let wrep = ws_rep.unwrap();
            println!(
                "WmmaGmresIr-WS {prec:?} N={n:4} (graph={}): wall={ws_ms:7.2} ms, cpu_lu64={cpu_ms:7.2} ms, speedup={:.2}x, mode={:?}, ir={}, gmres={}, berr={:.2e}",
                wmma_ws.is_using_hip_graph(),
                cpu_ms / ws_ms,
                wrep.mode,
                wrep.ir_iterations,
                wrep.gmres_iterations,
                wrep.backward_error
            );
        }
    }
}

fn main() {
    if let Some(ctx) = HipContext::global() {
        let info = ctx.info();
        println!(
            "HIP Device: {} ({}, wave{}, {} MPs, {:.2} GiB VRAM, graphs={})",
            info.name,
            info.gcn_arch_name,
            info.wavefront_size,
            info.multi_processor_count,
            info.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0),
            ctx.supports_graphs()
        );
    } else {
        println!("HIP Device: UNAVAILABLE (CPU fallback)");
    }

    bench_batched_dense_lu();
    bench_batched_taped_lu();
    bench_batched_sparse_lu();
    bench_csr_spmv();
    bench_amg_and_spd();
    bench_wmma_and_gmres_ir();
}

fn bench_batched_sparse_lu() {
    println!(
        "\n=== 2b. HipBatchedSparseLu (GM16: 64 KiB XOR-Swizzled LDS + HipGraph + Zen 5 Polish) ==="
    );
    let mut seed = 0x7777_4444_1111_8888_u64;
    for &(nx, ny, label) in &[
        (5usize, 5usize, "5x5 Tier-1 Full-LDS (N=25)"),
        (6usize, 6usize, "6x6 Tier-2 (N=36)"),
        (8usize, 8usize, "8x8 Tier-2 (N=64)"),
    ] {
        let nominal = build_2d_poisson_csr(nx, ny);
        let n = nominal.nrows();
        let nnz = nominal.nnz();
        let rp = nominal.pattern().ptrs();
        let ci = nominal.pattern().indices();

        for &b in &[1024usize, 2048usize] {
            let mut vals_batch = vec![0.0_f64; b * nnz];
            let mut rhs_batch = vec![0.0_f64; b * n];
            for lane in 0..b {
                for r in 0..n {
                    for pos in rp[r] as usize..rp[r + 1] as usize {
                        let base = if r == ci[pos] as usize { 6.0 } else { -0.45 };
                        vals_batch[lane * nnz + pos] = base + 0.05 * lcg_next(&mut seed);
                    }
                    rhs_batch[lane * n + r] = lcg_next(&mut seed);
                }
            }

            for prec in [
                HipBatchedSparsePrecision::Fp32,
                HipBatchedSparsePrecision::DoubleSingle,
            ] {
                let opts = HipBatchedSparseLuOptions::default_real()
                    .with_precision(prec)
                    .with_polish_fp64(true)
                    .with_chunk_size(512)
                    .with_max_batch_size(b)
                    .with_max_nrhs(1)
                    .with_use_hip_graph(true);
                let mut solver =
                    HipBatchedSparseLu::prepare_from_sample_f64(nominal.as_view(), opts).unwrap();
                let mut x_out = vec![0.0_f64; b * n];

                // Warmup
                let _ = solver
                    .solve_batch_f64(&vals_batch, &rhs_batch, &mut x_out, b, 1, Executor::Seq)
                    .unwrap();
                let _ = solver
                    .factor_vram_f64(&vals_batch, b, Executor::Seq)
                    .unwrap();
                let _ = solver
                    .solve_vram_f64(&rhs_batch, &mut x_out, 1, Executor::Seq)
                    .unwrap();

                let mut stream_ms = Vec::new();
                let mut last_berr = 0.0_f64;
                for _ in 0..5 {
                    let t0 = Instant::now();
                    let rep = solver
                        .solve_batch_f64(&vals_batch, &rhs_batch, &mut x_out, b, 1, Executor::Seq)
                        .unwrap();
                    stream_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    last_berr = rep.max_berr;
                }
                let mut vfac_ms = Vec::new();
                for _ in 0..5 {
                    let t0 = Instant::now();
                    let _ = solver
                        .factor_vram_f64(&vals_batch, b, Executor::Seq)
                        .unwrap();
                    vfac_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let mut vsol_ms = Vec::new();
                for _ in 0..5 {
                    let t0 = Instant::now();
                    let _ = solver
                        .solve_vram_f64(&rhs_batch, &mut x_out, 1, Executor::Seq)
                        .unwrap();
                    vsol_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                println!(
                    "HipBatchedSparseLu {label} slots={:3} B={b:4} {prec:?}: stream={:6.2}ms | vram_factor={:6.2}ms, vram_solve={:6.2}ms | berr={last_berr:.1e}",
                    solver.num_slots(),
                    median_f64(stream_ms),
                    median_f64(vfac_ms),
                    median_f64(vsol_ms),
                );
            }
        }
    }
}
