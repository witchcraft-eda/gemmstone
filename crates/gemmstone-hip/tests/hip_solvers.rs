//! Live AMD HIP GPU (`gfx1201`) and `CAULDRUN_DISABLE_HIP=1` verification suite for
//! `gemmstone-hip`: batched dense LU (real & complex), batched taped sparse LU (real & complex),
//! overlapped Zen 5 `FP64` polish, CSR/AMG/SPD solver, and RDNA 4 `FP16`/`BF16` WMMA GMRES-IR.
#![cfg(all(feature = "dense", feature = "sparse"))]

use std::sync::{Mutex, OnceLock};

use gemmstone_core::Complex64;

/// Serialize tests that mix direct `HipContext::upload_device` (legacy-stream `hipMemset`)
/// with sibling tests performing `HipGraph` capture under ROCm 7.2 Windows.
fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}
use gemmstone_dense::componentwise_backward_error;
use gemmstone_hip::{
    HipAmgPreconditioner, HipBatchedDenseLu, HipBatchedSparseLu, HipBatchedSparseLuOptions,
    HipBatchedSparsePrecision, HipBatchedTapedLu, HipContext, HipCoreKernels, HipCsrMatrix,
    HipGpuPrecision, HipSpdSolver, HipWmmaGemm, HipWmmaGmresIr, HipWmmaGmresIrOptions,
    HipWmmaGmresIrWorkspace, HipWmmaPrecision, WmmaPrecision, build_csr_adaptive_blocks,
    f32_to_fp8_e4m3, fp8_e4m3_to_f32, hip_disabled_by_env,
};
use gemmstone_matrix::Mat;
use gemmstone_sparse::{
    AmgOptions, BatchRefactorTape, CompressedMat, Coo, SpdMethod, SpdSolverOptions,
    equilibrate_spd_fp32,
};

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn build_2d_poisson_csr(nx: usize, ny: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);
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

#[test]
fn hip_batched_dense_lu_real_and_complex_with_overlapped_fp64_polish() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let n = 20usize;
    let batch = 160usize; // > 2 * chunk_size (64) to exercise double-buffered HipFlight overlap!
    let mut seed = 0x1234_5678_9ABC_DEF0u64;

    // Build diagonally boosted real matrices & RHS
    let mut mats_r = vec![0.0_f64; batch * n * n];
    let mut rhs_r = vec![0.0_f64; batch * n];
    for b in 0..batch {
        for r in 0..n {
            for c in 0..n {
                let mut v = lcg_next(&mut seed);
                if r == c {
                    v += 8.0 + (b as f64) * 0.01;
                }
                mats_r[b * n * n + r * n + c] = v;
            }
            rhs_r[b * n + r] = lcg_next(&mut seed);
        }
    }

    for prec in [
        HipGpuPrecision::Fp32,
        HipGpuPrecision::Auto,
        HipGpuPrecision::Fp64,
    ] {
        let solver = HipBatchedDenseLu::new(prec)
            .with_chunk_size(48)
            .with_polish_steps(3);
        let mut x = rhs_r.clone();
        let mut ok = vec![false; batch];
        let rep = solver
            .solve_real_batch(n, &mats_r, &mut x, &mut ok)
            .expect("real batched dense LU");
        assert_eq!(rep.solved, batch);
        assert!(ok.iter().all(|&v| v));
        assert_eq!(rep.used_hip, hip_active);
        assert!(
            rep.max_backward_error <= 64.0 * (n as f64) * f64::EPSILON,
            "real batched dense LU prec={prec:?}: max_berr={:.3e}",
            rep.max_backward_error
        );
    }

    // Complex batch
    let mut mats_c = vec![Complex64::new(0.0, 0.0); batch * n * n];
    let mut rhs_c = vec![Complex64::new(0.0, 0.0); batch * n];
    for b in 0..batch {
        for r in 0..n {
            for c in 0..n {
                let mut re = lcg_next(&mut seed);
                let im = lcg_next(&mut seed);
                if r == c {
                    re += 8.5 + (b as f64) * 0.01;
                }
                mats_c[b * n * n + r * n + c] = Complex64::new(re, im);
            }
            rhs_c[b * n + r] = Complex64::new(lcg_next(&mut seed), lcg_next(&mut seed));
        }
    }

    for prec in [HipGpuPrecision::Fp32, HipGpuPrecision::DoubleSingle] {
        let solver = HipBatchedDenseLu::new(prec)
            .with_chunk_size(48)
            .with_polish_steps(3);
        let mut x = rhs_c.clone();
        let mut ok = vec![false; batch];
        let rep = solver
            .solve_complex_batch(n, &mats_c, &mut x, &mut ok)
            .expect("complex batched dense LU");
        assert_eq!(rep.solved, batch);
        assert!(ok.iter().all(|&v| v));
        assert_eq!(rep.used_hip, hip_active);
        assert!(
            rep.max_backward_error <= 64.0 * (n as f64) * f64::EPSILON,
            "complex batched dense LU prec={prec:?}: max_berr={:.3e}",
            rep.max_backward_error
        );
    }
}

#[test]
fn hip_batched_taped_lu_real_and_complex_parity_and_polish() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let csr = build_2d_poisson_csr(6, 6); // 36-node sparse SPD/MNA mesh
    let tape = BatchRefactorTape::compile_from_sparse(csr.as_view()).expect("compile tape");
    let taped_gpu = HipBatchedTapedLu::new(tape.clone());
    assert_eq!(taped_gpu.is_using_hip(), hip_active);

    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let batch = 320usize; // > 256 chunk size -> exercises double-buffered HipFlight overlap
    let stride = batch;
    let mut seed = 0x55AA_33CC_7788_1122u64;

    // Extract nominal slot values by building SoA directly from the tape's CSR structure
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let mut slots_base = vec![0.0_f64; num_slots * stride];
    let mut rhs_base = vec![0.0_f64; n * stride];
    for r in 0..n {
        for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
            let c = col_idx[s] as usize;
            let base_val = if r == c { 6.0 } else { -0.45 };
            for lane in 0..batch {
                let jitter = 0.08 * lcg_next(&mut seed);
                slots_base[s * stride + lane] = base_val + jitter;
            }
        }
        for lane in 0..batch {
            rhs_base[r * stride + lane] = lcg_next(&mut seed);
        }
    }

    // CPU reference
    let mut cpu_slots = slots_base.clone();
    let mut cpu_rhs = rhs_base.clone();
    let mut cpu_ok = vec![false; batch];
    let cpu_stable = tape
        .factor_and_solve_pivoted_soa(
            &mut cpu_slots,
            &mut cpu_rhs,
            batch,
            stride,
            1e-18,
            &mut cpu_ok,
        )
        .expect("cpu taped lu");
    assert_eq!(cpu_stable, batch);

    // 1. Real GPU DoubleSingle (unpolished < 1e-11 vs CPU) & Fp32/DoubleSingle with Zen 5 FP64 polish
    for &(prec, polish) in &[
        (HipGpuPrecision::DoubleSingle, 0usize),
        (HipGpuPrecision::Fp32, 3usize),
        (HipGpuPrecision::Auto, 2usize),
        (HipGpuPrecision::Fp64, 1usize),
    ] {
        let mut s = slots_base.clone();
        let mut r = rhs_base.clone();
        let mut ok = vec![false; batch];
        let rep = taped_gpu
            .factor_and_solve_pivoted_f64(
                &mut s, &mut r, batch, stride, prec, 1e-18, polish, &mut ok,
            )
            .expect("hip taped real");
        assert_eq!(rep.stable_lanes, batch);
        assert_eq!(rep.used_hip, hip_active);
        let max_diff = r
            .iter()
            .zip(cpu_rhs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let tol = if polish > 0 { 1e-12 } else { 1e-10 };
        assert!(
            max_diff < tol,
            "taped real prec={prec:?} polish={polish}: max_diff={max_diff:.3e}"
        );
        if hip_active && polish > 0 {
            let berr = rep.max_backward_error.unwrap();
            assert!(berr < 1e-13, "taped real polish berr={berr:.3e}");
        }
    }

    // 2. Complex GPU taped LU (`DoubleSingle` & `Fp32` + Zen 5 `Complex64` polish)
    let mut c_slots_base = vec![Complex64::new(0.0, 0.0); num_slots * stride];
    let mut c_rhs_base = vec![Complex64::new(0.0, 0.0); n * stride];
    for i in 0..slots_base.len() {
        c_slots_base[i] = Complex64::new(slots_base[i], 0.15 * lcg_next(&mut seed));
    }
    for i in 0..rhs_base.len() {
        c_rhs_base[i] = Complex64::new(rhs_base[i], lcg_next(&mut seed));
    }
    for &(prec, polish) in &[
        (HipGpuPrecision::Fp32, 3usize),
        (HipGpuPrecision::DoubleSingle, 2usize),
    ] {
        let mut cs = c_slots_base.clone();
        let mut cr = c_rhs_base.clone();
        let mut ok = vec![false; batch];
        let rep = taped_gpu
            .factor_and_solve_pivoted_c64(
                &mut cs, &mut cr, batch, stride, prec, 1e-18, polish, &mut ok,
            )
            .expect("hip taped complex");
        assert_eq!(rep.stable_lanes, batch);
        assert_eq!(rep.used_hip, hip_active);
        if hip_active {
            let berr = rep.max_backward_error.unwrap();
            assert!(
                berr < 1e-13,
                "taped complex prec={prec:?} polish={polish}: berr={berr:.3e}"
            );
        }
    }
}

#[test]
fn hip_core_kernels_csr_amg_and_spd_solver() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let csr64 = build_2d_poisson_csr(64, 64); // 4096 unknowns
    let n = csr64.nrows();
    let mut seed = 0xCAFE_BABE_1020_3040u64;
    let rhs64: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();

    if hip_active {
        let ctx = HipContext::global().unwrap();
        let kernels = HipCoreKernels::global().unwrap();
        let flight = ctx.create_flight().unwrap();

        // Verify dot_reduce_f32 and run_axpby_f32
        let a_h: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
        let b_h: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.3).collect();
        let dev_a = ctx.upload_device(&a_h).unwrap();
        let mut dev_b = ctx.upload_device(&b_h).unwrap();
        let dot_gpu = kernels
            .run_dot_f32(ctx, &flight, &dev_a, &dev_b, n)
            .unwrap();
        let dot_cpu: f64 = a_h
            .iter()
            .zip(&b_h)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        assert!((dot_gpu - dot_cpu).abs() / dot_cpu.abs().max(1.0) < 1e-5);

        kernels
            .run_axpby_f32(&flight, &dev_a, &mut dev_b, n, 2.5, -1.5)
            .unwrap();
        let mut b_out = vec![0.0_f32; n];
        dev_b.copy_to_host(&mut b_out).unwrap();
        for i in 0..n {
            let expected = 2.5 * a_h[i] - 1.5 * b_h[i];
            assert!((b_out[i] - expected).abs() < 1e-4);
        }

        // Verify HipCsrMatrix SpMV
        let (csr32, _) = equilibrate_spd_fp32(csr64.as_view()).unwrap();
        let hip_csr = HipCsrMatrix::from_csr(csr32.as_view()).unwrap();
        let mut y_gpu = vec![0.0_f32; n];
        hip_csr.spmv_slices(&a_h, &mut y_gpu, 1.0, 0.0).unwrap();
        let rp = csr32.pattern().ptrs();
        let ci = csr32.pattern().indices();
        let vv = csr32.values();
        for r in 0..n {
            let mut acc = 0.0_f32;
            for k in rp[r] as usize..rp[r + 1] as usize {
                acc = vv[k].mul_add(a_h[ci[k] as usize], acc);
            }
            assert!((y_gpu[r] - acc).abs() < 1e-5);
        }

        // Verify HipAmgPreconditioner directly
        let mut amg = HipAmgPreconditioner::build_with_min_level_nodes(csr32.as_view(), 512)
            .expect("hip amg");
        assert!(amg.is_using_hip());
        assert!(amg.num_gpu_levels() >= 1);
        let mut z = vec![0.0_f32; n];
        amg.try_apply(&a_h, &mut z).unwrap();
        assert_eq!(amg.gpu_vcycles_executed(), 1);
        assert!(z.iter().all(|v| v.is_finite()));
    }

    // Verify HipSpdSolver (GPU AMG + FP64 MixedPcg on live GPU, transparent CPU fallback if disabled)
    let mut opts = SpdSolverOptions {
        method: SpdMethod::MixedPcgAmg,
        ..Default::default()
    };
    opts.iterative.rtol = 1e-10;
    let mut solver = HipSpdSolver::prepare_with_hip_cutoff(csr64.as_view(), opts, 1024)
        .expect("hip spd prepare");
    assert_eq!(solver.used_hip(), hip_active);
    let (x, report) = solver.solve(&rhs64).expect("hip spd solve");
    if hip_active {
        assert!(solver.gpu_vcycles_executed() > 0);
    }
    let out = report.outcome.expect("iterative outcome");
    out.ensure_converged()
        .expect("HipSpdSolver did not converge");
    // Verify exact FP64 residual ||b - A x|| / ||b|| <= 1e-9
    let rp = csr64.pattern().ptrs();
    let ci = csr64.pattern().indices();
    let vv = csr64.values();
    let mut res2 = 0.0_f64;
    let mut rhs2 = 0.0_f64;
    for r in 0..n {
        let mut ax = 0.0_f64;
        for k in rp[r] as usize..rp[r + 1] as usize {
            ax = vv[k].mul_add(x[ci[k] as usize], ax);
        }
        let d = rhs64[r] - ax;
        res2 += d * d;
        rhs2 += rhs64[r] * rhs64[r];
    }
    let rel = (res2 / rhs2).sqrt();
    assert!(rel < 1e-9, "HipSpdSolver rel_res={rel:.3e}");
}

#[test]
fn hip_rdna4_wmma_gemm_and_3precision_gmres_ir_certified_backward_error() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let mut seed = 0xDEAD_BEEF_4242_1337u64;

    // 1. Verify raw RDNA 4 FP16 & BF16 16x16x16 hardware WMMA GEMM on asymmetric + non-aligned shapes!
    if hip_active {
        for &(m, n, k) in &[(16usize, 16usize, 16usize), (37, 53, 41), (64, 64, 64)] {
            // Exact half-precision representable integers / quarters so FP16/BF16 WMMA is exact!
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 7 + 3) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| (((i * 11 + 5) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let c0: Vec<f32> = (0..m * n)
                .map(|i| (((i * 3 + 1) % 7) as f32 - 3.0) * 0.5)
                .collect();
            let alpha = -1.0_f32;
            let beta = 1.0_f32;

            let mut c_ref = c0.clone();
            for r in 0..m {
                for col in 0..n {
                    let mut sum = 0.0_f32;
                    for kk in 0..k {
                        sum += a[r * k + kk] * b[kk * n + col];
                    }
                    c_ref[r * n + col] = alpha * sum + beta * c0[r * n + col];
                }
            }

            for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
                let mut c_gpu = c0.clone();
                HipWmmaGemm::gemm_row_major(m, n, k, &a, &b, &mut c_gpu, alpha, beta, prec)
                    .expect("wmma gemm");
                let max_err = c_gpu
                    .iter()
                    .zip(&c_ref)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "WMMA GEMM ({m}x{n}x{k}) prec={prec:?}: max_err={max_err:.3e}"
                );
            }
        }
    }

    // 2. Verify 3-precision HipWmmaGmresIr certifies O(n * eps_64) backward error across
    //    both FP16 and BF16 and across well-conditioned and ill-conditioned matrices!
    let n = 96usize;
    let target_tol = 64.0 * (n as f64) * f64::EPSILON;

    // Generate dense matrix with controlled singular/diagonal spectrum (kappa ~ 1e3 and 1e6)
    for &diag_boost in &[4.0_f64, 0.25_f64] {
        let mut a = Mat::<f64>::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                a[(r, c)] = lcg_next(&mut seed) * 0.15;
            }
            // Scale rows across 4 orders of magnitude to stress Ruiz equilibration!
            let row_scale = 10.0_f64.powf(-2.0 + 4.0 * (r as f64) / (n as f64));
            a[(r, r)] += diag_boost;
            for c in 0..n {
                a[(r, c)] *= row_scale;
            }
        }
        let b: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();

        for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
            let opts = HipWmmaGmresIrOptions {
                wmma_precision: prec,
                block_size: 32,
                ..Default::default()
            };
            let (x, rep) = HipWmmaGmresIr::solve(a.view(), &b, opts).expect("wmma gmres-ir");
            assert!(
                rep.converged && rep.backward_error <= target_tol,
                "HipWmmaGmresIr prec={prec:?} boost={diag_boost}: berr={:.3e} > tol={target_tol:.3e} rep={rep:?}",
                rep.backward_error
            );
            let verified = componentwise_backward_error(
                a.view(),
                gemmstone_core::VectorView::from_slice(&b),
                gemmstone_core::VectorView::from_slice(&x),
            )
            .expect("backward error");
            assert!(verified <= target_tol);
            if hip_active && diag_boost >= 4.0 {
                assert!(
                    rep.used_hip_wmma,
                    "expected live RDNA 4 WMMA path for prec={prec:?}, got {rep:?}"
                );
            }
            if !hip_active {
                assert!(!rep.used_hip_wmma);
            }
        }
    }
}

#[test]
fn hip_vram_resident_workspaces_dense_and_taped_real_and_complex() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let csr = build_2d_poisson_csr(6, 6);
    let tape = BatchRefactorTape::compile_from_sparse(csr.as_view()).expect("compile tape");
    let taped_gpu = HipBatchedTapedLu::new(tape.clone());
    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let batch = 512usize;
    let mut seed = 0x1357_2468_ABCD_EF01_u64;

    if !hip_active {
        assert!(!taped_gpu.is_using_hip());
        assert!(
            taped_gpu
                .create_real_workspace(batch, HipGpuPrecision::DoubleSingle)
                .is_err()
        );
        assert!(
            HipBatchedDenseLu::new(HipGpuPrecision::DoubleSingle)
                .create_real_workspace(16, batch)
                .is_err()
        );
        return;
    }

    let ctx = HipContext::global().expect("hip ctx");
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let mut slots_base = vec![0.0_f64; num_slots * batch];
    let mut rhs1 = vec![0.0_f64; n * batch];
    let mut rhs2 = vec![0.0_f64; n * batch];
    for r in 0..n {
        for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
            let c = col_idx[s] as usize;
            let base_val = if r == c { 6.0 } else { -0.45 };
            for lane in 0..batch {
                slots_base[s * batch + lane] = base_val + 0.06 * lcg_next(&mut seed);
            }
        }
        for lane in 0..batch {
            rhs1[r * batch + lane] = lcg_next(&mut seed);
            rhs2[r * batch + lane] = lcg_next(&mut seed) * 2.5;
        }
    }

    // CPU reference for rhs1 and rhs2
    let mut cpu_slots = slots_base.clone();
    let mut cpu_x1 = rhs1.clone();
    let mut cpu_ok = vec![false; batch];
    tape.factor_and_solve_pivoted_soa(
        &mut cpu_slots,
        &mut cpu_x1,
        batch,
        batch,
        1e-18,
        &mut cpu_ok,
    )
    .expect("cpu ref 1");
    let mut cpu_slots2 = slots_base.clone();
    let mut cpu_x2 = rhs2.clone();
    tape.factor_and_solve_pivoted_soa(
        &mut cpu_slots2,
        &mut cpu_x2,
        batch,
        batch,
        1e-18,
        &mut cpu_ok,
    )
    .expect("cpu ref 2");

    // 1. Taped VRAM-resident real: factor once, solve two distinct RHS vectors in VRAM!
    let mut ws = taped_gpu
        .create_real_workspace(batch, HipGpuPrecision::DoubleSingle)
        .expect("taped real workspace");
    ws.upload_slots_f64(&slots_base, batch, batch)
        .expect("upload slots");
    let rep_f = taped_gpu
        .factor_device_resident(&mut ws, batch, 1e-18)
        .expect("factor device resident");
    assert!(rep_f.used_hip);
    assert_eq!(ws.is_using_hip_graph(), ctx.supports_graphs());

    for (rhs_in, cpu_ref) in [(&rhs1, &cpu_x1), (&rhs2, &cpu_x2)] {
        ws.upload_rhs_f64(rhs_in, batch, batch).expect("upload rhs");
        let rep_s = taped_gpu
            .solve_device_resident(&mut ws, batch, 1e-18)
            .expect("solve device resident");
        assert!(rep_s.used_hip);
        let mut ok = vec![false; batch];
        assert_eq!(ws.download_status(&mut ok).expect("status"), batch);
        let mut got = vec![0.0_f64; n * batch];
        ws.download_rhs_f64(&mut got, batch, batch)
            .expect("download rhs");
        let max_diff = got
            .iter()
            .zip(cpu_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "taped VRAM-resident solve_only diff={max_diff:.3e}"
        );
    }

    // 2. Taped VRAM-resident complex factor_and_solve
    let mut c_slots = vec![Complex64::new(0.0, 0.0); num_slots * batch];
    let mut c_rhs = vec![Complex64::new(0.0, 0.0); n * batch];
    for i in 0..c_slots.len() {
        c_slots[i] = Complex64::new(slots_base[i], 0.12 * lcg_next(&mut seed));
    }
    for i in 0..c_rhs.len() {
        c_rhs[i] = Complex64::new(rhs1[i], lcg_next(&mut seed));
    }
    let mut c_ws = taped_gpu
        .create_complex_workspace(batch, HipGpuPrecision::DoubleSingle)
        .expect("taped complex workspace");
    c_ws.upload_slots_c64(&c_slots, batch, batch)
        .expect("upload c slots");
    c_ws.upload_rhs_c64(&c_rhs, batch, batch)
        .expect("upload c rhs");
    let rep_c = taped_gpu
        .factor_and_solve_device_resident(&mut c_ws, batch, 1e-18)
        .expect("taped complex device resident");
    assert!(rep_c.used_hip);
    let mut c_ok = vec![false; batch];
    assert_eq!(c_ws.download_status(&mut c_ok).expect("c status"), batch);
    let mut c_got = vec![Complex64::new(0.0, 0.0); n * batch];
    c_ws.download_rhs_c64(&mut c_got, batch, batch)
        .expect("download c rhs");
    // Verify complex residual directly against `c_slots` & `c_rhs`
    let mut max_rel_c = 0.0_f64;
    for lane in 0..batch {
        for r in 0..n {
            let mut ax = Complex64::new(0.0, 0.0);
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let c = col_idx[s] as usize;
                ax += c_slots[s * batch + lane] * c_got[c * batch + lane];
            }
            let diff = c_rhs[r * batch + lane] - ax;
            let err = diff.re.hypot(diff.im);
            max_rel_c = max_rel_c.max(err);
        }
    }
    assert!(
        max_rel_c < 1e-10,
        "taped VRAM-resident complex residual={max_rel_c:.3e}"
    );

    // 3. Dense VRAM-resident real & complex workspaces
    let nd = 16usize;
    let bd = 256usize;
    let mut mats_r = vec![0.0_f64; bd * nd * nd];
    let mut rhs_r = vec![0.0_f64; bd * nd];
    for b in 0..bd {
        for r in 0..nd {
            for c in 0..nd {
                let mut v = lcg_next(&mut seed) * 0.2;
                if r == c {
                    v += 6.0;
                }
                mats_r[b * nd * nd + r * nd + c] = v;
            }
            rhs_r[b * nd + r] = lcg_next(&mut seed);
        }
    }
    let dense_solver = HipBatchedDenseLu::new(HipGpuPrecision::DoubleSingle).with_polish_steps(0);
    let mut d_ws = dense_solver
        .create_real_workspace(nd, bd)
        .expect("dense real workspace");
    d_ws.upload_real_aos(&mats_r, &rhs_r, bd)
        .expect("upload dense real");
    let rep_d = dense_solver
        .solve_device_resident(&mut d_ws, bd)
        .expect("dense solve device resident");
    assert!(rep_d.used_hip);
    assert_eq!(d_ws.is_using_hip_graph(), ctx.supports_graphs());
    let mut d_ok = vec![false; bd];
    assert_eq!(d_ws.download_status(&mut d_ok).expect("d status"), bd);
    let mut d_x = vec![0.0_f64; bd * nd];
    d_ws.download_real_rhs_aos(&mut d_x, bd)
        .expect("download dense x");
    for b in 0..bd {
        for r in 0..nd {
            let mut ax = 0.0_f64;
            for c in 0..nd {
                ax += mats_r[b * nd * nd + r * nd + c] * d_x[b * nd + c];
            }
            assert!((ax - rhs_r[b * nd + r]).abs() < 1e-10);
        }
    }
}

#[test]
fn hip_csr_adaptive_skewed_spmv_and_multilevel_graph_amg() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();

    // 1. Skewed CSR matrix mixing empty rows, short rows (4 nnz), medium rows (48 nnz), and
    //    long hub rows (512 nnz) to exercise BOTH CSR-Stream and CSR-Vector wave32 paths!
    let n = 2048usize;
    let mut coo = Coo::<f32, u32>::with_capacity(n, n, n * 16);
    let mut seed = 0x7777_8888_9999_AAAA_u64;
    for r in 0..n {
        if r % 512 == 7 {
            continue; // Intentional empty row!
        }
        coo.push(r, r, 5.0);
        if r % 256 == 0 {
            for j in 1..=512usize {
                let c = (r + j * 3) % n;
                if c != r {
                    coo.push(r, c, (lcg_next(&mut seed) * 0.05) as f32);
                }
            }
        } else if r % 64 == 0 {
            for j in 1..=48usize {
                let c = (r + j * 11) % n;
                if c != r {
                    coo.push(r, c, (lcg_next(&mut seed) * 0.1) as f32);
                }
            }
        } else {
            for &off in &[1usize, 3, 17, 73] {
                let c = (r + off) % n;
                if c != r {
                    coo.push(r, c, (lcg_next(&mut seed) * 0.25) as f32);
                }
            }
        }
    }
    let mat = coo.compile_csr().expect("skewed csr").0;
    let blocks = build_csr_adaptive_blocks(mat.pattern().ptrs());
    assert!(blocks.len() > 2);
    assert_eq!(*blocks.first().unwrap(), 0);
    assert_eq!(*blocks.last().unwrap(), n as u32);

    if hip_active {
        let hip_csr = HipCsrMatrix::from_csr(mat.as_view()).expect("hip skewed csr");
        assert_eq!(hip_csr.num_row_blocks(), blocks.len() - 1);
        let x: Vec<f32> = (0..n).map(|i| ((i % 31) as f32 - 15.0) * 0.125).collect();
        let y0: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.2).collect();
        let rp = mat.pattern().ptrs();
        let ci = mat.pattern().indices();
        let vv = mat.values();

        for &(alpha, beta) in &[(1.0_f32, 0.0_f32), (-0.75_f32, 0.5_f32)] {
            let mut y_gpu = y0.clone();
            hip_csr
                .spmv_slices(&x, &mut y_gpu, alpha, beta)
                .expect("skewed spmv");
            for r in 0..n {
                let mut acc = 0.0_f32;
                for k in rp[r] as usize..rp[r + 1] as usize {
                    acc = vv[k].mul_add(x[ci[k] as usize], acc);
                }
                let want = alpha * acc + beta * y0[r];
                assert!(
                    (y_gpu[r] - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "skewed CSR-Adaptive mismatch row {r}: got={} want={want}",
                    y_gpu[r]
                );
            }
        }
    }

    // 2. Multi-level HipGraph-captured AMG (`strength_threshold = 0.2` -> multiple GPU levels!)
    let csr64 = build_2d_poisson_csr(96, 96); // 9,216 unknowns
    let n_amg = csr64.nrows();
    let rhs64: Vec<f64> = (0..n_amg)
        .map(|i| ((i as f64) * 0.017).cos() + 0.3)
        .collect();
    let mut opts = SpdSolverOptions {
        method: SpdMethod::MixedPcgAmg,
        amg: AmgOptions::default().with_strength_threshold(0.2),
        ..Default::default()
    };
    opts.iterative.rtol = 1e-10;
    let mut spd = HipSpdSolver::prepare_with_hip_cutoff(csr64.as_view(), opts, 512)
        .expect("multilevel hip spd");
    assert_eq!(spd.used_hip(), hip_active);
    if hip_active {
        let ctx = HipContext::global().unwrap();
        assert!(spd.num_gpu_levels() >= 2, "expected >= 2 GPU AMG levels");
        assert_eq!(spd.is_using_hip_graph(), ctx.supports_graphs());
    }
    let (x, rep) = spd.solve(&rhs64).expect("multilevel solve");
    rep.outcome
        .expect("outcome")
        .ensure_converged()
        .expect("multilevel converged");
    let rp = csr64.pattern().ptrs();
    let ci = csr64.pattern().indices();
    let vv = csr64.values();
    let mut res2 = 0.0_f64;
    let mut rhs2 = 0.0_f64;
    for r in 0..n_amg {
        let mut ax = 0.0_f64;
        for k in rp[r] as usize..rp[r + 1] as usize {
            ax = vv[k].mul_add(x[ci[k] as usize], ax);
        }
        let d = rhs64[r] - ax;
        res2 += d * d;
        rhs2 += rhs64[r] * rhs64[r];
    }
    let rel = (res2 / rhs2).sqrt();
    assert!(rel < 1e-9, "multilevel HipGraph AMG rel_res={rel:.3e}");
}

#[test]
fn hip_wmma_packed16_and_large_ill_conditioned_gmres_ir() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let mut seed = 0xABCD_1234_5678_EF90_u64;

    // 1. Verify native packed 16-bit (u16) WMMA GEMM on aligned & non-aligned shapes
    if hip_active {
        let ctx = HipContext::global().unwrap();
        let fl = ctx.create_flight().unwrap();
        for &(m, n, k) in &[(128usize, 128usize, 64usize), (135, 199, 77)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 5 + 1) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| (((i * 9 + 2) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let c0: Vec<f32> = (0..m * n)
                .map(|i| (((i * 3 + 4) % 5) as f32 - 2.0) * 0.5)
                .collect();
            let mut c_ref = c0.clone();
            for r in 0..m {
                for col in 0..n {
                    let mut sum = 0.0_f32;
                    for kk in 0..k {
                        sum += a[r * k + kk] * b[kk * n + col];
                    }
                    c_ref[r * n + col] = c0[r * n + col] - sum;
                }
            }
            let dev_a = ctx.upload_device(&a).unwrap();
            let dev_b = ctx.upload_device(&b).unwrap();
            let mut dev_a16 = ctx.alloc_device::<u16>(m * k).unwrap();
            let mut dev_b16 = ctx.alloc_device::<u16>(k * n).unwrap();
            for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
                let mut dev_c = ctx.upload_device(&c0).unwrap();
                HipWmmaGemm::pack_f32_buffer(&fl, &dev_a, &mut dev_a16, m * k, prec).unwrap();
                HipWmmaGemm::pack_f32_buffer(&fl, &dev_b, &mut dev_b16, k * n, prec).unwrap();
                // SAFETY: Buffers remain live through `fl.synchronize()`.
                unsafe {
                    HipWmmaGemm::enqueue_gemm_packed_buffers(
                        &fl, m, n, k, &dev_a16, k, &dev_b16, n, &mut dev_c, n, -1.0, 1.0, prec,
                    )
                    .unwrap();
                }
                fl.synchronize().unwrap();
                let mut c_gpu = vec![0.0_f32; m * n];
                dev_c.copy_to_host(&mut c_gpu).unwrap();
                let max_err = c_gpu
                    .iter()
                    .zip(&c_ref)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "packed16 WMMA ({m}x{n}x{k}) prec={prec:?}: max_err={max_err:.3e}"
                );
            }
        }
    }

    // 2. Certify O(n * eps_64) FP64 backward error on N=512 and N=1024 ill-conditioned matrices!
    for &n in &[512usize, 1024usize] {
        let target_tol = 64.0 * (n as f64) * f64::EPSILON;
        let mut a = Mat::<f64>::zeros(n, n);
        for r in 0..n {
            // Graded ill-conditioning + 6-order-of-magnitude row scaling
            let diag = 10.0_f64.powf(-2.5 * (r as f64) / (n as f64)) + 0.05;
            let row_scale = 10.0_f64.powf(-3.0 + 6.0 * (r as f64) / (n as f64));
            for c in 0..n {
                a[(r, c)] = lcg_next(&mut seed) * 0.02 * diag;
            }
            a[(r, r)] += diag * 3.0;
            for c in 0..n {
                a[(r, c)] *= row_scale;
            }
        }
        let b: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();

        for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
            let opts = HipWmmaGmresIrOptions {
                wmma_precision: prec,
                block_size: 64,
                ..Default::default()
            };
            let (x, rep) = HipWmmaGmresIr::solve(a.view(), &b, opts).expect("large gmres-ir");
            assert!(
                rep.converged && rep.backward_error <= target_tol,
                "N={n} prec={prec:?} berr={:.3e} > tol={target_tol:.3e} rep={rep:?}",
                rep.backward_error
            );
            let verified = componentwise_backward_error(
                a.view(),
                gemmstone_core::VectorView::from_slice(&b),
                gemmstone_core::VectorView::from_slice(&x),
            )
            .expect("certified backward error");
            assert!(
                verified <= target_tol,
                "N={n} prec={prec:?} Shewchuk verified={verified:.3e} > tol={target_tol:.3e}"
            );
            assert_eq!(rep.used_hip_wmma, hip_active);
        }
    }
}

#[test]
fn gm19_wmma_gmres_ir_stability_guards_higham_scale_perturbation_and_block128() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let mut seed = 0x1919_ABCD_5678_EF01_u64;

    // 1. Wide-dynamic-range FP16 systems (`1e6` overflow-prone and `1e-6` underflow-prone)
    //    with `ruiz_sweeps = 0` so Higham `theta = 0.1` scaling is exercised directly.
    let n_scale = 64usize;
    let tol_scale = 64.0 * (n_scale as f64) * f64::EPSILON;

    for &global_scale in &[1.0e6_f64, 1.0e-6_f64] {
        let mut a = Mat::<f64>::zeros(n_scale, n_scale);

        for r in 0..n_scale {
            for c in 0..n_scale {
                a[(r, c)] = lcg_next(&mut seed) * 0.1 * global_scale;
            }

            a[(r, r)] += 5.0 * global_scale;
        }

        let b: Vec<f64> = (0..n_scale)
            .map(|_| lcg_next(&mut seed) * global_scale)
            .collect();
        let opts = HipWmmaGmresIrOptions {
            wmma_precision: HipWmmaPrecision::Fp16,
            block_size: 32,
            ruiz_sweeps: 0,
            ..Default::default()
        };

        let (x, rep) = HipWmmaGmresIr::solve(a.view(), &b, opts).expect("higham scaled solve");
        assert!(
            rep.converged && rep.backward_error <= tol_scale,
            "scale={global_scale:.1e} berr={:.3e} rep={rep:?}",
            rep.backward_error
        );
        let verified = componentwise_backward_error(
            a.view(),
            gemmstone_core::VectorView::from_slice(&b),
            gemmstone_core::VectorView::from_slice(&x),
        )
        .expect("verified berr");
        assert!(verified <= tol_scale, "verified={verified:.3e}");
        assert_eq!(rep.used_hip_wmma, hip_active);
    }

    // 2. Truly singular matrix with an exact zero column MUST return `Err(...)` (never masked by
    //    safe diagonal pivot perturbation).
    let n_sing = 32usize;
    let mut a_sing = Mat::<f64>::zeros(n_sing, n_sing);

    for r in 0..n_sing {
        if r != 9 {
            a_sing[(r, r)] = 3.0;
        }
    }

    let b_sing: Vec<f64> = (0..n_sing).map(|i| (i + 1) as f64).collect();

    for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
        let opts = HipWmmaGmresIrOptions {
            wmma_precision: prec,
            ruiz_sweeps: 0,
            ..Default::default()
        };
        assert!(
            HipWmmaGmresIr::solve(a_sing.view(), &b_sing, opts).is_err(),
            "truly singular zero-column matrix must fail for {prec:?}"
        );
    }

    // 3. `block_size = 128` + non-128-multiple dimension (`n = 195`) exercises packed strictly-lower
    //    `L11` LDS staging (`kb = 128` -> 32 KiB LDS) + `pack_panel_*_u16` + `gemm_*_u16` on HIP
    //    and exact certified `FP64` accuracy on both HIP and CPU fallback.
    let n_blk = 195usize;
    let tol_blk = 64.0 * (n_blk as f64) * f64::EPSILON;
    let mut a_blk = Mat::<f64>::zeros(n_blk, n_blk);

    for r in 0..n_blk {
        for c in 0..n_blk {
            a_blk[(r, c)] = lcg_next(&mut seed) * 0.04;
        }

        a_blk[(r, r)] += 4.5;
    }

    let b_blk: Vec<f64> = (0..n_blk).map(|_| lcg_next(&mut seed)).collect();

    for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
        let opts = HipWmmaGmresIrOptions {
            wmma_precision: prec,
            block_size: 128,
            ..Default::default()
        };
        let (x, rep) = HipWmmaGmresIr::solve(a_blk.view(), &b_blk, opts).expect("block128 solve");
        assert!(
            rep.converged && rep.backward_error <= tol_blk,
            "n={n_blk} prec={prec:?} berr={:.3e} rep={rep:?}",
            rep.backward_error
        );
        let verified = componentwise_backward_error(
            a_blk.view(),
            gemmstone_core::VectorView::from_slice(&b_blk),
            gemmstone_core::VectorView::from_slice(&x),
        )
        .expect("verified berr");
        assert!(verified <= tol_blk, "verified={verified:.3e}");
        assert_eq!(rep.used_hip_wmma, hip_active);
    }
}

#[test]
fn gm19_batched_taped_lu_inv_piv_lds_small_and_vram_large_with_singular_lane() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let mut seed = 0x9988_7766_5544_3322_u64;

    // Exercise BOTH a small circuit (`4x4` Poisson, `n = 16`, fits `64 KiB` LDS across Fp32,
    // DoubleSingle, Complex32, DoubleSingleComplex) AND a larger circuit (`12x12` Poisson,
    // `n = 144`, exceeds `64 KiB` LDS -> selects full-VRAM kernel).
    for &(nx, ny) in &[(4usize, 4usize), (12usize, 12usize)] {
        let csr = build_2d_poisson_csr(nx, ny);
        let tape = BatchRefactorTape::compile_from_sparse(csr.as_view()).expect("compile tape");
        let taped_gpu = HipBatchedTapedLu::new(tape.clone());
        assert_eq!(taped_gpu.is_using_hip(), hip_active);

        let n = tape.nrows();
        let num_slots = tape.num_slots();
        let batch = 64usize;
        let bad_lane = 19usize;
        let row_ptr = tape.slot_row_ptr();
        let col_idx = tape.slot_col_idx();
        let diag_slots = tape.diag_slots();

        let mut slots_base = vec![0.0_f64; num_slots * batch];
        let mut rhs1_base = vec![0.0_f64; n * batch];
        let mut rhs2_base = vec![0.0_f64; n * batch];

        for r in 0..n {
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let c = col_idx[s] as usize;
                let base_val = if r == c { 6.0 } else { -0.45 };

                for lane in 0..batch {
                    slots_base[s * batch + lane] = base_val + 0.05 * lcg_next(&mut seed);
                }
            }

            for lane in 0..batch {
                rhs1_base[r * batch + lane] = lcg_next(&mut seed);
                rhs2_base[r * batch + lane] = lcg_next(&mut seed) * 1.75;
            }
        }

        // Inject a singular zero row/diagonal on `bad_lane` to verify per-lane isolation.
        for s in row_ptr[0] as usize..row_ptr[1] as usize {
            slots_base[s * batch + bad_lane] = 0.0;
        }
        slots_base[diag_slots[0] as usize * batch + bad_lane] = 0.0;

        // CPU reference.
        let mut cpu_slots = slots_base.clone();
        let mut cpu_rhs1 = rhs1_base.clone();
        let mut cpu_ok = vec![false; batch];
        let cpu_stable = tape
            .factor_and_solve_pivoted_soa(
                &mut cpu_slots,
                &mut cpu_rhs1,
                batch,
                batch,
                1e-18,
                &mut cpu_ok,
            )
            .expect("cpu ref");
        assert_eq!(cpu_stable, batch - 1);
        assert!(!cpu_ok[bad_lane]);

        // Real solves across Fp32, DoubleSingle, and Fp64 + verify returned `slots` can be reused
        // directly by `BatchRefactorTape::solve_pivoted_single` on a second RHS!
        for &(prec, polish) in &[
            (HipGpuPrecision::Fp32, 3usize),
            (HipGpuPrecision::DoubleSingle, 2usize),
            (HipGpuPrecision::Fp64, 0usize),
        ] {
            let mut s = slots_base.clone();
            let mut r = rhs1_base.clone();
            let mut ok = vec![false; batch];
            let rep = taped_gpu
                .factor_and_solve_pivoted_f64(
                    &mut s, &mut r, batch, batch, prec, 1e-18, polish, &mut ok,
                )
                .expect("taped real");
            assert_eq!(rep.stable_lanes, batch - 1);
            assert_eq!(rep.used_hip, hip_active);
            assert!(!ok[bad_lane]);

            let mut max_diff = 0.0_f64;

            for lane in 0..batch {
                if lane == bad_lane {
                    continue;
                }

                assert!(ok[lane]);

                for row in 0..n {
                    max_diff =
                        max_diff.max((r[row * batch + lane] - cpu_rhs1[row * batch + lane]).abs());
                }
            }

            assert!(
                max_diff < 1e-10,
                "grid=({nx}x{ny}) prec={prec:?} polish={polish}: max_diff={max_diff:.3e}"
            );

            // Verify lane 0's returned `slots` have restored `U[k, k]` diagonals usable on CPU.
            let lane0_slots: Vec<f64> = (0..num_slots).map(|si| s[si * batch]).collect();
            let mut lane0_rhs2: Vec<f64> = (0..n).map(|row| rhs2_base[row * batch]).collect();
            assert!(
                tape.solve_pivoted_single(&lane0_slots, &mut lane0_rhs2, 1e-18)
                    .expect("reuse restored slots")
            );
            let mut max_res2 = 0.0_f64;

            for row in 0..n {
                let mut ax = 0.0_f64;

                for si in row_ptr[row] as usize..row_ptr[row + 1] as usize {
                    ax += slots_base[si * batch] * lane0_rhs2[col_idx[si] as usize];
                }

                max_res2 = max_res2.max((rhs2_base[row * batch] - ax).abs());
            }

            let reuse_tol = if matches!(prec, HipGpuPrecision::Fp32) && hip_active {
                1e-4
            } else {
                1e-10
            };
            assert!(
                max_res2 < reuse_tol,
                "grid=({nx}x{ny}) prec={prec:?} restored-slot reuse res={max_res2:.3e}"
            );
        }

        // Complex solves across Fp32, DoubleSingle, and Fp64 with singular lane isolation.
        let mut c_slots_base = vec![Complex64::ZERO; num_slots * batch];
        let mut c_rhs_base = vec![Complex64::ZERO; n * batch];

        for i in 0..slots_base.len() {
            let im = if slots_base[i] == 0.0 {
                0.0
            } else {
                0.15 * lcg_next(&mut seed)
            };
            c_slots_base[i] = Complex64::new(slots_base[i], im);
        }

        for i in 0..rhs1_base.len() {
            c_rhs_base[i] = Complex64::new(rhs1_base[i], lcg_next(&mut seed));
        }

        for &(prec, polish) in &[
            (HipGpuPrecision::Fp32, 3usize),
            (HipGpuPrecision::DoubleSingle, 2usize),
            (HipGpuPrecision::Fp64, 0usize),
        ] {
            let mut cs = c_slots_base.clone();
            let mut cr = c_rhs_base.clone();
            let mut ok = vec![false; batch];
            let rep = taped_gpu
                .factor_and_solve_pivoted_c64(
                    &mut cs, &mut cr, batch, batch, prec, 1e-18, polish, &mut ok,
                )
                .expect("taped complex");
            assert_eq!(rep.stable_lanes, batch - 1);
            assert_eq!(rep.used_hip, hip_active);
            assert!(!ok[bad_lane]);

            let mut max_res_c = 0.0_f64;

            for lane in 0..batch {
                if lane == bad_lane {
                    continue;
                }

                assert!(ok[lane]);

                for row in 0..n {
                    let mut ax = Complex64::ZERO;

                    for si in row_ptr[row] as usize..row_ptr[row + 1] as usize {
                        ax += c_slots_base[si * batch + lane]
                            * cr[col_idx[si] as usize * batch + lane];
                    }

                    let diff = c_rhs_base[row * batch + lane] - ax;
                    max_res_c = max_res_c.max(diff.re.hypot(diff.im));
                }
            }

            assert!(
                max_res_c < 1e-10,
                "complex grid=({nx}x{ny}) prec={prec:?} polish={polish}: res={max_res_c:.3e}"
            );
        }

        // Live HIP VRAM-resident two-stage factor (mode=1, LDS for 4x4, VRAM for 12x12) +
        // division-free `inv_piv` solve (mode=2) across multiple RHS vectors!
        if hip_active {
            for prec in [
                HipGpuPrecision::Fp32,
                HipGpuPrecision::DoubleSingle,
                HipGpuPrecision::Fp64,
            ] {
                let mut ws = taped_gpu
                    .create_real_workspace(batch, prec)
                    .expect("real workspace");
                ws.upload_slots_f64(&slots_base, batch, batch)
                    .expect("upload slots");
                taped_gpu
                    .factor_device_resident(&mut ws, batch, 1e-18)
                    .expect("factor vram");
                ws.upload_rhs_f64(&rhs1_base, batch, batch)
                    .expect("upload rhs1");
                taped_gpu
                    .solve_device_resident(&mut ws, batch, 1e-18)
                    .expect("solve vram");

                let mut ok = vec![false; batch];
                assert_eq!(ws.download_status(&mut ok).expect("status"), batch - 1);
                assert!(!ok[bad_lane]);

                let mut got = vec![0.0_f64; n * batch];
                ws.download_rhs_f64(&mut got, batch, batch)
                    .expect("download rhs1");
                let tol = if matches!(prec, HipGpuPrecision::Fp32) {
                    1e-4
                } else {
                    1e-10
                };

                for lane in 0..batch {
                    if lane == bad_lane {
                        continue;
                    }

                    for row in 0..n {
                        let diff = (got[row * batch + lane] - cpu_rhs1[row * batch + lane]).abs();
                        assert!(
                            diff < tol,
                            "VRAM two-stage grid=({nx}x{ny}) prec={prec:?} lane={lane} diff={diff:.3e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn hip_rdna4_fp8_e4m3_codec_wmma_and_4precision_gmres_ir() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();

    // 1. Exhaustive pure-Rust OCP FP8 E4M3FN 256-value roundtrip + edge-case checks.
    for bits in 0u8..=u8::MAX {
        let f = fp8_e4m3_to_f32(bits);
        if (bits & 0x7F) == 0x7F {
            assert!(f.is_nan(), "expected NaN for E4M3FN 0x{bits:02x}");
            assert_eq!(f32_to_fp8_e4m3(f), bits);
        } else {
            assert_eq!(
                f32_to_fp8_e4m3(f),
                bits,
                "E4M3FN roundtrip mismatch for 0x{bits:02x} (f={f:e})"
            );
        }
    }
    assert_eq!(f32_to_fp8_e4m3(0.0), 0x00);
    assert_eq!(f32_to_fp8_e4m3(-0.0), 0x80);
    assert_eq!(f32_to_fp8_e4m3(1.0), 0x38);
    assert_eq!(f32_to_fp8_e4m3(-1.0), 0xB8);
    assert_eq!(f32_to_fp8_e4m3(448.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E); // saturates finite overflow to +448.0
    assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE); // saturates finite overflow to -448.0
    assert_eq!(f32_to_fp8_e4m3(2.0_f32.powi(-9)), 0x01);
    assert_eq!(f32_to_fp8_e4m3(2.0_f32.powi(-10)), 0x00); // subnormal tie-to-even -> 0
    assert_eq!(f32_to_fp8_e4m3(f32::INFINITY), 0x7F);
    assert_eq!(f32_to_fp8_e4m3(f32::NEG_INFINITY), 0xFF);

    // 2. Live RDNA 4 FP8 WMMA GEMM (`f32` inputs + packed `u8` inputs + GPU `pack_f32_to_fp8_buffer`).
    if hip_active {
        let ctx = HipContext::global().unwrap();
        let fl = ctx.create_flight().unwrap();

        // Verify GPU `pack_f32_to_fp8_buffer` matches pure-Rust `f32_to_fp8_e4m3` bit-for-bit!
        let probe_vals: Vec<f32> = (0u8..=u8::MAX)
            .map(fp8_e4m3_to_f32)
            .chain([1000.0_f32, -1000.0, 432.0, 2.0_f32.powi(-10), f32::INFINITY])
            .collect();
        let dev_probe = ctx.upload_device(&probe_vals).unwrap();
        let mut dev_u8 = ctx.alloc_device::<u8>(probe_vals.len()).unwrap();
        HipWmmaGemm::pack_f32_to_fp8_buffer(&fl, &dev_probe, &mut dev_u8, probe_vals.len())
            .expect("pack_f32_to_fp8_buffer");
        let mut gpu_u8 = vec![0u8; probe_vals.len()];
        dev_u8.copy_to_host(&mut gpu_u8).unwrap();
        for (idx, (&v, &g)) in probe_vals.iter().zip(&gpu_u8).enumerate() {
            let want = f32_to_fp8_e4m3(v);
            if v.is_nan() {
                assert_eq!(g & 0x7F, 0x7F, "NaN mismatch at {idx}");
            } else {
                assert_eq!(
                    g, want,
                    "GPU vs Rust E4M3FN mismatch at {idx} ({v:e}): gpu=0x{g:02x} rust=0x{want:02x}"
                );
            }
        }

        // Exact FP8-representable inputs on aligned (128x128x64) and odd (37x53x41, 135x199x77) shapes!
        for &(m, n, k) in &[(37usize, 53usize, 41usize), (128, 128, 64), (135, 199, 77)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 7 + 3) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| (((i * 11 + 5) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let c0: Vec<f32> = (0..m * n)
                .map(|i| (((i * 3 + 1) % 7) as f32 - 3.0) * 0.5)
                .collect();
            let alpha = -1.0_f32;
            let beta = 1.0_f32;

            let mut c_ref = c0.clone();
            for r in 0..m {
                for col in 0..n {
                    let mut sum = 0.0_f32;
                    for kk in 0..k {
                        sum += a[r * k + kk] * b[kk * n + col];
                    }
                    c_ref[r * n + col] = alpha * sum + beta * c0[r * n + col];
                }
            }

            // f32-input FP8 WMMA
            let mut c_f32_in = c0.clone();
            HipWmmaGemm::gemm_row_major(
                m,
                n,
                k,
                &a,
                &b,
                &mut c_f32_in,
                alpha,
                beta,
                WmmaPrecision::Fp8E4m3,
            )
            .expect("fp8 f32-in wmma gemm");
            let err_f32 = c_f32_in
                .iter()
                .zip(&c_ref)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                err_f32 < 1e-4,
                "FP8 f32-in WMMA ({m}x{n}x{k}) max_err={err_f32:.3e}"
            );

            // Native packed u8 FP8 WMMA
            let a_u8: Vec<u8> = a.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
            let b_u8: Vec<u8> = b.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
            let dev_a8 = ctx.upload_device(&a_u8).unwrap();
            let dev_b8 = ctx.upload_device(&b_u8).unwrap();
            let mut dev_c = ctx.upload_device(&c0).unwrap();
            HipWmmaGemm::gemm_packed_u8_buffers(m, n, k, &dev_a8, &dev_b8, &mut dev_c, alpha, beta)
                .expect("fp8 packed u8 wmma gemm");
            let mut c_u8_in = vec![0.0_f32; m * n];
            dev_c.copy_to_host(&mut c_u8_in).unwrap();
            let err_u8 = c_u8_in
                .iter()
                .zip(&c_ref)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                err_u8 < 1e-4,
                "FP8 packed u8 WMMA ({m}x{n}x{k}) max_err={err_u8:.3e}"
            );
        }
    }

    // 3. 4-precision FP8 -> FP16 -> FP32 -> FP64 GMRES-IR (both well-conditioned FP8 convergence
    //    and ill-conditioned automatic escalation, plus CAULDRUN_DISABLE_HIP=1 CPU fallback!).
    let mut seed = 0xFACE_B00C_1234_5678_u64;
    let n = 128usize;
    let target_tol = 64.0 * (n as f64) * f64::EPSILON;

    for &(diag_boost, expect_fp8_direct) in &[(6.0_f64, true), (0.08_f64, false)] {
        let mut a = Mat::<f64>::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                a[(r, c)] = lcg_next(&mut seed) * 0.08;
            }
            let row_scale = 10.0_f64.powf(-2.0 + 4.0 * (r as f64) / (n as f64));
            a[(r, r)] += diag_boost;
            for c in 0..n {
                a[(r, c)] *= row_scale;
            }
        }
        let b: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();

        let opts = HipWmmaGmresIrOptions {
            wmma_precision: WmmaPrecision::Fp8E4m3,
            block_size: 32,
            ..Default::default()
        };
        let (x, rep) = HipWmmaGmresIr::solve(a.view(), &b, opts).expect("4-prec fp8 gmres-ir");
        assert!(
            rep.converged && rep.backward_error <= target_tol && rep.backward_error < 1e-12,
            "4-prec FP8 GMRES-IR boost={diag_boost}: berr={:.3e} tol={target_tol:.3e} rep={rep:?}",
            rep.backward_error
        );
        let verified = componentwise_backward_error(
            a.view(),
            gemmstone_core::VectorView::from_slice(&b),
            gemmstone_core::VectorView::from_slice(&x),
        )
        .expect("verified backward error");
        assert!(verified <= target_tol && verified < 1e-12);
        if hip_active && expect_fp8_direct {
            assert!(rep.used_hip_wmma);
            assert_eq!(rep.wmma_precision, WmmaPrecision::Fp8E4m3);
        }
        if !hip_active {
            assert!(!rep.used_hip_wmma);
        }
    }
}

#[test]
fn hip_batched_sparse_lu_vopd2x_odd_tails_and_singular_lane_isolation() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    // 6x6 Poisson (N=36, Tier-2 -> exercises 2x-ILP VOPD `batched_sparse_lu_ds_vopd2x` for B >= 64!)
    let nominal = build_2d_poisson_csr(6, 6);
    let n = nominal.nrows();
    let nnz = nominal.nnz();
    let rp = nominal.pattern().ptrs();
    let ci = nominal.pattern().indices();
    let mut seed = 0x9988_7766_5544_3322_u64;

    for &batch in &[63usize, 64, 65, 97, 130] {
        let mut vals = vec![0.0_f64; batch * nnz];
        let mut rhs = vec![0.0_f64; batch * n];
        for lane in 0..batch {
            for r in 0..n {
                for pos in rp[r] as usize..rp[r + 1] as usize {
                    let base = if r == ci[pos] as usize { 6.0 } else { -0.45 };
                    vals[lane * nnz + pos] = base + 0.05 * lcg_next(&mut seed);
                }
                rhs[lane * n + r] = lcg_next(&mut seed);
            }
        }
        // Inject one singular lane in `tid0` half (lane 5) and one in `tid1` half (lane 39 if B > 39),
        // ensuring paired partner lanes (37 and 7) still solve cleanly to < 1e-12!
        let mut expected_singular = vec![5usize];
        if batch > 39 {
            expected_singular.push(39);
        }
        for &sl in &expected_singular {
            for pos in rp[0] as usize..rp[1] as usize {
                vals[sl * nnz + pos] = 0.0;
            }
        }

        let opts = HipBatchedSparseLuOptions::default_real()
            .with_precision(HipBatchedSparsePrecision::DoubleSingle)
            .with_polish_fp64(true)
            .with_max_batch_size(batch)
            .with_chunk_size(batch)
            .with_use_hip_graph(true);
        let mut solver =
            HipBatchedSparseLu::prepare_from_sample_f64(nominal.as_view(), opts).unwrap();
        let mut x = vec![0.0_f64; batch * n];
        let rep = solver
            .solve_batch_f64(&vals, &rhs, &mut x, batch, 1, gemmstone_core::Executor::Seq)
            .unwrap();
        assert_eq!(rep.used_gpu, hip_active);
        assert_eq!(rep.singular_lanes, expected_singular.len());
        assert_eq!(solver.last_singular_lanes(), expected_singular.as_slice());
        assert!(
            rep.max_berr < 1e-12,
            "VOPD2x batch={batch}: max_berr={:.3e}",
            rep.max_berr
        );
    }
}

#[test]
fn gm19_wmma_gmres_ir_stiff_kappa_1e2_to_1e6_certified_backward_error() {
    let _gpu_guard = gpu_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let n = 128usize;

    // Construct orthonormal DCT-II factor `Q1` and Householder-rotated orthonormal factor `Q2`
    // so `A = Q1 * diag(sigma) * Q2^T` is dense, non-symmetric, non-diagonally-dominant, and has
    // exact 2-norm condition number `kappa` that Ruiz diagonal equilibration cannot trivially undo.
    let mut q1 = vec![0.0_f64; n * n];
    let inv_sqrt_n = 1.0 / (n as f64).sqrt();
    let sqrt_2_over_n = (2.0 / (n as f64)).sqrt();
    for i in 0..n {
        for j in 0..n {
            let scale = if j == 0 { inv_sqrt_n } else { sqrt_2_over_n };
            let angle = std::f64::consts::PI * ((i as f64) + 0.5) * (j as f64) / (n as f64);
            q1[i * n + j] = scale * angle.cos();
        }
    }

    let mut seed = 0x571F_F123_4567_89AB_u64;
    let u: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();
    let u_norm2: f64 = u.iter().map(|&v| v * v).sum();
    // `Q2 = (I - 2 u u^T / ||u||^2) * Q1`
    let mut q2 = vec![0.0_f64; n * n];
    for col in 0..n {
        let mut dot = 0.0_f64;
        for row in 0..n {
            dot += u[row] * q1[row * n + col];
        }
        let alpha = 2.0 * dot / u_norm2;
        for row in 0..n {
            q2[row * n + col] = q1[row * n + col] - alpha * u[row];
        }
    }

    let b: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();
    let mut ws = HipWmmaGmresIrWorkspace::with_capacity(n, 20);
    let mut x = vec![0.0_f64; n];

    for &kappa in &[1e2_f64, 1e3, 1e4, 1e5, 1e6] {
        let mut sigma = vec![0.0_f64; n];
        for (k, s) in sigma.iter_mut().enumerate() {
            *s = kappa.powf(-(k as f64) / ((n - 1) as f64));
        }

        let mut a = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0_f64;
                for k in 0..n {
                    sum = (q1[i * n + k] * sigma[k]).mul_add(q2[j * n + k], sum);
                }
                a[(i, j)] = sum;
            }
        }

        for prec in [
            HipWmmaPrecision::Fp16,
            HipWmmaPrecision::Bf16,
            HipWmmaPrecision::Fp8E4m3,
        ] {
            let opts = HipWmmaGmresIrOptions {
                wmma_precision: prec,
                block_size: 32,
                ..Default::default()
            };
            let rep = HipWmmaGmresIr::solve_into(a.view(), &b, &mut x, opts, &mut ws)
                .expect("stiff kappa solve_into");
            let verified = componentwise_backward_error(
                a.view(),
                gemmstone_core::VectorView::from_slice(&b),
                gemmstone_core::VectorView::from_slice(&x),
            )
            .expect("shewchuk verified berr");

            eprintln!(
                "[stiff-kappa] kappa={kappa:.0e} prec={prec:?} mode={:?} used_wmma={} ir={} gmres={} rep_berr={:.3e} shewchuk={:.3e}",
                rep.mode,
                rep.used_hip_wmma,
                rep.ir_iterations,
                rep.gmres_iterations,
                rep.backward_error,
                verified
            );

            assert!(
                rep.converged && rep.backward_error <= 1e-12 && verified <= 1e-12,
                "stiff kappa={kappa:.0e} prec={prec:?}: rep_berr={:.3e} verified={verified:.3e} rep={rep:?}",
                rep.backward_error
            );
            if !hip_active {
                assert!(!rep.used_hip_wmma);
            }
        }
    }
}

#[test]
#[ignore = "Live gfx1201 release benchmark metrics capture"]
fn hip_solvers_live_gfx1201_metrics() {
    let Some(ctx) = HipContext::global() else {
        eprintln!("HIP unavailable, skipping metrics");
        return;
    };
    let info = ctx.info();
    eprintln!(
        "Device: {} ({}, wave{}, {} CUs, {:.2} GiB VRAM)",
        info.name,
        info.gcn_arch_name,
        info.wavefront_size,
        info.multi_processor_count,
        info.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    // 1. Batched Dense LU (B=1024, N=16, real DoubleSingle + Zen 5 FP64 polish)
    let mut seed = 0x55AA_1234_5678_9ABC_u64;
    let n_dense = 16usize;
    let b_dense = 1024usize;
    let mut a_batch = vec![0.0_f64; b_dense * n_dense * n_dense];
    let mut rhs_batch = vec![0.0_f64; b_dense * n_dense];
    for bi in 0..b_dense {
        for r in 0..n_dense {
            for c in 0..n_dense {
                let mut v = lcg_next(&mut seed) * 0.1;
                if r == c {
                    v += 5.0 + 0.001 * (bi as f64);
                }
                a_batch[bi * n_dense * n_dense + r * n_dense + c] = v;
            }
            rhs_batch[bi * n_dense + r] = lcg_next(&mut seed);
        }
    }
    let dense_solver = HipBatchedDenseLu::new(HipGpuPrecision::DoubleSingle)
        .with_chunk_size(256)
        .with_polish_steps(3);
    let mut x_warm = rhs_batch.clone();
    let mut ok_warm = vec![false; b_dense];
    let _ = dense_solver
        .solve_real_batch(n_dense, &a_batch, &mut x_warm, &mut ok_warm)
        .unwrap();
    let mut x_run = rhs_batch.clone();
    let mut ok_run = vec![false; b_dense];
    let t0 = std::time::Instant::now();
    let rep_dense = dense_solver
        .solve_real_batch(n_dense, &a_batch, &mut x_run, &mut ok_run)
        .unwrap();
    let ms_dense = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "HipBatchedDenseLu real B={b_dense} N={n_dense} (ds_float2 + FP64 polish): wall={ms_dense:.2} ms, rep={rep_dense:?}"
    );

    // 2. Batched Taped Sparse LU (B=2048, 6x6 Poisson N=36, real DoubleSingle + FP64 polish)
    let csr_tape = build_2d_poisson_csr(6, 6);
    let tape = BatchRefactorTape::compile_from_sparse(csr_tape.as_view()).unwrap();
    let taped_gpu = HipBatchedTapedLu::new(tape.clone());
    let n_sp = tape.nrows();
    let ns = tape.num_slots();
    let b_sp = 2048usize;
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let mut slots_base = vec![0.0_f64; ns * b_sp];
    let mut rhs_base = vec![0.0_f64; n_sp * b_sp];
    for r in 0..n_sp {
        for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
            let c = col_idx[s] as usize;
            let base_val = if r == c { 6.0 } else { -0.45 };
            for lane in 0..b_sp {
                slots_base[s * b_sp + lane] = base_val + 0.05 * lcg_next(&mut seed);
            }
        }
        for lane in 0..b_sp {
            rhs_base[r * b_sp + lane] = lcg_next(&mut seed);
        }
    }
    let mut s_warm = slots_base.clone();
    let mut r_warm = rhs_base.clone();
    let mut ok_sp = vec![false; b_sp];
    let _ = taped_gpu
        .factor_and_solve_pivoted_f64(
            &mut s_warm,
            &mut r_warm,
            b_sp,
            b_sp,
            HipGpuPrecision::DoubleSingle,
            1e-18,
            2,
            &mut ok_sp,
        )
        .unwrap();
    let mut s_run = slots_base.clone();
    let mut r_run = rhs_base.clone();
    let t0 = std::time::Instant::now();
    let rep_taped = taped_gpu
        .factor_and_solve_pivoted_f64(
            &mut s_run,
            &mut r_run,
            b_sp,
            b_sp,
            HipGpuPrecision::DoubleSingle,
            1e-18,
            2,
            &mut ok_sp,
        )
        .unwrap();
    let ms_taped = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "HipBatchedTapedLu real B={b_sp} N={n_sp} slots={ns} (ds_float2 + FP64 polish): wall={ms_taped:.2} ms, rep={rep_taped:?}"
    );

    // 3. GPU AMG + FP64 MixedPcg on 128x128 2D Poisson (16,384 nodes)
    let csr64 = build_2d_poisson_csr(128, 128);
    let n_amg = csr64.nrows();
    let rhs64: Vec<f64> = (0..n_amg)
        .map(|i| ((i as f64) * 0.013).sin() + 0.5)
        .collect();
    let mut spd_opts = SpdSolverOptions {
        method: SpdMethod::MixedPcgAmg,
        ..Default::default()
    };
    spd_opts.iterative.rtol = 1e-10;
    let t0 = std::time::Instant::now();
    let mut spd = HipSpdSolver::prepare_with_hip_cutoff(csr64.as_view(), spd_opts, 1024).unwrap();
    let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = std::time::Instant::now();
    let (_x, spd_rep) = spd.solve(&rhs64).unwrap();
    let solve_ms = t1.elapsed().as_secs_f64() * 1e3;
    let out = spd_rep.outcome.unwrap();
    eprintln!(
        "HipSpdSolver 128x128 Poisson (N={n_amg}): prep={prep_ms:.2} ms, solve={solve_ms:.2} ms, vcycles={}, out={out:?}",
        spd.gpu_vcycles_executed()
    );

    // 4. RDNA 4 Hardware WMMA GEMM (1024x1024x1024 FP16 & BF16) + 3-precision GMRES-IR (N=512)
    let m_w = 1024usize;
    let a_w: Vec<f32> = (0..m_w * m_w)
        .map(|i| (((i * 7 + 3) % 9) as f32 - 4.0) * 0.125)
        .collect();
    let b_w: Vec<f32> = (0..m_w * m_w)
        .map(|i| (((i * 11 + 5) % 9) as f32 - 4.0) * 0.125)
        .collect();
    for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
        let mut c_w = vec![0.0_f32; m_w * m_w];
        let _ = HipWmmaGemm::gemm_row_major(m_w, m_w, m_w, &a_w, &b_w, &mut c_w, 1.0, 0.0, prec)
            .unwrap();
        let t0 = std::time::Instant::now();
        let gpu_ms =
            HipWmmaGemm::gemm_row_major(m_w, m_w, m_w, &a_w, &b_w, &mut c_w, 1.0, 0.0, prec)
                .unwrap()
                .unwrap_or(0.0) as f64;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let flops = 2.0 * (m_w as f64).powi(3);
        let tflops_gpu = if gpu_ms > 0.0 {
            flops / (gpu_ms * 1e-3) / 1e12
        } else {
            0.0
        };
        eprintln!(
            "HipWmmaGemm {prec:?} {m_w}x{m_w}x{m_w}: gpu={gpu_ms:.3} ms ({tflops_gpu:.2} TFLOP/s), wall={wall_ms:.2} ms"
        );
    }

    let n_ir = 512usize;
    let mut a_ir = Mat::<f64>::zeros(n_ir, n_ir);
    for r in 0..n_ir {
        for c in 0..n_ir {
            a_ir[(r, c)] = lcg_next(&mut seed) * 0.05;
        }
        let row_scale = 10.0_f64.powf(-2.0 + 4.0 * (r as f64) / (n_ir as f64));
        a_ir[(r, r)] += 8.0;
        for c in 0..n_ir {
            a_ir[(r, c)] *= row_scale;
        }
    }
    let b_ir: Vec<f64> = (0..n_ir).map(|_| lcg_next(&mut seed)).collect();
    for prec in [HipWmmaPrecision::Fp16, HipWmmaPrecision::Bf16] {
        let opts = HipWmmaGmresIrOptions {
            wmma_precision: prec,
            block_size: 64,
            ..Default::default()
        };
        let _ = HipWmmaGmresIr::solve(a_ir.view(), &b_ir, opts).unwrap();
        let t0 = std::time::Instant::now();
        let (_x, rep) = HipWmmaGmresIr::solve(a_ir.view(), &b_ir, opts).unwrap();
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("HipWmmaGmresIr {prec:?} N={n_ir}: wall={wall_ms:.2} ms, rep={rep:?}");
    }
}
