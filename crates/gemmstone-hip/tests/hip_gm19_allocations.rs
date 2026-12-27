//! Dedicated counting-allocator zero-heap-allocation verification suite for GM19 warm solves:
//!
//! 1. [`HipWmmaGmresIrWorkspace`] + [`HipWmmaGmresIr::solve_into`] across `Fp16`, `Bf16`, and
//!    `Fp8E4m3` (exercising both IR and DGKS GMRES-IR) on live `gfx1201` (`HipGraphExec` replay)
//!    and `CAULDRUN_DISABLE_HIP=1` CPU `FP64` fallback.
//! 2. [`HipBatchedTapedLu`] streaming real & complex solves (`polish_steps = 0` and `2`, across
//!    both `4x4` Full-LDS and `6x6` triple-buffered VRAM circuits) on live `gfx1201` and
//!    `CAULDRUN_DISABLE_HIP=1` CPU fallback.
//! 3. [`HipBatchedTapedWorkspace`] VRAM-resident uploads, `factor_and_solve_device_resident`,
//!    alternating `factor_device_resident` + `solve_device_resident` (exercising the 3-mode
//!    `HipGraphExec` cache), and downloads for real & complex `Fp32` and `DoubleSingle` on live
//!    `gfx1201`.
#![cfg(all(feature = "dense", feature = "sparse", not(miri)))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, OnceLock};

use gemmstone_core::Complex64;
use gemmstone_hip::{
    HipBatchedTapedLu, HipContext, HipGpuPrecision, HipWmmaGmresIr, HipWmmaGmresIrOptions,
    HipWmmaGmresIrWorkspace, HipWmmaPrecision, hip_disabled_by_env,
};
use gemmstone_matrix::Mat;
use gemmstone_sparse::{BatchRefactorTape, CompressedMat, Coo};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Serialize tests in this binary so global `TRACK` / `ALLOCATIONS` never observes sibling threads.
fn alloc_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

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

fn build_stiff_matrix(n: usize, kappa: f64, seed: &mut u64) -> Mat<f64> {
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
    let u: Vec<f64> = (0..n).map(|_| lcg_next(seed)).collect();
    let u_norm2: f64 = u.iter().map(|&v| v * v).sum();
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
    let mut a = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0_f64;
            for k in 0..n {
                let s = kappa.powf(-(k as f64) / ((n - 1) as f64));
                sum = (q1[i * n + k] * s).mul_add(q2[j * n + k], sum);
            }
            a[(i, j)] = sum;
        }
    }
    a
}

#[test]
fn hip_wmma_gmres_ir_workspace_warm_solves_zero_heap_allocations() {
    let _guard = alloc_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let n = 128usize;
    let mut seed = 0xA110_C001_CAFE_BABE_u64;

    // Matrix 1: well-conditioned (IR path). Matrix 2: stiff kappa=1e4 (DGKS GMRES-IR path!).
    let a_ir = build_stiff_matrix(n, 1e2, &mut seed);
    let a_gmres = build_stiff_matrix(n, 1e4, &mut seed);
    let b: Vec<f64> = (0..n).map(|_| lcg_next(&mut seed)).collect();
    let mut x = vec![0.0_f64; n];
    let mut ws = HipWmmaGmresIrWorkspace::with_capacity(n, 20);

    for &(prec, label, mat) in &[
        (HipWmmaPrecision::Fp16, "Fp16/IR", &a_ir),
        (HipWmmaPrecision::Fp16, "Fp16/GMRES-IR", &a_gmres),
        (HipWmmaPrecision::Bf16, "Bf16/IR", &a_ir),
        (HipWmmaPrecision::Bf16, "Bf16/GMRES-IR", &a_gmres),
        (HipWmmaPrecision::Fp8E4m3, "Fp8E4m3/IR", &a_ir),
    ] {
        let opts = HipWmmaGmresIrOptions {
            wmma_precision: prec,
            block_size: 32,
            ..Default::default()
        };

        // Cold warmup pass (populates GPU buffers, HSACO pipelines, HipGraphExec cache, CPU LU scratch).
        let rep_warm = HipWmmaGmresIr::solve_into(mat.view(), &b, &mut x, opts, &mut ws)
            .expect("warm wmma solve_into");
        assert!(
            rep_warm.converged && rep_warm.backward_error <= 1e-12,
            "{label} warm berr={:.3e}",
            rep_warm.backward_error
        );
        if hip_active {
            let ctx = HipContext::global().unwrap();
            assert_eq!(ws.is_using_hip_graph(), ctx.supports_graphs());
        } else {
            assert!(!rep_warm.used_hip_wmma);
        }

        // Hot zero-allocation check!
        ALLOCATIONS.store(0, SeqCst);
        TRACK.store(true, SeqCst);
        let rep_hot = HipWmmaGmresIr::solve_into(mat.view(), &b, &mut x, opts, &mut ws)
            .expect("hot wmma solve_into");
        TRACK.store(false, SeqCst);
        let allocs = ALLOCATIONS.swap(0, SeqCst);

        assert_eq!(
            allocs, 0,
            "HipWmmaGmresIr::solve_into ({label}, hip={hip_active}) allocated {allocs} times on warm solve (rep={rep_hot:?})!"
        );
        assert!(
            rep_hot.converged && rep_hot.backward_error <= 1e-12,
            "{label} hot berr={:.3e}",
            rep_hot.backward_error
        );
    }
}

#[test]
fn hip_batched_taped_lu_and_workspace_warm_solves_zero_heap_allocations() {
    let _guard = alloc_test_lock();
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let mut seed = 0xBADC_0FFE_E001_0002_u64;

    // Exercise BOTH 4x4 Full-LDS (`n = 16`, fits 64 KiB LDS) AND 6x6 VRAM / triple-buffered (`n = 36`, `B = 320 > 256`).
    for &(nx, ny, batch) in &[(4usize, 4usize, 128usize), (6usize, 6usize, 320usize)] {
        let csr = build_2d_poisson_csr(nx, ny);
        let tape = BatchRefactorTape::compile_from_sparse(csr.as_view()).expect("compile tape");
        let taped = HipBatchedTapedLu::new(tape.clone());
        assert_eq!(taped.is_using_hip(), hip_active);

        let n = tape.nrows();
        let ns = tape.num_slots();
        let row_ptr = tape.slot_row_ptr();
        let col_idx = tape.slot_col_idx();

        let mut r_slots_base = vec![0.0_f64; ns * batch];
        let mut r_rhs_base = vec![0.0_f64; n * batch];
        for r in 0..n {
            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let c = col_idx[s] as usize;
                let base_val = if r == c { 6.0 } else { -0.45 };
                for lane in 0..batch {
                    r_slots_base[s * batch + lane] = base_val + 0.05 * lcg_next(&mut seed);
                }
            }
            for lane in 0..batch {
                r_rhs_base[r * batch + lane] = lcg_next(&mut seed);
            }
        }

        let mut c_slots_base = vec![Complex64::ZERO; ns * batch];
        let mut c_rhs_base = vec![Complex64::ZERO; n * batch];
        for i in 0..r_slots_base.len() {
            c_slots_base[i] = Complex64::new(r_slots_base[i], 0.12 * lcg_next(&mut seed));
        }
        for i in 0..r_rhs_base.len() {
            c_rhs_base[i] = Complex64::new(r_rhs_base[i], lcg_next(&mut seed));
        }

        let mut r_slots = r_slots_base.clone();
        let mut r_rhs = r_rhs_base.clone();
        let mut c_slots = c_slots_base.clone();
        let mut c_rhs = c_rhs_base.clone();
        let mut ok = vec![false; batch];

        // 1. Streaming `HipBatchedTapedLu` real & complex (both `polish = 0` and `polish = 2`)
        //    on BOTH live `gfx1201` AND `CAULDRUN_DISABLE_HIP=1` CPU fallback!
        for &(prec, polish) in &[
            (HipGpuPrecision::DoubleSingle, 0usize),
            (HipGpuPrecision::Fp32, 2usize),
            (HipGpuPrecision::DoubleSingle, 2usize),
        ] {
            // Warmup real
            r_slots.copy_from_slice(&r_slots_base);
            r_rhs.copy_from_slice(&r_rhs_base);
            let rep_w = taped
                .factor_and_solve_pivoted_f64(
                    &mut r_slots,
                    &mut r_rhs,
                    batch,
                    batch,
                    prec,
                    1e-18,
                    polish,
                    &mut ok,
                )
                .expect("warm taped real");
            assert_eq!(rep_w.stable_lanes, batch);
            assert_eq!(rep_w.used_hip, hip_active);

            // Hot real zero-alloc check
            r_slots.copy_from_slice(&r_slots_base);
            r_rhs.copy_from_slice(&r_rhs_base);
            ALLOCATIONS.store(0, SeqCst);
            TRACK.store(true, SeqCst);
            let rep_h = taped
                .factor_and_solve_pivoted_f64(
                    &mut r_slots,
                    &mut r_rhs,
                    batch,
                    batch,
                    prec,
                    1e-18,
                    polish,
                    &mut ok,
                )
                .expect("hot taped real");
            TRACK.store(false, SeqCst);
            let allocs_r = ALLOCATIONS.swap(0, SeqCst);
            assert_eq!(
                allocs_r, 0,
                "HipBatchedTapedLu real ({nx}x{ny}, B={batch}, {prec:?}, pol={polish}, hip={hip_active}) allocated {allocs_r} times!"
            );
            assert_eq!(rep_h.stable_lanes, batch);

            // Warmup complex
            c_slots.copy_from_slice(&c_slots_base);
            c_rhs.copy_from_slice(&c_rhs_base);
            let rep_wc = taped
                .factor_and_solve_pivoted_c64(
                    &mut c_slots,
                    &mut c_rhs,
                    batch,
                    batch,
                    prec,
                    1e-18,
                    polish,
                    &mut ok,
                )
                .expect("warm taped cplx");
            assert_eq!(rep_wc.stable_lanes, batch);
            assert_eq!(rep_wc.used_hip, hip_active);

            // Hot complex zero-alloc check
            c_slots.copy_from_slice(&c_slots_base);
            c_rhs.copy_from_slice(&c_rhs_base);
            ALLOCATIONS.store(0, SeqCst);
            TRACK.store(true, SeqCst);
            let rep_hc = taped
                .factor_and_solve_pivoted_c64(
                    &mut c_slots,
                    &mut c_rhs,
                    batch,
                    batch,
                    prec,
                    1e-18,
                    polish,
                    &mut ok,
                )
                .expect("hot taped cplx");
            TRACK.store(false, SeqCst);
            let allocs_c = ALLOCATIONS.swap(0, SeqCst);
            assert_eq!(
                allocs_c, 0,
                "HipBatchedTapedLu complex ({nx}x{ny}, B={batch}, {prec:?}, pol={polish}, hip={hip_active}) allocated {allocs_c} times!"
            );
            assert_eq!(rep_hc.stable_lanes, batch);
        }

        // 2. VRAM-resident `HipBatchedTapedWorkspace` (live HIP only; `create_*_workspace` returns
        //    `Err(Unavailable)` when `CAULDRUN_DISABLE_HIP=1`).
        if hip_active {
            let ctx = HipContext::global().unwrap();
            for prec in [HipGpuPrecision::Fp32, HipGpuPrecision::DoubleSingle] {
                // Real VRAM workspace (modes 0, 1, 2 all cached simultaneously!)
                let mut r_ws = taped
                    .create_real_workspace(batch, prec)
                    .expect("real workspace");
                r_ws.upload_slots_f64(&r_slots_base, batch, batch).unwrap();
                r_ws.upload_rhs_f64(&r_rhs_base, batch, batch).unwrap();
                taped
                    .factor_and_solve_device_resident(&mut r_ws, batch, 1e-18)
                    .unwrap();
                r_ws.upload_slots_f64(&r_slots_base, batch, batch).unwrap();
                taped
                    .factor_device_resident(&mut r_ws, batch, 1e-18)
                    .unwrap();
                r_ws.upload_rhs_f64(&r_rhs_base, batch, batch).unwrap();
                taped
                    .solve_device_resident(&mut r_ws, batch, 1e-18)
                    .unwrap();
                assert_eq!(r_ws.is_using_hip_graph(), ctx.supports_graphs());

                // Hot zero-alloc check across upload + mode 0 + alternating mode 1 / mode 2 + download!
                ALLOCATIONS.store(0, SeqCst);
                TRACK.store(true, SeqCst);
                r_ws.upload_slots_f64(&r_slots_base, batch, batch).unwrap();
                r_ws.upload_rhs_f64(&r_rhs_base, batch, batch).unwrap();
                taped
                    .factor_and_solve_device_resident(&mut r_ws, batch, 1e-18)
                    .unwrap();
                r_ws.upload_slots_f64(&r_slots_base, batch, batch).unwrap();
                taped
                    .factor_device_resident(&mut r_ws, batch, 1e-18)
                    .unwrap();
                r_ws.upload_rhs_f64(&r_rhs_base, batch, batch).unwrap();
                taped
                    .solve_device_resident(&mut r_ws, batch, 1e-18)
                    .unwrap();
                let st_r = r_ws.download_status(&mut ok).unwrap();
                r_ws.download_rhs_f64(&mut r_rhs, batch, batch).unwrap();
                TRACK.store(false, SeqCst);
                let allocs_rws = ALLOCATIONS.swap(0, SeqCst);
                assert_eq!(
                    allocs_rws, 0,
                    "HipBatchedTapedWorkspace real ({nx}x{ny}, B={batch}, {prec:?}) allocated {allocs_rws} times!"
                );
                assert_eq!(st_r, batch);

                // Complex VRAM workspace
                let mut c_ws = taped
                    .create_complex_workspace(batch, prec)
                    .expect("complex workspace");
                c_ws.upload_slots_c64(&c_slots_base, batch, batch).unwrap();
                c_ws.upload_rhs_c64(&c_rhs_base, batch, batch).unwrap();
                taped
                    .factor_and_solve_device_resident(&mut c_ws, batch, 1e-18)
                    .unwrap();
                c_ws.upload_slots_c64(&c_slots_base, batch, batch).unwrap();
                taped
                    .factor_device_resident(&mut c_ws, batch, 1e-18)
                    .unwrap();
                c_ws.upload_rhs_c64(&c_rhs_base, batch, batch).unwrap();
                taped
                    .solve_device_resident(&mut c_ws, batch, 1e-18)
                    .unwrap();
                assert_eq!(c_ws.is_using_hip_graph(), ctx.supports_graphs());

                ALLOCATIONS.store(0, SeqCst);
                TRACK.store(true, SeqCst);
                c_ws.upload_slots_c64(&c_slots_base, batch, batch).unwrap();
                c_ws.upload_rhs_c64(&c_rhs_base, batch, batch).unwrap();
                taped
                    .factor_and_solve_device_resident(&mut c_ws, batch, 1e-18)
                    .unwrap();
                c_ws.upload_slots_c64(&c_slots_base, batch, batch).unwrap();
                taped
                    .factor_device_resident(&mut c_ws, batch, 1e-18)
                    .unwrap();
                c_ws.upload_rhs_c64(&c_rhs_base, batch, batch).unwrap();
                taped
                    .solve_device_resident(&mut c_ws, batch, 1e-18)
                    .unwrap();
                let st_c = c_ws.download_status(&mut ok).unwrap();
                c_ws.download_rhs_c64(&mut c_rhs, batch, batch).unwrap();
                TRACK.store(false, SeqCst);
                let allocs_cws = ALLOCATIONS.swap(0, SeqCst);
                assert_eq!(
                    allocs_cws, 0,
                    "HipBatchedTapedWorkspace complex ({nx}x{ny}, B={batch}, {prec:?}) allocated {allocs_cws} times!"
                );
                assert_eq!(st_c, batch);
            }
        }
    }
}
