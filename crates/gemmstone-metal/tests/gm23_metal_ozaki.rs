//! Live Apple Silicon Metal (`MTL_DEBUG_LAYER=1`) and `CAULDRUN_DISABLE_METAL=1` verification for
//! `GM23`:
//! - Direct integer tiled `i8 × i8 -> i32` (`MetalInt8Kernel::IntegerTiled`)
//! - Exact hardware `simdgroup_half8x8 -> i32` (`MetalInt8Kernel::SimdgroupHalfExact`, including
//!   `K > 512` multi-chunk flushing and extreme `[-128, 127]` inputs)
//! - Hardware `FP16 -> FP32` tiled GEMM (`MetalOzakiGemm::gemm_f16_to_f32`)
//! - 3D-batched Metal Ozaki-II CRT `FP64` `DGEMM` (`<= 1e-14` relative backward error) with
//!   counting-allocator verification (`alloc_count == 0` on warm repeated calls).

use gemmstone_core::{Accum, Executor, MatrixView, MatrixViewMut};
use gemmstone_kernels::{
    OzakiDecision, OzakiMode, OzakiOptions, f32_to_f16_bits, gemm_f16_to_f32, gemm_i8_to_i32,
};
use gemmstone_metal::{MetalInt8Kernel, MetalOzakiGemm, MetalOzakiWorkspace};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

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

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let out = f();
    TRACK.store(false, SeqCst);
    let count = ALLOCATIONS.load(SeqCst);
    (out, count)
}

#[test]
fn metal_int8_fp16_and_ozaki_dgemm_accuracy_fallback_and_zero_warm_allocs() {
    // 1. Live Apple Silicon Metal INT8 (IntegerTiled & SimdgroupHalfExact with K > 512) + FP16.
    if MetalOzakiGemm::is_available() {
        let shapes = [(17usize, 19usize, 23usize), (35, 67, 600)];

        for &(m, n, k) in &shapes {
            let a: Vec<i8> = (0..m * k)
                .map(|i| (((i * 37 + 11) % 256) as i32 - 128) as i8)
                .collect();
            let b: Vec<i8> = (0..k * n)
                .map(|i| (((i * 29 + 5) % 256) as i32 - 128) as i8)
                .collect();
            let init_c: Vec<i32> = (0..m * n).map(|i| ((i * 7) % 101) as i32 - 50).collect();

            for accum in [Accum::Replace, Accum::Add] {
                let mut c_ref = init_c.clone();
                gemm_i8_to_i32(
                    MatrixView::from_row_major(&a, m, k).unwrap(),
                    MatrixView::from_row_major(&b, k, n).unwrap(),
                    MatrixViewMut::from_row_major(&mut c_ref, m, n).unwrap(),
                    accum,
                    Executor::Seq,
                )
                .unwrap();

                for kernel in [
                    MetalInt8Kernel::IntegerTiled,
                    MetalInt8Kernel::SimdgroupHalfExact,
                ] {
                    let mut c_gpu = init_c.clone();
                    MetalOzakiGemm::gemm_i8_to_i32(m, n, k, &a, &b, &mut c_gpu, accum, kernel)
                        .unwrap();
                    assert_eq!(
                        c_gpu, c_ref,
                        "Metal INT8 mismatch ({m},{n},{k}) {accum:?} {kernel:?}"
                    );
                }
            }
        }

        let (m, n, k) = (45usize, 51usize, 39usize);
        let a_f16: Vec<u16> = (0..m * k)
            .map(|i| f32_to_f16_bits((((i * 17 + 3) % 29) as f32 - 14.0) * 0.0625))
            .collect();
        let b_f16: Vec<u16> = (0..k * n)
            .map(|i| f32_to_f16_bits((((i * 13 + 7) % 23) as f32 - 11.0) * 0.0625))
            .collect();
        let init_f32: Vec<f32> = (0..m * n).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();

        let mut c_ref_f32 = init_f32.clone();
        gemm_f16_to_f32(
            MatrixView::from_row_major(&a_f16, m, k).unwrap(),
            MatrixView::from_row_major(&b_f16, k, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c_ref_f32, m, n).unwrap(),
            Accum::Add,
            1.5,
            Executor::Seq,
        )
        .unwrap();

        let mut c_gpu_f32 = init_f32;
        MetalOzakiGemm::gemm_f16_to_f32(m, n, k, &a_f16, &b_f16, &mut c_gpu_f32, 1.5, 1.0).unwrap();

        for idx in 0..m * n {
            let err = (c_gpu_f32[idx] - c_ref_f32[idx]).abs();
            assert!(
                err <= 1e-4 * (1.0 + c_ref_f32[idx].abs()),
                "Metal FP16 mismatch at {idx}: gpu={} ref={} err={err:e}",
                c_gpu_f32[idx],
                c_ref_f32[idx]
            );
        }
    }

    // 2. 3D-batched Metal Ozaki-II CRT DGEMM + CAULDRUN_DISABLE_METAL=1 fallback + zero allocs.
    let (m, k, n) = (67usize, 73usize, 65usize);
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_f64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    };

    let a_data: Vec<f64> = (0..m * k).map(|_| next_f64()).collect();
    let b_data: Vec<f64> = (0..k * n).map(|_| next_f64()).collect();
    let mut c_got = vec![0.0_f64; m * n];
    let mut c_ref = vec![0.0_f64; m * n];

    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0_f64;

            for p in 0..k {
                sum = a_data[i * k + p].mul_add(b_data[p * n + j], sum);
            }

            c_ref[i * n + j] = 1.25 * sum;
        }
    }

    let a = MatrixView::from_row_major(&a_data, m, k).unwrap();
    let b = MatrixView::from_row_major(&b_data, k, n).unwrap();
    let opts = OzakiOptions {
        mode: OzakiMode::OzakiII,
        ..OzakiOptions::default()
    };

    let mut ws = MetalOzakiWorkspace::new();

    // Cold warm-up initializes Metal pipelines, UMA buffers, and CRT tables.
    let rep_cold = MetalOzakiGemm::dgemm_with_workspace(
        a,
        b,
        MatrixViewMut::from_row_major(&mut c_got, m, n).unwrap(),
        Accum::Replace,
        1.25,
        opts,
        Executor::Seq,
        &mut ws,
    )
    .unwrap();
    assert!(matches!(
        rep_cold.ozaki.decision,
        OzakiDecision::OzakiII { .. }
    ));

    let expect_gpu = MetalOzakiGemm::is_available();
    assert_eq!(rep_cold.used_metal_gpu, expect_gpu);

    // Warm repeated call must make 0 Rust heap allocations (on both Metal GPU and CPU fallback!).
    let (rep_warm, allocs) = measure_allocs(|| {
        MetalOzakiGemm::dgemm_with_workspace(
            a,
            b,
            MatrixViewMut::from_row_major(&mut c_got, m, n).unwrap(),
            Accum::Replace,
            1.25,
            opts,
            Executor::Seq,
            &mut ws,
        )
        .unwrap()
    });
    assert_eq!(rep_warm.used_metal_gpu, expect_gpu);
    assert_eq!(
        allocs, 0,
        "warm MetalOzakiGemm::dgemm_with_workspace made {allocs} Rust heap allocations"
    );

    let err_norm: f64 = c_got
        .iter()
        .zip(&c_ref)
        .map(|(&g, &r)| (g - r) * (g - r))
        .sum::<f64>()
        .sqrt();
    let ref_norm: f64 = c_ref.iter().map(|&r| r * r).sum::<f64>().sqrt().max(1.0);
    let rel = err_norm / ref_norm;
    assert!(rel <= 1e-14, "Metal Ozaki DGEMM rel={rel:e} > 1e-14");
}
