//! Counting-allocator (`alloc_count == 0`) verification for `GM27` warm tensor contractions
//! (`contract_into` direct & permuted, `mode_product_into` leading/interior/trailing, and
//! `contract_tt_cores_into`) using reusable `TensorContractWorkspace`.

use gemmstone_core::Executor;
use gemmstone_matrix::Mat;
use gemmstone_tensor::{
    Tensor, TensorContractWorkspace, contract_into, contract_tt_cores_into, mode_product_into,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(SeqCst) {
            ALLOC_COUNT.fetch_add(1, SeqCst);
        }

        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(SeqCst) {
            ALLOC_COUNT.fetch_add(1, SeqCst);
        }

        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(SeqCst) {
            ALLOC_COUNT.fetch_add(1, SeqCst);
        }

        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn measure_allocs(f: impl FnOnce()) -> usize {
    ALLOC_COUNT.store(0, SeqCst);
    TRACKING.store(true, SeqCst);
    f();
    TRACKING.store(false, SeqCst);

    ALLOC_COUNT.load(SeqCst)
}

#[test]
fn warm_tensor_contractions_perform_zero_heap_allocations() {
    let exec = Executor::Seq;

    // 1. Direct (zero-copy) contraction.
    let a = Tensor::from_fn(&[8, 6, 10, 4], |idx| (idx[0] + idx[2]) as f64 * 0.1);
    let b = Tensor::from_fn(&[10, 4, 7, 5], |idx| (idx[1] + idx[3]) as f64 * 0.2);
    let mut out_direct = Tensor::zeros(&[8, 6, 7, 5]);
    let mut ws_direct =
        TensorContractWorkspace::for_contraction(a.shape(), &[2, 3], b.shape(), &[0, 1], exec)
            .unwrap();

    contract_into(
        &a,
        &[2, 3],
        &b,
        &[0, 1],
        &mut out_direct,
        &mut ws_direct,
        exec,
    )
    .unwrap();

    let allocs_direct = measure_allocs(|| {
        contract_into(
            &a,
            &[2, 3],
            &b,
            &[0, 1],
            &mut out_direct,
            &mut ws_direct,
            exec,
        )
        .unwrap();
    });
    assert_eq!(
        allocs_direct, 0,
        "Direct contract_into allocated {allocs_direct} times"
    );

    // 2. General permuted multi-axis contraction.
    let b2 = Tensor::from_fn(&[4, 7, 6, 5], |idx| (idx[0] + idx[2]) as f64 * 0.15);
    let mut out_perm = Tensor::zeros(&[8, 10, 7, 5]);
    let mut ws_perm =
        TensorContractWorkspace::for_contraction(a.shape(), &[1, 3], b2.shape(), &[2, 0], exec)
            .unwrap();

    contract_into(&a, &[1, 3], &b2, &[2, 0], &mut out_perm, &mut ws_perm, exec).unwrap();

    let allocs_perm = measure_allocs(|| {
        contract_into(&a, &[1, 3], &b2, &[2, 0], &mut out_perm, &mut ws_perm, exec).unwrap();
    });
    assert_eq!(
        allocs_perm, 0,
        "Permuted contract_into allocated {allocs_perm} times"
    );

    // 3. Slab-batched mode_product_into on leading (0), interior (1), and trailing (2) modes.
    let x = Tensor::from_fn(&[10, 12, 14], |idx| {
        (idx[0] + idx[1] + idx[2]) as f64 * 0.05
    });

    for mode in 0..3 {
        let r = 8usize;
        let factor = Mat::from_fn(r, x.shape()[mode], |i, j| ((i + j) as f64 * 0.2).cos());
        let mut out_shape = x.shape().to_vec();
        out_shape[mode] = r;
        let mut y = Tensor::zeros(&out_shape);
        let mut ws_m = TensorContractWorkspace::for_mode_product(x.shape(), mode, r, exec).unwrap();

        mode_product_into(&x, mode, factor.view(), &mut y, &mut ws_m, exec).unwrap();

        let allocs_mode = measure_allocs(|| {
            mode_product_into(&x, mode, factor.view(), &mut y, &mut ws_m, exec).unwrap();
        });
        assert_eq!(
            allocs_mode, 0,
            "mode_product_into (mode={mode}) allocated {allocs_mode} times"
        );
    }

    // 4. Batched TT core contraction.
    let g_a = Tensor::from_fn(&[12, 16, 14], |idx| (idx[0] + idx[1]) as f64 * 0.1);
    let g_b = Tensor::from_fn(&[14, 16, 10], |idx| (idx[1] + idx[2]) as f64 * 0.2);
    let mut out_tt = Tensor::zeros(&[12, 16, 16, 10]);
    let mut ws_tt =
        TensorContractWorkspace::for_tt_core_contraction([12, 16, 14], [14, 16, 10], exec).unwrap();

    contract_tt_cores_into(&g_a, &g_b, &mut out_tt, &mut ws_tt, exec).unwrap();

    let allocs_tt = measure_allocs(|| {
        contract_tt_cores_into(&g_a, &g_b, &mut out_tt, &mut ws_tt, exec).unwrap();
    });
    assert_eq!(
        allocs_tt, 0,
        "contract_tt_cores_into allocated {allocs_tt} times"
    );
}
