//! GM24 counting-allocator tests verifying `alloc_count == 0` in warm loops for `BcsrMat`,
//! `SellCSigmaMat`, Merge-Path CSR SpMV, decoupled `(u64, u32)` CSR SpMV, and packed SpMM.

use cauldrun_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
use gemmstone_core::{Accum, ConjTrans, Executor, MemBuffer, MemStack, VectorView, VectorViewMut};
use gemmstone_matrix::Mat;
use gemmstone_sparse::{
    BcsrMat, Coo, CsrMat, SellCSigmaMat, SpmmWorkspace, spmm_packed_scratch_req,
    spmm_scaled_with_workspace, spmm_with_scratch, spmm_with_workspace,
    spmv_csr_decoupled_with_executor, spmv_with_executor,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }

        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }

        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

#[test]
fn gm24_sparse_hot_paths_zero_heap_allocations() {
    // Build a skewed CSR matrix large enough to trigger parallel Merge-Path SpMV, BCSR, SELL-C-σ,
    // and packed SpMM (>= 16,384 nonzeros).
    let n = 4096usize;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for c in (0..n).step_by(2) {
        coo.push(0, c, 0.05);
        coo.push(1, c, -0.02);
    }

    for r in 0..n {
        coo.push(r, r, 5.0);

        if r + 1 < n {
            coo.push(r, r + 1, -1.0);
        }

        if r > 0 {
            coo.push(r, r - 1, -1.0);
        }

        if r + 64 < n {
            coo.push(r, r + 64, -0.5);
        }

        if r >= 64 {
            coo.push(r, r - 64, -0.5);
        }
    }

    let csr = coo.compile_csr().unwrap().0;
    let csr_dec: CsrMat<f64, u64, u32> = CsrMat::from_compressed(csr.as_view()).unwrap();
    let bcsr: BcsrMat<f64, u64, u32> = BcsrMat::from_compressed(csr.as_view(), 4, 4).unwrap();
    let sell: SellCSigmaMat<f64, u32> =
        SellCSigmaMat::from_compressed(csr.as_view(), 8, 64).unwrap();

    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.013).sin()).collect();
    let mut y = vec![0.0_f64; n];

    let nrhs = 16usize;
    let mut bx = Mat::try_zeros(n, nrhs).unwrap();
    let mut by = Mat::try_zeros(n, nrhs).unwrap();

    for c in 0..nrhs {
        for r in 0..n {
            bx[(r, c)] = ((r + c) as f64 * 0.01).cos();
        }
    }

    let mut policy = SchedulerPolicy::from_hardware(HardwareTopology::detect());
    policy.fast_lanes = 4;
    let sched = WorkScheduler::with_policy(policy);
    let exec = sched.fast_executor();

    // Pre-warm workspaces and scratch buffers.
    let mut spmm_ws = SpmmWorkspace::<f64>::new();
    spmm_with_workspace(
        csr.as_view(),
        ConjTrans::NoTrans,
        bx.view(),
        by.view_mut(),
        Accum::Replace,
        1.0,
        exec,
        &mut spmm_ws,
    )
    .unwrap();

    let scratch_req = spmm_packed_scratch_req::<f64>(n, nrhs);
    let mut scratch_buf = MemBuffer::new(scratch_req);

    // Warm one call of every executor path so worker threads have already spawned.
    spmv_with_executor(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        1.0,
        exec,
    )
    .unwrap();

    // Verify ZERO heap allocations in warm loops!
    let a_merge_path = count_allocs(|| {
        for _ in 0..3 {
            spmv_with_executor(
                csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
        }
    });
    assert_eq!(a_merge_path, 0, "Merge-Path CSR SpMV allocated on heap");

    let a_decoupled = count_allocs(|| {
        for _ in 0..3 {
            spmv_csr_decoupled_with_executor(
                csr_dec.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
        }
    });
    assert_eq!(a_decoupled, 0, "Decoupled CSR SpMV allocated on heap");

    let a_bcsr = count_allocs(|| {
        for _ in 0..3 {
            bcsr.spmv_with_executor(
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
        }
    });
    assert_eq!(a_bcsr, 0, "BCSR SpMV allocated on heap");

    let a_sell = count_allocs(|| {
        for _ in 0..3 {
            sell.spmv_with_executor(
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
            sell.spmv_permuted_with_executor(
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();
        }
    });
    assert_eq!(a_sell, 0, "SELL-C-sigma SpMV allocated on heap");

    let a_spmm_ws = count_allocs(|| {
        for _ in 0..2 {
            spmm_with_workspace(
                csr.as_view(),
                ConjTrans::NoTrans,
                bx.view(),
                by.view_mut(),
                Accum::Replace,
                1.0,
                exec,
                &mut spmm_ws,
            )
            .unwrap();
            spmm_scaled_with_workspace(
                csr.as_view(),
                ConjTrans::NoTrans,
                bx.view(),
                by.view_mut(),
                1.25,
                0.5,
                exec,
                &mut spmm_ws,
            )
            .unwrap();
        }
    });
    assert_eq!(a_spmm_ws, 0, "Packed SpMM workspace allocated on heap");

    let a_spmm_scratch = count_allocs(|| {
        spmm_with_scratch(
            csr.as_view(),
            ConjTrans::NoTrans,
            bx.view(),
            by.view_mut(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(scratch_buf.as_mut()),
        )
        .unwrap();
    });
    assert_eq!(a_spmm_scratch, 0, "Packed SpMM scratch allocated on heap");
}
