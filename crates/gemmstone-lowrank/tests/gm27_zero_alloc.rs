//! Counting-allocator (`alloc_count == 0`) verification for `GM27` `H2Matrix::apply_into`,
//! `<H2Matrix as LinOp>::apply`, and `<H2Preconditioner as Preconditioner>::apply`.

use gemmstone_core::{
    Accum, ConjTrans, Executor, LinOp, MemBuffer, MemStack, Preconditioner, VectorView,
    VectorViewMut,
};
use gemmstone_lowrank::{H2Matrix, H2Options, H2PrecondKind, H2PrecondOptions, H2Preconditioner};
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
fn warm_h2_matvec_and_preconditioner_perform_zero_heap_allocations() {
    let n = 512usize;
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let pts: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * (i as f64) + 1.0) / (n as f64);
            let rho = (1.0 - z * z).max(0.0).sqrt();
            let phi = golden_angle * (i as f64);
            [rho * phi.cos(), rho * phi.sin(), z]
        })
        .collect();
    let area = 4.0 * std::f64::consts::PI / (n as f64);
    let diag_val = 2.0 * (std::f64::consts::PI / area).sqrt();

    let exec = Executor::Seq;
    let h2 = H2Matrix::<f64>::from_kernel_proxy_3d(
        &pts,
        |a, b| {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            let r2 = dx * dx + dy * dy + dz * dz;

            if r2 < 1e-24 {
                diag_val * area
            } else {
                area / r2.sqrt()
            }
        },
        H2Options::default().with_leaf_size(24).with_tol(1e-8),
        exec,
    )
    .unwrap();

    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).sin()).collect();
    let mut y = vec![0.0_f64; n];
    let mut ws = h2.create_workspace();

    // Warm up workspace once.
    h2.apply_into(
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y),
        Accum::Replace,
        1.0,
        &mut ws,
        exec,
    )
    .unwrap();

    // 1. H2Matrix::apply_into across NoTrans / ConjTrans / Accum::Add must allocate 0 times.
    let allocs_apply_into = measure_allocs(|| {
        for trans in [ConjTrans::NoTrans, ConjTrans::ConjTrans] {
            for accum in [Accum::Replace, Accum::Add] {
                h2.apply_into(
                    trans,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y),
                    accum,
                    1.0,
                    &mut ws,
                    exec,
                )
                .unwrap();
            }
        }
    });
    assert_eq!(
        allocs_apply_into, 0,
        "H2Matrix::apply_into allocated {allocs_apply_into} times"
    );

    // 2. LinOp::apply with fixed MemStack must allocate 0 times.
    let mut op_buf = MemBuffer::new(h2.apply_scratch_req(exec));
    let allocs_linop = measure_allocs(|| {
        h2.apply(
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut y),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut op_buf),
        )
        .unwrap();
    });
    assert_eq!(
        allocs_linop, 0,
        "H2Matrix LinOp::apply allocated {allocs_linop} times"
    );

    // 3. H2Preconditioner::apply (BlockJacobi and TwoLevelHierarchical) must allocate 0 times.
    for (label, kind) in [
        ("BlockJacobi", H2PrecondKind::BlockJacobi),
        (
            "TwoLevelHierarchical",
            H2PrecondKind::TwoLevelHierarchical {
                max_coarse_dim: 48,
                coarse_shift: 0.0,
            },
        ),
    ] {
        let pre = H2Preconditioner::build(&h2, H2PrecondOptions::default().with_kind(kind), exec)
            .unwrap();
        let mut pbuf = MemBuffer::new(pre.apply_scratch_req(exec));

        let allocs_pre = measure_allocs(|| {
            pre.apply(
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y),
                exec,
                MemStack::new(&mut pbuf),
            )
            .unwrap();
        });
        assert_eq!(
            allocs_pre, 0,
            "H2Preconditioner ({label}) allocated {allocs_pre} times"
        );
    }
}
