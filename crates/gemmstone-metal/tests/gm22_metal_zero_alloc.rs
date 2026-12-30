//! Counting-allocator verification (`alloc_count == 0` in Rust global allocator) for warm
//! GPU-resident `MetalDsVectorSpace` `DeviceCg` and `DeviceGmres` solves.

use cauldrun_metal::MetalContext;
use gemmstone_core::{DeviceIdentityPreconditioner, DeviceVectorSpace};
use gemmstone_krylov::{
    DeviceCg, DeviceCgWorkspace, DeviceGmres, DeviceGmresWorkspace, IterativeOptions,
};
use gemmstone_metal::{MetalDsCsrMatrix, MetalDsJacobiPreconditioner, MetalDsVectorSpace};
use gemmstone_sparse::Coo;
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
fn warm_metal_ds_device_cg_and_gmres_perform_zero_rust_heap_allocations() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    if !ctx.has_unified_memory() {
        return;
    }

    let n = 256usize;
    let mut coo_spd = Coo::<f64, u32>::new(n, n);
    let mut coo_ns = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        coo_spd.push(i, i, 4.0);
        coo_ns.push(i, i, 4.2);

        if i + 1 < n {
            coo_spd.push(i, i + 1, -1.0);
            coo_spd.push(i + 1, i, -1.0);
            coo_ns.push(i, i + 1, -1.3);
            coo_ns.push(i + 1, i, -0.7);
        }
    }

    let (csr_spd, _) = coo_spd.compile_csr().unwrap();
    let (csr_ns, _) = coo_ns.compile_csr().unwrap();
    let space = MetalDsVectorSpace::new(n).unwrap();
    let op_spd = MetalDsCsrMatrix::from_raw_csr(
        n,
        n,
        csr_spd.pattern().ptrs(),
        csr_spd.pattern().indices(),
        csr_spd.values(),
    )
    .unwrap();
    let op_ns = MetalDsCsrMatrix::from_raw_csr(
        n,
        n,
        csr_ns.pattern().ptrs(),
        csr_ns.pattern().indices(),
        csr_ns.values(),
    )
    .unwrap();
    let jacobi = MetalDsJacobiPreconditioner::from_inv_diag(&vec![0.25_f64; n]).unwrap();
    let id = DeviceIdentityPreconditioner::new(n);

    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() + 1.0).collect();
    let mut b_dev = space.alloc_zero().unwrap();
    let mut x_dev = space.alloc_zero().unwrap();
    space.upload(&b, &mut b_dev).unwrap();

    let opts = IterativeOptions::<f64>::default()
        .with_restart(24)
        .with_max_iterations(200)
        .with_rtol(1e-12);
    let mut cg_ws = DeviceCgWorkspace::new(&space).unwrap();
    let mut gmres_ws = DeviceGmresWorkspace::new(&space, opts.restart).unwrap();

    // Cold warm-up so Metal shader cache and driver pools are initialized.
    let _ = DeviceCg::solve_with_workspace(
        &space, &op_spd, &jacobi, &b_dev, &mut x_dev, opts, &mut cg_ws,
    )
    .unwrap();
    let _ = DeviceGmres::solve_with_workspace(
        &space,
        &op_ns,
        &id,
        &b_dev,
        &mut x_dev,
        opts,
        &mut gmres_ws,
    )
    .unwrap();

    // Warm zero-alloc check for Metal DS DeviceCg.
    space.zero(&mut x_dev).unwrap();
    let (out_cg, allocs_cg) = measure_allocs(|| {
        DeviceCg::solve_with_workspace(
            &space, &op_spd, &jacobi, &b_dev, &mut x_dev, opts, &mut cg_ws,
        )
        .unwrap()
    });
    assert!(out_cg.is_converged());
    assert_eq!(
        allocs_cg, 0,
        "Metal DS DeviceCg made {allocs_cg} Rust heap allocations"
    );

    // Warm zero-alloc check for Metal DS DeviceGmres.
    space.zero(&mut x_dev).unwrap();
    let (out_gm, allocs_gm) = measure_allocs(|| {
        DeviceGmres::solve_with_workspace(
            &space,
            &op_ns,
            &id,
            &b_dev,
            &mut x_dev,
            opts,
            &mut gmres_ws,
        )
        .unwrap()
    });
    assert!(out_gm.is_converged());
    assert_eq!(
        allocs_gm, 0,
        "Metal DS DeviceGmres made {allocs_gm} Rust heap allocations"
    );
}
