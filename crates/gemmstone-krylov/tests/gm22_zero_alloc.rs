//! Counting-allocator verification (`alloc_count == 0`) for warm `GM22` latency-hiding Krylov
//! solvers (`PipelinedCg`, `PipelinedGmres`, `CaGmres`) and `DeviceVectorSpace` solvers
//! (`DeviceCg`, `DeviceGmres`, `DeviceBlockGmres`) on [`CpuVectorSpace`].

use gemmstone_core::{
    CpuVectorSpace, DeviceIdentityPreconditioner, DeviceVectorSpace, Executor,
    IdentityPreconditioner, MatrixView, MemBuffer, MemStack, Scratch, VectorView, VectorViewMut,
};
use gemmstone_krylov::{
    CaBasisKind, CaGmres, CaGmresOptions, DeviceBlockGmres, DeviceBlockGmresWorkspace, DeviceCg,
    DeviceCgWorkspace, DeviceGmres, DeviceGmresWorkspace, IterativeOptions, PipelinedCg,
    PipelinedCgOptions, PipelinedGmres, PipelinedGmresOptions,
};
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
fn warm_gm22_latency_hiding_and_device_solvers_perform_zero_heap_allocations() {
    let n = if cfg!(miri) { 6usize } else { 24usize };
    let exec = Executor::Seq;
    let precond = IdentityPreconditioner::new(n);

    let mut a_spd = vec![0.0_f64; n * n];
    let mut a_ns = vec![0.0_f64; n * n];

    for i in 0..n {
        a_spd[i * n + i] = 4.5 + 0.05 * (i as f64);
        a_ns[i * n + i] = 4.2 + 0.04 * (i as f64);

        if i + 1 < n {
            a_spd[i * n + (i + 1)] = -1.0;
            a_spd[(i + 1) * n + i] = -1.0;
            a_ns[i * n + (i + 1)] = -1.2;
            a_ns[(i + 1) * n + i] = -0.6;
        }
    }

    let spd_view = MatrixView::from_row_major(&a_spd, n, n).unwrap();
    let ns_view = MatrixView::from_row_major(&a_ns, n, n).unwrap();
    let b: Vec<f64> = (0..n).map(|i| (i + 1) as f64 * 0.25).collect();
    let mut x = vec![0.0_f64; n];

    let iter_opts = IterativeOptions::<f64>::default()
        .with_restart(12)
        .with_max_iterations(120)
        .with_rtol(1e-12);
    let pcg_opts = PipelinedCgOptions::from_iterative(iter_opts);
    let pgmres_opts = PipelinedGmresOptions::from_iterative(iter_opts);
    let ca_opts_mon = CaGmresOptions::from_iterative(iter_opts)
        .with_step_size(4)
        .with_basis(CaBasisKind::Monomial);
    let ca_opts_new = CaGmresOptions::from_iterative(iter_opts)
        .with_step_size(4)
        .with_basis(CaBasisKind::Newton);
    let ca_opts_cheb = CaGmresOptions::from_iterative(iter_opts)
        .with_step_size(4)
        .with_basis(CaBasisKind::Chebyshev);

    let req = PipelinedCg::scratch_req(&spd_view, &precond, exec)
        .or(PipelinedGmres::scratch_req(
            &ns_view,
            &precond,
            iter_opts.restart,
            exec,
        ))
        .or(CaGmres::scratch_req(
            &ns_view,
            &precond,
            iter_opts.restart,
            4,
            exec,
        ));
    let mut mem = MemBuffer::new(req);

    // Warm-up + zero-alloc check for PipelinedCg.
    x.fill(0.0);
    let (out_pcg, allocs_pcg) = measure_allocs(|| {
        PipelinedCg::solve_in_place(
            &spd_view,
            &precond,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            pcg_opts,
            exec,
            Scratch::Fixed(MemStack::new(&mut mem)),
        )
        .unwrap()
    });
    assert!(out_pcg.is_converged());
    assert_eq!(allocs_pcg, 0, "PipelinedCg allocated {allocs_pcg} times");

    // Zero-alloc check for PipelinedGmres.
    x.fill(0.0);
    let (out_pgmres, allocs_pgmres) = measure_allocs(|| {
        PipelinedGmres::solve_in_place(
            &ns_view,
            &precond,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            pgmres_opts,
            exec,
            Scratch::Fixed(MemStack::new(&mut mem)),
        )
        .unwrap()
    });
    assert!(out_pgmres.is_converged());
    assert_eq!(
        allocs_pgmres, 0,
        "PipelinedGmres allocated {allocs_pgmres} times"
    );

    // Zero-alloc check for CaGmres across all three polynomial bases.
    for (name, opts) in [
        ("Monomial", ca_opts_mon),
        ("Newton", ca_opts_new),
        ("Chebyshev", ca_opts_cheb),
    ] {
        x.fill(0.0);
        let (out_ca, allocs_ca) = measure_allocs(|| {
            CaGmres::solve_in_place(
                &ns_view,
                &precond,
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                opts,
                exec,
                Scratch::Fixed(MemStack::new(&mut mem)),
            )
            .unwrap()
        });
        assert!(out_ca.is_converged(), "CaGmres ({name}) did not converge");
        assert_eq!(allocs_ca, 0, "CaGmres ({name}) allocated {allocs_ca} times");
    }

    // Zero-alloc check for DeviceCg, DeviceGmres, DeviceBlockGmres on CpuVectorSpace.
    let space = CpuVectorSpace::<f64>::for_system(&ns_view, &precond, exec);
    let op_spd = space.adapt_op(&spd_view);
    let op_ns = space.adapt_op(&ns_view);
    let dev_id = DeviceIdentityPreconditioner::new(n);

    let mut b_dev = space.alloc_zero().unwrap();
    let mut x_dev = space.alloc_zero().unwrap();
    space.upload(&b, &mut b_dev).unwrap();

    let mut cg_ws = DeviceCgWorkspace::new(&space).unwrap();
    let mut gmres_ws = DeviceGmresWorkspace::new(&space, iter_opts.restart).unwrap();
    let mut blk_ws = DeviceBlockGmresWorkspace::new(&space, 2, iter_opts.restart).unwrap();

    let mut b2_dev = space.alloc_zero().unwrap();
    let b2: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.3).cos() + 1.0).collect();
    space.upload(&b2, &mut b2_dev).unwrap();
    let b_pair = [b_dev, b2_dev];
    let mut x_pair = [space.alloc_zero().unwrap(), space.alloc_zero().unwrap()];

    // Cold warm-up.
    let _ = DeviceCg::solve_with_workspace(
        &space, &op_spd, &dev_id, &b_pair[0], &mut x_dev, iter_opts, &mut cg_ws,
    )
    .unwrap();
    let _ = DeviceGmres::solve_with_workspace(
        &space,
        &op_ns,
        &dev_id,
        &b_pair[0],
        &mut x_dev,
        iter_opts,
        &mut gmres_ws,
    )
    .unwrap();
    let _ = DeviceBlockGmres::solve_with_workspace(
        &space,
        &op_ns,
        &dev_id,
        &b_pair,
        &mut x_pair,
        iter_opts,
        &mut blk_ws,
    )
    .unwrap();

    // Warm measured runs.
    space.zero(&mut x_dev).unwrap();
    let (out_dcg, allocs_dcg) = measure_allocs(|| {
        DeviceCg::solve_with_workspace(
            &space, &op_spd, &dev_id, &b_pair[0], &mut x_dev, iter_opts, &mut cg_ws,
        )
        .unwrap()
    });
    assert!(out_dcg.is_converged());
    assert_eq!(allocs_dcg, 0, "DeviceCg allocated {allocs_dcg} times");

    space.zero(&mut x_dev).unwrap();
    let (out_dgm, allocs_dgm) = measure_allocs(|| {
        DeviceGmres::solve_with_workspace(
            &space,
            &op_ns,
            &dev_id,
            &b_pair[0],
            &mut x_dev,
            iter_opts,
            &mut gmres_ws,
        )
        .unwrap()
    });
    assert!(out_dgm.is_converged());
    assert_eq!(allocs_dgm, 0, "DeviceGmres allocated {allocs_dgm} times");

    space.zero(&mut x_pair[0]).unwrap();
    space.zero(&mut x_pair[1]).unwrap();
    let (out_dblk, allocs_dblk) = measure_allocs(|| {
        DeviceBlockGmres::solve_with_workspace(
            &space,
            &op_ns,
            &dev_id,
            &b_pair,
            &mut x_pair,
            iter_opts,
            &mut blk_ws,
        )
        .unwrap()
    });
    assert!(out_dblk.converged);
    assert_eq!(
        allocs_dblk, 0,
        "DeviceBlockGmres allocated {allocs_dblk} times"
    );
}
