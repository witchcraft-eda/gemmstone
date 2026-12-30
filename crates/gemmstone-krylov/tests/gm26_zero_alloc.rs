//! Counting-allocator verification (`alloc_count == 0`) for warm `GM26` recycled Krylov solvers
//! (`RecycledPcg` / `R-PCG` and `RecycledMinres` / `R-MINRES`) across multiple sequential solves.

use gemmstone_core::{
    Executor, IdentityPreconditioner, MatrixView, MemBuffer, MemStack, Scratch, VectorView,
    VectorViewMut,
};
use gemmstone_krylov::{RecycledMinres, RecycledMinresOptions, RecycledPcg, RecycledPcgOptions};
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

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let out = f();
    TRACK.store(false, SeqCst);
    let count = ALLOCATIONS.load(SeqCst);

    assert_eq!(
        count, 0,
        "{label}: expected 0 heap allocations, got {count}"
    );

    out
}

#[test]
fn warm_rpcg_and_rminres_solves_perform_zero_heap_allocations() {
    let n = 32usize;
    let exec = Executor::Seq;
    let precond = IdentityPreconditioner::new(n);

    let mut a_spd = vec![0.0_f64; n * n];
    let mut a_indef = vec![0.0_f64; n * n];

    for i in 0..n {
        a_spd[i * n + i] = 3.0 + 0.1 * (i as f64);
        a_indef[i * n + i] = if i < n / 2 {
            -(2.0 + 0.1 * (i as f64))
        } else {
            2.0 + 0.1 * ((i - n / 2) as f64)
        };

        if i + 1 < n {
            a_spd[i * n + (i + 1)] = -0.6;
            a_spd[(i + 1) * n + i] = -0.6;
            a_indef[i * n + (i + 1)] = -0.4;
            a_indef[(i + 1) * n + i] = -0.4;
        }
    }

    let op_spd = MatrixView::from_row_major(&a_spd, n, n).unwrap();
    let op_indef = MatrixView::from_row_major(&a_indef, n, n).unwrap();
    let b1: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.3).sin()).collect();
    let b2: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.7).cos()).collect();
    let mut x = vec![0.0_f64; n];

    // 1. Pre-sized R-PCG: solves 1 AND 2 (including subspace extraction AND refresh!) must do 0 allocs.
    let mut rpcg = RecycledPcg::<f64>::with_capacity(
        n,
        RecycledPcgOptions::default()
            .with_rtol(1e-11)
            .with_recycle_dim(6)
            .with_window_size(12),
    )
    .unwrap();
    let mut mem_cg = MemBuffer::new(rpcg.scratch_req(&op_spd, &precond, exec));

    for (label, b) in [("R-PCG solve 1", &b1), ("R-PCG solve 2", &b2)] {
        x.fill(0.0);
        let rep = assert_zero_allocs(label, || {
            rpcg.solve_in_place(
                &op_spd,
                &precond,
                VectorView::from_slice(b),
                VectorViewMut::from_slice(&mut x),
                (exec, Scratch::Fixed(MemStack::new(&mut mem_cg))),
            )
            .unwrap()
        });
        assert!(rep.outcome.is_converged());
    }

    // 2. Pre-sized R-MINRES: solves 1 AND 2 (including harmonic Ritz extraction AND refresh!) must do 0 allocs.
    let mut rminres = RecycledMinres::<f64>::with_capacity(
        n,
        RecycledMinresOptions::default()
            .with_rtol(1e-11)
            .with_recycle_dim(6)
            .with_window_size(14),
    )
    .unwrap();
    let mut mem_mr = MemBuffer::new(rminres.scratch_req(&op_indef, &precond, exec));

    for (label, b) in [("R-MINRES solve 1", &b1), ("R-MINRES solve 2", &b2)] {
        x.fill(0.0);
        let rep = assert_zero_allocs(label, || {
            rminres
                .solve_in_place(
                    &op_indef,
                    &precond,
                    VectorView::from_slice(b),
                    VectorViewMut::from_slice(&mut x),
                    (exec, Scratch::Fixed(MemStack::new(&mut mem_mr))),
                )
                .unwrap()
        });
        assert!(rep.outcome.is_converged());
    }
}
