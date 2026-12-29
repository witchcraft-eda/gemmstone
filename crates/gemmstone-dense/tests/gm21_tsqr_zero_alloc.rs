//! Dedicated counting-allocator zero-warm-loop-allocation test for `tsqr_f64` and `tsqr_f64_r_only`.
#![cfg(not(miri))]

use gemmstone_dense::{Mat, TsqrWorkspace, tsqr_f64, tsqr_f64_r_only};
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

#[test]
fn tsqr_f64_zero_warm_loop_allocations() {
    let m = 1024usize;
    let k = 16usize;

    let s = Mat::try_from_fn(m, k, |i, j| {
        ((i as f64) * 0.13 + (j as f64) * 0.71).sin() + 1e-3 * (j as f64)
    })
    .expect("S");
    let mut q = Mat::<f64>::zeros(m, k);
    let mut r = Mat::<f64>::zeros(k, k);
    let mut work = TsqrWorkspace::for_shape(m, k, true);

    // Warm up once.
    tsqr_f64(s.view(), Some(q.view_mut()), r.view_mut(), &mut work).expect("warm QR");

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..3 {
        tsqr_f64(s.view(), Some(q.view_mut()), r.view_mut(), &mut work).expect("warm QR loop");
        tsqr_f64_r_only(s.view(), r.view_mut(), &mut work).expect("warm R-only loop");
    }

    TRACK.store(false, SeqCst);
    let allocs = ALLOCATIONS.load(SeqCst);
    assert_eq!(
        allocs, 0,
        "tsqr_f64 must perform 0 warm-loop heap allocations, observed {allocs}"
    );
}
