//! Verify zero heap allocations on warm alternating size/alignment requests through `Scratch::Growable`
//! and on repeated `KernelThresholds::for_executor` calls (proving cached `GEMMSTONE_*` env lookup).
use gemmstone_core::{Executor, KernelThresholds, MemBuffer, Scratch, StackReq};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

struct Counter;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.with(Cell::get) {
            ALLOCATIONS.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.with(Cell::get) {
            ALLOCATIONS.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.with(Cell::get) {
            ALLOCATIONS.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn growable_scratch_is_zero_allocation_once_warm_across_size_and_alignment() {
    let large_low_align = StackReq::new_aligned::<u8>(2048, 8);
    let small_high_align = StackReq::new_aligned::<u8>(64, 512);

    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let mut scratch = Scratch::from(&mut buf);

    // Warm up with both requests (both orders must stabilize).
    let _ = scratch.try_as_stack(large_low_align).unwrap();
    let _ = scratch.try_as_stack(small_high_align).unwrap();
    let _ = scratch.try_as_stack(large_low_align).unwrap();

    ALLOCATIONS.with(|c| c.set(0));
    TRACK.with(|t| t.set(true));
    for _ in 0..64 {
        let s1 = scratch.try_as_stack(small_high_align).unwrap();
        assert!(s1.can_hold(small_high_align));
        let s2 = scratch.try_as_stack(large_low_align).unwrap();
        assert!(s2.can_hold(large_low_align));
    }
    TRACK.with(|t| t.set(false));

    assert_eq!(
        ALLOCATIONS.with(Cell::get),
        0,
        "Scratch::Growable must not ping-pong allocate on warm alternating requests"
    );
}

#[test]
fn kernel_thresholds_for_executor_is_zero_allocation_once_warm() {
    // Warm up the `OnceLock` cache for `GEMMSTONE_*` environment overrides.
    let first = KernelThresholds::for_executor(Executor::Seq);
    assert!(first.max_intra_gemm_lanes >= 1);

    ALLOCATIONS.with(|c| c.set(0));
    TRACK.with(|t| t.set(true));
    for _ in 0..256 {
        let thresholds = black_box(KernelThresholds::for_executor(black_box(Executor::Seq)));
        assert_eq!(thresholds, first);
    }
    TRACK.with(|t| t.set(false));

    assert_eq!(
        ALLOCATIONS.with(Cell::get),
        0,
        "KernelThresholds::for_executor must perform zero heap allocations once env cache is warm"
    );
}
