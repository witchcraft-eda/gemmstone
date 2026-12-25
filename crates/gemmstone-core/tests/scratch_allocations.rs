//! Verify zero heap allocations on warm alternating size/alignment requests through `Scratch::Growable`.
use gemmstone_core::{MemBuffer, Scratch, StackReq};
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
fn growable_scratch_is_zero_allocation_once_warm_across_size_and_alignment() {
    let large_low_align = StackReq::new_aligned::<u8>(2048, 8);
    let small_high_align = StackReq::new_aligned::<u8>(64, 512);

    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let mut scratch = Scratch::from(&mut buf);

    // Warm up with both requests (both orders must stabilize).
    let _ = scratch.try_as_stack(large_low_align).unwrap();
    let _ = scratch.try_as_stack(small_high_align).unwrap();
    let _ = scratch.try_as_stack(large_low_align).unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for _ in 0..64 {
        let s1 = scratch.try_as_stack(small_high_align).unwrap();
        assert!(s1.can_hold(small_high_align));
        let s2 = scratch.try_as_stack(large_low_align).unwrap();
        assert!(s2.can_hold(large_low_align));
    }
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "Scratch::Growable must not ping-pong allocate on warm alternating requests"
    );
}
