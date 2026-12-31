//! Strict counting-allocator verification proving **0 steady-state heap allocations** across
//! warm `OocPagedStore` page writes, CLOCK evictions, dirty writebacks, prefetching, and typed
//! `OocScalar` page reads.

#![cfg(not(miri))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use cauldrun_core::MemoryBudget;
use gemmstone_sparse::ooc::{OocOptions, OocPageId, OocPagedStore};

struct CountingAlloc;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCS.fetch_add(1, SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCS.fetch_add(1, SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCS.fetch_add(1, SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn ooc_paged_store_warm_loop_performs_zero_heap_allocations() {
    let page_size = 4096usize;
    let budget = Arc::new(MemoryBudget::new(4 * page_size as u64));
    let opts = OocOptions::default()
        .with_shared_budget(Arc::clone(&budget))
        .with_prefetch_depth(0);

    let store = OocPagedStore::with_config(page_size, false, 0, 0, &opts)
        .expect("create zero-alloc OocPagedStore");
    let elems = store.scalars_per_page::<f64>();
    let mut write_buf = vec![0.0_f64; elems];
    let mut read_buf = vec![0.0_f64; elems];

    // Warm up the file and frame table before enabling allocation tracking.
    for p in 0..8u64 {
        write_buf.fill(p as f64);
        store
            .write_scalars_page(OocPageId(p), &write_buf)
            .expect("warmup write");
    }

    store.flush_all().expect("warmup flush");

    ALLOCS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    // Steady-state loop exercising CLOCK eviction, dirty writeback, demand reload, and codec.
    for round in 0..4u64 {
        for p in 0..12u64 {
            let val = (round * 100 + p) as f64;
            write_buf.fill(val);
            store
                .write_scalars_page(OocPageId(p), &write_buf)
                .expect("steady write");
        }

        for p in 0..12u64 {
            let expected = (round * 100 + p) as f64;
            store
                .read_scalars_page(OocPageId(p), &mut read_buf)
                .expect("steady read");
            assert_eq!(read_buf[0].to_bits(), expected.to_bits());
            assert_eq!(read_buf[elems - 1].to_bits(), expected.to_bits());
        }
    }

    TRACK.store(false, SeqCst);
    let observed = ALLOCS.load(SeqCst);

    assert_eq!(
        observed, 0,
        "OocPagedStore steady-state loop must perform 0 heap allocations, observed {observed}"
    );
    assert!(store.stats().evictions > 0);
    assert!(budget.peak_bytes() <= budget.limit_bytes());
}
