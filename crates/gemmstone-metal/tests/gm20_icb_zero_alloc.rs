//! Strict zero-heap-allocation counting-allocator verification for warm replays of
//! [`MetalStaticSupernodalExecutor::factor_into_f64`] and
//! [`MetalStaticSupernodalExecutor::solve_vec_with_panels_f64`] (verified live under
//! `MTL_DEBUG_LAYER=1`).

#![cfg(all(feature = "sparse", not(miri)))]

use cauldrun_metal::MetalContext;
use gemmstone_core::{Executor, MemStack};
use gemmstone_metal::{MetalFrontalPrecision, MetalStaticSupernodalExecutor};
use gemmstone_sparse::{
    CholeskyOptions, CompressedMat, Coo, Ordering, StaticScheduleOptions, StaticSupernodalSchedule,
    SymbolicCholesky,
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

fn build_3d_spd(nx: usize, ny: usize, nz: usize, diag_shift: f64) -> CompressedMat<f64, u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                coo.push(u, u, diag_shift);

                if x + 1 < nx {
                    coo.push(u, u + 1, -1.0);
                    coo.push(u + 1, u, -1.0);
                }

                if y + 1 < ny {
                    coo.push(u, u + nx, -1.0);
                    coo.push(u + nx, u, -1.0);
                }

                if z + 1 < nz {
                    coo.push(u, u + stride_z, -1.0);
                    coo.push(u + stride_z, u, -1.0);
                }
            }
        }
    }

    coo.compile_csc().expect("valid SPD CSC").0
}

#[test]
fn metal_static_supernodal_icb_zero_warm_heap_allocations() {
    let mat_a = build_3d_spd(6, 6, 4, 7.5);
    let mat_b = build_3d_spd(6, 6, 4, 8.0);
    let n = mat_a.nrows();

    let sym = SymbolicCholesky::analyze(
        mat_a.pattern(),
        CholeskyOptions {
            ordering: Ordering::MultilevelNd,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("SymbolicCholesky");
    let sched = StaticSupernodalSchedule::plan(&sym, StaticScheduleOptions::default())
        .expect("StaticSupernodalSchedule");

    let mut executor =
        MetalStaticSupernodalExecutor::compile(&sym, sched, MetalFrontalPrecision::DoubleSingle)
            .expect("compile ICB executor");

    let metal_available = MetalContext::global().is_some();

    if metal_available {
        assert!(executor.uses_indirect_command_buffer());
    }

    let mut panels = vec![0.0_f64; executor.total_panel_elems()];
    let mut rhs = vec![1.0_f64; n];
    let mut work = vec![0.0_f64; n];

    // Warm up once before enabling allocation tracking.
    let rep0 = executor
        .factor_into_f64(mat_a.values(), &mut panels)
        .expect("warmup ICB factor");
    assert_eq!(rep0.used_icb, metal_available);
    executor
        .solve_vec_with_panels_f64(&panels, &mut rhs, &mut work)
        .expect("warmup solve");

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..5 {
        let rep = executor
            .factor_into_f64(mat_b.values(), &mut panels)
            .expect("warm ICB factor");
        assert_eq!(rep.used_icb, metal_available);

        rhs.fill(1.0);
        executor
            .solve_vec_with_panels_f64(&panels, &mut rhs, &mut work)
            .expect("warm solve");
    }

    TRACK.store(false, SeqCst);
    let allocs = ALLOCATIONS.load(SeqCst);

    assert_eq!(
        allocs, 0,
        "MetalStaticSupernodalExecutor warm ICB factor+solve must perform 0 heap allocations, observed {allocs}"
    );
    assert!(rhs.iter().all(|v| v.is_finite()));
}
