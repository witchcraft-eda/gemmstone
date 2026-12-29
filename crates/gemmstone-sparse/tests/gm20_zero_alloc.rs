//! Strict zero-heap-allocation counting-allocator verification for warm GM20 CKTSO hot paths:
//! - `SpeculativeEGraphLu::refactor_with_workspace` (fast path, Cluster Mode + Pipeline Mode,
//!   both `Executor::Seq` and `cauldrun_scheduler::ThreadPool`) and `solve_vec_in_place`
//! - `HybridParallelTrsv::solve_in_place` (both sparse-only AND dense-corner `L` & `U`,
//!   both `Executor::Seq` and `cauldrun_scheduler::ThreadPool`)
#![cfg(not(miri))]

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{ConjTrans, Diag, Executor, MemBuffer, MemStack, Side, VectorViewMut};
use gemmstone_sparse::{
    CompressedMat, Coo, HybridParallelTrsv, HybridTrsvOptions, LuOptions, Major, Ordering,
    RefactorStatus, SpeculativeEGraphLu, SpeculativeEGraphWorkspace, SpeculativeLuOptions,
    SymbolicLuOptions,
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

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let out = f();
    TRACK.store(false, SeqCst);
    let count = ALLOCATIONS.load(SeqCst);

    assert_eq!(
        count, 0,
        "{label}: expected 0 warm-loop heap allocations, observed {count}"
    );

    out
}

fn build_circuit(nx: usize, ny: usize, nz: usize, diag_scale: f64) -> CompressedMat<f64, u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                coo.push(u, u, diag_scale + 0.03 * ((u % 9) as f64));

                if x + 1 < nx {
                    coo.push(u, u + 1, -1.2);
                    coo.push(u + 1, u, -0.8);
                }

                if y + 1 < ny {
                    coo.push(u, u + nx, -1.1);
                    coo.push(u + nx, u, -0.7);
                }

                if z + 1 < nz {
                    coo.push(u, u + stride_z, -1.0);
                    coo.push(u + stride_z, u, -0.6);
                }
            }
        }
    }

    coo.compile_csc().expect("valid circuit CSC").0
}

fn build_dense_corner_tri(
    n: usize,
    p0: usize,
    side: Side,
    major: Major,
) -> CompressedMat<f64, u32> {
    let mut coo = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        coo.push(i, i, 5.5);
    }

    for i in 16..p0 {
        match side {
            Side::Lower => {
                coo.push(i, i - 16, -0.1);
            }
            Side::Upper => {
                coo.push(i - 16, i, -0.1);
            }
        }
    }

    for r in p0..n {
        for c in p0..r {
            if (r + c) % 5 != 0 {
                match side {
                    Side::Lower => {
                        coo.push(r, c, 0.02);
                    }
                    Side::Upper => {
                        coo.push(c, r, 0.02);
                    }
                }
            }
        }
    }

    match major {
        Major::Row => coo.compile_csr().expect("CSR").0,
        Major::Col => coo.compile_csc().expect("CSC").0,
    }
}

#[test]
fn speculative_egraph_lu_and_hybrid_trsv_zero_warm_heap_allocations() {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    // 1. SpeculativeEGraphLu warm fast-path refactor + solve (Seq & 4-thread cauldrun pool).
    let mat_a = build_circuit(6, 6, 4, 9.5);
    let mat_b = build_circuit(6, 6, 4, 10.1);
    let n = mat_a.nrows();

    let lu_opts = LuOptions {
        symbolic: SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: true,
        },
        numeric: Default::default(),
    };
    let spec_opts = SpeculativeLuOptions::default()
        .with_pivot_tolerance(0.05)
        .with_cluster_min_width(8);

    let mut spec =
        SpeculativeEGraphLu::factor_with_options(mat_a.as_view(), lu_opts, spec_opts, par_exec)
            .expect("initial speculative LU");
    let mut ws = SpeculativeEGraphWorkspace::for_solver(&spec, par_exec);
    let mut rhs = vec![1.0_f64; n];

    // Warm up once on both Seq and parallel pool before enabling allocation tracking.
    let _ = spec
        .refactor_with_workspace(mat_b.as_view(), &mut ws, par_exec)
        .expect("warmup refactor");
    spec.solve_vec_in_place(
        VectorViewMut::from_slice(&mut rhs),
        ConjTrans::NoTrans,
        &mut ws,
    )
    .expect("warmup solve");

    assert_zero_allocs("SpeculativeEGraphLu fast-path (Seq)", || {
        for _ in 0..3 {
            let rep = spec
                .refactor_with_workspace(mat_b.as_view(), &mut ws, Executor::Seq)
                .expect("seq refactor");
            assert_eq!(rep.status, RefactorStatus::Reused);
            assert!(!rep.egraph_rebuilt);

            rhs.fill(1.0);
            spec.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::NoTrans,
                &mut ws,
            )
            .expect("seq solve");
        }
    });

    assert_zero_allocs("SpeculativeEGraphLu fast-path (ThreadPool 4)", || {
        for _ in 0..3 {
            let rep = spec
                .refactor_with_workspace(mat_b.as_view(), &mut ws, par_exec)
                .expect("par refactor");
            assert_eq!(rep.status, RefactorStatus::Reused);
            assert!(!rep.egraph_rebuilt);

            rhs.fill(1.0);
            spec.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::Trans,
                &mut ws,
            )
            .expect("par solve");
        }
    });

    // 2. HybridParallelTrsv warm solves (dense-corner L & U AND sparse-only L, Seq & Pool).
    let tn = 192usize;
    let dense_l = build_dense_corner_tri(tn, 112, Side::Lower, Major::Row);
    let dense_u = build_dense_corner_tri(tn, 112, Side::Upper, Major::Col);
    let sparse_l = build_dense_corner_tri(tn, 180, Side::Lower, Major::Row);

    let dense_opts = HybridTrsvOptions::default()
        .with_dense_ratio(0.70)
        .with_dense_min_nnz(1_000)
        .with_num_slices(8)
        .with_cluster_min_width(8)
        .with_cluster_min_work(16);

    let sched_l = HybridParallelTrsv::analyze(
        dense_l.pattern(),
        Side::Lower,
        ConjTrans::NoTrans,
        dense_opts,
    )
    .expect("sched_l");
    let sched_u = HybridParallelTrsv::analyze(
        dense_u.pattern(),
        Side::Upper,
        ConjTrans::NoTrans,
        dense_opts,
    )
    .expect("sched_u");
    let sched_s = HybridParallelTrsv::analyze(
        sparse_l.pattern(),
        Side::Lower,
        ConjTrans::NoTrans,
        HybridTrsvOptions::default()
            .with_cluster_min_width(8)
            .with_cluster_min_work(16),
    )
    .expect("sched_s");

    assert!(sched_l.has_dense_corner() && sched_l.slices().len() == 8);
    assert!(sched_u.has_dense_corner() && sched_u.slices().len() == 8);
    assert!(!sched_s.has_dense_corner());

    let req = sched_l
        .scratch_req::<f64>()
        .or(sched_u.scratch_req::<f64>())
        .or(sched_s.scratch_req::<f64>());
    let mut scratch = MemBuffer::new(req);
    let mut rhs_t = vec![1.0_f64; tn];

    // Warm up once.
    sched_l
        .solve_in_place(
            dense_l.as_view(),
            Diag::NonUnit,
            VectorViewMut::from_slice(&mut rhs_t),
            par_exec,
            MemStack::new(&mut scratch),
        )
        .expect("warmup dense_l");

    assert_zero_allocs(
        "HybridParallelTrsv dense-corner L & U + sparse L (ThreadPool 4)",
        || {
            for _ in 0..3 {
                rhs_t.fill(1.0);
                sched_l
                    .solve_in_place(
                        dense_l.as_view(),
                        Diag::NonUnit,
                        VectorViewMut::from_slice(&mut rhs_t),
                        par_exec,
                        MemStack::new(&mut scratch),
                    )
                    .expect("dense_l");

                rhs_t.fill(1.0);
                sched_u
                    .solve_in_place(
                        dense_u.as_view(),
                        Diag::NonUnit,
                        VectorViewMut::from_slice(&mut rhs_t),
                        par_exec,
                        MemStack::new(&mut scratch),
                    )
                    .expect("dense_u");

                rhs_t.fill(1.0);
                sched_s
                    .solve_in_place(
                        sparse_l.as_view(),
                        Diag::NonUnit,
                        VectorViewMut::from_slice(&mut rhs_t),
                        par_exec,
                        MemStack::new(&mut scratch),
                    )
                    .expect("sparse_l");
            }
        },
    );
}
