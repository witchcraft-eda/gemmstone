//! Dedicated zero-heap-allocation counting-allocator test for warm [`HipBatchedSparseLu`] sweeps
//! (`solve_batch_f64`, `factor_vram_f64`, and `solve_vram_f64`) across both Tier-1 `64 KiB`
//! XOR-swizzled Full-LDS (`5x5` MNA, `num_slots + n <= 256`) and Tier-2 (`6x6` MNA, `num_slots +
//! n > 256`) circuits at `B = 1024`, covering live `gfx1201` HIP execution (`HipGraphExec`
//! replay + `vram_reallocs == 0`) and transparent `CAULDRUN_DISABLE_HIP=1` CPU fallback.
#![cfg(all(feature = "sparse", not(miri)))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use gemmstone_core::Executor;
use gemmstone_hip::{
    HipBatchedSparseLu, HipBatchedSparseLuOptions, HipBatchedSparsePrecision, HipContext,
    hip_disabled_by_env,
};
use gemmstone_sparse::{CompressedMat, Coo};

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

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn build_2d_mna_csr(nx: usize, ny: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            coo.push(row, row, 6.0);
            if ix > 0 {
                coo.push(row, row - 1, -0.5);
            }
            if ix + 1 < nx {
                coo.push(row, row + 1, -0.5);
            }
            if iy > 0 {
                coo.push(row, row - nx, -0.5);
            }
            if iy + 1 < ny {
                coo.push(row, row + nx, -0.5);
            }
        }
    }
    coo.compile_csr().expect("mna csr").0
}

#[test]
fn hip_batched_sparse_lu_warm_solves_zero_heap_allocations() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let mut seed = 0xDEAD_BEEF_1357_2468_u64;

    // Exercise BOTH Tier-1 Full-LDS (`5x5`, N=25, num_slots + n <= 256) and
    // Tier-2 (`6x6`, N=36, num_slots + n > 256) at B=1024 lanes!
    for &(nx, ny) in &[(5usize, 5usize), (6usize, 6usize)] {
        let nominal = build_2d_mna_csr(nx, ny);
        let n = nominal.nrows();
        let nnz = nominal.nnz();
        let batch = 1024usize;

        let rp = nominal.pattern().ptrs();
        let ci = nominal.pattern().indices();
        let mut vals_batch = vec![0.0_f64; batch * nnz];
        let mut rhs_batch = vec![0.0_f64; batch * n];
        for lane in 0..batch {
            for r in 0..n {
                for pos in rp[r] as usize..rp[r + 1] as usize {
                    let base = if r == ci[pos] as usize { 6.0 } else { -0.45 };
                    vals_batch[lane * nnz + pos] = base + 0.05 * lcg_next(&mut seed);
                }
                rhs_batch[lane * n + r] = lcg_next(&mut seed);
            }
        }

        let opts = HipBatchedSparseLuOptions::default_real()
            .with_precision(HipBatchedSparsePrecision::Auto)
            .with_polish_fp64(true)
            .with_target_berr(1e-12)
            .with_chunk_size(256)
            .with_max_batch_size(batch)
            .with_max_nrhs(1)
            .with_use_hip_graph(true);

        let mut solver = HipBatchedSparseLu::prepare_from_sample_f64(nominal.as_view(), opts)
            .expect("prepare_from_sample_f64");
        assert_eq!(solver.is_gpu_active(), hip_active);

        let mut x_stream = vec![0.0_f64; batch * n];
        let mut x_vram = vec![0.0_f64; batch * n];

        // Cold warmup passes (populate pooled streams, HipGraphExec caches, and arena slabs).
        let rep_warm_batch = solver
            .solve_batch_f64(
                &vals_batch,
                &rhs_batch,
                &mut x_stream,
                batch,
                1,
                Executor::Seq,
            )
            .expect("warm solve_batch_f64");
        assert_eq!(rep_warm_batch.used_gpu, hip_active);
        assert_eq!(rep_warm_batch.singular_lanes, 0);
        assert_eq!(rep_warm_batch.vram_reallocs, 0);

        let rep_warm_fac = solver
            .factor_vram_f64(&vals_batch, batch, Executor::Seq)
            .expect("warm factor_vram_f64");
        assert_eq!(rep_warm_fac.used_gpu, hip_active);
        assert_eq!(rep_warm_fac.singular_lanes, 0);

        let rep_warm_sol = solver
            .solve_vram_f64(&rhs_batch, &mut x_vram, 1, Executor::Seq)
            .expect("warm solve_vram_f64");
        assert_eq!(rep_warm_sol.used_gpu, hip_active);
        assert_eq!(rep_warm_sol.singular_lanes, 0);

        // Warm-loop zero-allocation audit across ALL THREE entry points!
        ALLOCATIONS.store(0, SeqCst);
        TRACK.store(true, SeqCst);
        let rep_batch = solver
            .solve_batch_f64(
                &vals_batch,
                &rhs_batch,
                &mut x_stream,
                batch,
                1,
                Executor::Seq,
            )
            .expect("hot solve_batch_f64");
        let a_batch = ALLOCATIONS.swap(0, SeqCst);

        let rep_fac = solver
            .factor_vram_f64(&vals_batch, batch, Executor::Seq)
            .expect("hot factor_vram_f64");
        let a_fac = ALLOCATIONS.swap(0, SeqCst);

        let rep_sol = solver
            .solve_vram_f64(&rhs_batch, &mut x_vram, 1, Executor::Seq)
            .expect("hot solve_vram_f64");
        let a_sol = ALLOCATIONS.swap(0, SeqCst);

        TRACK.store(false, SeqCst);
        let allocs = a_batch + a_fac + a_sol;

        assert_eq!(
            allocs, 0,
            "HipBatchedSparseLu ({nx}x{ny}, hip={hip_active}) performed {allocs} heap allocations on warm solves (batch={a_batch}, fac={a_fac}, sol={a_sol})!"
        );
        assert_eq!(rep_batch.vram_reallocs, 0);
        assert_eq!(rep_fac.vram_reallocs, 0);
        assert_eq!(rep_sol.vram_reallocs, 0);
        assert_eq!(solver.vram_realloc_count(), 0);
        assert!(
            rep_batch.max_berr < 1e-12,
            "({nx}x{ny}) stream max_berr={:.3e}",
            rep_batch.max_berr
        );
        assert!(
            rep_sol.max_berr < 1e-12,
            "({nx}x{ny}) vram max_berr={:.3e}",
            rep_sol.max_berr
        );
        if hip_active {
            let ctx = HipContext::global().unwrap();
            if ctx.supports_graphs() {
                assert!(rep_batch.graph_replays > 0);
                assert!(rep_fac.graph_replays > 0);
                assert!(rep_sol.graph_replays > 0);
            }
        }
    }
}
