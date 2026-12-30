//! GM24 counting-allocator tests verifying `alloc_count == 0` in warm loops for wave-free
//! Tile-DAG `tile_cholesky_in_place`, `tile_qr_in_place`, `tile_calu_in_place`, and their solves.

use cauldrun_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
use gemmstone_core::{ConjTrans, Side};
use gemmstone_dense::{
    HermitianDiagPolicy, Mat, TileCaluFactors, TileCaluWorkspace, TileCholeskyWorkspace, TileMat,
    TileQrFactors, TileQrWorkspace, tile_calu_in_place, tile_calu_solve_in_place,
    tile_cholesky_in_place, tile_cholesky_solve_in_place, tile_qr_in_place, tile_qr_solve_in_place,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }

        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }

        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

#[test]
fn gm24_tile_dag_warm_factor_and_solve_zero_heap_allocations() {
    let n = 192usize;
    let nb = 48usize;
    let nrhs = 4usize;

    let mut a_spd = Mat::try_zeros(n, n).unwrap();
    let mut a_gen = Mat::try_zeros(n, n).unwrap();
    let mut b_src = Mat::try_zeros(n, nrhs).unwrap();

    for j in 0..n {
        for i in 0..n {
            let off = (((i * 5 + j * 3) as f64) * 0.07).sin() * 0.1;
            a_spd[(i, j)] = if i == j { (n as f64) * 0.5 + 10.0 } else { off };
            a_gen[(i, j)] = if i + j == n - 1 {
                10.0
            } else {
                (((i * 7 + j * 11) as f64) * 0.05).cos() * 0.2
            };
        }
    }

    for j in 0..n {
        for i in (j + 1)..n {
            let s = 0.5 * (a_spd[(i, j)] + a_spd[(j, i)]);
            a_spd[(i, j)] = s;
            a_spd[(j, i)] = s;
        }
    }

    for c in 0..nrhs {
        for r in 0..n {
            b_src[(r, c)] = ((r + c * 3) as f64 * 0.03).sin();
        }
    }

    let mut policy = SchedulerPolicy::from_hardware(HardwareTopology::detect());
    policy.fast_lanes = 4;
    let sched = WorkScheduler::with_policy(policy);
    let exec = sched.fast_executor();

    // Preallocate Morton tiles, factor containers, and workspaces.
    let mut chol_tiles = TileMat::try_zeros(n, n, nb, nb).unwrap();
    let mut chol_ws = TileCholeskyWorkspace::<f64>::new();
    chol_ws.prepare(n, nb, nrhs, exec).unwrap();

    let mut qr_factors = TileQrFactors::<f64>::try_alloc(n, n, nb).unwrap();
    let mut qr_ws = TileQrWorkspace::<f64>::new();
    qr_ws.prepare(n, n, nb, nrhs, exec).unwrap();

    let mut calu_factors = TileCaluFactors::<f64>::try_alloc(n, nb).unwrap();
    let mut calu_ws = TileCaluWorkspace::<f64>::new();
    calu_ws.prepare(n, nb, nrhs, exec).unwrap();

    let mut rhs = Mat::try_zeros(n, nrhs).unwrap();

    // Warm one iteration each so thread pool workers are live and buffers are primed.
    chol_tiles.copy_from_view(a_spd.view()).unwrap();
    tile_cholesky_in_place(
        &mut chol_tiles,
        Side::Lower,
        HermitianDiagPolicy::Strict,
        exec,
        &mut chol_ws,
    )
    .unwrap();
    rhs.view_mut().copy_from(b_src.view()).unwrap();
    tile_cholesky_solve_in_place(&chol_tiles, Side::Lower, rhs.view_mut(), exec, &mut chol_ws)
        .unwrap();

    qr_factors.copy_from_view(a_gen.view()).unwrap();
    tile_qr_in_place(&mut qr_factors, exec, &mut qr_ws).unwrap();
    rhs.view_mut().copy_from(b_src.view()).unwrap();
    tile_qr_solve_in_place(&qr_factors, rhs.view_mut(), exec, &mut qr_ws).unwrap();

    calu_factors.copy_from_view(a_gen.view()).unwrap();
    tile_calu_in_place(&mut calu_factors, exec, &mut calu_ws).unwrap();
    rhs.view_mut().copy_from(b_src.view()).unwrap();
    tile_calu_solve_in_place(
        &calu_factors,
        ConjTrans::NoTrans,
        rhs.view_mut(),
        exec,
        &mut calu_ws,
    )
    .unwrap();

    // Measure warm-loop heap allocations: ALL three must be strictly 0!
    let a_chol = count_allocs(|| {
        for _ in 0..2 {
            chol_tiles.copy_from_view(a_spd.view()).unwrap();
            tile_cholesky_in_place(
                &mut chol_tiles,
                Side::Lower,
                HermitianDiagPolicy::Strict,
                exec,
                &mut chol_ws,
            )
            .unwrap();
            rhs.view_mut().copy_from(b_src.view()).unwrap();
            tile_cholesky_solve_in_place(
                &chol_tiles,
                Side::Lower,
                rhs.view_mut(),
                exec,
                &mut chol_ws,
            )
            .unwrap();
        }
    });
    assert_eq!(a_chol, 0, "warm tile_cholesky + solve allocated on heap");

    let a_qr = count_allocs(|| {
        for _ in 0..2 {
            qr_factors.copy_from_view(a_gen.view()).unwrap();
            tile_qr_in_place(&mut qr_factors, exec, &mut qr_ws).unwrap();
            rhs.view_mut().copy_from(b_src.view()).unwrap();
            tile_qr_solve_in_place(&qr_factors, rhs.view_mut(), exec, &mut qr_ws).unwrap();
        }
    });
    assert_eq!(a_qr, 0, "warm tile_qr + solve allocated on heap");

    let a_calu = count_allocs(|| {
        for _ in 0..2 {
            calu_factors.copy_from_view(a_gen.view()).unwrap();
            tile_calu_in_place(&mut calu_factors, exec, &mut calu_ws).unwrap();
            rhs.view_mut().copy_from(b_src.view()).unwrap();
            tile_calu_solve_in_place(
                &calu_factors,
                ConjTrans::NoTrans,
                rhs.view_mut(),
                exec,
                &mut calu_ws,
            )
            .unwrap();
        }
    });
    assert_eq!(a_calu, 0, "warm tile_calu + solve allocated on heap");
}
