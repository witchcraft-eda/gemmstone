//! Dedicated zero-heap-allocation counting-allocator test covering `BatchRefactorTape`
//! (real, complex, SoA, L1 slabs, serial & parallel), `sptrsv_parallel_with_scratch`, and
//! `spmm_with_executor` (CSR & CSC, row-major & col-major, serial & parallel).
#![cfg(not(miri))]

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{Accum, ConjTrans, Diag, Executor, MatrixView, MatrixViewMut, Side};
use gemmstone_sparse::{
    BatchRefactorTape, Coo, MemBuffer, MemStack, SOA_SLAB_WIDTH, VectorViewMut, spmm_with_executor,
    sptrsv_levels, sptrsv_parallel_scratch_req, sptrsv_parallel_with_scratch,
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

#[test]
fn batch_tape_sptrsv_spmm_zero_heap_allocations() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    // 1. BatchRefactorTape (6x6 MNA grid, B=64 lanes, real + complex + slabs + parallel).
    let n = 36usize;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for iy in 0..6 {
        for ix in 0..6 {
            let r = iy * 6 + ix;
            coo.push(r, r, 6.0);
            if ix > 0 {
                coo.push(r, r - 1, -0.5);
            }
            if ix + 1 < 6 {
                coo.push(r, r + 1, -0.5);
            }
            if iy > 0 {
                coo.push(r, r - 6, -0.5);
            }
            if iy + 1 < 6 {
                coo.push(r, r + 6, -0.5);
            }
        }
    }
    let (csr, _) = coo.clone().compile_csr().unwrap();
    let (csc, _) = coo.compile_csc().unwrap();
    let tape = BatchRefactorTape::compile_from_sparse(csr.as_view()).unwrap();

    let batch = 64usize;
    let ns = tape.num_slots();
    let mut slots_init = vec![0.0_f64; ns * batch];
    let rp = tape.slot_row_ptr();
    let ci = tape.slot_col_idx();
    for r in 0..n {
        for s in rp[r] as usize..rp[r + 1] as usize {
            let base = if r == ci[s] as usize { 6.0 } else { -0.45 };
            for l in 0..batch {
                slots_init[s * batch + l] = base + 0.01 * (l as f64 / batch as f64);
            }
        }
    }
    let mut slots = slots_init.clone();
    let mut rhs = vec![1.0_f64; n * batch];
    let mut ok_lanes = vec![false; batch];
    let mut soa_buf = MemBuffer::new(tape.factor_and_solve_soa_scratch_req(batch, exec));

    let mut slabs_slots_init = vec![0.0_f64; tape.slab_slots_len(batch)];
    let slabs_rhs_init = vec![1.0_f64; tape.slab_rhs_len(batch)];
    for l in 0..batch {
        let slab = l / SOA_SLAB_WIDTH;
        let loc = l % SOA_SLAB_WIDTH;
        for s in 0..ns {
            slabs_slots_init[slab * ns * SOA_SLAB_WIDTH + s * SOA_SLAB_WIDTH + loc] =
                slots_init[s * batch + l];
        }
    }
    let mut slabs_slots = slabs_slots_init.clone();
    let mut slabs_rhs = slabs_rhs_init.clone();

    let mut slots_re_init = slots_init.clone();
    let mut slots_im_init = vec![0.05_f64; ns * batch];
    let mut rhs_re = vec![1.0_f64; n * batch];
    let mut rhs_im = vec![0.25_f64; n * batch];

    // 2. sptrsv_parallel_with_scratch (16x16 lower triangle CSR).
    let n_tri = 256usize;
    let mut tri_coo = Coo::<f64, u32>::new(n_tri, n_tri);
    for r in 0..n_tri {
        tri_coo.push(r, r, 4.0);
        if r >= 1 {
            tri_coo.push(r, r - 1, -0.25);
        }
        if r >= 16 {
            tri_coo.push(r, r - 16, -0.25);
        }
    }
    let (tri_csr, _) = tri_coo.compile_csr().unwrap();
    let sched = sptrsv_levels(tri_csr.pattern(), Side::Lower, ConjTrans::NoTrans).unwrap();
    let mut tri_buf = MemBuffer::new(sptrsv_parallel_scratch_req::<f64>(&sched));
    let mut tri_rhs = vec![1.0_f64; n_tri];

    // 3. spmm_with_executor (CSR & CSC, row-major & col-major, seq & parallel).
    let nrhs = 16usize;
    let x_rm = vec![0.5_f64; n * nrhs];
    let mut y_rm = vec![0.0_f64; n * nrhs];
    let x_cm = vec![0.5_f64; n * nrhs];
    let mut y_cm = vec![0.0_f64; n * nrhs];

    // Warm up threadpool & runtime SIMD detection before enabling allocation counter.
    tape.factor_and_solve_slabs_with_executor(
        &mut slabs_slots,
        &mut slabs_rhs,
        batch,
        1e-18,
        &mut ok_lanes,
        exec,
    )
    .unwrap();
    spmm_with_executor(
        csr.as_view(),
        ConjTrans::NoTrans,
        MatrixView::from_row_major(&x_rm, n, nrhs).unwrap(),
        MatrixViewMut::from_row_major(&mut y_rm, n, nrhs).unwrap(),
        Accum::Replace,
        1.0,
        exec,
    )
    .unwrap();
    sptrsv_parallel_with_scratch(
        tri_csr.as_view(),
        &sched,
        Diag::NonUnit,
        ConjTrans::NoTrans,
        VectorViewMut::from_slice(&mut tri_rhs),
        exec,
        MemStack::new(&mut tri_buf),
    )
    .unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..3 {
        slots.copy_from_slice(&slots_init);
        rhs.fill(1.0);
        assert_eq!(
            tape.factor_and_solve_pivoted_soa(
                &mut slots,
                &mut rhs,
                batch,
                batch,
                1e-18,
                &mut ok_lanes,
            )
            .unwrap(),
            batch
        );

        slots.copy_from_slice(&slots_init);
        rhs.fill(1.0);
        assert_eq!(
            tape.factor_and_solve_pivoted_soa_with_executor(
                &mut slots,
                &mut rhs,
                batch,
                batch,
                1e-18,
                &mut ok_lanes,
                exec,
                MemStack::new(&mut soa_buf),
            )
            .unwrap(),
            batch
        );

        slabs_slots.copy_from_slice(&slabs_slots_init);
        slabs_rhs.copy_from_slice(&slabs_rhs_init);
        assert_eq!(
            tape.factor_and_solve_slabs_with_executor(
                &mut slabs_slots,
                &mut slabs_rhs,
                batch,
                1e-18,
                &mut ok_lanes,
                exec,
            )
            .unwrap(),
            batch
        );

        slots_re_init.copy_from_slice(&slots_init);
        slots_im_init.fill(0.05);
        rhs_re.fill(1.0);
        rhs_im.fill(0.25);
        assert_eq!(
            tape.factor_and_solve_pivoted_soa_complex(
                &mut slots_re_init,
                &mut slots_im_init,
                &mut rhs_re,
                &mut rhs_im,
                batch,
                batch,
                1e-18,
                &mut ok_lanes,
            )
            .unwrap(),
            batch
        );

        tri_rhs.fill(1.0);
        sptrsv_parallel_with_scratch(
            tri_csr.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            VectorViewMut::from_slice(&mut tri_rhs),
            Executor::Seq,
            MemStack::new(&mut tri_buf),
        )
        .unwrap();
        tri_rhs.fill(1.0);
        sptrsv_parallel_with_scratch(
            tri_csr.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            VectorViewMut::from_slice(&mut tri_rhs),
            exec,
            MemStack::new(&mut tri_buf),
        )
        .unwrap();

        spmm_with_executor(
            csr.as_view(),
            ConjTrans::NoTrans,
            MatrixView::from_row_major(&x_rm, n, nrhs).unwrap(),
            MatrixViewMut::from_row_major(&mut y_rm, n, nrhs).unwrap(),
            Accum::Replace,
            1.0,
            exec,
        )
        .unwrap();
        spmm_with_executor(
            csr.as_view(),
            ConjTrans::NoTrans,
            MatrixView::from_col_major(&x_cm, n, nrhs).unwrap(),
            MatrixViewMut::from_col_major(&mut y_cm, n, nrhs).unwrap(),
            Accum::Replace,
            1.0,
            exec,
        )
        .unwrap();
        spmm_with_executor(
            csc.as_view(),
            ConjTrans::NoTrans,
            MatrixView::from_row_major(&x_rm, n, nrhs).unwrap(),
            MatrixViewMut::from_row_major(&mut y_rm, n, nrhs).unwrap(),
            Accum::Add,
            0.5,
            exec,
        )
        .unwrap();
        spmm_with_executor(
            csc.as_view(),
            ConjTrans::NoTrans,
            MatrixView::from_col_major(&x_cm, n, nrhs).unwrap(),
            MatrixViewMut::from_col_major(&mut y_cm, n, nrhs).unwrap(),
            Accum::Add,
            0.5,
            exec,
        )
        .unwrap();
    }

    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "BatchRefactorTape, sptrsv_parallel_with_scratch, or spmm_with_executor allocated on heap"
    );
}
