//! Verify zero heap allocations in the `gemmstone-kernels` hot path (real, complex, and multi-lane).
#![cfg(not(miri))]
use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{Complex, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack};
use gemmstone_kernels::{
    Accum, HerkTrans, Side, SyrkTrans, gemm, gemm_scratch_req, herk, herk_scratch_req, syrk,
    syrk_scratch_req,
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
fn gemm_hot_path_zero_heap_allocations() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    let (m, k, n) = (128, 64, 128);
    let a = vec![1.5_f64; m * k];
    let b = vec![2.0_f64; k * n];
    let mut c = vec![0.0_f64; m * n];
    let mut real_buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, exec));

    let (cm, ck, cn) = (64, 64, 64);
    let ca = vec![Complex::from_cartesian(1.0_f64, -0.5); cm * ck];
    let cb = vec![Complex::from_cartesian(0.5_f64, 1.0); ck * cn];
    let mut cc = vec![Complex::from_cartesian(0.0_f64, 0.0); cm * cn];
    let mut cplx_buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(cm, ck, cn, exec));

    let (sn, sk) = (128, 64);
    let sa = vec![1.25_f64; sn * sk];
    let sat = vec![1.25_f64; sk * sn];
    let mut sc = vec![0.0_f64; sn * sn];
    let mut syrk_real_buf = MemBuffer::new(syrk_scratch_req::<f64>(sn, sk, exec));

    let sa32 = vec![1.5_f32; sn * sk];
    let mut sc32 = vec![0.0_f32; sn * sn];
    let mut syrk_f32_buf = MemBuffer::new(syrk_scratch_req::<f32>(sn, sk, exec));

    let (hn, hk) = (97, 65);
    let ha = vec![Complex::from_cartesian(1.0_f64, -0.5); hn * hk];
    let hat = vec![Complex::from_cartesian(1.0_f64, -0.5); hk * hn];
    let mut hc = vec![Complex::from_cartesian(0.0_f64, 0.0); hn * hn];
    let mut herk_cplx_buf = MemBuffer::new(herk_scratch_req::<Complex<f64>>(hn, hk, exec));

    let ha32 = vec![Complex::from_cartesian(0.5_f32, 1.0); hn * hk];
    let mut hc32 = vec![Complex::from_cartesian(0.0_f32, 0.0); hn * hn];
    let mut herk_c32_buf = MemBuffer::new(herk_scratch_req::<Complex<f32>>(hn, hk, exec));

    // Warm up once before enabling allocation tracking (initializes SME feature OnceLock).
    gemm(
        MatrixView::from_row_major(&a, m, k).unwrap(),
        MatrixView::from_row_major(&b, k, n).unwrap(),
        MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut real_buf),
    )
    .unwrap();

    TRACK.store(true, SeqCst);
    for _ in 0..5 {
        gemm(
            MatrixView::from_row_major(&a, m, k).unwrap(),
            MatrixView::from_row_major(&b, k, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
            Accum::Add,
            -1.0,
            Executor::Seq,
            MemStack::new(&mut real_buf),
        )
        .unwrap();
        gemm(
            MatrixView::from_row_major(&a, m, k).unwrap(),
            MatrixView::from_row_major(&b, k, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c, m, n).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut real_buf),
        )
        .unwrap();
        gemm(
            MatrixView::from_row_major(&ca, cm, ck).unwrap(),
            MatrixView::from_row_major(&cb, ck, cn).unwrap(),
            MatrixViewMut::from_row_major(&mut cc, cm, cn).unwrap(),
            Accum::Replace,
            Complex::from_cartesian(1.0, 0.0),
            exec,
            MemStack::new(&mut cplx_buf),
        )
        .unwrap();

        // SYRK (f64 & f32, Lower & Upper, NoTrans & Trans, Seq & Parallel):
        syrk(
            Side::Lower,
            SyrkTrans::NoTrans,
            MatrixView::from_row_major(&sa, sn, sk).unwrap(),
            MatrixViewMut::from_row_major(&mut sc, sn, sn).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut syrk_real_buf),
        )
        .unwrap();
        syrk(
            Side::Upper,
            SyrkTrans::Trans,
            MatrixView::from_row_major(&sat, sk, sn).unwrap(),
            MatrixViewMut::from_row_major(&mut sc, sn, sn).unwrap(),
            Accum::Add,
            -0.5,
            Executor::Seq,
            MemStack::new(&mut syrk_real_buf),
        )
        .unwrap();
        syrk(
            Side::Lower,
            SyrkTrans::NoTrans,
            MatrixView::from_row_major(&sa32, sn, sk).unwrap(),
            MatrixViewMut::from_row_major(&mut sc32, sn, sn).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut syrk_f32_buf),
        )
        .unwrap();

        // HERK & Complex SYRK (Complex<f64> & Complex<f32>, Lower & Upper, NoTrans & ConjTrans):
        herk(
            Side::Lower,
            HerkTrans::NoTrans,
            MatrixView::from_row_major(&ha, hn, hk).unwrap(),
            MatrixViewMut::from_row_major(&mut hc, hn, hn).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut herk_cplx_buf),
        )
        .unwrap();
        herk(
            Side::Upper,
            HerkTrans::ConjTrans,
            MatrixView::from_row_major(&hat, hk, hn).unwrap(),
            MatrixViewMut::from_row_major(&mut hc, hn, hn).unwrap(),
            Accum::Add,
            0.5,
            exec,
            MemStack::new(&mut herk_cplx_buf),
        )
        .unwrap();
        syrk(
            Side::Lower,
            SyrkTrans::NoTrans,
            MatrixView::from_row_major(&ha32, hn, hk).unwrap(),
            MatrixViewMut::from_row_major(&mut hc32, hn, hn).unwrap(),
            Accum::Replace,
            Complex::from_cartesian(1.0, -0.5),
            exec,
            MemStack::new(&mut herk_c32_buf),
        )
        .unwrap();
        herk(
            Side::Upper,
            HerkTrans::NoTrans,
            MatrixView::from_row_major(&ha32, hn, hk).unwrap(),
            MatrixViewMut::from_row_major(&mut hc32, hn, hn).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut herk_c32_buf),
        )
        .unwrap();
    }
    TRACK.store(false, SeqCst);

    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
    assert_eq!(c[0], 192.0);
    assert!((cc[0].re - 64.0).abs() < 1e-10);
    assert!((cc[0].im - 48.0).abs() < 1e-10);
    assert_eq!(sc[sn], 100.0); // lower off-diagonal (1, 0): 64 * 1.25^2 = 100.0
    assert_eq!(hc[0].im, 0.0);
    assert_eq!(hc32[0].im, 0.0);
}
