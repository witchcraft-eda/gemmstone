//! Verify zero heap allocations in the `gemmstone-kernels` hot path (real, complex, and multi-lane).
#![cfg(not(miri))]
use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Complex, ConjTrans, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};
use gemmstone_kernels::{
    Accum, Conj, HerkTrans, OzakiMode, OzakiOptions, OzakiWorkspace, Side, SyrkTrans,
    f32_to_bf16_bits, f32_to_f16_bits, gemm, gemm_bf16_to_f32, gemm_f16_to_f32, gemm_i8_to_i32,
    gemm_scratch_req, herk, herk_scratch_req, ozaki_dgemm_with_workspace,
    ozaki_zgemm_with_workspace,
    panel::{axpy_contiguous, gemv, ger, scal},
    syrk, syrk_scratch_req,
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

    // Large square `f64` fixture exercising heterogeneous SME2 + NEON parallel split and
    // streaming `16x32` SME2 packing with zero heap allocations.
    let big = 512usize;
    let a_big: Vec<f64> = (0..big * big).map(|i| ((i % 13) as f64) * 0.0625).collect();
    let b_big: Vec<f64> = (0..big * big).map(|i| ((i % 11) as f64) * 0.0625).collect();
    let mut c_big_col = vec![0.0_f64; big * big];
    let mut c_big_row = vec![0.0_f64; big * big];
    let mut big_buf = MemBuffer::new(gemm_scratch_req::<f64>(big, big, big, exec));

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

    // Low-precision FP16/BF16 widening SME2 GEMM fixtures.
    let (lm, lk, ln) = (64, 64, 64);
    let a_f16 = vec![f32_to_f16_bits(0.5); lm * lk];
    let b_f16 = vec![f32_to_f16_bits(0.25); lk * ln];
    let a_bf16 = vec![f32_to_bf16_bits(0.5); lm * lk];
    let b_bf16 = vec![f32_to_bf16_bits(0.25); lk * ln];
    let mut c_lp = vec![0.0_f32; lm * ln];

    // INT8 SMOPA & Ozaki-II / Ozaki-I DGEMM / ZGEMM fixtures.
    let (om, ok, on) = (64, 64, 64);
    let a_i8 = vec![3i8; om * ok];
    let b_i8 = vec![-2i8; ok * on];
    let mut c_i32 = vec![0i32; om * on];
    let a_oz: Vec<f64> = (0..om * ok)
        .map(|i| ((i % 19) as f64 - 9.0) * 0.125)
        .collect();
    let b_oz: Vec<f64> = (0..ok * on)
        .map(|i| ((i % 17) as f64 - 8.0) * 0.125)
        .collect();
    let mut c_oz = vec![0.0_f64; om * on];
    let za_oz: Vec<Complex<f64>> = (0..om * ok)
        .map(|i| {
            Complex::from_cartesian(
                ((i % 13) as f64 - 6.0) * 0.125,
                ((i % 11) as f64 - 5.0) * 0.125,
            )
        })
        .collect();
    let zb_oz: Vec<Complex<f64>> = (0..ok * on)
        .map(|i| {
            Complex::from_cartesian(
                ((i % 15) as f64 - 7.0) * 0.125,
                ((i % 9) as f64 - 4.0) * 0.125,
            )
        })
        .collect();
    let mut zc_oz = vec![Complex::from_cartesian(0.0, 0.0); om * on];
    let mut oz_ws = OzakiWorkspace::for_zgemm(om, ok, on);
    let oz_ii_opts = OzakiOptions {
        mode: OzakiMode::OzakiII,
        ..OzakiOptions::default()
    };
    let oz_i_opts = OzakiOptions {
        mode: OzakiMode::OzakiI,
        ..OzakiOptions::default()
    };

    // NEON panel BLAS-1 / BLAS-2 fixtures.
    let pn = 64usize;
    let p_a64 = vec![0.25_f64; pn * pn];
    let p_x64 = vec![1.0_f64; pn];
    let mut p_y64 = vec![0.5_f64; pn];
    let mut p_g64 = vec![0.0_f64; pn * pn];
    let p_a32 = vec![0.25_f32; pn * pn];
    let p_x32 = vec![1.0_f32; pn];
    let mut p_y32 = vec![0.5_f32; pn];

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
    gemm(
        MatrixView::from_col_major(&a_big, big, big).unwrap(),
        MatrixView::from_col_major(&b_big, big, big).unwrap(),
        MatrixViewMut::from_col_major(&mut c_big_col, big, big).unwrap(),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut big_buf),
    )
    .unwrap();
    gemm(
        MatrixView::from_row_major(&a_big, big, big).unwrap(),
        MatrixView::from_row_major(&b_big, big, big).unwrap(),
        MatrixViewMut::from_row_major(&mut c_big_row, big, big).unwrap(),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut big_buf),
    )
    .unwrap();
    gemm_f16_to_f32(
        MatrixView::from_row_major(&a_f16, lm, lk).unwrap(),
        MatrixView::from_row_major(&b_f16, lk, ln).unwrap(),
        MatrixViewMut::from_row_major(&mut c_lp, lm, ln).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
    )
    .unwrap();
    gemm_i8_to_i32(
        MatrixView::from_row_major(&a_i8, om, ok).unwrap(),
        MatrixView::from_row_major(&b_i8, ok, on).unwrap(),
        MatrixViewMut::from_row_major(&mut c_i32, om, on).unwrap(),
        Accum::Replace,
        Executor::Seq,
    )
    .unwrap();
    ozaki_dgemm_with_workspace(
        MatrixView::from_row_major(&a_oz, om, ok).unwrap(),
        MatrixView::from_row_major(&b_oz, ok, on).unwrap(),
        MatrixViewMut::from_row_major(&mut c_oz, om, on).unwrap(),
        Accum::Replace,
        1.0,
        oz_ii_opts,
        Executor::Seq,
        &mut oz_ws,
    )
    .unwrap();
    ozaki_dgemm_with_workspace(
        MatrixView::from_row_major(&a_oz, om, ok).unwrap(),
        MatrixView::from_row_major(&b_oz, ok, on).unwrap(),
        MatrixViewMut::from_row_major(&mut c_oz, om, on).unwrap(),
        Accum::Replace,
        1.0,
        oz_i_opts,
        Executor::Seq,
        &mut oz_ws,
    )
    .unwrap();
    ozaki_zgemm_with_workspace(
        MatrixView::from_row_major(&za_oz, om, ok).unwrap(),
        Conj::No,
        MatrixView::from_row_major(&zb_oz, ok, on).unwrap(),
        Conj::No,
        MatrixViewMut::from_row_major(&mut zc_oz, om, on).unwrap(),
        Accum::Replace,
        Complex::from_cartesian(1.0, -0.5),
        oz_ii_opts,
        Executor::Seq,
        &mut oz_ws,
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
            MatrixView::from_col_major(&a_big, big, big).unwrap(),
            MatrixView::from_col_major(&b_big, big, big).unwrap(),
            MatrixViewMut::from_col_major(&mut c_big_col, big, big).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut big_buf),
        )
        .unwrap();
        gemm(
            MatrixView::from_row_major(&a_big, big, big).unwrap(),
            MatrixView::from_row_major(&b_big, big, big).unwrap(),
            MatrixViewMut::from_row_major(&mut c_big_row, big, big).unwrap(),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut big_buf),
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

        // Low-precision SME2 FP16/BF16 widening GEMM (row & column layouts, Replace & Add):
        gemm_f16_to_f32(
            MatrixView::from_row_major(&a_f16, lm, lk).unwrap(),
            MatrixView::from_row_major(&b_f16, lk, ln).unwrap(),
            MatrixViewMut::from_row_major(&mut c_lp, lm, ln).unwrap(),
            Accum::Replace,
            1.0,
            Executor::Seq,
        )
        .unwrap();
        gemm_bf16_to_f32(
            MatrixView::from_col_major(&a_bf16, lm, lk).unwrap(),
            MatrixView::from_col_major(&b_bf16, lk, ln).unwrap(),
            MatrixViewMut::from_col_major(&mut c_lp, lm, ln).unwrap(),
            Accum::Add,
            0.5,
            Executor::Seq,
        )
        .unwrap();

        // INT8 SMOPA & Ozaki-II / Ozaki-I DGEMM / ZGEMM hot-loop zero-alloc checks:
        gemm_i8_to_i32(
            MatrixView::from_row_major(&a_i8, om, ok).unwrap(),
            MatrixView::from_row_major(&b_i8, ok, on).unwrap(),
            MatrixViewMut::from_row_major(&mut c_i32, om, on).unwrap(),
            Accum::Replace,
            Executor::Seq,
        )
        .unwrap();
        ozaki_dgemm_with_workspace(
            MatrixView::from_row_major(&a_oz, om, ok).unwrap(),
            MatrixView::from_row_major(&b_oz, ok, on).unwrap(),
            MatrixViewMut::from_row_major(&mut c_oz, om, on).unwrap(),
            Accum::Replace,
            1.0,
            oz_ii_opts,
            Executor::Seq,
            &mut oz_ws,
        )
        .unwrap();
        ozaki_dgemm_with_workspace(
            MatrixView::from_row_major(&a_oz, om, ok).unwrap(),
            MatrixView::from_row_major(&b_oz, ok, on).unwrap(),
            MatrixViewMut::from_row_major(&mut c_oz, om, on).unwrap(),
            Accum::Replace,
            1.0,
            oz_i_opts,
            Executor::Seq,
            &mut oz_ws,
        )
        .unwrap();
        ozaki_zgemm_with_workspace(
            MatrixView::from_row_major(&za_oz, om, ok).unwrap(),
            Conj::No,
            MatrixView::from_row_major(&zb_oz, ok, on).unwrap(),
            Conj::No,
            MatrixViewMut::from_row_major(&mut zc_oz, om, on).unwrap(),
            Accum::Replace,
            Complex::from_cartesian(1.0, -0.5),
            oz_ii_opts,
            Executor::Seq,
            &mut oz_ws,
        )
        .unwrap();

        // NEON panel BLAS-1 / BLAS-2 kernels:
        axpy_contiguous(1.5, &p_x64, &mut p_y64).unwrap();
        scal(0.5, VectorViewMut::from_slice(&mut p_y64));
        axpy_contiguous(1.5, &p_x32, &mut p_y32).unwrap();
        scal(0.5, VectorViewMut::from_slice(&mut p_y32));
        gemv(
            MatrixView::from_col_major(&p_a64, pn, pn).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&p_x64),
            VectorViewMut::from_slice(&mut p_y64),
            Accum::Replace,
            1.0,
        )
        .unwrap();
        gemv(
            MatrixView::from_row_major(&p_a64, pn, pn).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&p_x64),
            VectorViewMut::from_slice(&mut p_y64),
            Accum::Add,
            1.0,
        )
        .unwrap();
        gemv(
            MatrixView::from_col_major(&p_a32, pn, pn).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&p_x32),
            VectorViewMut::from_slice(&mut p_y32),
            Accum::Replace,
            1.0,
        )
        .unwrap();
        gemv(
            MatrixView::from_row_major(&p_a32, pn, pn).unwrap(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&p_x32),
            VectorViewMut::from_slice(&mut p_y32),
            Accum::Add,
            1.0,
        )
        .unwrap();
        ger(
            1.0,
            VectorView::from_slice(&p_x64),
            VectorView::from_slice(&p_x64),
            Conj::No,
            MatrixViewMut::from_row_major(&mut p_g64, pn, pn).unwrap(),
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

    // Verify large parallel col-major & row-major GEMM agree with sequential reference.
    let mut c_big_ref = vec![0.0_f64; big * big];
    gemm(
        MatrixView::from_col_major(&a_big, big, big).unwrap(),
        MatrixView::from_col_major(&b_big, big, big).unwrap(),
        MatrixViewMut::from_col_major(&mut c_big_ref, big, big).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut big_buf),
    )
    .unwrap();
    let max_col_err = c_big_col
        .iter()
        .zip(&c_big_ref)
        .map(|(&x, &y)| (x - y).abs() / y.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_col_err <= 1e-13,
        "col-major parallel err={max_col_err:e}"
    );

    gemm(
        MatrixView::from_row_major(&a_big, big, big).unwrap(),
        MatrixView::from_row_major(&b_big, big, big).unwrap(),
        MatrixViewMut::from_row_major(&mut c_big_row, big, big).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut big_buf),
    )
    .unwrap();
    let mut c_big_row_par = vec![0.0_f64; big * big];
    gemm(
        MatrixView::from_row_major(&a_big, big, big).unwrap(),
        MatrixView::from_row_major(&b_big, big, big).unwrap(),
        MatrixViewMut::from_row_major(&mut c_big_row_par, big, big).unwrap(),
        Accum::Replace,
        1.0,
        exec,
        MemStack::new(&mut big_buf),
    )
    .unwrap();
    let max_row_err = c_big_row_par
        .iter()
        .zip(&c_big_row)
        .map(|(&x, &y)| (x - y).abs() / y.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_row_err <= 1e-13,
        "row-major parallel err={max_row_err:e}"
    );
}
