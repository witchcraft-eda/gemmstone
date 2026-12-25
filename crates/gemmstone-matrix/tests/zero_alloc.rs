//! Verify zero heap allocations on warm `gemmstone-matrix` operations.
use gemmstone_core::{
    Accum, Complex64, ConjTrans, Executor, LinOp, MemBuffer, MemStack, Scratch, VectorView,
    VectorViewMut,
};
use gemmstone_matrix::{Col, Mat};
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
fn warm_matrix_and_col_operations_do_not_allocate() {
    let n = if cfg!(miri) { 4usize } else { 16usize };
    let zn = if cfg!(miri) { 3usize } else { 8usize };
    let reps = if cfg!(miri) { 2usize } else { 8usize };
    let a = Mat::from_fn(n, n, |i, j| ((i * 5 + j * 3 + 1) % 11) as f64 * 0.25);
    let b = Mat::from_fn(n, n, |i, j| ((i * 2 + j * 7 + 3) % 13) as f64 * 0.25);
    let mut c = Mat::zeros(n, n);
    let mut dst = Mat::zeros(n, n);
    let mut scratch_buf = MemBuffer::new(
        a.mul_scratch_req(n, Executor::Seq)
            .or(a.adjoint().mul_scratch_req(n, Executor::Seq))
            .or(a.apply_scratch_req(Executor::Seq))
            .or(a.apply_block_scratch_req(ConjTrans::Trans, n, Executor::Seq)),
    );

    let x = Col::from_fn(n, |i| (i + 1) as f64 * 0.5);
    let mut y = Col::zeros(n);
    let mut z = Col::from_fn(n, |i| (n - i) as f64 * 0.25);

    let za = Mat::from_fn(zn, zn, |i, j| {
        Complex64::new((i + 1) as f64 * 0.5, -((j + 1) as f64) * 0.25)
    });
    let mut zc = Mat::zeros(zn, zn);
    let mut zbuf = MemBuffer::new(za.adjoint().mul_scratch_req(zn, Executor::Seq));

    // Warm up once before measuring.
    a.try_mul_into(
        b.view(),
        c.view_mut(),
        Executor::Seq,
        Scratch::from(&mut scratch_buf),
    )
    .unwrap();
    za.adjoint()
        .try_mul_into(
            za.view().into(),
            zc.view_mut(),
            Executor::Seq,
            Scratch::from(&mut zbuf),
        )
        .unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..reps {
        a.try_mul_into(
            b.view(),
            c.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch_buf).into(),
        )
        .unwrap();
        a.adjoint()
            .try_mul_into(
                b.view().into(),
                c.view_mut(),
                Executor::Seq,
                MemStack::new(&mut scratch_buf).into(),
            )
            .unwrap();
        za.adjoint()
            .try_mul_into(
                za.view().into(),
                zc.view_mut(),
                Executor::Seq,
                MemStack::new(&mut zbuf).into(),
            )
            .unwrap();

        a.apply(
            x.view(),
            y.view_mut(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut scratch_buf),
        )
        .unwrap();
        a.apply_block(
            ConjTrans::Trans,
            b.view(),
            dst.view_mut(),
            Accum::Add,
            0.5,
            Executor::Seq,
            MemStack::new(&mut scratch_buf),
        )
        .unwrap();

        // In-place resizing within existing capacity & view mutations.
        dst.try_resize_and_copy_from(c.view()).unwrap();
        dst += &a;
        dst -= &b;
        dst *= 0.5;
        dst /= 0.5;
        let _tr = dst.trace().unwrap();
        let _frob = dst.norm_frobenius();
        let _sub = dst.slice(1..n.min(4), 0..n.min(3)).unwrap();

        z += &x;
        z -= &y;
        z *= 2.0;
        z /= 2.0;
        let _dot = VectorView::from_slice(z.as_slice());
        let mut raw = [0.0_f64; 16];
        let mut raw_mut = VectorViewMut::from_slice(&mut raw);
        raw_mut.fill(1.0);
    }

    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "warm gemmstone-matrix operations must not allocate on the heap"
    );
}
