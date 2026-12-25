//! Verify zero heap allocations across all `gemmstone-fixed` LU factor and solve paths.
use broomstick_complex::{Complex64, Magnitude};
use gemmstone_fixed::Lu;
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
fn fixed_lu_real_and_complex_factor_and_solves_never_allocate() {
    let a = [
        [4.0_f64, 1.0, -0.5, 0.25],
        [0.5, 5.0, 1.25, -0.5],
        [-0.25, 0.75, 6.0, 1.0],
        [0.125, -0.25, 0.5, 7.0],
    ];
    let b = [1.0, 2.0, -1.0, 3.0];

    let ca = [
        [Complex64::new(3.0, 1.0), Complex64::new(0.5, -0.25)],
        [Complex64::new(-0.25, 0.5), Complex64::new(4.0, -1.0)],
    ];
    let cb = [Complex64::new(1.0, -2.0), Complex64::new(3.0, 0.5)];

    let tiny = f64::from_bits(1);
    let sub_a = [[tiny, 0.0], [0.0, 2.0]];
    let sub_b = [tiny, 4.0];

    let reps = if cfg!(miri) { 2 } else { 16 };
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..reps {
        let lu = Lu::new(a).unwrap();
        let x = lu.solve_array(&b).unwrap();
        let xt = lu.solve_trans_array(&b).unwrap();
        let mut x_buf = [0.0_f64; 4];
        lu.solve(&b, &mut x_buf).unwrap();
        let det = lu.determinant();
        assert!(det.is_finite() && det != 0.0);
        assert!((x[0] - x_buf[0]).abs() < 1e-15);
        assert!(xt[0].is_finite());

        let lu_u = Lu::new_unchecked(a).unwrap();
        lu_u.solve_unchecked(&b, &mut x_buf).unwrap();
        assert!((x[0] - x_buf[0]).abs() < 1e-14);

        let clu = Lu::new(ca).unwrap();
        let cx = clu.solve_array(&cb).unwrap();
        let cxt = clu.solve_trans_array(&cb).unwrap();
        let cxh = clu.solve_conj_trans_array(&cb).unwrap();
        let cdet = clu.determinant();
        assert!(cdet.abs() > 0.0 && cx[0].abs().is_finite());
        assert!(cxt[0].abs().is_finite() && cxh[0].abs().is_finite());

        let sub_lu = Lu::new(sub_a).unwrap();
        let sub_x = sub_lu.solve_array(&sub_b).unwrap();
        assert!((sub_x[0] - 1.0).abs() < 1e-13 && (sub_x[1] - 2.0).abs() < 1e-13);
    }

    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "gemmstone-fixed must never allocate on the heap"
    );
}
