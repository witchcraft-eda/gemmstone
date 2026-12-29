//! Dedicated counting-allocator zero-warm-loop-allocation test for `BlockGcroDr` (`p = 8` RHSs,
//! real `f64` and complex `Complex<f64>`).
#![cfg(not(miri))]

use gemmstone_core::{
    Accum, Complex, ConjTrans, Executor, IdentityPreconditioner, KernelScalar, LinOp, MatrixView,
    MatrixViewMut, MemStack, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{BlockGcroDr, BlockGcroDrOptions, BlockGcroDrWorkspace};
use gemmstone_matrix::Mat;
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

struct BandedOp<T: KernelScalar> {
    n: usize,
    diag: T,
    sup: T,
    sub: T,
}

impl<T: KernelScalar> LinOp<T> for BandedOp<T> {
    fn nrows(&self) -> usize {
        self.n
    }

    fn ncols(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        for i in 0..self.n {
            let mut s = self.diag * x[i];
            if i > 0 {
                s += self.sub * x[i - 1];
            }
            if i + 1 < self.n {
                s += self.sup * x[i + 1];
            }
            let scaled = alpha * s;
            y[i] = match accum {
                Accum::Replace => scaled,
                Accum::Add => y[i] + scaled,
            };
        }
        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let conj = matches!(trans, ConjTrans::ConjTrans);
        let d = if conj { self.diag.conj() } else { self.diag };
        let (a_sub, a_sup) = match trans {
            ConjTrans::NoTrans => (self.sub, self.sup),
            ConjTrans::Trans => (self.sup, self.sub),
            ConjTrans::ConjTrans => (self.sup.conj(), self.sub.conj()),
        };

        for i in 0..self.n {
            let mut s = d * x[i];
            if i > 0 {
                s += a_sub * x[i - 1];
            }
            if i + 1 < self.n {
                s += a_sup * x[i + 1];
            }
            let scaled = alpha * s;
            y[i] = match accum {
                Accum::Replace => scaled,
                Accum::Add => y[i] + scaled,
            };
        }
        Ok(())
    }

    fn apply_block(
        &self,
        _trans: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let nrhs = x.ncols();
        for c in 0..nrhs {
            for i in 0..self.n {
                let mut s = self.diag * x[(i, c)];
                if i > 0 {
                    s += self.sub * x[(i - 1, c)];
                }
                if i + 1 < self.n {
                    s += self.sup * x[(i + 1, c)];
                }
                let scaled = alpha * s;
                y[(i, c)] = match accum {
                    Accum::Replace => scaled,
                    Accum::Add => y[(i, c)] + scaled,
                };
            }
        }
        Ok(())
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }
}

fn zero_mat<T: KernelScalar>(m: &mut Mat<T>) {
    for c in 0..m.ncols() {
        for r in 0..m.nrows() {
            m[(r, c)] = T::ZERO;
        }
    }
}

#[test]
fn block_gcrodr_p8_zero_warm_loop_allocations() {
    let n = 64usize;
    let nrhs = 8usize;

    let opts = BlockGcroDrOptions::<f64>::default()
        .with_rtol(1e-12)
        .with_atol(1e-14)
        .with_block_restart(6)
        .with_recycle_dim(8)
        .with_max_iterations(60);

    // 1. Real f64 BlockGcroDr warm loop (both `solve_in_place` and `solve_same_operator_in_place`).
    let op_r = BandedOp {
        n,
        diag: 5.0_f64,
        sup: -1.4,
        sub: -0.7,
    };
    let pre_r = IdentityPreconditioner::new(n);
    let b_r =
        Mat::try_from_fn(n, nrhs, |i, c| (((i + 1) * (c + 1)) as f64 * 0.17).sin()).expect("b_r");
    let mut x_r = Mat::<f64>::zeros(n, nrhs);

    let mut solver_r = BlockGcroDr::<f64>::new(opts);
    solver_r.preallocate(n);
    let mut work_r = BlockGcroDrWorkspace::for_problem(&op_r, &pre_r, nrhs, opts, Executor::Seq);

    let out_warm = solver_r
        .solve_in_place(
            &op_r,
            &pre_r,
            b_r.view(),
            x_r.view_mut(),
            &mut work_r,
            Executor::Seq,
        )
        .expect("warm real");
    assert!(out_warm.is_converged());

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    zero_mat(&mut x_r);
    let out1 = solver_r
        .solve_same_operator_in_place(
            &op_r,
            &pre_r,
            b_r.view(),
            x_r.view_mut(),
            &mut work_r,
            Executor::Seq,
        )
        .expect("warm same op real");
    assert!(out1.is_converged());

    zero_mat(&mut x_r);
    let out2 = solver_r
        .solve_in_place(
            &op_r,
            &pre_r,
            b_r.view(),
            x_r.view_mut(),
            &mut work_r,
            Executor::Seq,
        )
        .expect("warm refresh real");
    assert!(out2.is_converged());

    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "BlockGcroDr<f64> must perform 0 warm-loop heap allocations"
    );

    // 2. Complex<f64> BlockGcroDr warm loop.
    let op_c = BandedOp {
        n,
        diag: Complex::from_cartesian(5.0, 1.2),
        sup: Complex::from_cartesian(-1.1, 0.3),
        sub: Complex::from_cartesian(-0.7, -0.2),
    };
    let pre_c = IdentityPreconditioner::new(n);
    let b_c = Mat::try_from_fn(n, nrhs, |i, c| {
        Complex::from_cartesian(
            ((i + c) as f64 * 0.2).sin(),
            ((i * 2 + c) as f64 * 0.1).cos(),
        )
    })
    .expect("b_c");
    let mut x_c = Mat::<Complex<f64>>::zeros(n, nrhs);

    let mut solver_c = BlockGcroDr::<Complex<f64>>::new(opts);
    solver_c.preallocate(n);
    let mut work_c = BlockGcroDrWorkspace::for_problem(&op_c, &pre_c, nrhs, opts, Executor::Seq);

    let out_wc = solver_c
        .solve_in_place(
            &op_c,
            &pre_c,
            b_c.view(),
            x_c.view_mut(),
            &mut work_c,
            Executor::Seq,
        )
        .expect("warm complex");
    assert!(out_wc.is_converged());

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    zero_mat(&mut x_c);
    let out_c1 = solver_c
        .solve_same_operator_in_place(
            &op_c,
            &pre_c,
            b_c.view(),
            x_c.view_mut(),
            &mut work_c,
            Executor::Seq,
        )
        .expect("warm same op complex");
    assert!(out_c1.is_converged());

    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "BlockGcroDr<Complex<f64>> must perform 0 warm-loop heap allocations"
    );
}
