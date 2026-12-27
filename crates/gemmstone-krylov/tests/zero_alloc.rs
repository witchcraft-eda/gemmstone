//! Verify zero heap allocations on warm `gemmstone-krylov` solves across all methods.
use gemmstone_core::{
    Complex64, Executor, IdentityPreconditioner, MatrixView, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};
use gemmstone_krylov::{
    BiCgStab, Cg, Fgmres, FlexibleCg, GcroDr, GcroDrOptions, Gmres, IterativeOptions, KrylovMethod,
    Lsmr, Lsqr, LsqrOptions, Minres,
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
fn warm_krylov_solves_do_not_allocate_across_all_methods_real_and_complex() {
    let n = if cfg!(miri) { 4usize } else { 12usize };
    let exec = Executor::Seq;
    let precond = IdentityPreconditioner::new(n);

    // Real SPD diagonally dominant tridiagonal matrix.
    let mut a_real = vec![0.0_f64; n * n];
    for i in 0..n {
        a_real[i * n + i] = 4.0 + 0.1 * i as f64;
        if i + 1 < n {
            a_real[i * n + (i + 1)] = -1.0;
            a_real[(i + 1) * n + i] = -1.0;
        }
    }
    let a_real_view = MatrixView::from_row_major(&a_real, n, n).unwrap();
    let b_real: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
    let mut x_real = vec![0.0_f64; n];

    // Complex Hermitian positive-definite tridiagonal matrix.
    let mut a_cplx = vec![Complex64::new(0.0, 0.0); n * n];
    for i in 0..n {
        a_cplx[i * n + i] = Complex64::new(5.0 + 0.1 * i as f64, 0.0);
        if i + 1 < n {
            a_cplx[i * n + (i + 1)] = Complex64::new(-0.5, 0.25);
            a_cplx[(i + 1) * n + i] = Complex64::new(-0.5, -0.25);
        }
    }
    let a_cplx_view = MatrixView::from_row_major(&a_cplx, n, n).unwrap();
    let b_cplx: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((i + 1) as f64, -0.5 * i as f64))
        .collect();
    let mut x_cplx = vec![Complex64::new(0.0, 0.0); n];

    let opts = IterativeOptions::<f64>::default()
        .with_max_iterations(200)
        .with_rtol(1e-11)
        .with_restart(n);

    let methods = [
        KrylovMethod::Cg,
        KrylovMethod::FlexibleCg,
        KrylovMethod::Minres,
        KrylovMethod::BiCgStab,
        KrylovMethod::Gmres,
        KrylovMethod::Fgmres,
    ];

    let real_plans: Vec<_> = methods
        .iter()
        .map(|m| m.prepare(&a_real_view, &precond, opts).unwrap())
        .collect();
    let cplx_plans: Vec<_> = methods
        .iter()
        .map(|m| m.prepare(&a_cplx_view, &precond, opts).unwrap())
        .collect();

    let mut req_real = Cg::scratch_req(&a_real_view, &precond, exec)
        .or(FlexibleCg::scratch_req(&a_real_view, &precond, exec))
        .or(Minres::scratch_req(&a_real_view, &precond, exec))
        .or(BiCgStab::scratch_req(&a_real_view, &precond, exec))
        .or(Gmres::scratch_req(
            &a_real_view,
            &precond,
            opts.restart,
            exec,
        ))
        .or(Fgmres::scratch_req(
            &a_real_view,
            &precond,
            opts.restart,
            exec,
        ))
        .or(Lsqr::scratch_req(&a_real_view, exec))
        .or(Lsmr::scratch_req(&a_real_view, exec));
    for plan in &real_plans {
        req_real = req_real.or(plan.scratch_req(exec));
    }
    let mut req_cplx = Cg::scratch_req(&a_cplx_view, &precond, exec)
        .or(FlexibleCg::scratch_req(&a_cplx_view, &precond, exec))
        .or(Minres::scratch_req(&a_cplx_view, &precond, exec))
        .or(BiCgStab::scratch_req(&a_cplx_view, &precond, exec))
        .or(Gmres::scratch_req(
            &a_cplx_view,
            &precond,
            opts.restart,
            exec,
        ))
        .or(Fgmres::scratch_req(
            &a_cplx_view,
            &precond,
            opts.restart,
            exec,
        ))
        .or(Lsqr::scratch_req(&a_cplx_view, exec))
        .or(Lsmr::scratch_req(&a_cplx_view, exec));
    for plan in &cplx_plans {
        req_cplx = req_cplx.or(plan.scratch_req(exec));
    }

    let gcro_sub = n.min(8);
    let gcro_rec = gcro_sub.saturating_sub(2).min(3);
    let mut gcro_real = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(gcro_sub)
            .with_recycle_dim(gcro_rec)
            .with_max_iterations(200)
            .with_rtol(1e-11),
    );
    let mut gcro_cplx = GcroDr::<Complex64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(gcro_sub)
            .with_recycle_dim(gcro_rec)
            .with_max_iterations(200)
            .with_rtol(1e-11),
    );

    let gcro_req_real = gcro_real.solve_same_operator_scratch_req(&a_real_view, &precond, exec);
    let gcro_req_cplx = gcro_cplx.solve_same_operator_scratch_req(&a_cplx_view, &precond, exec);
    req_real = req_real.or(gcro_req_real);
    req_cplx = req_cplx.or(gcro_req_cplx);

    let b_real_2: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 1.3 - 2.0).sin() + 0.5)
        .collect();
    let b_cplx_2: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(((i as f64) * 0.9).cos(), ((i as f64) * 1.1).sin()))
        .collect();

    let mut buf_real = MemBuffer::new(req_real);
    let mut buf_cplx = MemBuffer::new(req_cplx);

    // Warm up once (including GcroDr recycled subspace slabs).
    x_real.fill(0.0);
    real_plans[0]
        .solve_in_place(
            VectorView::from_slice(&b_real),
            VectorViewMut::from_slice(&mut x_real),
            exec,
            MemStack::new(&mut buf_real),
        )
        .unwrap()
        .ensure_converged()
        .unwrap();

    x_real.fill(0.0);
    gcro_real
        .solve_same_operator_in_place(
            &a_real_view,
            &precond,
            VectorView::from_slice(&b_real),
            VectorViewMut::from_slice(&mut x_real),
            exec,
            MemStack::new(&mut buf_real),
        )
        .unwrap()
        .ensure_converged()
        .unwrap();

    x_cplx.fill(Complex64::new(0.0, 0.0));
    gcro_cplx
        .solve_same_operator_in_place(
            &a_cplx_view,
            &precond,
            VectorView::from_slice(&b_cplx),
            VectorViewMut::from_slice(&mut x_cplx),
            exec,
            MemStack::new(&mut buf_cplx),
        )
        .unwrap()
        .ensure_converged()
        .unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for plan in &real_plans {
        x_real.fill(0.0);
        let outcome = plan
            .solve_in_place(
                VectorView::from_slice(&b_real),
                VectorViewMut::from_slice(&mut x_real),
                exec,
                MemStack::new(&mut buf_real),
            )
            .unwrap();
        outcome.ensure_converged().unwrap();
    }

    for plan in &cplx_plans {
        x_cplx.fill(Complex64::new(0.0, 0.0));
        let outcome = plan
            .solve_in_place(
                VectorView::from_slice(&b_cplx),
                VectorViewMut::from_slice(&mut x_cplx),
                exec,
                MemStack::new(&mut buf_cplx),
            )
            .unwrap();
        outcome.ensure_converged().unwrap();
    }

    // Also exercise direct static entry points directly.
    x_real.fill(0.0);
    Cg::solve_in_place(
        &a_real_view,
        &precond,
        VectorView::from_slice(&b_real),
        VectorViewMut::from_slice(&mut x_real),
        opts,
        exec,
        MemStack::new(&mut buf_real),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    x_real.fill(0.0);
    Gmres::solve_in_place(
        &a_real_view,
        &precond,
        VectorView::from_slice(&b_real),
        VectorViewMut::from_slice(&mut x_real),
        opts,
        exec,
        MemStack::new(&mut buf_real),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    x_real.fill(0.0);
    BiCgStab::solve_in_place(
        &a_real_view,
        &precond,
        VectorView::from_slice(&b_real),
        VectorViewMut::from_slice(&mut x_real),
        opts,
        exec,
        MemStack::new(&mut buf_real),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    x_real.fill(0.0);
    Minres::solve_in_place(
        &a_real_view,
        &precond,
        VectorView::from_slice(&b_real),
        VectorViewMut::from_slice(&mut x_real),
        opts,
        exec,
        MemStack::new(&mut buf_real),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    x_real.fill(0.0);
    Fgmres::solve_in_place(
        &a_real_view,
        &precond,
        VectorView::from_slice(&b_real),
        VectorViewMut::from_slice(&mut x_real),
        opts,
        exec,
        MemStack::new(&mut buf_real),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    x_real.fill(0.0);
    FlexibleCg::solve_in_place(
        &a_real_view,
        &precond,
        VectorView::from_slice(&b_real),
        VectorViewMut::from_slice(&mut x_real),
        opts,
        exec,
        MemStack::new(&mut buf_real),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    let lsqr_opts = LsqrOptions::<f64>::default()
        .with_tol(1e-11)
        .with_max_iterations(200);
    Lsqr::solve_in_place(
        &a_real_view,
        VectorView::from_slice(&b_real),
        VectorViewMut::from_slice(&mut x_real),
        lsqr_opts,
        exec,
        MemStack::new(&mut buf_real),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    Lsmr::solve_in_place(
        &a_cplx_view,
        VectorView::from_slice(&b_cplx),
        VectorViewMut::from_slice(&mut x_cplx),
        lsqr_opts,
        exec,
        MemStack::new(&mut buf_cplx),
    )
    .unwrap()
    .ensure_converged()
    .unwrap();

    // Warm same-operator GcroDr solves (both real f64 and Complex64, including harmonic Ritz updates).
    x_real.fill(0.0);
    gcro_real
        .solve_same_operator_in_place(
            &a_real_view,
            &precond,
            VectorView::from_slice(&b_real_2),
            VectorViewMut::from_slice(&mut x_real),
            exec,
            MemStack::new(&mut buf_real),
        )
        .unwrap()
        .ensure_converged()
        .unwrap();

    x_cplx.fill(Complex64::new(0.0, 0.0));
    gcro_cplx
        .solve_same_operator_in_place(
            &a_cplx_view,
            &precond,
            VectorView::from_slice(&b_cplx_2),
            VectorViewMut::from_slice(&mut x_cplx),
            exec,
            MemStack::new(&mut buf_cplx),
        )
        .unwrap()
        .ensure_converged()
        .unwrap();

    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "warm gemmstone-krylov solves must not allocate on the heap"
    );
}
