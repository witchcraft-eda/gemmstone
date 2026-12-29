//! Strict zero-heap-allocation verification under a counting `GlobalAlloc` for warm
//! `gemmstone-lowrank` hot paths:
//! - `NystromApprox::apply` / `apply_trans` (`f64` and `Complex64`)
//! - `NystromPreconditioner::apply` / `apply_trans` (`f64` and `Complex64`)
//! - `NystromPcg::apply` / `apply_trans` (`Preconditioner` for `f64` and `Complex64`)
//! - `NystromPcg::solve_dense_with_scratch` (full repeated CG solves with pre-sized `MemBuffer`)
//! - `NystromPcg::solve_op_with_scratch` with `KernelLinOp` (full matrix-free repeated CG solves)

use gemmstone_core::{
    Accum, Complex64, ConjTrans, Executor, KernelScalar, LinOp, Magnitude, MemBuffer, MemStack,
    Preconditioner, VectorView, VectorViewMut,
};
use gemmstone_lowrank::{
    Admissibility, BlrBuilder, BlrOptions, ClusterTree, DeterministicRng, KernelLinOp,
    NystromApprox, NystromOptions, NystromPcg, NystromPcgOptions, NystromPreconditioner,
};
use gemmstone_matrix::Mat;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static TRACK_ANCHOR: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

const TRACK_STACK_WINDOW: usize = 512 * 1024;

#[inline(never)]
fn current_sp() -> usize {
    let local = 0u8;
    (&raw const local).addr()
}

#[inline]
fn record_if_tracked() {
    if TRACK.load(SeqCst) {
        let anchor = TRACK_ANCHOR.load(SeqCst);
        if anchor == 0 || current_sp().abs_diff(anchor) < TRACK_STACK_WINDOW {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
    }
}

struct TrackGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl TrackGuard {
    fn lock() -> Self {
        let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TRACK_ANCHOR.store(current_sp(), SeqCst);
        Self { _lock: guard }
    }
}

impl Drop for TrackGuard {
    fn drop(&mut self) {
        TRACK.store(false, SeqCst);
        TRACK_ANCHOR.store(0, SeqCst);
    }
}

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_if_tracked();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_if_tracked();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record_if_tracked();
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn assert_zero_allocations<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let out = f();
    TRACK.store(false, SeqCst);
    let count = ALLOCATIONS.load(SeqCst);

    assert_eq!(
        count, 0,
        "{label}: expected 0 heap allocations, observed {count}"
    );

    out
}

fn sample_points_3d(n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut rng = DeterministicRng::new(seed);
    let mut pts = Vec::with_capacity(n);

    for _ in 0..n {
        pts.push([
            rng.next_uniform_open01(),
            rng.next_uniform_open01(),
            rng.next_uniform_open01(),
        ]);
    }

    pts
}

#[inline]
fn eval_rbf_real(p: [f64; 3], q: [f64; 3], lengthscale: f64) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let dz = p[2] - q[2];
    let r2 = (dx * dx + dy * dy + dz * dz) / (lengthscale * lengthscale);

    (-0.5 * r2).exp()
}

#[inline]
fn eval_rbf_complex(p: [f64; 3], q: [f64; 3], lengthscale: f64, wave: [f64; 3]) -> Complex64 {
    let mag = eval_rbf_real(p, q, lengthscale);
    let phase = wave[0] * (p[0] - q[0]) + wave[1] * (p[1] - q[1]) + wave[2] * (p[2] - q[2]);
    let (s, c) = phase.sin_cos();

    Complex64::new(mag * c, mag * s)
}

fn build_real_kernel(pts: &[[f64; 3]], lengthscale: f64) -> Mat<f64> {
    let n = pts.len();

    Mat::from_fn(n, n, |i, j| eval_rbf_real(pts[i], pts[j], lengthscale))
}

fn build_complex_kernel(pts: &[[f64; 3]], lengthscale: f64, wave: [f64; 3]) -> Mat<Complex64> {
    let n = pts.len();

    Mat::from_fn(n, n, |i, j| {
        eval_rbf_complex(pts[i], pts[j], lengthscale, wave)
    })
}

fn sample_vec<T: KernelScalar>(n: usize, seed: u64) -> Vec<T> {
    let mut rng = DeterministicRng::new(seed);

    (0..n).map(|_| rng.next_gaussian::<T>()).collect()
}

#[test]
fn nystrom_approx_and_preconditioner_apply_zero_allocations() {
    let _guard = TrackGuard::lock();

    // Sanity-check that the thread-isolated counting allocator detects real heap allocations.
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let _probe = std::hint::black_box(Box::new(0xDEAD_BEEF_u64));
    TRACK.store(false, SeqCst);
    assert!(
        ALLOCATIONS.load(SeqCst) >= 1,
        "counting GlobalAlloc failed to observe a deliberate Box allocation"
    );

    let exec = Executor::Seq;
    let n = 48usize;
    let lengthscale = 0.65;
    let wave = [1.4, -0.9, 0.7];
    let mu = 1e-2_f64;

    let pts = sample_points_3d(n, 0xA110_C001);
    let k_real = build_real_kernel(&pts, lengthscale);
    let k_cplx = build_complex_kernel(&pts, lengthscale, wave);

    let opts = NystromOptions::new(16).with_oversampling(8).with_seed(42);
    let approx_real = NystromApprox::compute(k_real.view(), opts).unwrap();
    let approx_cplx = NystromApprox::compute(k_cplx.view(), opts).unwrap();
    assert!(approx_real.rank() > 0 && approx_cplx.rank() > 0);

    let precond_real = NystromPreconditioner::from_approx(approx_real.clone(), mu).unwrap();
    let precond_cplx = NystromPreconditioner::from_approx(approx_cplx.clone(), mu).unwrap();

    let mut buf_real = MemBuffer::new(
        approx_real
            .apply_scratch_req(exec)
            .or(precond_real.apply_scratch_req(exec)),
    );
    let mut buf_cplx = MemBuffer::new(
        approx_cplx
            .apply_scratch_req(exec)
            .or(precond_cplx.apply_scratch_req(exec)),
    );

    let x_real = sample_vec::<f64>(n, 101);
    let mut y_real = vec![0.0_f64; n];
    let mut z_real = vec![0.0_f64; n];

    let x_cplx = sample_vec::<Complex64>(n, 202);
    let mut y_cplx = vec![Complex64::new(0.0, 0.0); n];
    let mut z_cplx = vec![Complex64::new(0.0, 0.0); n];

    // Warm up once before enabling allocation tracking.
    approx_real
        .apply(
            VectorView::from_slice(&x_real),
            VectorViewMut::from_slice(&mut y_real),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut buf_real),
        )
        .unwrap();
    approx_cplx
        .apply(
            VectorView::from_slice(&x_cplx),
            VectorViewMut::from_slice(&mut y_cplx),
            Accum::Replace,
            Complex64::new(1.0, 0.0),
            exec,
            MemStack::new(&mut buf_cplx),
        )
        .unwrap();

    assert_zero_allocations("nystrom_approx_and_preconditioner_apply", || {
        for _ in 0..4 {
            for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                approx_real
                    .apply_trans(
                        mode,
                        VectorView::from_slice(&x_real),
                        VectorViewMut::from_slice(&mut y_real),
                        Accum::Replace,
                        1.0,
                        exec,
                        MemStack::new(&mut buf_real),
                    )
                    .unwrap();

                precond_real
                    .apply_trans(
                        mode,
                        VectorView::from_slice(&x_real),
                        VectorViewMut::from_slice(&mut z_real),
                        exec,
                        MemStack::new(&mut buf_real),
                    )
                    .unwrap();

                approx_cplx
                    .apply_trans(
                        mode,
                        VectorView::from_slice(&x_cplx),
                        VectorViewMut::from_slice(&mut y_cplx),
                        Accum::Replace,
                        Complex64::new(1.0, 0.0),
                        exec,
                        MemStack::new(&mut buf_cplx),
                    )
                    .unwrap();

                precond_cplx
                    .apply_trans(
                        mode,
                        VectorView::from_slice(&x_cplx),
                        VectorViewMut::from_slice(&mut z_cplx),
                        exec,
                        MemStack::new(&mut buf_cplx),
                    )
                    .unwrap();
            }

            approx_real
                .apply(
                    VectorView::from_slice(&x_real),
                    VectorViewMut::from_slice(&mut y_real),
                    Accum::Replace,
                    1.0,
                    exec,
                    MemStack::new(&mut buf_real),
                )
                .unwrap();

            precond_real
                .apply(
                    VectorView::from_slice(&x_real),
                    VectorViewMut::from_slice(&mut z_real),
                    exec,
                    MemStack::new(&mut buf_real),
                )
                .unwrap();

            approx_cplx
                .apply(
                    VectorView::from_slice(&x_cplx),
                    VectorViewMut::from_slice(&mut y_cplx),
                    Accum::Replace,
                    Complex64::new(1.0, 0.0),
                    exec,
                    MemStack::new(&mut buf_cplx),
                )
                .unwrap();

            precond_cplx
                .apply(
                    VectorView::from_slice(&x_cplx),
                    VectorViewMut::from_slice(&mut z_cplx),
                    exec,
                    MemStack::new(&mut buf_cplx),
                )
                .unwrap();
        }
    });

    // Verify Woodbury identity `(U Λ Uᴴ + μ I) z = x` holds accurately.
    let mut check_real = vec![0.0_f64; n];
    approx_real
        .apply(
            VectorView::from_slice(&z_real),
            VectorViewMut::from_slice(&mut check_real),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut buf_real),
        )
        .unwrap();

    for i in 0..n {
        let lhs = check_real[i] + mu * z_real[i];
        assert!(
            (lhs - x_real[i]).abs() < 1e-11,
            "real Woodbury mismatch at {i}: {lhs} vs {}",
            x_real[i]
        );
    }

    let mut check_cplx = vec![Complex64::new(0.0, 0.0); n];
    approx_cplx
        .apply(
            VectorView::from_slice(&z_cplx),
            VectorViewMut::from_slice(&mut check_cplx),
            Accum::Replace,
            Complex64::new(1.0, 0.0),
            exec,
            MemStack::new(&mut buf_cplx),
        )
        .unwrap();

    for i in 0..n {
        let lhs = check_cplx[i] + z_cplx[i] * Complex64::new(mu, 0.0);
        assert!(
            (lhs - x_cplx[i]).abs() < 1e-11,
            "complex Woodbury mismatch at {i}"
        );
    }
}

#[test]
fn nystrom_pcg_apply_and_dense_solve_zero_allocations() {
    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;
    let n = 48usize;
    let lengthscale = 0.6;
    let wave = [1.1, -0.7, 0.5];
    let mu = 1e-3_f64;

    let pts = sample_points_3d(n, 0xA110_C002);
    let k_real = build_real_kernel(&pts, lengthscale);
    let k_cplx = build_complex_kernel(&pts, lengthscale, wave);

    let opts = NystromPcgOptions::new(16)
        .with_oversampling(8)
        .with_rtol(1e-11)
        .with_max_iterations(100)
        .with_seed(77)
        .with_adaptive_rank_doubling(false);

    let pcg_real = NystromPcg::fit(k_real.view(), mu, opts, exec).unwrap();
    let pcg_cplx = NystromPcg::fit(k_cplx.view(), mu, opts, exec).unwrap();
    assert!(pcg_real.retained_rank() > 0 && pcg_cplx.retained_rank() > 0);

    // Pre-size buffers strictly via `apply_scratch_req` and `solve_dense_scratch_req`.
    let mut apply_buf_real = MemBuffer::new(pcg_real.apply_scratch_req(exec));
    let mut apply_buf_cplx = MemBuffer::new(pcg_cplx.apply_scratch_req(exec));
    let mut solve_buf_real = MemBuffer::new(pcg_real.solve_dense_scratch_req(exec));
    let mut solve_buf_cplx = MemBuffer::new(pcg_cplx.solve_dense_scratch_req(exec));

    // Include a vector aligned with the leading Nyström eigenvector to trigger the Kahan–Parlett
    // re-orthogonalization branch inside `NystromPcg::apply_trans`.
    let eig0_real: Vec<f64> = (0..n).map(|i| pcg_real.eigenvectors()[(i, 0)]).collect();
    let eig0_cplx: Vec<Complex64> = (0..n).map(|i| pcg_cplx.eigenvectors()[(i, 0)]).collect();

    let rhs_real_list = [
        sample_vec::<f64>(n, 301),
        sample_vec::<f64>(n, 302),
        sample_vec::<f64>(n, 303),
    ];
    let rhs_cplx_list = [
        sample_vec::<Complex64>(n, 401),
        sample_vec::<Complex64>(n, 402),
        sample_vec::<Complex64>(n, 403),
    ];

    let mut x_real = vec![0.0_f64; n];
    let mut z_real = vec![0.0_f64; n];
    let mut x_cplx = vec![Complex64::new(0.0, 0.0); n];
    let mut z_cplx = vec![Complex64::new(0.0, 0.0); n];

    // Warm up once before enabling allocation tracking.
    let warm_r = pcg_real
        .solve_dense_with_scratch(
            k_real.view(),
            VectorView::from_slice(&rhs_real_list[0]),
            VectorViewMut::from_slice(&mut x_real),
            exec,
            MemStack::new(&mut solve_buf_real),
        )
        .unwrap();
    assert!(warm_r.converged);

    let warm_c = pcg_cplx
        .solve_dense_with_scratch(
            k_cplx.view(),
            VectorView::from_slice(&rhs_cplx_list[0]),
            VectorViewMut::from_slice(&mut x_cplx),
            exec,
            MemStack::new(&mut solve_buf_cplx),
        )
        .unwrap();
    assert!(warm_c.converged);

    assert_zero_allocations("nystrom_pcg_apply_and_solve_dense_with_scratch", || {
        // 1. Preconditioner::apply and apply_trans (including re-orthogonalization branch).
        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            for r in [&rhs_real_list[0], &eig0_real] {
                pcg_real
                    .apply_trans(
                        mode,
                        VectorView::from_slice(r),
                        VectorViewMut::from_slice(&mut z_real),
                        exec,
                        MemStack::new(&mut apply_buf_real),
                    )
                    .unwrap();
            }

            for r in [&rhs_cplx_list[0], &eig0_cplx] {
                pcg_cplx
                    .apply_trans(
                        mode,
                        VectorView::from_slice(r),
                        VectorViewMut::from_slice(&mut z_cplx),
                        exec,
                        MemStack::new(&mut apply_buf_cplx),
                    )
                    .unwrap();
            }
        }

        pcg_real
            .apply(
                VectorView::from_slice(&rhs_real_list[1]),
                VectorViewMut::from_slice(&mut z_real),
                exec,
                MemStack::new(&mut apply_buf_real),
            )
            .unwrap();
        pcg_cplx
            .apply(
                VectorView::from_slice(&rhs_cplx_list[1]),
                VectorViewMut::from_slice(&mut z_cplx),
                exec,
                MemStack::new(&mut apply_buf_cplx),
            )
            .unwrap();

        // 2. Repeated full preconditioned CG solves on dense matrices.
        for b in &rhs_real_list {
            x_real.fill(0.0);
            let report = pcg_real
                .solve_dense_with_scratch(
                    k_real.view(),
                    VectorView::from_slice(b),
                    VectorViewMut::from_slice(&mut x_real),
                    exec,
                    MemStack::new(&mut solve_buf_real),
                )
                .unwrap();
            assert!(report.converged && report.relative_residual < 1e-10);
        }

        for b in &rhs_cplx_list {
            x_cplx.fill(Complex64::new(0.0, 0.0));
            let report = pcg_cplx
                .solve_dense_with_scratch(
                    k_cplx.view(),
                    VectorView::from_slice(b),
                    VectorViewMut::from_slice(&mut x_cplx),
                    exec,
                    MemStack::new(&mut solve_buf_cplx),
                )
                .unwrap();
            assert!(report.converged && report.relative_residual < 1e-10);
        }
    });

    assert!(x_real.iter().all(|v| v.is_finite()));
    assert!(x_cplx.iter().all(|v| v.is_finite()));
}

#[test]
fn nystrom_pcg_kernel_linop_solve_zero_allocations() {
    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;
    let n = 48usize;
    let lengthscale = 0.6;
    let wave = [1.3, -0.8, 0.6];
    let mu = 1e-3_f64;

    let pts = sample_points_3d(n, 0xA110_C003);
    let op_real = KernelLinOp::new(n, |i, j| eval_rbf_real(pts[i], pts[j], lengthscale));
    let op_cplx = KernelLinOp::new(n, |i, j| {
        eval_rbf_complex(pts[i], pts[j], lengthscale, wave)
    });

    let opts = NystromPcgOptions::new(16)
        .with_oversampling(8)
        .with_rtol(1e-11)
        .with_max_iterations(100)
        .with_seed(99)
        .with_adaptive_rank_doubling(false);

    let pcg_real = NystromPcg::fit_op(&op_real, mu, opts, exec).unwrap();
    let pcg_cplx = NystromPcg::fit_op(&op_cplx, mu, opts, exec).unwrap();
    assert!(pcg_real.retained_rank() > 0 && pcg_cplx.retained_rank() > 0);

    // Pre-size buffers strictly via `solve_scratch_req`.
    let mut solve_buf_real = MemBuffer::new(pcg_real.solve_scratch_req(&op_real, exec));
    let mut solve_buf_cplx = MemBuffer::new(pcg_cplx.solve_scratch_req(&op_cplx, exec));

    let rhs_real_list = [
        sample_vec::<f64>(n, 501),
        sample_vec::<f64>(n, 502),
        sample_vec::<f64>(n, 503),
    ];
    let rhs_cplx_list = [
        sample_vec::<Complex64>(n, 601),
        sample_vec::<Complex64>(n, 602),
        sample_vec::<Complex64>(n, 603),
    ];

    let mut x_real = vec![0.0_f64; n];
    let mut x_cplx = vec![Complex64::new(0.0, 0.0); n];

    // Warm up once before enabling allocation tracking.
    let warm_r = pcg_real
        .solve_op_with_scratch(
            &op_real,
            VectorView::from_slice(&rhs_real_list[0]),
            VectorViewMut::from_slice(&mut x_real),
            exec,
            MemStack::new(&mut solve_buf_real),
        )
        .unwrap();
    assert!(warm_r.converged);

    let warm_c = pcg_cplx
        .solve_op_with_scratch(
            &op_cplx,
            VectorView::from_slice(&rhs_cplx_list[0]),
            VectorViewMut::from_slice(&mut x_cplx),
            exec,
            MemStack::new(&mut solve_buf_cplx),
        )
        .unwrap();
    assert!(warm_c.converged);

    assert_zero_allocations("nystrom_pcg_solve_op_with_scratch_kernel_linop", || {
        for b in &rhs_real_list {
            x_real.fill(0.0);
            let report = pcg_real
                .solve_op_with_scratch(
                    &op_real,
                    VectorView::from_slice(b),
                    VectorViewMut::from_slice(&mut x_real),
                    exec,
                    MemStack::new(&mut solve_buf_real),
                )
                .unwrap();
            assert!(report.converged && report.relative_residual < 1e-10);
        }

        for b in &rhs_cplx_list {
            x_cplx.fill(Complex64::new(0.0, 0.0));
            let report = pcg_cplx
                .solve_op_with_scratch(
                    &op_cplx,
                    VectorView::from_slice(b),
                    VectorViewMut::from_slice(&mut x_cplx),
                    exec,
                    MemStack::new(&mut solve_buf_cplx),
                )
                .unwrap();
            assert!(report.converged && report.relative_residual < 1e-10);
        }
    });

    assert!(x_real.iter().all(|v| v.is_finite()));
    assert!(x_cplx.iter().all(|v| v.is_finite()));
}

#[test]
fn blr_matrix_apply_batch_f32_and_f64_zero_allocations() {
    let _guard = TrackGuard::lock();

    let m = 128usize;
    let j = 112usize;
    let batch = 6usize;

    let row_pts: Vec<[f64; 3]> = (0..m)
        .map(|i| [32.0 * (i as f64) / (m as f64), 0.2 * (i as f64).sin(), 0.0])
        .collect();
    let col_pts: Vec<[f64; 3]> = (0..j)
        .map(|i| {
            [
                32.0 * (i as f64) / (j as f64) + 0.1,
                0.2 * (i as f64).cos(),
                0.1,
            ]
        })
        .collect();

    let row_tree = ClusterTree::from_points_3d(&row_pts, 24).unwrap();
    let col_tree = ClusterTree::from_points_3d(&col_pts, 24).unwrap();
    let opts = BlrOptions::default()
        .with_tile_size(24)
        .with_tolerance(1e-4)
        .with_admissibility(Admissibility::Strong { eta: 1.0 });

    let blr = BlrBuilder::from_cluster_trees(&row_tree, &col_tree, opts)
        .unwrap()
        .build_from_kernel(|r, c| {
            let dx = row_pts[r][0] - col_pts[c][0];
            let dy = row_pts[r][1] - col_pts[c][1];
            let dz = row_pts[r][2] - col_pts[c][2];
            1.0 / (0.25 + dx * dx + dy * dy + dz * dz).sqrt()
        })
        .unwrap();

    let x_f64 = Mat::from_fn(j, batch, |r, b| ((r + b) as f64 * 0.11).sin());
    let x_f32 = Mat::from_fn(j, batch, |r, b| x_f64[(r, b)] as f32);
    let mut y_f64 = Mat::zeros(m, batch);
    let mut y_f32 = Mat::zeros(m, batch);
    let mut buf_f64 = MemBuffer::new(blr.apply_batch_scratch_req_f64(batch));
    let mut buf_f32 = MemBuffer::new(blr.apply_batch_scratch_req_f32(batch));

    // Warm up once.
    blr.apply_batch_f64(x_f64.view(), y_f64.view_mut(), MemStack::new(&mut buf_f64))
        .unwrap();
    blr.apply_batch_f32(x_f32.view(), y_f32.view_mut(), MemStack::new(&mut buf_f32))
        .unwrap();

    assert_zero_allocations("BlrMatrix::apply_batch_f64_and_f32", || {
        for _ in 0..4 {
            blr.apply_batch_f64(x_f64.view(), y_f64.view_mut(), MemStack::new(&mut buf_f64))
                .unwrap();
            blr.apply_batch_f32(x_f32.view(), y_f32.view_mut(), MemStack::new(&mut buf_f32))
                .unwrap();
        }
    });

    assert!(y_f64[(0, 0)].is_finite() && y_f32[(0, 0)].is_finite());
}
